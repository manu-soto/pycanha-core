#include "pycanha-core/solvers/solver.hpp"

#include <spdlog/common.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "auto_configure.hpp"
#include "factorizer.hpp"
#include "largest_change.hpp"
#include "linearized_network.hpp"
#include "memory.hpp"
#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/solvers/network_audit.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/retracer.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/modelstatus.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "pycanha-core/utils/profiling.hpp"
#include "pycanha-core/utils/thread_pool.hpp"
#include "pycanha-core/utils/threads.hpp"

namespace pycanha::solvers {

namespace {

class ActiveSolverCallbackScope {
  public:
    ActiveSolverCallbackScope(ThermalMathematicalModel& tmm, Solver& solver)
        : _tmm(tmm) {
        _tmm.set_current_callback_solver(std::addressof(solver));
    }

    ~ActiveSolverCallbackScope() { _tmm.set_current_callback_solver(nullptr); }

    ActiveSolverCallbackScope(const ActiveSolverCallbackScope&) = delete;
    ActiveSolverCallbackScope& operator=(const ActiveSolverCallbackScope&) =
        delete;
    ActiveSolverCallbackScope(ActiveSolverCallbackScope&&) = delete;
    ActiveSolverCallbackScope& operator=(ActiveSolverCallbackScope&&) = delete;

  private:
    ThermalMathematicalModel& _tmm;
};

// The parts that differ, as "nodes", "nodes and conductive couplings" or
// "nodes, conductive couplings and radiative couplings".
std::string describe_changes(const StructureVersions& before,
                             const StructureVersions& now) {
    std::vector<std::string_view> parts;
    if (before.nodes != now.nodes) {
        parts.emplace_back("nodes");
    }
    if (before.conductive != now.conductive) {
        parts.emplace_back("conductive couplings");
    }
    if (before.radiative != now.radiative) {
        parts.emplace_back("radiative couplings");
    }
    if (before.one_way != now.one_way) {
        parts.emplace_back("one-way couplings");
    }
    std::string text;
    for (std::size_t part = 0; part < parts.size(); ++part) {
        if (part > 0) {
            text += part + 1 == parts.size() ? " and " : ", ";
        }
        text += parts[part];
    }
    return text;
}

std::string describe_not_applied(const std::vector<NotApplied>& ignored) {
    std::string text;
    for (const NotApplied& field : ignored) {
        if (!text.empty()) {
            text += "; ";
        }
        text += field.name + " (" + field.reason + ")";
    }
    return text;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start)
        .count();
}

// Adds the time spent in its scope to a total [s].
class ScopeTimer {
  public:
    explicit ScopeTimer(double& total)
        : _total(total), _start(std::chrono::steady_clock::now()) {}
    ~ScopeTimer() { _total += seconds_since(_start); }

    ScopeTimer(const ScopeTimer&) = delete;
    ScopeTimer& operator=(const ScopeTimer&) = delete;
    ScopeTimer(ScopeTimer&&) = delete;
    ScopeTimer& operator=(ScopeTimer&&) = delete;

  private:
    double& _total;
    std::chrono::steady_clock::time_point _start;
};

constexpr int explain_name_width = 19;
constexpr int explain_value_width = 21;

std::string explain_line(std::string_view name, std::string_view value,
                         std::string_view reason) {
    return std::format("\n  {:<{}}{:<{}}  {}", name, explain_name_width, value,
                       explain_value_width, reason);
}

}  // namespace

Solver::Solver(std::shared_ptr<ThermalMathematicalModel> tmm_shptr,
               SolverType type)
    : _tmm_shptr(std::move(tmm_shptr)),
      tmm(*_tmm_shptr),
      tnw(tmm.network()),
      ltcs(tnw.conductive_matrices()),
      rtcs(tnw.radiative_matrices()),
      KLdd(ltcs.sparse_dd()),
      KLdb(ltcs.sparse_db()),
      KLbb(ltcs.sparse_bb()),
      KRdd(rtcs.sparse_dd()),
      KRdb(rtcs.sparse_db()),
      KRbb(rtcs.sparse_bb()),
      T(nullptr, Index{0}),
      Td(nullptr, Index{0}),
      Tb(nullptr, Index{0}),
      Qd(nullptr, Index{0}),
      Qb(nullptr, Index{0}),
      C(nullptr, Index{0}),
      Cd(nullptr, Index{0}),
      Cb(nullptr, Index{0}),
      QI_load(tmm.nodes().qi_vector),
      QS_load(tmm.nodes().qs_vector),
      QA_load(tmm.nodes().qa_vector),
      QE_load(tmm.nodes().qe_vector),
      QR_load(tmm.nodes().qr_vector),
      _solver_type(type) {
    _settings.solver_type = type;
}

void Solver::set_settings(const Settings& settings) {
    Settings replacement = settings;
    replacement.solver_type = _solver_type;
    check_settings_change(_settings, replacement,
                          resolve_context(_solver_type, tmm), _initialized);
    _settings = std::move(replacement);
}

void Solver::set(std::string_view name, const SettingValue& value) {
    Settings replacement = _settings;
    replacement.set(name, value);
    set_settings(replacement);
}

void Solver::unset(std::string_view name) {
    Settings replacement = _settings;
    replacement.unset(name);
    set_settings(replacement);
}

void Solver::set_retracer(std::shared_ptr<Retracer> retracer) {
    if (retracer != nullptr) {
        if (_solver_type == SolverType::JACOBIAN_PROPAGATION) {
            throw std::invalid_argument(std::format(
                "{}: a retracer cannot be attached; the sensitivities do not "
                "include radiative couplings that change with the "
                "temperatures",
                name()));
        }
        if (_initialized && _resolved.fixed_couplings) {
            throw std::invalid_argument(std::format(
                "{}: a retracer changes the radiative couplings during the "
                "solve, which fixed_couplings = true forbids",
                name()));
        }
    }
    _retracer = std::move(retracer);
}

ResolvedSettings Solver::resolved_settings() const {
    return resolve(_settings, resolve_context(_solver_type, tmm));
}

Solver::FormulaExecutionGuard::FormulaExecutionGuard(Solver& solver)
    : _solver(solver) {
    _solver.prepare_formulas_for_execution();
    // Last, because nothing undoes it when the constructor throws.
    _solver.ltcs.enter_solve();
    _solver.rtcs.enter_solve();
    _solver.tnw.one_way_couplings().enter_solve();
    _solver.tnw.nodes().enter_solve();
}

Solver::FormulaExecutionGuard::~FormulaExecutionGuard() {
    _solver.ltcs.leave_solve();
    _solver.rtcs.leave_solve();
    _solver.tnw.one_way_couplings().leave_solve();
    _solver.tnw.nodes().leave_solve();
    _solver.release_formulas_after_execution();
}

void Solver::initialize_common(bool log_warnings) {
    SPDLOG_LOGGER_DEBUG(pycanha::get_logger(), "{} initializing...", name());

    // Nodes appended since the last coupling access have not grown the
    // matrices yet.
    tnw.synchronize_structure();
    _resolved = resolve(_settings, resolve_context(_solver_type, tmm));
    if (_retracer != nullptr && _resolved.fixed_couplings) {
        throw std::invalid_argument(std::format(
            "{}: a retracer changes the radiative couplings during the solve, "
            "which fixed_couplings = true forbids",
            name()));
    }
    if (_resolved.fixed_couplings) {
        refuse_following_formulas();
    }
    if (log_warnings) {
        if (!_resolved.not_applied.empty()) {
            warn("settings not applied: " +
                 describe_not_applied(_resolved.not_applied));
        }
        for (const auto& warning : _resolved.warnings) {
            warn(warning);
        }
    }
    _initialized_status = tmm.status();

    ltcs.compress();
    rtcs.compress();

    OneWayCouplings& one_way = tnw.one_way_couplings();
    _one_way = one_way.get_num_diffusive_couplings() != 0
                   ? one_way.solver_matrices()
                   : OneWayMatrices{};

    auto& nodes = tmm.nodes();
    N = nodes.num_nodes();
    nd = KLdd.cols();
    nb = KLdb.cols();

    dTd = VectorXd::Zero(nd);
    Td_solver = VectorXd::Zero(nd);
    Q = VectorXd::Zero(N);
    // Here, so that estimate_memory() counts them.
    size_relaxation();
    // A new network has no factors yet.
    _reuse_cubes.resize(_resolved.reuse_factors ? nd : 0);
    _reuse_has_cubes = false;
    size_reuse_conductances();
    _reuse_iterated = false;
    _reuse_previous_change = 0.0;

    new (&T) WrappVectorXd(nodes.T_vector.data(), N);
    new (&Td) WrappVectorXd(nodes.T_vector.data(), nd);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    new (&Tb) WrappVectorXd(nodes.T_vector.data() + nd, nb);
    new (&C) WrappVectorXd(nodes.C_vector.data(), N);
    new (&Cd) WrappVectorXd(nodes.C_vector.data(), nd);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    new (&Cb) WrappVectorXd(nodes.C_vector.data() + nd, nb);
    new (&Qd) WrappVectorXd(Q.data(), nd);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    new (&Qb) WrappVectorXd(Q.data() + nd, nb);

    if (log_warnings) {
        run_audit();
    }
}

void Solver::run_audit() {
    PYCANHA_PROFILE_SCOPE("Network audit");
    _audit = detail::audit_network(
        {.conductive = &KLdd,
         .conductive_boundary = &KLdb,
         .radiative = &KRdd,
         .radiative_boundary = &KRdb,
         .one_way = &_one_way},
        tmm.nodes(), std::span<const double>(Cd.data(), to_sizet(nd)),
        detail::AuditEdges::PATTERN);
    for (const auto& message :
         _audit.warnings(_solver_type == SolverType::STEADY_STATE)) {
        warn(message);
    }
}

std::string Solver::singular_network_cause() const {
    const NetworkAudit now = detail::audit_network(
        {.conductive = &KLdd,
         .conductive_boundary = &KLdb,
         .radiative = &KRdd,
         .radiative_boundary = &KRdb,
         .one_way = &_one_way},
        tmm.nodes(), std::span<const double>(Cd.data(), to_sizet(nd)),
        detail::AuditEdges::NONZERO);
    return now.singular_cause(_solver_type == SolverType::STEADY_STATE);
}

std::string Solver::zero_coupling_cause() const {
    const auto holds_zero = [](const SpMatRow& matrix) {
        const std::span<const double> values(matrix.valuePtr(),
                                             to_sizet(matrix.nonZeros()));
        return std::ranges::find(values, 0.0) != values.end();
    };
    const bool zero = holds_zero(KLdd) || holds_zero(KLdb) ||
                      holds_zero(KRdd) || holds_zero(KRdb) ||
                      holds_zero(_one_way.domain) ||
                      holds_zero(_one_way.boundary);
    return zero ? singular_network_cause() : std::string{};
}

void Solver::refresh_live_settings() {
    check_model_unchanged();
    // The INIT fields cannot have changed while the solver is initialised,
    // so resolving again only picks up the LIVE ones.
    _resolved = resolve(_settings, resolve_context(_solver_type, tmm));
}

void Solver::check_model_unchanged(std::string_view callback) const {
    const StructureVersions& before = _initialized_status.structure;
    const StructureVersions now = tmm.structure_versions();
    if (now == before) {
        return;
    }
    std::string message = std::string(name()) + ": the model's " +
                          describe_changes(before, now) + " changed ";
    if (callback.empty()) {
        message += "after initialize()";
    } else {
        message += "in the ";
        message += callback;
        message += " callback";
    }
    message += "; call initialize() again";
    throw ModelChangedError(message);
}

bool Solver::is_initialized() const noexcept {
    return _initialized && fits_model() &&
           (_retracer == nullptr || _retracer->is_initialized());
}

// What solve() refuses: check_model_unchanged() and
// prepare_formulas_for_execution().
bool Solver::fits_model() const noexcept {
    return tmm.structure_versions() == _initialized_status.structure &&
           tmm.formulas().is_compiled_current();
}

void Solver::apply_formulas() {
    {
        const ScopeTimer timer(_report.callback_time);
        const pycanha::detail::ThreadCountScope formula_threads(
            _resolved.threads);
        const ActiveSolverCallbackScope active_solver_scope(tmm, *this);
        _tmm_shptr->internal_callback_solver_loop();
    }
    // A callable formula can change the model.
    check_model_unchanged("solver loop");
}

void Solver::callback_transient_time_change() {
    PYCANHA_PROFILE_SCOPE("Callback Time Change");
    if (_retracer != nullptr) {
        _retracer->update();
    }
    {
        const ScopeTimer timer(_report.callback_time);
        // Formulas applied here use the solver's thread count.
        const pycanha::detail::ThreadCountScope formula_threads(
            _resolved.threads);
        const ActiveSolverCallbackScope active_solver_scope(tmm, *this);
        _tmm_shptr->callback_transient_time_change();
    }
    check_model_unchanged("time change");
}

void Solver::callback_solver_loop() {
    PYCANHA_PROFILE_SCOPE("Callback Solver Loop");
    if (_retracer != nullptr) {
        _retracer->update();
    }
    {
        const ScopeTimer timer(_report.callback_time);
        // Formulas applied here use the solver's thread count.
        const pycanha::detail::ThreadCountScope formula_threads(
            _resolved.threads);
        const ActiveSolverCallbackScope active_solver_scope(tmm, *this);
        _tmm_shptr->callback_solver_loop();
    }
    check_model_unchanged("solver loop");
}

void Solver::callback_transient_after_timestep() {
    PYCANHA_PROFILE_SCOPE("Callback Timestep");
    if (_retracer != nullptr) {
        _retracer->update();
    }
    {
        const ScopeTimer timer(_report.callback_time);
        // Formulas applied here use the solver's thread count.
        const pycanha::detail::ThreadCountScope formula_threads(
            _resolved.threads);
        const ActiveSolverCallbackScope active_solver_scope(tmm, *this);
        _tmm_shptr->callback_transient_after_timestep();
    }
    check_model_unchanged("after time step");
}

std::string Solver::following_formulas() const {
    static constexpr std::array<EntityType, 4> followed{
        EntityType::gl, EntityType::gr, EntityType::gf, EntityType::c};
    const auto [count, example] =
        tmm.formulas().temperature_formulas_on(followed);
    if (count == 0U || !example.has_value()) {
        return {};
    }
    return std::format(
        "{} formulas of the node temperatures set couplings or capacities "
        "(one is {})",
        count, example->string_representation());
}

void Solver::refuse_following_formulas() const {
    if (const std::string found = following_formulas(); !found.empty()) {
        throw std::invalid_argument(std::format(
            "{}: {}, which fixed_couplings = true forbids", name(), found));
    }
}
void Solver::compile_formulas() { tmm.formulas().compile_formulas(); }

void Solver::prepare_formulas_for_execution() {
    // A formula added since initialize() is checked here.
    if (_resolved.fixed_couplings) {
        refuse_following_formulas();
    }
    tmm.parameters().reset_table_ranges();
    if (!tmm.formulas().is_compiled_current()) {
        throw ModelChangedError(std::format(
            "{}: the formulas changed after initialize() in a way that "
            "cannot be edited in place (a formula moved, a parameter added or "
            "removed, or a formula added whose target or inputs do not "
            "exist); a solve never compiles them: call initialize() again",
            name()));
    }
    // Before the lock: a heater refused here leaves the parameters free.
    tmm.heaters().begin_solve(tmm, _solver_type == SolverType::STEADY_STATE);
    tmm.formulas().lock_parameters_for_execution();
}

void Solver::release_formulas_after_execution() noexcept {
    tmm.formulas().unlock_parameters();
    try {
        report_table_ranges();
    } catch (const std::exception& exception) {
        log_noexcept(spdlog::level::err,
                     std::string("Out-of-range tables not reported: ") +
                         exception.what());
    }
}

// One WARN per solve for every table queried outside its range and held at
// its end value; extrapolating tables never report.
void Solver::report_table_ranges() {
    const auto ranges = tmm.parameters().table_ranges();
    if (ranges.empty()) {
        return;
    }
    std::string message = "tables queried outside their range, end value held:";
    for (const auto& range : ranges) {
        message += std::format(
            " {} first at time {} with argument {}, arguments {} to {} "
            "(table range {} to {});",
            range.table, range.first_time, range.first_argument,
            range.min_argument, range.max_argument, range.x_min, range.x_max);
    }
    message.pop_back();
    warn(message);
}

std::int64_t Solver::common_bytes() const noexcept {
    std::int64_t bytes =
        detail::bytes_of(dTd) + detail::bytes_of(Td_solver) +
        detail::bytes_of(Q) + detail::bytes_of(_relaxation_previous) +
        detail::bytes_of(_relaxation_difference) +
        detail::bytes_of(_reuse_cubes) + _reuse_conductances.bytes();
    if (has_one_way()) {
        // The matrices and a pointer to the stored value of each entry.
        const auto entries = static_cast<std::int64_t>(
            _one_way.domain.nonZeros() + _one_way.boundary.nonZeros());
        bytes += detail::bytes_of(_one_way.domain) +
                 detail::bytes_of(_one_way.boundary) +
                 (entries * static_cast<std::int64_t>(sizeof(double*)));
    }
    return bytes;
}

void Solver::sum_loads() {
    // Q keeps its storage (Qd and Qb map into it): it is sized N once, and
    // every assignment below has that size. The first dense load is copied
    // rather than added to zeros, so one dense load costs one pass over the
    // nodes, as zeroing Q alone does.
    Q.resize(N);
    bool written = false;
    for (const auto* load :
         {&QI_load, &QS_load, &QA_load, &QE_load, &QR_load}) {
        // A load is either empty or holds one value per node.
        if (!std::cmp_equal(load->size(), N)) {
            continue;
        }
        const Eigen::Map<const VectorXd> values(load->data(), N);
        if (written) {
            Q += values;
        } else {
            Q = values;
            written = true;
        }
    }
    if (!written) {
        Q.setZero();
    }
    if (_retracer != nullptr) {
        const std::span<const double> internal = _retracer->internal_load();
        if (std::cmp_equal(internal.size(), N)) {
            Q += Eigen::Map<const VectorXd>(internal.data(), N);
        }
    }
}

void Solver::mark_prepared() {
    _prepared = true;
    _prepared_settings = _settings;
}

bool Solver::preparation_matches() const {
    return _prepared &&
           tmm.structure_versions() == _initialized_status.structure &&
           changed_init_fields(_prepared_settings, _settings,
                               resolve_context(_solver_type, tmm))
               .empty();
}

void Solver::warn(const std::string& message) {
    SPDLOG_LOGGER_WARN(get_logger(), "{}: {}", name(), message);
    _report.warnings.push_back(message);
}

void Solver::begin_initialize_report() {
    _converged = false;
    _report = SolverReport{};
    _report.solver = std::string(name());
}

void Solver::end_initialize_report(Clock::time_point start) {
    _report.initialize_time = seconds_since(start);
    _initialize_warnings = _report.warnings;
}

void Solver::begin_solve_report() {
    _converged = false;
    _lost_iterations = 0;
    SolverReport fresh;
    fresh.solver = std::string(name());
    fresh.status = SolveStatus::FAILED;
    fresh.initialize_time = _report.initialize_time;
    fresh.warnings = _initialize_warnings;
    _report = std::move(fresh);
    if (const std::size_t aside = tnw.traced_aside();
        _retracer == nullptr && aside > 0U) {
        warn(std::format(
            "{} couplings of the last radiative trace are left out: the "
            "network builder had coupled their nodes across a blanket, and "
            "only the RadiativeRetracer that traced them adds them; attach it "
            "to the solver",
            aside));
    }
}

void Solver::record_linear_solve(Clock::time_point start, bool factorized) {
    _report.linear_time += seconds_since(start);
    ++_report.solves;
    if (factorized) {
        ++_report.factorizations;
    }
}

void Solver::record_steady_iterations(int iterations, bool converged) {
    _report.iterations = iterations;
    _report.max_step_iterations = iterations;
    _report.max_dT = max_dT;
    record_reuse_error();
    if (!converged) {
        record_nonconverged(0, 0.0, iterations);
    }
}

void Solver::record_step_iterations(int step, double time, int iterations,
                                    bool converged) {
    ++_report.steps;
    _report.iterations += iterations;
    _report.max_step_iterations =
        std::max(_report.max_step_iterations, iterations);
    _report.max_dT = max_dT;
    record_reuse_error();
    if (!converged) {
        // The report counts time steps from 1.
        record_nonconverged(step + 1, time, iterations);
    }
}

// The iteration on old factors stops at a relative residual of
// reuse_tolerance, which stays in the last change of each loop.
void Solver::record_reuse_error() noexcept {
    if (_resolved.reuse_factors) {
        _report.reuse_error =
            std::max(_report.reuse_error, _resolved.reuse_tolerance * max_dT);
    }
}

void Solver::record_nonconverged(int step, double time, int iterations) {
    Index max_index = 0;
    const double change = detail::largest_magnitude(dTd, &max_index);
    const auto node = tmm.nodes().get_node_num_sm_from_idx(max_index);
    const std::string label = tmm.nodes().node_label_from_idx(max_index);
    NonConvergedStep entry{.step = step,
                           .time = time,
                           .iterations = iterations,
                           .max_dT = change,
                           .node = node.has_value() ? node->first : -1};
    if (node.has_value() && (node->second != ROOT_SUBMODEL)) {
        entry.submodel = node->second;
        entry.submodel_name = tmm.nodes().submodel_name(node->second);
    }
    ++_report.nonconverged_steps;
    if (_report.nonconverged.size() < SolverReport::max_listed_steps) {
        _report.nonconverged.push_back(entry);
    }
    if (_report.nonconverged_steps > 1) {
        return;
    }
    if (_solver_type == SolverType::STEADY_STATE) {
        warn(
            std::format("did not converge after {} iterations: max. dT = "
                        "{:.3g} K at node {}",
                        iterations, entry.max_dT, label));
    } else {
        warn(
            std::format("time step {} (t = {} s) did not converge after {} "
                        "iterations: max. dT = {:.3g} K at node {}. Later "
                        "non-converged steps are only counted; see report()",
                        step, time, iterations, entry.max_dT, label));
    }
}

void Solver::finish_solve_report(Clock::time_point start, bool failed) {
    if (failed) {
        _report.status = SolveStatus::FAILED;
    } else {
        _report.status = _report.nonconverged_steps == 0
                             ? SolveStatus::CONVERGED
                             : SolveStatus::NOT_CONVERGED;
    }
    if (_report.steps > 0 && _report.nonconverged_steps > 0) {
        warn(std::format("{} of {} time steps did not converge; see report()",
                         _report.nonconverged_steps, _report.steps));
    }
    _converged = _report.status == SolveStatus::CONVERGED;
    _report.solve_time = seconds_since(start);
    _report.memory = memory_now();
}

std::string_view Solver::auto_reason(std::string_view name) const {
    const auto found = std::ranges::find(_auto_values, name, &AutoValue::name);
    if (found == _auto_values.end() || _settings.get(name) != found->value) {
        return {};
    }
    return found->reason;
}

Origin Solver::origin(std::string_view name) const {
    const Origin settings_origin =
        explain_settings(_settings, resolve_context(_solver_type, tmm))
            .resolved.origin(name);
    if (settings_origin == Origin::USER && !auto_reason(name).empty()) {
        return Origin::AUTO_CONFIGURE;
    }
    return settings_origin;
}

std::string Solver::explain() const {
    const SettingsExplanation explanation =
        explain_settings(_settings, resolve_context(_solver_type, tmm));
    const ResolvedSettings& resolved = explanation.resolved;
    std::string text = std::format("{} settings", name());
    for (const FieldExplanation& field : explanation.fields) {
        std::string reason;
        const std::string_view chosen = auto_reason(field.name);
        if (field.origin == Origin::USER && !chosen.empty()) {
            reason = std::format("auto_configure: {}", chosen);
        } else if (field.origin == Origin::USER) {
            reason = field.reason.empty() ? "set" : "set, " + field.reason;
        } else {
            reason = field.reason.empty() ? "default" : field.reason;
        }
        text += explain_line(field.name, field.value_text, reason);
    }
    // No factorization with iteration_method = ESATAN.
    if (resolved.backend == Backend::PARDISO && resolved.applies("backend")) {
        const bool symmetric =
            resolved.factorization == Factorization::CHOLESKY;
        text += std::format("\nPARDISO matrix type {}, iparm (zero-based)",
                            detail::pardiso_matrix_type(symmetric));
        for (const detail::IparmEntry& entry :
             detail::pardiso_iparm(resolved, symmetric)) {
            text += explain_line(std::format("iparm[{}]", entry.index),
                                 std::format("{}", entry.value), entry.meaning);
        }
    }
    if (!resolved.not_applied.empty()) {
        text += std::format("\nSet but not applied to {}", name());
        for (const NotApplied& ignored : resolved.not_applied) {
            text += explain_line(ignored.name, "", ignored.reason);
        }
    }
    for (const std::string& warning : resolved.warnings) {
        text += std::format("\nWarning: {}", warning);
    }
    for (const std::string& contradiction : explanation.contradictions) {
        text += std::format("\nError: {}", contradiction);
    }
    return text;
}

SolverMemory Solver::estimate_memory_quietly() {
    if (!_initialized && !preparation_matches()) {
        prepare(/*log_warnings=*/false);
        if (!_prepared) {
            throw std::runtime_error(std::format(
                "{}: the analysis of the matrix failed; see the log", name()));
        }
    }
    return memory_now();
}

SolverMemory Solver::estimate_memory() {
    const SolverMemory memory = estimate_memory_quietly();
    SPDLOG_LOGGER_INFO(get_logger(), "{} memory estimate: {}", name(),
                       memory.to_string());
    return memory;
}

Settings Solver::auto_configure(std::string_view max_memory) {
    return auto_configure(parse_memory_size(max_memory));
}

Settings Solver::auto_configure(std::optional<std::int64_t> max_memory) {
    if (_initialized) {
        throw std::runtime_error(std::format(
            "{}: auto_configure() changes settings that initialize() reads; "
            "call deinitialize() first",
            name()));
    }
    if (max_memory.has_value() && *max_memory <= 0) {
        throw std::invalid_argument("max_memory must be positive");
    }
    // Nodes appended since the last coupling access have not grown the
    // matrices yet.
    tnw.synchronize_structure();
    const std::vector<detail::AutoCandidate> candidates =
        detail::auto_candidates(
            _solver_type,
            {.mkl = MKL_ENABLED, .accelerate = accelerate_available()},
            detail::network_shape(KLdd, KRdd));

    Settings base = _settings;
    detail::clear_auto_fields(base);
    const auto settings_for = [&base](const detail::AutoCandidate& candidate) {
        Settings settings = base;
        for (const detail::AutoField& field : candidate.fields) {
            settings.set(field.name, field.value);
        }
        return settings;
    };

    std::size_t chosen = 0;
    bool fits = true;
    std::int64_t smallest = std::numeric_limits<std::int64_t>::max();
    if (max_memory.has_value()) {
        fits = false;
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            set_settings(settings_for(candidates[index]));
            const std::int64_t total = estimate_memory_quietly().total();
            if (total <= *max_memory) {
                chosen = index;
                fits = true;
                break;
            }
            if (total < smallest) {
                smallest = total;
                chosen = index;
            }
        }
    }
    set_settings(settings_for(candidates.at(chosen)));

    _auto_values.clear();
    std::ranges::transform(candidates.at(chosen).fields,
                           std::back_inserter(_auto_values),
                           [](const detail::AutoField& field) {
                               return AutoValue{.name = std::string(field.name),
                                                .value = field.value,
                                                .reason = field.reason};
                           });
    if (!fits) {
        SPDLOG_LOGGER_WARN(
            get_logger(),
            "{}: no configuration fits max_memory = {}; auto_configure() "
            "chose the smallest, which needs {}",
            name(), format_bytes(*max_memory), format_bytes(smallest));
    }
    const ResolvedSettings resolved = resolved_settings();
    SPDLOG_LOGGER_INFO(get_logger(), "{} auto_configure(): {}", name(),
                       detail::describe(resolved, resolved.factorization ==
                                                      Factorization::CHOLESKY));
    return settings();
}

void Solver::begin_retracer() {
    if (_retracer != nullptr) {
        _retracer->begin_solve();
    }
}

bool Solver::retracer_accepts() const {
    return _retracer == nullptr ||
           _retracer->accepts_convergence(_resolved.tolerance);
}

void Solver::record_retracer() {
    if (_retracer == nullptr) {
        return;
    }
    const RetracerCounters counters = _retracer->counters();
    _report.retraces = counters.retraces;
    _report.overflow_couplings = counters.overflow_couplings;
    _report.overflow_share = counters.overflow_share;
}

void Solver::end_retracer() {
    if (_retracer == nullptr || !_retracer->end_solve()) {
        return;
    }
    deinitialize();
    SPDLOG_LOGGER_INFO(get_logger(),
                       "{}: the retracer added radiative couplings to the "
                       "model; initialize the retracer and the solver again "
                       "before the next solve()",
                       name());
}

bool Solver::has_radiation() const noexcept {
    return KRdd.nonZeros() != 0 || KRdb.nonZeros() != 0;
}

void Solver::warn_if_cpus_busy(int threads) const {
    if (threads <= 1) {
        return;
    }
    const std::optional<double> busy = pycanha::other_busy_cpus();
    if (!busy.has_value()) {
        return;
    }
    const int logical = pycanha::logical_cpus();
    // Half a CPU of margin for the measurement's noise.
    constexpr double margin = 0.5;
    if (static_cast<double>(threads) <=
        static_cast<double>(logical) - *busy + margin) {
        return;
    }
    // Logged only, not kept in the report: it describes the machine at this
    // moment, not the run.
    SPDLOG_LOGGER_WARN(
        get_logger(),
        "{}: {} threads for the factorizations, but other processes keep "
        "about {:.0f} of the {} logical CPUs busy. Threads that wait for a "
        "CPU can make each factorization many times slower: set threads to "
        "the CPUs left free, or to 1.",
        name(), threads, *busy, logical);
}

void Solver::begin_reuse_loop() noexcept { _reuse_previous_change = 0.0; }

void Solver::discard_drifted_factors(detail::LinearizedNetwork& network) {
    if (!_resolved.reuse_factors || !_reuse_has_cubes || !has_radiation()) {
        return;
    }
    // |T^3 - Tf^3| > drift Tf^3 on some node with capacity: written without
    // a division, so a node factorized at 0 K counts as moved. A node
    // without capacity follows its neighbours within each step, and in a
    // Crank-Nicolson step it may swing far between steps: watched, it would
    // renew the factors at every step for no gain in the iterations.
    const bool drifted = ((Cd.array() > 0.0) &&
                          ((Td.array().cube() - _reuse_cubes.array()).abs() >
                           reuse_drift * _reuse_cubes.array()))
                             .any();
    if (drifted) {
        network.discard_factors();
        _reuse_has_cubes = false;
    }
}

void Solver::discard_weakened_factors(detail::LinearizedNetwork& network) {
    if (_resolved.reuse_factors &&
        weakest_conductance(_reuse_conductances) < reuse_weakening) {
        network.discard_factors();
        _reuse_has_cubes = false;
    }
}

std::int64_t detail::FactoredConductances::bytes() const noexcept {
    return std::accumulate(
        couplings.begin(), couplings.end(), bytes_of(capacities),
        [](std::int64_t bytes, const Part& part) {
            return bytes + bytes_of(part.starts) + bytes_of(part.columns) +
                   bytes_of(part.values);
        });
}

namespace {

// The stored entries of a compressed matrix.
struct Entries {
    explicit Entries(const SpMatRow& matrix) {
        if (matrix.nonZeros() == 0) {
            return;
        }
        starts = {matrix.outerIndexPtr(), to_sizet(matrix.outerSize()) + 1};
        columns = {matrix.innerIndexPtr(), to_sizet(matrix.nonZeros())};
        values = {matrix.valuePtr(), columns.size()};
    }

    // Where row `row` begins, and the one before it ends.
    [[nodiscard]] std::size_t begin(std::size_t row) const {
        return row < starts.size() ? to_sizet(starts[row]) : 0;
    }

    std::span<const int> starts;
    std::span<const int> columns;
    std::span<const double> values;
};

}  // namespace

const VectorXd& Solver::capacity_per_step() const noexcept {
    static const VectorXd none;
    return none;
}

std::array<const SpMatRow*, 4> Solver::coupling_matrices() const noexcept {
    return {&KLdd, &KLdb, &_one_way.domain, &_one_way.boundary};
}

void Solver::size_reuse_conductances() {
    _reuse_conductances = {};
    if (_resolved.reuse_factors) {
        keep_conductances(_reuse_conductances);
    }
}

void Solver::keep_conductances(detail::FactoredConductances& kept) const {
    // Far below the rounding of the node it leads to.
    constexpr double rounding = 1.0e-15;
    kept.capacities = capacity_per_step();
    double largest =
        kept.capacities.size() > 0 ? kept.capacities.maxCoeff() : 0.0;
    const auto matrices = coupling_matrices();
    for (std::size_t k = 0; k < matrices.size(); ++k) {
        const Entries entries(*matrices.at(k));
        auto& part = kept.couplings.at(k);
        part.starts.assign(entries.starts.begin(), entries.starts.end());
        part.columns.assign(entries.columns.begin(), entries.columns.end());
        part.values.assign(entries.values.begin(), entries.values.end());
        largest = std::accumulate(
            entries.values.begin(), entries.values.end(), largest,
            [](double most, double value) { return std::max(most, value); });
    }
    kept.negligible = rounding * largest;
}

double Solver::weakest_conductance(
    const detail::FactoredConductances& kept) const {
    double weakest = 1.0;
    // Without a division: most conductances are what they were.
    const auto compare = [&weakest, &kept](double value, double factored) {
        if (value < weakest * factored && factored > kept.negligible) {
            weakest = std::max(value / factored, 0.0);
        }
    };
    const auto matrices = coupling_matrices();
    for (std::size_t k = 0; k < matrices.size(); ++k) {
        // The factors may be of a model with other couplings between the
        // same nodes: each entry against the one of its row and column.
        const Entries entries(*matrices.at(k));
        const auto& part = kept.couplings.at(k);
        for (std::size_t row = 0; row + 1 < part.starts.size(); ++row) {
            std::size_t entry = entries.begin(row);
            const std::size_t end = entries.begin(row + 1);
            for (auto at = to_sizet(part.starts[row]);
                 at < to_sizet(part.starts[row + 1]); ++at) {
                while (entry < end &&
                       entries.columns[entry] < part.columns[at]) {
                    ++entry;
                }
                const bool found =
                    entry < end && entries.columns[entry] == part.columns[at];
                compare(found ? entries.values[entry] : 0.0, part.values[at]);
            }
        }
    }
    const VectorXd& capacities = capacity_per_step();
    if (capacities.size() == kept.capacities.size()) {
        for (Index node = 0; node < capacities.size(); ++node) {
            compare(capacities(node), kept.capacities(node));
        }
    }
    return weakest;
}

void Solver::record_reuse_solve(bool factorized, bool iterated) {
    if (!_resolved.reuse_factors) {
        return;
    }
    _reuse_iterated = iterated;
    if (factorized) {
        _reuse_cubes = Td.array().cube();
        _reuse_has_cubes = true;
        keep_conductances(_reuse_conductances);
    }
}

void Solver::discard_slow_factors(detail::LinearizedNetwork& network) {
    if (!_resolved.reuse_factors) {
        return;
    }
    if (_reuse_iterated && _reuse_previous_change > 0.0 &&
        max_dT > reuse_contraction * _reuse_previous_change) {
        network.discard_factors();
        _reuse_has_cubes = false;
    }
    _reuse_previous_change = max_dT;
}

bool Solver::temperature_convergence_check() {
    PYCANHA_PROFILE_SCOPE("Convergence Check");
    dTd = Td_solver - Td;
    max_dT = detail::largest_magnitude(dTd);
    return max_dT < _resolved.tolerance;
}

bool Solver::only_lost_nodes_change() {
    if (std::isfinite(max_dT)) {
        _lost_iterations = 0;
        return false;
    }
    // A load that was not a number in one iteration alone spoils its change
    // and the next one: in a linear network the third is finite again.
    constexpr int lost_for_good = 3;
    _lost_iterations = std::min(_lost_iterations + 1, lost_for_good);
    return _lost_iterations == lost_for_good &&
           dTd.array().isFinite().select(dTd.array().abs(), 0.0).maxCoeff() <
               _resolved.tolerance;
}

void Solver::size_relaxation() {
    const Index size =
        _resolved.relaxation_mode == RelaxationMode::ADAPTIVE ? nd : 0;
    _relaxation_previous.resize(size);
    _relaxation_difference.resize(size);
}

void Solver::begin_relaxation() {
    // relaxation_mode is LIVE: it may have changed since initialize().
    size_relaxation();
    begin_relaxation_loop();
}

void Solver::begin_relaxation_loop() noexcept {
    _relaxation_has_previous = false;
    _relaxation_applied = 1.0;
}

double Solver::relaxation_factor(bool whole) {
    // Below it the iteration would barely move: a loop whose factor of the
    // error is -100 still converges with it.
    constexpr double smallest_adaptive = 0.01;
    // An undamped loop whose change shrinks four times or more per iteration
    // stays undamped: the T^4 linearisation alone converges quadratically,
    // with a last change a small negative fraction of the one before, which
    // Aitken would read as an oscillation and damp (measured: up to 12 % more
    // iterations in transients of constant couplings). A loop already damped
    // keeps refining its factor.
    constexpr double fast_contraction = 0.25;
    double factor = _resolved.relaxation;
    if (_resolved.relaxation_mode == RelaxationMode::ADAPTIVE) {
        if (_relaxation_has_previous) {
            factor = _relaxation_applied;
            // Aitken, with r the change of each iteration and w_{k-1} the
            // factor the previous iteration applied:
            //   w_k = -w_{k-1} r_{k-1}.(r_k - r_{k-1}) / |r_k - r_{k-1}|^2
            const double previous_norm = _relaxation_previous.squaredNorm();
            const double contraction =
                previous_norm > 0.0
                    ? dTd.dot(_relaxation_previous) / previous_norm
                    : 0.0;
            const bool damped = _relaxation_applied < 1.0;
            _relaxation_difference = dTd - _relaxation_previous;
            const double denominator = _relaxation_difference.squaredNorm();
            if ((damped || std::abs(contraction) >= fast_contraction) &&
                denominator > 0.0) {
                const double estimate =
                    -_relaxation_applied *
                    _relaxation_previous.dot(_relaxation_difference) /
                    denominator;
                if (std::isfinite(estimate)) {
                    factor = std::clamp(estimate, smallest_adaptive, 1.0);
                }
            }
        }
        _relaxation_previous = dTd;
        _relaxation_has_previous = true;
    }
    if (whole) {
        _relaxation_applied = 1.0;
        return 1.0;
    }
    _relaxation_applied = factor;
    _report.min_relaxation = std::min(_report.min_relaxation, factor);
    _report.last_relaxation = factor;
    return factor;
}

}  // namespace pycanha::solvers
