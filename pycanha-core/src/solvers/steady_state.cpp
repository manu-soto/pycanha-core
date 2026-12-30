#include "pycanha-core/solvers/steady_state.hpp"

#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <Eigen/LU>
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "corrected_solver.hpp"
#include "energy_balance.hpp"
#include "factorizer.hpp"
#include "formula_tangent.hpp"
#include "heater_tangent.hpp"
#include "largest_change.hpp"
#include "linearized_network.hpp"
#include "memory.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/retracer.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "pycanha-core/utils/profiling.hpp"

namespace pycanha::solvers::steady {

namespace {

// The energy balance of the diffusive nodes at temperatures td, tb and loads
// qd.
[[nodiscard]] detail::EnergyBalance network_balance(
    const SpMatRow& conductive, const SpMatRow& conductive_boundary,
    const SpMatRow& radiative, const SpMatRow& radiative_boundary,
    const OneWayMatrices& one_way, double stefan_boltzmann,
    const Eigen::Ref<const VectorXd>& td, const Eigen::Ref<const VectorXd>& tb,
    const Eigen::Ref<const VectorXd>& qd) {
    return detail::energy_balance({.conductive = &conductive,
                                   .conductive_boundary = &conductive_boundary,
                                   .radiative = &radiative,
                                   .radiative_boundary = &radiative_boundary,
                                   .one_way = &one_way,
                                   .stefan_boltzmann = stefan_boltzmann},
                                  td, tb, qd);
}

// Whether the integral of a PID goes on moving at this `error`: not inside its
// dead band, nor at the limit of the power that the error pushes it to.
[[nodiscard]] bool integral_moves(const PidHeater& pid,
                                  const HeaterStatus& status, double error) {
    const double push = pid.integral_gain * error;
    if (push == 0.0 || std::abs(error) < pid.dead_band) {
        return false;
    }
    const double power =
        status.proportional + status.integral + status.derivative;
    // The integral that meets a limit comes from a subtraction.
    const double rounding =
        1.0e-9 * (std::abs(status.proportional) + std::abs(status.integral) +
                  std::abs(status.derivative));
    const double lower = pid.allow_cooling ? -pid.max_power : 0.0;
    return push > 0.0 ? power < pid.max_power - rounding
                      : power > lower + rounding;
}

using SparseRowMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;

// The couplings of `overflow` (upper triangle by internal node index) between
// a diffusive node (rows) and a boundary one (columns).
[[nodiscard]] SparseRowMatrix overflow_boundary(const SparseRowMatrix& overflow,
                                                Index nd, Index nb) {
    std::vector<Eigen::Triplet<double>> entries;
    for (Index row = 0; row < nd; ++row) {
        for (SparseRowMatrix::InnerIterator it(overflow, row); it; ++it) {
            if (it.col() >= nd) {
                entries.emplace_back(it.row(), it.col() - nd, it.value());
            }
        }
    }
    SparseRowMatrix boundary(nd, nb);
    boundary.setFromTriplets(entries.begin(), entries.end());
    return boundary;
}

// d(load)/dT of the diffusive nodes, at temperatures td, for the load
// sigma G (Tj^4 - Ti^4) of each of those couplings.
[[nodiscard]] SparseRowMatrix overflow_tangent(
    const SparseRowMatrix& overflow, const Eigen::Ref<const VectorXd>& td,
    double sigma) {
    const Index nd = td.size();
    const VectorXd slope = (4.0 * sigma) * td.array().cube();
    std::vector<Eigen::Triplet<double>> entries;
    for (Index row = 0; row < nd; ++row) {
        for (SparseRowMatrix::InnerIterator it(overflow, row); it; ++it) {
            entries.emplace_back(it.row(), it.row(), -it.value() * slope(row));
            if (it.col() < nd) {
                const double other = it.value() * slope(it.col());
                entries.emplace_back(it.row(), it.col(), other);
                entries.emplace_back(it.col(), it.col(), -other);
                entries.emplace_back(it.col(), it.row(),
                                     it.value() * slope(row));
            }
        }
    }
    SparseRowMatrix tangent(nd, nd);
    tangent.setFromTriplets(entries.begin(), entries.end());
    return tangent;
}

}  // namespace

SteadyState::SteadyState(std::shared_ptr<ThermalMathematicalModel> tmm_shptr)
    : Solver(std::move(tmm_shptr), SolverType::STEADY_STATE) {}

SteadyState::~SteadyState() = default;

void SteadyState::initialize() {
    const auto start = Clock::now();
    begin_initialize_report();
    if (preparation_matches()) {
        // estimate_memory() built the pattern and ran the analysis.
        initialize_common();
    } else {
        prepare(/*log_warnings=*/true);
        if (!_prepared) {
            return;
        }
    }
    compile_formulas();
    _network->allocate();
    if (const auto hint = _network->hint(_resolved)) {
        warn(*hint);
    }
    // A solver that builds no network (an iteration without a matrix) has
    // no factorization threads to check.
    if (_network) {
        warn_if_cpus_busy(_network->threads());
    }
    SPDLOG_LOGGER_INFO(get_logger(), "{} initializing ({})", name(),
                       detail::describe(_resolved, _symmetric));
    _prepared = false;
    _initialized = true;
    end_initialize_report(start);
}

void SteadyState::prepare(bool log_warnings) {
    release();
    _derivative_parameter_names.clear();
    // Throws before anything is built when the settings contradict.
    initialize_common(log_warnings);
    if (nd == 0) {
        // Not every library takes a matrix without rows.
        SPDLOG_LOGGER_ERROR(get_logger(),
                            "{}: the model has no diffusive node, so there is "
                            "nothing to solve.",
                            name());
        release();
        return;
    }
    _symmetric = _resolved.factorization == Factorization::CHOLESKY;
    _radiation = has_radiation();
    _network =
        detail::make_network(_resolved,
                             {.conductive = &KLdd,
                              .conductive_boundary = &KLdb,
                              .radiative = &KRdd,
                              .radiative_boundary = &KRdb,
                              .one_way = &_one_way.domain,
                              .one_way_boundary = &_one_way.boundary},
                             {.symmetric = _symmetric,
                              .radiation = _radiation,
                              .one_way = has_one_way(),
                              .skip_unchanged = true,
                              .keep_matrix = false,
                              .fixed_couplings = _resolved.fixed_couplings});

    _b = VectorXd::Zero(nd);
    _a_times_t = VectorXd::Zero(nd);
    _t_cubed_domain = VectorXd::Zero(nd);
    _t_fourth_boundary = VectorXd::Zero(nb);
    _radiation_linear_term = VectorXd::Zero(nd);

    if (!_network->analyze()) {
        SPDLOG_LOGGER_ERROR(get_logger(), "{}: analysis failed ({}).", name(),
                            _network->error_message());
        release();
        return;
    }
    mark_prepared();
}

SolverMemory SteadyState::memory_now() const {
    using detail::bytes_of;
    SolverMemory memory;
    if (_network) {
        memory.factors = _network->factor_bytes();
        memory.exact = _network->factor_bytes_exact();
        memory.matrix = _network->matrix_bytes();
    }
    memory.matrix += bytes_of(_b) + bytes_of(_a_times_t) +
                     bytes_of(_t_cubed_domain) + bytes_of(_t_fourth_boundary) +
                     bytes_of(_radiation_linear_term) + common_bytes();
    return memory;
}

void SteadyState::assemble_rhs() {
    PYCANHA_PROFILE_SCOPE("Steady state assemble rhs");
    sum_loads();

    _b = Q.head(nd);
    _b.noalias() += KLdb * Tb;
    if (has_one_way()) {
        // Heat carried in from boundary upstream nodes.
        _b.noalias() += _one_way.boundary * Tb;
    }
    if (_radiation) {
        _t_fourth_boundary =
            tnw.stefan_boltzmann() * Tb.array().square().square();
        _b.noalias() += KRdb * _t_fourth_boundary;
        _b += _radiation_linear_term;
    }
}

std::string SteadyState::singular_cause_or_hint() const {
    std::string cause = singular_network_cause();
    if (cause.empty()) {
        cause =
            "a group of diffusive nodes may have no conductive or radiative "
            "path to a boundary node";
    }
    return cause;
}

bool SteadyState::factorize_and_solve_step() {
    PYCANHA_PROFILE_SCOPE("Steady state factorize and solve");
    const auto start = Clock::now();
    const detail::SolveOutcome outcome = _network->solve(_b, Td_solver);
    SPDLOG_LOGGER_DEBUG(get_logger(), "{} iteration {}: factors {}.", name(),
                        solver_iter + 1,
                        outcome.factorized ? "computed" : "reused");

    if (!outcome.succeeded) {
        if (_network->zero_pivot()) {
            SPDLOG_LOGGER_ERROR(
                get_logger(),
                "{}: zero pivot in the {} factorization ({}). The matrix is "
                "singular: {}.",
                name(), _symmetric ? "Cholesky" : "LU",
                _network->error_message(), singular_cause_or_hint());
        } else {
            SPDLOG_LOGGER_ERROR(get_logger(), "{}: {}.", name(),
                                _network->error_message());
        }
        return false;
    }

    // PARDISO replaces a pivot below 1e-13 relative to the matrix by that
    // value. A matrix diagonally dominant by columns never needs it unless
    // it is singular, and the solution is then meaningless.
    if (outcome.factorized && _network->perturbed_pivots() > 0) {
        SPDLOG_LOGGER_ERROR(
            get_logger(),
            "{}: {} pivots perturbed in the LU factorization. The matrix is "
            "singular: {}.",
            name(), _network->perturbed_pivots(), singular_cause_or_hint());
        _network->discard_factors();
        return false;
    }
    record_linear_solve(start, outcome.factorized);
    return true;
}

void SteadyState::solve() {
    if (!_initialized) {
        SPDLOG_LOGGER_ERROR(
            get_logger(),
            "{} has not been initialized. Call initialize() before solve().",
            name());
        _converged = false;
        return;
    }
    const auto start = Clock::now();
    begin_solve_report();
    refresh_live_settings();
    _network->apply_live_settings(_resolved);
    _network->begin_solve();
    SPDLOG_LOGGER_INFO(get_logger(), "{} solving...", name());

    const FormulaExecutionGuard formula_execution(*this);
    // No callback runs before the first linear solve. The retracer provides
    // the starting couplings and internal load here, and the formulas give
    // their values for the parameters, the time and the temperatures as they
    // are now: the values stored may be older (a parameter changed after the
    // last solve), and a first solve on them could change nothing and pass
    // for converged.
    begin_retracer();
    apply_formulas();
    begin_relaxation();
    if (_audit.steady_singular()) {
        // The pattern alone makes the matrix singular: no factorization
        // could succeed, so none is attempted. Checked here, once the
        // formulas and the retracer have refused what they do not accept.
        SPDLOG_LOGGER_ERROR(get_logger(),
                            "{}: the network has no steady state: {}. Nothing "
                            "was factorised.",
                            name(), _audit.singular_cause(/*steady=*/true));
        finish_solve_report(start, /*failed=*/true);
        return;
    }
    if (_radiation) {
        start_positive();
    }

    _converged = false;
    _tangent_factorized = false;
    int iterations_done = 0;
    bool converged = false;

    for (solver_iter = 0; solver_iter < _resolved.max_iterations;
         ++solver_iter) {
        PYCANHA_PROFILE_SCOPE("Steady state iteration");
        iterations_done = solver_iter + 1;

        if (_radiation) {
            _t_cubed_domain =
                (4.0 * tnw.stefan_boltzmann()) * Td.array().cube();
        }
        // The values a formula or a callback may have changed.
        _one_way.refresh();
        {
            PYCANHA_PROFILE_SCOPE("Steady state linearize");
            // No diagonal of its own: the steady state solves -K T = -Qd.
            _network->linearize(_t_cubed_domain, Td, VectorXd{},
                                _radiation_linear_term);
        }
        assemble_rhs();
        if (_resolved.reuse_factors) {
            // A dT = b - A T: the same iteration, solved for the change, so
            // the residual of an iteration on old factors stays in a change
            // that shrinks as the solve converges. The product follows
            // linearize(), so the matrix is the current one. The iteration
            // starts from x: zero, closer to this change than the last one.
            _network->multiply(Td, _a_times_t);
            _b -= _a_times_t;
            Td_solver.setZero();
        }

        // A zero residual is solved by a zero change, and PARDISO's
        // iteration on old factors fails on a zero right-hand side.
        const bool settled = _resolved.reuse_factors && _b.isZero(0.0);
        if (!settled && !factorize_and_solve_step()) {
            warn_of_held_node(/*converged=*/false);
            finish_solve_report(start, /*failed=*/true);
            return;
        }

        // Tested on the whole change, whatever the relaxation: a small
        // factor would otherwise pass the tolerance on a loop far from its
        // solution.
        max_dT = take_change();
        const bool within_tolerance = max_dT < _resolved.tolerance;
        take_step(relaxation_factor(within_tolerance));
        // Judged now, against the trace this solve used: the callback below
        // may trace again at the new temperatures. The first solve used what
        // the callbacks and the heaters had left before this solve(): they
        // may set something else now.
        const bool loads_known = solver_iter > 0 || !loads_follow_solve();
        const bool accepted = loads_known && within_tolerance &&
                              retracer_accepts() && residual_accepts();

        this->callback_solver_loop();

        if (accepted) {
            SPDLOG_LOGGER_INFO(get_logger(),
                               "{} converged. Num. iters: {}. Max. dT = {} K. "
                               "Factorizations: {}.",
                               name(), iterations_done, max_dT,
                               _report.factorizations);
            converged = true;
            break;
        }
        if (only_lost_nodes_change()) {
            break;
        }
    }

    warn_of_held_node(converged);
    if (converged) {
        warn_of_slow_controllers();
    }
    record_steady_iterations(iterations_done, converged);
    record_balance();
    record_retracer();
    // Couplings of value zero may cut a group off that the pattern joins. Its
    // last pivot is then a rounding error, which a factorization takes for a
    // small number (PARDISO's Cholesky about every other time), and the
    // iteration converges to temperatures nothing determines.
    const std::string cut_off =
        converged ? zero_coupling_cause() : std::string{};
    if (!cut_off.empty()) {
        SPDLOG_LOGGER_ERROR(get_logger(),
                            "{}: couplings of value zero leave the network "
                            "without a steady state: {}.",
                            name(), cut_off);
    }
    finish_solve_report(start, /*failed=*/!cut_off.empty());
    end_retracer();
}

void SteadyState::take_step(double factor) {
    if (factor < 1.0) {
        Td_solver = Td + (factor * dTd);
    } else if (_resolved.reuse_factors) {
        Td_solver = Td + dTd;
    }
    _held_node = -1;
    // Rounding leaves a node at 0 K a little below it.
    const double lowest = -_resolved.tolerance;
    // Where nothing radiates the temperatures may be of any scale.
    if ((Td_solver.array() < lowest).any() && radiates()) {
        for (Index node = 0; node < nd; ++node) {
            if (Td_solver(node) < lowest) {
                // From the temperature itself: the new one less its change
                // is rounding once the change is many times larger.
                Td_solver(node) = 0.5 * Td(node);
                if (_held_node < 0) {
                    _held_node = node;
                }
            }
        }
    }
    Td = Td_solver;
}

bool SteadyState::radiates() const {
    return KRdd.cwiseAbs().sum() > 0.0 || KRdb.cwiseAbs().sum() > 0.0;
}

void SteadyState::warn_of_held_node(bool converged) {
    if (!converged && _held_node >= 0) {
        warn(std::format(
            "not converged: the last iteration takes node {} below 0 K",
            tmm.nodes().node_label_from_idx(_held_node)));
    }
}

void SteadyState::warn_of_slow_controllers() {
    // An iteration moves the temperature by about ki times the error over the
    // conductance around the node: the solve ends this far from the set point
    // where ki is a tenth of that conductance.
    constexpr double tolerances = 10.0;
    constexpr double negligible = 1.0e-3;
    const Heaters& heaters = tmm.heaters();
    if (heaters.empty() || !heaters.active) {
        return;
    }
    const double accepted =
        std::max(tolerances * _resolved.tolerance, negligible);
    for (const std::string& heater : heaters.names()) {
        const PidHeater* pid = heaters.find_pid(heater);
        if (pid == nullptr) {
            continue;
        }
        const HeaterStatus status = heaters.status(heater);
        const double error = pid->set_point - status.measured_temperature;
        if (std::abs(error) > accepted && integral_moves(*pid, status, error)) {
            warn(std::format(
                "converged, but the PID '{}' is still moving its power: it "
                "measures {:.6g} K, {:.3g} K from its set point, and its "
                "integral gain of {:g} W/(K s) changes the temperatures by "
                "less than the tolerance per iteration",
                heater, status.measured_temperature, std::abs(error),
                pid->integral_gain));
        }
    }
}

void SteadyState::start_positive() {
    constexpr std::int64_t listed_nodes = 10;
    // Not colder than 273.15 K: from a start far below the solution (deep
    // space at 3 K may be all the model has) the first iteration overshoots
    // by orders of magnitude, and each one after it takes back a quarter.
    double start = 273.15;
    if (nb > 0) {
        start = std::max(start, Tb.maxCoeff());
    }
    if (nd > 0) {
        start = std::max(start, Td.maxCoeff());
    }
    std::int64_t count = 0;
    std::string listed;
    for (Index node = 0; node < nd; ++node) {
        if (Td(node) > 0.0) {
            continue;
        }
        if (count < listed_nodes) {
            listed += (listed.empty() ? "" : ", ") +
                      tmm.nodes().node_label_from_idx(node);
        } else if (count == listed_nodes) {
            listed += ", ...";
        }
        ++count;
        Td(node) = start;
    }
    if (count > 0) {
        warn(std::format(
            "{} at or below 0 K, where {} no radiative coupling in the "
            "linearisation: the iteration starts {} at {:.6g} K: {}",
            count == 1 ? "1 diffusive node is"
                       : std::format("{} diffusive nodes are", count),
            count == 1 ? "it has" : "they have", count == 1 ? "it" : "them",
            start, listed));
    }
}

double SteadyState::relative_residual_now() {
    sum_loads();
    return detail::largest_relative_residual(
               network_balance(KLdd, KLdb, KRdd, KRdb, _one_way,
                               tnw.stefan_boltzmann(), Td, Tb, Qd))
        .value;
}

double SteadyState::take_change() {
    if (_resolved.reuse_factors) {
        dTd = Td_solver;
    } else {
        dTd = Td_solver - Td;
    }
    return detail::largest_magnitude(dTd);
}

bool SteadyState::residual_accepts() {
    return !(_resolved.residual_tolerance > 0.0) ||
           relative_residual_now() <= _resolved.residual_tolerance;
}

bool SteadyState::loads_follow_solve() const noexcept {
    return tmm.runs_callbacks() || !tmm.heaters().empty();
}

void SteadyState::record_balance() {
    if (nd == 0) {
        return;
    }
    sum_loads();
    const detail::EnergyBalance balance = network_balance(
        KLdd, KLdb, KRdd, KRdb, _one_way, tnw.stefan_boltzmann(), Td, Tb, Qd);
    Index node = 0;
    _report.max_residual = detail::largest_magnitude(balance.net, &node);
    _report.max_residual_node = tmm.nodes().node_label_from_idx(node);
    _report.max_relative_residual =
        detail::largest_relative_residual(balance).value;
    _report.energy_imbalance = balance.net.sum();
    _report.relative_imbalance =
        balance.external > 0.0
            ? std::abs(_report.energy_imbalance) / balance.external
            : 0.0;
}

const Eigen::SparseMatrix<double, Eigen::RowMajor>*
SteadyState::retracer_overflow() const {
    if (_retracer == nullptr || _retracer->overflow().nonZeros() == 0) {
        return nullptr;
    }
    return &_retracer->overflow();
}

void SteadyState::factorize_tangent() {
    if (!_initialized) {
        throw std::logic_error(std::string(name()) +
                               ": initialize() and solve() before jacobian() "
                               "or linear_response()");
    }
    // The solver's vectors and matrices are views of the model's storage.
    check_model_unchanged();
    if (!_converged) {
        throw std::logic_error(std::string(name()) +
                               ": the last solve() did not converge, so its "
                               "temperatures are not a steady state");
    }
    if (_tangent_factorized) {
        return;
    }
    PYCANHA_PROFILE_SCOPE("Steady state tangent");
    // The last iteration linearized the network at the temperatures before
    // its change: linearize again at the converged ones, which gives the
    // tangent A = -dR/dT at the couplings' values, and factorize it (no
    // iteration on older factors). How the formulas and the heaters move
    // values with the temperatures is added by solve_tangent().
    if (_radiation) {
        _t_cubed_domain = (4.0 * tnw.stefan_boltzmann()) * Td.array().cube();
    }
    _network->linearize(_t_cubed_domain, Td, VectorXd{},
                        _radiation_linear_term);
    _network->discard_factors();
    VectorXd rhs = VectorXd::Ones(nd);
    VectorXd solution = VectorXd::Zero(nd);
    if (!_network->solve(rhs, solution).succeeded) {
        throw std::runtime_error(std::string(name()) +
                                 ": the factorization at the converged "
                                 "temperatures failed (" +
                                 _network->error_message() + ")");
    }
    _tangent_factorized = true;
}

Eigen::MatrixXd SteadyState::jacobian() {
    PYCANHA_PROFILE_SCOPE("Steady state jacobian");
    factorize_tangent();
    std::vector<std::string> names =
        detail::selected_parameters(tmm, "SteadyState::jacobian()");
    detail::FormulaTangent tangent(tmm, names, nd, nb);
    // dR/dp at the converged temperatures, through every formula that reads
    // a selected parameter.
    detail::HeaterTangent heaters;
    evaluate_tangent(tangent, heaters);
    Eigen::MatrixXd rhs = tangent.heat_parameters();
    if (!heaters.empty()) {
        rhs += heaters.heat_parameters();
    }
    Eigen::MatrixXd derivatives =
        solve_tangent(rhs, tangent, heaters, "derivative");
    _derivative_parameter_names = std::move(names);
    return derivatives;
}

void SteadyState::evaluate_tangent(detail::FormulaTangent& tangent,
                                   detail::HeaterTangent& heaters) const {
    // With what the retracer adds beside the stored couplings.
    detail::SparseRows radiative_boundary;
    if (const auto* overflow = retracer_overflow(); overflow != nullptr) {
        radiative_boundary = KRdb;
        radiative_boundary += overflow_boundary(*overflow, nd, nb);
    }
    tangent.evaluate(
        {.domain = Td,
         .boundary = Tb,
         .sigma = tnw.stefan_boltzmann(),
         .conductive_boundary = &KLdb,
         .radiative_boundary =
             radiative_boundary.size() > 0 ? &radiative_boundary : &KRdb,
         .one_way_boundary = has_one_way() ? &_one_way.boundary : nullptr});
    if (const auto& left_out = tangent.left_out(); left_out.count > 0U) {
        SPDLOG_LOGGER_WARN(get_logger(),
                           "{}: {} derivatives of formulas with respect to "
                           "temperatures are left out ({})",
                           name(), left_out.count, left_out.example);
    }
    heaters.evaluate(tmm, tangent, Eigen::MatrixXd{});
}

Eigen::MatrixXd SteadyState::solve_tangent(
    const Eigen::MatrixXd& rhs, const detail::FormulaTangent& tangent,
    const detail::HeaterTangent& heaters, std::string_view what) {
    // The network holds the factors of A; the formulas and the heaters that
    // follow the temperatures make the tangent K = A - df/dT, and A u is what
    // the factors were solved for. Zero columns are left out of the solves
    // (with reuse_factors, PARDISO's iteration on the factors fails on a zero
    // right-hand side, error -4).
    detail::SparseRows follow = tangent.heat_temperatures();
    if (!heaters.empty()) {
        follow += heaters.heat_temperatures();
    }
    if (const auto* overflow = retracer_overflow(); overflow != nullptr) {
        // Its load follows the temperatures too.
        follow += overflow_tangent(*overflow, Td, tnw.stefan_boltzmann());
    }
    const bool follows = follow.nonZeros() > 0;
    const detail::MatrixProduct multiply = [&follow, follows](
                                               const Eigen::MatrixXd& preimage,
                                               const Eigen::MatrixXd& block,
                                               Eigen::MatrixXd& product) {
        product = preimage;
        if (follows) {
            product.noalias() -= follow * block;
        }
    };
    // The factors are those of the converged temperatures.
    constexpr detail::CorrectedLimits limits{.aim = 1e-10, .most_solves = 300};
    const std::string solve_name =
        std::string(name()) + ": the " + std::string(what) + " solve";
    // A heater that holds the temperature m it measures gives a power p that
    // is one more unknown, and one more equation: K u - S p = rhs, dm = 0.
    const Index held = heaters.held_loads().cols();
    Eigen::MatrixXd columns(nd, rhs.cols() + held);
    columns << rhs, heaters.held_loads();
    detail::CorrectedSolver solver;
    Eigen::MatrixXd solution;
    const detail::CorrectedSolve outcome =
        solver.solve(*_network, multiply, columns, Eigen::MatrixXd{}, limits,
                     solution, solve_name);
    if (!outcome.converged) {
        throw std::runtime_error(
            std::format("{} did not converge (relative residual {:.1e})",
                        solve_name, outcome.residual));
    }
    if (held == 0) {
        return solution;
    }
    const Eigen::MatrixXd free = solution.leftCols(rhs.cols());
    const Eigen::MatrixXd heated = solution.rightCols(held);
    const Eigen::FullPivLU<Eigen::MatrixXd> response(
        heaters.held_change(tangent, heated, /*with_parameters=*/false));
    if (!response.isInvertible()) {
        throw std::runtime_error(
            solve_name +
            ": the power of a heater that holds a temperature does not reach "
            "its sensors, or a heater at a set point and another one hold the "
            "same temperature");
    }
    const bool with_parameters = !tangent.parameter_names().empty();
    return free - (heated * response.solve(heaters.held_change(
                                tangent, free, with_parameters)));
}

Eigen::MatrixXd SteadyState::linear_response(const Eigen::MatrixXd& heat) {
    PYCANHA_PROFILE_SCOPE("Steady state linear response");
    factorize_tangent();
    if (heat.rows() != nd) {
        throw std::invalid_argument(std::string(name()) +
                                    ": linear_response() needs one row per " +
                                    "diffusive node (" + std::to_string(nd) +
                                    "), not " + std::to_string(heat.rows()));
    }
    // No parameter: the temperature part of the formulas and heaters alone.
    detail::FormulaTangent tangent(tmm, {}, nd, nb);
    detail::HeaterTangent heaters;
    evaluate_tangent(tangent, heaters);
    return solve_tangent(heat, tangent, heaters, "response");
}

void SteadyState::deinitialize() { release(); }

void SteadyState::release() noexcept {
    _network.reset();
    _prepared = false;
    _symmetric = false;
    _tangent_factorized = false;
    _initialized = false;
}

}  // namespace pycanha::solvers::steady
