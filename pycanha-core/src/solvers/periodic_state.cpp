#include "pycanha-core/solvers/periodic_state.hpp"

#include <spdlog/common.h>
#include <spdlog/spdlog.h>

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "linearized_network.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/data_model_store.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace pycanha::solvers::transient {

namespace {

constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();
// The arithmetic balance stops at this fraction of the periodic tolerance.
constexpr double balance_tolerance = 1.0e-3;

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start)
        .count();
}

double last_or_nan(const std::vector<double>& values) noexcept {
    return values.empty() ? not_a_number : values.back();
}

std::string format_value(double value) {
    return std::isnan(value) ? std::string("-") : std::format("{:.3g}", value);
}

// Type II Anderson acceleration of a fixed-point iteration x = H(x) (Walker
// and Ni, SIAM J. Numer. Anal. 49, 2011) with unit mixing: the next iterate
// combines the last `depth` + 1 iterates so that the linear combination of
// their residuals H(x) - x is the smallest. The least squares problem is
// solved through its normal equations with a small Tikhonov shift.
class AndersonMixer {
  public:
    explicit AndersonMixer(int depth) : _depth(std::max(depth, 0)) {}

    void reset() {
        _iterates.clear();
        _residuals.clear();
    }

    // The next iterate from x and H(x).
    [[nodiscard]] Eigen::VectorXd step(const Eigen::VectorXd& x,
                                       const Eigen::VectorXd& hx) {
        _iterates.push_back(x);
        _residuals.emplace_back(hx - x);
        if (std::cmp_greater(_iterates.size(), _depth + 1)) {
            _iterates.pop_front();
            _residuals.pop_front();
        }
        const auto differences = static_cast<Index>(_iterates.size()) - 1;
        if (differences < 1) {
            return hx;
        }
        Eigen::MatrixXd dx(x.size(), differences);
        Eigen::MatrixXd df(x.size(), differences);
        for (Index col = 0; col < differences; ++col) {
            const auto now = to_sizet(col + 1);
            const auto before = to_sizet(col);
            dx.col(col) = _iterates[now] - _iterates[before];
            df.col(col) = _residuals[now] - _residuals[before];
        }
        Eigen::MatrixXd gram = df.transpose() * df;
        gram.diagonal().array() += (regularisation * gram.trace()) +
                                   std::numeric_limits<double>::min();
        const Eigen::VectorXd weights =
            gram.ldlt().solve(df.transpose() * _residuals.back());
        if (!weights.allFinite()) {
            return hx;
        }
        return hx - ((dx + df) * weights);
    }

  private:
    static constexpr double regularisation = 1.0e-8;
    int _depth;
    std::deque<Eigen::VectorXd> _iterates;
    std::deque<Eigen::VectorXd> _residuals;
};

constexpr bool newton(PeriodicMethod method) noexcept {
    return method == PeriodicMethod::NEWTON_PICARD ||
           method == PeriodicMethod::NEWTON_PICARD_ANDERSON;
}

// The swing of a node's temperatures over a period (one value per output,
// first and last at its ends) once the drift from start to end, a start
// away from the periodic state, is taken out linearly.
double orbital_swing(const Eigen::Ref<const Eigen::VectorXd>& values) {
    const Index last = values.size() - 1;
    if (last < 1) {
        return 0.0;
    }
    const Eigen::VectorXd drift =
        Eigen::VectorXd::LinSpaced(last + 1, values(0), values(last));
    const Eigen::VectorXd periodic = values - drift;
    return periodic.maxCoeff() - periodic.minCoeff();
}

double largest_magnitude(const Eigen::VectorXd& values) {
    return values.size() > 0 ? values.cwiseAbs().maxCoeff() : 0.0;
}

// The largest change of a node load between two periods' ends, divided by
// the node's conductance [K]; infinite for a load that moved on a node
// without couplings.
double largest_load_change(const Eigen::VectorXd& before,
                           const Eigen::VectorXd& after,
                           const Eigen::VectorXd& conductance) {
    double largest = 0.0;
    for (Index node = 0; node < after.size(); ++node) {
        const double moved = std::abs(after(node) - before(node));
        if (moved == 0.0) {
            continue;
        }
        const double scaled = conductance(node) > 0.0
                                  ? moved / conductance(node)
                                  : std::numeric_limits<double>::infinity();
        largest = std::max(largest, scaled);
    }
    return largest;
}

// The start of the next period from the start and the end of the last one,
// for the method and the safeguards of the settings.
class Accelerator {
  public:
    explicit Accelerator(const PeriodicSettings& settings)
        : _settings(settings), _mixer(settings.anderson_depth) {}

    // `correction`: the Newton-Picard correction of the period, null
    // without one.
    [[nodiscard]] Eigen::VectorXd next(const Eigen::VectorXd& start,
                                       const Eigen::VectorXd& end,
                                       const Eigen::VectorXd* correction) {
        const double norm = (end - start).norm();
        if (_previous_norm >= 0.0 &&
            norm > _settings.growth_limit * _previous_norm) {
            ++_restarts;
            _mixer.reset();
            _since_restart = 0;
        }
        _previous_norm = norm;
        ++_since_restart;
        const bool plain = _since_restart <= _settings.plain_periods;
        Eigen::VectorXd next = end;
        if (_settings.method == PeriodicMethod::ANDERSON) {
            // Plain periods feed the history too: it is the same map.
            next = _mixer.step(start, end);
            if (plain) {
                next = end;
            }
        } else if (newton(_settings.method) && !plain &&
                   correction != nullptr) {
            next = end + *correction;
            if (_settings.method == PeriodicMethod::NEWTON_PICARD_ANDERSON) {
                next = _mixer.step(start, next);
            }
        }
        return end + (next - end)
                         .cwiseMax(-_settings.max_correction)
                         .cwiseMin(_settings.max_correction);
    }

    [[nodiscard]] int restarts() const noexcept { return _restarts; }

  private:
    PeriodicSettings _settings;
    AndersonMixer _mixer;
    double _previous_norm = -1.0;
    int _since_restart = 0;
    int _restarts = 0;
};

// The counters of one period's transient added to those of the whole solve.
void add_period(SolverReport& total, const SolverReport& period) {
    total.steps += period.steps;
    total.iterations += period.iterations;
    total.max_step_iterations =
        std::max(total.max_step_iterations, period.max_step_iterations);
    total.nonconverged_steps += period.nonconverged_steps;
    for (const auto& step : period.nonconverged) {
        if (total.nonconverged.size() >= SolverReport::max_listed_steps) {
            break;
        }
        total.nonconverged.push_back(step);
    }
    total.max_dT = period.max_dT;
    total.reuse_error = std::max(total.reuse_error, period.reuse_error);
    total.min_relaxation =
        std::min(total.min_relaxation, period.min_relaxation);
    total.last_relaxation = period.last_relaxation;
    total.factorizations += period.factorizations;
    total.solves += period.solves;
    total.retraces += period.retraces;
    total.overflow_couplings = period.overflow_couplings;
    total.overflow_share = period.overflow_share;
    total.initialize_time = period.initialize_time;
    total.callback_time += period.callback_time;
    total.linear_time += period.linear_time;
    for (const auto& warning : period.warnings) {
        if (std::ranges::find(total.warnings, warning) ==
            total.warnings.end()) {
            total.warnings.push_back(warning);
        }
    }
}

void validate(const PeriodicSettings& settings) {
    if (settings.max_periods < 1) {
        throw std::invalid_argument("max_periods must be at least 1");
    }
    if (!(settings.tolerance > 0.0)) {
        throw std::invalid_argument("tolerance must be positive");
    }
    if (settings.anderson_depth < 1) {
        throw std::invalid_argument("anderson_depth must be at least 1");
    }
    if (!(settings.settling_time_step >= 0.0) ||
        !std::isfinite(settings.settling_time_step)) {
        throw std::invalid_argument(
            "settling_time_step must be finite and not negative");
    }
    if (!(settings.mass_scaling >= 1.0) ||
        !std::isfinite(settings.mass_scaling)) {
        throw std::invalid_argument("mass_scaling must be at least 1");
    }
    const bool between =
        settings.slow_multiplier > 0.0 && settings.slow_multiplier < 1.0;
    if (!between) {
        throw std::invalid_argument("slow_multiplier must be in (0, 1)");
    }
    if (!(settings.settling_tolerance > 0.0)) {
        throw std::invalid_argument("settling_tolerance must be positive");
    }
    if (settings.max_settling_periods < 1) {
        throw std::invalid_argument("max_settling_periods must be at least 1");
    }
    if (settings.plain_periods < 0) {
        throw std::invalid_argument("plain_periods must not be negative");
    }
    if (!(settings.max_correction > 0.0)) {
        throw std::invalid_argument("max_correction must be positive");
    }
    if (!(settings.growth_limit > 1.0)) {
        throw std::invalid_argument("growth_limit must be above 1");
    }
}

// The node with the largest change as text: "12", or "panel:12" for a node of
// submodel "panel".
[[nodiscard]] std::string change_node_text(const PeriodicReport& report) {
    if (report.change_submodel == ROOT_SUBMODEL) {
        return std::to_string(report.change_node);
    }
    return std::format("{}:{}", report.change_submodel_name,
                       report.change_node);
}

}  // namespace

bool PeriodicState::accepted(const PeriodFigures& figures,
                             double tolerance) noexcept {
    // A missing estimate (NaN) does not refuse: the change alone decides.
    return figures.change <= tolerance && !(figures.predicted > tolerance) &&
           figures.load_change <= tolerance;
}

std::string_view to_string(PeriodicMethod method) noexcept {
    switch (method) {
        case PeriodicMethod::PICARD:
            return "PICARD";
        case PeriodicMethod::ANDERSON:
            return "ANDERSON";
        case PeriodicMethod::NEWTON_PICARD:
            return "NEWTON_PICARD";
        case PeriodicMethod::NEWTON_PICARD_ANDERSON:
            return "NEWTON_PICARD_ANDERSON";
    }
    return "UNKNOWN";
}

double PeriodicReport::change() const noexcept { return last_or_nan(changes); }

double PeriodicReport::predicted_error() const noexcept {
    return last_or_nan(predicted_errors);
}

double PeriodicReport::load_change() const noexcept {
    return last_or_nan(load_changes);
}

std::string PeriodicReport::to_string() const {
    std::string text = std::format(
        "PeriodicState: {} with {} after {} periods ({} settling, {} "
        "accelerated, {} restarts; {:.2f} periods at the time step)\n",
        solvers::to_string(status), transient::to_string(method), periods,
        settling_periods, accelerated_periods, restarts, equivalent_periods);
    text += std::format(
        "  last period: change {} K (node {}), predicted error {} K, load "
        "change {} K\n",
        format_value(change()), change_node_text(*this),
        format_value(predicted_error()), format_value(load_change()));
    text += std::format(
        "  time: solve {:.3f} s, settling {:.3f} s, operator {:.3f} s\n",
        solve_time, settling_time, operator_time);
    if (!slow_multipliers.empty() || scaled_nodes > 0) {
        text += std::format("  mass scaling: {} slow modes, {} nodes scaled\n",
                            slow_multipliers.size(), scaled_nodes);
    }
    for (std::size_t index = 0; index < changes.size(); ++index) {
        text += std::format(
            "  period {:3d}: change {}, predicted {}, loads {}\n", index + 1,
            format_value(changes[index]), format_value(predicted_errors[index]),
            format_value(load_changes[index]));
    }
    return text;
}

ReportDict PeriodicReport::to_dict() const {
    ReportDict dict;
    dict.emplace("status", std::string(solvers::to_string(status)));
    dict.emplace("method", std::string(transient::to_string(method)));
    dict.emplace("periods", static_cast<std::int64_t>(periods));
    dict.emplace("settling_periods",
                 static_cast<std::int64_t>(settling_periods));
    dict.emplace("equivalent_periods", equivalent_periods);
    dict.emplace("slow_multipliers", slow_multipliers);
    dict.emplace("scaled_nodes", scaled_nodes);
    dict.emplace("settling_time", settling_time);
    dict.emplace("accelerated_periods",
                 static_cast<std::int64_t>(accelerated_periods));
    dict.emplace("restarts", static_cast<std::int64_t>(restarts));
    dict.emplace("changes", changes);
    dict.emplace("predicted_errors", predicted_errors);
    dict.emplace("load_changes", load_changes);
    dict.emplace("change", change());
    dict.emplace("predicted_error", predicted_error());
    dict.emplace("load_change", load_change());
    dict.emplace("change_node", change_node);
    dict.emplace("change_submodel", change_submodel_name);
    dict.emplace("operator_time", operator_time);
    dict.emplace("solve_time", solve_time);
    return dict;
}

PeriodicState::PeriodicState(
    std::shared_ptr<ThermalMathematicalModel> tmm_shptr)
    : CrankNicolson(std::move(tmm_shptr), SolverType::CRANK_NICOLSON) {}

PeriodicState::~PeriodicState() = default;

void PeriodicState::set_periodic_settings(const PeriodicSettings& settings) {
    validate(settings);
    _periodic = settings;
}

void PeriodicState::initialize() {
    CrankNicolson::initialize();
    _operator->allocate();
    _operator_shifted->allocate();
    _operator_failed_warned = false;
    _periodic_report = PeriodicReport{};
}

void PeriodicState::deinitialize() {
    end_settling();
    release_operator();
    CrankNicolson::deinitialize();
}

void PeriodicState::release_operator() noexcept {
    _operator.reset();
    _operator_shifted.reset();
}

void PeriodicState::prepare(bool log_warnings) {
    release_operator();
    // The periods, their operator and the settling all take whole numbers of
    // steps of one length.
    if (resolved_settings().time_step_mode == TimeStepMode::ADAPTIVE) {
        throw std::invalid_argument(
            std::string(name()) +
            ": time_step_mode = ADAPTIVE is not available; the periodic "
            "state integrates whole periods in steps of time_step");
    }
    CrankNicolson::prepare(log_warnings);
    // The operator is factorised once per period, always anew.
    ResolvedSettings settings = _resolved;
    settings.reuse_factors = false;
    settings.fixed_couplings = false;
    // The one-way couplings as the transient reads them, when there are some.
    const bool one_way = has_one_way();
    const detail::NetworkCouplings couplings{
        .conductive = &KLdd,
        .conductive_boundary = &KLdb,
        .radiative = &KRdd,
        .radiative_boundary = &KRdb,
        .one_way = one_way ? &_one_way.domain : nullptr,
        .one_way_boundary = one_way ? &_one_way.boundary : nullptr};
    const detail::NetworkOptions options{.symmetric = _symmetric,
                                         .radiation = has_radiation(),
                                         .one_way = one_way,
                                         .skip_unchanged = false,
                                         .keep_matrix = false,
                                         .fixed_couplings = false};
    _operator = detail::make_network(settings, couplings, options);
    _operator_shifted = detail::make_network(settings, couplings, options);
    if (!_operator->analyze() || !_operator_shifted->analyze()) {
        throw std::runtime_error(
            std::string(name()) +
            ": analysis of the periodic operator failed (" +
            _operator->error_message() + ")");
    }
}

SolverMemory PeriodicState::memory_now() const {
    SolverMemory memory = CrankNicolson::memory_now();
    for (const auto* network : {_operator.get(), _operator_shifted.get()}) {
        if (network != nullptr) {
            memory.factors += network->factor_bytes();
            memory.matrix += network->matrix_bytes();
            memory.exact = memory.exact && network->factor_bytes_exact();
        }
    }
    return memory;
}

VectorXd PeriodicState::diffusive_loads() const {
    VectorXd loads = VectorXd::Zero(nd);
    for (const auto* load :
         {&QI_load, &QS_load, &QA_load, &QE_load, &QR_load}) {
        if (std::cmp_greater_equal(load->size(), nd) && nd > 0) {
            loads += Eigen::Map<const VectorXd>(load->data(), nd);
        }
    }
    return loads;
}

VectorXd PeriodicState::node_conductances() const {
    VectorXd conductance = VectorXd::Zero(nd);
    const VectorXd t3 = (4.0 * tnw.stefan_boltzmann()) * Td.array().cube();
    for (Index row = 0; row < KLdd.outerSize(); ++row) {
        for (SpMatRow::InnerIterator it(KLdd, row); it; ++it) {
            if (it.col() != row) {
                conductance(row) += it.value();
                conductance(it.col()) += it.value();
            }
        }
    }
    for (Index row = 0; row < KLdb.outerSize(); ++row) {
        for (SpMatRow::InnerIterator it(KLdb, row); it; ++it) {
            conductance(row) += it.value();
        }
    }
    for (Index row = 0; row < KRdd.outerSize(); ++row) {
        for (SpMatRow::InnerIterator it(KRdd, row); it; ++it) {
            if (it.col() != row) {
                conductance(row) += it.value() * t3(row);
                conductance(it.col()) += it.value() * t3(it.col());
            }
        }
    }
    for (Index row = 0; row < KRdb.outerSize(); ++row) {
        for (SpMatRow::InnerIterator it(KRdb, row); it; ++it) {
            conductance(row) += it.value() * t3(row);
        }
    }
    // A one-way coupling enters the balance of its downstream node (the row)
    // only.
    for (const auto* one_way : {&_one_way.domain, &_one_way.boundary}) {
        for (Index row = 0; row < one_way->outerSize(); ++row) {
            for (SpMatRow::InnerIterator it(*one_way, row); it; ++it) {
                conductance(row) += it.value();
            }
        }
    }
    return conductance;
}

// With K = C^-1 A, the change of a linear network over the period P is
// r = (M - I) e for the error e of its start and M = exp(-P K), and the
// Newton step from the end of the period is (exp(P K) - I)^-1 r. Replacing
// exp(m) - 1 by m (1 + m / 2) gives two solves:
//   A y = C r / P,  (A + 2 C / P) d = (2 / P) C y.
// For a mode with m = lambda P the error left is
// exp(-m) - (1 - exp(-m)) / (m (1 + m / 2)): below 0.1 of it for every m,
// against exp(-m), close to 1 for slow modes, with plain repetition.
bool PeriodicState::newton_picard_correction(const VectorXd& change,
                                             VectorXd& correction) {
    if (_operator == nullptr || nd == 0) {
        return false;
    }
    const auto start = Clock::now();
    const double period = _resolved.end_time - _resolved.start_time;
    VectorXd capacities = Cd;
    capacities.array() += _resolved.capacity_delta;
    const VectorXd temperatures = Td;
    // The network's constant and the one-way values a formula or a callback
    // may have changed, as the transient reads them.
    _one_way.refresh();
    const VectorXd t3 =
        (4.0 * tnw.stefan_boltzmann()) * temperatures.array().cube();
    VectorXd radiation = VectorXd::Zero(nd);

    bool succeeded = false;
    try {
        _operator->begin_solve();
        _operator->linearize(t3, temperatures, VectorXd(), radiation);
        VectorXd rhs = capacities.cwiseProduct(change) / period;
        VectorXd scaled = VectorXd::Zero(nd);
        // PARDISO reports a singular matrix by the pivots it perturbed.
        if (_operator->solve(rhs, scaled).succeeded &&
            _operator->perturbed_pivots() == 0) {
            const VectorXd shift = (2.0 / period) * capacities;
            _operator_shifted->begin_solve();
            _operator_shifted->linearize(t3, temperatures, shift, radiation);
            rhs = shift.cwiseProduct(scaled);
            correction = VectorXd::Zero(nd);
            succeeded = _operator_shifted->solve(rhs, correction).succeeded &&
                        _operator_shifted->perturbed_pivots() == 0 &&
                        correction.allFinite();
        }
    } catch (const std::exception& error) {
        SPDLOG_LOGGER_DEBUG(get_logger(), "{}: periodic operator failed: {}",
                            name(), error.what());
        succeeded = false;
    }
    _periodic_report.operator_time += seconds_since(start);
    if (!succeeded && !_operator_failed_warned) {
        _operator_failed_warned = true;
        warn(
            "the linearised network could not be factorised (a node or a "
            "group of nodes without a path to a boundary node?): no "
            "Newton-Picard step, and periods are accepted on their change "
            "alone");
    }
    return succeeded;
}

// A node whose capacity C is small against its conductance G times the
// step dt (x = G dt / C large: a node without capacity, which capacity_delta
// gives a tiny one) is all but undamped by the Crank-Nicolson steps: the
// heat imbalance it starts with alternates in sign from step to step and
// shrinks by about 4 / x per step. A start whose such nodes are out of
// balance is then the periodic state of a different problem, and the
// repeated period drifts with that imbalance. Here x > 4 S, S the steps of a
// period (the imbalance would shrink by less than a factor e over the
// period), and those nodes are brought to f(T) = 0 by Newton (chord)
// iterations, the other nodes held by a large diagonal.
void PeriodicState::balance_arithmetic_nodes(double time_step, int steps) {
    if (_operator == nullptr || nd == 0) {
        return;
    }
    VectorXd capacities = Cd;
    capacities.array() += _resolved.capacity_delta;
    const VectorXd conductance = node_conductances();
    const double stiff = 4.0 * std::max(steps, 1);
    std::vector<Index> arithmetic;
    for (Index node = 0; node < nd; ++node) {
        if (capacities(node) * stiff < conductance(node) * time_step) {
            arithmetic.push_back(node);
        }
    }
    if (arithmetic.empty()) {
        return;
    }
    const auto start = Clock::now();
    constexpr double pin_scale = 1.0e8;
    constexpr int max_balance_iterations = 20;
    VectorXd hold =
        VectorXd::Constant(nd, pin_scale * (1.0 + conductance.maxCoeff()));
    for (const Index node : arithmetic) {
        hold(node) = 0.0;
    }
    _one_way.refresh();
    const double sigma = tnw.stefan_boltzmann();
    const VectorXd t4_boundary =
        (sigma * Tb.array().square().square()).matrix();
    VectorXd boundary_heat = (KLdb * Tb) + (KRdb * t4_boundary);
    if (has_one_way()) {
        // A boundary upstream node of a one-way coupling heats its
        // downstream node by G T_u.
        boundary_heat += _one_way.boundary * Tb;
    }
    const VectorXd loads = diffusive_loads();
    VectorXd radiation = VectorXd::Zero(nd);
    VectorXd product = VectorXd::Zero(nd);
    VectorXd step = VectorXd::Zero(nd);
    try {
        for (int iteration = 0; iteration < max_balance_iterations;
             ++iteration) {
            const VectorXd temperatures = Td;
            const VectorXd t3 = (4.0 * sigma) * temperatures.array().cube();
            _operator->begin_solve();
            _operator->linearize(t3, temperatures, VectorXd(), radiation);
            _operator->multiply(temperatures, product);
            // f(T) = Q + boundary heat + 0.75 A_rad T - A T.
            VectorXd heat = loads + boundary_heat + radiation - product;
            if (iteration == 0) {
                VectorXd unused = VectorXd::Zero(nd);
                _operator_shifted->begin_solve();
                _operator_shifted->linearize(t3, temperatures, hold, unused);
            }
            step.setZero();
            if (!_operator_shifted->solve(heat, step).succeeded ||
                !step.allFinite()) {
                break;
            }
            double largest = 0.0;
            for (const Index node : arithmetic) {
                Td(node) += step(node);
                largest = std::max(largest, std::abs(step(node)));
            }
            if (largest <= balance_tolerance * _periodic.tolerance) {
                break;
            }
        }
    } catch (const std::exception& error) {
        SPDLOG_LOGGER_DEBUG(get_logger(), "{}: arithmetic balance failed: {}",
                            name(), error.what());
    }
    _periodic_report.operator_time += seconds_since(start);
}

PeriodicState::PeriodFigures PeriodicState::measure_period(
    const VectorXd& start_state, VectorXd& loads_before, VectorXd& correction) {
    PeriodFigures figures;
    const VectorXd change = Td - start_state;
    if (nd > 0) {
        figures.change = change.cwiseAbs().maxCoeff(&figures.change_index);
    }

    const VectorXd loads_after = diffusive_loads();
    figures.load_change =
        largest_load_change(loads_before, loads_after, node_conductances());
    loads_before = loads_after;

    figures.corrected = newton_picard_correction(change, correction);
    figures.predicted =
        figures.corrected ? largest_magnitude(correction) : not_a_number;
    return figures;
}

void PeriodicState::record_period(const PeriodFigures& figures) {
    auto& report = _periodic_report;
    ++report.periods;
    if (figures.change_index >= 0) {
        const auto node =
            tmm.nodes().get_node_num_sm_from_idx(figures.change_index);
        std::tie(report.change_node, report.change_submodel) =
            node.value_or(std::pair{NodeNum{-1}, ROOT_SUBMODEL});
        report.change_submodel_name =
            tmm.nodes().submodel_name(report.change_submodel);
    }
    report.changes.push_back(figures.change);
    report.predicted_errors.push_back(figures.predicted);
    report.load_changes.push_back(figures.load_change);
    SPDLOG_LOGGER_INFO(get_logger(),
                       "{} period {}: change {} K (node {}), predicted error "
                       "{} K, load change {} K",
                       name(), report.periods, format_value(figures.change),
                       change_node_text(report),
                       format_value(figures.predicted),
                       format_value(figures.load_change));
}

void PeriodicState::restart_period(const VectorXd& start_state, bool settling) {
    Td = start_state;
    const auto& outputs = _resolved.output_attributes;
    if (!settling && (outputs.contains(DataModelAttribute::KL) ||
                      outputs.contains(DataModelAttribute::KR))) {
        // The sparse outputs are appended: start them again.
        create_output_model();
    }
}

bool PeriodicState::run_phase(const Phase& phase,
                              const PeriodicSettings& options,
                              SolverReport& total) {
    Accelerator accelerator(options);
    VectorXd start_state = Td;
    VectorXd loads_before = diffusive_loads();
    VectorXd correction;
    bool converged = false;
    auto& report = _periodic_report;
    const int restarts_before = report.restarts;
    const double equivalent =
        static_cast<double>(phase.steps) / std::max(num_time_steps, 1);
    for (int period = 0; period < phase.max_periods; ++period) {
        if (period > 0) {
            restart_period(start_state, phase.runner != nullptr);
        }
        balance_arithmetic_nodes(phase.time_step, phase.steps);
        start_state = Td;
        // The heaters take the periods, the settling ones too, as one
        // transient, and count the last one alone.
        if (report.periods > 0) {
            tmm.heaters().continue_next_solve();
        }
        tmm.heaters().reset_all(_resolved.start_time);
        if (phase.runner != nullptr) {
            phase.runner->solve();
        } else {
            CrankNicolson::solve();
        }
        const PeriodFigures figures =
            measure_period(start_state, loads_before, correction);
        // After the correction, whose warning goes into this period's
        // report (the settling transient warns in its own).
        add_period(total,
                   phase.runner != nullptr ? phase.runner->report() : _report);
        record_period(figures);
        report.equivalent_periods += equivalent;
        if (phase.runner != nullptr) {
            ++report.settling_periods;
        }
        converged = accepted(figures, phase.tolerance);
        report.restarts = restarts_before + accelerator.restarts();
        if (converged || period + 1 == phase.max_periods) {
            break;
        }
        const VectorXd end_state = Td;
        VectorXd next = accelerator.next(
            start_state, end_state, figures.corrected ? &correction : nullptr);
        if (next != end_state) {
            ++report.accelerated_periods;
        }
        start_state = std::move(next);
    }
    return converged;
}

// The settling transient: the same settings with the settling time step, an
// output of the temperatures at every step (their swing selects the nodes
// whose capacities may be scaled) under a name of its own.
void PeriodicState::begin_settling(const PeriodicSettings& options) {
    Settings settling = settings();
    settling.time_step = options.settling_time_step > 0.0
                             ? options.settling_time_step
                             : _resolved.time_step;
    settling.output_interval = settling.time_step;
    settling.output_attributes = {DataModelAttribute::T};
    settling.output_name = _resolved.output_name + "_settling";
    _settling = std::make_unique<CrankNicolson>(_tmm_shptr);
    _settling->set_settings(settling);
    if (_retracer != nullptr) {
        _settling->set_retracer(_retracer);
    }
    _settling->initialize();
}

void PeriodicState::end_settling() noexcept {
    for (const auto& [node, capacity] : _scaled_capacities) {
        Cd(node) = capacity;
    }
    _scaled_capacities.clear();
    if (_settling == nullptr) {
        return;
    }
    try {
        const std::string output = _settling->resolved_settings().output_name;
        _settling->deinitialize();
        _settling.reset();
        tmm.thermal_data().models().remove_model(output);
    } catch (const std::exception& error) {
        log_noexcept(spdlog::level::warn,
                     std::string("PeriodicState: settling transient not "
                                 "released: ") +
                         error.what());
        _settling.reset();
    }
}

// Subspace iteration on A^-1 C (the slowest modes of C dT/dt = -A T are its
// largest eigenvalues 1 / lambda), then Rayleigh-Ritz. Returns the modes whose
// multiplier exp(-lambda P) exceeds `slow`, as columns, and the multipliers.
std::pair<Eigen::MatrixXd, std::vector<double>> PeriodicState::slow_modes(
    double slow) {
    constexpr Index basis = 8;
    constexpr int iterations = 30;
    const Index size = std::min<Index>(basis, nd);
    const double period = _resolved.end_time - _resolved.start_time;
    const VectorXd capacities = Cd.array() + _resolved.capacity_delta;
    const VectorXd temperatures = Td;
    // The operator as the Newton-Picard step builds it: the network's
    // constant and the current one-way values.
    _one_way.refresh();
    const VectorXd t3 =
        (4.0 * tnw.stefan_boltzmann()) * temperatures.array().cube();
    VectorXd radiation = VectorXd::Zero(nd);
    _operator->begin_solve();
    _operator->linearize(t3, temperatures, VectorXd(), radiation);

    const auto apply = [this, &capacities](const Eigen::MatrixXd& block) {
        Eigen::MatrixXd image(block.rows(), block.cols());
        VectorXd rhs(block.rows());
        VectorXd column = VectorXd::Zero(block.rows());
        for (Index col = 0; col < block.cols(); ++col) {
            rhs = capacities.cwiseProduct(block.col(col));
            column.setZero();
            if (!_operator->solve(rhs, column).succeeded) {
                throw std::runtime_error(
                    "slow-mode analysis: singular network");
            }
            image.col(col) = column;
        }
        return image;
    };
    // A fixed, varied start: the result does not depend on chance.
    Eigen::MatrixXd basis_vectors(nd, size);
    for (Index row = 0; row < nd; ++row) {
        for (Index col = 0; col < size; ++col) {
            basis_vectors(row, col) =
                1.0 + (0.5 * std::sin(1.3 * static_cast<double>((row + 1) *
                                                                (col + 1))));
        }
    }
    const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(nd, size);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        const Eigen::HouseholderQR<Eigen::MatrixXd> qr(apply(basis_vectors));
        basis_vectors = qr.householderQ() * identity;
    }
    const Eigen::MatrixXd projected =
        basis_vectors.transpose() * apply(basis_vectors);
    const Eigen::EigenSolver<Eigen::MatrixXd> ritz(projected);
    std::vector<double> multipliers;
    std::vector<VectorXd> modes;
    for (Index index = 0; index < size; ++index) {
        const double inverse = ritz.eigenvalues()(index).real();
        if (!(inverse > 0.0)) {
            continue;
        }
        const double multiplier = std::exp(-period / inverse);
        if (multiplier > slow) {
            multipliers.push_back(multiplier);
            modes.emplace_back(
                (basis_vectors * ritz.eigenvectors().col(index)).real());
        }
    }
    Eigen::MatrixXd columns(nd, static_cast<Index>(modes.size()));
    for (std::size_t index = 0; index < modes.size(); ++index) {
        columns.col(static_cast<Index>(index)) = modes[index];
    }
    return {columns, multipliers};
}

// The nodes that carry `energy_share` of the energy (C v^2) of the slow
// modes, without those whose temperature swings by more than `max_swing` over
// the first settling period, its drift from start to end removed (a scaled
// capacity there would change their mean through T^4), and those without
// capacity.
void PeriodicState::scale_slow_nodes(const PeriodicSettings& options) {
    constexpr double energy_share = 0.9;
    constexpr double max_swing = 1.0;
    Eigen::MatrixXd modes;
    try {
        auto [found, multipliers] = slow_modes(options.slow_multiplier);
        modes = std::move(found);
        _periodic_report.slow_multipliers = std::move(multipliers);
    } catch (const std::exception& error) {
        warn(std::string("no mass scaling: the slow-mode analysis failed (") +
             error.what() + ")");
        return;
    }
    if (modes.cols() == 0) {
        return;
    }
    const auto& series =
        _settling->output_model().get_dense_attribute(DataModelAttribute::T);
    const auto& values = series.values();
    const VectorXd capacities = Cd;
    VectorXd share = VectorXd::Zero(nd);
    for (Index mode = 0; mode < modes.cols(); ++mode) {
        const VectorXd energy =
            capacities.cwiseProduct(modes.col(mode).cwiseAbs2());
        if (energy.sum() > 0.0) {
            share += energy / energy.sum();
        }
    }
    share /= static_cast<double>(modes.cols());
    std::vector<Index> order(static_cast<std::size_t>(nd));
    std::ranges::iota(order, Index{0});
    std::ranges::sort(order, [&share](Index lhs, Index rhs) {
        return share(lhs) > share(rhs);
    });
    double cumulative = 0.0;
    for (const Index node : order) {
        if (cumulative >= energy_share) {
            break;
        }
        cumulative += share(node);
        if (capacities(node) > 0.0 &&
            orbital_swing(values.col(node)) <= max_swing) {
            _scaled_capacities.emplace_back(node, capacities(node));
            Cd(node) = capacities(node) / options.mass_scaling;
        }
    }
    _periodic_report.scaled_nodes =
        static_cast<std::int64_t>(_scaled_capacities.size());
}

// Settling periods with the settling time step and, after the first, the
// slow nodes' capacities divided by mass_scaling, until a period meets the
// settling tolerance; the capacities are restored and the settling transient
// released before the reported periods.
void PeriodicState::settle(const PeriodicSettings& options,
                           SolverReport& total) {
    const auto start = Clock::now();
    begin_settling(options);
    try {
        const auto& resolved = _settling->resolved_settings();
        const int steps = static_cast<int>(std::lround(
            (resolved.end_time - resolved.start_time) / resolved.time_step));
        Phase phase{.runner = _settling.get(),
                    .time_step = resolved.time_step,
                    .steps = std::max(steps, 1),
                    .tolerance = options.settling_tolerance,
                    .max_periods = 1};
        bool settled = run_phase(phase, options, total);
        if (!settled && options.max_settling_periods > 1) {
            if (options.mass_scaling > 1.0) {
                scale_slow_nodes(options);
            }
            phase.max_periods = options.max_settling_periods - 1;
            settled = run_phase(phase, options, total);
        }
        if (!settled) {
            SPDLOG_LOGGER_INFO(get_logger(),
                               "{}: settling stopped after {} periods", name(),
                               _periodic_report.settling_periods);
        }
    } catch (...) {
        end_settling();
        _periodic_report.settling_time = seconds_since(start);
        throw;
    }
    end_settling();
    _periodic_report.settling_time = seconds_since(start);
}

void PeriodicState::solve() {
    if (!_initialized) {
        throw std::invalid_argument(
            std::string(name()) +
            " has not been initialized. Call initialize() before solve().");
    }
    const auto start = Clock::now();
    const PeriodicSettings options = _periodic;
    validate(options);
    const double span = _resolved.end_time - _resolved.start_time;
    check_whole_steps(span, _resolved.time_step);
    const bool settling =
        options.settling_time_step > 0.0 || options.mass_scaling > 1.0;
    if (options.settling_time_step > 0.0) {
        check_whole_steps(span, options.settling_time_step);
    }
    _operator_failed_warned = false;
    _periodic_report = PeriodicReport{};
    _periodic_report.method = options.method;
    _periodic_report.status = SolveStatus::FAILED;
    refresh_live_settings();
    _operator->apply_live_settings(_resolved);
    _operator_shifted->apply_live_settings(_resolved);

    SolverReport total;
    total.solver = std::string(name());
    auto& report = _periodic_report;
    bool converged = false;
    try {
        if (settling) {
            settle(options, total);
        }
        const Phase reported{.runner = nullptr,
                             .time_step = _resolved.time_step,
                             .steps = num_time_steps,
                             .tolerance = options.tolerance,
                             .max_periods = options.max_periods};
        converged = run_phase(reported, options, total);
    } catch (...) {
        // A period may have been refused before its heaters started.
        tmm.heaters().continue_next_solve(/*continues=*/false);
        report.solve_time = seconds_since(start);
        throw;
    }
    report.status =
        converged ? SolveStatus::CONVERGED : SolveStatus::NOT_CONVERGED;
    report.solve_time = seconds_since(start);

    total.status = converged && total.nonconverged_steps == 0
                       ? SolveStatus::CONVERGED
                       : SolveStatus::NOT_CONVERGED;
    total.solve_time = report.solve_time;
    total.memory = memory_now();
    _report = std::move(total);
    _converged = _report.status == SolveStatus::CONVERGED;
    if (!converged) {
        warn(std::format(
            "no periodic state after {} periods: the last one changed by {} K "
            "(node {}), predicted error {} K, load change {} K; see "
            "periodic_report()",
            report.periods, format_value(report.change()),
            change_node_text(report), format_value(report.predicted_error()),
            format_value(report.load_change())));
    }
}

void PeriodicState::check_whole_steps(double span, double time_step) const {
    const double steps =
        std::max(std::ceil((span - eps_time) / time_step), 1.0);
    if (std::abs((steps * time_step) - span) > eps_time) {
        throw std::invalid_argument(std::format(
            "{}: the period, end_time - start_time = {} s, is not a whole "
            "number of time steps of {} s: the periodic state takes equal "
            "steps over its period",
            name(), span, time_step));
    }
}

}  // namespace pycanha::solvers::transient
