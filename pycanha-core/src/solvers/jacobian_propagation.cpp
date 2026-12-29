#include "pycanha-core/solvers/jacobian_propagation.hpp"

#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "corrected_solver.hpp"
#include "formula_tangent.hpp"
#include "heater_tangent.hpp"
#include "linearized_network.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/dense_matrix_time_series.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "pycanha-core/utils/profiling.hpp"

namespace pycanha::solvers::sensitivity {

JacobianPropagation::JacobianPropagation(
    std::shared_ptr<ThermalMathematicalModel> tmm_shptr)
    : CrankNicolson(std::move(tmm_shptr), SolverType::JACOBIAN_PROPAGATION) {}

JacobianPropagation::~JacobianPropagation() = default;

void JacobianPropagation::prepare(bool log_warnings) {
    collect_parameter_names();
    CrankNicolson::prepare(log_warnings);
}

SolverMemory JacobianPropagation::memory_now() const {
    SolverMemory memory = CrankNicolson::memory_now();
    const auto parameters =
        static_cast<std::int64_t>(_derivative_parameter_names.size());
    // nd x parameters, also before initialize() sizes them: M with its last
    // value and its guess, the right-hand side, the start of the step (one or
    // two), the formulas' df/dp and dC/dp, and the solver's residual,
    // products and Krylov vectors (two iterations).
    constexpr std::int64_t dense_matrices = 17;
    const std::int64_t dense_bytes = static_cast<std::int64_t>(nd) *
                                     parameters *
                                     static_cast<std::int64_t>(sizeof(double));
    memory.matrix += dense_matrices * dense_bytes;
    // The JAC attribute holds one nd x parameters sample per output.
    memory.output += static_cast<std::int64_t>(num_outputs) *
                     (dense_bytes + static_cast<std::int64_t>(sizeof(double)));
    return memory;
}

void JacobianPropagation::initialize() {
    // The selection may have changed since an estimate_memory().
    collect_parameter_names();
    CrankNicolson::initialize();

    const auto count = to_idx(_derivative_parameter_names.size());
    auto& jacobian =
        output_model().get_matrix_attribute(DataModelAttribute::JAC);
    jacobian = DenseMatrixTimeSeries(nd, count);
    jacobian.reserve(to_sizet(num_outputs));

    _tangent = std::make_unique<detail::FormulaTangent>(
        tmm, _derivative_parameter_names, nd, nb);
    _heater_tangent = std::make_unique<detail::HeaterTangent>();
    if (const auto& left_out = _tangent->left_out(); left_out.count > 0U) {
        warn(std::to_string(left_out.count) +
             " derivatives of formulas with respect to temperatures are left "
             "out of the sensitivities (" +
             left_out.example + ")");
    }

    _mt = DenseJacobian::Zero(nd, count);
    _mb = DenseJacobian::Zero(nd, count);
    _corrected = std::make_unique<detail::CorrectedSolver>();
}

bool JacobianPropagation::fits_model() const noexcept {
    return CrankNicolson::fits_model() && formulas_unchanged();
}

bool JacobianPropagation::formulas_unchanged() const noexcept {
    return tmm.formulas().structure_version() == initialized_status().formulas;
}

void JacobianPropagation::check_formulas_unchanged(
    std::string_view callback) const {
    if (!formulas_unchanged()) {
        throw_formulas_changed(callback);
    }
}

void JacobianPropagation::throw_formulas_changed(
    std::string_view callback) const {
    std::string message = std::string(name()) + ": the formulas changed ";
    if (callback.empty()) {
        message += "after initialize()";
    } else {
        message += "in the ";
        message += callback;
        message += " callback";
    }
    message +=
        " (a formula added, removed or moved), and the derivatives come from "
        "the formulas initialize() read; call initialize() again";
    throw ModelChangedError(message);
}

void JacobianPropagation::collect_parameter_names() {
    _derivative_parameter_names = detail::selected_parameters(tmm, name());
    _parameter_names.clear();
    std::unordered_set<std::string> seen;
    for (const auto& formula : tmm.formulas().formulas()) {
        std::ranges::copy_if(formula->parameter_dependencies(),
                             std::back_inserter(_parameter_names),
                             [&seen](const std::string& dependency) {
                                 return seen.insert(dependency).second;
                             });
    }
}

void JacobianPropagation::evaluate_tangent() {
    PYCANHA_PROFILE_SCOPE("Formula derivatives");
    _tangent->evaluate(
        {.domain = Td,
         .boundary = Tb,
         .sigma = tnw.stefan_boltzmann(),
         .conductive_boundary = &KLdb,
         .radiative_boundary = &KRdb,
         .one_way_boundary = has_one_way() ? &_one_way.boundary : nullptr});
    _heater_tangent->evaluate(tmm, *_tangent, _mt);
}

void JacobianPropagation::warn_of_switches() {
    const auto& heaters = tmm.heaters();
    if (!heaters.active) {
        return;
    }
    const std::vector<std::string> names = heaters.names();
    const auto switches = [&heaters](const std::string& heater) {
        const auto* thermostat = heaters.find_thermostat(heater);
        return thermostat != nullptr &&
               thermostat->transient_mode == TransientMode::ON_OFF;
    };
    const auto first = std::ranges::find_if(names, switches);
    if (first != names.end()) {
        warn(std::format(
            "the derivatives take the steps where {} ON_OFF thermostats switch "
            "(one is '{}') as fixed",
            std::ranges::count_if(names, switches), *first));
    }
}

void JacobianPropagation::begin_jacobian_step() {
    // The start of the step: the formulas applied at T^n, the network
    // linearized there (it holds A^n + 2C^n/dt), f^n and C^n stored.
    evaluate_tangent();
    PYCANHA_PROFILE_SCOPE("Jacobian start of step");
    const auto& tangent = *_tangent;
    // df^n/dp = J^n M^n + (df/dp)^n, with J^n = -A^n + df/dT of the
    // formulas.
    _network->multiply(_mt, _mb);
    _mb = (_capacity_diagonal.asDiagonal() * _mt) - _mb;
    if (tangent.follows_temperatures()) {
        _mb.noalias() += tangent.heat_temperatures() * _mt;
    }
    _mb += tangent.heat_parameters();
    if (!_heater_tangent->empty()) {
        _mb.noalias() += _heater_tangent->heat_temperatures() * _mt;
        _mb += _heater_tangent->heat_parameters();
    }
    // dC^n/dp = dC/dT M^n + (dC/dp)^n.
    DenseJacobian capacity_change = tangent.capacity_parameters();
    if (tangent.follows_temperatures()) {
        capacity_change.noalias() += tangent.capacity_temperatures() * _mt;
    }

    if (_resolved.capacity_scheme == CapacityScheme::AVERAGE_CAPACITY) {
        // An arithmetic node leaves out its heat flow at the start.
        _start_heat_change = _start_rate_weight.asDiagonal() * _mb;
        _start_capacity_change = std::move(capacity_change);
        return;
    }
    // The start rate f^n / C^n and its derivatives (df^n/dp - T'^n dC^n/dp)
    // / C^n, where the step uses it: a node with capacity at the start.
    for (Index row = 0; row < nd; ++row) {
        if ((_start_rate_weight(row) == 0.0) || (_capacities_n0(row) <= 0.0)) {
            _start_rate(row) = 0.0;
            _start_rate_change.row(row).setZero();
            continue;
        }
        const double rate = _kt_q_n0(row) / _capacities_n0(row);
        _start_rate(row) = rate;
        _start_rate_change.row(row) =
            (_mb.row(row) - (rate * capacity_change.row(row))) /
            _capacities_n0(row);
    }
}

void JacobianPropagation::finish_jacobian_step() {
    // The end of the step: the temperatures converged, the formulas and the
    // network (A + D, its factors) as the last iteration left them.
    evaluate_tangent();
    const auto& tangent = *_tangent;
    const VectorXd change_rate = (Td - _t_n0) / _step;
    // The factor of dC in the step's residual.
    VectorXd capacity_factor;
    if (_resolved.capacity_scheme == CapacityScheme::AVERAGE_CAPACITY) {
        // (C^n + C)/dt (T - T^n) = w f^n + f: D holds (C^n + C)/dt.
        capacity_factor = change_rate;
        _mb = _capacity_diagonal.asDiagonal() * _mt;
        _mb -= change_rate.asDiagonal() *
               (_start_capacity_change + tangent.capacity_parameters());
        _mb += _start_heat_change + tangent.heat_parameters();
    } else {
        // 2C/dt (T - T^n) = C T'^n + f: D holds 2C/dt.
        capacity_factor = (2.0 * change_rate) - _start_rate;
        _mb = _capacities.asDiagonal() *
              (((2.0 / _step) * _mt) + _start_rate_change);
        _mb += tangent.heat_parameters();
        _mb -= capacity_factor.asDiagonal() * tangent.capacity_parameters();
    }
    const bool heated = !_heater_tangent->empty();
    if (heated) {
        _mb += _heater_tangent->heat_parameters();
    }

    PYCANHA_PROFILE_SCOPE("Jacobian solve");
    // The tangent A + D + diag(factor) dC/dT - df/dT: the network's matrix
    // and what the formulas of the temperatures and the heaters add to it.
    const bool follows = tangent.follows_temperatures() || heated;
    if (follows) {
        _uncovered = -tangent.heat_temperatures();
        if (heated) {
            _uncovered -= _heater_tangent->heat_temperatures();
        }
        if (tangent.capacity_temperatures().nonZeros() > 0) {
            _uncovered += SpMatRow(capacity_factor.asDiagonal() *
                                   tangent.capacity_temperatures());
        }
    }
    const detail::MatrixProduct multiply =
        [this, follows](const Eigen::MatrixXd& /*preimage*/,
                        const Eigen::MatrixXd& block,
                        Eigen::MatrixXd& product) {
            PYCANHA_PROFILE_SCOPE("Jacobian solve: product");
            _network->multiply(block, product);
            if (follows) {
                product.noalias() += _uncovered * block;
            }
        };
    // The derivatives change smoothly along the run: extrapolated, they
    // leave a residual of their second difference alone.
    _guess = _mt;
    if (_step_before > 0.0) {
        _guess += (_step / _step_before) * (_mt - _mt_before);
    }
    _mt_before = _mt;
    _step_before = _step;
    // The matrix belongs to temperatures up to `tolerance` [K] from the
    // converged ones, which already moves it by about a hundredth of that
    // (4 sigma T^3 by 3/T per kelvin): solving closer gains nothing.
    detail::CorrectedLimits limits{
        .aim = std::clamp(0.01 * _resolved.tolerance, 1e-12, 1e-6),
        .most_solves = 20};
    const std::string solve_name = std::string(name()) + ": jacobian solve";
    detail::CorrectedSolve outcome = _corrected->solve(
        *_network, multiply, _mb, _guess, limits, _mt, solve_name);
    if (!outcome.converged) {
        // Not on these factors: on those of the matrix itself, where only
        // the formulas and the heaters are left to iterate on.
        factorize_matrix();
        limits.most_solves = 300;
        outcome = _corrected->solve(*_network, multiply, _mb, _guess, limits,
                                    _mt, solve_name);
    }
    if (!outcome.converged) {
        throw std::runtime_error(
            std::format("{} did not converge (relative residual {:.1e})",
                        solve_name, outcome.residual));
    }
    _heater_tangent->end_step(tangent, _mt);
    judge_factors(outcome.solves);
}

void JacobianPropagation::factors_renewed() noexcept {
    _renew_factors = false;
    _factors_step = _step;
    _extra_columns = 0.0;
}

void JacobianPropagation::factorize_matrix() {
    _network->discard_factors();
    VectorXd rhs = VectorXd::Ones(nd);
    VectorXd solution = VectorXd::Zero(nd);
    const auto start = Clock::now();
    if (!_network->solve(rhs, solution).succeeded) {
        throw std::runtime_error(std::string(name()) +
                                 ": factorization failed (" +
                                 _network->error_message() + ")");
    }
    record_linear_solve(start, /*factorized=*/true);
    factors_renewed();
}

void JacobianPropagation::judge_factors(int solves) {
    _extra_columns += static_cast<double>(solves - 1) *
                      static_cast<double>(_derivative_parameter_names.size());
    // What a factorization costs in solved columns: about a quarter of the
    // entries per row of the factors, from a sparse plate (15 columns at 54
    // entries) to a full matrix (n / 3 at n).
    constexpr double bytes_per_column = 4.0 * sizeof(double);
    const double factorization =
        static_cast<double>(_network->factor_bytes()) /
        (bytes_per_column * static_cast<double>(std::max<Index>(nd, 1)));
    if (_extra_columns > factorization) {
        _renew_factors = true;
    }
}

bool JacobianPropagation::solve_on_held_factors() {
    PYCANHA_PROFILE_SCOPE("Solve on held factors");
    // K dT = b - K T on the factors of an earlier K. What the change leaves
    // of the residual says how far the two matrices are apart, before the
    // temperatures take it.
    constexpr double far = 0.1;
    build_rhs();
    _network->multiply(Td, _a_times_t);
    _change_rhs = _rhs - _a_times_t;
    const double residual = _change_rhs.cwiseAbs().maxCoeff();
    if (residual == 0.0) {
        Td_solver = Td;
        return true;
    }
    const auto start = Clock::now();
    _change.setZero(nd, 1);
    if (!_network->solve(_change_rhs, _change)) {
        return false;
    }
    record_linear_solve(start, /*factorized=*/false);
    _network->multiply(_change, _change_product);
    _change_product = _rhs - _a_times_t - _change_product.col(0);
    if (!(_change_product.cwiseAbs().maxCoeff() <= far * residual)) {
        return false;
    }
    Td_solver = Td + _change.col(0);
    return true;
}

void JacobianPropagation::solve_temperatures() {
    // A longer or shorter step moves the whole diagonal of the matrix.
    constexpr double step_change = 0.1;
    if (std::abs(_step - _factors_step) > step_change * _factors_step) {
        _renew_factors = true;
    }
    // Changes that shrink by less than this factor per iteration are worth
    // new factors, which may help a node its residual does not show.
    constexpr double slow = 0.1;
    int iterations = 0;
    bool converged = false;
    double last_change = 0.0;
    for (solver_iter = 0; solver_iter < _resolved.max_iterations;
         ++solver_iter) {
        iterations = solver_iter + 1;
        _iteration = iterations;
        callback_solver_loop();
        check_formulas_unchanged("solver loop");
        build_conductance_matrix();
        build_heat_flux();
        if (_renew_factors || !solve_on_held_factors()) {
            solve_step();
            factors_renewed();
        }

        converged = temperature_convergence_check();

        {
            PYCANHA_PROFILE_SCOPE("Write Td in TMM");
            Td = Td_solver;
        }

        if (converged || only_lost_nodes_change()) {
            break;
        }
        if ((solver_iter > 0) && !(max_dT <= slow * last_change)) {
            _renew_factors = true;
        }
        last_change = max_dT;
    }
    record_step_iterations(time_iter, time, iterations, converged);
    _inside_step = false;
}

void JacobianPropagation::solve() {
    // Throws first when the solver is not initialised.
    restart_solve();
    check_formulas_unchanged({});
    const auto start = Clock::now();
    begin_solve_report();
    refresh_live_settings();
    _network->apply_live_settings(_resolved);
    _network->begin_solve();
    SPDLOG_LOGGER_INFO(get_logger(), "{} solving...", name());

    const FormulaExecutionGuard formula_execution(*this);
    start_output();

    const auto count = to_idx(_derivative_parameter_names.size());
    auto& jacobian =
        output_model().get_matrix_attribute(DataModelAttribute::JAC);
    jacobian = DenseMatrixTimeSeries(nd, count);
    jacobian.reserve(to_sizet(num_outputs));
    _mt.setZero();
    _heater_tangent->begin_solve();
    warn_of_switches();
    _step_before = 0.0;
    _renew_factors = true;
    // The capacity scheme may change between solves.
    if (_resolved.capacity_scheme == CapacityScheme::AVERAGE_CAPACITY) {
        _start_heat_change.setZero(nd, count);
        _start_capacity_change.setZero(nd, count);
        _start_rate.resize(0);
        _start_rate_change.resize(0, 0);
    } else {
        _start_rate.setZero(nd);
        _start_rate_change.setZero(nd, count);
        _start_heat_change.resize(0, 0);
        _start_capacity_change.resize(0, 0);
    }

    callback_transient_time_change();
    check_formulas_unchanged("time change");
    callback_solver_loop();
    check_formulas_unchanged("solver loop");
    outputs_first_last();
    save_jacobian_data();

    for (time_iter = 0; time_iter < num_time_steps; ++time_iter) {
        _iteration = 0;
        set_step_length();
        callback_solver_loop();
        check_formulas_unchanged("solver loop");
        build_conductance_matrix();
        build_heat_flux();
        store_heat_flux_at_n0();
        begin_jacobian_step();

        advance_time();
        callback_transient_time_change();
        check_formulas_unchanged("time change");

        solve_temperatures();
        finish_jacobian_step();

        callback_transient_after_timestep();
        check_formulas_unchanged("after time step");
        outputs();
        if (output_due()) {
            save_jacobian_data();
        }
    }

    outputs_first_last();
    save_jacobian_data();
    finish_solve_report(start);
}

void JacobianPropagation::save_jacobian_data() {
    auto& output_series =
        output_model().get_matrix_attribute(DataModelAttribute::JAC);
    if ((output_series.num_timesteps() > 0) &&
        (std::abs(output_series.time_at(output_series.num_timesteps() - 1) -
                  time) <= eps_time)) {
        output_series.at(output_series.num_timesteps() - 1) = _mt;
        return;
    }

    output_series.push_back(time, _mt);
}

}  // namespace pycanha::solvers::sensitivity
