#include "pycanha-core/solvers/steady_state.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "energy_balance.hpp"
#include "factorizer.hpp"
#include "linearized_network.hpp"
#include "memory.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formula_kind.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "pycanha-core/utils/profiling.hpp"

namespace pycanha::solvers::steady {

namespace {

// What each selected parameter changes in the network: d(entity)/d(parameter)
// of every formula that reads only parameters, collected as
// JacobianPropagation does.
struct ParameterChanges {
    std::vector<std::string> names;
    // Per parameter: the upper triangle among the diffusive nodes, and the
    // diffusive x boundary block.
    std::vector<SpMatRow> conductive;
    std::vector<SpMatRow> conductive_boundary;
    std::vector<SpMatRow> radiative;
    std::vector<SpMatRow> radiative_boundary;
    // Diffusive nodes x parameters.
    Eigen::MatrixXd heat;
    // Boundary nodes x parameters.
    Eigen::MatrixXd boundary_temperature;
};

[[nodiscard]] bool is_heat_flux_entity(EntityType type) {
    return type == EntityType::qs || type == EntityType::qa ||
           type == EntityType::qe || type == EntityType::qi ||
           type == EntityType::qr;
}

[[nodiscard]] Index node_index(const Nodes& nodes, NodeNum node_num) {
    const auto resolved = nodes.get_idx_from_node_num(node_num);
    if (!resolved.has_value()) {
        throw std::invalid_argument(
            "A parameter formula references the missing node " +
            std::to_string(node_num));
    }
    return *resolved;
}

void add_change(const Entity& entity, Index column, double value,
                const Nodes& nodes, Index nd, ParameterChanges& changes) {
    const auto type = entity.type();
    const auto parameter = to_sizet(column);
    if (type == EntityType::gl || type == EntityType::gr) {
        const bool conductive = type == EntityType::gl;
        const Index first = node_index(nodes, entity.node_1());
        const Index second = node_index(nodes, entity.node_2());
        if (first < nd && second < nd) {
            auto& matrix = conductive ? changes.conductive[parameter]
                                      : changes.radiative[parameter];
            matrix.coeffRef(std::min(first, second), std::max(first, second)) +=
                value;
        } else if ((first < nd) != (second < nd)) {
            auto& matrix = conductive ? changes.conductive_boundary[parameter]
                                      : changes.radiative_boundary[parameter];
            const Index diffusive = (first < nd) ? first : second;
            const Index boundary = (first < nd) ? second : first;
            matrix.coeffRef(diffusive, boundary - nd) += value;
        }
        // Between two boundary nodes: no effect on the diffusive nodes.
        return;
    }
    const Index index = node_index(nodes, entity.node_1());
    if (is_heat_flux_entity(type)) {
        if (index < nd) {
            changes.heat(index, column) += value;
        }
        return;
    }
    if (type == EntityType::t && index >= nd) {
        changes.boundary_temperature(index - nd, column) += value;
    }
    // A capacity, or the start temperature of a diffusive node: no effect on
    // a steady state.
}

// The selected derivative parameters, in their order. Each must be read by a
// formula that reads only parameters, and by none that also reads entities.
[[nodiscard]] std::vector<std::string> selected_parameter_names(
    const ThermalMathematicalModel& model) {
    std::unordered_set<std::string> produced;
    // Parameter -> target of the first formula that reads it together with
    // entities. Such a formula has no derivatives, so its share of the
    // sensitivity would be missing without an error.
    std::unordered_map<std::string, std::string> read_with_entities;
    for (const auto& formula : model.formulas().formulas()) {
        const auto& dependencies = formula->parameter_dependencies();
        if (formula->kind() != FormulaKind::Parameters) {
            for (const auto& dependency : dependencies) {
                if (!read_with_entities.contains(dependency)) {
                    read_with_entities.emplace(
                        dependency, formula->entity().string_representation());
                }
            }
            continue;
        }
        produced.insert(dependencies.begin(), dependencies.end());
    }

    std::vector<std::string> names;
    for (const auto& name :
         model.formulas().parameters_with_derivatives().parameter_names()) {
        if (!produced.contains(name)) {
            throw std::invalid_argument(
                "Derivative parameter '" + name +
                "' is not read by any formula that reads only parameters");
        }
        const auto mixed = read_with_entities.find(name);
        if (mixed != read_with_entities.end()) {
            throw std::invalid_argument(
                "Derivative parameter '" + name +
                "' is also read by the formula of " + mixed->second +
                ", which reads entities and has no derivatives");
        }
        names.push_back(name);
    }
    if (names.empty()) {
        throw std::invalid_argument(
            "SteadyState::jacobian() requires at least one selected "
            "derivative parameter");
    }
    return names;
}

ParameterChanges collect_parameter_changes(ThermalMathematicalModel& model,
                                           Index nd, Index nb) {
    ParameterChanges changes;
    changes.names = selected_parameter_names(model);

    const std::size_t count = changes.names.size();
    changes.conductive.assign(count, SpMatRow(nd, nd));
    changes.conductive_boundary.assign(count, SpMatRow(nd, nb));
    changes.radiative.assign(count, SpMatRow(nd, nd));
    changes.radiative_boundary.assign(count, SpMatRow(nd, nb));
    changes.heat = Eigen::MatrixXd::Zero(nd, to_idx(count));
    changes.boundary_temperature = Eigen::MatrixXd::Zero(nb, to_idx(count));

    std::unordered_map<std::string, Index> columns;
    for (std::size_t column = 0; column < count; ++column) {
        columns.emplace(changes.names[column], to_idx(column));
    }

    for (const auto& formula : model.formulas().formulas()) {
        if (formula->kind() != FormulaKind::Parameters) {
            continue;
        }
        formula->calculate_derivatives();
        const auto* derivatives = formula->get_derivative_values();
        if ((derivatives == nullptr) || derivatives->empty()) {
            continue;
        }
        const auto& dependencies = formula->parameter_dependencies();
        if (dependencies.size() != derivatives->size()) {
            throw std::invalid_argument(
                "Formula derivative metadata size mismatch for " +
                formula->entity().string_representation());
        }
        for (std::size_t dependency = 0; dependency < dependencies.size();
             ++dependency) {
            const auto found = columns.find(dependencies[dependency]);
            if (found != columns.end()) {
                if (formula->entity().type() == EntityType::gf) {
                    throw std::invalid_argument(
                        "Derivative parameter '" + dependencies[dependency] +
                        "' is read by the formula of " +
                        formula->entity().string_representation() +
                        ": a one-way coupling has no derivatives here");
                }
                add_change(formula->entity(), found->second,
                           derivatives->at(dependency), model.nodes(), nd,
                           changes);
            }
        }
    }
    return changes;
}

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

// dR_i += sum_j dG_ij (x_j - x_i) over the diffusive nodes j (the upper
// triangle `domain`) and the boundary nodes (`boundary`).
void add_coupling_change(const SpMatRow& domain, const SpMatRow& boundary,
                         const Eigen::VectorXd& x_domain,
                         const Eigen::VectorXd& x_boundary,
                         Eigen::VectorXd& change) {
    const auto symmetric = domain.selfadjointView<Eigen::Upper>();
    const Eigen::VectorXd row_sums =
        (symmetric * Eigen::VectorXd::Ones(domain.rows())) +
        (boundary * Eigen::VectorXd::Ones(boundary.cols()));
    change.noalias() += symmetric * x_domain;
    change.noalias() += boundary * x_boundary;
    change -= row_sums.cwiseProduct(x_domain);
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
                "singular: a group of diffusive nodes has no conductive or "
                "radiative path to a boundary node.",
                name(), _symmetric ? "Cholesky" : "LU",
                _network->error_message());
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
            "singular: a group of diffusive nodes has no conductive or "
            "radiative path to a boundary node.",
            name(), _network->perturbed_pivots());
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
        return;
    }
    const auto start = Clock::now();
    begin_solve_report();
    refresh_live_settings();
    _network->apply_live_settings(_resolved);
    _network->begin_solve();
    SPDLOG_LOGGER_INFO(get_logger(), "{} solving...", name());

    const FormulaExecutionGuard formula_execution(*this);
    // No callback runs before the first linear solve: the retracer provides
    // the starting couplings and internal load here.
    begin_retracer();
    begin_relaxation();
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
            finish_solve_report(start, /*failed=*/true);
            return;
        }

        if (_resolved.reuse_factors) {
            dTd = Td_solver;
        } else {
            dTd = Td_solver - Td;
        }
        // Tested on the whole change, whatever the relaxation: a small
        // factor would otherwise pass the tolerance on a loop far from its
        // solution.
        max_dT = dTd.cwiseAbs().maxCoeff();
        const bool within_tolerance = max_dT < _resolved.tolerance;
        const double factor = relaxation_factor(within_tolerance);
        if (factor < 1.0) {
            Td += factor * dTd;
        } else if (_resolved.reuse_factors) {
            Td += dTd;
        } else {
            Td = Td_solver;
        }
        // Judged now, against the trace this solve used: the callback below
        // may trace again at the new temperatures.
        const bool accepted =
            within_tolerance && retracer_accepts() && residual_accepts();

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
    }

    record_steady_iterations(iterations_done, converged);
    record_balance();
    record_retracer();
    finish_solve_report(start);
    end_retracer();
}

void SteadyState::start_positive() {
    constexpr double fallback = 273.15;
    constexpr std::int64_t listed_nodes = 10;
    double hottest = 0.0;
    if (nb > 0) {
        hottest = std::max(hottest, Tb.maxCoeff());
    }
    if (nd > 0) {
        hottest = std::max(hottest, Td.maxCoeff());
    }
    const double start = hottest > 0.0 ? hottest : fallback;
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

bool SteadyState::residual_accepts() {
    return !(_resolved.residual_tolerance > 0.0) ||
           relative_residual_now() <= _resolved.residual_tolerance;
}

void SteadyState::record_balance() {
    if (nd == 0) {
        return;
    }
    sum_loads();
    const detail::EnergyBalance balance = network_balance(
        KLdd, KLdb, KRdd, KRdb, _one_way, tnw.stefan_boltzmann(), Td, Tb, Qd);
    Index node = 0;
    _report.max_residual = balance.net.cwiseAbs().maxCoeff(&node);
    _report.max_residual_node = tmm.nodes().node_label_from_idx(node);
    _report.max_relative_residual =
        detail::largest_relative_residual(balance).value;
    _report.energy_imbalance = balance.net.sum();
    _report.relative_imbalance =
        balance.external > 0.0
            ? std::abs(_report.energy_imbalance) / balance.external
            : 0.0;
}

void SteadyState::factorize_tangent() {
    if (!_initialized) {
        throw std::logic_error(std::string(name()) +
                               ": initialize() and solve() before jacobian() "
                               "or linear_response()");
    }
    if (!_converged) {
        throw std::logic_error(std::string(name()) +
                               ": the last solve() did not converge, so its "
                               "temperatures are not a steady state");
    }
    if (_tangent_factorized) {
        return;
    }
    PYCANHA_PROFILE_SCOPE("Steady state tangent");
    if (const std::string found = following_formulas(); !found.empty()) {
        SPDLOG_LOGGER_WARN(get_logger(),
                           "{}: {}; the tangent of jacobian() and "
                           "linear_response() leaves out how they change "
                           "with the temperatures",
                           name(), found);
    }
    // The last iteration linearized the network at the temperatures before
    // its change: linearize again at the converged ones, which gives the
    // exact tangent A = -dR/dT, and factorize it (no iteration on older
    // factors).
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
    ParameterChanges changes = collect_parameter_changes(tmm, nd, nb);
    const auto count = to_idx(changes.names.size());

    const double sigma = tnw.stefan_boltzmann();
    const VectorXd t4_domain = sigma * Td.array().square().square();
    const VectorXd t4_boundary = sigma * Tb.array().square().square();
    const VectorXd t3_boundary = (4.0 * sigma) * Tb.array().cube();

    // dR/dp: the couplings' change with x = T (conductive) or sigma T^4
    // (radiative), the heat loads, and (GL_ib + 4 sigma GR_ib T_b^3) dT_b for
    // a boundary temperature.
    Eigen::MatrixXd rhs(nd, count);
    for (Index column = 0; column < count; ++column) {
        const auto parameter = to_sizet(column);
        VectorXd change = changes.heat.col(column);
        add_coupling_change(changes.conductive[parameter],
                            changes.conductive_boundary[parameter], Td, Tb,
                            change);
        add_coupling_change(changes.radiative[parameter],
                            changes.radiative_boundary[parameter], t4_domain,
                            t4_boundary, change);
        const VectorXd boundary_change =
            changes.boundary_temperature.col(column);
        change.noalias() += KLdb * boundary_change;
        change.noalias() += KRdb * t3_boundary.cwiseProduct(boundary_change);
        rhs.col(column) = change;
    }

    Eigen::MatrixXd derivatives = solve_tangent(rhs, "derivative");
    _derivative_parameter_names = std::move(changes.names);
    return derivatives;
}

Eigen::MatrixXd SteadyState::solve_tangent(const Eigen::MatrixXd& rhs,
                                           std::string_view what) {
    // A zero column is solved by a zero column. It is left out of the solve:
    // with reuse_factors, PARDISO's iteration on the factors fails on a zero
    // right-hand side (error -4), as in solve().
    std::vector<Index> nonzero;
    for (Index column = 0; column < rhs.cols(); ++column) {
        if (!rhs.col(column).isZero(0.0)) {
            nonzero.push_back(column);
        }
    }
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(nd, rhs.cols());
    if (nonzero.empty()) {
        return result;
    }
    Eigen::MatrixXd packed(nd, to_idx(nonzero.size()));
    for (std::size_t k = 0; k < nonzero.size(); ++k) {
        packed.col(to_idx(k)) = rhs.col(nonzero[k]);
    }
    Eigen::MatrixXd solution = Eigen::MatrixXd::Zero(nd, packed.cols());
    if (!_network->solve(packed, solution)) {
        throw std::runtime_error(std::string(name()) + ": the " +
                                 std::string(what) + " solve failed (" +
                                 _network->error_message() + ")");
    }
    for (std::size_t k = 0; k < nonzero.size(); ++k) {
        result.col(nonzero[k]) = solution.col(to_idx(k));
    }
    return result;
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
    return solve_tangent(heat, "response");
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
