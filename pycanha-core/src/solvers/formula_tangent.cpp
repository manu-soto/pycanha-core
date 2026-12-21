#include "formula_tangent.hpp"

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "linearized_network.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formula_derivatives.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace pycanha::solvers::detail {

namespace {

[[nodiscard]] bool is_heat_flux_entity(EntityType type) {
    return type == EntityType::qs || type == EntityType::qa ||
           type == EntityType::qe || type == EntityType::qi ||
           type == EntityType::qr;
}

// The index of the node with key `key`, or -1.
[[nodiscard]] Index node_index(const Nodes& nodes, NodeKey key) {
    return nodes
        .get_idx_from_node_num(node_key::number(key), node_key::submodel(key))
        .value_or(-1);
}

[[nodiscard]] Index to_index(std::uint32_t value) {
    return static_cast<Index>(value);
}

}  // namespace

std::vector<std::string> selected_parameters(
    const ThermalMathematicalModel& model, std::string_view solver) {
    const auto& formulas = model.formulas();
    std::unordered_set<std::string> read;
    for (const auto& formula : formulas.formulas()) {
        const auto& dependencies = formula->parameter_dependencies();
        read.insert(dependencies.begin(), dependencies.end());
    }
    std::vector<std::string> names;
    for (const auto& name :
         formulas.parameters_with_derivatives().parameter_names()) {
        if (!read.contains(name)) {
            throw std::invalid_argument("Derivative parameter '" + name +
                                        "' is not read by any formula");
        }
        names.push_back(name);
    }
    if (names.empty()) {
        throw std::invalid_argument(
            std::string(solver) +
            " requires at least one selected derivative parameter");
    }
    return names;
}

FormulaTangent::FormulaTangent(ThermalMathematicalModel& model,
                               const std::vector<std::string>& parameters,
                               Index nd, Index nb)
    : _derivatives(model.formulas().compile_derivatives(parameters)),
      _nodes(&model.nodes()),
      _nd(nd),
      _nb(nb) {
    const auto items = _derivatives.items();
    _targets.reserve(items.size());
    for (const auto& item : items) {
        _targets.push_back(resolve_target(item.target));
        _sets_boundary_temperatures =
            _sets_boundary_temperatures ||
            (_targets.back().role == Role::BOUNDARY_TEMPERATURE);
    }
    const auto inputs = _derivatives.inputs();
    _inputs.reserve(inputs.size());
    for (const auto& input : inputs) {
        _inputs.push_back(resolve_input(input));
        _follows_temperatures =
            _follows_temperatures ||
            (_inputs.back().variable == Variable::TEMPERATURE);
    }
    _accumulator.assign(to_sizet(nd), 0.0);
    _touched_flag.assign(to_sizet(nd), 0U);

    const auto count = to_idx(parameters.size());
    _heat_parameters = Eigen::MatrixXd::Zero(nd, count);
    _capacity_parameters = Eigen::MatrixXd::Zero(nd, count);
    _boundary_parameters = Eigen::MatrixXd::Zero(nb, count);
    _heat_temperatures.resize(nd, nd);
    _capacity_temperatures.resize(nd, nd);
}

FormulaTangent::Target FormulaTangent::resolve_target(
    const Entity& target) const {
    const auto type = target.type();
    Target resolved{.role = Role::NONE,
                    .first = node_index(*_nodes, target.key_1()),
                    .second = -1};
    switch (type) {
        case EntityType::gl:
        case EntityType::gr:
        case EntityType::gf:
            resolved.second = node_index(*_nodes, target.key_2());
            resolved.role = (type == EntityType::gl)   ? Role::CONDUCTIVE
                            : (type == EntityType::gr) ? Role::RADIATIVE
                                                       : Role::ONE_WAY;
            break;
        case EntityType::c:
            resolved.role = Role::CAPACITY;
            break;
        case EntityType::t:
            // A formula of a diffusive temperature is left out.
            if (resolved.first >= _nd) {
                resolved.role = Role::BOUNDARY_TEMPERATURE;
            }
            break;
        default:
            if (is_heat_flux_entity(type)) {
                resolved.role = Role::HEAT;
            }
            break;
    }
    return resolved;
}

FormulaTangent::Input FormulaTangent::resolve_input(
    const FormulaDerivatives::Input& input) const {
    using Kind = FormulaDerivatives::Input::Kind;
    if (input.kind == Kind::PARAMETER) {
        return {.variable = Variable::PARAMETER,
                .index = to_index(input.index)};
    }
    // A temperature is a variable when its node is diffusive, also when a
    // formula sets it (the solver does); a boundary temperature is one
    // through the formula that sets it, if any.
    Index node = -1;
    if (input.kind == Kind::TEMPERATURE) {
        node = node_index(*_nodes, input.node);
    } else {
        const auto& source = _derivatives.items()[input.index].target;
        if (source.type() != EntityType::t) {
            return {.variable = Variable::FORMULA,
                    .index = to_index(input.index)};
        }
        node = node_index(*_nodes, source.key_1());
        if (_targets[input.index].role == Role::BOUNDARY_TEMPERATURE) {
            return {.variable = Variable::FORMULA,
                    .index = to_index(input.index)};
        }
    }
    if ((node >= 0) && (node < _nd)) {
        return {.variable = Variable::TEMPERATURE, .index = node};
    }
    return {.variable = Variable::CONSTANT, .index = 0};
}

void FormulaTangent::accumulate(Index node, double value) {
    const auto position = to_sizet(node);
    if (_touched_flag[position] == 0U) {
        _touched_flag[position] = 1U;
        _touched.push_back(node);
    }
    _accumulator[position] += value;
}

void FormulaTangent::accumulate_totals() {
    const auto items = _derivatives.items();
    const auto values = _derivatives.values();
    _total_parameters.setZero(to_idx(items.size()),
                              to_idx(_derivatives.parameter_names().size()));
    _temperature_first.clear();
    _temperature_node.clear();
    _temperature_value.clear();
    for (std::size_t item = 0U; item < items.size(); ++item) {
        _temperature_first.push_back(_temperature_node.size());
        const auto row = to_idx(item);
        const std::uint32_t end = items[item].first + items[item].count;
        for (std::uint32_t input = items[item].first; input < end; ++input) {
            const double value = values[input];
            const Input& variable = _inputs[input];
            if (variable.variable == Variable::PARAMETER) {
                _total_parameters(row, variable.index) += value;
            } else if (variable.variable == Variable::TEMPERATURE) {
                accumulate(variable.index, value);
            } else if (variable.variable == Variable::FORMULA) {
                // An earlier formula: its totals are complete.
                const auto source = to_sizet(variable.index);
                _total_parameters.row(row) +=
                    value * _total_parameters.row(variable.index);
                for (std::size_t entry = _temperature_first[source];
                     entry < _temperature_first[source + 1U]; ++entry) {
                    accumulate(_temperature_node[entry],
                               value * _temperature_value[entry]);
                }
            }
        }
        for (const Index node : _touched) {
            const auto position = to_sizet(node);
            _temperature_node.push_back(node);
            _temperature_value.push_back(_accumulator[position]);
            _accumulator[position] = 0.0;
            _touched_flag[position] = 0U;
        }
        _touched.clear();
    }
    _temperature_first.push_back(_temperature_node.size());
}

void FormulaTangent::add_heat_row(Index row, double factor, std::size_t item) {
    if ((row < 0) || (row >= _nd) || (factor == 0.0)) {
        return;
    }
    _heat_parameters.row(row) += factor * _total_parameters.row(to_idx(item));
    for (std::size_t entry = _temperature_first[item];
         entry < _temperature_first[item + 1U]; ++entry) {
        _heat_entries.emplace_back(row, _temperature_node[entry],
                                   factor * _temperature_value[entry]);
    }
}

void FormulaTangent::add_capacity_row(Index row, std::size_t item) {
    if ((row < 0) || (row >= _nd)) {
        return;
    }
    _capacity_parameters.row(row) += _total_parameters.row(to_idx(item));
    for (std::size_t entry = _temperature_first[item];
         entry < _temperature_first[item + 1U]; ++entry) {
        _capacity_entries.emplace_back(row, _temperature_node[entry],
                                       _temperature_value[entry]);
    }
}

void FormulaTangent::add_boundary_row(Index node, std::size_t item) {
    const Index row = node - _nd;
    _boundary_parameters.row(row) += _total_parameters.row(to_idx(item));
    for (std::size_t entry = _temperature_first[item];
         entry < _temperature_first[item + 1U]; ++entry) {
        _boundary_entries.emplace_back(row, _temperature_node[entry],
                                       _temperature_value[entry]);
    }
}

void FormulaTangent::scatter(const State& state) {
    const auto temperature = [&state, this](Index node) {
        return node < _nd ? state.domain(node) : state.boundary(node - _nd);
    };
    const auto emission = [&state, &temperature](Index node) {
        const double value = temperature(node);
        return state.sigma * value * value * value * value;
    };
    for (std::size_t item = 0U; item < _targets.size(); ++item) {
        const Target& target = _targets[item];
        switch (target.role) {
            case Role::CONDUCTIVE: {
                const double change =
                    temperature(target.second) - temperature(target.first);
                add_heat_row(target.first, change, item);
                add_heat_row(target.second, -change, item);
                break;
            }
            case Role::RADIATIVE: {
                const double change =
                    emission(target.second) - emission(target.first);
                add_heat_row(target.first, change, item);
                add_heat_row(target.second, -change, item);
                break;
            }
            case Role::ONE_WAY:
                // From the first node to the second, downstream.
                add_heat_row(
                    target.second,
                    temperature(target.first) - temperature(target.second),
                    item);
                break;
            case Role::HEAT:
                add_heat_row(target.first, 1.0, item);
                break;
            case Role::CAPACITY:
                add_capacity_row(target.first, item);
                break;
            case Role::BOUNDARY_TEMPERATURE:
                add_boundary_row(target.first, item);
                break;
            case Role::NONE:
                break;
        }
    }
}

void FormulaTangent::add_boundary_temperatures(const State& state) {
    // A boundary temperature reaches the diffusive nodes through its
    // couplings: df_i/dT_b = GL_ib + 4 sigma GR_ib T_b^3 + GF(b -> i).
    const Eigen::VectorXd t3_boundary =
        (4.0 * state.sigma) * state.boundary.array().cube();
    SparseRows coupling = *state.conductive_boundary;
    coupling += (*state.radiative_boundary) * t3_boundary.asDiagonal();
    if (state.one_way_boundary != nullptr) {
        coupling += *state.one_way_boundary;
    }
    _heat_parameters.noalias() += coupling * _boundary_parameters;
    if (!_boundary_entries.empty()) {
        SparseRows boundary(_nb, _nd);
        boundary.setFromTriplets(_boundary_entries.begin(),
                                 _boundary_entries.end());
        _heat_temperatures += SparseRows(coupling * boundary);
    }
}

void FormulaTangent::evaluate(const State& state) {
    _derivatives.evaluate();
    accumulate_totals();

    _heat_parameters.setZero();
    _capacity_parameters.setZero();
    _boundary_parameters.setZero();
    _heat_entries.clear();
    _capacity_entries.clear();
    _boundary_entries.clear();
    scatter(state);

    _heat_temperatures.setFromTriplets(_heat_entries.begin(),
                                       _heat_entries.end());
    _capacity_temperatures.setFromTriplets(_capacity_entries.begin(),
                                           _capacity_entries.end());
    if (_sets_boundary_temperatures) {
        add_boundary_temperatures(state);
    }
}

namespace {

// Restart length of the GMRES iterations, the most restarts, and the
// relative residual they aim at and the one they accept. Each iteration is a
// solve on the factors for every column, so the aim stays where the
// derivatives no longer change at the accuracy of a converged step: two
// orders below what is accepted.
constexpr Index restart_length = 20;
constexpr int most_cycles = 15;
constexpr double aimed_residual = 1e-10;
constexpr double accepted_residual = 1e-8;
// A new Krylov direction this much smaller than the vector it came from
// means the solution lies in the basis already.
constexpr double exhausted_ratio = 1e-14;
// The most memory the Krylov vectors of one block of columns take [bytes].
constexpr double block_bytes = 256.0 * 1024.0 * 1024.0;

// Solves the factors held by `network` for the columns of `rhs`.
void solve_factors(LinearizedNetwork& network, const Eigen::MatrixXd& rhs,
                   Eigen::MatrixXd& solution, std::string_view what) {
    Eigen::MatrixXd copy = rhs;
    solution.setZero(rhs.rows(), rhs.cols());
    if (!network.solve(copy, solution)) {
        throw std::runtime_error(std::string(what) + ": solve failed (" +
                                 network.error_message() + ")");
    }
}

// One column's Arnoldi process within a restart cycle: the Hessenberg
// matrix reduced by Givens rotations as it grows.
struct Arnoldi {
    Eigen::MatrixXd hessenberg;
    Eigen::VectorXd cosines;
    Eigen::VectorXd sines;
    Eigen::VectorXd reduced;
    double target{0.0};
    // Steps done in this cycle; the column stops once it converged.
    Index steps{0};
    bool done{false};

    void start(double residual, double scale) {
        hessenberg.setZero(restart_length + 1, restart_length);
        cosines.setZero(restart_length);
        sines.setZero(restart_length);
        reduced.setZero(restart_length + 1);
        reduced(0) = residual;
        target = aimed_residual * scale;
        steps = 0;
        done = false;
    }

    // Rotates column `step` of the Hessenberg matrix and returns the
    // residual estimate after it.
    double rotate(Index step) {
        auto column = hessenberg.col(step);
        for (Index i = 0; i < step; ++i) {
            const double upper =
                (cosines(i) * column(i)) + (sines(i) * column(i + 1));
            column(i + 1) =
                (-sines(i) * column(i)) + (cosines(i) * column(i + 1));
            column(i) = upper;
        }
        const double norm = std::hypot(column(step), column(step + 1));
        cosines(step) = (norm == 0.0) ? 1.0 : column(step) / norm;
        sines(step) = (norm == 0.0) ? 0.0 : column(step + 1) / norm;
        column(step) = norm;
        column(step + 1) = 0.0;
        reduced(step + 1) = -sines(step) * reduced(step);
        reduced(step) *= cosines(step);
        steps = step + 1;
        return std::abs(reduced(step + 1));
    }

    // The weights of the Krylov vectors after `steps` steps.
    [[nodiscard]] Eigen::VectorXd weights() const {
        return hessenberg.topLeftCorner(steps, steps)
            .triangularView<Eigen::Upper>()
            .solve(reduced.head(steps));
    }
};

// The Krylov vectors of the active columns in one restart cycle: basis[i]
// holds vector i of every active column, solved[i] its solve on the
// factors.
struct Krylov {
    std::vector<Eigen::MatrixXd> basis;
    std::vector<Eigen::MatrixXd> solved;
    std::vector<Arnoldi> processes;
};

struct Gmres {
    LinearizedNetwork* network{nullptr};
    const Correction* correction{nullptr};
    std::string_view what;
    Eigen::VectorXd scale;
    // y with solution = M^-1 y.
    Eigen::MatrixXd preconditioned;
};

// residual = rhs - (y + E solution).
void update_residual(Gmres& gmres, const Eigen::MatrixXd& rhs,
                     const Eigen::MatrixXd& solution,
                     Eigen::MatrixXd& residual) {
    Eigen::MatrixXd applied = gmres.preconditioned;
    (*gmres.correction)(solution, applied);
    residual = rhs - applied;
}

void arnoldi_step(Gmres& gmres, Index step, const std::vector<Index>& running,
                  Krylov& krylov) {
    const auto count = to_idx(running.size());
    const auto current = to_sizet(step);
    Eigen::MatrixXd vectors(krylov.basis[0].rows(), count);
    for (Index k = 0; k < count; ++k) {
        vectors.col(k) = krylov.basis[current].col(running[to_sizet(k)]);
    }
    Eigen::MatrixXd inverse;
    solve_factors(*gmres.network, vectors, inverse, gmres.what);
    // (M + E) M^-1 v = v + E M^-1 v.
    Eigen::MatrixXd next = vectors;
    (*gmres.correction)(inverse, next);
    for (Index k = 0; k < count; ++k) {
        const Index column = running[to_sizet(k)];
        auto& process = krylov.processes[to_sizet(column)];
        krylov.solved[current].col(column) = inverse.col(k);
        auto direction = next.col(k);
        const double before = direction.norm();
        for (Index i = 0; i <= step; ++i) {
            const auto& earlier = krylov.basis[to_sizet(i)];
            const double projection = earlier.col(column).dot(direction);
            process.hessenberg(i, step) = projection;
            direction -= projection * earlier.col(column);
        }
        const double norm = direction.norm();
        process.hessenberg(step + 1, step) = norm;
        const bool exhausted = norm <= exhausted_ratio * before;
        if (!exhausted) {
            krylov.basis[current + 1U].col(column) = direction / norm;
        }
        const double estimate = process.rotate(step);
        process.done = exhausted || (estimate <= process.target);
    }
}

// One restart cycle on the active columns; returns its iterations.
Index restart_cycle(Gmres& gmres, const std::vector<Index>& active,
                    const Eigen::MatrixXd& residual,
                    Eigen::MatrixXd& solution) {
    const auto count = to_idx(active.size());
    const Index rows = residual.rows();
    Krylov krylov{
        .basis = std::vector<Eigen::MatrixXd>(
            to_sizet(restart_length + 1), Eigen::MatrixXd::Zero(rows, count)),
        .solved = std::vector<Eigen::MatrixXd>(
            to_sizet(restart_length), Eigen::MatrixXd::Zero(rows, count)),
        .processes = std::vector<Arnoldi>(active.size())};
    for (Index k = 0; k < count; ++k) {
        const Index column = active[to_sizet(k)];
        const double norm = residual.col(column).norm();
        krylov.basis[0].col(k) = residual.col(column) / norm;
        krylov.processes[to_sizet(k)].start(norm, gmres.scale(column));
    }
    Index iterations = 0;
    for (Index step = 0; step < restart_length; ++step) {
        std::vector<Index> running;
        for (Index k = 0; k < count; ++k) {
            if (!krylov.processes[to_sizet(k)].done) {
                running.push_back(k);
            }
        }
        if (running.empty()) {
            break;
        }
        iterations = step + 1;
        arnoldi_step(gmres, step, running, krylov);
    }
    for (Index k = 0; k < count; ++k) {
        const auto& process = krylov.processes[to_sizet(k)];
        if (process.steps == 0) {
            continue;
        }
        const Eigen::VectorXd weights = process.weights();
        const Index column = active[to_sizet(k)];
        for (Index i = 0; i < process.steps; ++i) {
            solution.col(column) +=
                weights(i) * krylov.solved[to_sizet(i)].col(k);
            gmres.preconditioned.col(column) +=
                weights(i) * krylov.basis[to_sizet(i)].col(k);
        }
    }
    return iterations;
}

// The columns whose relative residual is above the aim, and the largest
// relative residual.
std::vector<Index> unconverged(const Gmres& gmres,
                               const Eigen::MatrixXd& residual, double& worst) {
    std::vector<Index> active;
    worst = 0.0;
    for (Index column = 0; column < residual.cols(); ++column) {
        const double relative =
            residual.col(column).norm() / gmres.scale(column);
        worst = std::max(worst, relative);
        if (relative > aimed_residual) {
            active.push_back(column);
        }
    }
    return active;
}

// Solves the columns of rhs, none of them zero.
CorrectedSolve solve_block(Gmres& gmres, const Eigen::MatrixXd& rhs,
                           Eigen::MatrixXd& solution) {
    gmres.scale = rhs.colwise().norm().transpose();
    // y = rhs and solution = M^-1 y: the residual is -E solution.
    gmres.preconditioned = rhs;
    solve_factors(*gmres.network, rhs, solution, gmres.what);
    Eigen::MatrixXd residual;
    update_residual(gmres, rhs, solution, residual);
    CorrectedSolve outcome;
    for (int cycle = 0; cycle < most_cycles; ++cycle) {
        const std::vector<Index> active =
            unconverged(gmres, residual, outcome.residual);
        if (active.empty()) {
            return outcome;
        }
        outcome.iterations +=
            static_cast<int>(restart_cycle(gmres, active, residual, solution));
        update_residual(gmres, rhs, solution, residual);
    }
    static_cast<void>(unconverged(gmres, residual, outcome.residual));
    return outcome;
}

}  // namespace

CorrectedSolve solve_corrected(LinearizedNetwork& network,
                               const Correction& correction,
                               const Eigen::MatrixXd& rhs,
                               Eigen::MatrixXd& solution,
                               std::string_view what) {
    solution = Eigen::MatrixXd::Zero(rhs.rows(), rhs.cols());
    std::vector<Index> nonzero;
    for (Index column = 0; column < rhs.cols(); ++column) {
        if (!rhs.col(column).isZero(0.0)) {
            nonzero.push_back(column);
        }
    }
    CorrectedSolve outcome;
    if (nonzero.empty()) {
        return outcome;
    }
    // Blocks of columns whose Krylov vectors fit the memory budget.
    const double per_column = 2.0 * static_cast<double>(restart_length + 1) *
                              static_cast<double>(rhs.rows()) *
                              static_cast<double>(sizeof(double));
    const auto block = std::clamp<std::size_t>(
        static_cast<std::size_t>(block_bytes / std::max(per_column, 1.0)), 1U,
        nonzero.size());
    Gmres gmres{.network = &network,
                .correction = &correction,
                .what = what,
                .scale = {},
                .preconditioned = {}};
    for (std::size_t begin = 0U; begin < nonzero.size(); begin += block) {
        const std::size_t end = std::min(nonzero.size(), begin + block);
        Eigen::MatrixXd part(rhs.rows(), to_idx(end - begin));
        for (std::size_t k = begin; k < end; ++k) {
            part.col(to_idx(k - begin)) = rhs.col(nonzero[k]);
        }
        Eigen::MatrixXd part_solution;
        const CorrectedSolve done = solve_block(gmres, part, part_solution);
        outcome.iterations = std::max(outcome.iterations, done.iterations);
        outcome.residual = std::max(outcome.residual, done.residual);
        for (std::size_t k = begin; k < end; ++k) {
            solution.col(nonzero[k]) = part_solution.col(to_idx(k - begin));
        }
    }
    if (outcome.residual > accepted_residual) {
        throw std::runtime_error(
            std::string(what) +
            ": the solve with the temperature derivatives of the formulas "
            "did not converge (relative residual " +
            std::to_string(outcome.residual) + ")");
    }
    return outcome;
}

}  // namespace pycanha::solvers::detail
