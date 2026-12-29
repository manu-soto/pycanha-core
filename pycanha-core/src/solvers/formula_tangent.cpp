#include "formula_tangent.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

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
    _boundary_temperatures.resize(nb, nd);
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
            resolved.second = node_index(*_nodes, target.key_2());
            resolved.role = Role::CONDUCTIVE;
            break;
        case EntityType::gr:
            resolved.second = node_index(*_nodes, target.key_2());
            resolved.role = Role::RADIATIVE;
            break;
        case EntityType::gf:
            resolved.second = node_index(*_nodes, target.key_2());
            resolved.role = Role::ONE_WAY;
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
    _boundary_temperatures.setFromTriplets(_boundary_entries.begin(),
                                           _boundary_entries.end());
    if (!_boundary_entries.empty()) {
        _heat_temperatures += SparseRows(coupling * _boundary_temperatures);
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

}  // namespace pycanha::solvers::detail
