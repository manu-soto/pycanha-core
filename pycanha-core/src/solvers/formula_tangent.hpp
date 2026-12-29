#pragma once

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula_derivatives.hpp"

namespace pycanha {
class Nodes;
class ThermalMathematicalModel;
}  // namespace pycanha

namespace pycanha::solvers::detail {

using SparseRows = Eigen::SparseMatrix<double, Eigen::RowMajor>;

/// The parameters selected in Formulas::parameters_with_derivatives(), in
/// their order. Throws std::invalid_argument, naming `solver`, when none is
/// selected or a selected one is read by no expression formula.
[[nodiscard]] std::vector<std::string> selected_parameters(
    const ThermalMathematicalModel& model, std::string_view solver);

/// What the formulas add to the tangent of the energy balance of the
/// diffusive nodes, f_i = sum_j GL_ij (T_j - T_i) + sigma sum_j GR_ij
/// (T_j^4 - T_i^4) + sum_u GF(u -> i) (T_u - T_i) + Q_i, and to their
/// capacities: every coupling, load, capacity and boundary temperature that a
/// formula sets, differentiated through that formula (and through the
/// formulas it reads) with respect to the selected parameters and to the
/// temperatures of the diffusive nodes.
/**
 * A formula of the temperature of a diffusive node is left out: the solver
 * sets those. A temperature of a boundary node that no formula sets, and
 * every value no formula sets, is a constant. The derivative program is
 * compiled once; evaluate() runs it at the given temperatures.
 */
class FormulaTangent {
  public:
    /// The temperatures and boundary couplings of the state to evaluate at.
    struct State {
        Eigen::Ref<const Eigen::VectorXd> domain;
        Eigen::Ref<const Eigen::VectorXd> boundary;
        double sigma{0.0};
        const SparseRows* conductive_boundary{nullptr};
        const SparseRows* radiative_boundary{nullptr};
        /// Null without one-way couplings.
        const SparseRows* one_way_boundary{nullptr};
    };

    /// Compiles the derivatives for `parameters` (none: the temperature part
    /// alone) on a model with `nd` diffusive and `nb` boundary nodes.
    FormulaTangent(ThermalMathematicalModel& model,
                   const std::vector<std::string>& parameters, Index nd,
                   Index nb);

    void evaluate(const State& state);

    [[nodiscard]] const std::vector<std::string>& parameter_names()
        const noexcept {
        return _derivatives.parameter_names();
    }
    /// Whether a formula reads the temperature of a diffusive node, directly
    /// or through other formulas, so that heat_temperatures() and
    /// capacity_temperatures() may be nonzero.
    [[nodiscard]] bool follows_temperatures() const noexcept {
        return _follows_temperatures;
    }
    /// Partial derivatives left out for having no closed form.
    [[nodiscard]] const FormulaDerivatives::LeftOut& left_out() const noexcept {
        return _derivatives.left_out();
    }

    /// df/dp at fixed temperatures: diffusive nodes x parameters.
    [[nodiscard]] const Eigen::MatrixXd& heat_parameters() const noexcept {
        return _heat_parameters;
    }
    /// dC/dp: diffusive nodes x parameters.
    [[nodiscard]] const Eigen::MatrixXd& capacity_parameters() const noexcept {
        return _capacity_parameters;
    }
    /// The derivatives of the boundary temperatures that formulas set:
    /// boundary nodes x parameters, and x diffusive temperatures.
    [[nodiscard]] const Eigen::MatrixXd& boundary_parameters() const noexcept {
        return _boundary_parameters;
    }
    [[nodiscard]] const SparseRows& boundary_temperatures() const noexcept {
        return _boundary_temperatures;
    }
    /// df/dT through the formulas: diffusive nodes x diffusive temperatures.
    [[nodiscard]] const SparseRows& heat_temperatures() const noexcept {
        return _heat_temperatures;
    }
    /// dC/dT: diffusive nodes x diffusive temperatures.
    [[nodiscard]] const SparseRows& capacity_temperatures() const noexcept {
        return _capacity_temperatures;
    }

  private:
    // What a formula's target is to the energy balance.
    enum class Role : std::uint8_t {
        CONDUCTIVE,
        RADIATIVE,
        ONE_WAY,
        HEAT,
        CAPACITY,
        BOUNDARY_TEMPERATURE,
        NONE,
    };
    struct Target {
        Role role{Role::NONE};
        // Node indices in the model's order (diffusive first); -1 when
        // unused.
        Index first{-1};
        Index second{-1};
    };
    // What an input of a formula is a derivative with respect to.
    enum class Variable : std::uint8_t {
        PARAMETER,
        TEMPERATURE,
        FORMULA,
        CONSTANT,
    };
    struct Input {
        Variable variable{Variable::CONSTANT};
        // The parameter's column, the diffusive node or the formula's item.
        Index index{0};
    };

    [[nodiscard]] Target resolve_target(const Entity& target) const;
    [[nodiscard]] Input resolve_input(
        const FormulaDerivatives::Input& input) const;
    // Adds `value` times d(item)/dT for temperature `node` to the row being
    // accumulated.
    void accumulate(Index node, double value);
    void accumulate_totals();
    void add_heat_row(Index row, double factor, std::size_t item);
    void add_capacity_row(Index row, std::size_t item);
    void add_boundary_row(Index node, std::size_t item);
    void scatter(const State& state);
    void add_boundary_temperatures(const State& state);

    FormulaDerivatives _derivatives;
    const Nodes* _nodes{nullptr};
    Index _nd{0};
    Index _nb{0};
    std::vector<Target> _targets;
    std::vector<Input> _inputs;
    bool _follows_temperatures{false};
    bool _sets_boundary_temperatures{false};

    // Total derivatives of each formula: with respect to the parameters
    // (items x parameters) and to the diffusive temperatures (sparse rows
    // _temperature_node / _temperature_value [_temperature_first[i],
    // _temperature_first[i + 1])).
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
        _total_parameters;
    std::vector<std::size_t> _temperature_first;
    std::vector<Index> _temperature_node;
    std::vector<double> _temperature_value;
    std::vector<double> _accumulator;
    std::vector<std::uint8_t> _touched_flag;
    std::vector<Index> _touched;

    Eigen::MatrixXd _heat_parameters;
    Eigen::MatrixXd _capacity_parameters;
    Eigen::MatrixXd _boundary_parameters;
    std::vector<Eigen::Triplet<double>> _heat_entries;
    std::vector<Eigen::Triplet<double>> _capacity_entries;
    std::vector<Eigen::Triplet<double>> _boundary_entries;
    SparseRows _boundary_temperatures;
    SparseRows _heat_temperatures;
    SparseRows _capacity_temperatures;
};

}  // namespace pycanha::solvers::detail
