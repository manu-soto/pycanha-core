#pragma once

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <cstddef>
#include <vector>

#include "formula_tangent.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/heaters.hpp"

namespace pycanha {
class ThermalMathematicalModel;
}  // namespace pycanha

namespace pycanha::solvers::detail {

/// What the model's native heaters add to the tangent of the energy balance
/// of the diffusive nodes: their loads differentiated through the
/// temperatures of their sensors, at the heaters' last evaluation.
/**
 * A sensor on a boundary node moves with the formula that sets its
 * temperature, so evaluate() takes the formulas' tangent, evaluated at the
 * same state.
 *
 * A heater that holds the temperature it measures (Heaters::slopes()) adds no
 * slope: its power is an unknown and its measured temperature an equation,
 * held_loads() and held_change(), which the caller solves with the network.
 * PIDs that hold the same temperature are one unknown and one equation.
 *
 * In a transient a PID heater remembers: the class carries the derivatives
 * of its integral and of its last derivative term from step to step
 * (begin_solve(), evaluate() at both ends of the step, end_step()).
 */
class HeaterTangent {
  public:
    /// Before the first step of a transient.
    void begin_solve();
    /// At the model's temperatures, whose derivatives with respect to the
    /// parameters are `change` (diffusive nodes x parameters; read at the
    /// start of a transient's step only, empty elsewhere).
    void evaluate(const ThermalMathematicalModel& model,
                  const FormulaTangent& formulas,
                  const Eigen::MatrixXd& change);
    /// At the end of a transient's step, with the derivatives of its
    /// temperatures.
    void end_step(const FormulaTangent& formulas,
                  const Eigen::MatrixXd& change);

    /// No heater follows the temperatures: nothing to add.
    [[nodiscard]] bool empty() const noexcept { return _slopes.empty(); }
    /// d(load)/dT: diffusive nodes x diffusive temperatures.
    [[nodiscard]] const SparseRows& heat_temperatures() const noexcept {
        return _heat_temperatures;
    }
    /// d(load)/dp at fixed diffusive temperatures: diffusive nodes x
    /// parameters.
    [[nodiscard]] const Eigen::MatrixXd& heat_parameters() const noexcept {
        return _heat_parameters;
    }
    /// The loads of the heaters that hold their measured temperature, one
    /// column per temperature held, per unit of their power.
    [[nodiscard]] const Eigen::MatrixXd& held_loads() const noexcept {
        return _held_loads;
    }
    /// The change of the temperatures those heaters measure (one row each)
    /// for a change of the diffusive temperatures (columns). With
    /// `with_parameters`, a column per parameter, also what the parameters
    /// change through the boundary nodes.
    [[nodiscard]] Eigen::MatrixXd held_change(const FormulaTangent& formulas,
                                              const Eigen::MatrixXd& change,
                                              bool with_parameters) const;

  private:
    // The derivatives with respect to the parameters of what a PID
    // remembers.
    struct Memory {
        Eigen::RowVectorXd error;
        Eigen::RowVectorXd integral;
        Eigen::RowVectorXd derivative;
    };

    void add_slope(const HeaterSlope& slope, const FormulaTangent& formulas);
    void add_memory(const HeaterSlope& slope, const FormulaTangent& formulas,
                    const Eigen::MatrixXd& change);
    // The column of _held_loads of a heater that holds a temperature: a
    // new one unless another PID holds the same.
    [[nodiscard]] std::size_t held_column(const HeaterSlope& slope) const;
    void add_held(const FormulaTangent& formulas);

    std::vector<HeaterSlope> _slopes;
    // Of each heater of the model, by its position: the slopes come and go
    // with the heaters that enter and leave their bands.
    std::vector<Memory> _memory;
    // The first slope of each column of _held_loads.
    std::vector<std::size_t> _held;
    std::vector<Eigen::Triplet<double>> _entries;
    SparseRows _heat_temperatures;
    Eigen::MatrixXd _heat_parameters;
    Eigen::MatrixXd _held_loads;
};

}  // namespace pycanha::solvers::detail
