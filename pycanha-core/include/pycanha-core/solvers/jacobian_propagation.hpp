#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/solver.hpp"

namespace pycanha::solvers::detail {
class CorrectedSolver;
class FormulaTangent;
class HeaterTangent;
}  // namespace pycanha::solvers::detail

namespace pycanha::solvers::sensitivity {

/// Crank-Nicolson transient that also propagates the derivatives of the
/// diffusive temperatures with respect to the parameters selected in
/// Formulas::parameters_with_derivatives().
/**
 * The derivatives are stored as the JAC attribute of the output model, at the
 * same output times as the temperatures. They are the derivatives of the
 * Crank-Nicolson steps themselves (both capacity schemes): each step is
 * differentiated with respect to the parameters, through every formula that
 * reads one, directly or through other formulas, and through every formula
 * that reads the temperatures, whose targets (couplings, loads, capacities,
 * boundary temperatures) then follow them. The derivatives of the formulas
 * are evaluated again at both ends of every step, so formulas of the time
 * are followed too. The loads of the native heaters follow the temperatures
 * of their sensors: a PROPORTIONAL thermostat's and a PID's, with its
 * integral and derivative terms. An ON_OFF thermostat has a constant power
 * between switches: the derivatives take the steps where it switches as
 * fixed, and solve() warns of it.
 *
 * The solver keeps the factors of an earlier step's matrix while they serve:
 * the temperatures iterate on them, and the derivatives are solved, all
 * parameters together, by GMRES on them with the current matrix and with
 * what the formulas of the temperatures add to it. It factorizes again when
 * they are far from the matrix, when the length of the step changes, or
 * once the solves the old factors cost extra add up to a factorization. The
 * setting reuse_factors does not apply.
 *
 * initialize() throws std::invalid_argument when no derivative parameter is
 * selected, a selected parameter is read by no formula, or formulas read
 * each other's targets in a loop, and std::runtime_error when a formula has
 * no derivative with respect to a selected parameter it reads. A derivative
 * with respect to a temperature that has no closed form is left out, with
 * a warning. A retracer, which changes the radiative couplings with the
 * temperatures outside the formulas, is refused.
 *
 * The derivatives come from the formulas initialize() reads. A formula
 * added, removed or moved after it (see Formulas::structure_version), by a
 * callback during the solve too, would be evaluated without its derivative,
 * so solve() throws ModelChangedError: call initialize() again.
 */
class JacobianPropagation : public transient::CrankNicolson {
  public:
    explicit JacobianPropagation(
        std::shared_ptr<ThermalMathematicalModel> tmm_shptr);
    ~JacobianPropagation() override;

    JacobianPropagation(const JacobianPropagation&) = delete;
    JacobianPropagation& operator=(const JacobianPropagation&) = delete;
    JacobianPropagation(JacobianPropagation&&) = delete;
    JacobianPropagation& operator=(JacobianPropagation&&) = delete;

    void initialize() override;
    void solve() override;

    [[nodiscard]] std::string_view name() const noexcept override {
        return "JacobianPropagation";
    }

    /// Parameters the formulas read, in first-use order.
    [[nodiscard]] const std::vector<std::string>& parameter_names()
        const noexcept {
        return _parameter_names;
    }

    /// Parameters whose derivatives are propagated (the columns of JAC).
    [[nodiscard]] const std::vector<std::string>& derivative_parameter_names()
        const noexcept {
        return _derivative_parameter_names;
    }

  protected:
    void prepare(bool log_warnings) override;
    [[nodiscard]] SolverMemory memory_now() const override;
    // The sensitivity products read the matrix of the last solve.
    [[nodiscard]] bool keeps_matrix_after_solve() const noexcept override {
        return true;
    }
    // Its derivatives come from the formulas initialize() read.
    [[nodiscard]] bool fits_model() const noexcept override;

  private:
    using DenseJacobian = Eigen::MatrixXd;

    // Throws std::invalid_argument when no derivative parameter is selected
    // or a selected one is read by no formula.
    void collect_parameter_names();
    // The derivatives of the formulas and of the heaters at the current
    // temperatures and values.
    void evaluate_tangent();
    // Warns when an ON_OFF thermostat is active.
    void warn_of_switches();
    // At the start of a step: what the step needs from it (the derivatives
    // of f^n and C^n, or of the start rate).
    void begin_jacobian_step();
    // At the end of a step: the derivatives of its temperatures.
    void finish_jacobian_step();
    // The step's temperatures on the factors of the current matrix, or on
    // the ones held from an earlier one; whether they converged.
    void solve_temperatures();
    // False, with the temperatures as they were, when the factors are too
    // far from the matrix.
    [[nodiscard]] bool solve_on_held_factors();
    void factorize_matrix();
    void factors_renewed() noexcept;
    // Counts the solves of a step beyond the one its own factors need.
    void judge_factors(int solves);
    // No formula was added, removed or moved since initialize().
    [[nodiscard]] bool formulas_unchanged() const noexcept;
    // Throws ModelChangedError when the formulas changed since initialize();
    // `callback` names the callback that ran last, empty before the first.
    void check_formulas_unchanged(std::string_view callback) const;
    [[noreturn]] void throw_formulas_changed(std::string_view callback) const;
    void save_jacobian_data();

    std::vector<std::string> _parameter_names;
    std::vector<std::string> _derivative_parameter_names;
    std::unique_ptr<detail::FormulaTangent> _tangent;
    std::unique_ptr<detail::HeaterTangent> _heater_tangent;

    // The derivatives of the diffusive temperatures (M) and the right-hand
    // side of their step.
    DenseJacobian _mt;
    DenseJacobian _mb;
    // The solver of the full tangent on the factors held; what the formulas
    // of the temperatures add to the network's matrix; M at the start of the
    // last step with that step's length, which M is extrapolated from.
    std::unique_ptr<detail::CorrectedSolver> _corrected;
    SpMatRow _uncovered;
    DenseJacobian _mt_before;
    DenseJacobian _guess;
    double _step_before = 0.0;
    // The factors are kept along the steps while the solves they cost extra
    // are cheaper than new ones: the length of the step they were computed
    // in, and the extra columns solved since.
    bool _renew_factors = true;
    double _factors_step = 0.0;
    double _extra_columns = 0.0;
    DenseJacobian _change_rhs;
    DenseJacobian _change;
    DenseJacobian _change_product;
    // capacity_scheme = AVERAGE_RATE: the start rate T'^n = f^n / C^n of
    // each node with capacity (0 elsewhere) and its derivatives.
    VectorXd _start_rate;
    DenseJacobian _start_rate_change;
    // capacity_scheme = AVERAGE_CAPACITY: the derivatives of f^n (zero for
    // an arithmetic node) and of C^n.
    DenseJacobian _start_heat_change;
    DenseJacobian _start_capacity_change;
};

}  // namespace pycanha::solvers::sensitivity
