#pragma once

#include <Eigen/Core>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/solver.hpp"

namespace pycanha::solvers::detail {
class FormulaTangent;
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
 * are followed too. The sensitivity solve uses the factors of the step's
 * last matrix: without formulas of the temperatures it is one solve per
 * step; with them, GMRES iterations on those factors add how the formulas
 * move with the temperatures. reuse_factors does not apply.
 *
 * initialize() throws std::invalid_argument when no derivative parameter is
 * selected, a selected parameter is read by no formula, or formulas read
 * each other's targets in a loop, and std::runtime_error when a formula has
 * no derivative with respect to a selected parameter it reads. A derivative
 * with respect to a temperature that has no closed form is left out, with
 * a warning. A retracer, which changes the radiative couplings with the
 * temperatures outside the formulas, is refused.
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

  private:
    using DenseJacobian = Eigen::MatrixXd;

    // Throws std::invalid_argument when no derivative parameter is selected
    // or a selected one is read by no formula.
    void collect_parameter_names();
    // The formulas' derivatives at the current temperatures and values.
    void evaluate_tangent();
    // At the start of a step: what the step needs from it (the derivatives
    // of f^n and C^n, or of the start rate).
    void begin_jacobian_step();
    // At the end of a step: the derivatives of its temperatures.
    void finish_jacobian_step();
    void solve_jacobian_step();
    void save_jacobian_data();

    std::vector<std::string> _parameter_names;
    std::vector<std::string> _derivative_parameter_names;
    std::unique_ptr<detail::FormulaTangent> _tangent;

    // The derivatives of the diffusive temperatures (M) and the right-hand
    // side of their step.
    DenseJacobian _mt;
    DenseJacobian _mb;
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
