#pragma once

#include <Eigen/Core>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/solvers/solver.hpp"

namespace pycanha::solvers::detail {
class FormulaTangent;
class HeaterTangent;
class LinearizedNetwork;
}  // namespace pycanha::solvers::detail

namespace pycanha::solvers::steady {

/// Steady state of the network.
/**
 * Newton linearisation of the radiation, assembled into a sparse matrix
 * whose pattern is built once in initialize(), or into a dense one, and solved
 * with a direct factorization (see Settings: storage, backend, factorization,
 * reuse_factors, pardiso.*, eigen.*). Each iteration refactorizes only when
 * the matrix values differ from those of the last factorization, so the second
 * iteration of a linear model, or a new solve of an unchanged model, costs
 * one solve with the existing factors. With fixed_couplings the couplings
 * are read once per solve() and the matrices are not compared. With
 * reuse_factors each iteration solves for the temperature change,
 * A dT = b - A T, so the residual of the iteration on old factors stays in a
 * change that shrinks as the solve converges.
 *
 * The formulas run once before the first linear solve and then after each
 * one, before the user's callbacks. A value written by hand on something a
 * formula writes is therefore replaced when the solve starts. The user's
 * callbacks run after each linear solve only, and a PID has no integral
 * before the first one, so a solve with callbacks or heaters takes two
 * iterations at least: the first one knows what they set in the solve
 * before, and never ends the iteration.
 *
 * A singular matrix (a group of diffusive nodes without a path to a boundary
 * node) is reported as an ERROR and leaves the temperatures of that solve
 * untouched; a solve that does not converge within max_iterations logs a
 * WARN and keeps the temperatures of its last iteration.
 *
 * After a converged solve(), jacobian() and linear_response() answer what
 * the steady state does when a parameter or a load changes, to first order,
 * from one factorization of the network at the converged temperatures.
 */
class SteadyState : public Solver {
  public:
    explicit SteadyState(std::shared_ptr<ThermalMathematicalModel> tmm_shptr);
    ~SteadyState() override;

    SteadyState(const SteadyState&) = delete;
    SteadyState& operator=(const SteadyState&) = delete;
    SteadyState(SteadyState&&) = delete;
    SteadyState& operator=(SteadyState&&) = delete;

    void initialize() override;
    void solve() override;
    void deinitialize() override;

    [[nodiscard]] std::string_view name() const noexcept override {
        return "SteadyState";
    }

    /// The last initialize() chose a Cholesky factorization.
    [[nodiscard]] bool uses_cholesky() const noexcept { return _symmetric; }
    /// Numerical factorizations done by the last solve().
    [[nodiscard]] int num_factorizations() const noexcept {
        return _report.factorizations;
    }
    /// Iterations done by the last solve().
    [[nodiscard]] int iterations() const noexcept { return _report.iterations; }

    /// Derivatives of the diffusive temperatures of the last solve() with
    /// respect to the parameters selected in
    /// Formulas::parameters_with_derivatives() [K per unit of the parameter]:
    /// one row per diffusive node, in the model's order, and one column per
    /// derivative_parameter_names() entry.
    /**
     * The network is linearized at the converged temperatures and factorized
     * once, and solved for the change of the energy balance each parameter
     * makes through the entities whose formulas read it, directly or
     * through other formulas: conductive, radiative and one-way couplings,
     * the heat loads (QI, QS, QA, QE, QR) and the temperatures of boundary
     * nodes. A formula that reads the temperatures makes its target follow
     * them: the tangent includes that (A - df/dT, solved by GMRES on the
     * network's factors), so the derivatives are those of the steady state
     * with temperature-dependent couplings, loads and boundary
     * temperatures. So do the model's native heaters: the load of a
     * PROPORTIONAL thermostat or of a PID follows its sensors, and one that
     * holds a temperature (SET_POINT, a PID with an integral gain) gives the
     * power that keeps it there. Capacities, and the temperatures of
     * diffusive nodes (a start value), do not enter a steady state. What a
     * callback sets from the temperatures is taken at its converged value:
     * its own temperature dependence is not in the tangent.
     *
     * Throws std::logic_error when the solver is not initialized or the last
     * solve() did not converge, ModelChangedError when the structure of the
     * model changed since initialize(), std::invalid_argument when no
     * derivative parameter is selected, a selected one is read by no formula,
     * or formulas read each other's targets in a loop, and std::runtime_error
     * when a formula has no derivative with respect to a selected parameter
     * it reads, the power of a heater that holds a temperature does not
     * reach its sensors, or the factorization or the solve fails.
     */
    [[nodiscard]] Eigen::MatrixXd jacobian();
    /// The parameters of the columns of the last jacobian().
    [[nodiscard]] const std::vector<std::string>& derivative_parameter_names()
        const noexcept {
        return _derivative_parameter_names;
    }
    /// First-order change of the diffusive temperatures [K] for heat [W]
    /// added to the diffusive nodes, at the temperatures of the last
    /// solve(): one row per diffusive node, in the model's order, and one
    /// column per load case. The same tangent and factorization as
    /// jacobian(). Throws as jacobian(), and std::invalid_argument when
    /// `heat` does not have one row per diffusive node.
    [[nodiscard]] Eigen::MatrixXd linear_response(const Eigen::MatrixXd& heat);

  protected:
    void prepare(bool log_warnings) override;
    [[nodiscard]] SolverMemory memory_now() const override;

  private:
    // A = -K and b = -Qd of the linearised system K T = Qd, so the diagonal
    // is positive, which Cholesky needs.
    std::unique_ptr<detail::LinearizedNetwork> _network;
    VectorXd _b;
    // A T, subtracted from b when reuse_factors solves for the change.
    VectorXd _a_times_t;

    VectorXd _t_cubed_domain;
    VectorXd _t_fourth_boundary;
    VectorXd _radiation_linear_term;

    bool _symmetric = false;
    bool _radiation = false;
    // The network holds the factors of the tangent at the temperatures of
    // the last converged solve(); solve() and initialize() clear it.
    bool _tangent_factorized = false;
    // The first node the last iteration held above 0 K, or -1.
    Index _held_node = -1;
    std::vector<std::string> _derivative_parameter_names;

    void assemble_rhs();
    [[nodiscard]] bool factorize_and_solve_step();
    // Takes the change of the temperatures from the linear solve and returns
    // the largest of them.
    [[nodiscard]] double take_change();
    // The cause of a failed factorization the audit finds, or a hint.
    [[nodiscard]] std::string singular_cause_or_hint() const;
    // With radiation, a diffusive node at or below 0 K has no radiative
    // coupling in the linearisation: such nodes start from the hottest
    // temperature of the model, 273.15 K or more, with a warning (the steady
    // state does not depend on where its iteration starts).
    void start_positive();
    // Applies the part `factor` of the change to the temperatures. In a
    // network with radiation the T^4 balance also closes below 0 K, and the
    // iteration can settle there: a temperature that would go below 0 K falls
    // to half of what it was instead. Remembers the first node it held.
    void take_step(double factor);
    // Whether any radiative coupling has a value.
    [[nodiscard]] bool radiates() const;
    void warn_of_held_node(bool converged);
    // A PID whose integral grows by less than the tolerance per iteration
    // meets it far from its set point.
    void warn_of_slow_controllers();
    // The relative residual of the energy balance at the current
    // temperatures and loads (see the setting residual_tolerance).
    [[nodiscard]] double relative_residual_now();
    // residual_tolerance is met (always, when it is 0).
    [[nodiscard]] bool residual_accepts();
    // Whether a user callback or a heater sets loads or couplings after
    // each linear solve.
    [[nodiscard]] bool loads_follow_solve() const noexcept;
    // The report's energy balance at the temperatures reached.
    void record_balance();
    // Linearizes the network at the converged temperatures and factorizes
    // it, once per solve(). Throws as jacobian().
    void factorize_tangent();
    // Evaluates the formulas' and the heaters' parts of the tangent at the
    // converged temperatures.
    void evaluate_tangent(detail::FormulaTangent& tangent,
                          detail::HeaterTangent& heaters) const;
    // The couplings the retracer carries beside the stored ones (upper
    // triangle by internal node index), or null without any.
    [[nodiscard]] const Eigen::SparseMatrix<double, Eigen::RowMajor>*
    retracer_overflow() const;
    // Solves the tangent, with the parts of the formulas and the heaters,
    // for every column of `rhs`; a zero column gives a zero column without a
    // solve. `what` names the solve in the error message.
    [[nodiscard]] Eigen::MatrixXd solve_tangent(
        const Eigen::MatrixXd& rhs, const detail::FormulaTangent& tangent,
        const detail::HeaterTangent& heaters, std::string_view what);
    void release() noexcept;
};

}  // namespace pycanha::solvers::steady
