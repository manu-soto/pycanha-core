#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"

namespace pycanha {
class DataModel;
}  // namespace pycanha

namespace pycanha::solvers::detail {
class EsatanIteration;
class LinearizedNetwork;
struct NetworkCouplings;
struct NetworkOptions;
}  // namespace pycanha::solvers::detail

namespace pycanha::solvers::transient {

/// Crank-Nicolson transient with the radiation linearised at every inner
/// iteration, solved with a sparse or dense direct factorization.
/**
 * The time and output settings (start_time, end_time, time_step,
 * output_interval, output_attributes, output_name) are read by initialize(),
 * which also creates the output model in the thermal data; time_step is
 * required. The factorization is LU, or Cholesky for a model without
 * radiative couplings (see Settings: factorization). Every inner iteration
 * reads the couplings and the capacities again, so formulas and callbacks
 * may change them during the run; capacity_scheme sets how a capacity that
 * changes over a step is integrated. With fixed_couplings they are read once
 * per solve() and the matrix is factorized again only when the temperatures
 * change it. With reuse_factors each inner iteration solves for the
 * temperature change, so the residual of the iteration on old factors does
 * not stay in the temperatures. A step is accepted when an iteration changes
 * no temperature by more than the tolerance, or when, after an undamped
 * iteration and without reuse_factors, its changes shrink so fast (to at
 * most half per iteration) that the changes still to come, estimated as a
 * geometric series from the last two, stay below it. A step whose inner
 * iterations do not converge within max_iterations keeps its last iteration
 * and the run goes on: the first such step logs a WARN, the end of the run
 * one summary WARN, and report() lists them.
 *
 * A node without capacity (C = 0 at the start of the step, an arithmetic
 * node) is in balance at the end of every step, as in ESATAN's SLCRNC: with
 * either capacity_scheme its row leaves out the heat flow at the start of the
 * step, so its net heat flow at the end of the step is capacity_delta (2/dt)
 * times its change over the step. The trapezoidal rule of the diffusive nodes
 * would instead make it alternate around its balance (R(T(n+1)) = -R(T(n)))
 * without ever settling.
 *
 * The run ends at end_time. When end_time - start_time is not a whole number
 * of time steps, the steps keep time_step while at least two of them remain,
 * and the rest is taken in one step, or in two equal steps when it is longer
 * than time_step, as ESATAN does. Outputs come every output_interval along
 * the full steps, and at the end.
 *
 * With iteration_method = ESATAN the steps iterate as ESATAN-TMS does, node
 * by node and without a matrix (see IterationMethod). The callbacks are the
 * same: solver_loop runs at the start of each step and before each
 * iteration, where it sees the iterate that iteration starts from (the
 * first one is the forward step), time_change between the two, and
 * after_timestep once the step has converged; iteration() says which.
 */
class CrankNicolson : public Solver {
  public:
    explicit CrankNicolson(std::shared_ptr<ThermalMathematicalModel> tmm_shptr);
    ~CrankNicolson() override;

    CrankNicolson(const CrankNicolson&) = delete;
    CrankNicolson& operator=(const CrankNicolson&) = delete;
    CrankNicolson(CrankNicolson&&) = delete;
    CrankNicolson& operator=(CrankNicolson&&) = delete;

    void initialize() override;
    void solve() override;
    void deinitialize() override;

    [[nodiscard]] std::string_view name() const noexcept override {
        return "CrankNicolson";
    }

    /// Sets start_time, end_time, time_step and output_interval [s] at once.
    /// Throws std::invalid_argument for an end before the start, a time step
    /// that is not positive or a negative output interval.
    void set_simulation_time(double start_time, double end_time,
                             double time_step, double output_interval);

    /// The output model of the last initialize().
    [[nodiscard]] DataModel& output_model();
    [[nodiscard]] const DataModel& output_model() const;

    /// The iteration of the current time step: 0 in the solver_loop
    /// callback at the start of a step (and before the first step); k in the
    /// one before iteration k of the step's end; in after_timestep, the
    /// iterations the step took.
    [[nodiscard]] int iteration() const noexcept { return _iteration; }

  protected:
    CrankNicolson(std::shared_ptr<ThermalMathematicalModel> tmm_shptr,
                  SolverType type);

    void prepare(bool log_warnings) override;
    [[nodiscard]] SolverMemory memory_now() const override;
    // Whether the matrix is used after the solve of a step (its products).
    [[nodiscard]] virtual bool keeps_matrix_after_solve() const noexcept {
        return false;
    }
    // The network prepare() builds: the one the resolved settings select.
    // A derived solver may build another kind (a CrankNicolsonSet's cases
    // build theirs without factors).
    [[nodiscard]] virtual std::unique_ptr<detail::LinearizedNetwork>
    build_network(const detail::NetworkCouplings& couplings,
                  const detail::NetworkOptions& options) const;

    // Time steps and outputs from the resolved settings.
    void compute_output_schedule();
    // Length [s] of step `iter` (0-based): time_step, or the shortened end.
    [[nodiscard]] double step_length(int iter) const noexcept;
    // Whether the step just solved (time_iter) ends at an output time: the
    // last step, or one closing an output interval along the full steps.
    [[nodiscard]] bool output_due() const noexcept;
    // Sets the length of step time_iter before its matrix is built.
    void set_step_length();
    // Moves the time to the end of step time_iter.
    void advance_time();
    // Creates the output model in the thermal data.
    void create_output_model();
    // At initialize(): warns, naming one, when capacities are formulas of
    // the node temperatures and capacity_scheme = AVERAGE_RATE, which does
    // not keep their energy.
    virtual void warn_about_formulas();
    // Bytes of the output model the settings ask for.
    [[nodiscard]] std::int64_t output_bytes() const;
    void save_output_data();
    void outputs();
    void outputs_first_last();
    // Throws std::invalid_argument when the solver is not initialised;
    // otherwise rewinds the time to start_time.
    void restart_solve();

    void build_capacities();
    void build_conductance_matrix();
    void build_heat_flux();
    // K T + Q at the start of the step, with its capacities and temperatures.
    void store_heat_flux_at_n0();
    // The right-hand side of the step for capacity_scheme.
    void build_rhs();
    void solve_step();
    void release() noexcept;

    // The iterations of a step's end, and whether the last one met the
    // tolerance.
    struct StepIterations {
        int iterations = 0;
        bool converged = false;
    };
    [[nodiscard]] bool iterates_as_esatan() const noexcept;
    // Step time_iter up to its iterations: its length, the callbacks at its
    // start, begin_step(), the time moved to its end and its callback.
    void start_step();
    // A step whose iterations ended: the report, the after_timestep callback
    // and the outputs.
    void finish_step(const StepIterations& step);
    // What a step needs from its start, before the time moves on.
    void begin_step();
    [[nodiscard]] StepIterations iterate_step();
    // Iteration `iteration` of a step up to its linear solve: its callback,
    // the matrix and the heat flows at the current temperatures.
    void prepare_iteration(int iteration);
    // After the linear solve of an iteration, with its result in Td_solver:
    // whether the step converged; moves Td (relaxed when it did not).
    // `previous_change` is the change of the iteration before (0 for the
    // first one), and takes this one's.
    [[nodiscard]] bool accept_iteration(double& previous_change);
    [[nodiscard]] StepIterations iterate_step_esatan();
    void refresh_esatan_couplings();
    // The solver_loop callback before iteration `iteration` of a step, the
    // formulas paused after formula_iterations.
    void callback_iteration(int iteration);
    // The after_timestep callback of a step, its formulas paused when
    // formula_iterations > 0.
    void callback_after_step();

    // Whether the iteration's change max_dT, after an undamped iteration
    // whose change was `previous_change` and without reuse_factors, shrinks
    // fast enough that the changes still to come, estimated as a geometric
    // series, stay below the tolerance.
    [[nodiscard]] bool converged_by_contraction(double previous_change) const;

    // Two times closer than this are the same output time [s].
    static constexpr double eps_time = 1.0e-6;

    double time = 0.0;
    int time_iter = 0;
    // See iteration().
    int _iteration = 0;
    int num_time_steps = 0;
    // Steps of time_step; the rest of num_time_steps are of _end_step.
    int _full_steps = 0;
    double _end_step = 0.0;
    // Length of the current step [s].
    double _step = 0.0;
    int num_outputs = 0;
    int wait_n_dtimes = 0;
    int idata_out = 0;

    // -K + 2C/dt and its factors; null with iteration_method = ESATAN,
    // which iterates with _esatan instead.
    std::unique_ptr<detail::LinearizedNetwork> _network;
    // The linear solves stop at a relative residual (reuse_tolerance), as
    // with reuse_factors: a step is never accepted on the contraction of its
    // changes.
    bool _solves_inexactly = false;
    std::unique_ptr<detail::EsatanIteration> _esatan;
    bool _symmetric = false;
    VectorXd _rhs;

    // The capacities and the temperatures at the start of the step.
    VectorXd _capacities_n0;
    VectorXd _t_n0;
    // 1 for a node with capacity at the start of the step, 0 for an
    // arithmetic node: the weight of its heat flow at the start of the step.
    VectorXd _start_rate_weight;
    // From store_heat_flux_at_n0() to the end of the step's iterations: with
    // capacity_scheme = AVERAGE_CAPACITY the diagonal then holds the mean
    // capacity.
    bool _inside_step = false;
    VectorXd _capacities;
    VectorXd _capacities_inverse;
    // 2C/dt
    VectorXd _capacity_diagonal;

    VectorXd _t3_domain;
    VectorXd _t4_domain;
    VectorXd _t4_boundary;

    VectorXd _radiation_linear_term;
    VectorXd _kt_q_n0;
    // (A + 2C/dt) T, subtracted from the right-hand side when reuse_factors
    // solves for the change.
    VectorXd _a_times_t;
    VectorXd _ones_domain;
    VectorXd _ones_boundary;
};

}  // namespace pycanha::solvers::transient
