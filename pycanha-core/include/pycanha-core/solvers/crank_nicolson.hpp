#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/thermaldata/timed_table.hpp"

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
 * of time steps, the steps keep time_step while at least two of them remain
 * after the last output before the end, and the rest is taken in one step, or
 * in two equal steps when it is longer than time_step, as ESATAN does. With
 * end_time equal to start_time the run is one step of time_step. Outputs come
 * every output_interval, rounded up to whole steps, and at the end.
 *
 * With time_step_mode = ADAPTIVE the length of each step follows an estimate
 * of its local error, by step doubling: the step is solved as two half steps
 * and compared with the same step taken whole. The local error of the
 * trapezoidal rule grows as h^3, so the halves differ from the whole step by
 * about three times their own error: the estimate is a third of that
 * difference, the largest over the nodes with capacity at the start of the
 * step. The whole step is only solved when something besides the network may
 * follow the temperatures: a formula that reads one, a callable formula, a
 * heater that is no plain switch, a callback of the user, a retracer.
 * Otherwise the difference follows from the temperatures and heat flows at the
 * start, the middle and the end of the halves with one linear solve. The
 * estimate also sees what the end values of
 * a step cannot show, such as a load that changes slope inside the step, and
 * it needs no earlier steps, so a load or a heater that switches between two
 * steps costs nothing. Each half iterates from where the temperatures were
 * going in the half before it, or from those of the step taken whole. A step
 * whose estimate exceeds
 * step_tolerance, or whose iterations stop at max_iterations, is rejected: the
 * temperatures and the time go back to its start and it is taken again shorter,
 * by the factor 0.9 (step_tolerance / estimate)^(1/3) within [0.2, 0.9], or by
 * half when its iterations did not converge. An accepted step proposes the next
 * one by the same factor, at most twice as long (not longer after a rejection),
 * and keeps its length when the factor is between 1 and 1.2. A step never ends
 * past the next output time or end_time: it ends there when it reaches it, and
 * when less than two steps remain the rest is taken in two equal steps. The
 * same holds for the tables of time that the formulas and the thermostats
 * read, taken once per solve: a pulse shorter than a step would leave no trace
 * in the estimate, so a step ends at the last point of each table up to which
 * a straight line follows it within a hundredth of its range. A table that
 * only heat loads follow, none of them read by a formula, in a model without
 * callbacks of the user may go farther, while the heat that the line leaves
 * out changes no node with capacity by more than step_tolerance; and the
 * estimate has the heat of all of them that the start, the middle and the end
 * of the step do not show. What a callback
 * or a callable formula does to the model at a time of its own is not known
 * here: with a pulse in one, set max_time_step to less than its length.
 * Outputs come at start_time + k output_interval and at the end; with
 * end_time equal to start_time there is no step and one output. The
 * time_change callback runs at the end of the step taken whole, then at the
 * middle and at the end of the halves, solver_loop at the start of each half
 * and before each iteration; a rejected attempt runs them again.
 * after_timestep and the outputs
 * run once per accepted step, at its end.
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

    /// The results of the last solve(), or the empty ones initialize() made.
    /// They are this solver's own: another solver that stores its results
    /// under the same output_name does not change them. Throws
    /// std::out_of_range before the first initialize().
    [[nodiscard]] DataModel& output_model();
    [[nodiscard]] const DataModel& output_model() const;

    /// The same results as a pointer. While somebody holds it, the next
    /// initialize() and solve() write to a new model and leave these results
    /// as they are; otherwise they use this one again.
    [[nodiscard]] std::shared_ptr<DataModel> output_model_ptr() const;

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
    [[nodiscard]] const VectorXd& capacity_per_step() const noexcept override {
        return _capacity_diagonal;
    }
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
    // Sets the length of the current step to `step` [s].
    void set_step_length(double step);
    // Moves the time to the end of step time_iter.
    void advance_time();
    // Empty results for a solve, also stored in the thermal data.
    void create_output_model();
    // At the start of a solve, once nothing refuses it: results of its own.
    void start_output();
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
    // Solves the network's system for _rhs into `solution`, sized as it; from
    // zero when it iterates on earlier factors. Throws std::runtime_error
    // when it fails.
    void solve_system(VectorXd& solution);
    // Throws std::runtime_error: PARDISO perturbed pivots in the
    // factorization of this step's matrix.
    [[noreturn]] void refuse_perturbed_pivots();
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

    // The steps of a run of time_step_mode = FIXED, and of ADAPTIVE (see
    // the class documentation).
    void solve_fixed();
    void solve_adaptive();
    [[nodiscard]] bool adapts_step() const noexcept;
    // The next output time after the current time, or end_time; or the time
    // before it that a table asks for, when a step of `proposal` passes it.
    struct Stop {
        double time = 0.0;
        bool output = false;
    };
    [[nodiscard]] Stop next_stop(double proposal) const;
    // A table of time that the model reads, and the heat [W] per unit of it on
    // the nodes of the domain, by their indices, when only loads follow it.
    struct StepTable {
        TimedTable table;
        std::vector<std::pair<Index, double>> loads;
    };
    void find_step_tables();
    // The most that a straight line may leave out of the integral of the
    // table: what changes a node with capacity by step_tolerance.
    [[nodiscard]] double most_left_out(const StepTable& step_table) const;
    // Takes from the right-hand side of estimate_step_error() the heat of the
    // tables that the step from `start` to `end` did not see.
    void add_unseen_heat(double start, double end);
    // Sets the length of the halves of the next step from `proposal` for the
    // stop at `stop`, and whether the step ends there.
    void choose_step(double proposal, double stop);
    // Takes the step set from the current time, after its begin_step(),
    // rejected and taken again shorter until it is accepted; returns the
    // length proposed for the next step.
    [[nodiscard]] double take_adaptive_step(double stop);
    // One attempt of an adaptive step from `start` to `end`, as two halves.
    // `error` estimates their local error [K] (0 when an iteration loop did
    // not converge). An attempt whose first half did not converge stops
    // there, unless it is the `last` one: taken whatever comes of it.
    struct StepAttempt {
        // The iterations of its loops, and of the longest one.
        int iterations = 0;
        int longest = 0;
        bool converged = false;
        double error = 0.0;
    };
    [[nodiscard]] StepAttempt attempt_step(double start, double end, bool last);
    // Whether anything but the network itself may follow the temperatures
    // during a step. The linear system of solve_step_error() knows nothing of
    // it, so the step is taken whole for its estimate.
    [[nodiscard]] bool follows_temperatures() const;
    // Iterates the step from `start` to `end` taken whole, keeps its
    // temperatures in _t_whole and goes back to its start.
    [[nodiscard]] StepIterations iterate_whole(double start, double end);
    // The local error [K] of the two halves just solved, the largest over
    // the nodes with capacity: a third of their difference from the same
    // step taken whole, and the heat that neither of them saw.
    [[nodiscard]] double estimate_step_error(double start, double end);
    // Sets the right-hand side of the linear system of that difference, for a
    // step that is not taken whole.
    void build_step_error_rhs();
    // Sets _step_error from the right-hand side.
    void solve_step_error();
    // Sets the temperatures the next iterate_step() iterates from: those at
    // `from`, the start of a half that ends at `to`, plus the change that
    // the past ones and they point to. None when it is below the tolerance.
    void look_ahead(double from, double to);
    // Moves the time to `end` and iterates the step there.
    [[nodiscard]] StepIterations iterate_to(double end);
    // What the step needs from its start (begin_step()), kept for its next
    // attempts, and put back with the start temperatures and time.
    void keep_step_start();
    void restore_step_start(double start);
    // The length of the step after an accepted one of `length`; with
    // `no_growth` (it had been rejected before, or its iterations did not
    // converge) it is not longer.
    [[nodiscard]] double next_step_proposal(double length, double error,
                                            bool no_growth) const;
    // The length of the next attempt of a rejected one of `length`.
    [[nodiscard]] double shorter_step(double length,
                                      const StepAttempt& attempt) const;
    void record_adaptive_step(double length, double error);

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
    // Length [s] of the current step, or of each half of an adaptive one.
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
    std::shared_ptr<DataModel> _output;
    // Whether a solve has written to _output.
    bool _output_used = false;
    // The next solve() writes over the results of the last one, held or not:
    // both are periods of one periodic solve.
    bool _continues_output = false;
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

    // time_step_mode = ADAPTIVE: the start of the current step as
    // begin_step() left it (its temperatures, K T + Q, capacities and
    // weights) and the difference between its end and that of the same step
    // taken whole; the index of the next output; the tables of time; the length
    // proposed for the current step before a stop shortened it, and whether the
    // step ends at the stop.
    VectorXd _kept_t_n0;
    VectorXd _kept_kt_q_n0;
    VectorXd _kept_capacities_n0;
    VectorXd _kept_start_rate_weight;
    VectorXd _step_error;
    // Whether this solve takes each step whole too, and its end.
    bool _takes_whole_steps = false;
    VectorXd _t_whole;
    // The temperatures at _past_time, the start of the half solved before or
    // the end of the step taken whole (nothing while it is the start of the
    // run), and those look_ahead() set for the first iteration of the next
    // loop.
    VectorXd _t_past;
    double _past_time = 0.0;
    VectorXd _t_ahead;
    bool _looks_ahead = false;
    int _next_output = 1;
    std::vector<StepTable> _step_tables;
    double _proposal = 0.0;
    bool _lands = false;
    bool _min_step_warned = false;
};

}  // namespace pycanha::solvers::transient
