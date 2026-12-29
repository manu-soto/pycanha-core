#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha::solvers::detail {
class LinearizedNetwork;
}  // namespace pycanha::solvers::detail

namespace pycanha::solvers::transient {

/// How PeriodicState chooses the start of the next period.
enum class PeriodicMethod : std::uint8_t {
    /// The end of the last period: plain repetition, which contracts each
    /// slow mode by its multiplier exp(-period / time constant) per period.
    PICARD,
    /// Anderson acceleration of the repetition (type II, see
    /// PeriodicSettings::anderson_depth).
    ANDERSON,
    /// A Newton step on the change over the last period with the
    /// linearised network (Newton-Picard). The default.
    NEWTON_PICARD,
    /// The Newton-Picard step followed by Anderson acceleration, which also
    /// corrects what the passive network misses: for models whose
    /// controllers make the Newton step alone oscillate.
    NEWTON_PICARD_ANDERSON,
};

[[nodiscard]] std::string_view to_string(PeriodicMethod method) noexcept;

/// The options of PeriodicState; the time, the iteration of each step and
/// the storage are the Crank-Nicolson settings of the solver.
struct PeriodicSettings {
    PeriodicMethod method = PeriodicMethod::NEWTON_PICARD;
    /// Periods run at most, counting the reported one.
    int max_periods = 50;
    /// The temperatures at the end of a period differ from those at its
    /// start by at most this, and the estimated distance to the periodic
    /// state is at most this [K].
    double tolerance = 1.0e-3;
    /// Earlier periods Anderson acceleration combines (ANDERSON and
    /// NEWTON_PICARD_ANDERSON), at least 1.
    int anderson_depth = 5;
    /// Periods repeated plainly before the acceleration starts.
    int plain_periods = 1;
    /// Largest change [K] the acceleration may add to a node's temperature
    /// beyond the end of the period.
    double max_correction = 5.0;
    /// A period whose change (2-norm) grows by more than this factor over
    /// the previous one is followed by a plain one and the acceleration
    /// starts again.
    double growth_limit = 1.5;

    /// Settling periods, before the reported ones, are cheaper transients
    /// that bring the start close to the periodic state; the reported
    /// periods then remove what they leave. They run when either of the
    /// next two is set.
    /// Time step of the settling periods [s], larger than the transient's;
    /// 0: the transient's. The period must be a whole number of it.
    double settling_time_step = 0.0;
    /// After the first settling period the capacities of the nodes that
    /// carry the slow modes are divided by this, which makes those modes
    /// fast; 1: none.
    double mass_scaling = 1.0;
    /// A mode is slow when plain repetition leaves more than this share of
    /// it after one period (its multiplier).
    double slow_multiplier = 0.7;
    /// Settling stops at a settling period that meets the acceptance tests
    /// with this tolerance [K]...
    double settling_tolerance = 1.0e-2;
    /// ... or after this many settling periods.
    int max_settling_periods = 20;

    [[nodiscard]] bool operator==(const PeriodicSettings&) const = default;
};

/// What the last PeriodicState::solve() did.
struct PeriodicReport {
    /// CONVERGED when the last period met every test, NOT_CONVERGED when
    /// max_periods ran out, FAILED when solve() stopped on an error.
    SolveStatus status = SolveStatus::NOT_RUN;
    PeriodicMethod method = PeriodicMethod::NEWTON_PICARD;
    /// Periods run, settling periods and the reported one included.
    int periods = 0;
    /// The first settling_periods of them were settling periods.
    int settling_periods = 0;
    /// The periods' time steps over those of a reported period: what the
    /// solve cost in periods at the transient's time step.
    double equivalent_periods = 0.0;
    /// Periods started from an accelerated state.
    int accelerated_periods = 0;
    /// Times the acceleration started again after a growing change.
    int restarts = 0;
    /// Per period: the largest change of a diffusive temperature over the
    /// period [K], the estimated distance of its end to the periodic state
    /// [K] (NaN without an estimate) and the largest change of a node load
    /// over the period, in kelvin of the node's own conductance (see
    /// PeriodicState).
    std::vector<double> changes;
    std::vector<double> predicted_errors;
    std::vector<double> load_changes;
    /// The node with the largest change in the last period, its submodel and
    /// the submodel's name at the time of the solve.
    std::int64_t change_node = -1;
    SubmodelId change_submodel = ROOT_SUBMODEL;
    std::string change_submodel_name = "root";
    /// With mass_scaling: the multipliers of the slow modes found and the
    /// nodes whose capacities were scaled during settling.
    std::vector<double> slow_multipliers;
    std::int64_t scaled_nodes = 0;
    /// Time spent building and factorising the linearised operator [s].
    double operator_time = 0.0;
    /// Wall time of the settling periods and of solve() [s].
    double settling_time = 0.0;
    double solve_time = 0.0;

    [[nodiscard]] bool converged() const noexcept {
        return status == SolveStatus::CONVERGED;
    }
    /// The figures of the last period (NaN before any).
    [[nodiscard]] double change() const noexcept;
    [[nodiscard]] double predicted_error() const noexcept;
    [[nodiscard]] double load_change() const noexcept;
    [[nodiscard]] std::string to_string() const;
    /// Flat, as SolverReport::to_dict().
    [[nodiscard]] ReportDict to_dict() const;
};

/// The periodic state of a model whose loads repeat with a period: the
/// temperatures that a Crank-Nicolson transient over one period brings back
/// to themselves.
/**
 * The period is the transient's time span, end_time - start_time, which
 * must be one period of the loads (an orbit; a periodic table spans it) and
 * a whole number of time steps, so that every step of a period has the same
 * length (solve() throws std::invalid_argument otherwise; a plain transient
 * would shorten its last steps instead).
 * Every other setting is the Crank-Nicolson one: one run of solve() repeats
 * the transient from start_time, each time from temperatures chosen by the
 * method (PeriodicSettings), until a period ends where it started. The model
 * then holds the end of that period, and the output model the period itself:
 * the reported period is always a real transient from its first output to
 * its last.
 *
 * A period is accepted when, over its diffusive nodes,
 * - its temperatures change by at most `tolerance` from start to end;
 * - the distance of its end to the periodic state is estimated at most
 *   `tolerance`: the Newton-Picard step from it, with the network
 *   linearised at its end and the monodromy exp(-P C^-1 A) replaced by a
 *   rational function of the period P times C^-1 A, which is exact for the
 *   slow modes that make plain repetition slow (without radiation or
 *   controllers, exact for a linear network up to that rational function);
 *   without that operator (a singular network) the change alone decides,
 *   with one warning;
 * - each diffusive node's load (QI + QS + QA + QE + QR) at its end differs
 *   from the load it held when the period started by at most `tolerance`
 *   times the node's conductance (conductive couplings plus the radiative
 *   ones linearised at its temperature). Logic that keeps a state of its own
 *   between periods (a thermostat with a dead band, an integral controller)
 *   only shows in the model through the loads it sets, so this test refuses
 *   a period whose temperatures close while such a state does not. For the
 *   first period the loads it started from are those the model holds when
 *   solve() is called: a start from temperatures alone, with loads that are
 *   not those of a period's end, takes one period more.
 *
 * The model's native heaters go on from each period to the next, as such
 * logic does: the integral of a PidHeater starts from zero in the first
 * period alone. Their totals (switch-ons, time on, duty cycle) are those of
 * the last period.
 *
 * The nodes of each start (also the first) whose capacity is negligible for
 * the time step, those without capacity among them (capacity_delta gives
 * them a tiny one), are brought to their heat balance with the other nodes
 * and the loads the model holds before the period runs. The Crank-Nicolson
 * steps all but keep the imbalance such a node starts with, alternating in
 * sign from step to step, so the period would otherwise repeat a different
 * state for each imbalance. Negligible: the node's conductance times the
 * time step exceeds 4 S times its capacity, S the steps of a period (its
 * imbalance would shrink by less than a factor e over a period).
 *
 * The operator does not see controllers, whose gains a passive network
 * lacks: a controlled node looks slow, its estimated distance is too large
 * and its Newton correction too strong. That costs periods (the change of a
 * period that grows restarts the acceleration with a plain period) but never
 * accepts a period early. Thermostats make the period-to-period map
 * non-smooth; a thermostat that cycles with a period that is not the
 * model's has no periodic state and solve() ends NOT_CONVERGED.
 *
 * Settling periods (settling_time_step, mass_scaling) run first, on a
 * second Crank-Nicolson transient of the model with the settling time step,
 * which callbacks see as the running solver, and whose output model,
 * "<output_name>_settling", is removed at their end. With mass_scaling the
 * first settling period is plain; the slowest modes of the linearised
 * network at its end (subspace iteration on A^-1 C) give the nodes that
 * carry 90 % of their energy C v^2, and those whose temperature swung by at
 * most 1 K over that period get their capacity divided by mass_scaling in
 * the model until the settling ends (a capacity a formula sets is set again
 * by it). Settling stops at the first settling period that meets the
 * acceptance tests with settling_tolerance; the capacities are restored and
 * the reported periods start from its end, so the periodic state reported
 * is that of the model at its own capacities and time step.
 *
 * report() adds up the transients of every period (steps, iterations,
 * factorizations, times); its status is CONVERGED only when the periodic
 * state was found and every step of every period converged. converged()
 * follows it. periodic_report() has the figures of each period.
 */
class PeriodicState : public CrankNicolson {
  public:
    explicit PeriodicState(std::shared_ptr<ThermalMathematicalModel> tmm_shptr);
    ~PeriodicState() override;

    PeriodicState(const PeriodicState&) = delete;
    PeriodicState& operator=(const PeriodicState&) = delete;
    PeriodicState(PeriodicState&&) = delete;
    PeriodicState& operator=(PeriodicState&&) = delete;

    void initialize() override;
    void solve() override;
    void deinitialize() override;

    [[nodiscard]] std::string_view name() const noexcept override {
        return "PeriodicState";
    }

    [[nodiscard]] const PeriodicSettings& periodic_settings() const noexcept {
        return _periodic;
    }
    /// Throws std::invalid_argument for max_periods, anderson_depth or
    /// max_settling_periods < 1, a tolerance, settling_tolerance or
    /// max_correction that is not positive, a negative plain_periods or
    /// settling_time_step, growth_limit <= 1, mass_scaling < 1, or a
    /// slow_multiplier outside (0, 1).
    /// May change at any time, also between solves.
    void set_periodic_settings(const PeriodicSettings& settings);

    [[nodiscard]] const PeriodicReport& periodic_report() const noexcept {
        return _periodic_report;
    }

  protected:
    void prepare(bool log_warnings) override;
    [[nodiscard]] SolverMemory memory_now() const override;

  private:
    // What a period did, measured at its end.
    struct PeriodFigures {
        double change = 0.0;
        // Internal index of the node with that change; -1 without nodes.
        Index change_index = -1;
        double predicted = 0.0;
        double load_change = 0.0;
        bool corrected = false;
    };

    // The figures of the period that started at `start_state` and ends at
    // the model's temperatures; `loads_before` becomes the loads at its end
    // and `correction` its Newton-Picard correction.
    [[nodiscard]] PeriodFigures measure_period(const VectorXd& start_state,
                                               VectorXd& loads_before,
                                               VectorXd& correction);
    void record_period(const PeriodFigures& figures);
    // Writes the start of a period after the first into the model.
    void restart_period(const VectorXd& start_state, bool settling);

    // Periods of one transient: the reported ones (runner null: this
    // solver's) or the settling ones.
    struct Phase {
        CrankNicolson* runner = nullptr;
        double time_step = 0.0;
        int steps = 1;
        double tolerance = 0.0;
        int max_periods = 1;
    };
    // Runs periods from the model's temperatures until one is accepted with
    // the phase's tolerance or max_periods ran; true when accepted.
    bool run_phase(const Phase& phase, const PeriodicSettings& options,
                   SolverReport& total);
    void settle(const PeriodicSettings& options, SolverReport& total);
    void begin_settling(const PeriodicSettings& options);
    // Restores the scaled capacities and releases the settling transient.
    void end_settling() noexcept;
    // The modes of the linearised network whose multiplier over a period
    // exceeds `slow` (columns), and those multipliers.
    [[nodiscard]] std::pair<Eigen::MatrixXd, std::vector<double>> slow_modes(
        double slow);
    void scale_slow_nodes(const PeriodicSettings& options);
    // Throws std::invalid_argument when `span` is not a whole number of
    // `time_step`.
    void check_whole_steps(double span, double time_step) const;
    [[nodiscard]] static bool accepted(const PeriodFigures& figures,
                                       double tolerance) noexcept;
    // The Newton-Picard correction of the change `change` over a period that
    // ended at the model's current temperatures, in `correction`; false when
    // the linearised network cannot be factorised.
    [[nodiscard]] bool newton_picard_correction(const VectorXd& change,
                                                VectorXd& correction);
    // Brings the nodes whose capacity is negligible for a time step of
    // `time_step` over `steps` steps to their heat balance with the others at
    // the model's temperatures and loads.
    void balance_arithmetic_nodes(double time_step, int steps);
    // QI + QS + QA + QE + QR of the diffusive nodes.
    [[nodiscard]] VectorXd diffusive_loads() const;
    // Conductive plus linearised radiative couplings of each diffusive node
    // at the current temperatures [W/K].
    [[nodiscard]] VectorXd node_conductances() const;
    void release_operator() noexcept;

    PeriodicSettings _periodic;
    PeriodicReport _periodic_report;

    // A and A + 2C/P of the diffusive nodes (A: conduction plus linearised
    // radiation), for the Newton-Picard step.
    std::unique_ptr<detail::LinearizedNetwork> _operator;
    std::unique_ptr<detail::LinearizedNetwork> _operator_shifted;
    bool _operator_failed_warned = false;

    // The settling transient and the capacities scaled during settling
    // (diffusive index, capacity).
    std::unique_ptr<CrankNicolson> _settling;
    std::vector<std::pair<Index, double>> _scaled_capacities;
};

}  // namespace pycanha::solvers::transient
