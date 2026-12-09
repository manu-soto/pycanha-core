#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/solver.hpp"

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

    [[nodiscard]] bool operator==(const PeriodicSettings&) const = default;
};

/// What the last PeriodicState::solve() did.
struct PeriodicReport {
    /// CONVERGED when the last period met every test, NOT_CONVERGED when
    /// max_periods ran out, FAILED when solve() stopped on an error.
    SolveStatus status = SolveStatus::NOT_RUN;
    PeriodicMethod method = PeriodicMethod::NEWTON_PICARD;
    /// Periods run, the reported one included.
    int periods = 0;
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
    /// The node with the largest change in the last period.
    std::int64_t change_node = -1;
    /// Time spent building and factorising the linearised operator [s].
    double operator_time = 0.0;
    /// Wall time of solve() [s].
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
    /// Throws std::invalid_argument for max_periods or anderson_depth < 1, a
    /// tolerance or a max_correction that is not positive, a negative
    /// plain_periods, or growth_limit <= 1.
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
        std::int64_t change_node = -1;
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
    void restart_period(const VectorXd& start_state);
    [[nodiscard]] static bool accepted(const PeriodFigures& figures,
                                       double tolerance) noexcept;
    // The Newton-Picard correction of the change `change` over a period that
    // ended at the model's current temperatures, in `correction`; false when
    // the linearised network cannot be factorised.
    [[nodiscard]] bool newton_picard_correction(const VectorXd& change,
                                                VectorXd& correction);
    // Brings the nodes whose capacity is negligible for the time step to
    // their heat balance with the others at the model's temperatures and
    // loads.
    void balance_arithmetic_nodes();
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
};

}  // namespace pycanha::solvers::transient
