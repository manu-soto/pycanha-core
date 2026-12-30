#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/thermaldata/timed_table.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha {

class ThermalMathematicalModel;

/// How a heater turns the temperatures of its sensor nodes into one value.
enum class MeasureMethod : std::uint8_t {
    AVERAGE,  ///< The arithmetic mean (not weighted by capacity).
    MINIMUM,
    MAXIMUM,
};

/// The node load a heater writes.
enum class HeaterLoad : std::uint8_t { QI, QR };

/// How a thermostat heater works in a transient.
enum class TransientMode : std::uint8_t {
    /// Full power once the measured temperature is at or below the on
    /// temperature, none once it is at or above the off temperature, and
    /// between them the state of the heater's previous evaluation.
    ON_OFF,
    /// Full power at or below the on temperature, none at or above the off
    /// temperature, linear between them.
    PROPORTIONAL,
};

/// How a thermostat heater works in a steady state.
enum class SteadyMode : std::uint8_t {
    /// A constant fraction of the power, whatever the temperatures.
    FIXED,
    /// The proportional law of the transient, damped: each evaluation moves
    /// the load by `steady_damping` times its distance to the law's value.
    PROPORTIONAL,
    /// The load nodes are held at `steady_set_point` and each takes the load
    /// it needs to stay there.
    SET_POINT,
};

/// What the nominal power of a thermostat heater follows.
enum class PowerDependence : std::uint8_t {
    CONSTANT,  ///< `power`.
    TIME,      ///< The table `power_table` at the model time.
    /// The table `power_table` at the temperature of each load node, for
    /// that node.
    LOAD_TEMPERATURE,
};

/// The nodes a heater reads and the nodes it heats.
struct HeaterNodes {
    /// The sensor nodes; diffusive or boundary.
    std::vector<NodeNum> sensors;
    MeasureMethod measure = MeasureMethod::AVERAGE;
    /// The load nodes.
    std::vector<NodeNum> loads;
    /// One factor per load node: node i takes factor i times the heater's
    /// power (fractions that sum to one for a total power, areas for a power
    /// per area, ones for a power per node). Empty: equal shares.
    std::vector<double> factors;
    HeaterLoad load = HeaterLoad::QI;
};

/// A heater switched or modulated by a thermostat. Temperatures in kelvin.
struct ThermostatHeater {
    HeaterNodes nodes;
    double on_temperature = 0.0;   ///< [K]
    double off_temperature = 0.0;  ///< [K], not below on_temperature.
    double power = 0.0;            ///< Nominal power [W] (CONSTANT).
    PowerDependence power_dependence = PowerDependence::CONSTANT;
    /// The table of the model's parameters the power follows.
    std::string power_table;
    /// With power_dependence = TIME and a positive period [s], the table is
    /// read at the time modulo the period.
    double power_period = 0.0;
    double multiplier = 1.0;
    TransientMode transient_mode = TransientMode::ON_OFF;
    /// The ON_OFF state when the first measurement of a transient falls
    /// between the on and off temperatures. A steady state does not switch the
    /// heater: the transient after it starts from here, or from the state the
    /// transient before it ended in.
    bool initially_on = false;
    SteadyMode steady_mode = SteadyMode::PROPORTIONAL;
    double steady_fraction = 1.0;   ///< FIXED: the fraction of the power.
    double steady_damping = 1.0;    ///< PROPORTIONAL: in (0, 1].
    double steady_set_point = 0.0;  ///< SET_POINT: [K].
};

/// A heater driven by a proportional-integral-derivative controller of the
/// measured temperature. Temperatures in kelvin.
///
/// The error is set_point minus the measured temperature, and the power
///   kp e + ki (integral of e) + kd (de/dt).
/// In a transient the integral and the derivative are taken over each time
/// step (trapezoidal integral, difference quotient) and kept only when the
/// step ends; the iterations of a step see the values the step would give.
/// The integral goes no further than the limit of the power (no windup): a
/// step that would pass it leaves the power at the limit. In a steady state,
/// as in ESATAN-TMS, each evaluation is one unit of pseudo-time: with a small
/// ki the temperatures may change by less than the tolerance while they are
/// still far from the set point, and the solver warns of it. Every solve
/// starts the integral and the derivative from zero, but for the periods of a
/// PeriodicState, which follow each other as one transient.
struct PidHeater {
    HeaterNodes nodes;
    double set_point = 0.0;          ///< [K]
    double proportional_gain = 0.0;  ///< kp [W/K]
    double integral_gain = 0.0;      ///< ki [W/(K s)]
    double derivative_gain = 0.0;    ///< kd [W s/K]
    /// A power whose magnitude is below this threshold [W] is not applied.
    double min_power = 0.0;
    /// The saturation [W] of the power's magnitude.
    double max_power = std::numeric_limits<double>::infinity();
    /// Whether the power may be negative (cooling).
    bool allow_cooling = false;
    /// Inside this band [K] around the set point the error counts as zero.
    double dead_band = 0.0;
};

/// What a heater did at its last evaluation, and its totals.
struct HeaterStatus {
    /// Whether the heater was evaluated since it was defined; until then the
    /// other fields are zero.
    bool evaluated = false;
    /// The measured temperature [K] of the last evaluation.
    double measured_temperature = 0.0;
    /// ON_OFF: the switch; PidHeater: whether the power is not zero;
    /// otherwise whether the power is positive.
    bool on = false;
    /// The power [W] over all its load nodes.
    double power = 0.0;
    /// Transient: switch-ons counted at the ends of time steps, and at the
    /// middle of an adaptive one, which is solved in two halves.
    int switch_ons = 0;
    /// Transient: the time [s] of the steps that ended with the heater on.
    /// Adaptive steps are uneven, so each half counts by its trapezoid, as
    /// the solver integrates the power: whole when the heater was on at both
    /// ends, half when it switched.
    double time_on = 0.0;
    /// Transient: time_on over the length of the same steps, those since the
    /// heater was defined or last reset (a PeriodicState resets it at the
    /// start of each period). Steady state: the power over the power
    /// available.
    double duty_cycle = 0.0;
    /// PidHeater: the three terms of the last evaluation [W].
    double proportional = 0.0;
    double integral = 0.0;
    double derivative = 0.0;
};

/// How the loads of a heater follow the temperatures, to first order, around
/// its last evaluation. The heater measures a temperature, which moves its
/// drive (a thermostat: the fraction of its power; a PID: its power in W),
/// which moves its loads.
struct HeaterSlope {
    /// A node, by its internal index, and a derivative.
    struct Term {
        Index node = 0;
        double value = 0.0;
    };
    /// d(measured temperature)/d(temperature) of the sensor nodes.
    std::vector<Term> sensors;
    /// d(load)/d(drive) of the load nodes [W].
    std::vector<Term> loads;
    /// d(load)/d(own temperature) of the load nodes [W/K], at a fixed drive:
    /// a power read from a table at the temperature of each load node.
    std::vector<Term> own;
    /// The heater's position in the model's list, the same all along a solve.
    std::size_t heater = 0;
    /// The heater gives whatever power keeps its measured temperature: a
    /// node at a set point, a PID with an integral gain in a steady state.
    /// Of the members below only `integral` counts then: PIDs that hold the
    /// same temperature see the same error at each evaluation, so they share
    /// the power as their integral gains.
    bool holds = false;

    /// d(drive)/d(error), the error falling as the measured temperature
    /// rises: of a thermostat's fraction, or of the proportional term.
    double proportional = 0.0;
    /// d(error)/d(measured temperature): -1, or 0 inside a dead band.
    double error = -1.0;

    /// A PID in a transient: its power also moves with the integral and with
    /// the error of the last step's end.
    bool remembers = false;
    /// d(power)/d(integral) and d(power)/d(derivative of the error).
    double integral = 0.0;
    double derivative = 0.0;
    /// The time since the last step's end [s]; the integral grows over it
    /// unless the power is saturated.
    double step = 0.0;
    bool integrates = false;
    /// The power reached its limit within the step, and the integral is what
    /// the other two terms leave of it: d(integral)/d(error) and
    /// d(integral)/d(derivative of the error).
    bool reaches_limit = false;
    double integral_per_error = 0.0;
    double integral_per_derivative = 0.0;

    /// d(integral)/d(error at either end of the step).
    [[nodiscard]] double half_step() const noexcept {
        return integrates ? 0.5 * step : 0.0;
    }
    /// d(drive)/d(measured temperature) at the end of a step.
    [[nodiscard]] double drive() const noexcept {
        if (!remembers) {
            return error * proportional;
        }
        return step == 0.0 ? 0.0
                           : error * (proportional + (integral * half_step()) +
                                      (derivative / step));
    }
};

/// The model's native heaters: evaluated by the solvers themselves, with no
/// callback.
///
/// Every solver_loop callback of a solve evaluates them, right after the
/// formulas and before the user callbacks: each heater measures its sensor
/// nodes, sets its state and writes its load. A steady state evaluates them
/// once more before its first linear solve. The after_timestep callback of a
/// transient adds the step to their totals.
///
/// A heater overwrites the QI (or QR) of its load nodes at every evaluation:
/// a value given to that load before is lost, and two heaters on one node
/// add. A formula may not give a load a heater writes, nor the temperature of
/// a node a SET_POINT heater holds: solve() refuses both before it starts.
class Heaters {
  public:
    Heaters();
    ~Heaters();
    Heaters(const Heaters&) = delete;
    Heaters& operator=(const Heaters&) = delete;
    Heaters(Heaters&&) noexcept;
    Heaters& operator=(Heaters&&) noexcept;

    /// When false the solvers do not evaluate the heaters: their loads keep
    /// their last values. The time steps still count in their totals.
    bool active{true};

    /// Defines a heater, or redefines one of the same name, which keeps its
    /// state and its totals. Throws std::invalid_argument for a heater with
    /// no sensor or load nodes, a node listed twice, factors that do not
    /// match the load nodes, an off temperature below the on temperature, a
    /// table dependence with no table name, a PROPORTIONAL steady damping
    /// outside (0, 1], or negative PID limits.
    void define(const std::string& name, ThermostatHeater heater);
    void define(const std::string& name, PidHeater heater);
    /// Removes a heater; the loads it wrote keep their last values.
    bool remove(std::string_view name) noexcept;
    /// Defines the heaters of `other` here too; their state starts again.
    void copy_definitions(const Heaters& other);
    // Keeps every heater on its nodes when the model gives them new keys
    // (flatten, unflatten). Heaters take nodes of ROOT: one whose node goes
    // to a submodel keeps its last number, cannot solve while the node is
    // there, and has the new number once it is in ROOT again.
    void renumber_nodes(const detail::NodeRenumbering& renumbering);
    [[nodiscard]] bool contains(std::string_view name) const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return size() == 0U; }
    /// The names, in the order the heaters were defined.
    [[nodiscard]] std::vector<std::string> names() const;

    /// Throws std::out_of_range for an unknown name.
    [[nodiscard]] HeaterStatus status(std::string_view name) const;
    [[nodiscard]] const ThermostatHeater* find_thermostat(
        std::string_view name) const noexcept;
    [[nodiscard]] const PidHeater* find_pid(
        std::string_view name) const noexcept;

    /// Zeroes the switch-ons, the time on and the duty cycle of one heater
    /// and starts its duty cycle again at the model time `time`. Throws
    /// std::out_of_range for an unknown name.
    void reset(std::string_view name, double time);
    /// The same for every heater.
    void reset_all(double time);

    // The solvers call the three below; a driver that runs operations of
    // its own outside a solve (a deck's blocks) may call them too.

    /// At the start of a solve: checks the heaters against the model
    /// (throws std::invalid_argument naming the heater) and starts the PID
    /// terms and the steady damping again. It evaluates no heater: update()
    /// does, once the formulas ran.
    void begin_solve(ThermalMathematicalModel& tmm, bool steady);
    /// The next begin_solve() of a transient is the next period of the last
    /// one: the PID terms go on from it, whatever the model time it starts
    /// at. The heaters that are new start as in any solve.
    /// `false` takes that back: what comes next is a transient of its own.
    void continue_next_solve(bool continues = true) noexcept {
        _continue = continues;
    }
    /// Evaluates every heater at the model's temperatures and time, as the
    /// kind of solve begin_solve() last named, and writes the loads.
    void update(ThermalMathematicalModel& tmm);
    /// The steps of this solve are uneven: end_step() counts the time on by
    /// the trapezoidal rule until the next begin_solve() (see
    /// HeaterStatus::time_on). Called once the heaters are evaluated at the
    /// start of the first step.
    void begin_uneven_steps() noexcept;
    /// Adds the time step that ends at the model time to the totals.
    void end_step(const ThermalMathematicalModel& tmm);
    /// How the loads follow the temperatures around the last evaluation, one
    /// slope per heater (one per load node of a SET_POINT heater), for a
    /// solver that differentiates the energy balance. A heater whose loads do
    /// not follow any temperature there has none, and neither has an ON_OFF
    /// thermostat, whose power is constant between switches; a PID in a
    /// transient always has one. Empty when the heaters are not active.
    void slopes(const ThermalMathematicalModel& tmm,
                std::vector<HeaterSlope>& out) const;

    /// For a solver that takes a time step again (an adaptive step that
    /// rejects an attempt): keep the state of the heaters at the start of the
    /// step, and go back to it, so every attempt starts from the same on/off
    /// switches, PID terms and totals.
    void keep_step_start() noexcept;
    void restore_step_start() noexcept;

    /// Whether a load of a transient follows the temperatures by more than
    /// the switch of a thermostat: a proportional one, a power read at a
    /// temperature, a PID.
    [[nodiscard]] bool follow_temperatures() const noexcept;

    /// For a solver that chooses its time steps: appends the tables of time
    /// that give a thermostat its power between `start` and `end`. Call it
    /// after begin_solve().
    void append_timed_tables(double start, double end,
                             std::vector<TimedTable>& tables) const;

    /// What the heaters remember: their switches, the terms of the
    /// controllers, their last loads and their totals.
    class State;
    /// A copy of it, that restore() puts back in the heaters of the same
    /// names and kinds. The loads written in the nodes are not in it (see
    /// ModelState).
    [[nodiscard]] std::shared_ptr<const State> state() const;
    void restore(const State& state);

  private:
    struct Entry;
    class Evaluation;
    std::vector<std::unique_ptr<Entry>> _entries;
    bool _steady = false;
    bool _uneven_steps = false;
    bool _continue = false;
    // The node and coupling structure the indexes were resolved for.
    std::uint64_t _resolved_nodes = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t _resolved_conductive =
        std::numeric_limits<std::uint64_t>::max();
    std::uint64_t _resolved_radiative =
        std::numeric_limits<std::uint64_t>::max();
    // The internal indexes of the nodes some heater writes, per load.
    std::vector<Index> _written_qi;
    std::vector<Index> _written_qr;

    [[nodiscard]] Entry* find(std::string_view name) const noexcept;
    void add(const std::string& name, std::unique_ptr<Entry> entry);
    void check(ThermalMathematicalModel& tmm) const;
    static void check_one_way_inflow(
        ThermalMathematicalModel& tmm,
        const std::unordered_map<NodeNum, const Entry*>& held);
    void resolve(ThermalMathematicalModel& tmm);
    void write_loads(ThermalMathematicalModel& tmm) const;
};

}  // namespace pycanha
