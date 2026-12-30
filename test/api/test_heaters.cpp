#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/callback_registry.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver_registry.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/modelstate.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

using pycanha::HeaterLoad;
using pycanha::HeaterStatus;
using pycanha::MeasureMethod;
using pycanha::NodeNum;
using pycanha::PidHeater;
using pycanha::PowerDependence;
using pycanha::SteadyMode;
using pycanha::SubmodelId;
using pycanha::ThermalModel;
using pycanha::ThermostatHeater;
using pycanha::TransientMode;

constexpr double sink_temperature = 270.0;

void add_diffusive(ThermalModel& tm, int number, double temperature,
                   double capacity) {
    pycanha::Node node(number);
    node.set_T(temperature);
    node.set_C(capacity);
    tm.tmm().add_node(node);
}

void add_boundary(ThermalModel& tm, int number, double temperature) {
    pycanha::Node node(number);
    node.set_type(pycanha::BOUNDARY_NODE);
    node.set_T(temperature);
    tm.tmm().add_node(node);
}

// Node 1 (100 J/K) coupled by 1 W/K to the sink, node 2.
void plate_and_sink(ThermalModel& tm, double start_temperature) {
    add_diffusive(tm, 1, start_temperature, 100.0);
    add_boundary(tm, 2, sink_temperature);
    tm.tmm().add_conductive_coupling(1, 2, 1.0);
}

ThermostatHeater thermostat(std::vector<NodeNum> sensors,
                            std::vector<NodeNum> loads, double on, double off,
                            double power) {
    ThermostatHeater heater;
    heater.nodes.sensors = std::move(sensors);
    heater.nodes.loads = std::move(loads);
    heater.on_temperature = on;
    heater.off_temperature = off;
    heater.power = power;
    return heater;
}

void solve_steady(ThermalModel& tm) {
    auto& solver = tm.solvers().steady().steady_state();
    pycanha::solvers::Settings settings;
    settings.max_iterations = 5000;
    settings.tolerance = 1.0e-10;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    solver.deinitialize();
}

void solve_transient(ThermalModel& tm, double end_time, double time_step) {
    auto& solver = tm.solvers().transient().crank_nicolson();
    pycanha::solvers::Settings settings;
    settings.max_iterations = 50;
    settings.tolerance = 1.0e-10;
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, end_time, time_step, end_time);
    solver.initialize();
    solver.solve();
    solver.deinitialize();
}

double temperature(ThermalModel& tm, int node) {
    return tm.tmm().nodes().get_T(node);
}

// The on/off law written as a callback, for comparison with the native one:
// the same rule at the same points of the solve, and the same totals.
struct CallbackThermostat {
    double on = 0.0;
    double off = 0.0;
    double power = 0.0;
    bool state = false;
    bool state_at_step_end = false;
    int switch_ons = 0;
    double time_on = 0.0;
    double last_time = 0.0;

    void attach(ThermalModel& tm) {
        tm.callbacks().solver_loop = [this](pycanha::CallbackContext& ctx) {
            const double measured = ctx.tmm().nodes().get_T(1);
            if (measured <= on) {
                state = true;
            } else if (measured >= off) {
                state = false;
            }
            ctx.tmm().nodes().set_qi(1, state ? power : 0.0);
        };
        tm.callbacks().after_timestep =
            [this](const pycanha::CallbackContext& ctx) {
                if (state) {
                    switch_ons += state_at_step_end ? 0 : 1;
                    time_on += ctx.time() - last_time;
                }
                state_at_step_end = state;
                last_time = ctx.time();
            };
    }
};

}  // namespace

TEST_CASE(
    "A native on/off thermostat does what the same law as a callback "
    "does",
    "[api][heaters]") {
    ThermalModel native("native");
    plate_and_sink(native, 300.0);
    native.heaters().define("h", thermostat({1}, {1}, 280.0, 285.0, 40.0));
    solve_transient(native, 2000.0, 1.0);

    ThermalModel callback("callback");
    plate_and_sink(callback, 300.0);
    CallbackThermostat law{.on = 280.0, .off = 285.0, .power = 40.0};
    law.attach(callback);
    solve_transient(callback, 2000.0, 1.0);

    const HeaterStatus status = native.heaters().status("h");
    REQUIRE(temperature(native, 1) ==
            Catch::Approx(temperature(callback, 1)).margin(1.0e-12));
    REQUIRE(status.switch_ons == law.switch_ons);
    REQUIRE(status.switch_ons > 3);
    REQUIRE(status.time_on == Catch::Approx(law.time_on).margin(1.0e-9));
    REQUIRE(status.duty_cycle ==
            Catch::Approx(law.time_on / 2000.0).margin(1.0e-12));
    REQUIRE(status.on == law.state);
    REQUIRE(native.tmm().nodes().get_qi(1) == (law.state ? 40.0 : 0.0));
    // Kept in its band once it reached it.
    REQUIRE(temperature(native, 1) > 279.0);
    REQUIRE(temperature(native, 1) < 286.0);
}

TEST_CASE("The duty cycle counts the steps of every solve", "[api][heaters]") {
    // The same 1000 s again: the model time goes back, the totals go on.
    ThermalModel tm("repeated");
    plate_and_sink(tm, 300.0);
    tm.heaters().define("h", thermostat({1}, {1}, 280.0, 285.0, 40.0));
    double time_on = 0.0;
    for (int solve = 1; solve <= 3; ++solve) {
        solve_transient(tm, 1000.0, 1.0);
        const HeaterStatus status = tm.heaters().status("h");
        REQUIRE(status.time_on > time_on);
        REQUIRE(status.duty_cycle ==
                Catch::Approx(status.time_on / (1000.0 * solve)).margin(1e-12));
        time_on = status.time_on;
    }
    // After a reset, the next solve alone.
    tm.heaters().reset_all(tm.tmm().time);
    solve_transient(tm, 1000.0, 1.0);
    const HeaterStatus status = tm.heaters().status("h");
    REQUIRE(status.duty_cycle ==
            Catch::Approx(status.time_on / 1000.0).margin(1e-12));
}

TEST_CASE("Proportional thermostats reach the law's fixed point",
          "[api][heaters]") {
    // 20 W over a 40 K band on 1 W/K: G (T - 270) = 20 (320 - T) / 40.
    const double expected = ((20.0 * 320.0 / 40.0) + sink_temperature) / 1.5;
    auto heater = thermostat({1}, {1}, 280.0, 320.0, 20.0);
    heater.transient_mode = TransientMode::PROPORTIONAL;

    SECTION("transient") {
        ThermalModel tm("transient");
        plate_and_sink(tm, 300.0);
        tm.heaters().define("h", heater);
        solve_transient(tm, 6000.0, 10.0);
        REQUIRE(temperature(tm, 1) == Catch::Approx(expected).margin(1e-6));
        REQUIRE(tm.heaters().status("h").on);
    }
    SECTION("steady state, undamped and damped") {
        for (const double damping : {1.0, 0.3}) {
            ThermalModel tm("steady");
            plate_and_sink(tm, 300.0);
            heater.steady_damping = damping;
            tm.heaters().define("h", heater);
            solve_steady(tm);
            REQUIRE(temperature(tm, 1) == Catch::Approx(expected).margin(1e-7));
            const HeaterStatus status = tm.heaters().status("h");
            REQUIRE(status.power ==
                    Catch::Approx(expected - sink_temperature).margin(1e-6));
            REQUIRE(status.duty_cycle ==
                    Catch::Approx(status.power / 20.0).margin(1e-12));
        }
    }
}

TEST_CASE("A steady fixed fraction ignores the temperatures",
          "[api][heaters]") {
    ThermalModel tm("fixed");
    plate_and_sink(tm, 300.0);
    auto heater = thermostat({1}, {1}, 100.0, 101.0, 20.0);
    heater.steady_mode = SteadyMode::FIXED;
    heater.steady_fraction = 0.25;
    tm.heaters().define("h", heater);
    solve_steady(tm);
    REQUIRE(temperature(tm, 1) == Catch::Approx(275.0).margin(1e-9));
    REQUIRE(tm.heaters().status("h").duty_cycle == Catch::Approx(0.25));
}

TEST_CASE("A steady set point holds the load node and gives what it needs",
          "[api][heaters]") {
    ThermalModel tm("set_point");
    plate_and_sink(tm, 300.0);
    add_diffusive(tm, 4, 290.0, 50.0);
    add_boundary(tm, 3, 3.0);
    tm.tmm().add_conductive_coupling(1, 4, 0.5);
    tm.tmm().add_conductive_coupling(4, 2, 0.5);
    tm.tmm().add_radiative_coupling(1, 3, 0.01);
    tm.tmm().nodes().set_qs(1, 2.0);
    auto heater = thermostat({4}, {1}, 280.0, 285.0, 10.0);
    heater.steady_mode = SteadyMode::SET_POINT;
    heater.steady_set_point = 300.0;
    tm.heaters().define("h", heater);
    solve_steady(tm);

    // Node 4 settles half-way between node 1 and the sink.
    const double lost = (300.0 - sink_temperature) + (0.5 * (300.0 - 285.0)) +
                        (pycanha::STF_BOLTZ * 0.01 *
                         (std::pow(300.0, 4.0) - std::pow(3.0, 4.0)));
    const HeaterStatus status = tm.heaters().status("h");
    REQUIRE(temperature(tm, 1) == 300.0);
    REQUIRE(temperature(tm, 4) == Catch::Approx(285.0).margin(1e-8));
    REQUIRE(status.measured_temperature == Catch::Approx(285.0).margin(1e-8));
    // Above the nominal power: a set point is not limited by it.
    REQUIRE(status.power == Catch::Approx(lost - 2.0).margin(1e-7));
    REQUIRE(tm.tmm().nodes().get_qi(1) == Catch::Approx(lost - 2.0));
    REQUIRE(status.on);

    SECTION("a node that gains more than it loses takes a negative load") {
        tm.tmm().nodes().set_qs(1, 60.0);
        solve_steady(tm);
        REQUIRE(tm.heaters().status("h").power ==
                Catch::Approx(lost - 60.0).margin(1e-7));
        REQUIRE_FALSE(tm.heaters().status("h").on);
    }
}

TEST_CASE("Heaters measure the mean, the minimum or the maximum",
          "[api][heaters]") {
    ThermalModel tm("measure");
    plate_and_sink(tm, 300.0);
    add_diffusive(tm, 5, 300.0, 1.0e4);
    add_boundary(tm, 6, 280.0);
    add_boundary(tm, 7, 300.0);
    tm.tmm().add_conductive_coupling(5, 2, 1.0);
    const std::vector<NodeNum> sensors{2, 6, 7};
    for (const auto method : {MeasureMethod::AVERAGE, MeasureMethod::MINIMUM,
                              MeasureMethod::MAXIMUM}) {
        auto heater = thermostat(sensors, {5}, 100.0, 101.0, 1.0);
        heater.nodes.measure = method;
        tm.heaters().define("h", heater);
        solve_steady(tm);
        const double measured = tm.heaters().status("h").measured_temperature;
        if (method == MeasureMethod::AVERAGE) {
            // Not weighted: the sensors are boundary nodes, with no capacity.
            REQUIRE(measured == Catch::Approx(850.0 / 3.0));
        } else if (method == MeasureMethod::MINIMUM) {
            REQUIRE(measured == sink_temperature);
        } else {
            REQUIRE(measured == 300.0);
        }
    }
}

TEST_CASE(
    "Heaters overwrite their loads, add on a shared node and follow "
    "their factors",
    "[api][heaters]") {
    ThermalModel tm("loads");
    plate_and_sink(tm, 300.0);
    add_diffusive(tm, 5, 300.0, 100.0);
    tm.tmm().add_conductive_coupling(5, 2, 1.0);
    tm.tmm().nodes().set_qi(1, 5.0);
    tm.tmm().nodes().set_qi(5, 7.0);
    auto split = thermostat({1}, {1, 5}, 1000.0, 1001.0, 40.0);
    split.nodes.factors = {0.25, 0.75};
    split.steady_mode = SteadyMode::FIXED;
    auto single = thermostat({1}, {5}, 1000.0, 1001.0, 4.0);
    single.steady_mode = SteadyMode::FIXED;
    auto other = thermostat({1}, {1}, 1000.0, 1001.0, 3.0);
    other.steady_mode = SteadyMode::FIXED;
    other.nodes.load = HeaterLoad::QR;
    tm.heaters().define("split", split);
    tm.heaters().define("single", single);
    tm.heaters().define("other", other);
    solve_steady(tm);

    const auto& nodes = tm.tmm().nodes();
    REQUIRE(tm.tmm().nodes().get_qi(1) == Catch::Approx(10.0));
    REQUIRE(tm.tmm().nodes().get_qi(5) == Catch::Approx(34.0));
    REQUIRE(tm.tmm().nodes().get_qr(1) == Catch::Approx(3.0));
    REQUIRE(nodes.qr_vector.size() == nodes.qi_vector.size());
    REQUIRE(temperature(tm, 1) ==
            Catch::Approx(sink_temperature + 13.0).margin(1e-9));
    REQUIRE(temperature(tm, 5) ==
            Catch::Approx(sink_temperature + 34.0).margin(1e-9));
    REQUIRE(tm.heaters().status("split").power == Catch::Approx(40.0));
}

TEST_CASE("A heater's power can follow a table", "[api][heaters]") {
    SECTION("of each load node's temperature") {
        ThermalModel tm("table_temperature");
        plate_and_sink(tm, 300.0);
        Eigen::VectorXd x(2);
        Eigen::VectorXd y(2);
        x << 200.0, 400.0;
        y << 10.0, 30.0;
        tm.tmm().parameters().add_table("law", pycanha::LookupTable1D(x, y));
        auto heater = thermostat({2}, {1}, 1000.0, 1001.0, 0.0);
        heater.power_dependence = PowerDependence::LOAD_TEMPERATURE;
        heater.power_table = "law";
        heater.steady_mode = SteadyMode::FIXED;
        tm.heaters().define("h", heater);
        solve_steady(tm);
        // T - 270 = -10 + 0.1 T.
        REQUIRE(temperature(tm, 1) == Catch::Approx(260.0 / 0.9).margin(1e-8));
    }
    SECTION("of the time, cyclic") {
        ThermalModel tm("table_time");
        plate_and_sink(tm, 300.0);
        Eigen::VectorXd x(2);
        Eigen::VectorXd y(2);
        x << 0.0, 100.0;
        y << 10.0, 30.0;
        tm.tmm().parameters().add_table("schedule",
                                        pycanha::LookupTable1D(x, y));
        auto heater = thermostat({1}, {1}, 1000.0, 1001.0, 0.0);
        heater.power_dependence = PowerDependence::TIME;
        heater.power_table = "schedule";
        heater.power_period = 100.0;
        heater.multiplier = 2.0;
        tm.heaters().define("h", heater);
        solve_transient(tm, 250.0, 10.0);
        REQUIRE(tm.heaters().status("h").power == Catch::Approx(40.0));
    }
}

TEST_CASE("The initial state applies inside the band only", "[api][heaters]") {
    ThermalModel tm("initial");
    add_diffusive(tm, 1, 282.0, 1.0e6);
    add_diffusive(tm, 3, 282.0, 1.0e6);
    add_diffusive(tm, 4, 290.0, 1.0e6);
    add_boundary(tm, 2, sink_temperature);
    for (const int node : {1, 3, 4}) {
        tm.tmm().add_conductive_coupling(node, 2, 1.0e-3);
    }
    auto off = thermostat({1}, {1}, 280.0, 285.0, 1.0);
    auto on = thermostat({3}, {3}, 280.0, 285.0, 1.0);
    on.initially_on = true;
    auto above = thermostat({4}, {4}, 280.0, 285.0, 1.0);
    above.initially_on = true;
    tm.heaters().define("off", off);
    tm.heaters().define("on", on);
    tm.heaters().define("above", above);
    solve_transient(tm, 10.0, 10.0);
    REQUIRE_FALSE(tm.heaters().status("off").on);
    REQUIRE(tm.heaters().status("on").on);
    REQUIRE(tm.heaters().status("on").switch_ons == 1);
    REQUIRE_FALSE(tm.heaters().status("above").on);

    tm.heaters().reset("on", tm.tmm().time);
    REQUIRE(tm.heaters().status("on").switch_ons == 0);
    REQUIRE(tm.heaters().status("on").time_on == 0.0);
}

TEST_CASE("A steady state leaves a thermostat's switch as it was",
          "[api][heaters]") {
    // 282.5 K, between 280 K and 285 K, on a sink at 270 K: 20 W more or less
    // for 1 s are 0.2 K of the 100 J/K.
    const bool initially_on = GENERATE(false, true);
    const auto make = [initially_on](ThermalModel& tm) {
        plate_and_sink(tm, 282.5);
        auto heater = thermostat({1}, {1}, 280.0, 285.0, 20.0);
        heater.initially_on = initially_on;
        tm.heaters().define("h", heater);
    };
    ThermalModel alone("alone");
    make(alone);
    solve_transient(alone, 1.0, 0.1);

    ThermalModel after("after_a_steady_state");
    make(after);
    solve_steady(after);
    after.tmm().nodes().set_T(1, 282.5);
    solve_transient(after, 1.0, 0.1);

    REQUIRE(after.heaters().status("h").on == initially_on);
    REQUIRE(temperature(after, 1) ==
            Catch::Approx(temperature(alone, 1)).margin(1e-9));

    // And the state a transient ended in, over a steady state.
    after.tmm().nodes().set_T(1, 279.0);
    solve_transient(after, 1.0, 0.1);
    REQUIRE(after.heaters().status("h").on);
    solve_steady(after);
    after.tmm().nodes().set_T(1, 282.5);
    solve_transient(after, 1.0, 0.1);
    REQUIRE(after.heaters().status("h").on);
}

TEST_CASE("A PID heater holds its set point", "[api][heaters]") {
    PidHeater pid;
    pid.nodes.sensors = {1};
    pid.nodes.loads = {1};
    pid.set_point = 290.0;

    SECTION("transient, proportional-integral") {
        ThermalModel tm("pid_transient");
        plate_and_sink(tm, 300.0);
        pid.proportional_gain = 5.0;
        pid.integral_gain = 0.2;
        pid.max_power = 100.0;
        tm.heaters().define("pid", pid);
        solve_transient(tm, 3000.0, 1.0);
        const HeaterStatus status = tm.heaters().status("pid");
        REQUIRE(temperature(tm, 1) == Catch::Approx(290.0).margin(1e-4));
        REQUIRE(status.power == Catch::Approx(20.0).margin(1e-3));
        REQUIRE(status.integral == Catch::Approx(20.0).margin(1e-2));
    }
    SECTION("transient, saturated: no windup") {
        ThermalModel tm("pid_saturated");
        plate_and_sink(tm, 250.0);
        pid.proportional_gain = 5.0;
        pid.integral_gain = 0.2;
        pid.max_power = 10.0;
        tm.heaters().define("pid", pid);
        solve_transient(tm, 3000.0, 1.0);
        const HeaterStatus status = tm.heaters().status("pid");
        REQUIRE(temperature(tm, 1) == Catch::Approx(280.0).margin(1e-6));
        REQUIRE(status.power == 10.0);
        // The integral stopped growing at saturation.
        REQUIRE(status.integral < 10.0);
    }
    SECTION("steady state, in pseudo-time") {
        ThermalModel tm("pid_steady");
        plate_and_sink(tm, 300.0);
        pid.proportional_gain = 0.3;
        pid.integral_gain = 0.3;
        tm.heaters().define("pid", pid);
        solve_steady(tm);
        REQUIRE(temperature(tm, 1) == Catch::Approx(290.0).margin(1e-7));
    }
}

TEST_CASE("Inactive heaters leave their loads as they were", "[api][heaters]") {
    ThermalModel tm("inactive");
    plate_and_sink(tm, 300.0);
    tm.tmm().nodes().set_qi(1, 5.0);
    auto heater = thermostat({1}, {1}, 100.0, 101.0, 20.0);
    heater.steady_mode = SteadyMode::FIXED;
    // Damping is read in PROPORTIONAL only.
    heater.steady_damping = 0.0;
    tm.heaters().define("h", heater);
    REQUIRE_FALSE(tm.heaters().status("h").evaluated);

    tm.heaters().active = false;
    solve_steady(tm);
    REQUIRE(temperature(tm, 1) == Catch::Approx(275.0).margin(1e-9));
    REQUIRE_FALSE(tm.heaters().status("h").evaluated);

    tm.heaters().active = true;
    solve_steady(tm);
    REQUIRE(temperature(tm, 1) == Catch::Approx(290.0).margin(1e-9));
    REQUIRE(tm.heaters().status("h").evaluated);
}

TEST_CASE("Heaters refuse what they cannot do", "[api][heaters]") {
    ThermalModel tm("refusals");
    plate_and_sink(tm, 300.0);
    auto& heaters = tm.heaters();

    REQUIRE_THROWS_AS(heaters.define("h", thermostat({}, {1}, 1.0, 2.0, 1.0)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(heaters.define("h", thermostat({1}, {1}, 3.0, 2.0, 1.0)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        heaters.define("h", thermostat({1}, {1, 1}, 1.0, 2.0, 1.0)),
        std::invalid_argument);
    auto factors = thermostat({1}, {1}, 1.0, 2.0, 1.0);
    factors.nodes.factors = {0.5, 0.5};
    REQUIRE_THROWS_AS(heaters.define("h", factors), std::invalid_argument);
    REQUIRE(heaters.empty());
    REQUIRE_THROWS_AS(static_cast<void>(heaters.status("h")),
                      std::out_of_range);

    SECTION("a node that does not exist") {
        heaters.define("h", thermostat({1}, {9}, 1.0, 2.0, 1.0));
        REQUIRE_THROWS_AS(solve_steady(tm), std::invalid_argument);
    }
    SECTION("a load a formula also gives") {
        tm.tmm().formulas().add_formula("QI1", 3.0);
        heaters.define("h", thermostat({1}, {1}, 1.0, 2.0, 1.0));
        REQUIRE_THROWS_AS(solve_steady(tm), std::invalid_argument);
    }
    SECTION("a set point on a boundary node") {
        auto held = thermostat({1}, {2}, 1.0, 2.0, 1.0);
        held.steady_mode = SteadyMode::SET_POINT;
        heaters.define("h", held);
        REQUIRE_THROWS_AS(solve_steady(tm), std::invalid_argument);
    }
    SECTION("a table that does not exist") {
        auto missing = thermostat({1}, {1}, 1.0, 2.0, 1.0);
        missing.power_dependence = PowerDependence::TIME;
        missing.power_table = "nowhere";
        heaters.define("h", missing);
        REQUIRE_THROWS_AS(solve_steady(tm), std::invalid_argument);
    }
}

TEST_CASE("Heaters pause with the formulas of a step's later iterations",
          "[api][heaters]") {
    // formula_iterations = 1: the formulas, and the heaters, run at a
    // step's start and before its first iteration only, both at the start
    // temperatures; with 0 they run before every iteration.
    for (const int formula_iterations : {0, 1}) {
        ThermalModel tm("pause");
        plate_and_sink(tm, 300.0);
        auto heater = thermostat({1}, {1}, 280.0, 320.0, 20.0);
        heater.transient_mode = TransientMode::PROPORTIONAL;
        tm.heaters().define("h", heater);
        std::vector<double> step_start;
        std::vector<double> measured;
        double previous = temperature(tm, 1);
        tm.callbacks().after_timestep = [&](pycanha::CallbackContext& ctx) {
            step_start.push_back(previous);
            measured.push_back(
                ctx.tm().heaters().status("h").measured_temperature);
            previous = ctx.tmm().nodes().get_T(1);
        };
        auto& solver = tm.solvers().transient().crank_nicolson();
        pycanha::solvers::Settings settings;
        settings.max_iterations = 50;
        settings.tolerance = 1.0e-10;
        settings.formula_iterations = formula_iterations;
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 100.0, 10.0, 100.0);
        solver.initialize();
        solver.solve();
        solver.deinitialize();
        REQUIRE(measured.size() == 10U);
        for (std::size_t k = 0; k < measured.size(); ++k) {
            if (formula_iterations == 1) {
                REQUIRE(measured[k] == step_start[k]);
            } else {
                REQUIRE(measured[k] != step_start[k]);
            }
        }
    }
}

TEST_CASE("A step taken again starts from the heaters' switches at its start",
          "[api][heaters]") {
    ThermalModel tm("retake");
    plate_and_sink(tm, 279.0);
    tm.heaters().define("h", thermostat({1}, {1}, 280.0, 285.0, 40.0));
    tm.heaters().begin_solve(tm.tmm(), /*steady=*/false);
    tm.heaters().update(tm.tmm());  // below the band: on
    REQUIRE(tm.heaters().status("h").on);
    tm.heaters().keep_step_start();

    tm.tmm().nodes().set_T(1, 290.0);  // an attempt goes above: off
    tm.heaters().update(tm.tmm());
    REQUIRE_FALSE(tm.heaters().status("h").on);

    // Inside the band the switch holds: the step start's, once restored.
    tm.tmm().nodes().set_T(1, 282.0);
    tm.heaters().restore_step_start();
    tm.heaters().update(tm.tmm());
    REQUIRE(tm.heaters().status("h").on);

    SECTION("an adaptive transient keeps a thermostat in its band") {
        auto& solver = tm.solvers().transient().crank_nicolson();
        pycanha::solvers::Settings settings;
        settings.max_iterations = 50;
        settings.tolerance = 1.0e-10;
        settings.time_step_mode = pycanha::solvers::TimeStepMode::ADAPTIVE;
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 2000.0, 1.0, 2000.0);
        solver.initialize();
        solver.solve();
        solver.deinitialize();
        const HeaterStatus status = tm.heaters().status("h");
        REQUIRE(status.switch_ons > 3);
        REQUIRE(temperature(tm, 1) > 279.0);
        REQUIRE(temperature(tm, 1) < 286.0);
    }
}

TEST_CASE("Adaptive steps count what the heaters did in both halves",
          "[api][heaters]") {
    constexpr double end = 400.0;
    pycanha::solvers::Settings settings;
    settings.max_iterations = 100;
    settings.tolerance = 1.0e-9;
    settings.time_step_mode = pycanha::solvers::TimeStepMode::ADAPTIVE;
    settings.step_tolerance = GENERATE(1.0e-2, 1.0e-3, 1.0e-4);
    CAPTURE(*settings.step_tolerance);
    const auto solve = [&settings](ThermalModel& tm) {
        auto& solver = tm.solvers().transient().crank_nicolson();
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, end, 1.0, 50.0);
        solver.initialize();
        solver.solve();
        solver.deinitialize();
    };

    SECTION("the time on, the switch-ons and the duty cycle") {
        // 100 J/K and 0.5 W/K to 250 K, 60 W on at 290 K and off at 292 K:
        // the temperature goes from one to the other as an exponential of
        // 200 s towards 370 K or 250 K, in closed form.
        ThermalModel tm("adaptive_totals");
        add_diffusive(tm, 1, 295.0, 100.0);
        add_boundary(tm, 2, 250.0);
        tm.tmm().add_conductive_coupling(1, 2, 0.5);
        tm.heaters().define("h", thermostat({1}, {1}, 290.0, 292.0, 60.0));
        double time = 0.0;
        double at = 295.0;
        bool on = false;
        double time_on = 0.0;
        int switch_ons = 0;
        while (time < end) {
            const double limit = on ? 370.0 : 250.0;
            const double target = on ? 292.0 : 290.0;
            const double length = std::min(
                200.0 * std::log((at - limit) / (target - limit)), end - time);
            time_on += on ? length : 0.0;
            time += length;
            at = target;
            on = !on;
            switch_ons += (on && time < end) ? 1 : 0;
        }
        // Steps as long as the pulses, of 5 s, then steps shorter than them,
        // whose iterates switch the heater no more than its temperature does.
        const bool short_steps = GENERATE(false, true);
        CAPTURE(short_steps);
        if (short_steps) {
            settings.max_time_step = 4.0;
        }
        solve(tm);
        const HeaterStatus status = tm.heaters().status("h");
        CAPTURE(switch_ons, time_on, status.switch_ons, status.time_on);
        REQUIRE(status.time_on ==
                Catch::Approx(time_on).epsilon(short_steps ? 0.002 : 0.03));
        if (short_steps) {
            REQUIRE(std::abs(status.switch_ons - switch_ons) <= 1);
        }
        REQUIRE(status.duty_cycle ==
                Catch::Approx(status.time_on / end).margin(1e-12));
    }
    SECTION("a heater that is on, or off, from the start") {
        // 10 W to 250 K through 0.5 W/K stays under 290 K; from 350 K the
        // plate is still over 290 K after 183 s.
        ThermalModel tm("adaptive_from_the_start");
        add_diffusive(tm, 1, 280.0, 100.0);
        add_boundary(tm, 2, 250.0);
        tm.tmm().add_conductive_coupling(1, 2, 0.5);
        tm.heaters().define("h", thermostat({1}, {1}, 290.0, 292.0, 10.0));
        auto& solver = tm.solvers().transient().crank_nicolson();
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 100.0, 50.0, 100.0);
        solver.initialize();
        solver.solve();
        REQUIRE(tm.heaters().status("h").time_on ==
                Catch::Approx(100.0).margin(1e-9));
        REQUIRE(tm.heaters().status("h").duty_cycle ==
                Catch::Approx(1.0).margin(1e-12));
        tm.tmm().nodes().set_T(1, 350.0);
        solver.solve();
        solver.deinitialize();
        REQUIRE(tm.heaters().status("h").time_on ==
                Catch::Approx(100.0).margin(1e-9));
        REQUIRE(tm.heaters().status("h").duty_cycle ==
                Catch::Approx(0.5).margin(1e-12));
    }
    SECTION("the integral of a PID") {
        // From rest at the set point's distance: the integral of the error,
        // against steps of 0.05 s.
        PidHeater pid;
        pid.nodes.sensors = {1};
        pid.nodes.loads = {1};
        pid.set_point = 290.0;
        pid.proportional_gain = 2.0;
        pid.integral_gain = 0.05;
        ThermalModel fixed("fixed_pid");
        plate_and_sink(fixed, 280.0);
        fixed.heaters().define("pid", pid);
        solve_transient(fixed, 60.0, 0.05);
        ThermalModel adaptive("adaptive_pid");
        plate_and_sink(adaptive, 280.0);
        adaptive.heaters().define("pid", pid);
        auto& solver = adaptive.solvers().transient().crank_nicolson();
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 60.0, 1.0, 60.0);
        solver.initialize();
        solver.solve();
        solver.deinitialize();
        REQUIRE(adaptive.heaters().status("pid").integral ==
                Catch::Approx(fixed.heaters().status("pid").integral)
                    .epsilon(5e-3));
        REQUIRE(temperature(adaptive, 1) ==
                Catch::Approx(temperature(fixed, 1)).margin(0.05));
    }
}

TEST_CASE("A heater follows its nodes through flatten and unflatten",
          "[heaters][flatten]") {
    ThermalModel tm("submodels");
    auto& tmm = tm.tmm();
    add_boundary(tm, 9, 250.0);
    // Node 1 of a and of b, 1 W/K to node 9 each.
    std::vector<SubmodelId> ids;
    for (const char* name : {"a", "b"}) {
        ids.push_back(tmm.add_submodel(name));
        pycanha::Node node(1);
        node.set_T(250.0);
        node.set_C(100.0);
        tmm.add_node(node, ids.back());
        tmm.add_conductive_coupling(1, 9, 1.0, ids.back(),
                                    pycanha::ROOT_SUBMODEL);
    }

    const auto mapping =
        tmm.flatten(ids, std::vector<NodeNum>{100, 200});  // a:1 is 101
    tmm.heaters().define("heater", thermostat({101}, {101}, 300.0, 310.0, 5.0));
    solve_steady(tm);
    REQUIRE(tmm.nodes().get_T(101) == Catch::Approx(255.0));

    tmm.unflatten(mapping);
    REQUIRE_THROWS_AS(solve_steady(tm), std::invalid_argument);
    // A copy keeps the heater on the same node.
    const auto copied =
        tmm.flattened(ids, std::vector<NodeNum>{300, 400}).first;
    REQUIRE(copied->heaters().find_thermostat("heater")->nodes.loads ==
            std::vector<NodeNum>{301});

    // 101 is now b:1, and the heater stays on a:1.
    tmm.nodes().set_qi(1, 0.0, ids.front());
    static_cast<void>(tmm.flatten(ids, std::vector<NodeNum>{200, 100}));
    const auto* heater = tmm.heaters().find_thermostat("heater");
    REQUIRE(heater != nullptr);
    REQUIRE(heater->nodes.sensors == std::vector<NodeNum>{201});
    REQUIRE(heater->nodes.loads == std::vector<NodeNum>{201});
    solve_steady(tm);
    REQUIRE(tmm.nodes().get_T(201) == Catch::Approx(255.0));
    REQUIRE(tmm.nodes().get_T(101) == Catch::Approx(250.0));
}

TEST_CASE("A restored model keeps the nodes of a heater defined since",
          "[heaters][flatten][modelstate]") {
    ThermalModel tm("restored");
    auto& tmm = tm.tmm();
    add_boundary(tm, 9, 250.0);
    const std::vector<SubmodelId> ids{tmm.add_submodel("a")};
    for (const auto submodel : {pycanha::ROOT_SUBMODEL, ids.front()}) {
        pycanha::Node node(1);
        node.set_T(250.0);
        tmm.add_node(node, submodel);
        tmm.add_conductive_coupling(1, 9, 1.0, submodel,
                                    pycanha::ROOT_SUBMODEL);
    }
    const auto mapping = tmm.flatten(ids, std::vector<NodeNum>{100});
    tmm.heaters().define("heater", thermostat({101}, {101}, 300.0, 310.0, 5.0));
    const pycanha::ModelState state(tmm);
    tmm.heaters().define("heater", thermostat({1}, {1}, 300.0, 310.0, 5.0));
    state.restore(tmm);

    // The heater is on node 1 of ROOT, whatever happens to a:1.
    tmm.unflatten(mapping);
    static_cast<void>(tmm.flatten(ids, std::vector<NodeNum>{100}));
    REQUIRE(tmm.heaters().find_thermostat("heater")->nodes.loads ==
            std::vector<NodeNum>{1});
    solve_steady(tm);
    REQUIRE(tmm.nodes().get_T(1) == Catch::Approx(255.0));
    REQUIRE(tmm.nodes().get_T(101) == Catch::Approx(250.0));
}

TEST_CASE("A restored model solves again as the first time",
          "[api][heaters][modelstate]") {
    // An on/off thermostat with a memory between 280 and 285 K, a controller
    // with an integral, a load and a coupling that follow the time and a
    // temperature, and a load and a parameter that a callback leaves behind.
    ThermalModel tm("restored");
    plate_and_sink(tm, 282.0);
    add_diffusive(tm, 3, 282.0, 200.0);
    tm.tmm().add_conductive_coupling(1, 3, 0.5);
    tm.heaters().define("switch", thermostat({1}, {1}, 280.0, 285.0, 40.0));
    PidHeater controller;
    controller.nodes.sensors = {3};
    controller.nodes.loads = {3};
    controller.set_point = 290.0;
    controller.proportional_gain = 0.5;
    controller.integral_gain = 0.01;
    tm.heaters().define("controller", controller);
    tm.tmm().formulas().add_formula("GL(1,2)", "1.0 + 0.001 * T1");
    tm.tmm().formulas().add_formula("QS1", "0.001 * time");
    tm.tmm().formulas().apply_formulas();
    tm.callbacks().after_timestep = [](pycanha::CallbackContext& ctx) {
        auto& nodes = ctx.tmm().nodes();
        nodes.set_qr(3, 0.01 + nodes.get_qr(3));
        auto& parameters = ctx.tmm().parameters();
        parameters.set_parameter(
            "count", 1.0 + std::get<double>(parameters.get_parameter("count")));
    };
    tm.tmm().parameters().add_parameter("count", 0.0);
    tm.tmm().formulas().add_formula("QA3", "0.001 * count");
    tm.tmm().formulas().apply_formulas();

    const auto values = [&tm] {
        auto& nodes = tm.tmm().nodes();
        const HeaterStatus status = tm.heaters().status("switch");
        const auto& parameters = tm.tmm().parameters();
        return std::vector<double>{
            tm.tmm().time,
            std::get<double>(parameters.get_parameter("time")),
            std::get<double>(parameters.get_parameter("count")),
            nodes.get_qa(3),
            nodes.get_T(1),
            nodes.get_T(3),
            nodes.get_qs(1),
            nodes.get_qi(1),
            nodes.get_qi(3),
            nodes.get_qr(3),
            tm.tmm().conductive_couplings().get_coupling_value(1, 2),
            status.time_on,
            static_cast<double>(status.switch_ons),
            tm.heaters().status("controller").integral};
    };
    const std::vector<double> found = values();
    const pycanha::ModelState state(tm.tmm());
    solve_transient(tm, 133.0, 1.0);
    const std::vector<double> first = values();
    REQUIRE(first != found);

    // The temperatures alone do not take the model back.
    tm.tmm().nodes().set_T(1, 282.0);
    tm.tmm().nodes().set_T(3, 282.0);
    solve_transient(tm, 133.0, 1.0);
    REQUIRE(values() != first);

    state.restore(tm.tmm());
    REQUIRE(values() == found);
    solve_transient(tm, 133.0, 1.0);
    REQUIRE(values() == first);

    tm.tmm().add_conductive_coupling(3, 2, 1.0);
    REQUIRE_THROWS_AS(state.restore(tm.tmm()), std::invalid_argument);
    ThermalModel other("other");
    REQUIRE_THROWS_AS(state.restore(other.tmm()), std::invalid_argument);
}

// NOLINTEND(readability-function-cognitive-complexity)
