#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/callback_registry.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/solvers/periodic_state.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver_registry.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/data_model_store.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

namespace {

using pycanha::Index;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::SolveStatus;
using pycanha::solvers::transient::CrankNicolson;
using pycanha::solvers::transient::PeriodicMethod;
using pycanha::solvers::transient::PeriodicSettings;
using pycanha::solvers::transient::PeriodicState;

constexpr double period = 6000.0;
constexpr double time_step = 60.0;
constexpr int plate_side = 4;
constexpr int arithmetic_node = 500;
constexpr int first_chain_node = 501;
constexpr int chain_length = 3;
constexpr int space_node = 9999;
constexpr double start_temperature = 250.0;
// A plain transient from the start reaches the periodic state within about
// 1e-6 K after this many periods (slowest multiplier about 0.94).
constexpr int reference_periods = 300;

// An orbit model: a plate of 4 x 4 nodes in the sun for the first 55 % of
// each period (ramps of 5 %) and radiating to space; an equipment chain of
// three dissipating nodes with large capacities and weak links (the slow
// modes), joined to the centre of the plate through a node without capacity.
void build_orbit_model(ThermalMathematicalModel& model) {
    for (int node = 1; node <= plate_side * plate_side; ++node) {
        pycanha::Node plate(node);
        plate.set_T(start_temperature);
        plate.set_C(2000.0);
        model.add_node(plate);
    }
    pycanha::Node joint(arithmetic_node);
    joint.set_T(start_temperature);
    joint.set_C(0.0);
    model.add_node(joint);
    for (int link = 0; link < chain_length; ++link) {
        pycanha::Node equipment(first_chain_node + link);
        equipment.set_T(start_temperature);
        equipment.set_C(4000.0);
        model.add_node(equipment);
    }
    pycanha::Node space(space_node);
    space.set_type(pycanha::BOUNDARY_NODE);
    space.set_T(3.0);
    model.add_node(space);

    for (int row = 0; row < plate_side; ++row) {
        for (int col = 0; col < plate_side; ++col) {
            const int node = (row * plate_side) + col + 1;
            if (col + 1 < plate_side) {
                model.add_conductive_coupling(node, node + 1, 0.5);
            }
            if (row + 1 < plate_side) {
                model.add_conductive_coupling(node, node + plate_side, 0.5);
            }
            model.add_radiative_coupling(node, space_node, 0.05);
        }
    }
    const int centre = ((plate_side / 2) * plate_side) + (plate_side / 2) + 1;
    model.add_conductive_coupling(arithmetic_node, centre, 0.2);
    model.add_conductive_coupling(arithmetic_node, first_chain_node, 0.2);
    for (int link = 0; link < chain_length; ++link) {
        const int node = first_chain_node + link;
        if (link + 1 < chain_length) {
            model.add_conductive_coupling(node, node + 1, 0.05);
        }
        model.add_radiative_coupling(node, space_node, 0.005);
        model.nodes().set_qi(node, 2.0);
    }

    // The solar load of each plate node through a periodic table of time,
    // as orbital loads arrive in a model.
    constexpr double sun = 20.0;
    model.parameters().add_table(
        "sun", pycanha::LookupTable1D(
                   Eigen::Vector<double, 5>(0.0, 0.05 * period, 0.55 * period,
                                            0.6 * period, period),
                   Eigen::Vector<double, 5>(0.0, sun, sun, 0.0, 0.0),
                   pycanha::InterpolationMethod::Linear,
                   pycanha::ExtrapolationMethod::Periodic));
    for (int node = 1; node <= plate_side * plate_side; ++node) {
        model.formulas().add_formula(
            "QS" + std::to_string(node),
            std::to_string(1.0 + (0.1 * node)) + " * sun(time)");
    }
}

std::shared_ptr<ThermalMathematicalModel> make_orbit_model() {
    auto model = std::make_shared<ThermalMathematicalModel>("orbit");
    build_orbit_model(*model);
    return model;
}

// One period with a tight inner iteration, an output at every step. One
// thread: the model is small, and these tests run thousands of solves beside
// the other tests.
pycanha::solvers::Settings orbit_settings() {
    pycanha::solvers::Settings settings;
    settings.tolerance = 1.0e-10;
    settings.max_iterations = 50;
    settings.threads = 1;
    settings.start_time = 0.0;
    settings.end_time = period;
    settings.time_step = time_step;
    settings.output_interval = time_step;
    settings.output_attributes = {pycanha::DataModelAttribute::T};
    return settings;
}

Eigen::VectorXd diffusive_temperatures(const ThermalMathematicalModel& model) {
    const auto& values = model.nodes().T_vector;
    const Index count = model.nodes().get_num_diff_nodes();
    return Eigen::Map<const Eigen::VectorXd>(values.data(), count);
}

void set_diffusive_temperatures(ThermalMathematicalModel& model,
                                const Eigen::VectorXd& temperatures) {
    auto& values = model.nodes().T_vector;
    for (Index index = 0; index < temperatures.size(); ++index) {
        values[pycanha::to_sizet(index)] = temperatures(index);
    }
}

// The end of `reference_periods` plain transients, each started where the
// previous one ended, from the uniform start (whose node without capacity
// is in balance).
const Eigen::VectorXd& reference_state() {
    static const Eigen::VectorXd reference = [] {
        auto model = make_orbit_model();
        CrankNicolson plain(model);
        plain.set_settings(orbit_settings());
        plain.initialize();
        for (int repeat = 0; repeat < reference_periods; ++repeat) {
            plain.solve();
        }
        return Eigen::VectorXd(diffusive_temperatures(*model));
    }();
    return reference;
}

PeriodicSettings periodic_settings(PeriodicMethod method, double tolerance,
                                   int max_periods) {
    PeriodicSettings settings;
    settings.method = method;
    settings.tolerance = tolerance;
    settings.max_periods = max_periods;
    return settings;
}

// The reported period is a real transient: its first output is its start,
// its last one its end, which the model holds.
void check_reported_period(PeriodicState& solver,
                           const ThermalMathematicalModel& model) {
    const auto& report = solver.periodic_report();
    const auto& stored = solver.output_model().get_dense_attribute(
        pycanha::DataModelAttribute::T);
    const Index count = model.nodes().get_num_diff_nodes();
    const Eigen::VectorXd first = stored.values().row(0).head(count);
    const Eigen::VectorXd last =
        stored.values().row(stored.num_timesteps() - 1).head(count);
    REQUIRE((last - diffusive_temperatures(model)).cwiseAbs().maxCoeff() ==
            0.0);
    REQUIRE(std::abs((last - first).cwiseAbs().maxCoeff() - report.change()) <=
            1.0e-12);
    REQUIRE(std::cmp_equal(report.changes.size(), report.periods));
    REQUIRE(std::cmp_equal(report.predicted_errors.size(), report.periods));
    REQUIRE(std::cmp_equal(report.load_changes.size(), report.periods));
}

// A heater switched on below one temperature and off above another after
// each time step, its state kept between steps and periods.
struct Thermostat {
    int node = 0;
    double on_below = 0.0;
    double off_above = 0.0;
    double base_load = 0.0;  // QI of the node without the heater [W]
    double power = 0.0;      // [W]
    bool on = false;

    void operator()(pycanha::CallbackContext& context) {
        const double temperature = context.tmm().nodes().get_T(node);
        if (temperature < on_below) {
            on = true;
        } else if (temperature > off_above) {
            on = false;
        }
        static_cast<void>(
            context.tmm().nodes().set_qi(node, base_load + (on ? power : 0.0)));
    }
};

// 3 W on the last equipment node, 296-298 K: it cycles about every 4.5
// periods whatever the sun does, so no state repeats after one period.
Thermostat free_thermostat() {
    return {.node = first_chain_node + chain_length - 1,
            .on_below = 296.0,
            .off_above = 298.0,
            .base_load = 2.0,
            .power = 3.0};
}

// 5 W on plate node 1, 274-278 K, inside the node's orbital swing (about
// 268-284 K): on in eclipse, off in the sun, twice per period.
Thermostat orbit_thermostat() {
    return {.node = 1, .on_below = 274.0, .off_above = 278.0, .power = 5.0};
}

// A model with the thermostat, as a callback after every time step.
void add_thermostat(pycanha::ThermalModel& tm, Thermostat& thermostat) {
    tm.callbacks().after_timestep =
        [&thermostat](pycanha::CallbackContext& context) {
            thermostat(context);
        };
}

// No period met every test of the acceptance.
bool none_accepted(const pycanha::solvers::transient::PeriodicReport& report,
                   double tolerance) {
    for (std::size_t index = 0; index < report.changes.size(); ++index) {
        if (report.changes[index] <= tolerance &&
            !(report.predicted_errors[index] > tolerance) &&
            report.load_changes[index] <= tolerance) {
            return false;
        }
    }
    return true;
}

// set_periodic_settings() refuses `settings` and keeps the previous ones.
bool refused(PeriodicState& solver, const PeriodicSettings& settings) {
    const PeriodicSettings before = solver.periodic_settings();
    try {
        solver.set_periodic_settings(settings);
    } catch (const std::invalid_argument&) {
        return solver.periodic_settings() == before;
    }
    return false;
}

std::vector<PeriodicSettings> invalid_periodic_settings() {
    std::vector<PeriodicSettings> invalid(13);
    invalid[0].max_periods = 0;
    invalid[1].tolerance = 0.0;
    invalid[2].anderson_depth = -1;
    invalid[3].method = PeriodicMethod::ANDERSON;
    invalid[3].anderson_depth = 0;
    invalid[4].plain_periods = -1;
    invalid[5].max_correction = 0.0;
    invalid[6].growth_limit = 1.0;
    invalid[7].settling_time_step = -1.0;
    invalid[8].mass_scaling = 0.5;
    invalid[9].slow_multiplier = 1.0;
    invalid[10].slow_multiplier = 0.0;
    invalid[11].settling_tolerance = 0.0;
    invalid[12].max_settling_periods = 0;
    return invalid;
}

// Converged after settling; coarse periods cost less than a period each;
// with mass scaling the slow equipment chain (multiplier about 0.94) is
// found and scaled.
bool settled_as_asked(const pycanha::solvers::transient::PeriodicReport& report,
                      double coarse, double scaling) {
    const bool cheaper =
        coarse == 0.0 || report.equivalent_periods < report.periods;
    const bool scaled = scaling == 1.0 || (!report.slow_multipliers.empty() &&
                                           report.scaled_nodes > 0);
    return report.status == SolveStatus::CONVERGED &&
           report.settling_periods >= 1 &&
           report.periods > report.settling_periods && cheaper && scaled;
}

// Settling options: coarse periods of 300 s (20 steps), capacities of the
// slow nodes divided by 10, or both.
PeriodicSettings settling_settings(double settling_step, double scaling) {
    PeriodicSettings settings =
        periodic_settings(PeriodicMethod::NEWTON_PICARD, 1.0e-6, 60);
    settings.settling_time_step = settling_step;
    settings.mass_scaling = scaling;
    return settings;
}

}  // namespace

TEST_CASE("PeriodicState reaches the state of a long plain repetition",
          "[solver][transient][periodic]") {
    const auto method = GENERATE(PeriodicMethod::NEWTON_PICARD,
                                 PeriodicMethod::NEWTON_PICARD_ANDERSON,
                                 PeriodicMethod::ANDERSON);
    // Without capacity, or with one negligible for the step (its periodic
    // state differs from the reference by about 1e-7 K).
    const double joint_capacity = GENERATE(0.0, 1.0e-4);
    CAPTURE(pycanha::solvers::transient::to_string(method), joint_capacity);
    const Eigen::VectorXd& reference = reference_state();

    auto model = make_orbit_model();
    // The joint starts far out of balance: the solver balances it, or the
    // transients would keep the imbalance.
    REQUIRE(model->nodes().set_T(arithmetic_node, 350.0));
    REQUIRE(model->nodes().set_C(arithmetic_node, joint_capacity));
    PeriodicState solver(model);
    solver.set_settings(orbit_settings());
    solver.set_periodic_settings(periodic_settings(method, 1.0e-6, 60));
    solver.initialize();
    solver.solve();

    const auto& report = solver.periodic_report();
    INFO(report.to_string());
    REQUIRE(report.status == SolveStatus::CONVERGED);
    REQUIRE(solver.converged());
    REQUIRE(solver.report().status == SolveStatus::CONVERGED);
    REQUIRE(report.periods <= 25);
    REQUIRE(report.accelerated_periods > 0);
    REQUIRE((diffusive_temperatures(*model) - reference).cwiseAbs().maxCoeff() <
            1.0e-5);
    REQUIRE(solver.report().steps ==
            report.periods * static_cast<int>(period / time_step));
    check_reported_period(solver, *model);
}

TEST_CASE("PeriodicState follows one-way couplings and the network's constant",
          "[solver][transient][periodic][oneway]") {
    // The orbit model with twice the default Stefan-Boltzmann constant and
    // every GR halved, a flow from the plate's centre into the node without
    // capacity, and one from the space node into the first equipment node.
    const auto make_model = [] {
        auto model = make_orbit_model();
        model->set_stefan_boltzmann(2.0 * pycanha::STF_BOLTZ);
        for (int node = 1; node <= plate_side * plate_side; ++node) {
            model->radiative_couplings().set_coupling_value(node, space_node,
                                                            0.025);
        }
        for (int link = 0; link < chain_length; ++link) {
            model->radiative_couplings().set_coupling_value(
                first_chain_node + link, space_node, 0.0025);
        }
        const int centre =
            ((plate_side / 2) * plate_side) + (plate_side / 2) + 1;
        model->add_one_way_coupling(centre, arithmetic_node, 0.1);
        model->add_one_way_coupling(space_node, first_chain_node, 0.01);
        return model;
    };
    const Eigen::VectorXd reference = [&] {
        auto model = make_model();
        CrankNicolson plain(model);
        plain.set_settings(orbit_settings());
        plain.initialize();
        for (int repeat = 0; repeat < reference_periods; ++repeat) {
            plain.solve();
        }
        return Eigen::VectorXd(diffusive_temperatures(*model));
    }();

    auto model = make_model();
    REQUIRE(model->nodes().set_T(arithmetic_node, 350.0));
    PeriodicState solver(model);
    solver.set_settings(orbit_settings());
    solver.set_periodic_settings(
        periodic_settings(PeriodicMethod::NEWTON_PICARD, 1.0e-6, 60));
    solver.initialize();
    solver.solve();

    const auto& report = solver.periodic_report();
    INFO(report.to_string());
    REQUIRE(report.status == SolveStatus::CONVERGED);
    REQUIRE(report.periods <= 25);
    REQUIRE((diffusive_temperatures(*model) - reference).cwiseAbs().maxCoeff() <
            1.0e-5);
}

TEST_CASE("PeriodicState repeating plainly needs many more periods",
          "[solver][transient][periodic]") {
    const Eigen::VectorXd& reference = reference_state();
    auto model = make_orbit_model();
    PeriodicState solver(model);
    solver.set_settings(orbit_settings());
    solver.set_periodic_settings(
        periodic_settings(PeriodicMethod::PICARD, 1.0e-3, 400));
    solver.initialize();
    solver.solve();

    const auto& report = solver.periodic_report();
    INFO(report.to_string());
    REQUIRE(report.status == SolveStatus::CONVERGED);
    REQUIRE(report.accelerated_periods == 0);
    // Slowest multiplier about 0.94: the accelerated methods take fewer
    // than 25 periods for a thousand times tighter tolerance.
    REQUIRE(report.periods > 100);
    REQUIRE((diffusive_temperatures(*model) - reference).cwiseAbs().maxCoeff() <
            2.0e-3);
    // Accepted on the estimated distance, not on the change alone: the
    // change fell below the tolerance several periods earlier.
    REQUIRE(report.changes[report.changes.size() - 2] < 1.0e-3);
}

TEST_CASE("PeriodicState accepts a periodic start after one period",
          "[solver][transient][periodic]") {
    const auto method =
        GENERATE(PeriodicMethod::PICARD, PeriodicMethod::ANDERSON,
                 PeriodicMethod::NEWTON_PICARD);
    CAPTURE(pycanha::solvers::transient::to_string(method));
    auto model = make_orbit_model();
    // The state and the loads of the end of a long plain repetition.
    CrankNicolson plain(model);
    plain.set_settings(orbit_settings());
    plain.initialize();
    set_diffusive_temperatures(*model, reference_state());
    plain.solve();
    const Eigen::VectorXd start = diffusive_temperatures(*model);

    PeriodicState solver(model);
    solver.set_settings(orbit_settings());
    solver.set_periodic_settings(periodic_settings(method, 1.0e-4, 10));
    solver.initialize();
    solver.solve();

    const auto& report = solver.periodic_report();
    INFO(report.to_string());
    REQUIRE(report.status == SolveStatus::CONVERGED);
    REQUIRE(report.periods == 1);
    REQUIRE(report.accelerated_periods == 0);
    REQUIRE((diffusive_temperatures(*model) - start).cwiseAbs().maxCoeff() <
            1.0e-5);
    check_reported_period(solver, *model);
}

TEST_CASE("PeriodicState refuses a period whose loads do not close",
          "[solver][transient][periodic]") {
    auto model = make_orbit_model();
    CrankNicolson plain(model);
    plain.set_settings(orbit_settings());
    plain.initialize();
    set_diffusive_temperatures(*model, reference_state());
    plain.solve();
    // A solar load the formula overwrites at the first step: the transient
    // does not change, but the loads the first period started from are not
    // those it ends with.
    REQUIRE(model->nodes().set_qs(1, 99.0));

    PeriodicState solver(model);
    solver.set_settings(orbit_settings());
    solver.set_periodic_settings(
        periodic_settings(PeriodicMethod::NEWTON_PICARD, 1.0e-4, 10));
    solver.initialize();
    solver.solve();

    const auto& report = solver.periodic_report();
    INFO(report.to_string());
    REQUIRE(report.status == SolveStatus::CONVERGED);
    REQUIRE(report.periods == 2);
    REQUIRE(report.changes[0] < 1.0e-4);
    REQUIRE(report.load_changes[0] > 1.0);
    REQUIRE(report.load_changes[1] == 0.0);
}

TEST_CASE("PeriodicState reports no periodic state for a free thermostat",
          "[solver][transient][periodic]") {
    const auto method = GENERATE(
        PeriodicMethod::PICARD, PeriodicMethod::ANDERSON,
        PeriodicMethod::NEWTON_PICARD, PeriodicMethod::NEWTON_PICARD_ANDERSON);
    CAPTURE(pycanha::solvers::transient::to_string(method));
    pycanha::ThermalModel tm("thermostat");
    build_orbit_model(tm.tmm());
    Thermostat thermostat = free_thermostat();
    add_thermostat(tm, thermostat);

    auto& solver = tm.solvers().transient().periodic_state();
    solver.set_settings(orbit_settings());
    solver.set_periodic_settings(periodic_settings(method, 1.0e-3, 30));
    solver.initialize();
    solver.solve();

    const auto& report = solver.periodic_report();
    INFO(report.to_string());
    REQUIRE(report.status == SolveStatus::NOT_CONVERGED);
    REQUIRE_FALSE(solver.converged());
    REQUIRE(solver.report().status == SolveStatus::NOT_CONVERGED);
    REQUIRE(report.periods == 30);
    REQUIRE(none_accepted(report, 1.0e-3));
    check_reported_period(solver, tm.tmm());
}

TEST_CASE(
    "PeriodicState finds the state of a thermostat that follows the orbit",
    "[solver][transient][periodic]") {
    // The thermostat switches twice per period at the same steps once
    // settled: a periodic state exists, which plain repetition reaches.
    static const Eigen::VectorXd reference = [] {
        pycanha::ThermalModel tm("orbit_thermostat_reference");
        build_orbit_model(tm.tmm());
        Thermostat thermostat = orbit_thermostat();
        add_thermostat(tm, thermostat);
        auto& plain = tm.solvers().transient().crank_nicolson();
        plain.set_settings(orbit_settings());
        plain.initialize();
        for (int repeat = 0; repeat < reference_periods; ++repeat) {
            plain.solve();
        }
        return Eigen::VectorXd(diffusive_temperatures(tm.tmm()));
    }();
    const auto method = GENERATE(PeriodicMethod::NEWTON_PICARD,
                                 PeriodicMethod::NEWTON_PICARD_ANDERSON,
                                 PeriodicMethod::ANDERSON);
    CAPTURE(pycanha::solvers::transient::to_string(method));
    pycanha::ThermalModel tm("orbit_thermostat");
    build_orbit_model(tm.tmm());
    Thermostat thermostat = orbit_thermostat();
    add_thermostat(tm, thermostat);

    auto& solver = tm.solvers().transient().periodic_state();
    solver.set_settings(orbit_settings());
    solver.set_periodic_settings(periodic_settings(method, 1.0e-3, 40));
    solver.initialize();
    solver.solve();

    const auto& report = solver.periodic_report();
    INFO(report.to_string());
    REQUIRE(report.status == SolveStatus::CONVERGED);
    REQUIRE(report.periods <= 25);
    // The heater ends the period as it started it.
    REQUIRE(report.load_change() == 0.0);
    // Both within the tolerance of the periodic state.
    REQUIRE(
        (diffusive_temperatures(tm.tmm()) - reference).cwiseAbs().maxCoeff() <
        3.0e-3);
}

namespace {

// A node with a load that repeats every 1000 s and a native
// proportional-integral controller; a second heater is always on.
std::shared_ptr<ThermalMathematicalModel> make_controlled_model() {
    auto model = std::make_shared<ThermalMathematicalModel>("controlled");
    pycanha::Node node(1);
    node.set_T(290.0);
    node.set_C(500.0);
    model->add_node(node);
    pycanha::Node sink(2);
    sink.set_type(pycanha::BOUNDARY_NODE);
    sink.set_T(200.0);
    model->add_node(sink);
    model->add_conductive_coupling(1, 2, 1.0);
    Eigen::VectorXd x(5);
    Eigen::VectorXd y(5);
    x << 0.0, 300.0, 500.0, 800.0, 1000.0;
    y << 0.0, 0.0, 20.0, 0.0, 0.0;
    model->parameters().add_table(
        "sun",
        pycanha::LookupTable1D(x, y, pycanha::InterpolationMethod::Linear,
                               pycanha::ExtrapolationMethod::Periodic));
    model->formulas().add_formula("QS1", "sun(time)");
    pycanha::PidHeater controller;
    controller.nodes.sensors = {1};
    controller.nodes.loads = {1};
    controller.set_point = 300.0;
    controller.proportional_gain = 2.0;
    controller.integral_gain = 0.01;
    model->heaters().define("controller", controller);
    pycanha::ThermostatHeater always;
    always.nodes = controller.nodes;
    always.on_temperature = 1000.0;
    always.off_temperature = 1001.0;
    always.power = 1.0;
    model->heaters().define("always", always);
    return model;
}

pycanha::solvers::Settings controlled_settings() {
    pycanha::solvers::Settings settings;
    settings.tolerance = 1.0e-9;
    settings.max_iterations = 50;
    return settings;
}

}  // namespace

TEST_CASE("PeriodicState goes on with the integral of a native controller",
          "[solver][transient][periodic][heaters]") {
    // Period 60 of one continuous transient.
    CrankNicolson plain(make_controlled_model());
    plain.set_settings(controlled_settings());
    plain.set_simulation_time(0.0, 60000.0, 5.0, 5.0);
    plain.initialize();
    plain.solve();
    const auto& history = plain.output_model().T().values();
    const Eigen::VectorXd expected = history.col(0).tail(201);
    REQUIRE((expected - history.col(0).segment(history.rows() - 401, 201))
                .cwiseAbs()
                .maxCoeff() < 1.0e-8);
    // The controller holds the mean at its set point.
    REQUIRE(std::abs(expected.mean() - 300.0) < 0.05);

    const auto method =
        GENERATE(PeriodicMethod::PICARD, PeriodicMethod::NEWTON_PICARD,
                 PeriodicMethod::NEWTON_PICARD_ANDERSON);
    const double settling_step = GENERATE(0.0, 50.0);
    CAPTURE(pycanha::solvers::transient::to_string(method), settling_step);
    const auto model = make_controlled_model();
    PeriodicState solver(model);
    solver.set_settings(controlled_settings());
    solver.set_simulation_time(0.0, 1000.0, 5.0, 5.0);
    PeriodicSettings periodic = periodic_settings(method, 1.0e-6, 200);
    periodic.settling_time_step = settling_step;
    solver.set_periodic_settings(periodic);
    solver.initialize();
    solver.solve();
    INFO(solver.periodic_report().to_string());
    REQUIRE(solver.converged());
    const Eigen::VectorXd got = solver.output_model().T().values().col(0);
    REQUIRE((got - expected).cwiseAbs().maxCoeff() < 1.0e-4);

    // The totals are those of one period.
    const pycanha::HeaterStatus always = model->heaters().status("always");
    REQUIRE(std::abs(always.time_on - 1000.0) < 1.0e-9);
    REQUIRE(std::abs(always.duty_cycle - 1.0) < 1.0e-12);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("A transient after a PeriodicState starts its controllers again",
          "[solver][transient][periodic][heaters]") {
    // Also after one that stops between two periods, on a formula of a node
    // that does not exist, added in the last step of the first.
    const bool stops = GENERATE(false, true);
    const auto fresh = make_controlled_model();
    const auto used = make_controlled_model();
    PeriodicState periodic(used);
    periodic.set_settings(controlled_settings());
    periodic.set_simulation_time(0.0, 1000.0, 5.0, 5.0);
    periodic.initialize();
    if (stops) {
        used->c_callbacks_active = true;
        used->c_extern_callback_transient_after_timestep =
            [](ThermalMathematicalModel* model) {
                if (model->time > 999.0) {
                    model->formulas().add_formula("QE77", "1.0");
                }
            };
        REQUIRE_THROWS_AS(periodic.solve(),
                          pycanha::solvers::ModelChangedError);
        used->c_callbacks_active = false;
        REQUIRE(periodic.periodic_report().periods == 1);
        REQUIRE(used->formulas().remove_formula("QE77"));
    } else {
        periodic.solve();
    }
    used->nodes().set_T(1, 290.0);
    std::vector<double> ends;
    for (const auto& model : {fresh, used}) {
        CrankNicolson solver(model);
        solver.set_settings(controlled_settings());
        solver.set_simulation_time(0.0, 1000.0, 5.0, 1000.0);
        solver.initialize();
        solver.solve();
        ends.push_back(model->nodes().get_T(1));
    }
    REQUIRE(std::abs(ends[0] - ends[1]) < 1.0e-9);
}

TEST_CASE("PeriodicState refuses a period that is not whole time steps",
          "[solver][transient][periodic]") {
    auto model = make_orbit_model();
    PeriodicState solver(model);
    auto settings = orbit_settings();
    settings.time_step = 70.0;  // 6000 s is 85.7 steps
    solver.set_settings(settings);
    solver.initialize();
    REQUIRE_THROWS_AS(solver.solve(), std::invalid_argument);

    // The same for the settling time step.
    solver.deinitialize();
    solver.set_settings(orbit_settings());
    solver.set_periodic_settings(settling_settings(700.0, 1.0));
    solver.initialize();
    REQUIRE_THROWS_AS(solver.solve(), std::invalid_argument);
}

TEST_CASE("PeriodicState settles on coarse periods and scaled capacities",
          "[solver][transient][periodic]") {
    const auto [coarse, scaling] = GENERATE(
        std::pair{300.0, 1.0}, std::pair{0.0, 10.0}, std::pair{300.0, 10.0});
    CAPTURE(coarse, scaling);
    const Eigen::VectorXd& reference = reference_state();
    auto model = make_orbit_model();
    const std::vector<double> capacities = model->nodes().C_vector;
    PeriodicState solver(model);
    solver.set_settings(orbit_settings());
    solver.set_periodic_settings(settling_settings(coarse, scaling));
    solver.initialize();
    solver.solve();

    INFO(solver.periodic_report().to_string());
    REQUIRE(settled_as_asked(solver.periodic_report(), coarse, scaling));
    // The reported state is the model's own, at its time step and
    // capacities, which are back as they were.
    REQUIRE((diffusive_temperatures(*model) - reference).cwiseAbs().maxCoeff() <
            1.0e-5);
    REQUIRE(model->nodes().C_vector == capacities);
    REQUIRE_FALSE(model->thermal_data().models().has_model(
        solver.resolved_settings().output_name + "_settling"));
    check_reported_period(solver, *model);
}

TEST_CASE("Results taken before a periodic solve are its last period",
          "[solver][transient][periodic]") {
    using pycanha::DataModelAttribute;
    const auto model = make_orbit_model();
    PeriodicState solver(model);
    auto settings = orbit_settings();
    settings.output_attributes = {DataModelAttribute::T,
                                  DataModelAttribute::KL};
    solver.set_settings(settings);
    solver.set_periodic_settings(
        periodic_settings(PeriodicMethod::NEWTON_PICARD, 1.0e-6, 60));
    solver.initialize();
    const auto results = solver.output_model_ptr();
    solver.solve();
    REQUIRE(solver.converged());
    REQUIRE(solver.periodic_report().periods > 1);
    REQUIRE(solver.output_model_ptr() == results);
    const Eigen::MatrixXd temperatures = results->T().values();
    const auto last = temperatures.rows() - 1;
    REQUIRE(
        (temperatures.row(last) - temperatures.row(0)).cwiseAbs().maxCoeff() <
        0.01);
    REQUIRE(results->conductive_couplings().num_timesteps() ==
            results->T().num_timesteps());

    // The next solve() has results of its own.
    model->nodes().set_qi(first_chain_node, 4.0);
    solver.solve();
    REQUIRE(solver.output_model_ptr() != results);
    REQUIRE((results->T().values().array() == temperatures.array()).all());
}

TEST_CASE("PeriodicState checks its settings",
          "[solver][transient][periodic]") {
    auto model = make_orbit_model();
    PeriodicState solver(model);
    REQUIRE(solver.name() == "PeriodicState");
    REQUIRE(solver.periodic_settings() == PeriodicSettings{});
    REQUIRE(solver.periodic_report().status == SolveStatus::NOT_RUN);
    REQUIRE(std::ranges::all_of(
        invalid_periodic_settings(),
        [&solver](const auto& settings) { return refused(solver, settings); }));
    REQUIRE(solver.periodic_settings() == PeriodicSettings{});
}

TEST_CASE("PeriodicState refuses to solve before initialize()",
          "[solver][transient][periodic]") {
    auto model = make_orbit_model();
    PeriodicState solver(model);
    REQUIRE_THROWS_AS(solver.solve(), std::invalid_argument);
}

TEST_CASE("The solver registry holds one PeriodicState",
          "[solver][transient][periodic]") {
    pycanha::ThermalModel tm("registry");
    build_orbit_model(tm.tmm());
    auto& first = tm.solvers().transient().periodic_state();
    auto& second = tm.solvers().transient().periodic_state();
    REQUIRE(&first == &second);
    REQUIRE(first.name() == "PeriodicState");
    REQUIRE(first.solver_type() ==
            pycanha::solvers::SolverType::CRANK_NICOLSON);

    first.set_settings(orbit_settings());
    first.set_periodic_settings(
        periodic_settings(PeriodicMethod::NEWTON_PICARD, 1.0e-3, 2));
    first.initialize();
    first.solve();
    const auto dict = first.periodic_report().to_dict();
    REQUIRE(std::get<std::int64_t>(dict.at("periods")) == 2);
    REQUIRE(std::get<std::string>(dict.at("method")) == "NEWTON_PICARD");
    REQUIRE(std::get<std::vector<double>>(dict.at("changes")).size() == 2);
    REQUIRE_FALSE(first.periodic_report().to_string().empty());
}
