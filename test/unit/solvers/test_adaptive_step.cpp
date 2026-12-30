// NOLINTBEGIN(readability-function-cognitive-complexity)
#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/callback_registry.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/periodic_state.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver_registry.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/thermaldata/timed_table.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

// time_step_mode = ADAPTIVE: Crank-Nicolson steps whose length follows an
// estimate of their local error.

namespace {

using pycanha::DataModelAttribute;
using pycanha::solvers::Backend;
using pycanha::solvers::CapacityScheme;
using pycanha::solvers::IterationMethod;
using pycanha::solvers::ResolveContext;
using pycanha::solvers::Settings;
using pycanha::solvers::SolverReport;
using pycanha::solvers::SolverType;
using pycanha::solvers::TimeStepMode;
using pycanha::solvers::transient::CrankNicolson;

// Node 1 (100 J/K, 10 W) - GL 1 W/K - node 2 (200 K): T(t) = 210 + 90
// exp(-t / 100 s) from 300 K.
constexpr double capacity = 100.0;
constexpr double conductance = 1.0;
constexpr double dissipation = 10.0;
constexpr double sink_temperature = 200.0;
constexpr double start_temperature = 300.0;

double exact(double time) {
    const double settled = sink_temperature + (dissipation / conductance);
    return settled + ((start_temperature - settled) *
                      std::exp(-time * conductance / capacity));
}

std::shared_ptr<pycanha::ThermalMathematicalModel> make_linear_model() {
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("linear");
    pycanha::Node node(1);
    node.set_T(start_temperature);
    node.set_C(capacity);
    node.set_qi(dissipation);
    pycanha::Node sink(2);
    sink.set_type(pycanha::BOUNDARY_NODE);
    sink.set_T(sink_temperature);
    model->add_node(node);
    model->add_node(sink);
    model->add_conductive_coupling(1, 2, conductance);
    return model;
}

Settings adaptive_settings(double end_time, double time_step,
                           double output_interval) {
    Settings settings;
    settings.tolerance = 1.0e-10;
    settings.max_iterations = 50;
    settings.threads = 1;
    settings.start_time = 0.0;
    settings.end_time = end_time;
    settings.time_step = time_step;
    settings.output_interval = output_interval;
    settings.time_step_mode = TimeStepMode::ADAPTIVE;
    return settings;
}

std::vector<double> output_times(const pycanha::DenseTimeSeries& table) {
    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(table.num_timesteps()));
    for (Eigen::Index row = 0; row < table.num_timesteps(); ++row) {
        times.push_back(table.times()(row));
    }
    return times;
}

// Three nodes with capacity, one of them (3) of a time constant of a few
// seconds, a node without any (4) and space, under a load that grows with the
// time.
std::shared_ptr<pycanha::ThermalMathematicalModel> make_stiff_model() {
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("stiff");
    const std::vector<double> capacities{500.0, 2000.0, 4.0, 0.0};
    for (int number = 1; number <= 4; ++number) {
        pycanha::Node node(number);
        node.set_T(300.0 - (5.0 * number));
        node.set_C(capacities[static_cast<std::size_t>(number - 1)]);
        model->add_node(node);
    }
    pycanha::Node space(99);
    space.set_type(pycanha::BOUNDARY_NODE);
    space.set_T(3.0);
    model->add_node(space);
    model->add_conductive_coupling(1, 2, 0.5);
    model->add_conductive_coupling(1, 3, 0.4);
    model->add_conductive_coupling(3, 4, 0.3);
    model->add_radiative_coupling(1, 99, 0.3);
    model->add_radiative_coupling(3, 99, 0.05);
    model->add_radiative_coupling(4, 99, 0.02);
    model->formulas().add_formula("QS3", "5.0 + 0.5 * time");
    return model;
}

// What changes during a step of the stiff model besides its load of time. All
// but the first two follow the temperatures; the loads by half as much as the
// couplings of node 3 do.
enum class Change : std::uint8_t {
    NOTHING,
    CAPACITY_WITH_TIME,
    CAPACITY,
    LOAD,
    HEATER,
    CALLBACK,
};

void add_change(pycanha::ThermalMathematicalModel& model, Change change) {
    constexpr double slope = 0.6;
    constexpr double balance = 285.0;
    switch (change) {
        case Change::NOTHING:
            return;
        case Change::CAPACITY_WITH_TIME:
            model.formulas().add_formula("C1", "500.0 + 5.0 * time");
            return;
        case Change::CAPACITY:
            model.formulas().add_formula("C1", "2.0 * T1");
            return;
        case Change::LOAD:
            model.formulas().add_formula("QI3", "0.6 * (T3 - 285.0)");
            return;
        case Change::HEATER: {
            pycanha::ThermostatHeater heater;
            heater.nodes.sensors = {3};
            heater.nodes.loads = {3};
            heater.on_temperature = 235.0;
            heater.off_temperature = 335.0;
            heater.power = slope * 100.0;
            heater.transient_mode = pycanha::TransientMode::PROPORTIONAL;
            model.heaters().define("heater", heater);
            return;
        }
        case Change::CALLBACK:
            model.python_callbacks_active = true;
            model.python_extern_callback_solver_loop = [&model]() {
                auto& nodes = model.nodes();
                nodes.set_qi(3, slope * (nodes.get_T(3) - balance));
            };
            return;
    }
}

// The largest difference from the exact solution at the outputs.
double largest_error(const CrankNicolson& solver) {
    const pycanha::DenseTimeSeries& table = solver.output_model().T();
    double largest = 0.0;
    for (Eigen::Index row = 0; row < table.num_timesteps(); ++row) {
        largest = std::max(largest, std::abs(table.values()(row, 0) -
                                             exact(table.times()(row))));
    }
    return largest;
}

struct LinearRun {
    double error = 0.0;
    SolverReport report;
};

LinearRun run_linear(double step_tolerance) {
    auto model = make_linear_model();
    CrankNicolson solver(model);
    Settings settings = adaptive_settings(500.0, 1.0, 50.0);
    settings.step_tolerance = step_tolerance;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    return {.error = largest_error(solver), .report = solver.report()};
}

// An orbit: a plate (node 1) radiating to space, in the sun until 2000 s,
// then in eclipse until 4000 s, with 10 s ramps, and an equipment node (2)
// conducting to it. The solar load comes through a table of time, as orbital
// loads do.
constexpr double eclipse_start = 2000.0;
constexpr double eclipse_end = 4000.0;
constexpr double ramp = 10.0;
constexpr double orbit_end = 6000.0;

void build_eclipse_model(pycanha::ThermalMathematicalModel& model) {
    pycanha::Node plate(1);
    plate.set_T(280.0);
    plate.set_C(500.0);
    pycanha::Node equipment(2);
    equipment.set_T(280.0);
    equipment.set_C(2000.0);
    equipment.set_qi(5.0);
    pycanha::Node space(99);
    space.set_type(pycanha::BOUNDARY_NODE);
    space.set_T(3.0);
    model.add_node(plate);
    model.add_node(equipment);
    model.add_node(space);
    model.add_conductive_coupling(1, 2, 0.5);
    model.add_radiative_coupling(1, 99, 0.3);
    model.add_radiative_coupling(2, 99, 0.02);
    constexpr double sun = 100.0;
    model.parameters().add_table(
        "sun", pycanha::LookupTable1D(
                   Eigen::Vector<double, 6>(0.0, eclipse_start,
                                            eclipse_start + ramp, eclipse_end,
                                            eclipse_end + ramp, orbit_end),
                   Eigen::Vector<double, 6>(sun, sun, 0.0, 0.0, sun, sun)));
    model.formulas().add_formula("QS1", "sun(time)");
}

Settings eclipse_settings(double time_step, double output_interval) {
    Settings settings;
    settings.tolerance = 1.0e-8;
    settings.max_iterations = 50;
    settings.threads = 1;
    settings.start_time = 0.0;
    settings.end_time = orbit_end;
    settings.time_step = time_step;
    settings.output_interval = output_interval;
    return settings;
}

// The plate and equipment temperatures at the outputs, one row per output.
Eigen::MatrixXd eclipse_temperatures(const Settings& settings) {
    pycanha::ThermalModel tm("eclipse");
    build_eclipse_model(tm.tmm());
    auto& solver = tm.solvers().transient().crank_nicolson();
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    return solver.output_model().T().values().leftCols(2);
}

// The reference: fixed steps of 1 s, an output every 100 s.
const Eigen::MatrixXd& eclipse_reference() {
    static const Eigen::MatrixXd reference =
        eclipse_temperatures(eclipse_settings(1.0, 100.0));
    return reference;
}

// The ends of the accepted steps of an adaptive eclipse run, and its report.
struct EclipseRun {
    Eigen::MatrixXd temperatures;
    std::vector<double> step_ends;
    SolverReport report;
    int time_changes = 0;
    int after_timesteps = 0;
};

EclipseRun run_eclipse_adaptive(double step_tolerance) {
    EclipseRun run;
    pycanha::ThermalModel tm("eclipse_adaptive");
    build_eclipse_model(tm.tmm());
    tm.callbacks().time_change = [&run](const pycanha::CallbackContext&) {
        ++run.time_changes;
    };
    tm.callbacks().after_timestep =
        [&run](const pycanha::CallbackContext& context) {
            ++run.after_timesteps;
            run.step_ends.push_back(context.time());
        };
    auto& solver = tm.solvers().transient().crank_nicolson();
    Settings settings = eclipse_settings(100.0, 100.0);
    settings.time_step_mode = TimeStepMode::ADAPTIVE;
    settings.step_tolerance = step_tolerance;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    run.temperatures = solver.output_model().T().values().leftCols(2);
    run.report = solver.report();
    return run;
}

// The longest step with a part in (from, to) [s].
double longest_step_across(const std::vector<double>& ends, double from,
                           double to) {
    double longest = 0.0;
    double previous = 0.0;
    for (const double end : ends) {
        if (previous < to && end > from) {
            longest = std::max(longest, end - previous);
        }
        previous = end;
    }
    return longest;
}

}  // namespace

TEST_CASE("Adaptive steps end at every output time and at end_time",
          "[solver][transient][adaptive]") {
    auto model = make_linear_model();
    CrankNicolson solver(model);
    // Outputs every 30 s of a 250 s run, the first step 7 s long.
    Settings settings = adaptive_settings(250.0, 7.0, 30.0);
    settings.step_tolerance = 1.0e-3;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();

    const std::vector<double> times = output_times(solver.output_model().T());
    REQUIRE(times.size() == 10);
    for (std::size_t index = 0; index + 1 < times.size(); ++index) {
        REQUIRE(times.at(index) == 30.0 * static_cast<double>(index));
    }
    REQUIRE(times.back() == 250.0);
    REQUIRE(model->time == 250.0);

    const SolverReport& report = solver.report();
    const std::string text = report.to_string();
    INFO(text);
    REQUIRE(report.converged());
    REQUIRE(report.steps >= 10);
    REQUIRE(report.max_step >= report.min_step);
    REQUIRE(report.max_step <= 30.0 + 1.0e-9);
    REQUIRE(report.max_step_error <= 1.0e-3);
    REQUIRE(largest_error(solver) < 1.0e-2);
}

TEST_CASE("An adaptive run of no length has its start as its only output",
          "[solver][transient][adaptive]") {
    auto model = make_linear_model();
    CrankNicolson solver(model);
    Settings settings = adaptive_settings(5.0, 7.0, 30.0);
    settings.start_time = 5.0;
    settings.output_attributes = {DataModelAttribute::T,
                                  DataModelAttribute::KL};
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();

    const auto& temperatures = solver.output_model().T();
    REQUIRE(output_times(temperatures) == std::vector<double>{5.0});
    REQUIRE(temperatures.values()(0, 0) == start_temperature);
    const auto& couplings =
        solver.output_model().get_sparse_attribute(DataModelAttribute::KL);
    REQUIRE(couplings.num_timesteps() == 1);
    REQUIRE(solver.report().steps == 0);
    REQUIRE(model->nodes().get_T(1) == start_temperature);
    REQUIRE(model->time == 5.0);
}

TEST_CASE("A tighter step tolerance takes more steps and errs less",
          "[solver][transient][adaptive]") {
    const LinearRun loose = run_linear(1.0e-2);
    const LinearRun tight = run_linear(1.0e-4);
    INFO("loose: " << loose.report.to_string());
    INFO("tight: " << tight.report.to_string());
    INFO("errors " << loose.error << " K and " << tight.error << " K");
    // The local error goes as h^3, the error over the run as h^2: a hundred
    // times tighter shortens the steps about 4.6 times and divides the error
    // by about 20 (3.5 and 17 measured: the first steps are short in both).
    REQUIRE(2 * tight.report.steps > 5 * loose.report.steps);
    REQUIRE(tight.error * 8.0 < loose.error);
    REQUIRE(loose.error < 5.0e-2);
}

TEST_CASE("Adaptive steps shorten at the entry to and exit from an eclipse",
          "[solver][transient][adaptive]") {
    const EclipseRun run = run_eclipse_adaptive(1.0e-2);
    const Eigen::MatrixXd& reference = eclipse_reference();
    const Eigen::MatrixXd fixed =
        eclipse_temperatures(eclipse_settings(100.0, 100.0));
    REQUIRE(run.temperatures.rows() == reference.rows());
    const double adaptive_error =
        (run.temperatures - reference).cwiseAbs().maxCoeff();
    const double fixed_error = (fixed - reference).cwiseAbs().maxCoeff();
    INFO(run.report.to_string());
    INFO("largest error: adaptive " << adaptive_error << " K, fixed 100 s "
                                    << fixed_error << " K");

    // Short steps across the ramps, steps of the output interval away from
    // them, and the whole orbit in far fewer steps than the reference.
    REQUIRE(longest_step_across(run.step_ends, eclipse_start,
                                eclipse_start + ramp) <= ramp);
    REQUIRE(longest_step_across(run.step_ends, eclipse_end,
                                eclipse_end + ramp) <= ramp);
    REQUIRE(longest_step_across(run.step_ends, 500.0, 1500.0) == 100.0);
    REQUIRE(run.report.rejected_steps > 0);
    REQUIRE(run.report.steps < 600);
    REQUIRE(adaptive_error < 0.05);
    REQUIRE(adaptive_error * 5.0 < fixed_error);
}

TEST_CASE("Adaptive steps do not pass over a pulse of a table of time",
          "[solver][transient][adaptive]") {
    // 100 W for 200 s in a run of 10000 s, on a node at rest: nothing else
    // asks for a step shorter than the run.
    constexpr double run_end = 10000.0;
    constexpr double pulse = 200.0;
    constexpr double power = 100.0;
    struct Case {
        std::string formula;
        double starts_at;
    };
    const auto pulsed =
        GENERATE(Case{.formula = "pulse(time)", .starts_at = 3000.0},
                 Case{.formula = "0.5*(pulse(time) + pulse(1.0*time))",
                      .starts_at = 3000.0},
                 Case{.formula = "pulse(2*time - shift)", .starts_at = 1750.0},
                 Case{.formula = "pulse", .starts_at = 3000.0});
    CAPTURE(pulsed.formula);
    const bool halved = pulsed.starts_at < 3000.0;

    auto model = make_linear_model();
    model->nodes().set_C(1, 1000.0);
    model->nodes().set_T(1, sink_temperature);
    model->conductive_couplings().set_coupling_value(1, 2, 0.1);
    model->parameters().add_parameter("shift", 500.0);
    const pycanha::LookupTable1D table(
        Eigen::Vector<double, 6>(0.0, 3000.0, 3001.0, 3000.0 + pulse,
                                 3001.0 + pulse, run_end),
        Eigen::Vector<double, 6>(0.0, 0.0, power, power, 0.0, 0.0));
    model->parameters().add_table("pulse", table,
                                  pulsed.formula == "pulse" ? "time" : "");
    model->formulas().add_formula("QI1", pulsed.formula);

    CrankNicolson solver(model);
    Settings settings = adaptive_settings(run_end, 10.0, run_end);
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();

    // The pulse enters as a step of its length, half of it when the argument
    // runs twice as fast, and decays with 10000 s.
    const double length = halved ? 0.5 * pulse : pulse;
    const double middle = pulsed.starts_at + (0.5 * (length + 1.0));
    const double expected =
        sink_temperature +
        (power * length / 1000.0 * std::exp(-(run_end - middle) / run_end));
    INFO(solver.report().to_string());
    REQUIRE(solver.report().converged());
    REQUIRE(model->nodes().get_T(1) ==
            Catch::Approx(expected).epsilon(0.0).margin(0.05));
    // Long steps still, away from the pulse.
    REQUIRE(solver.report().max_step > 500.0);
}

namespace {

// How near two times are the same [s]. Not in the functions: GCC says that a
// constant only a lambda reads is not used.
constexpr double near = 1.0e-9;

// The ends of the longest steps from `start` to `end` that the tables of time
// of the model's formulas allow, `end` left out.
std::vector<double> table_stops(const pycanha::ThermalMathematicalModel& model,
                                double start, double end) {
    std::vector<double> stops;
    const auto tables = model.formulas().timed_tables(start, end);
    double at = start;
    while (true) {
        const double reach =
            std::accumulate(tables.begin(), tables.end(), end,
                            [at](double before, const auto& table) {
                                return table.straight_until(at, before, 1.0e-9);
                            });
        REQUIRE(reach > at);
        if (reach >= end) {
            return stops;
        }
        stops.push_back(reach);
        at = reach;
    }
}

}  // namespace

TEST_CASE("The steps that the tables of time allow", "[parameters][adaptive]") {
    auto model = make_linear_model();
    auto& parameters = model->parameters();
    const auto stops = [&model](double start, double end) {
        return table_stops(*model, start, end);
    };
    using Times = std::vector<double>;
    // Node 1 heated by another formula than before.
    const auto heat = [&model](const std::string& formula) {
        static_cast<void>(model->formulas().remove_formula("QI1"));
        model->formulas().add_formula("QI1", formula);
    };

    // A sine wave of 1000 points a turn, with a noise of 0.4 % of its range,
    // takes few of them; two waves together do not take the steps of both.
    constexpr int points = 1001;
    const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(points, 0.0, 100.0);
    Eigen::VectorXd wave =
        (x.array() * (2.0 * std::numbers::pi_v<double> / 100.0)).sin();
    for (Eigen::Index point = 1; point < points; point += 2) {
        wave(point) += 0.008;
    }
    parameters.add_table("wave", pycanha::LookupTable1D(x, wave));
    heat("wave(time)");
    const std::size_t alone = stops(0.0, 100.0).size();
    REQUIRE(alone > 10U);
    REQUIRE(alone < 40U);
    heat("wave(time) + wave(0.9*time + 3)");
    REQUIRE(stops(0.0, 100.0).size() < alone + 10U);

    // A ramp, held outside: it turns at both ends. One that goes on does not.
    parameters.add_table(
        "ramp", pycanha::LookupTable1D(Eigen::Vector3d(10.0, 15.0, 20.0),
                                       Eigen::Vector3d(0.0, 5.0, 10.0)));
    heat("ramp(time)");
    REQUIRE(stops(0.0, 100.0) == Times{10.0, 20.0});
    REQUIRE(stops(10.0, 20.0).empty());
    heat("ramp(30 - time)");
    REQUIRE(stops(0.0, 100.0) == Times{10.0, 20.0});
    // Not a line in time, and a node's temperature.
    heat("ramp(time*time) + ramp(time + T2)");
    REQUIRE(stops(0.0, 100.0).empty());
    // The mean over the last 5 s turns where either end does.
    heat("ramp(time - 5, time)");
    REQUIRE(stops(0.0, 100.0) == Times{10.0, 15.0, 20.0, 25.0});
    model->formulas().active = false;
    REQUIRE(stops(0.0, 100.0).empty());
    model->formulas().active = true;

    // Every period, and every jump of a table of steps.
    parameters.add_table("orbit", pycanha::LookupTable1D(
                                      Eigen::Vector4d(0.0, 4.0, 5.0, 10.0),
                                      Eigen::Vector4d(1.0, 1.0, 0.0, 1.0),
                                      pycanha::InterpolationMethod::Linear,
                                      pycanha::ExtrapolationMethod::Periodic));
    heat("orbit(time)");
    REQUIRE(stops(3.0, 21.0) == Times{4.0, 5.0, 10.0, 14.0, 15.0, 20.0});
    parameters.add_table(
        "switch", pycanha::LookupTable1D(Eigen::Vector4d(0.0, 4.0, 5.0, 10.0),
                                         Eigen::Vector4d(1.0, 1.0, 0.0, 0.0),
                                         pycanha::InterpolationMethod::Step));
    heat("switch(time)");
    REQUIRE(stops(3.0, 21.0) == Times{5.0});
}

TEST_CASE("A parameter named as a constant moves the turns of a table",
          "[parameters][adaptive]") {
    auto model = make_linear_model();
    auto& parameters = model->parameters();
    parameters.add_table(
        "ramp", pycanha::LookupTable1D(Eigen::Vector3d(10.0, 15.0, 20.0),
                                       Eigen::Vector3d(0.0, 5.0, 10.0)));
    parameters.add_parameter("e", 10.0);
    static_cast<void>(model->formulas().remove_formula("QI1"));
    SECTION("in its argument") {
        model->formulas().add_formula("QI1", "ramp(time - e)");
        REQUIRE(table_stops(*model, 0.0, 100.0) ==
                std::vector<double>{20.0, 30.0});
    }
    SECTION("beside it") {
        model->formulas().add_formula("QI1", "e * ramp(time)");
        REQUIRE(table_stops(*model, 0.0, 100.0) ==
                std::vector<double>{10.0, 20.0});
    }
}

TEST_CASE("The steps that the table of a thermostat allows",
          "[heaters][adaptive]") {
    // 100 W between 4 s and 5 s, read at the time alone or modulo 8 s.
    const pycanha::LookupTable1D table(Eigen::Vector4d(0.0, 4.0, 5.0, 10.0),
                                       Eigen::Vector4d(0.0, 100.0, 0.0, 0.0),
                                       pycanha::InterpolationMethod::Step);
    const auto stops = [&table](double period, double start, double end) {
        const pycanha::TimedTable timed(table, {.period = period}, start, end);
        std::vector<double> found;
        double at = timed.straight_until(start, end, 1.0e-9);
        while (at < end) {
            found.push_back(at);
            at = timed.straight_until(at, end, 1.0e-9);
        }
        return found;
    };
    using Times = std::vector<double>;
    REQUIRE(stops(0.0, 0.0, 30.0) == Times{4.0, 5.0});
    REQUIRE(stops(8.0, 0.0, 30.0) ==
            Times{4.0, 5.0, 12.0, 13.0, 20.0, 21.0, 28.0, 29.0});
    // A run inside one period, not the first one.
    REQUIRE(stops(8.0, 17.0, 23.0) == Times{20.0, 21.0});
}

TEST_CASE("Adaptive steps do not pass over a pulse of a thermostat",
          "[solver][transient][adaptive][heaters]") {
    // 100 W for 200 s, once in the run or in each of its two halves.
    constexpr double run_end = 10000.0;
    constexpr double pulse = 200.0;
    constexpr double power = 100.0;
    const bool repeats = GENERATE(false, true);
    CAPTURE(repeats);

    auto model = make_linear_model();
    model->nodes().set_C(1, 1000.0);
    model->nodes().set_T(1, sink_temperature);
    model->conductive_couplings().set_coupling_value(1, 2, 0.1);
    model->parameters().add_table(
        "pulse",
        pycanha::LookupTable1D(
            Eigen::Vector<double, 6>(0.0, 3000.0, 3001.0, 3000.0 + pulse,
                                     3001.0 + pulse, run_end),
            Eigen::Vector<double, 6>(0.0, 0.0, power, power, 0.0, 0.0)));
    pycanha::ThermostatHeater heater;
    heater.nodes.sensors = {1};
    heater.nodes.loads = {1};
    heater.on_temperature = 1000.0;
    heater.off_temperature = 1001.0;
    heater.power_dependence = pycanha::PowerDependence::TIME;
    heater.power_table = "pulse";
    heater.power_period = repeats ? 0.5 * run_end : 0.0;
    model->heaters().define("heater", heater);

    CrankNicolson solver(model);
    solver.set_settings(adaptive_settings(run_end, 10.0, run_end));
    solver.initialize();
    solver.solve();

    // Each pulse is a step of its length that decays with 10000 s.
    const auto left = [](double starts_at) {
        const double middle = starts_at + (0.5 * (pulse + 1.0));
        return power * pulse / 1000.0 * std::exp(-(run_end - middle) / run_end);
    };
    const double expected =
        sink_temperature + left(3000.0) + (repeats ? left(8000.0) : 0.0);
    INFO(solver.report().to_string());
    REQUIRE(solver.report().converged());
    REQUIRE(model->nodes().get_T(1) ==
            Catch::Approx(expected).epsilon(0.0).margin(0.05));
    REQUIRE(solver.report().max_step > 500.0);
}

TEST_CASE("A rejected step runs its callbacks again, after_timestep once",
          "[solver][transient][adaptive]") {
    const EclipseRun run = run_eclipse_adaptive(1.0e-2);
    REQUIRE(run.report.rejected_steps > 0);
    REQUIRE(run.after_timesteps == run.report.steps);
    // One at the start, then three per attempt: the end of the whole step,
    // the middle and the end of the halves.
    REQUIRE(run.time_changes ==
            1 + (3 * (run.report.steps + run.report.rejected_steps)));
    REQUIRE(std::ranges::is_sorted(run.step_ends));
    REQUIRE(std::ranges::adjacent_find(run.step_ends) == run.step_ends.end());
    REQUIRE(run.step_ends.back() == orbit_end);
}

TEST_CASE("Steps whose iterations do not converge are halved to the minimum",
          "[solver][transient][adaptive]") {
    auto model = make_linear_model();
    CrankNicolson solver(model);
    // One iteration never meets the tolerance; on this linear model it is
    // the trapezoidal step.
    Settings settings = adaptive_settings(5.0, 8.0, 0.0);
    settings.max_iterations = 1;
    settings.min_time_step = 1.0;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();

    const SolverReport& report = solver.report();
    INFO(report.to_string());
    // 5 s (to the end), 2.5 s and 1.25 s rejected, then 1 s steps, each as
    // two halves.
    REQUIRE(report.rejected_steps == 3);
    REQUIRE(report.steps == 5);
    REQUIRE(report.nonconverged_steps == 5);
    REQUIRE(report.min_step == 1.0);
    REQUIRE(report.max_step == 1.0);
    double temperature = start_temperature;
    for (int half = 0; half < 10; ++half) {
        const double c_over = 4.0 * capacity;
        temperature =
            (((c_over - conductance) * temperature) + (2.0 * dissipation) +
             (2.0 * conductance * sink_temperature)) /
            (c_over + conductance);
    }
    const pycanha::DenseTimeSeries& table = solver.output_model().T();
    REQUIRE(table.num_timesteps() == 2);
    REQUIRE(table.values()(1, 0) == Catch::Approx(temperature).margin(1e-9));
}

TEST_CASE("The estimate is a third of the difference from the whole step",
          "[solver][transient][adaptive]") {
    const auto error_of = [](const Settings& numerics, Change change) {
        // One step of 40 s: whole, as two of 20 s, and adaptive.
        const auto run = [&](double time_step, TimeStepMode mode) {
            auto model = make_stiff_model();
            add_change(*model, change);
            CrankNicolson solver(model);
            Settings settings = numerics;
            settings.tolerance = 1.0e-9;
            settings.max_iterations = 100;
            settings.threads = 1;
            settings.start_time = 0.0;
            settings.end_time = 40.0;
            settings.time_step = time_step;
            settings.output_interval = 0.0;
            settings.time_step_mode = mode;
            if (mode == TimeStepMode::ADAPTIVE) {
                settings.step_tolerance = 1.0e3;
            }
            solver.set_settings(settings);
            solver.initialize();
            solver.solve();
            const Eigen::VectorXd end =
                solver.output_model().T().values().row(1).transpose();
            return std::pair{end, solver.report()};
        };
        const auto [whole, one] = run(40.0, TimeStepMode::FIXED);
        const auto [halves, two] = run(20.0, TimeStepMode::FIXED);
        const auto [adaptive, report] = run(40.0, TimeStepMode::ADAPTIVE);
        REQUIRE(one.steps == 1);
        REQUIRE(two.steps == 2);
        REQUIRE(report.steps == 1);
        REQUIRE((adaptive - halves).cwiseAbs().maxCoeff() < 1.0e-7);
        // The three nodes with capacity come first.
        const double difference =
            (whole - halves).head(3).cwiseAbs().maxCoeff();
        INFO("change " << static_cast<int>(change) << ", difference "
                       << difference << ", estimate " << report.max_step_error);
        REQUIRE(difference > 0.1);
        REQUIRE(report.max_step_error > 0.97 * difference / 3.0);
        REQUIRE(report.max_step_error < 1.05 * difference / 3.0);
    };

    Settings numerics;
    const Change change =
        GENERATE(Change::NOTHING, Change::CAPACITY_WITH_TIME, Change::CAPACITY,
                 Change::LOAD, Change::HEATER, Change::CALLBACK);
    numerics.capacity_scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                        CapacityScheme::AVERAGE_CAPACITY);
    SECTION("on the default configuration") { error_of(numerics, change); }
    SECTION("on the factors of each iteration") {
        numerics.backend = Backend::EIGEN;
        error_of(numerics, change);
    }
    if constexpr (pycanha::MKL_ENABLED) {
        SECTION("on earlier factors, loosely") {
            numerics.backend = GENERATE(Backend::PARDISO, Backend::LAPACK);
            numerics.reuse_factors = true;
            error_of(numerics, change);
        }
    }
}

TEST_CASE("Adaptive steps of one length keep one factorization",
          "[solver][transient][adaptive]") {
    auto model = make_linear_model();
    CrankNicolson solver(model);
    // At rest from the start: 100 steps of 1 s, none longer.
    model->nodes().set_T(1, sink_temperature + (dissipation / conductance));
    Settings settings = adaptive_settings(100.0, 1.0, 0.0);
    settings.max_time_step = 1.0;
    settings.fixed_couplings = true;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    const SolverReport& report = solver.report();
    INFO(report.to_string());
    REQUIRE(report.steps == 100);
    REQUIRE(report.factorizations == 1);
}

TEST_CASE("Each half of a step iterates from where the temperatures go",
          "[solver][transient][adaptive]") {
    // On factors of its own an iteration is so exact that the second one nearly
    // always ends the step, wherever the first one started: only iterations on
    // earlier factors can be fewer.
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    // The halves of steps of 25 s against fixed steps as long as they are.
    const auto run = [](double length, TimeStepMode mode) {
        pycanha::ThermalModel tm("eclipse");
        build_eclipse_model(tm.tmm());
        auto& solver = tm.solvers().transient().crank_nicolson();
        Settings settings = eclipse_settings(length, orbit_end);
        settings.time_step_mode = mode;
        settings.backend = Backend::PARDISO;
        settings.reuse_factors = true;
        if (mode == TimeStepMode::ADAPTIVE) {
            settings.max_time_step = length;
            settings.step_tolerance = 1.0e3;
        }
        solver.set_settings(settings);
        solver.initialize();
        solver.solve();
        return solver.report();
    };
    const SolverReport fixed = run(12.5, TimeStepMode::FIXED);
    const SolverReport adaptive = run(25.0, TimeStepMode::ADAPTIVE);
    REQUIRE(fixed.converged());
    REQUIRE(adaptive.converged());
    const double per_fixed = static_cast<double>(fixed.iterations) /
                             static_cast<double>(fixed.steps);
    const double per_half = static_cast<double>(adaptive.iterations) /
                            static_cast<double>(2 * adaptive.steps);
    INFO("iterations: " << per_fixed << " of a fixed step, " << per_half
                        << " of a half");
    REQUIRE(per_half < 0.9 * per_fixed);
}

TEST_CASE("A half is not accepted on the formulas of its start",
          "[solver][transient][adaptive]") {
    // Half of the coupling as a load that follows the temperature, and an
    // iteration tolerance above what a half of 2 s changes in that load.
    auto model = make_linear_model();
    model->conductive_couplings().set_coupling_value(1, 2, 0.5 * conductance);
    model->formulas().add_formula("QS1", "0.5 * (200.0 - T1)");
    CrankNicolson solver(model);
    Settings settings = adaptive_settings(100.0, 4.0, 0.0);
    settings.tolerance = 0.05;
    settings.max_time_step = 4.0;
    settings.step_tolerance = 1.0e3;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    INFO(solver.report().to_string());
    REQUIRE(solver.report().steps == 25);
    REQUIRE(largest_error(solver) < 0.01);
}

TEST_CASE("A solve that threw leaves no temperatures to start from",
          "[solver][transient][adaptive]") {
    // Fixed steps of a node in balance, after adaptive ones whose callback
    // throws within a step that looks ahead.
    const auto run_fixed = [](bool after_a_throw) {
        auto model = make_linear_model();
        CrankNicolson solver(model);
        Settings settings = adaptive_settings(100.0, 10.0, 0.0);
        if (after_a_throw) {
            solver.set_settings(settings);
            solver.initialize();
            model->python_callbacks_active = true;
            model->python_extern_callback_solver_loop = [&model]() {
                if (model->time > 50.0) {
                    throw std::runtime_error("stop");
                }
            };
            REQUIRE_THROWS_AS(solver.solve(), std::runtime_error);
            model->python_callbacks_active = false;
            solver.deinitialize();
        }
        model->nodes().set_T(1, sink_temperature + (dissipation / conductance));
        settings.time_step_mode = TimeStepMode::FIXED;
        solver.set_settings(settings);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.report().steps == 10);
        return solver.report().iterations;
    };
    REQUIRE(run_fixed(false) == 10);
    REQUIRE(run_fixed(true) == 10);
}

TEST_CASE("A thermostat does not see where a half starts to iterate from",
          "[solver][transient][adaptive][heaters]") {
    // On, the heater settles the node 0.1 K below the switch-off: the line
    // through the first half goes past it, the temperature never does.
    constexpr double settled = 224.9;
    auto model = make_linear_model();
    model->nodes().set_T(1, sink_temperature);
    pycanha::ThermostatHeater heater;
    heater.nodes.sensors = {1};
    heater.nodes.loads = {1};
    heater.on_temperature = 205.0;
    heater.off_temperature = 225.0;
    // Its power takes the place of the 10 W of the node.
    heater.power = conductance * (settled - sink_temperature);
    heater.initially_on = true;
    model->heaters().define("heater", heater);

    CrankNicolson solver(model);
    Settings settings = adaptive_settings(2000.0, 200.0, 0.0);
    settings.max_time_step = 200.0;
    settings.step_tolerance = 1.0e3;
    // A relaxed iteration stops on the way to its solution.
    settings.relaxation = GENERATE(1.0, 0.5);
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    INFO(solver.report().to_string());
    REQUIRE(solver.report().steps == 10);
    REQUIRE(model->heaters().status("heater").on);
    REQUIRE(model->nodes().get_T(1) == Catch::Approx(settled).margin(1.0e-6));
}

TEST_CASE("A table keeps the loads that follow it", "[parameters][adaptive]") {
    auto model = make_linear_model();
    model->parameters().add_parameter("gain", 2.0);
    const auto add_table = [&model](const std::string& name,
                                    pycanha::InterpolationMethod method) {
        model->parameters().add_table(
            name,
            pycanha::LookupTable1D(Eigen::Vector3d(0.0, 50.0, 100.0),
                                   Eigen::Vector3d(0.0, 1.0, 0.0), method));
    };
    add_table("hill", pycanha::InterpolationMethod::Linear);
    add_table("stairs", pycanha::InterpolationMethod::Step);
    // The factors of the loads of the only table there is.
    const auto factors = [&model](const std::vector<std::string>& formulas) {
        const std::vector<std::string> targets{"QI1", "QS1", "C1"};
        for (const std::string& target : targets) {
            static_cast<void>(model->formulas().remove_formula(target));
        }
        for (std::size_t i = 0; i < formulas.size(); ++i) {
            model->formulas().add_formula(targets[i], formulas[i]);
        }
        const auto tables = model->formulas().timed_tables(0.0, 100.0);
        REQUIRE(tables.size() == 1U);
        std::vector<double> found;
        for (const auto& load : tables.front().loads()) {
            REQUIRE(load.node == 1);
            found.push_back(load.factor);
        }
        return found;
    };
    using Factors = std::vector<double>;
    REQUIRE(factors({"hill(time)"}) == Factors{1.0});
    REQUIRE(factors({"3.0 - (hill(time) - 2.0) / 4.0"}) == Factors{-0.25});
    REQUIRE(factors({"0.5 * hill(time)", "hill(time) + 0.0001 * T1"}) ==
            Factors{0.5, 1.0});
    REQUIRE(factors({"0.5 * hill(time) + 0.25 * hill(time)"}) == Factors{0.75});
    REQUIRE(factors({"hill(time)", "2.0 * QR1"}) == Factors{1.0});
    // A formula that reads the load.
    REQUIRE(factors({"hill(time)", "1000.0 * QI1"}).empty());
    REQUIRE(factors({"hill(time)", "1.0", "100.0 + QI1"}).empty());
    // Another reader; not a number of times the table; a parameter, which
    // may change; the mean of the table; and one that jumps.
    REQUIRE(factors({"hill(time)", "1.0", "100.0 + hill(time)"}).empty());
    REQUIRE(factors({"hill(time) * hill(time)"}).empty());
    REQUIRE(factors({"T1 * hill(time)"}).empty());
    REQUIRE(factors({"gain * hill(time)"}).empty());
    REQUIRE(factors({"stairs(time)"}).empty());
    // A callable formula may read any load.
    model->formulas().add_callable_formula("QR1", [] { return 0.0; });
    REQUIRE(factors({"hill(time)"}).empty());
}

TEST_CASE("The integral that a line leaves out of a table of time",
          "[thermaldata][adaptive]") {
    const auto approx = [](double value) { return Catch::Approx(value); };
    // 100 units * s about 11 s.
    const pycanha::LookupTable1D pulse(
        Eigen::Vector<double, 5>(0.0, 10.0, 11.0, 12.0, 30.0),
        Eigen::Vector<double, 5>(0.0, 0.0, 100.0, 0.0, 0.0),
        pycanha::InterpolationMethod::Linear,
        pycanha::ExtrapolationMethod::Periodic);
    const pycanha::TimedTable timed(pulse, {}, 0.0, 60.0);
    REQUIRE(timed.unseen(0.0, 10.0) == 0.0);
    REQUIRE(timed.unseen(0.0, 30.0) == approx(100.0));
    REQUIRE(timed.unseen(0.0, 60.0) == approx(200.0));
    // Simpson's rule gives 4/3 of a triangle.
    REQUIRE(timed.unseen(10.0, 12.0) == approx(-100.0 / 3.0));
    const pycanha::TimedTable twice(pulse, {.rate = 2.0}, 0.0, 30.0);
    REQUIRE(twice.unseen(0.0, 15.0) == approx(50.0));
    const pycanha::TimedTable backwards(pulse, {.rate = -1.0, .offset = 30.0},
                                        0.0, 30.0);
    REQUIRE(backwards.unseen(0.0, 30.0) == approx(100.0));
    // The line to the top of the pulse leaves out 500, that from its foot
    // nothing.
    REQUIRE(timed.straight_until(0.0, 30.0, near, 499.0) == 10.0);
    REQUIRE(timed.straight_until(0.0, 30.0, near, 501.0) == 30.0);

    // A noise of 1 unit at each second: the lines to its zeros leave out half
    // of their length.
    constexpr int points = 101;
    Eigen::VectorXd noise(points);
    for (Eigen::Index point = 0; point < points; ++point) {
        noise(point) = static_cast<double>(point % 2);
    }
    const pycanha::LookupTable1D table(
        Eigen::VectorXd::LinSpaced(points, 0.0, 100.0), noise);
    const pycanha::TimedTable noisy(table, {}, 0.0, 100.0);
    REQUIRE(noisy.straight_until(0.0, 100.0, near) == 1.0);
    REQUIRE(noisy.straight_until(0.0, 100.0, near, 10.5) == 21.0);
    REQUIRE(noisy.straight_until(0.0, 100.0, near, 51.0) == 100.0);
    const pycanha::TimedTable faster(table, {.rate = 2.0}, 0.0, 50.0);
    REQUIRE(faster.straight_until(0.0, 50.0, near, 10.5) == 21.5);
}

TEST_CASE("Adaptive steps come to an end with a NaN in a table of time",
          "[solver][transient][adaptive][nan]") {
    auto model = make_linear_model();
    model->parameters().add_table(
        "load",
        pycanha::LookupTable1D(
            Eigen::Vector<double, 5>(0.0, 5.0, 6.0, 7.0, 40.0),
            Eigen::Vector<double, 5>(
                0.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0)));
    model->formulas().add_formula("QS1", "load(time)");
    CrankNicolson solver(model);
    solver.set_settings(adaptive_settings(40.0, 40.0, 0.0));
    solver.initialize();
    solver.solve();
    INFO(solver.report().to_string());
    REQUIRE_FALSE(solver.converged());
    REQUIRE(solver.report().steps < 50);
}

TEST_CASE("A load that something else reads keeps the stops of its table",
          "[solver][transient][adaptive]") {
    // 10 J in 2 s, next to nothing for node 1, are 10 kJ for node 3, whose
    // load a formula or a callback makes of that of node 1.
    constexpr double run_end = 1000.0;
    const bool by_formula = GENERATE(true, false);
    const auto run = [&](TimeStepMode mode, double time_step) {
        auto model = make_linear_model();
        model->nodes().set_C(1, 1.0e5);
        pycanha::Node node(3);
        node.set_T(sink_temperature);
        node.set_C(100.0);
        model->add_node(node);
        model->add_conductive_coupling(3, 2, 1.0);
        model->parameters().add_table(
            "pulse",
            pycanha::LookupTable1D(
                Eigen::Vector<double, 5>(0.0, 900.0, 901.0, 902.0, run_end),
                Eigen::Vector<double, 5>(0.0, 0.0, 10.0, 0.0, 0.0)));
        model->formulas().add_formula("QS1", "pulse(time)");
        if (by_formula) {
            model->formulas().add_formula("QS3", "1000.0 * QS1");
        } else {
            model->python_callbacks_active = true;
            model->python_extern_callback_solver_loop = [&model]() {
                auto& nodes = model->nodes();
                nodes.set_qs(3, 1000.0 * nodes.get_qs(1));
            };
        }
        CrankNicolson solver(model);
        Settings settings = adaptive_settings(run_end, time_step, 0.0);
        settings.time_step_mode = mode;
        solver.set_settings(settings);
        solver.initialize();
        solver.solve();
        INFO(solver.report().to_string());
        REQUIRE(solver.converged());
        return model->nodes().get_T(3);
    };
    const double reference = run(TimeStepMode::FIXED, 1.0);
    REQUIRE(reference > sink_temperature + 30.0);
    REQUIRE(run(TimeStepMode::ADAPTIVE, 10.0) ==
            Catch::Approx(reference).epsilon(0.0).margin(0.05));
}

TEST_CASE("The estimate has the heat that a step does not see",
          "[solver][transient][adaptive]") {
    // At rest but for 100 J in 2 s of a step of 40 s: what it leaves is
    // 100 J / (C + G 20 s).
    auto model = make_linear_model();
    model->nodes().set_T(1, sink_temperature + (dissipation / conductance));
    model->parameters().add_table(
        "pulse", pycanha::LookupTable1D(
                     Eigen::Vector<double, 5>(0.0, 5.0, 6.0, 7.0, 40.0),
                     Eigen::Vector<double, 5>(0.0, 0.0, 100.0, 0.0, 0.0)));
    model->formulas().add_formula("QS1", "pulse(time)");
    CrankNicolson solver(model);
    Settings settings = adaptive_settings(40.0, 40.0, 0.0);
    settings.step_tolerance = 1.0e3;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    INFO(solver.report().to_string());
    REQUIRE(solver.report().steps == 1);
    REQUIRE(
        solver.report().max_step_error ==
        Catch::Approx(100.0 / (capacity + (20.0 * conductance))).epsilon(0.04));
}

TEST_CASE("The noise of a load does not shorten the steps",
          "[solver][transient][adaptive]") {
    // 10 W with a noise of 0.5 W at every 10 s on a node of 1e5 J/K.
    constexpr double run_end = 10000.0;
    constexpr int points = 1001;
    const auto run = [&](TimeStepMode mode) {
        auto model = make_linear_model();
        model->nodes().set_C(1, 1.0e5);
        Eigen::VectorXd load = Eigen::VectorXd::Constant(points, dissipation);
        for (Eigen::Index point = 1; point < points; point += 2) {
            load(point) += 0.5;
        }
        model->parameters().add_table(
            "load",
            pycanha::LookupTable1D(
                Eigen::VectorXd::LinSpaced(points, 0.0, run_end), load));
        model->formulas().add_formula("QI1", "load(time)");
        CrankNicolson solver(model);
        Settings settings = adaptive_settings(run_end, 10.0, run_end);
        settings.time_step_mode = mode;
        solver.set_settings(settings);
        solver.initialize();
        solver.solve();
        return std::pair{model->nodes().get_T(1), solver.report()};
    };
    const auto [reference, fixed] = run(TimeStepMode::FIXED);
    const auto [temperature, report] = run(TimeStepMode::ADAPTIVE);
    INFO(report.to_string());
    REQUIRE(fixed.steps == 1000);
    REQUIRE(report.steps < 50);
    REQUIRE(temperature == Catch::Approx(reference).epsilon(0.0).margin(0.02));
}

TEST_CASE("Adaptive steps see the pulses of nodes without capacity",
          "[solver][transient][adaptive]") {
    // 500 J on each of ten nodes that pass them on to node 1.
    constexpr double run_end = 10000.0;
    constexpr double pulse_middle = 3005.0;
    auto model = make_linear_model();
    model->nodes().set_C(1, 1000.0);
    model->nodes().set_T(1, sink_temperature);
    model->nodes().set_qi(1, 0.0);
    model->conductive_couplings().set_coupling_value(1, 2, 0.1);
    model->parameters().add_table(
        "pulse", pycanha::LookupTable1D(
                     Eigen::Vector<double, 5>(0.0, 3000.0, pulse_middle, 3010.0,
                                              run_end),
                     Eigen::Vector<double, 5>(0.0, 0.0, 100.0, 0.0, 0.0)));
    for (int number = 11; number <= 20; ++number) {
        pycanha::Node node(number);
        node.set_T(sink_temperature);
        model->add_node(node);
        model->add_conductive_coupling(1, number, 1.0);
        model->formulas().add_formula("QS" + std::to_string(number),
                                      "pulse(time)");
    }
    CrankNicolson solver(model);
    solver.set_settings(adaptive_settings(run_end, 10.0, run_end));
    solver.initialize();
    solver.solve();
    const double expected =
        sink_temperature +
        (10.0 * 500.0 / 1000.0 * std::exp(-(run_end - pulse_middle) / run_end));
    INFO(solver.report().to_string());
    REQUIRE(model->nodes().get_T(1) ==
            Catch::Approx(expected).epsilon(0.0).margin(0.05));
    REQUIRE(solver.report().max_step > 500.0);
}

TEST_CASE("The adaptive step settings resolve with their defaults",
          "[solver][transient][adaptive][settings]") {
    const ResolveContext context{.solver_type = SolverType::CRANK_NICOLSON,
                                 .has_radiation = false,
                                 .mkl_available = true,
                                 .accelerate_available = false};
    Settings settings = adaptive_settings(500.0, 10.0, 50.0);
    settings.tolerance.reset();
    const auto resolved = pycanha::solvers::resolve(settings, context);
    REQUIRE(resolved.time_step_mode == TimeStepMode::ADAPTIVE);
    REQUIRE(resolved.step_tolerance == 1.0e-2);
    REQUIRE(resolved.min_time_step == Catch::Approx(1.0e-5));
    REQUIRE(resolved.max_time_step == 500.0);
    REQUIRE(resolved.warnings.empty());

    // The steps' own bounds, and a step tolerance below ten iteration
    // tolerances.
    Settings crossed = settings;
    crossed.min_time_step = 20.0;
    crossed.max_time_step = 10.0;
    REQUIRE_THROWS_AS(pycanha::solvers::resolve(crossed, context),
                      std::invalid_argument);
    Settings blurred = settings;
    blurred.step_tolerance = 1.0e-3;
    REQUIRE_FALSE(pycanha::solvers::resolve(blurred, context).warnings.empty());

    // Fixed steps leave the step bounds unused.
    Settings fixed = settings;
    fixed.time_step_mode = TimeStepMode::FIXED;
    fixed.step_tolerance = 1.0e-3;
    REQUIRE(pycanha::solvers::resolve(fixed, context).not_applied.size() == 1);
}

TEST_CASE("Adaptive steps apply only to the direct Crank-Nicolson iteration",
          "[solver][transient][adaptive][settings]") {
    Settings settings = adaptive_settings(500.0, 10.0, 50.0);
    const auto not_applied = [&settings](SolverType type,
                                         IterationMethod method) {
        Settings with_method = settings;
        with_method.iteration_method = method;
        const ResolveContext context{.solver_type = type,
                                     .has_radiation = false,
                                     .mkl_available = true,
                                     .accelerate_available = false};
        const auto resolved = pycanha::solvers::resolve(with_method, context);
        return resolved.time_step_mode == TimeStepMode::FIXED &&
               std::ranges::any_of(resolved.not_applied, [](const auto& item) {
                   return item.name == "time_step_mode";
               });
    };
    REQUIRE_FALSE(
        not_applied(SolverType::CRANK_NICOLSON, IterationMethod::DIRECT));
    REQUIRE(not_applied(SolverType::CRANK_NICOLSON, IterationMethod::ESATAN));
    REQUIRE(
        not_applied(SolverType::JACOBIAN_PROPAGATION, IterationMethod::DIRECT));

    // The periodic state integrates whole periods in steps of time_step.
    pycanha::ThermalModel tm("periodic");
    build_eclipse_model(tm.tmm());
    auto& periodic = tm.solvers().transient().periodic_state();
    Settings orbit = eclipse_settings(100.0, 100.0);
    orbit.time_step_mode = TimeStepMode::ADAPTIVE;
    periodic.set_settings(orbit);
    REQUIRE_THROWS_AS(periodic.initialize(), std::invalid_argument);
}
// NOLINTEND(readability-function-cognitive-complexity)
