// NOLINTBEGIN(readability-function-cognitive-complexity)
#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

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
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

// time_step_mode = ADAPTIVE: Crank-Nicolson steps whose length follows an
// estimate of their local error.

namespace {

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
    // the whole trapezoidal step.
    Settings settings = adaptive_settings(5.0, 8.0, 0.0);
    settings.max_iterations = 1;
    settings.min_time_step = 1.0;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();

    const SolverReport& report = solver.report();
    INFO(report.to_string());
    // 5 s (to the end), 2.5 s and 1.25 s rejected, then 1 s steps.
    REQUIRE(report.rejected_steps == 3);
    REQUIRE(report.steps == 5);
    REQUIRE(report.nonconverged_steps == 5);
    REQUIRE(report.min_step == 1.0);
    REQUIRE(report.max_step == 1.0);
    double temperature = start_temperature;
    for (int step = 0; step < 5; ++step) {
        const double c_over = 2.0 * capacity;
        temperature =
            (((c_over - conductance) * temperature) + (2.0 * dissipation) +
             (2.0 * conductance * sink_temperature)) /
            (c_over + conductance);
    }
    const pycanha::DenseTimeSeries& table = solver.output_model().T();
    REQUIRE(table.num_timesteps() == 2);
    REQUIRE(table.values()(1, 0) == Catch::Approx(temperature).margin(1e-9));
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
