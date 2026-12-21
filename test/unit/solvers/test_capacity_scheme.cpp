#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "solver_test_models.hpp"

namespace {

using pycanha::NodeNum;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::CapacityScheme;
using pycanha::solvers::IterationMethod;
using pycanha::solvers::Settings;
using pycanha::solvers::transient::CrankNicolson;

// C(T) = a + b T [J/K], the capacity of every node of these tests.
constexpr double cap_a = 27.5;
constexpr double cap_b = 0.075;
constexpr double conductance = 0.5;

double capacity(double t) { return cap_a + (cap_b * t); }

// The integral of C dT from 0 [J].
double enthalpy(double t) { return (cap_a * t) + (0.5 * cap_b * t * t); }

Settings converged_settings(CapacityScheme scheme) {
    Settings settings;
    settings.capacity_scheme = scheme;
    settings.tolerance = 1e-12;
    settings.max_iterations = 100;
    return settings;
}

// One diffusive node at t0 coupled to a boundary at tb, its capacity a
// formula of its temperature.
std::shared_ptr<ThermalMathematicalModel> make_cooling_node(double t0,
                                                            double tb) {
    auto model = std::make_shared<ThermalMathematicalModel>("cooling");
    const std::vector<NodeNum> diffusive{1};
    const std::vector<double> t_diffusive{t0};
    const std::vector<double> c_diffusive{capacity(t0)};
    model->nodes().add_nodes({.type = 'D',
                              .numbers = diffusive,
                              .temperature = t_diffusive,
                              .capacity = c_diffusive});
    const std::vector<NodeNum> boundary{2};
    const std::vector<double> t_boundary{tb};
    model->nodes().add_nodes(
        {.type = 'B', .numbers = boundary, .temperature = t_boundary});
    model->add_conductive_coupling(1, 2, conductance);
    model->formulas().add_formula("C1", "27.5 + 0.075 * T1");
    return model;
}

// The exact temperature of make_cooling_node() at `time`: C(T) dT/dt =
// G (tb - T) integrates to G t = -(a + b tb) ln((tb - T)/(tb - t0)) -
// b (T - t0), solved for T by bisection.
double exact_cooling(double t0, double tb, double time) {
    const auto elapsed = [&](double t) {
        return ((-(cap_a + (cap_b * tb)) * std::log((tb - t) / (tb - t0))) -
                (cap_b * (t - t0))) /
               conductance;
    };
    double near = t0;
    double far = tb;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (near + far);
        (elapsed(mid) < time ? near : far) = mid;
    }
    return 0.5 * (near + far);
}

double cooling_error(CapacityScheme scheme, double dt) {
    constexpr double t0 = 300.0;
    constexpr double tb = 200.0;
    constexpr double end = 100.0;
    const auto model = make_cooling_node(t0, tb);
    CrankNicolson solver(model);
    solver.set_settings(converged_settings(scheme));
    solver.set_simulation_time(0.0, end, dt, end);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    return model->nodes().get_T(1) - exact_cooling(t0, tb, end);
}

// How many times the formulas had run when the callback before each
// iteration saw them, step by step.
using Applications = std::vector<std::vector<int>>;

// make_cooling_node() with C1 = 27.5 + 0.075 T1 (+ a drift) as a callable
// formula that counts its calls; 3 steps of at most 5 iterations.
Applications applications_seen(pycanha::solvers::IterationMethod method,
                               int formula_iterations) {
    const auto model = make_cooling_node(300.0, 200.0);
    if (!model->formulas().remove_formula(model->entity("C1"))) {
        return {};
    }
    int calls = 0;
    ThermalMathematicalModel* const tmm = model.get();
    // It drifts with every call, so an iteration whose formulas ran never
    // repeats the one before: only frozen formulas let a step converge.
    model->formulas().add_callable_formula("C1", [tmm, &calls]() {
        ++calls;
        return capacity(tmm->nodes().get_T(1)) +
               (1e-3 * static_cast<double>(calls));
    });
    CrankNicolson solver(model);
    Settings settings;
    settings.iteration_method = method;
    settings.formula_iterations = formula_iterations;
    // Met only by an iteration that repeats the one before.
    settings.tolerance = 1e-15;
    settings.max_iterations = 5;
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, 30.0, 10.0, 10.0);
    Applications applications;
    model->python_extern_callback_solver_loop = [&]() {
        if (solver.iteration() == 1) {
            applications.emplace_back();
        }
        if (solver.iteration() > 0) {
            applications.back().push_back(calls);
        }
    };
    model->python_callbacks_active = true;
    solver.initialize();
    solver.solve();
    // The switch of the formulas is back.
    if (!model->formulas().active) {
        applications.clear();
    }
    return applications;
}

// Runs make_cooling_node() for three steps with `formula_iterations` and
// returns the largest gap between the capacity in the outputs and the
// formula at (first) the temperature seen before iteration
// max(formula_iterations, 1) of each step and (second) the step's end
// temperature.
std::pair<double, double> output_capacity_gaps(IterationMethod method,
                                               int formula_iterations) {
    const auto model = make_cooling_node(300.0, 200.0);
    CrankNicolson solver(model);
    Settings settings = converged_settings(CapacityScheme::AVERAGE_RATE);
    settings.iteration_method = method;
    settings.formula_iterations = formula_iterations;
    settings.output_attributes = {pycanha::DataModelAttribute::T,
                                  pycanha::DataModelAttribute::C};
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, 30.0, 10.0, 10.0);
    // The temperature before iteration formula_iterations, step by step.
    std::vector<double> seen;
    model->python_extern_callback_solver_loop = [&]() {
        if (solver.iteration() == std::max(formula_iterations, 1)) {
            seen.push_back(model->nodes().get_T(1));
        }
    };
    model->python_callbacks_active = true;
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    const auto& output = solver.output_model();
    const Eigen::MatrixXd temperatures = output.T().values();
    const Eigen::MatrixXd capacities = output.C().values();
    REQUIRE(seen.size() == 3);
    REQUIRE(temperatures.rows() == 4);
    double from_seen = 0.0;
    double from_end = 0.0;
    for (Eigen::Index step = 1; step < temperatures.rows(); ++step) {
        const double c = capacities(step, 0);
        const double before = seen[static_cast<std::size_t>(step - 1)];
        from_seen = std::max(from_seen, std::abs(c - capacity(before)));
        from_end =
            std::max(from_end, std::abs(c - capacity(temperatures(step, 0))));
    }
    return {from_seen, from_end};
}

}  // namespace

TEST_CASE("A temperature-dependent capacity is integrated to second order",
          "[solver][transient][capacity]") {
    const auto scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                 CapacityScheme::AVERAGE_CAPACITY);
    INFO(pycanha::solvers::to_string(scheme));
    const double coarse = cooling_error(scheme, 2.0);
    const double fine = cooling_error(scheme, 1.0);
    // Integrating d(C T)/dt instead of C dT/dt leaves 13 K here.
    REQUIRE(std::abs(fine) < 1e-3);
    REQUIRE(std::abs(coarse / fine) > 3.5);
    REQUIRE(std::abs(coarse / fine) < 4.5);
}

TEST_CASE("AVERAGE_CAPACITY conserves the energy of a capacity linear in T",
          "[solver][transient][capacity]") {
    // Two nodes that only see each other: the enthalpy sum is constant.
    const auto run = [](CapacityScheme scheme) {
        auto model = std::make_shared<ThermalMathematicalModel>("closed");
        const std::vector<NodeNum> diffusive{1, 2};
        const std::vector<double> t0{350.0, 150.0};
        const std::vector<double> c0{capacity(t0[0]), capacity(t0[1])};
        model->nodes().add_nodes({.type = 'D',
                                  .numbers = diffusive,
                                  .temperature = t0,
                                  .capacity = c0});
        const std::vector<NodeNum> boundary{3};
        const std::vector<double> t_boundary{300.0};
        model->nodes().add_nodes(
            {.type = 'B', .numbers = boundary, .temperature = t_boundary});
        model->add_conductive_coupling(1, 2, conductance);
        model->formulas().add_formula("C1", "27.5 + 0.075 * T1");
        model->formulas().add_formula("C2", "27.5 + 0.075 * T2");
        CrankNicolson solver(model);
        solver.set_settings(converged_settings(scheme));
        solver.set_simulation_time(0.0, 1000.0, 50.0, 1000.0);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        const double before = enthalpy(t0[0]) + enthalpy(t0[1]);
        const double after = enthalpy(model->nodes().get_T(1)) +
                             enthalpy(model->nodes().get_T(2));
        return std::abs(after - before) / before;
    };
    REQUIRE(run(CapacityScheme::AVERAGE_CAPACITY) < 1e-10);
    // AVERAGE_RATE is second order but not conservative.
    REQUIRE(run(CapacityScheme::AVERAGE_RATE) > 1e-6);
}

TEST_CASE("Both capacity schemes give the same steps for constant capacities",
          "[solver][transient][capacity]") {
    const auto run = [](CapacityScheme scheme) {
        const auto model =
            pycanha::test_models::make_plate(4, /*radiation=*/true);
        CrankNicolson solver(model);
        Settings settings;
        settings.capacity_scheme = scheme;
        // Direct solves: on reused factors each run is within the tolerance
        // by a path that MKL's iteration on old factors decides (one CI
        // runner ended the two runs 1.4e-5 K apart), so only direct solves
        // agree this closely.
        settings.reuse_factors = false;
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 100.0, 10.0, 10.0);
        solver.initialize();
        solver.solve();
        return Eigen::MatrixXd(solver.output_model().T().values());
    };
    const Eigen::MatrixXd rate = run(CapacityScheme::AVERAGE_RATE);
    const Eigen::MatrixXd mean = run(CapacityScheme::AVERAGE_CAPACITY);
    REQUIRE((rate - mean).cwiseAbs().maxCoeff() < 1e-9);
}

TEST_CASE("AVERAGE_RATE is the default capacity scheme",
          "[solver][transient][capacity]") {
    const auto model = make_cooling_node(300.0, 200.0);
    CrankNicolson solver(model);
    solver.set_simulation_time(0.0, 10.0, 1.0, 10.0);
    REQUIRE(solver.resolved_settings().capacity_scheme ==
            CapacityScheme::AVERAGE_RATE);
}

TEST_CASE("AVERAGE_RATE warns about capacities of the temperatures",
          "[solver][transient][capacity]") {
    const auto warned = [](CapacityScheme scheme) {
        const auto model = make_cooling_node(300.0, 200.0);
        CrankNicolson solver(model);
        solver.set_settings(converged_settings(scheme));
        solver.set_simulation_time(0.0, 10.0, 1.0, 10.0);
        solver.initialize();
        const auto& warnings = solver.report().warnings;
        return std::ranges::any_of(warnings, [](const std::string& warning) {
            return warning.contains("AVERAGE_RATE") && warning.contains("C1");
        });
    };
    REQUIRE(warned(CapacityScheme::AVERAGE_RATE));
    REQUIRE_FALSE(warned(CapacityScheme::AVERAGE_CAPACITY));
}

TEST_CASE("formula_iterations freezes the formulas after the first iterations",
          "[solver][transient][capacity]") {
    // A callable capacity formula counts the applications of the formulas.
    const auto method = GENERATE(pycanha::solvers::IterationMethod::DIRECT,
                                 pycanha::solvers::IterationMethod::ESATAN);
    INFO(pycanha::solvers::to_string(method));
    const Applications frozen = applications_seen(method, 2);
    const Applications every = applications_seen(method, 0);
    REQUIRE(frozen.size() == 3);
    REQUIRE(every.size() == 3);
    // Applied before iterations 1 and 2, not after: the third iteration
    // repeats the second, and the step ends there.
    REQUIRE(std::ranges::all_of(frozen, [](const std::vector<int>& n) {
        return n.size() >= 3 && n[1] == n[0] + 1 &&
               std::ranges::all_of(n.begin() + 2, n.end(),
                                   [&n](int count) { return count == n[1]; });
    }));
    // Applied before every iteration: the drift never lets a step converge.
    REQUIRE(std::ranges::all_of(every, [](const std::vector<int>& n) {
        return n.size() == 5 && n[4] == n[0] + 4;
    }));
}

TEST_CASE(
    "formula_iterations keeps the formulas of the last iteration at the end "
    "of a step",
    "[solver][transient][capacity]") {
    // The capacity in the outputs is the formula at the temperature the
    // callback saw before the last iteration whose formulas ran; with 0 it is
    // the formula at the step's own end temperature.
    const auto method = GENERATE(pycanha::solvers::IterationMethod::DIRECT,
                                 pycanha::solvers::IterationMethod::ESATAN);
    INFO(pycanha::solvers::to_string(method));
    const auto [frozen_seen, frozen_end] = output_capacity_gaps(method, 2);
    REQUIRE(frozen_seen < 1e-12);
    REQUIRE(frozen_end > 1e-9);
    const auto [every_seen, every_end] = output_capacity_gaps(method, 0);
    REQUIRE(every_end < 1e-12);
    REQUIRE(every_seen > 1e-9);
}

TEST_CASE("ESATAN's iteration averages the rates of a changing capacity",
          "[solver][transient][capacity][esatan]") {
    // Its steps converge to (T - T^n)/dt = (f^n/C^n + f/C)/2, the equation
    // of AVERAGE_RATE, not to that of AVERAGE_CAPACITY.
    const auto run = [](const Settings& settings) {
        const auto model = make_cooling_node(300.0, 200.0);
        CrankNicolson solver(model);
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 100.0, 10.0, 10.0);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        return Eigen::MatrixXd(solver.output_model().T().values());
    };
    Settings esatan;
    esatan.iteration_method = pycanha::solvers::IterationMethod::ESATAN;
    esatan.tolerance = 1e-12;
    esatan.max_iterations = 1000;
    const auto direct = [](CapacityScheme scheme) {
        Settings settings = converged_settings(scheme);
        settings.capacity_delta = 0.0;
        return settings;
    };
    const Eigen::MatrixXd iterated = run(esatan);
    const Eigen::MatrixXd rate = run(direct(CapacityScheme::AVERAGE_RATE));
    const Eigen::MatrixXd mean = run(direct(CapacityScheme::AVERAGE_CAPACITY));
    REQUIRE((iterated - rate).cwiseAbs().maxCoeff() < 1e-9);
    REQUIRE((iterated - mean).cwiseAbs().maxCoeff() > 1e-6);
}

TEST_CASE("ESATAN's iteration does not warn about the capacity scheme",
          "[solver][transient][capacity][esatan]") {
    // The scheme does not apply there: neither its default nor a set value
    // warns about the capacities; a set value is only reported as not
    // applied.
    const auto warnings = [](const Settings& settings) {
        const auto model = make_cooling_node(300.0, 200.0);
        CrankNicolson solver(model);
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 10.0, 1.0, 10.0);
        solver.initialize();
        return solver.report().warnings;
    };
    const auto about_energy = [](const std::string& warning) {
        return warning.contains("keep their energy");
    };
    const auto not_applied = [](const std::string& warning) {
        return warning.contains("not applied") &&
               warning.contains("capacity_scheme");
    };
    Settings esatan;
    esatan.iteration_method = IterationMethod::ESATAN;
    const std::vector<std::string> by_default = warnings(esatan);
    REQUIRE(std::ranges::none_of(by_default, about_energy));
    REQUIRE(std::ranges::none_of(by_default, not_applied));

    esatan.capacity_scheme = CapacityScheme::AVERAGE_CAPACITY;
    const std::vector<std::string> with_scheme = warnings(esatan);
    REQUIRE(std::ranges::none_of(with_scheme, about_energy));
    REQUIRE(std::ranges::any_of(with_scheme, not_applied));

    // Without it the default warns (the negative control).
    esatan.iteration_method = IterationMethod::DIRECT;
    esatan.capacity_scheme.reset();
    REQUIRE(std::ranges::any_of(warnings(esatan), about_energy));
}
