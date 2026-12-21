#include <algorithm>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "esatan_iteration_reference.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace {

using pycanha::BOUNDARY_NODE;
using pycanha::Node;
using pycanha::NodeNum;
using pycanha::ThermalMathematicalModel;
using pycanha::iteration_reference::Iterate;
using pycanha::iteration_reference::Network;
using pycanha::solvers::IterationMethod;
using pycanha::solvers::Settings;
using pycanha::solvers::SolverReport;
using pycanha::solvers::SolveStatus;
using pycanha::solvers::transient::CrankNicolson;

using Model = std::shared_ptr<ThermalMathematicalModel>;

// Rounding of the temperatures [K], which the extrapolation of the fourth
// iteration amplifies a few times.
constexpr double rounding = 1e-10;

Model make_model(const Network& network) {
    auto model = std::make_shared<ThermalMathematicalModel>("esatan");
    for (const auto& spec : network.nodes) {
        Node node(spec.number);
        node.set_T(spec.t);
        node.set_C(spec.c);
        if (spec.boundary) {
            node.set_type(BOUNDARY_NODE);
        }
        model->add_node(node);
    }
    for (const auto& spec : network.nodes) {
        if (spec.q != 0.0) {
            model->nodes().set_qi(spec.number, spec.q);
        }
    }
    for (const auto& coupling : network.couplings) {
        if (coupling.radiative) {
            model->add_radiative_coupling(coupling.node_1, coupling.node_2,
                                          coupling.value);
        } else {
            model->add_conductive_coupling(coupling.node_1, coupling.node_2,
                                           coupling.value);
        }
    }
    return model;
}

std::vector<NodeNum> diffusive_numbers(const Network& network) {
    std::vector<NodeNum> numbers;
    for (const auto& spec : network.nodes) {
        if (!spec.boundary) {
            numbers.push_back(spec.number);
        }
    }
    std::ranges::sort(numbers);
    return numbers;
}

Settings transient_settings(const Network& network, IterationMethod method) {
    Settings settings;
    settings.iteration_method = method;
    settings.tolerance = network.tolerance;
    settings.max_iterations = 1000;
    settings.start_time = 0.0;
    settings.end_time = network.end_time;
    settings.time_step = network.time_step;
    settings.output_interval = network.time_step;
    return settings;
}

// What the callbacks of a run see: the iterate before each iteration of a
// step's end (solver_loop with iteration() = k >= 1, recorded as x_k) and
// the step's end (after_timestep after n iterations, recorded as x_{n+1}),
// as Iterate rows; the ends alone; and every iteration() solver_loop saw.
struct Trace {
    std::vector<Iterate> iterates;
    std::vector<std::vector<double>> ends;
    std::vector<int> loop_iterations;
    SolverReport report;
};

Trace run(const Network& network, const Settings& settings,
          const std::function<void(ThermalMathematicalModel&)>& adjust = {}) {
    const Model model = make_model(network);
    if (adjust) {
        adjust(*model);
    }
    const std::vector<NodeNum> numbers = diffusive_numbers(network);
    CrankNicolson solver(model);
    solver.set_settings(settings);
    Trace trace;
    int step = 1;
    const auto temperatures = [&model, &numbers]() {
        std::vector<double> t;
        t.reserve(numbers.size());
        std::ranges::transform(
            numbers, std::back_inserter(t),
            [&model](NodeNum number) { return model->nodes().get_T(number); });
        return t;
    };
    model->python_extern_callback_solver_loop = [&]() {
        trace.loop_iterations.push_back(solver.iteration());
        if (solver.iteration() > 0) {
            trace.iterates.push_back(
                {.step = step, .k = solver.iteration(), .t = temperatures()});
        }
    };
    model->python_extern_callback_transient_after_timestep = [&]() {
        trace.iterates.push_back(
            {.step = step, .k = solver.iteration() + 1, .t = temperatures()});
        trace.ends.push_back(temperatures());
        ++step;
    };
    model->python_callbacks_active = true;
    solver.initialize();
    solver.solve();
    trace.report = solver.report();
    return trace;
}

// The largest difference between two lists of temperatures [K]; infinite
// when their sizes differ.
double largest_difference(const std::vector<double>& got,
                          const std::vector<double>& expected) {
    if (got.size() != expected.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double largest = 0.0;
    for (std::size_t node = 0; node < expected.size(); ++node) {
        largest = std::max(largest, std::abs(got[node] - expected[node]));
    }
    return largest;
}

// The first row of `got` that is not `expected`'s (another step, iterate or
// temperatures beyond rounding), or the shorter size when one ends first.
std::size_t first_difference(const std::vector<Iterate>& got,
                             const std::vector<Iterate>& expected) {
    const std::size_t rows = std::min(got.size(), expected.size());
    for (std::size_t row = 0; row < rows; ++row) {
        const bool same =
            got[row].step == expected[row].step &&
            got[row].k == expected[row].k &&
            largest_difference(got[row].t, expected[row].t) <= rounding;
        if (!same) {
            return row;
        }
    }
    return rows;
}

// The iteration() every solver_loop callback sees, for the steps of the
// rows of `iterates`: once 0 before the first step, then in each step 0 at
// its start and 1 .. n before its n iterations.
std::vector<int> loop_iterations_of(const std::vector<Iterate>& iterates) {
    std::vector<int> expected{0};
    int step = 0;
    for (const Iterate& row : iterates) {
        if (row.step != step) {
            step = row.step;
            expected.push_back(0);
        } else {
            expected.push_back(row.k - 1);
        }
    }
    return expected;
}

// The largest difference between two runs' ends of steps [K].
double largest_end_difference(const Trace& got, const Trace& expected) {
    if (got.ends.size() != expected.ends.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double largest = 0.0;
    for (std::size_t step = 0; step < expected.ends.size(); ++step) {
        largest = std::max(
            largest, largest_difference(got.ends[step], expected.ends[step]));
    }
    return largest;
}

Network network_named(const std::string& name) {
    if (name == "two capacitive nodes") {
        return pycanha::iteration_reference::two_capacitive_nodes();
    }
    if (name == "radiating node") {
        return pycanha::iteration_reference::radiating_node();
    }
    if (name == "node without capacity between") {
        return pycanha::iteration_reference::node_without_capacity_between();
    }
    return pycanha::iteration_reference::radiation_and_node_without_capacity();
}

// Node 1 with capacity, node 2 without, both radiating to a cold boundary
// and conducting to each other; a large first step.
constexpr double sink = 173.15;
constexpr double contact = 1.0;
constexpr double emission = 0.5e-7 / pycanha::STF_BOLTZ;

Network radiating_node_without_capacity() {
    return {.nodes = {{.number = 1, .t = 373.15, .c = 100.0},
                      {.number = 2, .t = 323.15},
                      {.number = 9, .t = sink, .boundary = true}},
            .couplings = {{.node_1 = 1, .node_2 = 2, .value = contact},
                          {.node_1 = 2,
                           .node_2 = 9,
                           .value = emission,
                           .radiative = true},
                          {.node_1 = 1,
                           .node_2 = 9,
                           .value = 0.2e-7 / pycanha::STF_BOLTZ,
                           .radiative = true}},
            .time_step = 100.0,
            .end_time = 500.0,
            .tolerance = 1e-9,
            .iterates = {}};
}

// The heat that node 2 of radiating_node_without_capacity() gains [W].
double net_heat_of_node_2(const Iterate& row) {
    const double t1 = row.t[0];
    const double t2 = row.t[1];
    return (contact * (t1 - t2)) +
           (pycanha::STF_BOLTZ * emission *
            ((sink * sink * sink * sink) - (t2 * t2 * t2 * t2)));
}

}  // namespace

TEST_CASE("ESATAN's iteration gives the regression iterates",
          "[solver][transient][esatan]") {
    const std::string name = GENERATE(
        as<std::string>{}, "two capacitive nodes", "radiating node",
        "node without capacity between", "radiation and node without capacity");
    INFO(name);
    const Network network = network_named(name);
    const Trace trace =
        run(network, transient_settings(network, IterationMethod::ESATAN));
    REQUIRE(trace.report.status == SolveStatus::CONVERGED);
    REQUIRE(trace.iterates.size() == network.iterates.size());
    // Every row is checked: a difference names its step and iterate.
    const std::size_t row = first_difference(trace.iterates, network.iterates);
    CAPTURE(row);
    REQUIRE(row == network.iterates.size());
}

TEST_CASE("A node without capacity that radiates is balanced exactly",
          "[solver][transient][esatan]") {
    // Its radiation is not linearised: in the forward step and after every
    // sweep it gains no heat, to rounding. The only exception is the fourth
    // sweep's extrapolation, node by node, which applies to rising iterates:
    // not in the first step here, where they fall, in every later one.
    // With the network's constant doubled and every GR halved, the same
    // balance and the same iterates.
    const double factor = GENERATE(1.0, 2.0);
    INFO("sigma / STF_BOLTZ = " << factor);
    Network network = radiating_node_without_capacity();
    for (auto& coupling : network.couplings) {
        if (coupling.radiative) {
            coupling.value /= factor;
        }
    }
    const Trace trace =
        run(network, transient_settings(network, IterationMethod::ESATAN),
            [factor](ThermalMathematicalModel& model) {
                model.set_stefan_boltzmann(factor * pycanha::STF_BOLTZ);
            });
    REQUIRE(trace.report.status == SolveStatus::CONVERGED);
    constexpr double rounding_heat = 1e-12;      // [W]
    constexpr double extrapolated_heat = 1e-11;  // [W]
    std::vector<std::string> wrong;
    for (const Iterate& row : trace.iterates) {
        const bool extrapolated = row.k == 5 && row.step > 1;
        const double heat = std::abs(net_heat_of_node_2(row));
        if (extrapolated ? heat <= extrapolated_heat : heat > rounding_heat) {
            wrong.push_back(std::to_string(row.step) + "/" +
                            std::to_string(row.k));
        }
    }
    CAPTURE(wrong);
    REQUIRE(wrong.empty());
}

TEST_CASE("The extrapolation applies to rising iterates only",
          "[solver][transient][esatan]") {
    // two_capacitive_nodes() and its mirror about the sink, whose iterates
    // fall by the same steps. A plain sweep shrinks the change by the ratio
    // l; the extrapolation makes the fifth change l / (1 - l) times the
    // fourth.
    const Network rising = pycanha::iteration_reference::two_capacitive_nodes();
    Network falling = rising;
    for (auto& node : falling.nodes) {
        node.t = (2.0 * 273.15) - node.t;
        node.q = -node.q;
    }
    const auto fifth_ratio = [](const Network& network) {
        const Trace trace =
            run(network, transient_settings(network, IterationMethod::ESATAN));
        // Node 1 in the first step: x3, x4, x5.
        const double x3 = trace.iterates[2].t[0];
        const double x4 = trace.iterates[3].t[0];
        const double x5 = trace.iterates[4].t[0];
        return (x5 - x4) / (x4 - x3);
    };
    const double plain = fifth_ratio(falling);
    const double extrapolated = fifth_ratio(rising);
    REQUIRE(plain < 0.5);
    REQUIRE(std::abs(extrapolated - (plain / (1.0 - plain))) < 1e-6);
}

TEST_CASE("The extrapolation of a growing rising change is capped",
          "[solver][transient][esatan]") {
    // A chain loaded at its far end: node 1 starts to move at the third
    // sweep and its fourth change is larger than the third (d1/d0 > 1).
    // Aitken's factor 1/(1 - d1/d0) would then be negative and send it back;
    // capped at 11, the fifth iterate moves forward by 11 d1 > 11 d0.
    Network chain{.nodes = {{.number = 1, .t = 273.15, .c = 100.0},
                            {.number = 2, .t = 273.15, .c = 100.0},
                            {.number = 3, .t = 273.15, .c = 100.0},
                            {.number = 4, .t = 273.15, .c = 100.0, .q = 5.0},
                            {.number = 9, .t = 273.15, .boundary = true}},
                  .couplings = {{.node_1 = 1, .node_2 = 2, .value = 3.4},
                                {.node_1 = 2, .node_2 = 3, .value = 3.4},
                                {.node_1 = 3, .node_2 = 4, .value = 3.4},
                                {.node_1 = 1, .node_2 = 9, .value = 0.1}},
                  .time_step = 100.0,
                  .end_time = 100.0,
                  .tolerance = 1e-9,
                  .iterates = {}};
    const Trace trace =
        run(chain, transient_settings(chain, IterationMethod::ESATAN));
    REQUIRE(trace.report.status == SolveStatus::CONVERGED);
    // Node 1 in the first step: x3, x4, x5.
    const double x3 = trace.iterates[2].t[0];
    const double x4 = trace.iterates[3].t[0];
    const double x5 = trace.iterates[4].t[0];
    REQUIRE(x4 > x3);
    REQUIRE((x5 - x4) / (x4 - x3) > 11.0);
}

TEST_CASE("Every fourth sweep is extrapolated", "[solver][transient][esatan]") {
    // A slowly converging network whose first two nodes keep rising: their
    // change shrinks by l ~ 0.95 a sweep, except at sweeps 4, 8, 12, ...,
    // whose extrapolation (capped at 11) makes it grow.
    Network slow{.nodes = {{.number = 1, .t = 253.15, .c = 10.0},
                           {.number = 2, .t = 273.15, .c = 50.0},
                           {.number = 3, .t = 253.15, .c = 10.0},
                           {.number = 4, .t = 273.15, .c = 10.0, .q = 5.0},
                           {.number = 9, .t = 273.15, .boundary = true}},
                 .couplings = {{.node_1 = 1, .node_2 = 2, .value = 3.4},
                               {.node_1 = 2, .node_2 = 3, .value = 20.0},
                               {.node_1 = 3, .node_2 = 4, .value = 6.8},
                               {.node_1 = 1, .node_2 = 9, .value = 0.1}},
                 .time_step = 100.0,
                 .end_time = 100.0,
                 .tolerance = 1e-9,
                 .iterates = {}};
    const Trace trace =
        run(slow, transient_settings(slow, IterationMethod::ESATAN));
    REQUIRE(trace.report.status == SolveStatus::CONVERGED);
    REQUIRE(trace.iterates.size() > 14);
    // Node 1: the change of sweep k over that of sweep k - 1.
    const auto ratio = [&trace](int k) {
        const auto x = [&trace](int j) {
            return trace.iterates[static_cast<std::size_t>(j - 1)].t[0];
        };
        return (x(k + 1) - x(k)) / (x(k) - x(k - 1));
    };
    const std::vector<double> plain{ratio(6), ratio(7), ratio(10), ratio(11)};
    CAPTURE(plain);
    REQUIRE(std::ranges::all_of(plain,
                                [](double r) { return r > 0.5 && r < 1.0; }));
    REQUIRE(ratio(8) > 5.0);
    REQUIRE(ratio(12) > 5.0);
}

TEST_CASE("The callbacks of ESATAN's iteration see the iteration count",
          "[solver][transient][esatan]") {
    const Network network =
        pycanha::iteration_reference::radiation_and_node_without_capacity();
    const Trace trace =
        run(network, transient_settings(network, IterationMethod::ESATAN));
    REQUIRE(trace.loop_iterations == loop_iterations_of(network.iterates));
    // Iterations per step: 8, 9, 9, 8, 8, 7.
    REQUIRE(trace.report.steps == 6);
    REQUIRE(trace.report.iterations == 49);
    REQUIRE(trace.report.max_step_iterations == 9);
    // Node by node, without a matrix.
    REQUIRE(trace.report.factorizations == 0);
    REQUIRE(trace.report.solves == 0);
}

TEST_CASE("ESATAN's iteration converges to the Crank-Nicolson step",
          "[solver][transient][esatan]") {
    // Without nodes of zero capacity both methods solve the same equations
    // in every step. (DIRECT integrates such a node with capacity_delta.)
    const std::string name =
        GENERATE(as<std::string>{}, "two capacitive nodes", "radiating node");
    INFO(name);
    const Network network = network_named(name);
    const Trace esatan =
        run(network, transient_settings(network, IterationMethod::ESATAN));
    Settings direct = transient_settings(network, IterationMethod::DIRECT);
    direct.tolerance = 1e-12;
    direct.capacity_delta = 0.0;
    const Trace reference = run(network, direct);
    REQUIRE(esatan.ends.size() == reference.ends.size());
    REQUIRE(largest_end_difference(esatan, reference) < 1e-9);
}

TEST_CASE(
    "ESATAN's iteration takes one-way couplings and the network's "
    "Stefan-Boltzmann constant",
    "[solver][transient][esatan][one_way]") {
    // Two capacitive nodes fed by a flow from the sink, which then runs from
    // node 1 to node 2; and a radiating node with twice the default constant
    // and a flow from its boundary node.
    const std::string name =
        GENERATE(as<std::string>{}, "two capacitive nodes", "radiating node");
    INFO(name);
    const Network network = network_named(name);
    const auto adjust = [&name](ThermalMathematicalModel& model) {
        if (name == "two capacitive nodes") {
            model.add_one_way_coupling(9, 1, 0.5);
            model.add_one_way_coupling(1, 2, 0.5);
        } else {
            model.set_stefan_boltzmann(2.0 * pycanha::STF_BOLTZ);
            model.add_one_way_coupling(2, 1, 0.05);
        }
    };
    const Trace esatan = run(
        network, transient_settings(network, IterationMethod::ESATAN), adjust);
    Settings direct = transient_settings(network, IterationMethod::DIRECT);
    direct.tolerance = 1e-12;
    direct.capacity_delta = 0.0;
    const Trace reference = run(network, direct, adjust);
    REQUIRE(esatan.report.status == SolveStatus::CONVERGED);
    REQUIRE(esatan.ends.size() == reference.ends.size());
    REQUIRE(largest_end_difference(esatan, reference) < 1e-9);
    // The check can fail: the same model without the changes ends elsewhere.
    const Trace unchanged = run(network, direct);
    REQUIRE(largest_end_difference(unchanged, reference) > 1e-3);
}

TEST_CASE("ESATAN's iteration takes the shortened steps at the end of a run",
          "[solver][transient][esatan]") {
    // 550 s in steps of 100 s: four full steps, then the last 150 s in two
    // equal steps. Each end matches the direct step of the same length.
    const Network network =
        pycanha::iteration_reference::two_capacitive_nodes();
    Settings esatan_settings =
        transient_settings(network, IterationMethod::ESATAN);
    esatan_settings.end_time = 550.0;
    const Trace esatan = run(network, esatan_settings);
    Settings direct = transient_settings(network, IterationMethod::DIRECT);
    direct.end_time = 550.0;
    direct.tolerance = 1e-12;
    direct.capacity_delta = 0.0;
    const Trace reference = run(network, direct);
    REQUIRE(esatan.report.status == SolveStatus::CONVERGED);
    REQUIRE(esatan.ends.size() == 6U);
    REQUIRE(esatan.ends.size() == reference.ends.size());
    REQUIRE(largest_end_difference(esatan, reference) < 1e-9);
}

TEST_CASE("An iteration of ESATAN's starts from what the callback leaves",
          "[solver][transient][esatan]") {
    // The first callback of a step may write the first iterate itself (a
    // forward step computed elsewhere, or anything else): the iteration
    // takes it, and the step still converges to the same end.
    const Network network =
        pycanha::iteration_reference::two_capacitive_nodes();
    const Model model = make_model(network);
    CrankNicolson solver(model);
    solver.set_settings(transient_settings(network, IterationMethod::ESATAN));
    std::vector<double> seen;
    int written = 0;
    model->python_extern_callback_solver_loop = [&]() {
        if (solver.iteration() == 1 && model->nodes().set_T(2, 300.0)) {
            ++written;
        }
        if (solver.iteration() == 2) {
            seen.push_back(model->nodes().get_T(1));
        }
    };
    model->python_callbacks_active = true;
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::CONVERGED);
    REQUIRE(written == 5);
    // The second iterate of the first step is not the reference one, which
    // started from the forward step.
    REQUIRE(seen.size() == 5);
    REQUIRE(std::abs(seen.front() - network.iterates[1].t[0]) > 1e-3);
    // The end of the run is the reference one.
    const std::vector<double> end{model->nodes().get_T(1),
                                  model->nodes().get_T(2)};
    REQUIRE(largest_difference(end, network.iterates.back().t) < 1e-9);
}

TEST_CASE("ESATAN's iteration stops at max_iterations",
          "[solver][transient][esatan]") {
    const Network network =
        pycanha::iteration_reference::two_capacitive_nodes();
    Settings settings = transient_settings(network, IterationMethod::ESATAN);
    settings.max_iterations = 3;
    const Trace trace = run(network, settings);
    REQUIRE(trace.report.status == SolveStatus::NOT_CONVERGED);
    REQUIRE(trace.report.nonconverged_steps == 5);
    REQUIRE(trace.report.iterations == 15);
    // The first step ends at the reference x_4, the iterate its third
    // iteration gives.
    const Iterate& x4 = network.iterates[3];
    REQUIRE(x4.k == 4);
    REQUIRE(largest_difference(trace.ends.front(), x4.t) <= rounding);
}

TEST_CASE("ESATAN's iteration needs no factorization",
          "[solver][transient][esatan]") {
    const Network network =
        pycanha::iteration_reference::two_capacitive_nodes();
    const Model model = make_model(network);
    CrankNicolson solver(model);
    solver.set_settings(transient_settings(network, IterationMethod::ESATAN));
    const auto memory = solver.estimate_memory();
    REQUIRE(memory.factors == 0);
    REQUIRE(memory.exact);
    REQUIRE_FALSE(solver.explain().contains("PARDISO matrix type"));
}

TEST_CASE("The default iteration is DIRECT and unchanged by the setting",
          "[solver][transient][esatan]") {
    const Network network =
        pycanha::iteration_reference::radiation_and_node_without_capacity();
    Settings unset = transient_settings(network, IterationMethod::DIRECT);
    unset.iteration_method.reset();
    const auto end_temperatures = [&network](const Settings& settings) {
        const Model model = make_model(network);
        CrankNicolson solver(model);
        solver.set_settings(settings);
        solver.initialize();
        REQUIRE(solver.resolved_settings().iteration_method ==
                IterationMethod::DIRECT);
        solver.solve();
        return std::vector<double>{model->nodes().get_T(1),
                                   model->nodes().get_T(2)};
    };
    // Bit for bit.
    REQUIRE(end_temperatures(unset) == end_temperatures(transient_settings(
                                           network, IterationMethod::DIRECT)));
}
