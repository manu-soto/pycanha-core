#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "pycanha-core/config.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

// How the steady state judges its convergence: from the temperature change,
// and on request from the energy balance; and where its iteration starts.

namespace {

using pycanha::Node;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::SettingValue;
using pycanha::solvers::SolveStatus;
using pycanha::solvers::steady::SteadyState;

using Model = std::shared_ptr<ThermalMathematicalModel>;

constexpr int space = 99;
constexpr double space_temperature = 3.0;
constexpr double load = 10.0;
constexpr double emission = 0.1;  // GR to space [m^2]

// Node 1 with a load, radiating to space only, from `start` [K].
Model make_radiator(double start) {
    auto model = std::make_shared<ThermalMathematicalModel>("radiator");
    Node node(1);
    node.set_T(start);
    model->add_node(node);
    Node sink(space);
    sink.set_type(pycanha::BOUNDARY_NODE);
    sink.set_T(space_temperature);
    model->add_node(sink);
    model->nodes().set_qi(1, load);
    model->add_radiative_coupling(1, space, emission);
    return model;
}

// sigma GR (T^4 - T_space^4) = Q.
double radiator_temperature(const ThermalMathematicalModel& model) {
    const double sigma = model.stefan_boltzmann();
    return std::pow(
        (load / (sigma * emission)) + std::pow(space_temperature, 4.0), 0.25);
}

// Node 1, held by a conductor and a radiative coupling of little weight to a
// wall at 200 K.
Model make_weak_node() {
    auto model = std::make_shared<ThermalMathematicalModel>("weak");
    Node node(1);
    node.set_T(300.0);
    model->add_node(node);
    Node wall(space);
    wall.set_type(pycanha::BOUNDARY_NODE);
    wall.set_T(200.0);
    model->add_node(wall);
    model->add_conductive_coupling(1, space, 1e-3);
    model->add_radiative_coupling(1, space, 1e-6);
    return model;
}

bool has_warning(const SteadyState& solver, const std::string& part) {
    return std::ranges::any_of(
        solver.report().warnings,
        [&part](const std::string& warning) { return warning.contains(part); });
}

// The temperature of a node after some iterations, from 200 K, when 1 W is
// taken from it and it only radiates to a wall at 200 K, which gives 0.9 W.
double held_temperature(int iterations, bool reuse_factors) {
    auto model = std::make_shared<ThermalMathematicalModel>("one node");
    Node node(1);
    node.set_T(200.0);
    model->add_node(node);
    Node wall(space);
    wall.set_type(pycanha::BOUNDARY_NODE);
    wall.set_T(200.0);
    model->add_node(wall);
    model->nodes().set_qi(1, -1.0);
    model->add_radiative_coupling(1, space, 0.01);
    SteadyState solver(model);
    solver.set("max_iterations", SettingValue{iterations});
    solver.set("reuse_factors", SettingValue{reuse_factors});
    solver.set("relaxation_mode", SettingValue{std::string{"FIXED"}});
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().status != SolveStatus::CONVERGED);
    REQUIRE(has_warning(solver, "takes node 1 below 0 K"));
    return model->nodes().get_T(1);
}

}  // namespace

TEST_CASE("A radiative steady state does not start from 0 K",
          "[solver][steady][balance]") {
    // At 0 K the node's radiative coupling vanishes from the linearisation
    // and its row of the matrix is empty.
    const auto model = make_radiator(0.0);
    SteadyState solver(model);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::CONVERGED);
    REQUIRE(has_warning(solver, "at or below 0 K"));
    REQUIRE(model->nodes().get_T(1) ==
            Catch::Approx(radiator_temperature(*model)).epsilon(1e-9));
}

TEST_CASE("A radiative steady state does not end below 0 K",
          "[solver][steady][balance]") {
    // Node 2 falls 200 K at the first iteration, where its T^4 taken as
    // linear is far below zero: node 1, weakly coupled, follows it there and
    // settles near -349 K, where its balance closes too.
    auto model = std::make_shared<ThermalMathematicalModel>("overshoot");
    for (const auto& [number, temperature] :
         {std::pair{1, 100.0}, std::pair{2, 400.0}}) {
        Node node(number);
        node.set_T(temperature);
        model->add_node(node);
    }
    Node wall(space);
    wall.set_type(pycanha::BOUNDARY_NODE);
    wall.set_T(200.0);
    model->add_node(wall);
    model->nodes().set_qi(1, 2.0);
    model->nodes().set_qi(2, 5.0);
    model->add_conductive_coupling(1, space, 0.01);
    model->add_radiative_coupling(1, 2, 0.01);
    model->add_conductive_coupling(2, space, 10.0);

    const bool reuse = GENERATE(false, true);
    if (reuse && !pycanha::MKL_ENABLED) {
        return;
    }
    SteadyState solver(model);
    solver.set("reuse_factors", SettingValue{reuse});
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::CONVERGED);
    const double first = model->nodes().get_T(1);
    const double second = model->nodes().get_T(2);
    REQUIRE(first > 200.0);
    const double received = 2.0 + (0.01 * (200.0 - first)) +
                            (0.01 * model->stefan_boltzmann() *
                             (std::pow(second, 4.0) - std::pow(first, 4.0)));
    REQUIRE(received == Catch::Approx(0.0).margin(1e-6));
}

TEST_CASE("A steady state is not reached through a balance below 0 K",
          "[solver][steady][balance]") {
    // Node 1 is heated beside a cold wall and node 4 hangs from the others by
    // little: from the same temperature everywhere, warm or not, its balance
    // is also closed at -64 K, and there the iteration went.
    auto model = std::make_shared<ThermalMathematicalModel>("weak chain");
    const double start = GENERATE(273.15, 293.0);
    for (const int number : {1, 2, 3, 4}) {
        Node node(number);
        node.set_T(start);
        model->add_node(node);
    }
    Node wall(space);
    wall.set_type(pycanha::BOUNDARY_NODE);
    wall.set_T(3.0);
    model->add_node(wall);
    model->nodes().set_qi(1, 100.0);
    model->add_conductive_coupling(1, 2, 0.0005);
    model->add_conductive_coupling(1, 3, 0.2);
    model->add_conductive_coupling(1, space, 10.0);
    model->add_conductive_coupling(3, 4, 0.0005);
    model->add_conductive_coupling(4, space, 0.0002);
    model->add_radiative_coupling(1, 3, 0.003);
    model->add_radiative_coupling(1, 4, 0.05);
    model->add_radiative_coupling(2, 3, 0.02);
    model->add_radiative_coupling(2, 4, 0.003);
    model->add_radiative_coupling(2, space, 0.0009);
    model->add_radiative_coupling(3, 4, 0.0005);
    model->add_radiative_coupling(3, space, 0.08);
    model->add_radiative_coupling(4, space, 0.0006);

    SteadyState solver(model);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::CONVERGED);
    REQUIRE(solver.report().max_residual < 1e-6);
    // Every node lies between the wall and the heated one.
    for (const int number : {2, 3, 4}) {
        REQUIRE(model->nodes().get_T(number) > 3.0);
        REQUIRE(model->nodes().get_T(number) < model->nodes().get_T(1));
    }
}

TEST_CASE("A load no temperature balances does not pass for converged",
          "[solver][steady][balance]") {
    // 1 W taken from a node whose wall, at 200 K, gives it 0.2 W at 0 K.
    const auto model = make_weak_node();
    model->nodes().set_qi(1, -1.0);
    SteadyState solver(model);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::NOT_CONVERGED);
    REQUIRE(has_warning(solver, "takes node 1 below 0 K"));
    REQUIRE(model->nodes().get_T(1) >= 0.0);
}

TEST_CASE("A solve that fails below 0 K names the node",
          "[solver][steady][balance]") {
    // 1 W taken from a node that only radiates: half of what it was, time
    // after time, until its row of the matrix is as good as empty.
    auto model = std::make_shared<ThermalMathematicalModel>("only radiates");
    for (const auto& [number, temperature] :
         {std::pair{1, 200.0}, std::pair{2, 300.0}}) {
        Node node(number);
        node.set_T(temperature);
        model->add_node(node);
    }
    Node wall(space);
    wall.set_type(pycanha::BOUNDARY_NODE);
    wall.set_T(200.0);
    model->add_node(wall);
    model->nodes().set_qi(1, -1.0);
    model->nodes().set_qi(2, 5.0);
    model->add_radiative_coupling(1, space, 0.01);
    model->add_conductive_coupling(2, space, 10.0);
    SteadyState solver(model);
    solver.set("max_iterations", SettingValue{100});
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().status != SolveStatus::CONVERGED);
    REQUIRE(has_warning(solver, "takes node 1 below 0 K"));
}

TEST_CASE("A node held above 0 K takes half of what it had",
          "[solver][steady][balance][held]") {
    // The change an iteration asks of the node grows with 1 / T^3. The half
    // was taken from the new temperature less its change, which loses the
    // temperature in the rounding: 0 K after some iterations, then NaN.
    const bool reuse_factors = GENERATE(false, true);
    if (reuse_factors && !pycanha::MKL_ENABLED) {
        SKIP("MKL not built: Accelerate cannot reuse factors");
    }
    // Held from the fourth iteration on.
    const double after_five = held_temperature(5, reuse_factors);
    REQUIRE(after_five > 1.0);
    REQUIRE(held_temperature(9, reuse_factors) == after_five / 16.0);
    REQUIRE(held_temperature(11, reuse_factors) == after_five / 64.0);
    // Until a factorization refuses the matrix, or to the end.
    REQUIRE(held_temperature(100, reuse_factors) > 0.0);
}

TEST_CASE("Without radiation a steady state may be below zero",
          "[solver][steady][balance]") {
    // 3 W through 0.01 W/K: temperatures of any scale, in degrees Celsius
    // for instance.
    auto model = std::make_shared<ThermalMathematicalModel>("conduction");
    Node node(1);
    node.set_T(20.0);
    model->add_node(node);
    Node wall(space);
    wall.set_type(pycanha::BOUNDARY_NODE);
    wall.set_T(200.0);
    model->add_node(wall);
    model->nodes().set_qi(1, -3.0);
    model->add_conductive_coupling(1, space, 0.01);
    // A coupling of value zero does not radiate either.
    if (GENERATE(false, true)) {
        model->add_radiative_coupling(1, space, 0.0);
    }
    SteadyState solver(model);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::CONVERGED);
    REQUIRE(model->nodes().get_T(1) == Catch::Approx(-100.0).margin(1e-6));
}

TEST_CASE("residual_tolerance keeps iterating until the balance closes",
          "[solver][steady][balance]") {
    // A tolerance no change can exceed accepts the first iteration, far from
    // the steady state; the residual criterion does not.
    constexpr double loose = 1.0e6;
    constexpr int iterations = 50;
    {
        const auto model = make_radiator(1000.0);
        SteadyState solver(model);
        solver.set("tolerance", SettingValue{loose});
        solver.set("max_iterations", SettingValue{std::int64_t{iterations}});
        solver.initialize();
        solver.solve();
        REQUIRE(solver.report().iterations == 1);
        REQUIRE(std::abs(model->nodes().get_T(1) -
                         radiator_temperature(*model)) > 10.0);
    }
    const auto model = make_radiator(1000.0);
    SteadyState solver(model);
    solver.set("tolerance", SettingValue{loose});
    solver.set("max_iterations", SettingValue{std::int64_t{iterations}});
    solver.set("residual_tolerance", SettingValue{1.0e-12});
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::CONVERGED);
    REQUIRE(solver.report().iterations > 1);
    REQUIRE(model->nodes().get_T(1) ==
            Catch::Approx(radiator_temperature(*model)).epsilon(1e-10));
}
