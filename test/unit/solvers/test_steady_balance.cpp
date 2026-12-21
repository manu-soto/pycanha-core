#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>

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

bool has_warning(const SteadyState& solver, const std::string& part) {
    for (const auto& warning : solver.report().warnings) {
        if (warning.find(part) != std::string::npos) {
            return true;
        }
    }
    return false;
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
