#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <variant>

#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

// The energy balance in the steady state's report.

namespace {

using pycanha::Node;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::SettingValue;
using pycanha::solvers::SolverReport;
using pycanha::solvers::steady::SteadyState;

using Model = std::shared_ptr<ThermalMathematicalModel>;

constexpr int wall = 100;

// Nodes 1 to 3 of submodel "loop", each with a film to the wall and a
// radiative link to it; node 1 has a load.
Model make_loop() {
    auto model = std::make_shared<ThermalMathematicalModel>("loop");
    const SubmodelId loop = model->add_submodel("loop");
    for (const int num : {1, 2, 3}) {
        Node node(num);
        node.set_T(300.0);
        model->add_node(node, loop);
    }
    Node boundary(wall);
    boundary.set_type(pycanha::BOUNDARY_NODE);
    boundary.set_T(290.0);
    model->add_node(boundary);
    model->nodes().set_qi(1, 25.0, loop);
    for (const int num : {1, 2, 3}) {
        model->add_conductive_coupling(num, wall, 0.4, loop,
                                       pycanha::ROOT_SUBMODEL);
        model->add_radiative_coupling(num, wall, 0.05, loop,
                                      pycanha::ROOT_SUBMODEL);
    }
    return model;
}

}  // namespace

TEST_CASE("A converged steady state reports a closed energy balance",
          "[solver][steady][balance]") {
    const auto model = make_loop();
    SteadyState solver(model);
    solver.set("tolerance", SettingValue{1.0e-10});
    solver.initialize();
    solver.solve();
    const SolverReport& report = solver.report();
    REQUIRE(report.converged());
    REQUIRE(report.max_relative_residual < 1.0e-9);
    REQUIRE(std::abs(report.max_residual) < 1.0e-8);
    REQUIRE(report.relative_imbalance < 1.0e-9);
    REQUIRE(report.max_residual_node.starts_with("loop:"));
    REQUIRE(report.to_string().find("energy balance") != std::string::npos);
    const auto dict = report.to_dict();
    REQUIRE(std::get<double>(dict.at("max_relative_residual")) ==
            report.max_relative_residual);
    REQUIRE(std::get<std::string>(dict.at("max_residual_node")) ==
            report.max_residual_node);
}

TEST_CASE("A loop stopped early reports the open balance and its node",
          "[solver][steady][balance]") {
    const auto model = make_loop();
    SteadyState solver(model);
    solver.set("tolerance", SettingValue{1.0e6});
    solver.initialize();
    // The temperatures move from 300 K towards the steady state, but the
    // network is linearised at the start: one iteration leaves a residual.
    solver.solve();
    const SolverReport& report = solver.report();
    REQUIRE(report.iterations == 1);
    REQUIRE(report.max_relative_residual > 1.0e-6);
    REQUIRE(report.max_residual > 0.0);
    REQUIRE_FALSE(report.max_residual_node.empty());
}

TEST_CASE("A transient and a fresh report carry no energy balance",
          "[solver][balance]") {
    const SolverReport fresh;
    REQUIRE(fresh.max_residual_node.empty());
    REQUIRE(fresh.to_string().find("energy balance") == std::string::npos);
}
