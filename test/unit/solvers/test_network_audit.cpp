#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

// The checks of the network every solver makes at initialize(), seen
// through the report's warnings and the solve's outcome.

namespace {

using pycanha::Node;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::SolveStatus;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;

using Model = std::shared_ptr<ThermalMathematicalModel>;

constexpr int sink = 9;

// The warning that contains every one of `parts`, or an empty string.
std::string warning_with(const std::vector<std::string>& warnings,
                         const std::vector<std::string_view>& parts) {
    for (const auto& warning : warnings) {
        bool all = true;
        for (const auto part : parts) {
            all = all && warning.contains(part);
        }
        if (all) {
            return warning;
        }
    }
    return {};
}

// Diffusive nodes 1 to `count`, at 300 K with `capacity`, and the boundary
// node 9 at 280 K.
Model make_nodes(int count, double capacity) {
    auto model = std::make_shared<ThermalMathematicalModel>("audit");
    for (int num = 1; num <= count; ++num) {
        Node node(num);
        node.set_T(300.0);
        node.set_C(capacity);
        model->add_node(node);
    }
    Node boundary(sink);
    boundary.set_type(pycanha::BOUNDARY_NODE);
    boundary.set_T(280.0);
    model->add_node(boundary);
    return model;
}

// Nodes 1 and 2 joined to each other only; 3 and 4 to the boundary node.
Model make_floating_pair(double capacity) {
    auto model = make_nodes(4, capacity);
    model->nodes().set_qi(1, 10.0);
    model->add_conductive_coupling(1, 2, 1.0);
    model->add_conductive_coupling(3, 4, 1.0);
    model->add_conductive_coupling(4, sink, 1.0);
    return model;
}

void run_transient(CrankNicolson& solver) {
    constexpr double step = 10.0;
    solver.set_simulation_time(0.0, 2.0 * step, step, step);
    solver.initialize();
}

}  // namespace

TEST_CASE("A steady state names a floating group and fails without solving",
          "[solver][steady][audit]") {
    const auto model = make_floating_pair(/*capacity=*/1.0);
    SteadyState solver(model);
    solver.initialize();
    const auto& warnings = solver.report().warnings;
    INFO("warnings: " << warnings.size());
    const std::string found = warning_with(
        warnings, {"1 group", "no coupling to a boundary node", "1, 2"});
    REQUIRE_FALSE(found.empty());
    REQUIRE(warning_with(warnings, {"3, 4"}).empty());

    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::FAILED);
    REQUIRE(solver.report().solves == 0);
    REQUIRE(model->nodes().get_T(1) == 300.0);
}

TEST_CASE("A transient warns only about floating groups without capacity",
          "[solver][transient][audit]") {
    {
        const auto model = make_floating_pair(/*capacity=*/1.0);
        CrankNicolson solver(model);
        run_transient(solver);
        REQUIRE(warning_with(solver.report().warnings,
                             {"no coupling to a boundary node"})
                    .empty());
    }
    const auto model = make_floating_pair(/*capacity=*/0.0);
    // Nodes 3 and 4 reach the boundary node: a capacity is needed only for
    // 1 and 2.
    model->nodes().set_C(3, 1.0);
    model->nodes().set_C(4, 1.0);
    CrankNicolson solver(model);
    run_transient(solver);
    REQUIRE_FALSE(warning_with(solver.report().warnings,
                               {"without capacity", "capacity_delta", "1, 2"})
                      .empty());
}

TEST_CASE("The audit names uncoupled nodes", "[solver][audit]") {
    auto model = make_nodes(3, /*capacity=*/1.0);
    model->add_conductive_coupling(1, sink, 1.0);
    model->add_radiative_coupling(2, sink, 0.1);
    SteadyState steady(model);
    steady.initialize();
    REQUIRE_FALSE(warning_with(steady.report().warnings,
                               {"1 diffusive node has no coupling into it",
                                "no unique solution", ": 3"})
                      .empty());

    CrankNicolson transient(model);
    run_transient(transient);
    REQUIRE_FALSE(warning_with(transient.report().warnings,
                               {"no coupling into it", "own loads", ": 3"})
                      .empty());
}

TEST_CASE("A node whose only coupling leaves it by a flow is uncoupled",
          "[solver][audit]") {
    // 2 -> 1 carries heat into 1 only: the balance of node 2 is empty.
    auto model = make_nodes(2, /*capacity=*/1.0);
    model->add_conductive_coupling(1, sink, 1.0);
    model->add_one_way_coupling(2, 1, 0.5);
    SteadyState solver(model);
    solver.initialize();
    REQUIRE_FALSE(
        warning_with(solver.report().warnings, {"no coupling into it", ": 2"})
            .empty());
    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::FAILED);
}

TEST_CASE("The audit names negative, non-finite and large couplings",
          "[solver][audit]") {
    auto model = make_nodes(5, /*capacity=*/1.0);
    for (int num = 1; num <= 5; ++num) {
        model->add_conductive_coupling(num, sink, 1.0);
    }
    // add_conductive_coupling() refuses such values; a formula, which writes
    // the stored value, does not.
    model->add_conductive_coupling(1, 2, 1.0);
    *model->conductive_couplings().get_coupling_value_ref(1, 2) = -0.5;
    model->add_conductive_coupling(2, 3, 1.0e15);
    model->add_radiative_coupling(4, 5, 0.1);
    *model->radiative_couplings().get_coupling_value_ref(4, 5) =
        std::numeric_limits<double>::quiet_NaN();
    model->add_radiative_coupling(4, sink, 0.1);
    model->add_radiative_coupling(5, sink, 0.1);
    CrankNicolson solver(model);
    run_transient(solver);
    const auto& warnings = solver.report().warnings;
    REQUIRE_FALSE(
        warning_with(warnings, {"1 negative coupling", "GL 1-2 = -0.5"})
            .empty());
    REQUIRE_FALSE(
        warning_with(warnings, {"1 coupling is not finite", "GR 4-5"}).empty());
    REQUIRE_FALSE(
        warning_with(warnings, {"1 coupling is more than", "GL 2-3 = 1e+15"})
            .empty());
}

TEST_CASE("The audit flags radiative couplings beyond both faces' emission",
          "[solver][audit]") {
    auto model = make_nodes(2, /*capacity=*/1.0);
    for (int num = 1; num <= 2; ++num) {
        model->nodes().set_a(num, 1.0);
        model->nodes().set_eps(num, 0.5);
        model->add_conductive_coupling(num, sink, 1.0);
    }
    // Node 1: 0.9 m^2, both faces of 0.5 m^2 each may emit it. Node 2:
    // 1.5 m^2, more than both faces can.
    model->add_radiative_coupling(1, sink, 0.9);
    model->add_radiative_coupling(2, sink, 1.5);
    SteadyState solver(model);
    solver.initialize();
    const auto& warnings = solver.report().warnings;
    const std::string found =
        warning_with(warnings, {"1 node has radiative couplings", "2 ("});
    REQUIRE_FALSE(found.empty());
    REQUIRE(found.find("1 (") == std::string::npos);
    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::CONVERGED);
}

TEST_CASE("A failed transient factorization names the floating group",
          "[solver][transient][audit]") {
    // The link of node 2 to the boundary is stored with a zero value: the
    // pattern reaches the boundary, the values do not, and nodes 1 and 2
    // have no capacity, so the factorization fails.
    auto model = make_nodes(2, /*capacity=*/0.0);
    model->add_conductive_coupling(1, 2, 1.0);
    model->add_conductive_coupling(2, sink, 0.0);
    CrankNicolson solver(model);
    pycanha::solvers::Settings settings;
    settings.storage = pycanha::solvers::Storage::SPARSE;
    settings.backend = pycanha::solvers::Backend::EIGEN;
    // The default gives every node 1e-7 J/K, which hides the empty balance.
    settings.capacity_delta = 0.0;
    solver.set_settings(settings);
    run_transient(solver);
    std::string message;
    try {
        solver.solve();
    } catch (const std::runtime_error& error) {
        message = error.what();
    }
    INFO(message);
    REQUIRE(message.find("no coupling to a boundary node") !=
            std::string::npos);
    REQUIRE(message.find("1, 2") != std::string::npos);
}

TEST_CASE("A steady state fails when zero couplings cut a group off",
          "[solver][steady][audit]") {
    // Chains of several lengths, whose last pivot is zero or a rounding
    // error of either sign, hang from node 1 by a coupling stored as zero.
    const int count = GENERATE(3, 5, 8, 12, 20);
    CAPTURE(count);
    auto model = std::make_shared<ThermalMathematicalModel>("cut");
    for (int num = 1; num <= count; ++num) {
        Node node(100 + num);
        node.set_T(300.0);
        model->add_node(node);
    }
    Node boundary(sink);
    boundary.set_type(pycanha::BOUNDARY_NODE);
    boundary.set_T(280.0);
    model->add_node(boundary);
    model->add_conductive_coupling(101, sink, 1.0);
    model->add_conductive_coupling(101, 102, 0.0);
    for (int num = 2; num < count; ++num) {
        model->add_conductive_coupling(100 + num, 101 + num, 0.1 * num);
    }
    SteadyState solver(model);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::FAILED);
    REQUIRE_FALSE(solver.converged());

    // Joined again, the same network solves.
    *model->conductive_couplings().get_coupling_value_ref(101, 102) = 0.5;
    solver.solve();
    REQUIRE(solver.converged());
}

TEST_CASE("A sound network gives no audit warning", "[solver][audit]") {
    auto model = make_nodes(3, /*capacity=*/1.0);
    model->nodes().set_qi(2, 5.0);
    model->add_conductive_coupling(1, 2, 1.0);
    model->add_conductive_coupling(2, 3, 1.0);
    model->add_radiative_coupling(3, sink, 0.2);
    model->add_one_way_coupling(sink, 1, 0.3);
    SteadyState solver(model);
    solver.initialize();
    REQUIRE(solver.report().warnings.empty());
    solver.solve();
    REQUIRE(solver.report().status == SolveStatus::CONVERGED);
}
