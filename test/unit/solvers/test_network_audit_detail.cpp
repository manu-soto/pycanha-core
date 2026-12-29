#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <string>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/network_audit.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

// The fields of Solver::audit(): counts, the lists and their limit, the
// node names.

namespace {

using pycanha::Node;
using pycanha::NodeNum;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::CouplingKind;
using pycanha::solvers::NetworkAudit;
using pycanha::solvers::steady::SteadyState;

using Model = std::shared_ptr<ThermalMathematicalModel>;

constexpr int sink = 1000;

Model make_model(int count) {
    auto model = std::make_shared<ThermalMathematicalModel>("audit");
    for (int num = 1; num <= count; ++num) {
        Node node(num);
        node.set_T(300.0);
        node.set_C(1.0);
        model->add_node(node);
    }
    Node boundary(sink);
    boundary.set_type(pycanha::BOUNDARY_NODE);
    boundary.set_T(280.0);
    model->add_node(boundary);
    return model;
}

const NetworkAudit& audit_of(SteadyState& solver) {
    solver.initialize();
    return solver.audit();
}

}  // namespace

// NOLINTBEGIN(readability-function-cognitive-complexity)

TEST_CASE("The audit counts every floating group and lists the first ones",
          "[solver][audit]") {
    constexpr int pairs = 15;
    auto model = make_model((2 * pairs) + 1);
    for (int group = 0; group < pairs; ++group) {
        model->add_conductive_coupling((2 * group) + 1, (2 * group) + 2, 1.0);
    }
    model->add_conductive_coupling((2 * pairs) + 1, sink, 1.0);
    SteadyState solver(model);
    const NetworkAudit& audit = audit_of(solver);
    REQUIRE(audit.floating_groups == pairs);
    REQUIRE(audit.floating.size() == NetworkAudit::max_listed);
    REQUIRE(audit.floating.front().size == 2);
    REQUIRE(audit.floating.front().has_capacity);
    REQUIRE(audit.floating.front().nodes.size() == 2);
    REQUIRE(audit.floating.front().nodes.front().node == 1);
    REQUIRE(audit.floating.back().nodes.front().node == 19);
    REQUIRE(audit.uncoupled_nodes == 0);
    REQUIRE(audit.steady_singular());
    REQUIRE(
        audit.describe_floating(/*without_capacity=*/false).ends_with("; ..."));
    // The transient needs nothing more: every group has a capacity.
    REQUIRE(audit.describe_floating(/*without_capacity=*/true).empty());
}

TEST_CASE("The audit names nodes of submodels", "[solver][audit]") {
    auto model = std::make_shared<ThermalMathematicalModel>("panels");
    const SubmodelId panel = model->add_submodel("panel");
    for (const NodeNum num : {NodeNum{1}, NodeNum{2}}) {
        Node node(num);
        node.set_T(300.0);
        model->add_node(node, panel);
    }
    Node boundary(sink);
    boundary.set_type(pycanha::BOUNDARY_NODE);
    boundary.set_T(280.0);
    model->add_node(boundary);
    model->add_conductive_coupling(1, 2, 1.0, panel, panel);
    SteadyState solver(model);
    const NetworkAudit& audit = audit_of(solver);
    REQUIRE(audit.floating_groups == 1);
    const auto& first = audit.floating.front().nodes.front();
    REQUIRE(first.node == 1);
    REQUIRE(first.submodel == panel);
    REQUIRE(first.label == "panel:1");
    REQUIRE_FALSE(audit.floating.front().has_capacity);
    REQUIRE(audit.floating_groups_without_capacity == 1);
}

TEST_CASE("A flow loop fed by no boundary node is floating",
          "[solver][audit]") {
    auto model = make_model(3);
    for (const int num : {1, 2, 3}) {
        model->add_one_way_coupling(num, (num % 3) + 1, 0.5);
    }
    SteadyState solver(model);
    const NetworkAudit& audit = audit_of(solver);
    REQUIRE(audit.floating_groups == 1);
    REQUIRE(audit.floating.front().size == 3);
    REQUIRE(audit.uncoupled_nodes == 0);
}

TEST_CASE("The audit lists suspect values with their kind and nodes",
          "[solver][audit]") {
    auto model = make_model(3);
    for (const int num : {1, 2, 3}) {
        model->add_conductive_coupling(num, sink, 1.0);
    }
    model->add_radiative_coupling(1, 2, 0.25);
    *model->radiative_couplings().get_coupling_value_ref(1, 2) = -0.25;
    model->add_conductive_coupling(2, 3, 0.0);
    SteadyState solver(model);
    const NetworkAudit& audit = audit_of(solver);
    REQUIRE(audit.negative_couplings == 1);
    REQUIRE(audit.negative.front().kind == CouplingKind::RADIATIVE);
    REQUIRE(audit.negative.front().first.node == 1);
    REQUIRE(audit.negative.front().second.node == 2);
    REQUIRE(audit.negative.front().value == -0.25);
    REQUIRE(audit.zero_couplings == 1);
    REQUIRE(audit.large_couplings == 0);
    REQUIRE_FALSE(audit.clean());
}

TEST_CASE("A sound network gives a clean audit", "[solver][audit]") {
    auto model = make_model(2);
    model->add_conductive_coupling(1, 2, 1.0);
    model->add_radiative_coupling(2, sink, 0.5);
    SteadyState solver(model);
    const NetworkAudit& audit = audit_of(solver);
    REQUIRE(audit.clean());
    REQUIRE(audit.couplings == 2);
    REQUIRE(audit.warnings(/*steady=*/true).empty());
    REQUIRE(audit.singular_cause(/*steady=*/true).empty());
}
// NOLINTEND(readability-function-cognitive-complexity)
