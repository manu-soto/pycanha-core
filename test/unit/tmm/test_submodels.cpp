#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

using pycanha::NodeKey;
using pycanha::NodeNum;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::SubmodelRegistry;
namespace node_key = pycanha::node_key;

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

pycanha::Node node(NodeNum number, double temperature, char type = 'D') {
    pycanha::Node result(number);
    result.set_T(temperature);
    result.set_type(type);
    return result;
}

}  // namespace

TEST_CASE("submodels: node keys encode and decode", "[submodels]") {
    const auto sub = static_cast<SubmodelId>(std::uint16_t{3});
    for (const NodeNum number :
         {NodeNum{0}, NodeNum{5}, NodeNum{-5}, pycanha::MAX_NODE_NUM,
          pycanha::MIN_NODE_NUM}) {
        REQUIRE(node_key::make(number, ROOT_SUBMODEL) == number);
        const NodeKey key = node_key::make(number, sub);
        REQUIRE(node_key::in_submodel(key));
        REQUIRE(node_key::submodel(key) == sub);
        REQUIRE(node_key::number(key) == number);
        REQUIRE_FALSE(node_key::in_submodel(number));
        REQUIRE(node_key::submodel(number) == ROOT_SUBMODEL);
        REQUIRE(node_key::number(number) == number);
    }
    // Order: ROOT, then each submodel by id, each by number.
    const auto one = static_cast<SubmodelId>(std::uint16_t{1});
    const auto two = static_cast<SubmodelId>(std::uint16_t{2});
    REQUIRE(pycanha::MAX_NODE_NUM < node_key::make(pycanha::MIN_NODE_NUM, one));
    REQUIRE(node_key::make(-7, one) < node_key::make(3, one));
    REQUIRE(node_key::make(pycanha::MAX_NODE_NUM, one) <
            node_key::make(pycanha::MIN_NODE_NUM, two));
    const auto last =
        static_cast<SubmodelId>(std::uint16_t{pycanha::MAX_SUBMODEL_ID});
    REQUIRE(node_key::make(pycanha::MAX_NODE_NUM, last) > 0);
}

TEST_CASE("submodels: registry names, ids, rename and removal", "[submodels]") {
    SubmodelRegistry registry;
    REQUIRE(registry.size() == 1U);
    REQUIRE(registry.find("ROOT") == ROOT_SUBMODEL);
    REQUIRE(registry.name(ROOT_SUBMODEL) == "root");

    const SubmodelId panel = registry.add("Panel_A");
    const SubmodelId radiator = registry.add("radiator");
    REQUIRE(std::to_underlying(panel) == 1U);
    REQUIRE(std::to_underlying(radiator) == 2U);
    REQUIRE(registry.name(panel) == "panel_a");
    REQUIRE(registry.find("PANEL_a") == panel);

    REQUIRE_THROWS_AS(registry.add("panel_A"), std::invalid_argument);
    REQUIRE_THROWS_AS(registry.add("root"), std::invalid_argument);
    REQUIRE_THROWS_AS(registry.add("1panel"), std::invalid_argument);
    REQUIRE_THROWS_AS(registry.add("ctr:shroud"), std::invalid_argument);
    REQUIRE_THROWS_AS(registry.add(""), std::invalid_argument);
    REQUIRE_THROWS_AS(registry.rename(ROOT_SUBMODEL, "x"),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(registry.remove(ROOT_SUBMODEL), std::invalid_argument);

    registry.rename(panel, "Wall");
    REQUIRE(registry.name(panel) == "wall");
    REQUIRE_FALSE(registry.find("panel_a").has_value());

    registry.remove(panel);
    REQUIRE_FALSE(registry.contains(panel));
    REQUIRE(registry.size() == 2U);
    // Ids are never reused.
    REQUIRE(std::to_underlying(registry.add("wall")) == 3U);
    REQUIRE(registry.ids() ==
            std::vector<SubmodelId>{ROOT_SUBMODEL, radiator,
                                    static_cast<SubmodelId>(std::uint16_t{3})});
}

TEST_CASE("submodels: every id can be used once", "[submodels]") {
    SubmodelRegistry registry;
    for (std::uint16_t i = 1; i <= pycanha::MAX_SUBMODEL_ID; ++i) {
        static_cast<void>(registry.add("s" + std::to_string(i)));
    }
    REQUIRE_THROWS_AS(registry.add("one_more"), std::length_error);
}

namespace {

SubmodelId sub_id(std::uint16_t id) { return static_cast<SubmodelId>(id); }

}  // namespace

TEST_CASE("submodels: the same number in ROOT and two submodels",
          "[submodels]") {
    pycanha::ThermalMathematicalModel tmm("model");
    auto& nodes = tmm.nodes();
    const SubmodelId panel = nodes.add_submodel("panel");
    const SubmodelId radiator = nodes.add_submodel("radiator");

    auto root_node = node(5, 100.0);
    auto panel_node = node(5, 200.0);
    auto radiator_node = node(5, 300.0);
    nodes.add_node(radiator_node, radiator);
    nodes.add_node(panel_node, panel);
    nodes.add_node(root_node);

    REQUIRE(nodes.num_nodes() == 3);
    REQUIRE(nodes.has_submodel_nodes());
    REQUIRE(nodes.get_T(5) == 100.0);
    REQUIRE(nodes.get_T(5, ROOT_SUBMODEL) == 100.0);
    REQUIRE(nodes.get_T(5, panel) == 200.0);
    REQUIRE(nodes.get_T(5, radiator) == 300.0);
    REQUIRE(std::isnan(nodes.get_T(6, panel)));
    REQUIRE(std::isnan(nodes.get_T(5, sub_id(9))));

    // Internal order: ROOT, then the submodels by id.
    REQUIRE(nodes.get_idx_from_node_num(5) == 0);
    REQUIRE(nodes.get_idx_from_node_num(5, panel) == 1);
    REQUIRE(nodes.get_idx_from_node_num(5, radiator) == 2);

    // Attached nodes know their submodel and read their own values.
    REQUIRE(panel_node.get_submodel() == panel);
    REQUIRE(panel_node.get_node_num() == 5);
    REQUIRE(panel_node.get_T() == 200.0);
    panel_node.set_C(7.0);
    REQUIRE(nodes.get_C(5, panel) == 7.0);
    REQUIRE(nodes.get_C(5) == 0.0);
    REQUIRE(root_node.get_submodel() == ROOT_SUBMODEL);

    REQUIRE(nodes.set_T(5, 310.0, radiator));
    REQUIRE(nodes.get_T(5, radiator) == 310.0);
    REQUIRE(nodes.is_node(5, panel));
    REQUIRE_FALSE(nodes.is_node(6, panel));

    // Node numbers alone cannot describe the model any more.
    REQUIRE_THROWS_AS(nodes.node_numbers(), std::logic_error);
    REQUIRE(nodes.get_node_num_from_idx(0) == 5);
    REQUIRE_THROWS_AS(nodes.get_node_num_from_idx(1), std::logic_error);
    const auto [numbers, submodels] = nodes.node_numbers_sm();
    REQUIRE(numbers == std::vector<NodeNum>{5, 5, 5});
    REQUIRE(submodels ==
            std::vector<SubmodelId>{ROOT_SUBMODEL, panel, radiator});
    REQUIRE(nodes.get_node_num_sm_from_idx(2) ==
            std::pair{NodeNum{5}, radiator});
    REQUIRE(nodes.node_label_from_idx(0) == "5");
    REQUIRE(nodes.node_label_from_idx(1) == "panel:5");

    // A number that already exists in that submodel is refused.
    auto again = node(5, 1.0);
    nodes.add_node(again, panel);
    REQUIRE(nodes.num_nodes() == 3);
    REQUIRE(nodes.get_T(5, panel) == 200.0);
}

TEST_CASE("submodels: negative numbers and ordering inside a submodel",
          "[submodels]") {
    pycanha::Nodes nodes;
    const SubmodelId panel = nodes.add_submodel("panel");
    for (const NodeNum number :
         {NodeNum{3}, NodeNum{-7}, NodeNum{0}, pycanha::MIN_NODE_NUM,
          pycanha::MAX_NODE_NUM}) {
        auto entry = node(number, static_cast<double>(number));
        nodes.add_node(entry, panel);
    }
    auto root_entry = node(-1000, 1.0);
    nodes.add_node(root_entry);

    const auto [numbers, submodels] = nodes.node_numbers_sm();
    REQUIRE(numbers == std::vector<NodeNum>{-1000, pycanha::MIN_NODE_NUM, -7, 0,
                                            3, pycanha::MAX_NODE_NUM});
    REQUIRE(submodels.front() == ROOT_SUBMODEL);
    REQUIRE(nodes.get_T(-7, panel) == -7.0);
    REQUIRE(nodes.get_T(pycanha::MAX_NODE_NUM, panel) ==
            static_cast<double>(pycanha::MAX_NODE_NUM));

    // Out-of-range numbers are refused in a submodel as in ROOT.
    auto too_big = node(pycanha::MAX_NODE_NUM + 1, 1.0);
    nodes.add_node(too_big, panel);
    REQUIRE(nodes.num_nodes() == 6);
    REQUIRE_FALSE(nodes.is_node(pycanha::MAX_NODE_NUM + 1, panel));
}

TEST_CASE("submodels: a sparse submodel uses the hashed lookup",
          "[submodels]") {
    pycanha::Nodes nodes;
    const SubmodelId panel = nodes.add_submodel("panel");
    // Few nodes over a huge span: the flat table would be mostly holes.
    for (const NodeNum number :
         {NodeNum{1}, NodeNum{1'000'000'000}, NodeNum{-5'000'000'000}}) {
        auto entry = node(number, static_cast<double>(number));
        nodes.add_node(entry, panel);
    }
    auto dense_root = node(2, 2.0);
    nodes.add_node(dense_root);
    REQUIRE(nodes.get_T(1'000'000'000, panel) == 1e9);
    REQUIRE(nodes.get_T(-5'000'000'000, panel) == -5e9);
    REQUIRE(nodes.get_T(2) == 2.0);
    REQUIRE_FALSE(nodes.is_node(2, panel));
    REQUIRE_FALSE(nodes.is_node(1));
}

TEST_CASE("submodels: bulk insertion with one submodel or one per node",
          "[submodels]") {
    pycanha::Nodes nodes;
    const SubmodelId panel = nodes.add_submodel("panel");
    const SubmodelId radiator = nodes.add_submodel("radiator");

    const std::vector<NodeNum> numbers{3, 1, 2};
    const std::vector<double> temperatures{30.0, 10.0, 20.0};
    pycanha::NodeBatch batch;
    batch.type = 'D';
    batch.numbers = numbers;
    batch.temperature = temperatures;

    auto report = nodes.add_nodes(batch, panel);
    REQUIRE(report.accepted == 3U);
    report = nodes.add_nodes(batch);
    REQUIRE(report.accepted == 3U);
    REQUIRE(nodes.get_T(3, panel) == 30.0);
    REQUIRE(nodes.get_T(1) == 10.0);

    // Again into panel: every number already exists there.
    report = nodes.add_nodes(batch, panel);
    REQUIRE(report.accepted == 0U);
    REQUIRE(report.rejected == 3U);

    // One submodel per node, with an unknown id and a repeated node.
    const std::vector<NodeNum> mixed_numbers{7, 7, 7, 8, 9};
    const std::vector<double> mixed_temperatures{1.0, 2.0, 3.0, 4.0, 5.0};
    const std::vector<SubmodelId> mixed_submodels{
        panel, radiator, ROOT_SUBMODEL, sub_id(77), radiator};
    pycanha::NodeBatch mixed;
    mixed.type = 'B';
    mixed.numbers = mixed_numbers;
    mixed.temperature = mixed_temperatures;
    report = nodes.add_nodes(mixed, mixed_submodels);
    REQUIRE(report.accepted == 4U);
    REQUIRE(report.rejected == 1U);
    REQUIRE(nodes.get_T(7, panel) == 1.0);
    REQUIRE(nodes.get_T(7, radiator) == 2.0);
    REQUIRE(nodes.get_T(7) == 3.0);
    REQUIRE(nodes.get_T(9, radiator) == 5.0);
    REQUIRE(nodes.get_type(7, radiator) == 'B');

    const std::vector<SubmodelId> twice{radiator, radiator};
    const std::vector<NodeNum> twice_numbers{11, 11};
    pycanha::NodeBatch repeated;
    repeated.type = 'D';
    repeated.numbers = twice_numbers;
    report = nodes.add_nodes(repeated, twice);
    REQUIRE(report.accepted == 0U);
    REQUIRE(report.rejected == 2U);

    // A submodel array of the wrong length rejects the whole batch.
    report =
        nodes.add_nodes(repeated, std::span<const SubmodelId>(twice).first(1));
    REQUIRE(report.accepted == 0U);
    REQUIRE(report.rejected == 2U);

    // Inserting into an unknown submodel is refused.
    report = nodes.add_nodes(batch, sub_id(42));
    REQUIRE(report.accepted == 0U);
    REQUIRE(report.rejected == 3U);
}

TEST_CASE("submodels: diffusive and boundary blocks", "[submodels]") {
    pycanha::Nodes nodes;
    const SubmodelId panel = nodes.add_submodel("panel");
    auto root_d = node(1, 1.0, 'D');
    auto root_b = node(2, 2.0, 'B');
    auto panel_d = node(1, 11.0, 'D');
    auto panel_b = node(2, 12.0, 'B');
    nodes.add_node(panel_b, panel);
    nodes.add_node(root_b);
    nodes.add_node(panel_d, panel);
    nodes.add_node(root_d);

    REQUIRE(nodes.get_num_diff_nodes() == 2);
    REQUIRE(nodes.get_idx_from_node_num(1) == 0);
    REQUIRE(nodes.get_idx_from_node_num(1, panel) == 1);
    REQUIRE(nodes.get_idx_from_node_num(2) == 2);
    REQUIRE(nodes.get_idx_from_node_num(2, panel) == 3);

    // Moving a submodel node to the other block keeps its submodel.
    REQUIRE(nodes.set_type(1, 'B', panel));
    REQUIRE(nodes.get_type(1, panel) == 'B');
    REQUIRE(nodes.get_type(1) == 'D');
    REQUIRE(nodes.get_T(1, panel) == 11.0);
    REQUIRE(nodes.get_idx_from_node_num(1, panel) == 2);
    REQUIRE(nodes.get_idx_from_node_num(2, panel) == 3);
}

TEST_CASE("submodels: removing a submodel removes its nodes and couplings",
          "[submodels]") {
    pycanha::ThermalMathematicalModel tmm("model");
    auto& nodes = tmm.nodes();
    const SubmodelId panel = nodes.add_submodel("panel");
    const SubmodelId radiator = nodes.add_submodel("radiator");
    for (const NodeNum number : {NodeNum{1}, NodeNum{2}, NodeNum{3}}) {
        auto root_node = node(number, static_cast<double>(number));
        nodes.add_node(root_node);
        auto panel_node = node(number, 10.0 + static_cast<double>(number), 'B');
        nodes.add_node(panel_node, panel);
        auto radiator_node = node(number, 20.0 + static_cast<double>(number));
        nodes.add_node(radiator_node, radiator);
    }
    auto root_b = node(4, 4.0, 'B');
    nodes.add_node(root_b);
    tmm.conductive_couplings().add_coupling(1, 2, 0.5);
    tmm.conductive_couplings().add_coupling(3, 4, 0.25);
    nodes.set_qi(2, 9.0, radiator);
    nodes.set_a(3, 2.0, radiator);

    nodes.remove_submodel(panel);
    REQUIRE(nodes.num_nodes() == 7);
    REQUIRE_FALSE(nodes.is_node(1, panel));
    REQUIRE_FALSE(nodes.submodel_id("panel").has_value());
    REQUIRE(nodes.get_T(2, radiator) == 22.0);
    REQUIRE(nodes.get_qi(2, radiator) == 9.0);
    REQUIRE(nodes.get_a(3, radiator) == 2.0);
    REQUIRE(nodes.get_T(4) == 4.0);
    REQUIRE(tmm.conductive_couplings().get_coupling_value(1, 2) == 0.5);
    REQUIRE(tmm.conductive_couplings().get_coupling_value(3, 4) == 0.25);

    nodes.remove_submodel(radiator);
    REQUIRE(nodes.num_nodes() == 4);
    REQUIRE_FALSE(nodes.has_submodel_nodes());
    REQUIRE(nodes.node_numbers() == std::vector<NodeNum>{1, 2, 3, 4});
    REQUIRE(tmm.conductive_couplings().get_coupling_value(3, 4) == 0.25);

    // Ids are never reused, and ROOT cannot be removed.
    REQUIRE(std::to_underlying(nodes.add_submodel("panel")) == 3U);
    REQUIRE_THROWS_AS(nodes.remove_submodel(ROOT_SUBMODEL),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(nodes.remove_submodel(panel), std::invalid_argument);
}

TEST_CASE("submodels: removing a submodel of both types keeps later couplings",
          "[submodels]") {
    pycanha::ThermalMathematicalModel tmm("model");
    auto& nodes = tmm.nodes();
    const SubmodelId first = nodes.add_submodel("first");
    const SubmodelId second = nodes.add_submodel("second");
    auto first_diffusive = node(1, 1.0);
    nodes.add_node(first_diffusive, first);
    auto first_boundary = node(2, 2.0, 'B');
    nodes.add_node(first_boundary, first);
    for (const NodeNum number : {NodeNum{1}, NodeNum{2}}) {
        auto boundary = node(number, 10.0, 'B');
        nodes.add_node(boundary, second);
    }
    auto root_boundary = node(9, 9.0, 'B');
    nodes.add_node(root_boundary);
    auto& couplings = tmm.conductive_couplings();
    couplings.add_coupling(1, 2, 0.5, second, second);
    couplings.add_coupling(9, 1, 0.25, ROOT_SUBMODEL, second);
    couplings.add_coupling(1, 2, 0.75, first, first);

    nodes.remove_submodel(first);
    REQUIRE(nodes.num_nodes() == 3);
    REQUIRE(couplings.get_coupling_value(1, 2, second, second) == 0.5);
    REQUIRE(couplings.get_coupling_value(9, 1, ROOT_SUBMODEL, second) == 0.25);
    REQUIRE(couplings.matrices().get_num_total_couplings() == 2);
}

TEST_CASE("submodels: removing one node of a submodel", "[submodels]") {
    pycanha::Nodes nodes;
    const SubmodelId panel = nodes.add_submodel("panel");
    for (const NodeNum number : {NodeNum{1}, NodeNum{2}, NodeNum{3}}) {
        auto root_node = node(number, static_cast<double>(number));
        nodes.add_node(root_node);
        auto panel_node = node(number, 10.0 + static_cast<double>(number));
        nodes.add_node(panel_node, panel);
    }
    nodes.set_a(3, 7.0, panel);

    nodes.remove_node(2, panel);
    REQUIRE(nodes.num_nodes() == 5);
    REQUIRE_FALSE(nodes.is_node(2, panel));
    REQUIRE(nodes.is_node(2));
    REQUIRE(nodes.get_T(3, panel) == 13.0);
    REQUIRE(nodes.get_a(3, panel) == 7.0);
    nodes.remove_node(2, panel);  // already gone: a warning, no change
    REQUIRE(nodes.num_nodes() == 5);
}

TEST_CASE("submodels: a model with submodel nodes solves", "[submodels]") {
    const auto model = std::make_shared<pycanha::ThermalMathematicalModel>("m");
    auto& nodes = model->nodes();
    for (const NodeNum number : {NodeNum{1}, NodeNum{2}}) {
        auto diffusive = node(number, 290.0);
        diffusive.set_C(1.0);
        model->add_node(diffusive);
    }
    auto sink = node(3, 300.0, 'B');
    model->add_node(sink);
    model->add_conductive_coupling(1, 2, 0.5);
    model->add_conductive_coupling(2, 3, 0.5);
    const SubmodelId spare = nodes.add_submodel("spare");
    // The same number as a plate node, uncoupled, held at 123 K.
    auto held = node(1, 123.0, 'B');
    nodes.add_node(held, spare);

    pycanha::solvers::transient::CrankNicolson solver(model);
    solver.set_simulation_time(0.0, 100.0, 10.0, 10.0);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());

    // Output columns are labelled by node number and submodel, in the
    // internal order: ROOT 1, 2 (diffusive), then ROOT 3 and spare 1.
    const auto& output = solver.output_model();
    REQUIRE(output.node_numbers() == std::vector<pycanha::Index>{1, 2, 3, 1});
    REQUIRE(output.node_submodels() ==
            std::vector<SubmodelId>{ROOT_SUBMODEL, ROOT_SUBMODEL, ROOT_SUBMODEL,
                                    spare});
    const auto& temperatures = output.T().values();
    REQUIRE(temperatures(temperatures.rows() - 1, 3) == 123.0);
}

TEST_CASE("submodels: renaming keeps the nodes", "[submodels]") {
    pycanha::Nodes nodes;
    const SubmodelId panel = nodes.add_submodel("Panel");
    auto entry = node(5, 50.0);
    nodes.add_node(entry, panel);
    nodes.rename_submodel(panel, "Wall");
    REQUIRE(nodes.submodel_id("WALL") == panel);
    REQUIRE(nodes.submodel_name(panel) == "wall");
    REQUIRE(nodes.get_T(5, panel) == 50.0);
    REQUIRE(nodes.node_label_from_idx(0) == "wall:5");
    REQUIRE(nodes.submodel_ids() ==
            std::vector<SubmodelId>{ROOT_SUBMODEL, panel});
}

TEST_CASE("submodels: copies keep the submodels", "[submodels]") {
    pycanha::Nodes nodes;
    const SubmodelId panel = nodes.add_submodel("panel");
    auto entry = node(5, 50.0);
    nodes.add_node(entry, panel);
    REQUIRE(nodes.get_T(5, panel) == 50.0);  // builds the lookup tables

    const pycanha::Nodes duplicate(nodes);
    REQUIRE(duplicate.submodel_id("panel") == panel);
    REQUIRE(duplicate.is_node(5, panel));
    pycanha::Nodes assigned;
    assigned = nodes;
    REQUIRE(assigned.is_node(5, panel));
    const pycanha::Nodes moved(std::move(assigned));
    REQUIRE(moved.is_node(5, panel));
    REQUIRE(moved.submodel_name(panel) == "panel");
}

// NOLINTEND(readability-function-cognitive-complexity)
