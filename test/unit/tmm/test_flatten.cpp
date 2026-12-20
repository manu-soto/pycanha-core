#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

using Catch::Matchers::ContainsSubstring;
using pycanha::FlattenMapping;
using pycanha::NodeKey;
using pycanha::NodeNum;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;
namespace node_key = pycanha::node_key;

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

// ROOT nodes 1..3 and 600; submodels "panel" and "radiator" with nodes 1..3,
// node 3 of each a boundary node. Couplings 1-2 and 2-3 in each part, and
// panel:1 to radiator:1. Node n of part p (ROOT 0) is at 100 p + n K.
struct Model {
    std::shared_ptr<ThermalMathematicalModel> tmm{
        std::make_shared<ThermalMathematicalModel>("flatten")};
    SubmodelId panel{tmm->add_submodel("panel")};
    SubmodelId radiator{tmm->add_submodel("radiator")};

    Model() {
        const std::array<SubmodelId, 3> parts{ROOT_SUBMODEL, panel, radiator};
        for (std::size_t part = 0U; part < parts.size(); ++part) {
            for (const NodeNum number : {NodeNum{1}, NodeNum{2}, NodeNum{3}}) {
                pycanha::Node node(number);
                node.set_T((100.0 * static_cast<double>(part)) +
                           static_cast<double>(number));
                node.set_C(1.0);
                node.set_type(number == 3 ? 'B' : 'D');
                tmm->nodes().add_node(node, parts.at(part));
            }
            auto& couplings = tmm->conductive_couplings();
            couplings.add_coupling(1, 2, 1.0, parts.at(part), parts.at(part));
            couplings.add_coupling(2, 3, 2.0, parts.at(part), parts.at(part));
        }
        pycanha::Node far(600);
        far.set_T(600.0);
        far.set_C(1.0);
        tmm->nodes().add_node(far);
        tmm->conductive_couplings().add_coupling(1, 1, 5.0, panel, radiator);
        tmm->conductive_couplings().add_coupling(600, 1, 6.0, ROOT_SUBMODEL,
                                                 panel);
    }

    [[nodiscard]] double gl(NodeNum n1, NodeNum n2) const {
        return tmm->conductive_couplings().get_coupling_value(n1, n2);
    }
};

}  // namespace

TEST_CASE("flatten: default numbering", "[submodels][flatten]") {
    const Model model;
    auto& nodes = model.tmm->nodes();
    const FlattenMapping mapping = model.tmm->flatten();

    // The largest number is 600, three digits: panel is 1000 + n, radiator
    // 2000 + n, and ROOT keeps its numbers.
    REQUIRE(mapping.numbers ==
            std::vector<NodeNum>{1001, 1002, 1003, 2001, 2002, 2003});
    REQUIRE(mapping.keys.at(0) == node_key::make(1, model.panel));
    REQUIRE(mapping.keys.at(5) == node_key::make(3, model.radiator));
    REQUIRE_FALSE(nodes.has_submodel_nodes());
    REQUIRE(nodes.get_T(1) == 1.0);
    REQUIRE(nodes.get_T(600) == 600.0);
    REQUIRE(nodes.get_T(1002) == 102.0);
    REQUIRE(nodes.get_T(2003) == 203.0);
    REQUIRE(nodes.get_type(2003) == 'B');
    REQUIRE(model.gl(1001, 1002) == 1.0);
    REQUIRE(model.gl(2002, 2003) == 2.0);
    REQUIRE(model.gl(1001, 2001) == 5.0);
    REQUIRE(model.gl(600, 1001) == 6.0);
    REQUIRE(model.gl(1, 2) == 1.0);
    // The submodels stay registered, empty.
    REQUIRE(nodes.submodel_id("panel") == model.panel);

    // Nothing left to flatten.
    REQUIRE(model.tmm->flatten().numbers.empty());
}

TEST_CASE("flatten: explicit offsets", "[submodels][flatten]") {
    const Model model;
    const std::array<SubmodelId, 2> submodels{model.radiator, model.panel};
    const std::array<NodeNum, 2> offsets{500, 7000};
    const FlattenMapping mapping = model.tmm->flatten(submodels, offsets);
    REQUIRE(mapping.numbers ==
            std::vector<NodeNum>{501, 502, 503, 7001, 7002, 7003});
    REQUIRE(mapping.keys.at(0) == node_key::make(1, model.radiator));
    auto& nodes = model.tmm->nodes();
    REQUIRE(nodes.get_T(7001) == 101.0);
    REQUIRE(nodes.get_T(503) == 203.0);
    // Radiator now sorts before node 600 and panel: the nodes moved, and the
    // couplings with them.
    REQUIRE(model.gl(7001, 501) == 5.0);
    REQUIRE(model.gl(600, 7001) == 6.0);
    REQUIRE(model.gl(502, 503) == 2.0);
}

TEST_CASE("flatten: refusals change nothing", "[submodels][flatten]") {
    const Model model;
    auto& nodes = model.tmm->nodes();
    const auto keys = nodes.node_keys();

    // With offset 599, panel:1 would take 600, a ROOT node.
    const std::array<SubmodelId, 2> submodels{model.panel, model.radiator};
    REQUIRE_THROWS_WITH(
        model.tmm->flatten(submodels, std::array<NodeNum, 2>{599, 5000}),
        ContainsSubstring("600") && ContainsSubstring("panel:1"));
    // Two submodels on the same numbers.
    REQUIRE_THROWS_AS(
        model.tmm->flatten(submodels, std::array<NodeNum, 2>{5000, 5000}),
        std::invalid_argument);
    // Past the largest node number.
    REQUIRE_THROWS_WITH(
        model.tmm->flatten(submodels,
                           std::array<NodeNum, 2>{pycanha::MAX_NODE_NUM, 0}),
        ContainsSubstring("range"));
    // A submodel with nodes but no offset, ROOT, a repeated or unknown id,
    // and a length mismatch.
    REQUIRE_THROWS_AS(model.tmm->flatten(std::array<SubmodelId, 1>{model.panel},
                                         std::array<NodeNum, 1>{5000}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(model.tmm->flatten(
                          std::array<SubmodelId, 2>{ROOT_SUBMODEL, model.panel},
                          std::array<NodeNum, 2>{0, 5000}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        model.tmm->flatten(std::array<SubmodelId, 2>{model.panel, model.panel},
                           std::array<NodeNum, 2>{5000, 6000}),
        std::invalid_argument);
    REQUIRE_THROWS_AS(model.tmm->flatten(
                          std::array<SubmodelId, 3>{model.panel, model.radiator,
                                                    SubmodelId{9}},
                          std::array<NodeNum, 3>{5000, 6000, 7000}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        model.tmm->flatten(submodels, std::array<NodeNum, 1>{5000}),
        std::invalid_argument);
    REQUIRE(nodes.node_keys() == keys);
    REQUIRE(model.gl(600, 1) == 0.0);
}

TEST_CASE("flatten: default numbering past the range is refused",
          "[submodels][flatten]") {
    const Model model;
    // 14 digits: the second submodel would be 2e14 + n, past 2^47 - 1.
    pycanha::Node big(99'999'999'999'999);
    model.tmm->nodes().add_node(big);
    REQUIRE_THROWS_WITH(model.tmm->flatten(), ContainsSubstring("range"));
    REQUIRE(model.tmm->nodes().has_submodel_nodes());
}

TEST_CASE("flatten and unflatten: round trip", "[submodels][flatten]") {
    Model model;
    auto parameters = model.tmm->parameters_ptr();
    parameters->add_parameter("p", 2.0);
    auto& formulas = model.tmm->formulas();
    formulas.add_formula("QI:panel:1", "p * T:radiator:2 + T2");
    formulas.add_formula("GL(panel:1, radiator:1)", "p");
    formulas.add_formula("C600", "C:panel:1 + 1");
    formulas.apply_formulas();
    auto& nodes = model.tmm->nodes();
    const auto keys = nodes.node_keys();
    const double qi = nodes.get_qi(1, model.panel);
    REQUIRE(qi == (2.0 * 202.0) + 2.0);

    const FlattenMapping mapping = model.tmm->flatten();
    // The formulas now read and write the flat numbers.
    const auto printed = [&](const std::string& target) {
        return dynamic_cast<const pycanha::ExpressionFormula&>(
                   *formulas.find(model.tmm->entity(target)))
            .expression();
    };
    REQUIRE(printed("QI1001") == "p * T2002 + T2");
    REQUIRE(printed("C600") == "C1001 + 1");
    REQUIRE(formulas.contains(model.tmm->entity("GL(1001,2001)")));
    nodes.set_T(2002, 210.0);
    formulas.apply_formulas();
    REQUIRE(nodes.get_qi(1001) == (2.0 * 210.0) + 2.0);
    REQUIRE(model.gl(1001, 2001) == 2.0);

    // A node added after flattening stays in ROOT; a flattened node removed
    // since is skipped.
    pycanha::Node later(2004);
    model.tmm->nodes().add_node(later);
    model.tmm->nodes().remove_node(1003);
    model.tmm->unflatten(mapping);
    REQUIRE(nodes.is_node(2004));
    REQUIRE_FALSE(nodes.is_node(3, model.panel));
    REQUIRE(nodes.get_T(2, model.radiator) == 210.0);
    REQUIRE(model.gl(1, 2) == 1.0);
    REQUIRE(nodes.get_qi(1, model.panel) == (2.0 * 210.0) + 2.0);
    REQUIRE(printed("QI:panel:1") == "p * T:radiator:2 + T2");
    REQUIRE(printed("C600") == "C:panel:1 + 1");
    REQUIRE(formulas.contains(model.tmm->entity("GL(panel:1,radiator:1)")));
    model.tmm->nodes().remove_node(2004);
    std::vector<NodeKey> expected;
    std::ranges::copy_if(keys, std::back_inserter(expected),
                         [&model](NodeKey key) {
                             return key != node_key::make(3, model.panel);
                         });
    REQUIRE(nodes.node_keys() == expected);
}

TEST_CASE("unflatten: refusals change nothing", "[submodels][flatten]") {
    const Model model;
    const FlattenMapping mapping = model.tmm->flatten();
    auto& nodes = model.tmm->nodes();

    // A node added to the submodel since takes a key the mapping gives back.
    pycanha::Node node(2);
    model.tmm->nodes().add_node(node, model.panel);
    const auto keys = nodes.node_keys();
    REQUIRE_THROWS_WITH(model.tmm->unflatten(mapping),
                        ContainsSubstring("panel:2"));
    REQUIRE(nodes.node_keys() == keys);

    // Unsorted, mismatched or ROOT entries.
    FlattenMapping unsorted = mapping;
    std::swap(unsorted.numbers.at(0), unsorted.numbers.at(1));
    REQUIRE_THROWS_AS(model.tmm->unflatten(unsorted), std::invalid_argument);
    FlattenMapping short_keys = mapping;
    short_keys.keys.pop_back();
    REQUIRE_THROWS_AS(model.tmm->unflatten(short_keys), std::invalid_argument);
    FlattenMapping to_root = mapping;
    to_root.keys.at(0) = 7;
    REQUIRE_THROWS_AS(model.tmm->unflatten(to_root), std::invalid_argument);
    REQUIRE(nodes.node_keys() == keys);
}

TEST_CASE("unflatten: a removed submodel leaves its nodes in ROOT",
          "[submodels][flatten]") {
    const Model model;
    const FlattenMapping mapping = model.tmm->flatten();
    model.tmm->remove_submodel(model.radiator);
    model.tmm->unflatten(mapping);
    auto& nodes = model.tmm->nodes();
    REQUIRE(nodes.get_T(2, model.panel) == 102.0);
    REQUIRE(nodes.get_T(2002) == 202.0);
    REQUIRE(model.tmm->conductive_couplings().get_coupling_value(
                1, 2001, model.panel, ROOT_SUBMODEL) == 5.0);
}

TEST_CASE("flatten: a formula reading a removed node is refused",
          "[submodels][flatten]") {
    const Model model;
    auto& formulas = model.tmm->formulas();
    // Node 1001 is removed after the formula reads it; panel:1 would take
    // its number.
    pycanha::Node stale(1001);
    model.tmm->nodes().add_node(stale);
    formulas.add_formula("QI1", "T1001");
    model.tmm->nodes().remove_node(1001);
    REQUIRE_THROWS_WITH(model.tmm->flatten(), ContainsSubstring("1001"));
    REQUIRE(model.tmm->nodes().has_submodel_nodes());
}

TEST_CASE("flatten: a solved model gives the same temperatures",
          "[submodels][flatten][solver]") {
    const auto solve =
        [](const std::shared_ptr<ThermalMathematicalModel>& tmm) {
            pycanha::solvers::steady::SteadyState solver(tmm);
            pycanha::solvers::Settings settings;
            settings.max_iterations = 10;
            solver.set_settings(settings);
            solver.initialize();
            solver.solve();
            REQUIRE(solver.converged());
        };
    const Model model;
    auto& nodes = model.tmm->nodes();
    REQUIRE(nodes.set_qi(1, 10.0, model.panel));
    solve(model.tmm);
    const auto before = nodes.T_vector;

    model.tmm->flatten();
    REQUIRE(nodes.T_vector == before);
    solve(model.tmm);
    for (std::size_t i = 0U; i < before.size(); ++i) {
        REQUIRE(std::abs(nodes.T_vector.at(i) - before.at(i)) < 1e-9);
    }
}

// NOLINTEND(readability-function-cognitive-complexity)
