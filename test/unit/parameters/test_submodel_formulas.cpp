#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

using pycanha::Entity;
using pycanha::Formulas;
using pycanha::NodeNum;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalNetwork;

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

// Nodes 1..4 in ROOT and in the submodels "panel" and "radiator". Node n is
// at n K in ROOT, 10 + n K in panel and 20 + n K in radiator; GL(n, n+1) = 1
// in each, and GL(panel:1, radiator:1) = 2.
struct SubmodelFormulaModel {
    std::shared_ptr<ThermalNetwork> network =
        std::make_shared<ThermalNetwork>();
    std::shared_ptr<pycanha::Parameters> parameters =
        std::make_shared<pycanha::Parameters>();
    Formulas formulas{network, parameters};
    SubmodelId panel{network->nodes().add_submodel("panel")};
    SubmodelId radiator{network->nodes().add_submodel("radiator")};

    SubmodelFormulaModel() {
        const std::array<SubmodelId, 3> submodels{ROOT_SUBMODEL, panel,
                                                  radiator};
        for (std::size_t part = 0U; part < submodels.size(); ++part) {
            for (NodeNum number = 1; number <= 4; ++number) {
                pycanha::Node node(number);
                node.set_T((10.0 * static_cast<double>(part)) +
                           static_cast<double>(number));
                network->add_node(node, submodels.at(part));
            }
            for (NodeNum number = 1; number < 4; ++number) {
                network->conductive_couplings().add_coupling(
                    number, number + 1, 1.0, submodels.at(part),
                    submodels.at(part));
            }
        }
        network->conductive_couplings().add_coupling(1, 1, 2.0, panel,
                                                     radiator);
        parameters->add_parameter("p", 3.0);
    }

    // The entity written `text`; throws when there is none.
    [[nodiscard]] Entity entity(const std::string& text) const {
        const auto found = Entity::from_string(*network, text);
        if (!found.has_value()) {
            throw std::invalid_argument("no entity '" + text + "'");
        }
        return *found;
    }

    [[nodiscard]] bool is_entity(const std::string& text) const {
        return Entity::from_string(*network, text).has_value();
    }

    [[nodiscard]] std::string expression(const std::string& target) const {
        const auto formula = formulas.find(entity(target));
        return dynamic_cast<const pycanha::ExpressionFormula&>(*formula)
            .expression();
    }
};

}  // namespace

TEST_CASE("submodel entities: text round trip", "[submodels][formulas]") {
    const SubmodelFormulaModel model;
    for (const std::string text :
         {"T:panel:3", "C:panel:3", "QS:radiator:2", "QA:panel:1", "QE:panel:4",
          "QI:radiator:4", "QR:panel:2", "GL(panel:1,radiator:1)",
          "GR(2,panel:3)", "T3", "GL(1,2)"}) {
        const auto entity = model.entity(text);
        REQUIRE(entity.string_representation() == text);
        REQUIRE(model.entity(entity.string_representation()) == entity);
    }

    // Any case and spacing; the submodel by name or id.
    const auto spaced = model.entity(" t : PANEL : 3 ");
    REQUIRE(spaced == Entity::t(*model.network, 3, model.panel));
    REQUIRE(spaced.node_1() == 3);
    REQUIRE(spaced.submodel_1() == model.panel);
    REQUIRE(spaced.key_1() == pycanha::node_key::make(3, model.panel));

    // Unknown submodels and malformed text are refused.
    REQUIRE_FALSE(model.is_entity("T:wing:3"));
    REQUIRE_FALSE(model.is_entity("T:3"));
    REQUIRE_FALSE(model.is_entity("T:panel:"));
    REQUIRE_FALSE(model.is_entity("GL(wing:1,2)"));

    // Same number, different submodels, different entities.
    REQUIRE_FALSE(model.entity("T3") == model.entity("T:panel:3"));
    REQUIRE(model.entity("T:panel:3").get_value() == 13.0);
    REQUIRE(model.entity("T:radiator:3").get_value() == 23.0);
    REQUIRE(model.entity("T3").get_value() == 3.0);
    REQUIRE(model.entity("GL(radiator:1,panel:1)").get_value() == 2.0);
    REQUIRE(model.entity("GL(panel:1,panel:2)").exists());
    REQUIRE_FALSE(model.entity("GL(panel:1,radiator:2)").exists());
    REQUIRE(model.entity("QI:panel:2").set_value(7.0));
    REQUIRE(model.network->nodes().get_qi(2, model.panel) == 7.0);
    REQUIRE(model.network->nodes().get_qi(2) == 0.0);
    REQUIRE(model.entity("GL(panel:1,radiator:1)").set_value(5.0));
    REQUIRE(model.network->conductive_couplings().get_coupling_value(
                1, 1, model.panel, model.radiator) == 5.0);
}

TEST_CASE("submodel entities: coupling nodes are ordered by key",
          "[submodels][formulas]") {
    const SubmodelFormulaModel model;
    // radiator:1 has a larger key than panel:9, which is larger than ROOT 50.
    const auto coupling =
        Entity::gl(*model.network, 1, 9, model.radiator, model.panel);
    REQUIRE(coupling.node_1() == 9);
    REQUIRE(coupling.submodel_1() == model.panel);
    REQUIRE(coupling.node_2() == 1);
    REQUIRE(coupling.submodel_2() == model.radiator);
    const auto with_root =
        Entity::gr(*model.network, 1, 50, model.panel, ROOT_SUBMODEL);
    REQUIRE(with_root.node_1() == 50);
    REQUIRE(with_root.submodel_1() == ROOT_SUBMODEL);
    REQUIRE(with_root.string_representation() == "GR(50,panel:1)");
}

TEST_CASE("submodel entities: internal symbols", "[submodels][formulas]") {
    const SubmodelFormulaModel model;
    const auto panel_t = Entity::t(*model.network, 3, model.panel);
    const auto root_t = Entity::t(*model.network, 3);
    const auto cross =
        Entity::gl(*model.network, 1, 1, model.panel, model.radiator);
    const auto root_gl = Entity::gl(*model.network, 1, 2);

    REQUIRE(root_t.internal_symbol_name() == "T3");
    REQUIRE(root_gl.internal_symbol_name() == "GL_1_2_");
    const auto key = pycanha::node_key::make(3, model.panel);
    REQUIRE(panel_t.internal_symbol_name() == "T_" + std::to_string(key) + "_");
    for (const auto& entity : {panel_t, root_t, cross, root_gl}) {
        const auto back = Entity::from_internal_symbol(
            *model.network, entity.internal_symbol_name());
        REQUIRE(back == std::optional<Entity>(entity));
    }
    // No two of them share a name, and the underscore form of a ROOT node is
    // not an entity.
    REQUIRE(panel_t.internal_symbol_name() != root_t.internal_symbol_name());
    REQUIRE(cross.internal_symbol_name() != root_gl.internal_symbol_name());
    REQUIRE_FALSE(
        Entity::from_internal_symbol(*model.network, "T_3_").has_value());

    // A rename changes the text but not the symbol.
    const auto symbol =
        "GL_" + std::to_string(pycanha::node_key::make(1, model.panel)) + "_" +
        std::to_string(pycanha::node_key::make(1, model.radiator)) + "_";
    REQUIRE(cross.internal_symbol_name() == symbol);
    model.network->nodes().rename_submodel(model.panel, "wall");
    REQUIRE(cross.string_representation() == "GL(wall:1,radiator:1)");
    REQUIRE(cross.internal_symbol_name() == symbol);
}

TEST_CASE("submodel formulas: read and write submodel entities",
          "[submodels][formulas]") {
    SubmodelFormulaModel model;
    model.formulas.add_formula("QI:panel:1", "p * T:radiator:2 + T2");
    model.formulas.add_formula("GL(panel:2, panel:3)",
                               "GL(radiator:1, panel:1) + t:PANEL:4");
    model.formulas.add_formula("QI1", "T:panel:1");
    model.formulas.apply_formulas();

    auto& nodes = model.network->nodes();
    REQUIRE(nodes.get_qi(1, model.panel) == Catch::Approx((3.0 * 22.0) + 2.0));
    REQUIRE(nodes.get_qi(1) == Catch::Approx(11.0));
    REQUIRE(nodes.get_qi(1, model.radiator) == 0.0);
    REQUIRE(model.network->conductive_couplings().get_coupling_value(
                2, 3, model.panel, model.panel) == Catch::Approx(2.0 + 14.0));
    REQUIRE(model.network->conductive_couplings().get_coupling_value(2, 3) ==
            1.0);

    // Printed with the submodel names, nodes as written.
    REQUIRE(model.expression("QI:panel:1") == "p * T:radiator:2 + T2");
    REQUIRE(model.expression("GL(panel:2,panel:3)") ==
            "GL(radiator:1,panel:1) + T:panel:4");
}

TEST_CASE("submodel formulas: coupling targets in submodels",
          "[submodels][formulas]") {
    SubmodelFormulaModel model;
    model.formulas.add_formula("GL(panel:1,panel:2)", "2 * T:panel:1");
    model.formulas.add_formula("GL(1,2)", "2 * T1");
    model.formulas.apply_formulas();
    auto& couplings = model.network->conductive_couplings();
    REQUIRE(couplings.get_coupling_value(1, 2, model.panel, model.panel) ==
            Catch::Approx(22.0));
    REQUIRE(couplings.get_coupling_value(1, 2) == Catch::Approx(2.0));
    REQUIRE(couplings.get_coupling_value(1, 2, model.radiator,
                                         model.radiator) == 1.0);

    // Both formulas share one shape: the submodel is a node value.
    REQUIRE(model.formulas.contains(
        Entity::gl(*model.network, 1, 2, model.panel, model.panel)));
    REQUIRE(model.formulas.contains(Entity::gl(*model.network, 1, 2)));
}

TEST_CASE("submodel formulas: a template with submodels",
          "[submodels][formulas]") {
    SubmodelFormulaModel model;
    const std::vector<NodeNum> a{1, 2, 3};
    const std::vector<NodeNum> b{2, 3, 4};
    const std::vector<double> g{1.0, 2.0, 3.0};
    const std::array<SubmodelId, 3> b_submodels{model.panel, model.radiator,
                                                ROOT_SUBMODEL};
    const std::array<pycanha::NodeSlot, 2> slots{
        pycanha::NodeSlot{.name = "a",
                          .values = a,
                          .submodels = {.scalar = model.panel, .array = {}}},
        pycanha::NodeSlot{
            .name = "b",
            .values = b,
            .submodels = {.scalar = ROOT_SUBMODEL, .array = b_submodels}}};
    const std::array<pycanha::NumberSlot, 1> numbers{
        pycanha::NumberSlot{.name = "g", .values = g}};
    model.formulas.add_formulas({.target = "QI{a}", .expression = "{g} * T{b}"},
                                slots, numbers);
    model.formulas.apply_formulas();

    auto& nodes = model.network->nodes();
    REQUIRE(nodes.get_qi(1, model.panel) == Catch::Approx(1.0 * 12.0));
    REQUIRE(nodes.get_qi(2, model.panel) == Catch::Approx(2.0 * 23.0));
    REQUIRE(nodes.get_qi(3, model.panel) == Catch::Approx(3.0 * 4.0));
    REQUIRE(nodes.get_qi(1) == 0.0);
    REQUIRE(model.expression("QI:panel:2") == "2 * T:radiator:3");

    // A submodel per value must match the values.
    const std::array<SubmodelId, 1> short_submodels{model.panel};
    const std::array<pycanha::NodeSlot, 2> bad{
        pycanha::NodeSlot{.name = "a", .values = a, .submodels = {}},
        pycanha::NodeSlot{
            .name = "b",
            .values = b,
            .submodels = {.scalar = ROOT_SUBMODEL, .array = short_submodels}}};
    REQUIRE_THROWS_AS(
        model.formulas.add_formulas(
            {.target = "QR{a}", .expression = "{g} * T{b}"}, bad, numbers),
        std::invalid_argument);
    // A template cannot name a submodel node itself.
    REQUIRE_THROWS_AS(
        model.formulas.add_formulas(
            {.target = "QR{a}", .expression = "GL({a}, panel:1)"}, slots, {}),
        std::invalid_argument);
}

TEST_CASE("submodel formulas: unknown submodels are refused",
          "[submodels][formulas]") {
    SubmodelFormulaModel model;
    REQUIRE_THROWS_WITH(model.formulas.add_formula("QI1", "T:wing:2"),
                        Catch::Matchers::ContainsSubstring("wing:2"));
    REQUIRE_THROWS_AS(model.formulas.add_formula("QI1", "GL(wing:1, 2)"),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(model.formulas.add_formula("QI1", "T:panel"),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(model.formulas.add_formula("QI1", "p:panel:1"),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(model.formulas.add_formula("QI:wing:1", "1.0"),
                      std::invalid_argument);
    REQUIRE_FALSE(model.formulas.contains(model.entity("QI1")));
}

TEST_CASE("submodel formulas: a formula of another model reads the same names",
          "[submodels][formulas]") {
    const SubmodelFormulaModel source;
    Formulas written(source.network, source.parameters);
    written.add_formula("QI1", "0.1 * T:panel:2 * p");

    // The same submodels, registered the other way round.
    const auto network = std::make_shared<ThermalNetwork>();
    const auto radiator = network->nodes().add_submodel("radiator");
    const auto panel = network->nodes().add_submodel("panel");
    pycanha::Node loaded(1);
    network->add_node(loaded);
    pycanha::Node cold(2);
    cold.set_T(200.0);
    network->add_node(cold, radiator);
    pycanha::Node hot(2);
    hot.set_T(300.0);
    network->add_node(hot, panel);
    Formulas formulas(network, source.parameters);
    formulas.add_formula(written.find("QI1"));
    formulas.apply_formulas();
    CHECK(network->nodes().get_qi(1) == Catch::Approx(90.0));

    // One without the submodel refuses it, by its name.
    const auto bare = std::make_shared<ThermalNetwork>();
    pycanha::Node alone(1);
    bare->add_node(alone);
    Formulas other(bare, source.parameters);
    REQUIRE_THROWS_WITH(other.add_formula(written.find("QI1")),
                        Catch::Matchers::ContainsSubstring("panel"));

    // So for a target, of an expression and of a callable: the node of this
    // model is written, and the one of the other model is left alone.
    written.add_callable_formula("QI:panel:2", [] { return 7.0; });
    formulas.add_formula(written.find("QI:panel:2"));
    formulas.add_formula(source.entity("QI:radiator:2"), "2 * QI:panel:2");
    formulas.apply_formulas();
    CHECK(network->nodes().get_qi(2, panel) == Catch::Approx(7.0));
    CHECK(network->nodes().get_qi(2, radiator) == Catch::Approx(14.0));
    CHECK(source.network->nodes().get_qi(2, source.panel) == 0.0);

    // A constant stays one where the other model has a parameter of its name.
    written.add_formula("QI2", "pi * T:panel:2 * p");
    const auto parameters = std::make_shared<pycanha::Parameters>();
    parameters->add_parameter("p", 2.0);
    parameters->add_parameter("pi", 9.0);
    pycanha::Node second(2);
    network->add_node(second);
    Formulas third(network, parameters);
    third.add_formula(written.find("QI2"));
    third.apply_formulas();
    CHECK(network->nodes().get_qi(2) ==
          Catch::Approx(600.0 * std::numbers::pi));
}

TEST_CASE("submodel formulas: a renamed submodel keeps its formulas",
          "[submodels][formulas]") {
    SubmodelFormulaModel model;
    model.formulas.add_formula("QI:panel:1", "2 * T:radiator:1");
    model.formulas.apply_formulas();
    model.network->nodes().rename_submodel(model.radiator, "rad");
    model.network->nodes().set_T(1, 30.0, model.radiator);
    model.formulas.apply_formulas();
    REQUIRE(model.network->nodes().get_qi(1, model.panel) ==
            Catch::Approx(60.0));
    REQUIRE(model.expression("QI:panel:1") == "2 * T:rad:1");
    REQUIRE_FALSE(model.is_entity("T:radiator:1"));
}

TEST_CASE("submodel formulas: removing a submodel is removing its nodes",
          "[submodels][formulas]") {
    SubmodelFormulaModel model;
    model.formulas.add_formula("QI:panel:1", "2.0");
    model.formulas.add_formula("QI2", "T:panel:3");
    model.formulas.add_formula("QI3", "T:radiator:3");
    model.formulas.compile_formulas();

    const auto panel_target = Entity::qi(*model.network, 1, model.panel);
    model.network->nodes().remove_submodel(model.panel);
    REQUIRE_THROWS_WITH(model.formulas.compile_formulas(),
                        Catch::Matchers::ContainsSubstring("2 of 3 formulas"));

    REQUIRE(model.formulas.remove_formula(panel_target));
    REQUIRE(model.formulas.remove_formula("QI2"));
    model.formulas.compile_formulas();
    model.formulas.apply_formulas();
    REQUIRE(model.network->nodes().get_qi(3) == Catch::Approx(23.0));
}

TEST_CASE("submodel formulas: ROOT and submodel symbols never collide",
          "[submodels][formulas]") {
    const SubmodelFormulaModel model;
    // The ROOT node whose number is a submodel node's key is a different
    // node, and is out of the node number range anyway.
    const auto key = pycanha::node_key::make(1, model.panel);
    const auto huge = Entity::t(*model.network, key);
    REQUIRE_FALSE(huge == Entity::t(*model.network, 1, model.panel));
    REQUIRE_FALSE(huge.exists());
    REQUIRE(std::isnan(huge.get_value()));
    // A submodel node with a number out of range is no node either.
    REQUIRE_FALSE(
        Entity::t(*model.network, pycanha::MAX_NODE_NUM + 1, model.panel)
            .exists());
}

// NOLINTEND(readability-function-cognitive-complexity)
