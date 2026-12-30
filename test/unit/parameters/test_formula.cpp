#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/solvers/jacobian_propagation.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace {

// The iteration limit and the convergence tolerance [K] of a solver.
pycanha::solvers::Settings iteration_settings(int max_iterations,
                                              double tolerance) {
    pycanha::solvers::Settings settings;
    settings.max_iterations = max_iterations;
    settings.tolerance = tolerance;
    return settings;
}

using DerivativeLookup = std::unordered_map<std::string, double>;

DerivativeLookup derivatives_by_dependency(pycanha::Formula& formula) {
    const auto& dependencies = formula.parameter_dependencies();
    const auto* derivative_values = formula.get_derivative_values();

    REQUIRE(derivative_values != nullptr);
    REQUIRE(dependencies.size() == derivative_values->size());

    DerivativeLookup lookup;
    for (std::size_t index = 0U; index < dependencies.size(); ++index) {
        lookup.emplace(dependencies[index], derivative_values->at(index));
    }
    return lookup;
}

std::shared_ptr<pycanha::ThermalNetwork> make_single_node_network() {
    auto network = std::make_shared<pycanha::ThermalNetwork>();
    pycanha::Node node(1);
    network->add_node(node);
    network->nodes().set_qi(1, 0.0);
    return network;
}

std::shared_ptr<pycanha::ThermalMathematicalModel> make_jacobian_model() {
    auto model =
        std::make_shared<pycanha::ThermalMathematicalModel>("expr_jacobian");

    pycanha::Node diffusive_node(1);
    pycanha::Node boundary_node(2);

    diffusive_node.set_T(0.0);
    diffusive_node.set_C(1.0);
    diffusive_node.set_qi(1.0);

    boundary_node.set_type(pycanha::BOUNDARY_NODE);
    boundary_node.set_T(1.0);

    model->add_node(diffusive_node);
    model->add_node(boundary_node);
    model->add_conductive_coupling(1, 2, 1.0);

    model->parameters().add_parameter("k", 1.0);
    model->parameters().add_parameter("C", 1.0);

    model->formulas().add_formula("GL(1,2)", "k");
    model->formulas().add_formula("C1", "C");
    model->formulas().apply_formulas();
    model->formulas().parameters_with_derivatives().add_parameter("k");
    model->formulas().parameters_with_derivatives().add_parameter("C");
    return model;
}

}  // namespace

// NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
TEST_CASE("Entity parses and canonicalizes attribute strings", "[entity]") {
    auto network = std::make_shared<pycanha::ThermalNetwork>();
    pycanha::Node node1(1);
    network->add_node(node1);
    network->nodes().set_qi(1, 7.0);

    const auto heat_load = pycanha::Entity::from_string(*network, " qi 1 ");
    if (!heat_load.has_value()) {
        throw std::runtime_error("Expected QI entity to parse");
    }

    const pycanha::Entity parsed_heat_load = heat_load.value();
    REQUIRE(parsed_heat_load.type() == pycanha::EntityType::qi);
    REQUIRE(parsed_heat_load.string_representation() == "QI1");
    REQUIRE(parsed_heat_load.exists());
    REQUIRE(parsed_heat_load.get_value() == Catch::Approx(7.0));
}

// NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
TEST_CASE("Entity parses and canonicalizes coupling strings", "[entity]") {
    auto network = std::make_shared<pycanha::ThermalNetwork>();
    pycanha::Node node1(1);
    pycanha::Node node2(2);
    network->add_node(node1);
    network->add_node(node2);
    network->conductive_couplings().add_coupling(1, 2, 3.0);

    const auto coupling =
        pycanha::Entity::from_string(*network, " gl( 2 , 1 ) ");
    if (!coupling.has_value()) {
        throw std::runtime_error("Expected GL entity to parse");
    }

    const pycanha::Entity parsed_coupling = coupling.value();
    REQUIRE(parsed_coupling.type() == pycanha::EntityType::gl);
    REQUIRE(parsed_coupling.string_representation() == "GL(1,2)");
    REQUIRE(parsed_coupling.exists());
    REQUIRE(parsed_coupling.get_value() == Catch::Approx(3.0));

    REQUIRE_FALSE(pycanha::Entity::from_string(*network, "GL(1)").has_value());
}

TEST_CASE("ExpressionFormula parses scalar expressions",
          "[formulas][expression]") {
    auto network = make_single_node_network();
    pycanha::Parameters parameters;
    parameters.add_parameter("p1", 12.5);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);
    const pycanha::ExpressionFormula formula(heat_load, parameters, "p1");

    REQUIRE(formula.expression() == "p1");
    REQUIRE(formula.parameter_dependencies().size() == 1);
    REQUIRE(formula.parameter_dependencies().at(0) == "p1");
    REQUIRE(formula.get_value() == Catch::Approx(12.5));
}

TEST_CASE("ExpressionFormula evaluates compound expressions",
          "[formulas][expression]") {
    auto network = make_single_node_network();
    pycanha::Parameters parameters;
    parameters.add_parameter("p1", 6.0);
    parameters.add_parameter("p2", 4.0);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);
    const pycanha::ExpressionFormula formula(heat_load, parameters,
                                             "p1*p2/123.0+0.01");
    REQUIRE(formula.get_value() == Catch::Approx((6.0 * 4.0 / 123.0) + 0.01));

    parameters.set_parameter("p1", 8.0);
    parameters.set_parameter("p2", 3.0);
    REQUIRE(formula.get_value() == Catch::Approx((8.0 * 3.0 / 123.0) + 0.01));
}

TEST_CASE("ExpressionFormula calculates analytical derivatives",
          "[formulas][expression]") {
    auto network = make_single_node_network();
    pycanha::Parameters parameters;
    parameters.add_parameter("p1", 2.0);
    parameters.add_parameter("p2", 5.0);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);
    pycanha::ExpressionFormula formula(heat_load, parameters, "p1*p2");

    formula.calculate_derivatives();

    const auto lookup = derivatives_by_dependency(formula);
    REQUIRE(lookup.at("p1") == Catch::Approx(5.0));
    REQUIRE(lookup.at("p2") == Catch::Approx(2.0));
}

TEST_CASE("ExpressionFormula accepts Python-style power syntax",
          "[formulas][expression]") {
    auto network = make_single_node_network();
    pycanha::Parameters parameters;
    parameters.add_parameter("p1", 3.0);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);
    pycanha::ExpressionFormula formula(heat_load, parameters, "p1**2");

    formula.calculate_derivatives();
    const auto lookup = derivatives_by_dependency(formula);

    REQUIRE(formula.get_value() == Catch::Approx(9.0));
    REQUIRE(lookup.at("p1") == Catch::Approx(6.0));
}

TEST_CASE("ExpressionFormula supports common math functions",
          "[formulas][expression]") {
    auto network = make_single_node_network();
    pycanha::Parameters parameters;
    parameters.add_parameter("p1", 0.5);
    parameters.add_parameter("p2", 1.25);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);
    const pycanha::ExpressionFormula formula(heat_load, parameters,
                                             "sin(p1) + exp(p2)");

    REQUIRE(formula.get_value() ==
            Catch::Approx(std::sin(0.5) + std::exp(1.25)));
}

TEST_CASE("Parameter-only expressions list their inputs and follow values",
          "[formulas][parameter]") {
    auto network = make_single_node_network();
    pycanha::Parameters parameters;
    parameters.add_parameter("p1", 2.0);
    parameters.add_parameter("p2", 5.0);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);
    pycanha::ExpressionFormula formula(heat_load, parameters, "p1 + 2*p2");

    REQUIRE(formula.kind() == pycanha::FormulaKind::Parameters);
    REQUIRE(formula.expression() == "p1 + 2*p2");
    REQUIRE(formula.parameter_dependencies().size() == 2);
    REQUIRE(formula.parameter_dependencies().at(0) == "p1");
    REQUIRE(formula.parameter_dependencies().at(1) == "p2");
    REQUIRE(formula.get_value() == Catch::Approx(12.0));

    formula.calculate_derivatives();
    auto derivative_lookup = derivatives_by_dependency(formula);
    REQUIRE(derivative_lookup.at("p1") == Catch::Approx(1.0));
    REQUIRE(derivative_lookup.at("p2") == Catch::Approx(2.0));

    parameters.set_parameter("p1", 4.0);
    parameters.set_parameter("p2", 1.5);
    REQUIRE(formula.get_value() == Catch::Approx(7.0));

    const auto clone = formula.clone();
    parameters.set_parameter("p1", 1.0);
    parameters.set_parameter("p2", 3.0);
    REQUIRE(clone->get_value() == Catch::Approx(7.0));

    // Adding a parameter changes nothing the formula reads.
    parameters.add_parameter("p3", 9.0);
    REQUIRE(formula.get_value() == Catch::Approx(7.0));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("A parameter goes before a constant of its name",
          "[formulas][parameter]") {
    auto network = make_single_node_network();
    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);

    for (const std::string name :
         {"e", "E", "pi", "Pi", "EulerGamma", "Catalan", "GoldenRatio", "I",
          "oo", "inf", "zoo", "nan", "True", "False"}) {
        CAPTURE(name);
        pycanha::Parameters parameters;
        parameters.add_parameter(name, 0.8);
        parameters.add_parameter("area", 3.0);
        pycanha::ExpressionFormula formula(heat_load, parameters,
                                           "2*area*" + name + "**2");
        CHECK(formula.kind() == pycanha::FormulaKind::Parameters);
        CHECK(formula.get_value() == Catch::Approx(3.84));
        parameters.set_parameter(name, 0.5);
        CHECK(formula.get_value() == Catch::Approx(1.5));

        formula.calculate_derivatives();
        const auto derivatives = derivatives_by_dependency(formula);
        REQUIRE(derivatives.size() == 2U);
        CHECK(derivatives.at(name) == Catch::Approx(6.0));
        CHECK(derivatives.at("area") == Catch::Approx(0.5));
    }

    // Names ignore case; without such a parameter the constants stay.
    pycanha::Parameters parameters;
    parameters.add_parameter("e", 0.8);
    const auto value = [&](const std::string& expression) {
        return pycanha::ExpressionFormula(heat_load, parameters, expression)
            .get_value();
    };
    CHECK(value("2*E") == Catch::Approx(1.6));
    CHECK(value("2*exp(1)") == Catch::Approx(2.0 * std::numbers::e));
    CHECK(value("2*pi*e") == Catch::Approx(1.6 * std::numbers::pi));
    CHECK(value("1e2*e") == Catch::Approx(80.0));
    parameters.remove_parameter("e");
    CHECK(value("2*E") == Catch::Approx(2.0 * std::numbers::e));
}

TEST_CASE("A model reads a parameter named as a constant",
          "[formulas][parameter]") {
    auto network = make_single_node_network();
    auto parameters = std::make_shared<pycanha::Parameters>();
    pycanha::Formulas formulas(network, parameters);

    // The same text before and after there is such a parameter.
    formulas.add_formula("QI1", "2*E");
    formulas.apply_formulas();
    CHECK(network->nodes().get_qi(1) == Catch::Approx(2.0 * std::numbers::e));
    formulas.remove_formula("QI1");
    parameters->add_parameter("E", 0.8);
    formulas.add_formula("QI1", "2*E");
    formulas.apply_formulas();
    CHECK(network->nodes().get_qi(1) == Catch::Approx(1.6));

    // So does a template.
    formulas.remove_formula("QI1");
    const std::vector<pycanha::NodeNum> nodes{1};
    const std::vector<pycanha::NodeSlot> slots{{.name = "i", .values = nodes}};
    formulas.add_formulas({.target = "QI{i}", .expression = "3*E"}, slots, {});
    formulas.apply_formulas();
    CHECK(network->nodes().get_qi(1) == Catch::Approx(2.4));
}

TEST_CASE("A copied model reads the constants and parameters of the original",
          "[formulas][parameter]") {
    const auto value = [](pycanha::ThermalMathematicalModel& model) {
        model.formulas().apply_formulas();
        return model.nodes().get_qi(1);
    };
    pycanha::ThermalMathematicalModel model("m");
    model.add_node(pycanha::Node(1));
    model.formulas().add_formula("QI1", "2*E");
    model.parameters().add_parameter("E", 0.8);
    CHECK(value(model) == Catch::Approx(2.0 * std::numbers::e));
    CHECK(value(*model.copy()) == Catch::Approx(2.0 * std::numbers::e));

    // Both readings of one text, side by side.
    model.formulas().add_formula("QS1", "2*E");
    const auto copied = model.copy();
    copied->parameters().set_parameter("E", 0.5);
    CHECK(value(*copied) == Catch::Approx(2.0 * std::numbers::e));
    CHECK(copied->nodes().get_qs(1) == Catch::Approx(1.0));
    CHECK(value(model) == Catch::Approx(2.0 * std::numbers::e));
    CHECK(model.nodes().get_qs(1) == Catch::Approx(1.6));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("A formula is written with the names its parameters have now",
          "[formulas][parameter]") {
    using Model = pycanha::ThermalMathematicalModel;
    const auto value = [](Model& model) {
        model.formulas().apply_formulas();
        return model.nodes().get_qi(1);
    };
    const auto expression = [](const Model& model) {
        const auto formula = model.formulas().find("QI1");
        return dynamic_cast<const pycanha::ExpressionFormula&>(*formula)
            .expression();
    };
    // A copy reads the parameters the formula reads, and so does the formula
    // taken out and added again.
    const auto check = [&](Model& model, const std::string& text,
                           double expected) {
        CAPTURE(text);
        CHECK(expression(model) == text);
        CHECK(value(model) == Catch::Approx(expected));
        const auto copied = model.copy();
        CHECK(expression(*copied) == text);
        CHECK(value(*copied) == Catch::Approx(expected));
        const auto formula = model.formulas().find("QI1");
        model.formulas().remove_formula("QI1");
        model.formulas().add_formula(formula);
        CHECK(expression(model) == text);
        CHECK(value(model) == Catch::Approx(expected));
    };
    Model model("m");
    model.add_node(pycanha::Node(1));
    model.nodes().set_T(1, 2.0);
    auto& parameters = model.parameters();
    parameters.add_parameter("P", 3.0);
    parameters.add_parameter("q", 5.0);

    SECTION("the old name is given to another parameter") {
        model.formulas().add_formula("QI1", "2 * p + P^2 * T1 - exp(q - 5)");
        parameters.rename_parameter("P", "P_hot");
        parameters.add_parameter("P", 50.0);
        check(model, "2 * P_hot + P_hot^2 * T1 - exp(q - 5)", 23.0);
        CHECK(model.formulas().find("QI1")->parameter_dependencies() ==
              std::vector<std::string>{"P_hot", "q"});
    }
    SECTION("two parameters exchange their names") {
        model.formulas().add_formula("QI1", "10 * P + q");
        parameters.rename_parameter("P", "other");
        parameters.rename_parameter("q", "P");
        parameters.rename_parameter("other", "q");
        check(model, "10 * q + P", 35.0);
    }
    SECTION("the new name is a constant of the parser") {
        model.formulas().add_formula("QI1", "2 * P");
        parameters.rename_parameter("P", "pi");
        check(model, "2 * pi", 6.0);
        parameters.rename_parameter("pi", "ratio");
        check(model, "2 * ratio", 6.0);
    }
    SECTION("the new name is a constant that the formula reads") {
        model.formulas().add_formula("QI1", "E * P");
        parameters.rename_parameter("P", "E");
        check(model, "2.718281828459045 * E", 3.0 * std::numbers::e);
    }
    SECTION("the new name is one in another case") {
        model.formulas().add_formula("QI1", "E * P");
        parameters.rename_parameter("P", "e");
        check(model, "2.718281828459045 * e", 3.0 * std::numbers::e);
    }
    SECTION("another parameter takes the name of a constant") {
        model.formulas().add_formula("QI1", "2 * pi");
        parameters.add_parameter("pi", 9.0);
        check(model, "2 * 3.141592653589793", 2.0 * std::numbers::pi);
    }
    SECTION("the old name was one") {
        parameters.add_parameter("e", 0.5);
        model.formulas().add_formula("QI1", "E * e + 1e2");
        parameters.rename_parameter("e", "eps");
        check(model, expression(model), 100.25);
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("A model is copied after some of its formulas are removed",
          "[formulas]") {
    pycanha::ThermalMathematicalModel model("m");
    model.add_node(pycanha::Node(1));
    model.add_node(pycanha::Node(2));
    model.add_node(pycanha::Node(3));
    model.nodes().set_T(1, 6.0);
    auto& formulas = model.formulas();
    formulas.add_formula("QI1", "T1 / 3");
    formulas.add_formula("QS1", "5 + T1");
    formulas.add_formula("QI3", "4 * T1");
    formulas.add_formula("QI2", "4 * T1");

    // Of each written form: the first stays, the second loses its only
    // formula and the third one of two.
    formulas.remove_formula("QS1");
    formulas.remove_formula("QI3");
    const bool packed = GENERATE(true, false);
    CAPTURE(packed);
    if (packed) {
        formulas.validate_for_execution();
    }
    const auto copied =
        GENERATE(true, false) ? model.copy() : model.flattened().first;
    CHECK(copied->formulas().size() == 2U);
    CHECK_FALSE(copied->formulas().contains("QS1"));
    CHECK_FALSE(copied->formulas().contains("QI3"));
    copied->formulas().add_formula("QS1", "5 + T1");
    copied->formulas().apply_formulas();
    CHECK(copied->formulas().size() == 3U);
    CHECK(copied->nodes().get_qi(1) == Catch::Approx(2.0));
    CHECK(copied->nodes().get_qs(1) == Catch::Approx(11.0));
    CHECK(copied->nodes().get_qi(2) == Catch::Approx(24.0));
}

TEST_CASE("Parameter-only expressions report a removed parameter",
          "[formulas][parameter]") {
    auto network = make_single_node_network();
    pycanha::Parameters parameters;
    parameters.add_parameter("p1", 2.0);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);
    const pycanha::ExpressionFormula formula(heat_load, parameters, "p1");

    parameters.remove_parameter("p1");
    REQUIRE_THROWS_AS(formula.get_value(), std::runtime_error);
}

TEST_CASE("Expressions without a network reject non-double and unknown inputs",
          "[formulas][parameter]") {
    auto network = make_single_node_network();
    pycanha::Parameters parameters;
    parameters.add_parameter("label", std::string("alpha"));
    parameters.add_parameter("p1", 1.0);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);

    REQUIRE_THROWS_AS(pycanha::ExpressionFormula(heat_load, parameters, "sin("),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        pycanha::ExpressionFormula(heat_load, parameters, "missing + p1"),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        pycanha::ExpressionFormula(heat_load, parameters, "label"),
        std::invalid_argument);
}

TEST_CASE("ExpressionFormula keeps its parameter across a rename",
          "[formulas][expression]") {
    auto network = make_single_node_network();
    pycanha::Parameters parameters;
    parameters.add_parameter("p1", 3.0);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);
    const pycanha::ExpressionFormula formula(heat_load, parameters, "p1");

    parameters.rename_parameter("p1", "renamed_p1");
    parameters.set_parameter("renamed_p1", 7.0);

    REQUIRE(formula.get_value() == Catch::Approx(7.0));
}

TEST_CASE("ExpressionFormula rejects matrix and array syntax for now",
          "[formulas][expression]") {
    auto network = make_single_node_network();
    pycanha::Parameters parameters;
    pycanha::Parameters::MatrixRXd matrix(2, 2);
    matrix << 1.0, 2.0, 3.0, 4.0;

    parameters.add_parameter("mat", matrix);
    parameters.add_parameter("scale", 2.0);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);

    REQUIRE_THROWS_AS(
        pycanha::ExpressionFormula(heat_load, parameters, "mat[0,1] * scale"),
        std::invalid_argument);
}

TEST_CASE(
    "ExpressionFormula rejects invalid expressions and missing parameters",
    "[formulas][expression]") {
    auto network = make_single_node_network();
    pycanha::Parameters parameters;
    parameters.add_parameter("p1", 1.0);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);

    REQUIRE_THROWS_AS(pycanha::ExpressionFormula(heat_load, parameters, "sin("),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        pycanha::ExpressionFormula(heat_load, parameters, "missing + p1"),
        std::invalid_argument);
}

TEST_CASE(
    "Formulas collection applies expression formulas and propagates "
    "derivatives",
    "[formulas][expression]") {
    auto network = std::make_shared<pycanha::ThermalNetwork>();
    auto parameters = std::make_shared<pycanha::Parameters>();
    pycanha::Formulas formulas(network, parameters);

    pycanha::Node node1(1);
    pycanha::Node node2(2);
    network->add_node(node1);
    network->add_node(node2);

    network->nodes().set_qi(1, 0.0);
    network->nodes().set_T(2, 0.0);

    parameters->add_parameter("load", 10.0);
    parameters->add_parameter("offset", 2.0);
    parameters->add_parameter("temp", 3.0);

    const pycanha::Entity heat_load = pycanha::Entity::qi(*network, 1);
    const pycanha::Entity temperature = pycanha::Entity::t(*network, 2);

    auto load_formula = std::make_shared<pycanha::ExpressionFormula>(
        heat_load, *parameters, "load + offset");
    auto temperature_formula = std::make_shared<pycanha::ExpressionFormula>(
        temperature, *parameters, "temp");

    formulas.add_formula(load_formula);
    formulas.add_formula(temperature_formula);

    formulas.apply_formulas();
    formulas.calculate_derivatives();

    REQUIRE(network->nodes().get_qi(1) == Catch::Approx(12.0));
    REQUIRE(network->nodes().get_T(2) == Catch::Approx(3.0));
    REQUIRE(formulas.dependencies().parameters.at("load").size() == 1);
    REQUIRE(formulas.dependencies().parameters.at("offset").size() == 1);
    REQUIRE(formulas.dependencies().parameters.at("temp").size() == 1);

    // The collection stores its own copy; derivative values live on the
    // formula object they are calculated on.
    load_formula->calculate_derivatives();
    const auto load_derivatives = derivatives_by_dependency(*load_formula);
    REQUIRE(load_derivatives.at("load") == Catch::Approx(1.0));
    REQUIRE(load_derivatives.at("offset") == Catch::Approx(1.0));
}

TEST_CASE("ExpressionFormula integrates with JacobianPropagation",
          "[formulas][expression][solver]") {
    auto model = make_jacobian_model();

    pycanha::solvers::sensitivity::JacobianPropagation solver(model);
    solver.set_settings(iteration_settings(50, 1.0e-9));
    solver.set_simulation_time(0.0, 5.0, 0.01, 0.1);
    solver.initialize();
    solver.solve();

    REQUIRE(model->thermal_data().models().has_model("jacobian_propagation"));
    REQUIRE(solver.parameter_names().size() == 2);
    REQUIRE(solver.parameter_names().at(0) == "k");
    REQUIRE(solver.parameter_names().at(1) == "C");
    REQUIRE(solver.derivative_parameter_names().size() == 2);
    REQUIRE(solver.derivative_parameter_names().at(0) == "k");
    REQUIRE(solver.derivative_parameter_names().at(1) == "C");

    const auto& jacobian_output = model->thermal_data()
                                      .models()
                                      .get_model("jacobian_propagation")
                                      .jacobian();
    REQUIRE(jacobian_output.num_timesteps() >= 2);
    REQUIRE(jacobian_output.rows() == 1);
    REQUIRE(jacobian_output.cols() == 2);

    const auto last_row = jacobian_output.num_timesteps() - 1;
    REQUIRE(jacobian_output.time_at(last_row) ==
            Catch::Approx(5.0).margin(1.0e-9));
    REQUIRE(jacobian_output.at(last_row)(0, 0) ==
            Catch::Approx(-0.92588396).margin(5.0e-6));
    REQUIRE(jacobian_output.at(last_row)(0, 1) ==
            Catch::Approx(-0.06737837).margin(5.0e-6));
}
