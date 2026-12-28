#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

using pycanha::Entity;
using pycanha::GeneratedFormula;
using pycanha::GenerationReport;
using pycanha::Node;
using pycanha::NodeAttribute;
using pycanha::NodeBatch;
using pycanha::NodeNum;
using pycanha::Origin;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Settings;
using pycanha::solvers::steady::SteadyState;

namespace {

using Model = std::shared_ptr<ThermalMathematicalModel>;

// Diffusive nodes 1 to 4 and boundary node 10, made by the conduction
// builder with their temperature and capacity, coupled in a chain to the
// boundary node.
[[nodiscard]] Model make_built_model() {
    auto model = std::make_shared<ThermalMathematicalModel>("built");
    const std::vector<NodeNum> diffusive{1, 2, 3, 4};
    const std::vector<double> temperature(4, 300.0);
    const std::vector<double> capacity(4, 2.0);
    REQUIRE(model->nodes()
                .add_nodes(NodeBatch{.type = 'D',
                                     .numbers = diffusive,
                                     .temperature = temperature,
                                     .capacity = capacity,
                                     .source = Origin::conduction_builder})
                .accepted == 4U);
    const std::vector<NodeNum> boundary{10};
    const std::vector<double> boundary_temperature{280.0};
    REQUIRE(model->nodes()
                .add_nodes(NodeBatch{.type = 'B',
                                     .numbers = boundary,
                                     .temperature = boundary_temperature,
                                     .source = Origin::conduction_builder})
                .accepted == 1U);
    const std::vector<NodeNum> first{1, 2, 3, 4};
    const std::vector<NodeNum> second{2, 3, 10, 10};
    const std::vector<double> values{1.0, 2.0, 3.0, 4.0};
    REQUIRE(model->add_conductive_couplings(first, second, values).accepted ==
            4U);
    return model;
}

// Generated formulas of `origin` on `targets`, all with `expression`.
[[nodiscard]] GenerationReport add_generated(ThermalMathematicalModel& model,
                                             Origin origin,
                                             const std::vector<Entity>& targets,
                                             const std::string& expression) {
    std::vector<GeneratedFormula> generated;
    generated.reserve(targets.size());
    std::ranges::transform(targets, std::back_inserter(generated),
                           [&expression](const Entity& target) {
                               return GeneratedFormula{
                                   .target = target, .expression = expression};
                           });
    return model.formulas().add_generated_formulas(origin, generated);
}

[[nodiscard]] Entity capacity(ThermalMathematicalModel& model, NodeNum node) {
    return Entity::c(model.network(), node);
}

// A solve that runs `callback` on every iteration.
void solve_with(const Model& model, std::function<void()> callback) {
    model->python_extern_callback_solver_loop = std::move(callback);
    model->python_callbacks_active = true;
    SteadyState solver(model);
    Settings settings;
    settings.max_iterations = 100;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    model->python_callbacks_active = false;
}

}  // namespace

TEST_CASE("a user value removes a generator's formula on its node quantity",
          "[nodes][sources][formulas]") {
    const Model model = make_built_model();
    REQUIRE(add_generated(*model, Origin::conduction_builder,
                          {capacity(*model, 1), capacity(*model, 2)},
                          "2.0 + T1 / 1000")
                .added == 2U);
    auto& nodes = model->nodes();

    SECTION("one value") { REQUIRE(nodes.set_C(1, 9.0)); }
    SECTION("many values") {
        const std::vector<NodeNum> numbers{1};
        const std::vector<double> values{9.0};
        REQUIRE(nodes.set_values(NodeAttribute::C, numbers, values).accepted ==
                1U);
    }
    REQUIRE_FALSE(model->formulas().contains("C1"));
    REQUIRE(model->formulas().contains("C2"));
    model->formulas().apply_formulas();
    REQUIRE(nodes.get_C(1) == 9.0);
    REQUIRE(nodes.source(1, NodeAttribute::C) == Origin::user);
}

TEST_CASE("a user value removes a file's formula on its node quantity",
          "[nodes][sources][formulas]") {
    const Model model = make_built_model();
    REQUIRE(add_generated(*model, Origin::esatan_tmm_reader,
                          {Entity::qi(model->network(), 2)}, "5.0")
                .added == 1U);
    REQUIRE(model->nodes().set_qi(2, 1.0));
    REQUIRE_FALSE(model->formulas().contains("QI2"));
    model->formulas().apply_formulas();
    REQUIRE(model->nodes().get_qi(2) == 1.0);
}

TEST_CASE("a file value removes a generator's formula, no other",
          "[nodes][sources][formulas]") {
    const Model model = make_built_model();
    REQUIRE(add_generated(*model, Origin::conduction_builder,
                          {capacity(*model, 1)}, "3.0")
                .added == 1U);
    REQUIRE(add_generated(*model, Origin::esatan_tmm_reader,
                          {capacity(*model, 2)}, "4.0")
                .added == 1U);
    model->formulas().add_formula("C3", "5.0");
    const std::vector<NodeNum> numbers{1, 2, 3};
    const std::vector<double> values{7.0, 7.0, 7.0};
    REQUIRE(
        model->nodes()
            .set_values(NodeAttribute::C, numbers, values, Origin::etms_reader)
            .accepted == 3U);
    REQUIRE_FALSE(model->formulas().contains("C1"));
    REQUIRE(model->formulas().contains("C2"));
    REQUIRE(model->formulas().contains("C3"));
}

TEST_CASE("a write during a solve removes no node formula",
          "[nodes][sources][formulas]") {
    const Model model = make_built_model();
    REQUIRE(add_generated(*model, Origin::conduction_builder,
                          {capacity(*model, 1)}, "2.0")
                .added == 1U);
    REQUIRE(add_generated(*model, Origin::esatan_tmm_reader,
                          {Entity::qi(model->network(), 2)}, "0.5")
                .added == 1U);
    auto& nodes = model->nodes();
    solve_with(model, [&nodes] {
        static_cast<void>(nodes.set_C(1, 3.0));
        static_cast<void>(nodes.set_qi(2, 0.25));
    });
    REQUIRE(model->formulas().size() == 2U);
    REQUIRE(nodes.source(1, NodeAttribute::C) == Origin::conduction_builder);
    REQUIRE(nodes.source(2, NodeAttribute::QI) == Origin::none);
}

TEST_CASE("a generated formula keeps off a node value of a higher rank",
          "[nodes][sources][formulas]") {
    const Model model = make_built_model();
    auto& nodes = model->nodes();
    REQUIRE(nodes.set_C(2, 9.0));
    const std::vector<NodeNum> numbers{3};
    const std::vector<double> values{8.0};
    REQUIRE(nodes
                .set_values(NodeAttribute::C, numbers, values,
                            Origin::esatan_tmm_reader)
                .accepted == 1U);
    const std::vector<Entity> targets{capacity(*model, 1), capacity(*model, 2),
                                      capacity(*model, 3)};

    SECTION("from the builder") {
        const GenerationReport report =
            add_generated(*model, Origin::conduction_builder, targets, "0.5");
        REQUIRE(report.added == 1U);
        REQUIRE(report.kept_value == 2U);
    }
    SECTION("from a file") {
        const GenerationReport report =
            add_generated(*model, Origin::etms_reader, targets, "0.5");
        REQUIRE(report.added == 2U);
        REQUIRE(report.kept_value == 1U);
        REQUIRE_FALSE(model->formulas().contains("C2"));
    }
}

TEST_CASE("a generated formula goes on a node value nobody gave",
          "[nodes][sources][formulas]") {
    auto model = std::make_shared<ThermalMathematicalModel>("given");
    Node node(1);
    node.set_C(2.0);
    model->add_node(node);
    const GenerationReport report = add_generated(
        *model, Origin::radiative,
        {Entity::qs(model->network(), 1), capacity(*model, 1)}, "1.0");
    REQUIRE(report.added == 1U);
    REQUIRE(report.kept_value == 1U);
    REQUIRE(model->formulas().contains("QS1"));
}

TEST_CASE("a model copy counts its node formulas again",
          "[nodes][sources][formulas]") {
    const Model model = make_built_model();
    REQUIRE(add_generated(*model, Origin::conduction_builder,
                          {capacity(*model, 1)}, "2.0")
                .added == 1U);
    const auto copy = model->copy();
    REQUIRE(copy->nodes().set_C(1, 6.0));
    REQUIRE_FALSE(copy->formulas().contains("C1"));
    REQUIRE(model->formulas().contains("C1"));
}
