#include <catch2/catch_test_macros.hpp>
#include <memory>

#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/modelstatus.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace {

using pycanha::ModelStatus;
using pycanha::Node;
using pycanha::ThermalMathematicalModel;

// Nodes 1 and 2 with a coupling, a parameter k and a formula on the load of
// node 1.
std::shared_ptr<ThermalMathematicalModel> make_model() {
    auto model = std::make_shared<ThermalMathematicalModel>("status");
    for (const int number : {1, 2}) {
        Node node(number);
        model->add_node(node);
    }
    model->add_conductive_coupling(1, 2, 1.0);
    model->parameters().add_parameter("k", 2.0);
    model->formulas().add_formula("QI1", "k");
    return model;
}

}  // namespace

TEST_CASE("The status of a model stays while only values change",
          "[tmm][status]") {
    const auto model = make_model();
    const ModelStatus before = model->status();
    model->conductive_couplings().set_coupling_value(1, 2, 3.0);
    REQUIRE(model->nodes().set_T(1, 300.0));
    REQUIRE(model->nodes().set_C(2, 5.0));
    model->parameters().set_parameter("k", 4.0);
    model->formulas().apply_formulas();
    REQUIRE(model->status() == before);
}

TEST_CASE("Each counter of the status moves with its own part",
          "[tmm][status]") {
    const auto model = make_model();
    const ModelStatus before = model->status();
    ModelStatus expected = before;

    model->formulas().add_formula("QI2", "2 * k");
    REQUIRE(model->status().formulas > before.formulas);
    expected.formulas = model->status().formulas;
    REQUIRE(model->status() == expected);

    model->parameters().add_parameter("other", 1.0);
    REQUIRE(model->status().parameters > before.parameters);
    expected.parameters = model->status().parameters;
    REQUIRE(model->status() == expected);

    model->add_radiative_coupling(1, 2, 0.1);
    REQUIRE(model->status().structure.radiative > before.structure.radiative);
    expected.structure = model->status().structure;
    REQUIRE(model->status() == expected);
    REQUIRE(expected.structure.conductive == before.structure.conductive);
    REQUIRE(model->status().structure == model->structure_versions());
}

TEST_CASE("The status does not go back when a change is undone",
          "[tmm][status]") {
    const auto model = make_model();
    const ModelStatus before = model->status();
    model->formulas().add_formula("QI2", "2 * k");
    REQUIRE(model->formulas().remove_formula("QI2"));
    REQUIRE(model->status().formulas > before.formulas);
}
