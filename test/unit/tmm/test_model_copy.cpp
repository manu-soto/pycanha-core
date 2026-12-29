#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_group.hpp"
#include "pycanha-core/gmm/scene/geometry_group_cutted.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

using pycanha::NodeNum;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;
using pycanha::ThermalModel;
using pycanha::gmm::Geometry;
using pycanha::gmm::GeometryGroup;
using pycanha::gmm::GeometryGroupCutted;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::OpticalMaterial;
using pycanha::gmm::ThermalMesh;

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

// ROOT nodes 1, 2 and the boundary node 3, and the same in submodel
// "panel"; couplings 1-2, 2-3 in each, a radiative one between them,
// parameter p = 2 and formula QI1 = p * T2.
struct Model {
    std::shared_ptr<ThermalMathematicalModel> tmm{
        std::make_shared<ThermalMathematicalModel>("original")};
    SubmodelId panel{tmm->add_submodel("panel")};

    Model() {
        for (const SubmodelId submodel : {ROOT_SUBMODEL, panel}) {
            for (const NodeNum number : {NodeNum{1}, NodeNum{2}, NodeNum{3}}) {
                pycanha::Node node(number);
                node.set_T(100.0 + static_cast<double>(number));
                node.set_C(1.0);
                node.set_type(number == 3 ? 'B' : 'D');
                tmm->nodes().add_node(node, submodel);
            }
            tmm->conductive_couplings().add_coupling(1, 2, 1.0, submodel,
                                                     submodel);
            tmm->conductive_couplings().add_coupling(2, 3, 2.0, submodel,
                                                     submodel);
        }
        tmm->radiative_couplings().add_coupling(1, 1, 0.5, ROOT_SUBMODEL,
                                                panel);
        tmm->parameters().add_parameter("p", 2.0);
        tmm->formulas().add_formula("QI1", "p * T2");
        tmm->time = 42.0;
    }
};

[[nodiscard]] double p_of(const ThermalMathematicalModel& tmm) {
    return std::get<double>(tmm.parameters().get_parameter("p"));
}

}  // namespace

TEST_CASE("model copy: name, contents and independence", "[tmm][copy]") {
    const Model model;
    const auto copy = model.tmm->copy();
    REQUIRE(copy->name == "original_copy");
    REQUIRE(model.tmm->copy("other")->name == "other");
    REQUIRE(copy->time == 42.0);

    auto& nodes = copy->nodes();
    REQUIRE(nodes.node_keys() == model.tmm->nodes().node_keys());
    REQUIRE(nodes.submodel_id("panel") == model.panel);
    REQUIRE(nodes.get_T(2, model.panel) == 102.0);
    REQUIRE(nodes.get_type(3, model.panel) == 'B');
    REQUIRE(copy->conductive_couplings().get_coupling_value(
                2, 3, model.panel, model.panel) == 2.0);
    REQUIRE(copy->radiative_couplings().get_coupling_value(1, 1, ROOT_SUBMODEL,
                                                           model.panel) == 0.5);
    REQUIRE(p_of(*copy) == 2.0);

    // Changing the copy leaves the original alone, and the other way round.
    nodes.set_T(1, 500.0);
    copy->conductive_couplings().set_coupling_value(1, 2, 9.0);
    copy->parameters().set_parameter("p", 7.0);
    pycanha::Node extra(4);
    copy->nodes().add_node(extra);
    copy->add_submodel("radiator");
    copy->rename_submodel(model.panel, "wall");
    REQUIRE(model.tmm->nodes().get_T(1) == 101.0);
    REQUIRE(model.tmm->conductive_couplings().get_coupling_value(1, 2) == 1.0);
    REQUIRE(p_of(*model.tmm) == 2.0);
    REQUIRE_FALSE(model.tmm->nodes().is_node(4));
    REQUIRE_FALSE(model.tmm->submodel_id("radiator").has_value());
    REQUIRE(model.tmm->submodel_name(model.panel) == "panel");
    model.tmm->nodes().set_T(2, 300.0);
    REQUIRE(nodes.get_T(2) == 102.0);
}

TEST_CASE("model copy: one-way couplings and the Stefan-Boltzmann constant",
          "[tmm][copy]") {
    const Model model;
    model.tmm->add_one_way_coupling(1, 2, 0.25);
    model.tmm->add_one_way_coupling(2, 1, 0.75);
    model.tmm->set_stefan_boltzmann(5.6e-8);
    const auto copy = model.tmm->copy();
    REQUIRE(copy->one_way_couplings().get_coupling_value(1, 2) == 0.25);
    REQUIRE(copy->one_way_couplings().get_coupling_value(2, 1) == 0.75);
    REQUIRE(copy->stefan_boltzmann() == 5.6e-8);

    // Changing the copy leaves the original alone.
    copy->one_way_couplings().set_coupling_value(1, 2, 9.0);
    copy->set_stefan_boltzmann(6.0e-8);
    REQUIRE(model.tmm->one_way_couplings().get_coupling_value(1, 2) == 0.25);
    REQUIRE(model.tmm->stefan_boltzmann() == 5.6e-8);
}

TEST_CASE("model copy: heater definitions", "[tmm][copy]") {
    const Model model;
    pycanha::ThermostatHeater heater;
    heater.nodes.sensors = {NodeNum{1}};
    heater.nodes.loads = {NodeNum{2}};
    heater.on_temperature = 280.0;
    heater.off_temperature = 290.0;
    heater.power = 5.0;
    model.tmm->heaters().define("h", heater);
    model.tmm->heaters().active = false;
    const auto copy = model.tmm->copy();
    REQUIRE(copy->heaters().names() == std::vector<std::string>{"h"});
    const auto* copied = copy->heaters().find_thermostat("h");
    REQUIRE(copied != nullptr);
    REQUIRE(copied->power == 5.0);
    REQUIRE_FALSE(copy->heaters().active);

    // Removing the copy's heater leaves the original's.
    REQUIRE(copy->heaters().remove("h"));
    REQUIRE(model.tmm->heaters().contains("h"));
}

TEST_CASE("model copy: formulas run on the copy", "[tmm][copy]") {
    const Model model;
    const auto copy = model.tmm->copy();
    copy->parameters().set_parameter("p", 3.0);
    copy->formulas().apply_formulas();
    REQUIRE(copy->nodes().get_qi(1) == 3.0 * 102.0);
    REQUIRE(model.tmm->nodes().get_qi(1) == 0.0);
    model.tmm->formulas().apply_formulas();
    REQUIRE(model.tmm->nodes().get_qi(1) == 2.0 * 102.0);

    // A formula added to the copy is not in the original.
    copy->formulas().add_formula("QI2", "p");
    REQUIRE(copy->formulas().size() == 2U);
    REQUIRE(model.tmm->formulas().size() == 1U);
}

TEST_CASE("model copy: callable formulas are left out", "[tmm][copy]") {
    const Model model;
    model.tmm->formulas().add_callable_formula("QI2", [] { return 5.0; });
    model.tmm->formulas().add_formula("QI3", "QI2 + 1");
    const auto copy = model.tmm->copy();
    REQUIRE(copy->formulas().size() == 2U);
    REQUIRE_FALSE(copy->formulas().contains(copy->entity("QI2")));
    REQUIRE(copy->formulas().contains(copy->entity("QI3")));
    copy->formulas().apply_formulas();
    REQUIRE(copy->nodes().get_qi(3) == 1.0);
    REQUIRE(model.tmm->formulas().size() == 3U);
}

TEST_CASE("model copy: thermal data only when asked", "[tmm][copy]") {
    const Model model;
    Eigen::VectorXd x(2);
    x << 0.0, 1.0;
    pycanha::LookupTableVec1D::MatrixType y(2, 1);
    y << 1.0, 2.0;
    model.tmm->thermal_data().tables().add_table(
        "results", pycanha::LookupTableVec1D(x, y));
    REQUIRE(model.tmm->copy()->thermal_data().tables().size() == 0U);
    const auto with_data =
        model.tmm->copy(std::nullopt, /*with_thermal_data=*/true);
    REQUIRE(with_data->thermal_data().tables().has_table("results"));
    with_data->thermal_data().tables().remove_table("results");
    REQUIRE(model.tmm->thermal_data().tables().has_table("results"));
}

TEST_CASE("model copy: both models solve on their own", "[tmm][copy][solver]") {
    const auto solve =
        [](const std::shared_ptr<ThermalMathematicalModel>& tmm) {
            pycanha::solvers::steady::SteadyState solver(tmm);
            pycanha::solvers::Settings settings;
            settings.max_iterations = 20;
            solver.set_settings(settings);
            solver.initialize();
            solver.solve();
            REQUIRE(solver.converged());
        };
    const Model model;
    // A small gain, so the heat of QI1 = p * T2 stays below what node 1
    // conducts away.
    model.tmm->parameters().set_parameter("p", 0.01);
    REQUIRE(model.tmm->nodes().set_qi(1, 10.0, model.panel));
    const auto copy = model.tmm->copy();
    REQUIRE(copy->nodes().set_qi(1, 20.0, model.panel));
    solve(model.tmm);
    const double original = model.tmm->nodes().get_T(1, model.panel);
    solve(copy);
    // More heat in the copy, and its solve leaves the original alone.
    REQUIRE(copy->nodes().get_T(1, model.panel) > original);
    REQUIRE(model.tmm->nodes().get_T(1, model.panel) == original);
}

namespace {

[[nodiscard]] std::shared_ptr<GeometryItem> plate(const std::string& name,
                                                  ThermalMesh mesh) {
    return std::make_shared<GeometryItem>(
        name,
        pycanha::gmm::Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                                {0.0, 1.0, 0.0}),
        std::move(mesh));
}

}  // namespace

TEST_CASE("model copy: the material of a single face is copied too",
          "[tmm][copy]") {
    // Two faces a side: side 1 painted but for a taped second face, whose tape
    // covers side 2.
    ThermalModel model("sat");
    const auto paint = std::make_shared<OpticalMaterial>("white", 0.2, 0.9);
    const auto tape = std::make_shared<OpticalMaterial>("tape", 0.8, 0.3);
    ThermalMesh mesh({0.0, 0.5, 1.0}, {0.0, 1.0});
    mesh.set_side1_optical(paint);
    mesh.set_side2_optical(tape);
    mesh.set_face_optical(1U, 1U, tape);
    model.gmm().add(plate("panel", mesh));

    const auto copy = model.copy();
    const auto& copied = copy->gmm().get_item("panel")->thermal_mesh();
    REQUIRE(copied.num_face_opticals() == 1U);
    const auto& taped = copied.get_face_optical(1U, 1U);
    REQUIRE(taped != tape);
    REQUIRE(taped == copied.get_side2_optical());
    REQUIRE(copied.get_face_optical(0U, 1U) == copied.get_side1_optical());

    // Another tape on the original leaves the copy as it was.
    const double emissivity = taped->emissivity_ir();
    tape->set_emissivity_ir(0.05);
    REQUIRE(taped->emissivity_ir() == emissivity);
}

TEST_CASE("model copy: a thermal model copies its geometry", "[tmm][copy]") {
    // A group "frame" (moved up 2 m) with a panel painted white on both
    // sides, and a plate cut by a cylinder.
    ThermalModel model("sat");
    const auto paint = std::make_shared<OpticalMaterial>("white", 0.2, 0.9);
    ThermalMesh painted;
    painted.set_side1_optical(paint);
    painted.set_side2_optical(paint);
    model.gmm().add(std::make_shared<GeometryGroup>(
        "frame",
        std::vector<std::shared_ptr<Geometry>>{plate("panel", painted)},
        pycanha::gmm::CoordinateTransformation::from_translation(
            {0.0, 0.0, 2.0})));
    model.gmm().add(std::make_shared<GeometryGroupCutted>(
        "cut", std::vector<std::shared_ptr<Geometry>>{plate("target", painted)},
        std::vector<std::shared_ptr<GeometryItem>>{
            std::make_shared<GeometryItem>(
                "hole",
                pycanha::gmm::Cylinder({0.5, 0.5, -1.0}, {0.5, 0.5, 1.0},
                                       {0.8, 0.5, -1.0}, 0.3, 0.0,
                                       2.0 * std::numbers::pi),
                ThermalMesh{})}));
    pycanha::Node node(1);
    model.tmm().nodes().add_node(node);

    const auto copy = model.copy();
    REQUIRE(copy->name() == "sat_copy");
    REQUIRE(model.copy("other")->name() == "other");
    REQUIRE(copy->tmm().nodes().is_node(1));

    // The same scene, made of new objects.
    const auto panel = copy->gmm().get_item("panel");
    REQUIRE(panel != model.gmm().get_item("panel"));
    REQUIRE(copy->gmm().get_group("frame")->transform().translation().z() ==
            2.0);
    const auto cut = copy->gmm().get_cut_group("cut");
    REQUIRE(cut->cutters().size() == 1U);
    REQUIRE(cut->cutters()[0] == copy->gmm().get_item("hole"));
    REQUIRE(copy->gmm().get_item("target") != model.gmm().get_item("target"));
    const auto original_table = model.gmm().material_table();
    const auto copied_table = copy->gmm().material_table();
    REQUIRE(copied_table.num_materials() == original_table.num_materials());
    REQUIRE(copied_table.face_material == original_table.face_material);

    // Materials are copied, and still shared between the items of the copy.
    const auto& copied_paint = panel->thermal_mesh().get_side1_optical();
    REQUIRE(copied_paint != paint);
    REQUIRE(copied_paint == panel->thermal_mesh().get_side2_optical());
    REQUIRE(copied_paint ==
            copy->gmm().get_item("target")->thermal_mesh().get_side1_optical());

    // Changing the copy leaves the original alone.
    copy->gmm().remove("panel");
    copy->tmm().nodes().set_T(1, 500.0);
    REQUIRE(model.gmm().contains("panel"));
    REQUIRE(model.tmm().nodes().get_T(1) == 0.0);
}

TEST_CASE("flattened copy: the copy is flat, the original is not",
          "[tmm][copy][flatten]") {
    const Model model;
    const auto keys = model.tmm->nodes().node_keys();
    // The largest number is 3 (one digit), so the panel nodes become 11-13.
    const auto [flat, mapping] = model.tmm->flattened();
    REQUIRE(flat->name == "original_copy");
    REQUIRE(mapping.numbers == std::vector<NodeNum>{11, 12, 13});
    REQUIRE(model.tmm->nodes().node_keys() == keys);
    REQUIRE(model.tmm->nodes().is_node(1, model.panel));
    REQUIRE_FALSE(model.tmm->nodes().is_node(11));

    REQUIRE(flat->nodes().get_T(12) == 102.0);
    REQUIRE(flat->nodes().get_type(13) == 'B');
    REQUIRE(flat->conductive_couplings().get_coupling_value(12, 13) == 2.0);
    REQUIRE(flat->radiative_couplings().get_coupling_value(1, 11) == 0.5);
    flat->formulas().apply_formulas();
    REQUIRE(flat->nodes().get_qi(1) == 2.0 * 102.0);

    // The mapping takes the copy back to the submodels of the original.
    flat->unflatten(mapping);
    REQUIRE(flat->nodes().node_keys() == keys);
}

TEST_CASE("flattened copy: explicit offsets and refusals",
          "[tmm][copy][flatten]") {
    const Model model;
    const auto keys = model.tmm->nodes().node_keys();
    const std::vector<SubmodelId> panel{model.panel};
    const std::vector<NodeNum> offset{100};
    const auto [flat, mapping] =
        model.tmm->flattened(panel, offset, "flat", /*with_thermal_data=*/true);
    REQUIRE(flat->name == "flat");
    REQUIRE(mapping.numbers == std::vector<NodeNum>{101, 102, 103});

    // Node 1 of the panel would land on ROOT node 1: refused, and the
    // original is untouched.
    const std::vector<NodeNum> clash{0};
    REQUIRE_THROWS_AS(model.tmm->flattened(panel, clash),
                      std::invalid_argument);
    REQUIRE(model.tmm->nodes().node_keys() == keys);
}

TEST_CASE("flattened copy: a thermal model keeps its geometry",
          "[tmm][copy][flatten]") {
    ThermalModel model("sat");
    model.gmm().add(plate("panel", ThermalMesh{}));
    const SubmodelId wall = model.tmm().add_submodel("wall");
    pycanha::Node node(1);
    model.tmm().nodes().add_node(node, wall);

    const auto [flat, mapping] = model.flattened();
    REQUIRE(flat->name() == "sat_copy");
    REQUIRE(flat->gmm().contains("panel"));
    REQUIRE(mapping.numbers == std::vector<NodeNum>{11});
    REQUIRE(flat->tmm().nodes().is_node(11));
    REQUIRE(model.tmm().nodes().is_node(1, wall));
}

// NOLINTEND(readability-function-cognitive-complexity)
