#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/links.hpp"
#include "pycanha-core/conduction/model_parts.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/cutting/cutter.hpp"
#include "pycanha-core/gmm/edge_interface.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/lumped_solid.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/non_geometric_node.hpp"
#include "pycanha-core/gmm/primitives/cube.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_group_cutted.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

using pycanha::NodeNum;
using pycanha::Point3D;
using pycanha::ThermalModel;
using pycanha::conduction::DiagnosticCode;
using pycanha::conduction::lumped_solid_links;
using pycanha::conduction::SolidLink;
using pycanha::conduction::TmmBuildOptions;
using pycanha::conduction::TmmBuildReport;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::CoordinateTransformation;
using pycanha::gmm::Cube;
using pycanha::gmm::CutSense;
using pycanha::gmm::Cylinder;
using pycanha::gmm::EdgeInterface;
using pycanha::gmm::GeometryGroupCutted;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::LumpedSolid;
using pycanha::gmm::NonGeometricNode;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;
using pycanha::gmm::ThroughThickness;

constexpr double pi = std::numbers::pi;

[[nodiscard]] std::shared_ptr<BulkMaterial> bulk(double conductivity) {
    return std::make_shared<BulkMaterial>("bulk", 2.0, conductivity, 3.0);
}

// A unit plate whose two sides carry nodes 1 and 2, thickness 0.1 and 0.2
// over conductivities 2 and 5: A / (t1/k1 + t2/k2) = 1 / 0.09.
[[nodiscard]] ThermalMesh two_sides(ThroughThickness mode) {
    ThermalMesh mesh;
    mesh.set_side1_material(bulk(2.0));
    mesh.set_side2_material(bulk(5.0));
    mesh.set_side1_thick(0.1);
    mesh.set_side2_thick(0.2);
    mesh.set_node1_start(1);
    mesh.set_node2_start(2);
    mesh.set_through_thickness(mode);
    return mesh;
}

[[nodiscard]] std::shared_ptr<GeometryItem> plate(
    const std::string& name, ThermalMesh mesh,
    CoordinateTransformation transform = {}) {
    return std::make_shared<GeometryItem>(
        name, Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        std::move(mesh), std::move(transform));
}

[[nodiscard]] double conductance(ThermalModel& model, NodeNum first,
                                 NodeNum second) {
    return model.tmm().conductive_couplings().get_coupling_value(first, second);
}

[[nodiscard]] pycanha::Index conductor_count(ThermalModel& model) {
    return model.tmm()
        .conductive_couplings()
        .matrices()
        .get_num_total_couplings();
}

[[nodiscard]] bool has_code(const TmmBuildReport& report, DiagnosticCode code) {
    return std::ranges::any_of(report.diagnostics, [code](const auto& entry) {
        return entry.code == code;
    });
}

// A two-point table, linear between, held outside.
[[nodiscard]] pycanha::LookupTable1D table(double x_0, double x_1, double y_0,
                                           double y_1) {
    return {Eigen::Vector2d(x_0, x_1), Eigen::Vector2d(y_0, y_1)};
}

}  // namespace

// --- Through the thickness ---------------------------------------------------

TEST_CASE("through thickness: the default joins two conducting sides only",
          "[conduction][through]") {
    ThermalModel model("default");
    ThermalMesh mesh = two_sides(ThroughThickness::ConductiveSides);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    model.gmm().add(plate("plate", std::move(mesh)));
    static_cast<void>(model.build_tmm_from_gmm());
    REQUIRE(model.tmm().nodes().get_num_nodes() == 2);
    REQUIRE(conductor_count(model) == 0);
}

TEST_CASE("through thickness: bulk joins the sides even when one only radiates",
          "[conduction][through]") {
    ThermalModel model("bulk");
    ThermalMesh mesh = two_sides(ThroughThickness::Bulk);
    mesh.set_conductive_active_side(ActiveSide::None);
    model.gmm().add(plate("plate", std::move(mesh)));
    static_cast<void>(model.build_tmm_from_gmm());
    REQUIRE(conductance(model, 1, 2) == Catch::Approx(1.0 / 0.09));
}

TEST_CASE("through thickness: none gives no conductor",
          "[conduction][through]") {
    ThermalModel model("none");
    model.gmm().add(plate("plate", two_sides(ThroughThickness::None)));
    static_cast<void>(model.build_tmm_from_gmm());
    REQUIRE(model.tmm().nodes().get_num_nodes() == 2);
    REQUIRE(conductor_count(model) == 0);
}

TEST_CASE("through thickness: effective gives a conductor and a radiative one",
          "[conduction][through]") {
    ThermalModel model("effective");
    ThermalMesh mesh = two_sides(ThroughThickness::Effective);
    mesh.set_through_conductance(0.04);
    mesh.set_through_emittance(0.03);
    mesh.set_conductive_active_side(ActiveSide::None);
    model.gmm().add(plate("plate", std::move(mesh)));
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(conductance(model, 1, 2) == Catch::Approx(0.04));
    REQUIRE(model.tmm().radiative_couplings().get_coupling_value(1, 2) ==
            Catch::Approx(0.03));
    REQUIRE(report.radiative_conductors_created == 1U);
}

TEST_CASE(
    "through thickness: a cut keeps its share whether the sides conduct "
    "or not",
    "[conduction][through]") {
    // The box keeps x in [0, 0.375] of the unit plate.
    const auto cut_value = [](ThroughThickness mode, bool radiative) {
        ThermalModel model("cut");
        ThermalMesh mesh = two_sides(mode);
        mesh.set_through_conductance(0.04);
        mesh.set_through_emittance(0.03);
        mesh.set_conductive_active_side(ActiveSide::None);
        model.gmm().add(std::make_shared<GeometryGroupCutted>(
            "cut",
            std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{
                plate("target", std::move(mesh))},
            std::vector<std::shared_ptr<GeometryItem>>{
                std::make_shared<GeometryItem>(
                    "trim", Cube({-0.3125, 0.5, 0.0}, {1.375, 2.0, 2.0}),
                    ThermalMesh{})},
            CoordinateTransformation{},
            std::vector<CutSense>{CutSense::KeepInside}));
        static_cast<void>(model.build_tmm_from_gmm());
        return radiative
                   ? model.tmm().radiative_couplings().get_coupling_value(1, 2)
                   : conductance(model, 1, 2);
    };
    REQUIRE(cut_value(ThroughThickness::Bulk, false) ==
            Catch::Approx(0.375 / 0.09).epsilon(1e-6));
    REQUIRE(cut_value(ThroughThickness::Effective, false) ==
            Catch::Approx(0.375 * 0.04).epsilon(1e-6));
    REQUIRE(cut_value(ThroughThickness::Effective, true) ==
            Catch::Approx(0.375 * 0.03).epsilon(1e-6));
}

TEST_CASE("through thickness: bulk follows the tables of radiative-only sides",
          "[conduction][through]") {
    ThermalModel model("bulk_tables");
    model.gmm().set_temperature_table("k_of_T", table(200.0, 400.0, 2.0, 4.0));
    ThermalMesh mesh = two_sides(ThroughThickness::Bulk);
    mesh.set_conductive_active_side(ActiveSide::None);
    auto side_1 = std::make_shared<BulkMaterial>(*mesh.get_side1_material());
    side_1->set_conductivity_table("k_of_T");
    mesh.set_side1_material(side_1);
    model.gmm().add(plate("plate", std::move(mesh)));
    TmmBuildOptions options;
    options.initial_temperature = 300.0;
    const TmmBuildReport report = model.build_tmm_from_gmm(options);
    REQUIRE(report.conductance_formulas == 1U);
    // k1(300) = 3: 1 / (0.1 / 3 + 0.2 / 5).
    REQUIRE(conductance(model, 1, 2) ==
            Catch::Approx(1.0 / ((0.1 / 3.0) + 0.04)));
    REQUIRE(model.tmm().parameters().has_table("k_of_T"));
}

TEST_CASE("through thickness: the settings are validated",
          "[conduction][through]") {
    ThermalMesh mesh;
    REQUIRE_THROWS_AS(mesh.set_through_conductance(-1.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(mesh.set_through_emittance(std::nan("")),
                      std::invalid_argument);
    REQUIRE(mesh.get_through_thickness() == ThroughThickness::ConductiveSides);
}

// --- Nodes without geometry and temperature tables ---------------------------

TEST_CASE("model parts: a node without geometry is a node with its capacity",
          "[conduction][model_parts]") {
    ThermalModel model("non_geometric");
    model.gmm().add_non_geometric_node(
        NonGeometricNode{.name = "unit",
                         .node_number = 900,
                         .capacitance = 7.0,
                         .position = Point3D{1.0, 2.0, 3.0}});
    model.gmm().add_non_geometric_node(NonGeometricNode{
        .name = "box", .node_number = 901, .volume = 0.5, .bulk = bulk(1.0)});
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.non_geometric_nodes == 2U);
    REQUIRE(model.tmm().nodes().get_C(900) == Catch::Approx(7.0));
    REQUIRE(model.tmm().nodes().get_fy(900) == Catch::Approx(2.0));
    REQUIRE(model.tmm().nodes().get_C(901) == Catch::Approx(0.5 * 2.0 * 3.0));
    REQUIRE(model.tmm().nodes().get_a(900) == 0.0);
}

TEST_CASE(
    "model parts: a node without geometry follows its specific-heat table",
    "[conduction][model_parts]") {
    ThermalModel model("non_geometric_table");
    model.gmm().set_temperature_table("cp_of_T", table(100.0, 300.0, 1.0, 5.0));
    auto material = bulk(1.0);
    material->set_specific_heat_table("cp_of_T");
    model.gmm().add_non_geometric_node(NonGeometricNode{
        .name = "unit", .node_number = 5, .volume = 2.0, .bulk = material});
    TmmBuildOptions options;
    options.initial_temperature = 200.0;
    const TmmBuildReport report = model.build_tmm_from_gmm(options);
    REQUIRE(report.capacity_formulas == 1U);
    // mass 4 kg, cp(200) = 3.
    REQUIRE(model.tmm().nodes().get_C(5) == Catch::Approx(12.0));
}

TEST_CASE("model parts: a node number taken twice refuses the build",
          "[conduction][model_parts]") {
    ThermalModel model("clash");
    ThermalMesh mesh;
    mesh.set_side1_material(bulk(1.0));
    mesh.set_side1_thick(0.1);
    mesh.set_node1_start(3);
    mesh.set_radiative_active_side(ActiveSide::Side1);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    model.gmm().add(plate("plate", std::move(mesh)));
    model.gmm().set_temperature_table("unused", table(0.0, 1.0, 1.0, 1.0));
    model.gmm().add_non_geometric_node(
        NonGeometricNode{.name = "unit", .node_number = 3, .capacitance = 1.0});
    REQUIRE_THROWS_AS(model.build_tmm_from_gmm(), std::invalid_argument);
    REQUIRE(model.tmm().nodes().get_num_nodes() == 0);
    REQUIRE_FALSE(model.tmm().parameters().has_table("unused"));
}

TEST_CASE("model parts: the gmm's tables do not replace the parameters' own",
          "[conduction][model_parts]") {
    ThermalModel model("tables");
    model.tmm().parameters().add_table("k", table(0.0, 1.0, 9.0, 9.0));
    model.gmm().set_temperature_table("k", table(0.0, 1.0, 1.0, 1.0));
    model.gmm().set_temperature_table("cp", table(0.0, 1.0, 2.0, 2.0));
    static_cast<void>(model.build_tmm_from_gmm());
    REQUIRE(model.tmm().parameters().table("k").lookup_table()(0.5) ==
            Catch::Approx(9.0));
    REQUIRE(model.tmm().parameters().has_table("cp"));
}

TEST_CASE("model parts: the names of what the gmm holds are unique",
          "[conduction][model_parts]") {
    ThermalModel model("named");
    auto material = bulk(1.0);
    model.gmm().add_non_geometric_node(NonGeometricNode{
        .name = "unit", .node_number = 1, .volume = 1.0, .bulk = material});
    REQUIRE_THROWS_AS(model.gmm().add_non_geometric_node(
                          NonGeometricNode{.name = "unit", .node_number = 2}),
                      std::invalid_argument);
    REQUIRE(model.gmm().remove_non_geometric_node("unit"));
    REQUIRE_FALSE(model.gmm().remove_non_geometric_node("unit"));
}

TEST_CASE("model parts: a copy keeps everything the gmm holds beside its scene",
          "[conduction][model_parts]") {
    ThermalModel model("copied");
    auto material = bulk(1.0);
    model.gmm().add_non_geometric_node(NonGeometricNode{
        .name = "unit", .node_number = 1, .volume = 1.0, .bulk = material});
    model.gmm().add_lumped_solid(LumpedSolid::box(
        "block", {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0}, {1U, 1U, 1U}, 100, 1, material));
    model.gmm().add_edge_interface(
        EdgeInterface{.name = "joint", .first = "a", .second = "b"});
    model.gmm().set_temperature_table("k", table(0.0, 1.0, 1.0, 1.0));

    const auto copy = model.copy(std::string("named_copy"));
    const auto& gmm = copy->gmm();
    REQUIRE(gmm.non_geometric_nodes().size() == 1U);
    REQUIRE(gmm.lumped_solids().size() == 1U);
    REQUIRE(gmm.edge_interfaces().size() == 1U);
    REQUIRE(gmm.temperature_tables().size() == 1U);
    // The copy's solid and node share one copied material.
    REQUIRE(gmm.lumped_solids()[0].bulk() == gmm.non_geometric_nodes()[0].bulk);
    REQUIRE(gmm.lumped_solids()[0].bulk() != material);
}

// --- Edge interfaces ---------------------------------------------------------

namespace {

// A plate of cells along x, conducting on side 1 only, thickness 0.1, with
// its nodes from `start`.
[[nodiscard]] ThermalMesh strip(std::vector<double> dir1,
                                std::vector<double> dir2, NodeNum start,
                                double conductivity) {
    ThermalMesh mesh(std::move(dir1), std::move(dir2));
    mesh.set_side1_material(bulk(conductivity));
    mesh.set_side1_thick(0.1);
    mesh.set_node1_start(start);
    mesh.set_node1_step(1);
    mesh.set_radiative_active_side(ActiveSide::Side1);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    return mesh;
}

}  // namespace

TEST_CASE("edge interface: two plates joined along their shared edge",
          "[conduction][interface]") {
    ThermalModel model("joint");
    // Plate a over x in [0, 1], y in [0, 1], one cell; plate b, of two
    // cells along y, folded up along a's edge x = 1.
    model.gmm().add(plate("a", strip({0.0, 1.0}, {0.0, 1.0}, 1, 2.0)));
    model.gmm().add(std::make_shared<GeometryItem>(
        "b", Rectangle({1.0, 0.0, 0.0}, {1.0, 0.0, 0.5}, {1.0, 1.0, 0.0}),
        strip({0.0, 1.0}, {0.0, 0.5, 1.0}, 10, 4.0)));
    model.gmm().add_edge_interface(EdgeInterface{.name = "fold",
                                                 .first = "a",
                                                 .second = "b",
                                                 .start = {1.0, 0.0, 0.0},
                                                 .end = {1.0, 1.0, 0.0}});
    // Each of b's cells shares half of a's edge: both pairs join, a's half
    // its far field to that half, b's to its whole edge (cell_far_field;
    // the value of the independent Python solve of the same grids).
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.interface_conductors == 2U);
    REQUIRE_FALSE(has_code(report, DiagnosticCode::PartialEdgeInterface));
    REQUIRE(conductance(model, 1, 10) ==
            Catch::Approx(0.20691973346694392).epsilon(1e-9));
    REQUIRE(conductance(model, 1, 11) ==
            Catch::Approx(0.20691973346694392).epsilon(1e-9));

    // b of one cell along the edge: the whole edge on both sides.
    ThermalModel whole("joint_whole");
    whole.gmm().add(plate("a", strip({0.0, 1.0}, {0.0, 1.0}, 1, 2.0)));
    whole.gmm().add(std::make_shared<GeometryItem>(
        "b", Rectangle({1.0, 0.0, 0.0}, {1.0, 0.0, 0.5}, {1.0, 1.0, 0.0}),
        strip({0.0, 1.0}, {0.0, 1.0}, 10, 4.0)));
    whole.gmm().add_edge_interface(EdgeInterface{.name = "fold",
                                                 .first = "a",
                                                 .second = "b",
                                                 .start = {1.0, 0.0, 0.0},
                                                 .end = {1.0, 1.0, 0.0}});
    const TmmBuildReport joined = whole.build_tmm_from_gmm();
    REQUIRE(joined.interface_conductors == 1U);
    // Halves k t w / (d / 2): 2 * 0.1 * 1 / 0.5 and 4 * 0.1 * 1 / 0.25.
    REQUIRE(conductance(whole, 1, 10) ==
            Catch::Approx(1.0 / ((1.0 / 0.4) + (1.0 / 1.6))));
}

namespace {

[[nodiscard]] EdgeInterface seam_at(std::string name, std::string first,
                                    std::string second, double x) {
    return {.name = std::move(name),
            .first = std::move(first),
            .second = std::move(second),
            .start = {x, 0.0, 0.0},
            .end = {x, 1.0, 0.0}};
}

// A unit square of conductivity 1 from x, one cell along x, and those `dir2`
// gives along y, with its nodes from `start`.
[[nodiscard]] std::shared_ptr<GeometryItem> square_from(
    const std::string& name, double x, NodeNum start,
    std::vector<double> dir2 = {0.0, 1.0}) {
    return std::make_shared<GeometryItem>(
        name, Rectangle({x, 0.0, 0.0}, {x + 1.0, 0.0, 0.0}, {x, 1.0, 0.0}),
        strip({0.0, 1.0}, std::move(dir2), start, 1.0));
}

// The items without what a box of `size` round `centre` takes.
[[nodiscard]] std::shared_ptr<GeometryGroupCutted> without_box(
    std::vector<std::shared_ptr<pycanha::gmm::Geometry>> items,
    const Point3D& centre, const Point3D& size) {
    return std::make_shared<GeometryGroupCutted>(
        "cut", std::move(items),
        std::vector{std::make_shared<GeometryItem>("box", Cube(centre, size),
                                                   ThermalMesh{})});
}

// Two unit squares in a row, nodes 1 and 2, joined at x = 1, without what a
// box takes of both.
[[nodiscard]] double squares_joined(const Point3D& centre,
                                    const Point3D& size) {
    ThermalModel model("squares");
    model.gmm().add(without_box(
        {square_from("a", 0.0, 1), square_from("b", 1.0, 2)}, centre, size));
    model.gmm().add_edge_interface(seam_at("seam", "a", "b", 1.0));
    static_cast<void>(model.build_tmm_from_gmm());
    return conductance(model, 1, 2);
}

}  // namespace

TEST_CASE("edge interface: what a cut takes of an item does not conduct",
          "[conduction][interface]") {
    // k t = 0.1 and 1 m between the squares' references: 0.1 W/K whole.
    const double whole = 0.1;
    // A box beside them, or touching them, takes nothing.
    REQUIRE(squares_joined({1.0, 5.0, 0.0}, {3.0, 1.0, 1.0}) ==
            Catch::Approx(whole).epsilon(1e-12));
    REQUIRE(squares_joined({1.0, 1.5, 0.0}, {3.0, 1.0, 1.0}) ==
            Catch::Approx(whole).epsilon(1e-12));
    // The half y > 0.5 of both taken away: a strip half as wide.
    REQUIRE(squares_joined({1.0, 1.0, 0.0}, {3.0, 1.0, 1.0}) ==
            Catch::Approx(0.5 * whole).epsilon(2e-3));
    // Only of the second: the strip's half and the first square's to half its
    // edge, more than a strip and less than a whole square.
    const double one_side = squares_joined({1.55, 1.0, 0.0}, {1.1, 1.0, 1.0});
    REQUIRE(one_side > 0.52 * whole);
    REQUIRE(one_side < 0.75 * whole);
    // A small hole away from the edge and a small notch on it change little:
    // the pieces of an edge are held together, not joined one by one.
    REQUIRE(squares_joined({0.5, 0.5, 0.0}, {0.1, 0.1, 1.0}) ==
            Catch::Approx(whole).epsilon(0.05));
    const double notched = squares_joined({1.0, 0.5, 0.0}, {0.1, 0.1, 1.0});
    REQUIRE(notched < whole);
    REQUIRE(notched > 0.9 * whole);
    // A cut all along the joined edge leaves nothing to join.
    REQUIRE(squares_joined({1.0, 0.5, 0.0}, {0.2, 3.0, 1.0}) == 0.0);
}

TEST_CASE("edge interface: a cell cut away whole joins nothing",
          "[conduction][interface]") {
    // Three squares of two cells in a row, the middle one cut away: before,
    // its nodes were made by the joints and carried heat across the gap.
    ThermalModel model("gap");
    const std::vector<double> halves{0.0, 0.5, 1.0};
    model.gmm().add(square_from("a", 0.0, 1, halves));
    model.gmm().add(without_box({square_from("b", 1.0, 11, halves)},
                                {1.5, 0.5, 0.0}, {1.2, 2.0, 1.0}));
    model.gmm().add(square_from("c", 2.0, 21, halves));
    model.gmm().add_edge_interface(seam_at("ab", "a", "b", 1.0));
    model.gmm().add_edge_interface(seam_at("bc", "b", "c", 2.0));
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.interface_conductors == 0U);
    REQUIRE(has_code(report, DiagnosticCode::UnjoinedInterface));
    REQUIRE_FALSE(model.tmm().nodes().is_node(11));
    REQUIRE_FALSE(model.tmm().nodes().is_node(12));

    // One of its two cells: the other is joined as before.
    ThermalModel half("half_gap");
    half.gmm().add(square_from("a", 0.0, 1, halves));
    half.gmm().add(without_box({square_from("b", 1.0, 11, halves)},
                               {1.5, 1.0, 0.0}, {1.2, 1.0, 1.0}));
    half.gmm().add_edge_interface(seam_at("ab", "a", "b", 1.0));
    REQUIRE(half.build_tmm_from_gmm().interface_conductors == 1U);
    REQUIRE(conductance(half, 1, 11) == Catch::Approx(0.05).epsilon(1e-9));
}

TEST_CASE("edge interface: a cut curved cell joins what is left of its edge",
          "[conduction][interface]") {
    // The quarter cylinder and the plate of the next test, without z > 0.5:
    // both halves are half of theirs.
    const auto joined = [](bool cut) {
        ThermalModel model("cylinder_cut");
        std::vector<std::shared_ptr<pycanha::gmm::Geometry>> items{
            std::make_shared<GeometryItem>(
                "shell",
                Cylinder({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, 1.0,
                         0.0, 0.5 * pi),
                strip({0.0, 1.0}, {0.0, 1.0}, 1, 1.0)),
            std::make_shared<GeometryItem>(
                "plate",
                Rectangle({1.0, -1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, -1.0, 1.0}),
                strip({0.0, 1.0}, {0.0, 1.0}, 2, 1.0))};
        model.gmm().add(without_box(
            std::move(items), {0.0, 0.0, cut ? 1.5 : 5.0}, {4.0, 4.0, 2.0}));
        model.gmm().add_edge_interface(EdgeInterface{.name = "seam",
                                                     .first = "shell",
                                                     .second = "plate",
                                                     .start = {1.0, 0.0, 0.0},
                                                     .end = {1.0, 0.0, 1.0}});
        const TmmBuildReport report = model.build_tmm_from_gmm();
        REQUIRE_FALSE(has_code(report, DiagnosticCode::PartialEdgeInterface));
        return conductance(model, 1, 2);
    };
    REQUIRE(joined(true) == Catch::Approx(0.5 * joined(false)).epsilon(5e-3));
}

TEST_CASE("edge interface: an item that is not in the model joins nothing",
          "[conduction][interface]") {
    ThermalModel model("missing");
    model.gmm().add(plate("a", strip({0.0, 1.0}, {0.0, 1.0}, 1, 2.0)));
    model.gmm().add_edge_interface(EdgeInterface{.name = "joint",
                                                 .first = "a",
                                                 .second = "ghost",
                                                 .start = {1.0, 0.0, 0.0},
                                                 .end = {1.0, 1.0, 0.0}});
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(has_code(report, DiagnosticCode::UnjoinedInterface));
    REQUIRE(conductor_count(model) == 0);
}

TEST_CASE("edge interface: the strips a cut leaves of a cell join on their own",
          "[conduction][interface]") {
    // A slot along both squares parts the one cell of the first into two
    // strips of 0.45, each before one of the two cells of the second.
    ThermalModel model("strips");
    model.gmm().add(without_box(
        {square_from("a", 0.0, 1), square_from("b", 1.0, 11, {0.0, 0.5, 1.0})},
        {1.0, 0.5, 0.0}, {3.0, 0.1, 1.0}));
    model.gmm().add_edge_interface(seam_at("seam", "a", "b", 1.0));
    REQUIRE(model.build_tmm_from_gmm().interface_conductors == 2U);
    REQUIRE(conductance(model, 1, 11) == Catch::Approx(0.045).epsilon(5e-3));
    REQUIRE(conductance(model, 1, 12) == Catch::Approx(0.045).epsilon(5e-3));
}

TEST_CASE("edge interface: a curved cell joins part of its edge",
          "[conduction][interface]") {
    // A quarter of a cylinder and the plate it unrolls to, both whole, joined
    // to a square that a box, or its own length, keeps from part of the edge.
    struct Taken {
        double centre;
        double height;
        double length;
    };
    const Taken taken = GENERATE(
        Taken{.centre = 1.0, .height = 1.0, .length = 1.0},   // the upper half
        Taken{.centre = 0.5, .height = 0.02, .length = 1.0},  // a notch
        Taken{.centre = 5.0, .height = 1.0, .length = 0.6});  // a short plate
    CAPTURE(taken.centre, taken.height, taken.length);
    const auto joined = [&taken](bool curved) {
        ThermalModel model("part_of_edge");
        const auto mesh = strip({0.0, 1.0}, {0.0, 1.0}, 1, 1.0);
        model.gmm().add(
            curved ? std::make_shared<GeometryItem>(
                         "first",
                         Cylinder({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0},
                                  {1.0, 0.0, 0.0}, 1.0, 0.0, 0.5 * pi),
                         mesh)
                   : std::make_shared<GeometryItem>(
                         "first",
                         Rectangle({1.0, 0.0, 0.0}, {1.0, 0.5 * pi, 0.0},
                                   {1.0, 0.0, 1.0}),
                         mesh));
        const double depth = taken.height < 0.1 ? 0.02 : 1.1;
        model.gmm().add(without_box(
            {std::make_shared<GeometryItem>(
                "plate",
                Rectangle({1.0, -1.0, 0.0}, {1.0, 0.0, 0.0},
                          {1.0, -1.0, taken.length}),
                strip({0.0, 1.0}, {0.0, 1.0}, 2, 1.0))},
            {1.0, -0.5 * depth, taken.centre}, {1.0, depth, taken.height}));
        model.gmm().add_edge_interface(EdgeInterface{.name = "seam",
                                                     .first = "first",
                                                     .second = "plate",
                                                     .start = {1.0, 0.0, 0.0},
                                                     .end = {1.0, 0.0, 1.0}});
        REQUIRE(model.build_tmm_from_gmm().interface_conductors == 1U);
        return conductance(model, 1, 2);
    };
    const double flat = joined(false);
    REQUIRE(flat > 0.03);
    REQUIRE(joined(true) == Catch::Approx(flat).epsilon(2e-3));
}

TEST_CASE("edge interface: a cylinder's straight edge joins a plate",
          "[conduction][interface]") {
    ThermalModel model("cylinder_joint");
    // A quarter cylinder of radius 1 about z, height 1, its edge at angle 0
    // along x = 1, y = 0; the plate y in [-1, 0] meets it there.
    model.gmm().add(std::make_shared<GeometryItem>(
        "shell",
        Cylinder({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, 1.0, 0.0,
                 0.5 * pi),
        strip({0.0, 1.0}, {0.0, 1.0}, 1, 1.0)));
    model.gmm().add(std::make_shared<GeometryItem>(
        "plate", Rectangle({1.0, -1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, -1.0, 1.0}),
        strip({0.0, 1.0}, {0.0, 1.0}, 2, 1.0)));
    model.gmm().add_edge_interface(EdgeInterface{.name = "seam",
                                                 .first = "shell",
                                                 .second = "plate",
                                                 .start = {1.0, 0.0, 0.0},
                                                 .end = {1.0, 0.0, 1.0}});
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.interface_conductors == 1U);
    // The shell's half: t L / (R (pi / 2) / 2); the plate's: t L / (1 / 2).
    const double shell = 0.1 / (0.25 * pi);
    const double flat = 0.1 / 0.5;
    REQUIRE(conductance(model, 1, 2) ==
            Catch::Approx(1.0 / ((1.0 / shell) + (1.0 / flat))));
}

namespace {

// A one-cell plate conducting on both sides, conductivity 2, with nodes
// `side1` and `side2` and thicknesses `thick1` and `thick2`.
[[nodiscard]] ThermalMesh two_sided(NodeNum side1, NodeNum side2, double thick1,
                                    double thick2) {
    ThermalMesh mesh({0.0, 1.0}, {0.0, 1.0});
    mesh.set_side1_material(bulk(2.0));
    mesh.set_side2_material(bulk(2.0));
    mesh.set_side1_thick(thick1);
    mesh.set_side2_thick(thick2);
    mesh.set_node1_start(side1);
    mesh.set_node1_step(1);
    mesh.set_node2_start(side2);
    mesh.set_node2_step(1);
    mesh.set_radiative_active_side(ActiveSide::Both);
    mesh.set_conductive_active_side(ActiveSide::Both);
    return mesh;
}

// Plate a, a node on each side (1 above, 101 below; 0.1 and 0.01 thick),
// joined along x = 1 to item b over x in [1, 2].
[[nodiscard]] std::unique_ptr<ThermalModel> sides_joined(
    const Rectangle& second, ThermalMesh mesh) {
    auto model = std::make_unique<ThermalModel>("sides");
    model->gmm().add(plate("a", two_sided(1, 101, 0.1, 0.01)));
    model->gmm().add(
        std::make_shared<GeometryItem>("b", second, std::move(mesh)));
    model->gmm().add_edge_interface(EdgeInterface{.name = "seam",
                                                  .first = "a",
                                                  .second = "b",
                                                  .start = {1.0, 0.0, 0.0},
                                                  .end = {1.0, 1.0, 0.0}});
    return model;
}

[[nodiscard]] double in_series(double first, double second) {
    return 1.0 / ((1.0 / first) + (1.0 / second));
}

}  // namespace

TEST_CASE("edge interface: each side of a cell with two nodes joins on its own",
          "[conduction][interface]") {
    // Halves k t L / (d / 2) = 2 t / 0.5: 0.4 for t = 0.1, 0.04 for 0.01.
    SECTION("face to face along one continuous sheet") {
        auto model = sides_joined(
            Rectangle({1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {1.0, 1.0, 0.0}),
            two_sided(2, 102, 0.1, 0.01));
        const TmmBuildReport report = model->build_tmm_from_gmm();
        REQUIRE(report.interface_conductors == 2U);
        REQUIRE_FALSE(has_code(report, DiagnosticCode::UnjoinedInterface));
        REQUIRE(conductance(*model, 1, 2) ==
                Catch::Approx(in_series(0.4, 0.4)));
        REQUIRE(conductance(*model, 101, 102) ==
                Catch::Approx(in_series(0.04, 0.04)));
        REQUIRE(conductor_count(*model) == 4);  // and the two through a, b
    }
    SECTION("a plate turned over meets a's side 1 with its side 2") {
        auto model = sides_joined(
            Rectangle({1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, {2.0, 0.0, 0.0}),
            two_sided(2, 102, 0.1, 0.01));
        const TmmBuildReport report = model->build_tmm_from_gmm();
        REQUIRE(report.interface_conductors == 2U);
        REQUIRE(conductance(*model, 1, 102) ==
                Catch::Approx(in_series(0.4, 0.04)));
        REQUIRE(conductance(*model, 101, 2) ==
                Catch::Approx(in_series(0.04, 0.4)));
        REQUIRE(conductor_count(*model) == 4);
    }
    SECTION("each side to a cell of one node, with all of its thickness") {
        auto model = sides_joined(
            Rectangle({1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {1.0, 1.0, 0.0}),
            two_sided(3, 3, 0.05, 0.05));
        const TmmBuildReport report = model->build_tmm_from_gmm();
        REQUIRE(report.interface_conductors == 2U);
        REQUIRE(conductance(*model, 1, 3) ==
                Catch::Approx(in_series(0.4, 0.4)));
        REQUIRE(conductance(*model, 101, 3) ==
                Catch::Approx(in_series(0.04, 0.4)));
        REQUIRE(conductor_count(*model) == 3);
    }
}

TEST_CASE("edge interface: ends rounded as in a model file still join",
          "[conduction][interface]") {
    // The ends written with six digits fall a few 1e-7 inside the edge.
    ThermalModel model("rounded");
    model.gmm().add(plate("a", strip({0.0, 1.0}, {0.0, 1.0}, 1, 2.0)));
    model.gmm().add(std::make_shared<GeometryItem>(
        "b", Rectangle({1.0, 0.0, 0.0}, {1.0, 0.0, 0.5}, {1.0, 1.0, 0.0}),
        strip({0.0, 1.0}, {0.0, 1.0}, 10, 4.0)));
    model.gmm().add_edge_interface(
        EdgeInterface{.name = "fold",
                      .first = "a",
                      .second = "b",
                      .start = {1.0, 3e-7, 0.0},
                      .end = {1.0, 1.0 - 4e-7, 0.0}});
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.interface_conductors == 1U);
    REQUIRE_FALSE(has_code(report, DiagnosticCode::PartialEdgeInterface));
    REQUIRE_FALSE(has_code(report, DiagnosticCode::UnjoinedInterface));
}

TEST_CASE("edge interface: a cell with nothing across the stretch is reported",
          "[conduction][interface]") {
    ThermalModel model("alone");
    // a has two cells along its edge x = 1; b meets the first one only.
    model.gmm().add(plate("a", strip({0.0, 1.0}, {0.0, 0.5, 1.0}, 1, 2.0)));
    model.gmm().add(std::make_shared<GeometryItem>(
        "b", Rectangle({1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {1.0, 0.5, 0.0}),
        strip({0.0, 1.0}, {0.0, 1.0}, 10, 2.0)));
    model.gmm().add_edge_interface(EdgeInterface{.name = "short",
                                                 .first = "a",
                                                 .second = "b",
                                                 .start = {1.0, 0.0, 0.0},
                                                 .end = {1.0, 1.0, 0.0}});
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.interface_conductors == 1U);
    REQUIRE(has_code(report, DiagnosticCode::UnjoinedInterface));
}

TEST_CASE("edge interface: the cells along a rectangle's edge",
          "[conduction][interface]") {
    const ThermalMesh mesh = strip({0.0, 0.25, 1.0}, {0.0, 1.0}, 1, 1.0);
    const Rectangle shape({0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 1.0, 0.0});
    // Direction 2 at its start: the edge y = 0, two cells along x.
    const auto cells = pycanha::conduction::boundary_edge_cells(
        shape, mesh, 2U, /*at_end=*/false);
    REQUIRE(cells.size() == 2U);
    REQUIRE(cells[0].ends[1].x() == Catch::Approx(0.5));
    // Width over half the depth: 0.5 / 0.5 and 1.5 / 0.5.
    REQUIRE(cells[0].factor == Catch::Approx(1.0));
    REQUIRE(cells[1].factor == Catch::Approx(3.0));
    REQUIRE(pycanha::conduction::boundary_edge_cells(shape, mesh, 1U,
                                                     /*at_end=*/true)
                .size() == 1U);
}

// --- Lumped solids
// ------------------------------------------------------------

namespace {

[[nodiscard]] double link_between(const std::vector<SolidLink>& links,
                                  NodeNum first, NodeNum second) {
    return std::accumulate(
        links.begin(), links.end(), 0.0,
        [first, second](double sum, const SolidLink& link) {
            const bool joins =
                (link.node_a == first && link.node_b == second) ||
                (link.node_a == second && link.node_b == first);
            return joins ? sum + link.factor : sum;
        });
}

// Heat entering through the inner arc of a ring of radii beta and 1, the
// outer arc held: span over the arc's drop below the mean of ln r.
[[nodiscard]] double to_outer(double span, double beta) {
    // The logarithm's term goes to zero with beta; cppcheck does not follow the
    // condition.
    const double drop =
        // cppcheck-suppress invalidFunctionArg
        beta > 0.0 ? beta * beta * std::log(beta) / (1.0 - (beta * beta)) : 0.0;
    return span / (0.5 + drop);
}

[[nodiscard]] double to_inner(double span, double beta) {
    return span / ((-std::log(beta) / (1.0 - (beta * beta))) - 0.5);
}

}  // namespace

TEST_CASE("lumped solid: a box's cells, faces and conductors",
          "[conduction][solid]") {
    const LumpedSolid solid = LumpedSolid::box(
        "block", {0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
        {0.0, 0.0, 0.5}, {2U, 1U, 1U}, 100, 2, bulk(1.0));
    REQUIRE(solid.volume_count() == 2U);
    REQUIRE(solid.first_surface_node() == 104);
    const auto cells = solid.volume_cells();
    REQUIRE(cells[1].node == 102);
    REQUIRE(cells[1].volume == Catch::Approx(0.5));
    REQUIRE(cells[1].centre.x() == Catch::Approx(1.5));
    REQUIRE(solid.surfaces().size() == 10U);
    const auto links = lumped_solid_links(solid);
    // Between the cells: 1 x 0.5 over 1; a cell to its face normal to z:
    // 1 x 1 over 0.25 (the first surface node).
    REQUIRE(link_between(links, 100, 102) == Catch::Approx(0.5));
    REQUIRE(link_between(links, 100, 104) == Catch::Approx(4.0));
}

TEST_CASE("lumped solid: a box's edges must be orthogonal",
          "[conduction][solid]") {
    REQUIRE_THROWS_AS(LumpedSolid::box("skew", {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                                       {1.0, 1.0, 0.0}, {0.0, 0.0, 1.0},
                                       {1U, 1U, 1U}, 1, 1, bulk(1.0)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        LumpedSolid::box("no_bulk", {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                         {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {1U, 1U, 1U}, 1, 1,
                         nullptr),
        std::invalid_argument);
}

TEST_CASE("lumped solid: a cylinder's far-field conductors",
          "[conduction][solid]") {
    // Radius 1, length 2 in two slices, two rings, one cell around.
    const LumpedSolid solid =
        LumpedSolid::cylinder("rod", {0.0, 0.0, 0.0}, {0.0, 0.0, 2.0},
                              {1.0, 0.0, 0.0}, {1U, 2U, 2U}, 1, 1, bulk(1.0));
    const auto links = lumped_solid_links(solid);
    const double span = 2.0 * pi;
    // Outer ring (k = 0, radii 0.5 to 1) to the inner one, per slice of 1.
    const double ring =
        1.0 / ((1.0 / to_inner(span, 0.5)) + (1.0 / to_outer(span, 0.0)));
    REQUIRE(link_between(links, solid.volume_node(0, 0, 0),
                         solid.volume_node(0, 0, 1)) == Catch::Approx(ring));
    // To the curved face, the first surface node.
    REQUIRE(link_between(links, solid.volume_node(0, 0, 0),
                         solid.first_surface_node()) ==
            Catch::Approx(to_outer(span, 0.5)));
    // Along the axis, the ring's area over the slice.
    REQUIRE(link_between(links, solid.volume_node(0, 0, 1),
                         solid.volume_node(0, 1, 1)) ==
            Catch::Approx(0.5 * 0.25 * span));
}

TEST_CASE(
    "lumped solid: a cylinder conducts around the axis and to the flat "
    "faces of a sector",
    "[conduction][solid]") {
    const LumpedSolid sector = LumpedSolid::cylinder(
        "wedge", {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0},
        {2U, 1U, 1U}, 1, 1, bulk(1.0), Point3D{-1.0, 0.0, 0.0});
    REQUIRE(sector.is_sector());
    REQUIRE(sector.sweep() == Catch::Approx(pi));
    // 2 curved, 2 base, 2 top, 1 + 1 flat.
    REQUIRE(sector.surfaces().size() == 8U);
    const auto links = lumped_solid_links(sector);
    const double around = link_between(links, 1, 2);
    REQUIRE(around > 0.0);
    // The flat face at the start angle (surface node 3 + 6 = 9).
    const double flat = link_between(links, 1, 9);
    REQUIRE(flat == Catch::Approx(2.0 * around));

    // A whole revolution of two cells: two seams, each of the half-sectors.
    const LumpedSolid whole =
        LumpedSolid::cylinder("rod", {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0},
                              {1.0, 0.0, 0.0}, {2U, 1U, 1U}, 1, 1, bulk(1.0));
    const auto ring_links = lumped_solid_links(whole);
    REQUIRE(link_between(ring_links, 1, 2) == Catch::Approx(2.0 * around));
}

TEST_CASE("lumped solid: ESATAN's cell mesh converges to the exact far field",
          "[conduction][solid]") {
    LumpedSolid solid =
        LumpedSolid::cylinder("rod", {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0},
                              {1.0, 0.0, 0.0}, {1U, 1U, 2U}, 1, 1, bulk(1.0));
    const auto curved = [&solid](std::size_t divisions) {
        solid.set_section_divisions(divisions);
        return link_between(lumped_solid_links(solid), 1,
                            solid.first_surface_node());
    };
    const double exact = curved(0U);
    REQUIRE(exact == Catch::Approx(to_outer(2.0 * pi, 0.5)));
    const std::array<double, 3> errors{std::abs((curved(12U) / exact) - 1.0),
                                       std::abs((curved(24U) / exact) - 1.0),
                                       std::abs((curved(48U) / exact) - 1.0)};
    REQUIRE(errors[0] > errors[1]);
    REQUIRE(errors[1] > errors[2]);
    // Second order: halving the mesh divides the error by about four.
    REQUIRE(errors[1] / errors[2] == Catch::Approx(4.0).epsilon(0.25));
}

TEST_CASE("lumped solid: a section's far field, exact and on a 12 x 12 mesh",
          "[conduction][solid]") {
    // The 12 x 12 mesh gives what pycanha's earlier solve of the same mesh
    // gave (scipy sparse, the same triangles and loads).
    REQUIRE(
        pycanha::conduction::sector_arc_conductance(2.0 * pi, 0.0, true, 12U) ==
        Catch::Approx(12.7956767462012).epsilon(1e-12));
    REQUIRE(pycanha::conduction::sector_arc_conductance(0.25 * pi, 0.5, false,
                                                        12U) ==
            Catch::Approx(1.8540053919572).epsilon(1e-12));
    REQUIRE(pycanha::conduction::sector_arc_conductance(1.5 * pi, 0.25, false,
                                                        12U) ==
            Catch::Approx(4.89299913126355).epsilon(1e-12));
    // The section's own function, at the centre: twice the angle exactly.
    REQUIRE(pycanha::conduction::sector_arc_conductance(pi, 0.0, true) ==
            Catch::Approx(2.0 * pi));
    REQUIRE_THROWS_AS(
        pycanha::conduction::sector_arc_conductance(pi, 0.0, false),
        std::invalid_argument);
}

TEST_CASE("lumped solid: the build adds its volume nodes in the group's frame",
          "[conduction][solid]") {
    ThermalModel model("solid_build");
    LumpedSolid solid = LumpedSolid::box(
        "block", {0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
        {0.0, 0.0, 0.5}, {2U, 1U, 1U}, 100, 1, bulk(1.0));
    solid.set_frame("block_faces");
    auto faces = solid.surface_group();
    faces->set_transform(
        CoordinateTransformation::from_translation({0.0, 0.0, 10.0}));
    model.gmm().add(faces);
    model.gmm().add_lumped_solid(solid);
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.volume_nodes == 2U);
    REQUIRE(model.tmm().nodes().get_num_nodes() == 12);
    // Volume 0.5, density 2, specific heat 3.
    REQUIRE(model.tmm().nodes().get_C(101) == Catch::Approx(3.0));
    REQUIRE(model.tmm().nodes().get_fz(101) == Catch::Approx(10.25));
    REQUIRE(model.tmm().nodes().get_C(102) == 0.0);
    REQUIRE(conductance(model, 100, 101) == Catch::Approx(0.5));
}

// NOLINTEND(readability-function-cognitive-complexity)
