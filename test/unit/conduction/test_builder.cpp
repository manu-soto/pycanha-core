#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/builder.hpp"
#include "pycanha-core/conduction/network_part.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/cutting/cutter.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/cube.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/primitives/triangle.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_group_cutted.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

namespace {

using pycanha::ThermalModel;
using pycanha::conduction::DiagnosticCode;
using pycanha::conduction::TmmBuildOptions;
using pycanha::conduction::TmmBuildReport;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::CoordinateTransformation;
using pycanha::gmm::Cube;
using pycanha::gmm::CutSense;
using pycanha::gmm::Cylinder;
using pycanha::gmm::GeometryGroupCutted;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;
using pycanha::gmm::Triangle;

// conductivity 1 W/(m K) so a conductance reads as the shape factor, plus a
// unit thickness so the capacitance is easy to predict.
[[nodiscard]] std::shared_ptr<BulkMaterial> unit_bulk() {
    return std::make_shared<BulkMaterial>("unit", 1.0, 1.0, 1.0);
}

[[nodiscard]] ThermalMesh side1_shell(std::vector<double> dir1,
                                      std::vector<double> dir2,
                                      pycanha::NodeNum start, int step) {
    ThermalMesh mesh(std::move(dir1), std::move(dir2));
    mesh.set_side1_material(unit_bulk());
    mesh.set_side1_thick(1.0);
    mesh.set_node1_start(start);
    mesh.set_node1_step(step);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    return mesh;
}

// A one-face pair shell whose two sides carry their own node number and their
// own thickness over the same unit bulk. Both sides start active in both
// physics.
[[nodiscard]] ThermalMesh two_sided_shell(pycanha::NodeNum node1,
                                          pycanha::NodeNum node2, double thick1,
                                          double thick2) {
    ThermalMesh mesh;
    mesh.set_side1_material(unit_bulk());
    mesh.set_side2_material(unit_bulk());
    mesh.set_side1_thick(thick1);
    mesh.set_side2_thick(thick2);
    mesh.set_node1_start(node1);
    mesh.set_node2_start(node2);
    return mesh;
}

[[nodiscard]] std::shared_ptr<GeometryItem> make_plate(
    const std::string& name, ThermalMesh mesh,
    CoordinateTransformation transform = {}) {
    return std::make_shared<GeometryItem>(
        name, Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        std::move(mesh), std::move(transform));
}

[[nodiscard]] bool has_code(const TmmBuildReport& report, DiagnosticCode code) {
    return std::ranges::any_of(report.diagnostics, [code](const auto& entry) {
        return entry.code == code;
    });
}

[[nodiscard]] pycanha::Index num_conductors(ThermalModel& model) {
    return model.tmm()
        .conductive_couplings()
        .matrices()
        .get_num_total_couplings();
}

// The node area is the triangulated one, which the builder does not set: it
// comes from its own call.
[[nodiscard]] double triangulated_area(ThermalModel& model,
                                       pycanha::NodeNum node) {
    static_cast<void>(pycanha::conduction::assign_node_areas(model));
    return model.tmm().nodes().get_a(node);
}

}  // namespace

TEST_CASE("builder: a split plate produces one node pair and one conductor",
          "[conduction][builder]") {
    ThermalModel model("split_plate");
    model.gmm().add(
        make_plate("plate", side1_shell({0.0, 0.5, 1.0}, {0.0, 1.0}, 100, 1)));

    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.items_processed == 1U);
    REQUIRE(report.nodes_created == 2U);
    REQUIRE(report.conductors_created == 1U);
    REQUIRE(report.face_pair_links_computed == 1U);
    REQUIRE(num_conductors(model) == 1);
    // 1 m shared edge over a 0.5 m distance between the two references.
    REQUIRE(model.tmm().conductive_couplings().get_coupling_value(100, 101) ==
            Catch::Approx(2.0));
}

TEST_CASE("builder: nodes numbered below zero get their areas",
          "[conduction][builder]") {
    ThermalModel model("below_zero");
    // Nodes -3 and -2, and a face that the numbering leaves without a node.
    model.gmm().add(make_plate(
        "plate", side1_shell({0.0, 0.25, 0.75, 1.0}, {0.0, 1.0}, -3, 1)));

    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.nodes_created == 2U);
    REQUIRE(triangulated_area(model, -3) == Catch::Approx(0.25));
    REQUIRE(triangulated_area(model, -2) == Catch::Approx(0.5));
}

TEST_CASE("builder: parallel paths between the same node pair are summed",
          "[conduction][builder]") {
    ThermalModel model("parallel_paths");
    // A full-revolution cylinder cut into two half-shells: they meet along two
    // separate seams, so the same node pair gets two conductors in parallel.
    ThermalMesh mesh = side1_shell({0.0, 0.5, 1.0}, {0.0, 1.0}, 1, 1);
    model.gmm().add(std::make_shared<GeometryItem>(
        "tube",
        Cylinder({0.0, 0.0, 0.0}, {0.0, 0.0, 2.0}, {1.0, 0.0, 0.0}, 1.0, 0.0,
                 2.0 * std::numbers::pi),
        std::move(mesh)));

    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.nodes_created == 2U);
    // The interior seam and the wrap, reduced onto the single node pair.
    REQUIRE(report.face_pair_links_computed == 2U);
    REQUIRE(report.conductors_created == 1U);
    // The two seams are one interface: each half-shell is fed along its middle
    // and gives half its flow to each seam from a quarter turn away at most, so
    // a seam carries height / (radius * PI / 2), and the two add.
    REQUIRE(model.tmm().conductive_couplings().get_coupling_value(1, 2) ==
            Catch::Approx(2.0 * (2.0 / (0.5 * std::numbers::pi))));
}

TEST_CASE("builder: a self-coupling is dropped", "[conduction][builder]") {
    ThermalModel model("one_node");
    // step 0: every face pair of the plate is the same node, so no in-plane
    // conductor survives.
    model.gmm().add(make_plate(
        "plate", side1_shell({0.0, 0.5, 1.0}, {0.0, 0.5, 1.0}, 9, 0)));

    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.nodes_created == 1U);
    REQUIRE(report.face_pair_links_computed == 4U);
    REQUIRE(report.conductors_created == 0U);
    REQUIRE(num_conductors(model) == 0);
}

TEST_CASE("builder: nodes shared across items merge their contributions",
          "[conduction][builder]") {
    ThermalModel model("shared_node");
    model.gmm().add(
        make_plate("plate_a", side1_shell({0.0, 1.0}, {0.0, 1.0}, 42, 0)));
    model.gmm().add(make_plate(
        "plate_b", side1_shell({0.0, 1.0}, {0.0, 1.0}, 42, 0),
        CoordinateTransformation::from_translation({5.0, 0.0, 0.0})));

    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.items_processed == 2U);
    // One node fed by both plates: areas and capacitances add...
    REQUIRE(report.nodes_created == 1U);
    REQUIRE(model.tmm().nodes().get_a(42) == 0.0);  // not set by the build
    REQUIRE(triangulated_area(model, 42) == Catch::Approx(2.0));
    REQUIRE(model.tmm().nodes().get_C(42) == Catch::Approx(2.0));
    // ...but nothing connects two different geometries.
    REQUIRE(report.conductors_created == 0U);
    // The coordinate is the area-weighted centroid of both plates.
    REQUIRE(model.tmm().nodes().get_fx(42) == Catch::Approx(3.0));
}

TEST_CASE("builder: through-thickness conductors join the two sides",
          "[conduction][builder]") {
    ThermalModel model("through_thickness");
    ThermalMesh mesh;
    mesh.set_side1_material(std::make_shared<BulkMaterial>("a", 1.0, 2.0, 1.0));
    mesh.set_side2_material(std::make_shared<BulkMaterial>("b", 1.0, 5.0, 1.0));
    mesh.set_side1_thick(0.1);
    mesh.set_side2_thick(0.2);
    mesh.set_node1_start(1);
    mesh.set_node2_start(2);
    model.gmm().add(make_plate("plate", std::move(mesh)));

    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.nodes_created == 2U);
    REQUIRE(report.conductors_created == 1U);
    // A / (t1/k1 + t2/k2) = 1 / (0.05 + 0.04).
    REQUIRE(model.tmm().conductive_couplings().get_coupling_value(1, 2) ==
            Catch::Approx(1.0 / 0.09));

    ThermalModel disabled("through_thickness_off");
    ThermalMesh other;
    other.set_side1_material(
        std::make_shared<BulkMaterial>("a", 1.0, 2.0, 1.0));
    other.set_side2_material(
        std::make_shared<BulkMaterial>("b", 1.0, 5.0, 1.0));
    other.set_side1_thick(0.1);
    other.set_side2_thick(0.2);
    other.set_node1_start(1);
    other.set_node2_start(2);
    disabled.gmm().add(make_plate("plate", std::move(other)));

    TmmBuildOptions options;
    options.through_thickness_conductors = false;
    REQUIRE(disabled.build_tmm_from_gmm(options).conductors_created == 0U);
}

TEST_CASE("builder: min_conductance drops weak conductors",
          "[conduction][builder]") {
    ThermalModel model("min_conductance");
    model.gmm().add(
        make_plate("plate", side1_shell({0.0, 0.5, 1.0}, {0.0, 1.0}, 1, 1)));

    TmmBuildOptions options;
    options.min_conductance = 10.0;  // the plate's conductor is 2 W/K
    const TmmBuildReport report = model.build_tmm_from_gmm(options);
    REQUIRE(report.nodes_created == 2U);
    REQUIRE(report.conductors_created == 0U);
}

TEST_CASE("builder: intra-primitive conductors can be switched off",
          "[conduction][builder]") {
    ThermalModel model("no_intra");
    model.gmm().add(
        make_plate("plate", side1_shell({0.0, 0.5, 1.0}, {0.0, 1.0}, 1, 1)));

    TmmBuildOptions options;
    options.intra_primitive_conductors = false;
    const TmmBuildReport report = model.build_tmm_from_gmm(options);
    REQUIRE(report.nodes_created == 2U);
    REQUIRE(report.face_pair_links_computed == 0U);
    REQUIRE(report.conductors_created == 0U);
}

TEST_CASE("builder: an item that only radiates still builds its nodes",
          "[conduction][builder]") {
    ThermalModel model("radiative_only_item");
    // Two face pairs, so there would be an in-plane link on each side if any
    // side conducted. The default step of 0 puts both face pairs of a side on
    // that side's node.
    ThermalMesh mesh = two_sided_shell(1, 2, 1.0, 2.0);
    mesh.set_dir1_mesh({0.0, 0.5, 1.0});
    mesh.set_conductive_active_side(ActiveSide::None);
    mesh.set_radiative_active_side(ActiveSide::Both);
    model.gmm().add(make_plate("plate", std::move(mesh)));

    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.items_processed == 1U);
    REQUIRE(report.nodes_created == 2U);
    // Both face pairs of a side feed that side's node.
    REQUIRE(triangulated_area(model, 1) == Catch::Approx(1.0));
    REQUIRE(model.tmm().nodes().get_C(2) == Catch::Approx(2.0));
    REQUIRE(report.face_pair_links_computed == 0U);
    REQUIRE(report.conductors_created == 0U);
    REQUIRE(num_conductors(model) == 0);
}

TEST_CASE("builder: a node the user also made is refused by default",
          "[conduction][builder]") {
    ThermalModel model("non_empty");
    model.gmm().add(
        make_plate("plate", side1_shell({0.0, 1.0}, {0.0, 1.0}, 1, 0)));
    model.tmm().add_node(1);

    REQUIRE_THROWS_AS(model.build_tmm_from_gmm(), std::invalid_argument);
}

TEST_CASE("builder: cut geometry keeps its nodes, scaled by what survives",
          "[conduction][builder]") {
    ThermalModel model("cut_group");
    auto target =
        make_plate("target", side1_shell({0.0, 1.0}, {0.0, 1.0}, 1, 0));
    auto cutter = std::make_shared<GeometryItem>(
        "cutter",
        Cylinder({0.5, 0.5, -1.0}, {0.5, 0.5, 1.0}, {0.8, 0.5, -1.0}, 0.3, 0.0,
                 2.0 * std::numbers::pi),
        ThermalMesh{});
    model.gmm().add(std::make_shared<GeometryGroupCutted>(
        "cut", std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{target},
        std::vector<std::shared_ptr<GeometryItem>>{cutter}));
    model.gmm().add(make_plate(
        "intact", side1_shell({0.0, 1.0}, {0.0, 1.0}, 2, 0),
        CoordinateTransformation::from_translation({0.0, 0.0, 3.0})));

    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.items_processed == 2U);
    REQUIRE(report.nodes_created == 2U);
    REQUIRE(report.face_pairs_cut == 1U);
    REQUIRE(std::ranges::count_if(report.diagnostics, [](const auto& entry) {
                return entry.code == DiagnosticCode::CutFacePairs;
            }) == 1);
    // A unit plate with a 0.3 m hole: the capacity of what is left, the hole
    // being the triangulated (inscribed) circle.
    const double hole = std::numbers::pi * 0.3 * 0.3;
    const double capacity = model.tmm().nodes().get_C(1);
    REQUIRE(capacity > 1.0 - hole);
    REQUIRE(capacity < 1.0 - (0.95 * hole));
    REQUIRE(model.tmm().nodes().get_C(2) == Catch::Approx(1.0));
    // The node area is the triangulated surviving area.
    REQUIRE(triangulated_area(model, 1) == Catch::Approx(capacity));
}

TEST_CASE("builder: a trim scales what stays and drops what goes",
          "[conduction][builder]") {
    ThermalModel model("trimmed");
    // A unit plate in four strips along x, nodes 1 to 4, of 0.25 J/K each. The
    // box keeps x in [0, 0.375]: the first strip whole, half of the second.
    model.gmm().add(std::make_shared<GeometryGroupCutted>(
        "cut",
        std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{make_plate(
            "target",
            side1_shell({0.0, 0.25, 0.5, 0.75, 1.0}, {0.0, 1.0}, 1, 1))},
        std::vector<std::shared_ptr<GeometryItem>>{
            std::make_shared<GeometryItem>(
                "trim", Cube({-0.3125, 0.5, 0.0}, {1.375, 2.0, 2.0}),
                ThermalMesh{})},
        CoordinateTransformation{},
        std::vector<CutSense>{CutSense::KeepInside}));

    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.items_processed == 1U);
    REQUIRE(has_code(report, DiagnosticCode::CutFacePairs));
    REQUIRE(report.face_pairs_cut == 1U);
    REQUIRE(report.face_pairs_removed == 2U);
    // The strips that are gone have no node.
    REQUIRE(report.nodes_created == 2U);
    REQUIRE(model.tmm().nodes().get_num_nodes() == 2);
    REQUIRE(model.tmm().nodes().get_C(1) == Catch::Approx(0.25).epsilon(1e-6));
    REQUIRE(model.tmm().nodes().get_C(2) == Catch::Approx(0.125).epsilon(1e-6));
    REQUIRE(triangulated_area(model, 1) == Catch::Approx(0.25).epsilon(1e-6));
    REQUIRE(model.tmm().nodes().get_a(2) == Catch::Approx(0.125).epsilon(1e-6));
}

TEST_CASE("builder: a round trim and a round hole share the capacity",
          "[conduction][builder]") {
    // What one cutter leaves of a unit plate of 1 J/K.
    const auto capacity_left = [](CutSense sense) {
        ThermalModel model("cut_group");
        auto cut = std::make_shared<GeometryGroupCutted>(
            "cut",
            std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{make_plate(
                "target", side1_shell({0.0, 1.0}, {0.0, 1.0}, 1, 0))},
            std::vector<std::shared_ptr<GeometryItem>>{});
        cut->cut_with(
            std::make_shared<GeometryItem>(
                "cutter",
                Cylinder({0.5, 0.5, -1.0}, {0.5, 0.5, 1.0}, {0.8, 0.5, -1.0},
                         0.3, 0.0, 2.0 * std::numbers::pi),
                ThermalMesh{}),
            sense);
        model.gmm().add(cut);
        const TmmBuildReport report = model.build_tmm_from_gmm();
        REQUIRE(report.face_pairs_cut == 1U);
        return model.tmm().nodes().get_C(1);
    };
    const double circle = std::numbers::pi * 0.3 * 0.3;
    const double enclosed = capacity_left(CutSense::KeepInside);
    // The cutter is a polygon inscribed in the circle.
    REQUIRE(enclosed < circle);
    REQUIRE(enclosed == Catch::Approx(circle).epsilon(2e-3));
    REQUIRE(enclosed + capacity_left(CutSense::KeepOutside) ==
            Catch::Approx(1.0).epsilon(1e-6));
}

TEST_CASE("builder: a cube is reported and skipped", "[conduction][builder]") {
    ThermalModel model("cube_only");
    ThermalMesh mesh;
    mesh.set_node1_start(1);
    model.gmm().add(std::make_shared<GeometryItem>(
        "block", Cube({0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}), std::move(mesh)));

    // A Cube is cutter-only: it has no face pairs to build nodes from.
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(has_code(report, DiagnosticCode::UnmeshedPrimitive));
    REQUIRE(report.items_skipped == 1U);
    REQUIRE(report.nodes_created == 0U);
}

TEST_CASE("builder: a triangle reports its discrete fallback",
          "[conduction][builder]") {
    ThermalModel model("triangle");
    ThermalMesh mesh = side1_shell({0.0, 0.5, 1.0}, {0.0, 1.0}, 1, 1);
    model.gmm().add(std::make_shared<GeometryItem>(
        "wedge", Triangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        std::move(mesh)));

    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(has_code(report, DiagnosticCode::DiscreteLinkFallback));
    REQUIRE(report.nodes_created == 2U);
    REQUIRE(report.conductors_created == 1U);
}

TEST_CASE("builder: a model with no node numbers builds nothing",
          "[conduction][builder]") {
    ThermalModel model("no_nodes");
    ThermalMesh mesh;  // node starts default to NO_NODE
    mesh.set_side1_material(unit_bulk());
    mesh.set_side1_thick(1.0);
    model.gmm().add(make_plate("plate", std::move(mesh)));

    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(has_code(report, DiagnosticCode::NoNodeNumbers));
    REQUIRE(report.nodes_created == 0U);
    REQUIRE(report.conductors_created == 0U);
    REQUIRE(model.tmm().nodes().get_num_nodes() == 0);
}

TEST_CASE("builder: an empty geometry model builds an empty tmm",
          "[conduction][builder]") {
    ThermalModel model("empty");
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.items_processed == 0U);
    REQUIRE(report.nodes_created == 0U);
    REQUIRE(report.conductors_created == 0U);
    REQUIRE(report.diagnostics.empty());
}
