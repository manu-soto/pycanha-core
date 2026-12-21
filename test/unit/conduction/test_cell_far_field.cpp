#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/cell_far_field.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/edge_interface.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/quadrilateral.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

// The expected values come from an independent solve of the same grids with
// scipy: 12 x 12 cells, linear triangles, alternating diagonals.

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

using pycanha::Point3D;
using pycanha::ThermalModel;
using pycanha::conduction::cell_far_field;
using pycanha::conduction::DiagnosticCode;
using pycanha::conduction::TmmBuildReport;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::EdgeInterface;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::Quadrilateral;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;

// Corners given in the z = 0 plane.
[[nodiscard]] std::array<Point3D, 4> flat(
    const std::array<std::array<double, 2>, 4>& xy) {
    std::array<Point3D, 4> corners{};
    for (std::size_t k = 0; k < 4U; ++k) {
        corners.at(k) = Point3D{xy.at(k)[0], xy.at(k)[1], 0.0};
    }
    return corners;
}

// Each with its edge to the segment on y = 0.
[[nodiscard]] std::array<Point3D, 4> unit_square() {
    return flat({{{0.0, 1.0}, {1.0, 1.0}, {1.0, 0.0}, {0.0, 0.0}}});
}
[[nodiscard]] std::array<Point3D, 4> tapering_cell() {
    return flat({{{0.5, 1.0}, {2.5, 1.0}, {3.0, 0.0}, {0.0, 0.0}}});
}
[[nodiscard]] std::array<Point3D, 4> skewed_cell() {
    return flat({{{-0.4, 0.8}, {1.0, 1.1}, {1.5, 0.0}, {0.0, 0.0}}});
}

// A shell conducting on side 1 with conductivity times thickness 1, its nodes
// from `node`.
[[nodiscard]] ThermalMesh unit_shell(std::vector<double> dir1,
                                     std::vector<double> dir2,
                                     pycanha::NodeNum node) {
    ThermalMesh mesh(std::move(dir1), std::move(dir2));
    mesh.set_side1_material(
        std::make_shared<BulkMaterial>("unit", 1.0, 1.0, 1.0));
    mesh.set_side1_thick(1.0);
    mesh.set_node1_start(node);
    mesh.set_node1_step(1);
    mesh.set_radiative_active_side(ActiveSide::Side1);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    return mesh;
}

[[nodiscard]] bool has_code(const TmmBuildReport& report, DiagnosticCode code) {
    return std::ranges::any_of(report.diagnostics, [code](const auto& entry) {
        return entry.code == code;
    });
}

}  // namespace

TEST_CASE("cell far field: whole edges of flat cells",
          "[conduction][far_field]") {
    CHECK(cell_far_field(unit_square()) ==
          Catch::Approx(1.999910972624192).epsilon(1e-10));
    CHECK(cell_far_field(tapering_cell()) ==
          Catch::Approx(5.340303189747081).epsilon(1e-10));
    CHECK(cell_far_field(skewed_cell()) ==
          Catch::Approx(2.856293816268818).epsilon(1e-10));
}

TEST_CASE("cell far field: part of an edge", "[conduction][far_field]") {
    CHECK(cell_far_field(unit_square(), 0.0, 0.5) ==
          Catch::Approx(1.3955814002113849).epsilon(1e-10));
    // An end off the twelfths is a line of the grid of its own.
    CHECK(cell_far_field(skewed_cell(), 0.3, 1.0) ==
          Catch::Approx(1.9061580444260806).epsilon(1e-10));
}

TEST_CASE("cell far field: a rectangle to its whole edge is k t L / (W / 2)",
          "[conduction][far_field]") {
    // Every point of the far edge is as far: by reciprocity any share of the
    // flow among them gives the 1D answer, up to the mesh.
    const auto rectangle =
        flat({{{0.0, 0.5}, {2.0, 0.5}, {2.0, 0.0}, {0.0, 0.0}}});
    CHECK(cell_far_field(rectangle) == Catch::Approx(2.0 / 0.25).epsilon(2e-3));
}

TEST_CASE("cell far field: size, place and mirror do not matter",
          "[conduction][far_field]") {
    const double skewed = cell_far_field(skewed_cell());
    const auto mirrored =
        flat({{{0.4, 0.8}, {-1.0, 1.1}, {-1.5, 0.0}, {0.0, 0.0}}});
    CHECK(cell_far_field(mirrored) == Catch::Approx(skewed).epsilon(1e-10));
    std::array<Point3D, 4> moved = skewed_cell();
    for (Point3D& corner : moved) {
        corner =
            Point3D{2.0, 3.0 + (0.01 * corner.x()), -1.0 + (0.01 * corner.y())};
    }
    CHECK(cell_far_field(moved) == Catch::Approx(skewed).epsilon(1e-10));
}

TEST_CASE("cell far field: a triangle and degenerate input",
          "[conduction][far_field]") {
    // A triangle repeats a corner: its apex opposite the edge.
    const auto triangle =
        flat({{{0.5, 1.0}, {0.5, 1.0}, {1.0, 0.0}, {0.0, 0.0}}});
    const double whole = cell_far_field(triangle);
    CHECK(whole > 0.0);
    // A quarter of its edge conducts less than all of it.
    CHECK(cell_far_field(triangle, 0.0, 0.25) < whole);
    // No edge, no area: nothing.
    CHECK(cell_far_field(
              flat({{{0.0, 1.0}, {1.0, 1.0}, {0.0, 0.0}, {0.0, 0.0}}})) == 0.0);
    CHECK(cell_far_field(
              flat({{{0.0, 0.0}, {1.0, 0.0}, {2.0, 0.0}, {3.0, 0.0}}})) == 0.0);
    CHECK_THROWS_AS(cell_far_field(triangle, 0.5, 0.5), std::invalid_argument);
    CHECK_THROWS_AS(cell_far_field(triangle, -0.1, 0.5), std::invalid_argument);
}

TEST_CASE("cell far field: the in-plane links of a quadrilateral",
          "[conduction][far_field]") {
    ThermalModel model("quadrilateral");
    model.gmm().add(std::make_shared<GeometryItem>(
        "web",
        Quadrilateral({0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {2.0, 0.8, 0.0},
                      {0.0, 1.6, 0.0}),
        unit_shell({0.0, 0.5, 1.0}, {0.0, 0.5, 1.0}, 1)));
    const TmmBuildReport report = model.build_tmm_from_gmm();
    CHECK(report.nodes_created == 4U);
    auto& couplings = model.tmm().conductive_couplings();
    CHECK(couplings.get_coupling_value(1, 2) ==
          Catch::Approx(0.5894000257396019).epsilon(1e-10));
    CHECK(couplings.get_coupling_value(1, 3) ==
          Catch::Approx(1.3058945517760334).epsilon(1e-10));
    CHECK(couplings.get_coupling_value(2, 4) ==
          Catch::Approx(1.6829466713572716).epsilon(1e-10));
    CHECK(couplings.get_coupling_value(3, 4) ==
          Catch::Approx(0.5493066173412704).epsilon(1e-10));
}

TEST_CASE("cell far field: an interface whose meshes do not match is joined",
          "[conduction][far_field][interface]") {
    // Plate a, two face pairs along x over [-1.5, 1.5], against plate b, one
    // over [-1, 1], along b's edge y = 0: each pair shares half of b's edge
    // and two thirds of a face pair of a.
    ThermalModel model("partial");
    model.gmm().add(std::make_shared<GeometryItem>(
        "a", Rectangle({-1.5, 0.0, 0.0}, {1.5, 0.0, 0.0}, {-1.5, 1.5, 0.0}),
        unit_shell({0.0, 0.5, 1.0}, {0.0, 1.0}, 1)));
    model.gmm().add(std::make_shared<GeometryItem>(
        "b", Rectangle({-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {-1.0, -1.0, 0.0}),
        unit_shell({0.0, 1.0}, {0.0, 1.0}, 10)));
    model.gmm().add_edge_interface(EdgeInterface{.name = "joint",
                                                 .first = "b",
                                                 .second = "a",
                                                 .start = {-1.0, 0.0, 0.0},
                                                 .end = {1.0, 0.0, 0.0}});
    const TmmBuildReport report = model.build_tmm_from_gmm();
    CHECK(report.interface_conductors == 2U);
    CHECK_FALSE(has_code(report, DiagnosticCode::PartialEdgeInterface));
    auto& couplings = model.tmm().conductive_couplings();
    CHECK(couplings.get_coupling_value(1, 10) ==
          Catch::Approx(0.8475566851959228).epsilon(1e-10));
    CHECK(couplings.get_coupling_value(2, 10) ==
          Catch::Approx(0.8475566851959228).epsilon(1e-10));
}

TEST_CASE("cell far field: what a cut keeps of a cell",
          "[conduction][far_field][cut]") {
    // The unit square with a hole in its middle: the quadrilaterals of the
    // grid whose centre the hole takes are out.
    const pycanha::conduction::PointFilter kept = [](const Point3D& point) {
        const bool hole = point.x() > 0.3 && point.x() < 0.7 &&
                          point.y() > 0.25 && point.y() < 0.75;
        return !hole;
    };
    const double holed = cell_far_field(unit_square(), 0.0, 1.0, kept);
    CHECK(holed == Catch::Approx(1.2903804582111025).epsilon(1e-10));
    // A slot down to the edge lets go of the part of it that it crosses.
    const pycanha::conduction::PointFilter slotted = [](const Point3D& point) {
        const bool slot =
            point.x() > 0.4 && point.x() < 0.7 && point.y() < 0.55;
        return !slot;
    };
    CHECK(cell_far_field(unit_square(), 0.0, 1.0, slotted) ==
          Catch::Approx(1.3446915993181587).epsilon(1e-10));
    CHECK(holed < cell_far_field(unit_square()));
    // A cut that keeps all of the cell changes nothing but the nodes the flow
    // enters by, one that keeps nothing leaves no conductance.
    CHECK(cell_far_field(skewed_cell(), 0.0, 1.0,
                         [](const Point3D& /*point*/) { return true; }) ==
          Catch::Approx(cell_far_field(skewed_cell(), 0.0, 1.0, 24U))
              .epsilon(5e-3));
    CHECK(cell_far_field(unit_square(), 0.0, 1.0, [](const Point3D& /*point*/) {
              return false;
          }) == 0.0);
}

// NOLINTEND(readability-function-cognitive-complexity)
