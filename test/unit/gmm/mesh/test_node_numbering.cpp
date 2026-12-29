#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/mesh/trimesh.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/disc.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"

// Node numbers as the meshed geometry carries them, for primitives with a 2-D
// face-pair grid: each triangle is placed in its face pair (i, j) from its own
// position, through the primitive's parametric coordinates, and its two node
// numbers are held against start + i * d1 + j * d2.

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

using pycanha::MeshIndex;
using pycanha::NodeNum;
using pycanha::Point2D;
using pycanha::Point3D;
using pycanha::gmm::Cylinder;
using pycanha::gmm::Disc;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::Primitive;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;
using pycanha::gmm::TriMeshD;

// Fractions (0..1) along direction 1 and direction 2 of a point on the shell.
using Locate = std::function<Point2D(const Point3D&)>;

struct SideSteps {
    NodeNum start = 0;
    std::int32_t dir1_step = 0;
    std::int32_t dir2_step = 0;

    [[nodiscard]] std::int64_t node(std::int64_t i, std::int64_t j) const {
        return start + (i * dir1_step) + (j * dir2_step);
    }
};

// Three by two face pairs, unevenly cut.
constexpr std::array<double, 4> dir1_cuts{0.0, 0.2, 0.45, 1.0};
constexpr std::array<double, 3> dir2_cuts{0.0, 0.3, 1.0};

[[nodiscard]] ThermalMesh uneven_mesh() {
    return {std::vector<double>(dir1_cuts.begin(), dir1_cuts.end()),
            std::vector<double>(dir2_cuts.begin(), dir2_cuts.end())};
}

[[nodiscard]] std::int64_t cell_of(std::span<const double> cuts,
                                   double fraction) {
    const auto upper = std::ranges::upper_bound(cuts, fraction);
    return std::clamp<std::int64_t>(std::distance(cuts.begin(), upper) - 1, 0,
                                    static_cast<std::int64_t>(cuts.size()) - 2);
}

[[nodiscard]] ThermalMesh stepped_mesh(const SideSteps& side1,
                                       const SideSteps& side2) {
    ThermalMesh mesh = uneven_mesh();
    mesh.set_node1_start(side1.start);
    mesh.set_node1_step(side1.dir1_step);
    mesh.set_node1_dir2_step(side1.dir2_step);
    mesh.set_node2_start(side2.start);
    mesh.set_node2_step(side2.dir1_step);
    mesh.set_node2_dir2_step(side2.dir2_step);
    return mesh;
}

// Number of triangles whose node numbers differ from the formula, or whose
// face id is not the one of the face pair they lie in.
[[nodiscard]] std::size_t misplaced_triangles(const TriMeshD& mesh,
                                              const Locate& locate,
                                              const SideSteps& side1,
                                              const SideSteps& side2) {
    const auto dir1_pairs = static_cast<std::int64_t>(dir1_cuts.size() - 1U);
    std::size_t misplaced = 0;
    for (Eigen::Index tri = 0; tri < mesh.triangles.rows(); ++tri) {
        Point3D centroid = Point3D::Zero();
        for (Eigen::Index corner = 0; corner < 3; ++corner) {
            const auto vertex =
                static_cast<Eigen::Index>(mesh.triangles(tri, corner));
            centroid += mesh.vertices.row(vertex).transpose();
        }
        const Point2D fraction = locate(centroid / 3.0);
        const std::int64_t i = cell_of(dir1_cuts, fraction.x());
        const std::int64_t j = cell_of(dir2_cuts, fraction.y());
        const MeshIndex face_id = mesh.face_ids(tri);
        const auto side1_face = static_cast<Eigen::Index>(face_id);
        if (static_cast<std::int64_t>(face_id / 2U) != i + (j * dir1_pairs) ||
            mesh.node_numbers(side1_face) != side1.node(i, j) ||
            mesh.node_numbers(side1_face + 1) != side2.node(i, j)) {
            ++misplaced;
        }
    }
    return misplaced;
}

// The distinct node numbers one side of the mesh carries, sorted.
[[nodiscard]] std::vector<NodeNum> side_nodes(const TriMeshD& mesh,
                                              unsigned side) {
    std::vector<NodeNum> nodes;
    for (auto face = static_cast<Eigen::Index>(side - 1U);
         face < mesh.node_numbers.size(); face += 2) {
        nodes.push_back(mesh.node_numbers(face));
    }
    std::ranges::sort(nodes);
    const auto duplicates = std::ranges::unique(nodes);
    nodes.erase(duplicates.begin(), duplicates.end());
    return nodes;
}

[[nodiscard]] TriMeshD mesh_of(const Primitive& primitive,
                               const SideSteps& side1, const SideSteps& side2) {
    const GeometryItem item("shell", primitive, stepped_mesh(side1, side2));
    return item.mesh();
}

struct Shell {
    std::string name;
    Primitive primitive;
    Locate locate;
};

[[nodiscard]] std::vector<Shell> shells() {
    const Rectangle rectangle({0.0, 0.0, 0.0}, {3.0, 0.0, 0.0},
                              {0.0, 2.0, 0.0});
    const Cylinder cylinder({0.0, 0.0, 0.0}, {0.0, 0.0, 2.0}, {1.0, 0.0, 0.0},
                            0.8, 0.2, 2.6);
    const Disc disc({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, 0.5, 1.5,
                    0.2, 2.6);
    // Direction 1 runs along the first edge of the rectangle and around the
    // axis of the cylinder and the disc; direction 2 along the second edge,
    // the axis, and outwards from the inner radius.
    return {
        {.name = "rectangle",
         .primitive = rectangle,
         .locate =
             [rectangle](const Point3D& point) {
                 return rectangle.to_uv(point);
             }},
        {.name = "cylinder",
         .primitive = cylinder,
         .locate =
             [cylinder](const Point3D& point) {
                 const Point2D uv = cylinder.to_uv(point);
                 const double span =
                     cylinder.end_angle() - cylinder.start_angle();
                 return Point2D{
                     ((uv.x() / cylinder.radius()) - cylinder.start_angle()) /
                         span,
                     uv.y() / (cylinder.p2() - cylinder.p1()).norm()};
             }},
        {.name = "disc",
         .primitive = disc,
         .locate =
             [disc](const Point3D& point) {
                 const Point2D uv = disc.to_uv(point);
                 const double span = disc.end_angle() - disc.start_angle();
                 return Point2D{
                     ((uv.x() / uv.y()) - disc.start_angle()) / span,
                     (uv.y() - disc.inner_radius()) /
                         (disc.outer_radius() - disc.inner_radius())};
             }},
    };
}

}  // namespace

TEST_CASE("Meshed shells carry start + i * d1 + j * d2 on both sides",
          "[gmm][mesh][node_numbering]") {
    // Side 1 steps each direction on its own, side 2 counts down.
    const SideSteps side1{.start = 100, .dir1_step = 1, .dir2_step = 10};
    const SideSteps side2{.start = 900, .dir1_step = -2, .dir2_step = -100};
    for (const Shell& shell : shells()) {
        INFO(shell.name);
        const TriMeshD mesh = mesh_of(shell.primitive, side1, side2);
        REQUIRE(mesh.nf() == 12U);
        REQUIRE(mesh.triangles.rows() > 0);
        REQUIRE(misplaced_triangles(mesh, shell.locate, side1, side2) == 0U);
        REQUIRE(side_nodes(mesh, 1U) ==
                std::vector<NodeNum>{100, 101, 102, 110, 111, 112});
        REQUIRE(side_nodes(mesh, 2U) ==
                std::vector<NodeNum>{796, 798, 800, 896, 898, 900});
    }
}

TEST_CASE("A zero step gives one node across its direction",
          "[gmm][mesh][node_numbering]") {
    // Side 1: one node per band of direction 2 (zero along direction 1).
    // Side 2: one node per band of direction 1 (zero along direction 2).
    const SideSteps side1{.start = 10, .dir1_step = 0, .dir2_step = 1};
    const SideSteps side2{.start = 20, .dir1_step = 1, .dir2_step = 0};
    for (const Shell& shell : shells()) {
        INFO(shell.name);
        const TriMeshD mesh = mesh_of(shell.primitive, side1, side2);
        REQUIRE(misplaced_triangles(mesh, shell.locate, side1, side2) == 0U);
        REQUIRE(side_nodes(mesh, 1U) == std::vector<NodeNum>{10, 11});
        REQUIRE(side_nodes(mesh, 2U) == std::vector<NodeNum>{20, 21, 22});
    }
}

TEST_CASE("Equal start and steps on both sides give one node per face pair",
          "[gmm][mesh][node_numbering]") {
    const SideSteps both{.start = 7, .dir1_step = 3, .dir2_step = -1};
    for (const Shell& shell : shells()) {
        INFO(shell.name);
        const TriMeshD mesh = mesh_of(shell.primitive, both, both);
        REQUIRE(misplaced_triangles(mesh, shell.locate, both, both) == 0U);
        REQUIRE(side_nodes(mesh, 1U) == side_nodes(mesh, 2U));
        REQUIRE(side_nodes(mesh, 1U) ==
                std::vector<NodeNum>{6, 7, 9, 10, 12, 13});
    }
}

TEST_CASE("Unset direction-2 steps number the faces consecutively",
          "[gmm][mesh][node_numbering]") {
    // The direction-2 step left unset is d1 * (n1 - 1): the same node numbers
    // as setting it to that value.
    ThermalMesh consecutive = uneven_mesh();
    consecutive.set_node1_start(40);
    consecutive.set_node1_step(2);
    consecutive.set_node2_start(80);
    consecutive.set_node2_step(-1);
    const SideSteps side1{.start = 40, .dir1_step = 2, .dir2_step = 6};
    const SideSteps side2{.start = 80, .dir1_step = -1, .dir2_step = -3};
    for (const Shell& shell : shells()) {
        INFO(shell.name);
        const GeometryItem item("shell", shell.primitive, consecutive);
        const TriMeshD& mesh = item.mesh();
        REQUIRE(misplaced_triangles(mesh, shell.locate, side1, side2) == 0U);
        REQUIRE(mesh.node_numbers ==
                mesh_of(shell.primitive, side1, side2).node_numbers);
    }
}

// NOLINTEND(readability-function-cognitive-complexity)
