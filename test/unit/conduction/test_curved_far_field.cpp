#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <memory>
#include <numbers>
#include <numeric>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/links.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/conduction/surface_far_field.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/cone.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/disc.hpp"
#include "pycanha-core/gmm/primitives/paraboloid.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/primitives/sphere.hpp"

// The far fields of face pairs that do not lie in a plane. The values given
// with all their digits come from a separate solve of the same grid (sparse
// matrices, SciPy).

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

using pycanha::Point3D;
using pycanha::conduction::CellSurface;
using pycanha::conduction::FacePairLink;
using pycanha::conduction::intra_primitive_links;
using pycanha::conduction::surface_far_field;
using pycanha::conduction::TmmBuildOptions;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::Cone;
using pycanha::gmm::Cylinder;
using pycanha::gmm::Disc;
using pycanha::gmm::Paraboloid;
using pycanha::gmm::Primitive;
using pycanha::gmm::Sphere;
using pycanha::gmm::ThermalMesh;

constexpr double pi = std::numbers::pi;

[[nodiscard]] ThermalMesh unit_shell(std::vector<double> dir1,
                                     std::vector<double> dir2) {
    ThermalMesh mesh(std::move(dir1), std::move(dir2));
    mesh.set_side1_material(
        std::make_shared<BulkMaterial>("unit", 1.0, 1.0, 1.0));
    mesh.set_side1_thick(1.0);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    return mesh;
}

[[nodiscard]] double link_value(const Primitive& primitive,
                                const ThermalMesh& mesh,
                                pycanha::MeshIndex face_pair_a,
                                pycanha::MeshIndex face_pair_b) {
    const std::vector<FacePairLink> links =
        intra_primitive_links(primitive, mesh, TmmBuildOptions{});
    return std::accumulate(
        links.begin(), links.end(), 0.0,
        [&](double total, const FacePairLink& link) {
            const bool matches = (link.face_pair_a == face_pair_a &&
                                  link.face_pair_b == face_pair_b) ||
                                 (link.face_pair_a == face_pair_b &&
                                  link.face_pair_b == face_pair_a);
            return matches ? total + link.conductance : total;
        });
}

// A patch of the unit sphere between two latitudes, `angle` wide, its held
// edge the meridian at that angle.
[[nodiscard]] CellSurface sphere_patch(double low, double high, double angle) {
    return [low, high, angle](double along, double across) -> Point3D {
        const double latitude = low + (along * (high - low));
        const double turn = across * angle;
        return {std::cos(latitude) * std::cos(turn),
                std::cos(latitude) * std::sin(turn), std::sin(latitude)};
    };
}

// A quarter of a unit-radius tube 2 high, its held edge a straight one.
[[nodiscard]] Point3D quarter_tube(double along, double across) {
    const double turn = across * pi / 2.0;
    return {std::cos(turn), std::sin(turn), 2.0 * along};
}

[[nodiscard]] Primitive unit_sphere(double low, double high, double angle) {
    return Sphere({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, 1.0, low,
                  high, 0.0, angle);
}

}  // namespace

TEST_CASE("surface far field: patches of a sphere and of a tube",
          "[conduction][far_field]") {
    // Up to the pole, one side of the patch a point.
    REQUIRE(surface_far_field(sphere_patch(pi / 3.0, pi / 2.0, pi / 2.0)) ==
            Catch::Approx(1.9780615279076457).epsilon(1e-10));
    // Across the equator the field peaks inside the opposite meridian.
    REQUIRE(surface_far_field(sphere_patch(-pi / 9.0, pi / 4.0, pi / 3.0)) ==
            Catch::Approx(2.264605115970773).epsilon(1e-10));
    REQUIRE(surface_far_field(quarter_tube) ==
            Catch::Approx(2.5481576598732136).epsilon(1e-10));
}

TEST_CASE("surface far field: what a cut keeps", "[conduction][far_field]") {
    const double root = std::sqrt(0.5);
    const auto outside_hole = [root](const Point3D& point) {
        return (point - Point3D{root, root, 1.0}).norm() >= 0.5;
    };
    REQUIRE(surface_far_field(quarter_tube, outside_hole) ==
            Catch::Approx(1.5005885981658458).epsilon(1e-10));
    const auto nothing = [](const Point3D& /*point*/) { return false; };
    REQUIRE(surface_far_field(quarter_tube, nothing) == 0.0);
    // The held edge is the pole: a point conducts nothing.
    const CellSurface to_pole = [](double along, double across) {
        return sphere_patch(0.0, pi / 2.0, pi / 2.0)(across, along);
    };
    REQUIRE(surface_far_field(to_pole) == 0.0);
}

TEST_CASE("curved links: a sphere up to its pole", "[conduction][links]") {
    // A northern half, four face pairs around by two of 45 degrees of
    // latitude.
    const Primitive cap = unit_sphere(0.0, 1.0, 2.0 * pi);
    const ThermalMesh mesh =
        unit_shell({0.0, 0.25, 0.5, 0.75, 1.0}, {0.0, 0.5, 1.0});
    REQUIRE(link_value(cap, mesh, 0U, 1U) ==
            Catch::Approx(0.5530895874746494).epsilon(1e-9));
    REQUIRE(link_value(cap, mesh, 4U, 5U) ==
            Catch::Approx(1.006276927493519).epsilon(1e-9));
    REQUIRE(link_value(cap, mesh, 0U, 4U) ==
            Catch::Approx(1.520699351896051).epsilon(1e-9));
    // The seam that closes the ring, and every other column, alike.
    REQUIRE(link_value(cap, mesh, 7U, 4U) ==
            Catch::Approx(1.006276927493519).epsilon(1e-9));
    REQUIRE(link_value(cap, mesh, 3U, 7U) ==
            Catch::Approx(1.520699351896051).epsilon(1e-9));
}

TEST_CASE("curved links: a paraboloid down to its apex",
          "[conduction][links]") {
    const Primitive dish = Paraboloid({0.0, 0.0, 0.0}, {0.0, 0.0, 0.8},
                                      {1.0, 0.0, 0.0}, 1.0, 0.0, 2.0 * pi);
    const ThermalMesh mesh =
        unit_shell({0.0, 0.25, 0.5, 0.75, 1.0}, {0.0, 0.3, 1.0});
    REQUIRE(link_value(dish, mesh, 0U, 1U) ==
            Catch::Approx(1.010101138586482).epsilon(1e-8));
    REQUIRE(link_value(dish, mesh, 4U, 5U) ==
            Catch::Approx(0.5820683324460855).epsilon(1e-8));
    REQUIRE(link_value(dish, mesh, 0U, 4U) ==
            Catch::Approx(1.412800317192233).epsilon(1e-8));
}

TEST_CASE("curved links: near its pole a sphere conducts as a disc",
          "[conduction][links]") {
    // A cap 0.01 across is flat to 1e-5: the solved far field meets the closed
    // form of the disc's wedges within the grid's own error.
    const double height = std::cos(0.01);
    const Primitive cap = unit_sphere(height, 1.0, 2.0 * pi);
    const Primitive disc = Disc({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0},
                                {1.0, 0.0, 0.0}, 0.0, 1.0, 0.0, 2.0 * pi);
    const std::vector<double> around{0.0,   0.125, 0.25,  0.375, 0.5,
                                     0.625, 0.75,  0.875, 1.0};
    const ThermalMesh cap_mesh = unit_shell(around, {0.0, 0.5, 1.0});
    const ThermalMesh disc_mesh = unit_shell(around, {0.0, 0.5, 1.0});
    // The cap's bands run up to the pole, the disc's out from the centre.
    REQUIRE(link_value(cap, cap_mesh, 8U, 9U) ==
            Catch::Approx(link_value(disc, disc_mesh, 0U, 1U)).epsilon(5e-3));
    REQUIRE(link_value(cap, cap_mesh, 0U, 1U) ==
            Catch::Approx(link_value(disc, disc_mesh, 8U, 9U)).epsilon(5e-3));
    REQUIRE(link_value(cap, cap_mesh, 0U, 8U) ==
            Catch::Approx(link_value(disc, disc_mesh, 0U, 8U)).epsilon(5e-3));
}

TEST_CASE("curved links: a turn of two face pairs meets as one interface",
          "[conduction][links]") {
    // Each half turn is fed along its middle and gives half its flow to each
    // seam, so the pair carries what two seams of a ring of four do, on every
    // kind.
    const std::vector<Primitive> primitives{
        Cylinder({0.0, 0.0, 0.0}, {0.0, 0.0, 2.0}, {1.0, 0.0, 0.0}, 1.0, 0.0,
                 2.0 * pi),
        Cone({0.0, 0.0, 0.0}, {0.0, 0.0, 2.0}, {1.5, 0.0, 0.0}, 0.0, 1.5, 0.0,
             2.0 * pi),
        unit_sphere(-0.5, 1.0, 2.0 * pi),
        Paraboloid({0.0, 0.0, 0.0}, {0.0, 0.0, 2.0}, {1.0, 0.0, 0.0}, 1.0, 0.0,
                   2.0 * pi)};
    const ThermalMesh two = unit_shell({0.0, 0.5, 1.0}, {0.0, 1.0});
    const ThermalMesh four =
        unit_shell({0.0, 0.25, 0.5, 0.75, 1.0}, {0.0, 1.0});
    for (const Primitive& primitive : primitives) {
        REQUIRE(link_value(primitive, two, 0U, 1U) ==
                Catch::Approx(2.0 * link_value(primitive, four, 0U, 1U))
                    .epsilon(1e-12));
    }
}

// NOLINTEND(readability-function-cognitive-complexity)
