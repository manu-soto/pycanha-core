// The equal-area octahedral direction grid (DirectionGrid): its map and
// inverse, the solid angle of its cells measured on the sphere, its cell
// numbering and nesting, and how a quantity binned on it converges.

#include <Eigen/Dense>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <vector>

#include "direction_grid_fixtures.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/radiative/direction_grid.hpp"

namespace rad = pycanha::radiative;
using direction_grid_fixtures::binned_sphere_view_factor;
using direction_grid_fixtures::cell_origin;
using direction_grid_fixtures::fibonacci_directions;
using direction_grid_fixtures::sphere_view_factor;
using pycanha::Vector2D;
using pycanha::Vector3D;

namespace {

// Solid angle of the spherical triangle (a, b, c), unit vectors.
[[nodiscard]] double triangle_solid_angle(const Vector3D& first,
                                          const Vector3D& second,
                                          const Vector3D& third) {
    const double triple = std::abs(first.dot(second.cross(third)));
    const double denominator =
        1.0 + first.dot(second) + second.dot(third) + third.dot(first);
    return 2.0 * std::atan2(triple, denominator);
}

// A cell's solid angle, measured on the sphere: its square cut into
// samples x samples small squares whose mapped corners span two spherical
// triangles each.
[[nodiscard]] double cell_solid_angle(const rad::DirectionGrid& grid,
                                      std::uint32_t bin, int samples) {
    const Vector2D origin = cell_origin(grid, bin);
    const double step = 2.0 / static_cast<double>(grid.resolution()) /
                        static_cast<double>(samples);
    const auto corner = [&](int column, int row) {
        return rad::DirectionGrid::direction(
            origin.x() + (step * static_cast<double>(column)),
            origin.y() + (step * static_cast<double>(row)));
    };
    double solid_angle = 0.0;
    for (int row = 0; row < samples; ++row) {
        for (int column = 0; column < samples; ++column) {
            const Vector3D low_left = corner(column, row);
            const Vector3D low_right = corner(column + 1, row);
            const Vector3D high_right = corner(column + 1, row + 1);
            const Vector3D high_left = corner(column, row + 1);
            solid_angle +=
                triangle_solid_angle(low_left, low_right, high_right);
            solid_angle +=
                triangle_solid_angle(low_left, high_right, high_left);
        }
    }
    return solid_angle;
}

}  // namespace

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

TEST_CASE("radiative direction grid: the square map and its inverse agree",
          "[radiative][direction_grid]") {
    std::vector<Vector3D> directions = fibonacci_directions(20'000);
    for (const Vector3D& axis :
         {Vector3D(1.0, 0.0, 0.0), Vector3D(-1.0, 0.0, 0.0),
          Vector3D(0.0, 1.0, 0.0), Vector3D(0.0, -1.0, 0.0),
          Vector3D(0.0, 0.0, 1.0), Vector3D(0.0, 0.0, -1.0)}) {
        directions.push_back(axis);
    }
    for (const Vector3D& direction : directions) {
        const Vector2D point = rad::DirectionGrid::square(direction);
        REQUIRE(std::abs(point.x()) <= 1.0);
        REQUIRE(std::abs(point.y()) <= 1.0);
        // The upper hemisphere is the diamond, the lower one its outside.
        REQUIRE((std::abs(point.x()) + std::abs(point.y()) <= 1.0 + 1e-15) ==
                (direction.z() >= 0.0));
        const Vector3D back =
            rad::DirectionGrid::direction(point.x(), point.y());
        REQUIRE((back - direction).norm() < 1e-12);
    }
    // Near the poles, where 1 - |z| would cancel: a direction 1e-6 rad off
    // +z lands that far from the centre of the square.
    const Vector3D near_pole(std::sin(1e-6), 0.0, std::cos(1e-6));
    REQUIRE(rad::DirectionGrid::square(near_pole).norm() > 0.0);
    REQUIRE((rad::DirectionGrid::direction(
                 rad::DirectionGrid::square(near_pole).x(),
                 rad::DirectionGrid::square(near_pole).y()) -
             near_pole)
                .norm() < 1e-12);
    // The other way round on the open square (its edge folds onto itself,
    // and its four corners are all the lower pole).
    const rad::DirectionGrid grid(64);
    for (std::uint32_t bin = 0; bin < grid.num_bins(); ++bin) {
        const Vector2D origin = cell_origin(grid, bin);
        const Vector2D centre = origin + Vector2D::Constant(1.0 / 64.0);
        const Vector3D direction =
            rad::DirectionGrid::direction(centre.x(), centre.y());
        REQUIRE(std::abs(direction.norm() - 1.0) < 1e-12);
        REQUIRE((rad::DirectionGrid::square(direction) - centre).norm() <
                1e-12);
    }
}

TEST_CASE("radiative direction grid: every cell holds the same solid angle",
          "[radiative][direction_grid]") {
    for (const std::uint32_t resolution : {1U, 2U, 3U, 8U}) {
        const rad::DirectionGrid grid(resolution);
        REQUIRE(grid.num_bins() == resolution * resolution);
        REQUIRE(grid.bin_solid_angle() * grid.num_bins() ==
                Catch::Approx(4.0 * std::numbers::pi).epsilon(1e-15));
        double total = 0.0;
        for (std::uint32_t bin = 0; bin < grid.num_bins(); ++bin) {
            // Measured on the sphere, independently of the map's Jacobian:
            // the triangulation's own error stays below 1e-4 at 48 x 48.
            const double solid_angle = cell_solid_angle(grid, bin, 48);
            REQUIRE(solid_angle ==
                    Catch::Approx(grid.bin_solid_angle()).epsilon(2e-4));
            total += solid_angle;
        }
        // The cells tile the sphere once: no gap, no overlap.
        REQUIRE(total == Catch::Approx(4.0 * std::numbers::pi).epsilon(1e-9));
    }
}

TEST_CASE("radiative direction grid: cells, centres and nested resolutions",
          "[radiative][direction_grid]") {
    for (const std::uint32_t resolution : {1U, 2U, 3U, 5U, 8U, 16U}) {
        const rad::DirectionGrid grid(resolution);
        for (std::uint32_t bin = 0; bin < grid.num_bins(); ++bin) {
            REQUIRE(grid.bin(grid.center(bin)) == bin);
        }
    }
    // A cell of resolution n is the union of 2 x 2 cells of resolution 2n.
    const std::vector<Vector3D> directions = fibonacci_directions(5'000);
    for (const std::uint32_t coarse_side : {1U, 2U, 4U, 8U, 16U}) {
        const rad::DirectionGrid coarse(coarse_side);
        const rad::DirectionGrid fine(2 * coarse_side);
        for (const Vector3D& direction : directions) {
            const std::uint32_t fine_bin = fine.bin(direction);
            const std::uint32_t column = (fine_bin % (2 * coarse_side)) / 2;
            const std::uint32_t row = (fine_bin / (2 * coarse_side)) / 2;
            REQUIRE(coarse.bin(direction) == (row * coarse_side) + column);
        }
    }
    // The numbering: the column runs along u (+x), the row along v (+y).
    const rad::DirectionGrid two(2);
    REQUIRE(two.bin(Vector3D(1.0, 1.0, 1.0)) == 3);
    REQUIRE(two.bin(Vector3D(-1.0, 1.0, 1.0)) == 2);
    REQUIRE(two.bin(Vector3D(1.0, -1.0, 1.0)) == 1);
    REQUIRE(two.bin(Vector3D(-1.0, -1.0, -1.0)) == 0);
    // A direction's length does not matter.
    const rad::DirectionGrid grid(16);
    for (const Vector3D& direction : directions) {
        REQUIRE(grid.bin(3.5 * direction) == grid.bin(direction));
    }

    REQUIRE_THROWS_AS(rad::DirectionGrid(0), std::invalid_argument);
    REQUIRE_THROWS_AS(
        rad::DirectionGrid(rad::DirectionGrid::max_resolution + 1),
        std::invalid_argument);
    REQUIRE_THROWS_AS(grid.center(grid.num_bins()), std::out_of_range);
    REQUIRE_THROWS_AS(rad::DirectionGrid::square(Vector3D::Zero()),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(rad::DirectionGrid::direction(1.5, 0.0),
                      std::invalid_argument);
}

TEST_CASE(
    "radiative direction grid: a binned cosine law folded with a distant "
    "sphere converges to the view factor",
    "[radiative][direction_grid]") {
    // Binning takes a cell's escapes as spread evenly over it; only cells
    // the sphere's limb crosses notice, so the error falls as the square of
    // the cell size: about a quarter per doubling of the resolution.
    const double exact = sphere_view_factor();
    double previous_error = 1.0;
    for (const std::uint32_t resolution : {4U, 8U, 16U, 32U, 64U}) {
        const double error =
            std::abs(binned_sphere_view_factor(resolution) - exact) / exact;
        REQUIRE(error < 0.4 * previous_error);
        previous_error = error;
    }
    REQUIRE(previous_error < 2e-3);
}

// NOLINTEND(readability-function-cognitive-complexity)
