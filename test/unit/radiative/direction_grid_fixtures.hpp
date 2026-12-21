#pragma once

// Helpers of the tests of the direction grid and of what bins on it: directions
// spread over the sphere, quadrature over the cells of a DirectionGrid, and a
// distant sphere whose view factor from a plate is known in closed form.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/radiative/direction_grid.hpp"

namespace direction_grid_fixtures {

using pycanha::Vector2D;
using pycanha::Vector3D;
using pycanha::radiative::DirectionGrid;

// Points spread evenly over the sphere (a Fibonacci lattice): directions in
// no special relation to the grid.
[[nodiscard]] inline std::vector<Vector3D> fibonacci_directions(
    std::size_t count) {
    std::vector<Vector3D> directions;
    directions.reserve(count);
    const double golden_angle = std::numbers::pi * (3.0 - std::sqrt(5.0));
    for (std::size_t index = 0; index < count; ++index) {
        const double height =
            1.0 - ((2.0 * (static_cast<double>(index) + 0.5)) /
                   static_cast<double>(count));
        const double ring = std::sqrt(std::max(1.0 - (height * height), 0.0));
        const double angle = golden_angle * static_cast<double>(index);
        directions.emplace_back(ring * std::cos(angle), ring * std::sin(angle),
                                height);
    }
    return directions;
}

// The corner of a cell's square with the smallest u and v.
[[nodiscard]] inline Vector2D cell_origin(const DirectionGrid& grid,
                                          std::uint32_t bin) {
    const double side = 2.0 / static_cast<double>(grid.resolution());
    const std::uint32_t column = bin % grid.resolution();
    const std::uint32_t row = bin / grid.resolution();
    return {-1.0 + (side * static_cast<double>(column)),
            -1.0 + (side * static_cast<double>(row))};
}

// Calls visit(direction) at the midpoints of a samples x samples sub-grid
// of a cell's square: equal solid angles, since the map is equal-area.
template <typename Visit>
void visit_cell(const DirectionGrid& grid, std::uint32_t bin, int samples,
                const Visit& visit) {
    const Vector2D origin = cell_origin(grid, bin);
    const double step = 2.0 / static_cast<double>(grid.resolution()) /
                        static_cast<double>(samples);
    for (int row = 0; row < samples; ++row) {
        for (int column = 0; column < samples; ++column) {
            visit(DirectionGrid::direction(
                origin.x() + (step * (static_cast<double>(column) + 0.5)),
                origin.y() + (step * (static_cast<double>(row) + 0.5))));
        }
    }
}

// The share of a Lambertian emitter's power that leaves through each cell:
// (1/pi) times the integral of max(n . d, 0) over the cell, which with
// dOmega = pi du dv is the integral of max(n . d, 0) du dv.
[[nodiscard]] inline std::vector<double> lambert_shares(
    const DirectionGrid& grid, const Vector3D& normal, int samples) {
    const double step = 2.0 / static_cast<double>(grid.resolution()) /
                        static_cast<double>(samples);
    std::vector<double> shares(grid.num_bins(), 0.0);
    for (std::uint32_t bin = 0; bin < grid.num_bins(); ++bin) {
        double share = 0.0;
        visit_cell(grid, bin, samples, [&](const Vector3D& direction) {
            share += std::max(normal.dot(direction), 0.0) * step * step;
        });
        shares[bin] = share;
    }
    return shares;
}

// The fraction of each cell's solid angle inside a cone: what a distant
// sphere of angular radius `half_angle` centred on `axis` covers of it.
[[nodiscard]] inline std::vector<double> cone_coverage(
    const DirectionGrid& grid, const Vector3D& axis, double half_angle,
    int samples) {
    const double cos_half = std::cos(half_angle);
    const double per_sample =
        1.0 / static_cast<double>(samples) / static_cast<double>(samples);
    std::vector<double> coverage(grid.num_bins(), 0.0);
    for (std::uint32_t bin = 0; bin < grid.num_bins(); ++bin) {
        double inside = 0.0;
        visit_cell(grid, bin, samples, [&](const Vector3D& direction) {
            inside += axis.dot(direction) >= cos_half ? per_sample : 0.0;
        });
        coverage[bin] = inside;
    }
    return coverage;
}

[[nodiscard]] inline double dot(std::span<const double> lhs,
                                std::span<const double> rhs) {
    double sum = 0.0;
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        sum += lhs[index] * rhs[index];
    }
    return sum;
}

// A distant sphere of angular radius 25 degrees whose centre is 40 degrees
// off the normal of a plate facing +z: fully above the plate's horizon, so
// the plate's view factor to it is sin^2(25) cos(40).
inline constexpr double sphere_half_angle = 25.0 * std::numbers::pi / 180.0;
inline constexpr double sphere_tilt = 40.0 * std::numbers::pi / 180.0;

[[nodiscard]] inline Vector3D sphere_axis() {
    return {std::sin(sphere_tilt), 0.0, std::cos(sphere_tilt)};
}

[[nodiscard]] inline double sphere_view_factor() {
    const double sine = std::sin(sphere_half_angle);
    return sine * sine * std::cos(sphere_tilt);
}

// The view factor to the sphere as a tally of resolution `resolution` gives
// it for an exact cosine law: the per-cell shares folded with the per-cell
// coverage, each cell's escapes taken as spread evenly over it.
[[nodiscard]] inline double binned_sphere_view_factor(
    std::uint32_t resolution) {
    const DirectionGrid grid(resolution);
    return dot(lambert_shares(grid, Vector3D(0.0, 0.0, 1.0), 16),
               cone_coverage(grid, sphere_axis(), sphere_half_angle, 16));
}

}  // namespace direction_grid_fixtures
