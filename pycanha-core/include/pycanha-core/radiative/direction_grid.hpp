#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>

#include "pycanha-core/globals.hpp"

namespace pycanha::radiative {

// A grid of directions: the unit sphere cut into resolution x resolution
// cells of EQUAL solid angle, 4 pi / resolution^2 each, for binning
// directions in a kernel and reading the bins back on the host.
//
// The sphere is folded onto the square [-1, 1]^2 by the equal-area
// octahedral map. The upper hemisphere (z >= 0) fills the diamond
// |u| + |v| <= 1 and the lower one the four corners outside it; in each
// octant the distance |u| + |v| from the centre (2 minus it below the
// equator) is sqrt(1 - |z|), and the share of it that lies along v is the
// azimuth atan2(|y|, |x|) over pi / 2. The map's Jacobian is constant,
// dOmega = pi du dv, so every square cell of the grid holds the same solid
// angle and a uniform sub-grid of a cell's square samples the cell's
// directions uniformly. The cells of a resolution n are unions of 2 x 2
// cells of resolution 2n. Cells are numbered row by row, bin = j n + i, with
// i the column along u and j the row along v.
//
// Why this grid: a direction is binned with one square root, one arctangent
// and no table, which is what a kernel can afford on every path it bins;
// any resolution is allowed, not only the sizes of a recursive subdivision;
// and no cell degenerates at the poles as the cells of a latitude-longitude
// grid do. Cells are not round: the widest are about twice the diameter of a
// spherical cap of the same solid angle.
//
// A kernel that bins in single precision with the same formulas may put a
// direction within a few float roundings of a cell boundary in the
// neighbouring cell there; the exchange kernel's escape-direction tally
// (EscapeTallyConfig) does.
class DirectionGrid {
  public:
    // 4096^2 = 16.8 M cells of about 0.05 degrees: far below anything a
    // Monte-Carlo tally resolves, and every cell index fits in 32 bits.
    static constexpr std::uint32_t max_resolution = 4096;

    explicit DirectionGrid(std::uint32_t resolution) : _resolution(resolution) {
        if (resolution == 0 || resolution > max_resolution) {
            throw std::invalid_argument(
                "pycanha::radiative: the direction grid needs a resolution "
                "from 1 to DirectionGrid::max_resolution");
        }
    }

    [[nodiscard]] std::uint32_t resolution() const noexcept {
        return _resolution;
    }
    [[nodiscard]] std::uint32_t num_bins() const noexcept {
        return _resolution * _resolution;
    }
    // Steradians of every cell.
    [[nodiscard]] double bin_solid_angle() const noexcept {
        const auto side = static_cast<double>(_resolution);
        return 4.0 * std::numbers::pi / (side * side);
    }

    // The point of the square a direction maps to (any nonzero length).
    [[nodiscard]] static Vector2D square(const Vector3D& direction) {
        const double norm = direction.norm();
        if (!(norm > 0.0)) {
            throw std::invalid_argument(
                "pycanha::radiative: a grid direction must be a nonzero "
                "vector");
        }
        const Vector3D unit = direction / norm;
        // sqrt(1 - |z|) written as sqrt((x^2 + y^2) / (1 + |z|)): the same for
        // a unit vector, without the cancellation of 1 - |z| near the poles.
        const double radius =
            std::sqrt(((unit.x() * unit.x()) + (unit.y() * unit.y())) /
                      (1.0 + std::abs(unit.z())));
        const double azimuth =
            std::atan2(std::abs(unit.y()), std::abs(unit.x())) /
            (std::numbers::pi / 2.0);
        double along_v = radius * azimuth;
        double along_u = radius - along_v;
        if (unit.z() < 0.0) {
            const double folded_u = 1.0 - along_v;
            along_v = 1.0 - along_u;
            along_u = folded_u;
        }
        // Signs as the kernel takes them (a negative zero counts as
        // positive), so that the two agree on the axes.
        return {unit.x() < 0.0 ? -along_u : along_u,
                unit.y() < 0.0 ? -along_v : along_v};
    }

    // The unit direction of a point of the square, u and v in [-1, 1]: the
    // inverse of square(), for the centre of a cell or a sub-grid of it.
    [[nodiscard]] static Vector3D direction(double square_u, double square_v) {
        const double abs_u = std::abs(square_u);
        const double abs_v = std::abs(square_v);
        if (!(abs_u <= 1.0) || !(abs_v <= 1.0)) {
            throw std::invalid_argument(
                "pycanha::radiative: a point of the grid's square needs u and "
                "v in [-1, 1]");
        }
        // Positive inside the diamond (upper hemisphere), negative outside.
        const double signed_distance = 1.0 - (abs_u + abs_v);
        const double radius = 1.0 - std::abs(signed_distance);
        const double azimuth =
            radius > 0.0
                ? (((abs_v - abs_u) / radius) + 1.0) * (std::numbers::pi / 4.0)
                : 0.0;
        const double sine =
            radius * std::sqrt(std::max(2.0 - (radius * radius), 0.0));
        return {std::copysign(std::cos(azimuth), square_u) * sine,
                std::copysign(std::sin(azimuth), square_v) * sine,
                std::copysign(1.0 - (radius * radius), signed_distance)};
    }

    // The cell a direction falls in.
    [[nodiscard]] std::uint32_t bin(const Vector3D& direction) const {
        const Vector2D point = square(direction);
        return (cell(point.y()) * _resolution) + cell(point.x());
    }

    // The direction of the centre of a cell's square.
    [[nodiscard]] Vector3D center(std::uint32_t bin) const {
        if (bin >= num_bins()) {
            throw std::out_of_range(
                "pycanha::radiative: the bin is outside the direction grid");
        }
        const auto side = static_cast<double>(_resolution);
        const std::uint32_t column = bin % _resolution;
        const std::uint32_t row = bin / _resolution;
        return direction(
            -1.0 + (((2.0 * static_cast<double>(column)) + 1.0) / side),
            -1.0 + (((2.0 * static_cast<double>(row)) + 1.0) / side));
    }

  private:
    // Column (or row) of a square coordinate; the edge u = 1 belongs to the
    // last cell.
    [[nodiscard]] std::uint32_t cell(double coordinate) const {
        const double scaled =
            (coordinate + 1.0) * 0.5 * static_cast<double>(_resolution);
        return std::min(static_cast<std::uint32_t>(std::max(scaled, 0.0)),
                        _resolution - 1);
    }

    std::uint32_t _resolution;
};

}  // namespace pycanha::radiative
