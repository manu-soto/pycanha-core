#pragma once

#include <array>
#include <cstddef>
#include <functional>

#include "pycanha-core/globals.hpp"

namespace pycanha::conduction {

/// Cells along each side of the grid cell_far_field solves on: ESATAN's.
inline constexpr std::size_t CELL_FAR_FIELD_DIVISIONS = 12;

/**
 * @brief ESATAN's far-field half-conductance of a flat four-sided cell to a
 * segment of one of its edges, per unit conductivity-thickness [-].
 *
 * The far-field method (ESATAN-TMS Workbench User Manual 8.1.5.1.1): the
 * segment is held at zero temperature, a unit heat flow enters at the
 * boundary point the greatest thermal distance from it, and the conductance
 * is that heat over the cell's mean temperature. By reciprocity that is the
 * cell's area over the temperature at that point of the field a unit heat
 * generation per unit area makes, and the point is where that field peaks on
 * the boundary, which is what is solved: linear triangles on a `divisions` x
 * `divisions` grid of the cell's bilinear map, the diagonals alternating, the
 * segment's ends added to the grid.
 *
 * @param corners The cell's corners in order round it, its edge to the
 * segment running from corners[3] to corners[2]; a triangle repeats a corner.
 * The cell is taken as flat.
 * @param from, to The segment's ends as fractions of that edge.
 * @return 0 for a cell or an edge of no extent.
 * @throws std::invalid_argument unless 0 <= from < to <= 1 and divisions > 0.
 */
[[nodiscard]] double cell_far_field(
    const std::array<Point3D, 4>& corners, double from = 0.0, double to = 1.0,
    std::size_t divisions = CELL_FAR_FIELD_DIVISIONS);

/// Which points of space a cut keeps, in the frame of the corners given.
using PointFilter = std::function<bool(const Point3D&)>;

/**
 * @brief The far field of what a cut keeps of a flat cell: as above, on the
 * triangles of the same grid whose centroid `kept` keeps. The flow enters
 * where the field peaks on the boundary of what is kept. Returns 0 when
 * nothing of the cell or of the segment is kept.
 */
[[nodiscard]] double cell_far_field(
    const std::array<Point3D, 4>& corners, double from, double to,
    const PointFilter& kept, std::size_t divisions = CELL_FAR_FIELD_DIVISIONS);

}  // namespace pycanha::conduction
