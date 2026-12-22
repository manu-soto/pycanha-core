#pragma once

#include <cstddef>
#include <functional>

#include "pycanha-core/conduction/cell_far_field.hpp"
#include "pycanha-core/globals.hpp"

namespace pycanha::conduction {

/// The surface of a curved face pair, or of a piece of it: its point at the
/// fractions (along, across) of its two sides, the held edge at across = 1.
using CellSurface = std::function<Point3D(double along, double across)>;

/**
 * @brief The far field of a face pair of any surface to its whole edge at
 * across = 1, per unit conductivity-thickness [-]: cell_far_field on linear
 * triangles between points of the surface, which is ESATAN-TMS's own
 * discretisation of a curved shell. Returns 0 when the edge is a point.
 *
 * @throws std::invalid_argument when @p divisions is zero.
 */
[[nodiscard]] double surface_far_field(
    const CellSurface& surface,
    std::size_t divisions = CELL_FAR_FIELD_DIVISIONS);

/**
 * @brief The far field of what a cut keeps of it, `kept` telling which points
 * survive, as cell_far_field takes a cut cell. Returns 0 when nothing of the
 * face pair or of the edge is kept.
 */
[[nodiscard]] double surface_far_field(
    const CellSurface& surface, const PointFilter& kept,
    std::size_t divisions = CUT_FAR_FIELD_DIVISIONS);

}  // namespace pycanha::conduction
