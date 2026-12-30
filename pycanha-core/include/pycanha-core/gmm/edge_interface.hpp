#pragma once

#include <string>

#include "pycanha-core/globals.hpp"

namespace pycanha::gmm {

/**
 * @brief A fused joint between two shells along a stretch of an edge they
 * share (ESATAN-TMS's DEFINE_CONDUCTIVE_INTERFACE with connect_type =
 * "FUSED").
 *
 * The conduction build links the face pairs of one shell only; a fused
 * interface names two items of the model and the straight stretch to join,
 * from @c start to @c end, in the frame of @c first (its own coordinates,
 * before its transform). Every pair of edge cells of the two items whose
 * segments along the stretch overlap gets one conductor, the two cells'
 * halves in series, each from the cell's reference to its edge as the
 * in-plane conductors of the item measure it (see
 * conduction::boundary_edge_cells). Of a cut item only what the cuts leave
 * is joined: the pieces of the edge both items still have, each half the far
 * field of what is left of its cell to them.
 */
struct EdgeInterface {
    std::string name;
    /// Names of two GeometryItem of the model.
    std::string first;
    std::string second;
    Point3D start{0.0, 0.0, 0.0};
    Point3D end{0.0, 0.0, 0.0};
};

}  // namespace pycanha::gmm
