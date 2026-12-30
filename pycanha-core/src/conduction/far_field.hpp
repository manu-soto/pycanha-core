#pragma once

#include <array>
#include <span>
#include <vector>

#include "pycanha-core/conduction/cell_far_field.hpp"
#include "pycanha-core/conduction/surface_far_field.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"

namespace pycanha::conduction::detail {

// Conductance, per unit conductivity-thickness, from one straight edge of an
// annular sector -- radii beta * R and R, angle `angle` -- to the sector, by
// ESATAN-TMS's far-field method: the heat enters at the outer corner of the
// opposite edge and the conductance is that heat over the rise of the
// area-averaged temperature above the edge. The closed form the in-plane
// links of a disc and a cone use (links.cpp).
[[nodiscard]] double sector_edge_conductance(double beta, double angle);

// A piece of an edge, from its low end to its high one: as fractions of the
// edge, or as places along a stretch.
using EdgePiece = std::array<double, 2>;

// The far field of a cell, or of what `kept` leaves of it (all of it when
// empty), to several pieces of its edge held together. As cell_far_field, but
// the pieces already say what of the edge is there, so `kept` is not asked
// about it. Returns 0 without a piece.
[[nodiscard]] double far_field_to_pieces(const std::array<Point3D, 4>& corners,
                                         std::span<const EdgePiece> pieces,
                                         const PointFilter& kept);
[[nodiscard]] double far_field_to_pieces(const CellSurface& surface,
                                         std::span<const EdgePiece> pieces,
                                         const PointFilter& kept);

// The far field of the face pair `face_pair` that boundary_edge_cells() gives
// for the edge `direction`, `at_end`, or of what `kept`, in the frame of the
// primitive, leaves of it, to pieces of that edge: fractions from ends[0] to
// ends[1] of its EdgeCell.
[[nodiscard]] double edge_far_field(const gmm::Primitive& primitive,
                                    const gmm::ThermalMesh& thermal_mesh,
                                    unsigned direction, bool at_end,
                                    MeshIndex face_pair,
                                    std::span<const EdgePiece> pieces,
                                    const PointFilter& kept);

// What a cut leaves of a face pair on an edge of its item's grid.
struct KeptEdge {
    // The pieces of its edge, in order, as fractions from ends[0] to ends[1]
    // of its EdgeCell.
    std::vector<EdgePiece> pieces;
    // The far field of what is left of the face pair to them, per unit
    // conductivity-thickness.
    double factor = 0.0;
};

// What `kept`, in the frame of the primitive, leaves of the face pair
// `face_pair` that boundary_edge_cells() gives for the edge `direction`,
// `at_end`.
[[nodiscard]] KeptEdge kept_edge(const gmm::Primitive& primitive,
                                 const gmm::ThermalMesh& thermal_mesh,
                                 unsigned direction, bool at_end,
                                 MeshIndex face_pair, const PointFilter& kept);

}  // namespace pycanha::conduction::detail
