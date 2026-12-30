#pragma once

#include <array>
#include <functional>
#include <span>
#include <vector>

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"

namespace pycanha::conduction {

/**
 * @brief An in-plane conductor between two adjacent face pairs of one item.
 *
 * Face pairs are the linear indices of the ThermalMesh face-pair grid,
 * @c k = i + j * (n1 - 1) with direction 1 varying fastest, and the link
 * always joins the SAME side of both face pairs: side 1 and side 2 are two
 * separate conducting sheets, each with its own thickness and bulk material.
 * When both sides of a face pair carry the same node number the two sheets end
 * up as parallel conductors of that node pair, which is exactly the
 * "a dual-surfaced node conducts through t1 + t2" rule.
 */
struct FacePairLink {
    pycanha::MeshIndex face_pair_a = 0;
    pycanha::MeshIndex face_pair_b = 0;
    /// 1 or 2: which of the two sheets this conductor belongs to.
    unsigned side = 1U;
    /// W/K; per unit conductivity, W/K per W/(m K), for a sheet whose
    /// conductivity follows a table (BulkTables::FORMULAS).
    double conductance = 0.0;
};

/**
 * @brief In-plane conductors of one item's face-pair grid.
 *
 * Pure geometry and material: no model, no nodes, no node numbers. A side
 * contributes only when it is conductively active and carries both a bulk
 * material with non-zero conductivity and a non-zero thickness; with
 * options.bulk_tables = FORMULAS, a material that names a conductivity table
 * gives its links per unit conductivity, whatever its number. A Triangle and
 * a Quadrilateral take the far field of each face pair (cell_far_field) -- the
 * fan parametrisation is not orthogonal and the bilinear patch's face pairs
 * vary in width, so no closed form applies to either -- while a Cube and a
 * TriangularPrism are cutter-only and produce nothing at all.
 *
 * The link between two face pairs is two Fourier half-resistances in series,
 * each measured from its own face pair's reference line to the shared edge.
 * The reference line is the midpoint of the face pair's cut interval in the
 * primitive's native parameter, which is what makes the half-resistances of a
 * chain telescope into the single analytic resistance between its two ends.
 *
 * A disc and a cone of varying radius, whose face pairs unroll to annular
 * sectors, follow ESATAN-TMS's far-field method instead, the one its
 * Workbench User Manual describes for lumped-parameter conductors: the heat
 * enters a face pair where its boundary is farthest from the shared edge, and
 * the half-resistance runs from the face pair's mean temperature to that
 * edge. Along the meridian that puts the reference line at the band's
 * mean potential (MeridianProfile::reference_potential), and a chain still
 * telescopes; around the axis it has a closed form. Near the centre of a disc
 * or the apex of a cone it departs most from the midpoint form. The face
 * pairs of a sphere and a paraboloid do not unroll: the same field is solved
 * on each (surface_far_field), as on a triangle's or a quadrilateral's
 * (cell_far_field).
 *
 * A full revolution of only two face pairs joins them along both seams, which
 * count as one interface: each seam carries the link of the halves beside it.
 */
[[nodiscard]] std::vector<FacePairLink> intra_primitive_links(
    const gmm::Primitive& primitive, const gmm::ThermalMesh& thermal_mesh,
    const TmmBuildOptions& options);

/// Receives the links one by one, in the order intra_primitive_links returns
/// them.
using LinkSink = std::function<void(const FacePairLink&)>;

/**
 * @brief The same links as intra_primitive_links, handed to @p links as they
 * are computed instead of collected: a large face-pair grid produces a few
 * links per face pair, too many to hold at once.
 */
void for_each_intra_primitive_link(const gmm::Primitive& primitive,
                                   const gmm::ThermalMesh& thermal_mesh,
                                   const TmmBuildOptions& options,
                                   const LinkSink& links);

/**
 * @brief What a cut leaves of the two face pairs one in-plane link joins, in
 * the item's own frame.
 */
struct CutLinkGeometry {
    /// The straight pieces of the shared edge that both face pairs still
    /// border, each as its two end points.
    std::span<const std::array<Point3D, 2>> shared_edge;
    /// Area-weighted centroid of what survives of face pair a and of b.
    std::array<Point3D, 2> centroid{Point3D{0.0, 0.0, 0.0},
                                    Point3D{0.0, 0.0, 0.0}};
    /// Area-weighted centroid of the whole face pair a and of b, taken from
    /// the same kind of triangulation as @c centroid, so that a face pair the
    /// cut leaves whole has both equal.
    std::array<Point3D, 2> whole_centroid{Point3D{0.0, 0.0, 0.0},
                                          Point3D{0.0, 0.0, 0.0}};
};

/**
 * @brief The conductance of an in-plane link once a cut has trimmed one or
 * both of its face pairs.
 *
 * The link's own conductance, times what the cut leaves of a simple estimate
 * of it -- two half-resistances in series, each from a face pair's reference
 * to the shared edge -- when
 * - the transverse extent is taken over the pieces of the shared edge that
 *   survive, instead of the whole edge;
 * - each reference moves, along the link, as far as the cut moves the face
 *   pair's centroid. A face pair the cut leaves whole keeps its reference.
 * So a cut that takes almost nothing leaves the link almost as it was.
 *
 * For a surface of revolution (and the rectangle) both are measured in the
 * profile's coordinates: the angle or in-plane length around the axis, the
 * potential along the meridian. A cut along constant-parameter lines of a
 * rectangle or a cylinder leaves face pairs that are face pairs of a finer
 * grid, and the conductance is then exactly that grid's. A Triangle or a
 * Quadrilateral goes through the discrete shared-edge form, from the moved
 * reference points to the midpoint of the surviving pieces. Elsewhere the
 * result is an estimate, not a solution of the field in what is left. It is a
 * poor one along the meridian of a disc or a cone when a cut takes a large part
 * of a face pair that is wide around the axis: the centroid of a wide sector
 * lies nearer the axis than the sector does.
 *
 * @p link is the link of the whole face pairs, as intra_primitive_links gives
 * it (per unit conductivity where that is). Returns zero when nothing of the
 * shared edge survives or the link does not conduct.
 */
[[nodiscard]] double cut_link_conductance(const gmm::Primitive& primitive,
                                          const gmm::ThermalMesh& thermal_mesh,
                                          const FacePairLink& link,
                                          const CutLinkGeometry& cut);

/**
 * @brief The shape factor [-] of an in-plane link touching face pairs a cut
 * leaves in part, as ESATAN takes it: in series, the far fields of what the
 * cut keeps of its two face pairs (cell_far_field on a flat primitive,
 * surface_far_field on a curved one, `kept` telling which points of the
 * primitive's frame survive). A side conducts it times its conductivity and
 * thickness.
 *
 * @p link comes as intra_primitive_links gives it: from the high side of its
 * first face pair to the low side of the second; its conductance is not read.
 * Returns zero when nothing of one face pair or of the shared edge is kept.
 * On a full revolution of two face pairs, joined along both seams, each seam
 * takes the half of each face pair next to it, as the uncut links do.
 */
[[nodiscard]] double far_field_cut_shape(
    const gmm::Primitive& primitive, const gmm::ThermalMesh& thermal_mesh,
    const TmmBuildOptions& options, const FacePairLink& link,
    const std::function<bool(const Point3D&)>& kept);

/**
 * @brief Conductance through the thickness of one face pair of @p pair_area,
 * as the mesh's gmm::ThroughThickness setting asks for it.
 *
 * ConductiveSides and Bulk: the two half-slabs in series, A / (t1/k1 +
 * t2/k2); zero when a side has no bulk material or zero conductivity, or,
 * for ConductiveSides, when a side does not conduct, and for Bulk, when a
 * side is inactive. Effective: through_conductance * A when both sides are
 * active. None: zero. A zero simply produces no conductor. The numbers of the
 * materials are used, not their tables.
 */
[[nodiscard]] double through_thickness_conductance(
    const gmm::ThermalMesh& thermal_mesh, double pair_area);

/// One face pair along a boundary edge of an item's face-pair grid.
struct EdgeCell {
    pycanha::MeshIndex face_pair = 0;
    /// The ends of its piece of the edge, in the item's own frame.
    std::array<Point3D, 2> ends{Point3D{0.0, 0.0, 0.0}, Point3D{0.0, 0.0, 0.0}};
    /// The point of the edge halfway along the face pair, on the surface.
    Point3D middle{0.0, 0.0, 0.0};
    /// The conductance from the face pair's reference to its piece of the
    /// edge per unit conductivity-thickness: a sheet of conductivity k and
    /// thickness t gives k * t * factor [W/K].
    double factor = 0.0;
    /// Whether the face pair is a flat cell with straight edges (on a
    /// rectangle, a triangle or a quadrilateral), whose far field to part of
    /// its edge cell_far_field gives.
    bool flat = false;
    /// The flat cell's corners, in the item's own frame, turned as
    /// cell_far_field reads them: its piece of the edge from corners[3] to
    /// corners[2].
    std::array<Point3D, 4> corners{};
};

/**
 * @brief The face pairs along one edge of an item's face-pair grid, with the
 * half-conductances the in-plane conductors measure to it.
 *
 * @p direction 1 is an edge where the direction-1 parameter is at its start
 * (or its end, with @p at_end), so it runs along direction 2; 2 the other
 * way. Each half is the one intra_primitive_links would take to an edge in
 * that place: from the face pair's reference line on a surface of revolution
 * or a rectangle -- the far-field form on the straight edge of a disc or a
 * cone of varying radius -- and from its reference point on a triangle or a
 * quadrilateral. Empty for a primitive with no faces, for the seam of a full
 * revolution, which is no edge, and for an edge that is a point (a disc's
 * centre, an apex).
 */
[[nodiscard]] std::vector<EdgeCell> boundary_edge_cells(
    const gmm::Primitive& primitive, const gmm::ThermalMesh& thermal_mesh,
    unsigned direction, bool at_end);

/**
 * @brief Radiative conductor [m^2] through the thickness of one face pair:
 * through_emittance * A for ThroughThickness::Effective when both sides are
 * active, zero otherwise.
 */
[[nodiscard]] double through_thickness_radiative(
    const gmm::ThermalMesh& thermal_mesh, double pair_area);

}  // namespace pycanha::conduction
