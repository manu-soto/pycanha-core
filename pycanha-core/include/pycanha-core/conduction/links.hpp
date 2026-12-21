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
 * a Quadrilateral go through the discrete shared-edge path -- the fan
 * parametrisation is not orthogonal and the bilinear patch's face pairs vary
 * in width, so no closed form applies to either -- while a Cube and a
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
 * enters a face pair at the point of its boundary farthest from the shared
 * edge, and the half-resistance runs from the face pair's mean temperature to
 * that edge. Along the meridian that puts the reference line at the band's
 * mean potential (MeridianProfile::reference_potential), and a chain still
 * telescopes; around the axis it has a closed form. Near the centre of a disc
 * or the apex of a cone it departs most from the midpoint form.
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
 * The link keeps the form intra_primitive_links gives it -- two
 * half-resistances in series, each from a face pair's reference to the shared
 * edge -- with two changes:
 * - the transverse extent is taken over the pieces of the shared edge that
 *   survive, instead of the whole edge;
 * - each reference moves, along the link, as far as the cut moves the face
 *   pair's centroid. A face pair the cut leaves whole keeps its reference.
 *
 * For a surface of revolution (and the rectangle) both are measured in the
 * profile's coordinates: the angle or in-plane length around the axis, the
 * potential along the meridian. A cut along constant-parameter lines leaves
 * face pairs that are face pairs of a finer grid, and the conductance is then
 * exactly that grid's. A Triangle or a Quadrilateral goes through the
 * discrete shared-edge form, from the moved reference points to the midpoint
 * of the surviving pieces. Elsewhere the result is the same estimate the
 * uncut grid makes, not a solution of the field in what is left.
 *
 * @p link gives the face pairs and the side, its conductance is not read.
 * Returns zero when nothing of the shared edge survives or the side does not
 * conduct. Like intra_primitive_links, a side whose conductivity follows a
 * table (options.bulk_tables = FORMULAS) gives the conductance per unit
 * conductivity.
 */
[[nodiscard]] double cut_link_conductance(const gmm::Primitive& primitive,
                                          const gmm::ThermalMesh& thermal_mesh,
                                          const TmmBuildOptions& options,
                                          const FacePairLink& link,
                                          const CutLinkGeometry& cut);

/**
 * @brief Conductance through the thickness of one face pair of @p pair_area.
 *
 * The two half-slabs are in series: A / (t1/k1 + t2/k2). Returns zero when a
 * side is conductively inactive, has no bulk material, or has zero thickness
 * or conductivity — such a pair simply produces no conductor.
 */
[[nodiscard]] double through_thickness_conductance(
    const gmm::ThermalMesh& thermal_mesh, double pair_area);

}  // namespace pycanha::conduction
