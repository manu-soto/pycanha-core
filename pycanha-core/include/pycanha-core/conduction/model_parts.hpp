#pragma once

#include <span>
#include <vector>

#include "pycanha-core/conduction/network_part.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/edge_interface.hpp"
#include "pycanha-core/gmm/lumped_solid.hpp"
#include "pycanha-core/gmm/non_geometric_node.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"

namespace pycanha::gmm {
class GeometryModel;
}  // namespace pycanha::gmm

namespace pycanha::conduction {

/// One conductor of a lumped solid: its two nodes and its geometric factor,
/// area over length [m], which the bulk's conductivity multiplies.
struct SolidLink {
    NodeNum node_a = 0;
    NodeNum node_b = 0;
    double factor = 0.0;
};

/**
 * @brief Every conductor between the nodes of a lumped solid.
 *
 * A box: between the middles of two neighbouring cells, the shared face's
 * area over their distance; from a cell's middle to each of its boundary
 * faces, the face's area over half the cell. A cylinder, whose cells are
 * annular sectors extruded along the axis: along the axis, the end's area
 * over the cell's length to the next cell and over half of it to an end
 * face; across the axis, the far-field conductance of the cross-section to
 * the arc it shares with its curved face or with the next ring, two rings in
 * series, times the cell's length; around the axis, and to the flat faces of
 * a sector, the far-field conductance to the straight edge, two neighbours
 * in series (two seams joining two cells of a whole revolution share it, as
 * on a disc). The solid's section_divisions chooses the exact far field or
 * ESATAN-TMS's discretisation of it.
 */
[[nodiscard]] std::vector<SolidLink> lumped_solid_links(
    const gmm::LumpedSolid& solid);

/**
 * @brief The far-field conductance of an annular sector to one of its arcs,
 * per unit conductivity-thickness.
 *
 * The sector has angle @p span and radii beta * R and R. The heat enters
 * through the inner arc (or at the centre when beta is zero) and leaves
 * through the outer one with @p to_outer; through the outer arc and leaves
 * through the inner one otherwise (beta > 0). The conductance is that heat
 * over the rise of the sector's mean temperature above the arc it leaves by.
 * The temperature is linear in ln(r), so the exact value is span over the
 * arc's potential minus the area-mean potential, the reference of the
 * in-plane links along a disc's radius. With @p divisions > 0 the field is
 * solved instead with linear triangles on a polar mesh of `divisions` cells
 * along the radius and around (see gmm::LumpedSolid::section_divisions).
 *
 * @throws std::invalid_argument for an angle outside (0, 2 pi], a ratio
 *         outside [0, 1), or the inner arc of a sector that reaches the
 *         centre.
 */
[[nodiscard]] double sector_arc_conductance(double span, double beta,
                                            bool to_outer,
                                            std::size_t divisions = 0U);

/**
 * @brief The network part of a node without geometry: the node, with its
 * capacity and at its position (in the root frame), weight zero.
 */
[[nodiscard]] NetworkPart non_geometric_part(
    const gmm::NonGeometricNode& node, const TmmBuildOptions& options = {});

/**
 * @brief The network part of a lumped solid: its volume nodes with their
 * capacities, its surface nodes with none, and its conductors. @p to_root
 * places the solid's frame in the root frame.
 */
[[nodiscard]] NetworkPart lumped_solid_part(
    const gmm::LumpedSolid& solid, const gmm::CoordinateTransformation& to_root,
    const TmmBuildOptions& options = {});

/**
 * @brief The parts a geometry model adds beside its items: one per node
 * without geometry, per lumped solid and per edge interface, in that order.
 * The items an interface joins are found by name in the model's scene.
 */
[[nodiscard]] std::vector<NetworkPart> model_parts(
    const gmm::GeometryModel& gmm, const TmmBuildOptions& options = {});

}  // namespace pycanha::conduction
