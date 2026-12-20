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
 * on a disc). options.solid_cell_divisions chooses the exact far field or
 * ESATAN-TMS's discretisation of it (see TmmBuildOptions).
 */
[[nodiscard]] std::vector<SolidLink> lumped_solid_links(
    const gmm::LumpedSolid& solid, const TmmBuildOptions& options = {});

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
