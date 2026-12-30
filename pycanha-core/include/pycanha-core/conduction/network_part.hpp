#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/tmm/bulk.hpp"

namespace pycanha {
class ThermalMathematicalModel;
class ThermalModel;
}  // namespace pycanha

namespace pycanha::conduction {

/// How a share of a conductance or of a capacity follows the temperature:
/// the share is its weight times the law at the temperatures of its nodes.
/// Only a material that names a table, built with BulkTables::FORMULAS,
/// gives laws.
struct BulkLaw {
    enum class Kind : std::uint8_t {
        /// 1: the share does not follow the temperature.
        CONSTANT,
        /// k(T) of one side's sheet, the conductivity table tables[0]; the
        /// weight is the in-plane conductance per unit conductivity [m].
        CONDUCTIVITY,
        /// 1 / (t1 / k1(T1) + t2 / k2(T2)) through the two sides, layer i
        /// with its conductivity table tables[i] at the temperature of the
        /// coupling's node i (the lower node number first) or, when
        /// tables[i] is empty, its number conductivity[i]; the weight is
        /// the area [m^2].
        THROUGH,
        /// cp(T), the specific-heat table tables[0]; the weight is the mass
        /// [kg].
        SPECIFIC_HEAT,
    };

    Kind kind{Kind::CONSTANT};
    std::array<std::string, 2> tables{};
    /// THROUGH: each layer's thickness [m] and, for a layer without a table,
    /// its conductivity [W/(m K)] (zero for a layer with one).
    std::array<double, 2> thickness{0.0, 0.0};
    std::array<double, 2> conductivity{0.0, 0.0};

    [[nodiscard]] bool operator==(const BulkLaw&) const = default;
};

/// Shares of conductances or capacities: the coupling entry or the node
/// position each belongs to, its law and its weight. Sorted by target, then
/// law, with one share per (target, law).
struct BulkShares {
    std::vector<std::int32_t> target;
    std::vector<std::int32_t> law;
    std::vector<double> weight;

    [[nodiscard]] std::size_t size() const noexcept { return target.size(); }
    [[nodiscard]] bool empty() const noexcept { return target.empty(); }
    void push_back(std::int32_t share_target, std::int32_t share_law,
                   double share_weight) {
        target.push_back(share_target);
        law.push_back(share_law);
        weight.push_back(share_weight);
    }
};

/**
 * @brief One geometry item's contribution to the conduction network.
 *
 * Built from the item's definition alone: exact thermal capacities (the
 * face pairs' exact areas, never a triangulation) and the same in-plane
 * conductances as intra_primitive_links, plus the through-thickness ones.
 * Nothing in it depends on other items, so parts are built independently and
 * merged by commit_network_parts.
 *
 * Nodes are sorted by number and unique. Couplings join two nodes of the
 * part by their position in node_numbers (index_1 < index_2), sorted by
 * (index_1, index_2) and unique: exactly the order the coupling matrices
 * store, so a part is committed without translating or sorting anything.
 */
struct NetworkPart {
    std::vector<NodeNum> node_numbers;
    /// [J/K]
    std::vector<double> thermal_capacity;
    /// Area-weighted centroid of each node's faces, in the root frame.
    std::vector<double> position_x;
    std::vector<double> position_y;
    std::vector<double> position_z;
    /// The weight behind each position: the node's (surviving) face area
    /// over its active sides. Parts that share a node combine their
    /// positions with it; a position of weight zero (a node with no face: a
    /// volume node, a node without geometry, a node a conductor only names)
    /// is used only when no part gives the node a weighted one.
    std::vector<double> position_weight;

    std::vector<std::int32_t> coupling_index_1;
    std::vector<std::int32_t> coupling_index_2;
    /// [W/K]
    std::vector<double> conductance;

    /// Radiative conductors the part gives (through the thickness of a face
    /// pair set to gmm::ThroughThickness::Effective), by node position as the
    /// conductive ones: index_1 < index_2, sorted and unique. [m^2]
    std::vector<std::int32_t> radiative_index_1;
    std::vector<std::int32_t> radiative_index_2;
    std::vector<double> radiative_conductance;

    /// Which sides fed each node (bit 0: side 1, bit 1: side 2), with each
    /// side's bulk material: what tells a node that gathers two different
    /// materials, within the item or across parts.
    std::vector<std::uint8_t> node_sides;
    std::array<const gmm::BulkMaterial*, 2> side_bulk{nullptr, nullptr};

    /// The laws of the shares below, laws[0] the CONSTANT one; empty when
    /// nothing of the item follows a table, and then so are the shares.
    std::vector<BulkLaw> laws;
    /// Every share of each conductance (by coupling entry) and capacity (by
    /// node position) that follows a table, its constant shares under the
    /// CONSTANT law: its value is the sum of weight * law over them. For
    /// these, `conductance` and `thermal_capacity` hold the sum of the
    /// CONSTANT shares alone until the commit writes their values at
    /// initial_temperature. The others have no share.
    BulkShares conductance_shares;
    BulkShares capacity_shares;

    /// This item's share of the build report: whether it was processed,
    /// its diagnostics, the face-pair links computed, and the cut accounting.
    TmmBuildReport report;
};

/**
 * @brief The network part of one item.
 *
 * @p to_root places the item (its own frame to the root frame); it moves the
 * positions only, areas and conductances do not change under a rigid
 * transform.
 *
 * An item cut by other geometry passes, per face pair (direction 1 fastest),
 * the fraction of its area that survives the cut and the area-weighted
 * centroid of what survives, in the root frame; both empty for an uncut item.
 * A face pair's capacity and through-thickness conductance are scaled by its
 * fraction; a fraction at or below 1e-9 means the face pair is gone and
 * contributes nothing (a node left with nothing is not created). In-plane
 * conductances touching a face pair that is cut at all are dropped and
 * counted: a cut face pair has no parametric neighbour to integrate to. The
 * overload taking CutFacePairs can keep them instead.
 *
 * @throws std::invalid_argument if a non-empty fraction or centroid span does
 *         not have one entry per face pair.
 */
[[nodiscard]] NetworkPart build_network_part(
    const gmm::GeometryItem& item, const gmm::CoordinateTransformation& to_root,
    const TmmBuildOptions& options = {},
    std::span<const double> surviving_fraction = {},
    std::span<const Vector3D> surviving_centroid = {});

/// One straight piece of an edge two face pairs share that a cut leaves: an
/// edge of the cut triangulation with a triangle of each face pair on either
/// side. Its ends are in the root frame.
struct SharedEdgePiece {
    MeshIndex face_pair_a = 0;  ///< the lower face pair index
    MeshIndex face_pair_b = 0;
    std::array<Vector3D, 2> ends{Vector3D{0.0, 0.0, 0.0},
                                 Vector3D{0.0, 0.0, 0.0}};
};

/**
 * @brief What a cut leaves of each face pair of one item, read from its cut
 * triangulation; per face pair, direction 1 fastest, points in the root frame.
 *
 * The fraction and centroid are what the overload above takes. The rest gives
 * the in-plane conductors of face pairs a cut leaves in part: `kept` by far
 * fields, the whole centroids and shared edges the trimmed estimate
 * (TmmBuildOptions::cut_face_pair_links); without either they are removed as
 * above.
 */
struct CutFacePairs {
    /// Surviving fraction of each face pair's area.
    std::vector<double> fraction;
    /// Area-weighted centroid of what survives of each face pair.
    std::vector<Vector3D> centroid;
    /// Area-weighted centroid of each whole face pair, from the item's uncut
    /// triangulation.
    std::vector<Vector3D> whole_centroid;
    /// Every surviving piece of a shared edge, sorted by (face_pair_a,
    /// face_pair_b).
    std::vector<SharedEdgePiece> shared_edges{};
    /// Which points of the root frame the cuts keep, when known: an in-plane
    /// link touching a face pair cut in part then takes the far fields of
    /// what is kept (far_field_cut_shape), unless
    /// TmmBuildOptions::cut_face_pair_links asks for the trimmed estimate.
    std::function<bool(const Point3D&)> kept{};
};

/**
 * @brief The network part of one item cut by other geometry.
 *
 * As the overload above, from @p cut. An in-plane link touching a face pair
 * that is cut in part takes the far fields of what cut.kept keeps
 * (far_field_cut_shape). With options.cut_face_pair_links and the whole
 * centroids of @p cut it is taken over the surviving pieces of its shared edge
 * instead, with the value cut_link_conductance gives. A link with nothing left
 * is removed.
 *
 * @throws std::invalid_argument if a non-empty fraction, centroid or whole
 *         centroid array does not have one entry per face pair.
 */
[[nodiscard]] NetworkPart build_network_part(
    const gmm::GeometryItem& item, const gmm::CoordinateTransformation& to_root,
    const TmmBuildOptions& options, const CutFacePairs& cut);

/**
 * @brief Merges network parts and writes them into the tmm.
 *
 * Parts whose node numbers do not interleave are appended one after the
 * other, straight from their arrays, with the bulk calls. Parts that share or
 * interleave node numbers are first merged: capacities and conductances are
 * summed and positions combined with their weights. The parts' radiative
 * conductors go into the radiative couplings. Every node is diffusive,
 * at options.initial_temperature; conductances at or below
 * options.min_conductance are dropped. The node area is not set, see
 * assign_node_areas. The parts' diagnostics are logged here, in part order.
 *
 * The conductances and capacities with shares that follow a table are
 * written with their values at options.initial_temperature, then as
 * formulas of origin conduction_builder (see BulkTables), which replace
 * every formula of that origin the tmm held. Formulas of the same laws
 * share one template, so a whole model takes a few formula shapes.
 *
 * A tmm that already holds nodes or conductive couplings is rebuilt, as
 * build_tmm_from_gmm describes, with options.existing.
 *
 * @throws std::invalid_argument when a rebuild is refused (see
 *         ExistingDataOptions), or if a table that a share follows is not in
 *         the tmm's parameters, extrapolates linearly or periodically, or has
 *         a negative value; nothing is written then.
 */
[[nodiscard]] TmmBuildReport commit_network_parts(
    ThermalMathematicalModel& tmm, std::span<const NetworkPart> parts,
    const TmmBuildOptions& options = {});

/// The same, for parts held elsewhere (Python objects, say), so that none has
/// to be copied into one array first.
[[nodiscard]] TmmBuildReport commit_network_parts(
    ThermalMathematicalModel& tmm, std::span<const NetworkPart* const> parts,
    const TmmBuildOptions& options = {});

/**
 * @brief Sets the node area `a` from the model's geometry.
 *
 * The area of every face pair on an active side, summed per node: exact for
 * an uncut item (the same closed-form area its capacity is built from), and
 * what the cut leaves of the triangulation for a cut one. A node of the gmm
 * that is not in the tmm is skipped and reported. This is the one place the
 * conduction path triangulates; build_tmm_from_gmm never sets `a`. The areas
 * are the builder's: an area the user or a file set on a node stays, and is
 * counted as kept.
 */
BulkReport assign_node_areas(ThermalModel& model);

/**
 * @brief The same, measuring the face pairs a cut leaves in part as
 * options.cut_area_samples says (see TmmBuildOptions), so that the areas
 * agree with the capacities of a build with the same options.
 */
BulkReport assign_node_areas(ThermalModel& model,
                             const TmmBuildOptions& options);

}  // namespace pycanha::conduction
