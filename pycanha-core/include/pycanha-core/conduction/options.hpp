#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/tmm/networkmerge.hpp"

namespace pycanha::conduction {

/// What the build does with a bulk material that names a conductivity or a
/// specific-heat table (gmm::BulkMaterial::conductivity_table,
/// specific_heat_table).
enum class BulkTables : std::uint8_t {
    /// The conductances and capacities it feeds follow the temperatures:
    /// the build writes them as formulas of origin conduction_builder, which
    /// every solve applies, and gives them their values at
    /// initial_temperature. An in-plane conductance of one sheet between
    /// nodes at T1 and T2 is G0 * k((T1 + T2) / 2), with G0 its conductance
    /// per unit conductivity; a capacity is the sum over its materials of
    /// mass * cp(T_node); the conductance through the two sides of a face
    /// pair is A / (t1 / k1(T1) + t2 / k2(T2)), each side's whole thickness
    /// with its table, at its own node's temperature, or its number. The
    /// tables must hold their end values outside their range (Constant) or
    /// throw (Throw), and no value may be negative.
    FORMULAS,
    /// The tables are ignored: the material's numbers are written, as for a
    /// material without tables.
    NUMBERS,
};

/// Where an in-plane conductance formula reads the conductivity between its
/// two nodes, at T1 and T2.
enum class ConductivityMean : std::uint8_t {
    /// k((T1 + T2) / 2), at the mean temperature, as ESATAN-TMS does. With
    /// linear interpolation it equals the integral mean while T1 and T2 lie
    /// in one segment of the table, and is off by at most
    /// |change of slope| * |T1 - T2| / 8 for each breakpoint between them;
    /// for a smooth k, by about k'' * (T1 - T2)^2 / 24.
    ARITHMETIC,
    /// k(T1, T2), the mean of the table between the two temperatures (its
    /// integral divided by T1 - T2): the Kirchhoff transform, which makes a
    /// conductor of one material exact in steady conduction between its two
    /// nodes, and continuous across the steps of a stepped table. The
    /// conductance through the two sides keeps each side at its own node's
    /// temperature.
    INTEGRAL,
};

/// Knobs of the gmm -> tmm conduction build.
struct TmmBuildOptions {
    /// Temperature written to every generated node.
    double initial_temperature = 0.0;
    /// Generate the in-plane conductors of each primitive's own face-pair grid.
    bool intra_primitive_conductors = true;
    /// Generate the side-1 <-> side-2 conductors of each face pair.
    bool through_thickness_conductors = true;
    /// Close the conductor ring between the last and the first angular face
    /// pair of a primitive that spans a full revolution.
    bool close_full_revolution = true;
    /// Generated conductors at or below this value are dropped. The default
    /// keeps everything except exact zeros. A conductor that follows a table
    /// is judged by its largest value, with each table at its maximum.
    double min_conductance = 0.0;
    /// What a material with a conductivity or specific-heat table gives.
    BulkTables bulk_tables = BulkTables::FORMULAS;
    /// Where an in-plane conductance formula reads the conductivity.
    ConductivityMean conductivity_mean = ConductivityMean::ARITHMETIC;
    /// How the in-plane conductors of face pairs that a cut leaves in part
    /// are taken. Off, the default: as ESATAN does, from the far fields of what
    /// the cut keeps of the two face pairs (far_field_cut_shape). On: the
    /// conductor of the whole face pairs in proportion to an estimate over the
    /// part of the shared edge that both still border, between references
    /// moved as far as the cut moves each face pair's centroid (see
    /// cut_link_conductance), exact for a cut along the grid of a rectangle
    /// and poor along the radius for a large cut of a wide sector.
    /// Either way a face pair cut away completely has none.
    bool cut_face_pair_links = false;
    /// How the area of a face pair that a cut leaves in part is measured.
    /// 0, the default: from the cut triangulation, exact for straight cuts.
    /// N > 0: as its whole area times the share of an N x N grid of points
    /// over its own parameter square (the centres of the grid's cells) that
    /// the cuts keep, each cutter taken as its exact solid. A parity setting,
    /// not a more accurate one: it follows the sampled measure of cut cells
    /// of ESATAN-TMS, which takes N = 128.
    /// Capacities follow it, and so does assign_node_areas when given these
    /// options.
    std::size_t cut_area_samples = 0;
    /// What a build into a tmm that is not empty does with what is there:
    /// the values the user or a file gave to what the builder makes again,
    /// the items of the user or a file that use what it no longer makes, and
    /// the node numbers the user or a file also made. See
    /// build_tmm_from_gmm.
    ExistingDataOptions existing{};
};

enum class DiagnosticCode : std::uint8_t {
    /// Face pairs of an item that other geometry cuts: their capacity and
    /// through-thickness conductance are scaled by the area that survives.
    /// The in-plane conductors touching them are taken over what survives,
    /// in the form TmmBuildOptions::cut_face_pair_links chooses. Face pairs
    /// cut away completely contribute nothing.
    CutFacePairs,
    /// Diffusive nodes left with no conductive coupling where a cut takes the
    /// whole shared edge of in-plane conductors: a steady-state solve is
    /// singular unless something else attaches them.
    UncoupledNodes,
    /// The primitive produces no faces at all (Cube is cutter-only).
    UnmeshedPrimitive,
    /// A side carrying node numbers that one of the active-side selectors
    /// excludes: either it takes part in neither physics, and so contributes
    /// nothing at all, or it is radiative only, and so defines nodes with
    /// capacitance but no conductors.
    InactiveSideSkipped,
    /// No bulk material on an active side: the side still defines nodes, but
    /// with no capacitance and no conductors.
    MissingBulk,
    /// Zero thickness on an active side.
    ZeroThickness,
    /// Zero conductivity on a conductively active side.
    ZeroConductivity,
    /// The two sides mapped to one node carry different bulk materials; the
    /// contributions are summed anyway.
    MixedBulkOnNode,
    /// The primitive has no closed-form conduction profile -- a triangle's fan
    /// parametrisation is not orthogonal, a quadrilateral's bilinear faces
    /// vary in width -- so its conductors come from the far field of each
    /// face pair instead.
    DiscreteLinkFallback,
    /// The item has no node numbers assigned on any active side.
    NoNodeNumbers,
    /// A face pair with zero parametric extent, which carries no conductance.
    DegenerateFacePair,
    /// Not reported any more: it marked a band reaching the axis of
    /// revolution whose around-the-axis conductance was an approximation. Every
    /// kind now takes the far field there, which is regular at the axis. Kept
    /// so that the codes keep their numbers.
    AxisSingularity,
    /// Conductances or capacities that follow a bulk table but got no
    /// formula: a user formula on the target, which stays, or a formula the
    /// collection refused. They keep their value at initial_temperature.
    TableFormulaSkipped,
    /// Pairs of cells of an edge interface that share part of an edge only
    /// and are not joined: one of them has no far field to that part.
    PartialEdgeInterface,
    /// An edge interface, or some of its cells, joined nothing: it names an
    /// item the model does not hold, no straight edge of an item lies along
    /// its stretch, or the cells do not overlap. Also for cells with a node on
    /// each side whose faces could not be told apart: side 1 joins side 1.
    UnjoinedInterface,
};

[[nodiscard]] std::string_view to_string(DiagnosticCode code) noexcept;

struct BuildDiagnostic {
    DiagnosticCode code = DiagnosticCode::UnmeshedPrimitive;
    std::string geometry_name;
    std::string message;
};

struct TmmBuildReport {
    std::size_t items_processed = 0;
    std::size_t items_skipped = 0;
    std::size_t nodes_created = 0;
    /// Node-pair level, after aggregation.
    std::size_t conductors_created = 0;
    /// Face level, before aggregation.
    std::size_t face_pair_links_computed = 0;
    /// Face pairs partly cut away (0 < surviving fraction < 1).
    std::size_t face_pairs_cut = 0;
    /// Face pairs cut away completely.
    std::size_t face_pairs_removed = 0;
    /// In-plane links touching a face pair cut in part that were dropped,
    /// since the cut leaves nothing of their shared edge.
    std::size_t links_removed = 0;
    /// Formulas written for the conductances and the capacities that follow
    /// a bulk table (BulkTables::FORMULAS).
    std::size_t conductance_formulas = 0;
    std::size_t capacity_formulas = 0;
    /// In-plane links touching a cut face pair that were kept over what
    /// survives (TmmBuildOptions::cut_face_pair_links chooses the form).
    std::size_t links_trimmed = 0;
    /// Radiative conductors written (gmm::ThroughThickness::Effective), at
    /// node-pair level.
    std::size_t radiative_conductors_created = 0;
    /// Nodes without geometry and volume nodes of lumped solids added.
    std::size_t non_geometric_nodes = 0;
    std::size_t volume_nodes = 0;
    /// Conductors the edge interfaces added, before aggregation.
    std::size_t interface_conductors = 0;
    std::vector<BuildDiagnostic> diagnostics;
    /// What a build into a tmm that is not empty did with what was there.
    ExistingDataReport existing{};
};

}  // namespace pycanha::conduction
