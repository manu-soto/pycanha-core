#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace pycanha::conduction {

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
    /// keeps everything except exact zeros.
    double min_conductance = 0.0;
    /// Keep the in-plane conductors of face pairs that a cut leaves in part:
    /// each one is taken over the part of the shared edge that both face
    /// pairs still border, between references moved as far as the cut moves
    /// each face pair's centroid (see cut_link_conductance). Off, they are
    /// removed. Either way a face pair cut away completely has none.
    bool cut_face_pair_links = false;
};

enum class DiagnosticCode : std::uint8_t {
    /// Face pairs of an item that other geometry cuts: their capacity and
    /// through-thickness conductance are scaled by the area that survives.
    /// The in-plane conductors touching them are removed, since a cut face
    /// pair has no parametric neighbour to integrate to, unless
    /// TmmBuildOptions::cut_face_pair_links keeps them over what survives.
    /// Face pairs cut away completely contribute nothing.
    CutFacePairs,
    /// Diffusive nodes left with no conductive coupling once the in-plane
    /// conductors of cut face pairs were removed: a steady-state solve is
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
    /// vary in width -- so its conductors come from the discrete shared-edge
    /// path instead.
    DiscreteLinkFallback,
    /// The item has no node numbers assigned on any active side.
    NoNodeNumbers,
    /// A face pair with zero parametric extent, which carries no conductance.
    DegenerateFacePair,
    /// A face-pair band reaching the axis of revolution (a disc down to r = 0,
    /// a
    /// cone or paraboloid apex, a sphere pole). The around-the-axis
    /// conductance of that band uses the near-axis form -- meridian length
    /// over the reference radius -- because the temperature difference between
    /// neighbouring angular face pairs vanishes at the axis instead of staying
    /// constant across the band.
    AxisSingularity,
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
    /// In-plane links dropped because they touch a cut face pair: all of
    /// them, or with TmmBuildOptions::cut_face_pair_links those whose shared
    /// edge the cut takes away.
    std::size_t links_removed = 0;
    /// In-plane links touching a cut face pair that were kept over the part
    /// of their shared edge that survives (TmmBuildOptions::
    /// cut_face_pair_links).
    std::size_t links_trimmed = 0;
    std::vector<BuildDiagnostic> diagnostics;
};

}  // namespace pycanha::conduction
