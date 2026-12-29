#include "pycanha-core/conduction/builder.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "cut_samples.hpp"
#include "joined_items.hpp"
#include "pycanha-core/conduction/network_part.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/lumped_solid.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/mesh/trimesh.hpp"
#include "pycanha-core/gmm/non_geometric_node.hpp"
#include "pycanha-core/gmm/primitives/face_pair_geometry.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry_group.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/gmm/scene/resolve.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"
#include "pycanha-core/utils/parallel_for.hpp"
#include "pycanha-core/utils/profiling.hpp"

namespace pycanha::conduction {

namespace {

[[nodiscard]] std::pair<double, Point3D> triangle_geometry(
    const gmm::TriMeshD& mesh, Eigen::Index triangle) {
    const auto corners = mesh.triangles.row(triangle);
    const Point3D vertex_0 = mesh.vertices.row(to_idx(corners(0)));
    const Point3D vertex_1 = mesh.vertices.row(to_idx(corners(1)));
    const Point3D vertex_2 = mesh.vertices.row(to_idx(corners(2)));
    return {0.5 * (vertex_1 - vertex_0).cross(vertex_2 - vertex_0).norm(),
            Point3D{(vertex_0 + vertex_1 + vertex_2) / 3.0}};
}

// The edges of the cut triangulation with a triangle of one face pair on one
// side and of another on the other, sorted by face pair. An edge is matched by
// its two vertex indices, which the cut backend shares between neighbouring
// triangles.
[[nodiscard]] std::vector<SharedEdgePiece> shared_edges(
    const gmm::TriMeshD& cut) {
    struct HalfEdge {
        pycanha::MeshIndex low;
        pycanha::MeshIndex high;
        pycanha::MeshIndex face_pair;
    };
    std::vector<HalfEdge> half_edges;
    half_edges.reserve(static_cast<std::size_t>(cut.triangles.rows()) * 3U);
    for (Eigen::Index triangle = 0; triangle < cut.triangles.rows();
         ++triangle) {
        const pycanha::MeshIndex face_pair = cut.face_ids(triangle) / 2U;
        for (Eigen::Index corner = 0; corner < 3; ++corner) {
            const pycanha::MeshIndex first = cut.triangles(triangle, corner);
            const pycanha::MeshIndex second =
                cut.triangles(triangle, (corner + 1) % 3);
            half_edges.push_back({.low = std::min(first, second),
                                  .high = std::max(first, second),
                                  .face_pair = face_pair});
        }
    }
    std::ranges::sort(half_edges, {}, [](const HalfEdge& edge) {
        return std::tuple{edge.low, edge.high, edge.face_pair};
    });

    // Only an edge with exactly two triangles, of different face pairs.
    std::vector<SharedEdgePiece> pieces;
    for (std::size_t first = 0; first < half_edges.size();) {
        std::size_t last = first + 1U;
        while (last < half_edges.size() &&
               half_edges[last].low == half_edges[first].low &&
               half_edges[last].high == half_edges[first].high) {
            ++last;
        }
        const HalfEdge& edge = half_edges[first];
        if (last - first == 2U &&
            half_edges[first + 1U].face_pair != edge.face_pair) {
            pieces.push_back(
                {.face_pair_a = edge.face_pair,
                 .face_pair_b = half_edges[first + 1U].face_pair,
                 .ends = {
                     Vector3D{cut.vertices.row(to_idx(edge.low)).transpose()},
                     Vector3D{
                         cut.vertices.row(to_idx(edge.high)).transpose()}}});
        }
        first = last;
    }
    std::ranges::stable_sort(pieces, {}, [](const SharedEdgePiece& piece) {
        return std::pair{piece.face_pair_a, piece.face_pair_b};
    });
    return pieces;
}

// What survives of each face pair of a cut item: the fraction of its area,
// from the cut triangulation over the item's uncut one (same mesher, same
// tessellation, so the ratio cancels the tessellation error), and the
// area-weighted centroid of the surviving triangles, in the root frame. For
// links across cut face pairs also the centroid of each whole face pair, from
// the uncut triangulation, and the pieces of the shared edges that survive.
// The options can measure the fraction on a grid of samples.
[[nodiscard]] CutFacePairs cut_survival(
    const gmm::detail::ResolvedTarget& target, const TmmBuildOptions& options) {
    const bool with_links =
        options.cut_face_pair_links && options.intra_primitive_conductors;
    const gmm::GeometryItem& item = target.item;
    const gmm::ThermalMesh& thermal_mesh = item.thermal_mesh();
    const std::size_t face_pairs = (thermal_mesh.get_dir1_mesh().size() - 1U) *
                                   (thermal_mesh.get_dir2_mesh().size() - 1U);

    std::vector<double> uncut_area(face_pairs, 0.0);
    std::vector<Vector3D> whole_centroid(with_links ? face_pairs : 0U,
                                         Vector3D::Zero());
    const gmm::TriMeshD& uncut = item.mesh();
    for (Eigen::Index triangle = 0; triangle < uncut.triangles.rows();
         ++triangle) {
        const auto face_pair = to_sizet(to_idx(uncut.face_ids(triangle))) / 2U;
        const auto [area, centre] = triangle_geometry(uncut, triangle);
        uncut_area[face_pair] += area;
        if (with_links) {
            whole_centroid[face_pair] += area * centre;
        }
    }
    // The uncut triangulation is the item's cache, in its parent frame.
    const gmm::CoordinateTransformation uncut_to_root =
        item.transform().inverse().compose(target.to_root);
    for (std::size_t face_pair = 0; face_pair < whole_centroid.size();
         ++face_pair) {
        if (uncut_area[face_pair] > 0.0) {
            whole_centroid[face_pair] = uncut_to_root.apply(
                whole_centroid[face_pair] / uncut_area[face_pair]);
        }
    }

    CutFacePairs survival{
        .fraction = std::vector<double>(face_pairs, 0.0),
        .centroid = std::vector<Vector3D>(face_pairs, Vector3D::Zero()),
        .whole_centroid = std::move(whole_centroid)};
    const gmm::TriMeshD cut = gmm::detail::mesh_target(target);
    if (with_links) {
        survival.shared_edges = shared_edges(cut);
    }
    for (Eigen::Index triangle = 0; triangle < cut.triangles.rows();
         ++triangle) {
        const auto face_pair = to_sizet(to_idx(cut.face_ids(triangle))) / 2U;
        const auto [area, centre] = triangle_geometry(cut, triangle);
        survival.fraction[face_pair] += area;
        survival.centroid[face_pair] += area * centre;
    }
    for (std::size_t face_pair = 0; face_pair < face_pairs; ++face_pair) {
        const double surviving = survival.fraction[face_pair];
        if (surviving > 0.0) {
            survival.centroid[face_pair] /= surviving;
        }
        survival.fraction[face_pair] =
            uncut_area[face_pair] > 0.0
                ? std::clamp(surviving / uncut_area[face_pair], 0.0, 1.0)
                : 0.0;
    }
    survival.kept = [&target](const Point3D& point) {
        return detail::kept_by_cuts(target, point);
    };
    detail::sample_cut_fractions(target, options.cut_area_samples,
                                 survival.fraction);
    return survival;
}

}  // namespace

namespace detail {

std::vector<CutFacePairs> cut_survivals(
    std::span<const gmm::detail::ResolvedTarget> targets,
    const TmmBuildOptions& options,
    const std::function<bool(const gmm::detail::ResolvedTarget&)>& wanted) {
    std::vector<CutFacePairs> survival(targets.size());
    std::vector<std::size_t> cut_targets;
    for (std::size_t target = 0; target < targets.size(); ++target) {
        const gmm::GeometryItem& item = targets[target].item;
        if (!targets[target].cutters.empty() &&
            (!wanted || wanted(targets[target])) &&
            gmm::FacePairGeometryEvaluator(item.primitive(),
                                           item.thermal_mesh())
                .is_supported()) {
            static_cast<void>(item.mesh());
            cut_targets.push_back(target);
        }
    }
    utils::parallel_for_index(
        cut_targets.size(), utils::workers_for(cut_targets.size()),
        [&](std::size_t entry) {
            survival[cut_targets[entry]] =
                cut_survival(targets[cut_targets[entry]], options);
        });
    return survival;
}

}  // namespace detail

namespace {

// The nodes that must be the only ones with their number -- nodes without
// geometry and volume nodes of lumped solids -- against each other and every
// node the items create. Throws before anything is written.
void check_own_numbers(const gmm::GeometryModel& gmm,
                       std::span<const NetworkPart> item_parts) {
    std::vector<std::pair<NodeNum, std::string>> own;
    std::ranges::transform(
        gmm.non_geometric_nodes(), std::back_inserter(own),
        [](const gmm::NonGeometricNode& node) {
            return std::pair{node.node_number,
                             "the node without geometry '" + node.name + "'"};
        });
    for (const gmm::LumpedSolid& solid : gmm.lumped_solids()) {
        const std::string owner =
            "a volume node of the lumped solid '" + solid.name() + "'";
        const auto cells = solid.volume_cells();
        std::ranges::transform(cells, std::back_inserter(own),
                               [&owner](const gmm::LumpedSolid::Cell& cell) {
                                   return std::pair{cell.node, owner};
                               });
    }
    if (own.empty()) {
        return;
    }
    std::ranges::stable_sort(own, {},
                             [](const auto& entry) { return entry.first; });
    const auto clash = [](NodeNum number, const std::string& what) {
        throw std::invalid_argument("build_tmm_from_gmm: " + what +
                                    " has number " + std::to_string(number) +
                                    ", which another node of the model has");
    };
    for (std::size_t entry = 1; entry < own.size(); ++entry) {
        if (own[entry].first == own[entry - 1U].first) {
            clash(own[entry].first, own[entry].second);
        }
    }
    for (const NetworkPart& part : item_parts) {
        for (const auto& [number, what] : own) {
            if (std::ranges::binary_search(part.node_numbers, number)) {
                clash(number, what);
            }
        }
    }
}

[[nodiscard]] bool same_table(const LookupTable1D& first,
                              const LookupTable1D& second) {
    return first.interpolation_method() == second.interpolation_method() &&
           first.extrapolation_method() == second.extrapolation_method() &&
           first.size() == second.size() && first.x() == second.x() &&
           first.y() == second.y();
}

// The gmm's temperature tables given to the thermal model's parameters, as
// tables of the builder. One of the user or a file with the same name stays;
// one an earlier build gave takes the geometry's data as they are now, and
// stays as it is when they are the same. A build that throws takes back what
// was written.
class TemperatureTables {
  public:
    TemperatureTables(const gmm::GeometryModel& gmm, Parameters& parameters)
        : _parameters(&parameters) {
        for (const auto& [name, table] : gmm.temperature_tables()) {
            const Table* const held = parameters.find_table(name);
            if (held == nullptr) {
                _added.push_back(name);
            } else if (rank(held->origin()) != OriginRank::generated ||
                       same_table(held->lookup_table(), table)) {
                continue;
            } else {
                _replaced.push_back({.name = name,
                                     .origin = held->origin(),
                                     .data = held->lookup_table(),
                                     .evaluated_at = held->evaluated_at()});
            }
            static_cast<void>(parameters.add_generated_table(
                Origin::conduction_builder, name, table));
        }
    }

    void take_back() {
        for (const std::string& name : _added) {
            static_cast<void>(_parameters->remove_table(name));
        }
        for (Replaced& table : _replaced) {
            static_cast<void>(_parameters->add_generated_table(
                table.origin, table.name, std::move(table.data),
                table.evaluated_at));
        }
    }

  private:
    struct Replaced {
        std::string name;
        Origin origin;
        LookupTable1D data;
        std::string evaluated_at;
    };

    Parameters* _parameters;
    std::vector<std::string> _added;
    std::vector<Replaced> _replaced;
};

}  // namespace

std::string_view to_string(DiagnosticCode code) noexcept {
    switch (code) {
        case DiagnosticCode::CutFacePairs:
            return "CutFacePairs";
        case DiagnosticCode::UncoupledNodes:
            return "UncoupledNodes";
        case DiagnosticCode::UnmeshedPrimitive:
            return "UnmeshedPrimitive";
        case DiagnosticCode::InactiveSideSkipped:
            return "InactiveSideSkipped";
        case DiagnosticCode::MissingBulk:
            return "MissingBulk";
        case DiagnosticCode::ZeroThickness:
            return "ZeroThickness";
        case DiagnosticCode::ZeroConductivity:
            return "ZeroConductivity";
        case DiagnosticCode::MixedBulkOnNode:
            return "MixedBulkOnNode";
        case DiagnosticCode::TableFormulaSkipped:
            return "TableFormulaSkipped";
        case DiagnosticCode::DiscreteLinkFallback:
            return "DiscreteLinkFallback";
        case DiagnosticCode::NoNodeNumbers:
            return "NoNodeNumbers";
        case DiagnosticCode::DegenerateFacePair:
            return "DegenerateFacePair";
        case DiagnosticCode::AxisSingularity:
            return "AxisSingularity";
        case DiagnosticCode::PartialEdgeInterface:
            return "PartialEdgeInterface";
        case DiagnosticCode::UnjoinedInterface:
            return "UnjoinedInterface";
    }
    return "Unknown";
}

TmmBuildReport build_tmm_from_gmm(ThermalModel& model,
                                  const TmmBuildOptions& options) {
    ThermalMathematicalModel& tmm = model.tmm();

    // Every item with its placement and the cutters that apply to it; no
    // triangulation.
    const gmm::GeometryGroup& root = *model.gmm().root_group();
    const auto targets = gmm::detail::collect_targets(root, root.transform());

    // Cut items: their fraction of each face pair from their cut
    // triangulation.
    std::vector<CutFacePairs> survival;
    {
        PYCANHA_PROFILE_SCOPE("build_tmm_from_gmm: cuts");
        survival = detail::cut_survivals(targets, options);
    }

    // One network part per item, each from its own definition.
    std::vector<NetworkPart> parts(targets.size());
    {
        PYCANHA_PROFILE_SCOPE("build_tmm_from_gmm: parts");
        utils::parallel_for_index(
            targets.size(), utils::workers_for(targets.size()),
            [&](std::size_t target) {
                parts[target] = build_network_part(targets[target].item,
                                                   targets[target].to_root,
                                                   options, survival[target]);
            });
    }

    // What the gmm holds beside its scene: nodes without geometry, lumped
    // solids and edge interfaces, each one part more.
    {
        PYCANHA_PROFILE_SCOPE("build_tmm_from_gmm: model parts");
        check_own_numbers(model.gmm(), parts);
        std::vector<NetworkPart> extra =
            detail::model_parts(model.gmm(), options, targets, survival);
        parts.insert(parts.end(), std::make_move_iterator(extra.begin()),
                     std::make_move_iterator(extra.end()));
    }

    PYCANHA_PROFILE_SCOPE("build_tmm_from_gmm: commit");
    TemperatureTables tables(model.gmm(), tmm.parameters());
    try {
        return commit_network_parts(tmm, parts, options);
    } catch (...) {
        tables.take_back();
        throw;
    }
}

}  // namespace pycanha::conduction
