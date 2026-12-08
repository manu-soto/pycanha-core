#include "pycanha-core/conduction/links.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <variant>
#include <vector>

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/conduction/profile.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/cutting/cut_mesh_ops.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/primitives/quadrilateral.hpp"
#include "pycanha-core/gmm/primitives/triangle.hpp"

namespace pycanha::conduction {

namespace {

// Conductivity-thickness product of one side: the only material quantity an
// in-plane conductance depends on. Zero means "this sheet does not conduct".
// The thickness alone for a sheet whose conductivity follows a table: its
// links are then per unit conductivity, and the build multiplies them by the
// table.
[[nodiscard]] double side_conductance_thickness(
    const gmm::ThermalMesh& thermal_mesh, unsigned side,
    const TmmBuildOptions& options) {
    if (!thermal_mesh.is_conductive_active(side)) {
        return 0.0;
    }
    const auto& material = side == 1U ? thermal_mesh.get_side1_material()
                                      : thermal_mesh.get_side2_material();
    if (material == nullptr) {
        return 0.0;
    }
    const double thickness = side == 1U ? thermal_mesh.get_side1_thick()
                                        : thermal_mesh.get_side2_thick();
    if ((options.bulk_tables == BulkTables::FORMULAS) &&
        !material->conductivity_table().empty()) {
        return std::max(thickness, 0.0);
    }
    const double conductivity = material->get_conductivity();
    if (thickness <= 0.0 || conductivity <= 0.0) {
        return 0.0;
    }
    return conductivity * thickness;
}

[[nodiscard]] double midpoint(double low, double high) noexcept {
    return 0.5 * (low + high);
}

[[nodiscard]] pycanha::MeshIndex face_pair_index(
    std::size_t dir1_idx, std::size_t dir2_idx,
    std::size_t dir1_face_pairs) noexcept {
    return to_meshidx((dir2_idx * dir1_face_pairs) + dir1_idx);
}

// Transverse extent of a direction-2 band: what the around-the-axis
// conductances of that band integrate to, the strips at different rho being
// parallel resistors.
//
// Away from the axis that is the band's potential span, which assumes the
// around-the-axis temperature difference is the same at every rho of the band.
// That assumption fails where the band reaches the axis (a disc down to r = 0,
// a cone or paraboloid apex, a sphere pole): the temperature field is analytic
// there, so the difference between two neighbouring angular face pairs vanishes
// linearly with rho instead of staying constant, and the naive integral
// diverges. Imposing the correct behaviour, dT(rho) = dT(rho_ref) * rho /
// rho_ref, cancels the 1/rho and leaves the band's meridian arc length over the
// distance of its own reference line from the axis.
[[nodiscard]] double band_transverse_extent(const MeridianProfile& profile,
                                            double low, double high) {
    const double mid = midpoint(low, high);
    if (profile.on_axis(low) || profile.on_axis(high)) {
        const double reference_rho = profile.rho(mid);
        if (reference_rho <= 0.0) {
            return 0.0;  // a band with no extent at all
        }
        return profile.meridian_length(low, high) / reference_rho;
    }
    return profile.potential(high) - profile.potential(low);
}

// Two half-resistances in series, each from a face pair's reference line to the
// shared edge, each divided by the transverse extent shared by both face pairs.
[[nodiscard]] double series_conductance(double half_a, double half_b,
                                        double conductance_thickness,
                                        double transverse_extent) {
    if (transverse_extent <= 0.0 || conductance_thickness <= 0.0) {
        return 0.0;
    }
    const double resistance =
        (half_a + half_b) / (conductance_thickness * transverse_extent);
    if (!(resistance > 0.0) || !std::isfinite(resistance)) {
        return 0.0;
    }
    return 1.0 / resistance;
}

void append_link(const LinkSink& links, pycanha::MeshIndex face_pair_a,
                 pycanha::MeshIndex face_pair_b, unsigned side,
                 double conductance) {
    if (conductance > 0.0 && std::isfinite(conductance)) {
        links(FacePairLink{.face_pair_a = face_pair_a,
                           .face_pair_b = face_pair_b,
                           .side = side,
                           .conductance = conductance});
    }
}

void profile_links(const MeridianProfile& profile,
                   std::span<const double> dir1_cuts,
                   std::span<const double> dir2_cuts, unsigned side,
                   double conductance_thickness, const TmmBuildOptions& options,
                   const LinkSink& links) {
    const std::size_t dir1_face_pairs = dir1_cuts.size() - 1U;
    const std::size_t dir2_face_pairs = dir2_cuts.size() - 1U;

    // Direction 1: heat flows around the axis. The strips at different rho are
    // parallel resistors, so the band's potential span multiplies the
    // conductance and the angular distance divides it.
    for (std::size_t dir2_idx = 0; dir2_idx < dir2_face_pairs; ++dir2_idx) {
        const double band = band_transverse_extent(profile, dir2_cuts[dir2_idx],
                                                   dir2_cuts[dir2_idx + 1U]);

        const auto angular_link = [&](std::size_t cell_lo, std::size_t cell_hi,
                                      double edge_fraction) {
            const double edge = profile.dir1_coordinate(edge_fraction);
            const double ref_lo = profile.dir1_coordinate(
                midpoint(dir1_cuts[cell_lo], dir1_cuts[cell_lo + 1U]));
            const double ref_hi = profile.dir1_coordinate(
                midpoint(dir1_cuts[cell_hi], dir1_cuts[cell_hi + 1U]));
            return series_conductance(edge - ref_lo, ref_hi - edge,
                                      conductance_thickness, band);
        };

        for (std::size_t dir1_idx = 0; dir1_idx + 1U < dir1_face_pairs;
             ++dir1_idx) {
            append_link(
                links, face_pair_index(dir1_idx, dir2_idx, dir1_face_pairs),
                face_pair_index(dir1_idx + 1U, dir2_idx, dir1_face_pairs), side,
                angular_link(dir1_idx, dir1_idx + 1U,
                             dir1_cuts[dir1_idx + 1U]));
        }

        // A full revolution wraps: the seam at the start angle is an ordinary
        // interior edge, with the last face pair's half-distance measured to
        // the end of the range and the first face pair's from its start.
        if (options.close_full_revolution && profile.closes_ring() &&
            dir1_face_pairs >= 2U) {
            const double last_ref = profile.dir1_coordinate(midpoint(
                dir1_cuts[dir1_face_pairs - 1U], dir1_cuts[dir1_face_pairs]));
            const double first_ref =
                profile.dir1_coordinate(midpoint(dir1_cuts[0], dir1_cuts[1]));
            const double half_last =
                profile.dir1_coordinate(dir1_cuts[dir1_face_pairs]) - last_ref;
            const double half_first =
                first_ref - profile.dir1_coordinate(dir1_cuts[0]);
            append_link(links,
                        face_pair_index(dir1_face_pairs - 1U, dir2_idx,
                                        dir1_face_pairs),
                        face_pair_index(0U, dir2_idx, dir1_face_pairs), side,
                        series_conductance(half_last, half_first,
                                           conductance_thickness, band));
        }
    }

    // Direction 2: heat flows along the meridian. The strips are in series, so
    // the potential span divides the conductance and the face pair's own
    // angular span multiplies it.
    for (std::size_t dir1_idx = 0; dir1_idx < dir1_face_pairs; ++dir1_idx) {
        const double angular_extent =
            profile.dir1_coordinate(dir1_cuts[dir1_idx + 1U]) -
            profile.dir1_coordinate(dir1_cuts[dir1_idx]);

        for (std::size_t dir2_idx = 0; dir2_idx + 1U < dir2_face_pairs;
             ++dir2_idx) {
            const double edge = profile.potential(dir2_cuts[dir2_idx + 1U]);
            const double ref_lo = profile.potential(
                midpoint(dir2_cuts[dir2_idx], dir2_cuts[dir2_idx + 1U]));
            const double ref_hi = profile.potential(
                midpoint(dir2_cuts[dir2_idx + 1U], dir2_cuts[dir2_idx + 2U]));
            append_link(
                links, face_pair_index(dir1_idx, dir2_idx, dir1_face_pairs),
                face_pair_index(dir1_idx, dir2_idx + 1U, dir1_face_pairs), side,
                series_conductance(edge - ref_lo, ref_hi - edge,
                                   conductance_thickness, angular_extent));
        }
    }
}

// Discrete path for a planar primitive whose face grid is not a uniform
// rectangle: the triangle's fan, whose parametrisation is not orthogonal, and
// the quadrilateral's bilinear patch, whose faces change width along direction
// 2. The primitive is planar either way, so the standard finite-difference
// form applies: the shared edge carries the flow and the two reference points
// sit at their own distances from its midpoint. `point_at` maps the
// primitive's normalised (dir1, dir2) parameters to a point on it, which is
// exactly its to_cartesian.
template <typename PointFunction>
void planar_patch_links(const PointFunction& point_at,
                        std::span<const double> dir1_cuts,
                        std::span<const double> dir2_cuts, unsigned side,
                        double conductance_thickness, const LinkSink& links) {
    const std::size_t dir1_face_pairs = dir1_cuts.size() - 1U;
    const std::size_t dir2_face_pairs = dir2_cuts.size() - 1U;

    const auto discrete_link = [&](const Point3D& edge_start,
                                   const Point3D& edge_end,
                                   const Point3D& ref_a, const Point3D& ref_b) {
        const double shared_length = (edge_end - edge_start).norm();
        const Point3D edge_mid = 0.5 * (edge_start + edge_end);
        const double distance_a = (ref_a - edge_mid).norm();
        const double distance_b = (ref_b - edge_mid).norm();
        return series_conductance(distance_a, distance_b, conductance_thickness,
                                  shared_length);
    };

    for (std::size_t dir2_idx = 0; dir2_idx < dir2_face_pairs; ++dir2_idx) {
        const double blend_ref =
            midpoint(dir2_cuts[dir2_idx], dir2_cuts[dir2_idx + 1U]);
        for (std::size_t dir1_idx = 0; dir1_idx + 1U < dir1_face_pairs;
             ++dir1_idx) {
            const double fan_edge = dir1_cuts[dir1_idx + 1U];
            append_link(
                links, face_pair_index(dir1_idx, dir2_idx, dir1_face_pairs),
                face_pair_index(dir1_idx + 1U, dir2_idx, dir1_face_pairs), side,
                discrete_link(
                    point_at(fan_edge, dir2_cuts[dir2_idx]),
                    point_at(fan_edge, dir2_cuts[dir2_idx + 1U]),
                    point_at(midpoint(dir1_cuts[dir1_idx], fan_edge),
                             blend_ref),
                    point_at(midpoint(fan_edge, dir1_cuts[dir1_idx + 2U]),
                             blend_ref)));
        }
    }

    for (std::size_t dir1_idx = 0; dir1_idx < dir1_face_pairs; ++dir1_idx) {
        const double fan_ref =
            midpoint(dir1_cuts[dir1_idx], dir1_cuts[dir1_idx + 1U]);
        for (std::size_t dir2_idx = 0; dir2_idx + 1U < dir2_face_pairs;
             ++dir2_idx) {
            const double blend_edge = dir2_cuts[dir2_idx + 1U];
            append_link(
                links, face_pair_index(dir1_idx, dir2_idx, dir1_face_pairs),
                face_pair_index(dir1_idx, dir2_idx + 1U, dir1_face_pairs), side,
                discrete_link(
                    point_at(dir1_cuts[dir1_idx], blend_edge),
                    point_at(dir1_cuts[dir1_idx + 1U], blend_edge),
                    point_at(fan_ref,
                             midpoint(dir2_cuts[dir2_idx], blend_edge)),
                    point_at(fan_ref,
                             midpoint(blend_edge, dir2_cuts[dir2_idx + 2U]))));
        }
    }
}

// The two face pairs of a link as grid indices, and which edge it crosses.
struct LinkCells {
    std::array<std::size_t, 2> dir1{};
    std::array<std::size_t, 2> dir2{};
    /// True for face pairs side by side along direction 1 (the link crosses
    /// a constant-direction-1 edge), false for a link along direction 2.
    bool along_dir1 = true;
};

[[nodiscard]] LinkCells link_cells(const FacePairLink& link,
                                   std::size_t dir1_face_pairs) {
    const auto face_pair_a = static_cast<std::size_t>(link.face_pair_a);
    const auto face_pair_b = static_cast<std::size_t>(link.face_pair_b);
    LinkCells cells{
        .dir1 = {face_pair_a % dir1_face_pairs, face_pair_b % dir1_face_pairs},
        .dir2 = {face_pair_a / dir1_face_pairs, face_pair_b / dir1_face_pairs}};
    cells.along_dir1 = cells.dir2[0] == cells.dir2[1];
    return cells;
}

// A cut fraction brought into [low, high]. A periodic one is first taken from
// the turn nearest that range, so a point on the seam of a full revolution
// counts with the face pair it belongs to.
[[nodiscard]] double fraction_within(double value, double low, double high,
                                     bool periodic) {
    if (periodic) {
        double nearest = value;
        double nearest_gap = std::numeric_limits<double>::infinity();
        for (const double turn : {value - 1.0, value, value + 1.0}) {
            const double gap = std::max({low - turn, turn - high, 0.0});
            if (gap < nearest_gap) {
                nearest = turn;
                nearest_gap = gap;
            }
        }
        value = nearest;
    }
    return std::clamp(value, low, high);
}

// A link of a surface of revolution (or a rectangle) between trimmed face
// pairs, in the profile's coordinates. "Along" is the direction the link
// crosses, "across" the direction of its shared edge.
[[nodiscard]] double profile_cut_link(const gmm::Primitive& primitive,
                                      const MeridianProfile& profile,
                                      const gmm::ThermalMesh& thermal_mesh,
                                      const LinkCells& cells,
                                      const CutLinkGeometry& cut,
                                      double conductance_thickness) {
    const bool along_dir1 = cells.along_dir1;
    const std::span<const double> along_cuts =
        along_dir1 ? thermal_mesh.get_dir1_mesh()
                   : thermal_mesh.get_dir2_mesh();
    const std::span<const double> across_cuts =
        along_dir1 ? thermal_mesh.get_dir2_mesh()
                   : thermal_mesh.get_dir1_mesh();
    const std::array<std::size_t, 2> along_cell =
        along_dir1 ? cells.dir1 : cells.dir2;
    const std::size_t across_cell = along_dir1 ? cells.dir2[0] : cells.dir1[0];
    const auto coordinate = [&profile, along_dir1](double fraction) {
        return along_dir1 ? profile.dir1_coordinate(fraction)
                          : profile.potential(fraction);
    };
    // Direction-1 fractions wrap on a full revolution.
    const auto fractions = [&](const Point3D& point, std::size_t along,
                               std::size_t across) {
        const Point2D both =
            gmm::cutting::normalized_coordinates(primitive, point);
        const double dir1 = both.x();
        const double dir2 = both.y();
        const bool ring = profile.closes_ring();
        return std::array<double, 2>{
            fraction_within(along_dir1 ? dir1 : dir2, along_cuts[along],
                            along_cuts[along + 1U], along_dir1 && ring),
            fraction_within(along_dir1 ? dir2 : dir1, across_cuts[across],
                            across_cuts[across + 1U], !along_dir1 && ring)};
    };

    // Each reference moves as far as the cut moves its face pair's centroid;
    // a is on the low side of the shared edge, b on the high side.
    std::array<double, 2> half{};
    for (std::size_t end = 0; end < 2U; ++end) {
        const std::size_t cell = along_cell.at(end);
        const double reference =
            coordinate(midpoint(along_cuts[cell], along_cuts[cell + 1U])) +
            coordinate(fractions(cut.centroid.at(end), cell, across_cell)[0]) -
            coordinate(
                fractions(cut.whole_centroid.at(end), cell, across_cell)[0]);
        const double edge =
            coordinate(end == 0U ? along_cuts[cell + 1U] : along_cuts[cell]);
        half.at(end) =
            std::max(end == 0U ? edge - reference : reference - edge, 0.0);
    }

    // What the shared edge still spans across the link.
    double extent = 0.0;
    for (const auto& piece : cut.shared_edge) {
        const double first = fractions(piece[0], along_cell[0], across_cell)[1];
        const double second =
            fractions(piece[1], along_cell[0], across_cell)[1];
        const double low = std::min(first, second);
        const double high = std::max(first, second);
        extent += along_dir1 ? band_transverse_extent(profile, low, high)
                             : profile.dir1_coordinate(high) -
                                   profile.dir1_coordinate(low);
    }
    return series_conductance(half[0], half[1], conductance_thickness, extent);
}

// The point of a planar primitive at the given cut fractions.
[[nodiscard]] Point3D surface_point(const gmm::Primitive& primitive,
                                    const Point2D& fractions) {
    return std::visit(
        [&fractions](const auto& concrete_primitive) {
            return concrete_primitive.to_cartesian(fractions);
        },
        primitive);
}

// A point of a cut triangulation brought back onto the primitive: the cut
// surface may stand off it along the normal.
[[nodiscard]] Point3D on_surface(const gmm::Primitive& primitive,
                                 const Point3D& point) {
    return surface_point(
        primitive, gmm::cutting::normalized_coordinates(primitive, point));
}

// The discrete shared-edge form between trimmed face pairs: the length of the
// surviving pieces, from each moved reference point to their midpoint.
[[nodiscard]] double discrete_cut_link(const gmm::Primitive& primitive,
                                       const gmm::ThermalMesh& thermal_mesh,
                                       const LinkCells& cells,
                                       const CutLinkGeometry& cut,
                                       double conductance_thickness) {
    double shared_length = 0.0;
    Point3D weighted_middle = Point3D::Zero();
    for (const auto& piece : cut.shared_edge) {
        const Point3D start = on_surface(primitive, piece[0]);
        const Point3D end = on_surface(primitive, piece[1]);
        const double length = (end - start).norm();
        shared_length += length;
        weighted_middle += length * 0.5 * (start + end);
    }
    if (shared_length <= 0.0) {
        return 0.0;
    }
    const Point3D edge_middle = weighted_middle / shared_length;
    const std::span<const double> dir1_cuts = thermal_mesh.get_dir1_mesh();
    const std::span<const double> dir2_cuts = thermal_mesh.get_dir2_mesh();
    std::array<double, 2> distance{};
    for (std::size_t end = 0; end < 2U; ++end) {
        const std::size_t dir1 = cells.dir1.at(end);
        const std::size_t dir2 = cells.dir2.at(end);
        const Point2D middle{midpoint(dir1_cuts[dir1], dir1_cuts[dir1 + 1U]),
                             midpoint(dir2_cuts[dir2], dir2_cuts[dir2 + 1U])};
        const Point3D reference =
            surface_point(primitive, middle) +
            (on_surface(primitive, cut.centroid.at(end)) -
             on_surface(primitive, cut.whole_centroid.at(end)));
        distance.at(end) = (reference - edge_middle).norm();
    }
    return series_conductance(distance[0], distance[1], conductance_thickness,
                              shared_length);
}

}  // namespace

std::vector<FacePairLink> intra_primitive_links(
    const gmm::Primitive& primitive, const gmm::ThermalMesh& thermal_mesh,
    const TmmBuildOptions& options) {
    std::vector<FacePairLink> links;
    for_each_intra_primitive_link(
        primitive, thermal_mesh, options,
        [&links](const FacePairLink& link) { links.push_back(link); });
    return links;
}

void for_each_intra_primitive_link(const gmm::Primitive& primitive,
                                   const gmm::ThermalMesh& thermal_mesh,
                                   const TmmBuildOptions& options,
                                   const LinkSink& links) {
    if (!thermal_mesh.is_valid()) {
        return;
    }

    const std::optional<MeridianProfile> profile = profile_of(primitive);
    const auto* triangle = std::get_if<gmm::Triangle>(&primitive);
    const auto* quadrilateral = std::get_if<gmm::Quadrilateral>(&primitive);
    if (!profile.has_value() && triangle == nullptr &&
        quadrilateral == nullptr) {
        return;  // Cube: cutter-only, it never produces faces.
    }

    for (const unsigned side : {1U, 2U}) {
        const double conductance_thickness =
            side_conductance_thickness(thermal_mesh, side, options);
        if (conductance_thickness <= 0.0) {
            continue;
        }
        if (profile.has_value()) {
            profile_links(*profile, thermal_mesh.get_dir1_mesh(),
                          thermal_mesh.get_dir2_mesh(), side,
                          conductance_thickness, options, links);
        } else if (triangle != nullptr) {
            planar_patch_links(
                [triangle](double dir1, double dir2) {
                    return triangle->to_cartesian({dir1, dir2});
                },
                thermal_mesh.get_dir1_mesh(), thermal_mesh.get_dir2_mesh(),
                side, conductance_thickness, links);
        } else {
            planar_patch_links(
                [quadrilateral](double dir1, double dir2) {
                    return quadrilateral->to_cartesian({dir1, dir2});
                },
                thermal_mesh.get_dir1_mesh(), thermal_mesh.get_dir2_mesh(),
                side, conductance_thickness, links);
        }
    }
}

double cut_link_conductance(const gmm::Primitive& primitive,
                            const gmm::ThermalMesh& thermal_mesh,
                            const TmmBuildOptions& options,
                            const FacePairLink& link,
                            const CutLinkGeometry& cut) {
    const double conductance_thickness =
        side_conductance_thickness(thermal_mesh, link.side, options);
    if (!thermal_mesh.is_valid() || conductance_thickness <= 0.0 ||
        cut.shared_edge.empty()) {
        return 0.0;
    }
    const LinkCells cells =
        link_cells(link, thermal_mesh.get_dir1_mesh().size() - 1U);
    const std::optional<MeridianProfile> profile = profile_of(primitive);
    const double conductance =
        profile.has_value()
            ? profile_cut_link(primitive, *profile, thermal_mesh, cells, cut,
                               conductance_thickness)
            : discrete_cut_link(primitive, thermal_mesh, cells, cut,
                                conductance_thickness);
    return std::isfinite(conductance) ? conductance : 0.0;
}

double through_thickness_conductance(const gmm::ThermalMesh& thermal_mesh,
                                     double pair_area) {
    if (pair_area <= 0.0) {
        return 0.0;
    }
    if (!thermal_mesh.is_conductive_active(1U) ||
        !thermal_mesh.is_conductive_active(2U)) {
        return 0.0;
    }
    const auto& material_1 = thermal_mesh.get_side1_material();
    const auto& material_2 = thermal_mesh.get_side2_material();
    if (material_1 == nullptr || material_2 == nullptr) {
        return 0.0;
    }
    const double conductivity_1 = material_1->get_conductivity();
    const double conductivity_2 = material_2->get_conductivity();
    if (conductivity_1 <= 0.0 || conductivity_2 <= 0.0) {
        return 0.0;
    }
    const double resistance =
        (thermal_mesh.get_side1_thick() / conductivity_1) +
        (thermal_mesh.get_side2_thick() / conductivity_2);
    if (resistance <= 0.0) {
        return 0.0;
    }
    return pair_area / resistance;
}

}  // namespace pycanha::conduction
