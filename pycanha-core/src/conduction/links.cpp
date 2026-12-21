#include "pycanha-core/conduction/links.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <variant>
#include <vector>

#include "far_field.hpp"
#include "pycanha-core/conduction/cell_far_field.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/conduction/profile.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/cutting/cut_mesh_ops.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/primitives/quadrilateral.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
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
// That assumption fails where the band reaches the axis (a paraboloid apex, a
// sphere pole; a disc or a cone takes the far-field form below instead): the
// temperature field is analytic there, so the difference between two
// neighbouring angular face pairs vanishes linearly with rho instead of
// staying constant, and the naive integral diverges. Imposing the correct
// behaviour, dT(rho) = dT(rho_ref) * rho / rho_ref, cancels the 1/rho and
// leaves the band's meridian arc length over the distance of its own reference
// line from the axis.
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

// Integral over rho in [beta, 1] of (rho^mu + beta^(2 mu) rho^-mu) rho, with
// mu = exponent: the radial factor of one term of the far-field series below,
// from ln(beta). Written so that no power overflows, whatever beta and mu.
[[nodiscard]] double sector_radial_moment(double exponent,
                                          double log_beta) noexcept {
    const double outer =
        -std::expm1((exponent + 2.0) * log_beta) / (exponent + 2.0);
    if (std::isinf(log_beta)) {
        return outer;  // beta = 0: the sector reaches the centre
    }
    // (beta^(2 mu) - beta^(mu + 2)) / (2 - mu), and its limit at mu = 2.
    const double gap = exponent - 2.0;
    const double base = std::exp((exponent + 2.0) * log_beta);
    if (gap == 0.0) {
        return outer - (base * log_beta);
    }
    if (std::abs(gap * log_beta) < 1.0) {
        return outer + (base * std::expm1(gap * log_beta) / -gap);
    }
    return outer + ((std::exp(2.0 * exponent * log_beta) - base) / -gap);
}

// Conductance, per unit conductivity-thickness, from one straight edge of an
// annular sector -- radii beta * R and R, angle `angle` -- to the sector, as
// ESATAN-TMS's far-field method defines it: the heat enters at the point of the
// opposite edge farthest from the shared one, the outer corner, and the
// conductance is that heat over the rise of the area-averaged temperature
// above the shared edge. With the shared edge at theta = 0 and rho = r / R,
//
//   T = sum_m a_m (rho^mu_m + beta^(2 mu_m) rho^-mu_m) sin(mu_m theta),
//   mu_m = (2m + 1) pi / (2 angle),
//
// keeps the two arcs insulated, and the corner source fixes the a_m. Averaging
// over the sector leaves angle^2 (1 - beta^2) / (4 S), with
//
//   S = sum_m (-1)^m I_m / (mu_m^2 (1 - beta^(2 mu_m)))
//
// and I_m the radial moment above. The terms alternate and fall off as mu^-3:
// a few are summed directly and the partial sums of the next ones averaged
// repeatedly (Euler's transformation), which gives S to rounding.
[[nodiscard]] double sector_far_field_conductance(double beta, double angle) {
    if (!(angle > 0.0) || !(beta < 1.0)) {
        return 0.0;  // no angular extent, or no radial extent
    }
    constexpr std::size_t direct_terms = 8U;
    constexpr std::size_t averaged_terms = 24U;
    const double log_beta =
        beta > 0.0 ? std::log(beta) : -std::numeric_limits<double>::infinity();
    const auto term = [&](std::size_t index) {
        const double exponent = ((2.0 * static_cast<double>(index)) + 1.0) *
                                std::numbers::pi / (2.0 * angle);
        const double value =
            sector_radial_moment(exponent, log_beta) /
            (exponent * exponent * -std::expm1(2.0 * exponent * log_beta));
        return index % 2U == 0U ? value : -value;
    };

    std::array<double, averaged_terms + 1U> partial{};
    std::size_t index = 0U;
    for (; index < direct_terms; ++index) {
        partial[0] += term(index);
    }
    for (std::size_t level = 1U; level <= averaged_terms; ++level, ++index) {
        partial.at(level) = partial.at(level - 1U) + term(index);
    }
    for (std::size_t width = averaged_terms; width > 0U; --width) {
        for (std::size_t slot = 0U; slot < width; ++slot) {
            partial.at(slot) = 0.5 * (partial.at(slot) + partial.at(slot + 1U));
        }
    }
    const double sum = partial[0];
    if (!(sum > 0.0)) {
        return 0.0;
    }
    return angle * angle * -std::expm1(2.0 * log_beta) / (4.0 * sum);
}

// Direction 1 on a disc or a cone of varying radius, whose face pairs unroll
// to annular sectors: the far-field conductances from the two face pairs to
// their shared edge, in series. A full revolution of only two face pairs joins
// them along both seams, so each face pair has both straight edges on the same
// neighbour; ESATAN-TMS then feeds the whole pair of edges from the middle of
// the outer arc, and by symmetry each seam carries the conductance of the two
// half-sectors either side of it.
void sector_angular_links(const MeridianProfile& profile, double angle_ratio,
                          std::span<const double> dir1_cuts, double band_low,
                          double band_high, std::size_t dir2_idx, unsigned side,
                          double conductance_thickness,
                          const TmmBuildOptions& options,
                          const LinkSink& links) {
    const std::size_t dir1_face_pairs = dir1_cuts.size() - 1U;
    const double rho_low = profile.rho(band_low);
    const double rho_high = profile.rho(band_high);
    const double outer = std::max(rho_low, rho_high);
    if (outer <= LENGTH_TOL) {
        return;  // a band with no extent at all
    }
    const double radius_ratio = std::min(rho_low, rho_high) / outer;
    const bool wraps = options.close_full_revolution && profile.closes_ring() &&
                       dir1_face_pairs >= 2U;
    const double share = (wraps && dir1_face_pairs == 2U) ? 0.5 : 1.0;

    const auto half_resistance = [&](std::size_t cell) {
        const double angle = angle_ratio * share *
                             (profile.dir1_coordinate(dir1_cuts[cell + 1U]) -
                              profile.dir1_coordinate(dir1_cuts[cell]));
        const double conductance =
            sector_far_field_conductance(radius_ratio, angle);
        return conductance > 0.0 ? 1.0 / conductance
                                 : std::numeric_limits<double>::infinity();
    };
    const auto link = [&](std::size_t cell_a, std::size_t cell_b) {
        append_link(
            links, face_pair_index(cell_a, dir2_idx, dir1_face_pairs),
            face_pair_index(cell_b, dir2_idx, dir1_face_pairs), side,
            series_conductance(half_resistance(cell_a), half_resistance(cell_b),
                               conductance_thickness, 1.0));
    };

    for (std::size_t dir1_idx = 0; dir1_idx + 1U < dir1_face_pairs;
         ++dir1_idx) {
        link(dir1_idx, dir1_idx + 1U);
    }
    if (wraps) {
        link(dir1_face_pairs - 1U, 0U);
    }
}

void profile_links(const MeridianProfile& profile,
                   std::span<const double> dir1_cuts,
                   std::span<const double> dir2_cuts, unsigned side,
                   double conductance_thickness, const TmmBuildOptions& options,
                   const LinkSink& links) {
    const std::size_t dir1_face_pairs = dir1_cuts.size() - 1U;
    const std::size_t dir2_face_pairs = dir2_cuts.size() - 1U;
    const std::optional<double> sector_ratio = profile.sector_angle_ratio();

    // Direction 1: heat flows around the axis. The strips at different rho are
    // parallel resistors, so the band's potential span multiplies the
    // conductance and the angular distance divides it.
    for (std::size_t dir2_idx = 0; dir2_idx < dir2_face_pairs; ++dir2_idx) {
        if (sector_ratio.has_value()) {
            sector_angular_links(profile, sector_ratio.value(), dir1_cuts,
                                 dir2_cuts[dir2_idx], dir2_cuts[dir2_idx + 1U],
                                 dir2_idx, side, conductance_thickness, options,
                                 links);
            continue;
        }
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
    // angular span multiplies it. Each band's half-resistances are measured
    // from its reference potential.
    std::vector<double> reference(dir2_face_pairs);
    for (std::size_t dir2_idx = 0; dir2_idx < dir2_face_pairs; ++dir2_idx) {
        reference[dir2_idx] = profile.reference_potential(
            dir2_cuts[dir2_idx], dir2_cuts[dir2_idx + 1U]);
    }
    for (std::size_t dir1_idx = 0; dir1_idx < dir1_face_pairs; ++dir1_idx) {
        const double angular_extent =
            profile.dir1_coordinate(dir1_cuts[dir1_idx + 1U]) -
            profile.dir1_coordinate(dir1_cuts[dir1_idx]);

        for (std::size_t dir2_idx = 0; dir2_idx + 1U < dir2_face_pairs;
             ++dir2_idx) {
            const double edge = profile.potential(dir2_cuts[dir2_idx + 1U]);
            const double ref_lo = reference[dir2_idx];
            const double ref_hi = reference[dir2_idx + 1U];
            append_link(
                links, face_pair_index(dir1_idx, dir2_idx, dir1_face_pairs),
                face_pair_index(dir1_idx, dir2_idx + 1U, dir1_face_pairs), side,
                series_conductance(edge - ref_lo, ref_hi - edge,
                                   conductance_thickness, angular_extent));
        }
    }
}

/// The corners of face pair (dir1_idx, dir2_idx) of a planar patch, round it
// from its (low dir1, low dir2) corner: (high, low), (high, high), (low,
// high). `point_at` maps the primitive's normalised (dir1, dir2) parameters
// to a point on it. The triangle's fan and the quadrilateral's bilinear patch
// both have straight face-pair edges.
template <typename PointFunction>
[[nodiscard]] std::array<Point3D, 4> cell_corners(
    const PointFunction& point_at, std::span<const double> dir1_cuts,
    std::span<const double> dir2_cuts, std::size_t dir1_idx,
    std::size_t dir2_idx) {
    const double dir1_low = dir1_cuts[dir1_idx];
    const double dir1_high = dir1_cuts[dir1_idx + 1U];
    const double dir2_low = dir2_cuts[dir2_idx];
    const double dir2_high = dir2_cuts[dir2_idx + 1U];
    return {point_at(dir1_low, dir2_low), point_at(dir1_high, dir2_low),
            point_at(dir1_high, dir2_high), point_at(dir1_low, dir2_high)};
}

// The corners turned so that side `side` of the face pair (0 its low-dir2
// edge, 1 its high-dir1 edge, 2 its high-dir2 edge, 3 its low-dir1 edge)
// runs from the last corner to the third, as cell_far_field reads them.
[[nodiscard]] std::array<Point3D, 4> facing(
    const std::array<Point3D, 4>& corners, std::size_t side) {
    return {corners.at((side + 2U) % 4U), corners.at((side + 3U) % 4U),
            corners.at(side % 4U), corners.at((side + 1U) % 4U)};
}

// One in-plane link of a planar patch per unit conductivity-thickness.
struct ShapeLink {
    pycanha::MeshIndex face_pair_a = 0;
    pycanha::MeshIndex face_pair_b = 0;
    double shape = 0.0;
};

// The in-plane links of a planar primitive whose face grid is not a uniform
// rectangle: the triangle's fan, whose parametrisation is not orthogonal, and
// the quadrilateral's bilinear patch, whose faces change width. Each half is
// ESATAN's far field of the face pair to the edge it shares
// (cell_far_field), the two in series.
template <typename PointFunction>
[[nodiscard]] std::vector<ShapeLink> planar_patch_shapes(
    const PointFunction& point_at, std::span<const double> dir1_cuts,
    std::span<const double> dir2_cuts) {
    const std::size_t dir1_face_pairs = dir1_cuts.size() - 1U;
    const std::size_t dir2_face_pairs = dir2_cuts.size() - 1U;
    const auto half = [&](std::size_t dir1_idx, std::size_t dir2_idx,
                          std::size_t side) {
        return cell_far_field(facing(
            cell_corners(point_at, dir1_cuts, dir2_cuts, dir1_idx, dir2_idx),
            side));
    };
    std::vector<ShapeLink> shapes;
    const auto add = [&](std::size_t dir1_a, std::size_t dir2_a,
                         std::size_t dir1_b, std::size_t dir2_b,
                         bool along_dir1) {
        const double half_a = half(dir1_a, dir2_a, along_dir1 ? 1U : 2U);
        const double half_b = half(dir1_b, dir2_b, along_dir1 ? 3U : 0U);
        if (half_a > 0.0 && half_b > 0.0) {
            shapes.push_back(ShapeLink{
                .face_pair_a = face_pair_index(dir1_a, dir2_a, dir1_face_pairs),
                .face_pair_b = face_pair_index(dir1_b, dir2_b, dir1_face_pairs),
                .shape = 1.0 / ((1.0 / half_a) + (1.0 / half_b))});
        }
    };
    for (std::size_t dir2_idx = 0; dir2_idx < dir2_face_pairs; ++dir2_idx) {
        for (std::size_t dir1_idx = 0; dir1_idx + 1U < dir1_face_pairs;
             ++dir1_idx) {
            add(dir1_idx, dir2_idx, dir1_idx + 1U, dir2_idx, true);
        }
    }
    for (std::size_t dir1_idx = 0; dir1_idx < dir1_face_pairs; ++dir1_idx) {
        for (std::size_t dir2_idx = 0; dir2_idx + 1U < dir2_face_pairs;
             ++dir2_idx) {
            add(dir1_idx, dir2_idx, dir1_idx, dir2_idx + 1U, false);
        }
    }
    return shapes;
}

// The shapes of a planar patch: a triangle or a quadrilateral.
[[nodiscard]] std::vector<ShapeLink> planar_patch_shapes(
    const gmm::Primitive& primitive, const gmm::ThermalMesh& thermal_mesh) {
    const auto point_at = [&primitive](double dir1, double dir2) {
        return gmm::cutting::point_at_fractions(primitive, {dir1, dir2});
    };
    return planar_patch_shapes(point_at, thermal_mesh.get_dir1_mesh(),
                               thermal_mesh.get_dir2_mesh());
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

// The half-conductance from face pair (dir1_idx, dir2_idx) to the grid edge
// it borders, per unit conductivity-thickness, on a primitive with a profile:
// the same half-resistances profile_links measures to an interior edge.
[[nodiscard]] double profile_edge_factor(const MeridianProfile& profile,
                                         std::span<const double> dir1_cuts,
                                         std::span<const double> dir2_cuts,
                                         std::size_t dir1_idx,
                                         std::size_t dir2_idx,
                                         unsigned direction, bool at_end) {
    const double dir1_low = dir1_cuts[dir1_idx];
    const double dir1_high = dir1_cuts[dir1_idx + 1U];
    const double dir2_low = dir2_cuts[dir2_idx];
    const double dir2_high = dir2_cuts[dir2_idx + 1U];
    if (direction == 1U) {
        const std::optional<double> sector_ratio = profile.sector_angle_ratio();
        if (sector_ratio.has_value()) {
            const double rho_low = profile.rho(dir2_low);
            const double rho_high = profile.rho(dir2_high);
            const double outer = std::max(rho_low, rho_high);
            if (outer <= LENGTH_TOL) {
                return 0.0;
            }
            return sector_far_field_conductance(
                std::min(rho_low, rho_high) / outer,
                sector_ratio.value() * (profile.dir1_coordinate(dir1_high) -
                                        profile.dir1_coordinate(dir1_low)));
        }
        const double band =
            band_transverse_extent(profile, dir2_low, dir2_high);
        const double edge =
            profile.dir1_coordinate(at_end ? dir1_high : dir1_low);
        const double half = std::abs(
            edge - profile.dir1_coordinate(midpoint(dir1_low, dir1_high)));
        return half > 0.0 ? band / half : 0.0;
    }
    const double edge_fraction = at_end ? dir2_high : dir2_low;
    if (profile.on_axis(edge_fraction)) {
        return 0.0;  // the edge is a point
    }
    const double half =
        std::abs(profile.potential(edge_fraction) -
                 profile.reference_potential(dir2_low, dir2_high));
    const double angular_extent =
        profile.dir1_coordinate(dir1_high) - profile.dir1_coordinate(dir1_low);
    return half > 0.0 ? angular_extent / half : 0.0;
}

// One edge of a face-pair grid: the cuts it runs along, the index of the
// face pairs that border it across, and the fixed parameter it lies at.
struct GridEdge {
    std::span<const double> dir1_cuts;
    std::span<const double> dir2_cuts;
    unsigned direction = 1U;
    bool at_end = false;
    std::size_t fixed_idx = 0;
    double fixed_fraction = 0.0;

    [[nodiscard]] std::span<const double> along() const {
        return direction == 1U ? dir2_cuts : dir1_cuts;
    }
    // The (dir1, dir2) fractions of the point of the edge at `fraction`
    // along it.
    [[nodiscard]] Point2D at(double fraction) const {
        return direction == 1U ? Point2D{fixed_fraction, fraction}
                               : Point2D{fraction, fixed_fraction};
    }
    // The grid indices of the face pair at `cell` along the edge.
    [[nodiscard]] std::pair<std::size_t, std::size_t> indices(
        std::size_t cell) const {
        return direction == 1U ? std::pair{fixed_idx, cell}
                               : std::pair{cell, fixed_idx};
    }
};

[[nodiscard]] GridEdge grid_edge(const gmm::ThermalMesh& thermal_mesh,
                                 unsigned direction, bool at_end) {
    GridEdge edge{.dir1_cuts = thermal_mesh.get_dir1_mesh(),
                  .dir2_cuts = thermal_mesh.get_dir2_mesh(),
                  .direction = direction,
                  .at_end = at_end};
    const std::span<const double> across =
        direction == 1U ? edge.dir1_cuts : edge.dir2_cuts;
    edge.fixed_idx = at_end ? across.size() - 2U : 0U;
    edge.fixed_fraction = at_end ? across.back() : across.front();
    return edge;
}

// Whether a primitive's face pairs are flat cells with straight edges.
[[nodiscard]] bool flat_cells(const gmm::Primitive& primitive) {
    return std::holds_alternative<gmm::Rectangle>(primitive) ||
           std::holds_alternative<gmm::Triangle>(primitive) ||
           std::holds_alternative<gmm::Quadrilateral>(primitive);
}

// The corners of a flat face pair on a grid edge, turned to face it.
[[nodiscard]] std::array<Point3D, 4> edge_corners(
    const gmm::Primitive& primitive, const GridEdge& edge, std::size_t dir1_idx,
    std::size_t dir2_idx) {
    const auto point_at = [&primitive](double dir1, double dir2) {
        return gmm::cutting::point_at_fractions(primitive, {dir1, dir2});
    };
    const std::size_t side = edge.direction == 1U ? (edge.at_end ? 1U : 3U)
                                                  : (edge.at_end ? 2U : 0U);
    return facing(cell_corners(point_at, edge.dir1_cuts, edge.dir2_cuts,
                               dir1_idx, dir2_idx),
                  side);
}

// The face pair at `cell` along the edge, or none when its piece of the edge
// is a point or carries no conductance.
[[nodiscard]] std::optional<EdgeCell> edge_cell(
    const gmm::Primitive& primitive,
    const std::optional<MeridianProfile>& profile, const GridEdge& edge,
    std::size_t cell) {
    const std::span<const double> along = edge.along();
    const auto point = [&](double fraction) {
        return gmm::cutting::point_at_fractions(primitive, edge.at(fraction));
    };
    const std::array<Point3D, 2> ends{point(along[cell]),
                                      point(along[cell + 1U])};
    if ((ends[1] - ends[0]).norm() <= LENGTH_TOL) {
        return std::nullopt;
    }
    const auto [dir1_idx, dir2_idx] = edge.indices(cell);
    const bool flat = flat_cells(primitive);
    const std::array<Point3D, 4> corners =
        flat ? edge_corners(primitive, edge, dir1_idx, dir2_idx)
             : std::array<Point3D, 4>{};
    // A profile's closed form where it has one (a rectangle's is exact),
    // ESATAN's far field of the cell on a triangle or a quadrilateral.
    const double factor =
        profile.has_value()
            ? profile_edge_factor(*profile, edge.dir1_cuts, edge.dir2_cuts,
                                  dir1_idx, dir2_idx, edge.direction,
                                  edge.at_end)
            : cell_far_field(corners);
    if (!(factor > 0.0) || !std::isfinite(factor)) {
        return std::nullopt;
    }
    return EdgeCell{.face_pair = face_pair_index(dir1_idx, dir2_idx,
                                                 edge.dir1_cuts.size() - 1U),
                    .ends = ends,
                    .middle = point(midpoint(along[cell], along[cell + 1U])),
                    .factor = factor,
                    .flat = flat,
                    .corners = corners};
}

}  // namespace

namespace detail {

double sector_edge_conductance(double beta, double angle) {
    return sector_far_field_conductance(beta, angle);
}

}  // namespace detail

std::vector<EdgeCell> boundary_edge_cells(const gmm::Primitive& primitive,
                                          const gmm::ThermalMesh& thermal_mesh,
                                          unsigned direction, bool at_end) {
    std::vector<EdgeCell> cells;
    if (!thermal_mesh.is_valid() || (direction != 1U && direction != 2U)) {
        return cells;
    }
    const std::optional<MeridianProfile> profile = profile_of(primitive);
    const bool planar_patch =
        std::holds_alternative<gmm::Triangle>(primitive) ||
        std::holds_alternative<gmm::Quadrilateral>(primitive);
    if (!profile.has_value() && !planar_patch) {
        return cells;  // a cutter-only primitive
    }
    if (direction == 1U && profile.has_value() && profile->closes_ring()) {
        return cells;  // the seam of a full revolution is no edge
    }
    const GridEdge edge = grid_edge(thermal_mesh, direction, at_end);
    const std::size_t count = edge.along().size() - 1U;
    cells.reserve(count);
    for (std::size_t cell = 0; cell < count; ++cell) {
        if (std::optional<EdgeCell> found =
                edge_cell(primitive, profile, edge, cell)) {
            cells.push_back(*found);
        }
    }
    return cells;
}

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
    std::optional<std::vector<ShapeLink>> shapes;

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
            continue;
        }
        // The far fields are geometry: solved once for both sides.
        if (!shapes.has_value()) {
            shapes = planar_patch_shapes(primitive, thermal_mesh);
        }
        for (const ShapeLink& link : *shapes) {
            append_link(links, link.face_pair_a, link.face_pair_b, side,
                        conductance_thickness * link.shape);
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

double far_field_cut_link(const gmm::Primitive& primitive,
                          const gmm::ThermalMesh& thermal_mesh,
                          const FacePairLink& link,
                          const std::function<bool(const Point3D&)>& kept) {
    if (!flat_cells(primitive) || !thermal_mesh.is_valid()) {
        return 0.0;
    }
    const std::span<const double> dir1_cuts = thermal_mesh.get_dir1_mesh();
    const std::span<const double> dir2_cuts = thermal_mesh.get_dir2_mesh();
    const LinkCells cells = link_cells(link, dir1_cuts.size() - 1U);
    // The side of each face pair the link crosses: a's high side when it is
    // the lower of the two along the link.
    const bool a_low = cells.along_dir1 ? cells.dir1[0] < cells.dir1[1]
                                        : cells.dir2[0] < cells.dir2[1];
    const std::size_t high_side = cells.along_dir1 ? 1U : 2U;
    const std::size_t low_side = cells.along_dir1 ? 3U : 0U;
    const auto point_at = [&primitive](double dir1, double dir2) {
        return gmm::cutting::point_at_fractions(primitive, {dir1, dir2});
    };
    std::array<double, 2> whole{};
    std::array<double, 2> kept_part{};
    for (std::size_t end = 0; end < 2U; ++end) {
        const std::size_t side = (end == 0U) == a_low ? high_side : low_side;
        const std::array<Point3D, 4> corners =
            facing(cell_corners(point_at, dir1_cuts, dir2_cuts,
                                cells.dir1.at(end), cells.dir2.at(end)),
                   side);
        whole.at(end) = cell_far_field(corners);
        kept_part.at(end) = cell_far_field(corners, 0.0, 1.0, kept);
    }
    if (!(whole[0] > 0.0 && whole[1] > 0.0 && kept_part[0] > 0.0 &&
          kept_part[1] > 0.0)) {
        return 0.0;
    }
    const double ratio = ((1.0 / whole[0]) + (1.0 / whole[1])) /
                         ((1.0 / kept_part[0]) + (1.0 / kept_part[1]));
    const double conductance = link.conductance * ratio;
    return std::isfinite(conductance) ? conductance : 0.0;
}

double through_thickness_conductance(const gmm::ThermalMesh& thermal_mesh,
                                     double pair_area) {
    if (!(pair_area > 0.0)) {
        return 0.0;
    }
    const bool both_active =
        thermal_mesh.is_side_active(1U) && thermal_mesh.is_side_active(2U);
    switch (thermal_mesh.get_through_thickness()) {
        case gmm::ThroughThickness::None:
            return 0.0;
        case gmm::ThroughThickness::Effective:
            return both_active
                       ? thermal_mesh.get_through_conductance() * pair_area
                       : 0.0;
        case gmm::ThroughThickness::Bulk:
            if (!both_active) {
                return 0.0;
            }
            break;
        case gmm::ThroughThickness::ConductiveSides:
            if (!thermal_mesh.is_conductive_active(1U) ||
                !thermal_mesh.is_conductive_active(2U)) {
                return 0.0;
            }
            break;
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

double through_thickness_radiative(const gmm::ThermalMesh& thermal_mesh,
                                   double pair_area) {
    if (!(pair_area > 0.0) ||
        thermal_mesh.get_through_thickness() !=
            gmm::ThroughThickness::Effective ||
        !thermal_mesh.is_side_active(1U) || !thermal_mesh.is_side_active(2U)) {
        return 0.0;
    }
    return thermal_mesh.get_through_emittance() * pair_area;
}

}  // namespace pycanha::conduction
