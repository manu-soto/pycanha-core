#include "pycanha-core/conduction/links.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include "engine_detail.hpp"
#include "far_field.hpp"
#include "pycanha-core/conduction/cell_far_field.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/conduction/profile.hpp"
#include "pycanha-core/conduction/surface_far_field.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/cutting/cut_mesh_ops.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/primitives/quadrilateral.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/primitives/triangle.hpp"

namespace pycanha::conduction {

namespace detail {

double side_conductance_thickness(const gmm::ThermalMesh& thermal_mesh,
                                  unsigned side,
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

}  // namespace detail

namespace {

using detail::side_conductance_thickness;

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
// sphere pole; profile_cut_share follows the same law there): the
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

// Whether the last angular face pair is joined to the first.
[[nodiscard]] bool wraps_around(const MeridianProfile& profile,
                                const TmmBuildOptions& options,
                                std::size_t dir1_face_pairs) {
    return options.close_full_revolution && profile.closes_ring() &&
           dir1_face_pairs >= 2U;
}

// The share of an angular face pair that feeds each of its seams. A full
// revolution of only two joins them along both, one interface for ESATAN-TMS:
// the heat enters each face pair along its middle and leaves half by each
// seam, so what a seam sees is the half next to it, the whole of its flow
// from half as far.
[[nodiscard]] double seam_share(bool wraps, std::size_t dir1_face_pairs) {
    return wraps && dir1_face_pairs == 2U ? 0.5 : 1.0;
}

// Direction 1 on a disc or a cone of varying radius, whose face pairs unroll
// to annular sectors: the far-field conductances from the two face pairs to
// their shared edge, in series. A full revolution of only two face pairs joins
// them along both seams, which count as one interface (seam_share).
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
    const bool wraps = wraps_around(profile, options, dir1_face_pairs);
    const double share = seam_share(wraps, dir1_face_pairs);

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
    const bool wraps = wraps_around(profile, options, dir1_face_pairs);
    const double share = seam_share(wraps, dir1_face_pairs);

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
            return series_conductance(share * (edge - ref_lo),
                                      share * (ref_hi - edge),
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
        if (wraps) {
            const double last_ref = profile.dir1_coordinate(midpoint(
                dir1_cuts[dir1_face_pairs - 1U], dir1_cuts[dir1_face_pairs]));
            const double first_ref =
                profile.dir1_coordinate(midpoint(dir1_cuts[0], dir1_cuts[1]));
            const double half_last =
                profile.dir1_coordinate(dir1_cuts[dir1_face_pairs]) - last_ref;
            const double half_first =
                first_ref - profile.dir1_coordinate(dir1_cuts[0]);
            append_link(
                links,
                face_pair_index(dir1_face_pairs - 1U, dir2_idx,
                                dir1_face_pairs),
                face_pair_index(0U, dir2_idx, dir1_face_pairs), side,
                series_conductance(share * half_last, share * half_first,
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

// Whether a primitive's face pairs are flat cells with straight edges.
[[nodiscard]] bool flat_cells(const gmm::Primitive& primitive) {
    return std::holds_alternative<gmm::Rectangle>(primitive) ||
           std::holds_alternative<gmm::Triangle>(primitive) ||
           std::holds_alternative<gmm::Quadrilateral>(primitive);
}

// The surface between two cuts of each direction as seen from side `side`
// (numbered as in facing()), the grid on it even along the meridian.
[[nodiscard]] CellSurface surface_facing(const gmm::Primitive& primitive,
                                         const MeridianProfile& profile,
                                         const std::array<double, 2>& dir1,
                                         const std::array<double, 2>& dir2,
                                         std::size_t side) {
    return [&primitive, &profile, dir1, dir2, side](double along,
                                                    double across) -> Point3D {
        const bool around = side == 1U || side == 3U;
        const double depth = side == 1U || side == 2U ? across : 1.0 - across;
        const double share1 = around ? depth : along;
        const double share2 = around ? along : depth;
        return gmm::cutting::point_at_fractions(
            primitive, {dir1[0] + (share1 * (dir1[1] - dir1[0])),
                        profile.arc_fraction(dir2[0], dir2[1], share2)});
    };
}

// The far fields of the face pairs of a sphere or a paraboloid, which do not
// unroll and have no closed form near their axis. The face pairs of one band
// differ in their angular width only, so each width is solved once.
class BandFarFields {
  public:
    BandFarFields(const gmm::Primitive& primitive,
                  const MeridianProfile& profile,
                  std::span<const double> dir1_cuts,
                  std::span<const double> dir2_cuts)
        : _primitive(&primitive),
          _profile(&profile),
          _dir1_cuts(dir1_cuts),
          _dir2_cuts(dir2_cuts) {}

    // From `share` of face pair (dir1_idx, dir2_idx), as wide as that, to its
    // side `side`: its two meridians are mirror images.
    [[nodiscard]] double to(std::size_t dir1_idx, std::size_t dir2_idx,
                            std::size_t side, double share = 1.0) {
        const std::size_t like = side == 3U ? 1U : side;
        const double low = _dir1_cuts[dir1_idx];
        const double width = share * (_dir1_cuts[dir1_idx + 1U] - low);
        auto& solved = _solved[{dir2_idx, like}];
        const auto found = std::ranges::find_if(
            solved, [width](const std::array<double, 2>& entry) {
                return std::abs(entry[0] - width) <= 1e-12;
            });
        if (found != solved.end()) {
            return (*found)[1];
        }
        const double factor = surface_far_field(surface_facing(
            *_primitive, *_profile, {low, low + width},
            {_dir2_cuts[dir2_idx], _dir2_cuts[dir2_idx + 1U]}, like));
        solved.push_back({width, factor});
        return factor;
    }

  private:
    const gmm::Primitive* _primitive;
    const MeridianProfile* _profile;
    std::span<const double> _dir1_cuts;
    std::span<const double> _dir2_cuts;
    // (band, side) -> the angular widths solved, each with its far field.
    std::map<std::pair<std::size_t, std::size_t>,
             std::vector<std::array<double, 2>>>
        _solved;
};

// Whether the in-plane links of a primitive with a profile are far fields
// solved on its face pairs instead of a closed form.
[[nodiscard]] bool solved_far_fields(const MeridianProfile& profile) {
    return profile.kind() == MeridianProfile::Kind::Sphere ||
           profile.kind() == MeridianProfile::Kind::Paraboloid;
}

// The in-plane links of a sphere or a paraboloid, in the order profile_links
// gives them.
[[nodiscard]] std::vector<ShapeLink> band_shapes(
    const gmm::Primitive& primitive, const MeridianProfile& profile,
    const gmm::ThermalMesh& thermal_mesh, const TmmBuildOptions& options) {
    const std::span<const double> dir1_cuts = thermal_mesh.get_dir1_mesh();
    const std::span<const double> dir2_cuts = thermal_mesh.get_dir2_mesh();
    const std::size_t dir1_face_pairs = dir1_cuts.size() - 1U;
    const std::size_t dir2_face_pairs = dir2_cuts.size() - 1U;
    const bool wraps = wraps_around(profile, options, dir1_face_pairs);
    const double share = seam_share(wraps, dir1_face_pairs);
    BandFarFields far_fields(primitive, profile, dir1_cuts, dir2_cuts);
    std::vector<ShapeLink> shapes;
    const auto add = [&](std::size_t dir1_a, std::size_t dir2_a, double half_a,
                         std::size_t dir1_b, std::size_t dir2_b,
                         double half_b) {
        if (half_a > 0.0 && half_b > 0.0) {
            shapes.push_back(ShapeLink{
                .face_pair_a = face_pair_index(dir1_a, dir2_a, dir1_face_pairs),
                .face_pair_b = face_pair_index(dir1_b, dir2_b, dir1_face_pairs),
                .shape = 1.0 / ((1.0 / half_a) + (1.0 / half_b))});
        }
    };
    const std::size_t seams = wraps ? dir1_face_pairs : dir1_face_pairs - 1U;
    for (std::size_t band = 0; band < dir2_face_pairs; ++band) {
        for (std::size_t seam = 0; seam < seams; ++seam) {
            const std::size_t next =
                seam + 1U < dir1_face_pairs ? seam + 1U : 0U;
            add(seam, band, far_fields.to(seam, band, 1U, share), next, band,
                far_fields.to(next, band, 3U, share));
        }
    }
    for (std::size_t dir1_idx = 0; dir1_idx < dir1_face_pairs; ++dir1_idx) {
        for (std::size_t band = 0; band + 1U < dir2_face_pairs; ++band) {
            add(dir1_idx, band, far_fields.to(dir1_idx, band, 2U), dir1_idx,
                band + 1U, far_fields.to(dir1_idx, band + 1U, 0U));
        }
    }
    return shapes;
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

// The cuts of the thermal mesh and the cells of a link, by its own directions:
// "along" is the direction the link crosses, "across" that of its shared edge.
struct LinkDirections {
    std::span<const double> along_cuts;
    std::span<const double> across_cuts;
    std::array<std::size_t, 2> along_cell{};
    std::size_t across_cell = 0U;
};

[[nodiscard]] LinkDirections link_directions(
    const gmm::ThermalMesh& thermal_mesh, const LinkCells& cells) {
    if (cells.along_dir1) {
        return {.along_cuts = thermal_mesh.get_dir1_mesh(),
                .across_cuts = thermal_mesh.get_dir2_mesh(),
                .along_cell = cells.dir1,
                .across_cell = cells.dir2[0]};
    }
    return {.along_cuts = thermal_mesh.get_dir2_mesh(),
            .across_cuts = thermal_mesh.get_dir1_mesh(),
            .along_cell = cells.dir2,
            .across_cell = cells.dir1[0]};
}

// What a piece of the shared edge spans across the link, in a measure whose
// pieces add up to the whole. In a band that reaches the axis, where the
// potential does not, the temperature difference around it falls with rho, and
// that measure is the length along the meridian (see band_transverse_extent).
[[nodiscard]] double edge_span(const MeridianProfile& profile, bool along_dir1,
                               bool reaches_axis, double low, double high) {
    if (reaches_axis) {
        return profile.meridian_length(low, high);
    }
    return along_dir1
               ? profile.potential(high) - profile.potential(low)
               : profile.dir1_coordinate(high) - profile.dir1_coordinate(low);
}

// What a cut leaves of a link of a surface of revolution (or a rectangle): the
// estimate between the trimmed face pairs over the same estimate between the
// whole ones, in the profile's coordinates (see LinkDirections).
[[nodiscard]] double profile_cut_share(const gmm::Primitive& primitive,
                                       const MeridianProfile& profile,
                                       const gmm::ThermalMesh& thermal_mesh,
                                       const LinkCells& cells,
                                       const CutLinkGeometry& cut) {
    const bool along_dir1 = cells.along_dir1;
    const auto [along_cuts, across_cuts, along_cell, across_cell] =
        link_directions(thermal_mesh, cells);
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
    std::array<double, 2> whole_half{};
    for (std::size_t end = 0; end < 2U; ++end) {
        const std::size_t cell = along_cell.at(end);
        const double whole_reference =
            coordinate(midpoint(along_cuts[cell], along_cuts[cell + 1U]));
        // The centroid of a whole turn around the axis lies on it, where the
        // potential has no value: that reference stays.
        const double moved =
            coordinate(fractions(cut.centroid.at(end), cell, across_cell)[0]) -
            coordinate(
                fractions(cut.whole_centroid.at(end), cell, across_cell)[0]);
        const double reference =
            whole_reference + (std::isfinite(moved) ? moved : 0.0);
        const double edge =
            coordinate(end == 0U ? along_cuts[cell + 1U] : along_cuts[cell]);
        half.at(end) =
            std::max(end == 0U ? edge - reference : reference - edge, 0.0);
        whole_half.at(end) =
            end == 0U ? edge - whole_reference : whole_reference - edge;
    }

    // What the shared edge spans across the link, whole and as the cut leaves
    // it.
    const double low_cut = across_cuts[across_cell];
    const double high_cut = across_cuts[across_cell + 1U];
    const bool reaches_axis =
        along_dir1 && (profile.on_axis(low_cut) || profile.on_axis(high_cut));
    double whole_extent =
        edge_span(profile, along_dir1, reaches_axis, low_cut, high_cut);
    if (along_dir1 && profile.closes_ring() && along_cuts.size() == 3U) {
        // The two face pairs of a full revolution border along both seams, and
        // the pieces are those of both.
        whole_extent *= 2.0;
    }
    // On the seam of a face pair that goes all the way around, a point has the
    // fractions 0 and 1 alike: a piece runs the short way between its ends.
    const bool whole_turn =
        !along_dir1 && profile.closes_ring() && across_cuts.size() == 2U;
    double extent = 0.0;
    for (const auto& piece : cut.shared_edge) {
        const double first = fractions(piece[0], along_cell[0], across_cell)[1];
        double second = fractions(piece[1], along_cell[0], across_cell)[1];
        if (whole_turn) {
            // std::remainder would tie a Linux wheel to glibc 2.43.
            const double turn = second - first;
            second = first + (turn - std::round(turn));
        }
        extent += edge_span(profile, along_dir1, reaches_axis,
                            std::min(first, second), std::max(first, second));
    }
    return series_conductance(half[0], half[1], 1.0, extent) /
           series_conductance(whole_half[0], whole_half[1], 1.0, whole_extent);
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

// The same share for a planar primitive without a profile, from the discrete
// shared-edge form: the length of the edge, or of its surviving pieces, from
// each reference point, or where the cut moves it, to their midpoint.
[[nodiscard]] double discrete_cut_share(const gmm::Primitive& primitive,
                                        const gmm::ThermalMesh& thermal_mesh,
                                        const LinkCells& cells,
                                        const CutLinkGeometry& cut) {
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
    // The whole edge runs from the high side of face pair a.
    const double fixed = cells.along_dir1 ? dir1_cuts[cells.dir1[0] + 1U]
                                          : dir2_cuts[cells.dir2[0] + 1U];
    const auto corner = [&](std::size_t end) {
        return surface_point(
            primitive, cells.along_dir1
                           ? Point2D{fixed, dir2_cuts[cells.dir2[0] + end]}
                           : Point2D{dir1_cuts[cells.dir1[0] + end], fixed});
    };
    const Point3D whole_start = corner(0U);
    const Point3D whole_end = corner(1U);
    const Point3D whole_middle = 0.5 * (whole_start + whole_end);
    std::array<double, 2> distance{};
    std::array<double, 2> whole_distance{};
    for (std::size_t end = 0; end < 2U; ++end) {
        const std::size_t dir1 = cells.dir1.at(end);
        const std::size_t dir2 = cells.dir2.at(end);
        const Point2D middle{midpoint(dir1_cuts[dir1], dir1_cuts[dir1 + 1U]),
                             midpoint(dir2_cuts[dir2], dir2_cuts[dir2 + 1U])};
        const Point3D whole_reference = surface_point(primitive, middle);
        const Point3D reference =
            whole_reference +
            (on_surface(primitive, cut.centroid.at(end)) -
             on_surface(primitive, cut.whole_centroid.at(end)));
        distance.at(end) = (reference - edge_middle).norm();
        whole_distance.at(end) = (whole_reference - whole_middle).norm();
    }
    return series_conductance(distance[0], distance[1], 1.0, shared_length) /
           series_conductance(whole_distance[0], whole_distance[1], 1.0,
                              (whole_end - whole_start).norm());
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

// How near a face pair's edge, as a fraction of the face pair, it is asked
// whether a cut keeps it.
constexpr double edge_margin = 1e-4;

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

// The corners of a flat face pair on a grid edge, turned to face it.
[[nodiscard]] std::array<Point3D, 4> edge_corners(
    const gmm::Primitive& primitive, const GridEdge& edge, std::size_t dir1_idx,
    std::size_t dir2_idx) {
    const auto point_at = [&primitive](double dir1, double dir2) {
        return gmm::cutting::point_at_fractions(primitive, {dir1, dir2});
    };
    std::size_t side = edge.at_end ? 2U : 0U;
    if (edge.direction == 1U) {
        side = edge.at_end ? 1U : 3U;
    }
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

// Where along an edge `kept` changes, between two fractions it tells apart.
[[nodiscard]] double turning_point(const std::function<bool(double)>& kept,
                                   double low, double high) {
    const bool below = kept(low);
    for (int halving = 0; halving < 50; ++halving) {
        const double middle = midpoint(low, high);
        (kept(middle) == below ? low : high) = middle;
    }
    return midpoint(low, high);
}

// The fractions of the grid that bound a face pair, in each direction.
[[nodiscard]] std::array<std::array<double, 2>, 2> cell_limits(
    const gmm::ThermalMesh& thermal_mesh, MeshIndex face_pair) {
    const std::span<const double> dir1_cuts = thermal_mesh.get_dir1_mesh();
    const std::span<const double> dir2_cuts = thermal_mesh.get_dir2_mesh();
    const std::size_t dir1_face_pairs = dir1_cuts.size() - 1U;
    const std::size_t dir1_idx =
        static_cast<std::size_t>(face_pair) % dir1_face_pairs;
    const std::size_t dir2_idx =
        static_cast<std::size_t>(face_pair) / dir1_face_pairs;
    return {{{dir1_cuts[dir1_idx], dir1_cuts[dir1_idx + 1U]},
             {dir2_cuts[dir2_idx], dir2_cuts[dir2_idx + 1U]}}};
}

// A face pair as a surface with the edge `direction`, `at_end` at across = 1.
[[nodiscard]] CellSurface cell_facing(const gmm::Primitive& primitive,
                                      const std::array<double, 2>& dir1,
                                      const std::array<double, 2>& dir2,
                                      unsigned direction, bool at_end) {
    return [&primitive, dir1, dir2, around = direction == 1U, at_end](
               double along, double across) -> Point3D {
        const double depth = at_end ? across : 1.0 - across;
        const double share1 = around ? depth : along;
        const double share2 = around ? along : depth;
        return gmm::cutting::point_at_fractions(
            primitive, {dir1[0] + (share1 * (dir1[1] - dir1[0])),
                        dir2[0] + (share2 * (dir2[1] - dir2[0]))});
    };
}

// The pieces of an edge that `kept` keeps, by its fractions.
[[nodiscard]] std::vector<detail::EdgePiece> kept_pieces(
    const std::function<bool(double)>& kept) {
    // How finely the edge is looked at: a notch narrower than this may pass.
    constexpr std::size_t samples = 64;
    std::vector<detail::EdgePiece> pieces;
    double last = edge_margin;
    bool inside = kept(last);
    double start = 0.0;
    for (std::size_t sample = 0; sample <= samples; ++sample) {
        const double here = sample < samples
                                ? (static_cast<double>(sample) + 0.5) / samples
                                : 1.0 - edge_margin;
        if (kept(here) != inside) {
            const double turn = turning_point(kept, last, here);
            if (inside) {
                pieces.push_back({start, turn});
            }
            start = turn;
            inside = !inside;
        }
        last = here;
    }
    if (inside) {
        pieces.push_back({start, 1.0});
    }
    return pieces;
}

}  // namespace

namespace detail {

double sector_edge_conductance(double beta, double angle) {
    return sector_far_field_conductance(beta, angle);
}

double edge_far_field(const gmm::Primitive& primitive,
                      const gmm::ThermalMesh& thermal_mesh, unsigned direction,
                      bool at_end, MeshIndex face_pair,
                      std::span<const EdgePiece> pieces,
                      const PointFilter& kept) {
    const auto [dir1, dir2] = cell_limits(thermal_mesh, face_pair);
    const std::optional<MeridianProfile> profile = profile_of(primitive);
    if (flat_cells(primitive) || !profile.has_value()) {
        return far_field_to_pieces(
            cell_facing(primitive, dir1, dir2, direction, at_end), pieces,
            kept);
    }
    std::size_t side = at_end ? 2U : 0U;
    if (direction == 1U) {
        side = at_end ? 1U : 3U;
    }
    return far_field_to_pieces(
        surface_facing(primitive, *profile, dir1, dir2, side), pieces, kept);
}

KeptEdge kept_edge(const gmm::Primitive& primitive,
                   const gmm::ThermalMesh& thermal_mesh, unsigned direction,
                   bool at_end, MeshIndex face_pair, const PointFilter& kept) {
    const auto [dir1, dir2] = cell_limits(thermal_mesh, face_pair);
    const CellSurface cell =
        cell_facing(primitive, dir1, dir2, direction, at_end);
    // The edge is asked about just inside the face pair: a cutter that only
    // touches it takes nothing.
    KeptEdge edge{.pieces = kept_pieces([&](double along) {
                      return kept(cell(along, 1.0 - edge_margin));
                  })};
    edge.factor = edge_far_field(primitive, thermal_mesh, direction, at_end,
                                 face_pair, edge.pieces, kept);
    return edge;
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
        if (profile.has_value() && !solved_far_fields(*profile)) {
            profile_links(*profile, thermal_mesh.get_dir1_mesh(),
                          thermal_mesh.get_dir2_mesh(), side,
                          conductance_thickness, options, links);
            continue;
        }
        // The far fields are geometry: solved once for both sides.
        if (!shapes.has_value()) {
            shapes =
                profile.has_value()
                    ? band_shapes(primitive, *profile, thermal_mesh, options)
                    : planar_patch_shapes(primitive, thermal_mesh);
        }
        for (const ShapeLink& link : *shapes) {
            append_link(links, link.face_pair_a, link.face_pair_b, side,
                        conductance_thickness * link.shape);
        }
    }
}

double cut_link_conductance(const gmm::Primitive& primitive,
                            const gmm::ThermalMesh& thermal_mesh,
                            const FacePairLink& link,
                            const CutLinkGeometry& cut) {
    if (!thermal_mesh.is_valid() || link.conductance <= 0.0 ||
        cut.shared_edge.empty()) {
        return 0.0;
    }
    const LinkCells cells =
        link_cells(link, thermal_mesh.get_dir1_mesh().size() - 1U);
    const std::optional<MeridianProfile> profile = profile_of(primitive);
    const double share =
        profile.has_value()
            ? profile_cut_share(primitive, *profile, thermal_mesh, cells, cut)
            : discrete_cut_share(primitive, thermal_mesh, cells, cut);
    return std::isfinite(share) ? link.conductance * share : 0.0;
}

double far_field_cut_shape(const gmm::Primitive& primitive,
                           const gmm::ThermalMesh& thermal_mesh,
                           const TmmBuildOptions& options,
                           const FacePairLink& link,
                           const std::function<bool(const Point3D&)>& kept) {
    const std::optional<MeridianProfile> profile = profile_of(primitive);
    const bool flat = flat_cells(primitive);
    if (!thermal_mesh.is_valid() || (!flat && !profile.has_value())) {
        return 0.0;
    }
    const std::span<const double> dir1_cuts = thermal_mesh.get_dir1_mesh();
    const std::span<const double> dir2_cuts = thermal_mesh.get_dir2_mesh();
    const LinkCells cells = link_cells(link, dir1_cuts.size() - 1U);
    const auto point_at = [&primitive](double dir1, double dir2) {
        return gmm::cutting::point_at_fractions(primitive, {dir1, dir2});
    };
    const std::size_t dir1_face_pairs = dir1_cuts.size() - 1U;
    const double share =
        cells.along_dir1 && profile.has_value()
            ? seam_share(wraps_around(*profile, options, dir1_face_pairs),
                         dir1_face_pairs)
            : 1.0;
    double resistance = 0.0;
    for (std::size_t end = 0; end < 2U; ++end) {
        const std::size_t dir1_idx = cells.dir1.at(end);
        const std::size_t dir2_idx = cells.dir2.at(end);
        // A link leaves face pair a by its high side and enters b by its low
        // one, the wrap of a full revolution too.
        const std::size_t high_side = cells.along_dir1 ? 1U : 2U;
        const std::size_t low_side = cells.along_dir1 ? 3U : 0U;
        const std::size_t side = end == 0U ? high_side : low_side;
        // The part of the face pair that feeds this seam.
        std::array<double, 2> around{dir1_cuts[dir1_idx],
                                     dir1_cuts[dir1_idx + 1U]};
        const double width = share * (around[1] - around[0]);
        if (end == 0U) {
            around[0] = around[1] - width;
        } else {
            around[1] = around[0] + width;
        }
        const double half =
            flat ? cell_far_field(
                       facing(cell_corners(point_at, dir1_cuts, dir2_cuts,
                                           dir1_idx, dir2_idx),
                              side),
                       0.0, 1.0, kept)
                 : surface_far_field(surface_facing(primitive, *profile, around,
                                                    {dir2_cuts[dir2_idx],
                                                     dir2_cuts[dir2_idx + 1U]},
                                                    side),
                                     kept);
        if (!(half > 0.0)) {
            return 0.0;
        }
        resistance += 1.0 / half;
    }
    return 1.0 / resistance;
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
