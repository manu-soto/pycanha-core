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

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/conduction/profile.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/primitives/quadrilateral.hpp"
#include "pycanha-core/gmm/primitives/triangle.hpp"

namespace pycanha::conduction {

namespace {

// Conductivity-thickness product of one side: the only material quantity an
// in-plane conductance depends on. Zero means "this sheet does not conduct".
[[nodiscard]] double side_conductance_thickness(
    const gmm::ThermalMesh& thermal_mesh, unsigned side) {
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
            side_conductance_thickness(thermal_mesh, side);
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
