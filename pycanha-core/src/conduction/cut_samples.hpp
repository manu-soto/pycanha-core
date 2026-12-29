#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "pycanha-core/conduction/network_part.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/scene/resolve.hpp"

namespace pycanha::conduction::detail {

/// At or below this surviving fraction a face pair is gone; below one minus
/// it the face pair is cut.
inline constexpr double removed_fraction = 1e-9;

/// Whether a point lies in a cutter's solid, its boundary included: the
/// exact solid (a round cutter is not the polygon the cut backend builds).
/// False for a primitive that is not a closed solid.
[[nodiscard]] bool inside_solid(const gmm::Primitive& solid,
                                const Point3D& point);

/**
 * @brief Which points of a samples x samples grid over each face pair's own
 * parameter square the cuts of @p target keep.
 *
 * The points are the centres of the grid's cells, placed on the primitive;
 * one is kept when it lies inside every cutter that keeps what it encloses
 * and outside every other, each cutter taken as its exact solid. Only the
 * face pairs @p wanted names are sampled; the flags of each run in direction
 * 1 first, and a face pair not sampled has none.
 */
[[nodiscard]] std::vector<std::vector<std::uint8_t>> kept_samples(
    const gmm::detail::ResolvedTarget& target, std::size_t samples,
    std::span<const std::uint8_t> wanted);

/**
 * @brief Replaces the surviving fraction of every face pair a cut leaves in
 * part by the share of a samples x samples grid of its points that the cuts
 * keep (see kept_samples). Face pairs that are whole or gone keep theirs.
 */
void sample_cut_fractions(const gmm::detail::ResolvedTarget& target,
                          std::size_t samples, std::span<double> fraction);

/// Whether the cuts of @p target keep a point of the root frame: inside every
/// cutter that keeps what it encloses and outside every other, each cutter
/// taken as its exact solid.
[[nodiscard]] bool kept_by_cuts(const gmm::detail::ResolvedTarget& target,
                                const Point3D& point);

/**
 * @brief What the cuts leave of the face pairs of each of @p targets, empty
 * for one that is not cut, has no faces or is not @p wanted. The cut items'
 * uncut triangulations, a cache they fill, are made here; the cuts then run
 * in parallel. The result refers to @p targets (CutFacePairs::kept).
 */
[[nodiscard]] std::vector<CutFacePairs> cut_survivals(
    std::span<const gmm::detail::ResolvedTarget> targets,
    const TmmBuildOptions& options,
    const std::function<bool(const gmm::detail::ResolvedTarget&)>& wanted = {});

/// The face pairs a cut leaves in part, by their surviving fraction.
[[nodiscard]] std::vector<std::uint8_t> partly_cut(
    std::span<const double> fraction);

}  // namespace pycanha::conduction::detail
