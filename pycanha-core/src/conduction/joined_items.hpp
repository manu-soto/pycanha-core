#pragma once

#include <span>
#include <vector>

#include "pycanha-core/conduction/network_part.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/scene/resolve.hpp"

namespace pycanha::conduction::detail {

/// conduction::model_parts with the items of the scene already placed
/// (gmm::detail::collect_targets) and what the cuts leave of each
/// (cut_survivals): an edge interface joins what is left of the two items it
/// names.
[[nodiscard]] std::vector<NetworkPart> model_parts(
    const gmm::GeometryModel& gmm, const TmmBuildOptions& options,
    std::span<const gmm::detail::ResolvedTarget> targets,
    std::span<const CutFacePairs> cuts);

}  // namespace pycanha::conduction::detail
