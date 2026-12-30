#pragma once

#include <manifold/manifold.h>

#include <cstdint>

#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/mesh/trimesh.hpp"

namespace pycanha::gmm::cutting {

struct ProxyMeta {
    GeometryId source_item_id;
    double thickness;
    std::uint32_t outer_original_id;
};

/// The numbers of a vertex of a proxy shell: its position, and after it, from
/// `PROXY_TO_SURFACE` on, the way from there to the point of the surface it
/// stands for.
inline constexpr std::uint64_t PROXY_PROPERTIES = 6U;
inline constexpr std::uint64_t PROXY_TO_SURFACE = 3U;

/// A closed shell about a surface, a skin at half the thickness on each side.
/// Neither skin lies on the surface: what a cut leaves of one is taken back to
/// it by the way that each vertex carries, which a boolean operation
/// interpolates at the vertices it makes. It carries the way and not the point
/// because the operation may take the numbers of a vertex from another one
/// within its tolerance, half the thickness: the ways of the two are nearly the
/// same, their points are not.
[[nodiscard]] manifold::Manifold build_primitive_proxy(
    const TriMeshD& triangulated_primitive, const ProxyMeta& meta);

}  // namespace pycanha::gmm::cutting
