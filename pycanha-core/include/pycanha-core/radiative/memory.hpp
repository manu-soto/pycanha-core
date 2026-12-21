#pragma once

#include <cstdint>

#include "pycanha-core/radiative/settings.hpp"

namespace pycanha::radiative {

class RadiativeScene;

// Sizing mechanism for the accumulator memory policy: the C++ side reports
// exact byte requirements, the caller (the Python layer) decides layout and
// tile_rows against Device::memory_budget() — so runs fail fast with a clear
// message instead of exhausting device memory mid-trace.
struct MemoryEstimate {
    // Full num_faces x (num_faces + virtual columns) accumulator, sized for
    // the u64 exchange cells (vf counting cells take half).
    std::uint64_t gpu_bytes_dense = 0;
    // One row of the tiled block scratch (+ nothing else — the scratch is
    // the only per-row cost).
    std::uint64_t gpu_bytes_per_tile_row = 0;
    // Resident scene cost: geometry, acceleration structures, tables.
    std::uint64_t gpu_bytes_scene = 0;
    // One readback block for the configured layout.
    std::uint64_t host_bytes_block = 0;
    // Escape-direction tally (EscapeTallyConfig; zero without one): its
    // device cells, rows x resolution^2 x 8 B with the layout's rows (the
    // accumulator's rows Dense, tile_rows Tiled); the host-visible staging
    // buffer of one read of them, as large, held only while a result (Dense)
    // or a block (Tiled) is read; and Tiled, at most, the host rows (one
    // dense row of resolution^2 x 8 B for each row something escapes from).
    std::uint64_t gpu_bytes_escape = 0;
    std::uint64_t host_bytes_escape_readback = 0;
    std::uint64_t host_bytes_escape_rows = 0;
};

[[nodiscard]] MemoryEstimate estimate_memory(
    const RadiativeScene& scene, const AccumConfig& config = {},
    const EscapeTallyConfig& escape = {});

// The same for a NodeExchangeAccumulator over `num_nodes` nodes: its rows are
// nodes and its row stride num_nodes + 1 + 3 (the faces in no node share one
// column), so the dense and per-row figures follow the node count; the
// scene cost is the scene's.
[[nodiscard]] MemoryEstimate estimate_node_memory(
    const RadiativeScene& scene, std::uint64_t num_nodes,
    const AccumConfig& config = {}, const EscapeTallyConfig& escape = {});

}  // namespace pycanha::radiative
