#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

namespace pycanha::radiative::detail {

// Bytes of the buffer that takes the `cells` non-zero cells of a block, 16
// bytes each (column and value), when the one there has `held` bytes: that
// one if they fit, else half as large again at least. Nothing when no buffer
// can take them, and the block is read back whole: the kernel addresses the
// entries with 32-bit word indices, and it reaches only the first
// `max_buffer_bytes` of a buffer, with no error beyond them.
[[nodiscard]] constexpr std::optional<std::uint64_t> compacted_bytes(
    std::uint64_t cells, std::uint64_t held, std::uint64_t max_buffer_bytes) {
    constexpr std::uint64_t entry_bytes = 2 * sizeof(std::uint64_t);
    const std::uint64_t most = max_buffer_bytes / entry_bytes;
    if (cells > most || 2 * cells > std::numeric_limits<std::uint32_t>::max()) {
        return std::nullopt;
    }
    if (cells * entry_bytes <= held) {
        return held;
    }
    return std::min(std::max(cells * entry_bytes, held + (held / 2)),
                    most * entry_bytes);
}

}  // namespace pycanha::radiative::detail
