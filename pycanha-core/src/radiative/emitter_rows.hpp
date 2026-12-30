#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace pycanha::radiative::detail {

// The rows that a block of emitters wrote: each once. A face listed twice
// sends its rays twice, all into its one row, which a Tiled block then adds
// to the host rows once.
[[nodiscard]] inline std::vector<std::uint32_t> written_rows(
    std::vector<std::uint32_t> emitters) {
    std::ranges::sort(emitters);
    const auto repeated = std::ranges::unique(emitters);
    emitters.erase(repeated.begin(), repeated.end());
    return emitters;
}

}  // namespace pycanha::radiative::detail
