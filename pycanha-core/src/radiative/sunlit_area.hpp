#pragma once

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>

#include "pycanha-core/utils/logger.hpp"

namespace pycanha::radiative::detail {

// The solar accumulators add up energy in whole units. The unit is as small as
// the area that draws sun samples allows without an overflow: a sample
// deposits at most cos(theta) * A of its face, so `total` bounds every cell. A
// celestial body draws none and must stay out: the area of a planet would make
// the unit a square metre and round every sample of a small face to it.
//
// Shared by the Vulkan and the Metal back end.
struct SunlitArea {
    double total = 0.0;     // [m^2]
    double smallest = 0.0;  // [m^2], of one face
};

// `emitters`: the faces that draw sun samples.
[[nodiscard]] inline SunlitArea sunlit_area(
    std::span<const double> face_areas,
    std::span<const std::uint32_t> emitters) {
    SunlitArea area{.total = 0.0,
                    .smallest = std::numeric_limits<double>::infinity()};
    for (const std::uint32_t face : emitters) {
        area.total += face_areas[face];
        area.smallest = std::min(area.smallest, face_areas[face]);
    }
    return area;
}

// True when the smallest face is worth so few units (1 / fp_scale each) that
// rounding a sample to a whole one can change its sunlight by 0.05 % or more.
[[nodiscard]] inline bool is_coarse(const SunlitArea& area,
                                    double fp_scale) noexcept {
    return area.smallest * fp_scale < 1024.0;
}

inline void warn_if_coarse(const SunlitArea& area, double fp_scale) {
    if (is_coarse(area, fp_scale)) {
        SPDLOG_LOGGER_WARN(
            pycanha::get_logger(),
            "radiative: the scene has {:.3g} m^2 of faces that take sunlight, "
            "too much to resolve its smallest one ({:.3g} m^2): the sunlight "
            "of small faces is wrong. The part of a planet or a moon must have "
            "PartKind::CelestialBody",
            area.total, area.smallest);
    }
}

}  // namespace pycanha::radiative::detail
