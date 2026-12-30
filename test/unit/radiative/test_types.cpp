#include <catch2/catch_test_macros.hpp>
#include <cstdint>

#include "pycanha-core/radiative/radiative.hpp"
#include "radiative/compacted_size.hpp"
#include "radiative/submission_size.hpp"

namespace rad = pycanha::radiative;

TEST_CASE("radiative types: trace settings defaults", "[radiative]") {
    const rad::TraceSettings settings;
    REQUIRE(settings.rays_per_face == 10'000);
    REQUIRE(settings.seed == 0);
    REQUIRE(settings.max_bounces == 10'000);
}

TEST_CASE("radiative types: accumulator config defaults", "[radiative]") {
    const rad::AccumConfig config;
    REQUIRE(config.layout == rad::AccumLayout::Dense);
    REQUIRE(config.tile_rows == 0);
    REQUIRE(config.sparse_threshold == 0.0);
}

TEST_CASE("radiative types: an untraced result carries an empty matrix",
          "[radiative]") {
    const rad::VfResult result;
    REQUIRE(result.vf.rows() == 0);
    REQUIRE(result.vf.cols() == 0);
    REQUIRE(result.vf.nonZeros() == 0);
}

TEST_CASE("radiative types: results carry statistics", "[radiative]") {
    const rad::VfResult vf_result;
    REQUIRE(vf_result.stats.total_rays == 0);
    const rad::ExchangeResult exchange_result;
    REQUIRE(exchange_result.band == rad::Band::IR);
    const rad::SolarResult solar_result;
    REQUIRE(solar_result.direct.size() == 0);
}

TEST_CASE("radiative types: the size of a GPU submission follows its time",
          "[radiative]") {
    using pycanha::radiative::detail::SubmissionSize;
    // 65 535 workgroups of 64 rays: the widest dispatch every Vulkan device
    // takes.
    constexpr std::uint64_t most = std::uint64_t{65'535} * 64;
    // As many rays as 64 bounces each allow, whatever the limit is.
    SubmissionSize size(10'000, 1);
    REQUIRE(size.rays_per_emitter() == most * 64 / 10'000);
    REQUIRE(SubmissionSize(64, 1).rays_per_emitter() == most);
    REQUIRE(SubmissionSize(10'000, 65'535).rays_per_emitter() == 1);
    // Short submissions grow eight times, up to the most.
    size.took(1'000, 1.0e-4);
    REQUIRE(size.rays_per_emitter() == 8'000);
    size.took(most, 1.0e-4);
    REQUIRE(size.rays_per_emitter() == most);
    // Long ones shrink to a quarter of a second, never to nothing.
    size.took(1'000, 1.0);
    REQUIRE(size.rays_per_emitter() == 250);
    size.took(1, 10.0);
    REQUIRE(size.rays_per_emitter() == 1);

    // With several dispatches in a submission, the first one is as careful,
    // and the most grows with them; a dispatch never does.
    SubmissionSize several(10'000, 1'000, 256);
    REQUIRE(several.rays_per_emitter() == most * 64 / 10'000 / 1'000);
    REQUIRE(several.rays_per_dispatch() == most / 1'000);
    several.took(most, 1.0e-4);
    REQUIRE(several.rays_per_emitter() == most / 1'000 * 256);
    REQUIRE(several.rays_per_dispatch() == most / 1'000);
}

TEST_CASE("radiative types: a compacted block fits what a kernel reaches",
          "[radiative]") {
    using pycanha::radiative::detail::compacted_bytes;
    // 16 bytes per cell. The buffer there serves while they fit, and grows by
    // half at least.
    REQUIRE(compacted_bytes(100, 1'600, 1U << 30U) == 1'600U);
    REQUIRE(compacted_bytes(101, 1'600, 1U << 30U) == 2'400U);
    REQUIRE(compacted_bytes(1'000, 1'600, 1U << 30U) == 16'000U);
    // Never past what the device lets a kernel reach, in whole entries.
    REQUIRE(compacted_bytes(101, 1'600, 2'015) == 2'000U);
    REQUIRE(compacted_bytes(125, 1'600, 2'015) == 2'000U);
    REQUIRE_FALSE(compacted_bytes(126, 1'600, 2'015).has_value());
    // Nor past the 32-bit indices of the kernel.
    constexpr std::uint64_t large = std::uint64_t{1} << 40U;
    REQUIRE(compacted_bytes((1ULL << 31U) - 1, 0, large).has_value());
    REQUIRE_FALSE(compacted_bytes(1ULL << 31U, 0, large).has_value());
}
