// Escape-direction tally, host side: its assembly from fixed-point cells in
// both layouts, the balance check against the space column, the rows matched
// to a projected space column, and the Metal backend's refusal. The traced
// tally is tested in test_vk_escape_tally.cpp (Vulkan).

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "pycanha-core/radiative/results.hpp"
#include "radiative/exchange_assemble.hpp"
#include "radiative/pair_walk.hpp"
#include "scene_fixtures.hpp"

#ifdef __APPLE__
#include <array>
#include <stdexcept>

#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#endif

namespace rad = pycanha::radiative;
namespace detail = pycanha::radiative::detail;
using radiative_fixtures::csr_bit_identical;
using radiative_fixtures::csr_value;

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

TEST_CASE(
    "radiative escape assembly: both layouts give one matrix, and the "
    "balance check sees a missing escape",
    "[radiative][exchange][assemble][escape]") {
    // Two faces, four cells, 8 rays per row, 1/1024 fixed point.
    constexpr double fp_scale = 1024.0;
    constexpr std::size_t faces = 2;
    constexpr std::size_t bins = 4;
    const std::vector<std::uint64_t> rays{8, 8};
    const std::vector<double> areas{2.0, 1.0};
    const std::vector<double> emissivity{0.5, 1.0};
    const auto unit = static_cast<std::uint64_t>(fp_scale);

    // Face 0: every ray escapes, 3 through cell 0 and 5 through cell 2.
    // Face 1: none does; all its energy lands on face 0.
    std::vector<std::uint64_t> tally_dense(faces * bins, 0);
    tally_dense[0] = 3 * unit;
    tally_dense[2] = 5 * unit;
    std::vector<std::vector<std::uint64_t>> tally_rows(faces);
    tally_rows[0] = {3 * unit, 0, 5 * unit, 0};
    const std::size_t cols =
        faces + static_cast<std::size_t>(rad::num_virtual_columns);
    const std::size_t space =
        faces + static_cast<std::size_t>(rad::space_column_offset);
    std::vector<std::uint64_t> cells_dense(faces * cols, 0);
    cells_dense[space] = 8 * unit;
    cells_dense[cols] = 8 * unit;
    std::vector<detail::HostCountRow> cells_rows(faces);
    cells_rows[0][static_cast<std::uint32_t>(space)] = 8 * unit;
    cells_rows[1][0] = 8 * unit;

    const auto assemble = [&](const detail::EscapeCellSource& source) {
        return detail::assemble_escape(
            detail::EscapeInputs{.cells = source,
                                 .bins = bins,
                                 .areas = areas,
                                 .emissivity = emissivity,
                                 .rays_per_row = rays,
                                 .fp_scale = fp_scale});
    };
    const rad::SparseMatrix dense =
        assemble(std::span<const std::uint64_t>(tally_dense));
    const rad::SparseMatrix tiled =
        assemble(std::span<const std::vector<std::uint64_t>>(tally_rows));
    REQUIRE(csr_bit_identical(dense, tiled));
    REQUIRE(dense.rows() == 2);
    REQUIRE(dense.cols() == 4);
    // A eps / N = 2 * 0.5 / 8 per ray-energy unit: exact dyadic values.
    REQUIRE(csr_value(dense, 0, 0) == 0.375);
    REQUIRE(csr_value(dense, 0, 2) == 0.625);
    REQUIRE(dense.nonZeros() == 2);

    const auto balance = [&](const detail::ExchangeCellSource& matrix,
                             const detail::EscapeCellSource& tally) {
        return detail::escape_balance_error(matrix, tally, bins, rays);
    };
    const detail::ExchangeCellSource matrix_dense =
        std::span<const std::uint64_t>(cells_dense);
    const detail::ExchangeCellSource matrix_tiled =
        std::span<const detail::HostCountRow>(cells_rows);
    REQUIRE(balance(matrix_dense,
                    std::span<const std::uint64_t>(tally_dense)) == 0);
    REQUIRE(balance(matrix_tiled, std::span<const std::vector<std::uint64_t>>(
                                      tally_rows)) == 0);
    // The negative control: one escape missing from the tally.
    tally_dense[2] -= unit;
    REQUIRE(balance(matrix_dense,
                    std::span<const std::uint64_t>(tally_dense)) == unit);
    tally_rows[0][2] -= unit;
    REQUIRE(balance(matrix_tiled, std::span<const std::vector<std::uint64_t>>(
                                      tally_rows)) == unit);
}

TEST_CASE(
    "radiative escape assembly: rows are matched to a projected space "
    "column",
    "[radiative][exchange][assemble][escape]") {
    // Two faces, two cells; the stored space column of row 0 is 1.5 where
    // the tally traced 1.0, row 1 traced nothing.
    rad::SparseMatrix escape(2, 2);
    escape.insert(0, 0) = 0.25;
    escape.insert(0, 1) = 0.75;
    escape.makeCompressed();
    const auto cols = 2 + rad::num_virtual_columns;
    rad::SparseMatrix factors(2, cols);
    factors.insert(0, 1) = 0.5;
    factors.insert(0, 2 + rad::space_column_offset) = 1.5;
    factors.insert(1, 2 + rad::lost_column_offset) = 0.1;
    factors.makeCompressed();
    detail::match_stored_space(escape, factors);
    REQUIRE(csr_value(escape, 0, 0) == Catch::Approx(0.375));
    REQUIRE(csr_value(escape, 0, 1) == Catch::Approx(1.125));
    REQUIRE(escape.row(1).nonZeros() == 0);
}

#ifdef __APPLE__
TEST_CASE("radiative escape tally: the Metal backend refuses a tally",
          "[radiative][gpu][exchange][escape]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = radiative_fixtures::make_parallel_plates(1.0);
    const std::array<std::array<float, 6>, 1> rows{
        radiative_fixtures::gray_row(0.5F)};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    const rad::RadiativeScene scene(
        device, model->mesh_parts(),
        radiative_fixtures::make_materials(rows, pair_rows));
    REQUIRE_THROWS_AS(
        rad::ExchangeAccumulator(scene, rad::Band::IR, rad::AccumConfig{},
                                 rad::EscapeTallyConfig{.resolution = 8}),
        std::invalid_argument);
}
#endif

// NOLINTEND(readability-function-cognitive-complexity)
