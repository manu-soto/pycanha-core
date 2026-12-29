// Escape-direction tally, traced (Vulkan only: the Metal backend refuses a
// tally). Against the cosine law per cell for plates facing three ways
// (a swapped or mirrored bin fails at least one), against the space column
// it splits, against geometry that hides part of the sky or sends the
// escapes elsewhere (a black, a grey, a mirror and a half-transmitting
// sheet), across layouts and resolutions, and against the solar kernel by
// reciprocity.
//
// Tolerances: a cell's share p of R rays is binomial, sigma =
// sqrt(p (1 - p) / R), and checks allow 5 sigma (about one false alarm in
// 1.7 million per check); cells the geometry empties must hold exactly zero.
// 20 000 rays per face resolve the shares of 64 to 256 cells to a few per
// cent, which is what these checks need.

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "direction_grid_fixtures.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/primitives/sphere.hpp"
#include "pycanha-core/gmm/scene/geometry_group.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/direction_grid.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/memory.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/scene_part.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "scene_fixtures.hpp"

namespace rad = pycanha::radiative;
using direction_grid_fixtures::binned_sphere_view_factor;
using direction_grid_fixtures::cell_origin;
using direction_grid_fixtures::cone_coverage;
using direction_grid_fixtures::lambert_shares;
using direction_grid_fixtures::sphere_axis;
using direction_grid_fixtures::sphere_half_angle;
using direction_grid_fixtures::sphere_view_factor;
using pycanha::Vector2D;
using pycanha::Vector3D;
using radiative_fixtures::csr_bit_identical;
using radiative_fixtures::csr_value;
using radiative_fixtures::gray_row;
using radiative_fixtures::make_box_enclosure;
using radiative_fixtures::make_materials;
using radiative_fixtures::make_parallel_plates;

// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

constexpr std::uint64_t rays = 20'000;

using Row = std::array<float, 6>;

// A plate with corners p0, p1 = p0 + edge1, p2 = p0 + edge2: faces 0/1,
// side 1 along edge1 x edge2.
[[nodiscard]] std::unique_ptr<pycanha::gmm::GeometryModel> make_plate(
    const Vector3D& edge1, const Vector3D& edge2) {
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("plate");
    const Vector3D origin = Vector3D::Zero();
    model->add(std::make_shared<GeometryItem>(
        "plate", Rectangle(origin, origin + edge1, origin + edge2),
        ThermalMesh{}));
    return model;
}

// A unit plate (faces 0/1, side 1 up at z = 0) under a 3 x 3 sheet at
// z = 0.5 (faces 2/3, side 1 up) that overhangs it by 1 on every side: from
// any point of the plate, every direction within atan(2) of the zenith
// (|u| + |v| <= 0.7435 on the grid) meets the sheet's underside.
[[nodiscard]] std::unique_ptr<pycanha::gmm::GeometryModel>
make_plate_under_sheet() {
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("covered");
    model->add(std::make_shared<GeometryItem>(
        "plate", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh{}));
    model->add(std::make_shared<GeometryItem>(
        "sheet",
        Rectangle({-1.0, -1.0, 0.5}, {2.0, -1.0, 0.5}, {-1.0, 2.0, 0.5}),
        ThermalMesh{}));
    return model;
}

[[nodiscard]] std::vector<double> uniform_cuts(std::size_t cells) {
    std::vector<double> cuts(cells + 1);
    for (std::size_t index = 0; index < cuts.size(); ++index) {
        cuts[index] = static_cast<double>(index) / static_cast<double>(cells);
    }
    return cuts;
}

// A unit plate cut into cells_u x cells_v face pairs.
[[nodiscard]] std::unique_ptr<pycanha::gmm::GeometryModel> make_meshed_plate(
    std::size_t cells_u, std::size_t cells_v) {
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("plate");
    model->add(std::make_shared<GeometryItem>(
        "plate", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh(uniform_cuts(cells_u), uniform_cuts(cells_v))));
    return model;
}

// One material row for every face pair of `model`.
[[nodiscard]] rad::RadiativeScene make_scene(
    rad::Device& device, const pycanha::gmm::GeometryModel& model,
    float absorptivity) {
    const std::array<Row, 1> rows{gray_row(absorptivity)};
    const std::vector<int> pair_rows(
        static_cast<std::size_t>(model.mesh().nf()) / 2, 0);
    return {device, model.mesh_parts(), make_materials(rows, pair_rows)};
}

[[nodiscard]] rad::ExchangeAccumulator tally_accumulator(
    const rad::RadiativeScene& scene, std::uint32_t resolution,
    const rad::AccumConfig& config = {}, rad::Band band = rad::Band::IR) {
    return rad::ExchangeAccumulator(
        scene, band, config, rad::EscapeTallyConfig{.resolution = resolution});
}

[[nodiscard]] Eigen::Index space_column(const rad::RadiativeScene& scene) {
    return static_cast<Eigen::Index>(
        static_cast<std::int64_t>(scene.num_faces()) +
        rad::space_column_offset);
}

[[nodiscard]] double row_sum(const rad::SparseMatrix& matrix,
                             Eigen::Index row) {
    double sum = 0.0;
    for (rad::SparseMatrix::InnerIterator entry(matrix, row); entry; ++entry) {
        sum += entry.value();
    }
    return sum;
}

// The smallest and the largest |u| + |v| over a cell's square: the cell
// lies in the upper hemisphere when the largest is at most 1, in the lower
// one when the smallest is at least 1.
struct L1Extent {
    double low = 0.0;
    double high = 0.0;
};

[[nodiscard]] L1Extent l1_extent(const rad::DirectionGrid& grid,
                                 std::uint32_t bin) {
    const Vector2D origin = cell_origin(grid, bin);
    const double side = 2.0 / static_cast<double>(grid.resolution());
    const auto nearest = [](double low, double high) {
        return low < 0.0 && high > 0.0
                   ? 0.0
                   : std::min(std::abs(low), std::abs(high));
    };
    const auto farthest = [](double low, double high) {
        return std::max(std::abs(low), std::abs(high));
    };
    const double u_end = origin.x() + side;
    const double v_end = origin.y() + side;
    return {.low = nearest(origin.x(), u_end) + nearest(origin.y(), v_end),
            .high = farthest(origin.x(), u_end) + farthest(origin.y(), v_end)};
}

// Every cell of `row` against the cosine law about `normal`: the stored
// value over the emissive area is the cell's share of the emission.
void require_cosine_law(const rad::SparseMatrix& escape, Eigen::Index row,
                        const rad::DirectionGrid& grid, const Vector3D& normal,
                        double emissive_area) {
    const std::vector<double> expected = lambert_shares(grid, normal, 32);
    for (std::uint32_t bin = 0; bin < grid.num_bins(); ++bin) {
        const double share = csr_value(escape, row, bin) / emissive_area;
        const double sigma = std::sqrt(expected[bin] * (1.0 - expected[bin]) /
                                       static_cast<double>(rays));
        // A cell wholly behind the plate gets nothing at all.
        REQUIRE(std::abs(share - expected[bin]) <= (5.0 * sigma) + 1e-12);
    }
}

}  // namespace

TEST_CASE(
    "radiative escape tally: plates facing three ways follow the "
    "cosine law in every cell",
    "[radiative][gpu][exchange][escape]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // +z, +x and 40 degrees off +z toward +x: a cosine law about z alone is
    // blind to a swapped or mirrored u and v, these three are not.
    const double tilt = 40.0 * std::numbers::pi / 180.0;
    const std::array<std::array<Vector3D, 2>, 3> edges{{
        {Vector3D(1.0, 0.0, 0.0), Vector3D(0.0, 1.0, 0.0)},
        {Vector3D(0.0, 1.0, 0.0), Vector3D(0.0, 0.0, 1.0)},
        {Vector3D(0.0, 1.0, 0.0),
         Vector3D(-std::cos(tilt), 0.0, std::sin(tilt))},
    }};
    rad::Device device = rad::Device::create();
    const rad::DirectionGrid grid(8);
    rad::TraceSettings settings;
    settings.rays_per_face = rays;
    settings.seed = 3;
    for (const auto& [edge1, edge2] : edges) {
        const Vector3D normal = edge1.cross(edge2).normalized();
        INFO("side-1 normal " << normal.transpose());
        const auto model = make_plate(edge1, edge2);
        rad::RadiativeScene scene = make_scene(device, *model, 1.0F);
        rad::ExchangeAccumulator acc =
            tally_accumulator(scene, grid.resolution());
        scene.accumulate_exchange(acc, settings);  // both sides emit
        const rad::ExchangeResult result = acc.result();
        REQUIRE(acc.conservation_error() == 0);
        REQUIRE(result.escape.has_value());
        if (!result.escape.has_value()) {
            return;  // the REQUIRE above already failed; do not dereference
        }
        const rad::SparseMatrix& escape = *result.escape;
        REQUIRE(escape.rows() == static_cast<Eigen::Index>(scene.num_faces()));
        REQUIRE(escape.cols() == static_cast<Eigen::Index>(grid.num_bins()));
        for (Eigen::Index face = 0; face < 2; ++face) {
            const double area =
                scene.face_areas()[static_cast<std::size_t>(face)];
            require_cosine_law(escape, face, grid,
                               face == 0 ? normal : Vector3D(-normal), area);
            // Nothing stops a lone plate's rays.
            REQUIRE(row_sum(escape, face) ==
                    Catch::Approx(area).epsilon(1e-12));
            REQUIRE(csr_value(result.factors, face, space_column(scene)) ==
                    Catch::Approx(row_sum(escape, face)).epsilon(1e-12));
        }
    }
}

TEST_CASE(
    "radiative escape tally: rows split the space column, the trace is "
    "unchanged and layouts agree to the bit",
    "[radiative][gpu][exchange][escape][tiled]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // Gray plates: paths bounce, so escapes come from every bounce order.
    const auto model = make_parallel_plates(1.0);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene = make_scene(device, *model, 0.5F);

    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    constexpr std::uint32_t resolution = 8;
    rad::ExchangeAccumulator plain(scene, rad::Band::IR);
    rad::ExchangeAccumulator dense = tally_accumulator(scene, resolution);
    for (const std::uint32_t seed : {1U, 2U}) {
        settings.seed = seed;
        scene.accumulate_exchange(plain, settings);
        scene.accumulate_exchange(dense, settings);
    }
    const rad::ExchangeResult reference = dense.result();
    const rad::ExchangeResult untallied = plain.result();
    REQUIRE(dense.conservation_error() == 0);
    REQUIRE_FALSE(untallied.escape.has_value());
    REQUIRE(reference.escape.has_value());
    if (!reference.escape.has_value()) {
        return;  // the REQUIRE above already failed; do not dereference
    }
    const rad::SparseMatrix& reference_escape = *reference.escape;
    // The tally adds to its own cells and draws no random number: the
    // exchange factors are the ones the plain kernel traces.
    REQUIRE(csr_bit_identical(reference.factors, untallied.factors));
    for (Eigen::Index row = 0; row < 4; ++row) {
        const double space =
            csr_value(reference.factors, row, space_column(scene));
        REQUIRE(space > 0.0);
        REQUIRE(row_sum(reference_escape, row) ==
                Catch::Approx(space).epsilon(1e-12));
    }

    for (const std::uint32_t tile_rows : {1U, 2U, 3U}) {
        rad::ExchangeAccumulator tiled = tally_accumulator(
            scene, resolution,
            rad::AccumConfig{.layout = rad::AccumLayout::Tiled,
                             .tile_rows = tile_rows,
                             .sparse_threshold = 0.0,
                             .triangulation = {}});
        for (const std::uint32_t seed : {1U, 2U}) {
            settings.seed = seed;
            scene.accumulate_exchange(tiled, settings);
        }
        const rad::ExchangeResult result = tiled.result();
        REQUIRE(tiled.conservation_error() == 0);
        REQUIRE(result.escape.has_value());
        if (!result.escape.has_value()) {
            return;  // the REQUIRE above already failed; do not dereference
        }
        REQUIRE(csr_bit_identical(*result.escape, reference_escape));
        REQUIRE(csr_bit_identical(result.factors, reference.factors));
    }
    // reset() empties the tally with the rest.
    dense.reset();
    settings.seed = 1;
    scene.accumulate_exchange(dense, settings);
    REQUIRE(dense.conservation_error() == 0);

    // ConstrainedLeastSquares moves the stored space column: the rows
    // follow it.
    rad::ExchangeAccumulator projected = tally_accumulator(
        scene, resolution,
        rad::AccumConfig{
            .layout = rad::AccumLayout::Dense,
            .tile_rows = 0,
            .sparse_threshold = 0.0,
            .triangulation = {
                .mode = rad::TriangulationMode::ConstrainedLeastSquares}});
    scene.accumulate_exchange(projected, settings);
    const rad::ExchangeResult closed = projected.result();
    REQUIRE(closed.escape.has_value());
    if (!closed.escape.has_value()) {
        return;  // the REQUIRE above already failed; do not dereference
    }
    for (Eigen::Index row = 0; row < 4; ++row) {
        REQUIRE(
            row_sum(*closed.escape, row) ==
            Catch::Approx(csr_value(closed.factors, row, space_column(scene)))
                .epsilon(1e-12));
    }
}

TEST_CASE("radiative escape tally: the Sobol sampler tallies too",
          "[radiative][gpu][exchange][escape]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // The QMC build of the kernel with the tally: the same factors as the
    // QMC build without it, and rows that split the space column.
    const auto model = make_parallel_plates(1.0);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene = make_scene(device, *model, 0.5F);
    rad::TraceSettings settings;
    settings.rays_per_face = 4'096;
    settings.seed = 5;
    settings.sampler = rad::Sampler::Sobol;
    rad::ExchangeAccumulator plain(scene, rad::Band::IR);
    rad::ExchangeAccumulator tallied = tally_accumulator(scene, 8);
    scene.accumulate_exchange(plain, settings);
    scene.accumulate_exchange(tallied, settings);
    const rad::ExchangeResult result = tallied.result();
    REQUIRE(tallied.conservation_error() == 0);
    REQUIRE(csr_bit_identical(result.factors, plain.result().factors));
    REQUIRE(result.escape.has_value());
    if (!result.escape.has_value()) {
        return;  // the REQUIRE above already failed; do not dereference
    }
    for (Eigen::Index row = 0; row < 4; ++row) {
        const double space =
            csr_value(result.factors, row, space_column(scene));
        REQUIRE(space > 0.0);
        REQUIRE(row_sum(*result.escape, row) ==
                Catch::Approx(space).epsilon(1e-12));
    }
}

TEST_CASE("radiative escape tally: a closed box lets nothing out",
          "[radiative][gpu][exchange][escape]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_box_enclosure();
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene = make_scene(device, *model, 0.5F);

    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    settings.seed = 29;
    const std::vector<std::uint32_t> inward{0, 2, 4, 6, 8, 10};
    rad::ExchangeAccumulator acc = tally_accumulator(scene, 16);
    scene.accumulate_exchange(acc, settings, inward);
    const rad::ExchangeResult result = acc.result();
    REQUIRE(acc.conservation_error() == 0);
    REQUIRE(result.escape.has_value());
    if (!result.escape.has_value()) {
        return;  // the REQUIRE above already failed; do not dereference
    }
    for (const std::uint32_t face : inward) {
        const auto row = static_cast<Eigen::Index>(face);
        // At most a corner ray slipping through a seam, as for the view
        // factors of the same box; and whatever leaves is in the tally.
        REQUIRE(row_sum(*result.escape, row) < 1e-3);
        REQUIRE(
            row_sum(*result.escape, row) ==
            Catch::Approx(csr_value(result.factors, row, space_column(scene)))
                .epsilon(1e-12)
                .margin(1e-15));
    }
}

TEST_CASE(
    "radiative escape tally: a sheet over a plate hides, reflects or "
    "passes the escapes",
    "[radiative][gpu][exchange][escape]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // The plate (black) emits up; the sheet above it is black, grey diffuse
    // (a = 0.5), a mirror (s = 1) or half absorbing, half transmitting.
    // Cells by |u| + |v|: hidden (<= 0.74: every point of the plate sees the
    // sheet there), lower (>= 1, the lower hemisphere) and grazing (lower,
    // <= 1.0625: within 7 degrees below the horizon). No line from the plate
    // to the sheet is more than atan(2 sqrt(2) / 0.5) = 80 degrees off the
    // vertical, so a mirror sends nothing into the grazing cells.
    const auto model = make_plate_under_sheet();
    const rad::DirectionGrid grid(64);
    const std::vector<double> lambert =
        lambert_shares(grid, Vector3D(0.0, 0.0, 1.0), 16);
    enum class Sheet : std::uint8_t { BLACK, GREY, MIRROR, TRANSMITTING };
    const std::array<std::pair<Sheet, Row>, 4> sheets{{
        {Sheet::BLACK, gray_row(1.0F)},
        {Sheet::GREY, gray_row(0.5F)},
        {Sheet::MIRROR, Row{0.0F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F}},
        {Sheet::TRANSMITTING, Row{0.5F, 0.0F, 0.5F, 0.5F, 0.0F, 0.5F}},
    }};
    rad::Device device = rad::Device::create();
    rad::TraceSettings settings;
    settings.rays_per_face = rays;
    settings.seed = 31;
    const std::vector<std::uint32_t> emitters{0};
    for (const auto& [sheet, sheet_row] : sheets) {
        INFO("sheet " << static_cast<int>(sheet));
        const std::array<Row, 2> rows{gray_row(1.0F), sheet_row};
        const std::array<int, 2> pair_rows{0, 1};
        rad::RadiativeScene scene(device, model->mesh_parts(),
                                  make_materials(rows, pair_rows));
        rad::ExchangeAccumulator acc =
            tally_accumulator(scene, grid.resolution());
        scene.accumulate_exchange(acc, settings, emitters);
        const rad::ExchangeResult result = acc.result();
        REQUIRE(acc.conservation_error() == 0);
        REQUIRE(result.escape.has_value());
        if (!result.escape.has_value()) {
            return;  // the REQUIRE above already failed; do not dereference
        }
        const rad::SparseMatrix& escape = *result.escape;
        const double area = scene.face_areas()[0];
        double lower = 0.0;
        double grazing = 0.0;
        double hidden = 0.0;
        double hidden_lambert = 0.0;
        for (std::uint32_t bin = 0; bin < grid.num_bins(); ++bin) {
            const double share = csr_value(escape, 0, bin) / area;
            const L1Extent extent = l1_extent(grid, bin);
            if (extent.high <= 0.74) {
                hidden += share;
                hidden_lambert += lambert[bin];
                if (sheet == Sheet::TRANSMITTING) {
                    // Every ray there crosses the sheet once, with half its
                    // energy.
                    const double sigma =
                        0.5 * std::sqrt(lambert[bin] * (1.0 - lambert[bin]) /
                                        static_cast<double>(rays));
                    REQUIRE(std::abs(share - (0.5 * lambert[bin])) <=
                            5.0 * sigma);
                } else {
                    REQUIRE(share == 0.0);
                }
            }
            if (extent.low >= 1.0) {
                lower += share;
                if (extent.high <= 1.0625) {
                    grazing += share;
                }
            }
        }
        if (sheet == Sheet::TRANSMITTING) {
            const double sigma =
                0.5 * std::sqrt(hidden_lambert * (1.0 - hidden_lambert) /
                                static_cast<double>(rays));
            REQUIRE(std::abs(hidden - (0.5 * hidden_lambert)) <= 5.0 * sigma);
        }
        REQUIRE(row_sum(escape, 0) ==
                Catch::Approx(csr_value(result.factors, 0, space_column(scene)))
                    .epsilon(1e-12));
        switch (sheet) {
            case Sheet::BLACK:
            case Sheet::TRANSMITTING:
                // Nothing turns back down.
                REQUIRE(lower == 0.0);
                REQUIRE(row_sum(escape, 0) > 0.05 * area);
                break;
            case Sheet::GREY:
                // Diffuse reflections leave downward at every angle.
                REQUIRE(lower > 0.05);
                REQUIRE(grazing > 0.0);
                break;
            case Sheet::MIRROR:
                // A mirror keeps the angle from the vertical: what it sends
                // down stays within 80 degrees of the nadir.
                REQUIRE(lower > 0.05);
                REQUIRE(grazing == 0.0);
                break;
        }
    }
}

TEST_CASE(
    "radiative escape tally: traced folds follow the grid's convergence "
    "to a view factor",
    "[radiative][gpu][exchange][escape]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // The same rays at three resolutions, folded with a distant sphere:
    // each fold matches what binning an exact cosine law at that
    // resolution gives (test_direction_grid.cpp), within the noise, so the
    // traced tally carries the grid's error and nothing else.
    const auto model =
        make_plate(Vector3D(1.0, 0.0, 0.0), Vector3D(0.0, 1.0, 0.0));
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene = make_scene(device, *model, 1.0F);
    rad::TraceSettings settings;
    settings.rays_per_face = rays;
    settings.seed = 37;
    const std::vector<std::uint32_t> emitters{0};
    const double area = scene.face_areas()[0];

    const double exact = sphere_view_factor();
    // A ray's contribution is the covered fraction of its cell, in [0, 1].
    const double sigma =
        std::sqrt(exact * (1.0 - exact) / static_cast<double>(rays));
    for (const std::uint32_t resolution : {4U, 16U, 64U}) {
        const rad::DirectionGrid grid(resolution);
        rad::ExchangeAccumulator acc = tally_accumulator(scene, resolution);
        scene.accumulate_exchange(acc, settings, emitters);
        const rad::ExchangeResult result = acc.result();
        REQUIRE(result.escape.has_value());
        if (!result.escape.has_value()) {
            return;  // the REQUIRE above already failed; do not dereference
        }
        const std::vector<double> coverage =
            cone_coverage(grid, sphere_axis(), sphere_half_angle, 16);
        double traced = 0.0;
        for (std::uint32_t bin = 0; bin < grid.num_bins(); ++bin) {
            traced += coverage[bin] * csr_value(*result.escape, 0, bin) / area;
        }
        REQUIRE(std::abs(traced - binned_sphere_view_factor(resolution)) <
                5.0 * sigma);
        if (resolution == 4U) {
            // 16 cells: the binning error (24 %) is far above the noise.
            REQUIRE(std::abs(traced - exact) > 8.0 * sigma);
        }
        if (resolution == 64U) {
            REQUIRE(std::abs(traced - exact) < (5.0 * sigma) + (2e-3 * exact));
        }
    }
}

TEST_CASE(
    "radiative escape tally: the solar kernel agrees by reciprocity, cell "
    "by cell",
    "[radiative][gpu][exchange][escape][solar]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // Parallel grey plates, alpha_sol = 0.4 (eps_IR = 0.9, which the solar
    // band must not read). A beam of irradiance E from direction omega puts
    // Q_0(omega) on plate A's upper face, directly and through reflections
    // off plate B. Averaged over omega uniform in a cell b, that is
    // pi E escape(0, b) / Omega_b, escape traced backward in the solar band
    // from the same face. Noise: 400 000 tally rays give the cell's share
    // to about 0.5 %, the 64 beam directions of 5 000 rays per face average
    // to a few 0.1 %, and their midpoint quadrature over the cell is good to
    // well below 1 %: 4 % is a 5-sigma bound.
    const auto model = make_parallel_plates(1.0);
    const std::array<Row, 1> rows{Row{0.9F, 0.0F, 0.0F, 0.4F, 0.0F, 0.0F}};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));
    const rad::DirectionGrid grid(4);
    const double polar = 60.0 * std::numbers::pi / 180.0;
    const double azimuth = 30.0 * std::numbers::pi / 180.0;
    const std::uint32_t bin = grid.bin(
        Vector3D(std::sin(polar) * std::cos(azimuth),
                 std::sin(polar) * std::sin(azimuth), std::cos(polar)));

    rad::TraceSettings tally_settings;
    tally_settings.rays_per_face = 400'000;
    tally_settings.seed = 41;
    rad::ExchangeAccumulator tally =
        tally_accumulator(scene, grid.resolution(), {}, rad::Band::Solar);
    const std::vector<std::uint32_t> emitters{0};
    scene.accumulate_exchange(tally, tally_settings, emitters);
    const rad::ExchangeResult backward = tally.result();
    REQUIRE(backward.escape.has_value());
    if (!backward.escape.has_value()) {
        return;  // the REQUIRE above already failed; do not dereference
    }
    const double expected = std::numbers::pi *
                            csr_value(*backward.escape, 0, bin) /
                            grid.bin_solid_angle();
    REQUIRE(expected > 0.0);

    rad::TraceSettings beam_settings;
    beam_settings.rays_per_face = 5'000;
    beam_settings.seed = 43;
    constexpr int per_side = 8;
    const Vector2D origin = cell_origin(grid, bin);
    const double step = 2.0 / static_cast<double>(grid.resolution()) /
                        static_cast<double>(per_side);
    double forward = 0.0;
    for (int row = 0; row < per_side; ++row) {
        for (int column = 0; column < per_side; ++column) {
            const Vector3D toward_source = rad::DirectionGrid::direction(
                origin.x() + (step * (static_cast<double>(column) + 0.5)),
                origin.y() + (step * (static_cast<double>(row) + 0.5)));
            rad::SolarAccumulator beam(scene);
            scene.accumulate_solar(
                rad::SolarState{.direction = -toward_source, .irradiance = 1.0},
                beam, beam_settings);
            forward += beam.result().total(0);
        }
    }
    forward /= static_cast<double>(per_side * per_side);
    REQUIRE(forward == Catch::Approx(expected).epsilon(0.04));
}

TEST_CASE("radiative escape tally: arguments are checked and sized",
          "[radiative][gpu][exchange][escape]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    const auto plates = make_parallel_plates(1.0);
    rad::RadiativeScene scene = make_scene(device, *plates, 0.5F);
    REQUIRE_THROWS_AS(
        rad::ExchangeAccumulator(
            scene, rad::Band::IR, rad::AccumConfig{},
            rad::EscapeTallyConfig{.resolution =
                                       rad::DirectionGrid::max_resolution + 1}),
        std::invalid_argument);

    // A tally traces Lambertian emission only.
    rad::ExchangeAccumulator acc = tally_accumulator(scene, 8);
    rad::TraceSettings normal;
    normal.rays_per_face = 100;
    normal.normal_emission = true;
    REQUIRE_THROWS_AS(scene.accumulate_exchange(acc, normal),
                      std::invalid_argument);

    // 264 faces: 4096^2 cells pass the kernel's 32-bit cell index, and
    // 1500^2 cells of 8 B pass the 4 GiB a storage buffer can span at most
    // (maxStorageBufferRange is 32-bit). Both refused before anything is
    // allocated.
    const auto meshed = make_meshed_plate(12, 11);
    const rad::RadiativeScene big = make_scene(device, *meshed, 0.5F);
    REQUIRE(big.num_faces() == 264);
    REQUIRE_THROWS_AS(
        rad::ExchangeAccumulator(
            big, rad::Band::IR, rad::AccumConfig{},
            rad::EscapeTallyConfig{.resolution =
                                       rad::DirectionGrid::max_resolution}),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        rad::ExchangeAccumulator(big, rad::Band::IR, rad::AccumConfig{},
                                 rad::EscapeTallyConfig{.resolution = 1500}),
        std::length_error);

    // The memory estimate counts the tally.
    const rad::EscapeTallyConfig tally{.resolution = 16};
    const std::uint64_t row_bytes = 16U * 16U * sizeof(std::uint64_t);
    const rad::MemoryEstimate dense =
        rad::estimate_memory(big, rad::AccumConfig{}, tally);
    REQUIRE(dense.gpu_bytes_escape == 264 * row_bytes);
    REQUIRE(dense.host_bytes_escape_readback == 264 * row_bytes);
    REQUIRE(dense.host_bytes_escape_rows == 0);
    const rad::MemoryEstimate tiled =
        rad::estimate_memory(big,
                             rad::AccumConfig{.layout = rad::AccumLayout::Tiled,
                                              .tile_rows = 10,
                                              .sparse_threshold = 0.0,
                                              .triangulation = {}},
                             tally);
    REQUIRE(tiled.gpu_bytes_escape == 10 * row_bytes);
    REQUIRE(tiled.host_bytes_escape_rows == 264 * row_bytes);
    REQUIRE(rad::estimate_memory(big).gpu_bytes_escape == 0);

    // A planet part would absorb the escapes toward it.
    auto orbit = make_plate(Vector3D(1.0, 0.0, 0.0), Vector3D(0.0, 1.0, 0.0));
    orbit->add(std::make_shared<pycanha::gmm::GeometryGroup>("planet"));
    orbit->add(std::make_shared<pycanha::gmm::GeometryItem>(
                   "planet_sphere",
                   pycanha::gmm::Sphere({0.5, 0.5, 3.0}, {0.5, 0.5, 4.0},
                                        {1.5, 0.5, 3.0}, 1.0, -1.0, 1.0, 0.0,
                                        2.0 * std::numbers::pi),
                   pycanha::gmm::ThermalMesh{}),
               "planet");
    const std::vector<std::string> split{"planet"};
    std::vector<rad::ScenePart> parts = orbit->mesh_parts(split);
    REQUIRE(parts.size() == 2);
    parts[1].kind = rad::PartKind::CelestialBody;
    const std::array<Row, 1> rows{gray_row(0.5F)};
    const std::vector<int> pair_rows(
        static_cast<std::size_t>(orbit->mesh().nf()) / 2, 0);
    const rad::RadiativeScene with_planet(device, parts,
                                          make_materials(rows, pair_rows));
    REQUIRE_THROWS_AS(tally_accumulator(with_planet, 8), std::invalid_argument);
}

// NOLINTEND(readability-function-cognitive-complexity)
