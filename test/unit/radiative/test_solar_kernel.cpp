#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/gebhart.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "scene_fixtures.hpp"

namespace rad = pycanha::radiative;
using radiative_fixtures::gray_row;
using radiative_fixtures::make_materials;
using radiative_fixtures::make_parallel_plates;

namespace {

constexpr double solar_constant = 1361.0;

// One unit plate at z = 0, side 1 (face 0) facing +z.
[[nodiscard]] std::unique_ptr<pycanha::gmm::GeometryModel> make_single_plate() {
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("plate");
    model->add(std::make_shared<GeometryItem>(
        "plate", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh{}));
    return model;
}

// The mirror-bench source and 45-degree mirror WITHOUT the catcher (which
// would shade a sun coming from +x): faces 0/1 source, 2/3 mirror.
[[nodiscard]] std::unique_ptr<pycanha::gmm::GeometryModel>
make_source_and_mirror() {
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("sun_mirror");
    model->add(std::make_shared<GeometryItem>(
        "source", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh{}));
    model->add(std::make_shared<GeometryItem>(
        "mirror",
        Rectangle({-0.914214, -1.5, 0.585786}, {-0.914214, 2.5, 0.585786},
                  {1.914214, -1.5, 3.414214}),
        ThermalMesh{}));
    return model;
}

// One sun angle of the cosine-law scene: a flat black plate under a
// parallel sun deposits the same cos(theta) at every sample, so the only
// error left is f32 geometry round-off.
void check_cosine_angle(rad::RadiativeScene& scene,
                        const rad::TraceSettings& settings, double angle_deg) {
    const double theta = angle_deg * std::numbers::pi / 180.0;
    // Sun -> scene: tilted away from -z by theta.
    const rad::SolarState sun{
        .direction = {std::sin(theta), 0.0, -std::cos(theta)},
        .irradiance = solar_constant};
    rad::SolarAccumulator acc(scene);
    scene.accumulate_solar(sun, acc, settings);
    const rad::SolarResult result = acc.result();

    const double expected = solar_constant * std::cos(theta);
    REQUIRE(result.direct(0) ==
            Catch::Approx(expected).margin(1e-3 * solar_constant));
    REQUIRE(result.total(0) == result.direct(0));
    // The back side never sees the sun.
    REQUIRE(result.direct(1) == 0.0);
    REQUIRE(result.total(1) == 0.0);
}

// A unit plate at z = 0 (faces 0/1) under unit sheets (faces
// 2/3, 4/5, ...), side 1 of each facing +z. Sheet k is at height
// sheets[k][0] along its edge x = 0 and sheets[k][1] along its edge x = 1.
[[nodiscard]] std::unique_ptr<pycanha::gmm::GeometryModel>
make_plate_under_sheets(std::span<const std::array<double, 2>> sheets) {
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("layers");
    model->add(std::make_shared<GeometryItem>(
        "plate", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh{}));
    for (std::size_t k = 0; k < sheets.size(); ++k) {
        const double z0 = sheets[k][0];
        const double z1 = sheets[k][1];
        model->add(std::make_shared<GeometryItem>(
            "sheet_" + std::to_string(k),
            Rectangle({0.0, 0.0, z0}, {1.0, 0.0, z1}, {0.0, 1.0, z0}),
            ThermalMesh{}));
    }
    return model;
}

// The sun along `direction` (sun -> scene) on a scene built on a Device of
// its own.
[[nodiscard]] rad::SolarResult trace_sun(
    const pycanha::gmm::GeometryModel& model,
    std::span<const std::array<float, 6>> rows, std::span<const int> pair_rows,
    const std::array<double, 3>& direction) {
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model.mesh_parts(),
                              make_materials(rows, pair_rows));
    const rad::SolarState sun{
        .direction = {direction[0], direction[1], direction[2]},
        .irradiance = solar_constant};
    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    settings.seed = 29;
    rad::SolarAccumulator acc(scene);
    scene.accumulate_solar(sun, acc, settings);
    return acc.result();
}

// The sun straight down (-z).
[[nodiscard]] rad::SolarResult trace_vertical_sun(
    const pycanha::gmm::GeometryModel& model,
    std::span<const std::array<float, 6>> rows,
    std::span<const int> pair_rows) {
    return trace_sun(model, rows, pair_rows, {0.0, 0.0, -1.0});
}

// Bit-equality of two solar results (integer cells make this exact).
void require_bit_identical(const rad::SolarResult& result,
                           const rad::SolarResult& reference) {
    REQUIRE(result.direct.cwiseEqual(reference.direct).all());
    REQUIRE(result.total.cwiseEqual(reference.total).all());
}

// The scenes of close layers: 50 um between the layers, a vertical sun. CHECK,
// not REQUIRE, so that a failure reports all of them.
constexpr double layer_height = 0.5;
constexpr double layer_gap = 5e-5;
constexpr double layer_margin = 1e-3 * solar_constant;
constexpr std::array<float, 6> clear_row{1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F};

// Two clear sheets 50 um apart over a black plate. Every ray through the
// upper sheet reaches the plate; the lower sheet is in the upper one's
// shadow and adds no sun of its own, so the plate gets one sun, not two.
void check_clear_sheets_apart() {
    const std::array<std::array<double, 2>, 2> sheets{
        {{layer_height, layer_height},
         {layer_height + layer_gap, layer_height + layer_gap}}};
    const auto model = make_plate_under_sheets(sheets);
    const std::array<std::array<float, 6>, 2> rows{gray_row(1.0F), clear_row};
    const std::array<int, 3> pair_rows{0, 1, 1};
    const rad::SolarResult result = trace_vertical_sun(*model, rows, pair_rows);
    CHECK(result.direct(0) == 0.0);
    CHECK(result.total(0) ==
          Catch::Approx(solar_constant).margin(layer_margin));
    CHECK(result.total.sum() ==
          Catch::Approx(solar_constant).margin(layer_margin));
}

// The same sheets meeting along the edge x = 0 and 0.5 mm apart at x = 1:
// over the strip where they are closer than the offset (a third of the
// plate or more) the sun must not pass twice either.
void check_clear_sheets_meeting() {
    const std::array<std::array<double, 2>, 2> sheets{
        {{layer_height, layer_height},
         {layer_height, layer_height + (10.0 * layer_gap)}}};
    const auto model = make_plate_under_sheets(sheets);
    const std::array<std::array<float, 6>, 2> rows{gray_row(1.0F), clear_row};
    const std::array<int, 3> pair_rows{0, 1, 1};
    const rad::SolarResult result = trace_vertical_sun(*model, rows, pair_rows);
    CHECK(result.total(0) ==
          Catch::Approx(solar_constant).margin(layer_margin));
}

// One black sheet 50 um over the black plate: the plate is in its shadow,
// and the sheet takes the whole sun.
void check_black_sheet_on_plate() {
    const std::array<std::array<double, 2>, 1> sheets{{{layer_gap, layer_gap}}};
    const auto model = make_plate_under_sheets(sheets);
    const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
    const std::array<int, 2> pair_rows{0, 0};
    const rad::SolarResult result = trace_vertical_sun(*model, rows, pair_rows);
    CHECK(result.direct(0) == 0.0);
    CHECK(result.total(0) == 0.0);
    CHECK(result.direct(2) ==
          Catch::Approx(solar_constant).margin(layer_margin));
    CHECK(result.total.sum() ==
          Catch::Approx(solar_constant).margin(layer_margin));
}

// One clear sheet 1 um over the black plate: the plate is in the sheet's
// shadow and gets its one sun through the sheet, so the ray that leaves the
// sheet downwards must not start beyond the plate.
void check_clear_sheet_on_plate() {
    constexpr double gap = 1e-6;
    const std::array<std::array<double, 2>, 1> sheets{{{gap, gap}}};
    const auto model = make_plate_under_sheets(sheets);
    const std::array<std::array<float, 6>, 2> rows{gray_row(1.0F), clear_row};
    const std::array<int, 2> pair_rows{0, 1};
    const rad::SolarResult result = trace_vertical_sun(*model, rows, pair_rows);
    CHECK(result.direct(0) == 0.0);
    CHECK(result.total(0) ==
          Catch::Approx(solar_constant).margin(layer_margin));
    CHECK(result.total.sum() ==
          Catch::Approx(solar_constant).margin(layer_margin));
}

// The sun straight down on a black plate at z = 0 (faces 0/1) under a sheet
// 1 um above it (faces 2/3).
[[nodiscard]] rad::SolarResult trace_sheet_on_plate(
    const std::array<float, 6>& sheet_optics) {
    const auto model = make_parallel_plates(1.0e-6);
    const std::array<std::array<float, 6>, 2> rows{gray_row(1.0F),
                                                   sheet_optics};
    const std::array<int, 2> pair_rows{0, 1};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));
    const rad::SolarState sun{.direction = {0.0, 0.0, -1.0},
                              .irradiance = solar_constant};
    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    settings.seed = 29;
    rad::SolarAccumulator acc(scene);
    scene.accumulate_solar(sun, acc, settings);
    return acc.result();
}

}  // namespace

TEST_CASE("radiative solar: direct flux follows the cosine law",
          "[radiative][gpu][solar]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_single_plate();
    const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
    const std::array<int, 1> pair_rows{0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    settings.seed = 3;

    for (const double angle_deg : {0.0, 45.0, 60.0}) {
        check_cosine_angle(scene, settings, angle_deg);
    }
}

TEST_CASE("radiative solar: occlusion shadows completely",
          "[radiative][gpu][solar]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    const rad::SolarState sun{.direction = {0.0, 0.0, -1.0},
                              .irradiance = solar_constant};
    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    settings.seed = 7;
    rad::SolarAccumulator acc(scene);
    scene.accumulate_solar(sun, acc, settings);
    const rad::SolarResult result = acc.result();

    // Plate B sits exactly between plate A and the sun: every shadow ray
    // from A hits it, so A gets zero — the eclipse mechanism.
    REQUIRE(result.direct(0) == 0.0);
    // B's top side (face 3) is in full sun; its bottom side faces away.
    REQUIRE(result.direct(3) ==
            Catch::Approx(solar_constant).margin(1e-3 * solar_constant));
    REQUIRE(result.direct(2) == 0.0);
}

TEST_CASE("radiative solar: overlapping occluders shade their union",
          "[radiative][gpu][solar]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // A unit plate at z = 0 under a sun from +z, and above it three strips
    // across it that overlap: x in [0, 0.5] at z = 1, [0.25, 0.75] at z = 2
    // and [0.1, 0.4] at z = 3. A shadow ray from x < 0.75 meets one to three
    // of them; the plate keeps its sun on x in [0.75, 1] only.
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("stack");
    model->add(std::make_shared<GeometryItem>(
        "plate", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh{}));
    const std::array<std::array<double, 3>, 3> strips{
        {{0.0, 0.5, 1.0}, {0.25, 0.75, 2.0}, {0.1, 0.4, 3.0}}};
    for (std::size_t index = 0; index < strips.size(); ++index) {
        const auto& [x0, x1, z] = strips.at(index);
        model->add(std::make_shared<GeometryItem>(
            "strip_" + std::to_string(index),
            Rectangle({x0, -0.5, z}, {x1, -0.5, z}, {x0, 1.5, z}),
            ThermalMesh{}));
    }
    const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
    const std::array<int, 4> pair_rows{0, 0, 0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    const rad::SolarState sun{.direction = {0.0, 0.0, -1.0},
                              .irradiance = solar_constant};
    rad::TraceSettings settings;
    settings.rays_per_face = 20'000;
    settings.seed = 5;
    rad::SolarAccumulator acc(scene);
    scene.accumulate_solar(sun, acc, settings);
    const rad::SolarResult result = acc.result();

    const double expected = 0.25 * solar_constant;
    const double sigma =
        solar_constant *
        std::sqrt(0.25 * 0.75 / static_cast<double>(settings.rays_per_face));
    REQUIRE(result.direct(0) == Catch::Approx(expected).margin(5.0 * sigma));
    // The top strip is in full sun; the plate's underside never sees it.
    REQUIRE(result.direct(6) == Catch::Approx(0.3 * 2.0 * solar_constant)
                                    .margin(1e-3 * 0.6 * solar_constant));
    REQUIRE(result.direct(1) == 0.0);
}

TEST_CASE("radiative solar: close layers still shadow",
          "[radiative][gpu][solar]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // Three scenes with layers 50 um apart. A shadow ray leaves a face by the
    // ray-origin offset (about 2 um in these unit scenes, more far from the
    // origin), and the ray traced back along the shadow line checks the
    // stretch it skips: a layer that close to a face must shadow it.
    check_clear_sheets_apart();
    check_clear_sheets_meeting();
    check_black_sheet_on_plate();
}

TEST_CASE("radiative solar: a clear sheet a micrometre away passes its light",
          "[radiative][gpu][solar]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    check_clear_sheet_on_plate();
}

TEST_CASE("radiative solar: a close layer still shadows at grazing sun",
          "[radiative][gpu][solar]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // A black sheet 5 um over a black unit plate, the sun 2e-5 rad above
    // their plane, coming from +x. To clear a face by the ray offset (about 2
    // um here) the shadow-ray origin would have to go about 0.1 m along the
    // shadow line; it stops at MAX_SHADOW_LIFT offsets (about 2 cm), lower
    // than the offset, and the two rays must still cover the whole line.
    constexpr double gap = 5e-6;
    constexpr double cos_sun = 2e-5;
    const double sin_sun = std::sqrt(1.0 - (cos_sun * cos_sun));
    const std::array<std::array<double, 2>, 1> sheets{{{gap, gap}}};
    const auto model = make_plate_under_sheets(sheets);
    const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
    const std::array<int, 2> pair_rows{0, 0};
    const rad::SolarResult result =
        trace_sun(*model, rows, pair_rows, {-sin_sun, 0.0, -cos_sun});

    // Nothing shades the sheet: the cosine law holds at that angle too.
    const double grazing = solar_constant * cos_sun;
    CHECK(result.direct(2) == Catch::Approx(grazing).margin(1e-3 * grazing));
    // The plate sees the sun only under the sheet's edge x = 1, on a strip
    // gap * tan(theta) wide (a quarter of it): gap * sin(theta) of collector,
    // where it would be cos(theta) if the sheet let the sun through.
    const double strip = solar_constant * gap * sin_sun;
    CHECK(result.direct(0) == Catch::Approx(strip).margin(0.15 * strip));
    CHECK(result.direct(1) == 0.0);
    CHECK(result.direct(3) == 0.0);
}

TEST_CASE("radiative solar: mirrors add a reflected component",
          "[radiative][gpu][solar]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_source_and_mirror();
    const std::array<std::array<float, 6>, 2> rows{
        gray_row(1.0F),  // source: black
        std::array<float, 6>{1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F}};  // mirror
    const std::array<int, 2> pair_rows{0, 1};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    // Horizontal sun from +x: the source plate is edge-on (zero direct),
    // but the 45-degree mirror folds the beam straight down onto it.
    const rad::SolarState sun{.direction = {-1.0, 0.0, 0.0},
                              .irradiance = solar_constant};
    rad::TraceSettings settings;
    settings.rays_per_face = 20'000;
    settings.seed = 11;
    rad::SolarAccumulator acc(scene);
    scene.accumulate_solar(sun, acc, settings);
    const rad::SolarResult result = acc.result();

    REQUIRE(result.direct(0) == 0.0);
    // A perfect flat mirror conserves the parallel beam's flux density, so
    // the source sits under one full reflected sun (the area weighting of
    // the deposits is what makes this come out right).
    REQUIRE(result.total(0) ==
            Catch::Approx(solar_constant).margin(0.1 * solar_constant));
    // The mirror itself absorbs nothing in the solar band.
    REQUIRE(result.direct(2) == 0.0);
    REQUIRE(result.total(2) == 0.0);
}

TEST_CASE("radiative solar: determinism, additivity and sun consistency",
          "[radiative][gpu][solar]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    const std::array<std::array<float, 6>, 1> rows{gray_row(0.5F)};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    const rad::SolarState sun{.direction = {0.3, -0.2, -1.0},
                              .irradiance = solar_constant};
    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    settings.seed = 19;

    rad::SolarAccumulator first(scene);
    scene.accumulate_solar(sun, first, settings);
    rad::SolarAccumulator second(scene);
    scene.accumulate_solar(sun, second, settings);
    const rad::SolarResult run_a = first.result();
    require_bit_identical(second.result(), run_a);

    // Batches with fresh seeds refine the same estimate.
    settings.seed = 20;
    scene.accumulate_solar(sun, first, settings);
    const rad::SolarResult combined = first.result();
    REQUIRE(combined.stats.rays_per_face == 10'000);
    REQUIRE(combined.direct(3) ==
            Catch::Approx(run_a.direct(3))
                .margin((4.0 * run_a.stats.max_stderr) + 1e-6));

    // A different sun in the same accumulator would be a meaningless sum.
    const rad::SolarState other_sun{.direction = {0.0, 0.0, -1.0},
                                    .irradiance = solar_constant};
    REQUIRE_THROWS_AS(scene.accumulate_solar(other_sun, first, settings),
                      std::invalid_argument);
}

TEST_CASE("radiative solar: Sobol spreads the first reflection as well",
          "[radiative][gpu][solar][qmc]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // A sunlit diffuse plate (faces 0/1, side 1 up at z = 0) and a black
    // unit plate standing on its edge x = 0 (faces 2/3, side 1 toward +x).
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("corner");
    model->add(std::make_shared<GeometryItem>(
        "floor", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh{}));
    model->add(std::make_shared<GeometryItem>(
        "wall", Rectangle({0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}),
        ThermalMesh{}));
    constexpr float floor_absorptivity = 0.2F;
    const std::array<std::array<float, 6>, 2> rows{gray_row(floor_absorptivity),
                                                   gray_row(1.0F)};
    const std::array<int, 2> pair_rows{0, 1};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    // The sun at 45 degrees from the floor's normal, toward -x: it lights the
    // floor and the wall's side 1, and neither shades the other.
    const double cos_sun = std::cos(std::numbers::pi / 4.0);
    const rad::SolarState sun{.direction = {-cos_sun, 0.0, -cos_sun},
                              .irradiance = solar_constant};
    // View factor between two unit squares at right angles on a common
    // edge.
    const double sqrt2 = std::numbers::sqrt2;
    const double view_factor =
        ((std::numbers::pi / 2.0) - (sqrt2 * std::atan(1.0 / sqrt2)) +
         (0.25 * std::log(0.75))) /
        std::numbers::pi;
    const double reflected = 1.0 - static_cast<double>(floor_absorptivity);
    const double expected = solar_constant * cos_sun * reflected * view_factor;
    constexpr std::uint32_t rays = 1U << 14U;
    constexpr int seeds = 8;

    // Mean square error over independent seeds of the reflected power the
    // wall absorbs (its total minus its direct part).
    auto mse = [&](rad::Sampler sampler) {
        double sum = 0.0;
        for (int seed = 1; seed <= seeds; ++seed) {
            rad::SolarAccumulator acc(scene);
            rad::TraceSettings settings;
            settings.rays_per_face = rays;
            settings.seed = static_cast<std::uint32_t>(seed);
            settings.sampler = sampler;
            scene.accumulate_solar(sun, acc, settings);
            const rad::SolarResult result = acc.result();
            const double error = result.total(2) - result.direct(2) - expected;
            sum += error * error;
        }
        return sum / seeds;
    };
    const double scale = solar_constant * cos_sun * reflected;
    const double binomial_variance =
        scale * scale * view_factor * (1.0 - view_factor) / rays;
    const double sobol = mse(rad::Sampler::Sobol);
    const double random = mse(rad::Sampler::Random);
    // Unbiased: the Sobol RMS error is within the random sampling's spread.
    REQUIRE(std::sqrt(sobol) < 3.0 * std::sqrt(binomial_variance));
    // With the point (dimensions 0-1) and the reflected direction (2-3) from
    // one 4-D net, the reflected estimate has far less variance than the
    // binomial; with the direction from the PCG stream it would not.
    REQUIRE(sobol < 0.25 * binomial_variance);
    REQUIRE(random > sobol);
}

// ---- SolarSource::SunPlane: rays from a plane square to the sun ----------

namespace {

[[nodiscard]] rad::TraceSettings sun_plane_settings(
    std::uint64_t rays, std::uint32_t seed,
    rad::Sampler sampler = rad::Sampler::Random) {
    rad::TraceSettings settings;
    settings.rays_per_face = rays;  // the total, from the plane
    settings.seed = seed;
    settings.sampler = sampler;
    settings.solar_source = rad::SolarSource::SunPlane;
    return settings;
}

// Two estimates of the same fluxes agree face by face, within 1 % of the
// solar constant.
void require_same_fluxes(const rad::SolarResult& result,
                         const rad::SolarResult& reference) {
    const double margin = 0.01 * solar_constant;
    for (Eigen::Index face = 0; face < reference.total.rows(); ++face) {
        REQUIRE(result.direct(face) ==
                Catch::Approx(reference.direct(face)).margin(margin));
        REQUIRE(result.total(face) ==
                Catch::Approx(reference.total(face)).margin(margin));
    }
}

}  // namespace

TEST_CASE("radiative solar plane: direct flux follows the cosine law",
          "[radiative][gpu][solar][sun_plane]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_single_plate();
    const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
    const std::array<int, 1> pair_rows{0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));
    // The plane is the plate's projected bounding rectangle: Sobol' points
    // on it count the plate's projected area to far below the tolerance.
    for (const double angle_deg : {0.0, 45.0, 60.0}) {
        check_cosine_angle(
            scene, sun_plane_settings(1U << 20U, 3, rad::Sampler::Sobol),
            angle_deg);
    }
}

TEST_CASE("radiative solar plane: shadows and occluder unions",
          "[radiative][gpu][solar][sun_plane]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const rad::SolarState sun{.direction = {0.0, 0.0, -1.0},
                              .irradiance = solar_constant};
    {
        // Plate B between plate A and the sun: A gets nothing at all.
        const auto model = make_parallel_plates(1.0);
        const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
        const std::array<int, 2> pair_rows{0, 0};
        rad::Device device = rad::Device::create();
        rad::RadiativeScene scene(device, model->mesh_parts(),
                                  make_materials(rows, pair_rows));
        rad::SolarAccumulator acc(scene);
        scene.accumulate_solar(
            sun, acc, sun_plane_settings(1U << 20U, 7, rad::Sampler::Sobol));
        const rad::SolarResult result = acc.result();
        REQUIRE(result.direct(0) == 0.0);
        REQUIRE(result.direct(2) == 0.0);
        REQUIRE(result.direct(3) ==
                Catch::Approx(solar_constant).margin(1e-3 * solar_constant));
    }
    {
        // The stacked strips of the face-sample test: the plate keeps
        // x in [0.75, 1]. The plane spans x [0, 1] x y [-0.5, 1.5], so an
        // eighth of the rays lands on the lit quarter.
        using pycanha::gmm::GeometryItem;
        using pycanha::gmm::Rectangle;
        using pycanha::gmm::ThermalMesh;
        auto model = std::make_unique<pycanha::gmm::GeometryModel>("stack");
        model->add(std::make_shared<GeometryItem>(
            "plate",
            Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
            ThermalMesh{}));
        const std::array<std::array<double, 3>, 3> strips{
            {{0.0, 0.5, 1.0}, {0.25, 0.75, 2.0}, {0.1, 0.4, 3.0}}};
        for (std::size_t index = 0; index < strips.size(); ++index) {
            const auto& [x0, x1, z] = strips.at(index);
            model->add(std::make_shared<GeometryItem>(
                "strip_" + std::to_string(index),
                Rectangle({x0, -0.5, z}, {x1, -0.5, z}, {x0, 1.5, z}),
                ThermalMesh{}));
        }
        const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
        const std::array<int, 4> pair_rows{0, 0, 0, 0};
        rad::Device device = rad::Device::create();
        rad::RadiativeScene scene(device, model->mesh_parts(),
                                  make_materials(rows, pair_rows));
        const rad::TraceSettings settings = sun_plane_settings(1U << 20U, 5);
        rad::SolarAccumulator acc(scene);
        scene.accumulate_solar(sun, acc, settings);
        const rad::SolarResult result = acc.result();
        const double p = 0.125;
        const double sigma =
            0.25 * solar_constant *
            std::sqrt((1.0 - p) /
                      (p * static_cast<double>(settings.rays_per_face)));
        REQUIRE(result.direct(0) ==
                Catch::Approx(0.25 * solar_constant).margin(5.0 * sigma));
        REQUIRE(result.direct(1) == 0.0);
    }
}

TEST_CASE("radiative solar plane: agrees with face samples, reflections too",
          "[radiative][gpu][solar][sun_plane]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // The mirror bench: the source is edge-on to the sun and lit only by the
    // 45-degree mirror's reflection; plus a grey oblique sun on the plates.
    const auto model = make_source_and_mirror();
    const std::array<std::array<float, 6>, 2> rows{
        gray_row(1.0F),
        std::array<float, 6>{1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F}};
    const std::array<int, 2> pair_rows{0, 1};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));
    const rad::SolarState sun{.direction = {-1.0, 0.0, 0.0},
                              .irradiance = solar_constant};
    rad::SolarAccumulator acc(scene);
    scene.accumulate_solar(sun, acc, sun_plane_settings(1U << 21U, 11));
    const rad::SolarResult result = acc.result();
    REQUIRE(result.direct(0) == 0.0);
    REQUIRE(result.total(0) ==
            Catch::Approx(solar_constant).margin(0.02 * solar_constant));
    REQUIRE(result.direct(2) == 0.0);
    REQUIRE(result.total(2) == 0.0);

    const auto plates = make_parallel_plates(1.0);
    const std::array<std::array<float, 6>, 1> grey{gray_row(0.5F)};
    const std::array<int, 2> grey_rows{0, 0};
    rad::RadiativeScene plate_scene(device, plates->mesh_parts(),
                                    make_materials(grey, grey_rows));
    const rad::SolarState oblique{.direction = {0.3, -0.2, -1.0},
                                  .irradiance = solar_constant};
    rad::TraceSettings faces;
    faces.rays_per_face = 200'000;
    faces.seed = 23;
    rad::SolarAccumulator by_faces(plate_scene);
    plate_scene.accumulate_solar(oblique, by_faces, faces);
    rad::SolarAccumulator by_plane(plate_scene);
    plate_scene.accumulate_solar(oblique, by_plane,
                                 sun_plane_settings(1U << 21U, 23));
    require_same_fluxes(by_plane.result(), by_faces.result());
}

TEST_CASE("radiative solar plane: determinism and additivity",
          "[radiative][gpu][solar][sun_plane]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    const std::array<std::array<float, 6>, 1> rows{gray_row(0.5F)};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));
    const rad::SolarState sun{.direction = {0.3, -0.2, -1.0},
                              .irradiance = solar_constant};
    for (const rad::Sampler sampler :
         {rad::Sampler::Random, rad::Sampler::Sobol}) {
        rad::TraceSettings settings = sun_plane_settings(1U << 18U, 19);
        settings.sampler = sampler;
        rad::SolarAccumulator first(scene);
        scene.accumulate_solar(sun, first, settings);
        rad::SolarAccumulator second(scene);
        scene.accumulate_solar(sun, second, settings);
        const rad::SolarResult run_a = first.result();
        require_bit_identical(second.result(), run_a);
        settings.seed = 20;
        scene.accumulate_solar(sun, first, settings);
        REQUIRE(first.result().stats.rays_per_face == 2U * (1U << 18U));
    }
}

// ---- SolarSource::SunGrid and SolarDiffuse::Tally --------------------------

namespace {

[[nodiscard]] rad::TraceSettings sun_grid_settings(
    std::uint64_t rays, std::uint32_t seed,
    rad::SolarDiffuse diffuse = rad::SolarDiffuse::Trace) {
    rad::TraceSettings settings;
    settings.rays_per_face = rays;  // at least this many cells on the plane
    settings.seed = seed;
    settings.solar_source = rad::SolarSource::SunGrid;
    settings.solar_diffuse = diffuse;
    return settings;
}

[[nodiscard]] rad::SolarResult trace_once(rad::RadiativeScene& scene,
                                          const rad::SolarState& sun,
                                          const rad::TraceSettings& settings) {
    rad::SolarAccumulator acc(scene);
    scene.accumulate_solar(sun, acc, settings);
    return acc.result();
}

// A unit floor at z = 0 (faces 0/1, side 1 up) and a unit wall standing on
// its edge x = 1 (faces 2/3, side 2 facing the floor). Under a sun that
// travels toward +x the floor is lit whole and the wall's inner side is lit
// directly and by what the floor reflects; the two see each other with the
// view factor of perpendicular unit squares on a common edge, 0.20004.
[[nodiscard]] std::unique_ptr<pycanha::gmm::GeometryModel>
make_floor_and_wall() {
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("floor_wall");
    model->add(std::make_shared<GeometryItem>(
        "floor", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh{}));
    model->add(std::make_shared<GeometryItem>(
        "wall", Rectangle({1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, {1.0, 0.0, 1.0}),
        ThermalMesh{}));
    return model;
}

constexpr double floor_to_wall = 0.20004;

// Grey diffuse floor (absorptance 0.5), black wall.
[[nodiscard]] rad::MaterialTable floor_and_wall_materials() {
    const std::array<std::array<float, 6>, 2> rows{gray_row(0.5F),
                                                   gray_row(1.0F)};
    const std::array<int, 2> pair_rows{0, 1};
    return make_materials(rows, pair_rows);
}

[[nodiscard]] rad::SolarState floor_sun() {
    return rad::SolarState{.direction = {0.3, 0.0, -1.0},
                           .irradiance = solar_constant};
}

}  // namespace

TEST_CASE("radiative solar grid: direct flux follows the cosine law",
          "[radiative][gpu][solar][sun_grid]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_single_plate();
    const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
    const std::array<int, 1> pair_rows{0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));
    // About 2 000 cells across the plate's projected rectangle: only the
    // cells its edges cross carry error, far below the tolerance for any
    // seed.
    for (const double angle_deg : {0.0, 45.0, 60.0}) {
        check_cosine_angle(scene, sun_grid_settings(1U << 22U, 0), angle_deg);
        check_cosine_angle(scene, sun_grid_settings(1U << 22U, 7), angle_deg);
    }
}

TEST_CASE("radiative solar grid: one ray per cell, the same on every run",
          "[radiative][gpu][solar][sun_grid]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    const std::array<std::array<float, 6>, 1> rows{gray_row(0.5F)};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));
    const rad::SolarState sun{.direction = {0.3, -0.2, -1.0},
                              .irradiance = solar_constant};
    const rad::TraceSettings settings = sun_grid_settings(1U << 18U, 0);
    const rad::SolarResult run_a = trace_once(scene, sun, settings);
    require_bit_identical(trace_once(scene, sun, settings), run_a);
    // The sides are rounded up to whole cells: a few more rays, never fewer.
    REQUIRE(run_a.stats.rays_per_face >= settings.rays_per_face);
    REQUIRE(run_a.stats.rays_per_face < settings.rays_per_face * 101U / 100U);

    // Another seed's points, and the face samples, give the same fluxes.
    require_same_fluxes(
        trace_once(scene, sun, sun_grid_settings(1U << 21U, 3)),
        trace_once(scene, sun, sun_grid_settings(1U << 21U, 0)));
    rad::TraceSettings faces;
    faces.rays_per_face = 200'000;
    faces.seed = 23;
    require_same_fluxes(trace_once(scene, sun, sun_grid_settings(1U << 21U, 0)),
                        trace_once(scene, sun, faces));
    // More rays than one batch can index.
    REQUIRE_THROWS_AS(
        trace_once(scene, sun, sun_grid_settings(std::uint64_t{1} << 33U, 0)),
        std::invalid_argument);
}

TEST_CASE("radiative solar tally: diffuse light is counted, not followed",
          "[radiative][gpu][solar][solar_tally]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_floor_and_wall();
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              floor_and_wall_materials());
    const rad::TraceSettings settings =
        sun_grid_settings(1U << 20U, 0, rad::SolarDiffuse::Tally);
    const rad::SolarResult tallied = trace_once(scene, floor_sun(), settings);
    REQUIRE(tallied.diffuse.size() == 4);
    // The floor absorbs half of its sun and sends the other half out.
    REQUIRE(tallied.diffuse(0) ==
            Catch::Approx(tallied.direct(0)).epsilon(1e-12));
    REQUIRE(tallied.total(0) == tallied.direct(0));
    // The black wall absorbs its own sun only: the floor's light stopped.
    REQUIRE(tallied.total(3) == tallied.direct(3));
    REQUIRE(tallied.diffuse(3) == 0.0);
}

TEST_CASE("radiative solar tally: an accumulator does not mix the modes",
          "[radiative][gpu][solar][solar_tally]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_floor_and_wall();
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              floor_and_wall_materials());
    const rad::TraceSettings settings =
        sun_grid_settings(1U << 16U, 0, rad::SolarDiffuse::Tally);
    // A traced result has no diffuse vector, and a tallied batch is refused
    // after a traced one (a traced total already holds the light a tallied
    // one leaves out).
    rad::SolarAccumulator acc(scene);
    scene.accumulate_solar(floor_sun(), acc, sun_grid_settings(1U << 16U, 0));
    REQUIRE(acc.result().diffuse.size() == 0);
    REQUIRE_THROWS_AS(scene.accumulate_solar(floor_sun(), acc, settings),
                      std::invalid_argument);
}

TEST_CASE("radiative solar tally: mirrors are followed without a draw",
          "[radiative][gpu][solar][solar_tally]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // The mirror bench: the source is edge-on to the sun and lit only by the
    // 45-degree mirror's reflection, which a tallied trace still follows.
    const auto model = make_source_and_mirror();
    const std::array<std::array<float, 6>, 2> rows{
        gray_row(1.0F),
        std::array<float, 6>{1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F}};
    const std::array<int, 2> pair_rows{0, 1};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));
    const rad::SolarState sun{.direction = {-1.0, 0.0, 0.0},
                              .irradiance = solar_constant};
    const rad::SolarResult result = trace_once(
        scene, sun, sun_grid_settings(1U << 22U, 0, rad::SolarDiffuse::Tally));
    REQUIRE(result.direct(0) == 0.0);
    // The source's edges cut the reflected grid (cells of 1.6 mm).
    REQUIRE(result.total(0) ==
            Catch::Approx(solar_constant).margin(5e-3 * solar_constant));
    REQUIRE(result.total(2) == 0.0);
    REQUIRE(result.diffuse.cwiseAbs().maxCoeff() == 0.0);
}

TEST_CASE("radiative solar tally: the exchange spreads it as the trace does",
          "[radiative][gpu][solar][solar_tally]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_floor_and_wall();
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              floor_and_wall_materials());
    rad::ExchangeAccumulator exchange(scene, rad::Band::Solar);
    rad::TraceSettings exchange_settings;
    exchange_settings.rays_per_face = 1'000'000;
    exchange_settings.seed = 5;
    scene.accumulate_exchange(exchange, exchange_settings);

    const rad::SolarResult tallied =
        trace_once(scene, floor_sun(),
                   sun_grid_settings(1U << 20U, 0, rad::SolarDiffuse::Tally));
    const Eigen::VectorXd spread =
        rad::absorb_diffuse_sources(exchange.result(), scene.materials(),
                                    scene.face_areas(), tallied.diffuse);
    // The floor, lit whole, sends its light out evenly: the wall's share is
    // the view factor, and nothing comes back to the floor.
    REQUIRE(spread(3) ==
            Catch::Approx(floor_to_wall * tallied.diffuse(0)).epsilon(0.01));
    REQUIRE(spread(0) == Catch::Approx(0.0).margin(1e-9));
    // The same as following every reflected ray (the same grid, so the same
    // direct light), within both traces' noise (a few tenths of a watt).
    const rad::SolarResult traced = trace_once(
        scene, floor_sun(), sun_grid_settings(std::uint64_t{1} << 22U, 0));
    REQUIRE(tallied.total(3) + spread(3) ==
            Catch::Approx(traced.total(3)).margin(2.0));
    REQUIRE(tallied.total(0) + spread(0) ==
            Catch::Approx(traced.total(0)).margin(2.0));
}

TEST_CASE("radiative solar grid: one point per cell does not alias a grating",
          "[radiative][gpu][solar][sun_grid]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // A black plate under an opaque grating of 64 bands, each half of its
    // 1/64 m period wide, and 4 096 cells: about one period per cell. Points
    // at the cell centres would all fall at nearly the same phase of the
    // grating (all in the bands or all between them); one point drawn per
    // cell lets half of the sun through, as the grating does.
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    constexpr int bands = 64;
    const double period = 1.0 / bands;
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("grating");
    model->add(std::make_shared<GeometryItem>(
        "plate", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh{}));
    for (int band = 0; band < bands; ++band) {
        const double y0 = band * period;
        model->add(std::make_shared<GeometryItem>(
            "band_" + std::to_string(band),
            Rectangle({0.0, y0, 0.1}, {1.0, y0, 0.1},
                      {0.0, y0 + (0.5 * period), 0.1}),
            ThermalMesh{}));
    }
    const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
    const std::vector<int> pair_rows(bands + 1, 0);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));
    const rad::SolarState sun{.direction = {0.0, 0.0, -1.0},
                              .irradiance = solar_constant};
    for (const std::uint32_t seed : {0U, 5U}) {
        const rad::SolarResult result =
            trace_once(scene, sun, sun_grid_settings(4096U, seed));
        // Binomial spread of 4 096 half-lit cells: 0.8 % of the half sun.
        REQUIRE(result.direct(0) ==
                Catch::Approx(0.5 * solar_constant).epsilon(0.05));
    }
}

TEST_CASE("radiative solar tally: a surface that absorbs nothing passes it on",
          "[radiative][gpu][solar][solar_tally]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // A white floor that absorbs nothing in the solar band (an exchange
    // result has no row for it) and the black wall: the floor's light is
    // followed, so the wall gets its view factor's share of the floor's sun.
    const auto model = make_floor_and_wall();
    const std::array<std::array<float, 6>, 2> rows{
        std::array<float, 6>{0.9F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F},
        gray_row(1.0F)};
    const std::array<int, 2> pair_rows{0, 1};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));
    const rad::SolarResult tallied =
        trace_once(scene, floor_sun(),
                   sun_grid_settings(1U << 20U, 0, rad::SolarDiffuse::Tally));
    REQUIRE(tallied.diffuse.cwiseAbs().maxCoeff() == 0.0);
    const double floor_sun_watts = solar_constant / std::hypot(0.3, 1.0);
    REQUIRE(tallied.total(3) - tallied.direct(3) ==
            Catch::Approx(floor_to_wall * floor_sun_watts).epsilon(0.01));
    const rad::SolarResult traced = trace_once(
        scene, floor_sun(), sun_grid_settings(std::uint64_t{1} << 22U, 0));
    REQUIRE(tallied.total(3) == Catch::Approx(traced.total(3)).margin(3.0));
}

// The push off the surface skips whatever is nearer than it: 16 float steps
// (2 um here) started the plate's shadow rays, and the rays that leave the
// sheet downwards, beyond the other layer.
TEST_CASE("radiative solar: a sheet a micrometre over a plate shades it",
          "[radiative][gpu][solar]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const double margin = 1e-3 * solar_constant;
    // A black sheet takes the whole sun.
    const rad::SolarResult black = trace_sheet_on_plate(gray_row(1.0F));
    CHECK(black.total(0) == 0.0);
    CHECK(black.total.sum() == Catch::Approx(solar_constant).margin(margin));
    // A clear one passes it on: the plate gets one sun, through the sheet.
    const rad::SolarResult clear =
        trace_sheet_on_plate({1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F});
    CHECK(clear.direct(0) == 0.0);
    CHECK(clear.total(0) == Catch::Approx(solar_constant).margin(margin));
}
