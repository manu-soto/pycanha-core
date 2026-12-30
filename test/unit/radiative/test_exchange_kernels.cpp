#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "scene_fixtures.hpp"

namespace rad = pycanha::radiative;
using radiative_fixtures::csr_bit_identical;
using radiative_fixtures::csr_value;
using radiative_fixtures::gray_row;
using radiative_fixtures::make_box_enclosure;
using radiative_fixtures::make_materials;
using radiative_fixtures::make_mirror_bench;
using radiative_fixtures::make_parallel_plates;

namespace {

// Accumulates the reference's two batches into a tiled accumulator and
// requires bit-identical factors plus an exact energy balance.
void require_tiled_matches(rad::RadiativeScene& scene,
                           rad::TraceSettings settings, std::uint32_t tile_rows,
                           const rad::ExchangeResult& reference) {
    rad::ExchangeAccumulator tiled(
        scene, rad::Band::IR,
        rad::AccumConfig{.layout = rad::AccumLayout::Tiled,
                         .tile_rows = tile_rows,
                         .sparse_threshold = 0.0,
                         .triangulation = {}});
    settings.seed = 1;
    scene.accumulate_exchange(tiled, settings);
    settings.seed = 2;
    scene.accumulate_exchange(tiled, settings);
    const rad::ExchangeResult result = tiled.result();
    REQUIRE(csr_bit_identical(result.factors, reference.factors));
    REQUIRE(tiled.conservation_error() == 0);
}

// With eps = 1 every ray deposits its full (power-of-two scaled) energy at
// the first hit, so the exchange cells ARE the vf counts scaled by an exact
// power of two: same rays, same hits, and every conversion on the way back
// is exact. Both results then store the same extensive quantity over the
// same upper triangle — G_ij = A_i F_ij and H_ij = A_i eps_i B_ij with
// eps = 1 — so the two matrices must agree to the BIT, not to a tolerance.
// This is the strongest cross-check the module has: it ties two independent
// kernels, two accumulators and two assemblies together.
void require_vf_matches_blackbody(const rad::VfResult& vf,
                                  const rad::ExchangeResult& exchange) {
    REQUIRE(vf.vf.nonZeros() > 0);
    REQUIRE(csr_bit_identical(exchange.factors, vf.vf));
}

}  // namespace

TEST_CASE("radiative exchange: blackbody factors equal the view factors",
          "[radiative][gpu][exchange]") {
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

    rad::TraceSettings settings;
    settings.rays_per_face = 10'000;
    settings.seed = 5;

    // Both sides triangulated the same way, so the comparison covers the
    // combination step as well as the kernels: identical weights applied to
    // identical estimates must land on identical bits.
    const rad::AccumConfig config{
        .layout = rad::AccumLayout::Dense,
        .tile_rows = 0,
        .sparse_threshold = 0.0,
        .triangulation = {.mode = rad::TriangulationMode::RayDensity}};
    rad::VfAccumulator vf_acc(scene, config);
    scene.accumulate_vf(vf_acc, settings);
    rad::ExchangeAccumulator ex_acc(scene, rad::Band::IR, config);
    scene.accumulate_exchange(ex_acc, settings);

    const rad::VfResult vf = vf_acc.result();
    const rad::ExchangeResult exchange = ex_acc.result();

    REQUIRE(exchange.band == rad::Band::IR);
    require_vf_matches_blackbody(vf, exchange);
    REQUIRE(ex_acc.conservation_error() == 0);
}

TEST_CASE("radiative exchange: gray plates match the infinite-plate formula",
          "[radiative][gpu][exchange]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // A tiny gap makes the finite plates a good stand-in for the infinite
    // pair, whose exchange is the classic 1 / (1/eps1 + 1/eps2 - 1).
    const double eps = 0.7;
    const auto model = make_parallel_plates(0.01);
    const std::array<std::array<float, 6>, 1> rows{
        gray_row(static_cast<float>(eps))};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    rad::TraceSettings settings;
    settings.rays_per_face = 20'000;
    settings.seed = 9;
    const std::vector<std::uint32_t> emitters{0};
    rad::ExchangeAccumulator acc(scene, rad::Band::IR);
    scene.accumulate_exchange(acc, settings, emitters);
    const rad::ExchangeResult result = acc.result();

    // The stored H_ij IS the GR of the pair (A eps B), and these plates are
    // unit area, so it compares against the closed form directly.
    const double expected = 1.0 / ((1.0 / eps) + (1.0 / eps) - 1.0);
    const double gr = csr_value(result.factors, 0, 2);
    REQUIRE(gr == Catch::Approx(expected).margin(0.02));
    REQUIRE(acc.conservation_error() == 0);
}

TEST_CASE(
    "radiative exchange: energy conservation is exact and layouts are "
    "bit-identical",
    "[radiative][gpu][exchange][tiled]") {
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

    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;

    rad::ExchangeAccumulator dense(scene, rad::Band::IR);
    settings.seed = 1;
    scene.accumulate_exchange(dense, settings);
    settings.seed = 2;  // a second batch must keep the balance exact too
    scene.accumulate_exchange(dense, settings);
    REQUIRE(dense.conservation_error() == 0);
    const rad::ExchangeResult reference = dense.result();
    REQUIRE(reference.stats.rays_per_face == 10'000);

    for (const std::uint32_t tile_rows : {1U, 2U, 3U}) {
        require_tiled_matches(scene, settings, tile_rows, reference);
    }
}

TEST_CASE("radiative exchange: an emitter listed twice counts twice",
          "[radiative][gpu][exchange][tiled]") {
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
    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    settings.seed = 1;
    const std::vector<std::uint32_t> emitters{0, 0, 2};
    const rad::AccumConfig tiles{.layout = rad::AccumLayout::Tiled,
                                 .tile_rows = 2,
                                 .sparse_threshold = 0.0,
                                 .triangulation = {}};

    // The rays of face 0 twice, over twice the rays: what it gives once.
    rad::ExchangeAccumulator dense(scene, rad::Band::IR);
    scene.accumulate_exchange(dense, settings, emitters);
    rad::ExchangeAccumulator tiled(scene, rad::Band::IR, tiles);
    scene.accumulate_exchange(tiled, settings, emitters);
    REQUIRE(csr_bit_identical(tiled.result().factors, dense.result().factors));
    REQUIRE(tiled.conservation_error() == 0);

    rad::VfAccumulator dense_vf(scene);
    scene.accumulate_vf(dense_vf, settings, emitters);
    rad::VfAccumulator tiled_vf(scene, tiles);
    scene.accumulate_vf(tiled_vf, settings, emitters);
    REQUIRE(csr_bit_identical(tiled_vf.result().vf, dense_vf.result().vf));
}

TEST_CASE("radiative exchange: the solar band scores every bounce",
          "[radiative][gpu][exchange]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // The mirror is black in IR but a perfect specular reflector in the
    // solar band: solar energy reaches the catcher via the mirror (a
    // second-bounce path the legacy first-hit-only kernel missed), IR
    // energy is absorbed at the mirror.
    const auto model = make_mirror_bench();
    const std::array<std::array<float, 6>, 2> rows{
        gray_row(1.0F),  // source and catcher: black in both bands
        std::array<float, 6>{1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F}};
    const std::array<int, 3> pair_rows{0, 1, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    rad::TraceSettings settings;
    settings.rays_per_face = 20'000;
    settings.seed = 21;
    const std::vector<std::uint32_t> emitters{0};

    rad::ExchangeAccumulator solar_acc(scene, rad::Band::Solar);
    scene.accumulate_exchange(solar_acc, settings, emitters);
    const rad::ExchangeResult solar = solar_acc.result();

    rad::ExchangeAccumulator ir_acc(scene, rad::Band::IR);
    scene.accumulate_exchange(ir_acc, settings, emitters);
    const rad::ExchangeResult ir = ir_acc.result();

    // A perfect mirror absorbs exactly nothing (the fixed-point deposit of
    // a zero-absorption hit is exactly zero).
    REQUIRE(csr_value(solar.factors, 0, 2) == 0.0);
    // In IR the same geometry deposits on the mirror instead.
    REQUIRE(csr_value(ir.factors, 0, 2) > 0.3);
    // The solar catcher share exceeds the IR (direct-only) share by the
    // energy that arrived via the mirror — the multi-bounce regression.
    const double solar_catcher = csr_value(solar.factors, 0, 4);
    const double ir_catcher = csr_value(ir.factors, 0, 4);
    REQUIRE(solar_catcher > ir_catcher + 0.2);
    REQUIRE(solar_acc.conservation_error() == 0);
    REQUIRE(ir_acc.conservation_error() == 0);
}

TEST_CASE("radiative exchange: Russian roulette is threshold-invariant",
          "[radiative][gpu][exchange]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // Highly reflective narrow cavity: paths are many bounces deep, so the
    // threshold decides how much Russian roulette actually runs.
    const auto model = make_parallel_plates(0.05);
    const std::array<std::array<float, 6>, 1> rows{gray_row(0.2F)};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    rad::TraceSettings settings;
    settings.rays_per_face = 10'000;
    settings.seed = 33;
    const std::vector<std::uint32_t> emitters{0};

    settings.energy_threshold = 1e-2F;
    rad::ExchangeAccumulator coarse(scene, rad::Band::IR);
    scene.accumulate_exchange(coarse, settings, emitters);
    const rad::ExchangeResult coarse_result = coarse.result();

    settings.energy_threshold = 1e-5F;
    rad::ExchangeAccumulator fine(scene, rad::Band::IR);
    scene.accumulate_exchange(fine, settings, emitters);
    const rad::ExchangeResult fine_result = fine.result();

    // Unbiasedness: the estimates agree within combined statistics.
    const double tolerance = (4.0 * (coarse_result.stats.max_stderr +
                                     fine_result.stats.max_stderr)) +
                             0.005;
    REQUIRE(
        csr_value(coarse_result.factors, 0, 2) ==
        Catch::Approx(csr_value(fine_result.factors, 0, 2)).margin(tolerance));
    REQUIRE(coarse.conservation_error() == 0);
    REQUIRE(fine.conservation_error() == 0);
}

TEST_CASE(
    "radiative exchange: Sobol emission conserves energy and agrees "
    "with random",
    "[radiative][gpu][exchange][qmc]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // The cavity of the Russian-roulette test: many bounces after the
    // Sobol-sampled emission, which stay pseudo-random.
    const auto model = make_parallel_plates(0.05);
    const std::array<std::array<float, 6>, 1> rows{gray_row(0.2F)};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    rad::TraceSettings settings;
    settings.rays_per_face = 10'000;
    settings.seed = 33;
    const std::vector<std::uint32_t> emitters{0};

    rad::ExchangeAccumulator random(scene, rad::Band::IR);
    scene.accumulate_exchange(random, settings, emitters);
    const rad::ExchangeResult random_result = random.result();

    settings.sampler = rad::Sampler::Sobol;
    rad::ExchangeAccumulator sobol(scene, rad::Band::IR);
    scene.accumulate_exchange(sobol, settings, emitters);
    const rad::ExchangeResult sobol_result = sobol.result();

    const double tolerance = (4.0 * (random_result.stats.max_stderr +
                                     sobol_result.stats.max_stderr)) +
                             0.005;
    REQUIRE(csr_value(sobol_result.factors, 0, 2) ==
            Catch::Approx(csr_value(random_result.factors, 0, 2))
                .margin(tolerance));
    REQUIRE(random.conservation_error() == 0);
    REQUIRE(sobol.conservation_error() == 0);
}

TEST_CASE("radiative exchange: inactive faces absorb into the lost bucket",
          "[radiative][gpu][exchange]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
    const std::array<int, 2> pair_rows{0, 0};
    rad::MaterialTable materials = make_materials(rows, pair_rows);
    materials.face_active(2) = false;  // plate B's facing side
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(), materials);

    rad::TraceSettings settings;
    settings.rays_per_face = 10'000;
    settings.seed = 13;
    const std::vector<std::uint32_t> emitters{0};
    rad::ExchangeAccumulator acc(scene, rad::Band::IR);
    scene.accumulate_exchange(acc, settings, emitters);
    const rad::ExchangeResult result = acc.result();

    // Everything that would have been absorbed at face 2 lands in the
    // virtual inactive column instead; conservation stays exact because
    // the bucket is part of the row.
    const auto faces = static_cast<std::int32_t>(scene.num_faces());
    const auto inactive_col =
        static_cast<std::int32_t>(faces + rad::inactive_column_offset);
    const auto lost_col =
        static_cast<std::int32_t>(faces + rad::lost_column_offset);
    REQUIRE(csr_value(result.factors, 0, 2) == 0.0);
    // The plate-to-plate view factor at gap 1 is about 0.2.
    REQUIRE(csr_value(result.factors, 0, inactive_col) ==
            Catch::Approx(0.2).margin(0.1));
    // Black emitter, single-segment paths: nothing is mathematically lost.
    REQUIRE(csr_value(result.factors, 0, lost_col) == 0.0);
    REQUIRE(acc.conservation_error() == 0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("radiative exchange: update_materials swaps properties in place",
          "[radiative][gpu][exchange][scene]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    const std::array<std::array<float, 6>, 1> black{gray_row(1.0F)};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(black, pair_rows));

    rad::TraceSettings settings;
    settings.rays_per_face = 10'000;
    settings.seed = 17;
    const std::vector<std::uint32_t> emitters{0};

    rad::VfAccumulator vf_before(scene);
    scene.accumulate_vf(vf_before, settings, emitters);
    rad::ExchangeAccumulator black_acc(scene, rad::Band::IR);
    scene.accumulate_exchange(black_acc, settings, emitters);
    const double black_factor = csr_value(black_acc.result().factors, 0, 2);

    const std::array<std::array<float, 6>, 1> gray{gray_row(0.5F)};
    scene.update_materials(make_materials(gray, pair_rows));

    rad::ExchangeAccumulator gray_acc(scene, rad::Band::IR);
    scene.accumulate_exchange(gray_acc, settings, emitters);
    // The stored value is extensive, so recovering the exchange factor of
    // the gray scene means dividing the emissive area A_0 eps_0 back out.
    const double gray_factor = csr_value(gray_acc.result().factors, 0, 2) / 0.5;
    // Half the absorptivity halves the first-hit deposit; the multi-bounce
    // correction at this view factor is far below the margin.
    REQUIRE(gray_factor == Catch::Approx(0.5 * black_factor).margin(0.02));

    // A result read now is still that of its own trace, and the two optics
    // do not mix in one accumulator until it is reset.
    REQUIRE(csr_value(black_acc.result().factors, 0, 2) == black_factor);
    REQUIRE_THROWS_AS(scene.accumulate_exchange(black_acc, settings, emitters),
                      std::invalid_argument);
    REQUIRE(csr_value(black_acc.result().factors, 0, 2) == black_factor);
    black_acc.reset();
    scene.accumulate_exchange(black_acc, settings, emitters);
    REQUIRE(csr_value(black_acc.result().factors, 0, 2) ==
            csr_value(gray_acc.result().factors, 0, 2));

    // The vf kernel never reads materials: bit-identical before and after.
    rad::VfAccumulator vf_after(scene);
    scene.accumulate_vf(vf_after, settings, emitters);
    const rad::VfResult before = vf_before.result();
    const rad::VfResult after = vf_after.result();
    REQUIRE(csr_bit_identical(after.vf, before.vf));

    // Changing the mapping (or the row count) needs a scene rebuild.
    const std::array<std::array<float, 6>, 2> two_rows{gray_row(0.5F),
                                                       gray_row(0.9F)};
    const std::array<int, 2> remapped{0, 1};
    REQUIRE_THROWS_AS(
        scene.update_materials(make_materials(two_rows, remapped)),
        std::invalid_argument);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("radiative: an accumulator takes the rays of its own scene alone",
          "[radiative][gpu][vf][exchange][solar]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // The same faces twice as far apart: the counts of one scene mean nothing
    // in the other, and the number of faces does not tell them apart.
    const std::array<std::array<float, 6>, 1> rows{gray_row(0.5F)};
    const std::array<int, 2> pair_rows{0, 0};
    const auto near = make_parallel_plates(1.0);
    const auto far = make_parallel_plates(2.0);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, near->mesh_parts(),
                              make_materials(rows, pair_rows));
    rad::RadiativeScene other(device, far->mesh_parts(),
                              make_materials(rows, pair_rows));
    // Declared here to outlive the accumulators, which use their scene.
    std::optional<rad::RadiativeScene> moved;
    rad::TraceSettings settings;
    settings.rays_per_face = 1'000;

    rad::VfAccumulator vf(scene);
    rad::ExchangeAccumulator exchange(scene, rad::Band::IR);
    rad::SolarAccumulator solar(scene);
    const rad::SolarState sun{.direction = {0.0, 0.0, -1.0},
                              .irradiance = 1000.0};
    scene.accumulate_vf(vf, settings);
    REQUIRE_THROWS_AS(other.accumulate_vf(vf, settings), std::invalid_argument);
    REQUIRE_THROWS_AS(other.accumulate_exchange(exchange, settings),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(other.accumulate_solar(sun, solar, settings),
                      std::invalid_argument);
    // A scene that was moved is the same one.
    moved.emplace(std::move(scene));
    moved->accumulate_vf(vf, settings);
    REQUIRE(vf.result().stats.rays_per_face == 2'000);
}

TEST_CASE("radiative exchange: a low-emittance closed box keeps its energy",
          "[radiative][gpu][exchange]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // Emittance 0.05 on both sides: a ray from inside bounces ~20 times on
    // average before it is absorbed, and 0.95^64 = 3.7 % of the energy is
    // still in flight after 64 bounces. With the default trace settings none
    // of it may be lost.
    const auto model = make_box_enclosure();
    const std::array<std::array<float, 6>, 1> rows{gray_row(0.05F)};
    const std::array<int, 6> pair_rows{0, 0, 0, 0, 0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    rad::TraceSettings settings;  // the defaults, max_bounces included
    settings.rays_per_face = 20'000;
    settings.seed = 17;
    // Every face emits: the outer sides' rays escape at once, the inner
    // sides' bounce inside the box.
    rad::ExchangeAccumulator acc(scene, rad::Band::IR);
    scene.accumulate_exchange(acc, settings);
    const rad::ExchangeResult result = acc.result();

    REQUIRE(acc.conservation_error() == 0);
    REQUIRE(std::abs(result.stats.lost_energy_fraction) < 1e-4);
}

TEST_CASE("radiative exchange: layers a micrometre apart keep their bounces",
          "[radiative][gpu][exchange]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // Two plates 1 um apart, emittance 0.1: a ray from between them bounces
    // about ten times and nothing passes to their outer sides. A push off the
    // surface longer than the gap starts each of those rays beyond the other
    // plate, and the energy leaves at the first one.
    const auto model = make_parallel_plates(1.0e-6);
    const std::array<std::array<float, 6>, 1> rows{gray_row(0.1F)};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    rad::TraceSettings settings;
    settings.rays_per_face = 20'000;
    settings.seed = 23;
    const std::vector<std::uint32_t> emitters{0};
    rad::ExchangeAccumulator acc(scene, rad::Band::IR);
    scene.accumulate_exchange(acc, settings, emitters);
    const rad::ExchangeResult result = acc.result();

    // Between infinite plates the ray is absorbed by the plate it reaches
    // first with share a / (1 - (1 - a)^2) = 1 / (2 - a), else by its own.
    const double own = csr_value(result.factors, 0, 0) / 0.1;
    const double facing = csr_value(result.factors, 0, 2) / 0.1;
    CHECK(facing == Catch::Approx(1.0 / 1.9).margin(0.01));
    CHECK(own == Catch::Approx(0.9 / 1.9).margin(0.01));
    CHECK(csr_value(result.factors, 0, 1) == 0.0);
    CHECK(csr_value(result.factors, 0, 3) == 0.0);
}

TEST_CASE("radiative exchange: no bounce leaves a closed box",
          "[radiative][gpu][exchange]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // A closed unit box with emittance 0.1, tilted so that no coordinate is
    // constant across a wall. A ray that starts below the wall it leaves is
    // outside the box: it meets that wall from behind and gives it the
    // energy of all its later bounces, so the outer sides count how often
    // that goes unnoticed over the ten bounces of a path. (A few rays may
    // slip out along an edge.) The box is centred on the origin, 3 x 3 cells
    // a wall: there the coordinates, and the push with them, are smallest
    // against the length of the rays, which their rounding grows with.
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    const Eigen::Matrix3d tilt =
        Eigen::AngleAxisd(0.7, Eigen::Vector3d(1.0, 2.0, 3.0).normalized())
            .toRotationMatrix();
    pycanha::gmm::GeometryModel model("tilted_box");
    // Corners p1, p2, p4 of each wall, (p2 - p1) x (p4 - p1) pointing in.
    constexpr std::array<std::array<double, 9>, 6> walls{{
        {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0},  // z = 0
        {0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0},  // z = 1
        {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0},  // y = 0
        {0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0},  // y = 1
        {0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0},  // x = 0
        {1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0},  // x = 1
    }};
    const std::vector<double> thirds{0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0};
    for (std::size_t index = 0; index < walls.size(); ++index) {
        const auto& c = walls.at(index);
        const pycanha::Point3D centre(0.5, 0.5, 0.5);
        const pycanha::Point3D p1 =
            tilt * (pycanha::Point3D(c[0], c[1], c[2]) - centre);
        const pycanha::Point3D p2 =
            tilt * (pycanha::Point3D(c[3], c[4], c[5]) - centre);
        const pycanha::Point3D p4 =
            tilt * (pycanha::Point3D(c[6], c[7], c[8]) - centre);
        model.add(std::make_shared<GeometryItem>(
            "wall_" + std::to_string(index), Rectangle(p1, p2, p4),
            ThermalMesh(thirds, thirds)));
    }
    constexpr std::uint32_t cells = 54;
    const std::array<std::array<float, 6>, 1> rows{gray_row(0.1F)};
    const std::vector<int> pair_rows(cells, 0);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model.mesh_parts(),
                              make_materials(rows, pair_rows));

    rad::TraceSettings settings;
    settings.rays_per_face = 10'000;
    settings.seed = 29;
    std::vector<std::uint32_t> emitters;
    emitters.reserve(cells);
    for (std::uint32_t cell = 0; cell < cells; ++cell) {
        emitters.push_back(2 * cell);
    }
    rad::ExchangeAccumulator acc(scene, rad::Band::IR);
    scene.accumulate_exchange(acc, settings, emitters);
    const rad::ExchangeResult result = acc.result();

    // Each pair of faces is stored once, in the row of the lower one, so the
    // outer sides (odd, which emit nothing here) show up as rows too.
    const Eigen::Index space = 2 * static_cast<Eigen::Index>(cells);
    double outside = 0.0;
    double total = 0.0;
    for (Eigen::Index row = 0; row < result.factors.rows(); ++row) {
        for (rad::SparseMatrix::InnerIterator entry(result.factors, row); entry;
             ++entry) {
            total += entry.value();
            if (row % 2 == 1 || entry.col() % 2 == 1 || entry.col() == space) {
                outside += entry.value();
            }
        }
    }
    CHECK(total > 0.0);
    CHECK(outside < 1e-4 * total);
}
