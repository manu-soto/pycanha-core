#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "scene_fixtures.hpp"

namespace rad = pycanha::radiative;
using radiative_fixtures::csr_bit_identical;
using radiative_fixtures::csr_value;
using radiative_fixtures::make_parallel_plates;

namespace {

// Closed-form view factor between identical, directly opposed parallel
// rectangles of size a x b at distance c (standard catalog formula).
[[nodiscard]] double parallel_plates_vf(double a, double b, double c) {
    const double x = a / c;
    const double y = b / c;
    const double x2 = x * x;
    const double y2 = y * y;
    const double term_log =
        0.5 * std::log((1.0 + x2) * (1.0 + y2) / (1.0 + x2 + y2));
    const double term_x =
        x * std::sqrt(1.0 + y2) * std::atan(x / std::sqrt(1.0 + y2));
    const double term_y =
        y * std::sqrt(1.0 + x2) * std::atan(y / std::sqrt(1.0 + x2));
    return 2.0 / (std::numbers::pi * x * y) *
           (term_log + term_x + term_y - (x * std::atan(x)) -
            (y * std::atan(y)));
}

// Adds two coaxial square plates `side` wide and `gap` apart, facing each
// other, with plate A's first corner at `corner` and the plates' edges and
// normal along the columns of `axes`. The pair takes the next four faces:
// plate A's two sides (side 1 along axes.col(2), toward B), then plate B's
// two sides (side 1 toward A). Pair k of a model owns faces 4k..4k+3.
void add_square_plates(pycanha::gmm::GeometryModel& model,
                       const std::string& name, double side, double gap,
                       const pycanha::Point3D& corner,
                       const Eigen::Matrix3d& axes) {
    using pycanha::Point3D;
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    const Point3D ex = side * axes.col(0);
    const Point3D ey = side * axes.col(1);
    const Point3D ez = gap * axes.col(2);
    model.add(std::make_shared<GeometryItem>(
        name + "_a", Rectangle(corner, corner + ex, corner + ey),
        ThermalMesh{}));
    model.add(std::make_shared<GeometryItem>(
        name + "_b", Rectangle(corner + ez, corner + ez + ey, corner + ez + ex),
        ThermalMesh{}));
}

// A rotation with no axis-aligned column. Plates along the world axes have
// one exactly representable coordinate across their plane, so the smallest
// origin push already clears them; tilted plates need the push to cover the
// rounding of every coordinate.
[[nodiscard]] Eigen::Matrix3d tilted_axes() {
    return Eigen::AngleAxisd(0.7, Eigen::Vector3d(1.0, 2.0, 3.0).normalized())
        .toRotationMatrix();
}

struct PlatesTrace {
    double vf;         // F_AB: plate A's facing side to plate B's
    double self_hits;  // what plate A's facing side sent to its own faces
};

// Traces `rays` rays from plate A's facing side of each of the model's
// `num_pairs` plate pairs (faces 0, 4, 8, ...) in one batch, one result per
// pair. One scene per model: on a software Vulkan device building the scene
// costs far more than tracing these rays.
[[nodiscard]] std::vector<PlatesTrace> trace_plate_pairs(
    rad::Device& device, const pycanha::gmm::GeometryModel& model,
    std::uint32_t num_pairs, std::uint32_t rays) {
    rad::RadiativeScene scene(device, model.mesh_parts(),
                              model.material_table());
    rad::VfAccumulator acc(scene);
    rad::TraceSettings settings;
    settings.rays_per_face = rays;
    settings.seed = 5;
    std::vector<std::uint32_t> emitters;
    emitters.reserve(num_pairs);
    for (std::uint32_t index = 0; index < num_pairs; ++index) {
        emitters.push_back(4 * index);
    }
    scene.accumulate_vf(acc, settings, emitters);
    const rad::VfResult result = acc.result();
    std::vector<PlatesTrace> traces;
    traces.reserve(emitters.size());
    for (const std::uint32_t face : emitters) {
        const auto row = static_cast<Eigen::Index>(face);
        // The matrix stores A_i F_ij.
        const double area = scene.face_areas()[face];
        traces.push_back({.vf = csr_value(result.vf, row, row + 2) / area,
                          .self_hits = (csr_value(result.vf, row, row) +
                                        csr_value(result.vf, row, row + 1)) /
                                       area});
    }
    return traces;
}

// The explicit space column closes every emitted row to exactly one.
void require_closed_row(const rad::VfResult& result, Eigen::Index row,
                        Eigen::Index space_col, double expected_space) {
    REQUIRE(csr_value(result.vf, row, space_col) ==
            Catch::Approx(expected_space).margin(1e-12));
    REQUIRE(result.row_sums(row) == Catch::Approx(1.0).margin(1e-12));
}

// Bit-exact equality of two VF results (integer counting cells make this a
// hard guarantee, not a tolerance check).
void require_bit_identical(const rad::VfResult& result,
                           const rad::VfResult& reference) {
    REQUIRE(csr_bit_identical(result.vf, reference.vf));
    REQUIRE(result.row_sums.size() == reference.row_sums.size());
    REQUIRE(result.row_sums.cwiseEqual(reference.row_sums).all());
}

}  // namespace

TEST_CASE("radiative vf: parallel plates match the analytic value",
          "[radiative][gpu][vf]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              model->material_table());
    rad::VfAccumulator acc(scene);

    rad::TraceSettings settings;
    settings.rays_per_face = 20'000;
    settings.seed = 7;
    const std::vector<std::uint32_t> emitters{0};
    scene.accumulate_vf(acc, settings, emitters);
    const rad::VfResult result = acc.result();

    const double expected = parallel_plates_vf(1.0, 1.0, 1.0);
    const double vf = csr_value(result.vf, 0, 2);
    // 4-sigma tolerance of the binomial estimate at 20k rays.
    const double tolerance =
        4.0 * std::sqrt(expected * (1.0 - expected) / 20'000.0);
    REQUIRE(vf == Catch::Approx(expected).margin(tolerance));
    // Every first hit from plate A lands on plate B's facing side (face 2)
    // or scores the virtual space column: the row closes to exactly one.
    require_closed_row(result, 0, static_cast<std::int32_t>(scene.num_faces()),
                       1.0 - vf);
    REQUIRE(result.stats.rays_per_face == 20'000);
    REQUIRE(result.stats.total_rays == 20'000);
    REQUIRE(result.stats.max_stderr > 0.0);
}

TEST_CASE("radiative vf: same seed reproduces bit-identical results",
          "[radiative][gpu][vf]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              model->material_table());

    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    settings.seed = 42;

    rad::VfAccumulator first(scene);
    scene.accumulate_vf(first, settings);
    rad::VfAccumulator second(scene);
    scene.accumulate_vf(second, settings);

    require_bit_identical(second.result(), first.result());
}

TEST_CASE("radiative vf: identity instances match the monolithic scene",
          "[radiative][gpu][vf][scene]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    rad::Device device = rad::Device::create();

    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    settings.seed = 3;
    const std::vector<std::uint32_t> emitters{0};

    // Same geometry once as one part, once split into two rigid parts with
    // identity placements: the counting must be bit-identical because the
    // RNG is keyed on (face, ray index, seed), not on scene structure.
    rad::RadiativeScene monolithic(device, model->mesh_parts(),
                                   model->material_table());
    const std::vector<std::string> split{"plate_b"};
    rad::RadiativeScene instanced(device, model->mesh_parts(split),
                                  model->material_table());

    rad::VfAccumulator acc_mono(monolithic);
    monolithic.accumulate_vf(acc_mono, settings, emitters);
    rad::VfAccumulator acc_inst(instanced);
    instanced.accumulate_vf(acc_inst, settings, emitters);

    require_bit_identical(acc_inst.result(), acc_mono.result());
}

TEST_CASE("radiative vf: tiled layout is bit-identical to dense",
          "[radiative][gpu][vf]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              model->material_table());

    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    settings.seed = 11;

    rad::VfAccumulator dense(scene);
    scene.accumulate_vf(dense, settings);
    const rad::VfResult reference = dense.result();

    // Several tile sizes, including 1 row and num_faces - 1 (a block split
    // that exercises the row_offset bookkeeping hardest).
    for (const std::uint32_t tile_rows : {1U, 2U, 3U}) {
        rad::VfAccumulator tiled(
            scene, rad::AccumConfig{.layout = rad::AccumLayout::Tiled,
                                    .tile_rows = tile_rows,
                                    .sparse_threshold = 0.0,
                                    .triangulation = {}});
        scene.accumulate_vf(tiled, settings);
        require_bit_identical(tiled.result(), reference);
    }
}

TEST_CASE("radiative vf: batches accumulate", "[radiative][gpu][vf]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              model->material_table());
    rad::VfAccumulator acc(scene);

    rad::TraceSettings settings;
    settings.rays_per_face = 2'000;
    settings.seed = 1;
    scene.accumulate_vf(acc, settings);
    settings.seed = 2;  // a new batch must use a fresh seed
    scene.accumulate_vf(acc, settings);

    const rad::VfResult result = acc.result();
    REQUIRE(result.stats.rays_per_face == 4'000);
    // The explicit space column closes every emitted row exactly.
    REQUIRE(result.row_sums(0) == Catch::Approx(1.0).margin(1e-12));
}

TEST_CASE("radiative vf: Sobol emission is unbiased and beats random sampling",
          "[radiative][gpu][vf][qmc]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              model->material_table());
    const double expected = parallel_plates_vf(1.0, 1.0, 1.0);
    const std::vector<std::uint32_t> emitters{0};
    constexpr std::uint32_t rays = 1U << 14U;
    constexpr int seeds = 8;

    // Mean square error over independent seeds (independent scramblings for
    // Sobol), for each sampler.
    auto mse = [&](rad::Sampler sampler) {
        double sum = 0.0;
        for (int seed = 1; seed <= seeds; ++seed) {
            rad::VfAccumulator acc(scene);
            rad::TraceSettings settings;
            settings.rays_per_face = rays;
            settings.seed = static_cast<std::uint32_t>(seed);
            settings.sampler = sampler;
            scene.accumulate_vf(acc, settings, emitters);
            const rad::VfResult result = acc.result();
            const double error = csr_value(result.vf, 0, 2) - expected;
            sum += error * error;
            // The space column still closes the row exactly.
            REQUIRE(result.row_sums(0) == Catch::Approx(1.0).margin(1e-12));
        }
        return sum / seeds;
    };
    const double binomial_variance = expected * (1.0 - expected) / rays;
    const double sobol = mse(rad::Sampler::Sobol);
    const double random = mse(rad::Sampler::Random);
    // Unbiased: the Sobol RMS error is within the random sampling's spread.
    REQUIRE(std::sqrt(sobol) < 3.0 * std::sqrt(binomial_variance));
    // Lower error: at 16k rays on this smooth integrand the scrambled net's
    // variance is far below the binomial one (about 40x fewer rays for the
    // same error measured offline); a factor of 4 in variance leaves margin.
    REQUIRE(sobol < 0.25 * binomial_variance);
    REQUIRE(random > sobol);
}

TEST_CASE("radiative vf: Sobol emission is reproducible and seeded",
          "[radiative][gpu][vf][qmc]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_parallel_plates(1.0);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              model->material_table());

    rad::TraceSettings settings;
    settings.rays_per_face = 5'000;
    settings.seed = 42;
    settings.sampler = rad::Sampler::Sobol;
    rad::VfAccumulator first(scene);
    scene.accumulate_vf(first, settings);
    const rad::VfResult first_result = first.result();
    rad::VfAccumulator second(scene);
    scene.accumulate_vf(second, settings);
    require_bit_identical(second.result(), first_result);

    // Another seed is another scrambling: a different estimate.
    settings.seed = 43;
    rad::VfAccumulator third(scene);
    scene.accumulate_vf(third, settings);
    REQUIRE_FALSE(csr_bit_identical(third.result().vf, first_result.vf));

    // The default sampler after a Sobol trace still gives the Random result.
    settings.seed = 42;
    settings.sampler = rad::Sampler::Random;
    rad::VfAccumulator random_after(scene);
    scene.accumulate_vf(random_after, settings);
    rad::RadiativeScene fresh(device, model->mesh_parts(),
                              model->material_table());
    rad::VfAccumulator random_fresh(fresh);
    fresh.accumulate_vf(random_fresh, settings);
    require_bit_identical(random_after.result(), random_fresh.result());
}

TEST_CASE("radiative vf: the ray offset keeps a 4 um gap closed",
          "[radiative][gpu][vf]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // Two unit plates 4 um apart. The push of a few float steps of 1 m (well
    // under 1 um) starts every ray of plate A short of plate B. An offset of a
    // fixed number of float ULPs per coordinate, as Waechter & Binder's (15 um
    // near z = 0, up to 30 um near 1 m), starts them beyond it, and they leave
    // through the plate: this guards the size of the push.
    const double gap = 4e-6;
    const auto model = make_parallel_plates(gap);
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              model->material_table());
    const std::vector<std::uint32_t> emitters{0};
    const double expected = parallel_plates_vf(1.0, 1.0, gap);

    rad::TraceSettings settings;
    settings.rays_per_face = 20'000;
    settings.seed = 7;
    rad::VfAccumulator acc(scene);
    scene.accumulate_vf(acc, settings, emitters);
    REQUIRE(csr_value(acc.result().vf, 0, 2) ==
            Catch::Approx(expected).margin(1e-3));
}

// The ray origin is pushed off the emitting surface to avoid hitting it
// again. That push must depend only on the float precision at the emission
// point: a push that grows with the size of the whole scene moves every
// emitter toward what it faces, and the view factor between two close plates
// then rises as far-away geometry is added (+2.6 % with a plate 100 m away
// when the push was 1e-4 of the scene diagonal).
//
// Few rays are needed. The random stream depends only on (face, ray index,
// seed), so adding a far plate pair leaves the near pair's rays, and so its
// counts, bit-identical when the push is set by the emission point alone; a
// push that follows the scene size breaks that equality at any ray count.
// The far pair checks the other half: 200 m from the origin it still matches
// the analytic value (+0.1 %), where a push of 1e-4 of the distance to the
// origin gave none of its rays a path to the opposite plate.
TEST_CASE("radiative vf: close plates do not depend on the scene extent",
          "[radiative][gpu][vf]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    constexpr double side = 0.7;
    constexpr double gap = 0.2;
    constexpr std::uint32_t rays = 20'000;
    const double expected = parallel_plates_vf(side, side, gap);
    // 4-sigma tolerance of the binomial estimate (2.3 % of the value).
    const double tolerance =
        4.0 * std::sqrt(expected * (1.0 - expected) / rays);
    const Eigen::Matrix3d tilted = tilted_axes();

    pycanha::gmm::GeometryModel near_only("near_only");
    add_square_plates(near_only, "near", side, gap, {0.0, 0.0, 0.0}, tilted);
    pycanha::gmm::GeometryModel extended("extended");
    add_square_plates(extended, "near", side, gap, {0.0, 0.0, 0.0}, tilted);
    add_square_plates(extended, "far", side, gap, {200.0, 0.0, 0.0}, tilted);

    rad::Device device = rad::Device::create();
    const std::vector<PlatesTrace> alone =
        trace_plate_pairs(device, near_only, 1, rays);
    const std::vector<PlatesTrace> both =
        trace_plate_pairs(device, extended, 2, rays);

    CHECK(alone[0].vf == Catch::Approx(expected).margin(tolerance));
    CHECK(both[0].vf == alone[0].vf);
    CHECK(both[1].vf == Catch::Approx(expected).margin(tolerance));
    CHECK(alone[0].self_hits == 0.0);
    CHECK(both[0].self_hits == 0.0);
    CHECK(both[1].self_hits == 0.0);
}

// No ray may hit the plate it leaves, near the origin or far from it, where
// the float32 rounding at the emission point grows. A push one float step long
// gives a 1.6 % self-hit fraction 1 km away, hundreds of hits at this ray
// count, unless the rays that meet their own triangle are traced again.
TEST_CASE("radiative vf: no self hits near or far from the origin",
          "[radiative][gpu][vf]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    constexpr std::array<double, 3> distances{0.0, 1.0e3, 1.0e4};
    const Eigen::Matrix3d tilted = tilted_axes();
    pycanha::gmm::GeometryModel model("spread");
    for (std::size_t index = 0; index < distances.size(); ++index) {
        const double distance = distances.at(index);
        add_square_plates(model, "pair_" + std::to_string(index), 0.7, 0.2,
                          {distance, distance, distance}, tilted);
    }

    rad::Device device = rad::Device::create();
    const std::vector<PlatesTrace> traces = trace_plate_pairs(
        device, model, static_cast<std::uint32_t>(distances.size()), 20'000);
    for (std::size_t index = 0; index < distances.size(); ++index) {
        INFO("tilted plates " << distances.at(index) << " m from the origin");
        CHECK(traces.at(index).self_hits == 0.0);
        CHECK(traces.at(index).vf > 0.0);
    }
}

// A plate one micrometre above another must stop every ray it emits, however
// the plates lie. The push off the surface skips whatever is nearer than it:
// 16 float steps (2 um near 1 m, 13 um near 7 m) put every ray of these
// plates beyond the plate they face. The push that lets them see it is close
// to the rounding error, so the ray that starts below its own triangle, and
// meets it, has to be recognised: no plate may count itself.
TEST_CASE("radiative vf: a layer a micrometre away stops every ray",
          "[radiative][gpu][vf]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    struct Pair {
        const char* what;
        double corner;  // each coordinate of plate A's first corner [m]
        double gap;     // [m]
        bool tilted;
    };
    constexpr std::array<Pair, 4> pairs{{{.what = "aligned, at the origin",
                                          .corner = 0.0,
                                          .gap = 1.0e-6,
                                          .tilted = false},
                                         {.what = "tilted, at the origin",
                                          .corner = 0.0,
                                          .gap = 1.0e-6,
                                          .tilted = true},
                                         {.what = "aligned, 6 m away",
                                          .corner = 6.0,
                                          .gap = 8.0e-6,
                                          .tilted = false},
                                         {.what = "tilted, 6 m away",
                                          .corner = 6.0,
                                          .gap = 8.0e-6,
                                          .tilted = true}}};
    pycanha::gmm::GeometryModel model("close");
    for (std::size_t index = 0; index < pairs.size(); ++index) {
        const Pair& pair = pairs.at(index);
        // Out of each other's way: a metre of x between the pairs.
        const pycanha::Point3D corner{pair.corner + (pair.tilted ? 2.0 : 0.0),
                                      pair.corner, pair.corner};
        const Eigen::Matrix3d axes =
            pair.tilted ? tilted_axes() : Eigen::Matrix3d::Identity().eval();
        add_square_plates(model, "pair_" + std::to_string(index), 0.7, pair.gap,
                          corner, axes);
    }

    rad::Device device = rad::Device::create();
    const std::vector<PlatesTrace> traces = trace_plate_pairs(
        device, model, static_cast<std::uint32_t>(pairs.size()), 20'000);
    for (std::size_t index = 0; index < pairs.size(); ++index) {
        INFO(pairs.at(index).what);
        // Only the rays along the gap leave between the plates: 1e-5 of them.
        CHECK(traces.at(index).vf > 0.999);
        CHECK(traces.at(index).self_hits == 0.0);
    }
}
