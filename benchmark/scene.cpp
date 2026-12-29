// Scene and orbit families: a synthetic spacecraft of N faces for the
// radiative engine.
//
// The spacecraft is a unit box open at the top (floor and four walls, white
// paint) holding parallel fins (aluminised, mostly specular), every plate
// meshed d x d with both sides active: 2 d^2 (5 + fins) faces. The open top
// lets rays escape, the fins shadow and reflect each other, so the traces
// do the work of a real model: occlusion, several bounces, specular paths.
//
// The orbit family puts the box in a circular orbit around a planet (a
// meshed sphere 10 times the orbit's altitude in radius, kept small so the
// float geometry stays exact) with the Sun at 20 degrees above the orbit
// plane. At each position the planet part moves (the scene is not rebuilt),
// then the Sun is traced (direct, reflected and eclipsed by the planet) and
// the spacecraft faces' exchange factors to the planet are traced in the
// infrared (planet emission) and in the solar band (albedo).

#include "pycanha-core/radiative/scene.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <numbers>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "harness.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/primitives/sphere.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry_group.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene_part.hpp"
#include "pycanha-core/radiative/settings.hpp"

namespace pycanha::benchmark {

namespace {

namespace rad = pycanha::radiative;
using pycanha::gmm::GeometryGroup;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::GeometryModel;
using pycanha::gmm::OpticalMaterial;
using pycanha::gmm::Rectangle;
using pycanha::gmm::Sphere;
using pycanha::gmm::ThermalMesh;
using Clock = std::chrono::steady_clock;

constexpr double solar_constant = 1361.0;  // [W/m^2]
constexpr double planet_radius = 50.0;     // [m]
constexpr double orbit_radius = 55.0;      // [m]
constexpr double sun_elevation = 20.0 * std::numbers::pi / 180.0;
constexpr int planet_divisions = 24;
constexpr std::uint32_t dense_faces = 4096;  // larger scenes go Tiled
constexpr double tile_bytes = 256.0 * 1024.0 * 1024.0;
constexpr double closure_tolerance = 1e-9;
constexpr std::uint32_t seed = 2026;

[[nodiscard]] double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

[[nodiscard]] std::vector<double> cuts(int divisions) {
    std::vector<double> out;
    out.reserve(static_cast<std::size_t>(divisions) + 1);
    for (int i = 0; i <= divisions; ++i) {
        out.push_back(static_cast<double>(i) / static_cast<double>(divisions));
    }
    return out;
}

[[nodiscard]] ThermalMesh plate_mesh(
    int divisions, const std::shared_ptr<OpticalMaterial>& optical) {
    ThermalMesh mesh(cuts(divisions), cuts(divisions));
    mesh.set_side1_optical(optical);
    mesh.set_side2_optical(optical);
    return mesh;
}

void add_plate(GeometryModel& model, const std::string& name,
               const Rectangle& rectangle, const ThermalMesh& mesh) {
    model.add(std::make_shared<GeometryItem>(name, rectangle, mesh));
}

// The open box and its fins (see the file comment).
[[nodiscard]] std::unique_ptr<GeometryModel> make_spacecraft(
    const Sizes& sizes) {
    auto model = std::make_unique<GeometryModel>("benchmark_spacecraft");
    const auto paint = std::make_shared<OpticalMaterial>(
        "white_paint",
        OpticalMaterial::Properties{0.85, 0.0, 0.0, 0.25, 0.0, 0.0});
    const auto foil = std::make_shared<OpticalMaterial>(
        "aluminised_foil",
        OpticalMaterial::Properties{0.1, 0.8, 0.0, 0.15, 0.8, 0.0});
    const ThermalMesh walls = plate_mesh(sizes.mesh_divisions, paint);
    const ThermalMesh fins = plate_mesh(sizes.mesh_divisions, foil);
    add_plate(*model, "floor",
              Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
              walls);
    add_plate(*model, "wall_x0",
              Rectangle({0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}),
              walls);
    add_plate(*model, "wall_x1",
              Rectangle({1.0, 0.0, 0.0}, {1.0, 0.0, 1.0}, {1.0, 1.0, 0.0}),
              walls);
    add_plate(*model, "wall_y0",
              Rectangle({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}),
              walls);
    add_plate(*model, "wall_y1",
              Rectangle({0.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 1.0}),
              walls);
    for (int fin = 0; fin < sizes.fins; ++fin) {
        const double y =
            static_cast<double>(fin + 1) / static_cast<double>(sizes.fins + 1);
        add_plate(*model, "fin_" + std::to_string(fin),
                  Rectangle({0.1, y, 0.1}, {0.9, y, 0.1}, {0.1, y, 0.9}), fins);
    }
    return model;
}

// The planet as its own group, so mesh_parts() makes it a separate part.
void add_planet(GeometryModel& model) {
    const auto black = std::make_shared<OpticalMaterial>("planet", 1.0, 1.0);
    ThermalMesh mesh(cuts(planet_divisions), cuts(planet_divisions / 2));
    mesh.set_side1_optical(black);
    mesh.set_side2_optical(black);
    model.add(std::make_shared<GeometryGroup>("planet"));
    model.add(std::make_shared<GeometryItem>(
                  "planet_sphere",
                  Sphere({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0},
                         planet_radius, -planet_radius, planet_radius, 0.0,
                         2.0 * std::numbers::pi),
                  mesh),
              "planet");
}

// Dense up to a few thousand faces, Tiled in blocks of about 256 MiB above.
[[nodiscard]] rad::AccumConfig accum_config(std::uint32_t faces) {
    rad::AccumConfig config;
    if (faces <= dense_faces) {
        return config;
    }
    const double row_bytes =
        8.0 * (static_cast<double>(faces) +
               static_cast<double>(rad::num_virtual_columns));
    const double rows = std::clamp(std::floor(tile_bytes / row_bytes), 1.0,
                                   static_cast<double>(faces));
    config.layout = rad::AccumLayout::Tiled;
    config.tile_rows = static_cast<std::uint32_t>(rows);
    return config;
}

[[nodiscard]] rad::TraceSettings trace_settings(std::uint64_t rays) {
    rad::TraceSettings settings;
    settings.rays_per_face = rays;
    settings.seed = seed;
    return settings;
}

// Sun -> spacecraft, for the Sun at sun_elevation above the x-y plane.
[[nodiscard]] Vector3D sun_direction() {
    return {-std::cos(sun_elevation), 0.0, -std::sin(sun_elevation)};
}

[[nodiscard]] rad::RadiativeScene make_scene(rad::Device& device,
                                             const GeometryModel& model) {
    return {device, model.mesh_parts(), model.material_table()};
}

[[nodiscard]] Measurement run_build(const Sizes& sizes) {
    rad::Device device = rad::Device::create();
    std::uint32_t faces = 0;
    const auto [seconds, iterations] = time_repeated(
        [&] {
            const auto model = make_spacecraft(sizes);
            const rad::RadiativeScene scene = make_scene(device, *model);
            faces = scene.num_faces();
        },
        sizes.min_seconds);
    return {.seconds = seconds,
            .result = static_cast<double>(faces),
            .size = static_cast<double>(faces),
            .iterations = iterations};
}

void check_closure(const rad::VfResult& result) {
    for (Eigen::Index row = 0; row < result.row_sums.size(); ++row) {
        const double error = std::abs(result.row_sums(row) - 1.0);
        if (error > closure_tolerance) {
            throw CheckFailure("view factors of face " + std::to_string(row) +
                               " sum to " +
                               std::to_string(result.row_sums(row)));
        }
    }
}

[[nodiscard]] Measurement run_vf(const Sizes& sizes) {
    rad::Device device = rad::Device::create();
    const auto model = make_spacecraft(sizes);
    rad::RadiativeScene scene = make_scene(device, *model);
    rad::VfAccumulator accumulator(scene, accum_config(scene.num_faces()));
    const auto start = Clock::now();
    scene.accumulate_vf(accumulator, trace_settings(sizes.rays_per_face));
    const rad::VfResult result = accumulator.result();
    const double seconds = seconds_since(start);
    check_closure(result);
    return {.seconds = seconds,
            .result = result.vf.sum(),
            .size = static_cast<double>(scene.num_faces()),
            .iterations = 1};
}

[[nodiscard]] Measurement run_exchange(const Sizes& sizes) {
    rad::Device device = rad::Device::create();
    const auto model = make_spacecraft(sizes);
    rad::RadiativeScene scene = make_scene(device, *model);
    rad::ExchangeAccumulator accumulator(scene, rad::Band::IR,
                                         accum_config(scene.num_faces()));
    const auto start = Clock::now();
    scene.accumulate_exchange(accumulator, trace_settings(sizes.rays_per_face));
    const rad::ExchangeResult result = accumulator.result();
    const double seconds = seconds_since(start);
    const double total = result.factors.sum();
    if (!std::isfinite(total) || total <= 0.0) {
        throw CheckFailure("exchange factors sum to " + std::to_string(total));
    }
    return {.seconds = seconds,
            .result = total,
            .size = static_cast<double>(scene.num_faces()),
            .iterations = 1};
}

[[nodiscard]] Measurement run_solar(const Sizes& sizes) {
    rad::Device device = rad::Device::create();
    const auto model = make_spacecraft(sizes);
    rad::RadiativeScene scene = make_scene(device, *model);
    rad::SolarAccumulator accumulator(scene);
    rad::SolarState sun;
    sun.direction = sun_direction();
    sun.irradiance = solar_constant;
    // One batch per call into an emptied accumulator: its fixed-point cells
    // hold a bounded number of rays, so the batches cannot pile up in it.
    rad::TraceSettings settings = trace_settings(sizes.rays_per_face);
    const auto [seconds, iterations] = time_repeated(
        [&] {
            accumulator.reset();
            scene.accumulate_solar(sun, accumulator, settings);
            ++settings.seed;
        },
        sizes.min_seconds);
    const rad::SolarResult result = accumulator.result();
    const double total = result.total.sum();
    // The box intercepts less than its largest projected area, sqrt(3) m^2.
    if (!std::isfinite(total) || total <= 0.0 ||
        total >= std::numbers::sqrt3 * solar_constant) {
        throw CheckFailure("the box absorbs " + std::to_string(total) + " W");
    }
    return {.seconds = seconds,
            .result = total,
            .size = static_cast<double>(scene.num_faces()),
            .iterations = iterations};
}

// Sum of the exchange factors from the spacecraft to the planet's faces.
[[nodiscard]] double planet_share(const rad::ExchangeResult& result,
                                  Eigen::Index first_planet_face,
                                  Eigen::Index faces) {
    double total = 0.0;
    for (Eigen::Index row = 0; row < result.factors.outerSize(); ++row) {
        for (rad::SparseMatrix::InnerIterator it(result.factors, row); it;
             ++it) {
            if (it.col() >= first_planet_face && it.col() < faces) {
                total += it.value();
            }
        }
    }
    return total;
}

struct OrbitScene {
    rad::RadiativeScene scene;
    std::uint32_t planet_part = 0;
    Eigen::Index first_planet_face = 0;
};

[[nodiscard]] OrbitScene make_orbit_scene(rad::Device& device,
                                          const Sizes& sizes) {
    const auto model = make_spacecraft(sizes);
    add_planet(*model);
    const std::array<std::string, 1> split{"planet"};
    std::vector<rad::ScenePart> parts = model->mesh_parts(split);
    if (parts.size() != 2) {
        throw CheckFailure("the orbit scene has " +
                           std::to_string(parts.size()) + " parts");
    }
    parts[1].kind = rad::PartKind::CelestialBody;
    const std::uint32_t planet_part = parts[1].part_id;
    const auto first_planet_face =
        static_cast<Eigen::Index>(parts[0].mesh.nf());
    return {.scene = rad::RadiativeScene(device, std::move(parts),
                                         model->material_table()),
            .planet_part = planet_part,
            .first_planet_face = first_planet_face};
}

// The planet's centre seen from the spacecraft at orbit angle `angle`.
[[nodiscard]] pycanha::gmm::CoordinateTransformation planet_placement(
    double angle) {
    return pycanha::gmm::CoordinateTransformation::from_translation(Vector3D{
        -orbit_radius * std::cos(angle), -orbit_radius * std::sin(angle), 0.0});
}

struct PositionLoads {
    double solar = 0.0;   // absorbed by the spacecraft [W]
    double planet = 0.0;  // exchange factors to the planet, both bands
};

[[nodiscard]] PositionLoads trace_position(OrbitScene& orbit, double angle,
                                           const rad::TraceSettings& settings) {
    orbit.scene.set_part_transform(orbit.planet_part, planet_placement(angle));
    orbit.scene.commit();
    rad::SolarAccumulator solar(orbit.scene);
    rad::SolarState sun;
    sun.direction = sun_direction();
    sun.irradiance = solar_constant;
    orbit.scene.accumulate_solar(sun, solar, settings);
    const auto faces = static_cast<Eigen::Index>(orbit.scene.num_faces());
    const rad::AccumConfig config = accum_config(orbit.scene.num_faces());
    PositionLoads loads;
    loads.solar = solar.result().total.sum();
    for (const rad::Band band : {rad::Band::IR, rad::Band::Solar}) {
        rad::ExchangeAccumulator exchange(orbit.scene, band, config);
        orbit.scene.accumulate_exchange(exchange, settings);
        loads.planet +=
            planet_share(exchange.result(), orbit.first_planet_face, faces);
    }
    return loads;
}

// Position 0 is between the planet and the Sun, the opposite position is in
// the planet's shadow.
void check_orbit(const std::vector<PositionLoads>& loads) {
    if (loads.front().solar <= 0.0) {
        throw CheckFailure("no sunlight at the sunward position");
    }
    if (loads.size() % 2 == 0 && loads[loads.size() / 2].solar != 0.0) {
        throw CheckFailure("sunlight in the planet's shadow: " +
                           std::to_string(loads[loads.size() / 2].solar) +
                           " W");
    }
    if (std::ranges::any_of(loads, [](const PositionLoads& position) {
            return !(position.planet > 0.0);
        })) {
        throw CheckFailure("a position does not see the planet");
    }
}

[[nodiscard]] Measurement run_orbit(const Sizes& sizes) {
    rad::Device device = rad::Device::create();
    OrbitScene orbit = make_orbit_scene(device, sizes);
    const rad::TraceSettings settings =
        trace_settings(sizes.orbit_rays_per_face);
    const int positions = std::max(1, sizes.orbit_positions);
    std::vector<PositionLoads> loads;
    loads.reserve(static_cast<std::size_t>(positions));
    const auto start = Clock::now();
    for (int k = 0; k < positions; ++k) {
        const double angle =
            2.0 * std::numbers::pi * k / static_cast<double>(positions);
        loads.push_back(trace_position(orbit, angle, settings));
    }
    const double seconds = seconds_since(start);
    check_orbit(loads);
    const double solar =
        std::accumulate(loads.begin(), loads.end(), 0.0,
                        [](double total, const PositionLoads& position) {
                            return total + position.solar;
                        });
    return {.seconds = seconds,
            .result = solar / static_cast<double>(positions),
            .size = static_cast<double>(positions),
            .iterations = 1};
}

}  // namespace

std::vector<Case> scene_cases() {
    return {
        {.name = "scene.build",
         .description = "mesh the spacecraft and build the radiative scene",
         .size_unit = "faces",
         .result_name = "faces",
         .needs_gpu = true,
         .run = run_build},
        {.name = "scene.vf",
         .description = "view factors of every face",
         .size_unit = "faces",
         .result_name = "sum of view factors",
         .needs_gpu = true,
         .run = run_vf},
        {.name = "scene.exchange_ir",
         .description = "infrared exchange factors, every bounce",
         .size_unit = "faces",
         .result_name = "sum of exchange factors [m^2]",
         .needs_gpu = true,
         .run = run_exchange},
        {.name = "scene.solar",
         .description = "absorbed sunlight, direct and reflected",
         .size_unit = "faces",
         .result_name = "absorbed [W]",
         .needs_gpu = true,
         .run = run_solar},
        {.name = "orbit.loads",
         .description = "per position: move the planet, Sun, planet IR and "
                        "albedo exchange",
         .size_unit = "positions",
         .result_name = "mean absorbed sunlight [W]",
         .needs_gpu = true,
         .run = run_orbit},
    };
}

}  // namespace pycanha::benchmark
