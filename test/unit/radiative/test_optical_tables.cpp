// NOLINTBEGIN(readability-function-cognitive-complexity)
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/optical_tables.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"

namespace {

namespace rad = pycanha::radiative;
using pycanha::ExtrapolationMethod;
using pycanha::InterpolationMethod;
using pycanha::LookupTable1D;
using pycanha::Parameters;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::GeometryModel;
using pycanha::gmm::OpticalMaterial;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;

// The temperature of a face without a node.
constexpr double no_node = std::numeric_limits<double>::quiet_NaN();

// A paint whose solar absorptivity rises from 0.2 at 200 K to 0.9 at 400 K
// (held outside), and whose IR emissivity falls from 0.8 to 0.4.
void add_paint_tables(Parameters& parameters) {
    parameters.add_table("alpha_paint",
                         LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                       Eigen::Vector2d(0.2, 0.9)));
    parameters.add_table("eps_paint",
                         LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                       Eigen::Vector2d(0.8, 0.4)));
}

double paint_alpha(double temperature) {
    const double t = std::min(std::max(temperature, 200.0), 400.0);
    return 0.2 + (0.7 * (t - 200.0) / 200.0);
}

// Row 0: the paint (numbers eps 0.6, alpha 0.3, both tabled); row 1: a
// specular floor (alpha 0.2, specular 0.6, no table). Face pairs: the floor
// then four walls, each pair on one row.
rad::MaterialTable cavity_materials() {
    rad::MaterialTable table;
    table.properties.resize(2, 6);
    table.properties.row(0) << 0.6F, 0.0F, 0.0F, 0.3F, 0.0F, 0.0F;
    table.properties.row(1) << 0.5F, 0.0F, 0.0F, 0.2F, 0.6F, 0.0F;
    table.emissivity_ir_tables = {"eps_paint", ""};
    table.absorptivity_solar_tables = {"alpha_paint", ""};
    constexpr int pairs = 5;
    table.face_material.resize(2 * pairs);
    table.face_active.resize(2 * pairs);
    for (int face = 0; face < 2 * pairs; ++face) {
        table.face_material(face) = face < 2 ? 1 : 0;
        table.face_active(face) = true;
    }
    return table;
}

// A unit box without its lid: floor (faces 0/1) and four walls (2/3 x = 0,
// 4/5 x = 1, 6/7 y = 0, 8/9 y = 1), side 1 facing in.
std::unique_ptr<GeometryModel> make_open_box() {
    auto model = std::make_unique<GeometryModel>("open_box");
    model->add(std::make_shared<GeometryItem>(
        "floor", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh{}));
    model->add(std::make_shared<GeometryItem>(
        "wall_x0", Rectangle({0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}),
        ThermalMesh{}));
    model->add(std::make_shared<GeometryItem>(
        "wall_x1", Rectangle({1.0, 0.0, 0.0}, {1.0, 0.0, 1.0}, {1.0, 1.0, 0.0}),
        ThermalMesh{}));
    model->add(std::make_shared<GeometryItem>(
        "wall_y0", Rectangle({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}),
        ThermalMesh{}));
    model->add(std::make_shared<GeometryItem>(
        "wall_y1", Rectangle({0.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 1.0}),
        ThermalMesh{}));
    return model;
}

// The temperature of each face pair: floor, x0, x1, y0, y1.
std::vector<double> cavity_temperatures() {
    const std::array<double, 5> pair_temperature{300.0, 250.0, 300.0, 350.0,
                                                 380.0};
    std::vector<double> faces;
    for (const double temperature : pair_temperature) {
        faces.push_back(temperature);
        faces.push_back(temperature);
    }
    return faces;
}

rad::SolarResult trace(rad::RadiativeScene& scene) {
    const Eigen::Vector3d toward{0.25, 0.15, -1.0};
    const rad::SolarState sun{.direction = toward.normalized(),
                              .irradiance = 1.0};
    rad::TraceSettings settings;
    settings.rays_per_face = 200'000;
    settings.seed = 5;
    rad::SolarAccumulator accumulator(scene);
    scene.accumulate_solar(sun, accumulator, settings);
    return accumulator.result();
}

std::vector<double> as_vector(const Eigen::VectorXd& values) {
    return {values.begin(), values.end()};
}

}  // namespace

TEST_CASE("optical tables: the solar absorptivity can name a table",
          "[radiative][optical_tables]") {
    auto paint = std::make_shared<OpticalMaterial>("paint", 0.6, 0.3);
    REQUIRE(paint->absorptivity_solar_table().empty());
    paint->set_absorptivity_solar_table("alpha_paint");
    paint->set_emissivity_ir_table("eps_paint");
    REQUIRE(paint->absorptivity_solar_table() == "alpha_paint");
    REQUIRE(paint->absorptivity_solar() == 0.3);

    auto plain = std::make_shared<OpticalMaterial>("plain", 0.9, 0.9);
    GeometryModel model("panels");
    ThermalMesh painted;
    painted.set_side1_optical(paint);
    painted.set_side2_optical(plain);
    model.add(std::make_shared<GeometryItem>(
        "panel", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        std::move(painted)));
    const rad::MaterialTable table = model.material_table();
    REQUIRE(table.absorptivity_solar_tables.size() == 2);
    REQUIRE(table.emissivity_ir_tables.size() == 2);
    const int paint_row = table.face_material(0);
    const int plain_row = table.face_material(1);
    REQUIRE(
        table.absorptivity_solar_tables[static_cast<std::size_t>(paint_row)] ==
        "alpha_paint");
    REQUIRE(table.emissivity_ir_tables[static_cast<std::size_t>(paint_row)] ==
            "eps_paint");
    REQUIRE(table.absorptivity_solar_tables[static_cast<std::size_t>(plain_row)]
                .empty());

    paint->set_absorptivity_solar_table("");
    REQUIRE(paint->absorptivity_solar_table().empty());
}

TEST_CASE("optical tables: checks name the table and the row",
          "[radiative][optical_tables]") {
    Parameters parameters;
    add_paint_tables(parameters);
    rad::MaterialTable table = cavity_materials();
    REQUIRE_NOTHROW(rad::check_optical_tables(table, parameters));

    SECTION("a missing table") {
        table.absorptivity_solar_tables[1] = "alpha_missing";
        REQUIRE_THROWS_AS(rad::check_optical_tables(table, parameters),
                          std::invalid_argument);
    }
    SECTION("a list that is neither empty nor one per row") {
        table.absorptivity_solar_tables = {"alpha_paint"};
        REQUIRE_THROWS_AS(rad::check_optical_tables(table, parameters),
                          std::invalid_argument);
        table.absorptivity_solar_tables.clear();
        REQUIRE_NOTHROW(rad::check_optical_tables(table, parameters));
    }
    SECTION("linear or periodic extrapolation") {
        parameters.add_table("alpha_linear",
                             LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                           Eigen::Vector2d(0.2, 0.9),
                                           InterpolationMethod::Linear,
                                           ExtrapolationMethod::Linear));
        parameters.add_table("alpha_periodic",
                             LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                           Eigen::Vector2d(0.5, 0.5),
                                           InterpolationMethod::Linear,
                                           ExtrapolationMethod::Periodic));
        table.absorptivity_solar_tables[0] = "alpha_linear";
        REQUIRE_THROWS_AS(rad::check_optical_tables(table, parameters),
                          std::invalid_argument);
        table.absorptivity_solar_tables[0] = "alpha_periodic";
        REQUIRE_THROWS_AS(rad::check_optical_tables(table, parameters),
                          std::invalid_argument);
    }
    SECTION("a value above 1 or a band that adds up to more than 1") {
        parameters.add_table("alpha_high",
                             LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                           Eigen::Vector2d(0.2, 1.1)));
        table.absorptivity_solar_tables[0] = "alpha_high";
        REQUIRE_THROWS_AS(rad::check_optical_tables(table, parameters),
                          std::invalid_argument);
        // The floor reflects 0.6 specularly: 0.5 more is too much.
        parameters.add_table("alpha_half",
                             LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                           Eigen::Vector2d(0.2, 0.5)));
        table.absorptivity_solar_tables = {"", "alpha_half"};
        REQUIRE_THROWS_AS(rad::check_optical_tables(table, parameters),
                          std::invalid_argument);
        table.absorptivity_solar_tables = {"alpha_half", ""};
        REQUIRE_NOTHROW(rad::check_optical_tables(table, parameters));
    }
}

TEST_CASE("optical tables: a band may add up to exactly 1",
          "[radiative][optical_tables]") {
    // In single precision most of these pairs add up to a little more.
    for (int tenths = 1; tenths < 10; ++tenths) {
        CAPTURE(tenths);
        const double specular = tenths / 10.0;
        rad::MaterialTable table = cavity_materials();
        table.properties(1, 4) = static_cast<float>(specular);
        table.properties(1, 3) = 0.0F;
        table.absorptivity_solar_tables = {"", "alpha_rest"};
        table.emissivity_ir_tables.clear();
        Parameters parameters;
        parameters.add_table(
            "alpha_rest", LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                        Eigen::Vector2d(0.0, 1.0 - specular)));
        REQUIRE_NOTHROW(rad::check_optical_tables(table, parameters));
        const rad::MaterialTable rows = rad::materials_at_temperatures(
            table, std::vector<double>(10, 400.0), parameters);
        REQUIRE_NOTHROW(rad::rescale_absorption(std::vector<double>(10, 0.0),
                                                rows, rows, rad::Band::Solar));
    }
}

TEST_CASE("optical tables: a material table that cannot be read is refused",
          "[radiative][optical_tables]") {
    Parameters parameters;
    add_paint_tables(parameters);
    rad::MaterialTable table = cavity_materials();
    REQUIRE_NOTHROW(rad::check_material_table(table));

    SECTION("a face of a row that does not exist") {
        table.face_material(3) = 2;
    }
    SECTION("a face of a row before the first") { table.face_material(3) = -2; }
    SECTION("a reflectance that is not a number") {
        table.properties(1, 4) = std::numeric_limits<float>::quiet_NaN();
    }
    SECTION("an emissivity that is not a number") {
        table.properties(0, 0) = std::numeric_limits<float>::quiet_NaN();
    }
    SECTION("a negative transmissivity") { table.properties(0, 2) = -0.1F; }
    SECTION("a band that adds up to more than 1") {
        table.properties(1, 3) = 0.5F;
    }
    SECTION("an activity shorter than the faces") {
        table.face_active.conservativeResize(4);
    }
    const std::vector<double> faces(10, 300.0);
    CHECK_THROWS_AS(rad::check_material_table(table), std::invalid_argument);
    CHECK_THROWS_AS(rad::materials_at_temperatures(table, faces, parameters),
                    std::invalid_argument);
    CHECK_THROWS_AS(
        rad::rescale_absorption(faces, table, table, rad::Band::Solar),
        std::invalid_argument);
    if (rad::is_available()) {
        rad::Device device = rad::Device::create();
        const auto model = make_open_box();
        CHECK_THROWS_AS(rad::RadiativeScene(device, model->mesh_parts(), table),
                        std::invalid_argument);
    }
}

TEST_CASE("optical tables: properties of every face at its temperature",
          "[radiative][optical_tables]") {
    Parameters parameters;
    add_paint_tables(parameters);
    const rad::MaterialTable table = cavity_materials();
    std::vector<double> temperatures = cavity_temperatures();
    temperatures[9] = no_node;  // the outer side of wall y1 has no node

    const rad::MaterialTable rows =
        rad::materials_at_temperatures(table, temperatures, parameters);
    REQUIRE(rows.num_materials() == table.num_faces());
    REQUIRE(rows.face_active.cwiseEqual(table.face_active).all());
    for (Eigen::Index face = 0; face < rows.num_faces(); ++face) {
        CAPTURE(face);
        REQUIRE(rows.face_material(face) == face);
        const int material = table.face_material(face);
        const double temperature = temperatures[static_cast<std::size_t>(face)];
        const auto row = rows.properties.row(face);
        const auto numbers = table.properties.row(material);
        if (material == 1 || std::isnan(temperature)) {
            REQUIRE(row.cwiseEqual(numbers).all());
            continue;
        }
        REQUIRE(rows.properties(face, 3) ==
                Catch::Approx(paint_alpha(temperature)).epsilon(1e-6));
        REQUIRE(rows.properties(face, 0) ==
                Catch::Approx(0.8 - (0.4 * (temperature - 200.0) / 200.0))
                    .epsilon(1e-6));
        // Only the tabled columns (0 and 3) move.
        REQUIRE(row.segment(1, 2).cwiseEqual(numbers.segment(1, 2)).all());
        REQUIRE(row.tail(2).cwiseEqual(numbers.tail(2)).all());
        REQUIRE(
            rows.absorptivity_solar_tables[static_cast<std::size_t>(face)] ==
            "alpha_paint");
    }

    // A second call gives the same mapping, so a scene takes it as is.
    const rad::MaterialTable again = rad::materials_at_temperatures(
        table, std::vector<double>(10, 320.0), parameters);
    REQUIRE(again.face_material.cwiseEqual(rows.face_material).all());

    REQUIRE_THROWS_AS(rad::materials_at_temperatures(
                          table, std::vector<double>(9, 300.0), parameters),
                      std::invalid_argument);
}

TEST_CASE("optical tables: rescaled absorption and its bound",
          "[radiative][optical_tables]") {
    Parameters parameters;
    add_paint_tables(parameters);
    const rad::MaterialTable table = cavity_materials();
    const rad::MaterialTable traced = rad::materials_at_temperatures(
        table, std::vector<double>(10, no_node), parameters);
    const std::vector<double> absorbed{0.1, 0.0, 0.3, 0.05, 0.2,
                                       0.0, 0.4, 0.1, 0.25, 0.0};

    SECTION("the absorptances of the trace give the same powers") {
        const rad::RescaledAbsorption same =
            rad::rescale_absorption(absorbed, traced, traced, rad::Band::Solar);
        REQUIRE(as_vector(same.absorbed) == absorbed);
        REQUIRE(same.bound == 0.0);
    }
    SECTION("a constant table at the number changes nothing") {
        Parameters flat;
        flat.add_table("alpha_paint",
                       LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                     Eigen::Vector2d(0.3, 0.3)));
        flat.add_table("eps_paint", LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                                  Eigen::Vector2d(0.6, 0.6)));
        const rad::MaterialTable rows =
            rad::materials_at_temperatures(table, cavity_temperatures(), flat);
        REQUIRE(rows.properties.cwiseEqual(traced.properties).all());
        for (const rad::Band band : {rad::Band::Solar, rad::Band::IR}) {
            const rad::RescaledAbsorption same =
                rad::rescale_absorption(absorbed, traced, rows, band);
            REQUIRE(as_vector(same.absorbed) == absorbed);
            REQUIRE(same.bound == 0.0);
        }
    }
    SECTION("each face scales by its ratio; the bound adds what it misses") {
        const rad::MaterialTable rows = rad::materials_at_temperatures(
            table, cavity_temperatures(), parameters);
        const std::vector<double> temperatures = cavity_temperatures();
        const rad::RescaledAbsorption solar =
            rad::rescale_absorption(absorbed, traced, rows, rad::Band::Solar);
        double bound = 0.0;
        for (std::size_t face = 0; face < absorbed.size(); ++face) {
            CAPTURE(face);
            const auto index = static_cast<Eigen::Index>(face);
            if (face < 2) {
                REQUIRE(solar.absorbed(index) == absorbed[face]);
                continue;
            }
            const auto a0 = static_cast<double>(traced.properties(index, 3));
            const auto a1 = static_cast<double>(rows.properties(index, 3));
            REQUIRE(
                a1 ==
                Catch::Approx(paint_alpha(temperatures[face])).epsilon(1e-6));
            REQUIRE(solar.absorbed(index) == absorbed[face] * (a1 / a0));
            bound += std::abs(a1 - a0) * absorbed[face] / a0;
        }
        REQUIRE(solar.bound == Catch::Approx(bound).epsilon(1e-12));
        REQUIRE(solar.bound > 0.0);

        // The IR band reads the emissivity column.
        const rad::RescaledAbsorption ir =
            rad::rescale_absorption(absorbed, traced, rows, rad::Band::IR);
        REQUIRE(ir.absorbed(2) ==
                absorbed[2] * (static_cast<double>(rows.properties(2, 0)) /
                               static_cast<double>(traced.properties(2, 0))));
    }
    SECTION("refusals and an unknown incident power") {
        rad::MaterialTable rows = traced;
        rows.properties(4, 4) = 0.1F;  // a specular share that moved
        REQUIRE_THROWS_AS(
            rad::rescale_absorption(absorbed, traced, rows, rad::Band::Solar),
            std::invalid_argument);
        REQUIRE_NOTHROW(
            rad::rescale_absorption(absorbed, traced, rows, rad::Band::IR));
        // Absorptances the scene would refuse: above 1, or above 1 with the
        // floor's specular share of 0.6.
        for (const float value : {1.2F, -0.1F}) {
            rows = traced;
            rows.properties(4, 3) = value;
            REQUIRE_THROWS_AS(rad::rescale_absorption(absorbed, traced, rows,
                                                      rad::Band::Solar),
                              std::invalid_argument);
            // The same row refused in the table of the trace.
            const rad::MaterialTable& invalid = rows;
            const rad::MaterialTable& valid = traced;
            REQUIRE_THROWS_AS(rad::rescale_absorption(absorbed, invalid, valid,
                                                      rad::Band::Solar),
                              std::invalid_argument);
        }
        rows = traced;
        rows.properties(0, 3) = 0.5F;
        REQUIRE_THROWS_AS(
            rad::rescale_absorption(absorbed, traced, rows, rad::Band::Solar),
            std::invalid_argument);
        rows.properties(0, 3) = 0.4F;
        REQUIRE_NOTHROW(
            rad::rescale_absorption(absorbed, traced, rows, rad::Band::Solar));
        REQUIRE_THROWS_AS(
            rad::rescale_absorption(std::vector<double>(9, 0.0), traced, traced,
                                    rad::Band::Solar),
            std::invalid_argument);
        std::vector<double> bad = absorbed;
        bad[3] = no_node;
        REQUIRE_THROWS_AS(
            rad::rescale_absorption(bad, traced, traced, rad::Band::Solar),
            std::invalid_argument);

        rad::MaterialTable dark = traced;
        dark.properties(6, 3) = 0.0F;
        rows = traced;
        rows.properties(6, 3) = 0.5F;
        std::vector<double> none = absorbed;
        none[6] = 0.0;
        const rad::RescaledAbsorption unknown =
            rad::rescale_absorption(none, dark, rows, rad::Band::Solar);
        REQUIRE(std::isinf(unknown.bound));
    }
}

namespace {

// The open box traced at the numbers (per-face rows), and at the temperatures
// of cavity_temperatures().
struct CavityTraces {
    rad::MaterialTable table = cavity_materials();
    rad::MaterialTable traced;
    rad::MaterialTable rows;
    rad::SolarResult by_material;
    rad::SolarResult reference;
    rad::SolarResult exact;
};

CavityTraces trace_cavity(const Parameters& parameters) {
    const auto model = make_open_box();
    rad::Device device = rad::Device::create();
    CavityTraces traces;
    traces.traced = rad::materials_at_temperatures(
        traces.table, std::vector<double>(10, no_node), parameters);
    traces.rows = rad::materials_at_temperatures(
        traces.table, cavity_temperatures(), parameters);
    rad::RadiativeScene by_material(device, model->mesh_parts(), traces.table);
    traces.by_material = trace(by_material);
    rad::RadiativeScene scene(device, model->mesh_parts(), traces.traced);
    traces.reference = trace(scene);
    scene.update_materials(traces.rows);
    traces.exact = trace(scene);
    return traces;
}

}  // namespace

TEST_CASE("optical tables: one row per face traces like one per material",
          "[radiative][gpu][solar][optical_tables]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Parameters parameters;
    add_paint_tables(parameters);
    const CavityTraces traces = trace_cavity(parameters);
    REQUIRE(
        traces.reference.direct.cwiseEqual(traces.by_material.direct).all());
    REQUIRE(traces.reference.total.cwiseEqual(traces.by_material.total).all());
}

TEST_CASE("optical tables: a constant table rescales bit for bit",
          "[radiative][gpu][solar][optical_tables]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Parameters flat;
    flat.add_table("alpha_paint", LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                                Eigen::Vector2d(0.3, 0.3)));
    flat.add_table("eps_paint", LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                              Eigen::Vector2d(0.6, 0.6)));
    const CavityTraces traces = trace_cavity(flat);
    REQUIRE(traces.exact.total.cwiseEqual(traces.reference.total).all());
    const rad::RescaledAbsorption rescaled =
        rad::rescale_absorption(as_vector(traces.reference.total),
                                traces.traced, traces.rows, rad::Band::Solar);
    REQUIRE(rescaled.absorbed.cwiseEqual(traces.reference.total).all());
    REQUIRE(rescaled.bound == 0.0);
}

TEST_CASE("optical tables: the ratio carries the direct part exactly",
          "[radiative][gpu][solar][optical_tables]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Parameters parameters;
    add_paint_tables(parameters);
    const CavityTraces traces = trace_cavity(parameters);
    const rad::RescaledAbsorption direct =
        rad::rescale_absorption(as_vector(traces.reference.direct),
                                traces.traced, traces.rows, rad::Band::Solar);
    for (Eigen::Index face = 0; face < traces.exact.direct.size(); ++face) {
        CAPTURE(face);
        REQUIRE(direct.absorbed(face) ==
                Catch::Approx(traces.exact.direct(face))
                    .epsilon(1e-5)
                    .margin(1e-9));
    }
}

TEST_CASE("optical tables: the cavity reflects a good share of the light",
          "[radiative][gpu][solar][optical_tables]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Parameters parameters;
    add_paint_tables(parameters);
    const CavityTraces traces = trace_cavity(parameters);
    REQUIRE(traces.reference.total.sum() >
            traces.reference.direct.sum() * 1.05);
}

TEST_CASE("optical tables: the rescaled total stays within the bound",
          "[radiative][gpu][solar][optical_tables]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Parameters parameters;
    add_paint_tables(parameters);
    const CavityTraces traces = trace_cavity(parameters);
    const rad::RescaledAbsorption total =
        rad::rescale_absorption(as_vector(traces.reference.total),
                                traces.traced, traces.rows, rad::Band::Solar);
    const double rescaled_error =
        (traces.exact.total - total.absorbed).cwiseAbs().sum();
    const double noise =
        6.0 * static_cast<double>(traces.exact.total.size()) *
        (traces.exact.stats.max_stderr + traces.reference.stats.max_stderr);
    CAPTURE(rescaled_error, total.bound, noise);
    REQUIRE(rescaled_error <= total.bound + noise);
}

// Inside a strongly reflecting cavity the plain trace can come out closer
// than the rescaled one where the absorptance changes little: a higher
// absorptance there is offset by less reflected light. Faces that receive
// only sunlight are where the rescaling must act, and exactly.
TEST_CASE("optical tables: faces lit only by the sun rescale exactly",
          "[radiative][gpu][solar][optical_tables]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Parameters parameters;
    add_paint_tables(parameters);
    const CavityTraces traces = trace_cavity(parameters);
    const rad::RescaledAbsorption total =
        rad::rescale_absorption(as_vector(traces.reference.total),
                                traces.traced, traces.rows, rad::Band::Solar);
    int sunlit_only = 0;
    for (Eigen::Index face = 0; face < traces.exact.total.size(); ++face) {
        const double direct = traces.reference.direct(face);
        const bool only_sun =
            direct > 0.0 && traces.reference.total(face) == direct &&
            traces.exact.total(face) == traces.exact.direct(face);
        if (!only_sun || traces.rows.properties(face, 3) ==
                             traces.traced.properties(face, 3)) {
            continue;
        }
        CAPTURE(face);
        ++sunlit_only;
        REQUIRE(
            total.absorbed(face) ==
            Catch::Approx(traces.exact.total(face)).epsilon(1e-5).margin(1e-9));
        REQUIRE(
            std::abs(traces.reference.total(face) - traces.exact.total(face)) >
            0.1 * traces.exact.total(face));
    }
    // The outer sides of the two walls the sun falls on from outside.
    REQUIRE(sunlit_only == 2);
}
// NOLINTEND(readability-function-cognitive-complexity)
