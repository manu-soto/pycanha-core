// NOLINTBEGIN(readability-function-cognitive-complexity)
#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/builder.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

namespace {

using pycanha::LookupTable1D;
using pycanha::ThermalMathematicalModel;
using pycanha::ThermalModel;
using pycanha::conduction::BulkTables;
using pycanha::conduction::ConductivityMean;
using pycanha::conduction::DiagnosticCode;
using pycanha::conduction::TmmBuildOptions;
using pycanha::conduction::TmmBuildReport;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::CoordinateTransformation;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;
using pycanha::solvers::CapacityScheme;

// k(T) [W/(m K)]: 1 at 200 K, 3 at 300 K and above (a kink at 300 K).
LookupTable1D k_table() {
    return {Eigen::Vector3d(200.0, 300.0, 400.0),
            Eigen::Vector3d(1.0, 3.0, 3.0)};
}

// cp(T) [J/(kg K)]: linear, 500 at 200 K, 900 at 400 K.
LookupTable1D cp_table() {
    return {Eigen::Vector2d(200.0, 400.0), Eigen::Vector2d(500.0, 900.0)};
}

// Density 2 kg/m3; conductivity and specific heat from the tables k_t and
// cp_t, their numbers zero.
std::shared_ptr<BulkMaterial> tabled_bulk() {
    auto bulk = std::make_shared<BulkMaterial>("tabled", 2.0, 0.0, 0.0);
    bulk->set_conductivity_table("k_t");
    bulk->set_specific_heat_table("cp_t");
    return bulk;
}

// Side 1 conducts, node numbers start, start + step, ...
ThermalMesh side1_shell(std::vector<double> dir1, std::vector<double> dir2,
                        std::shared_ptr<BulkMaterial> bulk,
                        pycanha::NodeNum start, int step,
                        double thickness = 1.0) {
    ThermalMesh mesh(std::move(dir1), std::move(dir2));
    mesh.set_side1_material(std::move(bulk));
    mesh.set_side1_thick(thickness);
    mesh.set_node1_start(start);
    mesh.set_node1_step(step);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    return mesh;
}

// A 1 m x 1 m plate.
std::shared_ptr<GeometryItem> make_plate(
    const std::string& name, ThermalMesh mesh,
    CoordinateTransformation transform = {}) {
    return std::make_shared<GeometryItem>(
        name, Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        std::move(mesh), std::move(transform));
}

void add_tables(ThermalModel& model) {
    model.parameters().add_table("k_t", k_table());
    model.parameters().add_table("cp_t", cp_table());
}

bool has_code(const TmmBuildReport& report, DiagnosticCode code) {
    return std::ranges::any_of(report.diagnostics, [code](const auto& entry) {
        return entry.code == code;
    });
}

double conductance(ThermalModel& model, int node_1, int node_2) {
    return model.tmm().conductive_couplings().get_coupling_value(node_1,
                                                                 node_2);
}

void set_temperatures(ThermalModel& model,
                      const std::vector<std::pair<int, double>>& values) {
    for (const auto& [node, temperature] : values) {
        model.tmm().nodes().set_T(node, temperature);
    }
    model.formulas().apply_formulas();
}

// A model whose thermal model can be handed to a solver.
struct SolvableModel {
    std::shared_ptr<ThermalMathematicalModel> tmm =
        std::make_shared<ThermalMathematicalModel>("tmm");
    ThermalModel model{"model", tmm,
                       std::make_shared<pycanha::gmm::GeometryModel>("gmm")};
};

// A mass of 2 kg (unit area, unit thickness, density 2) with the specific
// heat `cp` in the table cp_t, heated with 1000 W for 200 s from 250 K in
// steps of `step`: its end temperature.
double heated_mass(const LookupTable1D& cp, BulkTables tables,
                   CapacityScheme scheme, double step) {
    SolvableModel solvable;
    ThermalModel& model = solvable.model;
    model.parameters().add_table("k_t", k_table());
    model.parameters().add_table("cp_t", cp);
    auto bulk = tabled_bulk();
    bulk->set_specific_heat(700.0);
    model.gmm().add(
        make_plate("mass", side1_shell({0.0, 1.0}, {0.0, 1.0}, bulk, 1, 0)));
    TmmBuildOptions options;
    options.initial_temperature = 250.0;
    options.bulk_tables = tables;
    static_cast<void>(model.build_tmm_from_gmm(options));
    model.tmm().nodes().set_qi(1, 1000.0);

    pycanha::solvers::transient::CrankNicolson solver(solvable.tmm);
    pycanha::solvers::Settings settings;
    settings.tolerance = 1e-10;
    settings.max_iterations = 100;
    settings.capacity_scheme = scheme;
    settings.output_name = "bulk_cp_run";
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, 200.0, step, 200.0);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    return model.tmm().nodes().get_T(1);
}

}  // namespace

TEST_CASE("builder: a conductivity table makes in-plane conductances formulas",
          "[conduction][builder][tables]") {
    const auto build = [](BulkTables tables) {
        auto model = std::make_unique<ThermalModel>("plate");
        add_tables(*model);
        auto bulk = tabled_bulk();
        bulk->set_conductivity(0.5);
        // 2 mm thick, split in two along its length.
        model->gmm().add(make_plate(
            "plate",
            side1_shell({0.0, 0.5, 1.0}, {0.0, 1.0}, bulk, 100, 1, 2e-3)));
        TmmBuildOptions options;
        options.initial_temperature = 250.0;
        options.bulk_tables = tables;
        auto report = model->build_tmm_from_gmm(options);
        return std::make_pair(std::move(model), std::move(report));
    };

    // 1 m of shared edge over 0.5 m, 2 mm thick: G0 = 4e-3 m.
    constexpr double g0 = 4e-3;
    const auto [model, report] = build(BulkTables::FORMULAS);
    REQUIRE(report.conductors_created == 1U);
    REQUIRE(report.conductance_formulas == 1U);
    REQUIRE(report.capacity_formulas == 2U);
    REQUIRE_FALSE(has_code(report, DiagnosticCode::ZeroConductivity));
    REQUIRE(conductance(*model, 100, 101) == Catch::Approx(g0 * 2.0));
    // Each node: 2 kg/m3 x 2 mm x 0.5 m2 = 2 g, at cp(250) = 600.
    REQUIRE(model->tmm().nodes().get_C(100) == Catch::Approx(2e-3 * 600.0));
    const auto formula = model->formulas().find("GL(100,101)");
    REQUIRE(formula != nullptr);
    REQUIRE(formula->origin() == pycanha::Origin::conduction_builder);
    REQUIRE(formula->table_dependencies() == std::vector<std::string>{"k_t"});

    // Across the kink: k at the mean temperature, 3.
    set_temperatures(*model, {{100, 200.0}, {101, 400.0}});
    REQUIRE(conductance(*model, 100, 101) == Catch::Approx(g0 * 3.0));
    REQUIRE(model->tmm().nodes().get_C(101) == Catch::Approx(2e-3 * 900.0));

    // NUMBERS: the material's numbers, no formula.
    const auto [numbers, numbers_report] = build(BulkTables::NUMBERS);
    REQUIRE(numbers_report.conductance_formulas == 0U);
    REQUIRE(numbers_report.capacity_formulas == 0U);
    REQUIRE(numbers->formulas().size() == 0U);
    REQUIRE(conductance(*numbers, 100, 101) == Catch::Approx(g0 * 0.5));
}

TEST_CASE("builder: a specific-heat table makes capacities formulas",
          "[conduction][builder][tables]") {
    ThermalModel model("plate");
    add_tables(model);
    model.gmm().add(make_plate(
        "plate", side1_shell({0.0, 1.0}, {0.0, 1.0}, tabled_bulk(), 7, 0)));
    TmmBuildOptions options;
    options.initial_temperature = 300.0;
    const TmmBuildReport report = model.build_tmm_from_gmm(options);
    REQUIRE(report.capacity_formulas == 1U);
    // Mass 2 kg (density 2, unit thickness and area) times cp(300) = 700.
    REQUIRE(model.tmm().nodes().get_C(7) == Catch::Approx(1400.0));
    set_temperatures(model, {{7, 400.0}});
    REQUIRE(model.tmm().nodes().get_C(7) == Catch::Approx(1800.0));
    // Beyond the table its end value holds.
    set_temperatures(model, {{7, 100.0}});
    REQUIRE(model.tmm().nodes().get_C(7) == Catch::Approx(1000.0));
}

TEST_CASE("builder: a capacity set by hand on a tabled node is named",
          "[conduction][builder][tables]") {
    SolvableModel solvable;
    ThermalModel& model = solvable.model;
    add_tables(model);
    model.gmm().add(make_plate("plate", side1_shell({0.0, 0.5, 1.0}, {0.0, 1.0},
                                                    tabled_bulk(), 1, 1)));
    TmmBuildOptions options;
    options.initial_temperature = 300.0;
    static_cast<void>(model.build_tmm_from_gmm(options));
    model.tmm().nodes().set_type(1, pycanha::BOUNDARY_NODE);
    // Its formula overwrites it: the solve says so.
    model.tmm().nodes().set_C(2, 5.0);
    pycanha::solvers::steady::SteadyState solver(solvable.tmm);
    solver.initialize();
    solver.solve();
    const auto& warnings = solver.report().warnings;
    REQUIRE(std::ranges::any_of(warnings, [](const std::string& warning) {
        return warning.contains("C2") && warning.contains("by hand");
    }));
}

TEST_CASE("builder: through the two sides each layer is at its own node",
          "[conduction][builder][tables]") {
    // Side 1: 0.1 m of k_t; side 2: 0.2 m of k = 5. Side 1's node has the
    // lower number, or the higher one.
    const auto build = [](pycanha::NodeNum node_1, pycanha::NodeNum node_2) {
        auto model = std::make_unique<ThermalModel>("through");
        add_tables(*model);
        ThermalMesh mesh;
        auto tabled = std::make_shared<BulkMaterial>("a", 1.0, 0.0, 1.0);
        tabled->set_conductivity_table("k_t");
        mesh.set_side1_material(tabled);
        mesh.set_side2_material(
            std::make_shared<BulkMaterial>("b", 1.0, 5.0, 1.0));
        mesh.set_side1_thick(0.1);
        mesh.set_side2_thick(0.2);
        mesh.set_node1_start(node_1);
        mesh.set_node2_start(node_2);
        model->gmm().add(make_plate("plate", std::move(mesh)));
        TmmBuildOptions options;
        options.initial_temperature = 250.0;
        const TmmBuildReport report = model->build_tmm_from_gmm(options);
        REQUIRE(report.conductors_created == 1U);
        REQUIRE(report.conductance_formulas == 1U);
        return model;
    };
    for (const auto& [node_1, node_2] :
         std::vector<std::pair<int, int>>{{1, 2}, {5, 2}}) {
        INFO("side 1 node " << node_1 << ", side 2 node " << node_2);
        auto model = build(node_1, node_2);
        // A / (t1 / k1(T) + t2 / k2) = 1 / (0.1 / 2 + 0.2 / 5).
        REQUIRE(conductance(*model, node_1, node_2) ==
                Catch::Approx(1.0 / 0.09));
        // Side 1 at its own node's 300 K, not at the mean 350 K, where k
        // would be the same 3; and at 200 K, where the mean would be 300 K.
        set_temperatures(*model, {{node_1, 300.0}, {node_2, 400.0}});
        REQUIRE(conductance(*model, node_1, node_2) ==
                Catch::Approx(1.0 / ((0.1 / 3.0) + 0.04)));
        set_temperatures(*model, {{node_1, 200.0}, {node_2, 400.0}});
        REQUIRE(conductance(*model, node_1, node_2) ==
                Catch::Approx(1.0 / ((0.1 / 1.0) + 0.04)));
    }
}

TEST_CASE("builder: a node of two materials sums their shares",
          "[conduction][builder][tables]") {
    ThermalModel model("dual");
    add_tables(model);
    model.parameters().add_table(
        "cp_u", LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                              Eigen::Vector2d(1000.0, 2000.0)));
    // Both sides carry nodes 1 and 2: side 1, 0.1 m of the tabled material;
    // side 2, 0.2 m of k = 5 (a number) and cp from cp_u, density 1.
    ThermalMesh mesh({0.0, 0.5, 1.0}, {0.0, 1.0});
    mesh.set_side1_material(tabled_bulk());
    auto other = std::make_shared<BulkMaterial>("b", 1.0, 5.0, 0.0);
    other->set_specific_heat_table("cp_u");
    mesh.set_side2_material(other);
    mesh.set_side1_thick(0.1);
    mesh.set_side2_thick(0.2);
    mesh.set_node1_start(1);
    mesh.set_node1_step(1);
    mesh.set_node2_start(1);
    mesh.set_node2_step(1);
    model.gmm().add(make_plate("plate", std::move(mesh)));
    TmmBuildOptions options;
    options.initial_temperature = 300.0;
    const TmmBuildReport report = model.build_tmm_from_gmm(options);
    REQUIRE(report.conductors_created == 1U);
    REQUIRE(report.conductance_formulas == 1U);
    REQUIRE(report.capacity_formulas == 2U);
    // In plane, both sheets: 0.1 / 0.5 * k_t(T) + 0.2 / 0.5 * 5.
    REQUIRE(conductance(model, 1, 2) == Catch::Approx((0.2 * 3.0) + 2.0));
    // Each node: 0.1 kg of cp_t and 0.1 kg of cp_u.
    REQUIRE(model.tmm().nodes().get_C(1) ==
            Catch::Approx((0.1 * 700.0) + (0.1 * 1500.0)));
    set_temperatures(model, {{1, 200.0}, {2, 300.0}});
    REQUIRE(conductance(model, 1, 2) == Catch::Approx((0.2 * 2.0) + 2.0));
    REQUIRE(model.tmm().nodes().get_C(1) ==
            Catch::Approx((0.1 * 500.0) + (0.1 * 1000.0)));
}

TEST_CASE("builder: shares merged across items keep every contribution",
          "[conduction][builder][tables]") {
    ThermalModel model("shared");
    add_tables(model);
    // Plate a (tabled, nodes 2 and 3) and plate b (unit bulk, nodes 1 and
    // 2) share node 2: the parts are merged.
    model.gmm().add(make_plate(
        "plate_a",
        side1_shell({0.0, 0.5, 1.0}, {0.0, 1.0}, tabled_bulk(), 2, 1)));
    model.gmm().add(make_plate(
        "plate_b",
        side1_shell({0.0, 0.5, 1.0}, {0.0, 1.0},
                    std::make_shared<BulkMaterial>("unit", 1.0, 1.0, 1.0), 1,
                    1),
        CoordinateTransformation::from_translation({5.0, 0.0, 0.0})));
    TmmBuildOptions options;
    options.initial_temperature = 200.0;
    // GL(1,2) = 2 (plate b) is dropped. GL(2,3) = 2 * k(T) is 2 at 200 K,
    // below the threshold too, but reaches 6: it stays.
    options.min_conductance = 3.0;
    const TmmBuildReport report = model.build_tmm_from_gmm(options);
    REQUIRE(report.conductors_created == 1U);
    REQUIRE(report.conductance_formulas == 1U);
    REQUIRE(model.formulas().find("GL(1,2)") == nullptr);
    REQUIRE(conductance(model, 2, 3) == Catch::Approx(2.0));
    // Node 2: 0.5 J/K of plate b, plus 1 kg of plate a times cp; node 3:
    // 1 kg times cp; node 1: no formula.
    REQUIRE(report.capacity_formulas == 2U);
    REQUIRE(model.formulas().find("C1") == nullptr);
    REQUIRE(model.tmm().nodes().get_C(2) == Catch::Approx(0.5 + 500.0));

    set_temperatures(model, {{2, 300.0}, {3, 400.0}});
    REQUIRE(conductance(model, 2, 3) == Catch::Approx(2.0 * 3.0));
    REQUIRE(model.tmm().nodes().get_C(1) == Catch::Approx(0.5));
    REQUIRE(model.tmm().nodes().get_C(2) == Catch::Approx(0.5 + 700.0));
    REQUIRE(model.tmm().nodes().get_C(3) == Catch::Approx(900.0));
}

TEST_CASE("builder: a table that cannot be followed is refused",
          "[conduction][builder][tables]") {
    const auto refused = [](const LookupTable1D* table) {
        ThermalModel model("refused");
        model.parameters().add_table("cp_t", cp_table());
        if (table != nullptr) {
            model.parameters().add_table("k_t", *table);
        }
        model.gmm().add(make_plate(
            "plate",
            side1_shell({0.0, 0.5, 1.0}, {0.0, 1.0}, tabled_bulk(), 1, 1)));
        REQUIRE_THROWS_AS(model.build_tmm_from_gmm(), std::invalid_argument);
        // Nothing was written.
        REQUIRE(model.tmm().nodes().get_num_nodes() == 0);
        REQUIRE(model.formulas().size() == 0U);
    };
    refused(nullptr);
    const LookupTable1D linear(Eigen::Vector2d(200.0, 400.0),
                               Eigen::Vector2d(1.0, 3.0),
                               pycanha::InterpolationMethod::Linear,
                               pycanha::ExtrapolationMethod::Linear);
    refused(&linear);
    const LookupTable1D periodic(Eigen::Vector3d(200.0, 300.0, 400.0),
                                 Eigen::Vector3d(1.0, 3.0, 1.0),
                                 pycanha::InterpolationMethod::Linear,
                                 pycanha::ExtrapolationMethod::Periodic);
    refused(&periodic);
    const LookupTable1D negative(Eigen::Vector2d(200.0, 400.0),
                                 Eigen::Vector2d(-1.0, 3.0));
    refused(&negative);
}

TEST_CASE("builder: a capacity with cp(T) keeps the energy balance",
          "[conduction][builder][tables]") {
    // 2 kg, cp linear from 500 J/(kg K) at 200 K to 900 at 400 K, 1000 W
    // for 200 s from 250 K: the energy 2e5 J equals
    // 2 * (500 (T - 250) + (T - 200)^2 - 50^2).
    const double expected =
        200.0 +
        (0.5 * (-500.0 + std::sqrt((500.0 * 500.0) + (4.0 * 127500.0))));
    // C is linear in T over every step: the enthalpy chord is exact.
    REQUIRE(heated_mass(cp_table(), BulkTables::FORMULAS,
                        CapacityScheme::AVERAGE_CAPACITY,
                        10.0) == Catch::Approx(expected).epsilon(1e-9));
    // Averaging the rates stores Q dt (1 + (C1 - C0)^2 / (4 C0 C1)) per
    // step: a few hundredths of a kelvin here.
    const double rate = heated_mass(cp_table(), BulkTables::FORMULAS,
                                    CapacityScheme::AVERAGE_RATE, 10.0);
    REQUIRE(std::abs(rate - expected) > 1e-3);
    REQUIRE(std::abs(rate - expected) < 1.0);
    // With the number (cp = 700 throughout) the end is elsewhere.
    REQUIRE(std::abs(heated_mass(cp_table(), BulkTables::NUMBERS,
                                 CapacityScheme::AVERAGE_CAPACITY, 10.0) -
                     expected) > 1.0);
}

TEST_CASE("builder: a step across a cp breakpoint misses part of the energy",
          "[conduction][builder][tables]") {
    // cp from 500 at 200 K to 900 at 300 K, then 900: from 250 K, 80 kJ
    // bring the 2 kg to 300 K and the other 120 kJ add 66.7 K.
    const LookupTable1D kinked(Eigen::Vector3d(200.0, 300.0, 400.0),
                               Eigen::Vector3d(500.0, 900.0, 900.0));
    const double expected = 300.0 + (120'000.0 / (2.0 * 900.0));
    // Steps of 50 s, about 30 K: the trapezoid of C over the step across
    // 300 K misses up to m * (change of slope) * dT^2 / 8 = 900 J, half a
    // kelvin at 1800 J/K.
    const double coarse = heated_mass(kinked, BulkTables::FORMULAS,
                                      CapacityScheme::AVERAGE_CAPACITY, 50.0);
    REQUIRE(std::abs(coarse - expected) > 1e-3);
    REQUIRE(std::abs(coarse - expected) < 0.6);
    // Finer steps miss less.
    const double fine = heated_mass(kinked, BulkTables::FORMULAS,
                                    CapacityScheme::AVERAGE_CAPACITY, 2.0);
    REQUIRE(std::abs(fine - expected) < std::abs(coarse - expected));
}

TEST_CASE("builder: the integral mean reads the table between the nodes",
          "[conduction][builder][tables]") {
    ThermalModel model("plate");
    add_tables(model);
    model.gmm().add(make_plate("plate", side1_shell({0.0, 0.5, 1.0}, {0.0, 1.0},
                                                    tabled_bulk(), 100, 1)));
    TmmBuildOptions options;
    options.initial_temperature = 250.0;
    options.conductivity_mean = ConductivityMean::INTEGRAL;
    const TmmBuildReport report = model.build_tmm_from_gmm(options);
    REQUIRE(report.conductance_formulas == 1U);
    // G0 = 2 m. Over [200, 400] the mean of k is (100 * 2 + 100 * 3) / 200,
    // where k at the mean temperature is 3.
    set_temperatures(model, {{100, 200.0}, {101, 400.0}});
    REQUIRE(conductance(model, 100, 101) == Catch::Approx(2.0 * 2.5));
    // Both temperatures in one segment: the two means agree.
    set_temperatures(model, {{100, 220.0}, {101, 280.0}});
    REQUIRE(conductance(model, 100, 101) == Catch::Approx(2.0 * 2.0));
}

TEST_CASE(
    "builder: a bar with k(T) is exact at its nodes with the integral "
    "mean",
    "[conduction][builder][tables]") {
    // k(T) with four kinks; U(T) = integral of k from 200 K.
    Eigen::VectorXd x(5);
    x << 200.0, 250.0, 300.0, 350.0, 400.0;
    Eigen::VectorXd y(5);
    y << 1.0, 4.0, 2.0, 5.0, 3.0;
    const auto potential = [&x, &y](double temperature) {
        double sum = 0.0;
        for (Eigen::Index segment = 0; segment + 1 < x.size(); ++segment) {
            const double low = x(segment);
            const double high = std::min(x(segment + 1), temperature);
            if (high <= low) {
                break;
            }
            const double slope =
                (y(segment + 1) - y(segment)) / (x(segment + 1) - x(segment));
            const double at_high = y(segment) + (slope * (high - low));
            sum += 0.5 * (y(segment) + at_high) * (high - low);
        }
        return sum;
    };
    // Ten nodes 0.1 m apart, the two ends held at 200 K and 400 K. In steady
    // conduction U is linear in the position, so node i is at
    // U^-1(U(400) * (i - 1) / 9).
    constexpr int nodes = 10;
    const auto exact = [&](int node) {
        const double target = potential(400.0) * (node - 1) / (nodes - 1);
        double low = 200.0;
        double high = 400.0;
        for (int step = 0; step < 100; ++step) {
            const double middle = 0.5 * (low + high);
            (potential(middle) < target ? low : high) = middle;
        }
        return 0.5 * (low + high);
    };

    const auto solve = [&](ConductivityMean mean) {
        SolvableModel solvable;
        ThermalModel& model = solvable.model;
        model.parameters().add_table("k_t", LookupTable1D(x, y));
        model.parameters().add_table("cp_t", cp_table());
        std::vector<double> cuts;
        for (int cut = 0; cut <= nodes; ++cut) {
            cuts.push_back(cut / static_cast<double>(nodes));
        }
        model.gmm().add(make_plate(
            "bar", side1_shell(cuts, {0.0, 1.0}, tabled_bulk(), 1, 1)));
        TmmBuildOptions options;
        options.initial_temperature = 300.0;
        options.conductivity_mean = mean;
        static_cast<void>(model.build_tmm_from_gmm(options));
        auto& tmm_nodes = model.tmm().nodes();
        tmm_nodes.set_type(1, pycanha::BOUNDARY_NODE);
        tmm_nodes.set_type(nodes, pycanha::BOUNDARY_NODE);
        tmm_nodes.set_T(1, 200.0);
        tmm_nodes.set_T(nodes, 400.0);

        pycanha::solvers::steady::SteadyState solver(solvable.tmm);
        pycanha::solvers::Settings settings;
        settings.tolerance = 1e-10;
        settings.max_iterations = 500;
        solver.set_settings(settings);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        double largest = 0.0;
        for (int node = 2; node < nodes; ++node) {
            largest = std::max(largest,
                               std::abs(tmm_nodes.get_T(node) - exact(node)));
        }
        return largest;
    };

    const double integral = solve(ConductivityMean::INTEGRAL);
    const double arithmetic = solve(ConductivityMean::ARITHMETIC);
    INFO("largest error: " << integral << " K with the integral mean, "
                           << arithmetic << " K with the arithmetic one");
    REQUIRE(integral < 1e-6);
    // The arithmetic mean misses the kinks inside each conductor.
    REQUIRE(arithmetic > 1e-3);
}

TEST_CASE("builder: cost of conductances and capacities that follow tables",
          "[.][benchmark][conduction][builder][tables]") {
    // A plate of n x n face pairs, two sides: side 1 a tabled material
    // (nodes 1 ...), side 2 1 mm of another with its own tables (nodes
    // n^2 + 1 ...), so there are in-plane and through conductors.
    constexpr int divisions = 300;
    const auto run = [](BulkTables tables) {
        SolvableModel solvable;
        ThermalModel& model = solvable.model;
        add_tables(model);
        model.parameters().add_table(
            "k_u", LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                 Eigen::Vector2d(150.0, 120.0)));
        model.parameters().add_table(
            "cp_u", LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                  Eigen::Vector2d(800.0, 1000.0)));
        auto bulk = tabled_bulk();
        bulk->set_conductivity(2.0);
        bulk->set_specific_heat(700.0);
        auto other = std::make_shared<BulkMaterial>("u", 2700.0, 140.0, 900.0);
        other->set_conductivity_table("k_u");
        other->set_specific_heat_table("cp_u");
        std::vector<double> cuts;
        for (int cut = 0; cut <= divisions; ++cut) {
            cuts.push_back(cut / static_cast<double>(divisions));
        }
        ThermalMesh mesh(cuts, cuts);
        mesh.set_side1_material(bulk);
        mesh.set_side2_material(other);
        mesh.set_side1_thick(2e-3);
        mesh.set_side2_thick(1e-3);
        mesh.set_node1_start(1);
        mesh.set_node1_step(1);
        mesh.set_node2_start((divisions * divisions) + 1);
        mesh.set_node2_step(1);
        model.gmm().add(make_plate("plate", std::move(mesh)));
        TmmBuildOptions options;
        options.initial_temperature = 300.0;
        options.bulk_tables = tables;
        const auto start = std::chrono::steady_clock::now();
        const TmmBuildReport report = model.build_tmm_from_gmm(options);
        const double build = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
        auto& nodes = model.tmm().nodes();
        const auto count = static_cast<int>(report.nodes_created);
        for (int node = 1; node <= count; ++node) {
            nodes.set_T(node, 210.0 + std::fmod(61.8 * node, 180.0));
        }
        model.formulas().compile_formulas();
        model.formulas().apply_formulas();
        constexpr int applies = 20;
        const auto apply_start = std::chrono::steady_clock::now();
        for (int apply = 0; apply < applies; ++apply) {
            model.formulas().apply_formulas();
        }
        const double apply = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - apply_start)
                                 .count() /
                             applies;

        nodes.set_type(1, pycanha::BOUNDARY_NODE);
        nodes.set_T(1, 300.0);
        for (int node = 2; node <= count; ++node) {
            nodes.set_qi(node, 1e-3);
        }
        pycanha::solvers::steady::SteadyState solver(solvable.tmm);
        pycanha::solvers::Settings settings;
        settings.tolerance = 1e-6;
        settings.max_iterations = 200;
        solver.set_settings(settings);
        solver.initialize();
        const auto solve_start = std::chrono::steady_clock::now();
        solver.solve();
        const double solve = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - solve_start)
                                 .count();
        REQUIRE(solver.converged());
        WARN(std::string(tables == BulkTables::FORMULAS ? "tables" : "numbers")
             << ": " << report.nodes_created << " nodes, "
             << report.conductors_created << " conductors, "
             << (report.conductance_formulas + report.capacity_formulas)
             << " formulas; build " << build << " s, one formula pass "
             << apply * 1e3 << " ms, steady solve " << solve << " s in "
             << solver.report().iterations << " iterations");
    };
    run(BulkTables::NUMBERS);
    run(BulkTables::FORMULAS);
}

// NOLINTEND(readability-function-cognitive-complexity)
