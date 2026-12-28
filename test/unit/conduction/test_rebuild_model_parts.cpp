#include <Eigen/Core>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/non_geometric_node.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "rebuild_fixtures.hpp"

// A build into a thermal model that is not empty, for what the geometry holds
// beside its meshes: conductors through a thickness, nodes without geometry
// and temperature tables.

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

using pycanha::ExistingValues;
using pycanha::LookupTable1D;
using pycanha::Origin;
using pycanha::RadiativeCouplings;
using pycanha::conduction::TmmBuildOptions;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::NonGeometricNode;
using pycanha::gmm::ThermalMesh;
using pycanha::gmm::ThroughThickness;

using pycanha::test_rebuild::add_nodes;
using pycanha::test_rebuild::plate_mesh;
using pycanha::test_rebuild::PlateModel;
using pycanha::test_rebuild::steady_settings;

// A plate of one cell whose sides carry nodes 1 and 2, with 0.04 W/m2/K and
// `emittance` through its thickness.
[[nodiscard]] ThermalMesh through_mesh(double emittance) {
    ThermalMesh mesh = plate_mesh({0.0, 1.0});
    mesh.set_side2_material(mesh.get_side1_material());
    mesh.set_side2_thick(1.0);
    mesh.set_node2_start(2);
    mesh.set_through_thickness(ThroughThickness::Effective);
    mesh.set_through_conductance(0.04);
    mesh.set_through_emittance(emittance);
    return mesh;
}

[[nodiscard]] RadiativeCouplings& radiative(PlateModel& plate) {
    return plate.tmm->radiative_couplings();
}

// The value at `x` of a table of the parameters.
[[nodiscard]] double table_at(PlateModel& plate, const std::string& name,
                              double x) {
    return plate.tmm->parameters().table(name).lookup_table()(x);
}

// Linear between 200 K and 400 K, held outside.
[[nodiscard]] LookupTable1D table(double y_200, double y_400) {
    return {Eigen::Vector2d(200.0, 400.0), Eigen::Vector2d(y_200, y_400)};
}

[[nodiscard]] NonGeometricNode unit(double capacitance) {
    return {.name = "unit", .node_number = 900, .capacitance = capacitance};
}

// Heat on node 1, and a boundary node of 300 K that only node 2 reaches.
void heat(PlateModel& plate) {
    static_cast<void>(add_nodes(plate.nodes(), 'B', {100}, 300.0));
    plate.gl().add_coupling(2, 100, 1.0);
    plate.nodes().set_qi(1, 10.0);
    plate.nodes().set_T(1, 300.0);
    plate.nodes().set_T(2, 300.0);
}

}  // namespace

TEST_CASE("rebuild parts: the radiative conductor through a thickness follows",
          "[conduction][rebuild][model_parts]") {
    PlateModel plate(through_mesh(0.03));
    static_cast<void>(plate.build());
    REQUIRE(radiative(plate).get_coupling_value(1, 2) == Catch::Approx(0.03));

    const auto report = plate.remesh(through_mesh(0.06));
    REQUIRE(report.existing.in_place);
    REQUIRE(report.radiative_conductors_created == 1U);
    REQUIRE(radiative(plate).get_coupling_value(1, 2) == Catch::Approx(0.06));
    REQUIRE(radiative(plate).source(1, 2) == Origin::conduction_builder);
}

TEST_CASE("rebuild parts: a radiative conductor no longer made is zero",
          "[conduction][rebuild][model_parts]") {
    PlateModel plate(through_mesh(0.03));
    static_cast<void>(plate.build());
    ThermalMesh mesh = through_mesh(0.03);
    mesh.set_through_thickness(ThroughThickness::Bulk);

    const auto report = plate.remesh(std::move(mesh));
    REQUIRE(report.radiative_conductors_created == 0U);
    REQUIRE(radiative(plate).get_coupling_value(1, 2) == 0.0);
    // Thickness 1 of conductivity 1 on each side.
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(0.5));
}

TEST_CASE("rebuild parts: the user's radiative value stays unless replaced",
          "[conduction][rebuild][model_parts]") {
    PlateModel plate(through_mesh(0.03));
    static_cast<void>(plate.build());
    radiative(plate).set_coupling_value(1, 2, 0.5);

    const auto kept = plate.remesh(through_mesh(0.06));
    REQUIRE(kept.existing.user_values_kept == 1U);
    REQUIRE(radiative(plate).get_coupling_value(1, 2) == 0.5);

    TmmBuildOptions options;
    options.existing.values = ExistingValues::replace_all;
    const auto replaced = plate.remesh(through_mesh(0.06), options);
    REQUIRE(replaced.existing.values_replaced == 1U);
    REQUIRE(radiative(plate).get_coupling_value(1, 2) == Catch::Approx(0.06));
}

TEST_CASE("rebuild parts: a solver goes on with the new conductor",
          "[conduction][rebuild][model_parts][solver]") {
    PlateModel plate(through_mesh(0.03));
    static_cast<void>(plate.build());
    heat(plate);
    pycanha::solvers::steady::SteadyState solver(plate.tmm);
    solver.set_settings(steady_settings());
    solver.initialize();
    solver.solve();
    const double before = plate.nodes().get_T(1);

    REQUIRE(plate.remesh(through_mesh(0.06)).existing.in_place);
    REQUIRE(solver.is_initialized());
    solver.solve();
    REQUIRE(solver.converged());
    REQUIRE(plate.nodes().get_T(2) == Catch::Approx(310.0));
    // Twice the emittance carries the same 10 W with a smaller difference.
    REQUIRE(plate.nodes().get_T(1) < before - 1.0);

    PlateModel fresh(through_mesh(0.06));
    static_cast<void>(fresh.build());
    heat(fresh);
    pycanha::solvers::steady::SteadyState other(fresh.tmm);
    other.set_settings(steady_settings());
    other.initialize();
    other.solve();
    REQUIRE(std::abs(plate.nodes().get_T(1) - fresh.nodes().get_T(1)) < 1e-6);
}

TEST_CASE("rebuild parts: a node without geometry follows its definition",
          "[conduction][rebuild][model_parts]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    plate.model->gmm().add_non_geometric_node(unit(7.0));
    static_cast<void>(plate.build());
    plate.nodes().set_T(900, 350.0);

    REQUIRE(plate.model->gmm().remove_non_geometric_node("unit"));
    plate.model->gmm().add_non_geometric_node(unit(9.0));
    const auto changed = plate.build();
    REQUIRE(changed.existing.in_place);
    REQUIRE(changed.non_geometric_nodes == 1U);
    REQUIRE(plate.nodes().get_C(900) == Catch::Approx(9.0));
    REQUIRE(plate.nodes().get_T(900) == 350.0);

    REQUIRE(plate.model->gmm().remove_non_geometric_node("unit"));
    const auto removed = plate.build();
    REQUIRE(removed.existing.nodes_removed == 1U);
    REQUIRE_FALSE(plate.nodes().is_node(900));
    REQUIRE(plate.nodes().get_num_nodes() == 2);
}

TEST_CASE("rebuild parts: a table of the geometry takes its new data",
          "[conduction][rebuild][model_parts]") {
    ThermalMesh mesh = plate_mesh({0.0, 0.5, 1.0});
    auto material = std::make_shared<BulkMaterial>(*mesh.get_side1_material());
    material->set_conductivity_table("k_of_T");
    mesh.set_side1_material(material);
    PlateModel plate(std::move(mesh));
    plate.model->gmm().set_temperature_table("k_of_T", table(2.0, 4.0));
    plate.model->gmm().set_temperature_table("own", table(1.0, 1.0));
    plate.tmm->parameters().add_table("own", table(5.0, 5.0));
    TmmBuildOptions options;
    options.initial_temperature = 300.0;
    static_cast<void>(plate.build(options));
    // Half a unit plate between the nodes: the shape factor is 2.
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(6.0));

    plate.model->gmm().set_temperature_table("k_of_T", table(4.0, 8.0));
    static_cast<void>(plate.build(options));
    REQUIRE(table_at(plate, "k_of_T", 300.0) == Catch::Approx(6.0));
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(12.0));
    // The user's table of the same name stays.
    REQUIRE(table_at(plate, "own", 300.0) == Catch::Approx(5.0));
}

TEST_CASE("rebuild parts: a refused build leaves the tables as they were",
          "[conduction][rebuild][model_parts]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    plate.model->gmm().set_temperature_table("k_of_T", table(2.0, 4.0));
    static_cast<void>(plate.build());
    // A coupling of the user holds node 2, which the coarser mesh loses.
    static_cast<void>(add_nodes(plate.nodes(), 'B', {100}, 300.0));
    plate.gl().add_coupling(2, 100, 1.0);

    plate.model->gmm().set_temperature_table("k_of_T", table(4.0, 8.0));
    plate.model->gmm().set_temperature_table("new", table(1.0, 1.0));
    REQUIRE_THROWS_AS(plate.remesh(plate_mesh({0.0, 1.0})),
                      std::invalid_argument);
    REQUIRE(table_at(plate, "k_of_T", 300.0) == Catch::Approx(3.0));
    REQUIRE_FALSE(plate.tmm->parameters().has_table("new"));
    REQUIRE(plate.nodes().get_num_nodes() == 3);
}

// NOLINTEND(readability-function-cognitive-complexity)
