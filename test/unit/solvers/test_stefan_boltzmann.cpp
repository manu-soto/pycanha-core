#include <Eigen/Core>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <memory>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "solver_test_models.hpp"

namespace {

using pycanha::DataModel;
using pycanha::DataModelAttribute;
using pycanha::DenseTimeSeries;
using pycanha::Index;
using pycanha::Node;
using pycanha::STF_BOLTZ;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Settings;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;
using pycanha::test_models::Model;
namespace models = pycanha::test_models;

// A rounded value of the constant, as some tools use.
constexpr double rounded_sigma = 5.67e-8;
// Above the rounding the linear solves leave, far below the change a wrong
// constant makes.
constexpr double tolerance = 1e-9;

// One diffusive node (1) at 300 K that dissipates `load` [W] and radiates
// to a boundary node (2) at `sink` [K].
constexpr double radiator_start = 300.0;
constexpr double radiator_capacity = 1000.0;
constexpr double radiator_gr = 0.5;
constexpr double radiator_load = 200.0;
constexpr double radiator_sink = 3.0;

Model make_radiator(double load, double sink) {
    auto model = std::make_shared<ThermalMathematicalModel>("radiator");
    Node node(1);
    node.set_T(radiator_start);
    node.set_C(radiator_capacity);
    model->add_node(node);
    Node boundary(2);
    boundary.set_type(pycanha::BOUNDARY_NODE);
    boundary.set_T(sink);
    model->add_node(boundary);
    model->nodes().set_qi(1, load);
    model->add_radiative_coupling(1, 2, radiator_gr);
    return model;
}

// The small radiative model of the solver tests, with every radiative
// coupling times `factor`.
Model make_small_model(double factor) {
    auto model = std::make_shared<ThermalMathematicalModel>("small");
    for (const int num : {10, 15, 20, 25}) {
        Node node(num);
        node.set_T(273.15);
        node.set_C(2.0e5);
        model->add_node(node);
    }
    Node env(99);
    env.set_T(3.15);
    env.set_type(pycanha::BOUNDARY_NODE);
    model->add_node(env);
    model->nodes().set_qi(15, 500.0);

    model->add_conductive_coupling(10, 15, 0.1);
    model->add_conductive_coupling(20, 25, 0.1);
    model->add_radiative_coupling(10, 99, factor * 1.0);
    model->add_radiative_coupling(20, 99, factor * 1.0);
    model->add_radiative_coupling(15, 25, factor * 0.2);
    model->add_radiative_coupling(15, 99, factor * 0.8);
    model->add_radiative_coupling(25, 99, factor * 0.8);
    return model;
}

Settings tight_settings() {
    Settings settings;
    settings.max_iterations = 100;
    settings.tolerance = 1e-10;
    return settings;
}

Eigen::VectorXd solve_steady(const Model& model) {
    SteadyState solver(model);
    solver.set_settings(tight_settings());
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    return models::temperatures(model);
}

// A transient from 0 to `end` [s] in steps of `step` [s]; the temperatures
// and the radiative couplings are stored at the start and at the end.
DataModel solve_transient(const Model& model, double end, double step) {
    Settings settings = tight_settings();
    settings.output_attributes = {DataModelAttribute::T,
                                  DataModelAttribute::KR};
    CrankNicolson solver(model);
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, end, step, end);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    return solver.output_model();
}

// The largest difference between two tables of temperatures [K].
double max_table_difference(const DenseTimeSeries& first,
                            const DenseTimeSeries& second) {
    return (first.values() - second.values()).cwiseAbs().maxCoeff();
}

// The steady temperature of the radiator: load = sigma GR (T^4 - sink^4).
double radiator_steady(double sigma) {
    return std::pow(
        std::pow(radiator_sink, 4) + (radiator_load / (sigma * radiator_gr)),
        0.25);
}

// The radiator without load cooling towards a sink at 0 K:
// C dT/dt = -sigma GR T^4, so T(t) = T0 (1 + 3 sigma GR T0^3 t / C)^(-1/3).
double radiator_cooling(double sigma, double elapsed) {
    return radiator_start * std::pow(1.0 + (3.0 * sigma * radiator_gr *
                                            std::pow(radiator_start, 3) *
                                            elapsed / radiator_capacity),
                                     -1.0 / 3.0);
}

}  // namespace

TEST_CASE("A steady radiator follows the Stefan-Boltzmann constant",
          "[solvers][steady][stefan_boltzmann]") {
    // The check can fail: the two constants are millikelvins apart.
    REQUIRE(std::abs(radiator_steady(rounded_sigma) -
                     radiator_steady(STF_BOLTZ)) > 1e-3);

    const Model unset = make_radiator(radiator_load, radiator_sink);
    REQUIRE(unset->stefan_boltzmann() == STF_BOLTZ);
    REQUIRE(std::abs(solve_steady(unset)(0) - radiator_steady(STF_BOLTZ)) <
            tolerance);

    const Model set = make_radiator(radiator_load, radiator_sink);
    set->set_stefan_boltzmann(rounded_sigma);
    REQUIRE(std::abs(solve_steady(set)(0) - radiator_steady(rounded_sigma)) <
            tolerance);
    // The radiative flow from the sink balances the load with the same
    // constant.
    REQUIRE(std::abs(set->flow_radiative(1, 2) + radiator_load) < 1e-6);
}

TEST_CASE("A cooling radiator follows the Stefan-Boltzmann constant",
          "[solvers][transient][stefan_boltzmann]") {
    constexpr double end = 1000.0;
    // Steps of 0.5 s leave about 1e-5 K of discretisation error.
    constexpr double discretisation = 1e-4;
    // The check can fail: the two constants are millikelvins apart.
    REQUIRE(std::abs(radiator_cooling(rounded_sigma, end) -
                     radiator_cooling(STF_BOLTZ, end)) > 10.0 * discretisation);

    const Model model = make_radiator(0.0, 0.0);
    model->set_stefan_boltzmann(rounded_sigma);
    const DataModel output = solve_transient(model, end, 0.5);
    const double final_temperature = models::temperatures(model)(0);
    REQUIRE(std::abs(final_temperature - radiator_cooling(rounded_sigma, end)) <
            discretisation);

    // The stored couplings give their flows with the same constant.
    REQUIRE(output.stefan_boltzmann() == rounded_sigma);
    REQUIRE(output.flow_radiative(1, 2, end)(0, 1) ==
            Catch::Approx(model->flow_radiative(1, 2)).epsilon(1e-12));
}

TEST_CASE("A constant k sigma acts as every radiative coupling times k",
          "[solvers][stefan_boltzmann]") {
    // k = 2 makes every product exact, so both models have the same matrices
    // and loads; their results differ only by the rounding of the solves.
    constexpr double factor = 2.0;
    const Model set = make_small_model(1.0);
    set->set_stefan_boltzmann(factor * STF_BOLTZ);
    const Model scaled = make_small_model(factor);
    // The check can fail: the default constant gives other temperatures.
    const Model unset = make_small_model(1.0);

    REQUIRE(set->flow_radiative(15, 99) == scaled->flow_radiative(15, 99));
    REQUIRE(set->flow_radiative(std::vector<Index>{10, 15},
                                std::vector<Index>{25, 99}) ==
            scaled->flow_radiative(std::vector<Index>{10, 15},
                                   std::vector<Index>{25, 99}));

    SECTION("steady state") {
        const Eigen::VectorXd expected = solve_steady(scaled);
        REQUIRE(models::max_difference(solve_steady(set), expected) <
                tolerance);
        REQUIRE(models::max_difference(solve_steady(unset), expected) > 1.0);
    }

    SECTION("transient") {
        constexpr double end = 100000.0;
        const DataModel expected = solve_transient(scaled, end, 1000.0);
        const DataModel actual = solve_transient(set, end, 1000.0);
        const DataModel other = solve_transient(unset, end, 1000.0);
        REQUIRE(max_table_difference(actual.T(), expected.T()) < tolerance);
        REQUIRE(max_table_difference(other.T(), expected.T()) > 1.0);

        REQUIRE(actual.stefan_boltzmann() == factor * STF_BOLTZ);
        REQUIRE(expected.stefan_boltzmann() == STF_BOLTZ);
        const std::vector<Index> side{15};
        const std::vector<Index> others{25, 99};
        REQUIRE(actual.flow_radiative(side, others, end)(0, 1) ==
                Catch::Approx(expected.flow_radiative(side, others, end)(0, 1))
                    .epsilon(1e-12));
    }
}

TEST_CASE("The constant is read at every solve and leaves no trace",
          "[solvers][stefan_boltzmann]") {
    // An initialised solver sees a new constant at its next solve(); set
    // back to the default it gives the default results bit for bit.
    constexpr double start = 273.15;

    SECTION("steady state") {
        const Model model = make_small_model(1.0);
        SteadyState solver(model);
        solver.set_settings(tight_settings());
        solver.initialize();
        solver.solve();
        const Eigen::VectorXd untouched = models::temperatures(model);

        model->set_stefan_boltzmann(2.0 * STF_BOLTZ);
        models::reset_temperatures(model, start);
        solver.solve();
        REQUIRE(solver.converged());
        REQUIRE(models::max_difference(models::temperatures(model), untouched) >
                1.0);

        model->set_stefan_boltzmann(STF_BOLTZ);
        models::reset_temperatures(model, start);
        solver.solve();
        REQUIRE((models::temperatures(model) == untouched));
    }

    SECTION("transient") {
        const Model model = make_small_model(1.0);
        CrankNicolson solver(model);
        // Direct solves: on reused factors each solve() is within the
        // tolerance by a path that MKL's iteration on old factors decides,
        // so only direct solves can be compared bit for bit.
        Settings settings = tight_settings();
        settings.reuse_factors = false;
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 20000.0, 1000.0, 10000.0);
        solver.initialize();
        solver.solve();
        const Eigen::VectorXd untouched = models::temperatures(model);
        REQUIRE(solver.output_model().stefan_boltzmann() == STF_BOLTZ);

        model->set_stefan_boltzmann(2.0 * STF_BOLTZ);
        models::reset_temperatures(model, start);
        solver.solve();
        REQUIRE(solver.converged());
        REQUIRE(models::max_difference(models::temperatures(model), untouched) >
                1.0);
        REQUIRE(solver.output_model().stefan_boltzmann() == 2.0 * STF_BOLTZ);

        model->set_stefan_boltzmann(STF_BOLTZ);
        models::reset_temperatures(model, start);
        solver.solve();
        REQUIRE((models::temperatures(model) == untouched));
        REQUIRE(solver.output_model().stefan_boltzmann() == STF_BOLTZ);
    }
}
