// NOLINTBEGIN(readability-function-cognitive-complexity)
// Sensitivities of models whose formulas read the temperatures: couplings,
// loads, capacities and boundary temperatures that follow them, checked
// against central differences of solves.

#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula_derivatives.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/jacobian_propagation.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/dense_matrix_time_series.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "solver_test_models.hpp"

namespace {

using pycanha::solvers::Backend;
using pycanha::solvers::CapacityScheme;
using pycanha::solvers::Factorization;
using pycanha::solvers::Settings;
using pycanha::solvers::Storage;
using pycanha::solvers::sensitivity::JacobianPropagation;
using pycanha::solvers::steady::SteadyState;
using pycanha::test_models::Model;
namespace models = pycanha::test_models;

struct Parameter {
    std::string name;
    double value;
};

void add_parameters(const Model& model,
                    const std::vector<Parameter>& parameters) {
    for (const auto& parameter : parameters) {
        model->parameters().add_parameter(parameter.name, parameter.value);
        model->formulas().parameters_with_derivatives().add_parameter(
            parameter.name);
    }
}

// The largest difference of a column from its reference, relative to the
// reference column's largest entry.
double max_relative_difference(const Eigen::MatrixXd& value,
                               const Eigen::MatrixXd& reference) {
    double worst = 0.0;
    for (Eigen::Index column = 0; column < reference.cols(); ++column) {
        const double scale =
            std::max(reference.col(column).cwiseAbs().maxCoeff(), 1e-300);
        worst = std::max(
            worst,
            (value.col(column) - reference.col(column)).cwiseAbs().maxCoeff() /
                scale);
    }
    return worst;
}

// ---------------------------------------------------------------- steady

// The small radiative model with formulas of the temperatures on every kind
// of target: a conductance from a conductivity table, a heater that follows
// its node, a radiative coupling, a load read by another formula, a boundary
// temperature read by a formula, and a one-way coupling.
std::vector<Parameter> steady_parameters() {
    return {{.name = "a", .value = 0.1},     {.name = "h", .value = 1.0},
            {.name = "emis", .value = 0.8},  {.name = "tb", .value = 150.0},
            {.name = "flow", .value = 0.05}, {.name = "q", .value = 500.0}};
}

Model make_steady_model() {
    auto model = models::make_small_radiative_model();
    model->add_one_way_coupling(10, 25, 0.05);
    add_parameters(model, steady_parameters());
    Eigen::VectorXd kelvin(4);
    kelvin << 100.0, 200.0, 300.0, 400.0;
    Eigen::VectorXd conductivity(4);
    conductivity << 0.8, 1.0, 1.3, 1.5;
    model->parameters().add_table("k_tab",
                                  pycanha::LookupTable1D(kelvin, conductivity));
    auto& formulas = model->formulas();
    formulas.add_formula("GL(10,15)", "a * k_tab((T10 + T15) / 2)");
    formulas.add_formula("QI20", "h * (320 - T20)");
    formulas.add_formula("GR(15,99)", "emis * (1 + 0.001 * (T15 - 273))");
    // Reads the target of the formula before it, and the temperature
    // through it.
    formulas.add_formula("QI25", "0.25 * QI20 + 5");
    formulas.add_formula("T99", "tb");
    formulas.add_formula("QI10", "0.02 * T99 * (1 + 0.001 * T10)");
    formulas.add_formula("GF(10,25)", "flow * (1 + 0.002 * (T10 - 273))");
    formulas.add_formula("QI15", "q");
    formulas.apply_formulas();
    return model;
}

void configure_steady(SteadyState& solver, Settings settings) {
    settings.max_iterations = 400;
    settings.tolerance = 1e-11;
    solver.set_settings(settings);
}

void solve_steady(SteadyState& solver, const Model& model) {
    models::reset_temperatures(model, 250.0);
    solver.solve();
    REQUIRE(solver.converged());
}

Eigen::VectorXd diffusive_temperatures(const Model& model) {
    return models::temperatures(model).head(
        model->nodes().get_num_diff_nodes());
}

// Central differences of the steady diffusive temperatures.
Eigen::MatrixXd steady_differences(const Model& model,
                                   const std::vector<Parameter>& parameters) {
    SteadyState solver(model);
    configure_steady(solver, {});
    solver.initialize();
    const auto nd = model->nodes().get_num_diff_nodes();
    Eigen::MatrixXd differences(nd, pycanha::to_idx(parameters.size()));
    for (std::size_t column = 0; column < parameters.size(); ++column) {
        const auto& parameter = parameters[column];
        const double step = 1e-4 * parameter.value;
        model->parameters().set_parameter(parameter.name,
                                          parameter.value + step);
        solve_steady(solver, model);
        const Eigen::VectorXd upper = diffusive_temperatures(model);
        model->parameters().set_parameter(parameter.name,
                                          parameter.value - step);
        solve_steady(solver, model);
        const Eigen::VectorXd lower = diffusive_temperatures(model);
        model->parameters().set_parameter(parameter.name, parameter.value);
        differences.col(pycanha::to_idx(column)) =
            (upper - lower) / (2.0 * step);
    }
    return differences;
}

struct Configuration {
    std::string name;
    Settings settings;
};

std::vector<Configuration> configurations(bool radiation) {
    std::vector<Configuration> list;
    const auto add = [&list](std::string name, Storage storage, Backend backend,
                             std::optional<Factorization> factorization,
                             bool reuse) {
        Settings settings;
        settings.storage = storage;
        settings.backend = backend;
        settings.factorization = factorization;
        if (reuse) {
            settings.reuse_factors = true;
        }
        list.push_back({.name = std::move(name), .settings = settings});
    };
    add("sparse Eigen", Storage::SPARSE, Backend::EIGEN, std::nullopt, false);
    add("dense Eigen", Storage::DENSE, Backend::EIGEN, std::nullopt, false);
    if (!radiation) {
        add("sparse Eigen Cholesky", Storage::SPARSE, Backend::EIGEN,
            Factorization::CHOLESKY, false);
    }
    if (pycanha::MKL_ENABLED) {
        add("PARDISO", Storage::SPARSE, Backend::PARDISO, std::nullopt, false);
        add("PARDISO reuse", Storage::SPARSE, Backend::PARDISO, std::nullopt,
            true);
        add("LAPACK", Storage::DENSE, Backend::LAPACK, std::nullopt, false);
        add("LAPACK reuse", Storage::DENSE, Backend::LAPACK, std::nullopt,
            true);
    }
    return list;
}

// The jacobian of `model` with each configuration, the worst relative
// difference from `reference`.
double worst_steady_difference(const Model& model,
                               const Eigen::MatrixXd& reference,
                               bool radiation) {
    double worst = 0.0;
    for (const auto& configuration : configurations(radiation)) {
        SteadyState solver(model);
        configure_steady(solver, configuration.settings);
        solver.initialize();
        solve_steady(solver, model);
        const Eigen::MatrixXd jacobian = solver.jacobian();
        const double difference = max_relative_difference(jacobian, reference);
        UNSCOPED_INFO(configuration.name << ": " << difference);
        worst = std::max(worst, difference);
    }
    return worst;
}

// A conductive chain between two boundary nodes, symmetric (Cholesky), with
// conductances and a load that follow the temperatures.
std::vector<Parameter> chain_parameters() {
    return {{.name = "g", .value = 0.5}, {.name = "q", .value = 10.0}};
}

Model make_chain_model() {
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("chain");
    for (int number = 1; number <= 5; ++number) {
        pycanha::Node node(number);
        node.set_T(300.0);
        node.set_C(100.0);
        model->add_node(node);
    }
    for (const auto& [number, temperature] :
         {std::pair{100, 280.0}, std::pair{101, 320.0}}) {
        pycanha::Node node(number);
        node.set_T(temperature);
        node.set_type(pycanha::BOUNDARY_NODE);
        model->add_node(node);
    }
    model->add_conductive_coupling(100, 1, 1.0);
    model->add_conductive_coupling(5, 101, 1.0);
    add_parameters(model, chain_parameters());
    for (int number = 1; number < 5; ++number) {
        model->add_conductive_coupling(number, number + 1, 0.5);
        model->formulas().add_formula(
            std::format("GL({},{})", number, number + 1),
            std::format("g * (1 + 0.004 * (T{} + T{} - 600))", number,
                        number + 1));
    }
    model->formulas().add_formula("QI3", "q * (1 + 0.002 * T3)");
    model->formulas().apply_formulas();
    return model;
}

// --------------------------------------------------------------- transient

std::vector<Parameter> transient_parameters() {
    return {{.name = "cap", .value = 500.0}, {.name = "g", .value = 0.5},
            {.name = "r", .value = 0.2},     {.name = "h", .value = 0.3},
            {.name = "q", .value = 4.0},     {.name = "w", .value = 0.05}};
}

// Three diffusive nodes and a boundary node: a capacity, a conductance, a
// radiative coupling, a heater and a flow from the boundary node that follow
// the temperatures, and a load of the time.
Model make_transient_model() {
    auto model =
        std::make_shared<pycanha::ThermalMathematicalModel>("transient");
    for (const auto& [number, capacity] :
         {std::pair{1, 500.0}, std::pair{2, 400.0}, std::pair{3, 300.0}}) {
        pycanha::Node node(number);
        node.set_T(300.0);
        node.set_C(capacity);
        model->add_node(node);
    }
    pycanha::Node boundary(99);
    boundary.set_T(250.0);
    boundary.set_type(pycanha::BOUNDARY_NODE);
    model->add_node(boundary);
    model->add_conductive_coupling(1, 2, 0.5);
    model->add_conductive_coupling(2, 3, 0.4);
    model->add_conductive_coupling(3, 99, 0.3);
    model->add_radiative_coupling(1, 99, 0.2);
    model->add_one_way_coupling(99, 3, 0.05);
    model->nodes().set_qi(2, 0.0);
    model->nodes().set_qi(3, 0.0);
    add_parameters(model, transient_parameters());
    auto& formulas = model->formulas();
    formulas.add_formula("C1", "cap * (1 + 0.002 * (T1 - 300))");
    formulas.add_formula("GL(1,2)", "g * (1 + 0.003 * (T1 + T2 - 600))");
    formulas.add_formula("GR(1,99)", "r * (1 + 0.001 * (T1 - 300))");
    formulas.add_formula("QI2", "h * (310 - T2) + 5");
    formulas.add_formula("QI3", "q * (1 + 0.5 * sin(time / 50))");
    formulas.add_formula("GF(99,3)", "w * (1 + 0.001 * (T3 - 300))");
    formulas.apply_formulas();
    return model;
}

constexpr double transient_end = 300.0;
constexpr double transient_step = 2.0;
constexpr double transient_output = 30.0;

struct TransientRun {
    // Outputs x diffusive nodes, stacked: one row per output time and node.
    Eigen::VectorXd temperatures;
    // One row per output time and node, one column per parameter.
    Eigen::MatrixXd jacobian;
};

TransientRun run_transient(JacobianPropagation& solver, const Model& model) {
    models::reset_temperatures(model, 300.0);
    solver.solve();
    const auto& output =
        model->thermal_data().models().get_model("jacobian_propagation");
    const auto& temperature = output.T();
    const auto& jacobian = output.jacobian();
    const auto nd = model->nodes().get_num_diff_nodes();
    const auto outputs = jacobian.num_timesteps();
    TransientRun run{
        .temperatures = Eigen::VectorXd(outputs * nd),
        .jacobian = Eigen::MatrixXd(outputs * nd, jacobian.at(0).cols())};
    for (Eigen::Index row = 0; row < outputs; ++row) {
        run.temperatures.segment(row * nd, nd) =
            temperature.values().row(row).head(nd).transpose();
        run.jacobian.middleRows(row * nd, nd) = jacobian.at(row);
    }
    return run;
}

void configure_propagation(JacobianPropagation& solver, CapacityScheme scheme) {
    Settings settings;
    settings.max_iterations = 200;
    settings.tolerance = 1e-11;
    settings.threads = 1;
    settings.capacity_scheme = scheme;
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, transient_end, transient_step,
                               transient_output);
}

// The worst relative difference of the propagated derivatives from central
// differences of the same transient.
double worst_transient_difference(const Model& model,
                                  const std::vector<Parameter>& parameters,
                                  CapacityScheme scheme) {
    JacobianPropagation solver(model);
    configure_propagation(solver, scheme);
    solver.initialize();
    const TransientRun base = run_transient(solver, model);
    Eigen::MatrixXd differences(base.jacobian.rows(), base.jacobian.cols());
    for (std::size_t column = 0; column < parameters.size(); ++column) {
        const auto& parameter = parameters[column];
        const double step = 1e-4 * parameter.value;
        model->parameters().set_parameter(parameter.name,
                                          parameter.value + step);
        const Eigen::VectorXd upper = run_transient(solver, model).temperatures;
        model->parameters().set_parameter(parameter.name,
                                          parameter.value - step);
        const Eigen::VectorXd lower = run_transient(solver, model).temperatures;
        model->parameters().set_parameter(parameter.name, parameter.value);
        differences.col(pycanha::to_idx(column)) =
            (upper - lower) / (2.0 * step);
    }
    CAPTURE(base.jacobian, differences);
    return max_relative_difference(base.jacobian, differences);
}

}  // namespace

TEST_CASE("Formula derivatives follow the order of what formulas read",
          "[formulas][derivatives]") {
    using Kind = pycanha::FormulaDerivatives::Input::Kind;
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("order");
    for (int number = 1; number <= 4; ++number) {
        pycanha::Node node(number);
        node.set_T(10.0);
        model->add_node(node);
    }
    model->parameters().add_parameter("k", 3.0);
    // QI2 reads the target of QI1, added after it.
    model->formulas().add_formula("QI2", "2 * QI1");
    model->formulas().add_formula("QI1", "k * T1");
    model->formulas().apply_formulas();

    const std::vector<std::string> selected{"k"};
    auto derivatives = model->formulas().compile_derivatives(selected);
    derivatives.evaluate();
    const auto items = derivatives.items();
    REQUIRE(items.size() == 2);
    REQUIRE(items[0].target.type() == pycanha::EntityType::qi);
    REQUIRE(items[0].target.node_1() == 1);
    REQUIRE(items[0].count == 2);
    REQUIRE(items[1].count == 1);
    REQUIRE(derivatives.reads_temperatures());
    // d(k T1)/dk = T1, d(k T1)/dT1 = k, d(2 QI1)/dQI1 = 2.
    double by_parameter = 0.0;
    double by_temperature = 0.0;
    for (std::uint32_t input = 0; input < 2; ++input) {
        if (derivatives.inputs()[input].kind == Kind::PARAMETER) {
            by_parameter = derivatives.values()[input];
        } else {
            by_temperature = derivatives.values()[input];
        }
    }
    REQUIRE(by_parameter == Catch::Approx(10.0));
    REQUIRE(by_temperature == Catch::Approx(3.0));
    REQUIRE(derivatives.inputs()[2].kind == Kind::FORMULA);
    REQUIRE(derivatives.inputs()[2].index == 0U);
    REQUIRE(derivatives.values()[2] == Catch::Approx(2.0));

    // Formulas that read each other's targets have no order.
    model->formulas().add_formula("QI3", "QI4 + T1");
    model->formulas().add_formula("QI4", "0.5 * QI3");
    REQUIRE_THROWS_AS(model->formulas().compile_derivatives(selected),
                      std::invalid_argument);
}

TEST_CASE("SteadyState jacobian follows formulas of the temperatures",
          "[solver][steady][jacobian][derivatives]") {
    const auto model = make_steady_model();
    const Eigen::MatrixXd reference =
        steady_differences(model, steady_parameters());
    CAPTURE(reference);
    REQUIRE(worst_steady_difference(model, reference, /*radiation=*/true) <
            1e-6);
}

TEST_CASE("SteadyState linear response follows formulas of the temperatures",
          "[solver][steady][jacobian][derivatives]") {
    // QI15 = q: the response to heat at node 15 is the derivative with
    // respect to q, heater and conductances following the temperatures.
    const auto model = make_steady_model();
    SteadyState solver(model);
    configure_steady(solver, {});
    solver.initialize();
    solve_steady(solver, model);
    const Eigen::MatrixXd jacobian = solver.jacobian();
    const auto nd = model->nodes().get_num_diff_nodes();
    const auto node = model->nodes().get_idx_from_node_num(15);
    REQUIRE(node.has_value());
    Eigen::MatrixXd heat = Eigen::MatrixXd::Zero(nd, 1);
    heat(node.value_or(0), 0) = 1.0;
    const Eigen::MatrixXd response = solver.linear_response(heat);
    const Eigen::MatrixXd column = jacobian.rightCols(1);
    CAPTURE(response, column);
    REQUIRE(max_relative_difference(response, column) < 1e-9);
}

TEST_CASE("SteadyState jacobian follows the temperatures on Cholesky factors",
          "[solver][steady][jacobian][derivatives]") {
    const auto model = make_chain_model();
    const Eigen::MatrixXd reference =
        steady_differences(model, chain_parameters());
    CAPTURE(reference);
    REQUIRE(worst_steady_difference(model, reference, /*radiation=*/false) <
            1e-6);
}

TEST_CASE("JacobianPropagation follows formulas of the temperatures",
          "[solver][transient][jacobian][derivatives]") {
    const auto scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                 CapacityScheme::AVERAGE_CAPACITY);
    CAPTURE(static_cast<int>(scheme));
    REQUIRE(worst_transient_difference(make_transient_model(),
                                       transient_parameters(), scheme) < 1e-5);
}

TEST_CASE("JacobianPropagation follows a conductance that jumps",
          "[solver][transient][jacobian][derivatives]") {
    // The factors kept from the steps before are useless at the jump, up and
    // down by a factor of 2000.
    const auto model = make_transient_model();
    REQUIRE(model->formulas().remove_formula("GL(1,2)"));
    Eigen::VectorXd seconds(3);
    seconds << 0.0, 100.0, 200.0;
    Eigen::VectorXd factor(3);
    factor << 1.0, 2000.0, 1.0;
    model->parameters().add_table(
        "contact",
        pycanha::LookupTable1D(seconds, factor,
                               pycanha::InterpolationMethod::NearestLower),
        "time");
    model->formulas().add_formula(
        "GL(1,2)", "g * contact * (1 + 0.003 * (T1 + T2 - 600))");
    REQUIRE(worst_transient_difference(model, transient_parameters(),
                                       CapacityScheme::AVERAGE_CAPACITY) <
            1e-5);
}

TEST_CASE("JacobianPropagation keeps its factors from step to step",
          "[solver][transient][jacobian][derivatives]") {
    // A plate under a load that swings slowly: the matrix moves a little at
    // every iteration, and the factors of one matrix serve several steps.
    const auto model = models::make_plate(20, /*radiation=*/true);
    add_parameters(model, {{.name = "q", .value = 2.0}});
    model->formulas().add_formula(
        "QI210", "q * (1 + 0.5 * sin(time / 20) + 0.001 * (T210 - 250))");
    model->formulas().apply_formulas();
    JacobianPropagation solver(model);
    solver.set_simulation_time(0.0, 40.0, 1.0, 10.0);
    solver.initialize();
    solver.solve();
    const auto& report = solver.report();
    CAPTURE(report.factorizations, report.solves);
    REQUIRE(report.solves >= 40);
    REQUIRE(report.factorizations < 40);
}
// NOLINTEND(readability-function-cognitive-complexity)
