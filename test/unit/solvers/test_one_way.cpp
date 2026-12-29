#include <Eigen/Core>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/jacobian_propagation.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/dense_matrix_time_series.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "solver_test_models.hpp"

namespace {

using pycanha::Node;
using pycanha::solvers::Backend;
using pycanha::solvers::Factorization;
using pycanha::solvers::Settings;
using pycanha::solvers::Storage;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;
namespace models = pycanha::test_models;

constexpr int inlet = 100;
constexpr int wall = 200;
constexpr double inlet_temperature = 350.0;
constexpr double wall_temperature = 280.0;
// G = mass flow x specific heat [W/K] and the film conductance to the wall.
constexpr double flow = 2.0;
constexpr double film = 0.5;
constexpr double tight = 1.0e-9;

struct Config {
    std::string name;
    Settings settings;
};

Config config(std::string name, Storage storage, Backend backend,
              std::optional<Factorization> factorization = std::nullopt,
              bool reuse = false) {
    Config made{.name = std::move(name), .settings = {}};
    made.settings.storage = storage;
    made.settings.backend = backend;
    made.settings.factorization = factorization;
    made.settings.reuse_factors = reuse;
    made.settings.max_iterations = 50;
    made.settings.tolerance = 1.0e-10;
    return made;
}

// Every configuration of this build for an unsymmetric matrix, each also
// with fixed_couplings. AUTO has to choose LU.
std::vector<Config> configs() {
    std::vector<Config> list = {
        config("EIGEN LU", Storage::SPARSE, Backend::EIGEN, Factorization::LU),
        config("DENSE EIGEN", Storage::DENSE, Backend::EIGEN)};
    if (pycanha::MKL_ENABLED) {
        list.push_back(config("PARDISO", Storage::SPARSE, Backend::PARDISO));
        list.push_back(config("PARDISO reuse", Storage::SPARSE,
                              Backend::PARDISO, std::nullopt,
                              /*reuse=*/true));
        list.push_back(config("DENSE LAPACK", Storage::DENSE, Backend::LAPACK));
        list.push_back(config("DENSE LAPACK reuse", Storage::DENSE,
                              Backend::LAPACK, std::nullopt, /*reuse=*/true));
    }
    if (pycanha::solvers::accelerate_available()) {
        list.push_back(
            config("ACCELERATE", Storage::SPARSE, Backend::ACCELERATE));
    }
    const std::size_t varying = list.size();
    for (std::size_t k = 0; k < varying; ++k) {
        Config fixed = list[k];
        fixed.name += ", fixed couplings";
        fixed.settings.fixed_couplings = true;
        list.push_back(std::move(fixed));
    }
    return list;
}

void add_boundary(const models::Model& model, int num, double kelvin) {
    Node node(num);
    node.set_type(pycanha::BOUNDARY_NODE);
    node.set_T(kelvin);
    model->add_node(node);
}

// Diffusive nodes 1..n in a row: a flow enters node 1 from the inlet
// boundary node and goes on from node i to node i + 1; every node is
// conductively coupled to the wall.
models::Model make_chain(int n, double capacity) {
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("chain");
    for (int num = 1; num <= n; ++num) {
        Node node(num);
        node.set_T(wall_temperature);
        node.set_C(capacity);
        model->add_node(node);
    }
    add_boundary(model, inlet, inlet_temperature);
    add_boundary(model, wall, wall_temperature);
    for (int num = 1; num <= n; ++num) {
        model->add_conductive_coupling(num, wall, film);
        model->add_one_way_coupling(num == 1 ? inlet : num - 1, num, flow);
    }
    return model;
}

// Steady state of node i of the chain: each node keeps the fraction
// r = G / (G + h) of the excess temperature of the node upstream.
double chain_temperature(int node) {
    const double ratio = flow / (flow + film);
    return wall_temperature +
           (std::pow(ratio, node) * (inlet_temperature - wall_temperature));
}

void solve_steady(const models::Model& model, const Settings& settings) {
    SteadyState solver(model);
    solver.set_settings(settings);
    solver.initialize();
    REQUIRE_FALSE(solver.uses_cholesky());
    solver.solve();
    REQUIRE(solver.converged());
}

double temperature(const models::Model& model, int node) {
    return model->nodes().get_T(node);
}

// Net heat into a diffusive node from its loads and every coupling; zero
// in a steady state.
double balance(const models::Model& model, int node,
               const std::vector<int>& others) {
    double heat = model->nodes().get_qi(node);
    for (const int other : others) {
        heat += model->flow_conductive(node, other);
        heat += model->flow_radiative(node, other);
        heat += model->flow_one_way(other, node);
    }
    return heat;
}

}  // namespace

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

TEST_CASE("A one-way coupling heats its downstream node only",
          "[solver][steady][one_way]") {
    const auto made = GENERATE(from_range(configs()));
    INFO(made.name);
    // Node 1 is heated and cooled by the wall; the flow from 1 into 2 does
    // not cool node 1.
    constexpr double load = 10.0;
    constexpr double film_2 = 0.25;
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("two");
    for (const int num : {1, 2}) {
        Node node(num);
        node.set_T(300.0);
        model->add_node(node);
    }
    add_boundary(model, wall, wall_temperature);
    model->nodes().set_qi(1, load);
    model->add_conductive_coupling(1, wall, film);
    model->add_conductive_coupling(2, wall, film_2);
    model->add_one_way_coupling(1, 2, flow);

    solve_steady(model, made.settings);
    const double upstream = wall_temperature + (load / film);
    const double downstream =
        ((flow * upstream) + (film_2 * wall_temperature)) / (flow + film_2);
    REQUIRE(temperature(model, 1) == Catch::Approx(upstream).margin(tight));
    REQUIRE(temperature(model, 2) == Catch::Approx(downstream).margin(tight));

    // The heat is advected: the one-way flow, not a conductive one, closes
    // the balance of node 2, and node 1 balances without it.
    REQUIRE(model->flow_conductive(1, 2) == 0.0);
    REQUIRE(model->flow_one_way(1, 2) ==
            Catch::Approx(flow * (upstream - downstream)));
    REQUIRE(model->flow_one_way(2, 1) == 0.0);
    REQUIRE(balance(model, 1, {wall}) == Catch::Approx(0.0).margin(1e-8));
    REQUIRE(balance(model, 2, {1, wall}) == Catch::Approx(0.0).margin(1e-8));
}

TEST_CASE("A chain fed by a boundary node follows its closed form",
          "[solver][steady][one_way]") {
    const auto made = GENERATE(from_range(configs()));
    INFO(made.name);
    const auto model = make_chain(3, 1.0);
    solve_steady(model, made.settings);
    for (const int num : {1, 2, 3}) {
        INFO("node " << num);
        REQUIRE(temperature(model, num) ==
                Catch::Approx(chain_temperature(num)).margin(tight));
        const std::vector<int> others = num == 1
                                            ? std::vector<int>{inlet, wall}
                                            : std::vector<int>{num - 1, wall};
        REQUIRE(balance(model, num, others) == Catch::Approx(0.0).margin(1e-8));
    }
}

TEST_CASE("A one-way loop conserves the heat it carries",
          "[solver][steady][one_way]") {
    const auto made = GENERATE(from_range(configs()));
    INFO(made.name);
    constexpr double load = 30.0;
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("loop");
    for (const int num : {1, 2, 3}) {
        Node node(num);
        node.set_T(300.0);
        model->add_node(node);
    }
    add_boundary(model, wall, wall_temperature);
    model->nodes().set_qi(1, load);
    for (const int num : {1, 2, 3}) {
        model->add_conductive_coupling(num, wall, film);
        model->add_one_way_coupling(num, (num % 3) + 1, flow);
    }

    solve_steady(model, made.settings);
    // x = T - T_wall: (G + h) x1 = G x3 + Q, x2 = r x1, x3 = r x2.
    const double ratio = flow / (flow + film);
    const double excess_1 = load / (flow + film - (flow * ratio * ratio));
    REQUIRE(temperature(model, 1) - wall_temperature ==
            Catch::Approx(excess_1).epsilon(1e-10));
    REQUIRE(temperature(model, 2) - wall_temperature ==
            Catch::Approx(ratio * excess_1).epsilon(1e-10));
    REQUIRE(temperature(model, 3) - wall_temperature ==
            Catch::Approx(ratio * ratio * excess_1).epsilon(1e-10));

    // Around a closed loop the advected heat adds up to nothing: all the
    // load leaves through the wall.
    double to_wall = 0.0;
    double advected = 0.0;
    for (const int num : {1, 2, 3}) {
        to_wall -= model->flow_conductive(num, wall);
        advected += model->flow_one_way(num, (num % 3) + 1);
    }
    REQUIRE(to_wall == Catch::Approx(load).epsilon(1e-10));
    REQUIRE(advected == Catch::Approx(0.0).margin(1e-9));
}

TEST_CASE("One-way couplings with radiation give one answer everywhere",
          "[solver][steady][one_way]") {
    const auto reference = [] {
        auto model = models::make_small_radiative_model();
        model->add_one_way_coupling(15, 20, 0.3);
        model->add_one_way_coupling(99, 10, 0.05);
        return model;
    };
    const auto first = reference();
    solve_steady(first, configs().front().settings);
    const Eigen::VectorXd expected = models::temperatures(first);
    for (const int num : {10, 15, 20, 25}) {
        REQUIRE(balance(first, num, {10, 15, 20, 25, 99}) ==
                Catch::Approx(0.0).margin(1e-6));
    }

    const auto made = GENERATE(from_range(configs()));
    INFO(made.name);
    const auto model = reference();
    solve_steady(model, made.settings);
    REQUIRE(models::max_difference(models::temperatures(model), expected) <
            1e-8);
}

TEST_CASE("One-way couplings rule out Cholesky",
          "[solver][settings][one_way]") {
    const auto model = make_chain(2, 1.0);
    SteadyState solver(model);
    Settings settings;
    settings.storage = Storage::DENSE;
    settings.backend = pycanha::MKL_ENABLED ? Backend::LAPACK : Backend::EIGEN;
    settings.factorization = Factorization::CHOLESKY;
    solver.set_settings(settings);
    REQUIRE_THROWS_WITH(solver.initialize(),
                        Catch::Matchers::ContainsSubstring("one-way"));
    REQUIRE_FALSE(solver.is_initialized());

    // AUTO takes LU, and says why.
    settings.factorization = Factorization::AUTO;
    solver.set_settings(settings);
    REQUIRE(solver.resolved_settings().factorization == Factorization::LU);
    REQUIRE(solver.explain().contains("one-way couplings make the matrix"));

    // A model without them still takes Cholesky.
    const auto conduction = models::make_plate(4, /*radiation=*/false);
    SteadyState plain(conduction);
    plain.set_settings(settings);
    REQUIRE(plain.resolved_settings().factorization == Factorization::CHOLESKY);
}

TEST_CASE("A one-way coupling added after initialize() is reported",
          "[solver][one_way]") {
    const auto model = make_chain(2, 1.0);
    SteadyState solver(model);
    solver.initialize();
    model->add_one_way_coupling(2, 1, 1.0);
    REQUIRE_THROWS_WITH(solver.solve(), Catch::Matchers::ContainsSubstring(
                                            "one-way couplings"));
}

TEST_CASE("The solvers read one-way couplings set by formulas",
          "[solver][steady][one_way]") {
    const auto model = make_chain(3, 1.0);
    model->parameters().add_parameter("FLOW", 0.5);
    for (const int num : {1, 2, 3}) {
        model->formulas().add_formula(
            "GF(" + std::to_string(num == 1 ? inlet : num - 1) + "," +
                std::to_string(num) + ")",
            "FLOW * 2.0");
    }
    // Applied with half the flow, then the flow the chain was built with is
    // set: the closed form holds only if the solver applies the formulas
    // again and reads the new values.
    model->formulas().apply_formulas();
    REQUIRE(model->one_way_couplings().get_coupling_value(inlet, 1) == 1.0);
    model->parameters().set_parameter("FLOW", 1.0);
    solve_steady(model, configs().front().settings);
    for (const int num : {1, 2, 3}) {
        REQUIRE(temperature(model, num) ==
                Catch::Approx(chain_temperature(num)).margin(tight));
    }
}

TEST_CASE("A node fed by a flow relaxes as Crank-Nicolson integrates it",
          "[solver][transient][one_way]") {
    const auto made = GENERATE(from_range(configs()));
    INFO(made.name);
    constexpr double capacity = 100.0;
    constexpr double time_step = 1.0;
    constexpr double end_time = 200.0;
    constexpr double start_temperature = 300.0;
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("node");
    Node node(1);
    node.set_T(start_temperature);
    node.set_C(capacity);
    model->add_node(node);
    add_boundary(model, inlet, inlet_temperature);
    model->add_one_way_coupling(inlet, 1, flow);

    CrankNicolson solver(model);
    solver.set_settings(made.settings);
    solver.set_simulation_time(0.0, end_time, time_step, 10.0);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());

    // C dT/dt = G (T_in - T), integrated by Crank-Nicolson: each step
    // multiplies T - T_in by (2C/dt - G) / (2C/dt + G).
    const double twice = 2.0 * capacity / time_step;
    const double factor = (twice - flow) / (twice + flow);
    const auto& output = solver.output_model().T();
    for (Eigen::Index row = 0; row < output.num_timesteps(); ++row) {
        const double steps = std::round(output.times()(row) / time_step);
        const double expected =
            inlet_temperature +
            ((start_temperature - inlet_temperature) * std::pow(factor, steps));
        REQUIRE(output.values()(row, 0) ==
                Catch::Approx(expected).margin(1e-8));
    }
}

TEST_CASE("A chain transient ends at its steady state in every solver",
          "[solver][transient][one_way]") {
    const auto made = GENERATE(from_range(configs()));
    INFO(made.name);
    const auto model = make_chain(3, 5.0);
    CrankNicolson solver(model);
    solver.set_settings(made.settings);
    solver.set_simulation_time(0.0, 400.0, 2.0, 400.0);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    for (const int num : {1, 2, 3}) {
        REQUIRE(temperature(model, num) ==
                Catch::Approx(chain_temperature(num)).margin(1e-6));
    }
}

TEST_CASE("JacobianPropagation propagates through one-way couplings",
          "[solver][transient][jacobian][one_way]") {
    constexpr double capacity = 50.0;
    constexpr double time_step = 0.5;
    constexpr double end_time = 20.0;
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("jac");
    Node node(1);
    node.set_T(inlet_temperature);
    node.set_C(capacity);
    model->add_node(node);
    add_boundary(model, inlet, inlet_temperature);
    model->add_one_way_coupling(inlet, 1, flow);
    model->parameters().add_parameter("q", 0.0);
    model->formulas().add_formula("QI1", "q");
    model->formulas().apply_formulas();
    model->formulas().parameters_with_derivatives().add_parameter("q");

    pycanha::solvers::sensitivity::JacobianPropagation solver(model);
    solver.set_simulation_time(0.0, end_time, time_step, time_step);
    solver.initialize();
    solver.solve();

    // s = dT/dq: C ds/dt = 1 - G s, by Crank-Nicolson from s = 0.
    const double twice = 2.0 * capacity / time_step;
    const auto& jacobian = solver.output_model().jacobian();
    REQUIRE(jacobian.num_timesteps() >= 2);
    double expected = 0.0;
    for (Eigen::Index row = 0; row < jacobian.num_timesteps(); ++row) {
        if (row > 0) {
            expected = (((twice - flow) * expected) + 2.0) / (twice + flow);
        }
        REQUIRE(jacobian.at(row)(0, 0) ==
                Catch::Approx(expected).margin(1e-10));
    }

    // The derivative of the one-way coupling itself is followed: the node
    // stays at the inlet temperature, so it is zero.
    model->parameters().add_parameter("g", flow);
    model->formulas().add_formula("GF(100,1)", "g");
    model->formulas().parameters_with_derivatives().add_parameter("g");
    pycanha::solvers::sensitivity::JacobianPropagation followed(model);
    followed.set_simulation_time(0.0, end_time, time_step, time_step);
    followed.initialize();
    followed.solve();
    const auto& both = followed.output_model().jacobian();
    REQUIRE(both.cols() == 2);
    REQUIRE(both.at(both.num_timesteps() - 1).col(1).isZero(1e-12));
}

// NOLINTEND(readability-function-cognitive-complexity)
