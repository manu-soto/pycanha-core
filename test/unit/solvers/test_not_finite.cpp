#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/crank_nicolson_set.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "solver_test_models.hpp"
#include "solvers/largest_change.hpp"

// A load that is not a number (0/0 in a formula or a callback) spoils the
// nodes it reaches: the run must not count as converged, and the nodes it
// does not reach keep their temperatures.

namespace {

using Catch::Matchers::ContainsSubstring;
using pycanha::NodeNum;
using pycanha::solvers::Backend;
using pycanha::solvers::IterationMethod;
using pycanha::solvers::Settings;
using pycanha::solvers::Storage;
using pycanha::solvers::TimeStepMode;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;
using pycanha::solvers::transient::CrankNicolsonSet;
using pycanha::test_models::Model;

constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();
constexpr int node_count = 3;
constexpr double end_time = 100.0;

// Three nodes that radiate to space and do not see each other.
Model make_separate_nodes(double first_temperature = 300.0) {
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("apart");
    pycanha::Node space(99);
    space.set_type(pycanha::BOUNDARY_NODE);
    space.set_T(3.0);
    model->add_node(space);
    for (int num = 1; num <= node_count; ++num) {
        pycanha::Node node(num);
        node.set_T(first_temperature + (5.0 * num));
        node.set_C(20.0);
        node.set_qi(2.0 * num);
        model->add_node(node);
        model->add_radiative_coupling(num, 99, 0.02);
    }
    return model;
}

Settings run_settings() {
    Settings settings;
    settings.tolerance = 1.0e-6;
    settings.max_iterations = 30;
    settings.threads = 1;
    settings.start_time = 0.0;
    settings.end_time = end_time;
    settings.time_step = 5.0;
    settings.output_interval = 50.0;
    return settings;
}

// The temperatures of the nodes 1 to 3, one row per output.
Eigen::MatrixXd temperatures(const CrankNicolson& solver) {
    return solver.output_model().T().values().leftCols(node_count);
}

struct Run {
    Eigen::MatrixXd temperatures;
    bool converged = false;
    NodeNum reported_node = 0;
    // In a step that did not converge.
    int most_iterations = 0;
};

Run run_transient(const Model& model, const Settings& settings) {
    CrankNicolson solver(model);
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    const auto& listed = solver.report().nonconverged;
    const int most = std::accumulate(
        listed.begin(), listed.end(), 0, [](int before, const auto& step) {
            return std::max(before, step.iterations);
        });
    return {.temperatures = temperatures(solver),
            .converged = solver.converged(),
            .reported_node = listed.empty() ? 0 : listed.front().node,
            .most_iterations = most};
}

// `spoiled` is the run with node `num` lost, `sound` the one without.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void check_only_one_lost(const Run& spoiled, const Run& sound, NodeNum num) {
    CHECK(sound.converged);
    CHECK_FALSE(spoiled.converged);
    CHECK(spoiled.reported_node == num);
    const Eigen::Index last = sound.temperatures.rows() - 1;
    REQUIRE(spoiled.temperatures.rows() == sound.temperatures.rows());
    for (int node = 1; node <= node_count; ++node) {
        CAPTURE(node);
        const double value = spoiled.temperatures(last, node - 1);
        if (node == num) {
            CHECK(std::isnan(value));
        } else {
            CHECK(std::abs(value - sound.temperatures(last, node - 1)) <
                  1.0e-4);
        }
    }
}

}  // namespace

TEST_CASE("The largest change is NaN wherever one is", "[solvers][nan]") {
    const auto at = static_cast<Eigen::Index>(GENERATE(0, 1, 2, 3, 6));
    Eigen::VectorXd values = Eigen::VectorXd::LinSpaced(7, -3.0, 2.0);
    pycanha::Index row = -1;
    CHECK(pycanha::solvers::detail::largest_magnitude(values, &row) == 3.0);
    CHECK(row == 0);
    values(at) = not_a_number;
    CHECK(
        std::isnan(pycanha::solvers::detail::largest_magnitude(values, &row)));
    CHECK(row == at);
    CHECK(pycanha::solvers::detail::largest_magnitude(Eigen::VectorXd()) ==
          0.0);
}

TEST_CASE("A steady state with a NaN load does not converge",
          "[solvers][steady_state][nan]") {
    const int lost = GENERATE(1, 2, 3);
    const bool reuse = GENERATE(false, true);
    CAPTURE(lost, reuse);
    if (reuse && pycanha::solvers::accelerate_available()) {
        return;  // Accelerate cannot reuse factors.
    }
    Settings settings = run_settings();
    settings.reuse_factors = reuse;
    const Model model = make_separate_nodes();
    model->nodes().set_qi(lost, not_a_number);
    SteadyState solver(model);
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    CHECK_FALSE(solver.converged());
    CHECK(std::isnan(solver.report().max_residual));
    CHECK(std::isnan(solver.report().max_relative_residual));
    CHECK(solver.report().iterations < 12);
}

TEST_CASE("A load that is not a number in one iteration alone is overcome",
          "[solvers][steady_state][nan]") {
    // Conduction alone: the couplings do not follow the lost temperature.
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("wall");
    pycanha::Node node(1);
    node.set_T(300.0);
    model->add_node(node);
    pycanha::Node sink(2);
    sink.set_type(pycanha::BOUNDARY_NODE);
    sink.set_T(250.0);
    model->add_node(sink);
    model->add_conductive_coupling(1, 2, 0.5);
    static int calls = 0;
    calls = 0;
    model->c_extern_callback_solver_loop =
        [](pycanha::ThermalMathematicalModel* called) {
            ++calls;
            called->nodes().set_qi(1, calls == 1 ? not_a_number : 10.0);
        };
    model->c_callbacks_active = true;
    SteadyState solver(model);
    solver.set_settings(run_settings());
    solver.initialize();
    solver.solve();
    CHECK(solver.converged());
    CHECK(std::abs(model->nodes().get_T(1) - 270.0) < 1.0e-9);
}

TEST_CASE("Eigen's dense factors refuse a matrix with NaN",
          "[solvers][steady_state][nan]") {
    Settings settings = run_settings();
    settings.storage = Storage::DENSE;
    settings.backend = Backend::EIGEN;
    const Model model = make_separate_nodes();
    model->nodes().set_qi(2, not_a_number);
    SteadyState solver(model);
    solver.set_settings(settings);
    solver.initialize();
    for (int repeat = 0; repeat < 5; ++repeat) {
        solver.solve();
        CHECK_FALSE(solver.converged());
    }
}

TEST_CASE("A transient on Eigen's dense factors says what it was given",
          "[solvers][transient][nan]") {
    Settings settings = run_settings();
    settings.storage = Storage::DENSE;
    settings.backend = Backend::EIGEN;
    const Model model = make_separate_nodes();
    model->nodes().set_qi(2, not_a_number);
    CrankNicolson solver(model);
    solver.set_settings(settings);
    solver.initialize();
    REQUIRE_THROWS_WITH(solver.solve(), ContainsSubstring("NaN or infinity"));
}

TEST_CASE("A transient with a NaN load loses the nodes it reaches only",
          "[solvers][transient][nan]") {
    const int lost = GENERATE(1, 2, 3);
    CAPTURE(lost);
    Settings settings = run_settings();
    SECTION("reusing factors") {
        if (pycanha::solvers::accelerate_available()) {
            return;  // It cannot reuse them.
        }
        settings.reuse_factors = true;
    }
    SECTION("factorizing each iteration") { settings.reuse_factors = false; }
    SECTION("ESATAN's iteration") {
        settings.iteration_method = IterationMethod::ESATAN;
        settings.max_iterations = 200;
    }
    const Run sound = run_transient(make_separate_nodes(), settings);
    const Model model = make_separate_nodes();
    model->nodes().set_qi(lost, not_a_number);
    const Run spoiled = run_transient(model, settings);
    check_only_one_lost(spoiled, sound, lost);
    // The others converge as they do alone, and no iteration follows.
    CHECK(spoiled.most_iterations < settings.max_iterations.value_or(0) / 2);
}

TEST_CASE("Adaptive steps come to an end with a NaN load",
          "[solvers][transient][adaptive][nan]") {
    Settings settings = run_settings();
    settings.time_step_mode = TimeStepMode::ADAPTIVE;
    const Model model = make_separate_nodes();
    model->nodes().set_qi(2, not_a_number);
    CrankNicolson solver(model);
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    CHECK_FALSE(solver.converged());
    CHECK(std::isnan(temperatures(solver)(2, 1)));
    CHECK(solver.report().steps < 20);
}

TEST_CASE("A set does not take a case with NaN for converged",
          "[solvers][transient][set][nan]") {
    const Settings settings = run_settings();
    const int spoiled = GENERATE(0, 1);
    const bool capacity = GENERATE(false, true);
    CAPTURE(spoiled, capacity);
    const int sound = 1 - spoiled;
    const auto start = [](int index) { return 280.0 + (20.0 * index); };
    const Run alone =
        run_transient(make_separate_nodes(start(sound)), settings);

    const std::vector<Model> cases{make_separate_nodes(start(0)),
                                   make_separate_nodes(start(1))};
    auto& nodes = cases.at(static_cast<std::size_t>(spoiled))->nodes();
    if (capacity) {
        nodes.set_C(2, not_a_number);
    } else {
        nodes.set_qi(2, not_a_number);
    }
    CrankNicolsonSet set(cases);
    set.set_settings(settings);
    set.initialize();
    set.solve();
    CHECK_FALSE(set.converged());
    const auto last_of = [&set](int index) {
        const auto& table =
            set.output_model(static_cast<std::size_t>(index)).T().values();
        return Eigen::VectorXd(
            table.row(table.rows() - 1).head(node_count).transpose());
    };
    CHECK(std::isnan(last_of(spoiled)(1)));
    const Eigen::VectorXd expected =
        alone.temperatures.row(alone.temperatures.rows() - 1).transpose();
    CHECK((last_of(sound) - expected).cwiseAbs().maxCoeff() < 1.0e-4);
}
