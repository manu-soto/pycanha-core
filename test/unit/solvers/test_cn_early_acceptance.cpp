#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <memory>

#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "solver_test_models.hpp"

namespace {

using pycanha::Node;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::RelaxationMode;
using pycanha::solvers::Settings;
using pycanha::solvers::SolverReport;
using pycanha::solvers::transient::CrankNicolson;
namespace models = pycanha::test_models;

// A load on node 1 that falls as it warms (a heater a controller turns
// down), applied at every iteration: the iteration converges linearly, each
// change about 40 / (2C/dt + 5) = 0.19 times the one before.
void falling_load(ThermalMathematicalModel* model) {
    constexpr double gain = 40.0;
    constexpr double set_point = 300.0;
    const double temperature = model->nodes().get_T(1);
    model->nodes().set_qi(1, std::max(0.0, gain * (set_point - temperature)));
}

// Two conductively coupled nodes and a sink, no radiation (so no factor
// reuse by default).
std::shared_ptr<ThermalMathematicalModel> make_heated_pair() {
    auto model = std::make_shared<ThermalMathematicalModel>("heated pair");
    for (const int num : {1, 2}) {
        Node node(num);
        node.set_T(250.0);
        node.set_C(100.0);
        model->add_node(node);
    }
    Node sink(9);
    sink.set_type(pycanha::BOUNDARY_NODE);
    sink.set_T(250.0);
    model->add_node(sink);
    model->add_conductive_coupling(1, 2, 5.0);
    model->add_conductive_coupling(2, 9, 2.0);
    model->c_extern_callback_solver_loop = &falling_load;
    model->c_callbacks_active = true;
    return model;
}

struct Run {
    SolverReport report;
    Eigen::VectorXd temperatures;
};

// 20 steps of 1 s; `relaxation` below 1 damps every iteration, which leaves
// the plain criterion alone.
Run heat(double tolerance, double relaxation) {
    const auto model = make_heated_pair();
    Settings settings;
    settings.tolerance = tolerance;
    settings.max_iterations = 100;
    settings.relaxation_mode = RelaxationMode::FIXED;
    settings.relaxation = relaxation;
    CrankNicolson solver(model);
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, 20.0, 1.0, 20.0);
    solver.initialize();
    solver.solve();
    return {.report = solver.report(),
            .temperatures = models::temperatures(model)};
}

}  // namespace

TEST_CASE(
    "A step is accepted once its changes add up to less than the "
    "tolerance",
    "[solver][transient][convergence]") {
    constexpr double tolerance = 1e-6;
    const Run early = heat(tolerance, 1.0);
    const Run plain = heat(tolerance, 0.9999);
    const Run tight = heat(1e-12, 1.0);
    REQUIRE((early.report.converged() && plain.report.converged()));
    // A change of up to 4 times the tolerance, at a rate of 0.19, leaves
    // less than the tolerance to come: one solve fewer in most steps.
    REQUIRE(early.report.iterations < plain.report.iterations);
    REQUIRE(models::max_difference(early.temperatures, tight.temperatures) <
            10 * tolerance);
}

TEST_CASE("A damped iteration is never accepted early",
          "[solver][transient][convergence]") {
    // With every iteration damped the steps stop on the plain criterion:
    // the last change of each is below the tolerance.
    constexpr double tolerance = 1e-6;
    const Run plain = heat(tolerance, 0.9999);
    const Run tight = heat(1e-12, 1.0);
    REQUIRE(plain.report.converged());
    REQUIRE(plain.report.max_dT < tolerance);
    REQUIRE(models::max_difference(plain.temperatures, tight.temperatures) <
            10 * tolerance);
}
