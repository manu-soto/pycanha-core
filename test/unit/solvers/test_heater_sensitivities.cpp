#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/jacobian_propagation.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/dense_matrix_time_series.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace {

using pycanha::Heaters;
using pycanha::MeasureMethod;
using pycanha::NodeNum;
using pycanha::PidHeater;
using pycanha::PowerDependence;
using pycanha::SteadyMode;
using pycanha::ThermostatHeater;
using pycanha::TransientMode;
using pycanha::solvers::CapacityScheme;
using pycanha::solvers::Settings;
using pycanha::solvers::sensitivity::JacobianPropagation;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;
using Model = std::shared_ptr<pycanha::ThermalMathematicalModel>;

struct Parameter {
    const char* name;
    double value;
};
constexpr std::array<Parameter, 4> parameters{{{.name = "g", .value = 2.0},
                                               {.name = "q", .value = 30.0},
                                               {.name = "tb", .value = 250.0},
                                               {.name = "c", .value = 80.0}}};

// A chain of three nodes to a boundary node, with radiation, a load that
// follows a temperature, and a parameter in a coupling, a load, the boundary
// temperature and a capacity.
Model make_model() {
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("heated");
    for (const auto& [number, capacity] :
         {std::pair{1, 100.0}, std::pair{2, 80.0}, std::pair{3, 60.0}}) {
        pycanha::Node node(number);
        node.set_T(290.0);
        node.set_C(capacity);
        model->add_node(node);
    }
    pycanha::Node sink(9);
    sink.set_type(pycanha::BOUNDARY_NODE);
    sink.set_T(250.0);
    model->add_node(sink);
    model->add_conductive_coupling(1, 2, 2.0);
    model->add_conductive_coupling(2, 3, 1.5);
    model->add_conductive_coupling(3, 9, 1.0);
    model->add_radiative_coupling(1, 9, 0.02);
    for (const auto& parameter : parameters) {
        model->parameters().add_parameter(parameter.name, parameter.value);
    }
    model->formulas().add_formula("GL(1,2)", "g");
    model->formulas().add_formula("QI2", "q");
    model->formulas().add_formula("T9", "tb");
    model->formulas().add_formula("C2", "c");
    model->formulas().add_formula("QS3", "0.02 * T1");
    Eigen::VectorXd x(2);
    Eigen::VectorXd y(2);
    x << 200.0, 400.0;
    y << 60.0, 20.0;
    model->parameters().add_table("power", pycanha::LookupTable1D(x, y));
    return model;
}

ThermostatHeater thermostat(std::vector<NodeNum> sensors,
                            std::vector<NodeNum> loads) {
    ThermostatHeater heater;
    heater.nodes.sensors = std::move(sensors);
    heater.nodes.loads = std::move(loads);
    heater.on_temperature = 290.0;
    heater.off_temperature = 330.0;
    heater.power = 60.0;
    heater.transient_mode = TransientMode::PROPORTIONAL;
    heater.steady_damping = 0.3;
    return heater;
}

PidHeater pid(std::vector<NodeNum> sensors, std::vector<NodeNum> loads,
              double set_point) {
    PidHeater heater;
    heater.nodes.sensors = std::move(sensors);
    heater.nodes.loads = std::move(loads);
    heater.set_point = set_point;
    heater.proportional_gain = 0.2;
    heater.integral_gain = 0.2;
    return heater;
}

struct Case {
    const char* name;
    std::function<void(Heaters&)> define;
};

std::vector<Case> steady_cases() {
    return {
        {.name = "proportional",
         .define =
             [](Heaters& heaters) {
                 auto heater = thermostat({1, 2}, {1, 3});
                 heater.nodes.factors = {0.7, 0.4};
                 heaters.define("h", heater);
             }},
        {.name = "proportional on the coldest and the hottest sensor",
         .define =
             [](Heaters& heaters) {
                 auto coldest = thermostat({1, 2, 3}, {1});
                 coldest.nodes.measure = MeasureMethod::MINIMUM;
                 coldest.power = 20.0;
                 heaters.define("coldest", coldest);
                 auto hottest = thermostat({1, 2, 3}, {3});
                 hottest.nodes.measure = MeasureMethod::MAXIMUM;
                 hottest.power = 20.0;
                 heaters.define("hottest", hottest);
             }},
        {.name = "proportional on a boundary node too",
         .define =
             [](Heaters& heaters) {
                 auto heater = thermostat({2, 9}, {1});
                 heater.on_temperature = 260.0;
                 heaters.define("h", heater);
             }},
        {.name = "a power that follows the load's temperature",
         .define =
             [](Heaters& heaters) {
                 auto heater = thermostat({2}, {1});
                 heater.power_dependence = PowerDependence::LOAD_TEMPERATURE;
                 heater.power_table = "power";
                 heaters.define("h", heater);
                 auto fixed = thermostat({2}, {3});
                 fixed.power_dependence = PowerDependence::LOAD_TEMPERATURE;
                 fixed.power_table = "power";
                 fixed.steady_mode = SteadyMode::FIXED;
                 fixed.steady_fraction = 0.25;
                 heaters.define("fixed", fixed);
             }},
        {.name = "set point",
         .define =
             [](Heaters& heaters) {
                 auto heater = thermostat({1}, {1, 3});
                 heater.steady_mode = SteadyMode::SET_POINT;
                 heater.steady_set_point = 312.0;
                 heaters.define("h", heater);
             }},
        {.name = "proportional controller",
         .define =
             [](Heaters& heaters) {
                 auto heater = pid({1, 2}, {1, 3}, 340.0);
                 heater.integral_gain = 0.0;
                 heaters.define("h", heater);
             }},
        {.name = "integral controller",
         .define =
             [](Heaters& heaters) {
                 heaters.define("h", pid({1, 2}, {1}, 315.0));
             }},
        {.name = "integral controller on a boundary node too",
         .define =
             [](Heaters& heaters) {
                 heaters.define("h", pid({2, 9}, {1}, 285.0));
             }},
        {.name = "two integral controllers of one temperature",
         .define =
             [](Heaters& heaters) {
                 auto main = pid({1, 2}, {1}, 315.0);
                 main.integral_gain = 0.05;
                 heaters.define("main", main);
                 auto second = pid({2, 1}, {3}, 315.0);
                 second.integral_gain = 0.03;
                 heaters.define("second", second);
             }},
        {.name = "saturated controller",
         .define =
             [](Heaters& heaters) {
                 auto heater = pid({1}, {1}, 400.0);
                 heater.max_power = 5.0;
                 heaters.define("h", heater);
             }},
    };
}

std::vector<Case> transient_cases() {
    return {
        {.name = "proportional",
         .define =
             [](Heaters& heaters) {
                 heaters.define("h", thermostat({1, 9}, {1, 3}));
                 auto heater = thermostat({2}, {3});
                 heater.power_dependence = PowerDependence::LOAD_TEMPERATURE;
                 heater.power_table = "power";
                 heaters.define("table", heater);
             }},
        {.name = "controller with its three terms",
         .define =
             [](Heaters& heaters) {
                 auto heater = pid({1, 2}, {1, 3}, 305.0);
                 heater.proportional_gain = 1.5;
                 heater.integral_gain = 0.02;
                 heater.derivative_gain = 5.0;
                 heaters.define("h", heater);
                 auto boundary = pid({2, 9}, {3}, 285.0);
                 boundary.integral_gain = 0.01;
                 heaters.define("boundary", boundary);
             }},
        {.name = "controller that reaches its limit and leaves it",
         .define =
             [](Heaters& heaters) {
                 // At 12 W as it warms up and off after passing 300 K.
                 auto heater = pid({1}, {1}, 300.0);
                 heater.proportional_gain = 0.5;
                 heater.integral_gain = 0.05;
                 heater.derivative_gain = 2.0;
                 heater.max_power = 12.0;
                 heaters.define("h", heater);
             }},
        {.name = "controller beside a thermostat that crosses its band",
         .define =
             [](Heaters& heaters) {
                 auto crossing = thermostat({3}, {3});
                 crossing.on_temperature = 291.0;
                 crossing.off_temperature = 300.0;
                 heaters.define("crossing", crossing);
                 auto heater = pid({1}, {1}, 305.0);
                 heater.proportional_gain = 1.5;
                 heater.integral_gain = 0.02;
                 heaters.define("h", heater);
             }},
        {.name = "controller that starts saturated",
         .define =
             [](Heaters& heaters) {
                 auto heater = pid({1}, {1}, 305.0);
                 heater.proportional_gain = 2.0;
                 heater.integral_gain = 0.02;
                 heater.max_power = 25.0;
                 heaters.define("h", heater);
             }},
    };
}

void reset(const Model& model) {
    for (const NodeNum number : {1, 2, 3}) {
        model->nodes().set_T(number, 290.0);
    }
}

Settings tight() {
    Settings settings;
    settings.tolerance = 1e-11;
    settings.max_iterations = 5000;
    return settings;
}

Eigen::VectorXd steady_temperatures(const Model& model) {
    reset(model);
    SteadyState solver(model);
    solver.set_settings(tight());
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    return Eigen::Vector3d(model->nodes().get_T(1), model->nodes().get_T(2),
                           model->nodes().get_T(3));
}

constexpr double end_time = 600.0;
constexpr double time_step = 10.0;
constexpr double output_stride = 60.0;

void run(CrankNicolson& solver, CapacityScheme scheme, const char* output) {
    Settings settings = tight();
    settings.capacity_scheme = scheme;
    settings.output_name = output;
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, end_time, time_step, output_stride);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
}

// The diffusive temperatures of a transient, one row per output.
Eigen::MatrixXd transient_temperatures(const Case& heated, std::size_t moved,
                                       double step, CapacityScheme scheme) {
    const Model model = make_model();
    heated.define(model->heaters());
    model->parameters().set_parameter(parameters.at(moved).name,
                                      parameters.at(moved).value + step);
    CrankNicolson solver(model);
    run(solver, scheme, "run");
    return solver.output_model().T().values().leftCols(3);
}

void select_parameters(const Model& model) {
    for (const auto& parameter : parameters) {
        model->formulas().parameters_with_derivatives().add_parameter(
            parameter.name);
    }
}

double largest_difference(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
    return (a - b).cwiseAbs().maxCoeff();
}

}  // namespace

TEST_CASE("SteadyState derivatives follow the heaters",
          "[solver][steady][jacobian][heaters]") {
    for (const Case& heated : steady_cases()) {
        INFO(heated.name);
        const Model model = make_model();
        heated.define(model->heaters());
        Eigen::MatrixXd expected(3, 4);
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            const auto& [name, value] = parameters.at(i);
            const double step = 1e-4 * value;
            model->parameters().set_parameter(name, value + step);
            const Eigen::VectorXd above = steady_temperatures(model);
            model->parameters().set_parameter(name, value - step);
            const Eigen::VectorXd below = steady_temperatures(model);
            model->parameters().set_parameter(name, value);
            expected.col(static_cast<Eigen::Index>(i)) =
                (above - below) / (2.0 * step);
        }

        reset(model);
        select_parameters(model);
        SteadyState solver(model);
        solver.set_settings(tight());
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        const Eigen::MatrixXd jacobian = solver.jacobian();
        CAPTURE(jacobian, expected);
        REQUIRE(largest_difference(jacobian, expected) < 1e-6);

        // One watt on node 2 is what the parameter q gives it.
        const Eigen::MatrixXd heat = Eigen::Vector3d(0.0, 1.0, 0.0);
        REQUIRE(largest_difference(solver.linear_response(heat),
                                   jacobian.col(1)) < 1e-9);
    }
}

TEST_CASE("A controller at its limit is a constant load for the derivatives",
          "[solver][steady][jacobian][heaters]") {
    // The integral stops with the power at the limit, of 5 W or, on a node
    // warmer than its set point, of 0 W.
    const double set_point = GENERATE(400.0, 200.0);
    const Model heated = make_model();
    auto heater = pid({1}, {1}, set_point);
    heater.proportional_gain = set_point > 300.0 ? 0.01 : 0.0;
    heater.integral_gain = 0.001;
    heater.max_power = 5.0;
    heated->heaters().define("h", heater);
    const Model constant = make_model();
    std::vector<Eigen::MatrixXd> jacobians;
    for (const Model& model : {heated, constant}) {
        select_parameters(model);
        SteadyState solver(model);
        solver.set_settings(tight());
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        jacobians.push_back(solver.jacobian());
        constant->nodes().set_qi(1, heated->nodes().get_qi(1));
    }
    REQUIRE(largest_difference(jacobians[0], jacobians[1]) < 1e-9);
}

TEST_CASE("SteadyState derivatives leave inactive heaters out",
          "[solver][steady][jacobian][heaters]") {
    const Model plain = make_model();
    const Model paused = make_model();
    paused->heaters().define("h", thermostat({1}, {1}));
    paused->heaters().active = false;
    std::vector<Eigen::MatrixXd> jacobians;
    for (const Model& model : {plain, paused}) {
        select_parameters(model);
        SteadyState solver(model);
        solver.set_settings(tight());
        solver.initialize();
        solver.solve();
        jacobians.push_back(solver.jacobian());
    }
    REQUIRE(largest_difference(jacobians[0], jacobians[1]) < 1e-12);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("JacobianPropagation follows the heaters",
          "[solver][transient][jacobian][heaters]") {
    const auto scheme = GENERATE(CapacityScheme::AVERAGE_RATE,
                                 CapacityScheme::AVERAGE_CAPACITY);
    for (const Case& heated : transient_cases()) {
        INFO(heated.name);
        const Model model = make_model();
        heated.define(model->heaters());
        select_parameters(model);
        JacobianPropagation solver(model);
        run(solver, scheme, "derivatives");
        REQUIRE(solver.report().warnings.empty());
        const auto& series = solver.output_model().jacobian();
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            const double step = 1e-4 * parameters.at(i).value;
            const Eigen::MatrixXd above =
                transient_temperatures(heated, i, step, scheme);
            const Eigen::MatrixXd below =
                transient_temperatures(heated, i, -step, scheme);
            const Eigen::MatrixXd expected = (above - below) / (2.0 * step);
            REQUIRE(series.num_timesteps() == expected.rows());
            Eigen::MatrixXd got(expected.rows(), 3);
            for (Eigen::Index row = 0; row < expected.rows(); ++row) {
                got.row(row) = series.at(row)
                                   .col(static_cast<Eigen::Index>(i))
                                   .transpose();
            }
            CAPTURE(parameters.at(i).name, got, expected);
            REQUIRE(largest_difference(got, expected) < 1e-6);
        }
    }
}

TEST_CASE("JacobianPropagation warns of the switches it takes as fixed",
          "[solver][transient][jacobian][heaters]") {
    const Model model = make_model();
    auto heater = thermostat({1}, {1});
    heater.transient_mode = TransientMode::ON_OFF;
    model->heaters().define("switch", heater);
    select_parameters(model);
    JacobianPropagation solver(model);
    run(solver, CapacityScheme::AVERAGE_RATE, "derivatives");
    const auto& warnings = solver.report().warnings;
    REQUIRE(std::ranges::count_if(warnings, [](const std::string& warning) {
                return warning.contains("'switch'");
            }) == 1);
}
