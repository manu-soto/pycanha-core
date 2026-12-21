#include <Eigen/Core>
#include <array>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/crank_nicolson_set.hpp"
#include "pycanha-core/solvers/periodic_state.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

using pycanha::Index;
using pycanha::NodeNum;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Settings;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;
using pycanha::solvers::transient::CrankNicolsonSet;
using pycanha::solvers::transient::PeriodicMethod;
using pycanha::solvers::transient::PeriodicSettings;
using pycanha::solvers::transient::PeriodicState;

namespace {

using Model = std::shared_ptr<ThermalMathematicalModel>;

constexpr double conductance_12 = 2.0;
constexpr double conductance_23 = 1.0;
constexpr double load = 10.0;
constexpr double root_sink = 250.0;
constexpr double submodel_sink = 260.0;

// The chain 1 - 2 - 3 (boundary) of ROOT and the same numbers again in a
// submodel, with `scale` times the load on its node 1 and another sink. The
// two chains are not coupled, so each has a closed-form steady state.
Model make_two_chains(std::string_view name, double scale) {
    auto model = std::make_shared<ThermalMathematicalModel>("two_chains");
    const SubmodelId other = model->add_submodel(name);
    for (const SubmodelId submodel : {ROOT_SUBMODEL, other}) {
        const bool in_root = submodel == ROOT_SUBMODEL;
        for (const NodeNum number : {NodeNum{1}, NodeNum{2}}) {
            pycanha::Node node(number);
            node.set_T(root_sink);
            node.set_C(20.0);
            model->add_node(node, submodel);
        }
        pycanha::Node sink(3);
        sink.set_type(pycanha::BOUNDARY_NODE);
        sink.set_T(in_root ? root_sink : submodel_sink);
        model->add_node(sink, submodel);
        model->add_conductive_coupling(1, 2, conductance_12, submodel,
                                       submodel);
        model->add_conductive_coupling(2, 3, conductance_23, submodel,
                                       submodel);
        REQUIRE(
            model->nodes().set_qi(1, in_root ? load : scale * load, submodel));
    }
    return model;
}

SubmodelId submodel_of(const Model& model, std::string_view name) {
    const auto submodel = model->nodes().submodel_id(name);
    REQUIRE(submodel.has_value());
    return submodel.value_or(ROOT_SUBMODEL);
}

Index index_of(const Model& model, NodeNum number, SubmodelId submodel) {
    const auto index = model->nodes().get_idx_from_node_num(number, submodel);
    REQUIRE(index.has_value());
    return index.value_or(-1);
}

Settings transient_settings() {
    Settings settings;
    settings.tolerance = 1.0e-10;
    settings.max_iterations = 50;
    settings.threads = 1;
    settings.start_time = 0.0;
    settings.end_time = 100.0;
    settings.time_step = 1.0;
    settings.output_interval = 10.0;
    settings.output_attributes = {pycanha::DataModelAttribute::T};
    return settings;
}

Eigen::MatrixXd run_alone(const Model& model) {
    CrankNicolson solver(model);
    solver.set_settings(transient_settings());
    solver.initialize();
    solver.solve();
    return solver.output_model().T().values();
}

}  // namespace

TEST_CASE("The steady jacobian tells submodels with equal numbers apart",
          "[solver][steady][submodels]") {
    constexpr double scale = 2.0;
    const Model model = make_two_chains("panel", scale);
    const SubmodelId panel = submodel_of(model, "panel");
    auto& parameters = model->parameters();
    parameters.add_parameter("q", load);
    parameters.add_parameter("g", conductance_12);
    parameters.add_parameter("gp", conductance_12);
    parameters.add_parameter("tp", submodel_sink);
    auto& formulas = model->formulas();
    formulas.add_formula("QI1", "q");
    formulas.add_formula("QI:panel:1", "2 * q");
    formulas.add_formula("GL(1,2)", "g");
    formulas.add_formula("GL(panel:1,panel:2)", "gp");
    formulas.add_formula("T:panel:3", "tp");
    const std::array<std::string, 4> names = {"q", "g", "gp", "tp"};
    for (const std::string& name : names) {
        formulas.parameters_with_derivatives().add_parameter(name);
    }
    formulas.apply_formulas();

    SteadyState solver(model);
    Settings settings;
    settings.tolerance = 1.0e-10;
    settings.max_iterations = 50;
    settings.threads = 1;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());

    // dT / d(q, g, gp, tp) of T2 = sink + Q / G23 and T1 = T2 + Q / G12.
    constexpr double q_slope = 1.0 / conductance_23;
    constexpr double q_slope_1 = q_slope + (1.0 / conductance_12);
    constexpr double g_slope = -load / (conductance_12 * conductance_12);
    Eigen::MatrixXd expected(4, 4);
    expected.row(index_of(model, 1, ROOT_SUBMODEL)) << q_slope_1, g_slope, 0.0,
        0.0;
    expected.row(index_of(model, 2, ROOT_SUBMODEL)) << q_slope, 0.0, 0.0, 0.0;
    expected.row(index_of(model, 1, panel)) << scale * q_slope_1, 0.0,
        scale * g_slope, 1.0;
    expected.row(index_of(model, 2, panel)) << scale * q_slope, 0.0, 0.0, 1.0;

    const Eigen::MatrixXd jacobian = solver.jacobian();
    CAPTURE(jacobian, expected);
    REQUIRE((jacobian - expected).cwiseAbs().maxCoeff() < 1.0e-8);
}

TEST_CASE("PeriodicState names the submodel of the node that changed most",
          "[solver][transient][periodic][submodels]") {
    const Model model = make_two_chains("panel", 3.0);
    PeriodicState solver(model);
    solver.set_settings(transient_settings());
    PeriodicSettings periodic;
    periodic.method = PeriodicMethod::PICARD;
    periodic.max_periods = 1;
    solver.set_periodic_settings(periodic);
    solver.initialize();
    solver.solve();

    // Three times the load of node 1 of ROOT: node 1 of the panel moves most.
    const auto& report = solver.periodic_report();
    REQUIRE(report.periods == 1);
    REQUIRE(report.change_node == 1);
    REQUIRE(report.change_submodel == submodel_of(model, "panel"));
    REQUIRE(report.change_submodel_name == "panel");
    REQUIRE_THAT(report.to_string(),
                 Catch::Matchers::ContainsSubstring("(node panel:1)"));
    const auto dict = report.to_dict();
    REQUIRE(std::get<std::string>(dict.at("change_submodel")) == "panel");
}

TEST_CASE("PeriodicState names a node of no submodel by its number",
          "[solver][transient][periodic][submodels]") {
    const Model model = make_two_chains("panel", 0.0);
    REQUIRE(model->nodes().set_T(3, root_sink, submodel_of(model, "panel")));
    PeriodicState solver(model);
    solver.set_settings(transient_settings());
    solver.initialize();
    solver.solve();

    const auto& report = solver.periodic_report();
    REQUIRE(solver.converged());
    REQUIRE(report.change_submodel == ROOT_SUBMODEL);
    REQUIRE(report.change_submodel_name == "root");
    REQUIRE_THAT(report.to_string(),
                 !Catch::Matchers::ContainsSubstring("root:"));
}

TEST_CASE("CrankNicolsonSet solves cases with submodels as single runs",
          "[solver][crank_nicolson_set][submodels]") {
    const std::array<double, 2> scales = {2.0, 5.0};
    std::vector<Model> cases;
    cases.reserve(scales.size());
    for (const double scale : scales) {
        cases.push_back(make_two_chains("panel", scale));
    }
    CrankNicolsonSet set(cases);
    set.set_settings(transient_settings());
    set.initialize();
    set.solve();
    REQUIRE(set.converged());
    for (std::size_t index = 0; index < scales.size(); ++index) {
        const Eigen::MatrixXd alone =
            run_alone(make_two_chains("panel", scales.at(index)));
        const Eigen::MatrixXd together = set.output_model(index).T().values();
        CAPTURE(index);
        REQUIRE((together - alone).cwiseAbs().maxCoeff() < 1.0e-7);
    }
}

TEST_CASE("CrankNicolsonSet tells the submodels of its cases apart",
          "[solver][crank_nicolson_set][submodels]") {
    CrankNicolsonSet set(std::vector<Model>{make_two_chains("panel", 1.0),
                                            make_two_chains("box", 1.0)});
    set.set_settings(transient_settings());
    REQUIRE_THROWS_WITH(set.initialize(), Catch::Matchers::ContainsSubstring(
                                              "has node box:1 where case 0 has "
                                              "node panel:1"));

    // The same submodel with another id is the same submodel.
    const Model later = std::make_shared<ThermalMathematicalModel>("later");
    const SubmodelId unused = later->add_submodel("unused");
    const SubmodelId panel = later->add_submodel("panel");
    const Model first = std::make_shared<ThermalMathematicalModel>("first");
    REQUIRE(panel != first->add_submodel("panel"));
    later->remove_submodel(unused);
    for (const Model& model : {first, later}) {
        const SubmodelId own = submodel_of(model, "panel");
        for (const NodeNum number : {NodeNum{1}, NodeNum{2}}) {
            pycanha::Node node(number);
            node.set_T(root_sink);
            node.set_C(20.0);
            model->add_node(node, own);
        }
        model->add_conductive_coupling(1, 2, conductance_12, own, own);
    }
    CrankNicolsonSet same(std::vector<Model>{first, later});
    same.set_settings(transient_settings());
    REQUIRE_NOTHROW(same.initialize());
}
