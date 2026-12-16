#include <Eigen/Core>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/jacobian_propagation.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/sparse_time_series.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

using pycanha::DataModel;
using pycanha::DataModelAttribute;
using pycanha::Index;
using pycanha::NodeNum;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Settings;
using pycanha::solvers::SolverReport;
using pycanha::solvers::transient::CrankNicolson;

namespace {

using Model = std::shared_ptr<ThermalMathematicalModel>;

constexpr double end_time = 30.0;
constexpr double time_step = 1.0;
constexpr double output_interval = 10.0;

// Conductance and radiative exchange factor of every coupling of the
// two-submodel model.
constexpr double conductance = 0.5;
constexpr double exchange = 0.01;

// Diffusive nodes 1 and 2 in ROOT and in "panel", and a boundary node 3 in
// ROOT. ROOT 1-2 and panel 1-2 are coupled the same way, so only the
// submodel tells their couplings apart; ROOT 2 - panel 1 and panel 2 -
// ROOT 3 join the two submodels.
struct TwoSubmodels {
    Model tmm = std::make_shared<ThermalMathematicalModel>("two_submodels");
    SubmodelId panel = tmm->add_submodel("panel");

    TwoSubmodels() {
        add(1, 300.0, 'D', ROOT_SUBMODEL);
        add(2, 310.0, 'D', ROOT_SUBMODEL);
        add(3, 200.0, 'B', ROOT_SUBMODEL);
        add(1, 330.0, 'D', panel);
        add(2, 340.0, 'D', panel);
        tmm->add_conductive_coupling(1, 2, conductance, ROOT_SUBMODEL,
                                     ROOT_SUBMODEL);
        tmm->add_conductive_coupling(1, 2, 2.0 * conductance, panel, panel);
        tmm->add_conductive_coupling(2, 1, conductance, ROOT_SUBMODEL, panel);
        tmm->add_conductive_coupling(2, 3, conductance, panel, ROOT_SUBMODEL);
        tmm->add_radiative_coupling(2, 3, exchange, panel, ROOT_SUBMODEL);
    }

    void add(NodeNum number, double temperature, char type,
             SubmodelId submodel) const {
        pycanha::Node node(number);
        node.set_T(temperature);
        node.set_C(1.0);
        node.set_type(type);
        tmm->add_node(node, submodel);
    }
};

std::unique_ptr<CrankNicolson> solve_transient(const Model& tmm) {
    auto solver = std::make_unique<CrankNicolson>(tmm);
    Settings settings;
    settings.output_name = "submodel_output";
    settings.output_attributes = {DataModelAttribute::T, DataModelAttribute::KL,
                                  DataModelAttribute::KR};
    solver->set_settings(settings);
    solver->set_simulation_time(0.0, end_time, time_step, output_interval);
    solver->initialize();
    solver->solve();
    return solver;
}

// Columns {1, 2} in ROOT and {1, 2} in "panel": the same numbers, coupled
// with different conductances (1 in ROOT, 3 in panel).
DataModel make_labelled_model() {
    const SubmodelId panel{1};
    DataModel model({1, 2, 1, 2}, {ROOT_SUBMODEL, ROOT_SUBMODEL, panel, panel},
                    {"root", "panel"});
    model.T().resize(2, 4);
    model.T().set_row(0, 0.0, Eigen::Vector4d(300.0, 310.0, 320.0, 340.0));
    model.T().set_row(1, 1.0, Eigen::Vector4d(301.0, 311.0, 321.0, 341.0));
    pycanha::SparseTimeSeries::SparseMatrixType matrix(4, 4);
    matrix.insert(0, 1) = 1.0;
    matrix.insert(1, 0) = 1.0;
    matrix.insert(2, 3) = 3.0;
    matrix.insert(3, 2) = 3.0;
    matrix.makeCompressed();
    model.conductive_couplings().push_back(0.0, matrix);
    model.conductive_couplings().push_back(1.0, matrix);
    return model;
}

// A radiative model of two diffusive nodes, 1 and 2, and a space node 3 in
// ROOT; with @p in_panel the diffusive nodes are in submodel "panel". Its
// solves use a tolerance their iterations can never meet.
Model make_unconverged(bool in_panel) {
    auto tmm = std::make_shared<ThermalMathematicalModel>("unconverged");
    const SubmodelId panel = tmm->add_submodel("panel");
    const SubmodelId plate = in_panel ? panel : ROOT_SUBMODEL;
    for (const NodeNum number : {NodeNum{1}, NodeNum{2}}) {
        pycanha::Node node(number);
        node.set_T(250.0);
        node.set_C(1.0);
        node.set_qi(2.0);
        tmm->add_node(node, plate);
    }
    pycanha::Node space(3);
    space.set_type('B');
    space.set_T(3.0);
    tmm->add_node(space);
    tmm->add_conductive_coupling(1, 2, conductance, plate, plate);
    tmm->add_radiative_coupling(1, 3, 1.0, plate, ROOT_SUBMODEL);
    tmm->add_radiative_coupling(2, 3, 1.0, plate, ROOT_SUBMODEL);
    return tmm;
}

Settings unreachable_tolerance() {
    Settings settings;
    settings.tolerance = 1e-12;
    settings.max_iterations = 1;
    return settings;
}

}  // namespace

TEST_CASE("A transient labels its output by number and submodel",
          "[solver][submodels]") {
    const TwoSubmodels model;
    const auto solver = solve_transient(model.tmm);
    const DataModel& output = solver->output_model();

    // Internal order: ROOT diffusive, panel diffusive, then the boundary.
    REQUIRE(output.node_numbers() == std::vector<Index>{1, 2, 1, 2, 3});
    REQUIRE(output.node_submodels() ==
            std::vector<SubmodelId>{ROOT_SUBMODEL, ROOT_SUBMODEL, model.panel,
                                    model.panel, ROOT_SUBMODEL});
    REQUIRE(output.submodel_names() ==
            std::vector<std::string>{"root", "panel"});
}

TEST_CASE("Output names survive a later rename or removal",
          "[solver][submodels]") {
    const TwoSubmodels model;
    const auto solver = solve_transient(model.tmm);
    const SubmodelId spare = model.tmm->add_submodel("spare");
    model.tmm->rename_submodel(model.panel, "skin");
    const DataModel stored = solver->output_model();
    model.tmm->remove_submodel(model.panel);
    model.tmm->remove_submodel(spare);

    REQUIRE(stored.submodel_names() ==
            std::vector<std::string>{"root", "panel"});
    REQUIRE(stored.node_submodels().at(2) == model.panel);
}

TEST_CASE("An output names every submodel id, empty for a removed one",
          "[solver][submodels]") {
    const TwoSubmodels model;
    const SubmodelId gone = model.tmm->add_submodel("gone");
    const SubmodelId box = model.tmm->add_submodel("box");
    model.tmm->remove_submodel(gone);
    const auto solver = solve_transient(model.tmm);

    REQUIRE(solver->output_model().submodel_names() ==
            std::vector<std::string>{"root", "panel", "", "box"});
    REQUIRE(std::to_underlying(box) == 3);
}

TEST_CASE("Output flows by number and submodel match the model's flows",
          "[solver][submodels]") {
    const TwoSubmodels model;
    const auto solver = solve_transient(model.tmm);
    const DataModel& output = solver->output_model();
    const SubmodelId panel = model.panel;

    // At the end of the run the model holds the last stored temperatures.
    const double across =
        output.flow_conductive(2, 1, end_time, ROOT_SUBMODEL, panel)(0, 1);
    REQUIRE(across == Catch::Approx(model.tmm->flow_conductive(
                          2, 1, ROOT_SUBMODEL, panel)));
    const double inside_panel =
        output.flow_conductive(1, 2, end_time, panel, panel)(0, 1);
    REQUIRE(inside_panel ==
            Catch::Approx(model.tmm->flow_conductive(1, 2, panel, panel)));
    const double radiated =
        output.flow_radiative(2, 3, end_time, panel, ROOT_SUBMODEL)(0, 1);
    REQUIRE(radiated == Catch::Approx(model.tmm->flow_radiative(
                            2, 3, panel, ROOT_SUBMODEL)));

    // Without submodel arguments the numbers mean ROOT nodes.
    REQUIRE(output.flow_conductive(1, 2, end_time)(0, 1) ==
            Catch::Approx(model.tmm->flow_conductive(1, 2)));
    REQUIRE(output.flow_conductive(1, 2, end_time)(0, 1) != inside_panel);

    // Every output sample of the run, between nodes of both submodels.
    const Eigen::MatrixXd range = output.flow_conductive(
        {1, 2}, {3}, 0.0, end_time, panel, ROOT_SUBMODEL);
    REQUIRE(range.rows() == output.T().num_timesteps());
    REQUIRE(range(range.rows() - 1, 1) ==
            Catch::Approx(
                model.tmm->flow_conductive({1, 2}, {3}, panel, ROOT_SUBMODEL)));
}

TEST_CASE("Flows of a DataModel tell submodels with equal numbers apart",
          "[thermaldata][submodels]") {
    const DataModel model = make_labelled_model();
    const SubmodelId panel{1};

    // ROOT 1-2: 1 * (310 - 300); panel 1-2: 3 * (340 - 320).
    REQUIRE(model.flow_conductive(1, 2)(0, 1) == Catch::Approx(10.0));
    REQUIRE(model.flow_conductive(1, 2, panel, panel)(0, 1) ==
            Catch::Approx(60.0));
    REQUIRE(model.flow_conductive(1, 2, 1.0, panel, panel)(0, 1) ==
            Catch::Approx(60.0));
    REQUIRE(model.flow_conductive(std::vector<Index>{1}, std::vector<Index>{2},
                                  panel, panel)(0, 1) == Catch::Approx(60.0));
    REQUIRE(model.flow_conductive(1, 2, 0.0, 1.0, panel, panel).rows() == 2);
    // No coupling joins the two submodels.
    REQUIRE(model.flow_conductive(1, 2, ROOT_SUBMODEL, panel)(0, 1) ==
            Catch::Approx(0.0));
    REQUIRE_THROWS_AS(model.flow_conductive(1, 2, SubmodelId{2}, panel),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(model.flow_radiative(1, 2, panel, panel),
                      std::runtime_error);
}

TEST_CASE("A DataModel built from numbers puts every column in ROOT",
          "[thermaldata][submodels]") {
    DataModel model({10, 20});

    REQUIRE(model.node_submodels() ==
            std::vector<SubmodelId>{ROOT_SUBMODEL, ROOT_SUBMODEL});
    REQUIRE(model.submodel_names() == std::vector<std::string>{"root"});
    REQUIRE(DataModel().submodel_names() == std::vector<std::string>{"root"});

    model.set_node_numbers({1, 2, 3},
                           {ROOT_SUBMODEL, SubmodelId{2}, SubmodelId{2}},
                           {"root", "", "panel"});
    REQUIRE(model.node_submodels().at(1) == SubmodelId{2});
    model.set_node_numbers({5});
    REQUIRE(model.node_submodels() == std::vector<SubmodelId>{ROOT_SUBMODEL});
    REQUIRE(model.submodel_names() == std::vector<std::string>{"root"});
}

TEST_CASE("A DataModel refuses columns without a named submodel",
          "[thermaldata][submodels]") {
    DataModel model({10, 20});
    const SubmodelId panel{1};

    REQUIRE_THROWS_AS(model.set_node_numbers({1, 2}, {ROOT_SUBMODEL}, {"root"}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(model.set_node_numbers({1}, {panel}, {"root"}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(model.set_node_numbers({1}, {panel}, {"root", ""}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(DataModel({1}, {panel}, {"root"}), std::invalid_argument);
    // A refused call keeps the labels.
    REQUIRE(model.node_numbers() == std::vector<Index>{10, 20});
    REQUIRE(model.submodel_names() == std::vector<std::string>{"root"});
}

TEST_CASE("A non-converged node of a submodel is reported with its name",
          "[solver][submodels][report]") {
    const Model tmm = make_unconverged(/*in_panel=*/true);
    CrankNicolson solver(tmm);
    solver.set_settings(unreachable_tolerance());
    solver.set_simulation_time(0.0, 2.0 * time_step, time_step, 0.0);
    solver.initialize();
    solver.solve();
    const SolverReport& report = solver.report();

    REQUIRE(report.nonconverged.size() == 2);
    const auto& first = report.nonconverged.front();
    REQUIRE(first.submodel == tmm->submodel_id("panel"));
    REQUIRE(first.submodel_name == "panel");
    REQUIRE(report.to_string().contains(std::string("at node panel:") +
                                        std::to_string(first.node)));
    const auto dict = report.to_dict();
    REQUIRE(
        std::get<std::vector<std::string>>(dict.at("nonconverged.submodel")) ==
        std::vector<std::string>{"panel", "panel"});
}

TEST_CASE("A non-converged ROOT node is reported as root",
          "[solver][submodels][report]") {
    const Model tmm = make_unconverged(/*in_panel=*/false);
    pycanha::solvers::steady::SteadyState solver(tmm);
    solver.set_settings(unreachable_tolerance());
    solver.initialize();
    solver.solve();
    const SolverReport& report = solver.report();

    REQUIRE(report.nonconverged.size() == 1);
    REQUIRE(report.nonconverged.front().submodel == ROOT_SUBMODEL);
    REQUIRE_FALSE(report.to_string().contains("at node root:"));
    REQUIRE(std::get<std::vector<std::string>>(report.to_dict().at(
                "nonconverged.submodel")) == std::vector<std::string>{"root"});
}

TEST_CASE("Jacobian propagation labels its columns as the transient does",
          "[solver][submodels][jacobian]") {
    auto tmm = std::make_shared<ThermalMathematicalModel>("jacobian_panel");
    const SubmodelId panel = tmm->add_submodel("panel");
    pycanha::Node cell(1);
    cell.set_T(0.0);
    cell.set_C(1.0);
    cell.set_qi(1.0);
    tmm->add_node(cell, panel);
    pycanha::Node sink(2);
    sink.set_type('B');
    sink.set_T(1.0);
    tmm->add_node(sink, panel);
    tmm->add_conductive_coupling(1, 2, 1.0, panel, panel);
    tmm->parameters().add_parameter("k", 1.0);
    tmm->formulas().add_formula("GL(panel:1,panel:2)", "k");
    tmm->formulas().apply_formulas();
    tmm->formulas().parameters_with_derivatives().add_parameter("k");

    pycanha::solvers::sensitivity::JacobianPropagation solver(tmm);
    solver.set_simulation_time(0.0, 1.0, 0.1, 0.5);
    solver.initialize();
    solver.solve();
    const DataModel& output = solver.output_model();

    REQUIRE(output.node_numbers() == std::vector<Index>{1, 2});
    REQUIRE(output.node_submodels() == std::vector<SubmodelId>{panel, panel});
    REQUIRE(output.submodel_names() ==
            std::vector<std::string>{"root", "panel"});
    REQUIRE(output.jacobian().num_timesteps() >= 2);
}
