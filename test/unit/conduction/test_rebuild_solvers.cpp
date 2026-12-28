// Solvers initialised before a build into a model that is not empty: they go
// on without initialize() when only values were written.

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/jacobian_propagation.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/nodesources.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "rebuild_fixtures.hpp"

namespace {

using pycanha::EntitiesHelper;
using pycanha::GeneratedFormula;
using pycanha::NodeAttribute;
using pycanha::Origin;
using pycanha::solvers::ModelChangedError;
using pycanha::solvers::Settings;
using pycanha::solvers::Solver;
using pycanha::solvers::SolverType;
using pycanha::solvers::Storage;
using pycanha::solvers::steady::SteadyState;
using pycanha::test_rebuild::add_nodes;
using pycanha::test_rebuild::plate_mesh;
using pycanha::test_rebuild::PlateModel;
using pycanha::test_rebuild::steady_settings;

// One solver with the settings that change what it keeps between solves.
struct Case {
    std::string name;
    SolverType type = SolverType::STEADY_STATE;
    Storage storage = Storage::SPARSE;
    bool reuse_factors = false;
    bool fixed_couplings = false;
};

std::vector<Case> cases() {
    std::vector<Case> all;
    for (const auto type :
         {SolverType::STEADY_STATE, SolverType::CRANK_NICOLSON,
          SolverType::JACOBIAN_PROPAGATION}) {
        const std::string name(pycanha::solvers::to_string(type));
        all.push_back({.name = name, .type = type});
        all.push_back({.name = name + ", dense",
                       .type = type,
                       .storage = Storage::DENSE});
        all.push_back({.name = name + ", fixed couplings",
                       .type = type,
                       .fixed_couplings = true});
        if (pycanha::MKL_ENABLED) {
            all.push_back({.name = name + ", reused factors",
                           .type = type,
                           .reuse_factors = true});
        }
    }
    return all;
}

// A 4 x 3 plate heated at node 1 and coupled at node 12 to a boundary node,
// by a formula of the parameter k, which the Jacobian solver differentiates.
std::unique_ptr<PlateModel> heated_plate() {
    auto plate = std::make_unique<PlateModel>(plate_mesh(
        {0.0, 0.25, 0.5, 0.75, 1.0}, {0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0}));
    static_cast<void>(plate->build());
    static_cast<void>(add_nodes(plate->nodes(), 'B', {100}, 300.0));
    plate->gl().add_coupling(12, 100, 0.5);
    plate->tmm->parameters().add_parameter("k", 0.5);
    plate->formulas().add_formula("GL(12,100)", "k");
    plate->formulas().parameters_with_derivatives().add_parameter("k");
    REQUIRE(plate->nodes().set_qi(1, 10.0));
    return plate;
}

std::unique_ptr<Solver> make_solver(const Case& solver_case,
                                    const PlateModel& plate) {
    std::unique_ptr<Solver> solver;
    Settings settings = steady_settings();
    if (solver_case.type == SolverType::STEADY_STATE) {
        solver = std::make_unique<SteadyState>(plate.tmm);
    } else {
        settings.start_time = 0.0;
        settings.end_time = 10.0;
        settings.time_step = 1.0;
        settings.output_interval = 5.0;
        if (solver_case.type == SolverType::CRANK_NICOLSON) {
            solver =
                std::make_unique<pycanha::solvers::transient::CrankNicolson>(
                    plate.tmm);
        } else {
            solver = std::make_unique<
                pycanha::solvers::sensitivity::JacobianPropagation>(plate.tmm);
        }
    }
    settings.storage = solver_case.storage;
    settings.reuse_factors = solver_case.reuse_factors;
    settings.fixed_couplings = solver_case.fixed_couplings;
    solver->set_settings(settings);
    return solver;
}

void restart(PlateModel& plate) {
    for (int number = 1; number <= 12; ++number) {
        REQUIRE(plate.nodes().set_T(number, 290.0));
    }
}

std::vector<double> temperatures(PlateModel& plate) {
    return plate.nodes().get_values(NodeAttribute::T);
}

double largest_difference(const std::vector<double>& a,
                          const std::vector<double>& b) {
    REQUIRE(a.size() == b.size());
    double largest = 0.0;
    for (std::size_t node = 0; node < a.size(); ++node) {
        largest = std::max(largest, std::abs(a[node] - b[node]));
    }
    return largest;
}

// The heated plate with a formula of the builder on its coupling (1, 2).
std::unique_ptr<PlateModel> plate_with_builder_formula() {
    auto plate = heated_plate();
    const std::array<GeneratedFormula, 1> formula{GeneratedFormula{
        .target = EntitiesHelper(*plate->tmm).conductive_coupling(1, 2),
        .expression = "8 * k"}};
    static_cast<void>(plate->formulas().add_generated_formulas(
        Origin::conduction_builder, formula));
    return plate;
}

// An initialised solver that already solved, after a rebuild in place that
// removed the builder's formula.
std::unique_ptr<Solver> solver_before_the_formula_went(const Case& solver_case,
                                                       PlateModel& plate) {
    auto solver = make_solver(solver_case, plate);
    solver->initialize();
    solver->solve();
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(4.0));
    const auto report = plate.build();
    REQUIRE(report.existing.in_place);
    REQUIRE(report.existing.formulas_removed == 1U);
    return solver;
}

}  // namespace

TEST_CASE("rebuild in place: every solver goes on without initialize()",
          "[conduction][rebuild][solver]") {
    const auto solver_case = GENERATE(from_range(cases()));
    INFO(solver_case.name);
    const auto plate = heated_plate();
    const auto solver = make_solver(solver_case, *plate);
    restart(*plate);
    solver->initialize();
    solver->solve();
    const std::vector<double> before = temperatures(*plate);

    REQUIRE(plate->reshape(2.0).existing.in_place);
    REQUIRE(solver->is_initialized());
    restart(*plate);
    solver->solve();
    REQUIRE(solver->converged());
    REQUIRE(largest_difference(temperatures(*plate), before) > 0.1);

    const auto same = heated_plate();
    REQUIRE(same->reshape(2.0).existing.in_place);
    const auto fresh = make_solver(solver_case, *same);
    restart(*same);
    fresh->initialize();
    fresh->solve();
    REQUIRE(largest_difference(temperatures(*plate), temperatures(*same)) <
            1e-7);
}

TEST_CASE("rebuild in place: a value of the builder that a formula writes",
          "[conduction][rebuild][solver]") {
    // The builder's value is on the coupling when the solve starts, and the
    // formula's again before the couplings are read, which with fixed
    // couplings happens once.
    const bool fixed = GENERATE(false, true);
    INFO("fixed couplings " << fixed);
    const auto plate = heated_plate();
    plate->formulas().add_formula("GL(1,2)", "4 * k");
    const auto solver =
        make_solver({.name = "steady", .fixed_couplings = fixed}, *plate);
    solver->initialize();
    solver->solve();
    REQUIRE(plate->reshape(1.0).existing.in_place);
    const std::vector<double> before = temperatures(*plate);
    REQUIRE(plate->gl().get_coupling_value(1, 2) != Catch::Approx(2.0));
    solver->solve();
    REQUIRE(plate->gl().get_coupling_value(1, 2) == Catch::Approx(2.0));
    REQUIRE(largest_difference(temperatures(*plate), before) < 1e-7);
}

TEST_CASE("rebuild in place: solvers go on after the builder's formulas went",
          "[conduction][rebuild][solver]") {
    const auto solver_case = GENERATE(from_range(cases()));
    if (solver_case.type == SolverType::JACOBIAN_PROPAGATION) {
        return;
    }
    INFO(solver_case.name);
    const auto plate = plate_with_builder_formula();
    const auto solver = solver_before_the_formula_went(solver_case, *plate);
    REQUIRE(solver->is_initialized());
    solver->solve();
    REQUIRE(plate->gl().get_coupling_value(1, 2) == Catch::Approx(4.0 / 3.0));
}

TEST_CASE("rebuild in place: JacobianPropagation refuses the formulas gone",
          "[conduction][rebuild][solver]") {
    // It read the formulas it differentiates in initialize().
    const auto plate = plate_with_builder_formula();
    const auto solver = solver_before_the_formula_went(
        {.name = "sensitivity", .type = SolverType::JACOBIAN_PROPAGATION},
        *plate);
    REQUIRE_FALSE(solver->is_initialized());
    REQUIRE_THROWS_AS(solver->solve(), ModelChangedError);
    solver->initialize();
    REQUIRE(solver->is_initialized());
    solver->solve();
    REQUIRE(plate->gl().get_coupling_value(1, 2) == Catch::Approx(4.0 / 3.0));
}
