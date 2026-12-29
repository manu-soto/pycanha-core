#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstddef>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/crank_nicolson_set.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "solver_test_models.hpp"

// A CrankNicolsonSet steps several models of the same nodes together on
// shared factors: each case must end where its own CrankNicolson run ends.

namespace {

using pycanha::solvers::Backend;
using pycanha::solvers::IterationMethod;
using pycanha::solvers::Settings;
using pycanha::solvers::Storage;
using pycanha::solvers::transient::CrankNicolson;
using pycanha::solvers::transient::CrankNicolsonSet;
using pycanha::test_models::Model;

constexpr int plate_side = 6;
constexpr double end_time = 600.0;
constexpr double time_step = 10.0;
constexpr double output_interval = 100.0;
constexpr double tolerance = 1.0e-8;
// Each step of either run stops within the tolerance of its own solution.
constexpr double agreement = 1.0e-6;

Settings settings_for(Storage storage) {
    Settings settings;
    settings.storage = storage;
    if (storage == Storage::DENSE) {
        settings.backend =
            pycanha::MKL_ENABLED ? Backend::LAPACK : Backend::EIGEN;
    } else {
        settings.backend = pycanha::test_models::default_sparse_backend();
    }
    settings.tolerance = tolerance;
    settings.max_iterations = 100;
    settings.start_time = 0.0;
    settings.end_time = end_time;
    settings.time_step = time_step;
    settings.output_interval = output_interval;
    return settings;
}

// The radiative plate with case `index`'s loads and start: the cases differ
// in dissipation, start temperature and edge temperature.
Model plate_case(int index, int side = plate_side) {
    Model model = pycanha::test_models::make_plate(side, /*radiation=*/true);
    auto& nodes = model->nodes();
    const double scale = 1.0 + (0.5 * index);
    for (int node = 1; node <= side * side; ++node) {
        nodes.set_qi(node, 2.0 * scale);
    }
    pycanha::test_models::reset_temperatures(model, 250.0 + (15.0 * index));
    nodes.set_T(pycanha::test_models::boundary_node, 200.0 - (20.0 * index));
    return model;
}

// Node 1 (C = 50) - GL 2 - node 2 (C = 0, radiating to space) - GL 1 -
// node 3 at 200 K; `dissipation` on node 1.
Model arithmetic_case(double dissipation) {
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("arith");
    pycanha::Node diffusive(1);
    diffusive.set_T(300.0);
    diffusive.set_C(50.0);
    diffusive.set_qi(dissipation);
    pycanha::Node arithmetic(2);
    arithmetic.set_T(250.0);
    arithmetic.set_C(0.0);
    pycanha::Node sink(3);
    sink.set_type(pycanha::BOUNDARY_NODE);
    sink.set_T(200.0);
    pycanha::Node space(4);
    space.set_type(pycanha::BOUNDARY_NODE);
    space.set_T(3.0);
    model->add_node(diffusive);
    model->add_node(arithmetic);
    model->add_node(sink);
    model->add_node(space);
    model->add_conductive_coupling(1, 2, 2.0);
    model->add_conductive_coupling(2, 3, 1.0);
    model->add_radiative_coupling(2, 4, 0.05);
    return model;
}

struct SingleRun {
    Eigen::MatrixXd temperatures;
    int factorizations = 0;
};

// A case: builds its model (twice, once for each run).
using CaseBuilder = std::function<Model()>;

// The case run alone by CrankNicolson.
SingleRun run_alone(const CaseBuilder& build, const Settings& settings) {
    CrankNicolson solver(build());
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    return {.temperatures = solver.output_model().T().values(),
            .factorizations = solver.report().factorizations};
}

struct SetComparison {
    double largest_difference = 0.0;
    int single_factorizations = 0;
    int set_factorizations = 0;
    bool converged = false;
    bool same_outputs = true;
    bool gpu = false;
    int gpu_refusals = 0;
};

// The cases run by a set and each alone.
SetComparison compare_with_single_runs(const std::vector<CaseBuilder>& builders,
                                       const Settings& settings,
                                       bool gpu = false) {
    SetComparison result;
    std::vector<SingleRun> single;
    std::vector<Model> cases;
    single.reserve(builders.size());
    cases.reserve(builders.size());
    for (const auto& build : builders) {
        single.push_back(run_alone(build, settings));
        result.single_factorizations += single.back().factorizations;
        cases.push_back(build());
    }
    CrankNicolsonSet set(cases);
    set.set_settings(settings);
    set.use_gpu(gpu);
    set.initialize();
    set.solve();
    result.converged = set.converged();
    result.set_factorizations = set.set_report().factorizations;
    result.gpu = set.set_report().gpu;
    result.gpu_refusals = set.set_report().gpu_refusals;
    for (std::size_t index = 0; index < cases.size(); ++index) {
        const Eigen::MatrixXd& together = set.output_model(index).T().values();
        const Eigen::MatrixXd& alone = single[index].temperatures;
        if (together.rows() != alone.rows() ||
            together.cols() != alone.cols()) {
            result.same_outputs = false;
            continue;
        }
        result.largest_difference =
            std::max(result.largest_difference,
                     (together - alone).cwiseAbs().maxCoeff());
    }
    return result;
}

std::vector<CaseBuilder> plate_cases(int count) {
    std::vector<CaseBuilder> builders;
    builders.reserve(static_cast<std::size_t>(count));
    for (int index = 0; index < count; ++index) {
        builders.emplace_back([index] { return plate_case(index); });
    }
    return builders;
}

void heater_after_50_s(pycanha::ThermalMathematicalModel* model) {
    static_cast<void>(
        model->nodes().set_qi(1, model->time > 50.0 ? 20.0 : 0.0));
}

// Halves the exchange of nodes 1 and 8 after 100 s.
void shade_after_100_s(pycanha::ThermalMathematicalModel* model) {
    if (model->time > 100.0) {
        model->radiative_couplings().set_coupling_value(1, 8, 0.001);
    }
}

// Halves it at the start of the first step only.
void shade_at_the_start(pycanha::ThermalMathematicalModel* model) {
    model->radiative_couplings().set_coupling_value(
        1, 8, model->time > 0.0 ? 0.002 : 0.001);
}

// Halves it between 110 s and 180 s only, between two outputs.
void shade_between_outputs(pycanha::ThermalMathematicalModel* model) {
    const bool shaded = model->time > 110.0 && model->time < 180.0;
    model->radiative_couplings().set_coupling_value(1, 8,
                                                    shaded ? 0.001 : 0.002);
}

// The plate of case `index` with the exchange of nodes 1 and 8 doubled.
Model plate_case_other_radiation(int index) {
    Model model = plate_case(index);
    model->radiative_couplings().set_coupling_value(1, 8, 0.004);
    return model;
}

// Four plates of 144 nodes: three blocks of the GPU inversion, with every
// step of it.
std::vector<CaseBuilder> larger_plate_cases() {
    constexpr int side = 12;
    constexpr int count = 4;
    std::vector<CaseBuilder> builders;
    builders.reserve(count);
    for (int index = 0; index < count; ++index) {
        builders.emplace_back([index] { return plate_case(index, side); });
    }
    return builders;
}

// The larger plates run with the shared factors on a GPU against their
// single runs; nothing when no device can take the factors.
std::optional<SetComparison> gpu_comparison() {
    if (!pycanha::radiative::is_available()) {
        return std::nullopt;
    }
    SetComparison result = compare_with_single_runs(
        larger_plate_cases(), settings_for(Storage::DENSE), /*gpu=*/true);
    if (!result.gpu && result.gpu_refusals == 0) {
        return std::nullopt;
    }
    return result;
}

}  // namespace

TEST_CASE("CrankNicolsonSet ends each case where its own run ends",
          "[solver][crank_nicolson_set]") {
    const Storage storage = GENERATE(Storage::DENSE, Storage::SPARSE);
    const SetComparison result =
        compare_with_single_runs(plate_cases(4), settings_for(storage));
    REQUIRE(result.converged);
    REQUIRE(result.same_outputs);
    REQUIRE(result.largest_difference < agreement);
    // One factorization serves the four cases for many steps.
    REQUIRE(result.set_factorizations < result.single_factorizations);
}

TEST_CASE("CrankNicolsonSet keeps nodes without capacity in balance",
          "[solver][crank_nicolson_set]") {
    const Storage storage = GENERATE(Storage::DENSE, Storage::SPARSE);
    const std::vector<CaseBuilder> builders{
        [] { return arithmetic_case(5.0); },
        [] { return arithmetic_case(40.0); }};
    const SetComparison result =
        compare_with_single_runs(builders, settings_for(storage));
    REQUIRE(result.converged);
    REQUIRE(result.same_outputs);
    REQUIRE(result.largest_difference < agreement);
}

TEST_CASE("CrankNicolsonSet runs the callbacks of each case",
          "[solver][crank_nicolson_set]") {
    const std::vector<CaseBuilder> builders{
        [] { return plate_case(0); },
        [] {
            Model model = plate_case(1);
            model->c_extern_callback_solver_loop = &heater_after_50_s;
            model->c_callbacks_active = true;
            return model;
        }};
    const SetComparison result =
        compare_with_single_runs(builders, settings_for(Storage::DENSE));
    REQUIRE(result.converged);
    REQUIRE(result.largest_difference < agreement);
}

// The solves of several right-hand sides may round each column a little
// differently, so equal cases agree to round-off, not bit for bit.
TEST_CASE("CrankNicolsonSet gives equal cases equal results",
          "[solver][crank_nicolson_set]") {
    constexpr double round_off = 1.0e-9;
    const std::vector<Model> cases{plate_case(1), plate_case(1), plate_case(1)};
    CrankNicolsonSet set(cases);
    set.set_settings(settings_for(Storage::DENSE));
    set.initialize();
    set.solve();
    REQUIRE(set.converged());
    const Eigen::MatrixXd& first = set.output_model(0).T().values();
    const double second =
        (set.output_model(1).T().values() - first).cwiseAbs().maxCoeff();
    const double third =
        (set.output_model(2).T().values() - first).cwiseAbs().maxCoeff();
    REQUIRE(second < round_off);
    REQUIRE(third < round_off);
    // The three cases go through each application together.
    const auto& report = set.set_report();
    REQUIRE(report.applications > 0);
    REQUIRE(report.right_hand_sides > 2 * report.applications);
}

TEST_CASE("CrankNicolsonSet shares equal radiative couplings only",
          "[solver][crank_nicolson_set]") {
    const bool equal = GENERATE(true, false);
    std::vector<CaseBuilder> builders = plate_cases(3);
    if (!equal) {
        builders[2] = [] { return plate_case_other_radiation(2); };
    }
    std::vector<Model> cases;
    cases.reserve(builders.size());
    std::ranges::transform(builders, std::back_inserter(cases),
                           [](const CaseBuilder& build) { return build(); });
    CrankNicolsonSet set(cases);
    set.set_settings(settings_for(Storage::DENSE));
    set.initialize();
    REQUIRE(set.set_report().shared_radiation == equal);
    // Either way each case ends where its own run ends.
    const SetComparison result =
        compare_with_single_runs(builders, settings_for(Storage::DENSE));
    REQUIRE(result.converged);
    REQUIRE(result.largest_difference < agreement);
}

TEST_CASE("CrankNicolsonSet stops when a shared radiative coupling changes",
          "[solver][crank_nicolson_set]") {
    const auto callback = GENERATE(&shade_after_100_s, &shade_between_outputs,
                                   &shade_at_the_start);
    std::vector<Model> cases{plate_case(0), plate_case(1)};
    cases[1]->c_extern_callback_solver_loop = callback;
    cases[1]->c_callbacks_active = true;
    CrankNicolsonSet set(cases);
    set.set_settings(settings_for(Storage::SPARSE));
    set.initialize();
    REQUIRE(set.set_report().shared_radiation);
    REQUIRE_THROWS_AS(set.solve(), std::runtime_error);
    REQUIRE_FALSE(set.converged());
}

// The shared factors in FP32 on a GPU: the Krylov iteration, in FP64, still
// takes each case to its own run's temperatures.
TEST_CASE("CrankNicolsonSet shares its factors on a GPU",
          "[solver][crank_nicolson_set][gpu]") {
    const std::optional<SetComparison> result = gpu_comparison();
    if (!result.has_value()) {
        SUCCEED("no GPU device the shared factors can use");
        return;
    }
    // The GPU took every factorization.
    REQUIRE((result->gpu && result->gpu_refusals == 0));
    REQUIRE(result->converged);
    REQUIRE(result->same_outputs);
    REQUIRE(result->largest_difference < agreement);
}

TEST_CASE("CrankNicolsonSet refuses a list it cannot run",
          "[solver][crank_nicolson_set]") {
    using Cases = std::vector<Model>;
    REQUIRE_THROWS_AS(CrankNicolsonSet(Cases{}), std::invalid_argument);
    const Model model = plate_case(0);
    REQUIRE_THROWS_AS(CrankNicolsonSet(Cases{model, model}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(CrankNicolsonSet(Cases{model, nullptr}),
                      std::invalid_argument);
    CrankNicolsonSet set(Cases{model, plate_case(1)});
    REQUIRE_THROWS_AS(set.solve(), std::invalid_argument);
}

TEST_CASE("CrankNicolsonSet refuses cases with other nodes",
          "[solver][crank_nicolson_set]") {
    using Cases = std::vector<Model>;
    const Model larger = pycanha::test_models::make_plate(plate_side + 1,
                                                          /*radiation=*/true);
    CrankNicolsonSet set(Cases{plate_case(0), larger});
    set.set_settings(settings_for(Storage::SPARSE));
    REQUIRE_THROWS_AS(set.initialize(), std::invalid_argument);
}

TEST_CASE("CrankNicolsonSet refuses ESATAN's iteration",
          "[solver][crank_nicolson_set]") {
    using Cases = std::vector<Model>;
    CrankNicolsonSet set(Cases{plate_case(0), plate_case(1)});
    Settings settings = settings_for(Storage::SPARSE);
    settings.iteration_method = IterationMethod::ESATAN;
    set.set_settings(settings);
    REQUIRE_THROWS_AS(set.initialize(), std::invalid_argument);
}

TEST_CASE("CrankNicolsonSet refuses adaptive time steps",
          "[solver][crank_nicolson_set]") {
    using Cases = std::vector<Model>;
    CrankNicolsonSet set(Cases{plate_case(0), plate_case(1)});
    Settings settings = settings_for(Storage::SPARSE);
    settings.time_step_mode = pycanha::solvers::TimeStepMode::ADAPTIVE;
    set.set_settings(settings);
    REQUIRE_THROWS_AS(set.initialize(), std::invalid_argument);
}

TEST_CASE("CrankNicolsonSet shares dense factors unless told otherwise",
          "[solver][crank_nicolson_set]") {
    const std::vector<Model> cases{plate_case(0), plate_case(1)};
    CrankNicolsonSet set(cases);
    Settings settings = settings_for(Storage::SPARSE);
    settings.storage.reset();
    settings.backend.reset();
    set.set_settings(settings);
    set.initialize();
    // Dense in builds with MKL; the settings as set keep no storage.
    const auto resolved = set.resolved_settings();
    REQUIRE(resolved.storage ==
            (pycanha::MKL_ENABLED ? Storage::DENSE : Storage::SPARSE));
    REQUIRE_FALSE(set.settings().storage.has_value());
    if (pycanha::MKL_ENABLED) {
        // The default runs (without MKL nothing changed).
        set.solve();
        REQUIRE(set.converged());
    }

    // A storage or a backend set by the user stays (a new set: an
    // initialized one refuses a change of storage).
    const std::vector<Model> other_cases{plate_case(0), plate_case(1)};
    CrankNicolsonSet sparse(other_cases);
    sparse.set_settings(settings_for(Storage::SPARSE));
    sparse.initialize();
    REQUIRE(sparse.resolved_settings().storage == Storage::SPARSE);
}

TEST_CASE("CrankNicolsonSet keeps sparse factors for large sparse cases",
          "[solver][crank_nicolson_set]") {
    // 4096 nodes with a few couplings each: above the size dense storage
    // takes whatever the coupling.
    constexpr int side = 64;
    const std::vector<Model> cases{plate_case(0, side), plate_case(1, side)};
    CrankNicolsonSet set(cases);
    Settings settings = settings_for(Storage::SPARSE);
    settings.storage.reset();
    settings.backend.reset();
    set.set_settings(settings);
    set.initialize();
    REQUIRE(set.resolved_settings().storage == Storage::SPARSE);
}
