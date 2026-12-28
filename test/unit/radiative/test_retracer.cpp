// NOLINTBEGIN(readability-function-cognitive-complexity)
#include <spdlog/common.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/gebhart.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/retracer.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/utils/log_record.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "retracer_fixtures.hpp"

namespace {

namespace rad = pycanha::radiative;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::GeometryModel;
using pycanha::gmm::OpticalMaterial;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;
using pycanha::solvers::Settings;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;
using pycanha::test_retracer::add_paint_table;
using pycanha::test_retracer::converging;
using pycanha::test_retracer::eps_high;
using pycanha::test_retracer::eps_low;
using pycanha::test_retracer::few_ray_options;
using pycanha::test_retracer::make_lone_plate;
using pycanha::test_retracer::make_tmm;
using pycanha::test_retracer::Model;
using pycanha::test_retracer::one_sided;
using pycanha::test_retracer::paint;
using pycanha::test_retracer::paint_emissivity;
using pycanha::test_retracer::space_node;
using pycanha::test_retracer::space_temperature;
using pycanha::test_retracer::t_high;
using pycanha::test_retracer::t_low;

// The largest relative difference between the retraced couplings of a
// closed unit cube and the Gebhart method on the same faces. Side 1 faces
// inward and every wall is one node at its own temperature: floor 1,
// ceiling 2, x = 0 3, x = 1 4, y = 0 5, y = 1 6. Each wall is split into
// `divisions` x `divisions` faces, because the Gebhart method takes the
// radiosity of a face as uniform, which a whole wall is not (6 % off on the
// opposite walls). The reference takes its view factors from the first-hit
// kernel, with its own seed.
double box_gebhart_deviation(rad::Device& device, int divisions,
                             std::uint64_t rays_per_face) {
    const std::array<Rectangle, 6> walls{
        Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        Rectangle({0.0, 0.0, 1.0}, {0.0, 1.0, 1.0}, {1.0, 0.0, 1.0}),
        Rectangle({0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}),
        Rectangle({1.0, 0.0, 0.0}, {1.0, 0.0, 1.0}, {1.0, 1.0, 0.0}),
        Rectangle({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}),
        Rectangle({0.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 1.0})};
    std::vector<double> grid;
    for (int point = 0; point <= divisions; ++point) {
        grid.push_back(static_cast<double>(point) / divisions);
    }
    auto gmm = std::make_shared<GeometryModel>("box");
    const auto material = paint();
    for (std::size_t wall = 0; wall < walls.size(); ++wall) {
        ThermalMesh mesh(grid, grid);
        mesh.set_side1_optical(material);
        mesh.set_node1_start(static_cast<pycanha::NodeNum>(wall + 1));
        mesh.set_radiative_active_side(ActiveSide::Side1);
        gmm->add(std::make_shared<GeometryItem>(
            "wall_" + std::to_string(wall), walls.at(wall), std::move(mesh)));
    }
    const std::array<std::pair<int, double>, 6> nodes{{{1, 250.0},
                                                       {2, 280.0},
                                                       {3, 310.0},
                                                       {4, 340.0},
                                                       {5, 370.0},
                                                       {6, 300.0}}};
    auto model = make_tmm(nodes);
    add_paint_table(*model);

    rad::RetracerOptions options;
    options.trace.rays_per_face = rays_per_face;
    options.trace.seed = 7;
    // Only the trace at the current temperatures is compared.
    options.pattern_states.clear();
    rad::RadiativeRetracer retracer(device, gmm, model, space_node, options);
    retracer.initialize();
    // Closed: only rays slipping through the edges reach space.
    CHECK(retracer.statistics().space_total < 1e-3);

    rad::RadiativeScene scene(device, gmm->mesh_parts(), gmm->material_table());
    rad::VfAccumulator view_factors(scene);
    rad::TraceSettings trace = options.trace;
    trace.seed = 11;
    scene.accumulate_vf(view_factors, trace);
    const auto& node_numbers = gmm->mesh().node_numbers;
    const std::vector<pycanha::NodeNum> face_nodes(node_numbers.begin(),
                                                   node_numbers.end());
    Eigen::VectorXd emissivity =
        Eigen::VectorXd::Ones(static_cast<Eigen::Index>(face_nodes.size()));
    for (std::size_t face = 0; face < face_nodes.size(); ++face) {
        if (face_nodes[face] != pycanha::gmm::NO_NODE) {
            const double temperature =
                nodes.at(static_cast<std::size_t>(face_nodes[face] - 1)).second;
            emissivity(static_cast<Eigen::Index>(face)) =
                paint_emissivity(temperature);
        }
    }
    const rad::SparseMatrix gebhart = rad::gebhart_node_factors(
        view_factors.result().vf, emissivity, face_nodes, scene.face_areas());

    double deviation = 0.0;
    for (int first = 0; first < 6; ++first) {
        for (int second = first + 1; second < 6; ++second) {
            const double expected = gebhart.coeff(first, second);
            const double traced =
                model->radiative_couplings().get_coupling_value(first + 1,
                                                                second + 1);
            deviation =
                std::max(deviation, std::abs(traced - expected) / expected);
        }
    }
    return deviation;
}

}  // namespace

TEST_CASE("A lone plate follows its emissivity table",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    const auto gmm = make_lone_plate();
    const std::array<std::pair<int, double>, 1> nodes{{{1, 300.0}}};
    auto model = make_tmm(nodes);
    add_paint_table(*model);
    constexpr double dissipation = 200.0;
    model->nodes().set_qi(1, dissipation);
    // A coupling of an earlier trace that this geometry does not produce, to
    // a node without geometry: the retracer owns it too.
    pycanha::Node radiator(50);
    radiator.set_type(pycanha::BOUNDARY_NODE);
    radiator.set_T(300.0);
    model->add_node(radiator);
    const std::vector<pycanha::NodeNum> plate_node{1};
    const std::vector<pycanha::NodeNum> radiator_node{50};
    const std::vector<double> earlier{0.1};
    REQUIRE(model
                ->add_radiative_couplings(plate_node, radiator_node, earlier,
                                          pycanha::CouplingMerge::OVERWRITE,
                                          pycanha::Origin::radiative)
                .accepted == 1U);

    auto retracer = std::make_shared<rad::RadiativeRetracer>(
        device, gmm, model, space_node, few_ray_options());
    retracer->initialize();
    REQUIRE(retracer->is_initialized());
    REQUIRE(retracer->statistics().faces_without_node == 0);
    // No other face: everything the plate emits leaves to space.
    REQUIRE(model->radiative_couplings().get_coupling_value(1, space_node) ==
            Catch::Approx(paint_emissivity(300.0)).epsilon(1e-6));
    REQUIRE(model->radiative_couplings().get_coupling_value(1, 50) == 0.0);

    SECTION("steady state") {
        SteadyState solver(model);
        solver.set_settings(converging(100, 1e-6));
        solver.set_retracer(retracer);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        REQUIRE(solver.report().retraces > 0);
        REQUIRE(solver.report().overflow_couplings == 0);

        const double temperature = model->nodes().get_T(1);
        const double emitted =
            pycanha::STF_BOLTZ * paint_emissivity(temperature) *
            (std::pow(temperature, 4) - std::pow(space_temperature, 4));
        REQUIRE(emitted == Catch::Approx(dissipation).epsilon(1e-5));
        REQUIRE(
            model->radiative_couplings().get_coupling_value(1, space_node) ==
            Catch::Approx(paint_emissivity(temperature)).epsilon(1e-5));
    }

    SECTION("transient, against the same coupling as a formula") {
        auto reference = make_tmm(nodes);
        add_paint_table(*reference);
        reference->nodes().set_qi(1, dissipation);
        reference->add_radiative_coupling(1, space_node, 0.5);
        reference->formulas().add_formula("GR(1,1000)", "eps_paint(T1)");

        const auto run =
            [](const Model& tmm,
               const std::shared_ptr<rad::RadiativeRetracer>& with) {
                CrankNicolson solver(tmm);
                Settings settings = converging(50, 1e-6);
                settings.output_name = "plate_run";
                solver.set_settings(settings);
                solver.set_simulation_time(0.0, 2000.0, 50.0, 50.0);
                solver.set_retracer(with);
                solver.initialize();
                solver.solve();
                return solver.report();
            };
        const auto traced = run(model, retracer);
        const auto formula = run(reference, nullptr);
        REQUIRE(traced.converged());
        REQUIRE(formula.converged());
        REQUIRE(traced.retraces > 0);
        REQUIRE(std::abs(model->nodes().get_T(1) -
                         reference->nodes().get_T(1)) < 1e-4);
    }

    SECTION("a positive retrace_dT traces less") {
        const auto transient_retraces = [&](rad::RetraceThreshold threshold) {
            const std::array<std::pair<int, double>, 1> plate{{{1, 300.0}}};
            auto tmm = make_tmm(plate);
            add_paint_table(*tmm);
            tmm->nodes().set_qi(1, dissipation);
            rad::RetracerOptions options = few_ray_options();
            options.pattern_states.clear();
            options.retrace_dT = std::move(threshold);
            auto tracer = std::make_shared<rad::RadiativeRetracer>(
                device, gmm, tmm, space_node, options);
            tracer->initialize();
            CrankNicolson solver(tmm);
            Settings settings = converging(50, 1e-3);
            settings.output_name = "threshold_run";
            solver.set_settings(settings);
            solver.set_simulation_time(0.0, 2000.0, 50.0, 50.0);
            solver.set_retracer(tracer);
            solver.initialize();
            solver.solve();
            REQUIRE(solver.converged());
            return solver.report().retraces;
        };
        const int every_change = transient_retraces(0.0);
        const int uniform = transient_retraces(5.0);
        const int per_node =
            transient_retraces(std::map<pycanha::NodeNum, double>{{1, 5.0}});
        REQUIRE(uniform < every_change);
        REQUIRE(per_node == uniform);
    }

    SECTION("a second initialize() adds nothing and warns of nothing") {
        const auto before = model->status();
        static_cast<void>(pycanha::drain_log_records());
        retracer->initialize();
        const auto log = pycanha::drain_log_records();
        REQUIRE(model->status().structure == before.structure);
        // The INFO line of initialize() shows that the log was captured.
        REQUIRE_FALSE(log.records.empty());
        REQUIRE(std::ranges::none_of(
            log.records, [](const pycanha::LogRecord& record) {
                return record.level >= spdlog::level::warn;
            }));
        REQUIRE(
            model->radiative_couplings().get_coupling_value(1, space_node) ==
            Catch::Approx(paint_emissivity(300.0)).epsilon(1e-6));
    }

    SECTION("a value of the user stays") {
        auto& couplings = model->radiative_couplings();
        couplings.set_coupling_value(1, space_node, 0.5);
        couplings.set_coupling_value(1, 50, 0.2);
        retracer->initialize();
        REQUIRE(couplings.get_coupling_value(1, space_node) == 0.5);
        SteadyState solver(model);
        solver.set_settings(converging(100, 1e-6));
        solver.set_retracer(retracer);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        REQUIRE(solver.report().retraces > 0);
        REQUIRE(couplings.get_coupling_value(1, space_node) == 0.5);
        REQUIRE(couplings.get_coupling_value(1, 50) == 0.2);
        REQUIRE(couplings.source(1, space_node) == pycanha::Origin::user);
    }

    SECTION("a formula on a coupling the retracer writes wins") {
        model->formulas().add_formula("GR(1,50)", 0.1);
        SteadyState solver(model);
        solver.set_settings(converging(100, 1e-6));
        solver.set_retracer(retracer);
        solver.initialize();
        solver.solve();
        REQUIRE(model->radiative_couplings().get_coupling_value(1, 50) ==
                Catch::Approx(0.1));
    }
}

TEST_CASE("A steep coating needs a relaxed steady state",
          "[radiative][gpu][retracer][relaxation]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    const auto gmm = make_lone_plate();
    // 0.15 at 250 K to 0.75 at 350 K: with 115 W the plate settles near
    // 280 K, where each plain iteration multiplies the temperature error by
    // -(T/4) (deps/dT)/eps = -1.27.
    constexpr double steep_low = 0.15;
    constexpr double steep_high = 0.75;
    constexpr double dissipation = 115.0;
    const auto steep = [&](double temperature) {
        const double clamped = std::clamp(temperature, 250.0, 350.0);
        return steep_low +
               ((steep_high - steep_low) * (clamped - 250.0) / 100.0);
    };
    const auto solve = [&](pycanha::solvers::RelaxationMode mode) {
        const std::array<std::pair<int, double>, 1> nodes{{{1, 300.0}}};
        auto model = make_tmm(nodes);
        model->parameters().add_table(
            "eps_paint",
            pycanha::LookupTable1D(Eigen::Vector2d(250.0, 350.0),
                                   Eigen::Vector2d(steep_low, steep_high)));
        model->nodes().set_qi(1, dissipation);
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, few_ray_options());
        retracer->initialize();
        SteadyState solver(model);
        // Above the noise of the traced couplings (float sums, about 1e-6
        // relative, 1e-4 K here), which the steep coating amplifies.
        Settings settings = converging(40, 1e-4);
        settings.relaxation_mode = mode;
        solver.set_settings(settings);
        solver.set_retracer(retracer);
        solver.initialize();
        solver.solve();
        return std::make_pair(solver.report(), model->nodes().get_T(1));
    };

    const auto [plain, plain_t] =
        solve(pycanha::solvers::RelaxationMode::FIXED);
    REQUIRE_FALSE(plain.converged());

    const auto [relaxed, temperature] =
        solve(pycanha::solvers::RelaxationMode::ADAPTIVE);
    INFO(relaxed.to_string());
    INFO("plain: " << plain.to_string());
    REQUIRE(relaxed.converged());
    REQUIRE(relaxed.min_relaxation < 1.0);
    // One retrace per iteration at most (retrace_dT = 0, the last one after
    // the converged solve).
    REQUIRE(relaxed.retraces <= relaxed.iterations);
    const double emitted =
        pycanha::STF_BOLTZ * steep(temperature) *
        (std::pow(temperature, 4) - std::pow(space_temperature, 4));
    REQUIRE(emitted == Catch::Approx(dissipation).epsilon(1e-5));
}

TEST_CASE("Retraced couplings of a closed box match the Gebhart method",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    // The measured difference is 0.45 %: the remaining non-uniformity of the
    // radiosity on 6 x 6 faces and the noise of 10 000 rays per face. A wrong
    // emissivity on one wall moves its couplings by several percent.
    REQUIRE(box_gebhart_deviation(device, 6, 10'000) < 0.01);
}

TEST_CASE("Only a node with an emissivity table triggers a new trace",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    // Two plates facing each other: 1 has the paint's table, 2 is gray.
    auto gmm = std::make_shared<GeometryModel>("plates");
    gmm->add(std::make_shared<GeometryItem>(
        "painted", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        one_sided(paint(), 1)));
    gmm->add(std::make_shared<GeometryItem>(
        "gray", Rectangle({0.0, 0.0, 0.5}, {0.0, 1.0, 0.5}, {1.0, 0.0, 0.5}),
        one_sided(std::make_shared<OpticalMaterial>("gray", 0.5, 0.5), 2)));

    const auto run = [&](pycanha::NodeNum heated,
                         rad::RetraceThreshold threshold) {
        const std::array<std::pair<int, double>, 2> nodes{
            {{1, 300.0}, {2, 300.0}}};
        auto model = make_tmm(nodes);
        add_paint_table(*model);
        // The other plate keeps its temperature.
        model->nodes().set_type(3 - heated, pycanha::BOUNDARY_NODE);
        model->nodes().set_qi(heated, 200.0);
        rad::RetracerOptions options = few_ray_options();
        options.pattern_states.clear();
        options.retrace_dT = std::move(threshold);
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, options);
        retracer->initialize();
        CrankNicolson solver(model);
        Settings settings = converging(50, 1e-6);
        settings.output_name = "two_plates";
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 500.0, 50.0, 50.0);
        solver.set_retracer(retracer);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        return std::pair{solver.report().retraces,
                         model->nodes().get_T(heated)};
    };

    // The gray plate moves and the painted one does not: no trace would give
    // other couplings. Naming the gray node traces again all the same, and
    // ends at the same temperature.
    const std::map<pycanha::NodeNum, double> both{{1, 0.0}, {2, 0.0}};
    const auto [gray_retraces, gray_temperature] = run(2, 0.0);
    const auto [named_retraces, named_temperature] = run(2, both);
    REQUIRE(gray_retraces == 0);
    REQUIRE(named_retraces > 0);
    REQUIRE(std::abs(gray_temperature - named_temperature) < 1e-5);
    REQUIRE(gray_temperature > 301.0);

    // The painted plate is followed when it is the one that moves.
    REQUIRE(run(1, 0.0).first > 0);
}

TEST_CASE("Couplings outside the pattern overflow and are written back",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    // Plate 1 (z = 0, facing up) is black to IR below 249 K and has an
    // emissivity of 0.8 above 251 K; plate 2 (z = 0.5, facing down) is
    // gray, 0.5. Plate 1 starts at 200 K and is heated.
    auto gmm = std::make_shared<GeometryModel>("plates");
    auto switching = std::make_shared<OpticalMaterial>("switching", 0.0, 0.3);
    switching->set_emissivity_ir_table("eps_switch");
    gmm->add(std::make_shared<GeometryItem>(
        "plate_1", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        one_sided(switching, 1)));
    gmm->add(std::make_shared<GeometryItem>(
        "plate_2", Rectangle({0.0, 0.0, 0.5}, {0.0, 1.0, 0.5}, {1.0, 0.0, 0.5}),
        one_sided(std::make_shared<OpticalMaterial>("gray", 0.5, 0.5), 2)));

    const std::array<std::pair<int, double>, 2> nodes{{{1, 200.0}, {2, 300.0}}};
    const auto run = [&](std::set<rad::PatternState> states) {
        auto model = make_tmm(nodes);
        model->parameters().add_table(
            "eps_switch", pycanha::LookupTable1D(Eigen::Vector2d(249.0, 251.0),
                                                 Eigen::Vector2d(0.0, 0.8)));
        model->nodes().set_C(1, 100.0);
        model->nodes().set_qi(1, 300.0);
        rad::RetracerOptions options = few_ray_options();
        options.pattern_states = std::move(states);
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, options);
        retracer->initialize();
        CrankNicolson solver(model);
        Settings settings = converging(100, 1e-6);
        settings.output_name = "overflow_run";
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 500.0, 10.0, 10.0);
        solver.set_retracer(retracer);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        return std::make_tuple(model, retracer, solver.report(),
                               solver.is_initialized());
    };

    // Traced only at 200 K, plate 1 couples to nothing.
    const auto [partial, partial_retracer, partial_report,
                partial_initialized] = run({});
    REQUIRE(partial_report.overflow_couplings == 2);
    REQUIRE(partial_report.overflow_share > 0.0);
    // Written back: the solver and the retracer need initialize() again.
    REQUIRE_FALSE(partial_initialized);
    REQUIRE_FALSE(partial_retracer->is_initialized());
    REQUIRE(partial->radiative_couplings().get_coupling_value(1, 2) > 0.0);
    REQUIRE(partial->radiative_couplings().get_coupling_value(1, space_node) >
            0.0);

    // The HIGH state finds every pair up front.
    const auto [complete, complete_retracer, complete_report,
                complete_initialized] = run({rad::PatternState::HIGH});
    REQUIRE(complete_report.overflow_couplings == 0);
    REQUIRE(complete_initialized);
    // The overflow load is exact at convergence.
    REQUIRE(std::abs(partial->nodes().get_T(1) - complete->nodes().get_T(1)) <
            1e-4);
    REQUIRE(std::abs(partial->nodes().get_T(2) - complete->nodes().get_T(2)) <
            1e-4);
}

TEST_CASE("The retracer checks the model and the tables",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    const auto gmm = make_lone_plate();
    const std::array<std::pair<int, double>, 1> nodes{{{1, 300.0}}};
    auto model = make_tmm(nodes);

    rad::RetracerOptions negative = few_ray_options();
    negative.retrace_dT = -1.0;
    REQUIRE_THROWS_AS(std::make_shared<rad::RadiativeRetracer>(
                          device, gmm, model, space_node, negative),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(std::make_shared<rad::RadiativeRetracer>(
                          device, nullptr, model, space_node),
                      std::invalid_argument);

    SECTION("a missing table") {
        rad::RadiativeRetracer retracer(device, gmm, model, space_node);
        REQUIRE_THROWS_AS(retracer.initialize(), std::invalid_argument);
    }
    SECTION("a missing space node") {
        add_paint_table(*model);
        rad::RadiativeRetracer retracer(device, gmm, model, 77);
        REQUIRE_THROWS_AS(retracer.initialize(), std::invalid_argument);
    }
    SECTION("linear extrapolation") {
        model->parameters().add_table(
            "eps_paint",
            pycanha::LookupTable1D(Eigen::Vector2d(t_low, t_high),
                                   Eigen::Vector2d(eps_low, eps_high),
                                   pycanha::InterpolationMethod::Linear,
                                   pycanha::ExtrapolationMethod::Linear));
        rad::RadiativeRetracer retracer(device, gmm, model, space_node);
        REQUIRE_THROWS_AS(retracer.initialize(), std::invalid_argument);
    }
    SECTION("a table that is periodic in the temperature") {
        model->parameters().add_table(
            "eps_paint",
            pycanha::LookupTable1D(Eigen::Vector2d(t_low, t_high),
                                   Eigen::Vector2d(eps_low, eps_low),
                                   pycanha::InterpolationMethod::Linear,
                                   pycanha::ExtrapolationMethod::Periodic));
        rad::RadiativeRetracer retracer(device, gmm, model, space_node);
        REQUIRE_THROWS_AS(retracer.initialize(), std::invalid_argument);
    }
    SECTION("IR properties adding up to more than 1") {
        add_paint_table(*model);
        auto shiny = std::make_shared<GeometryModel>("shiny");
        auto material = std::make_shared<OpticalMaterial>(
            "shiny", OpticalMaterial::Properties{0.2, 0.3, 0.0, 0.3, 0.0, 0.0});
        material->set_emissivity_ir_table("eps_paint");
        shiny->add(std::make_shared<GeometryItem>(
            "plate",
            Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
            one_sided(material, 1)));
        rad::RadiativeRetracer retracer(device, shiny, model, space_node);
        REQUIRE_THROWS_AS(retracer.initialize(), std::invalid_argument);
    }
    SECTION("a threshold on a node that is not in the model") {
        add_paint_table(*model);
        rad::RetracerOptions options = few_ray_options();
        options.retrace_dT = std::map<pycanha::NodeNum, double>{{42, 1.0}};
        rad::RadiativeRetracer retracer(device, gmm, model, space_node,
                                        options);
        REQUIRE_THROWS_AS(retracer.initialize(), std::invalid_argument);
    }
    SECTION("a face without a node is counted") {
        add_paint_table(*model);
        auto orphan = make_lone_plate();
        orphan->add(std::make_shared<GeometryItem>(
            "orphan",
            Rectangle({0.0, 0.0, 2.0}, {1.0, 0.0, 2.0}, {0.0, 1.0, 2.0}),
            one_sided(paint(), pycanha::gmm::NO_NODE)));
        rad::RadiativeRetracer retracer(device, orphan, model, space_node,
                                        few_ray_options());
        retracer.initialize();
        REQUIRE(retracer.statistics().faces_without_node == 1);
    }
    SECTION("an active face whose node is not in the model") {
        add_paint_table(*model);
        auto stray = std::make_shared<GeometryModel>("stray");
        stray->add(std::make_shared<GeometryItem>(
            "plate",
            Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
            one_sided(paint(), 77)));
        rad::RadiativeRetracer retracer(device, stray, model, space_node);
        REQUIRE_THROWS_AS(retracer.initialize(), std::invalid_argument);
    }
    SECTION("an inactive face whose node is not in the model") {
        // The table throws at the temperature a face without a node takes, so
        // this also checks that an inactive face reads no emissivity.
        model->parameters().add_table(
            "eps_paint",
            pycanha::LookupTable1D(Eigen::Vector2d(290.0, t_high),
                                   Eigen::Vector2d(eps_low, eps_high),
                                   pycanha::InterpolationMethod::Linear,
                                   pycanha::ExtrapolationMethod::Throw));
        pycanha::gmm::ThermalMesh mesh = one_sided(paint(), 1);
        mesh.set_side2_optical(paint());
        mesh.set_node2_start(77);
        auto plate = std::make_shared<GeometryModel>("plate");
        plate->add(std::make_shared<GeometryItem>(
            "plate",
            Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
            mesh));
        rad::RadiativeRetracer retracer(device, plate, model, space_node,
                                        few_ray_options());
        retracer.initialize();
        REQUIRE(retracer.statistics().faces_without_node == 0);
    }
    SECTION("a solve after a change of the model's structure") {
        add_paint_table(*model);
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, few_ray_options());
        retracer->initialize();
        const pycanha::Node extra(5);
        model->add_node(extra);
        SteadyState solver(model);
        solver.set_retracer(retracer);
        solver.initialize();
        REQUIRE_THROWS_AS(solver.solve(), pycanha::solvers::ModelChangedError);
    }
}

// NOLINTEND(readability-function-cognitive-complexity)
