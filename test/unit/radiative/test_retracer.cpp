// NOLINTBEGIN(readability-function-cognitive-complexity)
#include <spdlog/common.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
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
using pycanha::test_retracer::Geometry;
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

// A solver-loop callback that writes the paint's table again with the values
// it holds, as one that refreshes its data at every iteration would.
void rewrite_paint_table(pycanha::ThermalMathematicalModel* model) {
    static const std::vector<double> values{eps_low, eps_high};
    model->parameters().set_table_values("eps_paint", values);
}

// The values of a paint table of three points with its flat stretch raised,
// and a solver-loop callback that writes them.
constexpr std::array<double, 3> raised_paint{0.6, 0.6, eps_high};

void raise_paint_table(pycanha::ThermalMathematicalModel* model) {
    model->parameters().set_table_values("eps_paint", raised_paint);
}

// A solver-loop callback that raises the lower end of the paint's table.
void raise_paint_low_end(pycanha::ThermalMathematicalModel* model) {
    static const std::vector<double> values{0.9, eps_high};
    model->parameters().set_table_values("eps_paint", values);
}

// A closed unit cube, side 1 facing inward, each wall one node (1 to 6, in
// the order of box_gebhart_deviation) split into `divisions` x `divisions`
// faces; wall w takes materials[w]. With `node_per_face`, every face is a
// node of its own instead: wall w numbers its faces from w * 10000 + 1.
using WallMaterials = std::array<std::shared_ptr<OpticalMaterial>, 6>;

std::shared_ptr<GeometryModel> make_box(int divisions,
                                        const WallMaterials& materials,
                                        bool node_per_face = false) {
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
    for (std::size_t wall = 0; wall < walls.size(); ++wall) {
        ThermalMesh mesh(grid, grid);
        mesh.set_side1_optical(materials.at(wall));
        if (node_per_face) {
            mesh.set_node1_start(
                static_cast<pycanha::NodeNum>((wall * 10'000) + 1));
            mesh.set_node1_step(1);
        } else {
            mesh.set_node1_start(static_cast<pycanha::NodeNum>(wall + 1));
        }
        mesh.set_radiative_active_side(ActiveSide::Side1);
        gmm->add(std::make_shared<GeometryItem>(
            "wall_" + std::to_string(wall), walls.at(wall), std::move(mesh)));
    }
    return gmm;
}

WallMaterials painted_walls() {
    const auto material = paint();
    return {material, material, material, material, material, material};
}

// The walls' temperatures of the box tests.
constexpr std::array<std::pair<int, double>, 6> box_nodes{
    {{1, 250.0}, {2, 280.0}, {3, 310.0}, {4, 340.0}, {5, 370.0}, {6, 300.0}}};

// The couplings between the walls of a box model [m^2], 15 pairs.
std::array<double, 15> wall_couplings(const Model& model) {
    std::array<double, 15> couplings{};
    std::size_t pair = 0;
    for (int first = 1; first <= 6; ++first) {
        for (int second = first + 1; second <= 6; ++second) {
            couplings.at(pair++) =
                model->radiative_couplings().get_coupling_value(first, second);
        }
    }
    return couplings;
}

double largest_relative_difference(const std::array<double, 15>& values,
                                   const std::array<double, 15>& reference) {
    double difference = 0.0;
    for (std::size_t pair = 0; pair < values.size(); ++pair) {
        difference = std::max(difference,
                              std::abs(values.at(pair) - reference.at(pair)) /
                                  reference.at(pair));
    }
    return difference;
}

// The largest relative difference between the retraced couplings of a
// closed unit cube and the Gebhart method on the same faces. Side 1 faces
// inward and every wall is one node at its own temperature: floor 1,
// ceiling 2, x = 0 3, x = 1 4, y = 0 5, y = 1 6. Each wall is split into
// `divisions` x `divisions` faces, because the Gebhart method takes the
// radiosity of a face as uniform, which a whole wall is not (6 % off on the
// opposite walls). The reference takes its view factors from the first-hit
// kernel, with its own seed. `method` is the retracer's.
double box_gebhart_deviation(
    rad::Device& device, int divisions, std::uint64_t rays_per_face,
    rad::RetraceMethod method = rad::RetraceMethod::TRACE) {
    const auto gmm = make_box(divisions, painted_walls());
    const auto& nodes = box_nodes;
    auto model = make_tmm(nodes);
    add_paint_table(*model);

    rad::RetracerOptions options;
    options.trace.rays_per_face = rays_per_face;
    options.trace.seed = 7;
    // Only the trace at the current temperatures is compared.
    options.pattern_states.clear();
    options.method = method;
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

    SECTION("a callback writing the same table again lets it converge") {
        // Writing the values a table holds is no edit: no retrace, no veto.
        model->c_extern_callback_solver_loop = &rewrite_paint_table;
        model->c_callbacks_active = true;
        SteadyState solver(model);
        solver.set_settings(converging(100, 1e-6));
        solver.set_retracer(retracer);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        REQUIRE(solver.report().retraces <= solver.report().iterations);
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

TEST_CASE("Only the owners of tabled faces trigger a retrace",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    // Plate 1 (z = 0, facing up) is painted; plate 2 (z = 0.5, facing down)
    // is gray, 0.5, with no table. Plate 2 is heated.
    auto gmm = std::make_shared<GeometryModel>("plates");
    gmm->add(std::make_shared<GeometryItem>(
        "plate_1", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        one_sided(paint(), 1)));
    gmm->add(std::make_shared<GeometryItem>(
        "plate_2", Rectangle({0.0, 0.0, 0.5}, {0.0, 1.0, 0.5}, {1.0, 0.0, 0.5}),
        one_sided(std::make_shared<OpticalMaterial>("gray", 0.5, 0.5), 2)));
    const std::array<std::pair<int, double>, 2> nodes{{{1, 300.0}, {2, 250.0}}};

    const auto run = [&](char plate_1_type, rad::RetraceThreshold threshold,
                         std::optional<double> d_emissivity = 0.0) {
        auto model = make_tmm(nodes);
        add_paint_table(*model);
        model->nodes().set_type(1, plate_1_type);
        model->nodes().set_qi(1, 100.0);
        model->nodes().set_qi(2, 400.0);
        rad::RetracerOptions options = few_ray_options();
        options.pattern_states.clear();
        options.retrace_dT = std::move(threshold);
        options.retrace_d_emissivity = d_emissivity;
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, options);
        retracer->initialize();
        CrankNicolson solver(model);
        Settings settings = converging(50, 1e-6);
        settings.output_name = "owners_run";
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 500.0, 50.0, 50.0);
        solver.set_retracer(retracer);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        // Plate 2 moved: its temperature is not what makes a retrace.
        REQUIRE(std::abs(model->nodes().get_T(2) - 250.0) > 10.0);
        return std::make_pair(retracer->statistics(), solver.report().retraces);
    };

    SECTION("plate 1 held: nothing to trace again") {
        const auto [statistics, retraces] =
            run(pycanha::BOUNDARY_NODE, rad::RetraceThreshold{0.0});
        REQUIRE(statistics.checked_nodes == 1);
        REQUIRE(retraces == 0);
        REQUIRE(statistics.traces == statistics.initialize_traces);
    }
    SECTION("a listed node without a tabled face is not checked") {
        const auto [statistics, retraces] =
            run(pycanha::BOUNDARY_NODE,
                std::map<pycanha::NodeNum, double>{{1, 0.0}, {2, 0.0}});
        REQUIRE(statistics.checked_nodes == 1);
        REQUIRE(retraces == 0);
        const auto [untabled, untabled_retraces] =
            run(pycanha::DIFFUSIVE_NODE,
                std::map<pycanha::NodeNum, double>{{2, 0.0}});
        REQUIRE(untabled.checked_nodes == 0);
        REQUIRE(untabled_retraces == 0);
    }
    SECTION("plate 1 free: it traces again") {
        const auto [statistics, retraces] =
            run(pycanha::DIFFUSIVE_NODE, rad::RetraceThreshold{0.0});
        REQUIRE(statistics.checked_nodes == 1);
        REQUIRE(retraces > 0);
    }
    SECTION("without the emissivity test every radiating node is checked") {
        const auto [statistics, retraces] = run(
            pycanha::BOUNDARY_NODE, rad::RetraceThreshold{0.0}, std::nullopt);
        REQUIRE(statistics.checked_nodes == 2);
        REQUIRE(retraces > 0);
        const auto [listed, listed_retraces] =
            run(pycanha::BOUNDARY_NODE,
                std::map<pycanha::NodeNum, double>{{2, 0.0}}, std::nullopt);
        REQUIRE(listed.checked_nodes == 1);
        REQUIRE(listed_retraces > 0);
    }
}

TEST_CASE("A flat stretch of an emissivity table traces nothing",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    const auto gmm = make_lone_plate();
    // 0.5 up to 300 K, then up to 0.9 at 400 K.
    constexpr double flat = 0.5;
    const auto emitted = [](double emissivity, double temperature) {
        return pycanha::STF_BOLTZ * emissivity *
               (std::pow(temperature, 4) - std::pow(space_temperature, 4));
    };
    const auto make_model = [&](double dissipation) {
        const std::array<std::pair<int, double>, 1> nodes{{{1, 250.0}}};
        auto model = make_tmm(nodes);
        model->parameters().add_table(
            "eps_paint",
            pycanha::LookupTable1D(Eigen::Vector3d(200.0, 300.0, 400.0),
                                   Eigen::Vector3d(flat, flat, eps_high)));
        model->nodes().set_qi(1, dissipation);
        return model;
    };
    const auto solve = [](SteadyState& solver, const Model& model) {
        solver.solve();
        REQUIRE(solver.converged());
        return std::make_pair(solver.report().retraces,
                              model->nodes().get_T(1));
    };

    SECTION("on the flat stretch nothing; an edited table needs a new start") {
        // 150 W settle near 270 K, on the flat stretch.
        auto model = make_model(150.0);
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, few_ray_options());
        retracer->initialize();
        SteadyState solver(model);
        solver.set_settings(converging(100, 1e-6));
        solver.set_retracer(retracer);
        solver.initialize();
        const auto [flat_retraces, temperature] = solve(solver, model);
        REQUIRE(temperature < 300.0);
        REQUIRE(std::abs(temperature - 250.0) > 10.0);
        REQUIRE(flat_retraces == 0);
        REQUIRE(emitted(flat, temperature) ==
                Catch::Approx(150.0).epsilon(1e-5));

        // The same temperatures, a new table: the couplings are of the old
        // one until initialize() traces again.
        model->parameters().set_table_values("eps_paint", raised_paint);
        REQUIRE_THROWS_AS(solver.solve(), pycanha::solvers::ModelChangedError);
        retracer->initialize();
        const auto [edited_retraces, cooler] = solve(solver, model);
        REQUIRE(edited_retraces == 0);
        REQUIRE(emitted(0.6, cooler) == Catch::Approx(150.0).epsilon(1e-5));
    }
    SECTION("a table a callback edits during the solve traces again") {
        auto model = make_model(150.0);
        model->c_extern_callback_solver_loop = &raise_paint_table;
        model->c_callbacks_active = true;
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, few_ray_options());
        retracer->initialize();
        SteadyState solver(model);
        solver.set_settings(converging(100, 1e-6));
        solver.set_retracer(retracer);
        solver.initialize();
        const auto [callback_retraces, temperature] = solve(solver, model);
        REQUIRE(callback_retraces > 0);
        REQUIRE(emitted(0.6, temperature) ==
                Catch::Approx(150.0).epsilon(1e-5));
    }
    SECTION("on the slope it traces") {
        // 600 W settle above 300 K.
        auto model = make_model(600.0);
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, few_ray_options());
        retracer->initialize();
        SteadyState solver(model);
        solver.set_settings(converging(100, 1e-6));
        solver.set_retracer(retracer);
        solver.initialize();
        const auto [slope_retraces, hot] = solve(solver, model);
        REQUIRE(hot > 300.0);
        REQUIRE(slope_retraces > 0);
    }
}

TEST_CASE("An emissivity threshold traces less and bounds the couplings' age",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    const auto gmm = make_lone_plate();
    // From 300 K, 200 W cool the plate to about 288 K: its emissivity goes
    // from 0.55 to about 0.51, by 0.0035 per K.
    constexpr double dissipation = 200.0;
    constexpr double d_emissivity = 0.02;
    constexpr double slope = 0.7 / 200.0;
    const auto transient = [&](double threshold, double d_temperature) {
        const std::array<std::pair<int, double>, 1> nodes{{{1, 300.0}}};
        auto model = make_tmm(nodes);
        add_paint_table(*model);
        model->nodes().set_qi(1, dissipation);
        rad::RetracerOptions options = few_ray_options();
        options.pattern_states.clear();
        options.retrace_dT = d_temperature;
        options.retrace_d_emissivity = threshold;
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, options);
        retracer->initialize();
        CrankNicolson solver(model);
        Settings settings = converging(50, 1e-6);
        settings.output_name = "d_emissivity_run";
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 2000.0, 50.0, 50.0);
        solver.set_retracer(retracer);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        const double temperature = model->nodes().get_T(1);
        const double coupling =
            model->radiative_couplings().get_coupling_value(1, space_node);
        return std::make_tuple(solver.report().retraces, temperature, coupling);
    };

    const auto [every_change, reference_t, reference_coupling] =
        transient(0.0, 0.0);
    const auto [coarse, temperature, coupling] = transient(d_emissivity, 0.0);
    INFO("retraces: " << every_change << " with 0, " << coarse << " with "
                      << d_emissivity);
    REQUIRE(coarse < every_change);
    // About 0.04 of emissivity in steps of 2 % of about 0.53.
    REQUIRE(coarse <= 8);
    // The plate sees only space: the coupling is its emissivity at the last
    // trace, here within 2 % of that of its final temperature.
    REQUIRE(reference_coupling ==
            Catch::Approx(paint_emissivity(reference_t)).epsilon(1e-5));
    REQUIRE(std::abs(coupling - paint_emissivity(temperature)) <=
            (d_emissivity * coupling) + 1e-5);
    // A coupling off by 2 % of 0.55 moves the balance eps(T) sigma T^4 = Q
    // by at most 0.011 sigma T^4 = 4.3 W, against a slope of 4.2 W/K at
    // 288 K: 1.04 K.
    REQUIRE(std::abs(temperature - reference_t) < 1.1);

    // Both thresholds: a retrace needs both, so the looser governs, here
    // 1 K of temperature (0.0035) against 2 % of 0.55 (0.011).
    const auto [both, both_t, both_coupling] = transient(d_emissivity, 1.0);
    REQUIRE(both <= coarse);
    REQUIRE(std::abs(both_coupling - paint_emissivity(both_t)) <=
            std::max(d_emissivity * both_coupling, slope * 1.0) + 1e-5);
}

TEST_CASE("The retracer cuts node couplings, not face couplings",
          "[radiative][gpu][retracer][cutoff]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    // A closed black 1 x 1 x 3 box, every wall one node of 3 x 3 faces: the
    // ends are nodes 1 and 2, the long sides 3 to 6. The two ends exchange
    // A F = 0.033, about 3 % of what an end exchanges; every other node pair
    // more than 8 % of what either node exchanges. A cut of 5 % therefore
    // removes the end pair and nothing else at node level. At face level it
    // would instead trim the weakest face pairs of many node pairs, which
    // shows as changed values on the pairs that remain.
    const std::array<Rectangle, 6> walls{
        Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        Rectangle({0.0, 0.0, 3.0}, {0.0, 1.0, 3.0}, {1.0, 0.0, 3.0}),
        Rectangle({0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 3.0}),
        Rectangle({1.0, 0.0, 0.0}, {1.0, 0.0, 3.0}, {1.0, 1.0, 0.0}),
        Rectangle({0.0, 0.0, 0.0}, {0.0, 0.0, 3.0}, {1.0, 0.0, 0.0}),
        Rectangle({0.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 3.0})};
    const std::vector<double> grid{0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0};
    auto gmm = std::make_shared<GeometryModel>("long_box");
    const auto black = std::make_shared<OpticalMaterial>("black", 1.0, 1.0);
    for (std::size_t wall = 0; wall < walls.size(); ++wall) {
        ThermalMesh mesh(grid, grid);
        mesh.set_side1_optical(black);
        mesh.set_node1_start(static_cast<pycanha::NodeNum>(wall + 1));
        mesh.set_radiative_active_side(ActiveSide::Side1);
        gmm->add(std::make_shared<GeometryItem>(
            "wall_" + std::to_string(wall), walls.at(wall), std::move(mesh)));
    }
    const std::array<std::pair<int, double>, 6> nodes{{{1, 300.0},
                                                       {2, 300.0},
                                                       {3, 300.0},
                                                       {4, 300.0},
                                                       {5, 300.0},
                                                       {6, 300.0}}};
    rad::TraceSettings trace;
    trace.rays_per_face = 20'000;
    trace.seed = 5;
    const auto traced = [&](const rad::CouplingCutoff& cutoff) {
        auto model = make_tmm(nodes);
        rad::RetracerOptions options;
        options.trace = trace;
        options.accum.cutoff = cutoff;
        options.pattern_states.clear();
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, options);
        retracer->initialize();
        return std::make_pair(model, retracer);
    };

    const auto [plain, plain_retracer] = traced(rad::CouplingCutoff{});
    REQUIRE(plain_retracer->statistics().last_trace.cutoff_removed == 0);
    const double ends = plain->radiative_couplings().get_coupling_value(1, 2);
    REQUIRE(ends == Catch::Approx(0.0331).margin(0.004));

    for (const rad::CutoffRemainder remainder :
         {rad::CutoffRemainder::Lost, rad::CutoffRemainder::Space}) {
        const auto [cut, cut_retracer] = traced(
            rad::CouplingCutoff{.fraction = 0.05,
                                .limit = rad::CutoffLimit::AtMost,
                                .pair_rule = rad::CutoffPairRule::EitherFace,
                                .remainder = remainder});
        const rad::TraceStats& stats = cut_retracer->statistics().last_trace;
        REQUIRE(stats.cutoff_removed == 1);
        REQUIRE(stats.cutoff_removed_total == ends);
        // Not in the pattern: no slot in the model at all.
        REQUIRE(cut->radiative_couplings().get_coupling_value_ref(1, 2) ==
                nullptr);
        for (int first = 1; first <= 6; ++first) {
            for (int second = first + 1; second <= 6; ++second) {
                if (first != 1 || second != 2) {
                    REQUIRE(cut->radiative_couplings().get_coupling_value(
                                first, second) ==
                            plain->radiative_couplings().get_coupling_value(
                                first, second));
                }
            }
            // What the ends no longer exchange with each other they
            // exchange with space under the Space remainder.
            const bool end = first <= 2;
            const double space =
                plain->radiative_couplings().get_coupling_value(first,
                                                                space_node);
            const double expected =
                end && remainder == rad::CutoffRemainder::Space
                    ? (std::isnan(space) ? 0.0 : space) + ends
                    : space;
            const double value = cut->radiative_couplings().get_coupling_value(
                first, space_node);
            if (std::isnan(expected)) {
                REQUIRE(std::isnan(value));
            } else {
                REQUIRE(value == expected);
            }
        }
    }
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
    rad::RetracerOptions negative_emissivity = few_ray_options();
    negative_emissivity.retrace_d_emissivity = -0.01;
    REQUIRE_THROWS_AS(std::make_shared<rad::RadiativeRetracer>(
                          device, gmm, model, space_node, negative_emissivity),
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
    const auto make_shiny_plate = [] {
        auto shiny = std::make_shared<GeometryModel>("shiny");
        auto material = std::make_shared<OpticalMaterial>(
            "shiny", OpticalMaterial::Properties{0.2, 0.3, 0.0, 0.3, 0.0, 0.0});
        material->set_emissivity_ir_table("eps_paint");
        shiny->add(std::make_shared<GeometryItem>(
            "plate",
            Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
            one_sided(material, 1)));
        return shiny;
    };
    SECTION("IR properties adding up to more than 1") {
        add_paint_table(*model);
        rad::RadiativeRetracer retracer(device, make_shiny_plate(), model,
                                        space_node);
        REQUIRE_THROWS_AS(retracer.initialize(), std::invalid_argument);
    }
    SECTION("IR properties adding up to 1, a little more in single precision") {
        model->parameters().add_table(
            "eps_paint", pycanha::LookupTable1D(Eigen::Vector2d(t_low, t_high),
                                                Eigen::Vector2d(eps_low, 0.7)));
        rad::RadiativeRetracer retracer(device, make_shiny_plate(), model,
                                        space_node, few_ray_options());
        REQUIRE_NOTHROW(retracer.initialize());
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

TEST_CASE("The Gebhart method is the trace where no face reflects",
          "[radiative][gpu][retracer][gebhart]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    // A coating black above 400 K: at 420 K no face reflects, so the trace
    // of the paths is the trace of the couplings, ray for ray.
    auto black = std::make_shared<OpticalMaterial>("black", 0.5, 0.3);
    black->set_emissivity_ir_table("eps_black");
    const auto gmm = make_box(2, {black, black, black, black, black, black});
    const auto run = [&](rad::RetraceMethod method) {
        const std::array<std::pair<int, double>, 6> hot{{{1, 420.0},
                                                         {2, 430.0},
                                                         {3, 440.0},
                                                         {4, 450.0},
                                                         {5, 460.0},
                                                         {6, 470.0}}};
        auto model = make_tmm(hot);
        model->parameters().add_table(
            "eps_black", pycanha::LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                                Eigen::Vector2d(0.5, 1.0)));
        rad::RetracerOptions options = few_ray_options();
        options.pattern_states.clear();
        options.method = method;
        rad::RadiativeRetracer retracer(device, gmm, model, space_node,
                                        options);
        retracer.initialize();
        REQUIRE(retracer.statistics().traces == 1);
        return std::make_tuple(
            wall_couplings(model),
            model->radiative_couplings().get_coupling_value(1, space_node),
            retracer.statistics());
    };
    const auto [traced, traced_space, trace_statistics] =
        run(rad::RetraceMethod::TRACE);
    const auto [recomputed, recomputed_space, statistics] =
        run(rad::RetraceMethod::GEBHART);
    REQUIRE(largest_relative_difference(recomputed, traced) < 1e-12);
    REQUIRE(recomputed_space ==
            Catch::Approx(traced_space).epsilon(1e-12).margin(1e-15));
    REQUIRE(statistics.space_total ==
            Catch::Approx(trace_statistics.space_total).epsilon(1e-12));
    REQUIRE(statistics.lost_total == Catch::Approx(trace_statistics.lost_total)
                                         .epsilon(1e-12)
                                         .margin(1e-15));
    REQUIRE(statistics.variable_faces == 24);
    REQUIRE(statistics.eliminated_faces == 0);
}

TEST_CASE("Recomputed couplings of a closed box match the Gebhart method",
          "[radiative][gpu][retracer][gebhart]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    // Both sides take the radiosity of a face as uniform, so only the noise
    // of the two traces (the paths, the first-hit view factors) separates
    // them.
    REQUIRE(box_gebhart_deviation(device, 6, 10'000,
                                  rad::RetraceMethod::GEBHART) < 0.01);
}

TEST_CASE("A lone plate follows its emissivity table without tracing again",
          "[radiative][gpu][retracer][gebhart]") {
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
    rad::RetracerOptions options = few_ray_options();
    options.method = rad::RetraceMethod::GEBHART;
    auto retracer = std::make_shared<rad::RadiativeRetracer>(
        device, gmm, model, space_node, options);
    REQUIRE(retracer->options().method == rad::RetraceMethod::GEBHART);
    retracer->initialize();
    REQUIRE(model->radiative_couplings().get_coupling_value(1, space_node) ==
            Catch::Approx(paint_emissivity(300.0)).epsilon(1e-6));

    SteadyState solver(model);
    solver.set_settings(converging(100, 1e-6));
    solver.set_retracer(retracer);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    REQUIRE(solver.report().retraces > 0);
    const double temperature = model->nodes().get_T(1);
    const double emitted =
        pycanha::STF_BOLTZ * paint_emissivity(temperature) *
        (std::pow(temperature, 4) - std::pow(space_temperature, 4));
    REQUIRE(emitted == Catch::Approx(dissipation).epsilon(1e-5));
    // One trace, in initialize(); every update a recompute.
    REQUIRE(retracer->statistics().traces == 1);
    REQUIRE(retracer->statistics().recomputes == solver.report().retraces);
}

TEST_CASE("A transient with the Gebhart method keeps the couplings exact",
          "[radiative][gpu][retracer][gebhart]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    // Floor and ceiling painted (tabled), the other walls a fixed paint, so
    // that the recompute eliminates the fixed walls.
    const auto tabled = paint();
    const auto fixed = std::make_shared<OpticalMaterial>("grey", 0.6, 0.3);
    const auto gmm = make_box(4, {tabled, tabled, fixed, fixed, fixed, fixed});
    const auto run = [&](rad::RetraceMethod method) {
        auto model = make_tmm(box_nodes);
        add_paint_table(*model);
        model->nodes().set_qi(1, 300.0);
        model->nodes().set_qi(2, 50.0);
        rad::RetracerOptions options = few_ray_options();
        options.pattern_states.clear();
        options.method = method;
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, options);
        retracer->initialize();
        CrankNicolson solver(model);
        Settings settings = converging(50, 1e-6);
        settings.output_name = "gebhart_box_run";
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 600.0, 30.0, 30.0);
        solver.set_retracer(retracer);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.report().converged());
        return std::make_pair(model, retracer);
    };
    const auto [model, retracer] = run(rad::RetraceMethod::GEBHART);
    const rad::RetracerStatistics& statistics = retracer->statistics();
    REQUIRE(statistics.traces == 1);
    REQUIRE(statistics.recomputes > 0);
    REQUIRE(statistics.variable_faces == 32);
    REQUIRE(statistics.eliminated_faces == 64);

    // The couplings the solve ended with are those of a new retracer at
    // the final temperatures: same paths, same equations.
    auto check = make_tmm(box_nodes);
    add_paint_table(*check);
    for (int node = 1; node <= 6; ++node) {
        check->nodes().set_T(node, model->nodes().get_T(node));
    }
    rad::RetracerOptions fresh_options = few_ray_options();
    fresh_options.pattern_states.clear();
    fresh_options.method = rad::RetraceMethod::GEBHART;
    rad::RadiativeRetracer fresh(device, gmm, check, space_node, fresh_options);
    fresh.initialize();
    REQUIRE(largest_relative_difference(wall_couplings(model),
                                        wall_couplings(check)) < 1e-6);

    // And the temperatures stay close to those with a trace at every change.
    const Model traced = run(rad::RetraceMethod::TRACE).first;
    for (int node = 1; node <= 6; ++node) {
        CAPTURE(node);
        CHECK(std::abs(model->nodes().get_T(node) -
                       traced->nodes().get_T(node)) < 1.0);
    }
}

TEST_CASE("The Gebhart method follows the table of a face without a node",
          "[radiative][gpu][retracer][gebhart]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    // A grey plate, node 1, below a painted one that has no node: what the
    // painted one reflects reaches the grey one again or goes to space.
    const auto gmm = std::make_shared<GeometryModel>("pair");
    gmm->add(std::make_shared<GeometryItem>(
        "grey", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        one_sided(std::make_shared<OpticalMaterial>("grey", 0.6, 0.3), 1)));
    gmm->add(std::make_shared<GeometryItem>(
        "painted", Rectangle({0.0, 0.0, 0.3}, {0.0, 1.0, 0.3}, {1.0, 0.0, 0.3}),
        one_sided(paint(), pycanha::gmm::NO_NODE)));
    constexpr std::array<std::pair<int, double>, 1> nodes{{{1, 300.0}}};
    rad::RetracerOptions options = few_ray_options();
    options.method = rad::RetraceMethod::GEBHART;
    const auto to_space = [](const Model& model) {
        return model->radiative_couplings().get_coupling_value(1, space_node);
    };

    auto edited = make_tmm(nodes);
    add_paint_table(*edited);
    edited->nodes().set_qi(1, 100.0);
    auto retracer = std::make_shared<rad::RadiativeRetracer>(
        device, gmm, edited, space_node, options);
    retracer->initialize();
    SteadyState solver(edited);
    solver.set_settings(converging(50, 1e-6));
    solver.set_retracer(retracer);
    solver.initialize();
    const double before = to_space(edited);
    REQUIRE(retracer->statistics().traces == 1);
    // The table is written at every iteration, and changes at the first.
    edited->c_extern_callback_solver_loop = &raise_paint_low_end;
    edited->c_callbacks_active = true;
    solver.solve();
    REQUIRE(solver.converged());
    REQUIRE(retracer->statistics().traces == 2);

    auto fresh = make_tmm(nodes);
    add_paint_table(*fresh);
    raise_paint_low_end(fresh.get());
    rad::RadiativeRetracer other(device, gmm, fresh, space_node, options);
    other.initialize();
    CHECK(to_space(edited) == Catch::Approx(to_space(fresh)));
    CHECK(to_space(edited) < before - 0.001);
}

TEST_CASE("The Gebhart method follows specular reflections",
          "[radiative][gpu][retracer][gebhart]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    // The floor a half-specular coating whose emissivity is tabled up to
    // 0.5; the specular share stays and is traced once, in the paths.
    auto mirror = std::make_shared<OpticalMaterial>(
        "mirror", OpticalMaterial::Properties{0.3, 0.5, 0.0, 0.3, 0.0, 0.0});
    mirror->set_emissivity_ir_table("eps_mirror");
    const auto painted = paint();
    const auto gmm =
        make_box(6, {mirror, painted, painted, painted, painted, painted});
    const auto run = [&](rad::RetraceMethod method) {
        auto model = make_tmm(box_nodes);
        add_paint_table(*model);
        model->parameters().add_table(
            "eps_mirror", pycanha::LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                                 Eigen::Vector2d(0.1, 0.5)));
        rad::RetracerOptions options;
        options.trace.rays_per_face = 10'000;
        options.trace.seed = 3;
        options.pattern_states.clear();
        options.method = method;
        rad::RadiativeRetracer retracer(device, gmm, model, space_node,
                                        options);
        retracer.initialize();
        return wall_couplings(model);
    };
    const auto traced = run(rad::RetraceMethod::TRACE);
    const auto recomputed = run(rad::RetraceMethod::GEBHART);
    // As on the painted box: the uniform radiosity of 6 x 6 faces and the
    // noise.
    REQUIRE(largest_relative_difference(recomputed, traced) < 0.02);
}

// Measurements of the Gebhart method against the trace, hidden from the
// suite: run the test executable with "[.bench_gebhart]". Prints, per box,
// the couplings' distance from a trace of many rays, the time of
// initialize() and of one update, and a transient with each method.
namespace {

Model make_box_faces_tmm(int divisions) {
    std::vector<std::pair<int, double>> nodes;
    const int faces = divisions * divisions;
    for (std::size_t wall = 0; wall < box_nodes.size(); ++wall) {
        for (int face = 0; face < faces; ++face) {
            nodes.emplace_back(
                (static_cast<int>(wall) * 10'000) + 1 + face,
                box_nodes.at(wall).second + (0.01 * static_cast<double>(face)));
        }
    }
    return make_tmm(nodes);
}

struct Measured {
    double initialize = 0.0;
    // The fastest update, and the device's share of it with a trace.
    double update = std::numeric_limits<double>::infinity();
    double device = 0.0;
    std::int64_t variable = 0;
    std::int64_t eliminated = 0;
    std::array<double, 15> walls{};
};

// initialize(), then `updates` updates, each after moving every node by
// +1 K.
Measured measure(rad::Device& device, const Geometry& gmm, const Model& model,
                 rad::RetraceMethod method, std::uint64_t rays, int updates) {
    rad::RetracerOptions options;
    options.trace.rays_per_face = rays;
    options.trace.seed = 5;
    options.pattern_states.clear();
    options.write_back = false;
    options.method = method;
    rad::RadiativeRetracer retracer(device, gmm, model, space_node, options);
    retracer.initialize();
    Measured measured;
    measured.initialize = retracer.statistics().initialize_time;
    measured.variable = retracer.statistics().variable_faces;
    measured.eliminated = retracer.statistics().eliminated_faces;
    measured.walls = wall_couplings(model);
    if (updates == 0) {
        return measured;
    }
    retracer.begin_solve();
    auto& temperatures = model->nodes().T_vector;
    for (int update = 0; update < updates; ++update) {
        std::ranges::transform(
            temperatures, temperatures.begin(),
            [](double temperature) { return temperature + 1.0; });
        retracer.update();
        const rad::RetracerStatistics& statistics = retracer.statistics();
        if (statistics.last_trace_time < measured.update) {
            measured.update = statistics.last_trace_time;
            measured.device =
                std::chrono::duration<double>(statistics.last_trace.gpu_time)
                    .count();
        }
    }
    REQUIRE(retracer.counters().retraces == updates);
    return measured;
}

void print(const std::string& line) { std::cout << line << '\n' << std::flush; }

}  // namespace

TEST_CASE("Gebhart recompute against retrace: time and accuracy",
          "[.bench_gebhart]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    const auto tabled = paint();
    const auto grey = std::make_shared<OpticalMaterial>("grey", 0.6, 0.3);
    auto mirror = std::make_shared<OpticalMaterial>(
        "mirror", OpticalMaterial::Properties{0.3, 0.5, 0.0, 0.3, 0.0, 0.0});
    mirror->set_emissivity_ir_table("eps_mirror");
    // The mirror's emissivity as a diffuse coating would have it: the same
    // table, no specular share.
    auto matte = std::make_shared<OpticalMaterial>("matte", 0.3, 0.3);
    matte->set_emissivity_ir_table("eps_mirror");
    const auto add_tables = [](pycanha::ThermalMathematicalModel& model) {
        add_paint_table(model);
        model.parameters().add_table(
            "eps_mirror", pycanha::LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                                 Eigen::Vector2d(0.1, 0.5)));
    };

    print(
        "\n== accuracy: one node per wall; largest relative difference of "
        "the 15 wall couplings from a trace of 100 000 rays per face");
    print(std::format("{:<8} {:>4} {:>5} | {:>9} {:>9} {:>9} {:>9} {:>9}",
                      "walls", "div", "faces", "trace 2k", "geb 2k", "geb 20k",
                      "trace 20k", "matte"));
    const std::array<std::pair<const char*, WallMaterials>, 3> sets{
        {{"painted", {tabled, tabled, tabled, tabled, tabled, tabled}},
         {"floor", {tabled, grey, grey, grey, grey, grey}},
         {"mirror", {mirror, tabled, tabled, tabled, tabled, tabled}}}};
    for (const auto& [name, materials] : sets) {
        for (const int divisions : {1, 3, 6, 10}) {
            const auto gmm = make_box(divisions, materials);
            const auto couplings = [&](const Geometry& geometry,
                                       rad::RetraceMethod method,
                                       std::uint64_t rays) {
                auto model = make_tmm(box_nodes);
                add_tables(*model);
                return measure(device, geometry, model, method, rays, 0).walls;
            };
            const auto reference =
                couplings(gmm, rad::RetraceMethod::TRACE, 100'000);
            WallMaterials matte_walls = materials;
            matte_walls.front() = matte;
            const auto matte_box = make_box(divisions, matte_walls);
            const auto distance = [&](const std::array<double, 15>& values) {
                return largest_relative_difference(values, reference);
            };
            print(std::format(
                "{:<8} {:>4} {:>5} | {:>9.2e} {:>9.2e} {:>9.2e} {:>9.2e} "
                "{:>9.2e}",
                name, divisions, 6 * divisions * divisions,
                distance(couplings(gmm, rad::RetraceMethod::TRACE, 2'000)),
                distance(couplings(gmm, rad::RetraceMethod::GEBHART, 2'000)),
                distance(couplings(gmm, rad::RetraceMethod::GEBHART, 20'000)),
                distance(couplings(gmm, rad::RetraceMethod::TRACE, 20'000)),
                distance(couplings(matte_box, rad::RetraceMethod::GEBHART,
                                   20'000))));
        }
    }

    print(
        "\n== time: one node per face, 2 000 rays per face; initialize "
        "and fastest update of five [s]");
    print(std::format(
        "{:<8} {:>4} {:>5} | {:>9} {:>9} {:>9} | {:>9} {:>9} "
        "{:>8} {:>10}",
        "walls", "div", "faces", "trace ini", "trace upd", "on device",
        "geb ini", "geb upd", "variable", "eliminated"));
    const std::array<std::pair<const char*, WallMaterials>, 2> timed{
        {{"painted", {tabled, tabled, tabled, tabled, tabled, tabled}},
         {"floor", {tabled, grey, grey, grey, grey, grey}}}};
    for (const auto& [name, materials] : timed) {
        for (const int divisions : {4, 8, 12, 16, 20, 24}) {
            const auto gmm =
                make_box(divisions, materials, /*node_per_face=*/true);
            const auto run = [&](rad::RetraceMethod method) {
                auto model = make_box_faces_tmm(divisions);
                add_tables(*model);
                return measure(device, gmm, model, method, 2'000, 5);
            };
            const Measured traced = run(rad::RetraceMethod::TRACE);
            const Measured recomputed = run(rad::RetraceMethod::GEBHART);
            print(std::format(
                "{:<8} {:>4} {:>5} | {:>9.4f} {:>9.4f} {:>9.4f} | "
                "{:>9.4f} {:>9.4f} {:>8} {:>10}",
                name, divisions, 6 * divisions * divisions, traced.initialize,
                traced.update, traced.device, recomputed.initialize,
                recomputed.update, recomputed.variable, recomputed.eliminated));
        }
    }

    print(
        "\n== transient: one node per face, every wall tabled, 600 s in steps "
        "of 30 s; largest temperature difference from the first run of the "
        "box");
    struct Run {
        int divisions;
        rad::RetraceMethod method;
        std::uint64_t rays;
    };
    const std::array<Run, 6> runs{
        {{.divisions = 8, .method = rad::RetraceMethod::TRACE, .rays = 50'000},
         {.divisions = 8, .method = rad::RetraceMethod::TRACE, .rays = 2'000},
         {.divisions = 8, .method = rad::RetraceMethod::GEBHART, .rays = 2'000},
         {.divisions = 8,
          .method = rad::RetraceMethod::GEBHART,
          .rays = 50'000},
         {.divisions = 16, .method = rad::RetraceMethod::TRACE, .rays = 2'000},
         {.divisions = 16,
          .method = rad::RetraceMethod::GEBHART,
          .rays = 2'000}}};
    Model reference;
    int reference_divisions = 0;
    for (const Run& run : runs) {
        const auto gmm = make_box(
            run.divisions, {tabled, tabled, tabled, tabled, tabled, tabled},
            /*node_per_face=*/true);
        auto model = make_box_faces_tmm(run.divisions);
        add_tables(*model);
        model->nodes().set_qi(1, 30.0);
        model->nodes().set_qi(10'001, 10.0);
        rad::RetracerOptions options;
        options.trace.rays_per_face = run.rays;
        options.trace.seed = 1;
        options.pattern_states.clear();
        options.method = run.method;
        auto retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, options);
        retracer->initialize();
        CrankNicolson solver(model);
        Settings settings = converging(50, 1e-4);
        settings.output_name = "gebhart_bench_run";
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 600.0, 30.0, 30.0);
        solver.set_retracer(retracer);
        solver.initialize();
        const auto start = std::chrono::steady_clock::now();
        solver.solve();
        const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
        if (run.divisions != reference_divisions) {
            reference = model;
            reference_divisions = run.divisions;
        }
        double difference = 0.0;
        const auto& mine = model->nodes().T_vector;
        const auto& first = reference->nodes().T_vector;
        for (std::size_t node = 0; node < mine.size(); ++node) {
            difference =
                std::max(difference, std::abs(mine[node] - first[node]));
        }
        print(std::format(
            "transient {:>5} faces, {:<8} {:>6} rays: converged {}, updates "
            "{}, solve {:.3f} s, of which updates {:.3f} s; {:.4f} K",
            6 * run.divisions * run.divisions,
            run.method == rad::RetraceMethod::TRACE ? "trace" : "gebhart",
            run.rays, solver.report().converged(), solver.report().retraces,
            seconds, retracer->statistics().trace_time, difference));
    }
    SUCCEED("measured");
}

// NOLINTEND(readability-function-cognitive-complexity)
