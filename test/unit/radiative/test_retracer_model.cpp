// A retracer and what the user, a file and a rebuild do to its thermal model.

#include <spdlog/common.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/primitives/sphere.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/aggregate.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/retracer.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"
#include "pycanha-core/utils/log_record.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "retracer_fixtures.hpp"

namespace {

namespace rad = pycanha::radiative;
using pycanha::ExistingValues;
using pycanha::NodeNum;
using pycanha::Origin;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::GeometryModel;
using pycanha::gmm::OpticalMaterial;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;
using pycanha::solvers::ModelChangedError;
using pycanha::solvers::steady::SteadyState;
using pycanha::solvers::transient::CrankNicolson;
using pycanha::test_retracer::add_paint_table;
using pycanha::test_retracer::converging;
using pycanha::test_retracer::few_ray_options;
using pycanha::test_retracer::make_lone_plate;
using pycanha::test_retracer::make_tmm;
using pycanha::test_retracer::Model;
using pycanha::test_retracer::one_sided;
using pycanha::test_retracer::paint;
using pycanha::test_retracer::paint_emissivity;
using pycanha::test_retracer::space_node;

using Retracer = std::shared_ptr<rad::RadiativeRetracer>;

constexpr double dissipation = 200.0;
// Above the noise of the traced couplings (float sums, about 1e-6 relative,
// which moves the plate by about 1e-5 K).
constexpr double tolerance = 1e-4;

void set_as_file(const Model& model, NodeNum first, NodeNum second,
                 double value) {
    const std::array<NodeNum, 1> firsts{first};
    const std::array<NodeNum, 1> seconds{second};
    const std::array<double, 1> values{value};
    REQUIRE(model
                ->add_radiative_couplings(firsts, seconds, values,
                                          pycanha::CouplingMerge::OVERWRITE,
                                          Origin::esatan_tmm_reader)
                .accepted == 1U);
}

double coupling(const Model& model, NodeNum first, NodeNum second) {
    return model->radiative_couplings().get_coupling_value(first, second);
}

// The heated lone plate, node 1, at 300 K.
Model make_plate_tmm() {
    const std::array<std::pair<int, double>, 1> nodes{{{1, 300.0}}};
    auto model = make_tmm(nodes);
    add_paint_table(*model);
    model->nodes().set_qi(1, dissipation);
    return model;
}

std::unique_ptr<SteadyState> make_steady(const Model& model,
                                         const Retracer& retracer) {
    auto solver = std::make_unique<SteadyState>(model);
    solver->set_settings(converging(100, tolerance));
    solver->set_retracer(retracer);
    return solver;
}

std::size_t warnings(const pycanha::LogDrain& log) {
    return static_cast<std::size_t>(
        std::ranges::count_if(log.records, [](const pycanha::LogRecord& line) {
            return line.level >= spdlog::level::warn;
        }));
}

// Whether the model stores this value, made by `source`.
bool holds(const Model& model, NodeNum first, NodeNum second, double value,
           Origin source) {
    return coupling(model, first, second) == value &&
           model->radiative_couplings().source(first, second) == source;
}

// A new retracer with the option `values`, and the warnings of its
// initialize().
struct Initialized {
    Retracer retracer;
    std::size_t warnings;
};

// The heated lone plate, its thermal model and a steady solver for them.
struct PlateSetup {
    // A retracer that has met a file's coupling of the plate to space of
    // `value`.
    [[nodiscard]] Initialized initialize_on(double value,
                                            ExistingValues values) {
        set_as_file(model, 1, space_node, value);
        rad::RetracerOptions options = few_ray_options();
        options.existing.values = values;
        auto made = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, model, space_node, options);
        static_cast<void>(pycanha::drain_log_records());
        made->initialize();
        return {.retracer = std::move(made),
                .warnings = warnings(pycanha::drain_log_records())};
    }

    // Initializes `retracer` and `solver` and solves.
    void solve_first() const {
        retracer->initialize();
        solver->initialize();
        solve();
    }

    void solve() const {
        solver->solve();
        REQUIRE(solver->converged());
    }

    // One more node, on the boundary, for a coupling to the plate.
    void add_boundary_node() const {
        pycanha::Node extra(5);
        extra.set_T(280.0);
        extra.set_type(pycanha::BOUNDARY_NODE);
        model->add_node(extra);
    }

    rad::Device device = rad::Device::create();
    pycanha::test_retracer::Geometry gmm = make_lone_plate();
    Model model = make_plate_tmm();
    Retracer retracer = std::make_shared<rad::RadiativeRetracer>(
        device, gmm, model, space_node, few_ray_options());
    std::unique_ptr<SteadyState> solver = make_steady(model, retracer);
};

// Two gray plates that face each other. The one with the lower node number
// comes second.
pycanha::test_retracer::Geometry make_gray_plates() {
    const auto gray = std::make_shared<OpticalMaterial>("gray", 0.5, 0.5);
    auto gmm = std::make_shared<GeometryModel>("plates");
    gmm->add(std::make_shared<GeometryItem>(
        "upper", Rectangle({0.0, 0.0, 0.5}, {0.0, 1.0, 0.5}, {1.0, 0.0, 0.5}),
        one_sided(gray, 2)));
    gmm->add(std::make_shared<GeometryItem>(
        "lower", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        one_sided(gray, 1)));
    return gmm;
}

// Traces `gmm` once and adds the couplings between its nodes to `model` as
// computed ones.
void add_trace_by_hand(rad::Device& device, const GeometryModel& gmm,
                       const rad::TraceSettings& trace, const Model& model) {
    rad::RadiativeScene scene(device, gmm.mesh_parts(), gmm.material_table());
    rad::ExchangeAccumulator accumulator(scene, rad::Band::IR, {});
    scene.accumulate_exchange(accumulator, trace);
    const rad::ExchangeResult faces = accumulator.result();
    const auto& numbers = gmm.mesh().node_numbers;
    const std::vector<NodeNum> face_nodes(numbers.begin(), numbers.end());
    const std::vector<NodeNum> nodes = rad::aggregate_nodes(face_nodes);
    const auto exchange = rad::aggregate_matrix(faces.factors, face_nodes);
    std::vector<NodeNum> n1;
    std::vector<NodeNum> n2;
    std::vector<double> values;
    for (pycanha::Index row = 0; row < exchange.matrix.outerSize(); ++row) {
        for (rad::SparseMatrix::InnerIterator it(exchange.matrix, row); it;
             ++it) {
            n1.push_back(nodes[pycanha::to_sizet(row)]);
            n2.push_back(nodes[pycanha::to_sizet(it.col())]);
            values.push_back(it.value());
        }
    }
    REQUIRE(model->radiative_couplings()
                .add_couplings(n1, n2, values,
                               pycanha::CouplingMerge::OVERWRITE,
                               Origin::radiative)
                .accepted == values.size());
}

// Plate 1 (facing up) emits nothing in the IR below 249 K, so a trace at
// 200 K finds no coupling of it; plate 2 (facing down) is gray.
pycanha::test_retracer::Geometry make_switching_plates() {
    auto gmm = std::make_shared<GeometryModel>("plates");
    auto switching = std::make_shared<OpticalMaterial>("switching", 0.0, 0.3);
    switching->set_emissivity_ir_table("eps_switch");
    gmm->add(std::make_shared<GeometryItem>(
        "plate_1", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        one_sided(switching, 1)));
    gmm->add(std::make_shared<GeometryItem>(
        "plate_2", Rectangle({0.0, 0.0, 0.5}, {0.0, 1.0, 0.5}, {1.0, 0.0, 0.5}),
        one_sided(std::make_shared<OpticalMaterial>("gray", 0.5, 0.5), 2)));
    return gmm;
}

Model make_switching_tmm() {
    const std::array<std::pair<int, double>, 2> nodes{{{1, 200.0}, {2, 300.0}}};
    auto model = make_tmm(nodes);
    model->parameters().add_table(
        "eps_switch", pycanha::LookupTable1D(Eigen::Vector2d(249.0, 251.0),
                                             Eigen::Vector2d(0.0, 0.8)));
    model->nodes().set_C(1, 100.0);
    model->nodes().set_qi(1, 300.0);
    return model;
}

ThermalMesh plate_mesh(std::vector<double> cuts, double thickness) {
    ThermalMesh mesh(std::move(cuts), {0.0, 1.0});
    mesh.set_side1_optical(paint());
    mesh.set_side1_material(std::make_shared<pycanha::gmm::BulkMaterial>(
        "metal", 2700.0, 160.0, 900.0));
    mesh.set_side1_thick(thickness);
    mesh.set_node1_start(1);
    mesh.set_node1_step(1);
    mesh.set_radiative_active_side(ActiveSide::Side1);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    return mesh;
}

// A painted plate of two nodes whose thermal model is built from its
// geometry, solved once with a retracer.
struct BuiltPlate {
    BuiltPlate() {
        build.initial_temperature = 300.0;
        gmm->add(plate);
        static_cast<void>(model.build_tmm_from_gmm(build));
        pycanha::Node space(space_node);
        space.set_type(pycanha::BOUNDARY_NODE);
        space.set_T(3.0);
        tmm->add_node(space);
        add_paint_table(*tmm);
        tmm->nodes().set_qi(1, 60.0);
        tmm->nodes().set_qi(2, 60.0);
        set_as_file(tmm, 1, space_node, file_value);
        solve_with_new_retracer();
    }

    void solve_with_new_retracer() {
        retracer = std::make_shared<rad::RadiativeRetracer>(
            device, gmm, tmm, space_node, few_ray_options());
        retracer->initialize();
        solver->set_settings(converging(100, tolerance));
        solver->set_retracer(retracer);
        solver->initialize();
        solver->solve();
        REQUIRE(solver->converged());
    }

    // The file's emission of node 1, half of what the trace gives.
    static constexpr double file_value = 0.15;

    rad::Device device = rad::Device::create();
    std::shared_ptr<GeometryItem> plate = std::make_shared<GeometryItem>(
        "plate", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        plate_mesh({0.0, 0.5, 1.0}, 0.002));
    pycanha::test_retracer::Geometry gmm =
        std::make_shared<GeometryModel>("plate");
    Model tmm = std::make_shared<pycanha::ThermalMathematicalModel>("plate");
    pycanha::ThermalModel model{"plate", tmm, gmm};
    pycanha::conduction::TmmBuildOptions build;
    Retracer retracer;
    std::unique_ptr<SteadyState> solver = std::make_unique<SteadyState>(tmm);
};

}  // namespace

TEST_CASE("The options keep and replace_zero for the coupling of a file",
          "[radiative][gpu][retracer][existing]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    PlateSetup setup;
    const auto kept = setup.initialize_on(0.0, ExistingValues::keep);
    REQUIRE(kept.retracer->statistics().existing.file_values_kept == 1U);
    REQUIRE(coupling(setup.model, 1, space_node) == 0.0);

    const auto filled = setup.initialize_on(0.0, ExistingValues::replace_zero);
    REQUIRE(filled.warnings == 0U);
    REQUIRE(filled.retracer->statistics().existing.values_replaced == 1U);
    REQUIRE(coupling(setup.model, 1, space_node) ==
            Catch::Approx(paint_emissivity(300.0)).epsilon(1e-6));
}

TEST_CASE("The option replace_zero keeps the other values of a file",
          "[radiative][gpu][retracer][existing]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    PlateSetup setup;
    const auto kept = setup.initialize_on(0.5, ExistingValues::replace_zero);
    REQUIRE(kept.retracer->options().existing.values ==
            ExistingValues::replace_zero);
    REQUIRE(kept.retracer->statistics().existing.file_values_kept == 1U);
    REQUIRE(coupling(setup.model, 1, space_node) == 0.5);
}

TEST_CASE("The option replace_all for the coupling of a file, and a solve",
          "[radiative][gpu][retracer][existing]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    PlateSetup setup;
    setup.model->formulas().add_formula("GR(1,1000)", 0.4);
    const auto replaced = setup.initialize_on(0.5, ExistingValues::replace_all);
    REQUIRE(replaced.warnings == 1U);
    REQUIRE(replaced.retracer->statistics().existing.values_replaced == 1U);
    REQUIRE(replaced.retracer->statistics().existing.formulas_deleted == 1U);
    setup.solver->set_retracer(replaced.retracer);
    setup.solver->initialize();
    setup.solve();
    // The coupling follows the emissivity from now on.
    REQUIRE(coupling(setup.model, 1, space_node) ==
            Catch::Approx(paint_emissivity(setup.model->nodes().get_T(1)))
                .epsilon(1e-5));
}

TEST_CASE("A trace written by hand gives the couplings of a retracer",
          "[radiative][gpu][retracer][existing]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    const auto gmm = make_gray_plates();
    const std::array<std::pair<int, double>, 2> plates{
        {{1, 280.0}, {2, 300.0}}};
    const rad::RetracerOptions options = few_ray_options();

    // One trace, written and never attached to a solver.
    const auto model = make_tmm(plates);
    rad::RadiativeRetracer once(device, gmm, model, space_node, options);
    once.initialize();
    REQUIRE(once.statistics().traces == 1);
    const double computed = coupling(model, 1, 2);
    REQUIRE(computed > 0.0);
    REQUIRE(holds(model, 1, 2, computed, Origin::radiative));

    // The same trace by hand.
    const auto by_hand = make_tmm(plates);
    add_trace_by_hand(device, *gmm, options.trace, by_hand);
    REQUIRE(coupling(by_hand, 1, 2) == Catch::Approx(computed).epsilon(1e-9));

    // A later retracer writes it again, which it would not do for a value of
    // the user.
    rad::RadiativeRetracer later(device, gmm, by_hand, space_node, options);
    later.initialize();
    REQUIRE(later.statistics().existing.user_values_kept == 0U);
    REQUIRE(coupling(by_hand, 1, 2) == computed);
    REQUIRE(coupling(by_hand, 1, space_node) == coupling(model, 1, space_node));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("A blanket keeps its effective emittance under a retracer",
          "[radiative][gpu][retracer][conduction]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // A blanket, node 1 on its front and 2 on its back, inside a gray shell,
    // node 3, on which each side sees the other by reflection.
    constexpr double emittance = 0.05;
    ThermalMesh blanket({0.0, 1.0}, {0.0, 1.0});
    blanket.set_side1_optical(
        std::make_shared<OpticalMaterial>("black", 0.8, 0.8));
    blanket.set_side2_optical(blanket.get_side1_optical());
    blanket.set_node1_start(1);
    blanket.set_node2_start(2);
    blanket.set_radiative_active_side(ActiveSide::Both);
    blanket.set_conductive_active_side(ActiveSide::None);
    blanket.set_through_thickness(pycanha::gmm::ThroughThickness::Effective);
    blanket.set_through_emittance(emittance);
    ThermalMesh shell({0.0, 0.5, 1.0}, {0.0, 0.5, 1.0});
    shell.set_side2_optical(
        std::make_shared<OpticalMaterial>("shiny", 0.1, 0.1));
    shell.set_node2_start(3);
    shell.set_radiative_active_side(ActiveSide::Side2);
    shell.set_conductive_active_side(ActiveSide::None);
    auto gmm = std::make_shared<GeometryModel>("blanket");
    gmm->add(std::make_shared<GeometryItem>(
        "blanket",
        Rectangle({-0.5, -0.5, 0.0}, {0.5, -0.5, 0.0}, {-0.5, 0.5, 0.0}),
        blanket));
    gmm->add(std::make_shared<GeometryItem>(
        "shell",
        pycanha::gmm::Sphere({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0},
                             1.0, -1.0, 1.0, 0.0,
                             2.0 * std::numbers::pi_v<double>),
        shell));

    Model tmm = std::make_shared<pycanha::ThermalMathematicalModel>("blanket");
    pycanha::ThermalModel model{"blanket", tmm, gmm};
    pycanha::conduction::TmmBuildOptions build;
    build.initial_temperature = 300.0;
    static_cast<void>(model.build_tmm_from_gmm(build));
    pycanha::Node space(space_node);
    space.set_type(pycanha::BOUNDARY_NODE);
    space.set_T(280.0);
    tmm->add_node(space);
    tmm->add_conductive_coupling(3, space_node, 5.0);
    tmm->nodes().set_qi(1, 100.0);
    REQUIRE(holds(tmm, 1, 2, emittance, Origin::conduction_builder));

    // The same trace by hand, and the two paths across the blanket added.
    const rad::RetracerOptions options = few_ray_options();
    rad::Device device = rad::Device::create();
    const Model by_hand = tmm->copy();
    add_trace_by_hand(device, *gmm, options.trace, by_hand);
    const double reflected = coupling(by_hand, 1, 2);
    REQUIRE(reflected > 0.0);
    by_hand->radiative_couplings().set_coupling_value(1, 2,
                                                      reflected + emittance);
    SteadyState reference(by_hand);
    reference.set_settings(converging(200, tolerance));
    reference.initialize();
    reference.solve();
    REQUIRE(reference.converged());

    const auto retracer = std::make_shared<rad::RadiativeRetracer>(
        device, gmm, tmm, space_node, options);
    retracer->initialize();
    const auto solver = make_steady(tmm, retracer);
    solver->initialize();
    for (int solve = 0; solve < 2; ++solve) {
        solver->solve();
        REQUIRE(solver->converged());
        for (const int node : {1, 2, 3}) {
            REQUIRE(tmm->nodes().get_T(node) ==
                    Catch::Approx(by_hand->nodes().get_T(node))
                        .epsilon(0.0)
                        .margin(10.0 * tolerance));
        }
        REQUIRE(holds(tmm, 1, 2, emittance, Origin::conduction_builder));
        REQUIRE(retracer->statistics().overflow_couplings == 1);
        REQUIRE(solver->is_initialized());
    }

    // The derivatives have both paths too.
    const Eigen::MatrixXd heat = Eigen::MatrixXd::Identity(3, 3);
    const Eigen::MatrixXd response = solver->linear_response(heat);
    const Eigen::MatrixXd expected = reference.linear_response(heat);
    CAPTURE(response, expected);
    REQUIRE((response - expected).cwiseAbs().maxCoeff() <
            1e-4 * expected.cwiseAbs().maxCoeff());

    // Only the retracer adds the reflected path: a solve without it says so.
    REQUIRE(tmm->network().traced_aside() == 1U);
    const auto names_retracer = [](const std::string& warning) {
        return warning.contains("RadiativeRetracer");
    };
    REQUIRE(std::ranges::none_of(solver->report().warnings, names_retracer));
    SteadyState alone(tmm);
    alone.set_settings(converging(200, tolerance));
    alone.initialize();
    alone.solve();
    REQUIRE(std::ranges::any_of(alone.report().warnings, names_retracer));

    // A formula of the user gives the whole coupling.
    tmm->formulas().add_formula("GR(1,2)", 0.1);
    by_hand->radiative_couplings().set_coupling_value(1, 2, 0.1);
    solver->initialize();
    solver->solve();
    REQUIRE(solver->converged());
    REQUIRE(retracer->statistics().overflow_couplings == 0);
    REQUIRE(tmm->network().traced_aside() == 0U);
    reference.solve();
    for (const int node : {1, 2, 3}) {
        REQUIRE(tmm->nodes().get_T(node) ==
                Catch::Approx(by_hand->nodes().get_T(node))
                    .epsilon(0.0)
                    .margin(10.0 * tolerance));
    }
}

TEST_CASE("A solver is not initialized before its retracer",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const PlateSetup setup;
    setup.solver->initialize();
    REQUIRE_FALSE(setup.retracer->is_initialized());
    REQUIRE_FALSE(setup.solver->is_initialized());
    REQUIRE_THROWS_AS(setup.solver->solve(), std::runtime_error);

    setup.solve_first();
    REQUIRE(setup.retracer->is_initialized());
    REQUIRE(setup.solver->is_initialized());
}

TEST_CASE("Without the retracer a solver answers for itself",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const PlateSetup setup;
    setup.solve_first();
    setup.model->parameters().set_table_values("eps_paint",
                                               Eigen::Vector2d(0.1, 0.3));
    REQUIRE_FALSE(setup.solver->is_initialized());
    setup.solver->set_retracer(nullptr);
    REQUIRE(setup.solver->is_initialized());
}

TEST_CASE("New emissivities need new traces and nothing of the solver",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const PlateSetup setup;
    setup.solve_first();
    const double before = setup.model->nodes().get_T(1);
    setup.model->parameters().set_table_values("eps_paint",
                                               Eigen::Vector2d(0.05, 0.1));
    REQUIRE_FALSE(setup.retracer->is_initialized());
    REQUIRE_FALSE(setup.solver->is_initialized());
    REQUIRE_THROWS_AS(setup.solver->solve(), ModelChangedError);
    // The structure is the same.
    setup.retracer->initialize();
    REQUIRE(setup.solver->is_initialized());
    setup.solve();
    REQUIRE(setup.model->nodes().get_T(1) > before + 50.0);
}

TEST_CASE("A conductive coupling needs the solver only",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const PlateSetup setup;
    setup.solve_first();
    setup.add_boundary_node();
    REQUIRE_FALSE(setup.retracer->is_initialized());
    setup.retracer->initialize();
    const int traces = setup.retracer->statistics().traces;
    setup.model->add_conductive_coupling(1, 5, 0.1);
    REQUIRE(setup.retracer->is_initialized());
    REQUIRE_FALSE(setup.solver->is_initialized());
    setup.solver->initialize();
    REQUIRE(setup.retracer->statistics().traces == traces);
    setup.solve();
}

TEST_CASE("A radiative coupling needs the retracer and the solver",
          "[radiative][gpu][retracer]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const PlateSetup setup;
    setup.add_boundary_node();
    setup.solve_first();
    REQUIRE(setup.solver->is_initialized());
    setup.model->add_radiative_coupling(1, 5, 0.1);
    REQUIRE_FALSE(setup.retracer->is_initialized());
    setup.solver->initialize();
    REQUIRE_FALSE(setup.solver->is_initialized());
    REQUIRE_THROWS_AS(setup.solver->solve(), ModelChangedError);
}

TEST_CASE("Values of the user and a file through solves that write back",
          "[radiative][gpu][retracer][existing]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    rad::Device device = rad::Device::create();
    const auto model = make_switching_tmm();
    // The file's on a coupling the first trace finds.
    set_as_file(model, 2, space_node, 0.3);

    rad::RetracerOptions options = few_ray_options();
    options.pattern_states.clear();
    const auto retracer = std::make_shared<rad::RadiativeRetracer>(
        device, make_switching_plates(), model, space_node, options);
    CrankNicolson solver(model);
    auto settings = converging(100, tolerance);
    settings.output_name = "write_back_run";
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, 500.0, 10.0, 10.0);
    solver.set_retracer(retracer);
    const auto solve = [&retracer, &solver]() {
        retracer->initialize();
        solver.initialize();
        solver.solve();
        return solver.converged();
    };
    REQUIRE(solve());
    // Both couplings of plate 1 were written back.
    REQUIRE_FALSE(solver.is_initialized());
    REQUIRE(std::min(coupling(model, 1, 2), coupling(model, 1, space_node)) >
            0.0);
    REQUIRE(holds(model, 2, space_node, 0.3, Origin::esatan_tmm_reader));

    // The user takes one of them over.
    model->radiative_couplings().set_coupling_value(1, 2, 0.05);
    REQUIRE(solve());
    REQUIRE(holds(model, 1, 2, 0.05, Origin::user));
    REQUIRE(holds(model, 2, space_node, 0.3, Origin::esatan_tmm_reader));
}

TEST_CASE("A retraced model through a rebuild in place",
          "[radiative][gpu][retracer][existing][conduction]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    BuiltPlate built;
    const int traces = built.retracer->statistics().traces;
    built.plate->set_thermal_mesh(plate_mesh({0.0, 0.5, 1.0}, 0.004));
    REQUIRE(built.model.build_tmm_from_gmm(built.build).existing.in_place);
    REQUIRE(built.retracer->is_initialized());
    REQUIRE(built.solver->is_initialized());
    built.solver->solve();
    REQUIRE(built.solver->converged());
    // No trace of an initialize() among them.
    REQUIRE(built.retracer->statistics().traces - traces ==
            built.solver->report().retraces);
    REQUIRE(coupling(built.tmm, 1, space_node) == BuiltPlate::file_value);
}

TEST_CASE("A retraced model through a rebuild with another mesh",
          "[radiative][gpu][retracer][existing][conduction]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    BuiltPlate built;
    built.plate->set_thermal_mesh(plate_mesh({0.0, 0.25, 0.5, 1.0}, 0.002));
    static_cast<void>(built.model.build_tmm_from_gmm(built.build));
    REQUIRE_FALSE(built.retracer->is_initialized());
    REQUIRE_FALSE(built.solver->is_initialized());
    // The retracer read the geometry when it was made.
    built.solve_with_new_retracer();
    REQUIRE(holds(built.tmm, 1, space_node, BuiltPlate::file_value,
                  Origin::esatan_tmm_reader));
    // Half of the plate, from one face now.
    REQUIRE(coupling(built.tmm, 3, space_node) ==
            Catch::Approx(0.5 * paint_emissivity(built.tmm->nodes().get_T(3)))
                .epsilon(1e-4));
}
