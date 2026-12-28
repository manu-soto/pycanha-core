// What the retracer does to the radiative couplings of a model, without a
// device: the traces are written by hand.

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <functional>
#include <iterator>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "../conduction/rebuild_fixtures.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "radiative/retracer_network.hpp"

namespace {

namespace rad = pycanha::radiative;
using pycanha::EntitiesHelper;
using pycanha::ExistingCouplingOptions;
using pycanha::ExistingCouplingReport;
using pycanha::ExistingValues;
using pycanha::GeneratedFormula;
using pycanha::Index;
using pycanha::NodeNum;
using pycanha::Origin;
using pycanha::ThermalMathematicalModel;
using pycanha::test_rebuild::add_nodes;
using pycanha::test_rebuild::plate_mesh;
using pycanha::test_rebuild::PlateModel;
using rad::SparseMatrix;
using rad::detail::ModelFit;

// A radiative coupling between two nodes [m^2].
struct Coupling {
    NodeNum first;
    NodeNum second;
    double value;
};

void add(ThermalMathematicalModel& model, const Coupling& coupling,
         Origin source) {
    const std::array<NodeNum, 1> first{coupling.first};
    const std::array<NodeNum, 1> second{coupling.second};
    const std::array<double, 1> value{coupling.value};
    REQUIRE(model.radiative_couplings()
                .add_couplings(first, second, value,
                               pycanha::CouplingMerge::OVERWRITE, source)
                .accepted == 1U);
}

double value_of(ThermalMathematicalModel& model, NodeNum first,
                NodeNum second) {
    return model.radiative_couplings().get_coupling_value(first, second);
}

Origin source_of(ThermalMathematicalModel& model, NodeNum first,
                 NodeNum second) {
    const auto source = model.radiative_couplings().source(first, second);
    REQUIRE(source.has_value());
    return source.value_or(Origin::none);
}

// A trace of the model with these couplings, as reduce_to_nodes() gives it.
SparseMatrix trace_of(const ThermalMathematicalModel& model,
                      std::span<const Coupling> couplings) {
    std::vector<Eigen::Triplet<double, rad::SparseIndex>> entries;
    for (const Coupling& coupling : couplings) {
        const auto first = model.nodes().get_idx_from_node_num(coupling.first);
        const auto second =
            model.nodes().get_idx_from_node_num(coupling.second);
        REQUIRE(first.has_value());
        REQUIRE(second.has_value());
        const auto [low, high] =
            std::minmax({first.value_or(0), second.value_or(0)});
        entries.emplace_back(static_cast<rad::SparseIndex>(low),
                             static_cast<rad::SparseIndex>(high),
                             coupling.value);
    }
    const auto size = static_cast<Index>(model.nodes().T_vector.size());
    SparseMatrix trace(size, size);
    trace.setFromTriplets(entries.begin(), entries.end());
    trace.makeCompressed();
    return trace;
}

SparseMatrix pattern_of(const SparseMatrix& trace) {
    const std::array<const SparseMatrix*, 1> traces{&trace};
    return rad::detail::pattern_union(traces, trace.rows());
}

// What RadiativeRetracer::initialize() does to the model with this trace.
ExistingCouplingReport initialize(ThermalMathematicalModel& model,
                                  const SparseMatrix& trace,
                                  ExistingValues values) {
    const ExistingCouplingReport report = rad::detail::prepare_couplings(
        model, pattern_of(trace), ExistingCouplingOptions{.values = values});
    const auto split = rad::detail::split_into_slots(
        trace, model.network().radiative_matrices());
    REQUIRE(split.overflow.nonZeros() == 0);
    return report;
}

// Diffusive nodes 1 to 4 and boundary nodes 8 and 9. Between nodes that the
// trace couples: 0.5 and a zero of the user, 0.7 and a zero of a file, and
// one computed before. The coupling (4, 8) of a file is not in the trace, and
// neither is the computed (4, 9).
std::shared_ptr<ThermalMathematicalModel> make_model() {
    auto model = std::make_shared<ThermalMathematicalModel>("existing");
    REQUIRE(add_nodes(model->nodes(), 'D', {1, 2, 3, 4}, 300.0).accepted == 4U);
    REQUIRE(add_nodes(model->nodes(), 'B', {8, 9}, 3.0).accepted == 2U);
    add(*model, {.first = 1, .second = 2, .value = 0.5}, Origin::user);
    add(*model, {.first = 1, .second = 8, .value = 0.0}, Origin::user);
    add(*model, {.first = 2, .second = 8, .value = 0.7},
        Origin::esatan_tmm_reader);
    add(*model, {.first = 8, .second = 9, .value = 0.0},
        Origin::esatan_tmm_reader);
    add(*model, {.first = 2, .second = 3, .value = 0.1}, Origin::radiative);
    add(*model, {.first = 4, .second = 8, .value = 0.3},
        Origin::esatan_tmm_reader);
    add(*model, {.first = 4, .second = 9, .value = 0.2}, Origin::radiative);
    return model;
}

constexpr std::array<Coupling, 6> traced{
    {{.first = 1, .second = 2, .value = 1.0},
     {.first = 1, .second = 8, .value = 2.0},
     {.first = 2, .second = 8, .value = 3.0},
     {.first = 8, .second = 9, .value = 4.0},
     {.first = 2, .second = 3, .value = 5.0},
     {.first = 1, .second = 3, .value = 6.0}}};

bool holds(ThermalMathematicalModel& model, const Coupling& coupling,
           Origin source) {
    return value_of(model, coupling.first, coupling.second) == coupling.value &&
           source_of(model, coupling.first, coupling.second) == source;
}

// The couplings of a trace of a plate of three nodes in a row with the
// boundary node 9.
constexpr std::array<Coupling, 4> plate_trace{
    {{.first = 1, .second = 9, .value = 1.0},
     {.first = 2, .second = 9, .value = 2.0},
     {.first = 3, .second = 9, .value = 3.0},
     {.first = 1, .second = 3, .value = 4.0}}};

// That plate, built from its geometry, after that trace. The user gave (1, 9)
// before it, and a file (2, 9).
struct TracedPlate {
    TracedPlate() {
        static_cast<void>(plate.build());
        REQUIRE(add_nodes(plate.nodes(), 'B', {9}, 3.0).accepted == 1U);
        add(model(), {.first = 1, .second = 9, .value = 0.5}, Origin::user);
        add(model(), {.first = 2, .second = 9, .value = 0.7},
            Origin::esatan_tmm_reader);
        static_cast<void>(initialize(model(), trace_of(model(), plate_trace),
                                     ExistingValues::keep));
        fit = ModelFit(model(), {});
    }

    [[nodiscard]] ThermalMathematicalModel& model() const { return *plate.tmm; }
    [[nodiscard]] bool keeps_given() const {
        return holds(model(), {.first = 1, .second = 9, .value = 0.5},
                     Origin::user) &&
               holds(model(), {.first = 2, .second = 9, .value = 0.7},
                     Origin::esatan_tmm_reader);
    }

    PlateModel plate{plate_mesh({0.0, pycanha::test_rebuild::third,
                                 2.0 * pycanha::test_rebuild::third, 1.0})};
    ModelFit fit;
};

// What a retracer whose emissivities are in "eps_paint" finds changed after
// `edit`.
std::string_view changed_by(
    const std::function<void(ThermalMathematicalModel&)>& edit) {
    const auto model = make_model();
    auto& parameters = model->parameters();
    const pycanha::LookupTable1D line(Eigen::Vector2d(200.0, 400.0),
                                      Eigen::Vector2d(0.2, 0.9));
    parameters.add_table("eps_paint", line);
    parameters.add_table("k_plate", line);
    parameters.add_parameter("power", 1.0);
    const std::array<const pycanha::Table*, 1> tables{
        parameters.find_table("eps_paint")};
    const ModelFit fit(*model, tables);
    REQUIRE(fit.changed(*model).empty());
    edit(*model);
    return fit.changed(*model);
}

}  // namespace

TEST_CASE("A trace keeps the couplings of the user and a file",
          "[radiative][retracer][existing]") {
    const auto model = make_model();
    const SparseMatrix trace = trace_of(*model, traced);
    const auto report = initialize(*model, trace, ExistingValues::keep);
    REQUIRE(report.user_values_kept == 2U);
    REQUIRE(report.file_values_kept == 2U);
    REQUIRE(report.values_replaced == 0U);
    REQUIRE(report.formulas_deleted == 0U);

    REQUIRE(
        holds(*model, {.first = 1, .second = 2, .value = 0.5}, Origin::user));
    REQUIRE(
        holds(*model, {.first = 1, .second = 8, .value = 0.0}, Origin::user));
    REQUIRE(holds(*model, {.first = 2, .second = 8, .value = 0.7},
                  Origin::esatan_tmm_reader));
    REQUIRE(holds(*model, {.first = 8, .second = 9, .value = 0.0},
                  Origin::esatan_tmm_reader));
    // The computed ones take the trace, the new one included, and the one
    // the trace no longer finds is 0 and stays stored.
    REQUIRE(holds(*model, {.first = 2, .second = 3, .value = 5.0},
                  Origin::radiative));
    REQUIRE(holds(*model, {.first = 1, .second = 3, .value = 6.0},
                  Origin::radiative));
    REQUIRE(holds(*model, {.first = 4, .second = 9, .value = 0.0},
                  Origin::radiative));
    // Outside the trace a file keeps its coupling.
    REQUIRE(holds(*model, {.first = 4, .second = 8, .value = 0.3},
                  Origin::esatan_tmm_reader));
}

TEST_CASE("A trace replaces the zeros of the user and a file",
          "[radiative][retracer][existing]") {
    const auto model = make_model();
    const SparseMatrix trace = trace_of(*model, traced);
    const auto report = initialize(*model, trace, ExistingValues::replace_zero);
    REQUIRE(report.user_values_kept == 1U);
    REQUIRE(report.file_values_kept == 1U);
    REQUIRE(report.values_replaced == 2U);

    REQUIRE(
        holds(*model, {.first = 1, .second = 2, .value = 0.5}, Origin::user));
    REQUIRE(holds(*model, {.first = 1, .second = 8, .value = 2.0},
                  Origin::radiative));
    REQUIRE(holds(*model, {.first = 2, .second = 8, .value = 0.7},
                  Origin::esatan_tmm_reader));
    REQUIRE(holds(*model, {.first = 8, .second = 9, .value = 4.0},
                  Origin::radiative));

    SECTION("which stay the retracer's with the default option") {
        const auto again = initialize(*model, trace, ExistingValues::keep);
        REQUIRE(again.user_values_kept == 1U);
        REQUIRE(again.file_values_kept == 1U);
        REQUIRE(holds(*model, {.first = 1, .second = 8, .value = 2.0},
                      Origin::radiative));
    }
}

TEST_CASE("A trace replaces every value of the user and a file it finds",
          "[radiative][retracer][existing]") {
    const auto model = make_model();
    const SparseMatrix trace = trace_of(*model, traced);
    const auto report = initialize(*model, trace, ExistingValues::replace_all);
    REQUIRE(report.user_values_kept == 0U);
    REQUIRE(report.file_values_kept == 0U);
    REQUIRE(report.values_replaced == 4U);
    REQUIRE(std::ranges::all_of(traced, [&model](const Coupling& coupling) {
        return holds(*model, coupling, Origin::radiative);
    }));
    // Outside the trace a file keeps its coupling.
    REQUIRE(holds(*model, {.first = 4, .second = 8, .value = 0.3},
                  Origin::esatan_tmm_reader));

    SECTION("until the user writes it again") {
        model->radiative_couplings().set_coupling_value(1, 2, 0.25);
        static_cast<void>(initialize(*model, trace, ExistingValues::keep));
        REQUIRE(holds(*model, {.first = 1, .second = 2, .value = 0.25},
                      Origin::user));
    }
}

TEST_CASE("Preparing the couplings changes the structure only for new pairs",
          "[radiative][retracer][existing]") {
    const auto model = make_model();
    auto& matrices = model->network().radiative_matrices();
    const Index stored = matrices.get_num_total_couplings();
    const auto version = matrices.structure_version();
    const SparseMatrix trace = trace_of(*model, traced);
    static_cast<void>(initialize(*model, trace, ExistingValues::replace_all));
    REQUIRE(matrices.get_num_total_couplings() == stored + 1);
    REQUIRE(matrices.structure_version() != version);

    const auto prepared = matrices.structure_version();
    static_cast<void>(initialize(*model, trace, ExistingValues::replace_all));
    REQUIRE(matrices.structure_version() == prepared);

    // Of another size than the model.
    REQUIRE_THROWS_AS(rad::detail::prepare_couplings(*model, SparseMatrix(3, 3),
                                                     ExistingCouplingOptions{}),
                      std::invalid_argument);
}

TEST_CASE("The first trace of a model without radiative couplings",
          "[radiative][retracer][existing]") {
    ThermalMathematicalModel model("empty");
    REQUIRE(add_nodes(model.nodes(), 'D', {1, 2, 3}, 300.0).accepted == 3U);
    REQUIRE(add_nodes(model.nodes(), 'B', {8, 9}, 3.0).accepted == 2U);
    const auto report =
        initialize(model, trace_of(model, traced), ExistingValues::keep);
    REQUIRE(report.user_values_kept + report.file_values_kept == 0U);
    REQUIRE(model.network().radiative_matrices().get_num_total_couplings() ==
            std::ssize(traced));
    REQUIRE(std::ranges::all_of(traced, [&model](const Coupling& coupling) {
        return holds(model, coupling, Origin::radiative);
    }));
}

TEST_CASE("The first trace of a model with a few radiative couplings",
          "[radiative][retracer][existing]") {
    ThermalMathematicalModel model("few");
    REQUIRE(add_nodes(model.nodes(), 'D', {1, 2, 3, 4}, 300.0).accepted == 4U);
    REQUIRE(add_nodes(model.nodes(), 'B', {8, 9, 10}, 3.0).accepted == 3U);
    // Between two diffusive nodes, two boundary ones and one of each, and one
    // that the trace does not find, all of the user.
    constexpr std::array<Coupling, 3> given{
        {{.first = 1, .second = 3, .value = 0.5},
         {.first = 2, .second = 9, .value = 0.6},
         {.first = 8, .second = 10, .value = 0.7}}};
    constexpr Coupling not_found{.first = 3, .second = 4, .value = 0.8};
    std::ranges::for_each(given, [&model](const Coupling& coupling) {
        add(model, coupling, Origin::user);
    });
    add(model, not_found, Origin::user);
    // Before, between and after those, in each row and block.
    constexpr std::array<Coupling, 8> missing{
        {{.first = 1, .second = 2, .value = 1.0},
         {.first = 1, .second = 4, .value = 2.0},
         {.first = 2, .second = 3, .value = 3.0},
         {.first = 2, .second = 8, .value = 4.0},
         {.first = 2, .second = 10, .value = 5.0},
         {.first = 3, .second = 9, .value = 6.0},
         {.first = 8, .second = 9, .value = 7.0},
         {.first = 9, .second = 10, .value = 8.0}}};
    std::vector<Coupling> found(missing.begin(), missing.end());
    found.insert(found.end(), given.begin(), given.end());

    const auto report =
        initialize(model, trace_of(model, found), ExistingValues::keep);
    REQUIRE(report.user_values_kept == 3U);
    REQUIRE(model.network().radiative_matrices().get_num_total_couplings() ==
            std::ssize(found) + 1);
    REQUIRE(std::ranges::all_of(missing, [&model](const Coupling& coupling) {
        return holds(model, coupling, Origin::radiative);
    }));
    REQUIRE(std::ranges::all_of(given, [&model](const Coupling& coupling) {
        return holds(model, coupling, Origin::user);
    }));
    REQUIRE(holds(model, not_found, Origin::user));
}

TEST_CASE("Formulas on radiative couplings that a trace finds",
          "[radiative][retracer][existing][formulas]") {
    const auto model = make_model();
    const EntitiesHelper entities(*model);
    auto& formulas = model->formulas();
    // The user's, on a value of the user and on a computed one.
    formulas.add_formula("GR(1,2)", 0.6);
    formulas.add_formula("GR(2,3)", 0.8);
    // A file's, on a value of the file, and a builder's, on a computed one.
    const std::array<GeneratedFormula, 1> of_file{
        {{.target = entities.radiative_coupling(2, 8), .expression = "0.9"}}};
    REQUIRE(formulas.add_generated_formulas(Origin::esatan_tmm_reader, of_file)
                .added == 1U);
    const std::array<GeneratedFormula, 1> of_builder{
        {{.target = entities.radiative_coupling(4, 9), .expression = "1.1"}}};
    REQUIRE(
        formulas.add_generated_formulas(Origin::conduction_builder, of_builder)
            .added == 1U);
    // Outside the radiative couplings that the trace finds.
    formulas.add_formula("GR(4,8)", 1.2);
    formulas.add_formula("T8", 4.0);

    // The builder's coupling is in the trace too.
    std::vector<Coupling> couplings(traced.begin(), traced.end());
    couplings.push_back({.first = 4, .second = 9, .value = 7.0});
    const SparseMatrix trace = trace_of(*model, couplings);

    SECTION("stay and win when values are kept") {
        const auto report = initialize(*model, trace, ExistingValues::keep);
        REQUIRE(report.formulas_deleted == 0U);
        formulas.apply_formulas();
        REQUIRE(value_of(*model, 1, 2) == 0.6);
        REQUIRE(value_of(*model, 2, 3) == 0.8);
        REQUIRE(value_of(*model, 2, 8) == 0.9);
        REQUIRE(value_of(*model, 4, 9) == 1.1);
    }
    SECTION("stay and win when zeros are replaced") {
        const auto report =
            initialize(*model, trace, ExistingValues::replace_zero);
        REQUIRE(report.formulas_deleted == 0U);
        formulas.apply_formulas();
        REQUIRE(value_of(*model, 1, 2) == 0.6);
        REQUIRE(value_of(*model, 2, 8) == 0.9);
    }
    SECTION("of the user and a file go when all is replaced") {
        const auto report =
            initialize(*model, trace, ExistingValues::replace_all);
        REQUIRE(report.formulas_deleted == 3U);
        REQUIRE_FALSE(formulas.contains("GR(1,2)"));
        REQUIRE_FALSE(formulas.contains("GR(2,3)"));
        REQUIRE_FALSE(formulas.contains("GR(2,8)"));
        REQUIRE(formulas.contains("GR(4,9)"));
        REQUIRE(formulas.contains("GR(4,8)"));
        REQUIRE(formulas.contains("T8"));
        formulas.apply_formulas();
        REQUIRE(value_of(*model, 1, 2) == 1.0);
        REQUIRE(value_of(*model, 2, 3) == 5.0);
        REQUIRE(value_of(*model, 2, 8) == 3.0);
        REQUIRE(value_of(*model, 4, 9) == 1.1);
        REQUIRE(value_of(*model, 4, 8) == 1.2);
    }
}

TEST_CASE("Values of the user and a file through a retrace and the write-back",
          "[radiative][retracer][existing]") {
    const auto model = make_model();
    const SparseMatrix first = trace_of(*model, traced);
    static_cast<void>(initialize(*model, first, ExistingValues::keep));
    auto& matrices = model->network().radiative_matrices();

    // A retrace inside a solve that also finds (3, 9), which has no slot.
    std::vector<Coupling> moved(traced.begin(), traced.end());
    std::ranges::for_each(moved,
                          [](Coupling& coupling) { coupling.value *= 2.0; });
    constexpr Coupling late{.first = 3, .second = 9, .value = 8.0};
    moved.push_back(late);
    const SparseMatrix second = trace_of(*model, moved);
    matrices.enter_solve();
    const auto split = rad::detail::split_into_slots(second, matrices);
    // A callback writes over the file's value during the solve only.
    model->radiative_couplings().set_coupling_value(2, 8, 0.75);
    matrices.leave_solve();
    const auto keeps_given = [&model]() {
        return holds(*model, {.first = 1, .second = 2, .value = 0.5},
                     Origin::user) &&
               holds(*model, {.first = 1, .second = 8, .value = 0.0},
                     Origin::user) &&
               holds(*model, {.first = 2, .second = 8, .value = 0.75},
                     Origin::esatan_tmm_reader);
    };
    REQUIRE(keeps_given());
    REQUIRE(holds(*model, {.first = 2, .second = 3, .value = 10.0},
                  Origin::radiative));

    // The write-back inserts the overflow as computed, and only that.
    REQUIRE(split.overflow.nonZeros() == 1);
    const Index stored = matrices.get_num_total_couplings();
    rad::detail::insert_new_pairs(*model, split.overflow);
    REQUIRE(matrices.get_num_total_couplings() == stored + 1);
    REQUIRE(holds(*model, late, Origin::radiative));
    REQUIRE(keeps_given());

    // The next trace writes the inserted one like the others.
    static_cast<void>(initialize(*model, second, ExistingValues::keep));
    REQUIRE(holds(*model, late, Origin::radiative));
}

TEST_CASE("Radiative couplings through a rebuild with the same pattern",
          "[radiative][retracer][existing][conduction]") {
    const TracedPlate traced_plate;
    REQUIRE(traced_plate.plate.reshape(2.0).existing.in_place);
    REQUIRE(traced_plate.keeps_given());
    REQUIRE(holds(traced_plate.model(), {.first = 3, .second = 9, .value = 3.0},
                  Origin::radiative));
    // The retracer goes on.
    REQUIRE(traced_plate.fit.changed(traced_plate.model()).empty());
}

TEST_CASE("Radiative couplings through a rebuild with one node more",
          "[radiative][retracer][existing][conduction]") {
    TracedPlate traced_plate;
    ThermalMathematicalModel& model = traced_plate.model();
    static_cast<void>(
        traced_plate.plate.remesh(plate_mesh({0.0, 0.25, 0.5, 0.75, 1.0})));
    REQUIRE(traced_plate.keeps_given());
    REQUIRE(traced_plate.fit.changed(model) == "nodes");

    // The next trace writes the couplings of the new node.
    constexpr Coupling added{.first = 4, .second = 9, .value = 5.0};
    std::vector<Coupling> finer(plate_trace.begin(), plate_trace.end());
    finer.push_back(added);
    const auto report =
        initialize(model, trace_of(model, finer), ExistingValues::keep);
    REQUIRE(report.user_values_kept == 1U);
    REQUIRE(report.file_values_kept == 1U);
    REQUIRE(traced_plate.keeps_given());
    REQUIRE(holds(model, added, Origin::radiative));
}

TEST_CASE("Radiative couplings through a rebuild with one node less",
          "[radiative][retracer][existing][conduction]") {
    TracedPlate traced_plate;
    ThermalMathematicalModel& model = traced_plate.model();
    static_cast<void>(traced_plate.plate.remesh(plate_mesh({0.0, 0.5, 1.0})));
    REQUIRE(traced_plate.keeps_given());
    REQUIRE(traced_plate.fit.changed(model) == "nodes");
    // The computed ones of the third node are gone.
    REQUIRE(model.network().radiative_matrices().get_num_total_couplings() ==
            2);
}

TEST_CASE("Changes that need no other initialize() of a retracer",
          "[radiative][retracer]") {
    // New values, formulas and conductive couplings.
    REQUIRE(changed_by([](ThermalMathematicalModel& model) {
                model.nodes().set_T(1, 310.0);
                model.nodes().set_qi(1, 5.0);
                model.radiative_couplings().set_coupling_value(2, 3, 0.4);
                model.parameters().set_parameter("power", 2.0);
                model.parameters().set_table_values("k_plate",
                                                    Eigen::Vector2d(1.0, 2.0));
                model.formulas().add_formula("QI1", "power * 3");
                model.add_conductive_coupling(1, 2, 0.1);
            }).empty());
}

TEST_CASE("Changes of the model that need another initialize() of a retracer",
          "[radiative][retracer]") {
    REQUIRE(changed_by([](ThermalMathematicalModel& model) {
                model.add_node(pycanha::Node(5));
            }) == "nodes");
    REQUIRE(changed_by([](ThermalMathematicalModel& model) {
                model.add_radiative_coupling(3, 4, 0.1);
            }) == "radiative couplings");
}

TEST_CASE("Changes of parameters that need another initialize() of a retracer",
          "[radiative][retracer]") {
    REQUIRE(changed_by([](ThermalMathematicalModel& model) {
                model.parameters().add_parameter("area", 1.0);
            }) == "parameters or tables");
    REQUIRE(changed_by([](ThermalMathematicalModel& model) {
                static_cast<void>(model.parameters().remove_table("eps_paint"));
            }) == "parameters or tables");
    REQUIRE(changed_by([](ThermalMathematicalModel& model) {
                model.parameters().set_table_values("eps_paint",
                                                    Eigen::Vector2d(0.3, 0.8));
            }) == "emissivity table values");
    REQUIRE(changed_by([](ThermalMathematicalModel& model) {
                model.parameters().set_table_x("eps_paint",
                                               Eigen::Vector2d(250.0, 350.0));
            }) == "emissivity table values");
}
