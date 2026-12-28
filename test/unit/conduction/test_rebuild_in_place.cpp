// A build into a thermal model that already holds every node and coupling the
// builder makes: only values are written, in place.

#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <memory>

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/nodesources.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "rebuild_fixtures.hpp"

namespace {

using pycanha::CouplingBlock;
using pycanha::EntitiesHelper;
using pycanha::ExistingValues;
using pycanha::GeneratedFormula;
using pycanha::NodeOwners;
using pycanha::Origin;
using pycanha::SharedNodes;
using pycanha::conduction::TmmBuildOptions;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;
using pycanha::test_rebuild::add_coupling;
using pycanha::test_rebuild::add_nodes;
using pycanha::test_rebuild::Counts;
using pycanha::test_rebuild::counts;
using pycanha::test_rebuild::plate_mesh;
using pycanha::test_rebuild::PlateModel;
using pycanha::test_rebuild::same_blocks;
using pycanha::test_rebuild::same_nodes;
using pycanha::test_rebuild::third;

// A plate of 4 x 2 nodes: 1 to 4 in the first row, 5 to 8 in the second.
[[nodiscard]] ThermalMesh grid_mesh() {
    return plate_mesh({0.0, 0.25, 0.5, 0.75, 1.0}, {0.0, 0.5, 1.0});
}

// Data of the user and of a file on a built plate: values on the builder's
// couplings and capacities, a boundary node and a coupling to it, a load.
void write_user_data(PlateModel& plate) {
    plate.gl().set_coupling_value(1, 2, 9.0);
    plate.gl().set_coupling_value(6, 7, 0.0);
    static_cast<void>(
        add_coupling(plate.gl(), 2, 3, 0.25, Origin::esatan_tmm_reader));
    static_cast<void>(add_nodes(plate.nodes(), 'B', {100}, 250.0));
    plate.gl().add_coupling(3, 100, 0.8);
    REQUIRE(plate.nodes().set_C(5, 2.0));
    REQUIRE(plate.nodes().set_qi(4, 1.5));
}

// A plate built, with a formula of the builder on its coupling (1, 2).
[[nodiscard]] std::unique_ptr<PlateModel> plate_with_builder_formula() {
    auto plate =
        std::make_unique<PlateModel>(plate_mesh({0.0, third, 2 * third, 1.0}));
    static_cast<void>(plate->build());
    const std::array<GeneratedFormula, 1> formula{GeneratedFormula{
        .target = EntitiesHelper(*plate->tmm).conductive_coupling(1, 2),
        .expression = "8.0"}};
    static_cast<void>(plate->formulas().add_generated_formulas(
        Origin::conduction_builder, formula));
    return plate;
}

}  // namespace

// ---------------------------------------------------------------------------
// What a rebuild in place writes and leaves
// ---------------------------------------------------------------------------

TEST_CASE("rebuild in place: a reshape writes the builder's values",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(plate.build());
    const auto report = plate.reshape(2.0);

    REQUIRE(report.existing.merged);
    REQUIRE(report.existing.in_place);
    REQUIRE(counts(report.existing) == Counts{});
    REQUIRE(report.nodes_created == 2U);
    REQUIRE(report.conductors_created == 1U);
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(1.0));
    REQUIRE(plate.gl().source(1, 2) == Origin::conduction_builder);
    REQUIRE(plate.nodes().get_C(1) == Catch::Approx(1.0));
    REQUIRE(plate.nodes().get_fx(2) == Catch::Approx(1.5));
}

TEST_CASE("rebuild in place: the model's status and value addresses stay",
          "[conduction][rebuild]") {
    PlateModel plate(grid_mesh());
    static_cast<void>(plate.build());
    write_user_data(plate);
    const auto& block = plate.gl().matrices().sparse(CouplingBlock::dd);
    const auto status = plate.tmm->status();
    const double* const couplings = block.valuePtr();
    const double* const capacity = plate.nodes().get_C_value_ref(1);
    const auto report = plate.reshape(2.0);

    REQUIRE(report.existing.in_place);
    REQUIRE(plate.tmm->status() == status);
    REQUIRE(block.valuePtr() == couplings);
    REQUIRE(plate.nodes().get_C_value_ref(1) == capacity);
}

TEST_CASE("rebuild in place: a build into an empty model is not a rebuild",
          "[conduction][rebuild]") {
    const PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    const auto report = plate.build();
    REQUIRE_FALSE(report.existing.merged);
    REQUIRE_FALSE(report.existing.in_place);
}

TEST_CASE("rebuild in place: values of the user and of a file stay",
          "[conduction][rebuild]") {
    PlateModel plate(grid_mesh());
    static_cast<void>(plate.build());
    write_user_data(plate);
    const auto report = plate.reshape(2.0);

    REQUIRE(counts(report.existing) ==
            Counts{.user_values_kept = 3, .file_values_kept = 1});
    REQUIRE(plate.gl().get_coupling_value(1, 2) == 9.0);
    REQUIRE(plate.gl().source(1, 2) == Origin::user);
    REQUIRE(plate.gl().get_coupling_value(6, 7) == 0.0);
    REQUIRE(plate.gl().get_coupling_value(2, 3) == 0.25);
    REQUIRE(plate.gl().source(2, 3) == Origin::esatan_tmm_reader);
    REQUIRE(plate.gl().get_coupling_value(3, 100) == 0.8);
    REQUIRE(plate.nodes().get_C(5) == 2.0);
    REQUIRE(plate.nodes().get_qi(4) == 1.5);
    // The builder's own: 0.5 wide and 0.5 long now, 1 thick.
    REQUIRE(plate.gl().get_coupling_value(3, 4) == Catch::Approx(1.0));
    REQUIRE(plate.nodes().get_C(1) == Catch::Approx(0.25));
}

TEST_CASE("rebuild in place: couplings to nodes the user made boundary",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.25, 0.5, 0.75, 1.0}));
    static_cast<void>(plate.build());
    REQUIRE(plate.nodes().set_type(3, 'B'));
    REQUIRE(plate.nodes().set_type(4, 'B'));
    plate.gl().set_coupling_value(3, 4, 7.0);
    const auto status = plate.tmm->status();
    const auto report = plate.reshape(2.0);

    REQUIRE(report.existing.in_place);
    REQUIRE(plate.tmm->status() == status);
    REQUIRE(counts(report.existing) == Counts{.user_values_kept = 1});
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(2.0));
    REQUIRE(plate.gl().get_coupling_value(2, 3) == Catch::Approx(2.0));
    REQUIRE(plate.gl().get_coupling_value(3, 4) == 7.0);
}

TEST_CASE("rebuild in place: a coordinate that was zero gets its entry",
          "[conduction][rebuild]") {
    // From one end at x = 0, no centroid is at 0; from x = -0.25 the first is.
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    const auto from = [&plate](double start) {
        plate.plate->set_primitive(Rectangle(
            {start, 0.0, 0.0}, {start + 1.0, 0.0, 0.0}, {start, 1.0, 0.0}));
        return plate.build();
    };
    static_cast<void>(from(-0.25));
    REQUIRE(plate.nodes().get_fx(1) == 0.0);
    const auto status = plate.tmm->status();

    REQUIRE(from(0.0).existing.in_place);
    REQUIRE(plate.nodes().get_fx(1) == Catch::Approx(0.25));
    REQUIRE(from(-0.25).existing.in_place);
    REQUIRE(plate.nodes().get_fx(1) == 0.0);
    REQUIRE(plate.nodes().get_fx(2) == Catch::Approx(0.5));
    REQUIRE(plate.tmm->status() == status);
}

TEST_CASE("rebuild in place: a node the user also made is shared",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(plate.build());
    static_cast<void>(add_nodes(plate.nodes(), 'D', {3}, 3.0));
    plate.gl().add_coupling(2, 3, 4.0);
    const auto status = plate.tmm->status();
    TmmBuildOptions options;
    options.existing.shared_nodes = SharedNodes::share;
    const auto report =
        plate.remesh(plate_mesh({0.0, third, 2 * third, 1.0}), options);

    // The builder's third node and its coupling were there, of the user.
    REQUIRE(report.existing.in_place);
    REQUIRE(plate.tmm->status() == status);
    REQUIRE(counts(report.existing) ==
            Counts{.nodes_shared = 1, .user_values_kept = 1});
    REQUIRE(plate.nodes().owners(3) ==
            NodeOwners{.geometry = true, .user = true});
    REQUIRE(plate.nodes().get_T(3) == 3.0);
    REQUIRE(plate.nodes().get_C(3) == Catch::Approx(third));
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(3.0));
    REQUIRE(plate.gl().get_coupling_value(2, 3) == 4.0);
}

// ---------------------------------------------------------------------------
// Formulas
// ---------------------------------------------------------------------------

TEST_CASE("rebuild in place: formulas of the user and of a file stay",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, third, 2 * third, 1.0}));
    static_cast<void>(plate.build());
    plate.tmm->parameters().add_parameter("k", 6.0);
    plate.formulas().add_formula("GL(1,2)", "k");
    const std::array<GeneratedFormula, 1> file_formula{GeneratedFormula{
        .target = EntitiesHelper(*plate.tmm).conductive_coupling(2, 3),
        .expression = "2 * k"}};
    static_cast<void>(plate.formulas().add_generated_formulas(
        Origin::esatan_tmm_reader, file_formula));
    const auto status = plate.tmm->status();
    const auto report = plate.reshape(2.0);

    // The values were the builder's: written, until the formulas run.
    REQUIRE(report.existing.in_place);
    REQUIRE(counts(report.existing) == Counts{});
    REQUIRE(plate.tmm->status() == status);
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(1.5));
    plate.formulas().apply_formulas();
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(6.0));
    REQUIRE(plate.gl().get_coupling_value(2, 3) == Catch::Approx(12.0));
}

TEST_CASE("rebuild in place: the builder's formulas go",
          "[conduction][rebuild]") {
    auto plate = plate_with_builder_formula();
    const auto status = plate->tmm->status();
    const auto report = plate->reshape(2.0);

    REQUIRE(report.existing.in_place);
    REQUIRE(counts(report.existing) == Counts{.formulas_removed = 1});
    REQUIRE(plate->formulas().size() == 0U);
    REQUIRE(plate->tmm->status().structure == status.structure);
    REQUIRE(plate->tmm->status().formulas != status.formulas);
    plate->formulas().apply_formulas();
    REQUIRE(plate->gl().get_coupling_value(1, 2) == Catch::Approx(1.5));
}

TEST_CASE("rebuild in place: replace_all deletes formulas on its values only",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(plate.build());
    plate.formulas().add_formula("GL(1,2)", "6.0");
    plate.formulas().add_formula("C1", "7.0");
    plate.formulas().add_formula("QI1", "0.1 * T2");
    plate.formulas().apply_formulas();
    TmmBuildOptions options;
    options.existing.values = ExistingValues::replace_all;
    const auto report = plate.reshape(2.0, options);

    REQUIRE(report.existing.in_place);
    REQUIRE(report.existing.formulas_deleted == 2U);
    REQUIRE(plate.formulas().size() == 1U);
    REQUIRE(plate.formulas().contains("QI1"));
    plate.formulas().apply_formulas();
    REQUIRE(plate.gl().get_coupling_value(1, 2) == Catch::Approx(1.0));
    REQUIRE(plate.nodes().get_C(1) == Catch::Approx(1.0));
}

// ---------------------------------------------------------------------------
// Changes that are not in place
// ---------------------------------------------------------------------------

TEST_CASE("rebuild in place: not with couplings the builder did not make",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, third, 2 * third, 1.0}));
    TmmBuildOptions options;
    options.intra_primitive_conductors = false;
    static_cast<void>(plate.build(options));
    const auto report = plate.build();
    REQUIRE_FALSE(report.existing.in_place);
    REQUIRE(counts(report.existing) == Counts{.couplings_added = 2});
}

TEST_CASE("rebuild in place: not with other couplings of the same nodes",
          "[conduction][rebuild]") {
    // Two rows of three nodes and three rows of two: as many nodes, other
    // neighbours.
    PlateModel plate(plate_mesh({0.0, third, 2 * third, 1.0}, {0.0, 0.5, 1.0}));
    static_cast<void>(plate.build());
    const auto status = plate.tmm->status();
    const auto report =
        plate.remesh(plate_mesh({0.0, 0.5, 1.0}, {0.0, third, 2 * third, 1.0}));
    REQUIRE_FALSE(report.existing.in_place);
    REQUIRE(plate.tmm->status().structure.nodes == status.structure.nodes);
    REQUIRE(plate.tmm->status().structure.conductive !=
            status.structure.conductive);
}

TEST_CASE("rebuild in place: not with a coupling the builder leaves",
          "[conduction][rebuild]") {
    // Every coupling it makes is stored, and one more of its own.
    PlateModel plate(plate_mesh({0.0, third, 2 * third, 1.0}));
    static_cast<void>(plate.build());
    static_cast<void>(
        add_coupling(plate.gl(), 1, 3, 5.0, Origin::conduction_builder));
    const auto report = plate.build();
    REQUIRE_FALSE(report.existing.in_place);
    REQUIRE(counts(report.existing) == Counts{.couplings_removed = 1});
    REQUIRE_FALSE(plate.gl().source(1, 3).has_value());
}

TEST_CASE("rebuild in place: not with a boundary coupling the builder leaves",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, third, 2 * third, 1.0}));
    static_cast<void>(plate.build());
    REQUIRE(plate.nodes().set_type(3, 'B'));
    static_cast<void>(
        add_coupling(plate.gl(), 1, 3, 5.0, Origin::conduction_builder));
    const auto report = plate.build();
    REQUIRE_FALSE(report.existing.in_place);
    REQUIRE(counts(report.existing) == Counts{.couplings_removed = 1});
    REQUIRE(plate.gl().get_coupling_value(2, 3) == Catch::Approx(3.0));
}

TEST_CASE("rebuild in place: not with nodes added, removed or released",
          "[conduction][rebuild]") {
    PlateModel plate(plate_mesh({0.0, 0.5, 1.0}));
    static_cast<void>(plate.build());
    const auto added = plate.remesh(plate_mesh({0.0, third, 2 * third, 1.0}));
    REQUIRE_FALSE(added.existing.in_place);
    const auto removed = plate.remesh(plate_mesh({0.0, 0.5, 1.0}));
    REQUIRE_FALSE(removed.existing.in_place);
    REQUIRE(removed.existing.nodes_removed == 1U);

    static_cast<void>(add_nodes(plate.nodes(), 'D', {3}, 3.0));
    TmmBuildOptions options;
    options.existing.shared_nodes = SharedNodes::share;
    static_cast<void>(
        plate.remesh(plate_mesh({0.0, third, 2 * third, 1.0}), options));
    const auto released = plate.remesh(plate_mesh({0.0, 0.5, 1.0}), options);
    REQUIRE_FALSE(released.existing.in_place);
    REQUIRE(released.existing.nodes_released == 1U);
}

// ---------------------------------------------------------------------------
// Exactness
// ---------------------------------------------------------------------------

TEST_CASE("rebuild in place: a fresh build plus the same writes, bit for bit",
          "[conduction][rebuild]") {
    PlateModel rebuilt(grid_mesh());
    static_cast<void>(rebuilt.build());
    write_user_data(rebuilt);
    REQUIRE(rebuilt.reshape(1.7).existing.in_place);

    PlateModel fresh(grid_mesh());
    static_cast<void>(fresh.reshape(1.7));
    write_user_data(fresh);
    REQUIRE(same_blocks(*rebuilt.tmm, *fresh.tmm));
    REQUIRE(same_nodes(*rebuilt.tmm, *fresh.tmm));
}

TEST_CASE("rebuild in place: the merge into new blocks, bit for bit",
          "[conduction][rebuild]") {
    // A coupling of the builder's that it no longer makes sends the second
    // model through the merge; the result is the same.
    PlateModel in_place(grid_mesh());
    static_cast<void>(in_place.build());
    write_user_data(in_place);
    REQUIRE(in_place.reshape(1.7).existing.in_place);

    PlateModel merged(grid_mesh());
    static_cast<void>(merged.build());
    write_user_data(merged);
    static_cast<void>(
        add_coupling(merged.gl(), 1, 8, 5.0, Origin::conduction_builder));
    REQUIRE_FALSE(merged.reshape(1.7).existing.in_place);
    REQUIRE(same_blocks(*in_place.tmm, *merged.tmm));
    REQUIRE(same_nodes(*in_place.tmm, *merged.tmm));
}
