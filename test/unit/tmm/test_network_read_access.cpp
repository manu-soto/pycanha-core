#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <utility>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace {

using pycanha::CouplingMatrices;
using pycanha::Index;
using pycanha::ThermalMathematicalModel;
using pycanha::ThermalNetwork;

constexpr Index sized_nodes = 3;
constexpr Index all_nodes = 5;

// Three diffusive nodes with a conductive and a radiative coupling, every
// block sized to them; then two diffusive nodes appended at the end of
// their block, which grow the blocks only at the next writable access.
std::unique_ptr<ThermalMathematicalModel> model_with_appended_nodes() {
    auto model = std::make_unique<ThermalMathematicalModel>("read_access");
    for (const int number : {1, 2, 3}) {
        model->add_node(number);
    }
    model->add_conductive_coupling(1, 2, 1.0);
    model->add_radiative_coupling(2, 3, 0.1);
    model->network().synchronize_structure();
    model->add_node(4);
    model->add_node(5);
    return model;
}

Index rows_of(const CouplingMatrices& matrices) {
    return matrices.sparse_dd().rows();
}

}  // namespace

TEST_CASE("The read-only conductive matrices leave the blocks unsized",
          "[thermalnetwork][read_only]") {
    const auto model = model_with_appended_nodes();
    const ThermalNetwork& read_only = model->network();

    REQUIRE(rows_of(read_only.conductive_matrices()) == sized_nodes);
    REQUIRE(read_only.conductive_matrices().get_num_total_couplings() == 1);
    REQUIRE(rows_of(read_only.conductive_matrices()) == sized_nodes);

    // The writable access sizes them to the nodes.
    REQUIRE(rows_of(model->network().conductive_matrices()) == all_nodes);
}

TEST_CASE("The read-only radiative matrices leave the blocks unsized",
          "[thermalnetwork][read_only]") {
    const auto model = model_with_appended_nodes();
    const ThermalNetwork& read_only = model->network();

    REQUIRE(rows_of(read_only.radiative_matrices()) == sized_nodes);
    REQUIRE(read_only.radiative_matrices().get_num_total_couplings() == 1);
    REQUIRE(rows_of(read_only.radiative_matrices()) == sized_nodes);

    REQUIRE(rows_of(model->network().radiative_matrices()) == all_nodes);
}

TEST_CASE("Structure versions and solver settings leave the blocks as they are",
          "[thermalnetwork][read_only]") {
    const auto model = model_with_appended_nodes();
    const ThermalMathematicalModel& read_only = *model;
    const auto versions = read_only.structure_versions();
    REQUIRE(versions == read_only.network().structure_versions());
    const auto context = pycanha::solvers::resolve_context(
        pycanha::solvers::SolverType::STEADY_STATE, read_only);
    REQUIRE(context.has_radiation.value_or(false));

    const ThermalNetwork& network = read_only.network();
    REQUIRE(rows_of(network.conductive_matrices()) == sized_nodes);
    REQUIRE(rows_of(network.radiative_matrices()) == sized_nodes);

    // Sizing the blocks changes no structure version.
    model->network().synchronize_structure();
    REQUIRE(rows_of(network.conductive_matrices()) == all_nodes);
    REQUIRE(std::as_const(*model).structure_versions() == versions);
}
