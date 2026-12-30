// PARDISO replaces the pivots it finds too small and reports no error. The
// factors are then those of another matrix: a solve may miss the system by
// orders of magnitude, or satisfy it to rounding with temperatures nothing
// determines. These tests pin that a transient refuses both.

#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

#include "pycanha-core/config.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/crank_nicolson_set.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace {

using pycanha::Node;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Backend;
using pycanha::solvers::Factorization;
using pycanha::solvers::PardisoLevel;
using pycanha::solvers::Settings;
using pycanha::solvers::Storage;
using pycanha::solvers::transient::CrankNicolson;
using pycanha::solvers::transient::CrankNicolsonSet;

using Model = std::shared_ptr<ThermalMathematicalModel>;

constexpr int count = 200;
constexpr int sink = 1000;

// Nodes 1 to `count` without capacity, 10 K above the sink.
Model make_nodes() {
    auto model = std::make_shared<ThermalMathematicalModel>("pivots");
    for (int num = 1; num <= count; ++num) {
        Node node(num);
        node.set_T(310.0);
        model->add_node(node);
    }
    Node boundary(sink);
    boundary.set_type(pycanha::BOUNDARY_NODE);
    boundary.set_T(300.0);
    model->add_node(boundary);
    return model;
}

// One step of the matrix -K alone (no capacity at all), on PARDISO's
// two-level factors.
template <typename Solver>
void set_one_step(Solver& solver, bool reuse_factors) {
    Settings settings;
    settings.storage = Storage::SPARSE;
    settings.backend = Backend::PARDISO;
    settings.pardiso.level = PardisoLevel::TWO_LEVEL;
    // The Cholesky form, the default without radiation or flows, counts no
    // perturbed pivots.
    settings.factorization = Factorization::LU;
    settings.reuse_factors = reuse_factors;
    settings.capacity_delta = 0.0;
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, 1.0, 1.0, 1.0);
}

// What solve() threw, empty when it did not.
template <typename Solver>
std::string refusal(Solver& solver) {
    try {
        solver.solve();
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return {};
}

// A chain whose second half reaches the sink through a coupling stored as
// zero: any common temperature satisfies its balance.
Model make_cut_chain() {
    auto model = make_nodes();
    constexpr int half = count / 2;
    for (int num = 1; num < count; ++num) {
        if (num != half) {
            model->add_conductive_coupling(num, num + 1, 1.0);
        }
    }
    model->add_conductive_coupling(1, sink, 1.0);
    model->add_conductive_coupling(count, sink, 0.0);
    return model;
}

}  // namespace

// NOLINTBEGIN(readability-function-cognitive-complexity)
TEST_CASE("A transient refuses factors with perturbed pivots",
          "[solver][transient][pardiso][pivots]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    // A chain with 1 W/K between neighbours and a flow of 0.5 W/K along it.
    // Every other node has a coupling of -2.5 W/K to the sink, as a formula
    // could write it, which leaves a zero on the diagonal: the rows read
    // (-1.5, 0, -1) and (-1.5, 4, -1). The radiative link of node 1 lets a
    // transient reuse its factors, the default of a radiative network.
    const bool reuse_factors = GENERATE(false, true);
    CAPTURE(reuse_factors);
    auto model = make_nodes();
    for (int num = 1; num <= count; ++num) {
        if (num < count) {
            model->add_conductive_coupling(num, num + 1, 1.0);
            model->add_one_way_coupling(num, num + 1, 0.5);
        }
        model->add_conductive_coupling(num, sink, 1.5);
        if (num % 2 == 0) {
            *model->conductive_couplings().get_coupling_value_ref(num, sink) =
                -2.5;
        }
    }
    model->add_radiative_coupling(1, sink, 0.1);
    CrankNicolson solver(model);
    set_one_step(solver, reuse_factors);
    solver.initialize();
    const std::string message = refusal(solver);
    INFO(message);
    REQUIRE(message.find("singular to working precision") != std::string::npos);
}

TEST_CASE("A transient refuses temperatures that nothing determines",
          "[solver][transient][pardiso][pivots]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const auto model = make_cut_chain();
    CrankNicolson solver(model);
    set_one_step(solver, /*reuse_factors=*/false);
    solver.initialize();
    const std::string message = refusal(solver);
    INFO(message);
    REQUIRE(message.find("perturbed in the LU") != std::string::npos);
    // The group is named by its first nodes.
    REQUIRE(message.find("101, 102") != std::string::npos);

    // Held by the sink, the same network solves.
    *model->conductive_couplings().get_coupling_value_ref(count, sink) = 1.0;
    REQUIRE(refusal(solver).empty());
    REQUIRE(solver.converged());
    REQUIRE(std::abs(model->nodes().get_T(count) - 300.0) < 1e-9);
}

TEST_CASE("A set of transients refuses shared factors with perturbed pivots",
          "[solver][transient][pardiso][pivots]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    CrankNicolsonSet set({make_cut_chain(), make_cut_chain()});
    set_one_step(set, /*reuse_factors=*/false);
    set.initialize();
    const std::string message = refusal(set);
    INFO(message);
    REQUIRE(message.find("singular to working precision") != std::string::npos);
}
// NOLINTEND(readability-function-cognitive-complexity)
