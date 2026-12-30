// Couplings added one at a time wait in a list of pending insertions until an
// access needs them stored. These tests pin what callers see meanwhile:
// values, counts, warnings, structure versions and value pointers read as
// if every coupling had been stored at once.

#include <algorithm>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace {

using pycanha::CouplingBlock;
using pycanha::CouplingMatrices;
using pycanha::CouplingMerge;
using pycanha::Couplings;
using pycanha::Node;
using pycanha::NodeNum;
using pycanha::Nodes;

using AddOne = void (Couplings::*)(pycanha::Index, pycanha::Index, double);

constexpr int diffusive_count = 40;
constexpr int boundary_count = 5;
constexpr int first_boundary = 1000;
constexpr int step = 10;

// Number of the k-th node: diffusive 10, 20, ..., 400, then boundary 1000,
// 1010, ..., 1040, so that nodes can be inserted between them. Every block
// is used.
NodeNum number(int k) {
    return static_cast<NodeNum>(
        k < diffusive_count ? step * (k + 1)
                            : first_boundary + (step * (k - diffusive_count)));
}

std::shared_ptr<Nodes> make_nodes() {
    auto nodes = std::make_shared<Nodes>();
    for (int k = 0; k < diffusive_count + boundary_count; ++k) {
        Node node(number(k));
        if (k >= diffusive_count) {
            node.set_type(pycanha::BOUNDARY_NODE);
        }
        nodes->add_node(node);
    }
    return nodes;
}

struct Pairs {
    std::vector<NodeNum> node_1;
    std::vector<NodeNum> node_2;
    std::vector<double> values;
};

// Random pairs over the three blocks, in random order and with repeats.
Pairs random_pairs(std::size_t count, unsigned seed) {
    std::mt19937 generator(seed);
    std::uniform_int_distribution<int> pick(
        0, diffusive_count + boundary_count - 1);
    std::uniform_real_distribution<double> value(0.1, 2.0);
    Pairs pairs;
    while (pairs.values.size() < count) {
        const int first = pick(generator);
        const int second = pick(generator);
        if (first == second) {
            continue;
        }
        pairs.node_1.push_back(number(first));
        pairs.node_2.push_back(number(second));
        pairs.values.push_back(value(generator));
    }
    return pairs;
}

void add_one(Couplings& couplings, CouplingMerge merge, NodeNum node_1,
             NodeNum node_2, double value) {
    switch (merge) {
        case CouplingMerge::OVERWRITE:
            couplings.add_ovw_coupling(node_1, node_2, value);
            break;
        case CouplingMerge::SUM:
            couplings.add_sum_coupling(node_1, node_2, value);
            break;
        case CouplingMerge::NEW:
            couplings.add_new_coupling(node_1, node_2, value);
            break;
    }
}

void add_each(Couplings& couplings, const Pairs& pairs, CouplingMerge merge) {
    for (std::size_t k = 0; k < pairs.values.size(); ++k) {
        add_one(couplings, merge, pairs.node_1[k], pairs.node_2[k],
                pairs.values[k]);
    }
}

// The same couplings, in the same storage order, with the same bits.
bool same_couplings(Couplings& lhs, Couplings& rhs) {
    const auto left = lhs.to_arrays();
    const auto right = rhs.to_arrays();
    const auto same_bits = [](double a, double b) {
        return std::bit_cast<std::uint64_t>(a) ==
               std::bit_cast<std::uint64_t>(b);
    };
    return left.node_1 == right.node_1 && left.node_2 == right.node_2 &&
           std::ranges::equal(left.values, right.values, same_bits);
}

std::uint64_t version_of(const Couplings& couplings) {
    return couplings.get_coupling_matrices().structure_version();
}

// Coupling (10, 20) = 1.0, stored or still pending.
Couplings one_coupling(bool stored) {
    Couplings couplings(make_nodes());
    couplings.add_coupling(10, 20, 1.0);
    if (stored) {
        couplings.get_coupling_matrices().compress();
    }
    return couplings;
}

// Every message one single add of (20, 10) logs, one per line.
std::string logged_by(Couplings& couplings, AddOne add, double value) {
    pycanha::clear_log_records();
    (couplings.*add)(20, 10, value);
    std::string text;
    for (const auto& record : pycanha::log_records(10)) {
        text += record.message + "\n";
    }
    return text;
}

}  // namespace

TEST_CASE("Couplings added one at a time equal the same calls in bulk",
          "[couplings][single]") {
    const CouplingMerge merge = GENERATE(
        CouplingMerge::OVERWRITE, CouplingMerge::SUM, CouplingMerge::NEW);
    const bool preloaded = GENERATE(false, true);
    const Pairs pairs = random_pairs(400, 7U);

    Couplings single(make_nodes());
    Couplings bulk(make_nodes());
    if (preloaded) {
        // Stored couplings first, so later adds also hit stored ones.
        const Pairs stored = random_pairs(150, 11U);
        static_cast<void>(
            single.add_couplings(stored.node_1, stored.node_2, stored.values));
        static_cast<void>(
            bulk.add_couplings(stored.node_1, stored.node_2, stored.values));
    }
    add_each(single, pairs, merge);
    static_cast<void>(
        bulk.add_couplings(pairs.node_1, pairs.node_2, pairs.values, merge));

    // Counted before they are stored, then stored identically.
    const auto& pending = std::as_const(single).get_coupling_matrices();
    const auto& stored = std::as_const(bulk).get_coupling_matrices();
    REQUIRE(pending.get_num_diff_diff_couplings() ==
            stored.get_num_diff_diff_couplings());
    REQUIRE(pending.get_num_diff_bound_couplings() ==
            stored.get_num_diff_bound_couplings());
    REQUIRE(pending.get_num_bound_bound_couplings() ==
            stored.get_num_bound_bound_couplings());
    REQUIRE(same_couplings(single, bulk));
}

TEST_CASE("Couplings not stored yet are read, found and counted",
          "[couplings][single]") {
    Couplings couplings(make_nodes());
    couplings.add_coupling(10, 20, 1.5);
    couplings.add_coupling(30, first_boundary, 2.5);
    couplings.add_coupling(first_boundary, first_boundary + step, 3.5);

    const CouplingMatrices& before =
        std::as_const(couplings).get_coupling_matrices();
    // Waiting, not stored...
    REQUIRE(before.sources(CouplingBlock::dd).pending_count() == 1);
    REQUIRE(before.get_num_total_couplings() == 3);
    REQUIRE(couplings.get_coupling_value(20, 10) == 1.5);
    REQUIRE(couplings.get_coupling_value(first_boundary, 30) == 2.5);
    REQUIRE(couplings.coupling_exists(first_boundary + step, first_boundary));
    REQUIRE_FALSE(couplings.coupling_exists(10, 30));
    // ...read by coupling index in storage order (node 30 is index 2)...
    const auto entry = before.get_idxs_and_coupling_value_from_coupling_idx(1);
    REQUIRE(entry == std::tuple<pycanha::Index, pycanha::Index, double>{
                         2, diffusive_count, 2.5});
    REQUIRE(before.get_sparse_dd().nonZeros() == 1);
    // ...and stored by the accessor that hands the blocks out.
    const CouplingMatrices& after = couplings.get_coupling_matrices();
    REQUIRE(after.sources(CouplingBlock::dd).pending_count() == 0);
    REQUIRE(after.sparse_dd().nonZeros() == 1);
    REQUIRE(after.sparse_db().nonZeros() == 1);
    REQUIRE(after.sparse_bb().nonZeros() == 1);
    REQUIRE(after.get_idxs_and_coupling_value_from_coupling_idx(1) == entry);

    // A value set before storing is the one stored.
    couplings.add_coupling(40, 50, 1.0);
    couplings.set_coupling_value(50, 40, 4.0);
    REQUIRE(couplings.get_coupling_matrices().sparse_dd().coeff(3, 4) == 4.0);
}

TEST_CASE("Overwrite warnings read the same for stored and pending couplings",
          "[couplings][single]") {
    Couplings couplings = one_coupling(/*stored=*/GENERATE(false, true));
    const auto version = version_of(couplings);
    // The same value again says nothing; another one is reported once.
    REQUIRE(logged_by(couplings, &Couplings::add_ovw_coupling_verbose, 1.0)
                .empty());
    REQUIRE(logged_by(couplings, &Couplings::add_ovw_coupling_verbose, 2.0) ==
            "Duplicated coupling at indexes (0, 1). Overwriting old value: 1 "
            "with: 2\n");
    REQUIRE(logged_by(couplings, &Couplings::add_ovw_coupling, 3.0).empty());
    REQUIRE(couplings.get_coupling_value(10, 20) == 3.0);
    REQUIRE(version_of(couplings) == version);
}

TEST_CASE(
    "Sum and keep warnings read the same for stored and pending couplings",
    "[couplings][single]") {
    Couplings couplings = one_coupling(/*stored=*/GENERATE(false, true));
    const auto version = version_of(couplings);
    REQUIRE(logged_by(couplings, &Couplings::add_sum_coupling_verbose, 0.5) ==
            "Duplicated coupling at indexes (0, 1). Adding up old value: 1 "
            "with: 0.5\n");
    REQUIRE(logged_by(couplings, &Couplings::add_sum_coupling, 0.5).empty());
    REQUIRE(logged_by(couplings, &Couplings::add_new_coupling, 9.0) ==
            "Duplicated coupling at indexes (0, 1). Old value: 2 left "
            "unchanged.\n");
    REQUIRE(couplings.get_coupling_value(10, 20) == 2.0);
    REQUIRE(version_of(couplings) == version);
}

TEST_CASE("A single insertion changes the version once, storing it never",
          "[couplings][single][structure_version]") {
    Couplings couplings(make_nodes());
    const auto start = version_of(couplings);
    couplings.add_coupling(10, 20, 1.0);
    couplings.add_coupling(30, first_boundary, 1.0);
    REQUIRE(version_of(couplings) == start + 2U);
    couplings.add_sum_coupling(20, 10, 1.0);
    REQUIRE(version_of(couplings) == start + 2U);

    // Every access that stores them leaves the version alone.
    static_cast<void>(couplings.get_coupling_value_ref(10, 20));
    REQUIRE(version_of(couplings) == start + 2U);
    couplings.get_coupling_matrices().compress();
    static_cast<void>(couplings.to_arrays());
    REQUIRE(version_of(couplings) == start + 2U);
}

TEST_CASE("Value pointers stay valid while the structure version does",
          "[couplings][single][pointer]") {
    Couplings couplings(make_nodes());
    couplings.add_coupling(10, 20, 1.0);
    couplings.add_coupling(20, 30, 1.0);
    // The diffusive-boundary block still has a coupling to store when the
    // pointer into the diffusive block is taken.
    couplings.add_coupling(10, first_boundary, 1.0);
    double* value = couplings.get_coupling_value_ref(10, 20);
    REQUIRE(value != nullptr);
    const auto version = version_of(couplings);

    // New values for existing couplings, through every single call...
    couplings.add_ovw_coupling(20, 10, 2.0);
    REQUIRE(*value == 2.0);
    couplings.add_sum_coupling(10, 20, 1.0);
    REQUIRE(*value == 3.0);
    couplings.add_new_coupling(10, 20, 7.0);
    couplings.set_coupling_value(10, 20, 4.0);
    REQUIRE(*value == 4.0);
    const std::vector<NodeNum> first{20};
    const std::vector<NodeNum> second{10};
    const std::vector<double> bulk_value{5.0};
    static_cast<void>(couplings.set_values(first, second, bulk_value));
    REQUIRE(*value == 5.0);
    // ...and every access that stores the rest.
    couplings.get_coupling_matrices().compress();
    static_cast<void>(couplings.to_arrays());
    static_cast<void>(couplings.get_coupling_value_ref(10, first_boundary));
    REQUIRE(version_of(couplings) == version);

    *value = 6.0;
    REQUIRE(couplings.get_coupling_value(10, 20) == 6.0);
}

TEST_CASE("Pending couplings follow node insertions, removals and moves",
          "[couplings][single]") {
    auto pending_nodes = make_nodes();
    auto stored_nodes = make_nodes();
    Couplings pending(pending_nodes);
    Couplings stored(stored_nodes);
    const Pairs pairs = random_pairs(200, 3U);
    // One container stores after every add, the other only when it must.
    const auto add_both = [&](std::size_t begin, std::size_t end) {
        for (std::size_t k = begin; k < end; ++k) {
            pending.add_coupling(pairs.node_1[k], pairs.node_2[k],
                                 pairs.values[k]);
            stored.add_coupling(pairs.node_1[k], pairs.node_2[k],
                                pairs.values[k]);
            stored.get_coupling_matrices().compress();
        }
    };

    // Between stored nodes of each block, so the stored couplings move.
    add_both(0, 50);
    for (const auto& nodes : {pending_nodes, stored_nodes}) {
        Node inserted(15);
        nodes->add_node(inserted);
        Node middle(first_boundary + 5);
        middle.set_type(pycanha::BOUNDARY_NODE);
        nodes->add_node(middle);
    }
    add_both(50, 100);
    for (const auto& nodes : {pending_nodes, stored_nodes}) {
        nodes->remove_node(70);
    }
    add_both(100, 150);
    for (const auto& nodes : {pending_nodes, stored_nodes}) {
        REQUIRE(nodes->set_type(120, 'B'));
    }
    add_both(150, 200);
    REQUIRE(same_couplings(pending, stored));
    REQUIRE(pending.get_coupling_matrices().get_num_total_couplings() > 100);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("A coupling of a node with itself is refused by index",
          "[couplings][single]") {
    pycanha::ThermalNetwork network;
    for (int number = 1; number <= 3; ++number) {
        Node node(number);
        node.set_T(300.0);
        network.add_node(node);
    }
    auto& conductive = network.conductive_couplings();
    conductive.add_coupling(1, 2, 3.0);
    conductive.add_coupling(2, 3, 4.0);
    auto& matrices = network.conductive_matrices();
    REQUIRE_FALSE(matrices.add_ovw_coupling_from_node_idxs(1, 1, 9.0));
    REQUIRE_FALSE(matrices.add_ovw_coupling_from_node_idxs_verbose(1, 1, 9.0));
    REQUIRE_FALSE(matrices.add_sum_coupling_from_node_idxs(1, 1, 9.0));
    REQUIRE_FALSE(matrices.add_sum_coupling_from_node_idxs_verbose(1, 1, 9.0));
    REQUIRE_FALSE(matrices.add_new_coupling_from_node_idxs(1, 1, 9.0));
    REQUIRE(matrices.get_num_total_couplings() == 2);

    // Moving a node to the boundary writes every coupling again.
    network.nodes().set_type(3, pycanha::BOUNDARY_NODE);
    REQUIRE(conductive.get_coupling_value(1, 2) == 3.0);
    REQUIRE(conductive.get_coupling_value(2, 3) == 4.0);
}

TEST_CASE("Formulas write couplings that were added one at a time",
          "[couplings][single][formulas]") {
    auto network = std::make_shared<pycanha::ThermalNetwork>();
    auto parameters = std::make_shared<pycanha::Parameters>();
    pycanha::Formulas formulas(network, parameters);
    for (int number = 1; number <= 4; ++number) {
        Node node(number);
        node.set_T(300.0);
        network->add_node(node);
    }
    auto& conductive = network->conductive_couplings();
    conductive.add_coupling(1, 2, 1.0);
    conductive.add_coupling(3, 4, 2.0);
    formulas.add_formula("GL(1,2)", "3.0 * GL(3,4)");
    formulas.apply_formulas();
    REQUIRE(conductive.get_coupling_value(1, 2) == 6.0);

    // A coupling added afterwards makes the compiled pointers stale; the
    // next application takes them again from the stored values.
    conductive.add_coupling(2, 3, 1.0);
    conductive.set_coupling_value(3, 4, 5.0);
    formulas.apply_formulas();
    REQUIRE(conductive.get_coupling_value(1, 2) == 15.0);
    REQUIRE(conductive.get_coupling_value(2, 3) == 1.0);
}
