#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/couplingsources.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "radiative/retracer_network.hpp"

namespace pycanha {

// Test hook. Sources that are all the same would hide an entry moved to the
// wrong place: the tests give each stored coupling a source drawn at random.
struct CouplingMatricesTestAccess {
    static void mix_sources(CouplingMatrices& matrices, std::uint32_t seed) {
        static constexpr std::array<Origin, 7> origins{
            Origin::user,
            Origin::conduction_builder,
            Origin::etms_reader,
            Origin::esatan_tmm_reader,
            Origin::steptas_gmm_reader,
            Origin::orbital_loads,
            Origin::radiative};
        std::seed_seq seeds{seed};
        std::mt19937 rng(seeds);
        std::uniform_int_distribution<std::size_t> pick(0U,
                                                        origins.size() - 1U);
        matrices.compress();
        for (CouplingSources& sources : matrices._sources) {
            std::ranges::generate(sources._origins,
                                  [&] { return origins.at(pick(rng)); });
        }
    }
};

}  // namespace pycanha

using pycanha::BulkReport;
using pycanha::ConductiveCouplings;
using pycanha::CouplingBlock;
using pycanha::CouplingChunk;
using pycanha::CouplingMatrices;
using pycanha::CouplingMatricesTestAccess;
using pycanha::CouplingMerge;
using pycanha::Couplings;
using pycanha::CouplingSources;
using pycanha::FlattenMapping;
using pycanha::Index;
using pycanha::Node;
using pycanha::NodeNum;
using pycanha::Nodes;
using pycanha::Origin;
using pycanha::OriginRank;
using pycanha::RadiativeCouplings;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;
using pycanha::to_sizet;

namespace {

using Pair = std::pair<NodeNum, NodeNum>;
using PairSources = std::map<Pair, Origin>;

constexpr std::array<CouplingBlock, 3> all_blocks{
    CouplingBlock::dd, CouplingBlock::db, CouplingBlock::bb};

[[nodiscard]] Pair ordered(NodeNum first, NodeNum second) {
    return {std::min(first, second), std::max(first, second)};
}

[[nodiscard]] CouplingMatrices& matrices_of(Couplings& couplings) {
    return couplings.get_coupling_matrices();
}
[[nodiscard]] CouplingMatrices& matrices_of(ConductiveCouplings& couplings) {
    return couplings.matrices();
}
[[nodiscard]] CouplingMatrices& matrices_of(RadiativeCouplings& couplings) {
    return couplings.matrices();
}

// The laid-out sources of the three blocks, in storage order, after a
// compress; each block holds exactly one per stored coupling.
[[nodiscard]] std::vector<Origin> laid_out(CouplingMatrices& matrices) {
    matrices.compress();
    std::vector<Origin> all;
    for (const CouplingBlock block : all_blocks) {
        const CouplingSources& sources = matrices.sources(block);
        REQUIRE(sources.form() == CouplingSources::Form::dense);
        REQUIRE(sources.pending_count() == 0U);
        REQUIRE(sources.laid_out().size() ==
                to_sizet(matrices.sparse(block).data().size()));
        all.insert(all.end(), sources.laid_out().begin(),
                   sources.laid_out().end());
    }
    return all;
}

// The source of every stored coupling, keyed by its (smaller, larger) node
// numbers. It is read slot by slot: to_arrays lists the couplings in storage
// order, block after block, which is the order of the laid-out sources. The
// query by pair must agree with the slot.
template <typename CouplingSet>
[[nodiscard]] PairSources sources_by_pair(CouplingSet& couplings) {
    const std::vector<Origin> slots = laid_out(matrices_of(couplings));
    const auto arrays = couplings.to_arrays();
    REQUIRE(slots.size() == arrays.values.size());
    PairSources pairs;
    for (std::size_t entry = 0; entry < slots.size(); ++entry) {
        pairs[ordered(arrays.node_1[entry], arrays.node_2[entry])] =
            slots[entry];
        REQUIRE(couplings.source(arrays.node_1[entry], arrays.node_2[entry]) ==
                slots[entry]);
    }
    return pairs;
}

// Diffusive nodes 1..diffusive and boundary nodes 1001..1000+boundary, every
// `step`-th number only, so that nodes can be inserted between them.
[[nodiscard]] std::shared_ptr<Nodes> make_nodes(NodeNum diffusive,
                                                NodeNum boundary,
                                                NodeNum step = 1) {
    auto nodes = std::make_shared<Nodes>();
    for (NodeNum number = 1; number <= diffusive; number += step) {
        Node node(number);
        nodes->add_node(node);
    }
    for (NodeNum number = 1001; number <= 1000 + boundary; number += step) {
        Node node(number);
        node.set_type('B');
        nodes->add_node(node);
    }
    return nodes;
}

struct CouplingInput {
    std::vector<NodeNum> node_1;
    std::vector<NodeNum> node_2;
    std::vector<double> values;
};

// `count` couplings between random nodes of `numbers`, in no order, with
// repeated pairs, in all three blocks.
[[nodiscard]] CouplingInput random_couplings(
    std::mt19937& rng, std::size_t count, const std::vector<NodeNum>& numbers) {
    std::uniform_int_distribution<std::size_t> pick(0U, numbers.size() - 1U);
    std::uniform_real_distribution<double> value(0.1, 2.0);
    CouplingInput input;
    while (input.values.size() < count) {
        const NodeNum first = numbers[pick(rng)];
        const NodeNum second = numbers[pick(rng)];
        if (first != second) {
            input.node_1.push_back(first);
            input.node_2.push_back(second);
            input.values.push_back(value(rng));
        }
    }
    return input;
}

[[nodiscard]] std::vector<NodeNum> numbers_of(const Nodes& nodes) {
    return nodes.node_numbers();
}

// The model every structural test starts from: random couplings in the three
// blocks, each with a random source.
struct Mixed {
    std::shared_ptr<Nodes> nodes;
    Couplings couplings;
    PairSources before;

    Mixed(std::shared_ptr<Nodes> new_nodes, std::uint32_t seed)
        : nodes(std::move(new_nodes)), couplings(nodes) {
        std::seed_seq seeds{seed};
        std::mt19937 rng(seeds);
        const CouplingInput input =
            random_couplings(rng, 400U, numbers_of(*nodes));
        REQUIRE(
            couplings.add_couplings(input.node_1, input.node_2, input.values)
                .rejected == 0U);
        CouplingMatricesTestAccess::mix_sources(matrices_of(couplings), seed);
        before = sources_by_pair(couplings);
        // Every block holds couplings, so that every block is checked.
        for (const CouplingBlock block : all_blocks) {
            REQUIRE(matrices_of(couplings).sparse(block).nonZeros() > 0);
        }
    }
};

// A block that only grew holds one source byte per stored entry: its sources
// grow to the exact size, as Eigen grows the block's arrays.
void require_one_byte_per_entry(CouplingMatrices& matrices) {
    matrices.compress();
    for (const CouplingBlock block : all_blocks) {
        REQUIRE(matrices.sources(block).memory_bytes() ==
                to_sizet(matrices.sparse(block).data().size()));
    }
}

// The pairs of `before` without the couplings of node `removed`.
[[nodiscard]] PairSources without_node(const PairSources& before,
                                       NodeNum removed) {
    PairSources kept;
    for (const auto& [pair, origin] : before) {
        if (pair.first != removed && pair.second != removed) {
            kept.emplace(pair, origin);
        }
    }
    return kept;
}

// Same shape, pattern and values, entry by entry.
[[nodiscard]] bool same_matrix(const CouplingSources::SparseRowMatrix& left,
                               const CouplingSources::SparseRowMatrix& right) {
    if (left.rows() != right.rows() || left.cols() != right.cols() ||
        left.nonZeros() != right.nonZeros()) {
        return false;
    }
    const auto stored = to_sizet(left.nonZeros());
    const auto rows = to_sizet(left.outerSize()) + 1U;
    return std::ranges::equal(std::span(left.innerIndexPtr(), stored),
                              std::span(right.innerIndexPtr(), stored)) &&
           std::ranges::equal(std::span(left.valuePtr(), stored),
                              std::span(right.valuePtr(), stored)) &&
           std::ranges::equal(std::span(left.outerIndexPtr(), rows),
                              std::span(right.outerIndexPtr(), rows));
}

// The three blocks are the same matrices.
void require_same_blocks(const CouplingMatrices& lhs,
                         const CouplingMatrices& rhs) {
    for (const CouplingBlock block : all_blocks) {
        REQUIRE(same_matrix(lhs.sparse(block), rhs.sparse(block)));
    }
}

// A model with couplings inserted one at a time since its last compress, in
// every block and in rows before and after the stored ones, and with writes
// to a stored coupling, which make it the user's.
struct PendingInserts {
    Mixed model{make_nodes(40, 6), 31U};
    PairSources expected{model.before};

    PendingInserts() {
        const std::vector<Pair> fresh{{1, 40},      {40, 39},   {2, 3},
                                      {1, 1001},    {40, 1006}, {1005, 1006},
                                      {1001, 1002}, {20, 1003}, {39, 1}};
        for (const auto& [first, second] : fresh) {
            if (expected.try_emplace(ordered(first, second), Origin::user)
                    .second) {
                model.couplings.add_ovw_coupling(first, second, 1.0);
            }
        }
        REQUIRE(pending_count() > 0U);
        const Pair stored = expected.begin()->first;
        model.couplings.add_ovw_coupling(stored.first, stored.second, 5.0);
        model.couplings.add_sum_coupling(stored.first, stored.second, 1.0);
        model.couplings.add_new_coupling(stored.first, stored.second, 1.0);
        REQUIRE(model.couplings.get_coupling_value(stored.first,
                                                   stored.second) == 6.0);
        expected[stored] = Origin::user;
    }

    [[nodiscard]] CouplingMatrices& matrices() {
        return matrices_of(model.couplings);
    }

    [[nodiscard]] std::size_t pending_count() {
        return std::accumulate(
            all_blocks.begin(), all_blocks.end(), std::size_t{0},
            [this](std::size_t sum, CouplingBlock block) {
                return sum + matrices().sources(block).pending_count();
            });
    }
};

}  // namespace

TEST_CASE("coupling origins rank the user over files over pycanha",
          "[couplings][sources]") {
    STATIC_REQUIRE(sizeof(Origin) == 1U);
    STATIC_REQUIRE(rank(Origin::user) == OriginRank::user);
    STATIC_REQUIRE(rank(Origin::esatan_tmm_reader) == OriginRank::file);
    STATIC_REQUIRE(rank(Origin::etms_reader) == OriginRank::file);
    STATIC_REQUIRE(rank(Origin::steptas_gmm_reader) == OriginRank::file);
    STATIC_REQUIRE(rank(Origin::conduction_builder) == OriginRank::generated);
    STATIC_REQUIRE(rank(Origin::orbital_loads) == OriginRank::generated);
    STATIC_REQUIRE(rank(Origin::radiative) == OriginRank::generated);
    STATIC_REQUIRE(OriginRank::user > OriginRank::file);
    STATIC_REQUIRE(OriginRank::file > OriginRank::generated);
    REQUIRE(to_string(Origin::radiative) == "radiative");
}

TEST_CASE("a coupling written without a source is the user's",
          "[couplings][sources]") {
    auto nodes = make_nodes(20, 4);
    Couplings couplings(nodes);
    couplings.add_ovw_coupling(1, 2, 1.0);
    couplings.add_sum_coupling(3, 1001, 1.0);
    couplings.add_new_coupling(1001, 1002, 1.0);
    const std::vector<NodeNum> sorted_1{5, 6};
    const std::vector<NodeNum> sorted_2{6, 7};
    const std::vector<double> sorted_values{1.0, 1.0};
    REQUIRE(
        couplings.add_couplings(sorted_1, sorted_2, sorted_values).accepted ==
        2U);
    const std::vector<NodeNum> merged_1{2, 9};
    const std::vector<NodeNum> merged_2{1, 4};
    REQUIRE(couplings.add_couplings(merged_1, merged_2, sorted_values).merged ==
            1U);
    // Nodes 10 and 11 by internal index: 9 and 10.
    const std::vector<std::int32_t> chunk_1{9};
    const std::vector<std::int32_t> chunk_2{10};
    const std::vector<double> chunk_values{1.0};
    const std::array<CouplingChunk, 1> chunks{CouplingChunk{
        .idx_1 = chunk_1, .idx_2 = chunk_2, .values = chunk_values}};
    REQUIRE(couplings.append_couplings(chunks).accepted == 1U);

    const PairSources sources = sources_by_pair(couplings);
    REQUIRE(sources.size() == 7U);
    for (const auto& [pair, origin] : sources) {
        REQUIRE(origin == Origin::user);
    }
    // One byte per stored coupling.
    const CouplingMatrices& matrices = matrices_of(couplings);
    REQUIRE(matrices.sources(CouplingBlock::dd).laid_out().size() ==
            to_sizet(matrices.get_num_diff_diff_couplings()));
    REQUIRE(matrices.sources(CouplingBlock::dd).memory_bytes() >=
            to_sizet(matrices.get_num_diff_diff_couplings()));
}

TEST_CASE("nobody can write a coupling", "[couplings][sources]") {
    auto nodes = make_nodes(20, 4);
    Couplings couplings(nodes);
    couplings.add_ovw_coupling(1, 2, 1.0);
    const std::vector<NodeNum> first{1, 5};
    const std::vector<NodeNum> second{2, 6};
    const std::vector<double> values{3.0, 3.0};

    const BulkReport added = couplings.add_couplings(
        first, second, values, CouplingMerge::OVERWRITE, Origin::none);
    REQUIRE(added.accepted == 0U);
    REQUIRE(added.rejected == 2U);

    const std::vector<NodeNum> stored_1{1};
    const std::vector<NodeNum> stored_2{2};
    const std::vector<double> stored_value{3.0};
    const BulkReport set =
        couplings.set_values(stored_1, stored_2, stored_value, Origin::none);
    REQUIRE(set.accepted == 0U);
    REQUIRE(set.rejected == 1U);

    // Nodes 5 and 6 by internal index: 4 and 5.
    const std::vector<std::int32_t> chunk_1{4};
    const std::vector<std::int32_t> chunk_2{5};
    const std::vector<double> chunk_values{3.0};
    const std::array<CouplingChunk, 1> chunks{CouplingChunk{
        .idx_1 = chunk_1, .idx_2 = chunk_2, .values = chunk_values}};
    const BulkReport appended =
        couplings.append_couplings(chunks, Origin::none);
    REQUIRE(appended.accepted == 0U);
    REQUIRE(appended.rejected == 1U);

    REQUIRE(couplings.get_coupling_value(1, 2) == 1.0);
    const PairSources sources = sources_by_pair(couplings);
    REQUIRE(sources.size() == 1U);
    REQUIRE(sources.begin()->second == Origin::user);
}

TEST_CASE("only a stored coupling has a source", "[couplings][sources]") {
    Couplings couplings(make_nodes(20, 4));
    couplings.add_ovw_coupling(3, 1001, 1.0);
    REQUIRE(couplings.source(3, 1001) == Origin::user);
    REQUIRE(couplings.source(1001, 3) == Origin::user);   // either order
    REQUIRE_FALSE(couplings.source(1, 3).has_value());    // not stored
    REQUIRE_FALSE(couplings.source(1, 999).has_value());  // unknown node
    REQUIRE_FALSE(couplings.source(1, 1).has_value());    // the same node
}

TEST_CASE("the conductive and radiative couplings have separate sources",
          "[couplings][sources]") {
    ThermalMathematicalModel model("separate");
    for (const NodeNum number : {1, 2, 3}) {
        model.add_node(Index{number});
    }
    model.add_conductive_coupling(1, 2, 1.0);
    model.add_radiative_coupling(2, 3, 0.5);
    REQUIRE(model.conductive_couplings().source(1, 2) == Origin::user);
    REQUIRE_FALSE(model.conductive_couplings().source(2, 3).has_value());
    REQUIRE(model.radiative_couplings().source(2, 3) == Origin::user);
    REQUIRE_FALSE(model.radiative_couplings().source(1, 2).has_value());
}

TEST_CASE("a bulk append keeps the sources of the stored couplings",
          "[couplings][sources][bulk]") {
    // Couplings only among the first 30 diffusive nodes and the boundary
    // nodes; the call below then comes after every stored entry of each
    // block it touches, which is the append path.
    auto nodes = make_nodes(60, 6);
    Couplings couplings(nodes);
    std::seed_seq seeds{17U};
    std::mt19937 rng(seeds);
    std::vector<NodeNum> first_nodes;
    for (NodeNum number = 1; number <= 30; ++number) {
        first_nodes.push_back(number);
    }
    for (NodeNum number = 1001; number <= 1006; ++number) {
        first_nodes.push_back(number);
    }
    const CouplingInput input = random_couplings(rng, 200U, first_nodes);
    static_cast<void>(
        couplings.add_couplings(input.node_1, input.node_2, input.values));
    CouplingMatricesTestAccess::mix_sources(matrices_of(couplings), 17U);
    PairSources expected = sources_by_pair(couplings);

    CouplingInput tail;
    for (NodeNum number = 31; number < 60; ++number) {
        tail.node_1.push_back(number);
        tail.node_2.push_back(number + 1);
        tail.values.push_back(1.0);
        tail.node_1.push_back(number);
        tail.node_2.push_back(1001 + (number % 6));
        tail.values.push_back(2.0);
    }
    const BulkReport report =
        couplings.add_couplings(tail.node_1, tail.node_2, tail.values);
    REQUIRE(report.accepted == tail.values.size());
    REQUIRE(report.merged == 0U);
    for (std::size_t entry = 0; entry < tail.values.size(); ++entry) {
        expected[ordered(tail.node_1[entry], tail.node_2[entry])] =
            Origin::user;
    }
    REQUIRE(sources_by_pair(couplings) == expected);

    // The append by internal index: node 60 (index 59) to its first
    // boundary node (index 60).
    CouplingMatricesTestAccess::mix_sources(matrices_of(couplings), 18U);
    expected = sources_by_pair(couplings);
    const std::vector<std::int32_t> chunk_1{59};
    const std::vector<std::int32_t> chunk_2{60};
    const std::vector<double> chunk_values{3.0};
    const std::array<CouplingChunk, 1> chunks{CouplingChunk{
        .idx_1 = chunk_1, .idx_2 = chunk_2, .values = chunk_values}};
    REQUIRE(couplings.append_couplings(chunks).accepted == 1U);
    expected[{60, 1001}] = Origin::user;
    REQUIRE(sources_by_pair(couplings) == expected);
    require_one_byte_per_entry(matrices_of(couplings));
}

TEST_CASE("a bulk merge moves every source with its coupling",
          "[couplings][sources][bulk]") {
    for (const CouplingMerge merge :
         {CouplingMerge::OVERWRITE, CouplingMerge::SUM, CouplingMerge::NEW}) {
        Mixed model(make_nodes(40, 6), 23U);
        PairSources expected = model.before;
        // Random pairs: some stored, some new, some twice in the call. They
        // are the user's after it, unless only new ones are added: then the
        // stored ones keep their source.
        std::seed_seq seeds{29U};
        std::mt19937 rng(seeds);
        const CouplingInput input =
            random_couplings(rng, 300U, numbers_of(*model.nodes));
        const BulkReport report = model.couplings.add_couplings(
            input.node_1, input.node_2, input.values, merge);
        REQUIRE(report.accepted == input.values.size());
        for (std::size_t entry = 0; entry < input.values.size(); ++entry) {
            const Pair pair = ordered(input.node_1[entry], input.node_2[entry]);
            if (merge == CouplingMerge::NEW) {
                expected.try_emplace(pair, Origin::user);
            } else {
                expected.insert_or_assign(pair, Origin::user);
            }
        }
        REQUIRE(sources_by_pair(model.couplings) == expected);
        require_one_byte_per_entry(matrices_of(model.couplings));
    }
}

TEST_CASE("single inserts lay their sources out at the next compress",
          "[couplings][sources]") {
    PendingInserts inserts;
    SECTION("read before the compress") {
        // The query lays the pending sources out itself.
        for (const auto& [pair, origin] : inserts.expected) {
            REQUIRE(inserts.model.couplings.source(pair.first, pair.second) ==
                    origin);
        }
    }
    SECTION("compressed") {
        inserts.matrices().compress();
        REQUIRE(inserts.pending_count() == 0U);
        REQUIRE(sources_by_pair(inserts.model.couplings) == inserts.expected);
    }
}

TEST_CASE("single inserts keep their sources through a structural change",
          "[couplings][sources]") {
    PendingInserts inserts;
    Couplings& couplings = inserts.model.couplings;
    SECTION("a bulk merge") {
        const std::vector<NodeNum> first{3, 1};
        const std::vector<NodeNum> second{1004, 7};
        const std::vector<double> values{1.0, 1.0};
        static_cast<void>(couplings.add_couplings(first, second, values));
        // Either pair may be stored already: the user overwrites it.
        inserts.expected.insert_or_assign(ordered(3, 1004), Origin::user);
        inserts.expected.insert_or_assign(ordered(1, 7), Origin::user);
        REQUIRE(sources_by_pair(couplings) == inserts.expected);
    }
    SECTION("a node removal") {
        inserts.model.nodes->remove_node(39);
        REQUIRE(sources_by_pair(couplings) ==
                without_node(inserts.expected, 39));
    }
    SECTION("a retype") {
        REQUIRE(inserts.model.nodes->set_type(2, 'B'));
        REQUIRE(sources_by_pair(couplings) == inserts.expected);
    }
}

TEST_CASE("single inserts keep their sources through a copy or a value write",
          "[couplings][sources]") {
    PendingInserts inserts;
    Couplings& couplings = inserts.model.couplings;
    SECTION("a copy") {
        Couplings copy(couplings);
        REQUIRE(sources_by_pair(copy) == inserts.expected);
        REQUIRE(sources_by_pair(couplings) == inserts.expected);
    }
    SECTION("a value write through the storage") {
        const auto storage =
            inserts.matrices().value_storage(CouplingBlock::dd);
        std::ranges::fill(storage.values, 2.0);
        REQUIRE(sources_by_pair(couplings) == inserts.expected);
    }
}

TEST_CASE("removing or inserting a node moves the sources of the others",
          "[couplings][sources]") {
    // Odd numbers only, so that even ones land in the middle of a block.
    Mixed model(make_nodes(59, 11, 2), 37U);
    const PairSources& before = model.before;

    SECTION("a diffusive node removed") {
        model.nodes->remove_node(21);
        REQUIRE(sources_by_pair(model.couplings) == without_node(before, 21));
    }
    SECTION("a boundary node removed") {
        model.nodes->remove_node(1005);
        REQUIRE(sources_by_pair(model.couplings) == without_node(before, 1005));
    }
    SECTION("nodes inserted in the middle of their block") {
        Node diffusive(22);
        model.nodes->add_node(diffusive);
        Node boundary(1004);
        boundary.set_type('B');
        model.nodes->add_node(boundary);
        REQUIRE(sources_by_pair(model.couplings) == before);
    }
}

TEST_CASE("a retype moves the sources with their couplings",
          "[couplings][sources]") {
    Mixed model(make_nodes(40, 6), 41U);
    const std::vector<NodeNum> to_boundary{40, 1, 17, 8};
    REQUIRE(model.nodes->set_types(to_boundary, 'B').accepted == 4U);
    REQUIRE(sources_by_pair(model.couplings) == model.before);
    const std::vector<NodeNum> to_diffusive{1002, 17};
    REQUIRE(model.nodes->set_types(to_diffusive, 'D').accepted == 2U);
    REQUIRE(sources_by_pair(model.couplings) == model.before);
}

TEST_CASE("copies and moves keep the sources", "[couplings][sources]") {
    Mixed model(make_nodes(40, 6), 43U);
    const PairSources& before = model.before;

    Couplings copied(model.couplings);
    REQUIRE(sources_by_pair(copied) == before);
    Couplings assigned(model.nodes);
    assigned = model.couplings;
    REQUIRE(sources_by_pair(assigned) == before);
    Couplings moved(std::move(copied));
    REQUIRE(sources_by_pair(moved) == before);
    Couplings move_assigned(model.nodes);
    move_assigned = std::move(assigned);
    REQUIRE(sources_by_pair(move_assigned) == before);

    // A copy is independent: a change to it moves only its own sources.
    model.nodes->remove_node(5);
    REQUIRE(sources_by_pair(model.couplings) == without_node(before, 5));
    REQUIRE(sources_by_pair(moved) == without_node(before, 5));
}

TEST_CASE("a model copy keeps the sources", "[couplings][sources]") {
    ThermalMathematicalModel tmm("copied");
    for (NodeNum number = 1; number <= 30; ++number) {
        tmm.add_node(Index{number});
    }
    std::seed_seq seeds{47U};
    std::mt19937 rng(seeds);
    std::vector<NodeNum> numbers(30);
    std::ranges::iota(numbers, NodeNum{1});
    const CouplingInput input = random_couplings(rng, 100U, numbers);
    static_cast<void>(
        tmm.add_conductive_couplings(input.node_1, input.node_2, input.values));
    static_cast<void>(
        tmm.add_radiative_couplings(input.node_2, input.node_1, input.values));
    CouplingMatricesTestAccess::mix_sources(
        tmm.conductive_couplings().matrices(), 48U);
    CouplingMatricesTestAccess::mix_sources(
        tmm.radiative_couplings().matrices(), 49U);
    const PairSources conductive = sources_by_pair(tmm.conductive_couplings());
    const PairSources radiative = sources_by_pair(tmm.radiative_couplings());
    REQUIRE(conductive != radiative);

    const auto copy = tmm.copy();
    REQUIRE(sources_by_pair(copy->conductive_couplings()) == conductive);
    REQUIRE(sources_by_pair(copy->radiative_couplings()) == radiative);
}

TEST_CASE("flatten and unflatten move no coupling", "[couplings][sources]") {
    // ROOT nodes 1..4 and two submodels with nodes 1..4, node 4 of each a
    // boundary node, coupled inside each part and across the parts.
    auto tmm = std::make_shared<ThermalMathematicalModel>("flatten");
    const SubmodelId panel = tmm->add_submodel("panel");
    const SubmodelId radiator = tmm->add_submodel("radiator");
    const std::array<SubmodelId, 3> parts{ROOT_SUBMODEL, panel, radiator};
    for (const SubmodelId part : parts) {
        for (NodeNum number = 1; number <= 4; ++number) {
            Node node(number);
            node.set_type(number == 4 ? 'B' : 'D');
            tmm->nodes().add_node(node, part);
        }
        auto& couplings = tmm->conductive_couplings();
        couplings.add_coupling(1, 2, 1.0, part, part);
        couplings.add_coupling(2, 3, 2.0, part, part);
        couplings.add_coupling(3, 4, 3.0, part, part);
        couplings.add_coupling(1, 4, 4.0, part, part);
    }
    tmm->conductive_couplings().add_coupling(1, 1, 5.0, panel, radiator);
    tmm->conductive_couplings().add_coupling(4, 4, 6.0, ROOT_SUBMODEL, panel);
    CouplingMatrices& matrices = tmm->conductive_couplings().matrices();
    CouplingMatricesTestAccess::mix_sources(matrices, 53U);
    const std::vector<Origin> before = laid_out(matrices);
    const CouplingMatrices blocks_before = matrices;

    const auto [flat, flat_mapping] = tmm->flattened();
    REQUIRE(laid_out(flat->conductive_couplings().matrices()) == before);
    require_same_blocks(flat->conductive_couplings().matrices(), blocks_before);

    const FlattenMapping mapping = tmm->flatten();
    REQUIRE_FALSE(mapping.numbers.empty());
    REQUIRE(laid_out(matrices) == before);
    require_same_blocks(matrices, blocks_before);
    tmm->unflatten(mapping);
    REQUIRE(laid_out(matrices) == before);
    require_same_blocks(matrices, blocks_before);
}

TEST_CASE("a value write makes the coupling the user's",
          "[couplings][sources]") {
    Mixed model(make_nodes(40, 6), 59U);
    PairSources expected = model.before;
    const auto pairs = model.couplings.to_arrays();

    // Through a pointer it does not: nothing tells who writes there.
    double* value = model.couplings.get_coupling_value_ref(pairs.node_1[0],
                                                           pairs.node_2[0]);
    REQUIRE(value != nullptr);
    *value = 9.0;
    REQUIRE(sources_by_pair(model.couplings) == expected);

    std::vector<NodeNum> first;
    std::vector<NodeNum> second;
    for (std::size_t entry = 0; entry < pairs.values.size(); entry += 3U) {
        const NodeNum node_1 = pairs.node_1[entry];
        const NodeNum node_2 = pairs.node_2[entry];
        if (entry % 2U == 0U) {
            model.couplings.set_coupling_value(node_1, node_2, 7.0);
        } else {
            first.push_back(node_1);
            second.push_back(node_2);
        }
        expected[ordered(node_1, node_2)] = Origin::user;
    }
    const std::vector<double> values(first.size(), 8.0);
    REQUIRE(model.couplings.set_values(first, second, values).accepted ==
            values.size());
    REQUIRE(sources_by_pair(model.couplings) == expected);
}

TEST_CASE("writing a trace into the coupling slots leaves the sources alone",
          "[couplings][sources]") {
    ThermalMathematicalModel tmm("split");
    for (NodeNum number = 1; number <= 5; ++number) {
        tmm.add_node(Index{number});
    }
    tmm.add_radiative_coupling(1, 2, 0.0);
    tmm.add_radiative_coupling(2, 3, 0.0);
    tmm.add_radiative_coupling(4, 5, 0.0);
    CouplingMatrices& radiative = tmm.radiative_couplings().matrices();
    CouplingMatricesTestAccess::mix_sources(radiative, 61U);
    const PairSources split_before = sources_by_pair(tmm.radiative_couplings());
    const auto version = radiative.structure_version();

    // A trace with a slot for (1, 2) and (4, 5), and none for (1, 3).
    std::vector<Eigen::Triplet<double, int>> triplets{
        {0, 1, 0.5}, {0, 2, 0.25}, {3, 4, 2.0}};
    Eigen::SparseMatrix<double, Eigen::RowMajor> trace(5, 5);
    trace.setFromTriplets(triplets.begin(), triplets.end());
    trace.makeCompressed();
    const auto split =
        pycanha::radiative::detail::split_into_slots(trace, radiative);
    REQUIRE(split.overflow.nonZeros() == 1);
    REQUIRE(radiative.structure_version() == version);
    REQUIRE(sources_by_pair(tmm.radiative_couplings()) == split_before);
}
