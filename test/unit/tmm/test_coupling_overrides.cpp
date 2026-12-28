#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/couplingsources.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "radiative/retracer_network.hpp"

using pycanha::BulkReport;
using pycanha::CouplingBlock;
using pycanha::CouplingChunk;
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
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;

namespace {

using Pair = std::pair<NodeNum, NodeNum>;

constexpr std::array<Origin, 7> all_origins{Origin::user,
                                            Origin::conduction_builder,
                                            Origin::etms_reader,
                                            Origin::esatan_tmm_reader,
                                            Origin::steptas_gmm_reader,
                                            Origin::orbital_loads,
                                            Origin::radiative};
constexpr std::array<CouplingMerge, 3> all_merges{
    CouplingMerge::OVERWRITE, CouplingMerge::SUM, CouplingMerge::NEW};
constexpr std::array<CouplingBlock, 3> all_blocks{
    CouplingBlock::dd, CouplingBlock::db, CouplingBlock::bb};

[[nodiscard]] Pair ordered(NodeNum first, NodeNum second) {
    return {std::min(first, second), std::max(first, second)};
}

// What the API says about one stored coupling.
struct State {
    double value = 0.0;
    Origin source = Origin::user;

    bool operator==(const State&) const = default;
};
using States = std::map<Pair, State>;

// The rule the couplings must follow, written a second time on a plain map:
// the expected result of every test below.
void expect_write(States& states, const Pair& pair, double value,
                  Origin producer, CouplingMerge merge, bool solving = false) {
    const auto [found, inserted] =
        states.try_emplace(pair, State{.value = value, .source = producer});
    State& state = found->second;
    if (inserted || rank(producer) < rank(state.source) ||
        merge == CouplingMerge::NEW) {
        return;
    }
    if (!solving) {
        state.source = producer;
    }
    state.value = merge == CouplingMerge::SUM ? state.value + value : value;
}

// Every source laid out, one per stored coupling.
void require_one_source_per_entry(Couplings& couplings) {
    auto& matrices = couplings.get_coupling_matrices();
    matrices.compress();
    for (const CouplingBlock block : all_blocks) {
        const CouplingSources& sources = matrices.sources(block);
        REQUIRE(std::cmp_equal(sources.laid_out().size(),
                               matrices.sparse(block).nonZeros()));
        REQUIRE(sources.pending_count() == 0U);
    }
}

[[nodiscard]] std::size_t source_bytes(const Couplings& couplings) {
    return std::accumulate(all_blocks.begin(), all_blocks.end(), std::size_t{0},
                           [&matrices = couplings.get_coupling_matrices()](
                               std::size_t bytes, CouplingBlock block) {
                               return bytes +
                                      matrices.sources(block).memory_bytes();
                           });
}

// The states read back through the queries.
template <typename CouplingSet>
[[nodiscard]] States states_of(CouplingSet& couplings) {
    States states;
    const auto arrays = couplings.to_arrays();
    for (std::size_t entry = 0; entry < arrays.values.size(); ++entry) {
        const NodeNum first = arrays.node_1[entry];
        const NodeNum second = arrays.node_2[entry];
        const auto source = couplings.source(second, first);
        REQUIRE(source.has_value());
        states[ordered(first, second)] = {
            .value = arrays.values[entry],
            .source = source.value_or(Origin::user)};
    }
    return states;
}

struct Input {
    std::vector<NodeNum> node_1;
    std::vector<NodeNum> node_2;
    std::vector<double> values;

    void add(NodeNum first, NodeNum second, double value) {
        node_1.push_back(first);
        node_2.push_back(second);
        values.push_back(value);
    }
};

[[nodiscard]] std::shared_ptr<Nodes> make_nodes(NodeNum diffusive,
                                                NodeNum boundary) {
    auto nodes = std::make_shared<Nodes>();
    for (NodeNum number = 1; number <= diffusive; ++number) {
        Node node(number);
        nodes->add_node(node);
    }
    for (NodeNum number = 1001; number <= 1000 + boundary; ++number) {
        Node node(number);
        node.set_type('B');
        nodes->add_node(node);
    }
    return nodes;
}

// Couplings and the states they must have. Every change goes to both.
class Checked {
  public:
    Checked(std::shared_ptr<Nodes> new_nodes, std::uint32_t seed)
        : nodes(std::move(new_nodes)),
          couplings(nodes),
          _seeds{seed},
          _rng(_seeds) {}

    [[nodiscard]] Input random_input(std::size_t count) {
        const std::vector<NodeNum> numbers = nodes->node_numbers();
        std::uniform_int_distribution<std::size_t> pick(0U,
                                                        numbers.size() - 1U);
        std::uniform_real_distribution<double> value(0.1, 2.0);
        Input input;
        while (input.values.size() < count) {
            const NodeNum first = numbers[pick(_rng)];
            const NodeNum second = numbers[pick(_rng)];
            if (first != second) {
                input.add(first, second, value(_rng));
            }
        }
        return input;
    }

    [[nodiscard]] Pair random_pair() {
        std::uniform_int_distribution<std::size_t> pick(0U,
                                                        expected.size() - 1U);
        auto found = expected.begin();
        std::advance(found, pick(_rng));
        return found->first;
    }

    [[nodiscard]] std::size_t pick(std::size_t count) {
        return std::uniform_int_distribution<std::size_t>(0U, count - 1U)(_rng);
    }

    void add(const Input& input, CouplingMerge merge, Origin producer) {
        std::size_t kept = 0;
        for (std::size_t entry = 0; entry < input.values.size(); ++entry) {
            const Pair pair = ordered(input.node_1[entry], input.node_2[entry]);
            const auto stored = expected.find(pair);
            if (stored != expected.end() &&
                rank(producer) < rank(stored->second.source)) {
                ++kept;
            }
            expect_write(expected, pair, input.values[entry], producer, merge,
                         solving);
        }
        const BulkReport report = couplings.add_couplings(
            input.node_1, input.node_2, input.values, merge, producer);
        REQUIRE(report.accepted == input.values.size());
        REQUIRE(report.kept == kept);
    }

    void set(const Input& input, Origin producer) {
        Input stored;
        for (std::size_t entry = 0; entry < input.values.size(); ++entry) {
            const Pair pair = ordered(input.node_1[entry], input.node_2[entry]);
            if (expected.contains(pair)) {
                expect_write(expected, pair, input.values[entry], producer,
                             CouplingMerge::OVERWRITE, solving);
                stored.add(pair.second, pair.first, input.values[entry]);
            }
        }
        REQUIRE(couplings
                    .set_values(stored.node_1, stored.node_2, stored.values,
                                producer)
                    .accepted == stored.values.size());
    }

    // One of the single user writes.
    void write_one(std::size_t kind, const Pair& pair, double value) {
        const auto& [first, second] = pair;
        if (kind == 0U) {
            couplings.add_ovw_coupling(first, second, value);
            expect_write(expected, pair, value, Origin::user,
                         CouplingMerge::OVERWRITE, solving);
        } else if (kind == 1U) {
            couplings.add_sum_coupling(second, first, value);
            expect_write(expected, pair, value, Origin::user,
                         CouplingMerge::SUM, solving);
        } else if (kind == 2U) {
            couplings.add_new_coupling(first, second, value);
            expect_write(expected, pair, value, Origin::user,
                         CouplingMerge::NEW, solving);
        } else if (expected.contains(pair)) {
            couplings.set_coupling_value(first, second, value);
            expect_write(expected, pair, value, Origin::user,
                         CouplingMerge::OVERWRITE, solving);
        }
    }

    void remove_node(NodeNum number) {
        nodes->remove_node(number);
        std::erase_if(expected, [number](const auto& item) {
            return item.first.first == number || item.first.second == number;
        });
    }

    void enter_solve() {
        couplings.get_coupling_matrices().enter_solve();
        solving = true;
    }
    void leave_solve() {
        couplings.get_coupling_matrices().leave_solve();
        solving = false;
    }

    void check() { REQUIRE(states_of(couplings) == expected); }

    // Adds one coupling and checks the result.
    void add_one(const Pair& pair, double value, Origin producer) {
        Input input;
        input.add(pair.first, pair.second, value);
        add(input, CouplingMerge::OVERWRITE, producer);
        check();
    }

    std::shared_ptr<Nodes> nodes;
    Couplings couplings;
    States expected;
    bool solving = false;

  private:
    std::seed_seq _seeds;
    std::mt19937 _rng;
};

// Random radiative couplings in the three blocks, with `writes` user writes
// onto them.
[[nodiscard]] std::unique_ptr<Checked> make_overridden(std::size_t writes,
                                                       std::uint32_t seed) {
    auto model = std::make_unique<Checked>(make_nodes(40, 8), seed);
    model->add(model->random_input(600U), CouplingMerge::OVERWRITE,
               Origin::radiative);
    for (std::size_t count = 0; count < writes; ++count) {
        model->write_one(3U, model->random_pair(), 5.0);
    }
    model->check();
    return model;
}

// A few user values among the generated ones, and more than half of them.
constexpr std::size_t few = 12U;
constexpr std::size_t many = 400U;

// Writes a trace with a value for about two thirds of the couplings, and what
// it must leave: the generator's couplings take its value, or 0 without one;
// the others keep theirs.
void write_trace(Checked& model) {
    std::vector<Eigen::Triplet<double>> traced;
    for (auto& [pair, state] : model.expected) {
        double value = 0.0;
        if (model.pick(3U) != 0U) {
            value = 0.25 + static_cast<double>(model.pick(100U));
            const Index first =
                model.nodes->get_idx_from_node_num(pair.first).value_or(-1);
            const Index second =
                model.nodes->get_idx_from_node_num(pair.second).value_or(-1);
            traced.emplace_back(static_cast<int>(std::min(first, second)),
                                static_cast<int>(std::max(first, second)),
                                value);
        }
        if (rank(state.source) == OriginRank::generated) {
            state.value = value;
        }
    }
    const auto num_nodes = std::ssize(model.nodes->node_numbers());
    Eigen::SparseMatrix<double, Eigen::RowMajor> trace(num_nodes, num_nodes);
    trace.setFromTriplets(traced.begin(), traced.end());
    trace.makeCompressed();
    auto& matrices = model.couplings.get_coupling_matrices();
    matrices.compress();
    const auto split =
        pycanha::radiative::detail::split_into_slots(trace, matrices);
    REQUIRE(split.overflow.nonZeros() == 0);
    model.check();
}

// The first coupling that `matches` accepts; there is one.
template <typename Matches>
[[nodiscard]] Pair find_pair(const States& states, const Matches& matches) {
    const auto found = std::ranges::find_if(
        states, [&](const auto& item) { return matches(item.second); });
    REQUIRE(found != states.end());
    return found->first;
}

// One random change out of every kind the couplings know.
void random_step(Checked& model) {
    const auto producer = [&] {
        return all_origins.at(model.pick(all_origins.size()));
    };
    switch (model.pick(9U)) {
        case 0U:
            model.add(model.random_input(1U + model.pick(150U)),
                      all_merges.at(model.pick(3U)), producer());
            break;
        case 1U:
            model.set(model.random_input(1U + model.pick(200U)), producer());
            break;
        case 2U:
            model.remove_node(model.nodes->node_numbers().at(
                model.pick(model.nodes->node_numbers().size())));
            break;
        case 3U: {
            const NodeNum number = model.nodes->node_numbers().at(
                model.pick(model.nodes->node_numbers().size()));
            REQUIRE(model.nodes->set_type(number,
                                          model.pick(2U) == 0U ? 'B' : 'D'));
            break;
        }
        case 8U: {
            // A node between the others of its block, when it is new.
            const bool boundary = model.pick(3U) == 0U;
            Node node(static_cast<NodeNum>((boundary ? 1000U : 0U) + 1U +
                                           model.pick(boundary ? 15U : 60U)));
            node.set_type(boundary ? 'B' : 'D');
            const auto numbers = model.nodes->node_numbers();
            if (std::ranges::find(numbers, node.get_node_num()) ==
                numbers.end()) {
                model.nodes->add_node(node);
            }
            break;
        }
        case 4U: {
            // A solve: values only, and new couplings.
            model.enter_solve();
            model.add(model.random_input(20U), all_merges.at(model.pick(3U)),
                      producer());
            model.set(model.random_input(60U), producer());
            model.write_one(model.pick(4U), model.random_pair(), 0.75);
            model.leave_solve();
            break;
        }
        default:
            // Inserts and writes that leave the blocks uncompressed.
            for (const std::size_t kind : {0U, 1U, 2U, 3U, 0U, 1U, 3U}) {
                const Input fresh = model.random_input(1U);
                model.write_one(
                    kind, ordered(fresh.node_1.front(), fresh.node_2.front()),
                    fresh.values.front());
                model.write_one(kind, model.random_pair(),
                                fresh.values.front());
            }
            break;
    }
}

// A submodel tree with four radiative couplings: two in the root, one inside
// a submodel and one across. All but one hold a user value.
struct OverriddenSubmodels {
    std::shared_ptr<ThermalMathematicalModel> tmm =
        std::make_shared<ThermalMathematicalModel>("overridden");
    SubmodelId panel = tmm->add_submodel("panel");
    std::vector<NodeNum> first{1, 1, 2, 2};
    std::vector<NodeNum> second{2, 2, 2, 3};
    std::vector<SubmodelId> first_part{ROOT_SUBMODEL, panel, ROOT_SUBMODEL,
                                       ROOT_SUBMODEL};
    std::vector<SubmodelId> second_part{ROOT_SUBMODEL, panel, panel,
                                        ROOT_SUBMODEL};

    OverriddenSubmodels() {
        for (const SubmodelId part : {ROOT_SUBMODEL, panel}) {
            for (NodeNum number = 1; number <= 3; ++number) {
                Node node(number);
                tmm->nodes().add_node(node, part);
            }
        }
        REQUIRE(generate({1.0, 2.0, 3.0, 4.0}).accepted == 4U);
        auto& couplings = tmm->radiative_couplings();
        couplings.set_coupling_value(1, 2, 10.0, ROOT_SUBMODEL, ROOT_SUBMODEL);
        couplings.set_coupling_value(1, 2, 20.0, panel, panel);
        couplings.set_coupling_value(2, 2, 30.0, ROOT_SUBMODEL, panel);
    }

    // Writes the four couplings as the radiative computation does.
    [[nodiscard]] BulkReport generate(const std::vector<double>& values) const {
        return tmm->add_radiative_couplings(
            first, second, values, CouplingMerge::OVERWRITE, first_part,
            second_part, Origin::radiative);
    }

    // The value and the source of each of them in `model`.
    [[nodiscard]] std::vector<State> states(
        ThermalMathematicalModel& model) const {
        auto& couplings = model.radiative_couplings();
        std::vector<State> found;
        for (std::size_t entry = 0; entry < first.size(); ++entry) {
            const auto source =
                couplings.source(first[entry], second[entry], first_part[entry],
                                 second_part[entry]);
            REQUIRE(source.has_value());
            found.push_back({.value = couplings.get_coupling_value(
                                 first[entry], second[entry], first_part[entry],
                                 second_part[entry]),
                             .source = source.value_or(Origin::radiative)});
        }
        return found;
    }
};

}  // namespace

TEST_CASE("a producer overwrites what ranks at most as high as itself",
          "[couplings][overrides]") {
    STATIC_REQUIRE(
        CouplingSources::may_overwrite(Origin::radiative, Origin::radiative));
    STATIC_REQUIRE(CouplingSources::may_overwrite(Origin::etms_reader,
                                                  Origin::etms_reader));
    STATIC_REQUIRE(
        CouplingSources::may_overwrite(Origin::user, Origin::radiative));
    STATIC_REQUIRE_FALSE(
        CouplingSources::may_overwrite(Origin::radiative, Origin::etms_reader));
    STATIC_REQUIRE_FALSE(
        CouplingSources::may_overwrite(Origin::etms_reader, Origin::user));
}

TEST_CASE("every producer writes over every source by the same rule",
          "[couplings][overrides]") {
    for (const Origin stored : all_origins) {
        for (const Origin producer : all_origins) {
            for (const CouplingMerge merge : all_merges) {
                for (const bool solving : {false, true}) {
                    CAPTURE(to_string(stored), to_string(producer),
                            static_cast<int>(merge), solving);
                    Checked model(make_nodes(6, 2), 3U);
                    // One pair per block, and one next to each.
                    Input input;
                    input.add(1, 2, 2.0);
                    input.add(1, 3, 2.5);
                    input.add(4, 1001, 3.0);
                    input.add(5, 1001, 3.5);
                    input.add(1001, 1002, 4.0);
                    model.add(input, CouplingMerge::OVERWRITE, stored);
                    if (solving) {
                        model.enter_solve();
                    }
                    Input write;
                    write.add(2, 1, 0.5);
                    write.add(1001, 4, 0.25);
                    write.add(1002, 1001, 0.125);
                    model.add(write, merge, producer);
                    model.check();
                    // Again, onto what the first write left.
                    model.add(write, merge, producer);
                    model.set(write, producer);
                    model.check();
                }
            }
        }
    }
}

TEST_CASE("an overwrite is final", "[couplings][overrides]") {
    Checked model(make_nodes(4, 1), 5U);
    const Pair pair{1, 2};
    model.add_one(pair, 1.0, Origin::radiative);
    REQUIRE(model.expected.at(pair) == State{1.0, Origin::radiative});
    model.add_one(pair, 2.0, Origin::etms_reader);
    REQUIRE(model.expected.at(pair) == State{2.0, Origin::etms_reader});
    model.add_one(pair, 3.0, Origin::user);
    REQUIRE(model.expected.at(pair) == State{3.0, Origin::user});
    // Neither the generator nor the file writes over the user.
    model.add_one(pair, 1.5, Origin::radiative);
    model.add_one(pair, 2.5, Origin::etms_reader);
    REQUIRE(model.expected.at(pair) == State{3.0, Origin::user});
}

TEST_CASE("a bulk call takes over every coupling it writes",
          "[couplings][overrides][bulk]") {
    for (const Origin producer : {Origin::user, Origin::etms_reader}) {
        Checked model(make_nodes(40, 8), 13U);
        Input input = model.random_input(500U);
        model.add(input, CouplingMerge::OVERWRITE, Origin::radiative);
        std::ranges::fill(input.values, 4.0);
        // New pairs among them.
        const Input more = model.random_input(100U);
        for (std::size_t entry = 0; entry < more.values.size(); ++entry) {
            input.add(more.node_1[entry], more.node_2[entry], 6.0);
        }
        model.add(input, CouplingMerge::OVERWRITE, producer);
        model.check();
        REQUIRE(std::ranges::all_of(model.expected, [&](const auto& item) {
            return item.second.source == producer;
        }));
    }
}

TEST_CASE("overridden couplings take no more memory",
          "[couplings][overrides]") {
    const std::size_t writes = GENERATE(1U, few, many, 5000U);
    auto model = make_overridden(0U, 14U);
    const std::size_t before = source_bytes(model->couplings);
    for (std::size_t count = 0; count < writes; ++count) {
        model->write_one(3U, model->random_pair(), 5.0);
    }
    REQUIRE(source_bytes(model->couplings) == before);
    write_trace(*model);
    REQUIRE(source_bytes(model->couplings) == before);
    require_one_source_per_entry(model->couplings);
}

TEST_CASE("user writes between single inserts take no memory once laid out",
          "[couplings][overrides]") {
    auto model = make_overridden(few, 15U);
    Node node(41);
    model->nodes->add_node(node);
    model->write_one(0U, {1, 41}, 1.0);
    const std::size_t inserted = source_bytes(model->couplings);
    for (std::size_t count = 0; count < many; ++count) {
        model->write_one(3U, model->random_pair(), 5.0);
    }
    REQUIRE(source_bytes(model->couplings) > inserted);
    require_one_source_per_entry(model->couplings);
    // One more coupling than when the insert was pending.
    REQUIRE(source_bytes(model->couplings) == inserted + 1U);
    model->check();
}

TEST_CASE("sources and values follow the couplings through a bulk call",
          "[couplings][overrides][bulk]") {
    const std::size_t writes = GENERATE(few, many);
    for (const Origin producer : all_origins) {
        for (const CouplingMerge merge : all_merges) {
            auto model = make_overridden(writes, 17U);
            model->add(model->random_input(300U), merge, producer);
            model->check();
        }
    }
}

TEST_CASE("sources and values follow the couplings through an append",
          "[couplings][overrides][bulk]") {
    const std::size_t writes = GENERATE(few, many);
    auto model = make_overridden(writes, 19U);
    // The last boundary nodes, whose couplings end the last block.
    for (const NodeNum number : {1009, 1010, 1011, 1012}) {
        Node node(number);
        node.set_type('B');
        model->nodes->add_node(node);
    }
    Input tail;
    tail.add(1009, 1010, 1.0);
    tail.add(1010, 1011, 2.0);
    model->add(tail, CouplingMerge::OVERWRITE, Origin::radiative);
    model->check();
    // By internal index: 40 diffusive nodes, then the boundary ones.
    const std::vector<std::int32_t> first{50};
    const std::vector<std::int32_t> second{51};
    const std::vector<double> values{3.0};
    const std::array<CouplingChunk, 1> chunks{
        CouplingChunk{.idx_1 = first, .idx_2 = second, .values = values}};
    REQUIRE(model->couplings.append_couplings(chunks, Origin::etms_reader)
                .accepted == 1U);
    expect_write(model->expected, {1011, 1012}, 3.0, Origin::etms_reader,
                 CouplingMerge::OVERWRITE);
    model->check();
}

TEST_CASE("a trace writes its own couplings and keeps the others",
          "[couplings][overrides][retracer]") {
    // From no coupling to keep to several in every row.
    const std::size_t writes = GENERATE(0U, 1U, 60U, 1000U, 6000U);
    Checked model(make_nodes(90, 30), 47U);
    model.add(model.random_input(8000U), CouplingMerge::OVERWRITE,
              Origin::radiative);
    for (std::size_t count = 0; count < writes; ++count) {
        model.write_one(3U, model.random_pair(), 5.0);
    }
    // User couplings no trace made, and couplings of a file.
    model.add(model.random_input(writes / 4U), CouplingMerge::NEW,
              Origin::user);
    model.add(model.random_input(writes / 4U), CouplingMerge::OVERWRITE,
              Origin::esatan_tmm_reader);
    write_trace(model);
    write_trace(model);
    model.enter_solve();
    write_trace(model);
    model.leave_solve();
}

TEST_CASE("writes between single inserts keep their order",
          "[couplings][overrides]") {
    const std::size_t writes = GENERATE(few, many);
    auto model = make_overridden(writes, 23U);
    Node first(41);
    Node second(42);
    model->nodes->add_node(first);
    model->nodes->add_node(second);
    // Each insert leaves the block uncompressed for the writes after it.
    for (NodeNum number = 1; number <= 40; ++number) {
        model->write_one(0U, {number, 41}, 1.0);
        const Pair stored = model->random_pair();
        model->write_one(3U, stored, 8.0);
        model->write_one(1U, stored, 1.0);
        model->write_one(0U, {number, 42}, 1.0);
        model->write_one(1U, {number, 41}, 0.5);
    }
    SECTION("then read") {}
    SECTION("then a generator writes again") {
        model->add(model->random_input(200U), CouplingMerge::OVERWRITE,
                   Origin::radiative);
    }
    SECTION("then a node removal") { model->remove_node(17); }
    SECTION("then a retype") { REQUIRE(model->nodes->set_type(5, 'B')); }
    SECTION("then a copy") {
        Couplings copy(model->couplings);
        REQUIRE(states_of(copy) == model->expected);
    }
    model->check();
}

TEST_CASE("sources and values follow the couplings when nodes are removed",
          "[couplings][overrides]") {
    const std::size_t writes = GENERATE(few, many);
    auto model = make_overridden(writes, 29U);
    for (const NodeNum number : {20, 1, 40, 1003}) {
        model->remove_node(number);
        model->check();
    }
    // The rest is still the generator's to update.
    model->add(model->random_input(200U), CouplingMerge::OVERWRITE,
               Origin::radiative);
    model->check();
    for (const NodeNum number : model->nodes->node_numbers()) {
        model->remove_node(number);
    }
    model->check();
    REQUIRE(model->expected.empty());
}

TEST_CASE("sources and values follow the couplings when nodes change type",
          "[couplings][overrides]") {
    const std::size_t writes = GENERATE(few, many);
    auto model = make_overridden(writes, 30U);
    const std::vector<NodeNum> to_boundary{40, 1, 17, 8};
    REQUIRE(model->nodes->set_types(to_boundary, 'B').accepted == 4U);
    model->check();
    const std::vector<NodeNum> to_diffusive{1002, 17};
    REQUIRE(model->nodes->set_types(to_diffusive, 'D').accepted == 2U);
    model->check();
    model->add(model->random_input(200U), CouplingMerge::OVERWRITE,
               Origin::radiative);
    model->check();
}

TEST_CASE("copies and moves keep the sources and values",
          "[couplings][overrides]") {
    const std::size_t writes = GENERATE(few, many);
    auto model = make_overridden(writes, 31U);
    Couplings copied(model->couplings);
    REQUIRE(states_of(copied) == model->expected);
    Couplings assigned(model->nodes);
    assigned = model->couplings;
    REQUIRE(states_of(assigned) == model->expected);
    Couplings moved(std::move(copied));
    REQUIRE(states_of(moved) == model->expected);
    Couplings move_assigned(model->nodes);
    move_assigned = std::move(assigned);
    REQUIRE(states_of(move_assigned) == model->expected);

    // Independent of the original.
    const auto arrays = moved.to_arrays();
    const std::vector<double> ones(arrays.values.size(), 1.0);
    REQUIRE(moved.set_values(arrays.node_1, arrays.node_2, ones).accepted ==
            ones.size());
    model->check();
}

TEST_CASE("any order of changes gives what the rule says",
          "[couplings][overrides]") {
    for (std::uint32_t seed = 0; seed < 16U; ++seed) {
        CAPTURE(seed);
        Checked model(make_nodes(45, 9), 100U + seed);
        model.add(model.random_input(400U), CouplingMerge::OVERWRITE,
                  Origin::radiative);
        for (std::size_t step = 0; step < 25U; ++step) {
            CAPTURE(step);
            random_step(model);
            // Not after every step: a check compresses the blocks.
            if (step % 3U == 2U) {
                model.check();
            }
        }
        model.check();
        require_one_source_per_entry(model.couplings);
    }
}

TEST_CASE("a write inside a solve changes the value only",
          "[couplings][overrides]") {
    auto model = make_overridden(few, 37U);
    const Pair pair = find_pair(model->expected, [](const State& state) {
        return state.source == Origin::radiative;
    });
    model->enter_solve();
    for (const std::size_t kind : {0U, 1U, 3U}) {
        model->write_one(kind, pair, 9.0);
    }
    model->write_one(0U, {1, 1008}, 1.0);
    model->write_one(3U, pair, 7.0);
    REQUIRE(model->expected.at(pair) == State{7.0, Origin::radiative});
    model->check();
    model->leave_solve();

    // The same write after the solve takes the coupling.
    model->write_one(3U, pair, 7.5);
    REQUIRE(model->expected.at(pair) == State{7.5, Origin::user});
    model->check();
}

TEST_CASE("solves nest, and a copy is outside them", "[couplings][overrides]") {
    auto model = make_overridden(few, 39U);
    auto& matrices = model->couplings.get_coupling_matrices();
    matrices.enter_solve();
    matrices.enter_solve();
    matrices.leave_solve();
    REQUIRE(matrices.solving());
    Couplings copy(model->couplings);
    REQUIRE_FALSE(copy.get_coupling_matrices().solving());
    Couplings assigned(model->nodes);
    assigned = model->couplings;
    REQUIRE_FALSE(assigned.get_coupling_matrices().solving());
    matrices.leave_solve();
    REQUIRE_FALSE(matrices.solving());
    matrices.leave_solve();
    REQUIRE_FALSE(matrices.solving());
}

TEST_CASE("a write through a pointer or a view is no user write",
          "[couplings][overrides]") {
    auto model = make_overridden(few, 41U);
    const Pair pair = model->expected.begin()->first;
    double* const value =
        model->couplings.get_coupling_value_ref(pair.first, pair.second);
    REQUIRE(value != nullptr);
    *value = 11.0;
    model->expected.at(pair).value = 11.0;
    model->check();

    auto& matrices = model->couplings.get_coupling_matrices();
    for (const CouplingBlock block : all_blocks) {
        std::ranges::fill(matrices.value_storage(block).values, 12.0);
    }
    for (auto& [stored, state] : model->expected) {
        state.value = 12.0;
    }
    model->check();
}

TEST_CASE("refused and invalid values change nothing",
          "[couplings][overrides]") {
    auto model = make_overridden(few, 43U);
    const Pair pair = model->expected.begin()->first;
    model->couplings.set_coupling_value(pair.first, pair.second, -1.0);
    model->couplings.add_ovw_coupling(pair.first, pair.second, -1.0);
    model->couplings.add_sum_coupling(pair.first, pair.second, -1.0);
    const std::vector<NodeNum> first{pair.first, 1};
    const std::vector<NodeNum> second{pair.second, 999};
    const std::vector<double> values{std::numeric_limits<double>::quiet_NaN(),
                                     1.0};
    REQUIRE(model->couplings.set_values(first, second, values).rejected == 2U);
    REQUIRE(model->couplings.add_couplings(first, second, values).rejected ==
            2U);
    model->check();
}

TEST_CASE("a generator keeps the user values of submodel couplings",
          "[couplings][overrides][submodels]") {
    const OverriddenSubmodels model;
    const std::vector<State> before{
        {.value = 10.0, .source = Origin::user},
        {.value = 20.0, .source = Origin::user},
        {.value = 30.0, .source = Origin::user},
        {.value = 4.0, .source = Origin::radiative}};
    REQUIRE(model.states(*model.tmm) == before);
    const BulkReport report = model.generate({1.5, 2.5, 3.5, 4.5});
    REQUIRE(report.accepted == 4U);
    REQUIRE(report.kept == 3U);
    // Only the coupling that was the generator's takes the new value.
    std::vector<State> after = before;
    after.back().value = 4.5;
    REQUIRE(model.states(*model.tmm) == after);
}

TEST_CASE("flattening and copying a model keep the sources and values",
          "[couplings][overrides][submodels]") {
    const OverriddenSubmodels model;
    const auto before = model.states(*model.tmm);
    REQUIRE(model.states(*model.tmm->copy()) == before);

    const auto stored = model.tmm->radiative_couplings().to_arrays_sm();
    const auto [flat, flat_mapping] = model.tmm->flattened();
    auto& flat_couplings = flat->radiative_couplings();
    const auto flat_stored = flat_couplings.to_arrays();
    REQUIRE(flat_stored.values == stored.values);
    for (std::size_t entry = 0; entry < stored.values.size(); ++entry) {
        REQUIRE(flat_couplings.source(flat_stored.node_1[entry],
                                      flat_stored.node_2[entry]) ==
                model.tmm->radiative_couplings().source(
                    stored.node_1[entry], stored.node_2[entry],
                    stored.submodel_1[entry], stored.submodel_2[entry]));
    }

    const FlattenMapping mapping = model.tmm->flatten();
    model.tmm->unflatten(mapping);
    REQUIRE(model.states(*model.tmm) == before);
}
