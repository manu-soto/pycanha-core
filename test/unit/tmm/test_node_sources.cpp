#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/modelstate.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/nodesources.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

using pycanha::BulkReport;
using pycanha::FlattenMapping;
using pycanha::Node;
using pycanha::NodeAttribute;
using pycanha::NodeBatch;
using pycanha::NodeNum;
using pycanha::NodeOwners;
using pycanha::Nodes;
using pycanha::Origin;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;
using pycanha::to_sizet;

namespace {

// One attribute of each quantity, in NodeQuantity order.
constexpr std::array<NodeAttribute, pycanha::node_quantity_count>
    one_per_quantity{NodeAttribute::T,   NodeAttribute::C,  NodeAttribute::QS,
                     NodeAttribute::QA,  NodeAttribute::QE, NodeAttribute::QI,
                     NodeAttribute::QR,  NodeAttribute::A,  NodeAttribute::FX,
                     NodeAttribute::EPS, NodeAttribute::APH};

// Who made a node and each of its quantities, as the queries by number say.
struct NodeRecord {
    std::optional<NodeOwners> owners;
    std::array<std::optional<Origin>, pycanha::node_quantity_count> values{};

    [[nodiscard]] bool operator==(const NodeRecord&) const = default;
};

using NodeId = std::pair<NodeNum, SubmodelId>;
using Records = std::map<NodeId, NodeRecord>;

// The makers of every node, read by number; every maker vector holds one
// entry per node.
[[nodiscard]] Records records_of(const Nodes& nodes) {
    const auto [numbers, submodels] = nodes.node_numbers_sm();
    for (const NodeAttribute attribute : one_per_quantity) {
        REQUIRE(nodes.sources().size(pycanha::quantity_of(attribute)) ==
                numbers.size());
    }
    Records records;
    for (std::size_t node = 0; node < numbers.size(); ++node) {
        const NodeNum number = numbers.at(node);
        const SubmodelId submodel = submodels.at(node);
        NodeRecord record;
        record.owners = nodes.owners(number, submodel);
        std::ranges::transform(one_per_quantity, record.values.begin(),
                               [&](NodeAttribute attribute) {
                                   return nodes.source(number, attribute,
                                                       submodel);
                               });
        records.emplace(NodeId{number, submodel}, record);
    }
    return records;
}

[[nodiscard]] Records without(Records records, NodeId removed) {
    records.erase(removed);
    return records;
}

[[nodiscard]] std::optional<Origin> source_of(const Nodes& nodes,
                                              NodeNum number,
                                              NodeAttribute attribute) {
    return nodes.source(number, attribute);
}

// The records of `nodes` without the nodes `added` are `before`.
void require_others_unchanged(const Nodes& nodes, const Records& before,
                              const std::vector<NodeNum>& added) {
    Records after = records_of(nodes);
    for (const NodeNum number : added) {
        REQUIRE(after.erase({number, ROOT_SUBMODEL}) == 1U);
    }
    REQUIRE(after == before);
}

// A batch of `type` nodes with `numbers` that gives a capacity, a position
// and an area, made by `source`.
struct BatchColumns {
    std::vector<NodeNum> numbers;
    std::vector<double> capacity;
    std::vector<double> position;
    std::vector<double> area;

    BatchColumns(std::vector<NodeNum> node_numbers, double value)
        : numbers(std::move(node_numbers)),
          capacity(numbers.size(), value),
          position(numbers.size(), value),
          area(numbers.size(), value) {}

    [[nodiscard]] NodeBatch batch(char type, Origin source) const {
        return NodeBatch{.type = type,
                         .numbers = numbers,
                         .capacity = capacity,
                         .a = area,
                         .fx = position,
                         .fy = position,
                         .fz = position,
                         .source = source};
    }
};

// Every `step`-th number from `first`, `count` of them.
[[nodiscard]] std::vector<NodeNum> every(NodeNum first, NodeNum step,
                                         std::size_t count) {
    std::vector<NodeNum> numbers(count);
    for (std::size_t entry = 0; entry < count; ++entry) {
        numbers.at(entry) = first + (static_cast<NodeNum>(entry) * step);
    }
    return numbers;
}

// Diffusive nodes 1, 3, 5, ... and boundary nodes 1001, 1003, ..., made in
// turn by the builder, a file and the user (one at a time), and then values
// rewritten at random by a file and by the user, so that the makers of a
// node's quantities differ from each other and from the neighbours'. Odd
// numbers only, so that even ones land in the middle of a block.
void add_mixed_nodes(Nodes& nodes, std::uint32_t seed) {
    for (const auto& [type, first] :
         {std::pair{'D', NodeNum{1}}, std::pair{'B', NodeNum{1001}}}) {
        const BatchColumns builder(every(first, 6, 10), 2.0);
        REQUIRE(nodes.add_nodes(builder.batch(type, Origin::conduction_builder))
                    .accepted == 10U);
        const BatchColumns file(every(first + 2, 6, 10), 3.0);
        REQUIRE(nodes.add_nodes(file.batch(type, Origin::esatan_tmm_reader))
                    .accepted == 10U);
        for (const NodeNum number : every(first + 4, 6, 10)) {
            Node node(number);
            node.set_type(type);
            node.set_C(4.0);
            node.set_qi(1.0);
            nodes.add_node(node);
        }
    }
    std::seed_seq seeds{seed};
    std::mt19937 rng(seeds);
    std::bernoulli_distribution pick(0.3);
    const auto [all, submodels] = nodes.node_numbers_sm();
    for (const NodeAttribute attribute : one_per_quantity) {
        for (const Origin writer : {Origin::esatan_tmm_reader, Origin::user}) {
            std::vector<NodeNum> chosen;
            std::ranges::copy_if(all, std::back_inserter(chosen),
                                 [&](NodeNum /*number*/) { return pick(rng); });
            const std::vector<double> values(chosen.size(), 5.0);
            static_cast<void>(
                nodes.set_values(attribute, chosen, values, writer));
        }
    }
}

// How many distinct makers the records hold, over every quantity.
[[nodiscard]] std::size_t distinct_makers(const Records& records) {
    std::set<Origin> seen;
    for (const auto& [id, record] : records) {
        for (const auto& maker : record.values) {
            seen.insert(maker.value_or(Origin::none));
        }
    }
    return seen.size();
}

}  // namespace

TEST_CASE("a node and its values start with their makers", "[nodes][sources]") {
    Nodes nodes;
    const BatchColumns built({1, 2}, 2.0);
    REQUIRE(nodes.add_nodes(built.batch('D', Origin::conduction_builder))
                .accepted == 2U);
    const BatchColumns read({10}, 3.0);
    REQUIRE(nodes.add_nodes(read.batch('B', Origin::etms_reader)).accepted ==
            1U);
    Node single(20);
    single.set_C(4.0);
    nodes.add_node(single);

    REQUIRE(nodes.owners(1) == NodeOwners{.geometry = true});
    REQUIRE(nodes.owners(10) == NodeOwners{.file = true});
    REQUIRE(nodes.owners(20) == NodeOwners{.user = true});
    REQUIRE(source_of(nodes, 2, NodeAttribute::C) ==
            Origin::conduction_builder);
    REQUIRE(source_of(nodes, 10, NodeAttribute::A) == Origin::etms_reader);
    REQUIRE(source_of(nodes, 20, NodeAttribute::C) == Origin::user);
    REQUIRE_FALSE(nodes.owners(99).has_value());
    REQUIRE_FALSE(nodes.source(99, NodeAttribute::C).has_value());
    REQUIRE(nodes.sources().memory_bytes() >=
            to_sizet(nodes.get_num_nodes()) * 12U);
}

TEST_CASE("a value nobody gave is nobody's, and anyone may write it",
          "[nodes][sources]") {
    Nodes nodes;
    const BatchColumns built({1}, 2.0);
    REQUIRE(nodes.add_nodes(built.batch('D', Origin::conduction_builder))
                .accepted == 1U);
    Node single(2);
    single.set_C(4.0);
    nodes.add_node(single);

    // The batch gave no temperature and no load; the node, no temperature.
    REQUIRE(source_of(nodes, 1, NodeAttribute::T) == Origin::none);
    REQUIRE(source_of(nodes, 1, NodeAttribute::QS) == Origin::none);
    REQUIRE(source_of(nodes, 2, NodeAttribute::T) == Origin::none);
    REQUIRE(source_of(nodes, 2, NodeAttribute::QS) == Origin::none);

    // A generator fills a load of a node the user made.
    const std::vector<NodeNum> both{1, 2};
    const std::vector<double> loads{7.0, 8.0};
    const BulkReport report =
        nodes.set_values(NodeAttribute::QS, both, loads, Origin::radiative);
    REQUIRE(report.accepted == 2U);
    REQUIRE(report.kept == 0U);
    REQUIRE(nodes.get_qs(2) == 8.0);
    REQUIRE(source_of(nodes, 2, NodeAttribute::QS) == Origin::radiative);
}

TEST_CASE("the three coordinates share the position's maker",
          "[nodes][sources]") {
    Nodes nodes;
    const BatchColumns built({1, 2}, 2.0);
    REQUIRE(nodes.add_nodes(built.batch('D', Origin::conduction_builder))
                .accepted == 2U);
    REQUIRE(nodes.set_fy(1, 9.0));
    for (const NodeAttribute coordinate :
         {NodeAttribute::FX, NodeAttribute::FY, NodeAttribute::FZ}) {
        REQUIRE(source_of(nodes, 1, coordinate) == Origin::user);
        REQUIRE(source_of(nodes, 2, coordinate) == Origin::conduction_builder);
    }
}

TEST_CASE("a setter makes a value the user's, a pointer write does not",
          "[nodes][sources]") {
    Nodes nodes;
    const BatchColumns built({1, 2}, 2.0);
    REQUIRE(nodes.add_nodes(built.batch('D', Origin::conduction_builder))
                .accepted == 2U);

    REQUIRE(nodes.set_C(1, 5.0));
    REQUIRE(source_of(nodes, 1, NodeAttribute::C) == Origin::user);
    REQUIRE(source_of(nodes, 1, NodeAttribute::A) ==
            Origin::conduction_builder);
    REQUIRE(source_of(nodes, 2, NodeAttribute::C) ==
            Origin::conduction_builder);

    *nodes.get_C_value_ref(2) = 6.0;
    REQUIRE(nodes.get_C(2) == 6.0);
    REQUIRE(source_of(nodes, 2, NodeAttribute::C) ==
            Origin::conduction_builder);

    // A zero into an empty load leaves it empty, and the zero is the user's.
    REQUIRE_FALSE(nodes.is_load_dense(NodeAttribute::QI));
    REQUIRE(nodes.set_qi(2, 0.0));
    REQUIRE_FALSE(nodes.is_load_dense(NodeAttribute::QI));
    REQUIRE(source_of(nodes, 2, NodeAttribute::QI) == Origin::user);
}

TEST_CASE("a bulk write follows the ranks of the makers", "[nodes][sources]") {
    Nodes nodes;
    const BatchColumns built({1, 2, 3}, 2.0);
    REQUIRE(nodes.add_nodes(built.batch('D', Origin::conduction_builder))
                .accepted == 3U);
    REQUIRE(nodes.set_C(1, 10.0));
    REQUIRE(nodes.set_a(1, 10.0));
    const std::vector<NodeNum> all{1, 2, 3};

    SECTION("a file value replaces a builder's, not the user's") {
        const std::vector<double> values{20.0, 21.0, 22.0};
        const BulkReport report = nodes.set_values(
            NodeAttribute::C, all, values, Origin::esatan_tmm_reader);
        REQUIRE(report.accepted == 3U);
        REQUIRE(report.kept == 1U);
        REQUIRE(nodes.get_C(1) == 10.0);
        REQUIRE(nodes.get_C(2) == 21.0);
        REQUIRE(source_of(nodes, 1, NodeAttribute::C) == Origin::user);
        REQUIRE(source_of(nodes, 3, NodeAttribute::C) ==
                Origin::esatan_tmm_reader);

        // Now a builder keeps off the file's values too.
        const BulkReport again = nodes.set_values(NodeAttribute::C, all, values,
                                                  Origin::conduction_builder);
        REQUIRE(again.kept == 3U);
    }
    SECTION("a sparse attribute keeps the user's value") {
        const std::vector<double> areas{30.0, 31.0, 32.0};
        const BulkReport report = nodes.set_values(NodeAttribute::A, all, areas,
                                                   Origin::conduction_builder);
        REQUIRE(report.kept == 1U);
        REQUIRE(nodes.get_a(1) == 10.0);
        REQUIRE(nodes.get_a(3) == 32.0);
    }
    SECTION("the user's bulk value replaces every other") {
        const std::vector<double> values{40.0, 41.0, 42.0};
        const BulkReport report =
            nodes.set_values(NodeAttribute::C, all, values);
        REQUIRE(report.accepted == 3U);
        REQUIRE(report.kept == 0U);
        REQUIRE(nodes.get_C(1) == 40.0);
        REQUIRE(source_of(nodes, 2, NodeAttribute::C) == Origin::user);
    }
}

TEST_CASE("a write during a solve changes values only", "[nodes][sources]") {
    Nodes nodes;
    const BatchColumns built({1, 2}, 2.0);
    REQUIRE(nodes.add_nodes(built.batch('D', Origin::conduction_builder))
                .accepted == 2U);
    REQUIRE(nodes.set_C(2, 7.0));
    nodes.enter_solve();
    REQUIRE(nodes.solving());

    REQUIRE(nodes.set_C(1, 5.0));
    REQUIRE(nodes.get_C(1) == 5.0);
    REQUIRE(source_of(nodes, 1, NodeAttribute::C) ==
            Origin::conduction_builder);

    // The ranks still hold: the builder keeps off the user's value.
    const std::vector<NodeNum> all{1, 2};
    const std::vector<double> values{8.0, 9.0};
    const BulkReport report = nodes.set_values(NodeAttribute::C, all, values,
                                               Origin::conduction_builder);
    REQUIRE(report.kept == 1U);
    REQUIRE(nodes.get_C(1) == 8.0);
    REQUIRE(nodes.get_C(2) == 7.0);

    nodes.leave_solve();
    REQUIRE_FALSE(nodes.solving());
    REQUIRE(nodes.set_C(1, 6.0));
    REQUIRE(source_of(nodes, 1, NodeAttribute::C) == Origin::user);
}

TEST_CASE("every writer may change a temperature during a solve",
          "[nodes][sources]") {
    Nodes nodes;
    const std::vector<NodeNum> all{1, 2};
    const std::vector<double> initial{280.0, 280.0};
    REQUIRE(nodes
                .add_nodes(NodeBatch{.type = 'D',
                                     .numbers = all,
                                     .temperature = initial,
                                     .source = Origin::conduction_builder})
                .accepted == 2U);
    REQUIRE(nodes.set_T(2, 300.0));

    // Outside a solve T is an initial temperature: the builder keeps off
    // the user's.
    const std::vector<double> rebuilt{290.0, 290.0};
    REQUIRE(nodes
                .set_values(NodeAttribute::T, all, rebuilt,
                            Origin::conduction_builder)
                .kept == 1U);
    REQUIRE(nodes.get_T(2) == 300.0);

    // Inside a solve it is the solution: every write is taken, and no maker
    // changes.
    nodes.enter_solve();
    const std::vector<double> solved{310.0, 320.0};
    const BulkReport report = nodes.set_values(NodeAttribute::T, all, solved,
                                               Origin::conduction_builder);
    REQUIRE(report.accepted == 2U);
    REQUIRE(report.kept == 0U);
    REQUIRE(nodes.get_T(1) == 310.0);
    REQUIRE(nodes.get_T(2) == 320.0);
    REQUIRE(nodes.set_T(1, 330.0));
    nodes.leave_solve();

    REQUIRE(source_of(nodes, 1, NodeAttribute::T) ==
            Origin::conduction_builder);
    REQUIRE(source_of(nodes, 2, NodeAttribute::T) == Origin::user);
}

TEST_CASE("nobody can make a node or write a value", "[nodes][sources]") {
    Nodes nodes;
    const BatchColumns columns({1, 2}, 2.0);
    const BulkReport refused =
        nodes.add_nodes(columns.batch('D', Origin::none));
    REQUIRE(refused.rejected == 2U);
    REQUIRE(nodes.get_num_nodes() == 0);

    REQUIRE(nodes.add_nodes(columns.batch('D', Origin::user)).accepted == 2U);
    const std::vector<double> values{3.0, 4.0};
    const BulkReport write = nodes.set_values(NodeAttribute::C, columns.numbers,
                                              values, Origin::none);
    REQUIRE(write.rejected == 2U);
    REQUIRE(nodes.get_C(1) == 2.0);
}

TEST_CASE("nodes added one at a time move the makers of the others",
          "[nodes][sources]") {
    Nodes nodes;
    add_mixed_nodes(nodes, 61U);
    const Records before = records_of(nodes);
    REQUIRE(distinct_makers(before) >= 4U);
    Node diffusive(4);
    nodes.add_node(diffusive);
    Node boundary(1004);
    boundary.set_type('B');
    nodes.add_node(boundary);
    require_others_unchanged(nodes, before, {4, 1004});
}

TEST_CASE("a batch merged into a block moves the makers of the others",
          "[nodes][sources]") {
    Nodes nodes;
    add_mixed_nodes(nodes, 62U);
    const Records before = records_of(nodes);
    const BatchColumns merged({6, 12, 18}, 8.0);
    REQUIRE(nodes.add_nodes(merged.batch('D', Origin::steptas_gmm_reader))
                .accepted == 3U);
    REQUIRE(nodes.owners(12) == NodeOwners{.file = true});
    require_others_unchanged(nodes, before, merged.numbers);
}

TEST_CASE("a batch appended after a reserve keeps the makers of the others",
          "[nodes][sources]") {
    Nodes nodes;
    add_mixed_nodes(nodes, 63U);
    const Records before = records_of(nodes);
    nodes.reserve(200);
    const BatchColumns appended({500, 501}, 8.0);
    REQUIRE(nodes.add_nodes(appended.batch('D', Origin::radiative)).accepted ==
            2U);
    REQUIRE(nodes.owners(501) == NodeOwners{.geometry = true});
    require_others_unchanged(nodes, before, appended.numbers);
}

TEST_CASE("removing nodes moves the makers of the others", "[nodes][sources]") {
    Nodes nodes;
    add_mixed_nodes(nodes, 67U);
    const Records before = records_of(nodes);

    SECTION("a diffusive node") {
        nodes.remove_node(21);
        REQUIRE(records_of(nodes) == without(before, {21, ROOT_SUBMODEL}));
    }
    SECTION("a boundary node") {
        nodes.remove_node(1009);
        REQUIRE(records_of(nodes) == without(before, {1009, ROOT_SUBMODEL}));
    }
}

TEST_CASE("removing a submodel moves the makers of the other nodes",
          "[nodes][sources]") {
    Nodes nodes;
    add_mixed_nodes(nodes, 71U);
    const SubmodelId panel = nodes.add_submodel("panel");
    const BatchColumns inside({1, 3, 5}, 9.0);
    REQUIRE(
        nodes.add_nodes(inside.batch('D', Origin::conduction_builder), panel)
            .accepted == 3U);
    const Records before = records_of(nodes);
    nodes.remove_submodel(panel);
    Records expected = before;
    for (const NodeNum number : inside.numbers) {
        expected.erase({number, panel});
    }
    REQUIRE(records_of(nodes) == expected);
}

TEST_CASE("a retype moves the makers with their nodes", "[nodes][sources]") {
    Nodes nodes;
    add_mixed_nodes(nodes, 73U);
    const Records before = records_of(nodes);
    const std::vector<NodeNum> to_boundary{3, 1, 27, 9};
    REQUIRE(nodes.set_types(to_boundary, 'B').accepted == 4U);
    REQUIRE(records_of(nodes) == before);
    const std::vector<NodeNum> to_diffusive{1003, 27};
    REQUIRE(nodes.set_types(to_diffusive, 'D').accepted == 2U);
    REQUIRE(records_of(nodes) == before);
}

TEST_CASE("a retype of a few nodes among many moves the makers with them",
          "[nodes][sources]") {
    // Long runs of nodes keep their order: the makers move by runs.
    Nodes nodes;
    std::vector<NodeNum> numbers(1000);
    std::ranges::iota(numbers, NodeNum{1});
    const BatchColumns built(numbers, 2.0);
    REQUIRE(nodes.add_nodes(built.batch('D', Origin::conduction_builder))
                .accepted == 1000U);
    const std::vector<NodeNum> written{3, 500, 999};
    const std::vector<double> values(written.size(), 7.0);
    static_cast<void>(nodes.set_values(NodeAttribute::QI, written, values));
    REQUIRE(nodes.set_C(500, 1.0));
    const Records before = records_of(nodes);
    const std::vector<NodeNum> to_boundary{500, 2};
    REQUIRE(nodes.set_types(to_boundary, 'B').accepted == 2U);
    REQUIRE(records_of(nodes) == before);
    REQUIRE(nodes.source(500, NodeAttribute::C) == Origin::user);
}

TEST_CASE("copies and moves keep the makers", "[nodes][sources]") {
    Nodes nodes;
    add_mixed_nodes(nodes, 79U);
    const Records before = records_of(nodes);

    Nodes copied(nodes);
    REQUIRE(records_of(copied) == before);
    Nodes assigned;
    assigned = nodes;
    REQUIRE(records_of(assigned) == before);
    Nodes moved(std::move(copied));
    REQUIRE(records_of(moved) == before);
    Nodes move_assigned;
    move_assigned = std::move(assigned);
    REQUIRE(records_of(move_assigned) == before);

    // A copy is independent of its original.
    nodes.remove_node(15);
    REQUIRE(nodes.set_C(13, 1.0));
    REQUIRE(records_of(moved) == before);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("a restored model gives its values back to their makers",
          "[nodes][sources][couplings][modelstate]") {
    ThermalMathematicalModel tmm("restored");
    for (const NodeNum number : {1, 2}) {
        tmm.add_node(Node(number));
    }
    const std::vector<NodeNum> one{1};
    const std::vector<NodeNum> two{2};
    // What a generator gives: a load of node 1 and a coupling.
    const auto generate = [&](double load, double coupling) {
        static_cast<void>(
            tmm.nodes().set_values(NodeAttribute::QS, one, std::vector{load},
                                   ROOT_SUBMODEL, Origin::orbital_loads));
        static_cast<void>(tmm.add_conductive_couplings(
            one, two, std::vector{coupling}, pycanha::CouplingMerge::OVERWRITE,
            Origin::conduction_builder));
    };
    generate(10.0, 2.0);
    const pycanha::ModelState state(tmm);
    tmm.nodes().set_qs(1, 3.0);
    tmm.nodes().set_qi(1, 4.0);
    auto& couplings = tmm.conductive_couplings();
    couplings.set_coupling_value(1, 2, 5.0);

    state.restore(tmm);
    REQUIRE(tmm.nodes().get_qs(1) == 10.0);
    REQUIRE(tmm.nodes().source(1, NodeAttribute::QS) == Origin::orbital_loads);
    REQUIRE(tmm.nodes().source(1, NodeAttribute::QI) == Origin::none);
    REQUIRE(couplings.get_coupling_value(1, 2) == 2.0);
    REQUIRE(couplings.source(1, 2) == Origin::conduction_builder);

    // The generators write their own values again.
    generate(20.0, 6.0);
    REQUIRE(tmm.nodes().get_qs(1) == 20.0);
    REQUIRE(couplings.get_coupling_value(1, 2) == 6.0);

    // A formula given since stays, and its value is not the generator's.
    tmm.parameters().add_parameter("load", 7.0);
    tmm.formulas().add_formula("QS1", "load");
    state.restore(tmm);
    generate(30.0, 8.0);
    tmm.formulas().apply_formulas();
    REQUIRE(tmm.nodes().get_qs(1) == 7.0);

    // Under a formula of a file, compiled, the maker is not touched, and a
    // value of the user still takes the place of the formula.
    static_cast<void>(tmm.nodes().set_values(NodeAttribute::QS, two,
                                             std::vector{3.0}, ROOT_SUBMODEL,
                                             Origin::esatan_tmm_reader));
    const std::vector<pycanha::GeneratedFormula> given{
        {.target = pycanha::Entity::qs(tmm.network(), 2),
         .expression = "load"}};
    REQUIRE(tmm.formulas()
                .add_generated_formulas(Origin::esatan_tmm_reader, given)
                .added == 1U);
    tmm.formulas().compile_formulas();
    state.restore(tmm);
    REQUIRE(tmm.nodes().source(2, NodeAttribute::QS) ==
            Origin::esatan_tmm_reader);
    tmm.formulas().apply_formulas();
    REQUIRE(tmm.nodes().get_qs(2) == 7.0);
    tmm.nodes().set_qs(2, 4.0);
    tmm.formulas().apply_formulas();
    REQUIRE(tmm.nodes().get_qs(2) == 4.0);
}

TEST_CASE("a model copy, flatten and unflatten keep the makers",
          "[nodes][sources]") {
    ThermalMathematicalModel tmm("makers");
    add_mixed_nodes(tmm.nodes(), 83U);
    const SubmodelId panel = tmm.add_submodel("panel");
    const BatchColumns inside({2, 4}, 9.0);
    REQUIRE(tmm.nodes()
                .add_nodes(inside.batch('B', Origin::esatan_tmm_reader), panel)
                .accepted == 2U);
    const Records before = records_of(tmm.nodes());

    const auto copy = tmm.copy();
    REQUIRE(records_of(copy->nodes()) == before);

    const FlattenMapping mapping = tmm.flatten();
    REQUIRE_FALSE(mapping.numbers.empty());
    tmm.unflatten(mapping);
    REQUIRE(records_of(tmm.nodes()) == before);
}
