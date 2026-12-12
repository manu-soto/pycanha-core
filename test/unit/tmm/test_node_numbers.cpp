#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <span>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

using pycanha::MAX_NODE_NUM;
using pycanha::MIN_NODE_NUM;
using pycanha::NodeNum;

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

constexpr NodeNum big = 3'000'000'000;       // above the 32-bit range
constexpr NodeNum limit = MAX_NODE_NUM + 1;  // 2^47

pycanha::Node node(NodeNum number, double temperature) {
    pycanha::Node result(number);
    result.set_T(temperature);
    return result;
}

}  // namespace

TEST_CASE("node numbers: the valid range is -2^47 < n < 2^47",
          "[nodes][node_numbers]") {
    REQUIRE(MAX_NODE_NUM ==
            static_cast<NodeNum>((std::uint64_t{1} << 47U) - 1U));
    REQUIRE(MIN_NODE_NUM == -(limit - 1));
    REQUIRE(pycanha::is_valid_node_num(MAX_NODE_NUM));
    REQUIRE(pycanha::is_valid_node_num(MIN_NODE_NUM));
    REQUIRE_FALSE(pycanha::is_valid_node_num(limit));
    REQUIRE_FALSE(pycanha::is_valid_node_num(-limit));
}

TEST_CASE("node numbers: numbers above 32 bits are stored and found",
          "[nodes][node_numbers]") {
    pycanha::ThermalMathematicalModel model("big");
    model.add_node(node(1, 10.0));
    model.add_node(node(big, 20.0));
    model.add_node(node(-big, 30.0));

    auto& nodes = model.nodes();
    REQUIRE(nodes.get_num_nodes() == 3);
    REQUIRE(nodes.get_T(big) == 20.0);
    REQUIRE(nodes.get_T(-big) == 30.0);
    REQUIRE(nodes.is_node(big));
    REQUIRE_FALSE(nodes.is_node(big + 1));
    REQUIRE(nodes.get_node_num_from_idx(0) == -big);
    REQUIRE(nodes.get_node_num_from_idx(2) == big);
    REQUIRE(nodes.node_numbers() == std::vector<NodeNum>{-big, 1, big});

    model.add_conductive_coupling(1, big, 0.5);
    model.add_radiative_coupling(-big, big, 0.25);
    REQUIRE(model.conductive_couplings().get_coupling_value(big, 1) == 0.5);
    REQUIRE(model.radiative_couplings().get_coupling_value(big, -big) == 0.25);
    const auto arrays = model.conductive_couplings().to_arrays();
    REQUIRE(arrays.node_1 == std::vector<NodeNum>{1});
    REQUIRE(arrays.node_2 == std::vector<NodeNum>{big});
}

TEST_CASE("node numbers: the range ends are accepted, beyond them rejected",
          "[nodes][node_numbers]") {
    pycanha::ThermalMathematicalModel model("ends");
    model.add_node(node(MAX_NODE_NUM, 1.0));
    model.add_node(node(MIN_NODE_NUM, 2.0));
    model.add_node(node(limit, 3.0));
    model.add_node(node(-limit, 4.0));

    auto& nodes = model.nodes();
    REQUIRE(nodes.get_num_nodes() == 2);
    REQUIRE(nodes.get_T(MAX_NODE_NUM) == 1.0);
    REQUIRE(nodes.get_T(MIN_NODE_NUM) == 2.0);
    // A lookup outside the range finds nothing, and does not throw.
    REQUIRE_FALSE(nodes.is_node(limit));
    REQUIRE_FALSE(nodes.is_node(std::numeric_limits<NodeNum>::max()));
    REQUIRE_FALSE(nodes.get_idx_from_node_num(-limit).has_value());

    // Bulk: the out-of-range entries are rejected, the rest go in.
    const std::array<NodeNum, 4> numbers{-limit, 5, big, limit};
    pycanha::NodeBatch batch;
    batch.numbers = numbers;
    const auto report = model.add_nodes(batch);
    REQUIRE(report.accepted == 2U);
    REQUIRE(report.rejected == 2U);
    REQUIRE(nodes.is_node(5));
    REQUIRE(nodes.is_node(big));
    REQUIRE(nodes.get_num_nodes() == 4);
}

TEST_CASE("node numbers: bulk couplings take 32-bit and 64-bit numbers",
          "[nodes][node_numbers]") {
    pycanha::ThermalMathematicalModel model("bulk");
    const std::array<NodeNum, 4> numbers{1, 2, 3, big};
    pycanha::NodeBatch batch;
    batch.numbers = numbers;
    REQUIRE(model.add_nodes(batch).accepted == 4U);

    const std::array<std::int32_t, 2> first32{1, 2};
    const std::array<std::int32_t, 2> second32{2, 3};
    const std::array<double, 2> values{0.1, 0.2};
    REQUIRE(model.conductive_couplings()
                .add_couplings(std::span<const std::int32_t>(first32),
                               std::span<const std::int32_t>(second32), values)
                .accepted == 2U);

    const std::array<NodeNum, 2> first64{3, 1};
    const std::array<NodeNum, 2> second64{big, limit};
    const auto report =
        model.add_conductive_couplings(first64, second64, values);
    REQUIRE(report.accepted == 1U);
    REQUIRE(report.rejected == 1U);  // `limit` is not a node
    REQUIRE(model.conductive_couplings().get_coupling_value(3, big) == 0.1);
    REQUIRE(model.conductive_couplings().get_coupling_value(2, 3) == 0.2);
}

TEST_CASE("node numbers: entities and formulas read numbers above 32 bits",
          "[nodes][node_numbers][formulas]") {
    pycanha::ThermalMathematicalModel model("formulas");
    model.add_node(node(1, 0.0));
    model.add_node(node(big, 50.0));

    const pycanha::Entity entity = model.entity("T3000000000");
    REQUIRE(entity.node_1() == big);
    REQUIRE(entity.get_value() == 50.0);
    REQUIRE(entity.string_representation() == "T3000000000");

    model.formulas().add_formula("QI1", "2 * T3000000000");
    model.formulas().apply_formulas();
    REQUIRE(model.nodes().get_qi(1) == 100.0);
}

TEST_CASE("node numbers: batches merged at random positions",
          "[node_numbers]") {
    std::seed_seq seed{12345U};
    std::mt19937_64 generator(seed);
    for (int round = 0; round < 20; ++round) {
        pycanha::ThermalMathematicalModel model("merge");
        std::set<NodeNum> expected;
        // Sparse and dense stretches, so the insertion points are found both
        // next to each other and far apart.
        const NodeNum spread = round % 2 == 0 ? 50 : 5'000'000'000;
        std::uniform_int_distribution<NodeNum> number(-spread, spread);
        std::uniform_int_distribution<int> size(0, 300);
        for (int batch_index = 0; batch_index < 4; ++batch_index) {
            std::vector<NodeNum> numbers(
                static_cast<std::size_t>(size(generator)));
            for (auto& entry : numbers) {
                entry = number(generator);
            }
            if (batch_index % 2 == 0) {
                std::ranges::sort(numbers);
            }
            std::vector<double> temperatures(numbers.size());
            std::ranges::transform(
                numbers, temperatures.begin(),
                [](NodeNum entry) { return static_cast<double>(entry); });
            std::map<NodeNum, int> seen;
            for (const NodeNum entry : numbers) {
                ++seen[entry];
            }
            for (const auto& [entry, copies] : seen) {
                if (copies == 1) {
                    expected.insert(entry);
                }
            }
            pycanha::NodeBatch batch;
            batch.numbers = numbers;
            batch.temperature = temperatures;
            static_cast<void>(model.add_nodes(batch));
        }
        const std::vector<NodeNum> stored = model.nodes().node_numbers();
        REQUIRE(stored ==
                std::vector<NodeNum>(expected.begin(), expected.end()));
        for (const NodeNum entry : expected) {
            REQUIRE(model.nodes().get_T(entry) == static_cast<double>(entry));
        }
    }
}

// NOLINTEND(readability-function-cognitive-complexity)
