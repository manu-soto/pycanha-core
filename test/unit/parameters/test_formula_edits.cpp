#include <spdlog/common.h>

#include <Eigen/Core>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cstddef>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/log_record.hpp"
#include "pycanha-core/utils/logger.hpp"

using pycanha::CouplingMerge;
using pycanha::Entity;
using pycanha::Formulas;
using pycanha::GeneratedFormula;
using pycanha::LookupTable1D;
using pycanha::Node;
using pycanha::NodeNum;
using pycanha::Nodes;
using pycanha::Origin;
using pycanha::Parameters;
using pycanha::ThermalNetwork;

namespace {

constexpr int node_count = 12;

// Nodes 1..12 with distinct temperatures, a conductive chain GL(i, i+1), two
// parameters and a table: what the formulas of these tests read and write.
struct EditModel {
    std::shared_ptr<ThermalNetwork> network =
        std::make_shared<ThermalNetwork>();
    std::shared_ptr<Parameters> parameters = std::make_shared<Parameters>();
    Formulas formulas{network, parameters};

    EditModel() {
        for (int number = 1; number <= node_count; ++number) {
            Node node(number);
            node.set_T(250.0 + (7.25 * number));
            node.set_C(1.0 + (0.5 * number));
            network->add_node(node);
        }
        // The builder's couplings, so that generated formulas may go on them.
        std::vector<NodeNum> first;
        std::vector<NodeNum> second;
        std::vector<double> values;
        for (int number = 1; number < node_count; ++number) {
            first.push_back(number);
            second.push_back(number + 1);
            values.push_back(0.1 * number);
        }
        static_cast<void>(network->conductive_couplings().add_couplings(
            std::span<const NodeNum>(first), std::span<const NodeNum>(second),
            values, CouplingMerge::OVERWRITE, Origin::conduction_builder));
        // Dense loads, so restore() takes pointers into them freely.
        for (int number = 1; number <= node_count; ++number) {
            static_cast<void>(Entity::qi(*network, number).get_value_ref());
            static_cast<void>(Entity::qr(*network, number).get_value_ref());
        }
        parameters->add_parameter("a", 0.3);
        parameters->add_parameter("b", 2.0);
        parameters->add_table("cp",
                              LookupTable1D(Eigen::Vector2d(200.0, 400.0),
                                            Eigen::Vector2d(100.0, 300.0)));
    }

    [[nodiscard]] Nodes& nodes() const { return network->nodes(); }
    [[nodiscard]] double gl(int first, int second) const {
        return network->conductive_couplings().get_coupling_value(first,
                                                                  second);
    }

    // Every value the formulas of these tests can write.
    [[nodiscard]] std::vector<double> state() const {
        std::vector<double> values;
        for (int number = 1; number <= node_count; ++number) {
            values.push_back(nodes().get_T(number));
            values.push_back(nodes().get_C(number));
            values.push_back(nodes().get_qi(number));
            values.push_back(nodes().get_qr(number));
        }
        for (int number = 1; number < node_count; ++number) {
            values.push_back(gl(number, number + 1));
        }
        return values;
    }

    // Through value pointers: a setter is a user write, which would remove
    // the generated formulas on its target.
    void restore(const std::vector<double>& values) const {
        std::size_t next = 0U;
        const auto put = [&values, &next](const Entity& entity) {
            *entity.get_value_ref() = values.at(next++);
        };
        for (int number = 1; number <= node_count; ++number) {
            put(Entity::t(*network, number));
            put(Entity::c(*network, number));
            put(Entity::qi(*network, number));
            put(Entity::qr(*network, number));
        }
        for (int number = 1; number < node_count; ++number) {
            put(Entity::gl(*network, number, number + 1));
        }
    }
};

// Applies the program as edited, then a full compile of the same formula
// list from the same values: both must write the same values. The last bits
// may differ: a compile turns a number that all the formulas of a run share
// into one operation (x / 1000 becomes x * 0.001), and a formula added after
// it keeps its own number and divides.
void require_full_compile_values(EditModel& model) {
    REQUIRE(model.formulas.is_compiled_current());
    const auto start = model.state();
    model.formulas.apply_formulas();
    const auto edited = model.state();

    model.restore(start);
    model.formulas.compile_formulas();
    model.formulas.apply_formulas();
    const auto full = model.state();
    REQUIRE(edited.size() == full.size());
    for (std::size_t value = 0U; value < full.size(); ++value) {
        INFO("value " << value);
        REQUIRE_THAT(edited[value],
                     Catch::Matchers::WithinRel(full[value], 1e-13));
    }
}

// The expressions the tests draw from, written for target node `node`:
// several shapes, a formula reading other formulas' targets, a table call
// and one that reads only parameters.
std::string expression_for(int kind, int node) {
    const auto other = std::to_string((node % node_count) + 1);
    const auto self = std::to_string(node);
    switch (kind % 6) {
        case 0:
            return "a * T" + self;
        case 1:
            return "QI" + other + " + 1.5";
        case 2:
            return "cp(T" + self + ") / 100";
        case 3:
            return "b * a + " + self;
        case 4:
            return "GL(" + self + "," + std::to_string(node + 1) + ") * 3";
        default:
            break;
    }
    return "C" + other + " * T" + other + " / 1000";
}

// The warnings about formulas appended to a compiled program among the
// recent log records.
std::vector<std::string> append_warnings() {
    std::vector<std::string> warnings;
    for (const pycanha::LogRecord& record : pycanha::log_records(100U)) {
        if ((record.level == spdlog::level::warn) &&
            record.message.contains("added after the formulas were compiled")) {
            warnings.push_back(record.message);
        }
    }
    return warnings;
}

}  // namespace

TEST_CASE("formula edits: an added formula runs after the others",
          "[formulas][edits]") {
    EditModel model;
    model.formulas.add_formula("QI1", "a * T1");
    model.formulas.add_formula("QI2", "QI3 + 1");
    model.formulas.add_formula("QI3", "2 * T3");
    model.formulas.compile_formulas();
    model.formulas.apply_formulas();

    // A formula of a shape the program has, one whose target an earlier
    // formula reads, one that reads a formula target, and new shapes.
    model.formulas.add_formula("QI4", "a * T4");
    REQUIRE(model.formulas.remove_formula("QI3"));
    model.formulas.add_formula("QI3", "cp(T3) / 10");
    model.formulas.add_formula("QI5", "QI2 * b");
    model.formulas.add_formula("GL(5,6)", "b * a + 1");
    REQUIRE(model.formulas.is_compiled_current());
    require_full_compile_values(model);
}

TEST_CASE("formula edits: a removed formula no longer writes its target",
          "[formulas][edits]") {
    EditModel model;
    model.formulas.add_formula("QI1", "a * T1");
    model.formulas.add_formula("QI2", "QI1 + 1");
    model.formulas.add_formula("QI3", "a * T3");
    model.formulas.compile_formulas();
    model.formulas.apply_formulas();

    REQUIRE(model.formulas.remove_formula("QI1"));
    REQUIRE(model.formulas.is_compiled_current());
    static_cast<void>(model.nodes().set_qi(1, 7.5));
    model.formulas.apply_formulas();
    REQUIRE(model.nodes().get_qi(1) == 7.5);
    REQUIRE(model.nodes().get_qi(2) == Catch::Approx(8.5));
    REQUIRE(model.formulas.size() == 2U);
    require_full_compile_values(model);
}

TEST_CASE("formula edits: a replaced generated formula takes the end",
          "[formulas][edits]") {
    EditModel model;
    const std::vector<GeneratedFormula> first{
        {.target = Entity::gl(*model.network, 2, 3), .expression = "a * T2"},
        {.target = Entity::qi(*model.network, 2), .expression = "GL(2,3) * 2"},
    };
    static_cast<void>(model.formulas.add_generated_formulas(
        Origin::conduction_builder, first));
    model.formulas.compile_formulas();
    model.formulas.apply_formulas();

    // The coupling's formula is replaced: the new one runs after QI2's,
    // which reads the coupling, as in the formula list.
    const std::vector<GeneratedFormula> second{
        {.target = Entity::gl(*model.network, 2, 3), .expression = "b * T3"},
    };
    const auto report = model.formulas.add_generated_formulas(
        Origin::conduction_builder, second);
    REQUIRE(report.replaced == 1U);
    require_full_compile_values(model);
}

TEST_CASE("formula edits: removing every formula of an origin",
          "[formulas][edits]") {
    EditModel model;
    std::vector<GeneratedFormula> generated;
    for (int node = 1; node <= node_count; ++node) {
        generated.push_back({.target = Entity::qi(*model.network, node),
                             .expression = expression_for(node, node)});
    }
    static_cast<void>(model.formulas.add_generated_formulas(
        Origin::conduction_builder, generated));
    model.formulas.add_formula("QR1", "QI2 * 2");
    model.formulas.compile_formulas();
    model.formulas.apply_formulas();

    REQUIRE(model.formulas.remove_formulas(Origin::conduction_builder) ==
            static_cast<std::size_t>(node_count));
    REQUIRE(model.formulas.is_compiled_current());
    REQUIRE(model.formulas.size() == 1U);
    require_full_compile_values(model);
    REQUIRE(model.formulas.size() == 1U);
}

TEST_CASE("formula edits: random edits give a full compile's values",
          "[formulas][edits]") {
    EditModel model;
    std::seed_seq seed{20261219U};
    std::mt19937 rng(seed);
    const auto draw = [&rng](int count) {
        return std::uniform_int_distribution<int>(0, count - 1)(rng);
    };
    for (int node = 1; node <= node_count; node += 2) {
        model.formulas.add_formula(Entity::qi(*model.network, node),
                                   expression_for(node, node));
    }
    model.formulas.compile_formulas();

    for (int step = 0; step < 300; ++step) {
        const int node = draw(node_count - 1) + 1;
        const auto qi = Entity::qi(*model.network, node);
        const auto qr = Entity::qr(*model.network, node);
        const auto gl = Entity::gl(*model.network, node, node + 1);
        switch (draw(7)) {
            case 0:
                if (!model.formulas.contains(qi)) {
                    model.formulas.add_formula(qi,
                                               expression_for(draw(6), node));
                }
                break;
            case 1:
                static_cast<void>(model.formulas.remove_formula(qi));
                break;
            case 2: {
                // A generated formula, which a user write then removes.
                const std::vector<GeneratedFormula> one{
                    {.target = draw(2) == 0 ? qr : gl,
                     .expression = expression_for(draw(6), node)}};
                static_cast<void>(model.formulas.add_generated_formulas(
                    Origin::conduction_builder, one));
                break;
            }
            case 3:
                static_cast<void>(model.nodes().set_qr(node, 0.25 * step));
                break;
            case 4:
                model.network->conductive_couplings().set_coupling_value(
                    node, node + 1, 0.01 * step);
                break;
            case 5:
                static_cast<void>(model.formulas.remove_formula(qr));
                break;
            default:
                model.formulas.apply_formulas();
                break;
        }
        REQUIRE(model.formulas.is_compiled_current());
        if (step % 25 == 24) {
            INFO("step " << step);
            require_full_compile_values(model);
        }
    }
    require_full_compile_values(model);
}

TEST_CASE("formula edits: a removed callable formula is not called",
          "[formulas][edits]") {
    EditModel model;
    int calls = 0;
    model.formulas.add_callable_formula("QI1", [&calls] {
        ++calls;
        return 4.0;
    });
    model.formulas.add_formula("QI2", "QI1 * 2");
    model.formulas.compile_formulas();
    model.formulas.apply_formulas();
    REQUIRE(calls == 1);
    REQUIRE(model.nodes().get_qi(2) == Catch::Approx(8.0));

    REQUIRE(model.formulas.remove_formula("QI1"));
    static_cast<void>(model.nodes().set_qi(1, 1.0));
    model.formulas.apply_formulas();
    REQUIRE(calls == 1);
    REQUIRE(model.nodes().get_qi(1) == 1.0);
    REQUIRE(model.nodes().get_qi(2) == Catch::Approx(2.0));
}

TEST_CASE("formula edits: an added callable formula runs last",
          "[formulas][edits]") {
    EditModel model;
    model.formulas.add_formula("QI2", "QI1 * 2");
    model.formulas.compile_formulas();
    model.formulas.add_callable_formula("QI1", [] { return 3.0; });
    model.formulas.add_formula("QI3", "QI1 + 1");
    REQUIRE(model.formulas.is_compiled_current());

    static_cast<void>(model.nodes().set_qi(1, 1.0));
    model.formulas.apply_formulas();
    // QI2 read QI1 before the callable wrote it, QI3 after.
    REQUIRE(model.nodes().get_qi(2) == Catch::Approx(2.0));
    REQUIRE(model.nodes().get_qi(3) == Catch::Approx(4.0));
}

TEST_CASE("formula edits: a formula that cannot run leaves the program stale",
          "[formulas][edits]") {
    EditModel model;
    model.formulas.add_formula("QI1", "a * T1");
    model.formulas.compile_formulas();

    // GL(1,5) is not a coupling of the model.
    model.formulas.add_formula("GL(1,5)", "1.0");
    REQUIRE_FALSE(model.formulas.is_compiled_current());
    REQUIRE(model.formulas.remove_formula("GL(1,5)"));
    REQUIRE_FALSE(model.formulas.is_compiled_current());
    model.formulas.apply_formulas();
    REQUIRE(model.formulas.is_compiled_current());
    REQUIRE(model.nodes().get_qi(1) == Catch::Approx(0.3 * 257.25));
}

TEST_CASE("formula edits: a new parameter leaves the program stale",
          "[formulas][edits]") {
    EditModel model;
    model.formulas.add_formula("QI1", "a * T1");
    model.formulas.compile_formulas();
    model.parameters->add_parameter("c", 1.0);
    REQUIRE_FALSE(model.formulas.is_compiled_current());
    model.formulas.add_formula("QI2", "c");
    REQUIRE_FALSE(model.formulas.is_compiled_current());
    model.formulas.apply_formulas();
    REQUIRE(model.nodes().get_qi(2) == Catch::Approx(1.0));
}

TEST_CASE("formula edits: a change while the program runs is not an edit",
          "[formulas][edits]") {
    EditModel model;
    bool added = false;
    model.formulas.add_callable_formula("QI1", [&model, &added] {
        if (!added) {
            added = true;
            model.formulas.add_formula("QI2", "5.0");
        }
        return 1.0;
    });
    model.formulas.compile_formulas();
    model.formulas.apply_formulas();
    REQUIRE(added);
    REQUIRE_FALSE(model.formulas.is_compiled_current());
    model.formulas.apply_formulas();
    REQUIRE(model.nodes().get_qi(2) == Catch::Approx(5.0));
}

TEST_CASE("formula edits: the first formula appended warns once",
          "[formulas][edits]") {
    EditModel model;
    pycanha::clear_log_records();
    // Before the compile, an add is no edit.
    model.formulas.add_formula("QI1", "a * T1");
    model.formulas.add_formula("QI5", "b");
    model.formulas.compile_formulas();
    REQUIRE(append_warnings().empty());

    // A removal keeps its compiled speed: no warning.
    REQUIRE(model.formulas.remove_formula("QI5"));
    REQUIRE(append_warnings().empty());

    model.formulas.add_formula("QI2", "2 * a");
    model.formulas.add_formula("QI3", "3 * a");
    const auto warnings = append_warnings();
    REQUIRE(warnings.size() == 1U);
    REQUIRE(warnings.front().contains("QI2"));
    REQUIRE(warnings.front().contains("initialize()"));
}

TEST_CASE("formula edits: each full compile allows one more warning",
          "[formulas][edits]") {
    EditModel model;
    model.formulas.add_formula("QI1", "a * T1");
    model.formulas.compile_formulas();
    pycanha::clear_log_records();
    model.formulas.add_formula("QI2", "2 * a");
    REQUIRE(append_warnings().size() == 1U);

    // The edited program is laid out anew.
    model.formulas.compile_formulas();
    model.formulas.add_formula("QI3", "3 * a");
    model.formulas.add_formula("QI4", "4 * a");
    REQUIRE(append_warnings().size() == 2U);
    REQUIRE(append_warnings().back().contains("QI3"));
}
