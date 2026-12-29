#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <iterator>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

using pycanha::CouplingBlock;
using pycanha::CouplingMatrices;
using pycanha::CouplingMerge;
using pycanha::Entity;
using pycanha::Formulas;
using pycanha::GeneratedFormula;
using pycanha::Node;
using pycanha::NodeNum;
using pycanha::Nodes;
using pycanha::Origin;
using pycanha::ThermalMathematicalModel;
using pycanha::ThermalNetwork;
using pycanha::detail::has_formula_mark;

namespace {

constexpr int node_count = 6;

// Nodes 1..6 and the builder's couplings GL(i, i+1), in a model, whose
// network writes reach its formulas.
struct MarkModel {
    std::shared_ptr<ThermalMathematicalModel> tmm =
        std::make_shared<ThermalMathematicalModel>("marks");

    [[nodiscard]] ThermalNetwork& network() const { return tmm->network(); }
    [[nodiscard]] Formulas& formulas() const { return tmm->formulas(); }

    MarkModel() {
        for (int number = 1; number <= node_count; ++number) {
            Node node(number);
            node.set_T(300.0 + number);
            network().add_node(node);
        }
        std::vector<NodeNum> first;
        std::vector<NodeNum> second;
        for (int number = 1; number < node_count; ++number) {
            first.push_back(number);
            second.push_back(number + 1);
        }
        add_couplings(first, second, Origin::conduction_builder);
        tmm->parameters().add_parameter("a", 0.5);
    }

    void add_couplings(const std::vector<NodeNum>& first,
                       const std::vector<NodeNum>& second,
                       Origin source) const {
        const std::vector<double> values(first.size(), 0.25);
        static_cast<void>(network().conductive_couplings().add_couplings(
            std::span<const NodeNum>(first), std::span<const NodeNum>(second),
            values, CouplingMerge::OVERWRITE, source));
    }

    void generate(const std::vector<Entity>& targets,
                  Origin origin = Origin::conduction_builder) const {
        std::vector<GeneratedFormula> generated;
        generated.reserve(targets.size());
        std::ranges::transform(targets, std::back_inserter(generated),
                               [](const Entity& target) {
                                   return GeneratedFormula{
                                       .target = target, .expression = "a * 2"};
                               });
        const auto report =
            formulas().add_generated_formulas(origin, generated);
        REQUIRE(report.added + report.replaced == targets.size());
    }

    [[nodiscard]] Entity gl(int first, int second) const {
        return Entity::gl(network(), first, second);
    }
    [[nodiscard]] Entity qr(int node) const {
        return Entity::qr(network(), node);
    }
    [[nodiscard]] Nodes& nodes() const { return network().nodes(); }

    // How many conductive couplings carry the formula mark.
    [[nodiscard]] std::size_t marked_couplings() const {
        const auto& matrices = network().conductive_matrices();
        const std::array blocks{CouplingBlock::dd, CouplingBlock::db,
                                CouplingBlock::bb};
        return std::accumulate(
            blocks.begin(), blocks.end(), std::size_t{0U},
            [&matrices](std::size_t marked, CouplingBlock block) {
                return marked + static_cast<std::size_t>(std::ranges::count_if(
                                    matrices.sources(block).laid_out(),
                                    [](Origin stored) {
                                        return has_formula_mark(stored);
                                    }));
            });
    }
};

}  // namespace

TEST_CASE("formula marks: a compile marks the targets, edits follow them",
          "[formulas][marks]") {
    const MarkModel model;
    model.generate({model.gl(1, 2), model.gl(3, 4)});
    REQUIRE(model.marked_couplings() == 0U);
    model.formulas().compile_formulas();
    REQUIRE(model.marked_couplings() == 2U);
    // The marks never show in a source.
    REQUIRE(model.network().conductive_couplings().source(1, 2) ==
            Origin::conduction_builder);

    model.network().conductive_couplings().set_coupling_value(1, 2, 0.5);
    REQUIRE(model.marked_couplings() == 1U);
    REQUIRE(model.formulas().size() == 1U);
    // A removed formula leaves its mark, which costs the next value write
    // one lookup, and that write drops it.
    REQUIRE(model.formulas().remove_formula(model.gl(3, 4)));
    REQUIRE(model.marked_couplings() == 1U);
    model.network().conductive_couplings().set_coupling_value(3, 4, 0.5);
    REQUIRE(model.marked_couplings() == 0U);
    model.generate({model.gl(5, 6)});
    REQUIRE(model.formulas().is_compiled_current());
    REQUIRE(model.marked_couplings() == 1U);
}

TEST_CASE("formula marks: a user write removes the formula it meets",
          "[formulas][marks]") {
    const MarkModel model;
    model.generate({model.qr(1), model.qr(2), model.qr(3)});
    model.formulas().compile_formulas();

    static_cast<void>(model.nodes().set_qr(4, 1.0));
    REQUIRE(model.formulas().size() == 3U);
    static_cast<void>(model.nodes().set_qr(2, 1.0));
    REQUIRE(model.formulas().size() == 2U);
    REQUIRE_FALSE(model.formulas().contains(model.qr(2)));
    static_cast<void>(model.nodes().set_qr(2, 2.0));
    REQUIRE(model.formulas().size() == 2U);
    model.formulas().apply_formulas();
    REQUIRE(model.nodes().get_qr(2) == 2.0);
    REQUIRE(model.nodes().get_qr(1) == Catch::Approx(1.0));
}

TEST_CASE("formula marks: a formula added without its mark still goes",
          "[formulas][marks]") {
    const MarkModel model;
    model.generate({model.qr(1), model.qr(2)});
    model.formulas().compile_formulas();
    // A move is not an edit: the formula added next is not compiled, so it
    // has no mark.
    REQUIRE(model.formulas().move_formula_to_end(model.qr(1)));
    model.generate({model.qr(5)});
    REQUIRE_FALSE(model.formulas().is_compiled_current());

    static_cast<void>(model.nodes().set_qr(5, 1.0));
    REQUIRE_FALSE(model.formulas().contains(model.qr(5)));
}

TEST_CASE("formula marks: a coupling made after its formula",
          "[formulas][marks]") {
    const MarkModel model;
    model.generate({model.gl(1, 2)});
    model.formulas().compile_formulas();
    // GL(1,6) is not a coupling yet: the formula cannot be compiled in.
    model.generate({model.gl(1, 6)});
    model.add_couplings({1}, {6}, Origin::conduction_builder);

    model.network().conductive_couplings().set_coupling_value(1, 6, 0.5);
    REQUIRE_FALSE(model.formulas().contains(model.gl(1, 6)));
    REQUIRE(model.formulas().contains(model.gl(1, 2)));
}

TEST_CASE("formula marks: a node added after a compile", "[formulas][marks]") {
    const MarkModel model;
    model.generate({model.qr(1)});
    model.formulas().compile_formulas();
    Node node(7);
    node.set_T(290.0);
    model.network().add_node(node);
    model.generate({model.qr(7)});

    static_cast<void>(model.nodes().set_qr(7, 1.0));
    REQUIRE_FALSE(model.formulas().contains(model.qr(7)));
    static_cast<void>(model.nodes().set_qr(1, 1.0));
    REQUIRE(model.formulas().size() == 0U);
}

TEST_CASE("formula marks: a file value keeps the mark of a file formula",
          "[formulas][marks]") {
    const MarkModel model;
    model.generate({model.gl(2, 3)}, Origin::esatan_tmm_reader);
    model.generate({model.gl(4, 5)});
    model.formulas().compile_formulas();
    REQUIRE(model.marked_couplings() == 2U);

    const std::vector<NodeNum> first{2, 4};
    const std::vector<NodeNum> second{3, 5};
    const std::vector<double> values{0.75, 0.75};
    const auto report = model.network().conductive_couplings().set_values(
        first, second, values, Origin::esatan_tmm_reader);
    REQUIRE(report.accepted == 2U);
    // The builder's formula goes, the file's stays with its mark.
    REQUIRE(model.formulas().size() == 1U);
    REQUIRE(model.formulas().contains(model.gl(2, 3)));
    REQUIRE(model.marked_couplings() == 1U);

    model.network().conductive_couplings().set_coupling_value(2, 3, 0.5);
    REQUIRE(model.formulas().size() == 0U);
    REQUIRE(model.marked_couplings() == 0U);
}

TEST_CASE("formula marks: a user bulk call removes the formulas it meets",
          "[formulas][marks]") {
    const MarkModel model;
    model.generate({model.gl(1, 2), model.gl(3, 4)});
    model.formulas().compile_formulas();
    model.add_couplings({1, 2}, {2, 3}, Origin::user);
    REQUIRE_FALSE(model.formulas().contains(model.gl(1, 2)));
    REQUIRE(model.formulas().contains(model.gl(3, 4)));
    REQUIRE(model.marked_couplings() == 1U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("formula edits: a value on a one-way coupling removes its formula",
          "[formulas][one_way]") {
    const MarkModel model;
    auto& one_way = model.network().one_way_couplings();
    for (const auto& [upstream, downstream] :
         std::array{std::pair{1, 2}, std::pair{2, 1}, std::pair{5, 4},
                    std::pair{3, 6}, std::pair{6, 3}}) {
        one_way.add_coupling(upstream, downstream, 0.25);
    }
    const auto gf = [&model](int upstream, int downstream) {
        return Entity::gf(model.network(), upstream, downstream);
    };
    model.generate({gf(1, 2), gf(2, 1), gf(5, 4)});
    model.generate({gf(3, 6), gf(6, 3)}, Origin::esatan_tmm_reader);
    model.formulas().apply_formulas();
    REQUIRE(one_way.get_coupling_value(2, 1) == Catch::Approx(1.0));

    // Of the two directions, the one that was written.
    one_way.set_coupling_value(2, 1, 0.75);
    REQUIRE_FALSE(model.formulas().contains(gf(2, 1)));
    REQUIRE(model.formulas().contains(gf(1, 2)));
    one_way.add_coupling(3, 6, 0.75);
    REQUIRE_FALSE(model.formulas().contains(gf(3, 6)));
    REQUIRE(model.formulas().contains(gf(6, 3)));
    const std::array<NodeNum, 2> upstream{1, 5};
    const std::array<NodeNum, 2> downstream{2, 4};
    const std::array<double, 2> values{0.5, 0.6};
    REQUIRE(one_way.add_couplings(upstream, downstream, values).accepted == 2U);
    REQUIRE(model.formulas().size() == 1U);

    model.formulas().apply_formulas();
    REQUIRE(one_way.get_coupling_value(2, 1) == 0.75);
    REQUIRE(one_way.get_coupling_value(3, 6) == 0.75);
    REQUIRE(one_way.get_coupling_value(1, 2) == 0.5);
    REQUIRE(one_way.get_coupling_value(5, 4) == 0.6);
    REQUIRE(one_way.get_coupling_value(6, 3) == Catch::Approx(1.0));

    SECTION("inside a solve the formula stays") {
        one_way.enter_solve();
        one_way.set_coupling_value(6, 3, 2.0);
        one_way.leave_solve();
        REQUIRE(model.formulas().contains(gf(6, 3)));
    }

    SECTION("a user formula stays") {
        model.formulas().add_formula(gf(1, 2), "a * 4");
        one_way.set_coupling_value(1, 2, 0.1);
        REQUIRE(model.formulas().contains(gf(1, 2)));
    }
}

TEST_CASE("formula marks: a user formula stays under a user value",
          "[formulas][marks]") {
    const MarkModel model;
    model.formulas().add_formula(model.qr(3), "a * 4");
    model.generate({model.qr(1)});
    model.formulas().compile_formulas();

    static_cast<void>(model.nodes().set_qr(3, 1.0));
    REQUIRE(model.formulas().contains(model.qr(3)));
    model.formulas().apply_formulas();
    REQUIRE(model.nodes().get_qr(3) == Catch::Approx(2.0));
}

TEST_CASE("formula edits: a formula a value removed leaves no trace",
          "[formulas][marks]") {
    const MarkModel model;
    model.generate({model.qr(1), model.qr(2)});
    model.formulas().compile_formulas();
    static_cast<void>(model.nodes().set_qr(2, 1.0));

    REQUIRE(model.formulas().size() == 1U);
    REQUIRE_FALSE(model.formulas().contains(model.qr(2)));
    REQUIRE(model.formulas().find(model.qr(2)) == nullptr);
    REQUIRE_FALSE(model.formulas().remove_formula(model.qr(2)));
    REQUIRE_FALSE(model.formulas().move_formula_to_end(model.qr(2)));

    // The target takes a new formula, of the user or of a generator.
    model.formulas().add_formula(model.qr(2), "a * 6");
    REQUIRE(model.formulas().size() == 2U);
    model.formulas().apply_formulas();
    REQUIRE(model.nodes().get_qr(2) == Catch::Approx(3.0));
    REQUIRE(model.formulas().remove_formula(model.qr(2)));

    static_cast<void>(model.nodes().set_qr(1, 1.0));
    REQUIRE(model.formulas().size() == 0U);
    model.formulas().compile_formulas();
    REQUIRE(model.formulas().size() == 0U);
    // The user values keep the generator off nodes 1 and 2.
    model.generate({model.qr(3), model.qr(4)});
    REQUIRE(model.formulas().size() == 2U);
}

TEST_CASE("formula marks: a copy leaves its empty coupling blocks unsized",
          "[formulas][marks]") {
    // A new model forgets the marks of its formulas without sizing a
    // coupling block to the nodes: sized to 1e7 nodes, an empty block holds
    // 40 MB.
    const MarkModel model;
    const auto rows = [](const ThermalMathematicalModel& tmm, bool radiative) {
        const ThermalNetwork& network = tmm.network();
        const CouplingMatrices& matrices =
            radiative ? network.radiative_couplings().matrices()
                      : network.conductive_couplings().matrices();
        return matrices.sparse_dd().rows();
    };
    REQUIRE(rows(*model.tmm, /*radiative=*/true) == 0);

    const auto copied = model.tmm->copy();
    REQUIRE(rows(*copied, /*radiative=*/true) == 0);
    // The conductive blocks, which hold couplings, keep their size.
    REQUIRE(rows(*copied, /*radiative=*/false) == node_count);
}
