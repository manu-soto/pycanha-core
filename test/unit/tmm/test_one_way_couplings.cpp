#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace {

using pycanha::CouplingMerge;
using pycanha::Entity;
using pycanha::EntityType;
using pycanha::Index;
using pycanha::Node;
using pycanha::NodeNum;
using pycanha::OneWayCouplings;
using pycanha::ThermalMathematicalModel;

// Diffusive nodes 10, 20 and 40, boundary node 30.
std::shared_ptr<ThermalMathematicalModel> make_model() {
    auto model = std::make_shared<ThermalMathematicalModel>("one-way");
    for (const int num : {10, 20, 40}) {
        Node node(num);
        node.set_T(300.0 + num);
        model->add_node(node);
    }
    Node boundary(30);
    boundary.set_type(pycanha::BOUNDARY_NODE);
    boundary.set_T(250.0);
    model->add_node(boundary);
    return model;
}

// The value at (row, col) of a matrix, 0 when it is not stored.
double stored(const pycanha::OneWayMatrices::SparseRowMatrix& matrix, Index row,
              Index col) {
    return matrix.coeff(row, col);
}

}  // namespace

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

TEST_CASE("One-way couplings keep the direction of their pair",
          "[tmm][one_way]") {
    auto model = make_model();
    OneWayCouplings& one_way = model->one_way_couplings();

    model->add_one_way_coupling(20, 10, 0.5);
    model->add_one_way_coupling(10, 20, 0.25);
    REQUIRE(one_way.get_num_couplings() == 2);
    REQUIRE(one_way.get_coupling_value(20, 10) == 0.5);
    REQUIRE(one_way.get_coupling_value(10, 20) == 0.25);
    REQUIRE(one_way.coupling_exists(20, 10));
    REQUIRE_FALSE(one_way.coupling_exists(10, 40));
    REQUIRE(one_way.get_coupling_value(10, 40) == 0.0);
    REQUIRE(std::isnan(one_way.get_coupling_value(10, 99)));
    // Neither is a conductive coupling.
    REQUIRE(model->conductive_couplings().get_coupling_value(10, 20) == 0.0);

    // add_coupling overwrites, add_sum_coupling adds parallel flows.
    model->add_one_way_coupling(20, 10, 0.7);
    one_way.add_sum_coupling(20, 10, 0.1);
    REQUIRE(one_way.get_coupling_value(20, 10) == Catch::Approx(0.8));
    REQUIRE(one_way.get_coupling_value(10, 20) == 0.25);

    // set_coupling_value changes an existing coupling only.
    one_way.set_coupling_value(10, 20, 0.3);
    one_way.set_coupling_value(40, 10, 0.3);
    REQUIRE(one_way.get_coupling_value(10, 20) == 0.3);
    REQUIRE_FALSE(one_way.coupling_exists(40, 10));

    // Refused as the conductive couplings refuse them.
    model->add_one_way_coupling(10, 10, 1.0);
    model->add_one_way_coupling(40, 10, -1.0);
    model->add_one_way_coupling(40, 99, 1.0);
    REQUIRE(one_way.get_num_couplings() == 2);

    const auto arrays = one_way.to_arrays();
    REQUIRE(arrays.values.size() == 2U);
    for (std::size_t k = 0; k < arrays.values.size(); ++k) {
        REQUIRE(arrays.values[k] ==
                one_way.get_coupling_value(arrays.upstream[k],
                                           arrays.downstream[k]));
    }
}

TEST_CASE("Bulk one-way insertion splits the directions and merges in order",
          "[tmm][one_way][bulk]") {
    auto model = make_model();
    const std::array<NodeNum, 5> upstream{10, 20, 30, 10, 20};
    const std::array<NodeNum, 5> downstream{20, 10, 40, 20, 20};
    const std::array<double, 5> values{1.0, 2.0, 3.0, 4.0, 5.0};
    const auto report = model->add_one_way_couplings(
        upstream, downstream, values, CouplingMerge::SUM);
    // The last entry joins a node with itself.
    REQUIRE(report.accepted == 4U);
    REQUIRE(report.merged == 1U);
    REQUIRE(report.rejected == 1U);
    OneWayCouplings& one_way = model->one_way_couplings();
    REQUIRE(one_way.get_coupling_value(10, 20) == 5.0);
    REQUIRE(one_way.get_coupling_value(20, 10) == 2.0);
    REQUIRE(one_way.get_coupling_value(30, 40) == 3.0);
    REQUIRE(one_way.get_coupling_value(40, 30) == 0.0);
}

TEST_CASE("One-way couplings follow node changes and bump their version",
          "[tmm][one_way][structure_version]") {
    auto model = make_model();
    OneWayCouplings& one_way = model->one_way_couplings();
    auto version = model->structure_versions();
    model->add_one_way_coupling(30, 20, 1.0);
    model->add_one_way_coupling(20, 10, 2.0);
    model->add_one_way_coupling(40, 30, 3.0);
    REQUIRE(model->structure_versions().one_way > version.one_way);
    REQUIRE(model->structure_versions().conductive == version.conductive);

    // A new value leaves the structure as it is.
    version = model->structure_versions();
    one_way.set_coupling_value(20, 10, 2.5);
    REQUIRE(model->structure_versions() == version);

    // A node inserted in the middle of its block moves the couplings.
    Node inserted(15);
    model->add_node(inserted);
    REQUIRE(model->structure_versions().one_way > version.one_way);
    REQUIRE(one_way.get_coupling_value(30, 20) == 1.0);
    REQUIRE(one_way.get_coupling_value(20, 10) == 2.5);
    REQUIRE(one_way.get_coupling_value(40, 30) == 3.0);

    // A node that becomes a boundary node keeps its couplings.
    REQUIRE(model->nodes().set_type(20, 'B'));
    REQUIRE(one_way.get_coupling_value(30, 20) == 1.0);
    REQUIRE(one_way.get_coupling_value(20, 10) == 2.5);

    // A removed node takes its couplings with it.
    model->network().remove_node(10);
    REQUIRE_FALSE(one_way.coupling_exists(20, 10));
    REQUIRE(one_way.get_num_couplings() == 2);
}

TEST_CASE("One-way couplings keep their direction in another numbering",
          "[tmm][one_way]") {
    ThermalMathematicalModel model("renumbered");
    const auto first = model.add_submodel("first");
    const auto second = model.add_submodel("second");
    const auto add = [&model](int number, double temperature, bool boundary,
                              pycanha::SubmodelId submodel) {
        Node node(number);
        node.set_T(temperature);
        if (boundary) {
            node.set_type(pycanha::BOUNDARY_NODE);
        }
        model.add_node(node, submodel);
    };
    add(5, 300.0, false, first);
    add(7, 320.0, true, first);
    add(3, 350.0, false, second);
    add(4, 360.0, false, second);

    // first:5 -> second:3 both ways, first:7 -> second:4, second:3 -> 4.
    const std::vector<pycanha::SubmodelId> both{first, second};
    const auto mapping = model.flatten(both, std::vector<NodeNum>{10, 20});
    model.add_one_way_coupling(15, 23, 2.0);
    model.add_one_way_coupling(23, 15, 5.0);
    model.add_one_way_coupling(17, 24, 3.0);
    model.add_one_way_coupling(23, 24, 1.0);
    // A formula may write a value that adding refuses.
    *model.one_way_couplings().get_coupling_value_ref(23, 24) = -4.0;
    model.unflatten(mapping);

    // The nodes of `second` now come before those of `first`.
    model.flatten(both, std::vector<NodeNum>{100, 0});
    auto& one_way = model.one_way_couplings();
    REQUIRE(one_way.get_num_couplings() == 4);
    REQUIRE(one_way.get_coupling_value(105, 3) == 2.0);
    REQUIRE(one_way.get_coupling_value(3, 105) == 5.0);
    REQUIRE(one_way.get_coupling_value(107, 4) == 3.0);
    REQUIRE_FALSE(one_way.coupling_exists(4, 107));
    REQUIRE(one_way.get_coupling_value(3, 4) == -4.0);

    // Into nodes 3, 4 and 105, from them and from the boundary node.
    const auto matrices = one_way.solver_matrices();
    REQUIRE(stored(matrices.domain, 0, 2) == 2.0);
    REQUIRE(stored(matrices.domain, 2, 0) == 5.0);
    REQUIRE(stored(matrices.domain, 1, 0) == -4.0);
    REQUIRE(stored(matrices.boundary, 1, 0) == 3.0);
}

TEST_CASE("The solver matrices hold the couplings into diffusive nodes",
          "[tmm][one_way]") {
    auto model = make_model();
    OneWayCouplings& one_way = model->one_way_couplings();
    model->add_one_way_coupling(10, 40, 1.0);  // diffusive into diffusive
    model->add_one_way_coupling(40, 20, 2.0);  // the other way round
    model->add_one_way_coupling(30, 10, 3.0);  // boundary into diffusive
    model->add_one_way_coupling(20, 30, 4.0);  // into a boundary node
    REQUIRE(one_way.get_num_diffusive_couplings() == 4);

    // Internal order: 10, 20, 40, then 30.
    auto matrices = one_way.solver_matrices();
    REQUIRE(matrices.domain.rows() == 3);
    REQUIRE(matrices.domain.cols() == 3);
    REQUIRE(matrices.boundary.rows() == 3);
    REQUIRE(matrices.boundary.cols() == 1);
    REQUIRE(matrices.domain.nonZeros() == 2);
    REQUIRE(matrices.boundary.nonZeros() == 1);
    REQUIRE(stored(matrices.domain, 2, 0) == 1.0);
    REQUIRE(stored(matrices.domain, 1, 2) == 2.0);
    REQUIRE(stored(matrices.boundary, 0, 0) == 3.0);

    // refresh() reads the values the model holds now.
    one_way.set_coupling_value(10, 40, 1.5);
    one_way.set_coupling_value(30, 10, 3.5);
    matrices.refresh();
    REQUIRE(stored(matrices.domain, 2, 0) == 1.5);
    REQUIRE(stored(matrices.boundary, 0, 0) == 3.5);
}

TEST_CASE("Heat carried by a one-way coupling is advected, not conducted",
          "[tmm][one_way]") {
    auto model = make_model();
    model->add_one_way_coupling(20, 10, 0.5);
    // T20 = 320 K, T10 = 310 K.
    REQUIRE(model->flow_one_way(20, 10) == Catch::Approx(0.5 * 10.0));
    REQUIRE(model->flow_one_way(10, 20) == 0.0);
    REQUIRE(model->flow_conductive(20, 10) == 0.0);
    REQUIRE(std::isnan(model->flow_one_way(20, 99)));
}

TEST_CASE("The GF entity keeps the order of its nodes", "[tmm][one_way]") {
    auto model = make_model();
    model->add_one_way_coupling(20, 10, 0.5);
    model->add_one_way_coupling(10, 20, 0.25);

    const Entity forward = model->entity("GF(20,10)");
    REQUIRE(forward.type() == EntityType::gf);
    REQUIRE(forward.node_1() == 20);
    REQUIRE(forward.node_2() == 10);
    REQUIRE(forward.exists());
    REQUIRE(forward.get_value() == 0.5);
    REQUIRE(forward.string_representation() == "GF(20,10)");
    REQUIRE(model->entities().one_way_coupling(10, 20).get_value() == 0.25);
    REQUIRE_FALSE(model->entity("GF(40,10)").exists());

    // GL keeps normalising its pair.
    REQUIRE(model->entity("GL(20,10)").node_1() == 10);

    REQUIRE(forward.set_value(0.75));
    REQUIRE(model->one_way_couplings().get_coupling_value(20, 10) == 0.75);
    REQUIRE(model->one_way_couplings().get_coupling_value(10, 20) == 0.25);
    REQUIRE_FALSE(model->entity("GF(40,10)").set_value(1.0));

    const auto symbol = Entity::from_internal_symbol(
        model->network(), forward.internal_symbol_name());
    REQUIRE(symbol.has_value());
    if (symbol.has_value()) {
        REQUIRE(*symbol == forward);
    }
}

TEST_CASE("Formulas write and read one-way couplings", "[tmm][one_way]") {
    auto model = make_model();
    model->add_one_way_coupling(20, 10, 0.5);
    model->add_one_way_coupling(10, 20, 0.25);
    model->add_one_way_coupling(40, 30, 0.1);
    model->parameters().add_parameter("FLOW", 2.0);

    // Both pairs have a formula: the targets are told apart by their order.
    model->formulas().add_formula("GF(20,10)", "FLOW * 0.5");
    model->formulas().add_formula("GF(10,20)", "FLOW * 0.125");
    // Reads the pair as written, not the reversed one.
    model->formulas().add_formula("QI40", "10 * GF(40,30) + T20");
    model->formulas().apply_formulas();

    REQUIRE(model->one_way_couplings().get_coupling_value(20, 10) == 1.0);
    REQUIRE(model->one_way_couplings().get_coupling_value(10, 20) == 0.25);
    REQUIRE(model->nodes().get_qi(40) == Catch::Approx(1.0 + 320.0));
}

// NOLINTEND(readability-function-cognitive-complexity)
