#include <spdlog/common.h>

#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/utils/logger.hpp"

using pycanha::BulkReport;
using pycanha::CouplingMerge;
using pycanha::Index;
using pycanha::NodeAttribute;
using pycanha::NodeNum;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

// A model with nodes 1, 2, 3 in ROOT and in the submodels "panel" and
// "radiator"; node 3 of each is a boundary node. Node n of ROOT is at
// n K, of panel at 10 + n K, of radiator at 20 + n K.
struct Fixture {
    ThermalMathematicalModel tmm{"api"};
    SubmodelId panel{tmm.add_submodel("panel")};
    SubmodelId radiator{tmm.add_submodel("radiator")};

    Fixture() {
        for (const NodeNum number : {NodeNum{1}, NodeNum{2}, NodeNum{3}}) {
            const char type = number == 3 ? 'B' : 'D';
            const auto value = static_cast<double>(number);
            add(number, value, type, ROOT_SUBMODEL);
            add(number, 10.0 + value, type, panel);
            add(number, 20.0 + value, type, radiator);
        }
    }

    void add(NodeNum number, double temperature, char type,
             SubmodelId submodel) {
        pycanha::Node node(number);
        node.set_T(temperature);
        node.set_type(type);
        if (submodel == ROOT_SUBMODEL) {
            tmm.add_node(node);
        } else {
            tmm.add_node(node, submodel);
        }
    }
};

// The warnings of a call, as texts.
template <typename Call>
std::vector<std::string> warnings_of(Call call) {
    static_cast<void>(pycanha::drain_log_records());
    call();
    const auto log = pycanha::drain_log_records();
    std::vector<std::string> warnings;
    for (const auto& record : log.records) {
        if (record.level >= spdlog::level::warn) {
            warnings.push_back(record.message);
        }
    }
    return warnings;
}

}  // namespace

TEST_CASE("submodel api: one warning names the missing node", "[submodels]") {
    using Texts = std::vector<std::string>;
    Fixture model;
    auto& nodes = model.tmm.nodes();
    const SubmodelId panel = model.panel;
    REQUIRE(warnings_of([&] { nodes.get_T(9); }) ==
            Texts{"Get error: node 9 does not exist"});
    REQUIRE(warnings_of([&] { nodes.set_T(9, 1.0, panel); }) ==
            Texts{"Set error: node panel:9 does not exist"});
    REQUIRE(warnings_of([&] { nodes.remove_node(9, panel); }) ==
            Texts{"Remove error: node panel:9 does not exist"});
    REQUIRE(warnings_of([&] {
                static_cast<void>(nodes.get_node_num_sm_from_idx(99));
            }) == Texts{"No node has the internal index 99"});
    REQUIRE(warnings_of([&] {
                static_cast<void>(
                    model.tmm.conductive_couplings().get_coupling_value(
                        1, 9, panel, panel));
            }) == Texts{"Coupling error: node panel:9 does not exist"});
}

TEST_CASE("submodel api: one coupling per call", "[submodels]") {
    Fixture model;
    auto& couplings = model.tmm.conductive_couplings();
    const SubmodelId panel = model.panel;
    const SubmodelId radiator = model.radiator;

    couplings.add_coupling(1, 2, 0.5);
    couplings.add_coupling(1, 2, 1.5, panel, panel);
    couplings.add_coupling(1, 1, 2.5, panel, radiator);
    couplings.add_coupling(2, 3, 3.5, ROOT_SUBMODEL, radiator);

    // Same numbers, different nodes, different couplings.
    REQUIRE(couplings.get_coupling_value(1, 2) == 0.5);
    REQUIRE(couplings.get_coupling_value(1, 2, panel, panel) == 1.5);
    REQUIRE(couplings.get_coupling_value(2, 1, panel, panel) == 1.5);
    REQUIRE(couplings.get_coupling_value(1, 1, panel, radiator) == 2.5);
    REQUIRE(couplings.get_coupling_value(1, 1, radiator, panel) == 2.5);
    REQUIRE(couplings.get_coupling_value(3, 2, radiator, ROOT_SUBMODEL) == 3.5);
    REQUIRE(couplings.get_coupling_value(1, 2, radiator, panel) == 0.0);
    // A node coupled to itself, an unknown node and an unknown submodel.
    REQUIRE(std::isnan(couplings.get_coupling_value(1, 1, panel, panel)));
    REQUIRE(std::isnan(couplings.get_coupling_value(1, 9, panel, panel)));
    const auto unknown = static_cast<SubmodelId>(std::uint16_t{77});
    REQUIRE(std::isnan(couplings.get_coupling_value(1, 2, panel, unknown)));

    couplings.set_coupling_value(1, 2, 4.0, panel, panel);
    REQUIRE(couplings.get_coupling_value(1, 2, panel, panel) == 4.0);
    REQUIRE(couplings.get_coupling_value(1, 2) == 0.5);

    double* value = couplings.get_coupling_value_ref(1, 1, radiator, panel);
    REQUIRE(value != nullptr);
    *value = 6.0;
    REQUIRE(couplings.get_coupling_value(1, 1, panel, radiator) == 6.0);
    REQUIRE(couplings.get_coupling_value_ref(2, 2, radiator, panel) == nullptr);

    auto& radiative = model.tmm.radiative_couplings();
    radiative.add_coupling(2, 2, 1.0, panel, radiator);
    radiative.add_coupling(2, 2, 3.0, radiator, panel);
    REQUIRE(radiative.get_coupling_value(2, 2, panel, radiator) == 3.0);
    REQUIRE(radiative.get_coupling_value(2, 2, ROOT_SUBMODEL, panel) == 0.0);

    // The general container: sum, overwrite, new, existence, address.
    pycanha::Couplings sum_couplings(model.tmm.nodes_ptr());
    sum_couplings.add_sum_coupling(1, 2, 1.0, panel, radiator);
    sum_couplings.add_sum_coupling(2, 1, 2.0, radiator, panel);
    REQUIRE(sum_couplings.get_coupling_value(1, 2, panel, radiator) == 3.0);
    sum_couplings.add_ovw_coupling(1, 2, 5.0, panel, radiator);
    REQUIRE(sum_couplings.get_coupling_value(1, 2, panel, radiator) == 5.0);
    sum_couplings.add_new_coupling(1, 2, 7.0, panel, radiator);
    REQUIRE(sum_couplings.get_coupling_value(1, 2, panel, radiator) == 5.0);
    REQUIRE(sum_couplings.coupling_exists(2, 1, radiator, panel));
    REQUIRE_FALSE(sum_couplings.coupling_exists(1, 2));
    REQUIRE(sum_couplings.get_coupling_value_address(1, 2, panel, radiator) !=
            0U);
    REQUIRE(sum_couplings.get_coupling_value_address(1, 2, panel, panel) == 0U);
}

TEST_CASE("submodel api: bulk couplings with one or many submodels",
          "[submodels]") {
    Fixture model;
    auto& couplings = model.tmm.conductive_couplings();
    const SubmodelId panel = model.panel;
    const SubmodelId radiator = model.radiator;

    const std::vector<NodeNum> first{1, 2, 1};
    const std::vector<NodeNum> second{2, 3, 3};
    const std::vector<double> values{1.0, 2.0, 3.0};

    // One submodel per end.
    BulkReport report = model.tmm.add_conductive_couplings(
        first, second, values, CouplingMerge::OVERWRITE, panel, panel);
    REQUIRE(report.accepted == 3U);
    REQUIRE(couplings.get_coupling_value(2, 3, panel, panel) == 2.0);
    REQUIRE(couplings.get_coupling_value(2, 3) == 0.0);

    // One submodel per coupling and end; the 32-bit numbers too.
    const std::vector<SubmodelId> first_sm{ROOT_SUBMODEL, panel, radiator};
    const std::vector<SubmodelId> second_sm{radiator, radiator, ROOT_SUBMODEL};
    const std::vector<std::int32_t> first32{1, 2, 1};
    const std::vector<std::int32_t> second32{2, 3, 3};
    report =
        couplings.add_couplings(first32, second32, values,
                                CouplingMerge::OVERWRITE, first_sm, second_sm);
    REQUIRE(report.accepted == 3U);
    REQUIRE(couplings.get_coupling_value(1, 2, ROOT_SUBMODEL, radiator) == 1.0);
    REQUIRE(couplings.get_coupling_value(2, 3, panel, radiator) == 2.0);
    REQUIRE(couplings.get_coupling_value(3, 1, ROOT_SUBMODEL, radiator) == 3.0);

    // Merge modes act on the right couplings.
    report = couplings.add_couplings(first, second, values, CouplingMerge::SUM,
                                     panel, panel);
    REQUIRE(report.merged == 3U);
    REQUIRE(couplings.get_coupling_value(1, 3, panel, panel) == 6.0);

    // Bulk getters and setters.
    std::vector<double> read(3);
    report = couplings.get_values(first, second, read, first_sm, second_sm);
    REQUIRE(report.accepted == 3U);
    REQUIRE(read == values);
    const std::vector<double> doubled{2.0, 4.0, 6.0};
    report = couplings.set_values(first, second, doubled, panel, panel);
    REQUIRE(report.accepted == 3U);
    report = couplings.get_values(first, second, read, panel, panel);
    REQUIRE(report.accepted == 3U);
    REQUIRE(read == doubled);

    // Rejections: unknown submodel, length mismatch of the submodels.
    const auto unknown = static_cast<SubmodelId>(std::uint16_t{40});
    report = couplings.add_couplings(first, second, values,
                                     CouplingMerge::OVERWRITE, panel, unknown);
    REQUIRE(report.accepted == 0U);
    REQUIRE(report.rejected == 3U);
    REQUIRE(report.first_rejections.front() ==
            "(panel:1, #40:2): unknown node, same node twice, or negative or "
            "non-finite value");
    const std::vector<SubmodelId> short_sm{panel};
    report = couplings.add_couplings(
        first, second, values, CouplingMerge::OVERWRITE, short_sm, short_sm);
    REQUIRE(report.rejected == 3U);
    REQUIRE(report.accepted == 0U);
    report = couplings.set_values(first, second, values, short_sm, first_sm);
    REQUIRE(report.rejected == 3U);
    report = couplings.get_values(first, second, read, first_sm, short_sm);
    REQUIRE(report.rejected == 3U);

    // A missing coupling reads as NaN and names its nodes.
    const std::vector<NodeNum> one{1};
    const std::vector<NodeNum> two{2};
    std::vector<double> single(1);
    report = couplings.get_values(one, two, single, radiator, panel);
    REQUIRE(std::isnan(single.front()));
    REQUIRE(report.first_rejections.front() ==
            "(radiator:1, panel:2): no such coupling");
}

TEST_CASE("submodel api: arrays with submodels hold the couplings just added",
          "[submodels]") {
    ThermalMathematicalModel tmm("pending");
    tmm.add_node(1);
    tmm.add_node(2);
    const SubmodelId panel = tmm.add_submodel("panel");
    tmm.add_node(1, panel);
    pycanha::Couplings couplings(tmm.nodes_ptr());
    couplings.add_coupling(1, 2, 0.5);
    couplings.add_coupling(2, 1, 0.25, ROOT_SUBMODEL, panel);
    // Read first: nothing else has stored the couplings added one at a time.
    const auto arrays = couplings.to_arrays_sm();
    REQUIRE(arrays.values == std::vector<double>{0.5, 0.25});
    REQUIRE(arrays.submodel_2 == std::vector<SubmodelId>{ROOT_SUBMODEL, panel});
}

TEST_CASE("submodel api: arrays of node numbers are refused with submodels",
          "[submodels]") {
    ThermalMathematicalModel tmm("refuse");
    tmm.add_node(1);
    tmm.add_node(2);
    pycanha::Couplings couplings(tmm.nodes_ptr());
    couplings.add_coupling(1, 2, 0.5);
    // Without submodel nodes, both forms work and agree.
    const auto plain = couplings.to_arrays();
    REQUIRE(plain.node_1 == std::vector<NodeNum>{1});
    REQUIRE(couplings.to_arrays_sm().submodel_2 ==
            std::vector<SubmodelId>{ROOT_SUBMODEL});

    const SubmodelId panel = tmm.add_submodel("panel");
    tmm.add_node(1, panel);
    couplings.add_coupling(2, 1, 0.25, ROOT_SUBMODEL, panel);

    REQUIRE_THROWS_AS(tmm.nodes().node_numbers(), std::logic_error);
    REQUIRE_THROWS_AS(couplings.to_arrays(), std::logic_error);
    const auto arrays = couplings.to_arrays_sm();
    REQUIRE(arrays.node_1 == std::vector<NodeNum>{1, 2});
    REQUIRE(arrays.node_2 == std::vector<NodeNum>{2, 1});
    REQUIRE(arrays.values == std::vector<double>{0.5, 0.25});
    REQUIRE(arrays.submodel_1 ==
            std::vector<SubmodelId>{ROOT_SUBMODEL, ROOT_SUBMODEL});
    REQUIRE(arrays.submodel_2 == std::vector<SubmodelId>{ROOT_SUBMODEL, panel});

    // A scalar refuses only for a coupling with a submodel node.
    const auto root_coupling =
        couplings.get_coupling_from_coupling_idx(Index{0});
    REQUIRE(root_coupling.get_node_1() == 1);
    REQUIRE(root_coupling.get_node_2() == 2);
    REQUIRE_THROWS_AS(couplings.get_coupling_from_coupling_idx(Index{1}),
                      std::logic_error);
    const auto with_panel = couplings.get_coupling_sm_from_coupling_idx(1);
    REQUIRE(with_panel.has_value());
    const pycanha::CouplingSm coupling =
        with_panel.value_or(pycanha::CouplingSm{});
    REQUIRE(coupling.node_1 == 2);
    REQUIRE(coupling.node_2 == 1);
    REQUIRE(coupling.value == 0.25);
    REQUIRE(coupling.submodel_1 == ROOT_SUBMODEL);
    REQUIRE(coupling.submodel_2 == panel);
    REQUIRE_FALSE(couplings.get_coupling_sm_from_coupling_idx(5).has_value());

    // Removing the submodel lifts the refusal.
    tmm.remove_submodel(panel);
    REQUIRE(couplings.to_arrays().values == std::vector<double>{0.5});
}

TEST_CASE("submodel api: bulk node attributes and types", "[submodels]") {
    Fixture model;
    auto& nodes = model.tmm.nodes();
    const SubmodelId panel = model.panel;
    const SubmodelId radiator = model.radiator;

    const std::vector<NodeNum> numbers{1, 2};
    std::vector<double> read(2);
    BulkReport report =
        nodes.get_values(NodeAttribute::T, numbers, read, panel);
    REQUIRE(report.accepted == 2U);
    REQUIRE(read == std::vector<double>{11.0, 12.0});

    const std::vector<SubmodelId> per_node{radiator, ROOT_SUBMODEL};
    report = nodes.get_values(NodeAttribute::T, numbers, read, per_node);
    REQUIRE(report.accepted == 2U);
    REQUIRE(read == std::vector<double>{21.0, 2.0});

    const std::vector<double> loads{5.0, 6.0};
    report = nodes.set_values(NodeAttribute::QI, numbers, loads, per_node);
    REQUIRE(report.accepted == 2U);
    REQUIRE(nodes.get_qi(1, radiator) == 5.0);
    REQUIRE(nodes.get_qi(2) == 6.0);
    REQUIRE(nodes.get_qi(1) == 0.0);
    report = nodes.set_values(NodeAttribute::A, numbers, loads, panel);
    REQUIRE(report.accepted == 2U);
    REQUIRE(nodes.get_a(2, panel) == 6.0);
    REQUIRE(nodes.get_a(2) == 0.0);

    // Unknown nodes are named with their submodel.
    const std::vector<NodeNum> missing{9};
    std::vector<double> one(1);
    report = nodes.get_values(NodeAttribute::T, missing, one, panel);
    REQUIRE(report.first_rejections.front() == "node panel:9 does not exist");
    const std::vector<SubmodelId> short_sm{panel};
    report = nodes.set_values(NodeAttribute::T, numbers, loads, short_sm);
    REQUIRE(report.rejected == 2U);

    // Types: only the panel nodes move.
    const std::vector<NodeNum> retyped{1, 2};
    report = nodes.set_types(retyped, 'B', panel);
    REQUIRE(report.accepted == 2U);
    REQUIRE(nodes.get_type(1, panel) == 'B');
    REQUIRE(nodes.get_type(1) == 'D');
    REQUIRE(nodes.get_type(1, radiator) == 'D');
    REQUIRE(nodes.get_T(2, panel) == 12.0);
    const std::vector<SubmodelId> back{panel, radiator};
    report = nodes.set_types(retyped, 'B', back);
    REQUIRE(report.accepted == 2U);
    REQUIRE(nodes.get_type(2, radiator) == 'B');
    REQUIRE(nodes.get_type(1, radiator) == 'D');
    report = nodes.set_types(retyped, 'D', std::vector<SubmodelId>{panel});
    REQUIRE(report.rejected == 2U);

    REQUIRE(nodes.node_label(4, panel) == "panel:4");
    REQUIRE(nodes.node_label(4, ROOT_SUBMODEL) == "4");
    REQUIRE(nodes.node_label(4, static_cast<SubmodelId>(std::uint16_t{9})) ==
            "#9:4");
}

TEST_CASE("submodel api: network and model functions", "[submodels]") {
    Fixture model;
    auto& tmm = model.tmm;
    const SubmodelId panel = model.panel;
    const SubmodelId radiator = model.radiator;

    REQUIRE(tmm.submodel_id("PANEL") == panel);
    REQUIRE(tmm.submodel_name(radiator) == "radiator");
    REQUIRE(tmm.submodel_ids() ==
            std::vector<SubmodelId>{ROOT_SUBMODEL, panel, radiator});
    tmm.rename_submodel(radiator, "Rad");
    REQUIRE(tmm.submodel_name(radiator) == "rad");

    // Adding: a node object, a bare number, a batch.
    tmm.add_node(7, panel);
    REQUIRE(tmm.nodes().is_node(7, panel));
    REQUIRE_FALSE(tmm.nodes().is_node(7));
    tmm.add_node(7, panel);  // already there: refused, nothing changes
    REQUIRE(tmm.nodes().num_nodes() == 10);
    const std::array<NodeNum, 2> batch_numbers{8, 9};
    pycanha::NodeBatch batch;
    batch.numbers = batch_numbers;
    REQUIRE(tmm.add_nodes(batch, radiator).accepted == 2U);
    const std::array<SubmodelId, 2> batch_submodels{panel, ROOT_SUBMODEL};
    REQUIRE(tmm.add_nodes(batch, batch_submodels).accepted == 2U);
    REQUIRE(tmm.nodes().is_node(8, panel));
    REQUIRE(tmm.nodes().is_node(9));
    tmm.network().remove_node(9, radiator);
    REQUIRE_FALSE(tmm.nodes().is_node(9, radiator));
    REQUIRE(tmm.nodes().is_node(9));

    // Couplings through the model, and the flows between them.
    tmm.add_conductive_coupling(1, 1, 2.0, ROOT_SUBMODEL, panel);
    tmm.add_conductive_coupling(2, 1, 1.0, ROOT_SUBMODEL, panel);
    tmm.add_radiative_coupling(1, 1, 1.0, panel, radiator);
    const std::vector<NodeNum> root_group{1, 2};
    const std::vector<NodeNum> panel_group{1};
    // Conductive flow into the second node: G (T2 - T1).
    REQUIRE(tmm.flow_conductive(1, 1, ROOT_SUBMODEL, panel) ==
            Catch::Approx(2.0 * (11.0 - 1.0)));
    REQUIRE(
        tmm.flow_conductive(root_group, panel_group, ROOT_SUBMODEL, panel) ==
        Catch::Approx((2.0 * (11.0 - 1.0)) + (1.0 * (11.0 - 2.0))));
    REQUIRE(tmm.flow_conductive(1, 1, panel, panel) == 0.0);
    REQUIRE(std::isnan(tmm.flow_conductive(1, 99, panel, panel)));
    const double expected_radiative =
        pycanha::STF_BOLTZ * (std::pow(21.0, 4) - std::pow(11.0, 4));
    REQUIRE(tmm.flow_radiative(1, 1, panel, radiator) ==
            Catch::Approx(expected_radiative));
    REQUIRE(tmm.flow_radiative(panel_group, panel_group, panel, radiator) ==
            Catch::Approx(expected_radiative));

    const std::vector<NodeNum> first{2};
    const std::vector<NodeNum> second{2};
    const std::vector<double> values{0.75};
    REQUIRE(tmm.add_radiative_couplings(first, second, values,
                                        CouplingMerge::OVERWRITE, panel,
                                        radiator)
                .accepted == 1U);
    const std::array<SubmodelId, 1> first_sm{radiator};
    const std::array<SubmodelId, 1> second_sm{ROOT_SUBMODEL};
    REQUIRE(tmm.add_conductive_couplings(first, second, values,
                                         CouplingMerge::OVERWRITE, first_sm,
                                         second_sm)
                .accepted == 1U);
    REQUIRE(tmm.radiative_couplings().get_coupling_value(2, 2, radiator,
                                                         panel) == 0.75);
    REQUIRE(tmm.conductive_couplings().get_coupling_value(2, 2, ROOT_SUBMODEL,
                                                          radiator) == 0.75);

    // Removing a submodel through the model removes its couplings.
    tmm.remove_submodel(panel);
    REQUIRE_FALSE(tmm.submodel_id("panel").has_value());
    REQUIRE(tmm.conductive_couplings().to_arrays_sm().values ==
            std::vector<double>{0.75});
}

TEST_CASE("submodel api: a node object added to a submodel", "[submodels]") {
    ThermalMathematicalModel tmm("objects");
    const SubmodelId panel = tmm.add_submodel("panel");
    pycanha::Node node(4);
    node.set_T(250.0);
    tmm.add_node(node, panel);
    auto attached = tmm.nodes().get_node_from_node_num(4, panel);
    REQUIRE(attached.get_submodel() == panel);
    REQUIRE(attached.get_T() == 250.0);
    attached.set_T(260.0);
    attached.set_type('B');
    REQUIRE(tmm.nodes().get_T(4, panel) == 260.0);
    REQUIRE(tmm.nodes().get_type(4, panel) == 'B');
    REQUIRE_FALSE(tmm.nodes().is_node(4));
}

TEST_CASE("submodel api: entities of the model", "[submodels]") {
    Fixture model;
    const auto& helper = model.tmm.entities();
    REQUIRE(helper.temperature(2, model.panel).get_value() == 12.0);
    REQUIRE(helper.temperature(2).get_value() == 2.0);
    REQUIRE(helper.attribute("qi", 1, model.radiator) ==
            model.tmm.entity("QI:radiator:1"));
    REQUIRE(helper.capacity(3, model.panel).string_representation() ==
            "C:panel:3");
    model.tmm.add_conductive_coupling(1, 2, 0.5, model.panel, model.radiator);
    REQUIRE(helper.conductive_coupling(2, 1, model.radiator, model.panel)
                .get_value() == 0.5);
    REQUIRE(helper.radiative_coupling(1, 2, model.panel, model.radiator)
                .string_representation() == "GR(panel:1,radiator:2)");
    REQUIRE_THROWS_AS(helper.attribute("GL", 1, model.panel),
                      std::invalid_argument);
}

// NOLINTEND(readability-function-cognitive-complexity)
