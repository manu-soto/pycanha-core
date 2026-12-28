#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/builder.hpp"
#include "pycanha-core/conduction/links.hpp"
#include "pycanha-core/conduction/network_part.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/cutting/cutter.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/cube.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/disc.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/primitives/sphere.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_group.hpp"
#include "pycanha-core/gmm/scene/geometry_group_cutted.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/nodesources.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

using pycanha::NodeNum;
using pycanha::ThermalMathematicalModel;
using pycanha::ThermalModel;
using pycanha::conduction::DiagnosticCode;
using pycanha::conduction::NetworkPart;
using pycanha::conduction::TmmBuildOptions;
using pycanha::conduction::TmmBuildReport;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::CoordinateTransformation;
using pycanha::gmm::Cube;
using pycanha::gmm::CutSense;
using pycanha::gmm::Cylinder;
using pycanha::gmm::Disc;
using pycanha::gmm::GeometryGroup;
using pycanha::gmm::GeometryGroupCutted;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::Rectangle;
using pycanha::gmm::Sphere;
using pycanha::gmm::ThermalMesh;

using PairValues = std::map<std::pair<NodeNum, NodeNum>, double>;

constexpr double pi = std::numbers::pi;

[[nodiscard]] std::shared_ptr<BulkMaterial> aluminium() {
    static const auto material =
        std::make_shared<BulkMaterial>("alu", 2700.0, 160.0, 900.0);
    return material;
}

[[nodiscard]] std::vector<double> even_cuts(int count) {
    std::vector<double> cuts;
    for (int cut = 0; cut <= count; ++cut) {
        cuts.push_back(static_cast<double>(cut) / count);
    }
    return cuts;
}

// Both sides on one node per face pair, conducting.
[[nodiscard]] ThermalMesh shared_shell(int dir1, int dir2, NodeNum start) {
    ThermalMesh mesh(even_cuts(dir1), even_cuts(dir2));
    mesh.set_side1_material(aluminium());
    mesh.set_side2_material(aluminium());
    mesh.set_side1_thick(0.001);
    mesh.set_side2_thick(0.001);
    mesh.set_node1_start(start);
    mesh.set_node1_step(1);
    mesh.set_node2_start(start);
    mesh.set_node2_step(1);
    return mesh;
}

// As shared_shell, numbered start + i * dir1_step + j * dir2_step.
[[nodiscard]] ThermalMesh stepped_shell(int dir1, int dir2, NodeNum start,
                                        std::int32_t dir1_step,
                                        std::int32_t dir2_step) {
    ThermalMesh mesh = shared_shell(dir1, dir2, start);
    mesh.set_node1_step(dir1_step);
    mesh.set_node1_dir2_step(dir2_step);
    mesh.set_node2_step(dir1_step);
    mesh.set_node2_dir2_step(dir2_step);
    return mesh;
}

[[nodiscard]] std::shared_ptr<GeometryItem> unit_plate(
    const std::string& name, ThermalMesh mesh,
    CoordinateTransformation transform = {}) {
    return std::make_shared<GeometryItem>(
        name, Rectangle({0, 0, 0}, {1, 0, 0}, {0, 1, 0}), std::move(mesh),
        std::move(transform));
}

[[nodiscard]] PairValues couplings(ThermalMathematicalModel& tmm) {
    PairValues pairs;
    const auto arrays = tmm.conductive_couplings().to_arrays();
    for (std::size_t entry = 0; entry < arrays.values.size(); ++entry) {
        pairs[{std::min(arrays.node_1[entry], arrays.node_2[entry]),
               std::max(arrays.node_1[entry], arrays.node_2[entry])}] =
            arrays.values[entry];
    }
    return pairs;
}

[[nodiscard]] bool has_code(const TmmBuildReport& report, DiagnosticCode code) {
    return std::ranges::any_of(report.diagnostics, [code](const auto& entry) {
        return entry.code == code;
    });
}

// The old builder's in-plane sums, written out independently: every link of
// intra_primitive_links, in order, added onto its node pair.
[[nodiscard]] PairValues reference_links(const GeometryItem& item) {
    PairValues pairs;
    const ThermalMesh& mesh = item.thermal_mesh();
    const auto dir1 =
        static_cast<pycanha::MeshIndex>(mesh.get_dir1_mesh().size() - 1U);
    for (const auto& link : pycanha::conduction::intra_primitive_links(
             item.primitive(), mesh, TmmBuildOptions{})) {
        const auto node_of = [&](pycanha::MeshIndex face_pair) {
            return mesh.node_of(face_pair % dir1, face_pair / dir1, link.side);
        };
        const NodeNum first = node_of(link.face_pair_a);
        const NodeNum second = node_of(link.face_pair_b);
        if (first != second) {
            pairs[{std::min(first, second), std::max(first, second)}] +=
                link.conductance;
        }
    }
    return pairs;
}

}  // namespace

TEST_CASE("network part: in-plane conductances are the parametric sums",
          "[conduction][network_part]") {
    // Shared node numbers: no through-thickness conductor, so every coupling
    // is an in-plane sum, and must be bit-identical to the reference.
    ThermalModel model("sphere");
    auto sphere = std::make_shared<GeometryItem>(
        "sphere",
        Sphere({0, 0, 0}, {0, 0, 1}, {1, 0, 0}, 0.7, -0.7, 0.7, 0.0, 2.0 * pi),
        shared_shell(12, 8, 1),
        CoordinateTransformation::from_euler({1, 2, 3}, {0.3, 0.2, 0.1}));
    model.gmm().add(sphere);
    static_cast<void>(model.build_tmm_from_gmm());
    REQUIRE(couplings(model.tmm()) == reference_links(*sphere));

    // Capacities are exact: they add up to rho * c * t over the whole surface.
    const std::vector<double> capacities =
        model.tmm().nodes().get_values(pycanha::NodeAttribute::C);
    const double capacity =
        std::accumulate(capacities.begin(), capacities.end(), 0.0);
    const double surface = 4.0 * pi * 0.7 * 0.7;
    REQUIRE(std::abs(capacity - (2700.0 * 900.0 * 0.002 * surface)) <=
            1e-12 * capacity);
}

TEST_CASE("network part: one item's part is what the builder commits",
          "[conduction][network_part]") {
    const auto transform =
        CoordinateTransformation::from_euler({0.5, -1.0, 2.0}, {0.4, 0.1, 0.9});
    ThermalMesh mesh = shared_shell(6, 4, 100);
    mesh.set_node2_start(500);  // separate sides: through-thickness too

    ThermalModel built("built");
    built.gmm().add(unit_plate("plate", mesh, transform));
    const TmmBuildReport report = built.build_tmm_from_gmm();

    // The part of the same item, placed by hand, committed on its own.
    const auto item = unit_plate("plate", mesh);
    const NetworkPart part =
        pycanha::conduction::build_network_part(*item, transform);
    REQUIRE(std::ranges::is_sorted(part.node_numbers));
    REQUIRE(part.node_numbers.size() == 48U);
    ThermalMathematicalModel committed("committed");
    const std::vector<NetworkPart> parts{part};
    const TmmBuildReport direct =
        pycanha::conduction::commit_network_parts(committed, parts);
    REQUIRE(direct.nodes_created == report.nodes_created);
    REQUIRE(couplings(committed) == couplings(built.tmm()));
    for (const NodeNum node : part.node_numbers) {
        REQUIRE(committed.nodes().get_C(node) ==
                built.tmm().nodes().get_C(node));
        REQUIRE(committed.nodes().get_fz(node) ==
                built.tmm().nodes().get_fz(node));
    }

    // Moving the item changes the positions, nothing else.
    const NetworkPart still = pycanha::conduction::build_network_part(
        *item, CoordinateTransformation{});
    REQUIRE(still.thermal_capacity == part.thermal_capacity);
    REQUIRE(still.conductance == part.conductance);
    REQUIRE(still.coupling_index_1 == part.coupling_index_1);
    const pycanha::Point3D moved = transform.apply(
        {still.position_x[3], still.position_y[3], still.position_z[3]});
    REQUIRE(std::abs(moved.x() - part.position_x[3]) <= 1e-14);
    REQUIRE(std::abs(moved.z() - part.position_z[3]) <= 1e-14);
}

TEST_CASE("network part: parts sharing nodes are merged by summing",
          "[conduction][network_part]") {
    // Two plates numbered over the same range, one of them nested and moved:
    // the shared nodes sum capacity and conductance, and their position is
    // the weighted mean of both.
    ThermalModel model("shared");
    model.gmm().add(unit_plate("a", shared_shell(3, 3, 1)));
    auto group = std::make_shared<GeometryGroup>(
        "group",
        std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{
            unit_plate("b", shared_shell(3, 3, 1),
                       CoordinateTransformation::from_translation({0, 0, 1}))},
        CoordinateTransformation::from_translation({0, 0, 1}));
    model.gmm().add(group);
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.items_processed == 2U);
    REQUIRE(report.nodes_created == 9U);

    ThermalModel single("single");
    single.gmm().add(unit_plate("a", shared_shell(3, 3, 1)));
    static_cast<void>(single.build_tmm_from_gmm());
    for (const auto& [pair, value] : couplings(single.tmm())) {
        REQUIRE(couplings(model.tmm()).at(pair) == value + value);
    }
    REQUIRE(model.tmm().nodes().get_C(5) ==
            Catch::Approx(2.0 * single.tmm().nodes().get_C(5)));
    REQUIRE(model.tmm().nodes().get_fz(5) == Catch::Approx(1.0));
}

TEST_CASE("network part: many items give the same network in any order",
          "[conduction][network_part]") {
    // Built in parallel over the items; committing the parts built one by one
    // gives the same model.
    ThermalModel model("many");
    std::vector<std::shared_ptr<GeometryItem>> items;
    for (int plate = 0; plate < 24; ++plate) {
        items.push_back(
            unit_plate("plate_" + std::to_string(plate),
                       shared_shell(5, 4, 1 + (plate * 100)),
                       CoordinateTransformation::from_translation(
                           {static_cast<double>(plate), 0.0, 0.0})));
        model.gmm().add(items.back());
    }
    static_cast<void>(model.build_tmm_from_gmm());

    std::vector<NetworkPart> parts(items.size());
    std::ranges::transform(std::views::reverse(items), parts.begin(),
                           [](const auto& item) {
                               return pycanha::conduction::build_network_part(
                                   *item, item->transform());
                           });
    ThermalMathematicalModel serial("serial");
    static_cast<void>(pycanha::conduction::commit_network_parts(serial, parts));
    REQUIRE(couplings(serial) == couplings(model.tmm()));
    REQUIRE(serial.nodes().node_numbers() ==
            model.tmm().nodes().node_numbers());
    REQUIRE(serial.nodes().C_vector == model.tmm().nodes().C_vector);
}

TEST_CASE("network part: widely spread node numbers keep their own nodes",
          "[conduction][network_part]") {
    // Node numbers too far apart for the flat node index, so the sorted one
    // is used: a large step, and the two sides in distant ranges.
    ThermalModel consecutive("consecutive");
    consecutive.gmm().add(unit_plate("plate", shared_shell(3, 2, 1)));
    static_cast<void>(consecutive.build_tmm_from_gmm());

    ThermalMesh stepped = shared_shell(3, 2, 1);
    stepped.set_node1_step(1000);
    stepped.set_node2_step(1000);
    ThermalModel spread("spread");
    spread.gmm().add(unit_plate("plate", stepped));
    REQUIRE(spread.build_tmm_from_gmm().nodes_created == 6U);
    for (NodeNum face_pair = 0; face_pair < 6; ++face_pair) {
        REQUIRE(spread.tmm().nodes().get_C(1 + (1000 * face_pair)) ==
                consecutive.tmm().nodes().get_C(1 + face_pair));
    }
    const PairValues spread_links = couplings(spread.tmm());
    REQUIRE(spread_links.size() == 7U);
    for (const auto& [pair, value] : couplings(consecutive.tmm())) {
        REQUIRE(spread_links.at({1 + (1000 * (pair.first - 1)),
                                 1 + (1000 * (pair.second - 1))}) == value);
    }

    ThermalMesh sides = shared_shell(3, 2, 1);
    sides.set_node2_start(1000000);
    ThermalModel apart("apart");
    apart.gmm().add(unit_plate("plate", sides));
    const TmmBuildReport report = apart.build_tmm_from_gmm();
    REQUIRE(report.nodes_created == 12U);
    // Seven in-plane conductors on each side, one through the thickness of
    // each face pair.
    REQUIRE(report.conductors_created == 20U);
    REQUIRE(apart.tmm().nodes().get_C(1000005) ==
            Catch::Approx(apart.tmm().nodes().get_C(6)));
}

TEST_CASE("network part: per-direction node steps only rename the nodes",
          "[conduction][network_part]") {
    // A 3 x 2 plate numbered consecutively from 0, against the same plate
    // numbered start + i * d1 + j * d2: the same network under the new names.
    // The last numbering spreads the nodes too far for the dense node index.
    ThermalModel consecutive("consecutive");
    consecutive.gmm().add(unit_plate("plate", shared_shell(3, 2, 0)));
    static_cast<void>(consecutive.build_tmm_from_gmm());
    const PairValues reference = couplings(consecutive.tmm());
    REQUIRE(reference.size() == 7U);

    struct Numbering {
        NodeNum start = 0;
        std::int32_t dir1_step = 0;
        std::int32_t dir2_step = 0;
    };
    const std::vector<Numbering> numberings{
        {.start = 100, .dir1_step = 1, .dir2_step = 10},
        {.start = 500, .dir1_step = -1, .dir2_step = -10},
        {.start = 7, .dir1_step = 2, .dir2_step = -1},
        {.start = 1, .dir1_step = 1, .dir2_step = 100000}};
    for (const Numbering& numbering : numberings) {
        INFO("start " << numbering.start << ", steps " << numbering.dir1_step
                      << ", " << numbering.dir2_step);
        const auto renamed = [&numbering](NodeNum face_pair) {
            return numbering.start + ((face_pair % 3) * numbering.dir1_step) +
                   ((face_pair / 3) * numbering.dir2_step);
        };
        ThermalModel stepped("stepped");
        stepped.gmm().add(unit_plate(
            "plate", stepped_shell(3, 2, numbering.start, numbering.dir1_step,
                                   numbering.dir2_step)));
        const TmmBuildReport report = stepped.build_tmm_from_gmm();
        REQUIRE(report.nodes_created == 6U);

        PairValues expected;
        for (const auto& [pair, value] : reference) {
            const NodeNum first = renamed(pair.first);
            const NodeNum second = renamed(pair.second);
            expected[{std::min(first, second), std::max(first, second)}] =
                value;
        }
        const PairValues built = couplings(stepped.tmm());
        REQUIRE(built.size() == expected.size());
        for (const auto& [pair, value] : expected) {
            REQUIRE(built.contains(pair));
            REQUIRE(built.at(pair) == Catch::Approx(value).epsilon(1e-14));
        }
        for (NodeNum face_pair = 0; face_pair < 6; ++face_pair) {
            REQUIRE(stepped.tmm().nodes().get_C(renamed(face_pair)) ==
                    consecutive.tmm().nodes().get_C(face_pair));
        }
    }
}

TEST_CASE("network part: a zero node step lumps a row of face pairs",
          "[conduction][network_part]") {
    // A 3 x 2 plate with one node per row (zero step along direction 1): two
    // nodes with half the capacity each, and one conductor, the three
    // parallel links between the rows on both sides.
    ThermalModel model("rows");
    const auto plate = unit_plate("plate", stepped_shell(3, 2, 100, 0, 1));
    model.gmm().add(plate);
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.nodes_created == 2U);
    REQUIRE(model.tmm().nodes().node_numbers() ==
            std::vector<NodeNum>{100, 101});
    const double half = 2700.0 * 900.0 * 0.002 * 0.5;
    REQUIRE(model.tmm().nodes().get_C(100) == Catch::Approx(half));
    REQUIRE(model.tmm().nodes().get_C(101) == Catch::Approx(half));

    const PairValues built = couplings(model.tmm());
    REQUIRE(built.size() == 1U);
    REQUIRE(built.at({100, 101}) ==
            Catch::Approx(2.0 * 3.0 * 160.0 * 0.001 * (1.0 / 3.0) * 2.0));
    REQUIRE(built.at({100, 101}) ==
            Catch::Approx(reference_links(*plate).at({100, 101})));
}

TEST_CASE("cut items: whole face pairs cut away leave the rest untouched",
          "[conduction][network_part][cut]") {
    // A 4 x 4 plate and a box through its central 2 x 2 face pairs.
    const auto make_model = [](bool with_hole) {
        auto model = std::make_unique<ThermalModel>("hole");
        auto plate = unit_plate("plate", shared_shell(4, 4, 1));
        if (!with_hole) {
            model->gmm().add(plate);
            return model;
        }
        auto box = std::make_shared<GeometryItem>(
            "box", Cube({0.5, 0.5, 0.0}, {0.5, 0.5, 1.0}), ThermalMesh{});
        model->gmm().add(std::make_shared<GeometryGroupCutted>(
            "cut", std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{plate},
            std::vector<std::shared_ptr<GeometryItem>>{box}));
        return model;
    };
    auto whole = make_model(false);
    auto holed = make_model(true);
    static_cast<void>(whole->build_tmm_from_gmm());
    const TmmBuildReport report = holed->build_tmm_from_gmm();

    REQUIRE(report.face_pairs_removed == 4U);
    REQUIRE(report.face_pairs_cut == 0U);
    const std::vector<NodeNum> removed{6, 7, 10, 11};
    for (const NodeNum node : whole->tmm().nodes().node_numbers()) {
        const bool gone = std::ranges::find(removed, node) != removed.end();
        REQUIRE(holed->tmm().nodes().is_node(node) == !gone);
        if (!gone) {
            REQUIRE(
                holed->tmm().nodes().get_C(node) ==
                Catch::Approx(whole->tmm().nodes().get_C(node)).epsilon(1e-12));
        }
    }
    for (const auto& [pair, value] : couplings(whole->tmm())) {
        const bool touches =
            std::ranges::find(removed, pair.first) != removed.end() ||
            std::ranges::find(removed, pair.second) != removed.end();
        REQUIRE(couplings(holed->tmm()).contains(pair) == !touches);
    }
}

TEST_CASE("cut items: a cut that throws leaves the network as it was",
          "[conduction][network_part][cut]") {
    // Two cut plates, so the cuts run on two threads. The cutter is opened
    // once the group has taken it, which only the cut itself can notice.
    const auto drill = [](double end_angle) {
        return Cylinder({0.5, 0.5, -1.0}, {0.5, 0.5, 1.0}, {0.8, 0.5, -1.0},
                        0.3, 0.0, end_angle);
    };
    auto cutter =
        std::make_shared<GeometryItem>("drill", drill(2.0 * pi), ThermalMesh{});
    ThermalModel model("model");
    model.gmm().add(std::make_shared<GeometryGroupCutted>(
        "cut",
        std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{
            unit_plate("low", shared_shell(4, 4, 1)),
            unit_plate("high", shared_shell(4, 4, 101))},
        std::vector<std::shared_ptr<GeometryItem>>{cutter}));
    static_cast<void>(model.build_tmm_from_gmm());
    const auto capacities = model.tmm().nodes().C_vector;
    const PairValues links = couplings(model.tmm());
    REQUIRE(capacities.size() > 0);

    cutter->set_primitive(drill(pi));
    REQUIRE_THROWS_AS(model.build_tmm_from_gmm(), std::logic_error);
    REQUIRE(model.tmm().nodes().C_vector == capacities);
    REQUIRE(couplings(model.tmm()) == links);
}

TEST_CASE("cut items: a trim leaves whole face pairs untouched",
          "[conduction][network_part][cut]") {
    // The box of the central 2 x 2 face pairs, which are now what is left.
    ThermalModel whole("whole");
    whole.gmm().add(unit_plate("plate", shared_shell(4, 4, 1)));
    static_cast<void>(whole.build_tmm_from_gmm());

    ThermalModel trimmed("trimmed");
    auto cut = std::make_shared<GeometryGroupCutted>(
        "cut",
        std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{
            unit_plate("plate", shared_shell(4, 4, 1))},
        std::vector<std::shared_ptr<GeometryItem>>{});
    cut->cut_with(
        std::make_shared<GeometryItem>(
            "box", Cube({0.5, 0.5, 0.0}, {0.5, 0.5, 1.0}), ThermalMesh{}),
        CutSense::KeepInside);
    trimmed.gmm().add(cut);
    const TmmBuildReport report = trimmed.build_tmm_from_gmm();

    REQUIRE(report.face_pairs_removed == 12U);
    REQUIRE(report.face_pairs_cut == 0U);
    const std::vector<NodeNum> left{6, 7, 10, 11};
    REQUIRE(trimmed.tmm().nodes().node_numbers() == left);
    for (const NodeNum node : left) {
        REQUIRE(trimmed.tmm().nodes().get_C(node) ==
                Catch::Approx(whole.tmm().nodes().get_C(node)).epsilon(1e-12));
    }
    // The four links between them, and no other.
    const PairValues links = couplings(trimmed.tmm());
    REQUIRE(links.size() == 4U);
    const PairValues all_links = couplings(whole.tmm());
    for (const auto& [pair, value] : links) {
        REQUIRE(value == Catch::Approx(all_links.at(pair)).epsilon(1e-12));
    }
}

TEST_CASE("cut items: a hole through face pairs scales and isolates them",
          "[conduction][network_part][cut]") {
    // A cylinder of radius 0.3 through the middle of a 5 x 5 plate.
    const auto build = [](int chained) {
        auto model = std::make_unique<ThermalModel>("round_hole");
        std::shared_ptr<pycanha::gmm::Geometry> target =
            unit_plate("plate", shared_shell(5, 5, 1));
        auto cutter = std::make_shared<GeometryItem>(
            "drill",
            Cylinder({0.5, 0.5, -1.0}, {0.5, 0.5, 1.0}, {0.8, 0.5, -1.0}, 0.3,
                     0.0, 2.0 * pi),
            ThermalMesh{});
        target = std::make_shared<GeometryGroupCutted>(
            "cut", std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{target},
            std::vector<std::shared_ptr<GeometryItem>>{cutter});
        if (chained != 0) {
            // A second cut of the cut group: a corner box.
            auto corner = std::make_shared<GeometryItem>(
                "corner", Cube({0.0, 0.0, 0.0}, {0.2, 0.2, 1.0}),
                ThermalMesh{});
            target = std::make_shared<GeometryGroupCutted>(
                "cut_again",
                std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{target},
                std::vector<std::shared_ptr<GeometryItem>>{corner});
        }
        model->gmm().add(target);
        return model;
    };

    for (const int chained : {0, 1}) {
        INFO("chained " << chained);
        auto model = build(chained);
        const TmmBuildReport report = model->build_tmm_from_gmm();
        REQUIRE(has_code(report, DiagnosticCode::CutFacePairs));
        REQUIRE(report.face_pairs_cut > 0U);
        // The cut face pairs keep their links, from the far fields of what
        // the cut keeps of them (ESATAN's cut cells).
        REQUIRE(report.links_trimmed > 0U);

        const double face_capacity = 2700.0 * 900.0 * 0.002 * 0.04;
        double total = 0.0;
        for (const NodeNum node : model->tmm().nodes().node_numbers()) {
            const double capacity = model->tmm().nodes().get_C(node);
            REQUIRE(capacity <= face_capacity * (1.0 + 1e-12));
            total += capacity;
        }
        // The removed area is the triangulated hole (and corner).
        const double hole = (pi * 0.3 * 0.3) + (chained != 0 ? 0.01 : 0.0);
        REQUIRE(total > 2700.0 * 900.0 * 0.002 * (1.0 - hole));
        REQUIRE(total < 2700.0 * 900.0 * 0.002 * (1.0 - (0.95 * hole)));
        // An uncut corner face pair is exact.
        REQUIRE(model->tmm().nodes().get_C(chained != 0 ? 5 : 1) ==
                Catch::Approx(face_capacity).epsilon(1e-12));

        // The node area is the cut triangulation's, both faces of each face
        // pair counted, each 1 mm thick.
        static_cast<void>(pycanha::conduction::assign_node_areas(*model));
        const std::vector<double> areas =
            model->tmm().nodes().get_values(pycanha::NodeAttribute::A);
        const double area = std::accumulate(areas.begin(), areas.end(), 0.0);
        REQUIRE(area * 2700.0 * 900.0 * 0.001 == Catch::Approx(total));
    }
}

TEST_CASE("node areas of an uncut item are exact, on demand",
          "[conduction][network_part]") {
    ThermalModel model("areas");
    ThermalMesh mesh = shared_shell(8, 3, 1);
    mesh.set_radiative_active_side(ActiveSide::Side1);
    mesh.set_conductive_active_side(ActiveSide::Side1);  // side 2 inactive
    model.gmm().add(std::make_shared<GeometryItem>(
        "tube", Cylinder({0, 0, 0}, {0, 0, 1}, {1, 0, 0}, 0.5, 0.0, 2.0 * pi),
        std::move(mesh)));
    static_cast<void>(model.build_tmm_from_gmm());
    REQUIRE(model.tmm().nodes().get_a(1) == 0.0);

    const pycanha::BulkReport report =
        pycanha::conduction::assign_node_areas(model);
    REQUIRE(report.accepted == 24U);
    REQUIRE(report.rejected == 0U);
    const std::vector<double> areas =
        model.tmm().nodes().get_values(pycanha::NodeAttribute::A);
    const double area = std::accumulate(areas.begin(), areas.end(), 0.0);
    // One side only, and exact: the triangulation would fall short of it by
    // the tessellation error.
    const double exact = 2.0 * pi * 0.5;
    REQUIRE(area == Catch::Approx(exact).epsilon(1e-12));
    // Every node holds the same exact share, and matches its capacity's area.
    for (const double share : areas) {
        REQUIRE(share == Catch::Approx(exact / 24.0).epsilon(1e-12));
    }
}

TEST_CASE("node areas of the bands of an annulus are exact",
          "[conduction][network_part]") {
    // Each node's area is the closed form of its band, which a polygonal
    // tessellation undershoots. Direction 1 runs around, direction 2 outwards.
    ThermalModel model("bands");
    ThermalMesh disc_mesh({0.0, 0.5, 1.0}, {0.0, 0.25, 1.0});
    disc_mesh.set_side1_material(aluminium());
    disc_mesh.set_side2_material(aluminium());
    disc_mesh.set_side1_thick(0.001);
    disc_mesh.set_side2_thick(0.001);
    disc_mesh.set_node1_start(1);
    disc_mesh.set_node1_step(1);
    disc_mesh.set_node2_start(101);
    disc_mesh.set_node2_step(1);
    model.gmm().add(std::make_shared<GeometryItem>(
        "washer",
        Disc({0, 0, 0}, {0, 0, 1}, {1, 0, 0}, 0.1, 0.5, 0.0, 2.0 * pi),
        std::move(disc_mesh)));
    static_cast<void>(model.build_tmm_from_gmm());
    static_cast<void>(pycanha::conduction::assign_node_areas(model));
    // Radii 0.1 .. 0.2 .. 0.5, half a turn per node.
    const double inner = 0.5 * pi * ((0.2 * 0.2) - (0.1 * 0.1));
    const double outer = 0.5 * pi * ((0.5 * 0.5) - (0.2 * 0.2));
    for (const NodeNum node : {1, 2, 101, 102}) {
        REQUIRE(model.tmm().nodes().get_a(node) ==
                Catch::Approx(inner).epsilon(1e-12));
    }
    for (const NodeNum node : {3, 4, 103, 104}) {
        REQUIRE(model.tmm().nodes().get_a(node) ==
                Catch::Approx(outer).epsilon(1e-12));
    }
}

TEST_CASE("the builder makes its nodes and the values it gives",
          "[conduction][network_part][sources]") {
    ThermalModel model("makers");
    ThermalMesh mesh = shared_shell(8, 3, 1);
    mesh.set_radiative_active_side(ActiveSide::Side1);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    model.gmm().add(std::make_shared<GeometryItem>(
        "tube", Cylinder({0, 0, 0}, {0, 0, 1}, {1, 0, 0}, 0.5, 0.0, 2.0 * pi),
        std::move(mesh)));
    static_cast<void>(model.build_tmm_from_gmm());
    pycanha::Nodes& nodes = model.tmm().nodes();
    REQUIRE(nodes.owners(1) == pycanha::NodeOwners{.geometry = true});
    for (const pycanha::NodeAttribute given :
         {pycanha::NodeAttribute::T, pycanha::NodeAttribute::C,
          pycanha::NodeAttribute::FZ}) {
        REQUIRE(nodes.source(1, given) == pycanha::Origin::conduction_builder);
    }
    REQUIRE(nodes.source(1, pycanha::NodeAttribute::QI) ==
            pycanha::Origin::none);
    REQUIRE(nodes.source(1, pycanha::NodeAttribute::A) ==
            pycanha::Origin::none);

    // The areas are the builder's, except the one the user set.
    REQUIRE(nodes.set_a(1, 5.0));
    const pycanha::BulkReport report =
        pycanha::conduction::assign_node_areas(model);
    REQUIRE(report.accepted == 24U);
    REQUIRE(report.kept == 1U);
    REQUIRE(nodes.get_a(1) == 5.0);
    REQUIRE(nodes.source(1, pycanha::NodeAttribute::A) ==
            pycanha::Origin::user);
    REQUIRE(nodes.source(2, pycanha::NodeAttribute::A) ==
            pycanha::Origin::conduction_builder);
}

// NOLINTEND(readability-function-cognitive-complexity)
