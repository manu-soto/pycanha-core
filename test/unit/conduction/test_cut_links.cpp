#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <numbers>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/cutting/cutter.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/cone.hpp"
#include "pycanha-core/gmm/primitives/cube.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/disc.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/primitives/quadrilateral.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/primitives/sphere.hpp"
#include "pycanha-core/gmm/primitives/triangle.hpp"
#include "pycanha-core/gmm/primitives/triangular_prism.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_group_cutted.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

using pycanha::LookupTable1D;
using pycanha::NodeNum;
using pycanha::Point2D;
using pycanha::Point3D;
using pycanha::ThermalModel;
using pycanha::conduction::BulkTables;
using pycanha::conduction::DiagnosticCode;
using pycanha::conduction::TmmBuildOptions;
using pycanha::conduction::TmmBuildReport;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::CoordinateTransformation;
using pycanha::gmm::Cube;
using pycanha::gmm::CutSense;
using pycanha::gmm::Cylinder;
using pycanha::gmm::GeometryGroupCutted;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::Quadrilateral;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;
using pycanha::gmm::TriangularPrism;

using Pair = std::pair<NodeNum, NodeNum>;
using PairValues = std::map<Pair, double>;

constexpr double pi = std::numbers::pi;

// Conductivity 1 W/(m K) and a 1 mm sheet: a conductance reads as 1e-3 times
// the shape factor.
constexpr double thickness = 1e-3;

[[nodiscard]] std::vector<double> even_cuts(int count) {
    std::vector<double> cuts;
    for (int cut = 0; cut <= count; ++cut) {
        cuts.push_back(static_cast<double>(cut) / count);
    }
    return cuts;
}

// Side 1 only, one node per face pair, numbered from start in direction 1
// first.
[[nodiscard]] ThermalMesh grid(int dir1, int dir2, NodeNum start) {
    ThermalMesh mesh(even_cuts(dir1), even_cuts(dir2));
    mesh.set_side1_material(
        std::make_shared<BulkMaterial>("unit", 1.0, 1.0, 1.0));
    mesh.set_side1_thick(thickness);
    mesh.set_node1_start(start);
    mesh.set_node1_step(1);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    return mesh;
}

// One item, placed by its own transform, cut by one cutter.
[[nodiscard]] std::shared_ptr<GeometryGroupCutted> cut_item(
    const std::string& name, const pycanha::gmm::Primitive& target,
    ThermalMesh mesh, const pycanha::gmm::Primitive& cutter, CutSense sense,
    const CoordinateTransformation& placement = {}) {
    auto group = std::make_shared<GeometryGroupCutted>(
        name,
        std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{
            std::make_shared<GeometryItem>(name + "_target", target,
                                           std::move(mesh), placement)},
        std::vector<std::shared_ptr<GeometryItem>>{});
    group->cut_with(
        std::make_shared<GeometryItem>(name + "_cutter", cutter, ThermalMesh{}),
        sense);
    return group;
}

[[nodiscard]] TmmBuildReport build_keeping_cut_links(ThermalModel& model) {
    TmmBuildOptions options;
    options.cut_face_pair_links = true;
    return model.build_tmm_from_gmm(options);
}

[[nodiscard]] PairValues couplings(ThermalModel& model) {
    PairValues pairs;
    const auto arrays = model.tmm().conductive_couplings().to_arrays();
    for (std::size_t entry = 0; entry < arrays.values.size(); ++entry) {
        pairs[{std::min(arrays.node_1[entry], arrays.node_2[entry]),
               std::max(arrays.node_1[entry], arrays.node_2[entry])}] =
            arrays.values[entry];
    }
    return pairs;
}

[[nodiscard]] std::set<Pair> pairs_of(const PairValues& values) {
    std::set<Pair> pairs;
    for (const auto& entry : values) {
        pairs.insert(entry.first);
    }
    return pairs;
}

[[nodiscard]] bool has_code(const TmmBuildReport& report, DiagnosticCode code) {
    return std::ranges::any_of(report.diagnostics, [code](const auto& entry) {
        return entry.code == code;
    });
}

// Two 1.0 x 0.8 m plates of 4 x 4 face pairs, standing in the x-z plane: the
// first loses everything above z = 0.35, the second everything below z = 0.5.
// Both cuts run along the face pairs' own direction, so the face pairs left
// are rectangles.
void add_trimmed_plates(ThermalModel& model) {
    model.gmm().add(cut_item(
        "low", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 0.8}),
        grid(4, 4, 101), Cube({0.5, 0.0, 1.35}, {3.0, 3.0, 2.0}),
        CutSense::KeepOutside));
    model.gmm().add(cut_item(
        "high", Rectangle({0.0, 2.0, 0.0}, {1.0, 2.0, 0.0}, {0.0, 2.0, 0.8}),
        grid(4, 4, 201), Cube({0.5, 2.0, -0.5}, {3.0, 3.0, 2.0}),
        CutSense::KeepOutside));
}

}  // namespace

TEST_CASE("cut links: by default a flat item's cut face pairs take far fields",
          "[conduction][cut_links]") {
    ThermalModel model("trimmed_default");
    add_trimmed_plates(model);
    const TmmBuildReport report = model.build_tmm_from_gmm();

    // The seven links of each plate that touch its cut row are kept, from
    // ESATAN's far fields of what the cut keeps (far_field_cut_shape).
    REQUIRE(report.links_trimmed == 14U);
    REQUIRE(report.links_removed == 0U);
    REQUIRE_FALSE(has_code(report, DiagnosticCode::UncoupledNodes));
    // The low plate keeps z < 0.35 of its second row: a face pair 0.25 wide
    // and 0.15 deep against a whole one 0.2 deep, so the link across is
    // 1 / (0.1 / 0.25 + 0.075 / 0.25) of k t, 25/14 of a whole row's link
    // along it, 1 / (0.125 / 0.2 + 0.125 / 0.2).
    const auto links = couplings(model);
    REQUIRE(links.at({101, 105}) / links.at({101, 102}) ==
            Catch::Approx(25.0 / 14.0).epsilon(2e-3));
}

TEST_CASE("cut links: one far field serves both sides of a shell",
          "[conduction][cut_links]") {
    // The low plate with a second side three times as thick, on its own nodes.
    ThermalModel model("two_sides");
    ThermalMesh mesh = grid(4, 4, 101);
    mesh.set_side2_material(
        std::make_shared<BulkMaterial>("unit", 1.0, 1.0, 1.0));
    mesh.set_side2_thick(3.0 * thickness);
    mesh.set_node2_start(201);
    mesh.set_node2_step(1);
    mesh.set_conductive_active_side(ActiveSide::Both);
    model.gmm().add(cut_item(
        "plate", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 0.8}),
        std::move(mesh), Cube({0.5, 0.0, 1.35}, {3.0, 3.0, 2.0}),
        CutSense::KeepOutside));
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.links_trimmed == 14U);

    const auto links = couplings(model);
    for (const auto& [node_a, node_b] :
         {Pair{101, 105}, Pair{104, 108}, Pair{105, 106}}) {
        REQUIRE(links.at({node_a + 100, node_b + 100}) ==
                Catch::Approx(3.0 * links.at({node_a, node_b})).epsilon(1e-12));
    }
}

TEST_CASE("cut links: a cut along the face pairs gives the finer grid's links",
          "[conduction][cut_links]") {
    ThermalModel model("trimmed");
    add_trimmed_plates(model);
    const TmmBuildReport report = build_keeping_cut_links(model);

    REQUIRE(report.face_pairs_cut == 8U);
    REQUIRE(report.face_pairs_removed == 16U);
    REQUIRE(report.links_trimmed == 14U);
    REQUIRE(report.links_removed == 0U);
    REQUIRE_FALSE(has_code(report, DiagnosticCode::UncoupledNodes));

    const PairValues links = couplings(model);
    const std::set<Pair> expected{
        {101, 102}, {101, 105}, {102, 103}, {102, 106}, {103, 104},
        {103, 107}, {104, 108}, {105, 106}, {106, 107}, {107, 108},
        {209, 210}, {209, 213}, {210, 211}, {210, 214}, {211, 212},
        {211, 215}, {212, 216}, {213, 214}, {214, 215}, {215, 216}};
    REQUIRE(pairs_of(links) == expected);

    // What is left of a face pair is a rectangle, so each link is that of a
    // grid of those rectangles: shared edge over the distance between their
    // centres.
    struct Expected {
        Pair pair;
        double exact;
        double reference;
    };
    for (const auto& [pair, exact, reference] : {
             Expected{.pair = {101, 102},
                      .exact = 0.2 / 0.25,
                      .reference = 8.00695e-4},
             Expected{.pair = {101, 105},
                      .exact = 0.25 / 0.175,
                      .reference = 1.430227e-3},
             Expected{.pair = {105, 106},
                      .exact = 0.15 / 0.25,
                      .reference = 5.99902e-4},
             Expected{.pair = {209, 210},
                      .exact = 0.1 / 0.25,
                      .reference = 4.003475e-4},
             Expected{.pair = {209, 213},
                      .exact = 0.25 / 0.15,
                      .reference = 1.667616e-3},
         }) {
        INFO(pair.first << "-" << pair.second);
        const double conductance = links.at(pair);
        REQUIRE(conductance == Catch::Approx(thickness * exact).epsilon(1e-9));
        // A reference network of the same geometry, within its own
        // quadrature error.
        REQUIRE(conductance == Catch::Approx(reference).epsilon(2e-3));
    }
}

TEST_CASE("cut links: a cut along direction 1 of an item placed by itself",
          "[conduction][cut_links]") {
    // A 1.0 x 1.6 m plate in the x-y plane, 4 x 4 face pairs, that keeps
    // y > -0.35: the first row goes, the second keeps 0.35 of its 0.4 m. The
    // plate is defined from the origin and moved into place by its item.
    ThermalModel model("rotated");
    model.gmm().add(cut_item(
        "plate", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.6, 0.0}),
        grid(4, 4, 101), Cube({0.5, -1.35, 0.0}, {3.0, 2.0, 3.0}),
        CutSense::KeepOutside,
        CoordinateTransformation::from_translation({0.0, -0.8, 0.0})));
    const TmmBuildReport report = build_keeping_cut_links(model);
    REQUIRE(report.face_pairs_cut == 4U);
    REQUIRE(report.face_pairs_removed == 4U);

    const PairValues links = couplings(model);
    REQUIRE(links.size() == 17U);
    REQUIRE(links.at({105, 106}) ==
            Catch::Approx(thickness * 0.35 / 0.25).epsilon(1e-9));
    REQUIRE(links.at({105, 109}) ==
            Catch::Approx(thickness * 0.25 / 0.375).epsilon(1e-9));
    REQUIRE(links.at({109, 110}) ==
            Catch::Approx(thickness * 0.4 / 0.25).epsilon(1e-9));
    REQUIRE(links.at({105, 106}) == Catch::Approx(1.401216e-3).epsilon(2e-3));
    REQUIRE(links.at({105, 109}) == Catch::Approx(6.673287e-4).epsilon(2e-3));
}

TEST_CASE("cut links: a box trim keeps the links of what it encloses",
          "[conduction][cut_links]") {
    // A unit plate of 4 x 4 face pairs trimmed to x in [0.2, 0.65], y in
    // [0.15, 0.7]: nine rectangles of three widths and three heights are left.
    ThermalModel model("box_trim");
    model.gmm().add(cut_item(
        "plate", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        grid(4, 4, 101), Cube({0.425, 0.425, 0.0}, {0.45, 0.55, 0.2}),
        CutSense::KeepInside));
    const TmmBuildReport report = build_keeping_cut_links(model);
    REQUIRE(report.links_trimmed == 12U);

    const PairValues links = couplings(model);
    const std::set<Pair> expected{
        {101, 102}, {101, 105}, {102, 103}, {102, 106}, {103, 107}, {105, 106},
        {105, 109}, {106, 107}, {106, 110}, {107, 111}, {109, 110}, {110, 111}};
    REQUIRE(pairs_of(links) == expected);
    // Widths 0.05, 0.25, 0.15 and heights 0.1, 0.25, 0.2.
    REQUIRE(links.at({101, 102}) ==
            Catch::Approx(thickness * 0.1 / 0.15).epsilon(1e-9));
    REQUIRE(links.at({102, 103}) ==
            Catch::Approx(thickness * 0.1 / 0.2).epsilon(1e-9));
    REQUIRE(links.at({106, 110}) ==
            Catch::Approx(thickness * 0.25 / 0.225).epsilon(1e-9));
    REQUIRE(links.at({110, 111}) ==
            Catch::Approx(thickness * 0.2 / 0.2).epsilon(1e-9));
}

TEST_CASE("cut links: a hole keeps the links around it",
          "[conduction][cut_links]") {
    // The same box as a hole: the face pair it covers goes, the eight around
    // it keep what the box leaves.
    ThermalModel model("box_hole");
    model.gmm().add(cut_item(
        "plate", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        grid(4, 4, 201), Cube({0.425, 0.425, 0.0}, {0.45, 0.55, 0.2}),
        CutSense::KeepOutside));
    const TmmBuildReport report = build_keeping_cut_links(model);
    REQUIRE(report.face_pairs_removed == 1U);
    REQUIRE(report.face_pairs_cut == 8U);

    const PairValues links = couplings(model);
    const std::set<Pair> expected{
        {201, 202}, {201, 205}, {202, 203}, {203, 204}, {203, 207},
        {204, 208}, {205, 209}, {207, 208}, {207, 211}, {208, 212},
        {209, 210}, {209, 213}, {210, 211}, {210, 214}, {211, 212},
        {211, 215}, {212, 216}, {213, 214}, {214, 215}, {215, 216}};
    REQUIRE(pairs_of(links) == expected);
    // 209 is its face pair less a 0.05 x 0.2 strip on the right, centroid at
    // x = 0.0055625 / 0.0525; 210 keeps a 0.25 x 0.05 strip along its top,
    // centroid 0.125 from their shared edge, of which 0.05 m is left.
    const double centroid_209 = 0.0055625 / 0.0525;
    REQUIRE(links.at({209, 210}) ==
            Catch::Approx(thickness * 0.05 / (0.25 - centroid_209 + 0.125))
                .epsilon(1e-9));
    // 211 and 212 share their whole edge; 211 is its face pair less the
    // 0.15 x 0.2 corner at its lower left, centroid at x = 0.0218125 / 0.0325.
    const double centroid_211 = 0.0218125 / 0.0325;
    REQUIRE(links.at({211, 212}) ==
            Catch::Approx(thickness * 0.25 / (0.75 - centroid_211 + 0.125))
                .epsilon(1e-9));
}

TEST_CASE("cut links: a triangular trim and a triangular hole",
          "[conduction][cut_links]") {
    // A prism over the triangle (0, 0), (0.6, 0), (0, 0.6) trims one unit
    // plate and holes another, both of 4 x 4 face pairs.
    ThermalModel model("prism");
    model.gmm().add(cut_item(
        "trim", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        grid(4, 4, 101),
        TriangularPrism({0.0, 0.0, -0.5}, {0.6, 0.0, -0.5}, {0.0, 0.6, -0.5},
                        {0.0, 0.0, 0.5}),
        CutSense::KeepInside));
    model.gmm().add(cut_item(
        "hole", Rectangle({2.0, 0.0, 0.0}, {3.0, 0.0, 0.0}, {2.0, 1.0, 0.0}),
        grid(4, 4, 201),
        TriangularPrism({2.0, 0.0, -0.5}, {2.6, 0.0, -0.5}, {2.0, 0.6, -0.5},
                        {2.0, 0.0, 0.5}),
        CutSense::KeepOutside));
    static_cast<void>(build_keeping_cut_links(model));

    const PairValues links = couplings(model);
    const std::set<Pair> trim{{101, 102}, {101, 105}, {102, 103},
                              {102, 106}, {105, 106}, {105, 109}};
    std::set<Pair> trimmed;
    std::set<Pair> holed;
    for (const auto& pair : pairs_of(links)) {
        (pair.first < 200 ? trimmed : holed).insert(pair);
    }
    REQUIRE(trimmed == trim);
    REQUIRE(holed.size() == 22U);
    REQUIRE_FALSE(holed.contains({201, 202}));

    // 102 is its face pair less a corner triangle of legs 0.15: centroid
    // 0.358537 m along x, 0.108537 from the edge it shares with 101.
    REQUIRE(links.at({101, 102}) ==
            Catch::Approx(thickness * 0.25 / (0.125 + 0.10853658536585367))
                .epsilon(1e-9));
    // 103 is a triangle of legs 0.1 in the corner of its face pair: its
    // centroid is 0.1 / 3 from the 0.1 m that survive of the shared edge.
    REQUIRE(links.at({102, 103}) ==
            Catch::Approx(5.7209302325581395e-4).epsilon(1e-9));
    REQUIRE(links.at({203, 204}) ==
            Catch::Approx(1.0329341317365269e-3).epsilon(1e-9));
}

TEST_CASE("cut links: a cylinder cut across its axis",
          "[conduction][cut_links]") {
    // A full unit-radius tube, 1 m high, four angular face pairs over two
    // bands, that keeps z < 0.75: the upper band keeps half its height.
    ThermalModel model("tube");
    model.gmm().add(cut_item("tube",
                             Cylinder({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0},
                                      {1.0, 0.0, 0.0}, 1.0, 0.0, 2.0 * pi),
                             grid(4, 2, 1),
                             Cube({0.0, 0.0, 1.25}, {3.0, 3.0, 1.0}),
                             CutSense::KeepOutside));
    const TmmBuildReport report = build_keeping_cut_links(model);
    REQUIRE(report.face_pairs_cut == 4U);
    REQUIRE(report.links_trimmed == 8U);

    const PairValues links = couplings(model);
    REQUIRE(links.size() == 12U);
    // Around the axis: height over the quarter turn between references.
    REQUIRE(links.at({1, 2}) ==
            Catch::Approx(thickness * 0.5 / (pi / 2.0)).epsilon(1e-9));
    REQUIRE(links.at({5, 6}) ==
            Catch::Approx(thickness * 0.25 / (pi / 2.0)).epsilon(1e-9));
    REQUIRE(links.at({5, 8}) ==
            Catch::Approx(thickness * 0.25 / (pi / 2.0)).epsilon(1e-9));
    // Along it: the quarter-turn arc over 0.25 + 0.125 m.
    REQUIRE(links.at({1, 5}) ==
            Catch::Approx(thickness * (pi / 2.0) / 0.375).epsilon(1e-9));
}

TEST_CASE(
    "cut links: by default a curved item's cut face pairs take far fields",
    "[conduction][cut_links]") {
    // The tube above without cut_face_pair_links. What the cut keeps unrolls
    // to rectangles, whose far fields are the plain forms up to the grid.
    ThermalModel model("tube_default");
    model.gmm().add(cut_item("tube",
                             Cylinder({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0},
                                      {1.0, 0.0, 0.0}, 1.0, 0.0, 2.0 * pi),
                             grid(4, 2, 1),
                             Cube({0.0, 0.0, 1.25}, {3.0, 3.0, 1.0}),
                             CutSense::KeepOutside));
    const TmmBuildReport report = model.build_tmm_from_gmm();
    REQUIRE(report.face_pairs_cut == 4U);
    REQUIRE(report.links_trimmed == 8U);
    REQUIRE(report.links_removed == 0U);

    const PairValues links = couplings(model);
    REQUIRE(links.size() == 12U);
    REQUIRE(links.at({1, 2}) ==
            Catch::Approx(thickness * 0.5 / (pi / 2.0)).epsilon(1e-9));
    // The seam between the last face pair and the first as any other.
    for (const Pair& pair : {Pair{5, 6}, Pair{6, 7}, Pair{5, 8}}) {
        REQUIRE(links.at(pair) ==
                Catch::Approx(thickness * 0.25 / (pi / 2.0)).epsilon(2e-3));
    }
    REQUIRE(links.at({1, 5}) ==
            Catch::Approx(thickness * (pi / 2.0) / 0.375).epsilon(2e-3));
}

TEST_CASE("cut links: a small hole changes little on a ring of few face pairs",
          "[conduction][cut_links]") {
    // Two face pairs around are joined along both seams, each seam by the
    // half of them next to it, cut or not.
    struct Case {
        std::string name;
        pycanha::gmm::Primitive primitive;
        // Where the first of `cells` face pairs has its middle: radius, height.
        double radius;
        double height;
    };
    const Point3D origin{0.0, 0.0, 0.0};
    const Point3D axis{0.0, 0.0, 1.0};
    const Point3D reference{1.0, 0.0, 0.0};
    const std::vector<Case> cases{
        {.name = "cylinder",
         .primitive = Cylinder(origin, axis, reference, 1.0, 0.0, 2.0 * pi),
         .radius = 1.0,
         .height = 0.5},
        {.name = "cone",
         .primitive = pycanha::gmm::Cone(origin, axis, reference, 0.6, 1.0, 0.0,
                                         2.0 * pi),
         .radius = 0.8,
         .height = 0.5},
        {.name = "disc",
         .primitive = pycanha::gmm::Disc(origin, axis, reference, 0.4, 1.0, 0.0,
                                         2.0 * pi),
         .radius = 0.7,
         .height = 0.0},
        {.name = "sphere",
         .primitive = pycanha::gmm::Sphere(origin, axis, reference, 1.0, -0.5,
                                           0.5, 0.0, 2.0 * pi),
         .radius = 1.0,
         .height = 0.0}};
    for (const Case& ring : cases) {
        for (const int cells : {2, 3}) {
            for (const bool closed : {true, false}) {
                CAPTURE(ring.name, cells, closed);
                TmmBuildOptions options;
                options.close_full_revolution = closed;
                ThermalModel whole("whole");
                whole.gmm().add(std::make_shared<GeometryItem>(
                    "ring", ring.primitive, grid(cells, 1, 1)));
                static_cast<void>(whole.build_tmm_from_gmm(options));
                ThermalModel holed("holed");
                const double angle = pi / cells;
                holed.gmm().add(
                    cut_item("ring", ring.primitive, grid(cells, 1, 1),
                             Cube({ring.radius * std::cos(angle),
                                   ring.radius * std::sin(angle), ring.height},
                                  {0.05, 0.05, 0.05}),
                             CutSense::KeepOutside));
                REQUIRE(holed.build_tmm_from_gmm(options).face_pairs_cut == 1U);
                REQUIRE(
                    couplings(holed).at({1, 2}) ==
                    Catch::Approx(couplings(whole).at({1, 2})).epsilon(0.02));
            }
        }
    }
}

TEST_CASE("cut links: a small hole changes little with cut_face_pair_links",
          "[conduction][cut_links]") {
    // A hole of 0.02 m in the middle of a face pair takes less than 2 % of it
    // and nothing of its edges, also where it reaches the axis or the tip, or
    // goes all the way around.
    struct Case {
        std::string name;
        pycanha::gmm::Primitive primitive;
        int around;
    };
    const Point3D origin{0.0, 0.0, 0.0};
    const Point3D axis{0.0, 0.0, 1.0};
    const Point3D reference{1.0, 0.0, 0.0};
    const pycanha::gmm::Disc disc(origin, axis, reference, 0.0, 1.0, 0.0,
                                  2.0 * pi);
    const std::vector<Case> cases{
        {.name = "disc", .primitive = disc, .around = 4},
        {.name = "disc in two halves", .primitive = disc, .around = 2},
        {.name = "disc in rings", .primitive = disc, .around = 1},
        {.name = "annulus in rings",
         .primitive = pycanha::gmm::Disc(origin, axis, reference, 0.2, 1.0, 0.0,
                                         2.0 * pi),
         .around = 1},
        {.name = "cone in bands",
         .primitive = pycanha::gmm::Cone(origin, axis, reference, 0.6, 1.0, 0.0,
                                         2.0 * pi),
         .around = 1},
        {.name = "sphere in bands",
         .primitive = pycanha::gmm::Sphere(origin, axis, reference, 1.0, -0.5,
                                           0.5, 0.0, 2.0 * pi),
         .around = 1},
        {.name = "cylinder in bands",
         .primitive = Cylinder(origin, axis, reference, 1.0, 0.0, 2.0 * pi),
         .around = 1},
        {.name = "cone",
         .primitive = pycanha::gmm::Cone(origin, axis, reference, 0.0, 1.0, 0.0,
                                         2.0 * pi),
         .around = 4},
        {.name = "sphere",
         .primitive = pycanha::gmm::Sphere(origin, axis, reference, 1.0, -1.0,
                                           1.0, 0.0, 2.0 * pi),
         .around = 4},
        {.name = "triangle",
         .primitive =
             pycanha::gmm::Triangle(origin, reference, Point3D{0.2, 0.9, 0.0}),
         .around = 4},
        {.name = "quadrilateral",
         .primitive = Quadrilateral({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                                    {0.7, 1.0, 0.0}, {0.0, 0.5, 0.0}),
         .around = 4},
        {.name = "rectangle",
         .primitive = Rectangle(origin, reference, {0.0, 1.0, 0.0}),
         .around = 4}};
    for (const Case& shape : cases) {
        CAPTURE(shape.name, shape.around);
        ThermalModel whole("whole");
        whole.gmm().add(std::make_shared<GeometryItem>(
            "shape", shape.primitive, grid(shape.around, 2, 1)));
        static_cast<void>(whole.build_tmm_from_gmm());
        // The middle of the first face pair of the row at the axis.
        const Point2D middle{0.5 / shape.around, 0.25};
        const Point3D hole = std::visit(
            [&middle](const auto& primitive) -> Point3D {
                return primitive.to_cartesian(middle);
            },
            shape.primitive);
        ThermalModel holed("holed");
        holed.gmm().add(
            cut_item("shape", shape.primitive, grid(shape.around, 2, 1),
                     Cube(hole, {0.02, 0.02, 0.02}), CutSense::KeepOutside));
        REQUIRE(build_keeping_cut_links(holed).face_pairs_cut == 1U);
        const PairValues links = couplings(holed);
        const PairValues whole_links = couplings(whole);
        REQUIRE(pairs_of(links) == pairs_of(whole_links));
        for (const auto& [pair, value] : whole_links) {
            INFO(pair.first << "-" << pair.second);
            CHECK(links.at(pair) == Catch::Approx(value).epsilon(0.02));
        }
    }
}

TEST_CASE("cut links: the discrete shared-edge path",
          "[conduction][cut_links]") {
    // A unit square as a quadrilateral, two face pairs along x, that keeps
    // x < 0.75: the second face pair is half of itself.
    const Quadrilateral square({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                               {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0});
    ThermalModel whole("whole");
    whole.gmm().add(
        std::make_shared<GeometryItem>("quad", square, grid(2, 1, 1)));
    static_cast<void>(whole.build_tmm_from_gmm());
    ThermalModel model("quad");
    model.gmm().add(cut_item("quad", square, grid(2, 1, 1),
                             Cube({1.375, 0.5, 0.0}, {1.25, 3.0, 1.0}),
                             CutSense::KeepOutside));
    const TmmBuildReport report = build_keeping_cut_links(model);
    REQUIRE(report.links_trimmed == 1U);
    // From 0.5 m between the references to 0.375 m; the whole link is a far
    // field, exact to some 1e-4.
    const double link = couplings(model).at({1, 2});
    REQUIRE(
        link ==
        Catch::Approx(couplings(whole).at({1, 2}) * 0.5 / 0.375).epsilon(1e-9));
    REQUIRE(link == Catch::Approx(thickness * 1.0 / 0.375).epsilon(1e-3));
}

namespace {

// The first plate of add_trimmed_plates with the given bulk material: its
// whole first row keeps three links and the cut row adds seven trimmed ones.
void add_trimmed_low_plate(ThermalModel& model,
                           std::shared_ptr<BulkMaterial> bulk) {
    ThermalMesh mesh = grid(4, 4, 101);
    mesh.set_side1_material(std::move(bulk));
    model.gmm().add(cut_item(
        "low", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 0.8}),
        std::move(mesh), Cube({0.5, 0.0, 1.35}, {3.0, 3.0, 2.0}),
        CutSense::KeepOutside));
}

// k(T) = 100 + 0.2 T [W/(m K)] on [100, 500] K, held at the ends.
[[nodiscard]] double sheet_conductivity(double temperature) {
    return 100.0 + (0.2 * temperature);
}

// The trimmed plate of a material whose number is 160 W/(m K) and whose
// conductivity follows the table k_sheet, built at 250 K.
[[nodiscard]] TmmBuildReport build_tabled_plate(ThermalModel& model,
                                                BulkTables tables) {
    auto bulk = std::make_shared<BulkMaterial>("tabled", 1.0, 160.0, 1.0);
    bulk->set_conductivity_table("k_sheet");
    model.parameters().add_table(
        "k_sheet", LookupTable1D(Eigen::Vector2d(100.0, 500.0),
                                 Eigen::Vector2d(sheet_conductivity(100.0),
                                                 sheet_conductivity(500.0))));
    add_trimmed_low_plate(model, bulk);
    TmmBuildOptions options;
    options.initial_temperature = 250.0;
    options.bulk_tables = tables;
    options.cut_face_pair_links = true;
    return model.build_tmm_from_gmm(options);
}

// Every link of `model` is `ratio` times the same link of `unit`.
void require_ratio(ThermalModel& model, const PairValues& unit, double ratio) {
    const PairValues links = couplings(model);
    REQUIRE(pairs_of(links) == pairs_of(unit));
    for (const auto& [pair, value] : unit) {
        INFO(pair.first << "-" << pair.second);
        REQUIRE(links.at(pair) == Catch::Approx(ratio * value).epsilon(1e-12));
    }
}

}  // namespace

TEST_CASE("cut links: the trimmed links of a tabled sheet follow its table",
          "[conduction][cut_links][bulk_tables]") {
    // The same plate with conductivity 1: each link per unit conductivity.
    ThermalModel unit_model("unit");
    add_trimmed_low_plate(
        unit_model, std::make_shared<BulkMaterial>("unit", 1.0, 1.0, 1.0));
    TmmBuildOptions unit_options;
    unit_options.cut_face_pair_links = true;
    REQUIRE(unit_model.build_tmm_from_gmm(unit_options).links_trimmed == 7U);
    const PairValues unit = couplings(unit_model);
    REQUIRE(unit.size() == 10U);

    // Every link, trimmed or whole, is k(T) times its unit value: a trimmed
    // link computed from the material's k t would show k(T) * 160 instead.
    ThermalModel tabled("tabled");
    const TmmBuildReport report =
        build_tabled_plate(tabled, BulkTables::FORMULAS);
    REQUIRE(report.links_trimmed == 7U);
    REQUIRE(report.conductance_formulas == 10U);
    require_ratio(tabled, unit, sheet_conductivity(250.0));

    // The formulas follow the node temperatures.
    for (NodeNum node = 101; node <= 108; ++node) {
        tabled.tmm().nodes().set_T(node, 400.0);
    }
    tabled.formulas().apply_formulas();
    require_ratio(tabled, unit, sheet_conductivity(400.0));

    // NUMBERS: the material's number, for the trimmed links as for the others.
    ThermalModel numbers("numbers");
    REQUIRE(
        build_tabled_plate(numbers, BulkTables::NUMBERS).conductance_formulas ==
        0U);
    require_ratio(numbers, unit, 160.0);
}

// NOLINTEND(readability-function-cognitive-complexity)
