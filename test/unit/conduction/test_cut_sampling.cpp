#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/network_part.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/cutting/cutter.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/cube.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/primitives/triangular_prism.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_group_cutted.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"

// Catch2's assertion macros expand to branches, which the complexity check
// counts against every test case.
// NOLINTBEGIN(readability-function-cognitive-complexity)

namespace {

using pycanha::NodeNum;
using pycanha::ThermalModel;
using pycanha::conduction::TmmBuildOptions;
using pycanha::gmm::ActiveSide;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::Cube;
using pycanha::gmm::CutSense;
using pycanha::gmm::Cylinder;
using pycanha::gmm::GeometryGroupCutted;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;
using pycanha::gmm::TriangularPrism;

constexpr double pi = std::numbers::pi;

// Unit density and specific heat: a capacity reads as the area times the
// thickness.
constexpr double thickness = 1e-3;

[[nodiscard]] std::vector<double> even_cuts(int count) {
    std::vector<double> cuts;
    for (int cut = 0; cut <= count; ++cut) {
        cuts.push_back(static_cast<double>(cut) / count);
    }
    return cuts;
}

// Side 1 only, one node per face pair from `start`, direction 1 first.
[[nodiscard]] ThermalMesh grid(int dir1, int dir2, NodeNum start) {
    ThermalMesh mesh(even_cuts(dir1), even_cuts(dir2));
    mesh.set_side1_material(
        std::make_shared<BulkMaterial>("unit", 1.0, 1.0, 1.0));
    mesh.set_side1_thick(thickness);
    mesh.set_node1_start(start);
    mesh.set_node1_step(1);
    mesh.set_conductive_active_side(ActiveSide::Side1);
    mesh.set_radiative_active_side(ActiveSide::Side1);
    return mesh;
}

// One item cut by one cutter.
[[nodiscard]] std::shared_ptr<GeometryGroupCutted> cut_item(
    const std::string& name, const pycanha::gmm::Primitive& target,
    ThermalMesh mesh, const pycanha::gmm::Primitive& cutter, CutSense sense) {
    auto group = std::make_shared<GeometryGroupCutted>(
        name,
        std::vector<std::shared_ptr<pycanha::gmm::Geometry>>{
            std::make_shared<GeometryItem>(name + "_target", target,
                                           std::move(mesh))},
        std::vector<std::shared_ptr<GeometryItem>>{});
    group->cut_with(
        std::make_shared<GeometryItem>(name + "_cutter", cutter, ThermalMesh{}),
        sense);
    return group;
}

[[nodiscard]] Rectangle unit_plate() {
    return {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
}

[[nodiscard]] TmmBuildOptions sampled_areas(std::size_t samples) {
    TmmBuildOptions options;
    options.cut_area_samples = samples;
    return options;
}

// The share of the centres (u, v) of an n x n grid over the unit square with
// slope_u * u + v below `limit`.
[[nodiscard]] double share_below(std::size_t n, double slope_u, double limit) {
    const auto count = static_cast<double>(n);
    std::size_t kept = 0;
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < n; ++column) {
            const double u = (static_cast<double>(column) + 0.5) / count;
            const double v = (static_cast<double>(row) + 0.5) / count;
            kept += (slope_u * u) + v < limit ? 1U : 0U;
        }
    }
    return static_cast<double>(kept) / (count * count);
}

}  // namespace

TEST_CASE("cut sampling: a cut face pair's area counts the kept centres",
          "[conduction][cut_sampling]") {
    // One face pair of a unit plate that keeps x < 0.35. On a 128 grid the
    // centres below 0.35 are the first 45 columns.
    const auto build = [](std::size_t samples) {
        auto model = std::make_unique<ThermalModel>("strip");
        model->gmm().add(cut_item("plate", unit_plate(), grid(1, 1, 1),
                                  Cube({1.175, 0.5, 0.0}, {1.65, 3.0, 1.0}),
                                  CutSense::KeepOutside));
        static_cast<void>(model->build_tmm_from_gmm(sampled_areas(samples)));
        static_cast<void>(pycanha::conduction::assign_node_areas(
            *model, sampled_areas(samples)));
        return model;
    };
    const auto exact = build(0U);
    REQUIRE(exact->tmm().nodes().get_C(1) ==
            Catch::Approx(thickness * 0.35).epsilon(1e-9));
    REQUIRE(exact->tmm().nodes().get_a(1) == Catch::Approx(0.35).epsilon(1e-9));

    const auto sampled = build(128U);
    REQUIRE(sampled->tmm().nodes().get_C(1) ==
            Catch::Approx(thickness * 45.0 / 128.0).epsilon(1e-12));
    REQUIRE(sampled->tmm().nodes().get_a(1) ==
            Catch::Approx(45.0 / 128.0).epsilon(1e-12));

    // Without the options the areas stay exact.
    static_cast<void>(pycanha::conduction::assign_node_areas(*sampled));
    REQUIRE(sampled->tmm().nodes().get_a(1) ==
            Catch::Approx(0.35).epsilon(1e-9));
}

TEST_CASE("cut sampling: a slanted cut and a whole face pair",
          "[conduction][cut_sampling]") {
    // Two face pairs of 0.5 x 1 m under a prism over the triangle (0, 0),
    // (1.2, 0), (0, 1.2), which keeps x + y < 1.2. In a face pair's own square
    // (x = 0.5 u for the first, 0.5 + 0.5 u for the second; y = v) that is
    // 0.5 u + v below 1.2 and below 0.7.
    ThermalModel model("prism");
    model.gmm().add(cut_item("plate", unit_plate(), grid(2, 1, 1),
                             TriangularPrism({0.0, 0.0, -0.5}, {1.2, 0.0, -0.5},
                                             {0.0, 1.2, -0.5}, {0.0, 0.0, 0.5}),
                             CutSense::KeepInside));
    static_cast<void>(model.build_tmm_from_gmm(sampled_areas(16U)));
    REQUIRE(model.tmm().nodes().get_C(1) ==
            Catch::Approx(thickness * 0.5 * share_below(16U, 0.5, 1.2))
                .epsilon(1e-12));
    REQUIRE(model.tmm().nodes().get_C(2) ==
            Catch::Approx(thickness * 0.5 * share_below(16U, 0.5, 0.7))
                .epsilon(1e-12));
    // Exactly measured, the first remainder is 0.91 of its face pair.
    REQUIRE(share_below(16U, 0.5, 1.2) != Catch::Approx(0.91).epsilon(1e-6));
}

TEST_CASE("cut sampling: a round cutter is sampled as a circle",
          "[conduction][cut_sampling]") {
    // A cylinder of radius 0.3 through the middle of a single-face-pair unit
    // plate. The samples see the circle itself, not the polygon the cut
    // triangulation is made of.
    ThermalModel model("round");
    model.gmm().add(cut_item("plate", unit_plate(), grid(1, 1, 1),
                             Cylinder({0.5, 0.5, -1.0}, {0.5, 0.5, 1.0},
                                      {0.8, 0.5, -1.0}, 0.3, 0.0, 2.0 * pi),
                             CutSense::KeepOutside));
    static_cast<void>(model.build_tmm_from_gmm(sampled_areas(64U)));
    std::size_t kept = 0;
    for (std::size_t row = 0; row < 64U; ++row) {
        for (std::size_t column = 0; column < 64U; ++column) {
            const double x = ((static_cast<double>(column) + 0.5) / 64.0) - 0.5;
            const double y = ((static_cast<double>(row) + 0.5) / 64.0) - 0.5;
            kept += (x * x) + (y * y) > 0.09 ? 1U : 0U;
        }
    }
    REQUIRE(model.tmm().nodes().get_C(1) ==
            Catch::Approx(thickness * static_cast<double>(kept) / 4096.0)
                .epsilon(1e-12));
}

// NOLINTEND(readability-function-cognitive-complexity)
