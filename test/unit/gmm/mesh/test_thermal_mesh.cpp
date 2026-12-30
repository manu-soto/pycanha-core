#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"

namespace {

using pycanha::gmm::ActiveSide;
using pycanha::gmm::BulkMaterial;
using pycanha::gmm::ThermalMesh;

// True if every face pair (i, j) of @p mesh carries start + i * d1 + j * d2 on
// @p side, and node_step() reports d1 and d2.
[[nodiscard]] bool follows_formula(const ThermalMesh& mesh, unsigned side,
                                   std::int64_t start, std::int64_t d1,
                                   std::int64_t d2) {
    if (mesh.node_step(1U, side) != d1 || mesh.node_step(2U, side) != d2) {
        return false;
    }
    const auto dir1 = static_cast<std::int64_t>(mesh.get_dir1_mesh().size());
    const auto dir2 = static_cast<std::int64_t>(mesh.get_dir2_mesh().size());
    for (std::int64_t j = 0; j + 1 < dir2; ++j) {
        for (std::int64_t i = 0; i + 1 < dir1; ++i) {
            const pycanha::NodeNum node =
                mesh.node_of(static_cast<pycanha::MeshIndex>(i),
                             static_cast<pycanha::MeshIndex>(j), side);
            if (node != start + (i * d1) + (j * d2)) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

TEST_CASE("ThermalMesh default is a valid unit square", "[gmm][mesh]") {
    const ThermalMesh mesh;
    REQUIRE(mesh.is_valid());
    REQUIRE(mesh.get_dir1_mesh().size() == 2);
    REQUIRE(mesh.get_dir2_mesh().size() == 2);
    REQUIRE(mesh.get_number_of_pair_faces() == 1U);
}

TEST_CASE("ThermalMesh exposes ordered cuts and pair faces", "[gmm][mesh]") {
    ThermalMesh mesh({0.0, 0.25, 1.0}, {0.0, 0.5, 1.0});
    REQUIRE(mesh.get_dir1_mesh().size() == 3);
    REQUIRE(mesh.get_dir2_mesh().size() == 3);
    REQUIRE(mesh.get_number_of_pair_faces() == 4U);

    mesh.set_dir2_mesh({0.0, 1.0});
    REQUIRE(mesh.get_number_of_pair_faces() == 2U);
}

TEST_CASE("ThermalMesh rejects invalid cut definitions", "[gmm][mesh]") {
    REQUIRE_THROWS_AS(ThermalMesh({0.0, 0.9, 0.2, 1.0}, {0.0, 1.0}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(ThermalMesh({0.1, 1.0}, {0.0, 1.0}),
                      std::invalid_argument);

    ThermalMesh mesh;
    REQUIRE_THROWS_AS(mesh.set_dir1_mesh({0.0}), std::invalid_argument);
    // A throwing setter leaves the mesh unchanged.
    REQUIRE(mesh.get_dir1_mesh().size() == 2);
    REQUIRE_THROWS_AS(mesh.set_side1_thick(-1.0), std::invalid_argument);
}

TEST_CASE("ThermalMesh keeps the first and the last cut at 0 and 1",
          "[gmm][mesh]") {
    // As a sum of steps may leave them.
    const std::vector<double> given{-1e-17, 0.5, 1.0 + 1e-15};
    const std::vector<double> kept{0.0, 0.5, 1.0};
    ThermalMesh mesh(given, given);
    CHECK(std::ranges::equal(mesh.get_dir1_mesh(), kept));
    CHECK(std::ranges::equal(mesh.get_dir2_mesh(), kept));
    mesh.set_dir1_mesh({1e-12, 1.0 - 1e-12});
    mesh.set_dir2_mesh({1e-12, 1.0 - 1e-12});
    CHECK(std::ranges::equal(mesh.get_dir1_mesh(), std::vector{0.0, 1.0}));
    CHECK(std::ranges::equal(mesh.get_dir2_mesh(), std::vector{0.0, 1.0}));
    CHECK_THROWS_AS(mesh.set_dir1_mesh({-1e-6, 1.0}), std::invalid_argument);
}

TEST_CASE("ThermalMesh node_of follows start + k * step", "[gmm][mesh]") {
    ThermalMesh mesh({0.0, 0.5, 1.0}, {0.0, 0.5, 1.0});  // 2x2 face_pairs

    // Defaults: every face maps to NO_NODE (unassigned).
    REQUIRE(mesh.node_of(0U, 0U, 1U) == pycanha::gmm::NO_NODE);
    REQUIRE(mesh.node_of(1U, 1U, 2U) == pycanha::gmm::NO_NODE);

    mesh.set_node1_start(100);
    mesh.set_node1_step(1);
    mesh.set_node2_start(200);
    mesh.set_node2_step(0);

    // Direction 1 varies fastest: k = i + j * (n1 - 1), n1 - 1 == 2.
    REQUIRE(mesh.node_of(0U, 0U, 1U) == 100);  // k = 0
    REQUIRE(mesh.node_of(1U, 0U, 1U) == 101);  // k = 1
    REQUIRE(mesh.node_of(0U, 1U, 1U) == 102);  // k = 2
    REQUIRE(mesh.node_of(1U, 1U, 1U) == 103);  // k = 3
    // Side 2 with step 0: every face shares node 200.
    REQUIRE(mesh.node_of(0U, 0U, 2U) == 200);
    REQUIRE(mesh.node_of(1U, 1U, 2U) == 200);
}

TEST_CASE("ThermalMesh node_of validates side and face_pair range",
          "[gmm][mesh]") {
    const ThermalMesh mesh({0.0, 0.5, 1.0}, {0.0, 1.0});  // 2x1 face_pairs
    REQUIRE_THROWS_AS(mesh.node_of(0U, 0U, 0U), std::invalid_argument);
    REQUIRE_THROWS_AS(mesh.node_of(0U, 0U, 3U), std::invalid_argument);
    REQUIRE_THROWS_AS(mesh.node_of(2U, 0U, 1U), std::invalid_argument);
    REQUIRE_THROWS_AS(mesh.node_of(0U, 1U, 1U), std::invalid_argument);
}

TEST_CASE("ThermalMesh direction-2 step defaults to the consecutive rule",
          "[gmm][mesh]") {
    ThermalMesh mesh({0.0, 0.25, 0.5, 1.0}, {0.0, 0.5, 1.0});  // 3x2 pairs
    mesh.set_node1_start(100);
    mesh.set_node1_step(2);

    REQUIRE_FALSE(mesh.get_node1_dir2_step().has_value());
    REQUIRE_FALSE(mesh.get_node2_dir2_step().has_value());
    REQUIRE(mesh.node_step(1U, 1U) == 2);
    REQUIRE(mesh.node_step(2U, 1U) == 6);  // step * (n1 - 1)
    REQUIRE(mesh.node_of(2U, 0U, 1U) == 104);
    REQUIRE(mesh.node_of(0U, 1U, 1U) == 106);

    // Unset, it follows the dir1 cuts.
    mesh.set_dir1_mesh({0.0, 0.5, 1.0});
    REQUIRE(mesh.node_step(2U, 1U) == 4);
    REQUIRE(mesh.node_of(0U, 1U, 1U) == 104);

    // Set, it does not; cleared, the rule is back.
    mesh.set_node1_dir2_step(10);
    mesh.set_dir1_mesh({0.0, 0.25, 0.5, 1.0});
    REQUIRE(mesh.node_step(2U, 1U) == 10);
    REQUIRE(mesh.node_of(0U, 1U, 1U) == 110);
    mesh.set_node1_dir2_step(std::nullopt);
    REQUIRE(mesh.node_of(0U, 1U, 1U) == 106);
}

TEST_CASE("ThermalMesh node_of steps each direction on its own",
          "[gmm][mesh]") {
    ThermalMesh mesh({0.0, 0.25, 0.5, 1.0}, {0.0, 0.5, 1.0});  // 3x2 pairs

    // Side 1: a grid numbered 100 + i + 10 j.
    mesh.set_node1_start(100);
    mesh.set_node1_step(1);
    mesh.set_node1_dir2_step(10);
    // Side 2: zero along direction 1, so one node per row of face pairs.
    mesh.set_node2_start(200);
    mesh.set_node2_step(0);
    mesh.set_node2_dir2_step(1);

    REQUIRE(mesh.get_node1_dir2_step() == 10);
    REQUIRE(mesh.node_of(0U, 0U, 1U) == 100);
    REQUIRE(mesh.node_of(2U, 0U, 1U) == 102);
    REQUIRE(mesh.node_of(0U, 1U, 1U) == 110);
    REQUIRE(mesh.node_of(2U, 1U, 1U) == 112);
    REQUIRE(follows_formula(mesh, 2U, 200, 0, 1));
    REQUIRE(mesh.node_of(2U, 0U, 2U) == 200);
    REQUIRE(mesh.node_of(0U, 1U, 2U) == 201);

    // Zero along direction 2: one node per column.
    mesh.set_node1_dir2_step(0);
    REQUIRE(mesh.node_of(1U, 0U, 1U) == 101);
    REQUIRE(mesh.node_of(1U, 1U, 1U) == 101);

    // Negative steps count down from the start.
    mesh.set_node1_start(500);
    mesh.set_node1_step(-1);
    mesh.set_node1_dir2_step(-100);
    REQUIRE(mesh.node_of(2U, 0U, 1U) == 498);
    REQUIRE(mesh.node_of(0U, 1U, 1U) == 400);
    REQUIRE(mesh.node_of(2U, 1U, 1U) == 398);
}

// Catch2's assertion macros expand to branches, which the complexity check
// counts against the test case.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("ThermalMesh node_of matches start + i * d1 + j * d2",
          "[gmm][mesh]") {
    // Every combination of signed steps, both sides, a few grid shapes, held
    // against the formula written out in follows_formula().
    const std::vector<std::int32_t> steps{-7, -1, 0, 1, 3, 1000};
    const std::vector<std::vector<double>> cuts{
        {0.0, 1.0}, {0.0, 0.5, 1.0}, {0.0, 0.1, 0.4, 0.8, 1.0}};
    std::size_t checked = 0;
    std::size_t failed = 0;
    for (const auto& dir1 : cuts) {
        for (const auto& dir2 : cuts) {
            ThermalMesh mesh(dir1, dir2);
            for (const std::int32_t d1 : steps) {
                for (const std::int32_t d2 : steps) {
                    mesh.set_node1_start(1000);
                    mesh.set_node1_step(d1);
                    mesh.set_node1_dir2_step(d2);
                    mesh.set_node2_start(-5000);
                    mesh.set_node2_step(d2);
                    mesh.set_node2_dir2_step(d1);
                    checked += 2U;
                    failed += follows_formula(mesh, 1U, 1000, d1, d2) ? 0U : 1U;
                    failed +=
                        follows_formula(mesh, 2U, -5000, d2, d1) ? 0U : 1U;
                }
            }
        }
    }
    REQUIRE(checked == 9U * 36U * 2U);
    REQUIRE(failed == 0U);
}

TEST_CASE("ThermalMesh node_step validates direction and side", "[gmm][mesh]") {
    const ThermalMesh mesh;
    REQUIRE_THROWS_AS(mesh.node_step(0U, 1U), std::invalid_argument);
    REQUIRE_THROWS_AS(mesh.node_step(3U, 1U), std::invalid_argument);
    REQUIRE_THROWS_AS(mesh.node_step(1U, 0U), std::invalid_argument);
    REQUIRE_THROWS_AS(mesh.node_step(2U, 3U), std::invalid_argument);
}

TEST_CASE("ThermalMesh materials default to nullptr", "[gmm][mesh]") {
    const ThermalMesh mesh;
    REQUIRE(mesh.get_side1_material() == nullptr);
    REQUIRE(mesh.get_side2_material() == nullptr);
    REQUIRE(mesh.get_side1_optical() == nullptr);
    REQUIRE(mesh.get_side2_optical() == nullptr);
}

TEST_CASE("ThermalMesh materials are shared by reference", "[gmm][mesh]") {
    auto aluminum =
        std::make_shared<BulkMaterial>("aluminum", 2700.0, 167.0, 896.0);
    ThermalMesh mesh;
    mesh.set_side1_material(aluminum);
    mesh.set_side2_material(aluminum);

    REQUIRE(mesh.get_side1_material() == aluminum);
    REQUIRE(mesh.get_side1_material() == mesh.get_side2_material());
    REQUIRE(mesh.get_side1_material()->get_density() == 2700.0);
}

TEST_CASE("ThermalMesh activity defaults to both sides in both physics",
          "[gmm][mesh]") {
    const ThermalMesh mesh;
    REQUIRE(mesh.get_radiative_active_side() == ActiveSide::Both);
    REQUIRE(mesh.get_conductive_active_side() == ActiveSide::Both);
    REQUIRE(mesh.is_radiative_active(1U));
    REQUIRE(mesh.is_radiative_active(2U));
    REQUIRE(mesh.is_conductive_active(1U));
    REQUIRE(mesh.is_conductive_active(2U));
    REQUIRE(mesh.is_side_active(1U));
    REQUIRE(mesh.is_side_active(2U));
}

TEST_CASE("ThermalMesh active-side selector covers the four states",
          "[gmm][mesh]") {
    ThermalMesh mesh;

    mesh.set_radiative_active_side(ActiveSide::None);
    REQUIRE_FALSE(mesh.is_radiative_active(1U));
    REQUIRE_FALSE(mesh.is_radiative_active(2U));

    mesh.set_radiative_active_side(ActiveSide::Side1);
    REQUIRE(mesh.is_radiative_active(1U));
    REQUIRE_FALSE(mesh.is_radiative_active(2U));

    mesh.set_radiative_active_side(ActiveSide::Side2);
    REQUIRE_FALSE(mesh.is_radiative_active(1U));
    REQUIRE(mesh.is_radiative_active(2U));

    mesh.set_radiative_active_side(ActiveSide::Both);
    REQUIRE(mesh.is_radiative_active(1U));
    REQUIRE(mesh.is_radiative_active(2U));
}

TEST_CASE("ThermalMesh radiative and conductive activity are independent",
          "[gmm][mesh]") {
    ThermalMesh mesh;
    // The two ESATAN states a single selector could not express: side 1 only
    // radiates, side 2 only conducts.
    mesh.set_radiative_active_side(ActiveSide::Side1);
    mesh.set_conductive_active_side(ActiveSide::Side2);

    REQUIRE(mesh.is_radiative_active(1U));
    REQUIRE_FALSE(mesh.is_conductive_active(1U));
    REQUIRE_FALSE(mesh.is_radiative_active(2U));
    REQUIRE(mesh.is_conductive_active(2U));
    REQUIRE(mesh.is_side_active(1U));
    REQUIRE(mesh.is_side_active(2U));

    mesh.set_radiative_active_side(ActiveSide::Side2);
    mesh.set_conductive_active_side(ActiveSide::Side2);
    REQUIRE_FALSE(mesh.is_side_active(1U));
    REQUIRE(mesh.is_side_active(2U));
}

TEST_CASE("ThermalMesh activity predicates validate the side", "[gmm][mesh]") {
    const ThermalMesh mesh;
    REQUIRE_THROWS_AS(mesh.is_radiative_active(0U), std::invalid_argument);
    REQUIRE_THROWS_AS(mesh.is_conductive_active(3U), std::invalid_argument);
    REQUIRE_THROWS_AS(mesh.is_side_active(0U), std::invalid_argument);
}
