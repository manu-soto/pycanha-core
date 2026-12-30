#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace {

using pycanha::gmm::ActiveSide;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::GeometryModel;
using pycanha::gmm::OpticalMaterial;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;

[[nodiscard]] std::shared_ptr<GeometryItem> make_panel(
    const std::string& name, ThermalMesh thermal_mesh) {
    return std::make_shared<GeometryItem>(
        name, Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        std::move(thermal_mesh));
}

// panel: side1 = white_paint, side2 = black (side2 inactive);
// shared: white_paint on both sides; bare: no optical material.
struct Fixture {
    std::shared_ptr<OpticalMaterial> white_paint =
        std::make_shared<OpticalMaterial>(
            "white_paint",
            OpticalMaterial::Properties{0.9, 0.05, 0.0, 0.2, 0.1, 0.0});
    std::shared_ptr<OpticalMaterial> black =
        std::make_shared<OpticalMaterial>("black", 0.95, 0.95);
    GeometryModel model{"scene"};

    Fixture() {
        ThermalMesh panel_mesh;  // one face pair -> faces 0/1
        panel_mesh.set_side1_optical(white_paint);
        panel_mesh.set_side2_optical(black);
        panel_mesh.set_radiative_active_side(ActiveSide::Side1);
        model.add(make_panel("panel", std::move(panel_mesh)));

        ThermalMesh shared_mesh;  // faces 2/3
        shared_mesh.set_side1_optical(white_paint);
        shared_mesh.set_side2_optical(white_paint);
        model.add(make_panel("shared", std::move(shared_mesh)));

        model.add(make_panel("bare", ThermalMesh{}));  // faces 4/5
    }
};

}  // namespace

TEST_CASE("material_table: unique materials deduplicated", "[gmm][materials]") {
    const Fixture fixture;
    const auto table = fixture.model.material_table();

    REQUIRE(table.num_materials() == 2);
    // The shared material maps every user to the same row.
    REQUIRE(table.face_material[0] == table.face_material[2]);
    REQUIRE(table.face_material[2] == table.face_material[3]);
}

TEST_CASE("material_table: row layout matches OpticalMaterial",
          "[gmm][materials]") {
    const Fixture fixture;
    const auto table = fixture.model.material_table();

    const auto white_row = table.face_material[0];
    const auto& expected = fixture.white_paint->get_th_optical_properties();
    for (int dof = 0; dof < 6; ++dof) {
        REQUIRE(table.properties(white_row, dof) ==
                Catch::Approx(expected.at(static_cast<std::size_t>(dof))));
    }
}

TEST_CASE("material_table: per-face indices", "[gmm][materials]") {
    const Fixture fixture;
    const auto table = fixture.model.material_table();

    const auto white_row = table.face_material[0];
    const auto black_row = table.face_material[1];
    REQUIRE(white_row >= 0);
    REQUIRE(black_row >= 0);
    REQUIRE(white_row != black_row);
    REQUIRE(table.properties(white_row, 0) == Catch::Approx(0.9));
    REQUIRE(table.properties(black_row, 0) == Catch::Approx(0.95));

    // Missing material -> -1 (and a logged warning).
    REQUIRE(table.face_material[4] == -1);
    REQUIRE(table.face_material[5] == -1);
}

TEST_CASE("material_table: activity flags", "[gmm][materials]") {
    const Fixture fixture;
    const auto table = fixture.model.material_table();

    REQUIRE(table.face_active[0]);
    REQUIRE_FALSE(table.face_active[1]);  // radiative side 2 deselected
    REQUIRE(table.face_active[2]);
    REQUIRE(table.face_active[3]);
}

TEST_CASE("material_table: only the radiative selector is read",
          "[gmm][materials]") {
    GeometryModel model{"scene"};
    ThermalMesh mesh;
    mesh.set_side1_optical(
        std::make_shared<OpticalMaterial>("paint", 0.8, 0.3));
    mesh.set_side2_optical(
        std::make_shared<OpticalMaterial>("paint", 0.8, 0.3));
    // A conductive-only shell: it still carries nodes and conductors, but the
    // raytracer must not see either of its faces.
    mesh.set_radiative_active_side(ActiveSide::None);
    mesh.set_conductive_active_side(ActiveSide::Both);
    model.add(make_panel("conductive_only", std::move(mesh)));

    const auto table = model.material_table();
    REQUIRE_FALSE(table.face_active[0]);
    REQUIRE_FALSE(table.face_active[1]);
    REQUIRE(table.face_material[0] >= 0);
}

TEST_CASE("material_table: table tracks the mesh", "[gmm][materials]") {
    const Fixture fixture;
    const auto table = fixture.model.material_table();
    const auto num_faces = static_cast<Eigen::Index>(fixture.model.mesh().nf());

    REQUIRE(table.face_material.rows() == num_faces);
    REQUIRE(table.face_active.rows() == num_faces);
    REQUIRE(num_faces == 6);
}

TEST_CASE("material_table: only active sides without a material are warned of",
          "[gmm][materials]") {
    const auto paint = std::make_shared<OpticalMaterial>("paint", 0.9, 0.9);
    GeometryModel model("sides");

    // Nothing is missing where it is traced.
    ThermalMesh one_sided;
    one_sided.set_side1_optical(paint);
    one_sided.set_radiative_active_side(ActiveSide::Side1);
    model.add(make_panel("one_sided", std::move(one_sided)));
    ThermalMesh inactive;
    inactive.set_radiative_active_side(ActiveSide::None);
    model.add(make_panel("inactive", std::move(inactive)));

    ThermalMesh half;
    half.set_side1_optical(paint);
    model.add(make_panel("half", std::move(half)));
    model.add(make_panel("bare", ThermalMesh{}));

    pycanha::clear_log_records();
    static_cast<void>(model.material_table());
    const auto warnings = pycanha::log_records(10);
    REQUIRE(warnings.size() == 2U);
    REQUIRE(warnings.front().message.contains("'half'"));
    REQUIRE(warnings.front().message.contains("active side 2 "));
    REQUIRE(warnings.back().message.contains("'bare'"));
    REQUIRE(warnings.back().message.contains("active side 1/2 "));
}

// Catch2's assertion macros expand to branches, which the complexity check
// counts against the test case.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("material_table: a face side takes its own optical material",
          "[gmm][materials]") {
    const auto paint = std::make_shared<OpticalMaterial>(
        "paint", OpticalMaterial::Properties{0.8, 0.0, 0.0, 0.3, 0.0, 0.0});
    const auto mirror = std::make_shared<OpticalMaterial>(
        "mirror", OpticalMaterial::Properties{0.05, 0.9, 0.0, 0.1, 0.9, 0.0});
    GeometryModel model{"faces"};
    // 3 x 2 face pairs, direction 1 fastest: face pair 4 is (i 1, j 1).
    ThermalMesh mesh({0.0, 0.25, 0.5, 1.0}, {0.0, 0.5, 1.0});
    mesh.set_side1_optical(paint);
    mesh.set_side2_optical(paint);
    mesh.set_face_optical(4, 2, mirror);
    REQUIRE(mesh.num_face_opticals() == 1U);
    REQUIRE(mesh.get_face_optical(4, 2) == mirror);
    REQUIRE(mesh.get_face_optical(4, 1) == paint);
    REQUIRE(mesh.get_face_optical(3, 2) == paint);
    REQUIRE_THROWS_AS(mesh.set_face_optical(6, 1, mirror),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(mesh.get_face_optical(0, 3), std::invalid_argument);
    model.add(make_panel("panel", std::move(mesh)));

    const auto table = model.material_table();
    REQUIRE(table.face_material.size() == 12);
    const auto mirror_row = table.face_material[(2 * 4) + 1];
    REQUIRE(table.properties(mirror_row, 0) == Catch::Approx(0.05));
    for (int face = 0; face < 12; ++face) {
        if (face != (2 * 4) + 1) {
            REQUIRE(table.face_material[face] != mirror_row);
        }
    }

    // nullptr returns the face side to its side's material.
    ThermalMesh again({0.0, 1.0}, {0.0, 1.0});
    again.set_face_optical(0, 1, mirror);
    again.set_face_optical(0, 1, nullptr);
    REQUIRE(again.num_face_opticals() == 0U);
}
