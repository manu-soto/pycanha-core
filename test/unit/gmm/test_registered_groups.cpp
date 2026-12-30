#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/mesh/ops/compute_areas.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/cube.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_group.hpp"
#include "pycanha-core/gmm/scene/geometry_group_cutted.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"

namespace {

using pycanha::gmm::CoordinateTransformation;
using pycanha::gmm::Cube;
using pycanha::gmm::Geometry;
using pycanha::gmm::GeometryGroup;
using pycanha::gmm::GeometryGroupCutted;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::GeometryModel;
using pycanha::gmm::Rectangle;
using pycanha::gmm::ThermalMesh;

// A panel of 1 m2 at z = 0.
[[nodiscard]] std::shared_ptr<GeometryItem> make_panel(
    const std::string& name) {
    return std::make_shared<GeometryItem>(
        name, Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh{});
}

[[nodiscard]] double area_of(const GeometryModel& model) {
    return pycanha::gmm::mesh::ops::compute_areas(model.mesh()).sum();
}

}  // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("A group of a model edited by itself tells the model",
          "[gmm][geometrymodel]") {
    GeometryModel model("scene");
    const auto rig = std::make_shared<GeometryGroup>(
        "rig", std::vector<std::shared_ptr<Geometry>>{make_panel("a"),
                                                      make_panel("b")});
    model.add(rig);
    REQUIRE(area_of(model) == Catch::Approx(2.0).margin(1e-5));

    SECTION("a child added is part of the model") {
        const auto panel = make_panel("c");
        const auto arm = std::make_shared<GeometryGroup>(
            "arm", std::vector<std::shared_ptr<Geometry>>{panel});
        rig->add(arm);
        CHECK(model.contains(arm));
        CHECK(model.get_item("c") == panel);
        CHECK(area_of(model) == Catch::Approx(3.0).margin(1e-5));
        const auto table = model.material_table();
        CHECK(std::ranges::all_of(
            table.face_active, [](const auto active) { return active != 0; }));
        // Moved afterwards, the model follows.
        panel->set_transform(
            CoordinateTransformation::from_translation({0.0, 0.0, 9.0}));
        CHECK(model.mesh().vertices.col(2).maxCoeff() ==
              Catch::Approx(9.0F).margin(1e-5));
        // Taken out through the model, it leaves the group.
        model.remove("arm");
        CHECK(rig->children().size() == 2U);
        CHECK(area_of(model) == Catch::Approx(2.0).margin(1e-5));
    }
    SECTION("a name of the model is refused, with nothing changed") {
        CHECK_THROWS_AS(rig->add(make_panel("b")), std::invalid_argument);
        CHECK(rig->children().size() == 2U);
        CHECK(area_of(model) == Catch::Approx(2.0).margin(1e-5));
    }
    SECTION("a child removed leaves the model") {
        const auto panel = model.get_item("a");
        CHECK(rig->remove_child(panel));
        CHECK_FALSE(rig->remove_child(panel));
        CHECK_FALSE(model.contains("a"));
        CHECK(panel->owning_model() == nullptr);
        CHECK(area_of(model) == Catch::Approx(1.0).margin(1e-5));
        // Free again, under its name.
        GeometryModel other("other");
        other.add(panel);
        rig->add(make_panel("a"));
        CHECK(area_of(model) == Catch::Approx(2.0).margin(1e-5));
        // Given from the group's own list.
        CHECK(rig->remove_child(rig->children().front()));
        CHECK_FALSE(model.contains("b"));
    }
}

TEST_CASE("A cutter added to a cut group of a model is part of it",
          "[gmm][geometrymodel]") {
    GeometryModel model("scene");
    const auto cut = std::make_shared<GeometryGroupCutted>(
        "cut", std::vector<std::shared_ptr<Geometry>>{make_panel("panel")},
        std::vector<std::shared_ptr<GeometryItem>>{});
    model.add(cut);
    REQUIRE(area_of(model) == Catch::Approx(1.0).margin(1e-5));

    const auto hole = std::make_shared<GeometryItem>(
        "hole", Cube({0.5, 0.5, 0.0}, {0.5, 0.5, 2.0}), ThermalMesh{});
    cut->cut_with(hole);
    CHECK(model.get_item("hole") == hole);
    CHECK(area_of(model) == Catch::Approx(0.75).margin(1e-5));
    hole->set_transform(
        CoordinateTransformation::from_translation({9.0, 0.0, 0.0}));
    CHECK(area_of(model) == Catch::Approx(1.0).margin(1e-5));

    const auto clash = std::make_shared<GeometryItem>(
        "panel", Cube({0.5, 0.5, 0.0}, {0.5, 0.5, 2.0}), ThermalMesh{});
    CHECK_THROWS_AS(cut->cut_with(clash), std::invalid_argument);
    CHECK(cut->cutters().size() == 1U);
}

TEST_CASE("Groups that outlive their model are edited on their own",
          "[gmm][geometrymodel]") {
    const auto rig = std::make_shared<GeometryGroup>(
        "rig", std::vector<std::shared_ptr<Geometry>>{make_panel("a")});
    const auto cut = std::make_shared<GeometryGroupCutted>(
        "cut", std::vector<std::shared_ptr<Geometry>>{make_panel("panel")},
        std::vector<std::shared_ptr<GeometryItem>>{});
    {
        GeometryModel model("scene");
        model.add(rig);
        model.add(cut);
    }
    rig->add(make_panel("b"));
    CHECK(rig->children().size() == 2U);
    CHECK(rig->remove_child(rig->children().front()));
    CHECK(rig->children().size() == 1U);
    cut->cut_with(std::make_shared<GeometryItem>(
        "hole", Cube({0.5, 0.5, 0.0}, {0.5, 0.5, 2.0}), ThermalMesh{}));
    CHECK(cut->cutters().size() == 1U);
}
