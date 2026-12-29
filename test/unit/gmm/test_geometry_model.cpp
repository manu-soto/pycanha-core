#include <spdlog/spdlog.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <memory>
#include <numbers>
#include <optional>
#include <sstream>
#include <vector>

#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/mesh/mesh_options.hpp"
#include "pycanha-core/gmm/mesh/ops/compute_areas.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/cube.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/primitives/sphere.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_group.hpp"
#include "pycanha-core/gmm/scene/geometry_group_cutted.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace {

using pycanha::gmm::CoordinateTransformation;
using pycanha::gmm::Cube;
using pycanha::gmm::Cylinder;
using pycanha::gmm::Geometry;
using pycanha::gmm::GeometryGroup;
using pycanha::gmm::GeometryGroupCutted;
using pycanha::gmm::GeometryItem;
using pycanha::gmm::GeometryModel;
using pycanha::gmm::MeshOptions;
using pycanha::gmm::Rectangle;
using pycanha::gmm::Sphere;
using pycanha::gmm::ThermalMesh;

class LoggerRegistryGuard {
  public:
    LoggerRegistryGuard() { drop_loggers(); }
    ~LoggerRegistryGuard() { drop_loggers(); }

    LoggerRegistryGuard(const LoggerRegistryGuard&) = delete;
    LoggerRegistryGuard& operator=(const LoggerRegistryGuard&) = delete;
    LoggerRegistryGuard(LoggerRegistryGuard&&) = delete;
    LoggerRegistryGuard& operator=(LoggerRegistryGuard&&) = delete;

  private:
    static void drop_loggers() {
        spdlog::drop("pycanha-core");
        spdlog::drop("pycanha-core.profiling");
        spdlog::drop("pycanha");
    }
};

// A part of an object as Python holds it: by reference, to edit in place.
template <typename Part>
[[nodiscard]] Part& in_place(const Part& part) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    return const_cast<Part&>(part);
}

[[nodiscard]] double area_of(const GeometryModel& model) {
    return pycanha::gmm::mesh::ops::compute_areas(model.mesh()).sum();
}

[[nodiscard]] std::shared_ptr<GeometryItem> make_panel(const char* name) {
    return std::make_shared<GeometryItem>(
        name, Rectangle({0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        ThermalMesh{{0.0, 0.5, 1.0}, {0.0, 1.0}});
}

[[nodiscard]] std::shared_ptr<GeometryItem> make_sphere_cutter(
    const char* name) {
    using std::numbers::pi;
    return std::make_shared<GeometryItem>(
        name,
        Sphere({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, 1.0, -1.0,
               1.0, 0.0, 2.0 * pi),
        ThermalMesh{});
}

}  // namespace

TEST_CASE("GeometryModel manages hierarchy and lookups",
          "[gmm][geometrymodel]") {
    GeometryModel model("scene");

    auto rig = std::make_shared<GeometryGroup>(
        "rig", std::vector<std::shared_ptr<Geometry>>{},
        CoordinateTransformation::from_translation({1.0, 0.0, 0.0}));
    auto trim = std::make_shared<GeometryGroupCutted>(
        "trim", std::vector<std::shared_ptr<Geometry>>{},
        std::vector<std::shared_ptr<GeometryItem>>{});
    model.add(rig);
    model.add(trim);
    model.add(make_panel("panel"), "rig");

    REQUIRE(model.contains("rig"));
    REQUIRE(model.contains("panel"));
    REQUIRE(model.contains(rig));
    REQUIRE(model.get_group("rig") != nullptr);
    REQUIRE(model.get_cut_group("trim") != nullptr);
    REQUIRE(model.get_item("panel") != nullptr);
    REQUIRE(model.get_group("panel") == nullptr);
    REQUIRE(model.get_cut_group("rig") == nullptr);
    REQUIRE(model.get_group("rig")->children().size() == 1U);
    REQUIRE(model.get_group("rig")->children()[0]->name() == "panel");

    REQUIRE_THROWS(model.add(make_panel("panel")));  // duplicate name
    REQUIRE_THROWS(model.add(make_panel("ghost"), "missing-parent"));
}

TEST_CASE("What outlives its model belongs to none", "[gmm][geometrymodel]") {
    const auto panel = make_panel("panel");
    const auto rig = std::make_shared<GeometryGroup>(
        "rig", std::vector<std::shared_ptr<Geometry>>{panel});
    std::shared_ptr<GeometryGroup> root;
    {
        GeometryModel model("first");
        model.add(rig);
        root = model.root_group();
        REQUIRE(panel->owning_model() == &model);
    }
    CHECK(panel->owning_model() == nullptr);
    CHECK(rig->owning_model() == nullptr);
    CHECK(root->owning_model() == nullptr);

    // An edit reaches no model that is gone, and another one takes it.
    panel->set_transform(
        CoordinateTransformation::from_translation({0.0, 0.0, 1.0}));
    GeometryModel model("second");
    model.add(rig);
    CHECK(panel->owning_model() == &model);
    CHECK(model.contains("panel"));
}

TEST_CASE("GeometryModel remove unknown name logs warning",
          "[gmm][geometrymodel]") {
    const LoggerRegistryGuard logger_registry_guard;
    std::ostringstream output;
    auto logger = pycanha::create_ostream_logger("pycanha-core", output);
    spdlog::register_logger(logger);

    GeometryModel model("scene");
    model.remove("missing");
    logger->flush();

    REQUIRE(output.str().contains("Geometry 'missing' doesn't exist"));
}

TEST_CASE("GeometryModel rename and reparent enforce invariants",
          "[gmm][geometrymodel]") {
    GeometryModel model("scene");
    model.add(std::make_shared<GeometryGroup>("rig"));
    model.add(std::make_shared<GeometryGroup>("other"));
    model.add(std::make_shared<GeometryGroup>("child"), "rig");
    model.add(make_panel("panel"), "rig");
    model.add(make_panel("tube"), "other");

    REQUIRE_THROWS(model.rename("panel", "tube"));
    REQUIRE_THROWS(model.reparent("rig", "child"));  // cycle

    model.reparent("panel", "other");
    REQUIRE(model.get_group("rig")->children().size() == 1U);    // child group
    REQUIRE(model.get_group("other")->children().size() == 2U);  // tube, panel

    const auto version_before_rename = model.get_structure_version();
    model.rename("panel", "panel-renamed");
    REQUIRE(model.contains("panel-renamed"));
    REQUIRE_FALSE(model.contains("panel"));
    REQUIRE(model.get_structure_version() == version_before_rename + 1U);
}

TEST_CASE("GeometryModel structure version tracks structural changes",
          "[gmm][geometrymodel]") {
    GeometryModel model("scene");
    const auto version_before = model.get_structure_version();

    model.add(std::make_shared<GeometryGroup>("rig"));
    REQUIRE(model.get_structure_version() == version_before + 1U);
    model.add(make_panel("panel"), "rig");
    REQUIRE(model.get_structure_version() == version_before + 2U);
    model.add(std::make_shared<GeometryGroupCutted>(
        "trim", std::vector<std::shared_ptr<Geometry>>{},
        std::vector<std::shared_ptr<GeometryItem>>{}));
    REQUIRE(model.get_structure_version() == version_before + 3U);

    // Default mesh options do not bump the structure version.
    const auto version_before_mesh_options = model.get_structure_version();
    model.set_default_mesh_options({1.0e-4});
    REQUIRE(model.get_structure_version() == version_before_mesh_options);

    const auto version_before_remove = model.get_structure_version();
    model.remove("trim");
    REQUIRE(model.get_structure_version() == version_before_remove + 1U);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("New default mesh options reach the items already meshed",
          "[gmm][geometrymodel]") {
    using std::numbers::pi;
    const auto make_tube = [](const char* name) {
        return std::make_shared<GeometryItem>(
            name,
            Cylinder({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, 1.0,
                     0.0, 2.0 * pi),
            ThermalMesh{});
    };
    const auto triangles = [](const auto& meshed) {
        return meshed.mesh().triangles.rows();
    };
    const MeshOptions fine{.deviation_tolerance = 1.0e-5};
    const auto tube = make_tube("tube");
    const auto coarse = triangles(*tube);
    tube->set_mesh_options_override(fine);
    const auto expected = triangles(*tube);
    REQUIRE(expected > coarse);
    tube->set_mesh_options_override(std::nullopt);

    GeometryModel model("scene");
    model.add(tube);
    const auto own = make_tube("own");
    own->set_mesh_options_override(MeshOptions{});
    model.add(own);
    REQUIRE(triangles(*tube) == coarse);
    REQUIRE(triangles(model) == 2 * coarse);

    model.set_default_mesh_options(fine);
    REQUIRE(triangles(*tube) == expected);
    REQUIRE(triangles(*own) == coarse);
    REQUIRE(triangles(model) == expected + coarse);

    // Nor does an item keep the mesh it had before it was added.
    const auto late = make_tube("late");
    REQUIRE(triangles(*late) == coarse);
    model.add(late);
    REQUIRE(triangles(model) == (2 * expected) + coarse);
    // Out of the model it is meshed as it was on its own.
    model.remove("late");
    REQUIRE(triangles(*late) == coarse);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("Edits made in place to the parts of an object are taken",
          "[gmm][geometrymodel]") {
    GeometryModel model("scene");
    const auto panel = make_panel("panel");
    const auto hole = std::make_shared<GeometryItem>(
        "hole", Cube({0.5, 0.5, 0.0}, {1.0, 2.0, 2.0}), ThermalMesh{});
    const auto rig = std::make_shared<GeometryGroup>(
        "rig", std::vector<std::shared_ptr<Geometry>>{
                   std::make_shared<GeometryGroupCutted>(
                       "cut", std::vector<std::shared_ptr<Geometry>>{panel},
                       std::vector<std::shared_ptr<GeometryItem>>{hole})});
    model.add(rig);
    REQUIRE(area_of(model) == Catch::Approx(1.0).margin(1e-5));
    REQUIRE(model.faces_of_node(102).empty());
    const auto version = model.get_structure_version();
    REQUIRE(model.get_structure_version() == version);

    SECTION("the node numbers of a mesh") {
        auto& mesh = in_place(panel->thermal_mesh());
        mesh.set_node1_start(101);
        mesh.set_node1_step(1);
        // Whoever reads the item first, the model is told.
        const bool item_first = GENERATE(false, true);
        if (item_first) {
            static_cast<void>(panel->mesh());
        }
        // The hole takes the whole of the first cell.
        CHECK(model.faces_of_node(101).empty());
        CHECK_FALSE(model.faces_of_node(102).empty());
        CHECK(model.get_structure_version() == version + 1U);
    }
    SECTION("the shape of a target") {
        auto& shape = std::get<Rectangle>(in_place(panel->primitive()));
        shape.set_p2({3.0, 0.0, 0.0});
        CHECK(area_of(model) == Catch::Approx(2.0).margin(1e-5));
    }
    SECTION("the shape of a cutter") {
        auto& shape = std::get<Cube>(in_place(hole->primitive()));
        shape.set_extent({2.0, 2.0, 2.0});
        CHECK(area_of(model) == Catch::Approx(0.5).margin(1e-5));
    }
    SECTION("where an item and a group are") {
        in_place(hole->transform()).set_translation({2.0, 0.0, 0.0});
        CHECK(area_of(model) == Catch::Approx(2.0).margin(1e-5));
        in_place(rig->transform()).set_translation({0.0, 0.0, 7.0});
        CHECK(model.mesh().vertices.col(2).minCoeff() ==
              Catch::Approx(7.0).margin(1e-2));
        CHECK(model.get_structure_version() == version + 2U);
    }
}

TEST_CASE("GeometryGroupCutted rejects non-solid cutters",
          "[gmm][geometrymodel]") {
    using std::numbers::pi;

    GeometryGroupCutted cut_group(
        "trim", std::vector<std::shared_ptr<Geometry>>{make_panel("target")},
        std::vector<std::shared_ptr<GeometryItem>>{});

    REQUIRE_NOTHROW(cut_group.cut_with(make_sphere_cutter("sphere")));
    REQUIRE_NOTHROW(cut_group.cut_with(std::make_shared<GeometryItem>(
        "tube",
        Cylinder({0.0, 0.0, 0.0}, {0.0, 0.0, 2.0}, {1.0, 0.0, 0.0}, 0.5, 0.0,
                 2.0 * pi),
        ThermalMesh{})));
    REQUIRE_THROWS(cut_group.cut_with(make_panel("flat")));
}
