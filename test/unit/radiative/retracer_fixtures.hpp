#pragma once

// The small models of the retracer tests that trace on a device: an emissivity
// table, a painted plate and its thermal model.

#include <Eigen/Dense>
#include <algorithm>
#include <memory>
#include <span>
#include <utility>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/radiative/retracer.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace pycanha::test_retracer {

using Model = std::shared_ptr<ThermalMathematicalModel>;
using Geometry = std::shared_ptr<gmm::GeometryModel>;

inline constexpr int space_node = 1000;
inline constexpr double space_temperature = 3.0;

// The emissivity of the paint: 0.2 at 200 K to 0.9 at 400 K, held outside.
inline constexpr double eps_low = 0.2;
inline constexpr double eps_high = 0.9;
inline constexpr double t_low = 200.0;
inline constexpr double t_high = 400.0;

[[nodiscard]] inline double paint_emissivity(double temperature) {
    const double clamped = std::clamp(temperature, t_low, t_high);
    return eps_low +
           ((eps_high - eps_low) * (clamped - t_low) / (t_high - t_low));
}

inline void add_paint_table(ThermalMathematicalModel& model) {
    model.parameters().add_table(
        "eps_paint", LookupTable1D(Eigen::Vector2d(t_low, t_high),
                                   Eigen::Vector2d(eps_low, eps_high)));
}

[[nodiscard]] inline std::shared_ptr<gmm::OpticalMaterial> paint() {
    auto material = std::make_shared<gmm::OpticalMaterial>("paint", 0.5, 0.3);
    material->set_emissivity_ir_table("eps_paint");
    return material;
}

// Side 1 radiates with `material` and belongs to `node`; side 2 is inactive
// and has no node.
[[nodiscard]] inline gmm::ThermalMesh one_sided(
    std::shared_ptr<gmm::OpticalMaterial> material, NodeNum node) {
    gmm::ThermalMesh mesh;
    mesh.set_side1_optical(std::move(material));
    mesh.set_node1_start(node);
    mesh.set_radiative_active_side(gmm::ActiveSide::Side1);
    return mesh;
}

[[nodiscard]] inline Model make_tmm(
    std::span<const std::pair<int, double>> nodes) {
    auto model = std::make_shared<ThermalMathematicalModel>("tmm");
    for (const auto& [number, temperature] : nodes) {
        Node node(number);
        node.set_T(temperature);
        node.set_C(500.0);
        model->add_node(node);
    }
    Node space(space_node);
    space.set_type(BOUNDARY_NODE);
    space.set_T(space_temperature);
    model->add_node(space);
    return model;
}

// A unit plate facing +z, painted on side 1, node 1.
[[nodiscard]] inline Geometry make_lone_plate() {
    auto model = std::make_shared<gmm::GeometryModel>("plate");
    model->add(std::make_shared<gmm::GeometryItem>(
        "plate",
        gmm::Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        one_sided(paint(), 1)));
    return model;
}

[[nodiscard]] inline radiative::TraceSettings few_rays() {
    radiative::TraceSettings trace;
    trace.rays_per_face = 2'000;
    trace.seed = 1;
    return trace;
}

// The default options with those rays.
[[nodiscard]] inline radiative::RetracerOptions few_ray_options() {
    radiative::RetracerOptions options;
    options.trace = few_rays();
    return options;
}

[[nodiscard]] inline solvers::Settings converging(int max_iterations,
                                                  double tolerance) {
    solvers::Settings settings;
    settings.max_iterations = max_iterations;
    settings.tolerance = tolerance;
    return settings;
}

}  // namespace pycanha::test_retracer
