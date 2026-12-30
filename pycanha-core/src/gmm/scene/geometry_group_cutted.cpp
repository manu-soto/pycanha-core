#include "pycanha-core/gmm/scene/geometry_group_cutted.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <memory>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "pycanha-core/gmm/cutting/cutter.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/mesh/trimesh.hpp"
#include "pycanha-core/gmm/primitives/cone.hpp"
#include "pycanha-core/gmm/primitives/cube.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/primitives/sphere.hpp"
#include "pycanha-core/gmm/primitives/triangular_prism.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/gmm/scene/resolve.hpp"

namespace pycanha::gmm {

namespace {

[[nodiscard]] bool spans_full_turn(double start_angle,
                                   double end_angle) noexcept {
    return std::abs((end_angle - start_angle) - (2.0 * std::numbers::pi)) <=
           1.0e-6;
}

void validate_cutter(const std::shared_ptr<GeometryItem>& cutter) {
    if (cutter == nullptr) {
        throw std::invalid_argument("GeometryGroupCutted: null cutter");
    }
    if (cutter->owning_model() != nullptr) {
        throw std::invalid_argument(
            "GeometryGroupCutted: cutter is already registered with a model");
    }
    if (!is_closed_solid(cutter->primitive())) {
        throw std::invalid_argument(
            "GeometryGroupCutted: cutter primitive must be a closed solid "
            "(Sphere, Cylinder, Cone, Cube, TriangularPrism), of a full turn "
            "and not truncated");
    }
}

}  // namespace

bool is_closed_solid(const Primitive& primitive) noexcept {
    if (const auto* sphere = std::get_if<Sphere>(&primitive)) {
        return spans_full_turn(sphere->start_angle(), sphere->end_angle()) &&
               std::abs(sphere->base_truncation() + sphere->radius()) <=
                   1.0e-6 &&
               std::abs(sphere->apex_truncation() - sphere->radius()) <= 1.0e-6;
    }
    if (const auto* cylinder = std::get_if<Cylinder>(&primitive)) {
        return spans_full_turn(cylinder->start_angle(), cylinder->end_angle());
    }
    if (const auto* cone = std::get_if<Cone>(&primitive)) {
        return spans_full_turn(cone->start_angle(), cone->end_angle());
    }
    if (const auto* prism = std::get_if<TriangularPrism>(&primitive)) {
        return prism->is_valid();
    }
    return std::holds_alternative<Cube>(primitive);
}

GeometryGroupCutted::GeometryGroupCutted(
    std::string name, std::vector<std::shared_ptr<Geometry>> targets,
    std::vector<std::shared_ptr<GeometryItem>> cutters,
    CoordinateTransformation transform, const std::vector<CutSense>& cut_senses)
    : Geometry(std::move(name), std::move(transform)) {
    if (!cut_senses.empty() && cut_senses.size() != cutters.size()) {
        throw std::invalid_argument(
            "GeometryGroupCutted: cut_senses must have one entry per "
            "cutter or be empty");
    }
    for (auto& target : targets) {
        if (target == nullptr) {
            throw std::invalid_argument("GeometryGroupCutted: null target");
        }
        if (target->owning_model() != nullptr) {
            throw std::invalid_argument(
                "GeometryGroupCutted: target is already registered");
        }
        _targets.push_back(target);
        _all_children.push_back(std::move(target));
    }
    for (std::size_t index = 0; index < cutters.size(); ++index) {
        cut_with(std::move(cutters[index]), cut_senses.empty()
                                                ? CutSense::KeepOutside
                                                : cut_senses[index]);
    }
}

void GeometryGroupCutted::cut_with(std::shared_ptr<GeometryItem> cutter,
                                   const CutSense sense) {
    validate_cutter(cutter);
    if (std::ranges::find(_cutters, cutter) != _cutters.end()) {
        throw std::invalid_argument("GeometryGroupCutted: duplicate cutter");
    }
    if (_owning_model != nullptr) {
        _owning_model->adopt(cutter, *this);
    }
    _all_children.push_back(cutter);
    _cutters.push_back(std::move(cutter));
    _cut_senses.push_back(sense);
    on_geometry_mutated();
}

void GeometryGroupCutted::drop(const std::shared_ptr<Geometry>& child) {
    std::erase(_targets, child);
    if (const auto cutter = std::ranges::find(_cutters, child);
        cutter != _cutters.end()) {
        _cut_senses.erase(_cut_senses.begin() +
                          std::distance(_cutters.begin(), cutter));
        _cutters.erase(cutter);
    }
    std::erase(_all_children, child);
}

std::span<const std::shared_ptr<Geometry>> GeometryGroupCutted::targets()
    const noexcept {
    return _targets;
}

std::span<const std::shared_ptr<GeometryItem>> GeometryGroupCutted::cutters()
    const noexcept {
    return _cutters;
}

std::span<const CutSense> GeometryGroupCutted::cut_senses() const noexcept {
    return _cut_senses;
}

std::span<const std::shared_ptr<Geometry>> GeometryGroupCutted::children()
    const noexcept {
    return _all_children;
}

std::shared_ptr<const TriMeshD> GeometryGroupCutted::mesh_ptr() const {
    // Resolved with this group as the resolution root, so its own cutters and
    // any nested ones apply to the whole target subtree at once. Targets may
    // be any Geometry; only the items inside them produce faces.
    detail::renew_mesh(_walk_result, detail::resolve_subtree(*this));
    return _walk_result;
}

void GeometryGroupCutted::create_mesh() {
    for (const auto& target : _targets) {
        target->create_mesh();
    }
}

}  // namespace pycanha::gmm
