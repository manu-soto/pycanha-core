#include "pycanha-core/gmm/lumped_solid.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/disc.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_group.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"

namespace pycanha::gmm {

namespace {

constexpr double full_turn = 2.0 * std::numbers::pi;

void check_common(const std::string& name,
                  const std::array<std::size_t, 3>& cells,
                  const std::shared_ptr<BulkMaterial>& bulk) {
    if (cells[0] == 0U || cells[1] == 0U || cells[2] == 0U) {
        throw std::invalid_argument("LumpedSolid '" + name +
                                    "': every cell count must be at least 1");
    }
    if (bulk == nullptr) {
        throw std::invalid_argument("LumpedSolid '" + name +
                                    "': a lumped solid needs a bulk material");
    }
}

// A cylinder's placement: its axis, the start direction across it, the
// radius, and the cells' angle and length.
struct CylinderFrame {
    Point3D base;
    Vector3D axis;
    Vector3D unit;
    Vector3D radial;
    double radius = 0.0;
    double span = 0.0;
    double slice = 0.0;
    std::array<std::size_t, 3> cells{};

    [[nodiscard]] Vector3D direction(double angle) const {
        const Vector3D start = radial / radius;
        return (std::cos(angle) * start) +
               (std::sin(angle) * unit.cross(start));
    }
    // Inner and outer radius of ring k, ring 0 the outermost.
    [[nodiscard]] std::pair<double, double> ring(std::size_t k) const {
        const auto rings = static_cast<double>(cells[2]);
        return {radius * (rings - static_cast<double>(k) - 1.0) / rings,
                radius * (rings - static_cast<double>(k)) / rings};
    }
};

[[nodiscard]] CylinderFrame cylinder_frame(const LumpedSolid& solid) {
    const auto& points = solid.points();
    CylinderFrame frame;
    frame.base = points[0];
    frame.axis = points[1] - points[0];
    frame.unit = frame.axis.normalized();
    const Vector3D across = points[2] - points[0];
    frame.radial = across - (across.dot(frame.unit) * frame.unit);
    frame.radius = frame.radial.norm();
    frame.cells = solid.cells();
    frame.span = solid.sweep() / static_cast<double>(frame.cells[0]);
    frame.slice = frame.axis.norm() / static_cast<double>(frame.cells[1]);
    return frame;
}

[[nodiscard]] std::array<Vector3D, 3> box_steps(const LumpedSolid& solid) {
    const auto& points = solid.points();
    const auto& cells = solid.cells();
    std::array<Vector3D, 3> steps;
    for (std::size_t axis = 0; axis < 3U; ++axis) {
        steps.at(axis) = (points.at(axis + 1U) - points[0]) /
                         static_cast<double>(cells.at(axis));
    }
    return steps;
}

// The face of box cell `index` normal to `axis`, on its low or high side, its
// outward normal on side 1.
[[nodiscard]] Rectangle box_face(const LumpedSolid& solid,
                                 const std::array<Vector3D, 3>& steps,
                                 const std::array<std::size_t, 3>& index,
                                 std::size_t axis, bool high) {
    Point3D origin = solid.points()[0];
    for (std::size_t d = 0; d < 3U; ++d) {
        origin += static_cast<double>(index.at(d)) * steps.at(d);
    }
    if (high) {
        origin += steps.at(axis);
    }
    Vector3D edge_1 = steps.at((axis + 1U) % 3U);
    Vector3D edge_2 = steps.at((axis + 2U) % 3U);
    const Vector3D outward =
        high ? Vector3D{steps.at(axis)} : Vector3D{-steps.at(axis)};
    if (edge_1.cross(edge_2).dot(outward) < 0.0) {
        std::swap(edge_1, edge_2);
    }
    return {origin, origin + edge_1, origin + edge_2};
}

void box_surfaces(const LumpedSolid& solid,
                  std::vector<LumpedSolid::Surface>& out) {
    const std::array<Vector3D, 3> steps = box_steps(solid);
    const auto& cells = solid.cells();
    NodeNum number = solid.first_surface_node();
    for (const std::size_t axis : {2U, 1U, 0U}) {
        const std::size_t across_0 = axis == 0U ? 1U : 0U;
        const std::size_t across_1 = axis == 2U ? 1U : 2U;
        for (const bool high : {false, true}) {
            std::array<std::size_t, 3> index{};
            index.at(axis) = high ? cells.at(axis) - 1U : 0U;
            for (std::size_t b = 0; b < cells.at(across_1); ++b) {
                for (std::size_t a = 0; a < cells.at(across_0); ++a) {
                    index.at(across_0) = a;
                    index.at(across_1) = b;
                    out.push_back({.node = number,
                                   .primitive = box_face(solid, steps, index,
                                                         axis, high)});
                    number += solid.node_step();
                }
            }
        }
    }
}

// The curved faces of a cylinder's outer ring, direction 1 fastest.
void curved_surfaces(const LumpedSolid& solid, const CylinderFrame& frame,
                     NodeNum& number, std::vector<LumpedSolid::Surface>& out) {
    const std::size_t n1 = frame.cells[0];
    const std::size_t n2 = frame.cells[1];
    for (std::size_t j = 0; j < n2; ++j) {
        const Point3D low = frame.base + (static_cast<double>(j) /
                                          static_cast<double>(n2) * frame.axis);
        const Point3D high =
            frame.base + (static_cast<double>(j + 1U) /
                          static_cast<double>(n2) * frame.axis);
        for (std::size_t i = 0; i < n1; ++i) {
            out.push_back({.node = number,
                           .primitive = Cylinder(
                               low, high, low + frame.radial, frame.radius,
                               static_cast<double>(i) * frame.span,
                               static_cast<double>(i + 1U) * frame.span)});
            number += solid.node_step();
        }
    }
}

// A cylinder's base (its normal against the axis) or top, ring by ring from
// the outer one, direction 1 fastest.
void end_surfaces(const LumpedSolid& solid, const CylinderFrame& frame,
                  bool top, NodeNum& number,
                  std::vector<LumpedSolid::Surface>& out) {
    const std::size_t n1 = frame.cells[0];
    const std::size_t n3 = frame.cells[2];
    const Point3D centre = top ? solid.points()[1] : solid.points()[0];
    const Vector3D normal = top ? Vector3D{frame.unit} : Vector3D{-frame.unit};
    for (std::size_t k = 0; k < n3; ++k) {
        const auto [inner, outer] = frame.ring(k);
        for (std::size_t i = 0; i < n1; ++i) {
            // About the reversed axis of the base the angles run the other
            // way.
            const double low = static_cast<double>(i) * frame.span;
            const double high = static_cast<double>(i + 1U) * frame.span;
            out.push_back({.node = number,
                           .primitive = Disc(
                               centre, centre + normal, centre + frame.radial,
                               inner, outer, top ? low : full_turn - high,
                               top ? high : full_turn - low)});
            number += solid.node_step();
        }
    }
}

// A sector's flat face at its start angle or at its end, direction 2
// fastest, then ring by ring from the outer one.
void flat_surfaces(const LumpedSolid& solid, const CylinderFrame& frame,
                   bool at_end, NodeNum& number,
                   std::vector<LumpedSolid::Surface>& out) {
    const std::size_t n2 = frame.cells[1];
    const std::size_t n3 = frame.cells[2];
    const Vector3D direction = frame.direction(at_end ? solid.sweep() : 0.0);
    // Outward: against the sweep at the start angle, along it at its end.
    const Vector3D outward =
        (at_end ? 1.0 : -1.0) * frame.unit.cross(direction);
    for (std::size_t k = 0; k < n3; ++k) {
        const auto [inner, outer] = frame.ring(k);
        for (std::size_t j = 0; j < n2; ++j) {
            const Point3D corner = frame.base +
                                   (static_cast<double>(j) /
                                    static_cast<double>(n2) * frame.axis) +
                                   (inner * direction);
            Vector3D edge_1 = (outer - inner) * direction;
            Vector3D edge_2 = frame.axis / static_cast<double>(n2);
            if (edge_1.cross(edge_2).dot(outward) < 0.0) {
                std::swap(edge_1, edge_2);
            }
            out.push_back({.node = number,
                           .primitive = Rectangle(corner, corner + edge_1,
                                                  corner + edge_2)});
            number += solid.node_step();
        }
    }
}

void cylinder_surfaces(const LumpedSolid& solid,
                       std::vector<LumpedSolid::Surface>& out) {
    const CylinderFrame frame = cylinder_frame(solid);
    NodeNum number = solid.first_surface_node();
    curved_surfaces(solid, frame, number, out);
    end_surfaces(solid, frame, /*top=*/false, number, out);
    end_surfaces(solid, frame, /*top=*/true, number, out);
    if (solid.is_sector()) {
        flat_surfaces(solid, frame, /*at_end=*/false, number, out);
        flat_surfaces(solid, frame, /*at_end=*/true, number, out);
    }
}

}  // namespace

LumpedSolid LumpedSolid::box(std::string name, const Point3D& corner,
                             const Point3D& end_1, const Point3D& end_2,
                             const Point3D& end_3,
                             const std::array<std::size_t, 3>& cells,
                             NodeNum first_node, NodeNum node_step,
                             std::shared_ptr<BulkMaterial> bulk) {
    check_common(name, cells, bulk);
    const std::array<Vector3D, 3> edges{end_1 - corner, end_2 - corner,
                                        end_3 - corner};
    if (std::ranges::any_of(edges, [](const Vector3D& edge) {
            return edge.norm() <= LENGTH_TOL;
        })) {
        throw std::invalid_argument("LumpedSolid '" + name +
                                    "': a box edge has no length");
    }
    for (std::size_t a = 0; a < 3U; ++a) {
        for (std::size_t b = a + 1U; b < 3U; ++b) {
            if (std::abs(edges.at(a).normalized().dot(
                    edges.at(b).normalized())) > 1e-6) {
                throw std::invalid_argument(
                    "LumpedSolid '" + name +
                    "': the edges of a box must be orthogonal");
            }
        }
    }
    LumpedSolid solid;
    solid._name = std::move(name);
    solid._shape = Shape::Box;
    solid._points = {corner, end_1, end_2, end_3};
    solid._cells = cells;
    solid._first_node = first_node;
    solid._node_step = node_step;
    solid._bulk = std::move(bulk);
    return solid;
}

LumpedSolid LumpedSolid::cylinder(std::string name, const Point3D& base_centre,
                                  const Point3D& top_centre,
                                  const Point3D& radius_point,
                                  const std::array<std::size_t, 3>& cells,
                                  NodeNum first_node, NodeNum node_step,
                                  std::shared_ptr<BulkMaterial> bulk,
                                  const std::optional<Point3D>& end_point) {
    check_common(name, cells, bulk);
    const Vector3D axis = top_centre - base_centre;
    if (axis.norm() <= LENGTH_TOL) {
        throw std::invalid_argument("LumpedSolid '" + name +
                                    "': the axis of a cylinder has no length");
    }
    const Vector3D unit = axis.normalized();
    const auto across = [&](const Point3D& point) {
        const Vector3D offset = point - base_centre;
        return Vector3D{offset - (offset.dot(unit) * unit)};
    };
    const Vector3D start = across(radius_point);
    if (start.norm() <= LENGTH_TOL) {
        throw std::invalid_argument("LumpedSolid '" + name +
                                    "': the radius point is on the axis");
    }
    double turned = full_turn;
    if (end_point.has_value()) {
        const Vector3D end = across(*end_point);
        if (end.norm() <= LENGTH_TOL) {
            throw std::invalid_argument("LumpedSolid '" + name +
                                        "': the end point is on the axis");
        }
        // Counter-clockwise about the axis, in (0, 2 pi]: an end point on
        // the start direction closes the revolution.
        turned = std::atan2(start.cross(end).dot(unit), start.dot(end));
        if (turned <= 1e-12) {
            turned += full_turn;
        }
    }
    LumpedSolid solid;
    solid._name = std::move(name);
    solid._shape = Shape::Cylinder;
    solid._points = {base_centre, top_centre, radius_point,
                     end_point.value_or(radius_point)};
    solid._cells = cells;
    solid._first_node = first_node;
    solid._node_step = node_step;
    solid._bulk = std::move(bulk);
    solid._sweep = turned;
    return solid;
}

void LumpedSolid::set_bulk(std::shared_ptr<BulkMaterial> bulk) {
    if (bulk == nullptr) {
        throw std::invalid_argument("LumpedSolid '" + _name +
                                    "': a lumped solid needs a bulk material");
    }
    _bulk = std::move(bulk);
}

bool LumpedSolid::is_sector() const noexcept {
    return _shape == Shape::Cylinder && _sweep < full_turn - 1e-12;
}

NodeNum LumpedSolid::volume_node(std::size_t i, std::size_t j,
                                 std::size_t k) const noexcept {
    const auto cell =
        static_cast<NodeNum>(i + (_cells[0] * (j + (_cells[1] * k))));
    return _first_node + (_node_step * cell);
}

NodeNum LumpedSolid::first_surface_node() const noexcept {
    return _first_node + (_node_step * static_cast<NodeNum>(volume_count()));
}

std::vector<LumpedSolid::Cell> LumpedSolid::volume_cells() const {
    std::vector<Cell> volumes;
    volumes.reserve(volume_count());
    const auto [n1, n2, n3] = _cells;
    if (_shape == Shape::Box) {
        const std::array<Vector3D, 3> steps = box_steps(*this);
        const double volume =
            steps[0].norm() * steps[1].norm() * steps[2].norm();
        for (std::size_t k = 0; k < n3; ++k) {
            for (std::size_t j = 0; j < n2; ++j) {
                for (std::size_t i = 0; i < n1; ++i) {
                    const Point3D centre =
                        _points[0] +
                        ((static_cast<double>(i) + 0.5) * steps[0]) +
                        ((static_cast<double>(j) + 0.5) * steps[1]) +
                        ((static_cast<double>(k) + 0.5) * steps[2]);
                    volumes.push_back({.node = volume_node(i, j, k),
                                       .volume = volume,
                                       .centre = centre});
                }
            }
        }
        return volumes;
    }
    const CylinderFrame polar = cylinder_frame(*this);
    for (std::size_t k = 0; k < n3; ++k) {
        const auto [inner, outer] = polar.ring(k);
        const double volume = 0.5 * ((outer * outer) - (inner * inner)) *
                              polar.span * polar.slice;
        for (std::size_t j = 0; j < n2; ++j) {
            for (std::size_t i = 0; i < n1; ++i) {
                const Point3D centre =
                    polar.base +
                    ((static_cast<double>(j) + 0.5) / static_cast<double>(n2) *
                     polar.axis) +
                    (0.5 * (inner + outer) *
                     polar.direction((static_cast<double>(i) + 0.5) *
                                     polar.span));
                volumes.push_back({.node = volume_node(i, j, k),
                                   .volume = volume,
                                   .centre = centre});
            }
        }
    }
    return volumes;
}

std::vector<LumpedSolid::Surface> LumpedSolid::surfaces() const {
    std::vector<Surface> out;
    if (_shape == Shape::Box) {
        box_surfaces(*this, out);
    } else {
        cylinder_surfaces(*this, out);
    }
    return out;
}

std::shared_ptr<GeometryGroup> LumpedSolid::surface_group(
    const std::shared_ptr<OpticalMaterial>& optical) const {
    std::vector<std::shared_ptr<Geometry>> items;
    for (Surface& surface : surfaces()) {
        ThermalMesh mesh;
        mesh.set_node1_start(surface.node);
        mesh.set_node2_start(surface.node);
        mesh.set_side1_material(_bulk);
        mesh.set_side2_material(_bulk);
        if (optical != nullptr) {
            mesh.set_side1_optical(optical);
            mesh.set_side2_optical(optical);
        }
        mesh.set_radiative_active_side(ActiveSide::Side1);
        mesh.set_conductive_active_side(ActiveSide::None);
        items.push_back(std::make_shared<GeometryItem>(
            _name + "_s" + std::to_string(surface.node),
            std::move(surface.primitive), std::move(mesh)));
    }
    return std::make_shared<GeometryGroup>(_frame.empty() ? _name : _frame,
                                           std::move(items));
}

}  // namespace pycanha::gmm
