#include "pycanha-core/gmm/scene/geometry_item.hpp"

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/mesh/mesh_options.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/mesh/trimesh.hpp"
#include "pycanha-core/gmm/mesh/uv_mesher.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/scene_mesh_detail.hpp"

namespace pycanha::gmm {

GeometryItem::GeometryItem(std::string name, Primitive primitive,
                           ThermalMesh thermal_mesh,
                           CoordinateTransformation transform)
    : Geometry(std::move(name), std::move(transform)),
      _primitive(std::move(primitive)),
      _thermal_mesh(std::move(thermal_mesh)),
      _known_primitive(_primitive),
      _known_thermal_mesh(_thermal_mesh) {}

const Primitive& GeometryItem::primitive() const noexcept { return _primitive; }

const ThermalMesh& GeometryItem::thermal_mesh() const noexcept {
    return _thermal_mesh;
}

const std::optional<MeshOptions>& GeometryItem::mesh_options_override()
    const noexcept {
    return _mesh_options_override;
}

void GeometryItem::set_primitive(Primitive primitive) {
    _primitive = std::move(primitive);
    on_geometry_mutated();
}

void GeometryItem::set_thermal_mesh(ThermalMesh thermal_mesh) {
    _thermal_mesh = std::move(thermal_mesh);
    on_geometry_mutated();
}

void GeometryItem::set_mesh_options_override(
    std::optional<MeshOptions> mesh_options_override) {
    _mesh_options_override = mesh_options_override;
    on_geometry_mutated();
}

std::span<const std::shared_ptr<Geometry>> GeometryItem::children()
    const noexcept {
    return {};
}

MeshOptions GeometryItem::effective_options() const {
    if (_mesh_options_override.has_value()) {
        return *_mesh_options_override;
    }
    if (_owning_model != nullptr) {
        return _owning_model->default_mesh_options();
    }
    return MeshOptions{};
}

TriMeshD GeometryItem::build_mesh() const {
    const UvMesher mesher;
    _cached_options = effective_options();
    TriMeshD built = mesher.mesh(_primitive, _thermal_mesh, _cached_options);
    // Stamp provenance: a single primitive range spanning this item's faces.
    built.primitives.assign(
        1, TriMeshD::PrimitiveRange{
               .geometry_id = _id,
               .first_face_id = 0U,
               .last_face_id = built.nf() > 0U ? built.nf() - 2U : 0U});
    detail::apply_transform_in_place(built, _transform);
    return built;
}

std::shared_ptr<const TriMeshD> GeometryItem::mesh_ptr() const {
    notice_edits();
    if ((_cached_mesh == nullptr) ||
        _cached_options != effective_options()) {
        detail::renew_mesh(_cached_mesh, build_mesh());
    }
    return _cached_mesh;
}

void GeometryItem::create_mesh() {
    notice_edits();
    detail::renew_mesh(_cached_mesh, build_mesh());
}

void GeometryItem::invalidate_cache() const { _cached_mesh.reset(); }

bool GeometryItem::parts_edited() const {
    return Geometry::parts_edited() || _primitive != _known_primitive ||
           _thermal_mesh != _known_thermal_mesh ||
           _mesh_options_override != _known_mesh_options;
}

void GeometryItem::keep_parts() const {
    Geometry::keep_parts();
    _known_primitive = _primitive;
    _known_thermal_mesh = _thermal_mesh;
    _known_mesh_options = _mesh_options_override;
}

}  // namespace pycanha::gmm
