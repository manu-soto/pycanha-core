#pragma once

#include <memory>
#include <span>
#include <string>
#include <vector>

#include "pycanha-core/gmm/mesh/trimesh.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"

namespace pycanha::gmm {

// A transform applied to a collection of child geometries. Holds shared_ptr
// children directly. Does NOT cache: mesh() re-resolves the subtree with this
// group as the resolution root (see gmm/scene/resolve.hpp).
class GeometryGroup : public Geometry {
  public:
    explicit GeometryGroup(std::string name,
                           std::vector<std::shared_ptr<Geometry>> children = {},
                           CoordinateTransformation transform = {});

    // Appends a child. Throws std::invalid_argument on nullptr, a node already
    // registered with a model (owning_model() != nullptr), or a duplicate
    // handle. In a group that is part of a model the child becomes part of it
    // too, as GeometryModel::add with this group as the parent does.
    void add(std::shared_ptr<Geometry> child);

    // Removes `child` if present; returns true if it was a child. From a group
    // that is part of a model, it leaves the model as well.
    bool remove_child(const std::shared_ptr<Geometry>& child);

    [[nodiscard]] std::span<const std::shared_ptr<Geometry>> children()
        const noexcept override;
    [[nodiscard]] std::shared_ptr<const TriMeshD> mesh_ptr() const override;
    void create_mesh() override;

  protected:
    std::vector<std::shared_ptr<Geometry>> _children;

  private:
    friend class GeometryModel;

    // Takes `child` out of the list, and nothing else.
    bool drop(const std::shared_ptr<Geometry>& child);

    mutable std::shared_ptr<TriMeshD> _walk_result;
};

}  // namespace pycanha::gmm
