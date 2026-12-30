#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"

namespace pycanha::gmm {

class GeometryGroup;

/**
 * @brief A lumped-parameter solid: a box or a solid cylinder (or a sector of
 * one) cut into cells, as ESATAN-TMS's SOLID_RECTANGLE_POINTS and
 * SOLID_CYLINDER_POINTS with analysis_type "Lumped Parameter".
 *
 * Each cell is a volume node, with the cell's volume times the bulk's
 * density and specific heat and no area. Each cell face on the boundary is a
 * surface node, which radiates and has no capacity: a shell of the scene
 * tree (surface_group makes them). The conduction build adds the volume
 * nodes and every conductor between a solid's nodes (conduction::
 * lumped_solid_links).
 *
 * Node numbers: the volume nodes first, from first_node by node_step,
 * direction 1 fastest, then 2, then 3; then the surface nodes in the same
 * sequence, face by face (surfaces()).
 *
 * The points are in the frame of the scene geometry named by frame() --
 * the group that holds the solid's surfaces, which moves it with them -- or
 * in the root frame when there is none.
 */
class LumpedSolid {
  public:
    enum class Shape : std::uint8_t { Box, Cylinder };

    /**
     * @brief A box: a corner and the ends of its three edges from it (ESATAN
     * point1, point2, point4 and point5), directions 1, 2 and 3 along the
     * edges, @p cells cells along each.
     *
     * @throws std::invalid_argument for an edge of no length, edges that are
     *         not orthogonal, a cell count of zero or a null bulk.
     */
    [[nodiscard]] static LumpedSolid box(
        std::string name, const Point3D& corner, const Point3D& end_1,
        const Point3D& end_2, const Point3D& end_3,
        const std::array<std::size_t, 3>& cells, NodeNum first_node,
        NodeNum node_step, std::shared_ptr<BulkMaterial> bulk);

    /**
     * @brief A solid cylinder: the centre of its base, the centre of its top
     * and a point at its radius on the base (ESATAN point1, point2, point3).
     * Direction 1 runs around the axis, counter-clockwise from the radius
     * point, direction 2 along the axis and direction 3 inwards, the outer
     * ring first. With @p end_point (ESATAN point4) it is the sector from the
     * radius point to the end point, counter-clockwise about the axis.
     *
     * @throws std::invalid_argument for an axis of no length, a radius point
     *         on the axis, an end point on the axis, a cell count of zero or
     *         a null bulk.
     */
    [[nodiscard]] static LumpedSolid cylinder(
        std::string name, const Point3D& base_centre, const Point3D& top_centre,
        const Point3D& radius_point, const std::array<std::size_t, 3>& cells,
        NodeNum first_node, NodeNum node_step,
        std::shared_ptr<BulkMaterial> bulk,
        const std::optional<Point3D>& end_point = std::nullopt);

    [[nodiscard]] const std::string& name() const noexcept { return _name; }
    [[nodiscard]] Shape shape() const noexcept { return _shape; }
    /// Box: corner, end_1, end_2, end_3. Cylinder: base centre, top centre,
    /// radius point and, for a sector, end point (else the radius point).
    [[nodiscard]] const std::array<Point3D, 4>& points() const noexcept {
        return _points;
    }
    [[nodiscard]] const std::array<std::size_t, 3>& cells() const noexcept {
        return _cells;
    }
    [[nodiscard]] NodeNum first_node() const noexcept { return _first_node; }
    [[nodiscard]] NodeNum node_step() const noexcept { return _node_step; }
    [[nodiscard]] const std::shared_ptr<BulkMaterial>& bulk() const noexcept {
        return _bulk;
    }
    /// @throws std::invalid_argument for a null bulk.
    void set_bulk(std::shared_ptr<BulkMaterial> bulk);
    [[nodiscard]] const std::string& frame() const noexcept { return _frame; }
    void set_frame(std::string frame) noexcept { _frame = std::move(frame); }

    /// How a cylinder's cells conduct across the axis and along it. 0, the
    /// default: across the axis by the exact far-field conductances of each
    /// cell's section, an annular sector, and along it over the sector's
    /// exact area. N > 0: the section's field solved with linear triangles
    /// on an N x N polar mesh, and each end taken as the sector drawn with N
    /// facets -- ESATAN-TMS's discretisation, which takes N = 12, for a
    /// reader that must give its results. Around the axis and to a sector's
    /// flat faces the exact far field either way. A box ignores it.
    [[nodiscard]] std::size_t section_divisions() const noexcept {
        return _section_divisions;
    }
    void set_section_divisions(std::size_t divisions) noexcept {
        _section_divisions = divisions;
    }

    /// Cylinder: whether it is a sector, and its angle (2 pi for a whole
    /// one). Zero for a box.
    [[nodiscard]] bool is_sector() const noexcept;
    [[nodiscard]] double sweep() const noexcept { return _sweep; }

    [[nodiscard]] std::size_t volume_count() const noexcept {
        return _cells[0] * _cells[1] * _cells[2];
    }
    /// The volume node of cell (i, j, k).
    [[nodiscard]] NodeNum volume_node(std::size_t i, std::size_t j,
                                      std::size_t k) const noexcept;
    /// The first surface node, right after the volume nodes.
    [[nodiscard]] NodeNum first_surface_node() const noexcept;

    struct Cell {
        NodeNum node = 0;
        /// [m^3]
        double volume = 0.0;
        /// The cell's middle, in the solid's frame.
        Point3D centre{0.0, 0.0, 0.0};
    };
    /// Every volume cell, in node order.
    [[nodiscard]] std::vector<Cell> volume_cells() const;

    struct Surface {
        NodeNum node = 0;
        /// The face, its outward normal on side 1, in the solid's frame.
        Primitive primitive;
    };
    /**
     * @brief Every boundary face, in node order.
     *
     * A box: the faces normal to direction 3, low then high, then those
     * normal to direction 2 and to direction 1, each face's cells with the
     * lower direction fastest. A cylinder: the curved faces of the outer ring
     * (direction 1 fastest, then 2), the base and the top (direction 1
     * fastest, then 3, outer ring first) and, for a sector, the flat face at
     * the start angle and then the one at the end angle (direction 2
     * fastest, then 3).
     */
    [[nodiscard]] std::vector<Surface> surfaces() const;

    /**
     * @brief The scene group of the solid's surfaces: one item per surface
     * node, named "<name>_s<node>", that radiates from side 1, does not
     * conduct and has no thickness (so no capacity), with the solid's bulk
     * and @p optical on both sides. The group is named frame() when set, the
     * solid's name otherwise; add it to the model so the surfaces radiate.
     */
    [[nodiscard]] std::shared_ptr<GeometryGroup> surface_group(
        const std::shared_ptr<OpticalMaterial>& optical = nullptr) const;

  private:
    LumpedSolid() = default;

    std::string _name;
    Shape _shape = Shape::Box;
    std::array<Point3D, 4> _points{
        Point3D{0.0, 0.0, 0.0}, Point3D{0.0, 0.0, 0.0}, Point3D{0.0, 0.0, 0.0},
        Point3D{0.0, 0.0, 0.0}};
    std::array<std::size_t, 3> _cells{1U, 1U, 1U};
    NodeNum _first_node = 0;
    NodeNum _node_step = 1;
    std::shared_ptr<BulkMaterial> _bulk;
    std::string _frame;
    double _sweep = 0.0;
    std::size_t _section_divisions = 0U;
};

}  // namespace pycanha::gmm
