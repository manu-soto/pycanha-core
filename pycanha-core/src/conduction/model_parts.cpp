#include "pycanha-core/conduction/model_parts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cut_samples.hpp"
#include "engine_detail.hpp"
#include "far_field.hpp"
#include "joined_items.hpp"
#include "pycanha-core/conduction/cell_far_field.hpp"
#include "pycanha-core/conduction/links.hpp"
#include "pycanha-core/conduction/network_part.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/cutting/cut_mesh_ops.hpp"
#include "pycanha-core/gmm/edge_interface.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/lumped_solid.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/non_geometric_node.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry.hpp"
#include "pycanha-core/gmm/scene/geometry_group.hpp"
#include "pycanha-core/gmm/scene/geometry_group_cutted.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/gmm/scene/resolve.hpp"

namespace pycanha::conduction {

namespace {

using detail::EdgePiece;
using detail::report_diagnostic;

[[nodiscard]] bool follows_tables(const TmmBuildOptions& options) noexcept {
    return options.bulk_tables == BulkTables::FORMULAS;
}

// A network part assembled from loose nodes and conductors, which may repeat:
// nodes are merged by number (capacities summed, positions combined by their
// weights, the first one kept when none has a weight) and conductors summed
// per node pair, each law apart, into the sorted arrays a part holds.
class PartAssembler {
  public:
    // The position of `law` in the part's laws, CONSTANT first.
    [[nodiscard]] std::int32_t law(const BulkLaw& law) {
        if (_laws.empty()) {
            _laws.emplace_back();
        }
        const auto found = std::ranges::find(_laws, law);
        if (found != _laws.end()) {
            return static_cast<std::int32_t>(found - _laws.begin());
        }
        _laws.push_back(law);
        return static_cast<std::int32_t>(_laws.size() - 1U);
    }

    // A node, its capacity (or, under a SPECIFIC_HEAT law, its mass).
    void node(NodeNum number, double capacity, const Point3D& position,
              double weight, std::int32_t capacity_law = -1,
              double mass = 0.0) {
        _nodes.push_back({.number = number,
                          .capacity = capacity,
                          .position = position,
                          .weight = weight,
                          .law = capacity_law,
                          .mass = mass});
    }

    // A conductor, a constant one (law < 0) or the weight of a law.
    void coupling(NodeNum node_a, NodeNum node_b, double value,
                  std::int32_t law = -1) {
        if (node_a != node_b && (law >= 0 || value > 0.0)) {
            _couplings.push_back({.low = std::min(node_a, node_b),
                                  .high = std::max(node_a, node_b),
                                  .law = law,
                                  .value = value});
        }
    }

    [[nodiscard]] NetworkPart finish(TmmBuildReport report) {
        NetworkPart part;
        part.report = std::move(report);
        const bool laws = !_laws.empty();
        write_nodes(part, laws);
        write_couplings(part, laws);
        if (laws) {
            part.laws = std::move(_laws);
        }
        part.report.nodes_created = part.node_numbers.size();
        part.report.conductors_created = part.conductance.size();
        return part;
    }

  private:
    struct Node {
        NodeNum number;
        double capacity;
        Point3D position;
        double weight;
        std::int32_t law;
        double mass;
    };
    struct Coupling {
        NodeNum low;
        NodeNum high;
        std::int32_t law;
        double value;
    };

    void write_nodes(NetworkPart& part, bool laws) {
        std::ranges::stable_sort(_nodes, {},
                                 [](const Node& node) { return node.number; });
        for (std::size_t first = 0; first < _nodes.size();) {
            std::size_t last = first;
            double capacity = 0.0;
            double weight = 0.0;
            Point3D weighted = Point3D::Zero();
            std::vector<std::pair<std::int32_t, double>> masses;
            for (; last < _nodes.size() &&
                   _nodes[last].number == _nodes[first].number;
                 ++last) {
                const Node& piece = _nodes[last];
                capacity += piece.capacity;
                weight += piece.weight;
                weighted += piece.weight * piece.position;
                if (piece.law >= 0 && piece.mass > 0.0) {
                    masses.emplace_back(piece.law, piece.mass);
                }
            }
            const auto local =
                static_cast<std::int32_t>(part.node_numbers.size());
            const Point3D position = weight > 0.0 ? Point3D{weighted / weight}
                                                  : _nodes[first].position;
            part.node_numbers.push_back(_nodes[first].number);
            part.thermal_capacity.push_back(capacity);
            part.position_x.push_back(position.x());
            part.position_y.push_back(position.y());
            part.position_z.push_back(position.z());
            part.position_weight.push_back(weight);
            part.node_sides.push_back(0U);
            if (laws && !masses.empty()) {
                if (capacity > 0.0) {
                    masses.emplace_back(0, capacity);
                }
                std::ranges::sort(masses);
                for (std::size_t share = 0; share < masses.size(); ++share) {
                    if (share > 0 &&
                        masses[share - 1U].first == masses[share].first) {
                        part.capacity_shares.weight.back() +=
                            masses[share].second;
                        continue;
                    }
                    part.capacity_shares.push_back(local, masses[share].first,
                                                   masses[share].second);
                }
            }
            first = last;
        }
    }

    [[nodiscard]] static std::int32_t local_of(const NetworkPart& part,
                                               NodeNum number) {
        return static_cast<std::int32_t>(
            std::ranges::lower_bound(part.node_numbers, number) -
            part.node_numbers.begin());
    }

    // What each law adds to conductor `entry`: the couplings [first, last),
    // sorted by law, one share for each law.
    void write_shares(NetworkPart& part, std::int32_t entry, std::size_t first,
                      std::size_t last) const {
        auto& shares = part.conductance_shares;
        for (std::size_t share = first; share < last; ++share) {
            const Coupling& piece = _couplings[share];
            if (piece.law < 0) {
                continue;
            }
            if (!shares.empty() && shares.target.back() == entry &&
                shares.law.back() == piece.law) {
                shares.weight.back() += piece.value;
            } else {
                shares.push_back(entry, piece.law, piece.value);
            }
        }
    }

    void write_couplings(NetworkPart& part, bool laws) {
        std::ranges::stable_sort(_couplings, {}, [](const Coupling& coupling) {
            return std::tuple(coupling.low, coupling.high, coupling.law);
        });
        for (std::size_t first = 0; first < _couplings.size();) {
            std::size_t last = first;
            double constant = 0.0;
            bool follows = false;
            for (; last < _couplings.size() &&
                   _couplings[last].low == _couplings[first].low &&
                   _couplings[last].high == _couplings[first].high;
                 ++last) {
                if (_couplings[last].law < 0) {
                    constant += _couplings[last].value;
                } else {
                    follows = true;
                }
            }
            const auto entry =
                static_cast<std::int32_t>(part.conductance.size());
            part.coupling_index_1.push_back(
                local_of(part, _couplings[first].low));
            part.coupling_index_2.push_back(
                local_of(part, _couplings[first].high));
            part.conductance.push_back(constant);
            if (laws && follows) {
                if (constant > 0.0) {
                    part.conductance_shares.push_back(entry, 0, constant);
                }
                write_shares(part, entry, first, last);
            }
            first = last;
        }
    }

    std::vector<BulkLaw> _laws;
    std::vector<Node> _nodes;
    std::vector<Coupling> _couplings;
};

// A node's capacity from a bulk: a number, or the mass under the bulk's
// specific-heat law when it follows a table.
void bulk_node(PartAssembler& part, const gmm::BulkMaterial& bulk,
               double volume, NodeNum number, const Point3D& position,
               const TmmBuildOptions& options) {
    if (follows_tables(options) && !bulk.specific_heat_table().empty()) {
        const std::int32_t law =
            part.law(BulkLaw{.kind = BulkLaw::Kind::SPECIFIC_HEAT,
                             .tables = {bulk.specific_heat_table(), ""}});
        part.node(number, 0.0, position, 0.0, law, volume * bulk.get_density());
        return;
    }
    part.node(number, volume * bulk.get_density() * bulk.get_specific_heat(),
              position, 0.0);
}

// --- Lumped solid cylinders ------------------------------------------------

struct CylinderCells {
    double radius = 0.0;
    double span = 0.0;
    double slice = 0.0;
    std::size_t rings = 1U;

    [[nodiscard]] std::pair<double, double> ring(std::size_t k) const {
        const auto count = static_cast<double>(rings);
        return {radius * (count - static_cast<double>(k) - 1.0) / count,
                radius * (count - static_cast<double>(k)) / count};
    }
    [[nodiscard]] double ratio(std::size_t k) const {
        const auto [inner, outer] = ring(k);
        return inner / outer;
    }
};

[[nodiscard]] CylinderCells cylinder_cells(const gmm::LumpedSolid& solid) {
    const auto& points = solid.points();
    const Vector3D axis = points[1] - points[0];
    const Vector3D unit = axis.normalized();
    const Vector3D across = points[2] - points[0];
    const auto& cells = solid.cells();
    return CylinderCells{.radius = (across - (across.dot(unit) * unit)).norm(),
                         .span = solid.sweep() / static_cast<double>(cells[0]),
                         .slice = axis.norm() / static_cast<double>(cells[1]),
                         .rings = cells[2]};
}

[[nodiscard]] double series(double first, double second) noexcept {
    if (!(first > 0.0) || !(second > 0.0)) {
        return 0.0;
    }
    return 1.0 / ((1.0 / first) + (1.0 / second));
}

void add_link(std::vector<SolidLink>& links, NodeNum node_a, NodeNum node_b,
              double factor) {
    if (factor > 0.0 && std::isfinite(factor)) {
        links.push_back({.node_a = node_a, .node_b = node_b, .factor = factor});
    }
}

// What a solid cylinder's cells conduct by, per unit conductivity.
struct CylinderFactors {
    const gmm::LumpedSolid* solid = nullptr;
    CylinderCells cells;

    // A cell of ring k to its outer arc, or to its inner one.
    [[nodiscard]] double arc(std::size_t k, bool to_outer) const {
        return sector_arc_conductance(cells.span, cells.ratio(k), to_outer,
                                      solid->section_divisions());
    }
    // A cell of ring k to a straight edge.
    [[nodiscard]] double edge(std::size_t k, double angle) const {
        return detail::sector_edge_conductance(cells.ratio(k), angle);
    }
    // The end of a cell of ring k: the sector's area, or as N facets draw it.
    [[nodiscard]] double end_area(std::size_t k) const {
        const auto [inner, outer] = cells.ring(k);
        const double area =
            0.5 * ((outer * outer) - (inner * inner)) * cells.span;
        const std::size_t divisions = solid->section_divisions();
        if (divisions == 0U) {
            return area;
        }
        const double facet = cells.span / static_cast<double>(divisions);
        return area * std::sin(facet) / facet;
    }
};

// Cell (i, j, k) to its next neighbour along each direction there is one.
struct CellLinks {
    double along = 0.0;
    double across = 0.0;
    double around = 0.0;
};

void link_cell(const gmm::LumpedSolid& solid, std::size_t i, std::size_t j,
               std::size_t k, const CellLinks& factors,
               std::vector<SolidLink>& links) {
    const auto [n1, n2, n3] = solid.cells();
    const NodeNum here = solid.volume_node(i, j, k);
    if (j + 1U < n2) {
        add_link(links, here, solid.volume_node(i, j + 1U, k), factors.along);
    }
    if (k + 1U < n3) {
        add_link(links, here, solid.volume_node(i, j, k + 1U), factors.across);
    }
    if (i + 1U < n1) {
        add_link(links, here, solid.volume_node(i + 1U, j, k), factors.around);
    }
}

// Between a cylinder's cells: along the axis, across it (ring to ring) and
// around it, all the way round on a whole cylinder.
void cylinder_cell_links(const CylinderFactors& factors,
                         std::vector<SolidLink>& links) {
    const gmm::LumpedSolid& solid = *factors.solid;
    const auto [n1, n2, n3] = solid.cells();
    const double length = factors.cells.slice;
    const bool whole = !solid.is_sector();
    // Two cells of a whole revolution share both seams, each the
    // half-sectors either side of it, as on a disc.
    const double share = (whole && n1 == 2U) ? 0.5 : 1.0;
    for (std::size_t k = 0; k < n3; ++k) {
        CellLinks cell{.along = factors.end_area(k) / length,
                       .around = length * 0.5 *
                                 factors.edge(k, factors.cells.span * share)};
        if (k + 1U < n3) {
            cell.across =
                length * series(factors.arc(k, /*to_outer=*/false),
                                factors.arc(k + 1U, /*to_outer=*/true));
        }
        for (std::size_t j = 0; j < n2; ++j) {
            for (std::size_t i = 0; i < n1; ++i) {
                link_cell(solid, i, j, k, cell, links);
            }
            if (whole && n1 >= 2U) {
                add_link(links, solid.volume_node(n1 - 1U, j, k),
                         solid.volume_node(0U, j, k), cell.around);
            }
        }
    }
}

// To a cylinder's surface nodes, in their order: the curved faces of the
// outer ring, the base, the top and a sector's two flat faces.
void cylinder_face_links(const CylinderFactors& factors,
                         std::vector<SolidLink>& links) {
    const gmm::LumpedSolid& solid = *factors.solid;
    const auto [n1, n2, n3] = solid.cells();
    const double length = factors.cells.slice;
    const NodeNum step = solid.node_step();
    NodeNum face = solid.first_surface_node();
    const double curved = length * factors.arc(0U, /*to_outer=*/true);
    for (std::size_t j = 0; j < n2; ++j) {
        for (std::size_t i = 0; i < n1; ++i, face += step) {
            add_link(links, solid.volume_node(i, j, 0U), face, curved);
        }
    }
    for (const std::size_t j : {std::size_t{0}, n2 - 1U}) {
        for (std::size_t k = 0; k < n3; ++k) {
            const double factor = factors.end_area(k) / (0.5 * length);
            for (std::size_t i = 0; i < n1; ++i, face += step) {
                add_link(links, solid.volume_node(i, j, k), face, factor);
            }
        }
    }
    if (!solid.is_sector()) {
        return;
    }
    for (const std::size_t i : {std::size_t{0}, n1 - 1U}) {
        for (std::size_t k = 0; k < n3; ++k) {
            const double factor = length * factors.edge(k, factors.cells.span);
            for (std::size_t j = 0; j < n2; ++j, face += step) {
                add_link(links, solid.volume_node(i, j, k), face, factor);
            }
        }
    }
}

// The size of a box's cells along each direction.
[[nodiscard]] std::array<double, 3> box_sizes(const gmm::LumpedSolid& solid) {
    const auto& points = solid.points();
    const auto& cells = solid.cells();
    std::array<double, 3> sizes{};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
        sizes.at(axis) = (points.at(axis + 1U) - points[0]).norm() /
                         static_cast<double>(cells.at(axis));
    }
    return sizes;
}

// The area of a box cell's face normal to `axis`.
[[nodiscard]] double face_area(const std::array<double, 3>& sizes,
                               std::size_t axis) {
    return sizes.at((axis + 1U) % 3U) * sizes.at((axis + 2U) % 3U);
}

void box_cell_links(const gmm::LumpedSolid& solid,
                    const std::array<double, 3>& sizes,
                    std::vector<SolidLink>& links) {
    const auto [n1, n2, n3] = solid.cells();
    for (std::size_t k = 0; k < n3; ++k) {
        for (std::size_t j = 0; j < n2; ++j) {
            for (std::size_t i = 0; i < n1; ++i) {
                link_cell(solid, i, j, k,
                          CellLinks{.along = face_area(sizes, 1U) / sizes[1],
                                    .across = face_area(sizes, 2U) / sizes[2],
                                    .around = face_area(sizes, 0U) / sizes[0]},
                          links);
            }
        }
    }
}

// From a box's cells to its faces, in the surface nodes' order.
void box_face_links(const gmm::LumpedSolid& solid,
                    const std::array<double, 3>& sizes,
                    std::vector<SolidLink>& links) {
    const auto& cells = solid.cells();
    NodeNum face = solid.first_surface_node();
    for (const std::size_t axis : {2U, 1U, 0U}) {
        const std::size_t across_0 = axis == 0U ? 1U : 0U;
        const std::size_t across_1 = axis == 2U ? 1U : 2U;
        const double factor = face_area(sizes, axis) / (0.5 * sizes.at(axis));
        for (const bool high : {false, true}) {
            std::array<std::size_t, 3> index{};
            index.at(axis) = high ? cells.at(axis) - 1U : 0U;
            for (std::size_t b = 0; b < cells.at(across_1); ++b) {
                for (std::size_t a = 0; a < cells.at(across_0); ++a) {
                    index.at(across_0) = a;
                    index.at(across_1) = b;
                    links.push_back({.node_a = solid.volume_node(
                                         index[0], index[1], index[2]),
                                     .node_b = face,
                                     .factor = factor});
                    face += solid.node_step();
                }
            }
        }
    }
}

// --- Frames -----------------------------------------------------------------

// The frame of the scene geometry named `name` (its own frame to the root
// frame), or the root's when no geometry has that name.
[[nodiscard]] gmm::CoordinateTransformation frame_of(
    const gmm::GeometryGroup& root, const std::string& name) {
    struct Visit {
        std::reference_wrapper<const gmm::Geometry> node;
        gmm::CoordinateTransformation to_root;
    };
    std::vector<Visit> stack{{.node = root, .to_root = root.transform()}};
    while (!stack.empty()) {
        const Visit visit = stack.back();
        stack.pop_back();
        const gmm::Geometry& node = visit.node;
        if (!name.empty() && node.name() == name) {
            return visit.to_root;
        }
        const auto* cut = dynamic_cast<const gmm::GeometryGroupCutted*>(&node);
        const auto children = cut != nullptr ? cut->targets() : node.children();
        std::ranges::transform(
            children, std::back_inserter(stack), [&visit](const auto& child) {
                return Visit{
                    .node = *child,
                    .to_root = child->transform().compose(visit.to_root)};
            });
    }
    return root.transform();
}

// --- Edge interfaces --------------------------------------------------------

// The straight stretch an interface joins, in the root frame.
struct Stretch {
    Point3D start{0.0, 0.0, 0.0};
    Vector3D direction{1.0, 0.0, 0.0};
    double length = 0.0;

    [[nodiscard]] double along(const Point3D& point) const {
        return (point - start).dot(direction);
    }
    // How far apart two points of the stretch may be and still be one: the
    // points of a model file carry six or seven significant digits, so an
    // interface's ends and the items' edges agree to about that.
    [[nodiscard]] double tolerance() const {
        return 1e-6 * std::max(length, 1.0);
    }
    // Whether a point lies on the stretch's line.
    [[nodiscard]] bool holds(const Point3D& point) const {
        const Vector3D offset = point - start;
        return (offset - (offset.dot(direction) * direction)).norm() <=
               tolerance();
    }
};

// One conducting layer of a cell along a joined edge: its node, its point on
// the edge and what its sheets give.
struct Layer {
    NodeNum node = gmm::NO_NODE;
    Point3D middle{0.0, 0.0, 0.0};
    /// Sum of k t over the sheets with a number conductivity: times the
    /// cell's factor, the layer's half-conductance.
    double conductance = 0.0;
    /// Sum of k t over every sheet, each by its number: what the layer gives
    /// when it cannot follow its table.
    double numbers = 0.0;
    /// The one sheet that follows a table, else empty: its table and t.
    std::string table;
    double table_thickness = 0.0;
    /// More than one sheet with a table, or a table beside a number: the
    /// layer's conductance cannot be one layer of a formula.
    bool mixed = false;
};

// One cell along a joined edge: its pieces of the stretch and its conducting
// layers. A cell with one node (on both sides, or conducting on one side
// only) is one layer, its sheets summed. A cell whose two sides carry
// different nodes is two, side 1 then side 2, each joined on its own: to the
// other cell's one layer, or to its layer on the same face of the sheet
// (ESATAN's inter-shell conductors, Workbench User Manual 8.1.5.4: each layer
// with its own thickness, the one-layer cell with all of its own in each
// conductor).
struct JoinedCell {
    /// What it has of the stretch, in order: its whole piece of the edge, or
    /// what the cuts of its item leave of it.
    std::vector<EdgePiece> pieces;
    /// The half-conductance to all of them per unit k t.
    double factor = 0.0;
    /// Which points of the root frame the cuts keep, when they take part of
    /// the cell; else null.
    const PointFilter* kept = nullptr;
    /// For the far field to part of its edge: where the edge starts and ends
    /// on the stretch, and the corners of a flat cell (EdgeCell::flat) in the
    /// root frame, its edge from corners[3] to corners[2]. A curved cell has
    /// its far field, as the cuts leave it, to pieces of the edge: fractions
    /// from its start to its end.
    double edge_start = 0.0;
    double edge_end = 0.0;
    bool flat = false;
    std::array<Point3D, 4> corners{};
    std::function<double(std::span<const EdgePiece>)> curved;
    std::array<Layer, 2> layers{};
    bool split = false;
    /// Which way side 1 turns about the stretch: the sign of (into the cell
    /// x side-1 normal) . stretch direction, 0 when it cannot be told. Two
    /// cells of one continuous sheet have opposite signs.
    int orientation = 0;
};

// One conducting sheet of a cell: a side that conducts, with a bulk, a
// thickness and a node.
struct Sheet {
    NodeNum node = gmm::NO_NODE;
    double thickness = 0.0;
    const gmm::BulkMaterial* bulk = nullptr;
    bool table = false;
};

[[nodiscard]] std::optional<Sheet> sheet_of(const gmm::ThermalMesh& mesh,
                                            MeshIndex i, MeshIndex j,
                                            unsigned side,
                                            const TmmBuildOptions& options) {
    const auto& bulk =
        side == 1U ? mesh.get_side1_material() : mesh.get_side2_material();
    const double thickness =
        side == 1U ? mesh.get_side1_thick() : mesh.get_side2_thick();
    const NodeNum node = mesh.node_of(i, j, side);
    if (!mesh.is_conductive_active(side) || bulk == nullptr ||
        thickness <= 0.0 || node == gmm::NO_NODE) {
        return std::nullopt;
    }
    const bool table =
        follows_tables(options) && !bulk->conductivity_table().empty();
    if (!table && bulk->get_conductivity() <= 0.0) {
        return std::nullopt;
    }
    return Sheet{.node = node,
                 .thickness = thickness,
                 .bulk = bulk.get(),
                 .table = table};
}

void add_sheet(Layer& layer, const Sheet& sheet) {
    layer.node = sheet.node;
    const double number = sheet.thickness * sheet.bulk->get_conductivity();
    layer.numbers += number;
    if (sheet.table) {
        layer.mixed =
            layer.mixed || !layer.table.empty() || layer.conductance > 0.0;
        layer.table = sheet.bulk->conductivity_table();
        layer.table_thickness = sheet.thickness;
        return;
    }
    layer.mixed = layer.mixed || !layer.table.empty();
    layer.conductance += number;
}

// The sign of (into face pair (i, j) x its side-1 normal) . the stretch's
// direction, all in the root frame; 0 when the geometry cannot tell.
[[nodiscard]] int side_orientation(const gmm::GeometryItem& item,
                                   const gmm::CoordinateTransformation& to_root,
                                   MeshIndex i, MeshIndex j,
                                   const EdgeCell& edge,
                                   const Stretch& stretch) {
    const auto dir1 = item.thermal_mesh().get_dir1_mesh();
    const auto dir2 = item.thermal_mesh().get_dir2_mesh();
    const auto at = [](const auto& cuts, MeshIndex index) {
        const auto k = static_cast<std::size_t>(index);
        return 0.5 * (cuts[k] + cuts[k + 1U]);
    };
    const Point2D centre{at(dir1, i), at(dir2, j)};
    const Point3D local =
        gmm::cutting::point_at_fractions(item.primitive(), centre);
    const Vector3D normal =
        gmm::cutting::normal_at_fractions(item.primitive(), centre);
    const Point3D inside = to_root.apply(local);
    const Vector3D side1 = to_root.apply(local + normal) - inside;
    const Vector3D into = inside - edge.middle;
    const double sense = into.cross(side1).dot(stretch.direction);
    if (std::abs(sense) <= 1e-9 * into.norm()) {
        return 0;
    }
    return sense > 0.0 ? 1 : -1;
}

// The joined cell of one edge cell, from its conducting sheets: none when it
// has none.
[[nodiscard]] std::optional<JoinedCell> joined_cell(
    const gmm::GeometryItem& item, const gmm::CoordinateTransformation& to_root,
    const EdgeCell& edge, const Stretch& stretch,
    const TmmBuildOptions& options) {
    const gmm::ThermalMesh& mesh = item.thermal_mesh();
    const std::size_t dir1_face_pairs = mesh.get_dir1_mesh().size() - 1U;
    const auto i = static_cast<MeshIndex>(edge.face_pair % dir1_face_pairs);
    const auto j = static_cast<MeshIndex>(edge.face_pair / dir1_face_pairs);
    const std::array<std::optional<Sheet>, 2> sheets{
        sheet_of(mesh, i, j, 1U, options), sheet_of(mesh, i, j, 2U, options)};
    const auto& below = sheets[0];
    const auto& above = sheets[1];
    if (!below.has_value() && !above.has_value()) {
        return std::nullopt;
    }
    const double first = stretch.along(edge.ends[0]);
    const double second = stretch.along(edge.ends[1]);
    JoinedCell cell{
        .pieces = {{std::min(first, second), std::max(first, second)}},
        .factor = edge.factor,
        .edge_start = edge.flat ? stretch.along(edge.corners[3]) : first,
        .edge_end = edge.flat ? stretch.along(edge.corners[2]) : second,
        .flat = edge.flat,
        .corners = edge.corners};
    cell.split =
        below.has_value() && above.has_value() && below->node != above->node;
    for (std::size_t side = 0; side < 2U; ++side) {
        if (const auto& sheet = sheets.at(side); sheet.has_value()) {
            Layer& layer = cell.layers.at(cell.split ? side : 0U);
            layer.middle = edge.middle;
            add_sheet(layer, *sheet);
        }
    }
    if (cell.split) {
        cell.orientation = side_orientation(item, to_root, i, j, edge, stretch);
    }
    return cell;
}

// The cells of one grid edge of `item`, in the root frame, when every point of
// the edge lies on the stretch's line; none otherwise.
[[nodiscard]] std::vector<EdgeCell> cells_on_stretch(
    const gmm::GeometryItem& item, const gmm::CoordinateTransformation& to_root,
    unsigned direction, bool at_end, const Stretch& stretch) {
    std::vector<EdgeCell> cells = boundary_edge_cells(
        item.primitive(), item.thermal_mesh(), direction, at_end);
    const auto placed = [&to_root](const Point3D& point) {
        return to_root.apply(point);
    };
    for (EdgeCell& cell : cells) {
        std::ranges::transform(cell.ends, cell.ends.begin(), placed);
        cell.middle = placed(cell.middle);
        std::ranges::transform(cell.corners, cell.corners.begin(), placed);
        if (!stretch.holds(cell.ends[0]) || !stretch.holds(cell.ends[1]) ||
            !stretch.holds(cell.middle)) {
            return {};
        }
    }
    return cells;
}

// An item an interface names: where it is, and what the cuts leave of its face
// pairs (empty when it is not cut).
struct JoinedItem {
    const gmm::detail::ResolvedTarget* target = nullptr;
    const CutFacePairs* cut = nullptr;
};

// Takes from a cell what the cuts of its item take: the pieces of its edge
// and its half-conductance to what is left of them. Returns false when nothing
// is left to join.
[[nodiscard]] bool trim(JoinedCell& cell, const EdgeCell& edge,
                        const JoinedItem& joined, unsigned direction,
                        bool at_end, const Stretch& stretch) {
    const CutFacePairs& cut = *joined.cut;
    if (cut.fraction.empty()) {
        return true;
    }
    const double left =
        cut.fraction.at(static_cast<std::size_t>(edge.face_pair));
    if (left <= detail::removed_fraction) {
        return false;
    }
    if (left >= 1.0 - detail::removed_fraction) {
        return true;
    }
    const gmm::GeometryItem& item = joined.target->item;
    const detail::KeptEdge kept = detail::kept_edge(
        item.primitive(), item.thermal_mesh(), direction, at_end,
        edge.face_pair, [&](const Point3D& point) {
            return cut.kept(joined.target->to_root.apply(point));
        });
    const double first = stretch.along(edge.ends[0]);
    const double second = stretch.along(edge.ends[1]);
    cell.pieces.clear();
    for (const EdgePiece& piece : kept.pieces) {
        const double low = first + (piece[0] * (second - first));
        const double high = first + (piece[1] * (second - first));
        cell.pieces.push_back({std::min(low, high), std::max(low, high)});
    }
    std::ranges::sort(cell.pieces);
    cell.factor = kept.factor;
    cell.kept = &cut.kept;
    return cell.factor > 0.0;
}

// The far field of a curved cell, as the cuts of its item leave it, to pieces
// of its edge.
[[nodiscard]] std::function<double(std::span<const EdgePiece>)>
curved_far_field(const JoinedCell& cell, MeshIndex face_pair,
                 const JoinedItem& joined, unsigned direction, bool at_end) {
    const gmm::detail::ResolvedTarget* target = joined.target;
    PointFilter kept;
    if (cell.kept != nullptr) {
        kept = [target, in_root = cell.kept](const Point3D& point) {
            return (*in_root)(target->to_root.apply(point));
        };
    }
    return [target, direction, at_end, face_pair,
            kept = std::move(kept)](std::span<const EdgePiece> pieces) {
        const gmm::GeometryItem& item = target->item;
        return detail::edge_far_field(item.primitive(), item.thermal_mesh(),
                                      direction, at_end, face_pair, pieces,
                                      kept);
    };
}

// The cells of an item along the stretch: those of every grid edge whose
// points all lie on its line, as the item's cuts leave them.
[[nodiscard]] std::vector<JoinedCell> joined_cells(
    const JoinedItem& joined, const Stretch& stretch,
    const TmmBuildOptions& options) {
    const gmm::GeometryItem& item = joined.target->item;
    const gmm::CoordinateTransformation& to_root = joined.target->to_root;
    std::vector<JoinedCell> cells;
    for (const unsigned direction : {1U, 2U}) {
        for (const bool at_end : {false, true}) {
            for (const EdgeCell& edge :
                 cells_on_stretch(item, to_root, direction, at_end, stretch)) {
                std::optional<JoinedCell> cell =
                    joined_cell(item, to_root, edge, stretch, options);
                if (!cell.has_value() ||
                    !trim(*cell, edge, joined, direction, at_end, stretch)) {
                    continue;
                }
                if (!cell->flat) {
                    cell->curved = curved_far_field(*cell, edge.face_pair,
                                                    joined, direction, at_end);
                }
                cells.push_back(std::move(*cell));
            }
        }
    }
    return cells;
}

// A layer and the half-conductance per unit k t of its cell to the piece of
// edge it is joined over.
struct Half {
    const Layer* layer = nullptr;
    double factor = 0.0;
};

// The term of a THROUGH law that a half gives: 1 / g = thickness / k.
void law_term(const Half& half, std::size_t term, BulkLaw& law) {
    if (!half.layer->table.empty()) {
        law.tables.at(term) = half.layer->table;
        law.thickness.at(term) =
            1.0 / (half.factor * half.layer->table_thickness);
    } else {
        law.thickness.at(term) = 1.0;
        law.conductivity.at(term) = half.factor * half.layer->conductance;
    }
}

// The pieces of the stretch that two cells share.
[[nodiscard]] std::vector<EdgePiece> shared_pieces(const JoinedCell& cell_a,
                                                   const JoinedCell& cell_b,
                                                   const Stretch& stretch) {
    std::vector<EdgePiece> shared;
    for (const EdgePiece& piece_a : cell_a.pieces) {
        for (const EdgePiece& piece_b : cell_b.pieces) {
            const double low = std::max({piece_a[0], piece_b[0], 0.0});
            const double high =
                std::min({piece_a[1], piece_b[1], stretch.length});
            if (high - low > stretch.tolerance()) {
                shared.push_back({low, high});
            }
        }
    }
    return shared;
}

// Whether what a cell shares is all it has of the stretch.
[[nodiscard]] bool shares_all(const JoinedCell& cell,
                              const std::vector<EdgePiece>& shared,
                              const Stretch& stretch) {
    return std::ranges::equal(
        cell.pieces, shared, [&](const EdgePiece& own, const EdgePiece& part) {
            return std::abs(own[0] - part[0]) <= stretch.tolerance() &&
                   std::abs(own[1] - part[1]) <= stretch.tolerance();
        });
}

// A cell's far field, or that of what the cuts leave of it, to part of its
// edge (ESATAN's way across an interface whose meshes do not match).
[[nodiscard]] double partial_factor(const JoinedCell& cell,
                                    const std::vector<EdgePiece>& shared) {
    const double span = cell.edge_end - cell.edge_start;
    if (std::abs(span) <= 0.0) {
        return 0.0;
    }
    std::vector<EdgePiece> pieces;
    for (const EdgePiece& piece : shared) {
        const double first =
            std::clamp((piece[0] - cell.edge_start) / span, 0.0, 1.0);
        const double second =
            std::clamp((piece[1] - cell.edge_start) / span, 0.0, 1.0);
        if (first != second) {
            pieces.push_back(
                {std::min(first, second), std::max(first, second)});
        }
    }
    if (!cell.flat) {
        return cell.curved(pieces);
    }
    return detail::far_field_to_pieces(
        cell.corners, pieces,
        cell.kept != nullptr ? *cell.kept : PointFilter{});
}

// The conductor joining two layers, their halves in series: a formula when
// one follows a table and both can be one term of it. Returns false when a
// table had to give way to the materials' numbers.
bool join_layers(const Half& half_a, const Half& half_b, PartAssembler& part) {
    const Layer& layer_a = *half_a.layer;
    const Layer& layer_b = *half_b.layer;
    part.node(layer_a.node, 0.0, layer_a.middle, 0.0);
    part.node(layer_b.node, 0.0, layer_b.middle, 0.0);
    const bool tables = !layer_a.table.empty() || !layer_b.table.empty();
    if (tables && !layer_a.mixed && !layer_b.mixed) {
        // Term 0 reads the lower-numbered node.
        const bool a_first = layer_a.node < layer_b.node;
        BulkLaw law{.kind = BulkLaw::Kind::THROUGH};
        law_term(a_first ? half_a : half_b, 0U, law);
        law_term(a_first ? half_b : half_a, 1U, law);
        part.coupling(layer_a.node, layer_b.node, 1.0, part.law(law));
        return true;
    }
    part.coupling(layer_a.node, layer_b.node,
                  series(half_a.factor * layer_a.numbers,
                         half_b.factor * layer_b.numbers));
    return !tables;
}

// What an interface's pairs of cells came to.
struct JointCount {
    std::size_t joined = 0;
    std::size_t partial = 0;
    std::size_t numbers_only = 0;
    /// Pairs of split cells whose faces could not be matched: joined side 1
    /// to side 1.
    std::size_t unmatched_faces = 0;
    /// Pairs of layers that carry one node: nothing to join.
    std::size_t same_node = 0;
};

using LayerPair = std::pair<const Layer*, const Layer*>;

// The layers two cells that share a whole edge join: one to one; each layer
// of a split cell to the other's one layer; or face to face when both are
// split, side 1 to side 1 when they turn opposite ways about the stretch (one
// continuous sheet), side 1 to side 2 otherwise.
[[nodiscard]] std::array<std::optional<LayerPair>, 2> layer_pairs(
    const JoinedCell& cell_a, const JoinedCell& cell_b, JointCount& count) {
    const auto& [a0, a1] = cell_a.layers;
    const auto& [b0, b1] = cell_b.layers;
    if (!cell_a.split && !cell_b.split) {
        return {LayerPair{&a0, &b0}, std::nullopt};
    }
    if (cell_a.split != cell_b.split) {
        return cell_a.split
                   ? std::array<std::optional<LayerPair>, 2>{LayerPair{&a0,
                                                                       &b0},
                                                             LayerPair{&a1,
                                                                       &b0}}
                   : std::array<std::optional<LayerPair>, 2>{
                         LayerPair{&a0, &b0}, LayerPair{&a0, &b1}};
    }
    const int turn = cell_a.orientation * cell_b.orientation;
    count.unmatched_faces += turn == 0 ? 1U : 0U;
    if (turn > 0) {
        return {LayerPair{&a0, &b1}, LayerPair{&a1, &b0}};
    }
    return {LayerPair{&a0, &b0}, LayerPair{&a1, &b1}};
}

// Joins two cells over what they share, each with its half-conductance per
// unit k t to it.
void join_pair(const JoinedCell& cell_a, double factor_a,
               const JoinedCell& cell_b, double factor_b, PartAssembler& part,
               JointCount& count) {
    for (const std::optional<LayerPair>& pair :
         layer_pairs(cell_a, cell_b, count)) {
        if (!pair.has_value()) {
            continue;
        }
        if (pair->first->node == pair->second->node) {
            ++count.same_node;
            continue;
        }
        ++count.joined;
        count.numbers_only +=
            join_layers(Half{.layer = pair->first, .factor = factor_a},
                        Half{.layer = pair->second, .factor = factor_b}, part)
                ? 0U
                : 1U;
    }
}

// Joins two cells over what they share of the stretch, each with its far field
// to it. Two whole cells whose edges differ take it on the same grid; a cell
// that shares all a cut leaves of its edge takes the one it came with. Counts
// the pair as refused when a cell has none to what it shares.
void join_cells(const JoinedCell& cell_a, const JoinedCell& cell_b,
                const std::vector<EdgePiece>& shared, const Stretch& stretch,
                PartAssembler& part, JointCount& count) {
    const bool all_a = shares_all(cell_a, shared, stretch);
    const bool all_b = shares_all(cell_b, shared, stretch);
    const bool cut = cell_a.kept != nullptr || cell_b.kept != nullptr;
    const double factor_a = all_a && (all_b || cut)
                                ? cell_a.factor
                                : partial_factor(cell_a, shared);
    const double factor_b = all_b && (all_a || cut)
                                ? cell_b.factor
                                : partial_factor(cell_b, shared);
    if (factor_a > 0.0 && factor_b > 0.0) {
        join_pair(cell_a, factor_a, cell_b, factor_b, part, count);
        return;
    }
    ++count.partial;
}

// Whether a cell has a stretch of its own on [0, length].
[[nodiscard]] bool on_stretch(const JoinedCell& cell, const Stretch& stretch) {
    return std::ranges::any_of(cell.pieces, [&](const EdgePiece& piece) {
        return std::min(piece[1], stretch.length) - std::max(piece[0], 0.0) >
               stretch.tolerance();
    });
}

// What the pairs of cells of the two sides came to, joining those that share
// some of the stretch. `alone` counts the cells on the stretch that share no
// part of it with a cell of the other side.
[[nodiscard]] JointCount join_overlapping(const std::vector<JoinedCell>& side_a,
                                          const std::vector<JoinedCell>& side_b,
                                          const Stretch& stretch,
                                          PartAssembler& part,
                                          std::size_t& alone) {
    JointCount count;
    std::vector<bool> b_met(side_b.size(), false);
    for (const JoinedCell& cell_a : side_a) {
        bool a_met = false;
        for (std::size_t k = 0; k < side_b.size(); ++k) {
            const std::vector<EdgePiece> shared =
                shared_pieces(cell_a, side_b[k], stretch);
            if (shared.empty()) {
                continue;
            }
            a_met = true;
            b_met[k] = true;
            join_cells(cell_a, side_b[k], shared, stretch, part, count);
        }
        alone += !a_met && on_stretch(cell_a, stretch) ? 1U : 0U;
    }
    for (std::size_t k = 0; k < side_b.size(); ++k) {
        alone += !b_met[k] && on_stretch(side_b[k], stretch) ? 1U : 0U;
    }
    return count;
}

// The diagnostic of an interface that joined fewer cells than it holds.
void report_unjoined(const gmm::EdgeInterface& joint,
                     const std::vector<JoinedCell>& side_a,
                     const std::vector<JoinedCell>& side_b,
                     const JointCount& count, std::size_t alone,
                     TmmBuildReport& report) {
    std::string why;
    if (side_a.empty() || side_b.empty()) {
        why = "; no straight edge of '" +
              (side_a.empty() ? joint.first : joint.second) +
              "' conducts along its stretch";
    }
    if (alone > 0U) {
        why += "; " + std::to_string(alone) +
               " cells along the stretch face no conducting cell of the other "
               "item";
    }
    // Cells that carry one node on both items have nothing to join.
    if ((count.joined == 0U && count.same_node == 0U) || alone > 0U) {
        report_diagnostic(report, DiagnosticCode::UnjoinedInterface, joint.name,
                          "edge interface '" + joint.name + "' joined " +
                              std::to_string(count.joined) + " pairs of cells" +
                              why);
    }
}

void report_joint(const gmm::EdgeInterface& joint,
                  const std::vector<JoinedCell>& side_a,
                  const std::vector<JoinedCell>& side_b,
                  const JointCount& count, std::size_t alone,
                  TmmBuildReport& report) {
    const std::string name = "edge interface '" + joint.name + "'";
    if (count.partial > 0U) {
        report_diagnostic(report, DiagnosticCode::PartialEdgeInterface,
                          joint.name,
                          name + ": " + std::to_string(count.partial) +
                              " pairs of cells share part of an edge only and "
                              "are not joined: one of them has no far field to "
                              "that part");
    }
    report_unjoined(joint, side_a, side_b, count, alone, report);
    if (count.unmatched_faces > 0U) {
        report_diagnostic(
            report, DiagnosticCode::UnjoinedInterface, joint.name,
            name + ": " + std::to_string(count.unmatched_faces) +
                " pairs of cells with a node on each side could not tell their "
                "faces apart; side 1 is joined to side 1");
    }
    if (count.numbers_only > 0U) {
        report_diagnostic(
            report, DiagnosticCode::TableFormulaSkipped, joint.name,
            name + ": " + std::to_string(count.numbers_only) +
                " conductors join cells with several conducting sheets and a "
                "conductivity table; they keep the materials' numbers");
    }
}

using TargetsByName = std::unordered_map<std::string, JoinedItem>;

// The two items an interface names, or a diagnostic for the one missing.
[[nodiscard]] std::optional<std::pair<JoinedItem, JoinedItem>> joint_targets(
    const gmm::EdgeInterface& joint, const TargetsByName& targets,
    TmmBuildReport& report) {
    const auto first = targets.find(joint.first);
    const auto second = targets.find(joint.second);
    if (first != targets.end() && second != targets.end()) {
        return std::pair{first->second, second->second};
    }
    report_diagnostic(
        report, DiagnosticCode::UnjoinedInterface, joint.name,
        "edge interface '" + joint.name + "' names '" +
            (first == targets.end() ? joint.first : joint.second) +
            "', which is not an item of the model: nothing is joined");
    return std::nullopt;
}

[[nodiscard]] NetworkPart interface_part(const gmm::EdgeInterface& joint,
                                         const TargetsByName& targets,
                                         const TmmBuildOptions& options) {
    PartAssembler part;
    TmmBuildReport report;
    const auto items = joint_targets(joint, targets, report);
    if (!items.has_value()) {
        return part.finish(std::move(report));
    }
    const auto& [first, second] = *items;
    const Point3D start = first.target->to_root.apply(joint.start);
    const Point3D end = first.target->to_root.apply(joint.end);
    const double length = (end - start).norm();
    if (length <= LENGTH_TOL) {
        report_diagnostic(
            report, DiagnosticCode::UnjoinedInterface, joint.name,
            "edge interface '" + joint.name +
                "' has a stretch of no length: nothing is joined");
        return part.finish(std::move(report));
    }
    const Stretch stretch{
        .start = start, .direction = (end - start) / length, .length = length};
    const std::vector<JoinedCell> side_a =
        joined_cells(first, stretch, options);
    const std::vector<JoinedCell> side_b =
        joined_cells(second, stretch, options);
    std::size_t alone = 0;
    const JointCount count =
        join_overlapping(side_a, side_b, stretch, part, alone);
    report.interface_conductors = count.joined;
    report_joint(joint, side_a, side_b, count, alone, report);
    return part.finish(std::move(report));
}

// The names of the items the model's edge interfaces join.
[[nodiscard]] std::unordered_set<std::string> joined_names(
    const gmm::GeometryModel& gmm) {
    std::unordered_set<std::string> names;
    for (const gmm::EdgeInterface& joint : gmm.edge_interfaces()) {
        names.insert(joint.first);
        names.insert(joint.second);
    }
    return names;
}

}  // namespace

std::vector<SolidLink> lumped_solid_links(const gmm::LumpedSolid& solid) {
    std::vector<SolidLink> links;
    if (solid.shape() == gmm::LumpedSolid::Shape::Box) {
        const std::array<double, 3> sizes = box_sizes(solid);
        box_cell_links(solid, sizes, links);
        box_face_links(solid, sizes, links);
        return links;
    }
    const CylinderFactors factors{.solid = &solid,
                                  .cells = cylinder_cells(solid)};
    cylinder_cell_links(factors, links);
    cylinder_face_links(factors, links);
    return links;
}

NetworkPart non_geometric_part(const gmm::NonGeometricNode& node,
                               const TmmBuildOptions& options) {
    PartAssembler part;
    if (node.bulk != nullptr) {
        bulk_node(part, *node.bulk, node.volume, node.node_number,
                  node.position, options);
    } else {
        part.node(node.node_number, node.capacitance, node.position, 0.0);
    }
    TmmBuildReport report;
    report.non_geometric_nodes = 1U;
    return part.finish(std::move(report));
}

NetworkPart lumped_solid_part(const gmm::LumpedSolid& solid,
                              const gmm::CoordinateTransformation& to_root,
                              const TmmBuildOptions& options) {
    PartAssembler part;
    const gmm::BulkMaterial& bulk = *solid.bulk();
    for (const gmm::LumpedSolid::Cell& cell : solid.volume_cells()) {
        bulk_node(part, bulk, cell.volume, cell.node,
                  to_root.apply(cell.centre), options);
    }
    for (const gmm::LumpedSolid::Surface& surface : solid.surfaces()) {
        part.node(surface.node, 0.0,
                  to_root.apply(gmm::cutting::point_at_fractions(
                      surface.primitive, Point2D{0.5, 0.5})),
                  0.0);
    }
    const bool table =
        follows_tables(options) && !bulk.conductivity_table().empty();
    const std::int32_t law =
        table ? part.law(BulkLaw{.kind = BulkLaw::Kind::CONDUCTIVITY,
                                 .tables = {bulk.conductivity_table(), ""}})
              : -1;
    for (const SolidLink& link : lumped_solid_links(solid)) {
        if (table) {
            part.coupling(link.node_a, link.node_b, link.factor, law);
        } else if (bulk.get_conductivity() > 0.0) {
            part.coupling(link.node_a, link.node_b,
                          link.factor * bulk.get_conductivity());
        }
    }
    TmmBuildReport report;
    report.volume_nodes = solid.volume_count();
    if (!table && bulk.get_conductivity() <= 0.0) {
        report_diagnostic(report, DiagnosticCode::ZeroConductivity,
                          solid.name(),
                          "lumped solid '" + solid.name() +
                              "' has zero conductivity: its nodes get no "
                              "conductors");
    }
    return part.finish(std::move(report));
}

std::vector<NetworkPart> model_parts(const gmm::GeometryModel& gmm,
                                     const TmmBuildOptions& options) {
    if (gmm.edge_interfaces().empty()) {
        return detail::model_parts(gmm, options, {}, {});
    }
    const gmm::GeometryGroup& root = *gmm.root_group();
    const auto targets = gmm::detail::collect_targets(root, root.transform());
    const std::unordered_set<std::string> joined = joined_names(gmm);
    const std::vector<CutFacePairs> cuts = detail::cut_survivals(
        targets, options, [&](const gmm::detail::ResolvedTarget& target) {
            return joined.contains(target.item.get().name());
        });
    return detail::model_parts(gmm, options, targets, cuts);
}

namespace detail {

std::vector<NetworkPart> model_parts(
    const gmm::GeometryModel& gmm, const TmmBuildOptions& options,
    std::span<const gmm::detail::ResolvedTarget> targets,
    std::span<const CutFacePairs> cuts) {
    std::vector<NetworkPart> parts;
    parts.reserve(gmm.non_geometric_nodes().size() +
                  gmm.lumped_solids().size() + gmm.edge_interfaces().size());
    std::ranges::transform(gmm.non_geometric_nodes(), std::back_inserter(parts),
                           [&options](const gmm::NonGeometricNode& node) {
                               return non_geometric_part(node, options);
                           });
    const gmm::GeometryGroup& root = *gmm.root_group();
    std::ranges::transform(gmm.lumped_solids(), std::back_inserter(parts),
                           [&root, &options](const gmm::LumpedSolid& solid) {
                               return lumped_solid_part(
                                   solid, frame_of(root, solid.frame()),
                                   options);
                           });
    if (!gmm.edge_interfaces().empty()) {
        TargetsByName by_name;
        for (std::size_t k = 0; k < targets.size(); ++k) {
            by_name.emplace(targets[k].item.get().name(),
                            JoinedItem{.target = &targets[k], .cut = &cuts[k]});
        }
        std::ranges::transform(
            gmm.edge_interfaces(), std::back_inserter(parts),
            [&by_name, &options](const gmm::EdgeInterface& joint) {
                return interface_part(joint, by_name, options);
            });
    }
    return parts;
}

}  // namespace detail

}  // namespace pycanha::conduction
