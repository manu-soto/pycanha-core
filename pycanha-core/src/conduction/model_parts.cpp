#include "pycanha-core/conduction/model_parts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine_detail.hpp"
#include "far_field.hpp"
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
                const Node& node = _nodes[last];
                capacity += node.capacity;
                weight += node.weight;
                weighted += node.weight * node.position;
                if (node.law >= 0 && node.mass > 0.0) {
                    masses.emplace_back(node.law, node.mass);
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
                for (std::size_t share = first; share < last; ++share) {
                    const Coupling& coupling = _couplings[share];
                    if (coupling.law < 0) {
                        continue;
                    }
                    if (!part.conductance_shares.empty() &&
                        part.conductance_shares.target.back() == entry &&
                        part.conductance_shares.law.back() == coupling.law) {
                        part.conductance_shares.weight.back() += coupling.value;
                        continue;
                    }
                    part.conductance_shares.push_back(entry, coupling.law,
                                                      coupling.value);
                }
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

void cylinder_links(const gmm::LumpedSolid& solid,
                    const TmmBuildOptions& options,
                    std::vector<SolidLink>& links) {
    const CylinderCells cells = cylinder_cells(solid);
    const auto [n1, n2, n3] = solid.cells();
    const std::size_t divisions = options.solid_cell_divisions;
    const double length = cells.slice;
    const auto arc = [&](std::size_t k, bool to_outer) {
        return detail::sector_arc_conductance(cells.span, cells.ratio(k),
                                              to_outer, divisions);
    };
    // The end of a cell of ring k: the sector's area, or as N facets draw it.
    const auto end_area = [&](std::size_t k) {
        const auto [inner, outer] = cells.ring(k);
        const double area =
            0.5 * ((outer * outer) - (inner * inner)) * cells.span;
        if (divisions == 0U) {
            return area;
        }
        const double facet = cells.span / static_cast<double>(divisions);
        return area * std::sin(facet) / facet;
    };
    const auto add = [&links](NodeNum node_a, NodeNum node_b, double factor) {
        if (factor > 0.0 && std::isfinite(factor)) {
            links.push_back(
                {.node_a = node_a, .node_b = node_b, .factor = factor});
        }
    };

    // Between cells: along the axis, across it (ring to ring) and around it.
    const bool whole = !solid.is_sector();
    const double share = (whole && n1 == 2U) ? 0.5 : 1.0;
    for (std::size_t k = 0; k < n3; ++k) {
        const double ring_link =
            k + 1U < n3 ? length * series(arc(k, false), arc(k + 1U, true))
                        : 0.0;
        const double around =
            length * 0.5 *
            detail::sector_edge_conductance(cells.ratio(k), cells.span * share);
        for (std::size_t j = 0; j < n2; ++j) {
            for (std::size_t i = 0; i < n1; ++i) {
                const NodeNum here = solid.volume_node(i, j, k);
                if (j + 1U < n2) {
                    add(here, solid.volume_node(i, j + 1U, k),
                        end_area(k) / length);
                }
                if (k + 1U < n3) {
                    add(here, solid.volume_node(i, j, k + 1U), ring_link);
                }
                if (i + 1U < n1) {
                    add(here, solid.volume_node(i + 1U, j, k), around);
                }
            }
            if (whole && n1 >= 2U) {
                add(solid.volume_node(n1 - 1U, j, k),
                    solid.volume_node(0U, j, k), around);
            }
        }
    }

    // To the surface nodes, in their order: the curved faces of the outer
    // ring, the base, the top and a sector's two flat faces.
    const NodeNum step = solid.node_step();
    NodeNum face = solid.first_surface_node();
    const double curved = length * arc(0U, true);
    for (std::size_t j = 0; j < n2; ++j) {
        for (std::size_t i = 0; i < n1; ++i, face += step) {
            add(solid.volume_node(i, j, 0U), face, curved);
        }
    }
    for (const std::size_t j : {std::size_t{0}, n2 - 1U}) {
        for (std::size_t k = 0; k < n3; ++k) {
            const double factor = end_area(k) / (0.5 * length);
            for (std::size_t i = 0; i < n1; ++i, face += step) {
                add(solid.volume_node(i, j, k), face, factor);
            }
        }
    }
    if (whole) {
        return;
    }
    for (const std::size_t i : {std::size_t{0}, n1 - 1U}) {
        for (std::size_t k = 0; k < n3; ++k) {
            const double factor = length * detail::sector_edge_conductance(
                                               cells.ratio(k), cells.span);
            for (std::size_t j = 0; j < n2; ++j, face += step) {
                add(solid.volume_node(i, j, k), face, factor);
            }
        }
    }
}

void box_links(const gmm::LumpedSolid& solid, std::vector<SolidLink>& links) {
    const auto& points = solid.points();
    const auto& cells = solid.cells();
    std::array<double, 3> sizes{};
    for (std::size_t axis = 0; axis < 3U; ++axis) {
        sizes.at(axis) = (points.at(axis + 1U) - points[0]).norm() /
                         static_cast<double>(cells.at(axis));
    }
    const auto face_area = [&sizes](std::size_t axis) {
        double area = 1.0;
        for (std::size_t other = 0; other < 3U; ++other) {
            if (other != axis) {
                area *= sizes.at(other);
            }
        }
        return area;
    };
    for (std::size_t k = 0; k < cells[2]; ++k) {
        for (std::size_t j = 0; j < cells[1]; ++j) {
            for (std::size_t i = 0; i < cells[0]; ++i) {
                const NodeNum here = solid.volume_node(i, j, k);
                if (i + 1U < cells[0]) {
                    links.push_back({here, solid.volume_node(i + 1U, j, k),
                                     face_area(0U) / sizes[0]});
                }
                if (j + 1U < cells[1]) {
                    links.push_back({here, solid.volume_node(i, j + 1U, k),
                                     face_area(1U) / sizes[1]});
                }
                if (k + 1U < cells[2]) {
                    links.push_back({here, solid.volume_node(i, j, k + 1U),
                                     face_area(2U) / sizes[2]});
                }
            }
        }
    }
    NodeNum face = solid.first_surface_node();
    for (const std::size_t axis : {2U, 1U, 0U}) {
        const std::size_t across_0 = axis == 0U ? 1U : 0U;
        const std::size_t across_1 = axis == 2U ? 1U : 2U;
        const double factor = face_area(axis) / (0.5 * sizes.at(axis));
        for (const bool high : {false, true}) {
            for (std::size_t b = 0; b < cells.at(across_1); ++b) {
                for (std::size_t a = 0; a < cells.at(across_0); ++a) {
                    std::array<std::size_t, 3> index{};
                    index.at(axis) = high ? cells.at(axis) - 1U : 0U;
                    index.at(across_0) = a;
                    index.at(across_1) = b;
                    links.push_back(
                        {solid.volume_node(index[0], index[1], index[2]), face,
                         factor});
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
        const gmm::Geometry* node;
        gmm::CoordinateTransformation to_root;
    };
    std::vector<Visit> stack{{&root, root.transform()}};
    while (!stack.empty()) {
        const Visit visit = stack.back();
        stack.pop_back();
        if (!name.empty() && visit.node->name() == name) {
            return visit.to_root;
        }
        const auto* cut =
            dynamic_cast<const gmm::GeometryGroupCutted*>(visit.node);
        const auto children =
            cut != nullptr ? cut->targets() : visit.node->children();
        for (const auto& child : children) {
            stack.push_back(
                {child.get(), child->transform().compose(visit.to_root)});
        }
    }
    return root.transform();
}

// --- Edge interfaces --------------------------------------------------------

// One cell along a joined edge: its span on the stretch, its node and what
// its conducting sheets give.
struct JoinedCell {
    double low = 0.0;
    double high = 0.0;
    NodeNum node = gmm::NO_NODE;
    Point3D middle{0.0, 0.0, 0.0};
    /// factor * sum of k t over the sheets with a number conductivity.
    double conductance = 0.0;
    /// factor * sum of k t over every sheet, each by its number: what the
    /// cell gives when it cannot follow its table.
    double numbers = 0.0;
    /// The one sheet that follows a table, else empty: its table and
    /// factor * t.
    std::string table;
    double table_factor = 0.0;
    /// More than one sheet with a table, or a table beside a number: the
    /// cell's conductance cannot be one layer of a formula.
    bool mixed = false;
};

struct EdgeScan {
    std::vector<JoinedCell> cells;
    std::size_t dual_nodes = 0;
};

// The cells of `item` along the stretch from `start` along `direction`
// (unit) over `stretch`, in the root frame: the cells of every grid edge whose
// points all lie on the stretch's line.
[[nodiscard]] EdgeScan joined_cells(
    const gmm::GeometryItem& item, const gmm::CoordinateTransformation& to_root,
    const Point3D& start, const Vector3D& direction, double stretch,
    const TmmBuildOptions& options) {
    EdgeScan scan;
    const gmm::ThermalMesh& mesh = item.thermal_mesh();
    const double tolerance = 1e-6 * std::max(stretch, 1.0);
    const auto on_line = [&](const Point3D& point) {
        const Vector3D offset = point - start;
        return (offset - (offset.dot(direction) * direction)).norm() <=
               tolerance;
    };
    const std::size_t dir1_face_pairs = mesh.get_dir1_mesh().size() - 1U;
    for (const unsigned edge_direction : {1U, 2U}) {
        for (const bool at_end : {false, true}) {
            std::vector<EdgeCell> cells = boundary_edge_cells(
                item.primitive(), mesh, edge_direction, at_end);
            bool straight = !cells.empty();
            for (EdgeCell& cell : cells) {
                for (Point3D& end : cell.ends) {
                    end = to_root.apply(end);
                }
                cell.middle = to_root.apply(cell.middle);
                straight = straight && on_line(cell.ends[0]) &&
                           on_line(cell.ends[1]) && on_line(cell.middle);
            }
            if (!straight) {
                continue;
            }
            for (const EdgeCell& cell : cells) {
                const auto i =
                    static_cast<MeshIndex>(cell.face_pair % dir1_face_pairs);
                const auto j =
                    static_cast<MeshIndex>(cell.face_pair / dir1_face_pairs);
                JoinedCell joined;
                const double first = (cell.ends[0] - start).dot(direction);
                const double second = (cell.ends[1] - start).dot(direction);
                joined.low = std::min(first, second);
                joined.high = std::max(first, second);
                joined.middle = cell.middle;
                bool sheets = false;
                bool clash = false;
                for (const unsigned side : {1U, 2U}) {
                    const auto& bulk = side == 1U ? mesh.get_side1_material()
                                                  : mesh.get_side2_material();
                    const double thickness = side == 1U
                                                 ? mesh.get_side1_thick()
                                                 : mesh.get_side2_thick();
                    const NodeNum node = mesh.node_of(i, j, side);
                    if (!mesh.is_conductive_active(side) || bulk == nullptr ||
                        thickness <= 0.0 || node == gmm::NO_NODE) {
                        continue;
                    }
                    const bool table = follows_tables(options) &&
                                       !bulk->conductivity_table().empty();
                    if (!table && bulk->get_conductivity() <= 0.0) {
                        continue;
                    }
                    if (sheets && node != joined.node) {
                        clash = true;
                    }
                    joined.node = node;
                    joined.numbers +=
                        cell.factor * thickness * bulk->get_conductivity();
                    if (table) {
                        joined.mixed = joined.mixed || sheets;
                        joined.table = bulk->conductivity_table();
                        joined.table_factor = cell.factor * thickness;
                    } else {
                        joined.mixed = joined.mixed || !joined.table.empty();
                        joined.conductance +=
                            cell.factor * thickness * bulk->get_conductivity();
                    }
                    sheets = true;
                }
                if (clash) {
                    ++scan.dual_nodes;
                    continue;
                }
                if (sheets) {
                    scan.cells.push_back(std::move(joined));
                }
            }
        }
    }
    return scan;
}

// The layer of a THROUGH law that a joined cell gives: 1 / g = thickness / k.
void cell_layer(const JoinedCell& cell, std::size_t layer, BulkLaw& law) {
    if (!cell.table.empty()) {
        law.tables.at(layer) = cell.table;
        law.thickness.at(layer) = 1.0 / cell.table_factor;
    } else {
        law.thickness.at(layer) = 1.0;
        law.conductivity.at(layer) = cell.conductance;
    }
}

[[nodiscard]] NetworkPart interface_part(
    const gmm::EdgeInterface& joint,
    const std::unordered_map<std::string, const gmm::detail::ResolvedTarget*>&
        targets,
    const TmmBuildOptions& options) {
    PartAssembler part;
    TmmBuildReport report;
    const auto first = targets.find(joint.first);
    const auto second = targets.find(joint.second);
    if (first == targets.end() || second == targets.end()) {
        report_diagnostic(
            report, DiagnosticCode::UnjoinedInterface, joint.name,
            "edge interface '" + joint.name + "' names '" +
                (first == targets.end() ? joint.first : joint.second) +
                "', which is not an item of the model: nothing is joined");
        return part.finish(std::move(report));
    }
    const gmm::CoordinateTransformation& to_root = first->second->to_root;
    const Point3D start = to_root.apply(joint.start);
    const Point3D end = to_root.apply(joint.end);
    const double stretch = (end - start).norm();
    if (stretch <= LENGTH_TOL) {
        report_diagnostic(
            report, DiagnosticCode::UnjoinedInterface, joint.name,
            "edge interface '" + joint.name +
                "' has a stretch of no length: nothing is joined");
        return part.finish(std::move(report));
    }
    const Vector3D direction = (end - start) / stretch;
    const EdgeScan side_a = joined_cells(first->second->item, to_root, start,
                                         direction, stretch, options);
    const EdgeScan side_b =
        joined_cells(second->second->item, second->second->to_root, start,
                     direction, stretch, options);

    const double tolerance = 1e-9 * (stretch + 1.0);
    std::size_t partial = 0;
    std::size_t joined = 0;
    std::size_t numbers_only = 0;
    for (const JoinedCell& cell_a : side_a.cells) {
        for (const JoinedCell& cell_b : side_b.cells) {
            const double low = std::max({cell_a.low, cell_b.low, 0.0});
            const double high = std::min({cell_a.high, cell_b.high, stretch});
            if (high - low <= tolerance) {
                continue;
            }
            const auto whole_edge = [&](const JoinedCell& cell) {
                return std::abs(low - cell.low) <= tolerance &&
                       std::abs(high - cell.high) <= tolerance;
            };
            if (!whole_edge(cell_a) || !whole_edge(cell_b)) {
                ++partial;
                continue;
            }
            if (cell_a.node == cell_b.node) {
                continue;
            }
            ++joined;
            part.node(cell_a.node, 0.0, cell_a.middle, 0.0);
            part.node(cell_b.node, 0.0, cell_b.middle, 0.0);
            const bool tables = !cell_a.table.empty() || !cell_b.table.empty();
            if (tables && !cell_a.mixed && !cell_b.mixed) {
                // Layer 0 reads the lower-numbered node.
                const bool a_first = cell_a.node < cell_b.node;
                BulkLaw law{.kind = BulkLaw::Kind::THROUGH};
                cell_layer(a_first ? cell_a : cell_b, 0U, law);
                cell_layer(a_first ? cell_b : cell_a, 1U, law);
                part.coupling(cell_a.node, cell_b.node, 1.0, part.law(law));
                continue;
            }
            numbers_only += tables ? 1U : 0U;
            part.coupling(cell_a.node, cell_b.node,
                          series(cell_a.numbers, cell_b.numbers));
        }
    }
    report.interface_conductors = joined;
    if (partial > 0U) {
        report_diagnostic(
            report, DiagnosticCode::PartialEdgeInterface, joint.name,
            "edge interface '" + joint.name + "': " + std::to_string(partial) +
                " pairs of cells share part of an edge only and are not "
                "joined");
    }
    const std::size_t dual = side_a.dual_nodes + side_b.dual_nodes;
    if (joined == 0U || dual > 0U) {
        report_diagnostic(
            report, DiagnosticCode::UnjoinedInterface, joint.name,
            "edge interface '" + joint.name + "' joined " +
                std::to_string(joined) + " pairs of cells" +
                (side_a.cells.empty() || side_b.cells.empty()
                     ? std::string("; no straight edge of '") +
                           (side_a.cells.empty() ? joint.first : joint.second) +
                           "' conducts along its stretch"
                     : std::string{}) +
                (dual > 0U ? "; " + std::to_string(dual) +
                                 " cells whose two conducting sides carry "
                                 "different nodes are left out"
                           : std::string{}));
    }
    if (numbers_only > 0U) {
        report_diagnostic(
            report, DiagnosticCode::TableFormulaSkipped, joint.name,
            "edge interface '" + joint.name +
                "': " + std::to_string(numbers_only) +
                " conductors join cells with several conducting sheets and a "
                "conductivity table; they keep the materials' numbers");
    }
    return part.finish(std::move(report));
}

}  // namespace

std::vector<SolidLink> lumped_solid_links(const gmm::LumpedSolid& solid,
                                          const TmmBuildOptions& options) {
    std::vector<SolidLink> links;
    if (solid.shape() == gmm::LumpedSolid::Shape::Box) {
        box_links(solid, links);
    } else {
        cylinder_links(solid, options, links);
    }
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
    for (const SolidLink& link : lumped_solid_links(solid, options)) {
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
    std::vector<NetworkPart> parts;
    parts.reserve(gmm.non_geometric_nodes().size() +
                  gmm.lumped_solids().size() + gmm.edge_interfaces().size());
    for (const gmm::NonGeometricNode& node : gmm.non_geometric_nodes()) {
        parts.push_back(non_geometric_part(node, options));
    }
    const gmm::GeometryGroup& root = *gmm.root_group();
    for (const gmm::LumpedSolid& solid : gmm.lumped_solids()) {
        parts.push_back(
            lumped_solid_part(solid, frame_of(root, solid.frame()), options));
    }
    if (!gmm.edge_interfaces().empty()) {
        const auto resolved =
            gmm::detail::collect_targets(root, root.transform());
        std::unordered_map<std::string, const gmm::detail::ResolvedTarget*>
            by_name;
        for (const auto& target : resolved) {
            by_name.emplace(target.item.get().name(), &target);
        }
        for (const gmm::EdgeInterface& joint : gmm.edge_interfaces()) {
            parts.push_back(interface_part(joint, by_name, options));
        }
    }
    return parts;
}

}  // namespace pycanha::conduction
