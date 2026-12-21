#include "pycanha-core/conduction/cell_far_field.hpp"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace pycanha::conduction {

namespace {

using Point2 = Eigen::Vector2d;
using SparseMatrix = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;
using Corners = std::array<std::size_t, 3>;

// Two points closer than this, relative to the cell's size, are one.
constexpr double SAME_POINT = 1e-12;

// The cell's corners in a frame of its own plane, its edge to the segment
// along the first axis.
[[nodiscard]] std::array<Point2, 4> in_plane(
    const std::array<Point3D, 4>& corners) {
    const Vector3D axis = (corners[2] - corners[3]).normalized();
    const Vector3D normal =
        (corners[2] - corners[0]).cross(corners[3] - corners[1]).normalized();
    const Vector3D across = normal.cross(axis);
    std::array<Point2, 4> flat{};
    for (std::size_t k = 0; k < 4U; ++k) {
        const Vector3D offset = corners.at(k) - corners[3];
        flat.at(k) = Point2{offset.dot(axis), offset.dot(across)};
    }
    return flat;
}

[[nodiscard]] double cell_size(const std::array<Point2, 4>& corners) {
    double size = 0.0;
    for (std::size_t k = 0; k < 4U; ++k) {
        size =
            std::max(size, (corners.at((k + 1U) % 4U) - corners.at(k)).norm());
    }
    return size;
}

[[nodiscard]] double polygon_area(const std::array<Point2, 4>& corners) {
    double twice = 0.0;
    for (std::size_t k = 0; k < 4U; ++k) {
        const Point2& a = corners.at(k);
        const Point2& b = corners.at((k + 1U) % 4U);
        twice += (a.x() * b.y()) - (b.x() * a.y());
    }
    return 0.5 * std::abs(twice);
}

// The grid of the cell's bilinear map: `along` fractions of the edge (and of
// the opposite one), `rings` rows from the opposite edge (row 0) to the
// segment's edge (row `rings`), each point in the plane and in space. A
// collapsed side of a triangle is one node.
struct Grid {
    std::vector<double> along;
    std::size_t rings = 0;
    std::vector<Point2> points;
    std::vector<Point3D> places;
    std::vector<Eigen::Index> node;
    Eigen::Index nodes = 0;

    [[nodiscard]] std::size_t columns() const { return along.size(); }
    [[nodiscard]] std::size_t at(std::size_t ring, std::size_t column) const {
        return (ring * columns()) + column;
    }
};

[[nodiscard]] std::vector<double> along_fractions(std::size_t divisions,
                                                  double from, double to) {
    std::vector<double> along;
    along.reserve(divisions + 3U);
    for (std::size_t i = 0; i <= divisions; ++i) {
        along.push_back(static_cast<double>(i) /
                        static_cast<double>(divisions));
    }
    along.push_back(from);
    along.push_back(to);
    std::ranges::sort(along);
    const auto last =
        std::unique(along.begin(), along.end(),
                    [](double a, double b) { return std::abs(a - b) <= 1e-9; });
    along.erase(last, along.end());
    return along;
}

// Which grid points are one node: a side of the cell of no length.
void number_nodes(const std::array<Point2, 4>& corners, double size,
                  Grid& grid) {
    const double same = SAME_POINT * size;
    const bool first_column = (corners[0] - corners[3]).norm() <= same;
    const bool last_column = (corners[1] - corners[2]).norm() <= same;
    const bool first_ring = (corners[0] - corners[1]).norm() <= same;
    const std::size_t last = grid.columns() - 1U;
    grid.node.assign(grid.points.size(), -1);
    for (std::size_t ring = 0; ring <= grid.rings; ++ring) {
        for (std::size_t column = 0; column <= last; ++column) {
            std::size_t owner = grid.at(ring, column);
            if ((first_ring && ring == 0U) || (first_column && column == 0U)) {
                owner = grid.at(0, 0);
            } else if (last_column && column == last) {
                owner = grid.at(0, last);
            }
            if (grid.node[owner] < 0) {
                grid.node[owner] = grid.nodes++;
            }
            grid.node[grid.at(ring, column)] = grid.node[owner];
        }
    }
}

template <typename Point>
[[nodiscard]] Point bilinear(const std::array<Point, 4>& corners, double u,
                             double v) {
    const Point far_side = corners[0] + (u * (corners[1] - corners[0]));
    const Point near_side = corners[3] + (u * (corners[2] - corners[3]));
    return far_side + (v * (near_side - far_side));
}

[[nodiscard]] Grid make_grid(const std::array<Point2, 4>& flat,
                             const std::array<Point3D, 4>& corners, double size,
                             std::size_t divisions, double from, double to) {
    Grid grid{.along = along_fractions(divisions, from, to),
              .rings = divisions};
    grid.points.reserve((grid.rings + 1U) * grid.columns());
    grid.places.reserve((grid.rings + 1U) * grid.columns());
    for (std::size_t ring = 0; ring <= grid.rings; ++ring) {
        const double v =
            static_cast<double>(ring) / static_cast<double>(grid.rings);
        for (const double u : grid.along) {
            grid.points.push_back(bilinear(flat, u, v));
            grid.places.push_back(bilinear(corners, u, v));
        }
    }
    number_nodes(flat, size, grid);
    return grid;
}

[[nodiscard]] double triangle_area(const Grid& grid, const Corners& corner) {
    const Point2 first = grid.points[corner[1]] - grid.points[corner[0]];
    const Point2 second = grid.points[corner[2]] - grid.points[corner[0]];
    return 0.5 * std::abs((first.x() * second.y()) - (first.y() * second.x()));
}

// The triangles of the grid, the diagonals alternating, with area and, for a
// cut cell, kept by the cut at their centroid.
[[nodiscard]] std::vector<Corners> kept_triangles(const Grid& grid,
                                                  double least_area,
                                                  const PointFilter* kept) {
    std::vector<Corners> triangles;
    triangles.reserve(2U * grid.rings * grid.columns());
    const auto add = [&](const Corners& corner) {
        if (triangle_area(grid, corner) <= least_area) {
            return;  // a corner of a triangle: no area, no conduction
        }
        if (kept != nullptr) {
            const Point3D centroid =
                (grid.places[corner[0]] + grid.places[corner[1]] +
                 grid.places[corner[2]]) /
                3.0;
            if (!(*kept)(centroid)) {
                return;
            }
        }
        triangles.push_back(corner);
    };
    for (std::size_t ring = 0; ring < grid.rings; ++ring) {
        for (std::size_t column = 0; column + 1U < grid.columns(); ++column) {
            const std::size_t a = grid.at(ring, column);
            const std::size_t b = grid.at(ring + 1U, column);
            const std::size_t c = grid.at(ring + 1U, column + 1U);
            const std::size_t d = grid.at(ring, column + 1U);
            if ((ring + column) % 2U == 1U) {
                add({a, b, d});
                add({b, c, d});
            } else {
                add({a, b, c});
                add({a, c, d});
            }
        }
    }
    return triangles;
}

// The nodes on the boundary of the kept triangles: those of an edge that one
// triangle only has.
[[nodiscard]] std::vector<bool> boundary_nodes(
    const Grid& grid, const std::vector<Corners>& triangles) {
    std::unordered_map<std::uint64_t, int> edges;
    const auto key = [&grid](std::size_t a, std::size_t b) {
        const auto node_a = static_cast<std::uint64_t>(grid.node[a]);
        const auto node_b = static_cast<std::uint64_t>(grid.node[b]);
        return (std::min(node_a, node_b) << 32U) | std::max(node_a, node_b);
    };
    for (const Corners& corner : triangles) {
        for (std::size_t k = 0; k < 3U; ++k) {
            ++edges[key(corner.at(k), corner.at((k + 1U) % 3U))];
        }
    }
    std::vector<bool> boundary(static_cast<std::size_t>(grid.nodes), false);
    for (const auto& [edge, count] : edges) {
        if (count == 1) {
            boundary[static_cast<std::size_t>(edge >> 32U)] = true;
            boundary[static_cast<std::size_t>(edge & 0xFFFFFFFFU)] = true;
        }
    }
    return boundary;
}

// The stiffness of the free nodes, every node's share of the area, which
// nodes are free (reduced index, -1 for a node held or out of the cell) and
// the area the triangles cover.
struct System {
    SparseMatrix stiffness;
    Eigen::VectorXd share;
    std::vector<Eigen::Index> free;
    double area = 0.0;
};

// The nodes of the triangles, and of them those of the segment, on the last
// ring, held at zero.
void number_free(const Grid& grid, const std::vector<Corners>& triangles,
                 double from, double to, System& system) {
    std::vector<bool> used(static_cast<std::size_t>(grid.nodes), false);
    for (const Corners& corner : triangles) {
        for (const std::size_t point : corner) {
            used[static_cast<std::size_t>(grid.node[point])] = true;
        }
    }
    for (std::size_t column = 0; column < grid.columns(); ++column) {
        const double u = grid.along[column];
        if (u >= from - 1e-12 && u <= to + 1e-12) {
            const auto held = static_cast<std::size_t>(
                grid.node[grid.at(grid.rings, column)]);
            if (used[held]) {
                system.free[held] = -2;  // held, and part of the cell
            }
        }
    }
    Eigen::Index count = 0;
    for (std::size_t k = 0; k < used.size(); ++k) {
        if (used[k] && system.free[k] == -1) {
            system.free[k] = count++;
        }
    }
    system.stiffness.resize(count, count);
}

void add_triangle(const Grid& grid, const Corners& corner,
                  std::vector<Triplet>& triplets, System& system) {
    const Point2& p0 = grid.points[corner[0]];
    const Eigen::Matrix2d edges{{grid.points[corner[1]].x() - p0.x(),
                                 grid.points[corner[2]].x() - p0.x()},
                                {grid.points[corner[1]].y() - p0.y(),
                                 grid.points[corner[2]].y() - p0.y()}};
    const double area = 0.5 * std::abs(edges.determinant());
    system.area += area;
    const Eigen::Matrix<double, 2, 3> reference{{-1.0, 1.0, 0.0},
                                                {-1.0, 0.0, 1.0}};
    const Eigen::Matrix<double, 2, 3> gradients =
        edges.transpose().partialPivLu().solve(reference);
    const Eigen::Matrix3d local = area * (gradients.transpose() * gradients);
    for (std::size_t a = 0; a < 3U; ++a) {
        const Eigen::Index node_a = grid.node[corner.at(a)];
        system.share[node_a] += area / 3.0;
        const Eigen::Index row = system.free[static_cast<std::size_t>(node_a)];
        if (row < 0) {
            continue;
        }
        for (std::size_t b = 0; b < 3U; ++b) {
            const Eigen::Index col =
                system.free[static_cast<std::size_t>(grid.node[corner.at(b)])];
            if (col >= 0) {
                triplets.emplace_back(static_cast<int>(row),
                                      static_cast<int>(col),
                                      local(static_cast<Eigen::Index>(a),
                                            static_cast<Eigen::Index>(b)));
            }
        }
    }
}

[[nodiscard]] System assemble(const Grid& grid,
                              const std::vector<Corners>& triangles,
                              double from, double to) {
    System system;
    system.share = Eigen::VectorXd::Zero(grid.nodes);
    system.free.assign(static_cast<std::size_t>(grid.nodes), -1);
    number_free(grid, triangles, from, to, system);
    std::vector<Triplet> triplets;
    triplets.reserve(triangles.size() * 9U);
    for (const Corners& corner : triangles) {
        add_triangle(grid, corner, triplets, system);
    }
    system.stiffness.setFromTriplets(triplets.begin(), triplets.end());
    return system;
}

// The highest temperature on the cell's boundary: where the flow enters, the
// boundary point the greatest thermal distance from the segment.
[[nodiscard]] double boundary_peak(const std::vector<bool>& boundary,
                                   const System& system,
                                   const Eigen::VectorXd& temperature) {
    double peak = 0.0;
    for (std::size_t k = 0; k < boundary.size(); ++k) {
        const Eigen::Index row = system.free[k];
        if (boundary[k] && row >= 0) {
            peak = std::max(peak, temperature[row]);
        }
    }
    return peak;
}

[[nodiscard]] double solve_far_field(const std::array<Point3D, 4>& corners,
                                     double from, double to,
                                     const PointFilter* kept,
                                     std::size_t divisions) {
    if (!(from >= 0.0 && from < to && to <= 1.0) || divisions == 0U) {
        throw std::invalid_argument(
            "cell_far_field: needs 0 <= from < to <= 1 and divisions > 0");
    }
    if ((corners[2] - corners[3]).norm() <= 0.0) {
        return 0.0;
    }
    const std::array<Point2, 4> flat = in_plane(corners);
    const double size = cell_size(flat);
    const double area = polygon_area(flat);
    if (!(area > SAME_POINT * size * size) || !std::isfinite(area)) {
        return 0.0;
    }
    const Grid grid = make_grid(flat, corners, size, divisions, from, to);
    const std::vector<Corners> triangles =
        kept_triangles(grid, SAME_POINT * size * size, kept);
    const System system = assemble(grid, triangles, from, to);
    if (system.stiffness.rows() == 0 ||
        std::ranges::none_of(system.free,
                             [](Eigen::Index row) { return row == -2; })) {
        return 0.0;  // nothing of the cell, or of the segment, survives
    }
    Eigen::VectorXd source(system.stiffness.rows());
    for (std::size_t k = 0; k < system.free.size(); ++k) {
        if (system.free[k] >= 0) {
            source[system.free[k]] = system.share[static_cast<Eigen::Index>(k)];
        }
    }
    const Eigen::SimplicialLDLT<SparseMatrix> solver(system.stiffness);
    if (solver.info() != Eigen::Success) {
        return 0.0;
    }
    const Eigen::VectorXd temperature = solver.solve(source);
    const double peak =
        boundary_peak(boundary_nodes(grid, triangles), system, temperature);
    const double conductance = peak > 0.0 ? system.area / peak : 0.0;
    return std::isfinite(conductance) ? conductance : 0.0;
}

}  // namespace

double cell_far_field(const std::array<Point3D, 4>& corners, double from,
                      double to, std::size_t divisions) {
    return solve_far_field(corners, from, to, nullptr, divisions);
}

double cell_far_field(const std::array<Point3D, 4>& corners, double from,
                      double to, const PointFilter& kept,
                      std::size_t divisions) {
    return solve_far_field(corners, from, to, kept ? &kept : nullptr,
                           divisions);
}

}  // namespace pycanha::conduction
