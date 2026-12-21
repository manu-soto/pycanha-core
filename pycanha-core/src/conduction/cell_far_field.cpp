#include "pycanha-core/conduction/cell_far_field.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace pycanha::conduction {

namespace {

using Point2 = Eigen::Vector2d;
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
    std::vector<bool> collapsed;  // which nodes are a whole side
    Eigen::Index nodes = 0;

    [[nodiscard]] std::size_t columns() const { return along.size(); }
    [[nodiscard]] std::size_t at(std::size_t ring, std::size_t column) const {
        return (ring * columns()) + column;
    }
    [[nodiscard]] std::size_t node_at(std::size_t point) const {
        return static_cast<std::size_t>(node[point]);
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
    grid.collapsed.assign(static_cast<std::size_t>(grid.nodes), false);
    if (first_ring || first_column) {
        grid.collapsed[grid.node_at(grid.at(0, 0))] = true;
    }
    if (last_column) {
        grid.collapsed[grid.node_at(grid.at(0, last))] = true;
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

// A symmetric positive matrix by rows of its lower triangle, each from its
// first column with an entry to the diagonal. With the nodes numbered ring by
// ring a row is about a ring long, and its Cholesky factor fills nothing
// outside the rows, so both stay small.
class Envelope {
  public:
    explicit Envelope(std::size_t count)
        : _first(count), _start(count + 1U, 0U) {
        std::iota(_first.begin(), _first.end(), std::size_t{0});
    }

    [[nodiscard]] std::size_t rows() const { return _first.size(); }

    void reach(std::size_t row, std::size_t column) {
        _first[row] = std::min(_first[row], column);
    }

    // Lays the rows out, zeroed, once every reach is known.
    void allocate() {
        for (std::size_t row = 0; row < rows(); ++row) {
            _start[row + 1U] = _start[row] + (row - _first[row] + 1U);
        }
        _value.assign(_start.back(), 0.0);
    }

    [[nodiscard]] double& at(std::size_t row, std::size_t column) {
        return _value[_start[row] + (column - _first[row])];
    }

    // The Cholesky factor in place; false when the matrix is not positive.
    [[nodiscard]] bool factorize() {
        for (std::size_t row = 0; row < rows(); ++row) {
            for (std::size_t column = _first[row]; column <= row; ++column) {
                const double rest = at(row, column) - dot(row, column, column);
                if (column < row) {
                    at(row, column) = rest / at(column, column);
                } else if (rest > 0.0) {
                    at(row, row) = std::sqrt(rest);
                } else {
                    return false;
                }
            }
        }
        return true;
    }

    // Solves in place with the factor.
    void solve(std::vector<double>& x) {
        for (std::size_t row = 0; row < rows(); ++row) {
            const auto length = static_cast<Eigen::Index>(row - _first[row]);
            const double known =
                length > 0 ? Eigen::Map<const Eigen::VectorXd>(
                                 &_value[_start[row]], length)
                                 .dot(Eigen::Map<const Eigen::VectorXd>(
                                     &x[_first[row]], length))
                           : 0.0;
            x[row] = (x[row] - known) / at(row, row);
        }
        for (std::size_t row = rows(); row-- > 0U;) {
            x[row] /= at(row, row);
            for (std::size_t column = _first[row]; column < row; ++column) {
                x[column] -= at(row, column) * x[row];
            }
        }
    }

  private:
    // Sum over k < end of factor(row, k) * factor(other, k).
    [[nodiscard]] double dot(std::size_t row, std::size_t other,
                             std::size_t end) {
        const std::size_t begin = std::max(_first[row], _first[other]);
        if (begin >= end) {
            return 0.0;
        }
        const auto length = static_cast<Eigen::Index>(end - begin);
        return Eigen::Map<const Eigen::VectorXd>(&at(row, begin), length)
            .dot(Eigen::Map<const Eigen::VectorXd>(&at(other, begin), length));
    }

    std::vector<std::size_t> _first;
    std::vector<std::size_t> _start;
    std::vector<double> _value;
};

// Each node's place in the system: its free index, HELD on the segment or
// OUTSIDE what is kept, and its share of the area.
constexpr std::int32_t HELD = -1;
constexpr std::int32_t OUTSIDE = -2;

struct Places {
    std::vector<std::int32_t> row;
    std::vector<double> share;
    std::size_t free = 0;
    bool held = false;
    double area = 0.0;
};

// The free nodes numbered in the grid's order, the collapsed ones last: a
// node of a whole side touches every ring, and last it lengthens one row
// only.
[[nodiscard]] Places place_nodes(const Grid& grid,
                                 const std::vector<Corners>& triangles,
                                 double from, double to) {
    Places places;
    places.row.assign(static_cast<std::size_t>(grid.nodes), OUTSIDE);
    places.share.assign(static_cast<std::size_t>(grid.nodes), 0.0);
    std::vector<bool> used(static_cast<std::size_t>(grid.nodes), false);
    for (const Corners& corner : triangles) {
        const double share = triangle_area(grid, corner) / 3.0;
        for (const std::size_t point : corner) {
            const std::size_t node = grid.node_at(point);
            used[node] = true;
            places.share[node] += share;
        }
        places.area += 3.0 * share;
    }
    for (std::size_t column = 0; column < grid.columns(); ++column) {
        const double u = grid.along[column];
        const std::size_t node = grid.node_at(grid.at(grid.rings, column));
        if (u >= from - 1e-12 && u <= to + 1e-12 && used[node]) {
            places.row[node] = HELD;
            places.held = true;
        }
    }
    for (const bool collapsed : {false, true}) {
        for (std::size_t point = 0; point < grid.points.size(); ++point) {
            const std::size_t node = grid.node_at(point);
            if (used[node] && places.row[node] == OUTSIDE &&
                grid.collapsed[node] == collapsed) {
                places.row[node] = static_cast<std::int32_t>(places.free++);
            }
        }
    }
    return places;
}

// The stiffness of the free nodes: linear triangles.
[[nodiscard]] Envelope stiffness(const Grid& grid,
                                 const std::vector<Corners>& triangles,
                                 const Places& places) {
    Envelope matrix(places.free);
    const auto rows_of = [&](const Corners& corner) {
        return std::array<std::int32_t, 3>{places.row[grid.node_at(corner[0])],
                                           places.row[grid.node_at(corner[1])],
                                           places.row[grid.node_at(corner[2])]};
    };
    for (const Corners& corner : triangles) {
        const std::array<std::int32_t, 3> rows = rows_of(corner);
        const std::int32_t lowest =
            std::ranges::min(rows, {}, [](std::int32_t row) {
                return row < 0 ? std::numeric_limits<std::int32_t>::max() : row;
            });
        for (const std::int32_t row : rows) {
            if (row >= 0) {
                matrix.reach(static_cast<std::size_t>(row),
                             static_cast<std::size_t>(lowest));
            }
        }
    }
    matrix.allocate();
    for (const Corners& corner : triangles) {
        const std::array<std::int32_t, 3> rows = rows_of(corner);
        // The edge opposite each corner, turned: the gradient of its shape
        // function times twice the area.
        std::array<Point2, 3> opposite{};
        for (std::size_t k = 0; k < 3U; ++k) {
            opposite.at(k) = grid.points[corner.at((k + 2U) % 3U)] -
                             grid.points[corner.at((k + 1U) % 3U)];
        }
        const double scale = 0.25 / triangle_area(grid, corner);
        for (std::size_t a = 0; a < 3U; ++a) {
            for (std::size_t b = 0; b <= a; ++b) {
                const std::int32_t high = std::max(rows.at(a), rows.at(b));
                const std::int32_t low = std::min(rows.at(a), rows.at(b));
                if (low >= 0) {
                    matrix.at(static_cast<std::size_t>(high),
                              static_cast<std::size_t>(low)) +=
                        scale * opposite.at(a).dot(opposite.at(b));
                }
            }
        }
    }
    return matrix;
}

// The boundary of a whole cell: the outer lines of its grid.
[[nodiscard]] std::vector<bool> outer_nodes(const Grid& grid) {
    std::vector<bool> boundary(static_cast<std::size_t>(grid.nodes), false);
    const std::size_t last = grid.columns() - 1U;
    for (std::size_t column = 0; column <= last; ++column) {
        boundary[grid.node_at(grid.at(0, column))] = true;
        boundary[grid.node_at(grid.at(grid.rings, column))] = true;
    }
    for (std::size_t ring = 0; ring <= grid.rings; ++ring) {
        boundary[grid.node_at(grid.at(ring, 0))] = true;
        boundary[grid.node_at(grid.at(ring, last))] = true;
    }
    return boundary;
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
    const Places places = place_nodes(grid, triangles, from, to);
    if (places.free == 0U || !places.held) {
        return 0.0;  // nothing of the cell, or of the segment, survives
    }
    Envelope matrix = stiffness(grid, triangles, places);
    if (!matrix.factorize()) {
        return 0.0;
    }
    // By reciprocity the field of a unit heat generation, whose peak on the
    // boundary is where the flow enters.
    std::vector<double> temperature(places.free, 0.0);
    for (std::size_t node = 0; node < places.row.size(); ++node) {
        if (places.row[node] >= 0) {
            temperature[static_cast<std::size_t>(places.row[node])] =
                places.share[node];
        }
    }
    matrix.solve(temperature);
    const std::vector<bool> boundary =
        kept == nullptr ? outer_nodes(grid) : boundary_nodes(grid, triangles);
    double peak = 0.0;
    for (std::size_t node = 0; node < boundary.size(); ++node) {
        if (boundary[node] && places.row[node] >= 0) {
            peak = std::max(
                peak, temperature[static_cast<std::size_t>(places.row[node])]);
        }
    }
    const double conductance = peak > 0.0 ? places.area / peak : 0.0;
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
