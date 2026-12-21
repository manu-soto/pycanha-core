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
#include <span>
#include <stdexcept>
#include <vector>

#include "pycanha-core/conduction/surface_far_field.hpp"

namespace pycanha::conduction {

namespace {

using Corners = std::array<std::size_t, 3>;

// Two points closer than this, relative to the cell's size, are one.
constexpr double SAME_POINT = 1e-12;

// The nodes that take the flow: those at this share of the peak of the field a
// unit heat generation makes, each the same part of it.
constexpr double FAR_SHARE = 0.995;

// The cell's grid: `along` fractions of the segment's edge (and of the opposite
// one), `rings` rows from the opposite edge (row 0) to the segment's edge (row
// `rings`). A side of no length -- a triangle's, a pole, an apex -- is one
// node.
struct Grid {
    std::vector<double> along;
    std::size_t rings = 0;
    std::vector<Point3D> places;
    double size = 0.0;  // the diagonal of the box round the places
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
void number_nodes(Grid& grid) {
    const double same = SAME_POINT * grid.size;
    const auto one_place = [&grid, same](std::size_t first, std::size_t step,
                                         std::size_t count) {
        for (std::size_t k = 1; k < count; ++k) {
            const Point3D& place = grid.places[first + (k * step)];
            if ((place - grid.places[first]).norm() > same) {
                return false;
            }
        }
        return true;
    };
    const std::size_t rows = grid.rings + 1U;
    const std::size_t columns = grid.columns();
    const bool first_column = one_place(0U, columns, rows);
    const bool last_column = one_place(columns - 1U, columns, rows);
    const bool first_ring = one_place(0U, 1U, columns);
    const std::size_t last = grid.columns() - 1U;
    grid.node.assign(grid.places.size(), -1);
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

[[nodiscard]] Grid make_grid(const CellSurface& surface, std::size_t divisions,
                             double from, double to) {
    Grid grid{.along = along_fractions(divisions, from, to),
              .rings = divisions};
    grid.places.reserve((grid.rings + 1U) * grid.columns());
    for (std::size_t ring = 0; ring <= grid.rings; ++ring) {
        const double across =
            static_cast<double>(ring) / static_cast<double>(grid.rings);
        for (const double along : grid.along) {
            grid.places.push_back(surface(along, across));
        }
    }
    Point3D low = grid.places.front();
    Point3D high = low;
    for (const Point3D& place : grid.places) {
        low = low.cwiseMin(place);
        high = high.cwiseMax(place);
    }
    grid.size = (high - low).norm();
    number_nodes(grid);
    return grid;
}

[[nodiscard]] double triangle_area(const Grid& grid, const Corners& corner) {
    const Vector3D first = grid.places[corner[1]] - grid.places[corner[0]];
    const Vector3D second = grid.places[corner[2]] - grid.places[corner[0]];
    return 0.5 * first.cross(second).norm();
}

// The triangles of the grid, the diagonals alternating, with an area. A cut
// keeps or takes each quadrilateral of the grid whole, by its centre.
[[nodiscard]] std::vector<Corners> kept_triangles(const Grid& grid,
                                                  const PointFilter& kept) {
    const double least_area = SAME_POINT * grid.size * grid.size;
    std::vector<Corners> triangles;
    triangles.reserve(2U * grid.rings * grid.columns());
    const auto add = [&](const Corners& corner) {
        if (triangle_area(grid, corner) > least_area) {
            triangles.push_back(corner);  // else at a point: conducts nothing
        }
    };
    for (std::size_t ring = 0; ring < grid.rings; ++ring) {
        for (std::size_t column = 0; column + 1U < grid.columns(); ++column) {
            const std::size_t a = grid.at(ring, column);
            const std::size_t b = grid.at(ring + 1U, column);
            const std::size_t c = grid.at(ring + 1U, column + 1U);
            const std::size_t d = grid.at(ring, column + 1U);
            if (kept && !kept(0.25 * (grid.places[a] + grid.places[b] +
                                      grid.places[c] + grid.places[d]))) {
                continue;
            }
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
                                 double from, double to,
                                 const PointFilter& kept) {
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
        const std::size_t point = grid.at(grid.rings, column);
        const std::size_t node = grid.node_at(point);
        // Of a cut edge, only the nodes the cut leaves in place.
        if (u >= from - 1e-12 && u <= to + 1e-12 && used[node] &&
            (!kept || kept(grid.places[point]))) {
            places.row[node] = HELD;
            places.held = true;
        }
    }
    for (const bool collapsed : {false, true}) {
        for (std::size_t point = 0; point < grid.places.size(); ++point) {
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
        std::array<Vector3D, 3> opposite{};
        for (std::size_t k = 0; k < 3U; ++k) {
            opposite.at(k) = grid.places[corner.at((k + 2U) % 3U)] -
                             grid.places[corner.at((k + 1U) % 3U)];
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

// The mean of the field over the nodes the flow enters by: of `candidates`,
// those at FAR_SHARE of their peak, all alike.
[[nodiscard]] double far_mean(const std::vector<double>& temperature,
                              const std::vector<bool>& candidates,
                              const Places& places) {
    double peak = 0.0;
    std::vector<double> there;
    for (std::size_t node = 0; node < candidates.size(); ++node) {
        if (candidates[node] && places.row[node] >= 0) {
            there.push_back(
                temperature[static_cast<std::size_t>(places.row[node])]);
            peak = std::max(peak, there.back());
        }
    }
    double sum = 0.0;
    std::size_t count = 0;
    for (const double value : there) {
        if (value >= FAR_SHARE * peak) {
            sum += value;
            ++count;
        }
    }
    return peak > 0.0 ? sum / static_cast<double>(count) : 0.0;
}

[[nodiscard]] double solve_far_field(const CellSurface& surface, double from,
                                     double to, const PointFilter& kept,
                                     std::size_t divisions) {
    if (!(from >= 0.0 && from < to && to <= 1.0) || divisions == 0U) {
        throw std::invalid_argument(
            "cell_far_field: needs 0 <= from < to <= 1 and divisions > 0");
    }
    const Grid grid = make_grid(surface, divisions, from, to);
    const std::size_t edge = grid.at(grid.rings, 0);
    const bool no_edge = std::ranges::all_of(
        std::span(grid.places).subspan(edge), [&](const Point3D& place) {
            return (place - grid.places[edge]).norm() <= SAME_POINT * grid.size;
        });
    if (no_edge || !std::isfinite(grid.size)) {
        return 0.0;
    }
    const std::vector<Corners> triangles = kept_triangles(grid, kept);
    const Places places = place_nodes(grid, triangles, from, to, kept);
    if (places.free == 0U || !places.held) {
        return 0.0;  // nothing of the cell, or of the segment, survives
    }
    Envelope matrix = stiffness(grid, triangles, places);
    if (!matrix.factorize()) {
        return 0.0;
    }
    // By reciprocity the field of a unit heat generation: the flow enters where
    // it peaks, on the boundary of a whole cell and anywhere on a cut one.
    std::vector<double> temperature(places.free, 0.0);
    for (std::size_t node = 0; node < places.row.size(); ++node) {
        if (places.row[node] >= 0) {
            temperature[static_cast<std::size_t>(places.row[node])] =
                places.share[node];
        }
    }
    matrix.solve(temperature);
    const std::vector<bool> candidates =
        kept ? std::vector<bool>(static_cast<std::size_t>(grid.nodes), true)
             : outer_nodes(grid);
    const double far = far_mean(temperature, candidates, places);
    const double conductance = far > 0.0 ? places.area / far : 0.0;
    return std::isfinite(conductance) ? conductance : 0.0;
}

// The flat cell of four corners: their bilinear map.
[[nodiscard]] CellSurface bilinear(const std::array<Point3D, 4>& corners) {
    return [&corners](double along, double across) -> Point3D {
        const Point3D far_side =
            corners[0] + (along * (corners[1] - corners[0]));
        const Point3D near_side =
            corners[3] + (along * (corners[2] - corners[3]));
        return far_side + (across * (near_side - far_side));
    };
}

}  // namespace

double cell_far_field(const std::array<Point3D, 4>& corners, double from,
                      double to, std::size_t divisions) {
    return solve_far_field(bilinear(corners), from, to, {}, divisions);
}

double cell_far_field(const std::array<Point3D, 4>& corners, double from,
                      double to, const PointFilter& kept,
                      std::size_t divisions) {
    return solve_far_field(bilinear(corners), from, to, kept, divisions);
}

double surface_far_field(const CellSurface& surface, std::size_t divisions) {
    return solve_far_field(surface, 0.0, 1.0, {}, divisions);
}

double surface_far_field(const CellSurface& surface, const PointFilter& kept,
                         std::size_t divisions) {
    return solve_far_field(surface, 0.0, 1.0, kept, divisions);
}

}  // namespace pycanha::conduction
