#include "pycanha-core/conduction/cell_far_field.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "far_field.hpp"
#include "pycanha-core/conduction/surface_far_field.hpp"
#include "pycanha-core/globals.hpp"

namespace pycanha::conduction {

namespace {

using detail::EdgePiece;

// One triangle of the grid: its nodes, its area and its stiffness, the lower
// triangle by rows.
struct Triangle {
    std::array<std::size_t, 3> node{};
    double area = 0.0;
    std::array<double, 6> stiffness{};
};

// Two points closer than this, relative to the cell's size, are one.
constexpr double same_point = 1e-12;

// The nodes that take the flow: those at this share of the peak of the field a
// unit heat generation makes, each the same part of it.
constexpr double far_share = 0.995;

constexpr std::array<EdgePiece, 1> whole_edge{{{0.0, 1.0}}};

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

[[nodiscard]] std::vector<double> along_fractions(
    std::size_t divisions, std::span<const EdgePiece> pieces) {
    std::vector<double> along;
    along.reserve(divisions + 1U + (2U * pieces.size()));
    for (std::size_t i = 0; i <= divisions; ++i) {
        along.push_back(static_cast<double>(i) /
                        static_cast<double>(divisions));
    }
    for (const EdgePiece& piece : pieces) {
        along.push_back(piece[0]);
        along.push_back(piece[1]);
    }
    std::ranges::sort(along);
    const auto repeated = std::ranges::unique(
        along, [](double a, double b) { return std::abs(a - b) <= 1e-9; });
    along.erase(repeated.begin(), repeated.end());
    return along;
}

// Which grid points are one node: a side of the cell of no length.
void number_nodes(Grid& grid) {
    const double same = same_point * grid.size;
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
                             std::span<const EdgePiece> pieces) {
    Grid grid;
    grid.along = along_fractions(divisions, pieces);
    grid.rings = divisions;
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

[[nodiscard]] Triangle measure(const Grid& grid,
                               const std::array<std::size_t, 3>& corner) {
    // The edge opposite each corner, turned: the gradient of its shape
    // function times twice the area.
    const Point3D& first = grid.places[corner[0]];
    const Point3D& second = grid.places[corner[1]];
    const Point3D& third = grid.places[corner[2]];
    const std::array<Vector3D, 3> opposite{third - second, first - third,
                                           second - first};
    Triangle triangle{.node = {grid.node_at(corner[0]), grid.node_at(corner[1]),
                               grid.node_at(corner[2])},
                      .area = 0.5 * opposite[1].cross(opposite[2]).norm()};
    const double scale = 0.25 / triangle.area;
    std::size_t entry = 0;
    for (std::size_t a = 0; a < 3U; ++a) {
        for (std::size_t b = 0; b <= a; ++b) {
            triangle.stiffness.at(entry++) =
                scale * opposite.at(a).dot(opposite.at(b));
        }
    }
    return triangle;
}

// The triangles of the grid, the diagonals alternating, with an area. A cut
// keeps or takes each quadrilateral of the grid whole, by its centre.
[[nodiscard]] std::vector<Triangle> kept_triangles(const Grid& grid,
                                                   const PointFilter& kept) {
    const double least_area = same_point * grid.size * grid.size;
    std::vector<Triangle> triangles;
    triangles.reserve(2U * grid.rings * grid.columns());
    const auto add = [&](const std::array<std::size_t, 3>& corner) {
        const Triangle triangle = measure(grid, corner);
        if (triangle.area > least_area) {
            triangles.push_back(triangle);  // else at a point: no conduction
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

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
// A symmetric positive matrix by rows of its lower triangle, each from its
// first column with an entry to the diagonal. With the nodes numbered ring by
// ring a row is about a ring long, and its Cholesky factor fills nothing
// outside the rows, so both stay small.
class Envelope {
  public:
    explicit Envelope(std::size_t count)
        : _first(count), _start(count + 1U, 0U) {
        for (std::size_t row = 0; row < count; ++row) {
            _first[row] = row;
        }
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

    // The Cholesky factor in place, each diagonal entry inverted; false when
    // the matrix is not positive.
    [[nodiscard]] bool factorize() {
        for (std::size_t row = 0; row < rows(); ++row) {
            const std::size_t first = _first[row];
            double* const entries = &_value[_start[row]];
            double rest = entries[row - first];
            for (std::size_t column = first; column < row; ++column) {
                const std::size_t begin = std::max(first, _first[column]);
                const double* const above =
                    &_value[_start[column]] + (begin - _first[column]);
                const double entry =
                    (entries[column - first] -
                     dot(entries + (begin - first), above, column - begin)) *
                    _value[_start[column + 1U] - 1U];
                entries[column - first] = entry;
                rest -= entry * entry;
            }
            if (!(rest > 0.0)) {
                return false;
            }
            entries[row - first] = 1.0 / std::sqrt(rest);
        }
        return true;
    }

    // Solves in place with the factor.
    void solve(std::vector<double>& x) const {
        for (std::size_t row = 0; row < rows(); ++row) {
            const std::size_t first = _first[row];
            const double* const entries = &_value[_start[row]];
            x[row] = (x[row] - dot(entries, &x[first], row - first)) *
                     entries[row - first];
        }
        for (std::size_t row = rows(); row-- > 0U;) {
            const std::size_t first = _first[row];
            const double* const entries = &_value[_start[row]];
            x[row] *= entries[row - first];
            const double value = x[row];
            for (std::size_t column = first; column < row; ++column) {
                x[column] -= entries[column - first] * value;
            }
        }
    }

  private:
    // Four sums at a time: the rows are too short for a library call each.
    [[nodiscard]] static double dot(const double* a, const double* b,
                                    std::size_t count) {
        std::array<double, 4> sum{};
        std::size_t k = 0;
        for (; k + 4U <= count; k += 4U) {
            sum[0] += a[k] * b[k];
            sum[1] += a[k + 1U] * b[k + 1U];
            sum[2] += a[k + 2U] * b[k + 2U];
            sum[3] += a[k + 3U] * b[k + 3U];
        }
        for (; k < count; ++k) {
            sum[0] += a[k] * b[k];
        }
        return (sum[0] + sum[1]) + (sum[2] + sum[3]);
    }

    std::vector<std::size_t> _first;
    std::vector<std::size_t> _start;
    std::vector<double> _value;
};
// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)

// Each node's place in the system: its free index, or one of these two for a
// node on the segment or outside what is kept, and its share of the area.
constexpr std::int32_t held_row = -1;
constexpr std::int32_t outside_row = -2;

struct Places {
    std::vector<std::int32_t> row;
    std::vector<double> share;
    std::size_t free = 0;
    bool held = false;
    double area = 0.0;
};

// Whether each node is held: those of the pieces of the edge, and of a cut
// edge only the ones `edge_kept`, when it is given, leaves in place.
[[nodiscard]] std::vector<bool> held_nodes(const Grid& grid,
                                           std::span<const EdgePiece> pieces,
                                           const PointFilter& edge_kept) {
    std::vector<bool> held(static_cast<std::size_t>(grid.nodes), false);
    for (std::size_t column = 0; column < grid.columns(); ++column) {
        const double u = grid.along[column];
        const std::size_t point = grid.at(grid.rings, column);
        const bool on_piece =
            std::ranges::any_of(pieces, [u](const EdgePiece& piece) {
                return u >= piece[0] - 1e-12 && u <= piece[1] + 1e-12;
            });
        if (on_piece && (!edge_kept || edge_kept(grid.places[point]))) {
            held[grid.node_at(point)] = true;
        }
    }
    return held;
}

// The triangles that heat can leave by a held node. A cut may part a cell, and
// a part that touches none of the pieces has no steady field.
[[nodiscard]] std::vector<Triangle> drained_triangles(
    std::vector<Triangle> triangles, const std::vector<bool>& held) {
    // The nodes of one part are joined to one of them.
    std::vector<std::size_t> joined(held.size());
    std::iota(joined.begin(), joined.end(), std::size_t{0});
    const auto part_of = [&joined](std::size_t node) {
        while (joined[node] != node) {
            joined[node] = joined[joined[node]];
            node = joined[node];
        }
        return node;
    };
    for (const Triangle& triangle : triangles) {
        const std::size_t part = part_of(triangle.node[0]);
        joined[part_of(triangle.node[1])] = part;
        joined[part_of(triangle.node[2])] = part;
    }
    std::vector<bool> drained(held.size(), false);
    for (std::size_t node = 0; node < held.size(); ++node) {
        if (held[node]) {
            drained[part_of(node)] = true;
        }
    }
    std::erase_if(triangles, [&](const Triangle& triangle) {
        return !drained[part_of(triangle.node[0])];
    });
    return triangles;
}

// The free nodes numbered in the grid's order, the collapsed ones last: a
// node of a whole side touches every ring, and last it lengthens one row
// only.
[[nodiscard]] Places place_nodes(const Grid& grid,
                                 const std::vector<Triangle>& triangles,
                                 const std::vector<bool>& held) {
    Places places;
    places.row.assign(static_cast<std::size_t>(grid.nodes), outside_row);
    places.share.assign(static_cast<std::size_t>(grid.nodes), 0.0);
    std::vector<bool> used(static_cast<std::size_t>(grid.nodes), false);
    for (const Triangle& triangle : triangles) {
        for (const std::size_t node : triangle.node) {
            used[node] = true;
            places.share[node] += triangle.area / 3.0;
        }
        places.area += triangle.area;
    }
    for (std::size_t node = 0; node < held.size(); ++node) {
        if (held[node] && used[node]) {
            places.row[node] = held_row;
            places.held = true;
        }
    }
    for (const bool collapsed : {false, true}) {
        for (std::size_t point = 0; point < grid.places.size(); ++point) {
            const std::size_t node = grid.node_at(point);
            if (used[node] && places.row[node] == outside_row &&
                grid.collapsed[node] == collapsed) {
                places.row[node] = static_cast<std::int32_t>(places.free++);
            }
        }
    }
    return places;
}

// The stiffness of the free nodes: linear triangles.
[[nodiscard]] Envelope stiffness(const std::vector<Triangle>& triangles,
                                 const Places& places) {
    Envelope matrix(places.free);
    // The free pairs of a triangle's corners, the later row first.
    const auto each_pair = [&](const Triangle& triangle, const auto& act) {
        std::size_t entry = 0;
        for (std::size_t a = 0; a < 3U; ++a) {
            const std::int32_t row_a = places.row[triangle.node.at(a)];
            for (std::size_t b = 0; b <= a; ++b, ++entry) {
                const std::int32_t row_b = places.row[triangle.node.at(b)];
                if (row_a >= 0 && row_b >= 0) {
                    act(static_cast<std::size_t>(std::max(row_a, row_b)),
                        static_cast<std::size_t>(std::min(row_a, row_b)),
                        triangle.stiffness.at(entry));
                }
            }
        }
    };
    for (const Triangle& triangle : triangles) {
        each_pair(triangle,
                  [&](std::size_t row, std::size_t column, double /*value*/) {
                      matrix.reach(row, column);
                  });
    }
    matrix.allocate();
    for (const Triangle& triangle : triangles) {
        each_pair(triangle,
                  [&](std::size_t row, std::size_t column, double value) {
                      matrix.at(row, column) += value;
                  });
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
// those at far_share of their peak, all alike.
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
        if (value >= far_share * peak) {
            sum += value;
            ++count;
        }
    }
    return peak > 0.0 ? sum / static_cast<double>(count) : 0.0;
}

[[nodiscard]] double solve_far_field(const CellSurface& surface,
                                     std::span<const EdgePiece> pieces,
                                     const PointFilter& edge_kept,
                                     const PointFilter& kept,
                                     std::size_t divisions) {
    const bool on_edge =
        std::ranges::all_of(pieces, [](const EdgePiece& piece) {
            return piece[0] >= 0.0 && piece[0] < piece[1] && piece[1] <= 1.0;
        });
    if (!on_edge || divisions == 0U) {
        throw std::invalid_argument(
            "cell_far_field: needs 0 <= from < to <= 1 and divisions > 0");
    }
    const Grid grid = make_grid(surface, divisions, pieces);
    const std::size_t edge = grid.at(grid.rings, 0);
    const bool no_edge = std::ranges::all_of(
        std::span(grid.places).subspan(edge), [&](const Point3D& place) {
            return (place - grid.places[edge]).norm() <= same_point * grid.size;
        });
    if (no_edge || !std::isfinite(grid.size)) {
        return 0.0;
    }
    const std::vector<bool> held = held_nodes(grid, pieces, edge_kept);
    std::vector<Triangle> triangles = kept_triangles(grid, kept);
    if (kept) {
        triangles = drained_triangles(std::move(triangles), held);
    }
    const Places places = place_nodes(grid, triangles, held);
    if (places.free == 0U || !places.held) {
        return 0.0;  // nothing of the cell, or of the segment, survives
    }
    Envelope matrix = stiffness(triangles, places);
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

namespace detail {

double far_field_to_pieces(const CellSurface& surface,
                           std::span<const EdgePiece> pieces,
                           const PointFilter& kept) {
    if (pieces.empty()) {
        return 0.0;
    }
    return solve_far_field(
        surface, pieces, {}, kept,
        kept ? CUT_FAR_FIELD_DIVISIONS : CELL_FAR_FIELD_DIVISIONS);
}

double far_field_to_pieces(const std::array<Point3D, 4>& corners,
                           std::span<const EdgePiece> pieces,
                           const PointFilter& kept) {
    return far_field_to_pieces(bilinear(corners), pieces, kept);
}

}  // namespace detail

double cell_far_field(const std::array<Point3D, 4>& corners, double from,
                      double to, std::size_t divisions) {
    return solve_far_field(bilinear(corners),
                           std::array<EdgePiece, 1>{{{from, to}}}, {}, {},
                           divisions);
}

double cell_far_field(const std::array<Point3D, 4>& corners, double from,
                      double to, const PointFilter& kept,
                      std::size_t divisions) {
    return solve_far_field(bilinear(corners),
                           std::array<EdgePiece, 1>{{{from, to}}}, kept, kept,
                           divisions);
}

double surface_far_field(const CellSurface& surface, std::size_t divisions) {
    return solve_far_field(surface, whole_edge, {}, {}, divisions);
}

double surface_far_field(const CellSurface& surface, const PointFilter& kept,
                         std::size_t divisions) {
    return solve_far_field(surface, whole_edge, kept, kept, divisions);
}

}  // namespace pycanha::conduction
