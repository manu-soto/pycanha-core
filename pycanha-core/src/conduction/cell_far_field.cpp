#include "pycanha-core/conduction/cell_far_field.hpp"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace pycanha::conduction {

namespace {

using Point2 = Eigen::Vector2d;
using SparseMatrix = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;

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
// segment's edge (row `rings`). A collapsed side of a triangle is one node.
struct Grid {
    std::vector<double> along;
    std::size_t rings = 0;
    std::vector<Point2> points;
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
            if (first_ring && ring == 0U) {
                owner = grid.at(0, 0);
            } else if (first_column && column == 0U) {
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

[[nodiscard]] Grid make_grid(const std::array<Point2, 4>& corners, double size,
                             std::size_t divisions, double from, double to) {
    Grid grid{.along = along_fractions(divisions, from, to),
              .rings = divisions};
    grid.points.reserve((grid.rings + 1U) * grid.columns());
    for (std::size_t ring = 0; ring <= grid.rings; ++ring) {
        const double v =
            static_cast<double>(ring) / static_cast<double>(grid.rings);
        for (const double u : grid.along) {
            const Point2 far_side =
                corners[0] + (u * (corners[1] - corners[0]));
            const Point2 near_side =
                corners[3] + (u * (corners[2] - corners[3]));
            grid.points.push_back(far_side + (v * (near_side - far_side)));
        }
    }
    number_nodes(corners, size, grid);
    return grid;
}

// The stiffness of the free nodes and every node's share of the area.
struct System {
    SparseMatrix stiffness;
    Eigen::VectorXd share;
    std::vector<Eigen::Index> free;  // reduced index of each node, -1 held
};

void add_triangle(const Grid& grid, const std::array<std::size_t, 3>& corner,
                  double least_area, std::vector<Triplet>& triplets,
                  System& system) {
    const Point2& p0 = grid.points[corner[0]];
    const Eigen::Matrix2d edges{{grid.points[corner[1]].x() - p0.x(),
                                 grid.points[corner[2]].x() - p0.x()},
                                {grid.points[corner[1]].y() - p0.y(),
                                 grid.points[corner[2]].y() - p0.y()}};
    const double area = 0.5 * std::abs(edges.determinant());
    if (area <= least_area) {
        return;  // a corner of a triangle: no area, no conduction
    }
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
                triplets.emplace_back(row, col,
                                      local(static_cast<Eigen::Index>(a),
                                            static_cast<Eigen::Index>(b)));
            }
        }
    }
}

// The nodes held at zero: those of the segment, on the last ring.
[[nodiscard]] std::vector<bool> held_nodes(const Grid& grid, double from,
                                           double to) {
    std::vector<bool> held(static_cast<std::size_t>(grid.nodes), false);
    for (std::size_t column = 0; column < grid.columns(); ++column) {
        const double u = grid.along[column];
        if (u >= from - 1e-12 && u <= to + 1e-12) {
            held[static_cast<std::size_t>(
                grid.node[grid.at(grid.rings, column)])] = true;
        }
    }
    return held;
}

[[nodiscard]] System assemble(const Grid& grid, const std::vector<bool>& held,
                              double size) {
    System system;
    system.share = Eigen::VectorXd::Zero(grid.nodes);
    system.free.assign(static_cast<std::size_t>(grid.nodes), -1);
    Eigen::Index count = 0;
    for (std::size_t k = 0; k < held.size(); ++k) {
        if (!held[k]) {
            system.free[k] = count++;
        }
    }
    std::vector<Triplet> triplets;
    triplets.reserve(grid.points.size() * 12U);
    const double least_area = SAME_POINT * size * size;
    for (std::size_t ring = 0; ring < grid.rings; ++ring) {
        for (std::size_t column = 0; column + 1U < grid.columns(); ++column) {
            const std::size_t a = grid.at(ring, column);
            const std::size_t b = grid.at(ring + 1U, column);
            const std::size_t c = grid.at(ring + 1U, column + 1U);
            const std::size_t d = grid.at(ring, column + 1U);
            if ((ring + column) % 2U == 1U) {
                add_triangle(grid, {a, b, d}, least_area, triplets, system);
                add_triangle(grid, {b, c, d}, least_area, triplets, system);
            } else {
                add_triangle(grid, {a, b, c}, least_area, triplets, system);
                add_triangle(grid, {a, c, d}, least_area, triplets, system);
            }
        }
    }
    system.stiffness.resize(count, count);
    system.stiffness.setFromTriplets(triplets.begin(), triplets.end());
    return system;
}

// The highest temperature on the cell's boundary: where the flow enters, the
// boundary point the greatest thermal distance from the segment.
[[nodiscard]] double boundary_peak(const Grid& grid, const System& system,
                                   const Eigen::VectorXd& temperature) {
    double peak = 0.0;
    const std::size_t last = grid.columns() - 1U;
    for (std::size_t ring = 0; ring <= grid.rings; ++ring) {
        for (std::size_t column = 0; column <= last; ++column) {
            if (ring != 0U && ring != grid.rings && column != 0U &&
                column != last) {
                continue;
            }
            const Eigen::Index row = system.free[static_cast<std::size_t>(
                grid.node[grid.at(ring, column)])];
            if (row >= 0) {
                peak = std::max(peak, temperature[row]);
            }
        }
    }
    return peak;
}

}  // namespace

double cell_far_field(const std::array<Point3D, 4>& corners, double from,
                      double to, std::size_t divisions) {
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
    const Grid grid = make_grid(flat, size, divisions, from, to);
    const std::vector<bool> held = held_nodes(grid, from, to);
    const System system = assemble(grid, held, size);
    Eigen::VectorXd source(system.stiffness.rows());
    for (std::size_t k = 0; k < held.size(); ++k) {
        if (system.free[k] >= 0) {
            source[system.free[k]] = system.share[static_cast<Eigen::Index>(k)];
        }
    }
    const Eigen::SimplicialLDLT<SparseMatrix> solver(system.stiffness);
    if (solver.info() != Eigen::Success) {
        return 0.0;
    }
    const Eigen::VectorXd temperature = solver.solve(source);
    const double peak = boundary_peak(grid, system, temperature);
    const double conductance = peak > 0.0 ? area / peak : 0.0;
    return std::isfinite(conductance) ? conductance : 0.0;
}

}  // namespace pycanha::conduction
