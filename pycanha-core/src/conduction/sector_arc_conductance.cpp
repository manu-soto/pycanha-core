// The far-field conductance of an annular sector to one of its arcs; the one
// to a straight edge is links.cpp's.
#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "pycanha-core/conduction/model_parts.hpp"

namespace pycanha::conduction {

namespace {

// The arc's potential minus the area-mean potential of the sector, per
// unit of the heat over conductivity-thickness-angle, for the field linear in
// ln(r) with the heat entering through the inner arc and the outer arc held:
// 1/2 + beta^2 ln(beta) / (1 - beta^2), written from t = ln(beta) so that it
// stays accurate for a thin ring. One half when beta is zero.
[[nodiscard]] double outer_drop(double beta) noexcept {
    if (beta <= 0.0) {
        return 0.5;
    }
    const double log_beta = std::log(beta);
    return 0.5 +
           (log_beta * std::exp(2.0 * log_beta) / -std::expm1(2.0 * log_beta));
}

// The polar mesh of a sector of unit outer radius: vertices, linear
// triangles, and each vertex's ring, 0 the inner arc (or the centre) and
// `divisions` the outer arc. A full revolution closes on itself; at the
// centre every quadrilateral of the fan collapses to a triangle. Each
// quadrilateral is split along its (i, j) - (i + 1, j + 1) diagonal.
struct PolarMesh {
    std::vector<std::array<double, 2>> points;
    std::vector<std::array<std::size_t, 3>> triangles;
    std::vector<std::size_t> ring;
};

[[nodiscard]] PolarMesh polar_mesh(double span, double beta,
                                   std::size_t divisions) {
    const bool full = std::abs(span - (2.0 * std::numbers::pi)) < 1e-9;
    const std::size_t around = full ? divisions : divisions + 1U;
    PolarMesh mesh;
    std::vector<std::size_t> index((divisions + 1U) * around, 0U);
    const auto slot = [around](std::size_t i, std::size_t j) {
        return (i * around) + j;
    };
    for (std::size_t i = 0; i <= divisions; ++i) {
        const double radius = beta + ((1.0 - beta) * static_cast<double>(i) /
                                      static_cast<double>(divisions));
        if (radius == 0.0) {
            for (std::size_t j = 0; j < around; ++j) {
                index[slot(i, j)] = mesh.points.size();
            }
            mesh.points.push_back({0.0, 0.0});
            mesh.ring.push_back(i);
            continue;
        }
        for (std::size_t j = 0; j < around; ++j) {
            const double angle =
                span * static_cast<double>(j) / static_cast<double>(divisions);
            index[slot(i, j)] = mesh.points.size();
            mesh.points.push_back(
                {radius * std::cos(angle), radius * std::sin(angle)});
            mesh.ring.push_back(i);
        }
    }
    for (std::size_t j = 0; j < divisions; ++j) {
        const std::size_t next = full ? (j + 1U) % divisions : j + 1U;
        for (std::size_t i = 0; i < divisions; ++i) {
            const std::size_t a = index[slot(i, j)];
            const std::size_t b = index[slot(i + 1U, j)];
            const std::size_t c = index[slot(i + 1U, next)];
            const std::size_t d = index[slot(i, next)];
            mesh.triangles.push_back({a, b, c});
            if (a != d) {
                mesh.triangles.push_back({a, c, d});
            }
        }
    }
    return mesh;
}

// The heat entering through the arc of `ring` as a uniform flux, each chord
// shared by its two ends; the vertices of a ring are stored in angular order,
// and a full revolution's arc closes on its first vertex.
void arc_loads(const PolarMesh& mesh, std::size_t ring, bool full,
               std::vector<double>& loads) {
    std::vector<std::size_t> arc;
    for (std::size_t vertex = 0; vertex < mesh.ring.size(); ++vertex) {
        if (mesh.ring[vertex] == ring) {
            arc.push_back(vertex);
        }
    }
    const std::size_t chords = full ? arc.size() : arc.size() - 1U;
    for (std::size_t chord = 0; chord < chords; ++chord) {
        const std::size_t a = arc[chord];
        const std::size_t b = arc[(chord + 1U) % arc.size()];
        const double length = std::hypot(mesh.points[a][0] - mesh.points[b][0],
                                         mesh.points[a][1] - mesh.points[b][1]);
        loads[a] += 0.5 * length;
        loads[b] += 0.5 * length;
    }
}

/// The linear-triangle stiffness over the free vertices (`free_slot`, -1 for a
// held one), and each vertex's share of the area for the exact mean of the
// field.
struct Assembly {
    Eigen::MatrixXd stiffness;
    std::vector<double> lumped;
    double area = 0.0;
};

// Adds one triangle's stiffness and area to the assembly.
void add_triangle(const PolarMesh& mesh,
                  const std::array<std::size_t, 3>& triangle,
                  const std::vector<Eigen::Index>& free_slot,
                  Assembly& assembly) {
    std::array<double, 3> gradient_x{};
    std::array<double, 3> gradient_y{};
    for (std::size_t corner = 0; corner < 3U; ++corner) {
        const auto& next = mesh.points[triangle.at((corner + 1U) % 3U)];
        const auto& after = mesh.points[triangle.at((corner + 2U) % 3U)];
        gradient_x.at(corner) = next[1] - after[1];
        gradient_y.at(corner) = after[0] - next[0];
    }
    const double area = 0.5 * std::abs((gradient_y[2] * gradient_x[1]) -
                                       (gradient_y[1] * gradient_x[2]));
    assembly.area += area;
    for (std::size_t row = 0; row < 3U; ++row) {
        assembly.lumped[triangle.at(row)] += area / 3.0;
        for (std::size_t col = 0; col < 3U; ++col) {
            const Eigen::Index row_slot = free_slot[triangle.at(row)];
            const Eigen::Index col_slot = free_slot[triangle.at(col)];
            if (row_slot >= 0 && col_slot >= 0) {
                assembly.stiffness(row_slot, col_slot) +=
                    ((gradient_x.at(row) * gradient_x.at(col)) +
                     (gradient_y.at(row) * gradient_y.at(col))) /
                    (4.0 * area);
            }
        }
    }
}

// Heat over the area-mean temperature of the linear field, the vertices of
// `held_ring` at zero and `loads` entering.
[[nodiscard]] double solve_mean(const PolarMesh& mesh, std::size_t held_ring,
                                const std::vector<double>& loads) {
    const std::size_t count = mesh.points.size();
    std::vector<Eigen::Index> free_slot(count, -1);
    Eigen::Index unknowns = 0;
    for (std::size_t vertex = 0; vertex < count; ++vertex) {
        if (mesh.ring[vertex] != held_ring) {
            free_slot[vertex] = unknowns++;
        }
    }
    Assembly assembly{.stiffness = Eigen::MatrixXd::Zero(unknowns, unknowns),
                      .lumped = std::vector<double>(count, 0.0)};
    for (const auto& triangle : mesh.triangles) {
        add_triangle(mesh, triangle, free_slot, assembly);
    }
    Eigen::VectorXd right = Eigen::VectorXd::Zero(unknowns);
    for (std::size_t vertex = 0; vertex < count; ++vertex) {
        if (free_slot[vertex] >= 0) {
            right(free_slot[vertex]) = loads[vertex];
        }
    }
    const Eigen::VectorXd temperature = assembly.stiffness.ldlt().solve(right);
    double mean = 0.0;
    for (std::size_t vertex = 0; vertex < count; ++vertex) {
        if (free_slot[vertex] >= 0) {
            mean += assembly.lumped[vertex] * temperature(free_slot[vertex]);
        }
    }
    mean /= assembly.area;
    const double heat = std::accumulate(loads.begin(), loads.end(), 0.0);
    return mean > 0.0 ? heat / mean : 0.0;
}

}  // namespace

double sector_arc_conductance(double span, double beta, bool to_outer,
                              std::size_t divisions) {
    if (!(span > 0.0) || !(span <= (2.0 * std::numbers::pi) + 1e-12)) {
        throw std::invalid_argument("sector_arc_conductance: the angle " +
                                    std::to_string(span) +
                                    " is not in (0, 2 pi]");
    }
    if (!(beta >= 0.0) || !(beta < 1.0)) {
        throw std::invalid_argument(
            "sector_arc_conductance: the radius ratio " + std::to_string(beta) +
            " does not make a ring");
    }
    if (!to_outer && beta == 0.0) {
        throw std::invalid_argument(
            "sector_arc_conductance: a sector that reaches the centre has no "
            "inner arc");
    }
    if (divisions == 0U) {
        const double drop =
            to_outer ? outer_drop(beta) : -std::log(beta) - outer_drop(beta);
        return drop > 0.0 ? span / drop : 0.0;
    }
    const PolarMesh mesh = polar_mesh(span, beta, divisions);
    const bool full = std::abs(span - (2.0 * std::numbers::pi)) < 1e-9;
    std::vector<double> loads(mesh.points.size(), 0.0);
    if (!to_outer) {
        arc_loads(mesh, divisions, full, loads);
        return solve_mean(mesh, 0U, loads);
    }
    if (beta == 0.0) {
        loads[0] = 1.0;  // the centre vertex
    } else {
        arc_loads(mesh, 0U, full, loads);
    }
    return solve_mean(mesh, divisions, loads);
}

}  // namespace pycanha::conduction
