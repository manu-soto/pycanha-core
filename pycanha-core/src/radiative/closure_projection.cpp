// Constrained-least-squares closure projection (see closure_projection.hpp
// for the derivation).
//
// The blend x = r + v * lambda is the same a + f * (b - a) shape the weight
// table has, so this file is compiled with -ffp-contract=off for the same
// reason: an FMA rounds once instead of twice and would make the result
// depend on whether the compiler chose to contract.

#include "closure_projection.hpp"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pair_walk.hpp"

namespace pycanha::radiative::detail {

namespace {

// What each row needs from the projection: how far its raw closure missed
// the target, and how much the entries it owns are able to move (which is
// also the diagonal of C V C^T).
struct RowBudget {
    std::vector<double> capacity;
    std::vector<double> sum;
    // 1 for a row that carries a closure equation. A row with no target, or
    // whose entries cannot move at all, gets none: the second case would
    // otherwise put a zero on the diagonal and make the system singular for
    // a reason that is not the geometry's fault.
    std::vector<char> constrained;
};

// One pass over the stored entries. An entry (i, j) with j < faces belongs
// to BOTH row i's and row j's constraint — that is exactly what makes the
// system couple rows instead of decomposing into independent per-row
// renormalizations. The diagonal entry (i, i) belongs to row i once.
[[nodiscard]] RowBudget row_budget(std::span<const RowEntries> rows,
                                   std::span<const double> targets,
                                   std::size_t faces) {
    RowBudget budget;
    budget.capacity.assign(rows.size(), 0.0);
    budget.sum.assign(rows.size(), 0.0);
    budget.constrained.assign(rows.size(), 0);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const RowEntries& entries = rows[row];
        for (std::size_t at = 0; at < entries.values.size(); ++at) {
            const auto column = static_cast<std::size_t>(entries.columns[at]);
            budget.capacity[row] += entries.variances[at];
            budget.sum[row] += entries.values[at];
            if (column < faces && column != row) {
                budget.capacity[column] += entries.variances[at];
                budget.sum[column] += entries.values[at];
            }
        }
    }
    for (std::size_t row = 0; row < rows.size(); ++row) {
        budget.constrained[row] =
            static_cast<char>(targets[row] > 0.0 && budget.capacity[row] > 0.0);
    }
    return budget;
}

struct ClosureSystem {
    Eigen::SparseMatrix<double> matrix;
    Eigen::VectorXd deficit;
};

[[nodiscard]] ClosureSystem build_system(std::span<const RowEntries> rows,
                                         std::span<const double> targets,
                                         const RowBudget& budget,
                                         std::size_t faces) {
    const std::size_t count = rows.size();
    const auto size = static_cast<Eigen::Index>(count);
    // Triplets are indexed by the matrix's own StorageIndex, which is
    // narrower than Eigen::Index; feeding them the wider type is a silent
    // truncation that MSVC rejects outright.
    using TripletIndex = Eigen::SparseMatrix<double>::StorageIndex;
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(count * 3);
    ClosureSystem system{.matrix = Eigen::SparseMatrix<double>(size, size),
                         .deficit = Eigen::VectorXd::Zero(size)};
    for (std::size_t row = 0; row < count; ++row) {
        const auto index = static_cast<TripletIndex>(row);
        if (budget.constrained[row] == 0) {
            // An identity equation with a zero right-hand side: the row's
            // multiplier comes out exactly zero, so it neither moves its own
            // entries nor leaks into anyone else's.
            triplets.emplace_back(index, index, 1.0);
            continue;
        }
        system.deficit(index) = targets[row] - budget.sum[row];
        triplets.emplace_back(index, index, budget.capacity[row]);
    }
    for (std::size_t row = 0; row < count; ++row) {
        if (budget.constrained[row] == 0) {
            continue;
        }
        const RowEntries& entries = rows[row];
        for (std::size_t at = 0; at < entries.values.size(); ++at) {
            const auto column = static_cast<std::size_t>(entries.columns[at]);
            if (column >= faces || column == row ||
                budget.constrained[column] == 0) {
                continue;
            }
            const auto index = static_cast<TripletIndex>(row);
            const auto other = static_cast<TripletIndex>(column);
            triplets.emplace_back(index, other, entries.variances[at]);
            triplets.emplace_back(other, index, entries.variances[at]);
        }
    }
    system.matrix.setFromTriplets(triplets.begin(), triplets.end());
    return system;
}

// True when no pivot has collapsed against its own row's scale. The
// factorization does not pivot, so a rank-deficient system shows up that way
// rather than as a failure code, and comparing each pivot to the
// corresponding diagonal of the system keeps the test free of the wide scale
// spread between a capacity and an identity row. The solver reorders the rows,
// so its pivots are put back in the order of the system first.
[[nodiscard]] bool pivots_are_sound(
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>& solver,
    const Eigen::SparseMatrix<double>& matrix) {
    constexpr double pivot_tolerance = 1e-12;
    Eigen::VectorXd pivots = solver.vectorD();
    if (solver.permutationPinv().size() > 0) {
        pivots = solver.permutationPinv() * pivots;
    }
    for (Eigen::Index index = 0; index < matrix.rows(); ++index) {
        const double scale = matrix.coeff(index, index);
        if (scale > 0.0 &&
            !(std::abs(pivots(index)) > pivot_tolerance * scale)) {
            return false;
        }
    }
    return true;
}

// The solution of the factorized system, or nothing when it failed or is not
// finite.
[[nodiscard]] std::optional<Eigen::VectorXd> solved(
    const Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>& solver,
    const ClosureSystem& system) {
    Eigen::VectorXd multiplier = solver.solve(system.deficit);
    if (solver.info() == Eigen::Success &&
        multiplier.size() == system.matrix.rows() && multiplier.allFinite()) {
        return multiplier;
    }
    return std::nullopt;
}

// Dependent row closures make the system singular. Each diagonal entry is
// raised by `regularization` of itself: the multipliers then minimise the
// closure residual in the least-squares sense, which is zero where the
// closures agree, and the part of the multipliers along the null space,
// however large, moves no entry (V C^T maps it to zero).
constexpr double regularization = 1e-10;

[[nodiscard]] Eigen::VectorXd solve_multipliers(const ClosureSystem& system,
                                                bool& regularized) {
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver;
    solver.compute(system.matrix);
    if (solver.info() == Eigen::Success &&
        pivots_are_sound(solver, system.matrix)) {
        if (auto multiplier = solved(solver, system)) {
            return *std::move(multiplier);
        }
    }
    Eigen::SparseMatrix<double> raised = system.matrix;
    for (Eigen::Index index = 0; index < raised.rows(); ++index) {
        raised.coeffRef(index, index) *= 1.0 + regularization;
    }
    solver.compute(raised);
    if (solver.info() == Eigen::Success) {
        if (auto multiplier = solved(solver, system)) {
            regularized = true;
            return *std::move(multiplier);
        }
    }
    throw std::runtime_error(
        "pycanha::radiative: the closure system of the constrained "
        "least-squares triangulation cannot be solved even regularised (a "
        "variance or a target that is not finite). Use "
        "TriangulationMode::RayDensity for this model.");
}

// An entry the projection held at zero, with what it held before.
struct Held {
    std::size_t row = 0;
    std::size_t at = 0;
    double value = 0.0;
    double variance = 0.0;
};

[[nodiscard]] double moved_value(std::span<const RowEntries> rows,
                                 const Eigen::VectorXd& multiplier,
                                 std::size_t faces, std::size_t row,
                                 std::size_t at, double value,
                                 double variance) {
    const auto column = static_cast<std::size_t>(rows[row].columns[at]);
    double total = multiplier(static_cast<Eigen::Index>(row));
    if (column < faces && column != row) {
        total += multiplier(static_cast<Eigen::Index>(column));
    }
    return value + (variance * total);
}

// Gives back their values to the held entries the multipliers would make
// grow; true when one was released.
bool release_held(std::span<RowEntries> rows, std::vector<Held>& held,
                  const Eigen::VectorXd& multiplier, std::size_t faces) {
    const auto first = std::ranges::partition(held, [&](const Held& entry) {
        return !(moved_value(rows, multiplier, faces, entry.row, entry.at,
                             entry.value, entry.variance) > 0.0);
    });
    if (first.empty()) {
        return false;
    }
    for (const Held& entry : first) {
        rows[entry.row].values[entry.at] = entry.value;
        rows[entry.row].variances[entry.at] = entry.variance;
    }
    held.erase(first.begin(), first.end());
    return true;
}

// Holds at zero every entry outside `signed_column` that the multipliers
// would make negative; true when one was held.
bool hold_negatives(std::span<RowEntries> rows, std::vector<Held>& held,
                    const Eigen::VectorXd& multiplier, std::size_t faces,
                    std::size_t signed_column) {
    const std::size_t count = rows.size();
    std::vector<std::vector<std::size_t>> negative(count);
    const unsigned threads = worker_count({}, count, count);
    parallel_for_index(count, threads, [&](std::size_t row) {
        const RowEntries& entries = rows[row];
        for (std::size_t at = 0; at < entries.values.size(); ++at) {
            if (std::cmp_equal(entries.columns[at], signed_column)) {
                continue;
            }
            if (moved_value(rows, multiplier, faces, row, at,
                            entries.values[at], entries.variances[at]) < 0.0) {
                negative[row].push_back(at);
            }
        }
    });
    bool any = false;
    for (std::size_t row = 0; row < count; ++row) {
        for (const std::size_t at : negative[row]) {
            RowEntries& entries = rows[row];
            held.push_back({.row = row,
                            .at = at,
                            .value = entries.values[at],
                            .variance = entries.variances[at]});
            entries.values[at] = 0.0;
            entries.variances[at] = 0.0;
            any = true;
        }
    }
    return any;
}

// After the last allowed iteration only: an entry still negative is set to
// zero, leaving its rows a little off their closure.
void zero_negatives(std::span<RowEntries> rows, std::size_t signed_column) {
    for (RowEntries& entries : rows) {
        for (std::size_t at = 0; at < entries.values.size(); ++at) {
            if (std::cmp_not_equal(entries.columns[at], signed_column) &&
                entries.values[at] < 0.0) {
                entries.values[at] = 0.0;
            }
        }
    }
}

void apply_correction(std::span<RowEntries> rows,
                      const Eigen::VectorXd& multiplier, std::size_t faces) {
    const std::size_t count = rows.size();
    const unsigned threads = worker_count({}, count, count);
    parallel_for_index(count, threads, [&](std::size_t row) {
        RowEntries& entries = rows[row];
        const double own = multiplier(static_cast<Eigen::Index>(row));
        for (std::size_t at = 0; at < entries.values.size(); ++at) {
            const auto column = static_cast<std::size_t>(entries.columns[at]);
            double total = own;
            if (column < faces && column != row) {
                total += multiplier(static_cast<Eigen::Index>(column));
            }
            entries.values[at] += entries.variances[at] * total;
        }
    });
}

}  // namespace

BlueEstimate blue_combine(double forward, double backward, double u_forward,
                          double u_backward) {
    const bool has_forward = u_forward > 0.0;
    const bool has_backward = u_backward > 0.0;
    if (has_forward && has_backward) {
        // Var(forward) is proportional to u_forward and Var(backward) to
        // u_backward, so the minimum-variance weight of the forward estimate
        // is u_backward / (u_forward + u_backward) and the combined variance
        // is their harmonic mean.
        const double total = u_forward + u_backward;
        const double weight = u_backward / total;
        const double value = (weight * forward) + ((1.0 - weight) * backward);
        // The magnitude, because the exchange lost column accumulates
        // Russian-roulette withdrawals and can come out negative; a negative
        // variance would make the dual system indefinite for a reason that
        // has nothing to do with how well that entry is known.
        return {.value = value,
                .variance = std::abs(value) * (u_forward * u_backward / total)};
    }
    // Only one direction carries samples; the other has an infinite variance
    // proxy, so the weight passes entirely to the one that does.
    if (has_forward) {
        return {.value = forward, .variance = std::abs(forward) * u_forward};
    }
    if (has_backward) {
        return {.value = backward, .variance = std::abs(backward) * u_backward};
    }
    // Nothing was sampled either way: nothing to move and nothing to prefer.
    return {.value = forward, .variance = 0.0};
}

ClosureOutcome project_onto_closure(std::span<RowEntries> rows,
                                    std::span<const double> targets,
                                    std::size_t faces,
                                    std::size_t signed_column) {
    if (targets.size() != rows.size()) {
        throw std::invalid_argument(
            "pycanha::radiative: the closure projection needs one target per "
            "matrix row");
    }
    ClosureOutcome outcome;
    if (rows.empty()) {
        return outcome;  // nothing to close, and no system to build
    }
    // A held entry is released at most in the first iterations; after them
    // each iteration holds one more entry or stops, so the loop ends.
    constexpr int release_iterations = 10;
    constexpr int max_iterations = 50;
    std::vector<Held> held;
    while (true) {
        ++outcome.iterations;
        const RowBudget budget = row_budget(rows, targets, faces);
        const ClosureSystem system = build_system(rows, targets, budget, faces);
        const Eigen::VectorXd multiplier =
            solve_multipliers(system, outcome.regularized);
        bool changed = outcome.iterations <= release_iterations &&
                       release_held(rows, held, multiplier, faces);
        changed =
            hold_negatives(rows, held, multiplier, faces, signed_column) ||
            changed;
        if (!changed || outcome.iterations >= max_iterations) {
            apply_correction(rows, multiplier, faces);
            if (changed) {
                zero_negatives(rows, signed_column);
            }
            outcome.held = held.size();
            return outcome;
        }
    }
}

}  // namespace pycanha::radiative::detail
