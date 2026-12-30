#include "corrected_solver.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "linearized_network.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/utils/profiling.hpp"

namespace pycanha::solvers::detail {

namespace {

// Restart length of the iterations.
constexpr Index restart_length = 20;
// A residual this many times the aim still counts as converged.
constexpr double accepted_ratio = 100.0;
// A new Krylov direction this much smaller than the vector it came from
// means the solution lies in the basis already.
constexpr double exhausted_ratio = 1e-14;
// The most memory the Krylov vectors of one block of columns take [bytes].
constexpr double block_bytes = 256.0 * 1024.0 * 1024.0;

// One column's Arnoldi process within a restart cycle: the Hessenberg
// matrix, and the same reduced by Givens rotations as it grows.
struct Arnoldi {
    Eigen::MatrixXd hessenberg;
    Eigen::MatrixXd triangular;
    Eigen::VectorXd cosines;
    Eigen::VectorXd sines;
    Eigen::VectorXd reduced;
    double start_norm{0.0};
    double target{0.0};
    // Steps done in this cycle; the column stops once it converged.
    Index steps{0};
    bool done{true};

    void start(double residual, double wanted) {
        hessenberg.setZero(restart_length + 1, restart_length);
        triangular.setZero(restart_length + 1, restart_length);
        cosines.setZero(restart_length);
        sines.setZero(restart_length);
        reduced.setZero(restart_length + 1);
        reduced(0) = residual;
        start_norm = residual;
        target = wanted;
        steps = 0;
        done = false;
    }

    // Reduces column `step` of the Hessenberg matrix and returns the
    // residual after it.
    double rotate(Index step) {
        triangular.col(step) = hessenberg.col(step);
        auto column = triangular.col(step);
        for (Index i = 0; i < step; ++i) {
            const double upper =
                (cosines(i) * column(i)) + (sines(i) * column(i + 1));
            column(i + 1) =
                (-sines(i) * column(i)) + (cosines(i) * column(i + 1));
            column(i) = upper;
        }
        const double norm = std::hypot(column(step), column(step + 1));
        cosines(step) = (norm == 0.0) ? 1.0 : column(step) / norm;
        sines(step) = (norm == 0.0) ? 0.0 : column(step + 1) / norm;
        column(step) = norm;
        column(step + 1) = 0.0;
        reduced(step + 1) = -sines(step) * reduced(step);
        reduced(step) *= cosines(step);
        steps = step + 1;
        return std::abs(reduced(step + 1));
    }

    // The weights of the solved Krylov vectors in the solution.
    [[nodiscard]] Eigen::VectorXd weights() const {
        return triangular.topLeftCorner(steps, steps)
            .triangularView<Eigen::Upper>()
            .solve(reduced.head(steps));
    }

    // The residual's coordinates in the Krylov vectors, for those weights.
    [[nodiscard]] Eigen::VectorXd residual_weights(
        const Eigen::VectorXd& chosen) const {
        Eigen::VectorXd left =
            -(hessenberg.topLeftCorner(steps + 1, steps) * chosen);
        left(0) += start_norm;
        return left;
    }
};

// The columns `columns` of `matrix`.
[[nodiscard]] Eigen::MatrixXd gathered(const Eigen::MatrixXd& matrix,
                                       std::span<const Index> columns) {
    Eigen::MatrixXd part(matrix.rows(), to_idx(columns.size()));
    for (std::size_t k = 0U; k < columns.size(); ++k) {
        part.col(to_idx(k)) = matrix.col(columns[k]);
    }
    return part;
}

}  // namespace

struct CorrectedSolver::Workspace {
    LinearizedNetwork* network{nullptr};
    const MatrixProduct* multiply{nullptr};
    std::string_view what;
    int solves{0};
    double aim{0.0};
    int most_solves{0};
    // Norms of the right-hand sides.
    Eigen::VectorXd scale;
    Eigen::MatrixXd residual;
    // Krylov vectors: basis[i] holds vector i of every column, solved[i] its
    // solve on the factors.
    std::vector<Eigen::MatrixXd> basis;
    std::vector<Eigen::MatrixXd> solved;
    std::vector<Arnoldi> processes;
    // The columns still iterating, packed.
    Eigen::MatrixXd packed;
    Eigen::MatrixXd packed_solution;
    Eigen::MatrixXd next;

    void solve_factors(Eigen::MatrixXd& rhs, Eigen::MatrixXd& solution);
    // The columns whose relative residual is above the aim; `worst` is the
    // largest one, infinite when a residual is not finite.
    [[nodiscard]] std::vector<Index> unconverged(double& worst) const;
    // Makes room for vector `step` and its solve, and for the next vector.
    void reserve(Index step);
    void arnoldi_step(Index step, const std::vector<Index>& running);
    void restart_cycle(const std::vector<Index>& active,
                       Eigen::MatrixXd& solution);
    // Solves the columns of rhs, none of them zero; returns the largest
    // relative residual left.
    [[nodiscard]] double solve_block(const Eigen::MatrixXd& rhs,
                                     const Eigen::MatrixXd& guess,
                                     Eigen::MatrixXd& solution);
};

void CorrectedSolver::Workspace::solve_factors(Eigen::MatrixXd& rhs,
                                               Eigen::MatrixXd& solution) {
    PYCANHA_PROFILE_SCOPE("Corrected solve: factors");
    ++solves;
    solution.setZero(rhs.rows(), rhs.cols());
    if (!network->solve(rhs, solution)) {
        throw std::runtime_error(std::string(what) + ": solve failed (" +
                                 network->error_message() + ")");
    }
}

std::vector<Index> CorrectedSolver::Workspace::unconverged(
    double& worst) const {
    std::vector<Index> active;
    worst = 0.0;
    for (Index column = 0; column < residual.cols(); ++column) {
        const double relative = residual.col(column).norm() / scale(column);
        if (!std::isfinite(relative)) {
            // Not a solution, and no iteration makes it one.
            worst = std::numeric_limits<double>::infinity();
            return {};
        }
        worst = std::max(worst, relative);
        if (relative > aim) {
            active.push_back(column);
        }
    }
    return active;
}

void CorrectedSolver::Workspace::reserve(Index step) {
    const auto needed = to_sizet(step) + 2U;
    if (basis.size() < needed) {
        basis.resize(needed);
        solved.resize(needed);
    }
    // No reallocation while the size stays.
    basis[needed - 2U].resize(residual.rows(), residual.cols());
    basis[needed - 1U].resize(residual.rows(), residual.cols());
    solved[needed - 2U].resize(residual.rows(), residual.cols());
}

void CorrectedSolver::Workspace::arnoldi_step(
    Index step, const std::vector<Index>& running) {
    const auto count = to_idx(running.size());
    const auto current = to_sizet(step);
    packed.resize(residual.rows(), count);
    for (Index k = 0; k < count; ++k) {
        packed.col(k) = basis[current].col(running[to_sizet(k)]);
    }
    solve_factors(packed, packed_solution);
    (*multiply)(packed, packed_solution, next);
    for (Index k = 0; k < count; ++k) {
        const Index column = running[to_sizet(k)];
        auto& process = processes[to_sizet(column)];
        solved[current].col(column) = packed_solution.col(k);
        auto direction = next.col(k);
        const double before = direction.norm();
        for (Index i = 0; i <= step; ++i) {
            const auto& earlier = basis[to_sizet(i)];
            const double projection = earlier.col(column).dot(direction);
            process.hessenberg(i, step) = projection;
            direction -= projection * earlier.col(column);
        }
        const double norm = direction.norm();
        const bool exhausted = norm <= exhausted_ratio * before;
        process.hessenberg(step + 1, step) = exhausted ? 0.0 : norm;
        if (exhausted) {
            basis[current + 1U].col(column).setZero();
        } else {
            basis[current + 1U].col(column) = direction / norm;
        }
        const double left = process.rotate(step);
        process.done = exhausted || !(left > process.target);
    }
}

void CorrectedSolver::Workspace::restart_cycle(const std::vector<Index>& active,
                                               Eigen::MatrixXd& solution) {
    reserve(0);
    processes.resize(to_sizet(residual.cols()));
    for (const Index column : active) {
        const double norm = residual.col(column).norm();
        basis[0].col(column) = residual.col(column) / norm;
        processes[to_sizet(column)].start(norm, aim * scale(column));
    }
    std::vector<Index> running = active;
    for (Index step = 0;
         (step < restart_length) && !running.empty() && (solves < most_solves);
         ++step) {
        reserve(step);
        arnoldi_step(step, running);
        std::erase_if(running, [this](Index column) {
            return processes[to_sizet(column)].done;
        });
    }
    for (const Index column : active) {
        const auto& process = processes[to_sizet(column)];
        const Eigen::VectorXd weights = process.weights();
        const Eigen::VectorXd left = process.residual_weights(weights);
        residual.col(column) = left(0) * basis[0].col(column);
        for (Index i = 0; i < process.steps; ++i) {
            solution.col(column) +=
                weights(i) * solved[to_sizet(i)].col(column);
            residual.col(column) +=
                left(i + 1) * basis[to_sizet(i) + 1U].col(column);
        }
    }
}

double CorrectedSolver::Workspace::solve_block(const Eigen::MatrixXd& rhs,
                                               const Eigen::MatrixXd& guess,
                                               Eigen::MatrixXd& solution) {
    scale = rhs.colwise().norm().transpose();
    if (guess.cols() == rhs.cols()) {
        (*multiply)(Eigen::MatrixXd{}, guess, next);
        residual = rhs - next;
        solution = guess;
    } else {
        residual = rhs;
        solution.setZero(rhs.rows(), rhs.cols());
    }
    double worst = 0.0;
    std::vector<Index> active = unconverged(worst);
    if (std::isfinite(worst)) {
        // One iteration at least, however good the guess: with the factors
        // of K itself it gives the exact solution.
        active.clear();
        for (Index column = 0; column < residual.cols(); ++column) {
            if (!residual.col(column).isZero(0.0)) {
                active.push_back(column);
            }
        }
    }
    const int first = solves;
    most_solves += first;
    while (!active.empty() && (solves < most_solves)) {
        restart_cycle(active, solution);
        active = unconverged(worst);
    }
    most_solves -= first;
    return worst;
}

CorrectedSolver::CorrectedSolver()
    : _workspace(std::make_unique<Workspace>()) {}

CorrectedSolver::~CorrectedSolver() = default;

CorrectedSolve CorrectedSolver::solve(LinearizedNetwork& network,
                                      const MatrixProduct& multiply,
                                      const Eigen::MatrixXd& rhs,
                                      const Eigen::MatrixXd& guess,
                                      const CorrectedLimits& limits,
                                      Eigen::MatrixXd& solution,
                                      std::string_view what) {
    auto& work = *_workspace;
    work.network = &network;
    work.multiply = &multiply;
    work.what = what;
    work.solves = 0;
    work.aim = limits.aim;
    work.most_solves = limits.most_solves;

    std::vector<Index> nonzero;
    for (Index column = 0; column < rhs.cols(); ++column) {
        if (!rhs.col(column).isZero(0.0)) {
            nonzero.push_back(column);
        }
    }
    // Blocks of columns whose Krylov vectors fit the memory budget.
    const double per_column = 2.0 * static_cast<double>(restart_length + 1) *
                              static_cast<double>(rhs.rows()) *
                              static_cast<double>(sizeof(double));
    const std::size_t block = std::max<std::size_t>(
        static_cast<std::size_t>(block_bytes / std::max(per_column, 1.0)), 1U);
    CorrectedSolve outcome;
    if ((to_idx(nonzero.size()) == rhs.cols()) && (nonzero.size() <= block)) {
        // Every column at once, without copies.
        outcome.residual = work.solve_block(rhs, guess, solution);
    } else {
        const bool guessed = guess.cols() == rhs.cols();
        solution.setZero(rhs.rows(), rhs.cols());
        for (std::size_t begin = 0U; begin < nonzero.size(); begin += block) {
            const std::size_t end = std::min(nonzero.size(), begin + block);
            const auto columns =
                std::span<const Index>(nonzero).subspan(begin, end - begin);
            Eigen::MatrixXd part_solution;
            const double left = work.solve_block(
                gathered(rhs, columns),
                guessed ? gathered(guess, columns) : Eigen::MatrixXd{},
                part_solution);
            outcome.residual = std::max(outcome.residual, left);
            for (std::size_t k = 0U; k < columns.size(); ++k) {
                solution.col(columns[k]) = part_solution.col(to_idx(k));
            }
        }
    }
    outcome.solves = work.solves;
    outcome.converged = outcome.residual <= accepted_ratio * limits.aim;
    return outcome;
}

}  // namespace pycanha::solvers::detail
