#pragma once

#include <Eigen/Core>
#include <functional>
#include <memory>
#include <string_view>

namespace pycanha::solvers::detail {

class LinearizedNetwork;

/// Sets product = K u for a block of columns u, with K the matrix solved.
/// `preimage` is what the factors were solved for to give u: with the exact
/// factors of a matrix M, M u is `preimage`.
using MatrixProduct =
    std::function<void(const Eigen::MatrixXd& preimage,
                       const Eigen::MatrixXd& block, Eigen::MatrixXd& product)>;

/// When CorrectedSolver::solve() stops.
struct CorrectedLimits {
    /// The relative residual aimed at in every column.
    double aim{0.0};
    /// The most solves on the factors.
    int most_solves{0};
};

/// How CorrectedSolver::solve() went.
struct CorrectedSolve {
    /// Solves on the factors, each for every column still iterating.
    int solves{0};
    /// The largest relative residual left; infinite when one is not finite.
    double residual{0.0};
    /// Every column is within 100 times the aim: rounding may stop the
    /// iterations short of a tight one.
    bool converged{false};
};

/// Solves K x = rhs for several columns with the factors of a matrix close
/// to K: an earlier K, or K without a small part.
/**
 * GMRES on each column, preconditioned on the right with the factors held by
 * the network. The columns iterate together, so an iteration is one solve on
 * the factors for all of them. The Krylov vectors are allocated as they are
 * needed and kept between calls, so a transient that solves the same size
 * every step allocates them once.
 */
class CorrectedSolver {
  public:
    CorrectedSolver();
    ~CorrectedSolver();
    CorrectedSolver(const CorrectedSolver&) = delete;
    CorrectedSolver& operator=(const CorrectedSolver&) = delete;
    CorrectedSolver(CorrectedSolver&&) = delete;
    CorrectedSolver& operator=(CorrectedSolver&&) = delete;

    /// `network` holds the factors and `multiply` applies K. The iterations
    /// start from `guess`, or from zero when it has no columns, and do one
    /// solve at least: on the factors of K itself that is the exact
    /// solution. Zero columns of rhs give zero columns. `guess` needs a
    /// `multiply` that works without a preimage (it is given one without
    /// columns). Throws std::runtime_error, naming `what`, when a solve on
    /// the factors fails.
    CorrectedSolve solve(LinearizedNetwork& network,
                         const MatrixProduct& multiply,
                         const Eigen::MatrixXd& rhs,
                         const Eigen::MatrixXd& guess,
                         const CorrectedLimits& limits,
                         Eigen::MatrixXd& solution, std::string_view what);

  private:
    struct Workspace;
    std::unique_ptr<Workspace> _workspace;
};

}  // namespace pycanha::solvers::detail
