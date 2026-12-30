#pragma once

#if PYCANHA_USE_MKL

#include <xmmintrin.h>

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <string_view>

namespace pycanha::solvers::detail {

/// Reads and writes numbers below the normal range as zero, for one call on
/// factors in FP32, and restores the previous mode afterwards. Intel's OpenMP
/// runtime gives its threads the mode of the calling one at every parallel
/// region.
/**
 * The factors of a conduction network fall by orders of magnitude away from
 * the diagonal, below FP32's 1e-38 in networks of some thousand nodes, and
 * the CPU computes with subnormal numbers in microcode: without this, FP32
 * factorized a lattice of 64 000 nodes 60 times slower than FP64.
 */
class FlushSubnormals {
  public:
    FlushSubnormals() noexcept : _previous(_mm_getcsr()) {
        constexpr unsigned int results_to_zero = 0x8000U;
        constexpr unsigned int operands_to_zero = 0x0040U;
        _mm_setcsr(_previous | results_to_zero | operands_to_zero);
    }
    ~FlushSubnormals() { _mm_setcsr(_previous); }
    FlushSubnormals(const FlushSubnormals&) = delete;
    FlushSubnormals& operator=(const FlushSubnormals&) = delete;
    FlushSubnormals(FlushSubnormals&&) = delete;
    FlushSubnormals& operator=(FlushSubnormals&&) = delete;

  private:
    unsigned int _previous;
};

/// For the log, when the factors go back to FP64.
inline constexpr std::string_view lost_in_single =
    "FP32 does not resolve the matrix of the network: its factors are in "
    "FP64 for the rest of the run";

/// Whether factors in FP32 resolve the matrix A they were computed from (its
/// upper triangle for a Cholesky form): multiply(in, out) sets out = A in in
/// FP64, apply(in, out) sets out to the solve of in on the factors.
/**
 * FP32 cannot tell a singular matrix by its pivots, as FP64 does: rounding
 * leaves pivots of 1e-7 of the diagonal where the exact ones are zero, and an
 * iteration in FP64 could still end on a small residual, with temperatures
 * nothing determines. The solve of A y = diag(A) tells it. A matrix without
 * positive off-diagonal entries is nonsingular when some y > 0 gives A y > 0
 * (a nonsingular M-matrix), whatever the way y was found. Every network with
 * couplings of 0 or more has such entries; one with a negative coupling is
 * left to FP64.
 *
 * The largest entry of y is then the norm of the inverse of A scaled to a
 * unit diagonal: up to some thousands for the matrices of transients
 * measured, 1e7 and more for a singular one. FP32 solves with a relative
 * error of about 1e-7 times it.
 */
template <typename Multiply, typename Apply>
[[nodiscard]] bool resolved_in_single(
    const Eigen::SparseMatrix<double, Eigen::RowMajor>& matrix,
    const Multiply& multiply, const Apply& apply) {
    constexpr double largest_response = 1.0e5;
    // Of A y = diag(A): far above what a resolved solve misses.
    constexpr double enough = 0.5;
    Eigen::VectorXd diagonal = matrix.diagonal();
    const Eigen::Map<const Eigen::ArrayXd> entries(matrix.valuePtr(),
                                                   matrix.nonZeros());
    // The comparisons are false for a NaN.
    if (!(diagonal.array() > 0.0).all() ||
        (entries > 0.0).count() > diagonal.size()) {
        return false;
    }
    Eigen::VectorXd response(diagonal.size());
    apply(diagonal, response);
    if (!(response.array() > 0.0 && response.array() < largest_response)
             .all()) {
        return false;
    }
    Eigen::VectorXd product(diagonal.size());
    multiply(response, product);
    return (product.array() > enough * diagonal.array()).all();
}

/// Solves A x = b as accurately as with factors of A in FP64, on factors of
/// A in FP32: iterative refinement, with the residuals in FP64.
/// multiply(in, out) sets out = A in; apply(in, out) sets out to the solve of
/// in on the factors. False when the corrections do not shrink fast enough.
/**
 * Every correction shrinks the error by about the same factor, 1e-7 to 1e-5
 * for most models, so two solves and one product are the rule. It is measured
 * on the solution, in the units of a temperature change, and not on the
 * residual, whose rounding grows with the largest coupling of the model.
 */
template <typename Multiply, typename Apply>
[[nodiscard]] bool solve_corrected(Eigen::VectorXd& b, Eigen::VectorXd& x,
                                   const Multiply& multiply,
                                   const Apply& apply) {
    constexpr double relative_error = 1.0e-10;
    constexpr double slowest = 0.1;
    x.resize(b.size());
    apply(b, x);
    double change = x.template lpNorm<Eigen::Infinity>();
    // Zero for a b of zeros. A b that is not finite gives an x that is not, as
    // in FP64, and says nothing about the factors.
    if (change == 0.0 || !b.allFinite()) {
        return true;
    }
    Eigen::VectorXd residual(b.size());
    Eigen::VectorXd correction(b.size());
    while (true) {
        multiply(x, residual);
        residual = b - residual;
        apply(residual, correction);
        x += correction;
        const double next = correction.template lpNorm<Eigen::Infinity>();
        const double shrinks_by = next / change;
        // Also false for a solve that is not finite.
        if (!(shrinks_by <= slowest)) {
            return false;
        }
        if (shrinks_by * next <=
            relative_error * x.template lpNorm<Eigen::Infinity>()) {
            return true;
        }
        change = next;
    }
}

/// solve_corrected() for each column.
template <typename Multiply, typename Apply>
[[nodiscard]] bool solve_columns_corrected(const Eigen::MatrixXd& b,
                                           Eigen::MatrixXd& x,
                                           const Multiply& multiply,
                                           const Apply& apply) {
    x.resize(b.rows(), b.cols());
    Eigen::VectorXd rhs;
    Eigen::VectorXd solution;
    for (Eigen::Index column = 0; column < b.cols(); ++column) {
        rhs = b.col(column);
        if (!solve_corrected(rhs, solution, multiply, apply)) {
            return false;
        }
        x.col(column) = solution;
    }
    return true;
}

}  // namespace pycanha::solvers::detail

#endif  // PYCANHA_USE_MKL
