#pragma once

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/solvers/settings.hpp"

namespace pycanha::solvers::detail {

/// Sparse direct factorization of A x = b for a compressed row-major matrix
/// whose pattern is fixed between analyze_pattern() and the next one.
class Factorizer {
  public:
    using SparseMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;

    Factorizer() = default;
    virtual ~Factorizer() = default;
    Factorizer(const Factorizer&) = delete;
    Factorizer& operator=(const Factorizer&) = delete;
    Factorizer(Factorizer&&) = delete;
    Factorizer& operator=(Factorizer&&) = delete;

    virtual void analyze_pattern(const SparseMatrix& matrix) = 0;
    virtual void factorize(const SparseMatrix& matrix) = 0;
    /// With the current factors. b is not modified.
    virtual void solve(const SparseMatrix& matrix, Eigen::VectorXd& b,
                       Eigen::VectorXd& x) = 0;
    /// Several right-hand sides (columns) with the current factors.
    virtual void solve(const SparseMatrix& matrix, Eigen::MatrixXd& b,
                       Eigen::MatrixXd& x) = 0;
    /// The same with one solve on the factors, which leaves FP32's rounding
    /// in x when they are in FP32: for a caller that iterates on them in FP64
    /// (CrankNicolsonSet).
    virtual void apply(const SparseMatrix& matrix, Eigen::MatrixXd& b,
                       Eigen::MatrixXd& x) {
        solve(matrix, b, x);
    }
    /// Factorize and solve. With reuse, the previous factors may be iterated
    /// on instead (see factors_recomputed()).
    virtual void factorize_and_solve(const SparseMatrix& matrix,
                                     Eigen::VectorXd& b, Eigen::VectorXd& x);

    /// Applies the settings that may change between solves (threads,
    /// verbosity).
    virtual void apply_live_settings(const ResolvedSettings& /*settings*/) {}

    [[nodiscard]] virtual bool succeeded() const noexcept = 0;
    /// The last failure was a zero pivot (a singular matrix).
    [[nodiscard]] virtual bool zero_pivot() const noexcept = 0;
    [[nodiscard]] virtual std::string error_message() const = 0;
    /// Pivots PARDISO replaced by a small value, 0 for Eigen.
    [[nodiscard]] virtual Eigen::Index perturbed_pivots() const noexcept {
        return 0;
    }
    /// Non-zeros of the factors (PARDISO predicts it at the analysis), -1
    /// when unknown.
    [[nodiscard]] virtual Eigen::Index factor_nonzeros() const noexcept {
        return -1;
    }
    /// False after factorize_and_solve() only when it iterated on the
    /// previous factors, which then still belong to an older matrix.
    [[nodiscard]] virtual bool factors_recomputed() const noexcept {
        return true;
    }
    /// Whether factorize_and_solve() may iterate on the previous factors.
    [[nodiscard]] virtual bool reuses_factors() const noexcept { return false; }

    /// out = A in, for iterate().
    using Product = std::function<void(const Eigen::Map<Eigen::VectorXd>& in,
                                       Eigen::Map<Eigen::VectorXd>& out)>;

    /// Whether iterate() is available: the iteration on the previous factors
    /// reads the current matrix only through its products (FGMRES on
    /// PARDISO's factors without iterative refinement), so the matrix need
    /// not be written.
    [[nodiscard]] virtual bool iterates_with_products() const noexcept {
        return false;
    }

    /// Solves A x = b from the x given by iterating on the factors held,
    /// with A applied by `product`; `factorized` is the matrix those factors
    /// were computed from (the solves on them read it). False when there are
    /// no factors or the iteration does not converge: the factors are then
    /// left as they are.
    [[nodiscard]] virtual bool iterate(const SparseMatrix& /*factorized*/,
                                       const Product& /*product*/,
                                       Eigen::VectorXd& /*b*/,
                                       Eigen::VectorXd& /*x*/) {
        return false;
    }
    /// The threads its factorizations and solves use (1 for a library that
    /// pycanha does not run on several threads).
    [[nodiscard]] virtual int threads() const noexcept { return 1; }

    /// Memory of the factors [bytes] after analyze_pattern(): PARDISO's
    /// figure, or Eigen's factor non-zeros (counted after factorize(),
    /// predicted before).
    [[nodiscard]] virtual std::int64_t factor_bytes() const noexcept = 0;
    /// factor_bytes() is known, not predicted.
    [[nodiscard]] virtual bool factor_bytes_exact() const noexcept = 0;
    /// Memory of the factorizer's own copy of the matrix [bytes].
    [[nodiscard]] virtual std::int64_t matrix_copy_bytes() const noexcept {
        return 0;
    }
};

/// The factorization the resolved settings select: PARDISO (two-level or
/// one-level, nested dissection or minimum degree, with or without reuse),
/// Accelerate's LU or Cholesky (METIS or AMD), Eigen's sparse LU (COLAMD or
/// AMD) or Eigen's LDLT. `symmetric` selects the
/// Cholesky form, which takes the upper triangle only. Throws
/// std::invalid_argument for an iparm index out of range.
[[nodiscard]] std::unique_ptr<Factorizer> make_factorizer(
    const ResolvedSettings& settings, bool symmetric);

/// Factors with fewer entries than this are computed and used on one thread
/// when the threads setting is 0: below it the threads cost more than they
/// save (measured with PARDISO and LAPACK on conduction grids and radiative
/// networks of 500 to 64 000 nodes).
inline constexpr double one_thread_factor_entries = 1.0e6;

/// The threads of the calls on factors of `entries` values (negative when
/// not known yet) for a threads setting `requested`: that count when it is
/// positive; for 0, one thread for factors below one_thread_factor_entries,
/// pycanha::solver_threads() otherwise.
[[nodiscard]] int factor_threads(int requested, double entries) noexcept;

/// For the logs: "PARDISO TWO_LEVEL NESTED_DISSECTION, Cholesky",
/// "LAPACK dense, LU, fixed couplings".
[[nodiscard]] std::string describe(const ResolvedSettings& settings,
                                   bool symmetric);

/// One PARDISO iparm entry the settings decide (zero-based index).
struct IparmEntry {
    int index = 0;
    int value = 0;
    std::string meaning;
};

/// Whether the factors are in FP32 unless pardiso.iparm says otherwise: in a
/// Crank-Nicolson transient with reuse_factors, which solves on factors many
/// times and corrects each solve in FP64. The other solvers factorize at
/// almost every solve and keep FP64.
[[nodiscard]] bool iterates_on_single(
    const ResolvedSettings& settings) noexcept;

/// PARDISO matrix type: 2 (symmetric positive definite) for the Cholesky
/// form, 1 (structurally symmetric) otherwise.
[[nodiscard]] int pardiso_matrix_type(bool symmetric) noexcept;

/// iparm[3] = 10 * L + K stops the iteration on the previous factors at a
/// relative residual of 10^-L, with CGS (K = 1) for the unsymmetric types
/// or CG (K = 2) for the symmetric positive definite one. K is corrected to
/// the matrix type; K = 0 disables the iteration and is kept as given.
[[nodiscard]] int pardiso_iterative_control(int iparm_3,
                                            bool symmetric) noexcept;

/// The iparm entries make_factorizer() passes for the settings: ordering
/// (1), iteration on the previous factors (3), iterative refinement (7, not
/// with PARDISO's own iteration), two-level factorization (23), factors in
/// FP32 (27, see iterates_on_single()), then the pardiso.iparm entries, which
/// replace them. In index order.
[[nodiscard]] std::vector<IparmEntry> pardiso_iparm(
    const ResolvedSettings& settings, bool symmetric);

/// A warning suggesting the minimum degree ordering when PARDISO predicts a
/// large, near-dense factor for nested dissection; empty otherwise.
[[nodiscard]] std::optional<std::string> min_degree_hint(
    const Factorizer& factorizer, const ResolvedSettings& settings,
    bool symmetric, Eigen::Index size);

}  // namespace pycanha::solvers::detail
