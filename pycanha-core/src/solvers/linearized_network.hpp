#pragma once

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/settings.hpp"

namespace pycanha::solvers::detail {

using SparseMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;

class SharedRadiation;

/// The couplings of the diffusive nodes (not owned, never null), read again
/// at every linearize(): formulas and callbacks may change their values at
/// any time.
struct NetworkCouplings {
    /// Upper triangle [W/K].
    const SparseMatrix* conductive = nullptr;
    /// Diffusive x boundary [W/K].
    const SparseMatrix* conductive_boundary = nullptr;
    /// Upper triangle [m^2].
    const SparseMatrix* radiative = nullptr;
    /// Diffusive x boundary [m^2].
    const SparseMatrix* radiative_boundary = nullptr;
    /// One-way couplings, row = downstream node, column = upstream node
    /// [W/K]; read only with NetworkOptions::one_way.
    const SparseMatrix* one_way = nullptr;
    /// Diffusive downstream x boundary upstream [W/K].
    const SparseMatrix* one_way_boundary = nullptr;
};

/// How a network is built.
struct NetworkOptions {
    /// Cholesky form: the model has no radiative and no one-way couplings.
    bool symmetric = false;
    /// The model has radiative couplings.
    bool radiation = false;
    /// The model has one-way couplings into diffusive nodes.
    bool one_way = false;
    /// solve() compares the matrix with the one last factorized and reuses
    /// the factors when they are equal. Not needed with fixed_couplings,
    /// which knows when the matrix changes.
    bool skip_unchanged = false;
    /// The matrix is still needed after solve() (multiply()); otherwise a
    /// dense factorization may overwrite it, and the next linearize()
    /// rebuilds it.
    bool keep_matrix = false;
    /// The couplings and the diagonal passed to linearize() stay as they are
    /// at the first linearize() of each solve(): the user's promise, trusted
    /// and never checked.
    bool fixed_couplings = false;
    /// The network builds and multiplies its matrix and never factorizes it:
    /// its solves go through SharedFactors (CrankNicolsonSet). Always sparse
    /// storage; analyze() does nothing and solve() fails.
    bool matrix_only = false;
};

/// What solve() did.
struct SolveOutcome {
    bool succeeded = false;
    /// The factors were computed in this call (not reused).
    bool factorized = false;
    /// Solved by iterating on the factors of an earlier matrix
    /// (reuse_factors), not with factors of the current one.
    bool iterated = false;
};

/// The linearized matrix of the diffusive nodes and its factorization.
/**
 * linearize() sets A = -K, with K the conductance matrix with the radiation
 * linearized at the given temperatures: K_ij = GL_ij + GR_ij 4 sigma Tj^3 +
 * GF(j -> i) off the diagonal, and minus the sum of the couplings of row i,
 * boundary couplings included, on it; a one-way coupling GF(j -> i) counts
 * in the row of its downstream node i only. The network holds A + D, with D
 * the diagonal the solver passes to linearize() (2C/dt in a transient). A is
 * symmetric positive definite without radiative and one-way couplings.
 *
 * With fixed_couplings the matrix is built from constants read once per
 * solve(); otherwise every linearize() reads the couplings again. Either way
 * the network knows when its factors belong to the current matrix.
 */
class LinearizedNetwork {
  public:
    LinearizedNetwork() = default;
    virtual ~LinearizedNetwork() = default;
    LinearizedNetwork(const LinearizedNetwork&) = delete;
    LinearizedNetwork& operator=(const LinearizedNetwork&) = delete;
    LinearizedNetwork(LinearizedNetwork&&) = delete;
    LinearizedNetwork& operator=(LinearizedNetwork&&) = delete;

    /// The analysis of the factorization (sparse only); false on failure.
    [[nodiscard]] virtual bool analyze() = 0;
    /// The storage only a run needs; estimate_memory() never calls it.
    virtual void allocate() = 0;
    /// A new solve() starts: with fixed_couplings the next linearize() reads
    /// the couplings and the diagonal again.
    virtual void begin_solve() = 0;

    /// A + diag(diagonal) at the temperatures `t` (t3 = 4 sigma t^3), and
    /// 0.75 A_rad t in `radiation`: the part of the Newton linearisation
    /// that moves to the right-hand side (zero without radiative couplings).
    /// An empty `diagonal` adds nothing.
    virtual void linearize(const Eigen::VectorXd& t3, const Eigen::VectorXd& t,
                           const Eigen::VectorXd& diagonal,
                           Eigen::VectorXd& radiation) = 0;
    /// y = (A + D) x.
    virtual void multiply(const Eigen::VectorXd& x,
                          Eigen::VectorXd& y) const = 0;
    virtual void multiply(const Eigen::MatrixXd& x,
                          Eigen::MatrixXd& y) const = 0;

    /// Solves (A + D) x = b. Factorizes the matrix, unless the factors
    /// already belong to it or reuse_factors iterates on older ones,
    /// starting from the x given.
    [[nodiscard]] virtual SolveOutcome solve(Eigen::VectorXd& b,
                                             Eigen::VectorXd& x) = 0;
    /// Several right-hand sides with the current factors; false on failure.
    [[nodiscard]] virtual bool solve(Eigen::MatrixXd& b,
                                     Eigen::MatrixXd& x) = 0;
    /// The next solve() factorizes again.
    virtual void discard_factors() noexcept = 0;

    /// Threads and verbosity, which may change between runs.
    virtual void apply_live_settings(const ResolvedSettings& settings) = 0;
    /// The threads of its factorizations and solves, once analyze() and
    /// apply_live_settings() ran (1 for a single-threaded library).
    [[nodiscard]] virtual int threads() const noexcept { return 1; }

    /// The last failure was a singular matrix (a zero or tiny pivot).
    [[nodiscard]] virtual bool zero_pivot() const noexcept = 0;
    [[nodiscard]] virtual std::string error_message() const = 0;
    /// Pivots PARDISO replaced by a small value in the last factorization.
    [[nodiscard]] virtual Index perturbed_pivots() const noexcept { return 0; }
    /// A warning about the factorization chosen; empty when there is none.
    [[nodiscard]] virtual std::optional<std::string> hint(
        const ResolvedSettings& /*settings*/) const {
        return std::nullopt;
    }

    /// Memory of the factors [bytes], and whether it is known rather than
    /// predicted.
    [[nodiscard]] virtual std::int64_t factor_bytes() const noexcept = 0;
    [[nodiscard]] virtual bool factor_bytes_exact() const noexcept = 0;
    /// Memory of the matrix and of everything else the network holds.
    [[nodiscard]] virtual std::int64_t matrix_bytes() const noexcept = 0;

    /// How many times the values of the sparse matrix were written since
    /// construction (by linearize(), or when a deferred matrix is factorized
    /// or read); -1 for a network that does not count them.
    [[nodiscard]] virtual std::int64_t matrix_writes() const noexcept {
        return -1;
    }

    /// A + D in compressed row-major storage (the upper triangle in the
    /// Cholesky form) as the last linearize() left it; null for a network
    /// that does not store it so.
    [[nodiscard]] virtual const SparseMatrix* sparse_matrix() const noexcept {
        return nullptr;
    }
    /// A + D as the last linearize() left it, as a matrix of its own in the
    /// storage of sparse_matrix(): what a factorization elsewhere
    /// (SharedFactors) takes. Throws std::logic_error for a network without
    /// one.
    [[nodiscard]] virtual SparseMatrix full_matrix() const;

    /// The radiative part this network shares with others, or null when it
    /// assembles its own.
    [[nodiscard]] virtual const SharedRadiation* shared_radiation()
        const noexcept {
        return nullptr;
    }
    /// y = (A + D) x without the shared radiative part, which the owner of
    /// several networks adds for all of them at once; multiply() for a
    /// network without one.
    virtual void multiply_unshared(const Eigen::VectorXd& x,
                                   Eigen::VectorXd& y) const {
        multiply(x, y);
    }
    /// The shared radiative product K0 (t3 .* t) for a linearize() at t3 and
    /// t, computed beforehand with those of other networks; a network
    /// without a shared radiative part ignores it.
    virtual void offer_radiation_product(const Eigen::VectorXd& /*t3*/,
                                         const Eigen::VectorXd& /*t*/,
                                         const Eigen::VectorXd& /*product*/) {}
};

/// The factors of one matrix, applied to the right-hand sides of other
/// matrices of the same size: the preconditioner CrankNicolsonSet shares
/// between its cases. In FP32 where the library can and the matrix allows it.
/**
 * factorize() takes the matrix of any one network (sparse_matrix()); solve()
 * applies the inverse of the matrix last factorized to every column of b.
 * The networks whose solves it preconditions need not have the same pattern:
 * a sparse factorization analyses a new pattern again.
 */
class SharedFactors {
  public:
    SharedFactors() = default;
    virtual ~SharedFactors() = default;
    SharedFactors(const SharedFactors&) = delete;
    SharedFactors& operator=(const SharedFactors&) = delete;
    SharedFactors(SharedFactors&&) = delete;
    SharedFactors& operator=(SharedFactors&&) = delete;

    /// Factorizes `matrix`; false when it fails (a singular matrix).
    [[nodiscard]] virtual bool factorize(const SparseMatrix& matrix) = 0;
    /// x = M^-1 b, column by column, with the last factors.
    virtual void solve(const Eigen::MatrixXd& b, Eigen::MatrixXd& x) = 0;
    /// Threads and verbosity, which may change between runs.
    virtual void apply_live_settings(const ResolvedSettings& settings) = 0;
    [[nodiscard]] virtual std::string error_message() const = 0;
    /// Where the factors are: "CPU", or the name of a GPU.
    [[nodiscard]] virtual std::string device() const { return "CPU"; }
    /// Memory of the factors and of the copies they keep [bytes].
    [[nodiscard]] virtual std::int64_t bytes() const noexcept = 0;
};

/// The shared factors of the resolved settings (storage, backend,
/// factorization) for matrices of `size` rows; the Cholesky form with
/// `symmetric`. Never iterates on earlier factors: each factorize() computes
/// new ones. Throws std::invalid_argument for a configuration the build
/// cannot run.
[[nodiscard]] std::unique_ptr<SharedFactors> make_shared_factors(
    const ResolvedSettings& settings, bool symmetric, Index size);

/// Dense storage (LAPACK or Eigen's dense solvers).
[[nodiscard]] std::unique_ptr<SharedFactors> make_dense_shared_factors(
    const ResolvedSettings& settings, bool symmetric, Index size);

/// The network the resolved settings select (storage, backend,
/// factorization, reuse), or a sparse one without factors when
/// options.matrix_only. Throws std::invalid_argument for a configuration the
/// build cannot run.
[[nodiscard]] std::unique_ptr<LinearizedNetwork> make_network(
    const ResolvedSettings& settings, const NetworkCouplings& couplings,
    const NetworkOptions& options);

/// Sparse storage (PARDISO or Eigen's sparse solvers).
[[nodiscard]] std::unique_ptr<LinearizedNetwork> make_sparse_network(
    const ResolvedSettings& settings, const NetworkCouplings& couplings,
    const NetworkOptions& options);

/// Dense storage (LAPACK or Eigen's dense solvers).
[[nodiscard]] std::unique_ptr<LinearizedNetwork> make_dense_network(
    const ResolvedSettings& settings, const NetworkCouplings& couplings,
    const NetworkOptions& options);

}  // namespace pycanha::solvers::detail
