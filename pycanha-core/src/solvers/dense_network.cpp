#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/LU>
#include <Eigen/Sparse>
#include <algorithm>
#include <cstdint>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "factorizer.hpp"
#include "linearized_network.hpp"
#include "memory.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "row_blocks.hpp"
#include "sparse_assembly.hpp"

#if PYCANHA_USE_MKL
#include <mkl_lapack.h>
#include <mkl_types.h>

#include "factor_reuse.hpp"
#include "thread_scope.hpp"
#else
#include <stdexcept>
#endif

namespace pycanha::solvers::detail {

namespace {

using DenseMatrix = Eigen::MatrixXd;
using VectorRef = Eigen::Ref<Eigen::VectorXd>;
using ConstVectorRef = Eigen::Ref<const Eigen::VectorXd>;

// A pivot below this fraction of the largest diagonal entry marks the matrix
// as singular: a group of diffusive nodes without a path to a boundary node
// leaves a pivot of about 1e-16 of the others rather than an exact zero.
// PARDISO perturbs pivots below the same fraction.
constexpr double singular_pivot = 1e-13;

// n x n doubles [bytes].
[[nodiscard]] std::int64_t square_bytes(Index size) noexcept {
    return static_cast<std::int64_t>(size) * size *
           static_cast<std::int64_t>(sizeof(double));
}

[[nodiscard]] double largest_diagonal(const DenseMatrix& matrix) {
    return matrix.diagonal().cwiseAbs().maxCoeff();
}

[[nodiscard]] bool has_tiny_pivot(double largest_diagonal,
                                  double smallest_pivot) {
    return !(smallest_pivot > singular_pivot * largest_diagonal);
}

// The factors of one matrix, in their own storage.
class DenseFactors {
  public:
    DenseFactors() = default;
    virtual ~DenseFactors() = default;
    DenseFactors(const DenseFactors&) = delete;
    DenseFactors& operator=(const DenseFactors&) = delete;
    DenseFactors(DenseFactors&&) = delete;
    DenseFactors& operator=(DenseFactors&&) = delete;

    virtual void allocate(Index size) = 0;
    // Factorizes the matrix; false when it is singular. Without keep_matrix
    // the factorization may take the matrix's storage instead of copying it
    // (LAPACK does), and the matrix holds anything afterwards.
    [[nodiscard]] virtual bool factorize(DenseMatrix& matrix,
                                         bool keep_matrix) = 0;
    virtual void solve(ConstVectorRef b, VectorRef x) const = 0;
    virtual void solve(const DenseMatrix& b, DenseMatrix& x) const = 0;
    virtual void set_threads([[maybe_unused]] int threads) noexcept {}
    // Whether its calls run on the threads of set_threads().
    [[nodiscard]] virtual bool multithreaded() const noexcept { return false; }
    [[nodiscard]] virtual std::int64_t bytes(Index size) const noexcept = 0;
    // "LAPACK dgetrf"
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    // Whether the last factorize() failed on a matrix with NaN or infinity.
    [[nodiscard]] virtual bool refused_not_finite() const noexcept {
        return false;
    }
    // Why the last factorize() failed.
    [[nodiscard]] std::string error_message() const {
        if (refused_not_finite()) {
            return std::format("{} was given a matrix with NaN or infinity",
                               name());
        }
        return std::format(
            "{} found a pivot below {} of the largest diagonal entry", name(),
            singular_pivot);
    }
};

class EigenLu final : public DenseFactors {
  public:
    // Created with its size, never assigned: the sized constructors leave
    // members that an assignment would read uninitialised.
    void allocate(Index size) override {
        _lu = std::make_unique<Eigen::PartialPivLU<DenseMatrix>>(size);
    }
    bool factorize(DenseMatrix& matrix, bool /*keep_matrix*/) override {
        // The search of a pivot among NaNs gives no row.
        _not_finite = !matrix.allFinite();
        if (_not_finite) {
            return false;
        }
        _lu->compute(matrix);
        return !has_tiny_pivot(
            largest_diagonal(matrix),
            _lu->matrixLU().diagonal().cwiseAbs().minCoeff());
    }
    void solve(ConstVectorRef b, VectorRef x) const override {
        x = _lu->solve(b);
    }
    void solve(const DenseMatrix& b, DenseMatrix& x) const override {
        x = _lu->solve(b);
    }
    [[nodiscard]] bool refused_not_finite() const noexcept override {
        return _not_finite;
    }
    // The factors and two permutations of int indices.
    [[nodiscard]] std::int64_t bytes(Index size) const noexcept override {
        return square_bytes(size) + (2 * static_cast<std::int64_t>(size) *
                                     static_cast<std::int64_t>(sizeof(int)));
    }
    [[nodiscard]] std::string_view name() const noexcept override {
        return "Eigen PartialPivLU";
    }

  private:
    std::unique_ptr<Eigen::PartialPivLU<DenseMatrix>> _lu;
    bool _not_finite = false;
};

class EigenLlt final : public DenseFactors {
  public:
    void allocate(Index size) override {
        _llt = std::make_unique<Eigen::LLT<DenseMatrix, Eigen::Lower>>(size);
    }
    bool factorize(DenseMatrix& matrix, bool /*keep_matrix*/) override {
        _llt->compute(matrix);
        if (_llt->info() != Eigen::Success) {
            return false;
        }
        const double smallest =
            _llt->matrixLLT().diagonal().cwiseAbs2().minCoeff();
        return !has_tiny_pivot(largest_diagonal(matrix), smallest);
    }
    void solve(ConstVectorRef b, VectorRef x) const override {
        x = _llt->solve(b);
    }
    void solve(const DenseMatrix& b, DenseMatrix& x) const override {
        x = _llt->solve(b);
    }
    [[nodiscard]] std::int64_t bytes(Index size) const noexcept override {
        return square_bytes(size);
    }
    [[nodiscard]] std::string_view name() const noexcept override {
        return "Eigen LLT";
    }

  private:
    std::unique_ptr<Eigen::LLT<DenseMatrix, Eigen::Lower>> _llt;
};

#if PYCANHA_USE_MKL

// LAPACK factorizes in place: the matrix is copied into the factor storage,
// or, when it is not needed afterwards, the two storages are swapped.
class LapackFactors : public DenseFactors {
  protected:
    void take(DenseMatrix& matrix, bool keep_matrix) {
        if (keep_matrix) {
            _factors = matrix;
        } else {
            _factors.swap(matrix);
        }
    }

    DenseMatrix _factors;
    int _threads = 0;

  public:
    [[nodiscard]] bool multithreaded() const noexcept override { return true; }
};

class LapackLu final : public LapackFactors {
  public:
    void allocate(Index size) override {
        _factors.resize(size, size);
        _pivots.resize(to_sizet(size));
    }
    bool factorize(DenseMatrix& matrix, bool keep_matrix) override {
        const double largest = largest_diagonal(matrix);
        take(matrix, keep_matrix);
        const auto size = static_cast<MKL_INT>(_factors.rows());
        MKL_INT info = 0;
        {
            const ThreadScope thread_scope(_threads);
            dgetrf(&size, &size, _factors.data(), &size, _pivots.data(), &info);
        }
        return info == 0 &&
               !has_tiny_pivot(largest,
                               _factors.diagonal().cwiseAbs().minCoeff());
    }
    void solve(ConstVectorRef b, VectorRef x) const override {
        x = b;
        solve_in_place(x.data(), 1);
    }
    void solve(const DenseMatrix& b, DenseMatrix& x) const override {
        x = b;
        solve_in_place(x.data(), static_cast<MKL_INT>(x.cols()));
    }
    void set_threads(int threads) noexcept override { _threads = threads; }
    [[nodiscard]] std::int64_t bytes(Index size) const noexcept override {
        return square_bytes(size) +
               (static_cast<std::int64_t>(size) *
                static_cast<std::int64_t>(sizeof(MKL_INT)));
    }
    [[nodiscard]] std::string_view name() const noexcept override {
        return "LAPACK dgetrf";
    }

  private:
    void solve_in_place(double* x, MKL_INT columns) const {
        const auto size = static_cast<MKL_INT>(_factors.rows());
        const char no_transpose = 'N';
        MKL_INT info = 0;
        const ThreadScope thread_scope(_threads);
        dgetrs(&no_transpose, &size, &columns, _factors.data(), &size,
               _pivots.data(), x, &size, &info);
    }

    std::vector<MKL_INT> _pivots;
};

class LapackCholesky final : public LapackFactors {
  public:
    void allocate(Index size) override { _factors.resize(size, size); }
    bool factorize(DenseMatrix& matrix, bool keep_matrix) override {
        const double largest = largest_diagonal(matrix);
        take(matrix, keep_matrix);
        const auto size = static_cast<MKL_INT>(_factors.rows());
        MKL_INT info = 0;
        {
            const ThreadScope thread_scope(_threads);
            dpotrf(&lower, &size, _factors.data(), &size, &info);
        }
        return info == 0 &&
               !has_tiny_pivot(largest,
                               _factors.diagonal().cwiseAbs2().minCoeff());
    }
    void solve(ConstVectorRef b, VectorRef x) const override {
        x = b;
        solve_in_place(x.data(), 1);
    }
    void solve(const DenseMatrix& b, DenseMatrix& x) const override {
        x = b;
        solve_in_place(x.data(), static_cast<MKL_INT>(x.cols()));
    }
    void set_threads(int threads) noexcept override { _threads = threads; }
    [[nodiscard]] std::int64_t bytes(Index size) const noexcept override {
        return square_bytes(size);
    }
    [[nodiscard]] std::string_view name() const noexcept override {
        return "LAPACK dpotrf";
    }

  private:
    // The lower triangle; the matrix is symmetric, so either one would do.
    static constexpr char lower = 'L';

    void solve_in_place(double* x, MKL_INT columns) const {
        const auto size = static_cast<MKL_INT>(_factors.rows());
        MKL_INT info = 0;
        const ThreadScope thread_scope(_threads);
        dpotrs(&lower, &size, &columns, _factors.data(), &size, x, &size,
               &info);
    }
};

#endif

std::unique_ptr<DenseFactors> make_factors(const ResolvedSettings& settings,
                                           bool symmetric) {
    if (settings.backend == Backend::LAPACK) {
#if PYCANHA_USE_MKL
        if (symmetric) {
            return std::make_unique<LapackCholesky>();
        }
        return std::make_unique<LapackLu>();
#else
        throw std::invalid_argument(
            "backend = LAPACK needs a build with MKL; use backend = EIGEN");
#endif
    }
    if (symmetric) {
        return std::make_unique<EigenLlt>();
    }
    return std::make_unique<EigenLu>();
}

// Writes the sparse matrix (the upper triangle in the Cholesky form, then
// mirrored) into a dense array, every other entry zero.
void scatter(const SparseMatrix& matrix, bool symmetric, DenseMatrix& dense) {
    dense.setZero();
    for (Index row = 0; row < matrix.outerSize(); ++row) {
        for (SparseMatrix::InnerIterator entry(matrix, row); entry; ++entry) {
            dense(row, entry.col()) = entry.value();
            if (symmetric) {
                dense(entry.col(), row) = entry.value();
            }
        }
    }
}

// The matrix in compressed row-major storage, as the sparse network keeps
// it, and its factors as a dense n x n array. The assembly, the products and
// the comparisons cost as many operations as the matrix has entries; only a
// factorization writes the n^2 array (then factorized in place). Fast for
// models whose factors fill most of the n^2 entries anyway (nodes coupled to
// most of the others); the memory grows with n^2.
class DenseNetwork final : public LinearizedNetwork {
  public:
    DenseNetwork(const ResolvedSettings& settings,
                 const NetworkCouplings& couplings,
                 const NetworkOptions& options)
        : _options(options),
          _compare(options.skip_unchanged && !options.fixed_couplings),
          _size(couplings.conductive->rows()),
          _reuse(settings.reuse_factors),
          _factors(make_factors(settings, options.symmetric)),
          _matrix(sparse_pattern(couplings, options)),
          _assembly(make_sparse_assembly(_matrix, couplings, options)),
          _blocks(_matrix) {
#if PYCANHA_USE_MKL
        _factor_reuse.set_tolerance(settings.reuse_tolerance);
#endif
        apply_live_settings(settings);
    }

    bool analyze() override { return true; }

    void allocate() override {
        _dense.resize(_size, _size);
        _factors->allocate(_size);
#if PYCANHA_USE_MKL
        if (_reuse) {
            _factor_reuse.allocate(_size);
        }
#endif
        _has_factors = false;
    }

    void begin_solve() override { _assembly->begin_solve(); }

    void linearize(const Eigen::VectorXd& t3, const Eigen::VectorXd& t,
                   const Eigen::VectorXd& diagonal,
                   Eigen::VectorXd& radiation) override {
        if (_assembly->assemble(_matrix, t3, t, diagonal, radiation)) {
            _factors_current = false;
        }
    }

    void multiply(const Eigen::VectorXd& x, Eigen::VectorXd& y) const override {
        y.resize(_size);
        product(x, y);
    }

    void multiply(const Eigen::MatrixXd& x, Eigen::MatrixXd& y) const override {
        y.resize(_size, x.cols());
        product(x, y);
    }

    SolveOutcome solve(Eigen::VectorXd& b, Eigen::VectorXd& x) override {
        if (_has_factors && (_factors_current || equals_factorized())) {
            _factors->solve(b, x);
            return {.succeeded = true, .factorized = false};
        }
        if (_has_factors && _reuse && iterate(b, x)) {
            return {.succeeded = true, .factorized = false, .iterated = true};
        }
        if (_compare) {
            const std::span<const double> values(_matrix.valuePtr(),
                                                 to_sizet(_matrix.nonZeros()));
            _factorized_values.assign(values.begin(), values.end());
        }
        // The products read the sparse matrix: the dense array is only the
        // factorization's input, which it may take over.
        scatter(_matrix, _options.symmetric, _dense);
        _has_factors = _factors->factorize(_dense, /*keep_matrix=*/false);
        if (!_has_factors) {
            return {.succeeded = false, .factorized = true};
        }
        _factors_current = true;
        _factors->solve(b, x);
        return {.succeeded = true, .factorized = true};
    }

    bool solve(Eigen::MatrixXd& b, Eigen::MatrixXd& x) override {
        if (!_has_factors) {
            return false;
        }
        _factors->solve(b, x);
        return true;
    }

    void discard_factors() noexcept override { _has_factors = false; }

    void apply_live_settings(const ResolvedSettings& settings) override {
        // A factor of n^2 entries.
        const auto size = static_cast<double>(_size);
        _threads = factor_threads(settings.threads, size * size);
        _factors->set_threads(_threads);
        _assembly_threads = settings.threads;
        _assembly->set_threads(_assembly_threads);
    }

    [[nodiscard]] int threads() const noexcept override {
        return _factors->multithreaded() ? _threads : 1;
    }

    // The only failure is a singular matrix.
    [[nodiscard]] bool zero_pivot() const noexcept override { return true; }
    [[nodiscard]] std::string error_message() const override {
        return _factors->error_message();
    }

    [[nodiscard]] std::int64_t factor_bytes() const noexcept override {
        return _factors->bytes(_size);
    }
    [[nodiscard]] bool factor_bytes_exact() const noexcept override {
        return true;
    }
    [[nodiscard]] std::int64_t matrix_bytes() const noexcept override {
        std::int64_t bytes =
            square_bytes(_size) + bytes_of(_matrix) + _assembly->bytes();
        if (_compare) {
            // The values last factorized, as the first factorization leaves
            // them: an estimate before it holds.
            bytes += static_cast<std::int64_t>(_matrix.nonZeros()) *
                     static_cast<std::int64_t>(sizeof(double));
        }
#if PYCANHA_USE_MKL
        if (_reuse) {
            bytes += FactorReuse::bytes(_size);
        }
#endif
        return bytes;
    }

    [[nodiscard]] const SparseMatrix* sparse_matrix() const noexcept override {
        return &_matrix;
    }

  private:
    // skip_unchanged: the matrix is the one last factorized.
    [[nodiscard]] bool equals_factorized() const {
        const std::span<const double> values(_matrix.valuePtr(),
                                             to_sizet(_matrix.nonZeros()));
        return _compare && std::ranges::equal(values, _factorized_values);
    }

    // y = matrix x, y already sized. Each block of rows is multiplied as the
    // whole matrix multiplies it, so the product does not depend on the
    // thread count; the upper triangle of the Cholesky form adds each entry
    // to two rows and stays on the calling thread.
    template <typename In, typename Out>
    void product(const In& x, Out& y) const {
        if (_options.symmetric) {
            y.noalias() = _matrix.selfadjointView<Eigen::Upper>() * x;
            return;
        }
        _blocks.run(resolved_threads(_assembly_threads),
                    [&](Index first, Index last) {
                        y.middleRows(first, last - first).noalias() =
                            _matrix.middleRows(first, last - first) * x;
                    });
    }

    // Iterates on the current factors; false when it does not converge.
    bool iterate(Eigen::VectorXd& b, Eigen::VectorXd& x) {
#if PYCANHA_USE_MKL
        const DenseFactors& factors = *_factors;
        return _factor_reuse.solve(
            b, x, _threads,
            [this](const Eigen::Map<Eigen::VectorXd>& in,
                   Eigen::Map<Eigen::VectorXd>& out) { product(in, out); },
            [&factors](const Eigen::Map<Eigen::VectorXd>& in,
                       // The factors write the solve into it.
                       // cppcheck-suppress constParameterReference
                       Eigen::Map<Eigen::VectorXd>& out) {
                factors.solve(in, out);
                return true;
            });
#else
        static_cast<void>(b);
        static_cast<void>(x);
        return false;
#endif
    }

    NetworkOptions _options;
    // skip_unchanged without fixed_couplings (a fixed assembly says itself
    // when the matrix changes).
    bool _compare;
    Index _size;
    bool _reuse;
    std::unique_ptr<DenseFactors> _factors;
    SparseMatrix _matrix;
    std::unique_ptr<SparseAssembly> _assembly;
    RowBlocks _blocks;
    // The factorization's input, written from _matrix before each
    // factorization; LAPACK swaps it with its factor storage.
    DenseMatrix _dense;
    // The values last factorized, with _compare.
    std::vector<double> _factorized_values;
#if PYCANHA_USE_MKL
    FactorReuse _factor_reuse;
#endif
    // Of the factors.
    int _threads = 0;
    // The solver's `threads` setting (0: pycanha::solver_threads()).
    int _assembly_threads = 0;
    bool _has_factors = false;
    // The factors belong to the matrix as it is now (not to an earlier one).
    bool _factors_current = false;
};

// The sparse matrix of a network written into a dense array (both triangles
// from the upper one in the Cholesky form), which the factorization then
// takes over or copies.
class DenseSharedFactors final : public SharedFactors {
  public:
    DenseSharedFactors(const ResolvedSettings& settings, bool symmetric,
                       Index size)
        : _symmetric(symmetric),
          _size(size),
          _factors(make_factors(settings, symmetric)) {
        _factors->allocate(size);
        apply_live_settings(settings);
    }

    bool factorize(const SparseMatrix& matrix) override {
        _dense.resize(_size, _size);
        scatter(matrix, _symmetric, _dense);
        return _factors->factorize(_dense, /*keep_matrix=*/false);
    }

    void solve(const Eigen::MatrixXd& b, Eigen::MatrixXd& x) override {
        _factors->solve(b, x);
    }

    void apply_live_settings(const ResolvedSettings& settings) override {
        // A factor of n^2 entries.
        const auto size = static_cast<double>(_size);
        _factors->set_threads(factor_threads(settings.threads, size * size));
    }

    [[nodiscard]] std::string error_message() const override {
        return _factors->error_message();
    }

    [[nodiscard]] std::int64_t bytes() const noexcept override {
        return _factors->bytes(_size) + square_bytes(_size);
    }

  private:
    bool _symmetric;
    Index _size;
    std::unique_ptr<DenseFactors> _factors;
    DenseMatrix _dense;
};

}  // namespace

std::unique_ptr<LinearizedNetwork> make_dense_network(
    const ResolvedSettings& settings, const NetworkCouplings& couplings,
    const NetworkOptions& options) {
    return std::make_unique<DenseNetwork>(settings, couplings, options);
}

std::unique_ptr<SharedFactors> make_dense_shared_factors(
    const ResolvedSettings& settings, bool symmetric, Index size) {
    return std::make_unique<DenseSharedFactors>(settings, symmetric, size);
}

}  // namespace pycanha::solvers::detail
