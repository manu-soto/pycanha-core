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
#include <type_traits>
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
#include <spdlog/spdlog.h>

#include "factor_reuse.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "single_precision.hpp"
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

// n x n numbers [bytes].
template <typename Scalar>
[[nodiscard]] std::int64_t square_bytes(Index size) noexcept {
    return static_cast<std::int64_t>(size) * size *
           static_cast<std::int64_t>(sizeof(Scalar));
}

[[nodiscard]] bool has_tiny_pivot(double largest_diagonal,
                                  double smallest_pivot) {
    return !(smallest_pivot > singular_pivot * largest_diagonal);
}

// Writes the sparse matrix (the upper triangle in the Cholesky form, then
// mirrored) into a dense array, every other entry zero.
template <typename Matrix>
void scatter(const SparseMatrix& matrix, bool symmetric, Matrix& dense) {
    using Scalar = Matrix::Scalar;
    dense.setZero();
    for (Index row = 0; row < matrix.outerSize(); ++row) {
        for (SparseMatrix::InnerIterator entry(matrix, row); entry; ++entry) {
            const auto value = static_cast<Scalar>(entry.value());
            dense(row, entry.col()) = value;
            if (symmetric) {
                dense(entry.col(), row) = value;
            }
        }
    }
}

// The factors of one matrix.
class DenseFactors {
  public:
    DenseFactors() = default;
    virtual ~DenseFactors() = default;
    DenseFactors(const DenseFactors&) = delete;
    DenseFactors& operator=(const DenseFactors&) = delete;
    DenseFactors(DenseFactors&&) = delete;
    DenseFactors& operator=(DenseFactors&&) = delete;

    virtual void allocate(Index size) = 0;
    // Factorizes the matrix (its upper triangle when symmetric); false when
    // it is singular.
    [[nodiscard]] virtual bool factorize(const SparseMatrix& matrix,
                                         bool symmetric) = 0;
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

// Factors computed in the array the matrix is written into.
template <typename Scalar>
class StoredFactors : public DenseFactors {
  public:
    void allocate(Index size) override { _factors.resize(size, size); }
    bool factorize(const SparseMatrix& matrix, bool symmetric) override {
        scatter(matrix, symmetric, _factors);
        return factorize_in_place(
            static_cast<double>(_factors.diagonal().cwiseAbs().maxCoeff()));
    }
    [[nodiscard]] std::int64_t bytes(Index size) const noexcept override {
        return square_bytes<Scalar>(size);
    }

  protected:
    using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;

    // Replaces the matrix in factors() by its factors; `largest` is its
    // largest diagonal entry.
    [[nodiscard]] virtual bool factorize_in_place(double largest) = 0;
    [[nodiscard]] Matrix& factors() noexcept { return _factors; }
    [[nodiscard]] const Matrix& factors() const noexcept { return _factors; }

  private:
    Matrix _factors;
};

class EigenLu final : public StoredFactors<double> {
  public:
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
        return StoredFactors::bytes(size) +
               (2 * static_cast<std::int64_t>(size) *
                static_cast<std::int64_t>(sizeof(int)));
    }
    [[nodiscard]] std::string_view name() const noexcept override {
        return "Eigen PartialPivLU";
    }

  protected:
    bool factorize_in_place(double largest) override {
        // The search of a pivot among NaNs gives no row.
        _not_finite = !factors().allFinite();
        if (_not_finite) {
            return false;
        }
        _lu = std::make_unique<Decomposition>(factors());
        return !has_tiny_pivot(largest,
                               factors().diagonal().cwiseAbs().minCoeff());
    }

  private:
    // On the array of factors(), without one of its own.
    using Decomposition = Eigen::PartialPivLU<Eigen::Ref<DenseMatrix>>;
    std::unique_ptr<Decomposition> _lu;
    bool _not_finite = false;
};

class EigenLlt final : public StoredFactors<double> {
  public:
    void solve(ConstVectorRef b, VectorRef x) const override {
        x = _llt->solve(b);
    }
    void solve(const DenseMatrix& b, DenseMatrix& x) const override {
        x = _llt->solve(b);
    }
    [[nodiscard]] std::string_view name() const noexcept override {
        return "Eigen LLT";
    }

  protected:
    bool factorize_in_place(double largest) override {
        _llt = std::make_unique<Decomposition>(factors());
        return _llt->info() == Eigen::Success &&
               !has_tiny_pivot(largest,
                               factors().diagonal().cwiseAbs2().minCoeff());
    }

  private:
    using Decomposition = Eigen::LLT<Eigen::Ref<DenseMatrix>>;
    std::unique_ptr<Decomposition> _llt;
};

#if PYCANHA_USE_MKL

// LAPACK's calls in either precision.
void getrf(MKL_INT size, double* a, MKL_INT* pivots, MKL_INT& info) {
    dgetrf(&size, &size, a, &size, pivots, &info);
}
void getrf(MKL_INT size, float* a, MKL_INT* pivots, MKL_INT& info) {
    const FlushSubnormals no_subnormals;
    sgetrf(&size, &size, a, &size, pivots, &info);
}
void getrs(MKL_INT size, MKL_INT columns, const double* a,
           const MKL_INT* pivots, double* x) {
    const char no_transpose = 'N';
    MKL_INT info = 0;
    dgetrs(&no_transpose, &size, &columns, a, &size, pivots, x, &size, &info);
}
void getrs(MKL_INT size, MKL_INT columns, const float* a, const MKL_INT* pivots,
           float* x) {
    const char no_transpose = 'N';
    MKL_INT info = 0;
    const FlushSubnormals no_subnormals;
    sgetrs(&no_transpose, &size, &columns, a, &size, pivots, x, &size, &info);
}

// The lower triangle; the matrix is symmetric, so either one would do.
constexpr char lower = 'L';

void potrf(MKL_INT size, double* a, MKL_INT& info) {
    dpotrf(&lower, &size, a, &size, &info);
}
void potrf(MKL_INT size, float* a, MKL_INT& info) {
    const FlushSubnormals no_subnormals;
    spotrf(&lower, &size, a, &size, &info);
}
void potrs(MKL_INT size, MKL_INT columns, const double* a, double* x) {
    MKL_INT info = 0;
    dpotrs(&lower, &size, &columns, a, &size, x, &size, &info);
}
void potrs(MKL_INT size, MKL_INT columns, const float* a, float* x) {
    MKL_INT info = 0;
    const FlushSubnormals no_subnormals;
    spotrs(&lower, &size, &columns, a, &size, x, &size, &info);
}

// LAPACK solves in place, on threads of its own.
template <typename Scalar>
class LapackFactors : public StoredFactors<Scalar> {
  public:
    void solve(ConstVectorRef b, VectorRef x) const override {
        if constexpr (std::is_same_v<Scalar, double>) {
            x = b;
            solve_on_threads(x.data(), 1);
        } else {
            Eigen::Vector<Scalar, Eigen::Dynamic> single =
                b.template cast<Scalar>();
            solve_on_threads(single.data(), 1);
            x = single.template cast<double>();
        }
    }
    void solve(const DenseMatrix& b, DenseMatrix& x) const override {
        const auto columns = static_cast<MKL_INT>(b.cols());
        if constexpr (std::is_same_v<Scalar, double>) {
            x = b;
            solve_on_threads(x.data(), columns);
        } else {
            typename StoredFactors<Scalar>::Matrix single =
                b.template cast<Scalar>();
            solve_on_threads(single.data(), columns);
            x = single.template cast<double>();
        }
    }
    void set_threads(int threads) noexcept override { _threads = threads; }
    [[nodiscard]] bool multithreaded() const noexcept override { return true; }

  protected:
    virtual void solve_in_place(Scalar* x, MKL_INT columns) const = 0;
    [[nodiscard]] MKL_INT size() const noexcept {
        return static_cast<MKL_INT>(this->factors().rows());
    }
    [[nodiscard]] int threads() const noexcept { return _threads; }

  private:
    void solve_on_threads(Scalar* x, MKL_INT columns) const {
        const ThreadScope thread_scope(_threads);
        solve_in_place(x, columns);
    }

    int _threads = 0;
};

template <typename Scalar>
class LapackLu final : public LapackFactors<Scalar> {
  public:
    void allocate(Index size) override {
        StoredFactors<Scalar>::allocate(size);
        _pivots.resize(to_sizet(size));
    }
    [[nodiscard]] std::int64_t bytes(Index size) const noexcept override {
        return StoredFactors<Scalar>::bytes(size) +
               (static_cast<std::int64_t>(size) *
                static_cast<std::int64_t>(sizeof(MKL_INT)));
    }
    [[nodiscard]] std::string_view name() const noexcept override {
        return std::is_same_v<Scalar, double> ? "LAPACK dgetrf"
                                              : "LAPACK sgetrf";
    }

  protected:
    bool factorize_in_place(double largest) override {
        MKL_INT info = 0;
        {
            const ThreadScope thread_scope(this->threads());
            getrf(this->size(), this->factors().data(), _pivots.data(), info);
        }
        return info == 0 &&
               !has_tiny_pivot(
                   largest,
                   static_cast<double>(
                       this->factors().diagonal().cwiseAbs().minCoeff()));
    }
    void solve_in_place(Scalar* x, MKL_INT columns) const override {
        getrs(this->size(), columns, this->factors().data(), _pivots.data(), x);
    }

  private:
    std::vector<MKL_INT> _pivots;
};

template <typename Scalar>
class LapackCholesky final : public LapackFactors<Scalar> {
  public:
    [[nodiscard]] std::string_view name() const noexcept override {
        return std::is_same_v<Scalar, double> ? "LAPACK dpotrf"
                                              : "LAPACK spotrf";
    }

  protected:
    bool factorize_in_place(double largest) override {
        MKL_INT info = 0;
        {
            const ThreadScope thread_scope(this->threads());
            potrf(this->size(), this->factors().data(), info);
        }
        return info == 0 &&
               !has_tiny_pivot(
                   largest,
                   static_cast<double>(
                       this->factors().diagonal().cwiseAbs2().minCoeff()));
    }
    void solve_in_place(Scalar* x, MKL_INT columns) const override {
        potrs(this->size(), columns, this->factors().data(), x);
    }
};

#endif

#if PYCANHA_USE_MKL
template <typename Scalar>
std::unique_ptr<DenseFactors> make_lapack(bool symmetric) {
    if (symmetric) {
        return std::make_unique<LapackCholesky<Scalar>>();
    }
    return std::make_unique<LapackLu<Scalar>>();
}
#endif

std::unique_ptr<DenseFactors> make_factors(Backend backend, bool symmetric,
                                           [[maybe_unused]] bool single) {
    if (backend == Backend::LAPACK) {
#if PYCANHA_USE_MKL
        return single ? make_lapack<float>(symmetric)
                      : make_lapack<double>(symmetric);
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

// The factors of the settings' backend, in FP32 when their solves are
// `corrected` in FP64 (LAPACK), until a matrix comes that FP32 does not
// resolve: that one and the later ones are then factorized in FP64.
class DenseFactorization {
  public:
    DenseFactorization(const ResolvedSettings& settings, bool symmetric,
                       Index size, bool corrected)
        : _backend(settings.backend),
          _symmetric(symmetric),
          _size(size),
          _corrected(corrected && settings.backend == Backend::LAPACK),
          _single(_corrected),
          _factors(make_factors(_backend, symmetric, _single)) {}

    void allocate() {
        if (_single != _corrected) {
            replace(_corrected);
        }
        _factors->allocate(_size);
    }

    // False when the matrix is singular.
    template <typename Multiply>
    [[nodiscard]] bool factorize(const SparseMatrix& matrix,
                                 const Multiply& multiply) {
        if (_factors->factorize(matrix, _symmetric) &&
            resolves(matrix, multiply)) {
            return true;
        }
        if (!_single) {
            return false;
        }
        use_double();
        return _factors->factorize(matrix, _symmetric);
    }

    // The later factorizations in FP64.
    void use_double() {
#if PYCANHA_USE_MKL
        SPDLOG_LOGGER_INFO(pycanha::get_logger(), lost_in_single);
#endif
        replace(/*single=*/false);
        _factors->allocate(_size);
    }

    [[nodiscard]] bool single() const noexcept { return _single; }
    // In FP32, the solutions carry its rounding.
    [[nodiscard]] const DenseFactors& factors() const noexcept {
        return *_factors;
    }
    void set_threads(int threads) noexcept {
        _threads = threads;
        _factors->set_threads(threads);
    }
    [[nodiscard]] int threads() const noexcept { return _threads; }
    [[nodiscard]] std::int64_t bytes() const noexcept {
        return _factors->bytes(_size);
    }

  private:
    void replace(bool single) {
        _single = single;
        // The old ones first: both would be the peak of the run.
        _factors.reset();
        _factors = make_factors(_backend, _symmetric, single);
        _factors->set_threads(_threads);
    }

    template <typename Multiply>
    [[nodiscard]] bool resolves(
        [[maybe_unused]] const SparseMatrix& matrix,
        [[maybe_unused]] const Multiply& multiply) const {
#if PYCANHA_USE_MKL
        if (_single) {
            return resolved_in_single(
                matrix, multiply,
                [this](const Eigen::VectorXd& b, Eigen::VectorXd& x) {
                    _factors->solve(b, x);
                });
        }
#endif
        return true;
    }

    Backend _backend;
    bool _symmetric;
    Index _size;
    bool _corrected;
    bool _single;
    int _threads = 0;
    std::unique_ptr<DenseFactors> _factors;
};

// The matrix in compressed row-major storage, as the sparse network keeps
// it, and its factors as a dense n x n array. The assembly, the products and
// the comparisons cost as many operations as the matrix has entries; only a
// factorization writes the n^2 array, and works in it. Fast for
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
          _factors(settings, options.symmetric, _size,
                   iterates_on_single(settings)),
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
        _factors.allocate();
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
            if (solve_current(b, x)) {
                return {.succeeded = true, .factorized = false};
            }
            use_double();
        } else if (_has_factors && _reuse && iterate(b, x)) {
            return {.succeeded = true, .factorized = false, .iterated = true};
        }
        if (_compare) {
            const std::span<const double> values(_matrix.valuePtr(),
                                                 to_sizet(_matrix.nonZeros()));
            _factorized_values.assign(values.begin(), values.end());
        }
        bool solved = factorize_current() && solve_current(b, x);
        if (!solved && _has_factors) {
            use_double();
            solved = factorize_current() && solve_current(b, x);
        }
        return {.succeeded = solved, .factorized = true};
    }

    bool solve(Eigen::MatrixXd& b, Eigen::MatrixXd& x) override {
        if (!_has_factors) {
            return false;
        }
        // On the factors of an earlier matrix the caller iterates in FP64.
        if (_factors_current && !solve_current(b, x)) {
            use_double();
            return factorize_current() && solve_current(b, x);
        }
        if (!_factors_current) {
            _factors.factors().solve(b, x);
        }
        return true;
    }

    void discard_factors() noexcept override { _has_factors = false; }

    void apply_live_settings(const ResolvedSettings& settings) override {
        // A factor of n^2 entries.
        const auto size = static_cast<double>(_size);
        _factors.set_threads(factor_threads(settings.threads, size * size));
        _assembly_threads = settings.threads;
        _assembly->set_threads(_assembly_threads);
    }

    [[nodiscard]] int threads() const noexcept override {
        return _factors.factors().multithreaded() ? _factors.threads() : 1;
    }

    // The only failure is a singular matrix.
    [[nodiscard]] bool zero_pivot() const noexcept override { return true; }
    [[nodiscard]] std::string error_message() const override {
        return _factors.factors().error_message();
    }

    [[nodiscard]] std::int64_t factor_bytes() const noexcept override {
        return _factors.bytes();
    }
    [[nodiscard]] bool factor_bytes_exact() const noexcept override {
        return true;
    }
    [[nodiscard]] std::int64_t matrix_bytes() const noexcept override {
        std::int64_t bytes = bytes_of(_matrix) + _assembly->bytes();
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

    // Callables (in, out): out = matrix in, and out = the solve of in on the
    // factors.
    [[nodiscard]] auto multiplier() const {
        return [this](const auto& in, auto& out) { product(in, out); };
    }
    [[nodiscard]] auto solver_on_factors() const {
        // The factors write the solve into it.
        // cppcheck-suppress constParameterReference
        return [this](const Eigen::VectorXd& in, Eigen::VectorXd& out) {
            _factors.factors().solve(in, out);
        };
    }

    // The later factorizations in FP64; no factors until then, even when the
    // allocation throws.
    void use_double() {
        _has_factors = false;
        _factors.use_double();
    }

    // The factors of the matrix as it is; false when it is singular.
    bool factorize_current() {
        _has_factors = false;
        _has_factors = _factors.factorize(_matrix, multiplier());
        _factors_current = _has_factors;
        return _has_factors;
    }

    // Solves on the factors of the matrix as it is; false when they are in
    // FP32 and too coarse for it.
    bool solve_current(Eigen::VectorXd& b, Eigen::VectorXd& x) {
#if PYCANHA_USE_MKL
        if (_factors.single()) {
            return solve_corrected(b, x, multiplier(), solver_on_factors());
        }
#endif
        _factors.factors().solve(b, x);
        return true;
    }
    bool solve_current(const Eigen::MatrixXd& b, Eigen::MatrixXd& x) {
#if PYCANHA_USE_MKL
        if (_factors.single()) {
            return solve_columns_corrected(b, x, multiplier(),
                                           solver_on_factors());
        }
#endif
        _factors.factors().solve(b, x);
        return true;
    }

    // Iterates on earlier factors; false when it does not converge.
    bool iterate(Eigen::VectorXd& b, Eigen::VectorXd& x) {
#if PYCANHA_USE_MKL
        const DenseFactors& factors = _factors.factors();
        return _factor_reuse.solve(
            b, x, _factors.threads(), multiplier(),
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
    DenseFactorization _factors;
    SparseMatrix _matrix;
    std::unique_ptr<SparseAssembly> _assembly;
    RowBlocks _blocks;
    // The values last factorized, with _compare.
    std::vector<double> _factorized_values;
#if PYCANHA_USE_MKL
    FactorReuse _factor_reuse;
#endif
    // The solver's `threads` setting (0: pycanha::solver_threads()).
    int _assembly_threads = 0;
    bool _has_factors = false;
    // The factors belong to the matrix as it is now (not to an earlier one).
    bool _factors_current = false;
};

// The dense factors of a network's sparse matrix. The set iterates every
// solve on them in FP64.
class DenseSharedFactors final : public SharedFactors {
  public:
    DenseSharedFactors(const ResolvedSettings& settings, bool symmetric,
                       Index size)
        : _symmetric(symmetric),
          _size(size),
          _factors(settings, symmetric, size, /*corrected=*/true) {
        _factors.allocate();
        apply_live_settings(settings);
    }

    bool factorize(const SparseMatrix& matrix) override {
        return _factors.factorize(
            matrix,
            [this, &matrix](const Eigen::VectorXd& in, Eigen::VectorXd& out) {
                if (_symmetric) {
                    out.noalias() = matrix.selfadjointView<Eigen::Upper>() * in;
                } else {
                    out.noalias() = matrix * in;
                }
            });
    }

    void solve(const Eigen::MatrixXd& b, Eigen::MatrixXd& x) override {
        _factors.factors().solve(b, x);
    }

    void apply_live_settings(const ResolvedSettings& settings) override {
        // A factor of n^2 entries.
        const auto size = static_cast<double>(_size);
        _factors.set_threads(factor_threads(settings.threads, size * size));
    }

    [[nodiscard]] std::string error_message() const override {
        return _factors.factors().error_message();
    }

    [[nodiscard]] std::int64_t bytes() const noexcept override {
        return _factors.bytes();
    }

  private:
    bool _symmetric;
    Index _size;
    DenseFactorization _factors;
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
