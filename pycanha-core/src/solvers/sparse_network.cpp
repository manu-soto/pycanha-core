#include <Eigen/Core>
#include <Eigen/Sparse>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "factorizer.hpp"
#include "linearized_network.hpp"
#include "memory.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "row_blocks.hpp"
#include "sparse_assembly.hpp"

namespace pycanha::solvers::detail {

namespace {

// The matrix in compressed row-major storage, with a pattern fixed at
// construction: both triangles, or the upper one in the Cholesky form. The
// assembly writes the values in place and says when they changed; the
// factorizer reads them without a copy. With matrix_only there is no
// factorizer: the network builds and multiplies its matrix only.
//
// When the factorizer iterates on its previous factors through products
// (FGMRES on PARDISO's factors) and the assembly can defer, the
// matrix is written only when it is factorized or read: linearize() defers
// it, and the products of multiply() and of the iteration are computed from
// the couplings, equal to those of the written matrix to rounding. Most
// iterations of a radiative transient then write no matrix.
class SparseNetwork final : public LinearizedNetwork {
  public:
    SparseNetwork(const ResolvedSettings& settings,
                  const NetworkCouplings& couplings,
                  const NetworkOptions& options)
        : _options(options),
          _compare(options.skip_unchanged && !options.fixed_couplings &&
                   !options.matrix_only),
          _factorizer(options.matrix_only
                          ? nullptr
                          : make_factorizer(settings, options.symmetric)),
          _matrix(sparse_pattern(couplings, options)),
          _assembly(make_sparse_assembly(_matrix, couplings, options)),
          _blocks(_matrix),
          _threads(settings.threads),
          _defer(_factorizer && _factorizer->iterates_with_products() &&
                 _assembly->can_defer()) {
        _assembly->set_threads(_threads);
    }

    bool analyze() override {
        _has_factors = false;
        if (!_factorizer) {
            return true;
        }
        _factorizer->analyze_pattern(_matrix);
        return _factorizer->succeeded();
    }

    void allocate() override {}

    void begin_solve() override { _assembly->begin_solve(); }

    void linearize(const Eigen::VectorXd& t3, const Eigen::VectorXd& t,
                   const Eigen::VectorXd& diagonal,
                   Eigen::VectorXd& radiation) override {
        if (_defer) {
            if (_assembly->defer(_matrix, t3, t, diagonal, radiation)) {
                _factors_current = false;
                _written_current = false;
            } else {
                // The matrix last written: its factors, if they are its own,
                // still hold.
                _written_current = true;
                _factors_current = _factors_of_written;
            }
            return;
        }
        if (_assembly->assemble(_matrix, t3, t, diagonal, radiation)) {
            _factors_current = false;
            ++_matrix_writes;
        }
    }

    // Each block of rows is multiplied as the whole matrix multiplies it,
    // so the product does not depend on the thread count. The upper
    // triangle of the Cholesky form adds each entry to two rows: it stays
    // on the calling thread.
    void multiply(const Eigen::VectorXd& x, Eigen::VectorXd& y) const override {
        if (_defer && !_written_current) {
            y.resize(_matrix.rows());
            _assembly->multiply_deferred(_matrix, x.data(), y.data());
            return;
        }
        if (_options.symmetric) {
            y.noalias() = _matrix.selfadjointView<Eigen::Upper>() * x;
            return;
        }
        y.resize(_matrix.rows());
        _blocks.run(resolved_threads(_threads), [&](Index first, Index last) {
            y.segment(first, last - first).noalias() =
                _matrix.middleRows(first, last - first) * x;
        });
    }

    void multiply(const Eigen::MatrixXd& x, Eigen::MatrixXd& y) const override {
        write_deferred();
        if (_options.symmetric) {
            y.noalias() = _matrix.selfadjointView<Eigen::Upper>() * x;
            return;
        }
        y.resize(_matrix.rows(), x.cols());
        _blocks.run(resolved_threads(_threads), [&](Index first, Index last) {
            y.middleRows(first, last - first).noalias() =
                _matrix.middleRows(first, last - first) * x;
        });
    }

    SolveOutcome solve(Eigen::VectorXd& b, Eigen::VectorXd& x) override {
        if (!_factorizer) {
            return {.succeeded = false, .factorized = false};
        }
        if (_defer) {
            return solve_deferred(b, x);
        }
        auto& factorizer = *_factorizer;
        SolveOutcome outcome{.succeeded = false, .factorized = true};
        if (_has_factors && (_factors_current || equals_factorized())) {
            factorizer.solve(_matrix, b, x);
            outcome.factorized = false;
        } else if (_has_factors && factorizer.reuses_factors()) {
            factorizer.factorize_and_solve(_matrix, b, x);
            outcome.factorized = factorizer.factors_recomputed();
            outcome.iterated = !outcome.factorized;
        } else {
            factorizer.factorize(_matrix);
            if (factorizer.succeeded()) {
                factorizer.solve(_matrix, b, x);
            }
        }
        outcome.succeeded = factorizer.succeeded();
        if (!outcome.succeeded) {
            _has_factors = false;
        } else if (outcome.factorized) {
            _has_factors = true;
            _factors_current = true;
            if (_compare) {
                const std::span<const double> values(
                    _matrix.valuePtr(), to_sizet(_matrix.nonZeros()));
                _factorized_values.assign(values.begin(), values.end());
            }
        }
        return outcome;
    }

    bool solve(Eigen::MatrixXd& b, Eigen::MatrixXd& x) override {
        if (!_factorizer) {
            return false;
        }
        write_deferred();
        if (_factors_current) {
            _factorizer->solve(_matrix, b, x);
        } else {
            // On the factors of an earlier matrix the caller iterates in FP64.
            _factorizer->apply(_matrix, b, x);
        }
        return _factorizer->succeeded();
    }

    void discard_factors() noexcept override { _has_factors = false; }

    void apply_live_settings(const ResolvedSettings& settings) override {
        if (_factorizer) {
            _factorizer->apply_live_settings(settings);
        }
        _threads = settings.threads;
        _assembly->set_threads(_threads);
    }

    [[nodiscard]] int threads() const noexcept override {
        return _factorizer ? _factorizer->threads() : 1;
    }

    [[nodiscard]] bool zero_pivot() const noexcept override {
        return _factorizer && _factorizer->zero_pivot();
    }
    [[nodiscard]] std::string error_message() const override {
        return _factorizer ? _factorizer->error_message()
                           : std::string("the network has no factors");
    }
    [[nodiscard]] Index perturbed_pivots() const noexcept override {
        return _factorizer ? _factorizer->perturbed_pivots() : 0;
    }
    [[nodiscard]] std::optional<std::string> hint(
        const ResolvedSettings& settings) const override {
        if (!_factorizer) {
            return std::nullopt;
        }
        return min_degree_hint(*_factorizer, settings, _options.symmetric,
                               _matrix.rows());
    }

    [[nodiscard]] std::int64_t factor_bytes() const noexcept override {
        return _factorizer ? _factorizer->factor_bytes() : 0;
    }
    [[nodiscard]] bool factor_bytes_exact() const noexcept override {
        return !_factorizer || _factorizer->factor_bytes_exact();
    }
    [[nodiscard]] std::int64_t matrix_bytes() const noexcept override {
        const std::int64_t copy =
            _factorizer ? _factorizer->matrix_copy_bytes() : 0;
        return copy + bytes_of(_matrix) + bytes_of(_factorized_values) +
               _assembly->bytes();
    }

    [[nodiscard]] const SparseMatrix* sparse_matrix() const noexcept override {
        write_deferred();
        return &_matrix;
    }

    [[nodiscard]] std::int64_t matrix_writes() const noexcept override {
        return _matrix_writes;
    }

  private:
    // The deferred route of solve(): the factors of the matrix as it is, an
    // iteration on older ones with the deferred products, or the matrix
    // written and factorized.
    SolveOutcome solve_deferred(Eigen::VectorXd& b, Eigen::VectorXd& x) {
        auto& factorizer = *_factorizer;
        SolveOutcome outcome{.succeeded = false, .factorized = true};
        if (_has_factors && _factors_current) {
            factorizer.solve(_matrix, b, x);
            outcome.factorized = false;
        } else if (_has_factors &&
                   factorizer.iterate(
                       _matrix,
                       [this](const Eigen::Map<Eigen::VectorXd>& in,
                              Eigen::Map<Eigen::VectorXd>& out) {
                           _assembly->multiply_deferred(_matrix, in.data(),
                                                        out.data());
                       },
                       b, x)) {
            outcome.factorized = false;
            outcome.iterated = true;
        } else {
            write_deferred();
            factorizer.factorize(_matrix);
            if (factorizer.succeeded()) {
                factorizer.solve(_matrix, b, x);
            }
        }
        outcome.succeeded = factorizer.succeeded();
        if (!outcome.succeeded) {
            _has_factors = false;
        } else if (outcome.factorized) {
            _has_factors = true;
            _factors_current = true;
            _factors_of_written = true;
        }
        return outcome;
    }

    // Writes the deferred matrix, if linearize() left one. Called by the
    // const readers of the matrix too: the values are a cache of the
    // couplings and arguments of the last linearize().
    void write_deferred() const {
        if (_defer && !_written_current) {
            _assembly->write_deferred(_matrix);
            _written_current = true;
            _factors_of_written = false;
            ++_matrix_writes;
        }
    }

    // skip_unchanged: the matrix is the one last factorized.
    [[nodiscard]] bool equals_factorized() const {
        const std::span<const double> values(_matrix.valuePtr(),
                                             to_sizet(_matrix.nonZeros()));
        return _compare && std::ranges::equal(values, _factorized_values);
    }

    NetworkOptions _options;
    // skip_unchanged without fixed_couplings (a fixed assembly says itself
    // when the matrix changes).
    bool _compare;
    std::unique_ptr<Factorizer> _factorizer;
    // Written by write_deferred(), also from const readers.
    mutable SparseMatrix _matrix;
    std::unique_ptr<SparseAssembly> _assembly;
    RowBlocks _blocks;
    // The solver's `threads` setting (0: pycanha::solver_threads()).
    int _threads;
    // The values last factorized, with _compare.
    std::vector<double> _factorized_values;
    bool _has_factors = false;
    // The factors belong to the matrix as it is now (not to an earlier one).
    bool _factors_current = false;
    // Deferred route: linearize() defers the matrix.
    bool _defer = false;
    // The values in _matrix are those of the last linearize().
    mutable bool _written_current = true;
    // The factors were computed from the values in _matrix.
    mutable bool _factors_of_written = false;
    mutable std::int64_t _matrix_writes = 0;
};

// A copy of the matrix last factorized, which the factorizer reads at each
// solve: the network it came from writes its own matrix again at the next
// linearize(). A matrix of another pattern is analysed again.
class SparseSharedFactors final : public SharedFactors {
  public:
    SparseSharedFactors(const ResolvedSettings& settings, bool symmetric)
        : _factorizer(make_factorizer(direct_settings(settings), symmetric)) {}

    bool factorize(const SparseMatrix& matrix) override {
        if (_analyzed && same_pattern(matrix)) {
            std::copy_n(matrix.valuePtr(), matrix.nonZeros(),
                        _matrix.valuePtr());
        } else {
            _matrix = matrix;
            _matrix.makeCompressed();
            _factorizer->analyze_pattern(_matrix);
            _analyzed = _factorizer->succeeded();
            if (!_analyzed) {
                return false;
            }
        }
        _factorizer->factorize(_matrix);
        // PARDISO reports a singular matrix by the pivots it perturbed: the
        // cases' own residuals would accept temperatures nothing determines.
        return _factorizer->succeeded() && _factorizer->perturbed_pivots() == 0;
    }

    void solve(const Eigen::MatrixXd& b, Eigen::MatrixXd& x) override {
        // The factorizer may write into its right-hand sides.
        _rhs = b;
        _factorizer->apply(_matrix, _rhs, x);
        if (!_factorizer->succeeded()) {
            throw std::runtime_error("shared factors: solve failed (" +
                                     _factorizer->error_message() + ")");
        }
    }

    void apply_live_settings(const ResolvedSettings& settings) override {
        _factorizer->apply_live_settings(settings);
    }

    [[nodiscard]] std::string error_message() const override {
        if (_factorizer->succeeded() && _factorizer->perturbed_pivots() > 0) {
            return "singular to working precision: pivots perturbed in the "
                   "LU factorization";
        }
        return _factorizer->error_message();
    }

    [[nodiscard]] std::int64_t bytes() const noexcept override {
        return _factorizer->factor_bytes() + _factorizer->matrix_copy_bytes() +
               bytes_of(_matrix) + bytes_of(_rhs);
    }

  private:
    // Every factorization is a new one: the shared factors are refreshed by
    // their owner, never iterated on. In FP32 with PARDISO, unless
    // pardiso.iparm says otherwise: their owner corrects each solve in FP64.
    [[nodiscard]] static ResolvedSettings direct_settings(
        ResolvedSettings settings) {
        constexpr int single_precision = 27;
        settings.reuse_factors = false;
        settings.pardiso.iparm.try_emplace(single_precision, 1);
        return settings;
    }

    [[nodiscard]] bool same_pattern(const SparseMatrix& matrix) const {
        if (matrix.rows() != _matrix.rows() ||
            matrix.nonZeros() != _matrix.nonZeros() || !matrix.isCompressed()) {
            return false;
        }
        const auto outer = to_sizet(matrix.outerSize() + 1);
        const auto inner = to_sizet(matrix.nonZeros());
        return std::equal(matrix.outerIndexPtr(),
                          std::next(matrix.outerIndexPtr(),
                                    static_cast<std::ptrdiff_t>(outer)),
                          _matrix.outerIndexPtr()) &&
               std::equal(matrix.innerIndexPtr(),
                          std::next(matrix.innerIndexPtr(),
                                    static_cast<std::ptrdiff_t>(inner)),
                          _matrix.innerIndexPtr());
    }

    std::unique_ptr<Factorizer> _factorizer;
    SparseMatrix _matrix;
    Eigen::MatrixXd _rhs;
    bool _analyzed = false;
};

}  // namespace

SparseMatrix LinearizedNetwork::full_matrix() const {
    const SparseMatrix* matrix = sparse_matrix();
    if (matrix == nullptr) {
        throw std::logic_error(
            "this network keeps no sparse matrix to factorize elsewhere");
    }
    return *matrix;
}

std::unique_ptr<SharedFactors> make_shared_factors(
    const ResolvedSettings& settings, bool symmetric, Index size) {
    if (settings.storage == Storage::DENSE) {
        return make_dense_shared_factors(settings, symmetric, size);
    }
    return std::make_unique<SparseSharedFactors>(settings, symmetric);
}

std::unique_ptr<LinearizedNetwork> make_sparse_network(
    const ResolvedSettings& settings, const NetworkCouplings& couplings,
    const NetworkOptions& options) {
    return std::make_unique<SparseNetwork>(settings, couplings, options);
}

std::unique_ptr<LinearizedNetwork> make_network(
    const ResolvedSettings& settings, const NetworkCouplings& couplings,
    const NetworkOptions& options) {
    if (settings.storage == Storage::DENSE && !options.matrix_only) {
        return make_dense_network(settings, couplings, options);
    }
    return make_sparse_network(settings, couplings, options);
}

}  // namespace pycanha::solvers::detail
