#pragma once

#include <Eigen/Core>
#include <Eigen/Sparse>

#include "factorizer.hpp"
#include "pycanha-core/solvers/settings.hpp"

#if PYCANHA_USE_MKL
#include <mkl_types.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "factor_reuse.hpp"

namespace pycanha::solvers::detail {

/// RAII wrapper of one MKL PARDISO handle for a real sparse matrix.
/**
 * The matrix is passed to PARDISO in place, without a copy, as CSR with
 * zero-based indices (Eigen row-major, compressed). Matrix types 1 and 11
 * take both triangles; type 2 takes the upper triangle with every diagonal
 * entry stored. The pattern passed to analyze_pattern() must not change until
 * the next analyze_pattern() or release(); only the values may.
 */
class PardisoSolver : public Factorizer {
  public:
    enum class MatrixType : MKL_INT {
        STRUCTURALLY_SYMMETRIC = 1,
        SYMMETRIC_POSITIVE_DEFINITE = 2,
        UNSYMMETRIC = 11,
    };

    static constexpr std::size_t iparm_size = 64;

    /// iparm[3] is the CGS/CG control (10 * L + K). K is corrected to CG (2)
    /// for type 2 and to CGS (1) for the unsymmetric types. It is fixed here
    /// because PARDISO must know it at the analysis: with the two-level
    /// factorisation, enabling it only before phase 23 crashes MKL 2025.3.
    /// A non-zero value also makes PARDISO use the one-level factorisation.
    PardisoSolver(MatrixType type, MKL_INT iparm_3);
    ~PardisoSolver() override;

    PardisoSolver(const PardisoSolver&) = delete;
    PardisoSolver& operator=(const PardisoSolver&) = delete;
    PardisoSolver(PardisoSolver&&) = delete;
    PardisoSolver& operator=(PardisoSolver&&) = delete;

    /// Overrides one iparm entry. Only allowed before analyze_pattern(), and
    /// iparm[3] only through the constructor (see there).
    void set_iparm(std::size_t index, MKL_INT value);
    [[nodiscard]] MKL_INT iparm(std::size_t index) const;
    /// Threads for the PARDISO calls of this handle; 0 for one thread on
    /// factors below one_thread_factor_entries (known after an analysis on
    /// pycanha::solver_threads(); such a factor is analysed again on one
    /// thread, see analyze_pattern()), solver_threads() otherwise.
    void set_threads(int threads) noexcept { _threads = threads; }
    [[nodiscard]] int threads() const noexcept override {
        if (_threads == 0 && _analyzed) {
            return _analysis_threads;
        }
        return factor_threads(_threads, _factor_entries);
    }
    /// PARDISO statistics printed to standard output.
    void set_verbose(bool verbose) noexcept {
        _message_level = verbose ? 1 : 0;
    }
    /// Iterate on earlier factors with FGMRES (reuse_factors), with either
    /// factorization: factorize_and_solve() then solves the current matrix
    /// by FGMRES preconditioned with a solve on the factors held, down to a
    /// relative residual of `tolerance`, and factorizes again when that does
    /// not converge (FactorReuse). 0 turns it off. Not with an iterating
    /// iparm[3], where PARDISO iterates itself.
    void set_factor_reuse(double tolerance) noexcept {
        _factor_reuse.set_tolerance(tolerance);
    }
    /// Factors in FP32 (iparm[27] = 1), from the next analyze_pattern() on:
    /// about half the memory, and faster to compute and to solve on. solve()
    /// corrects its solutions in FP64 (solve_corrected()), and FGMRES its
    /// own; apply() does not. A matrix FP32 does not resolve is factorized in
    /// FP64, and so are the later ones until the next analyze_pattern(). Not
    /// with an iterating iparm[3].
    void set_single_precision() noexcept { _wants_single = true; }
    /// The factors are in FP32.
    [[nodiscard]] bool single_precision() const noexcept { return _single; }

    void analyze_pattern(const SparseMatrix& matrix) override;  // phase 11
    void factorize(const SparseMatrix& matrix) override;        // phase 22
    void factorize_and_solve(const SparseMatrix& matrix, Eigen::VectorXd& b,
                             Eigen::VectorXd& x) override;  // phase 23
    void solve(const SparseMatrix& matrix, Eigen::VectorXd& b,
               Eigen::VectorXd& x) override;  // phase 33
    void solve(const SparseMatrix& matrix, Eigen::MatrixXd& b,
               Eigen::MatrixXd& x) override;  // phase 33, several columns
    void apply(const SparseMatrix& matrix, Eigen::MatrixXd& b,
               Eigen::MatrixXd& x) override;  // the same, not corrected
    /// Phase -1 (frees the factors) if a pattern was analysed. Idempotent.
    void release() noexcept;

    [[nodiscard]] bool succeeded() const noexcept override {
        return _error == 0;
    }
    [[nodiscard]] bool zero_pivot() const noexcept override;
    [[nodiscard]] std::string error_message() const override;
    [[nodiscard]] Eigen::Index perturbed_pivots() const noexcept override;
    [[nodiscard]] Eigen::Index factor_nonzeros() const noexcept override;
    [[nodiscard]] bool factors_recomputed() const noexcept override;
    [[nodiscard]] bool reuses_factors() const noexcept override;
    /// With set_factor_reuse() and no iterative refinement (iparm[7] = 0):
    /// FGMRES reads the matrix through its products only.
    [[nodiscard]] bool iterates_with_products() const noexcept override;
    [[nodiscard]] bool iterate(const SparseMatrix& factorized,
                               const Product& product, Eigen::VectorXd& b,
                               Eigen::VectorXd& x) override;
    /// PARDISO's own peak: the larger of the analysis peak (iparm[14]) and
    /// the permanent analysis memory plus the factorization and solve memory
    /// (iparm[15] + iparm[16]), plus the work array of FGMRES with
    /// set_factor_reuse().
    [[nodiscard]] std::int64_t factor_bytes() const noexcept override;
    /// The two-level analysis gives the memory the factorization uses; the
    /// one-level analysis gives an upper bound, made exact by the first
    /// factorization.
    [[nodiscard]] bool factor_bytes_exact() const noexcept override;
    void apply_live_settings(const ResolvedSettings& settings) override {
        set_threads(settings.threads);
        set_verbose(settings.pardiso.verbose);
    }

    [[nodiscard]] Eigen::ComputationInfo info() const noexcept;
    [[nodiscard]] MKL_INT error() const noexcept { return _error; }
    [[nodiscard]] MatrixType matrix_type() const noexcept { return _type; }
    [[nodiscard]] bool analyzed() const noexcept { return _analyzed; }
    /// After factorize_and_solve(): > 0 iterations on the previous factors
    /// (FGMRES with set_factor_reuse(), else PARDISO's CGS/CG, iparm[19]),
    /// < 0 the iteration failed and the matrix was factorized again, 0 no
    /// iteration was attempted (fresh factorisation).
    [[nodiscard]] MKL_INT reuse_iterations() const noexcept;

  private:
    MatrixType _type;
    std::array<void*, iparm_size> _pt{};
    std::array<MKL_INT, iparm_size> _iparm{};
    std::vector<MKL_INT> _perm;
    MKL_INT _size = 0;
    MKL_INT _error = 0;
    MKL_INT _last_phase = 0;
    MKL_INT _message_level = 0;
    int _threads = 0;
    // The threads the last analysis ran on, which the later phases keep
    // when _threads is 0.
    int _analysis_threads = 1;
    // The non-zeros of the factors the analysis predicts, -1 before it.
    double _factor_entries = -1.0;
    bool _analyzed = false;
    // Whether the handle holds factors, and whether the last factorize() or
    // factorize_and_solve() computed them. iparm[19] cannot tell the first
    // phase 23, which must factorize, from a later one that iterated.
    bool _has_factors = false;
    bool _recomputed = true;
    Eigen::Index _analyzed_non_zeros = 0;
    // FGMRES on earlier factors (set_factor_reuse(); off at tolerance 0),
    // and the iterations of the last factorize_and_solve() with it, as
    // reuse_iterations() reports them.
    FactorReuse _factor_reuse;
    MKL_INT _fgmres_iterations = 0;
    // set_single_precision(), whether the factors are in FP32 now, and what
    // PARDISO reads and writes then: the values last factorized, the
    // right-hand sides and the solutions.
    bool _wants_single = false;
    bool _single = false;
    std::vector<float> _single_values;
    std::vector<float> _single_b;
    std::vector<float> _single_x;

    [[nodiscard]] bool fgmres_reuse() const noexcept {
        return _factor_reuse.tolerance() > 0.0;
    }
    // FGMRES on the factors held; false when it does not converge.
    bool iterate_on_factors(const SparseMatrix& matrix, Eigen::VectorXd& b,
                            Eigen::VectorXd& x);

    void run_phase(MKL_INT phase, const SparseMatrix& matrix, MKL_INT nrhs,
                   double* b, double* x);
    // run_phase() on the FP32 copies.
    void call_pardiso(MKL_INT phase, const SparseMatrix& matrix, MKL_INT nrhs,
                      const void* values, void* b, void* x);
    void run_single(MKL_INT phase, const SparseMatrix& matrix, MKL_INT nrhs,
                    const double* b, double* x);
    // analyze_pattern() in the precision _single.
    void analyze_threads(const SparseMatrix& matrix);
    // Whether the FP32 factors just computed resolve the matrix.
    [[nodiscard]] bool resolves(const SparseMatrix& matrix);
    // Phase 22, in the precision of the analysis.
    void compute_factors(const SparseMatrix& matrix);
    // The factors of matrix in FP64, and the later ones too.
    void use_double(const SparseMatrix& matrix);
    // Callables (in, out): out = matrix in, and out = the solve of in on the
    // factors.
    [[nodiscard]] auto product_with(const SparseMatrix& matrix) const;
    [[nodiscard]] auto solve_on_factors(const SparseMatrix& matrix);
    // Phase 11 on thread_count threads, after releasing what the handle
    // holds.
    void analyze(const SparseMatrix& matrix, int thread_count);
};

}  // namespace pycanha::solvers::detail

#endif  // PYCANHA_USE_MKL
