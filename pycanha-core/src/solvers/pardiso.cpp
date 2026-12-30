#include "pardiso.hpp"

#if PYCANHA_USE_MKL

#include <mkl_pardiso.h>
#include <mkl_service.h>
#include <mkl_types.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>

#include "factorizer.hpp"
#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "single_precision.hpp"
#include "thread_scope.hpp"

namespace pycanha::solvers::detail {

// Eigen's index arrays are handed to PARDISO without a copy. The build links
// the LP64 interface, where MKL_INT is a 32-bit int like Eigen's default
// StorageIndex.
static_assert(
    std::is_same_v<PardisoSolver::SparseMatrix::StorageIndex, MKL_INT>,
    "Eigen StorageIndex and MKL_INT must be the same type");

namespace {

constexpr MKL_INT phase_analysis = 11;
constexpr MKL_INT phase_factorization = 22;
constexpr MKL_INT phase_factorization_solve = 23;
constexpr MKL_INT phase_solve = 33;
constexpr MKL_INT phase_release_all = -1;

// iparm entries (zero-based, as in the MKL C documentation).
constexpr std::size_t iparm_non_default = 0;
constexpr std::size_t iparm_ordering = 1;
constexpr std::size_t iparm_iterative = 3;
constexpr std::size_t iparm_refinement = 7;
constexpr std::size_t iparm_perturbed_pivots = 13;
constexpr std::size_t iparm_factor_nnz = 17;
constexpr std::size_t iparm_mflops = 18;
constexpr std::size_t iparm_cgs_diagnostic = 19;
constexpr std::size_t iparm_two_level = 23;
constexpr std::size_t iparm_single = 27;
constexpr std::size_t iparm_zero_based = 34;

constexpr MKL_INT ordering_parallel_metis = 3;
constexpr MKL_INT report_on = -1;
constexpr MKL_INT zero_pivot_error = -4;
// The steps of iterative refinement pardisoinit() asks for.
constexpr MKL_INT refinement_steps = 2;

constexpr MKL_INT one = 1;

constexpr std::size_t iparm_peak_analysis = 14;
constexpr std::size_t iparm_permanent_analysis = 15;
constexpr std::size_t iparm_factorization_memory = 16;
constexpr std::int64_t kilobyte = 1024;

// Each value converted to the precision of `to`.
template <typename From, typename To>
void copy_as(std::span<const From> from, std::span<To> to) {
    std::ranges::transform(from, to.begin(),
                           [](From value) { return static_cast<To>(value); });
}

}  // namespace

auto PardisoSolver::product_with(const SparseMatrix& matrix) const {
    // Type 2 stores the upper triangle only.
    return [&matrix,
            upper_only = _type == MatrixType::SYMMETRIC_POSITIVE_DEFINITE](
               const auto& in, auto& out) {
        if (upper_only) {
            out.noalias() = matrix.selfadjointView<Eigen::Upper>() * in;
        } else {
            out.noalias() = matrix * in;
        }
    };
}

auto PardisoSolver::solve_on_factors(const SparseMatrix& matrix) {
    return [this, &matrix](Eigen::VectorXd& in, Eigen::VectorXd& out) {
        run_phase(phase_solve, matrix, one, in.data(), out.data());
    };
}

PardisoSolver::PardisoSolver(MatrixType type, MKL_INT iparm_3) : _type(type) {
    auto mtype = static_cast<MKL_INT>(_type);
    pardisoinit(static_cast<void*>(_pt.data()), &mtype, _iparm.data());

    _iparm.at(iparm_non_default) = 1;
    _iparm.at(iparm_ordering) = ordering_parallel_metis;
    _iparm.at(iparm_iterative) = pardiso_iterative_control(
        iparm_3, _type == MatrixType::SYMMETRIC_POSITIVE_DEFINITE);
    _iparm.at(iparm_factor_nnz) = report_on;
    _iparm.at(iparm_mflops) = 0;
    // Two-level factorisation unless the settings say otherwise
    // (make_factorizer() passes iparm[23]). The classic one-level parallel
    // factorisation (iparm[23] = 0) of MKL 2025.3 livelocked with 4 or more
    // threads on some matrices of radiative models, on Windows and Linux
    // alike: half of the threads spun and the factorisation never ended.
    // With MKL 2026.2.1 it ended on every radiative network measured, at 1
    // to 16 threads.
    _iparm.at(iparm_two_level) = 1;
    _iparm.at(iparm_zero_based) = 1;
}

PardisoSolver::~PardisoSolver() { release(); }

void PardisoSolver::set_iparm(std::size_t index, MKL_INT value) {
    PYCANHA_ASSERT(!_analyzed && index != iparm_iterative,
                   "iparm can only be set before analyze_pattern(), and "
                   "iparm[3] only through the constructor");
    _iparm.at(index) = value;
}

MKL_INT PardisoSolver::iparm(std::size_t index) const {
    return _iparm.at(index);
}

void PardisoSolver::run_phase(MKL_INT phase, const SparseMatrix& matrix,
                              MKL_INT nrhs, double* b, double* x) {
    PYCANHA_ASSERT(matrix.isCompressed(),
                   "PARDISO needs a compressed (CSR) matrix");
    PYCANHA_ASSERT(
        phase == phase_analysis || matrix.nonZeros() == _analyzed_non_zeros,
        "The matrix pattern changed after analyze_pattern()");

    // The analysis tells the size of the factors, which sets the threads of
    // the later phases.
    const ThreadScope thread_scope(phase == phase_analysis ? _analysis_threads
                                                           : threads());
    _last_phase = phase;
    // With iparm[3] set, once PARDISO has solved on its factors it keeps
    // them through phase 22, and phase 33 iterates on them down to 1e-L
    // only (a second matrix factorized and solved so is left with a
    // residual of about 1e-4). Phases 22 and 33 run without it, so that
    // factorize() computes the factors and solve() solves on them; phase 23
    // alone iterates. Left as it is with the two-level factorization, where
    // changing iparm[3] between phases crashed MKL 2025.3 (see the
    // constructor).
    const MKL_INT iterative = _iparm[iparm_iterative];
    const bool direct_phase =
        phase == phase_factorization || phase == phase_solve;
    if (direct_phase && _iparm[iparm_two_level] == 0) {
        _iparm[iparm_iterative] = 0;
    }
    // Perturbed pivots leave the factors of another matrix: a solve without
    // refinement is then off by the perturbation (a relative residual of
    // 3e-3 on a matrix with zeros on its diagonal, 7e-16 with two steps),
    // and MKL 2026.2 does not refine by itself with iparm[7] = 0.
    const MKL_INT refinement = _iparm[iparm_refinement];
    if (phase == phase_solve && refinement == 0 &&
        _iparm[iparm_perturbed_pivots] > 0) {
        _iparm[iparm_refinement] = refinement_steps;
    }
    if (_single) {
        run_single(phase, matrix, nrhs, b, x);
    } else {
        call_pardiso(phase, matrix, nrhs, matrix.valuePtr(), b, x);
    }
    _iparm[iparm_iterative] = iterative;
    _iparm[iparm_refinement] = refinement;
}

void PardisoSolver::call_pardiso(MKL_INT phase, const SparseMatrix& matrix,
                                 MKL_INT nrhs, const void* values, void* b,
                                 void* x) {
    auto mtype = static_cast<MKL_INT>(_type);
    pardiso(static_cast<void*>(_pt.data()), &one, &one, &mtype, &phase, &_size,
            values, matrix.outerIndexPtr(), matrix.innerIndexPtr(),
            _perm.data(), &nrhs, _iparm.data(), &_message_level, b, x, &_error);
}

void PardisoSolver::run_single(MKL_INT phase, const SparseMatrix& matrix,
                               MKL_INT nrhs, const double* b, double* x) {
    if (phase != phase_solve) {
        _single_values.resize(to_sizet(matrix.nonZeros()));
        copy_as(
            std::span<const double>(matrix.valuePtr(), _single_values.size()),
            std::span<float>(_single_values));
    }
    const std::size_t count =
        b == nullptr ? 0 : to_sizet(_size) * to_sizet(nrhs);
    _single_b.resize(count);
    _single_x.resize(count);
    copy_as(std::span<const double>(b, count), std::span<float>(_single_b));
    {
        const FlushSubnormals no_subnormals;
        call_pardiso(phase, matrix, nrhs, _single_values.data(),
                     _single_b.data(), _single_x.data());
    }
    copy_as(std::span<const float>(_single_x), std::span<double>(x, count));
}

void PardisoSolver::analyze_pattern(const SparseMatrix& matrix) {
    _single = _wants_single;
    analyze_threads(matrix);
}

void PardisoSolver::analyze_threads(const SparseMatrix& matrix) {
    analyze(matrix, factor_threads(_threads, -1.0));
    // The later phases run on the threads of the analysis: MKL 2025.3 did
    // not end the first factorization of a radiative lattice of 1728 nodes
    // analysed on all the solver threads and factorized on one (0.03 s with
    // one thread or 8 for both). A factor small enough for one thread is
    // analysed again on one.
    if (const int chosen = factor_threads(_threads, _factor_entries);
        _analyzed && chosen != _analysis_threads) {
        analyze(matrix, chosen);
    }
}

void PardisoSolver::analyze(const SparseMatrix& matrix, int thread_count) {
    release();
    _size = static_cast<MKL_INT>(matrix.rows());
    _perm.assign(to_sizet(matrix.rows()), 0);
    _analyzed_non_zeros = matrix.nonZeros();
    _factor_entries = -1.0;
    _analysis_threads = thread_count;
    // PARDISO reports the factor's non-zeros in iparm[17] only when it is
    // negative on entry, and the report overwrites it: ask again at every
    // analysis.
    _iparm.at(iparm_factor_nnz) = report_on;
    _iparm.at(iparm_single) = _single ? 1 : 0;
    run_phase(phase_analysis, matrix, one, nullptr, nullptr);
    _analyzed = _error == 0;
    if (_analyzed) {
        _factor_entries = static_cast<double>(_iparm[iparm_factor_nnz]);
    }
}

void PardisoSolver::factorize(const SparseMatrix& matrix) {
    // A return to FP64 whose analysis failed left none.
    if (!_analyzed) {
        analyze_threads(matrix);
        if (_error != 0) {
            return;
        }
    }
    compute_factors(matrix);
    if (_single && !resolves(matrix)) {
        use_double(matrix);
    }
}

void PardisoSolver::compute_factors(const SparseMatrix& matrix) {
    run_phase(phase_factorization, matrix, one, nullptr, nullptr);
    _recomputed = true;
    _has_factors = _error == 0;
}

bool PardisoSolver::resolves(const SparseMatrix& matrix) {
    return _error == 0 && _iparm[iparm_perturbed_pivots] == 0 &&
           resolved_in_single(matrix, product_with(matrix),
                              solve_on_factors(matrix)) &&
           _error == 0;
}

void PardisoSolver::use_double(const SparseMatrix& matrix) {
    SPDLOG_LOGGER_INFO(pycanha::get_logger(), lost_in_single);
    _single = false;
    _single_values = {};
    // The precision belongs to the analysis.
    analyze_threads(matrix);
    if (_error == 0) {
        compute_factors(matrix);
    }
}

void PardisoSolver::factorize_and_solve(const SparseMatrix& matrix,
                                        Eigen::VectorXd& b,
                                        Eigen::VectorXd& x) {
    if (fgmres_reuse()) {
        // Phase 23 done by hand: FGMRES on the factors held, or a fresh
        // factorization and solve when there are none or it fails.
        const bool had_factors = _has_factors;
        const bool iterated = had_factors && iterate_on_factors(matrix, b, x);
        if (!iterated) {
            _fgmres_iterations = had_factors ? -1 : 0;
            factorize(matrix);
            if (succeeded()) {
                solve(matrix, b, x);
            }
        }
        _recomputed = !iterated;
        // factors_recomputed() reads _recomputed after a phase 23.
        _last_phase = phase_factorization_solve;
        return;
    }
    // iparm[19] is only written when an iteration is attempted. Clear it so a
    // fresh factorisation does not report the previous call.
    _iparm.at(iparm_cgs_diagnostic) = 0;
    const bool had_factors = _has_factors;
    run_phase(phase_factorization_solve, matrix, one, b.data(), x.data());
    _recomputed = !had_factors || _iparm[iparm_cgs_diagnostic] <= 0;
    _has_factors = _error == 0;
}

void PardisoSolver::solve(const SparseMatrix& matrix, Eigen::VectorXd& b,
                          Eigen::VectorXd& x) {
    if (_single) {
        if (solve_corrected(b, x, product_with(matrix),
                            solve_on_factors(matrix)) &&
            _error == 0) {
            return;
        }
        use_double(matrix);
        if (_error != 0) {
            return;
        }
    }
    run_phase(phase_solve, matrix, one, b.data(), x.data());
}

void PardisoSolver::solve(const SparseMatrix& matrix, Eigen::MatrixXd& b,
                          Eigen::MatrixXd& x) {
    if (_single) {
        if (solve_columns_corrected(b, x, product_with(matrix),
                                    solve_on_factors(matrix)) &&
            _error == 0) {
            return;
        }
        use_double(matrix);
        if (_error != 0) {
            return;
        }
    }
    apply(matrix, b, x);
}

void PardisoSolver::apply(const SparseMatrix& matrix, Eigen::MatrixXd& b,
                          Eigen::MatrixXd& x) {
    x.resize(b.rows(), b.cols());
    run_phase(phase_solve, matrix, static_cast<MKL_INT>(b.cols()), b.data(),
              x.data());
}

void PardisoSolver::release() noexcept {
    if (!_analyzed) {
        return;
    }
    auto mtype = static_cast<MKL_INT>(_type);
    MKL_INT release_error = 0;
    pardiso(static_cast<void*>(_pt.data()), &one, &one, &mtype,
            &phase_release_all, &_size, nullptr, nullptr, nullptr, _perm.data(),
            &one, _iparm.data(), &_message_level, nullptr, nullptr,
            &release_error);
    _analyzed = false;
    _analyzed_non_zeros = 0;
    _factor_entries = -1.0;
    _last_phase = 0;
    _has_factors = false;
    _recomputed = true;
    mkl_free_buffers();
}

Eigen::ComputationInfo PardisoSolver::info() const noexcept {
    constexpr MKL_INT inconsistent_input = -1;
    if (_error == 0) {
        return Eigen::Success;
    }
    if (_error == inconsistent_input) {
        return Eigen::InvalidInput;
    }
    return Eigen::NumericalIssue;
}

bool PardisoSolver::zero_pivot() const noexcept {
    return _error == zero_pivot_error;
}

std::string PardisoSolver::error_message() const {
    return "PARDISO error " + std::to_string(_error);
}

Eigen::Index PardisoSolver::perturbed_pivots() const noexcept {
    return _iparm[iparm_perturbed_pivots];
}

Eigen::Index PardisoSolver::factor_nonzeros() const noexcept {
    return _iparm[iparm_factor_nnz];
}

MKL_INT PardisoSolver::reuse_iterations() const noexcept {
    return fgmres_reuse() ? _fgmres_iterations : _iparm[iparm_cgs_diagnostic];
}

bool PardisoSolver::iterate_on_factors(const SparseMatrix& matrix,
                                       Eigen::VectorXd& b, Eigen::VectorXd& x) {
    const bool converged = _factor_reuse.solve(
        b, x, threads(), product_with(matrix),
        [this, &matrix](Eigen::Map<Eigen::VectorXd>& in,
                        Eigen::Map<Eigen::VectorXd>& out) {
            run_phase(phase_solve, matrix, one, in.data(), out.data());
            return _error == 0;
        });
    _fgmres_iterations = converged ? _factor_reuse.iterations() : -1;
    return converged;
}

// The solves on the old factors must not refine: a refinement reads the
// matrix passed to the solve phase, which the network writes only to
// factorize it, so refining would steer the preconditioner towards the
// factorized matrix instead of the current one. After perturbed pivots
// run_phase() refines all the same: towards the factorized matrix is then
// what makes the factors a preconditioner at all, and FGMRES still stops on
// the residual of the current one.
bool PardisoSolver::iterates_with_products() const noexcept {
    return fgmres_reuse() && _iparm[iparm_refinement] == 0;
}

bool PardisoSolver::iterate(const SparseMatrix& factorized,
                            const Product& product, Eigen::VectorXd& b,
                            Eigen::VectorXd& x) {
    if (!fgmres_reuse() || !_has_factors) {
        return false;
    }
    const bool converged = _factor_reuse.solve(
        b, x, threads(), product,
        [this, &factorized](Eigen::Map<Eigen::VectorXd>& in,
                            Eigen::Map<Eigen::VectorXd>& out) {
            run_phase(phase_solve, factorized, one, in.data(), out.data());
            return _error == 0;
        });
    _fgmres_iterations = converged ? _factor_reuse.iterations() : -1;
    _recomputed = false;
    // factors_recomputed() reads _recomputed after a phase 23.
    _last_phase = phase_factorization_solve;
    return converged;
}

bool PardisoSolver::factors_recomputed() const noexcept {
    return _last_phase != phase_factorization_solve || _recomputed;
}

bool PardisoSolver::reuses_factors() const noexcept {
    return _iparm[iparm_iterative] != 0 || fgmres_reuse();
}

std::int64_t PardisoSolver::factor_bytes() const noexcept {
    const auto peak_analysis =
        static_cast<std::int64_t>(_iparm[iparm_peak_analysis]);
    const auto factorization =
        static_cast<std::int64_t>(_iparm[iparm_permanent_analysis]) +
        static_cast<std::int64_t>(_iparm[iparm_factorization_memory]);
    const std::int64_t reuse =
        fgmres_reuse() ? FactorReuse::bytes(_size) : std::int64_t{0};
    // The matrix, a right-hand side and a solution in FP32.
    const std::int64_t copies =
        _single ? (static_cast<std::int64_t>(_analyzed_non_zeros) +
                   (2 * static_cast<std::int64_t>(_size))) *
                      static_cast<std::int64_t>(sizeof(float))
                : std::int64_t{0};
    return (kilobyte * std::max(peak_analysis, factorization)) + reuse + copies;
}

bool PardisoSolver::factor_bytes_exact() const noexcept {
    return _has_factors || _iparm[iparm_two_level] != 0;
}

}  // namespace pycanha::solvers::detail

#endif  // PYCANHA_USE_MKL
