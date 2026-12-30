#pragma once

#if PYCANHA_USE_MKL

#include <mkl_rci.h>
#include <mkl_types.h>

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "thread_scope.hpp"

namespace pycanha::solvers::detail {

/// FGMRES (MKL's reverse-communication solver) preconditioned with a solve on
/// the factors of an earlier matrix: how reuse_factors solves a changed
/// matrix with the dense LAPACK factors and with PARDISO's. It stops at a
/// relative residual of `tolerance` (reuse_tolerance) against the initial
/// one, so it never accepts the initial guess unchecked, and gives up after
/// max_iterations iterations, without a restart.
/**
 * Each iteration multiplies by the current matrix once and solves on the
 * earlier factors once, where PARDISO's own CGS (iparm[3]) solves twice. The
 * preconditioner may change between iterations (the flexible variant), so a
 * solve that refines on the current matrix, as PARDISO's phase 33 can, is
 * allowed.
 */
class FactorReuse {
  public:
    static constexpr MKL_INT max_iterations = 20;

    void set_tolerance(double tolerance) noexcept { _tolerance = tolerance; }
    [[nodiscard]] double tolerance() const noexcept { return _tolerance; }
    /// Reserves the work array for systems of `size` unknowns; solve()
    /// reserves it otherwise on its first call.
    void allocate(Eigen::Index size) {
        _work.resize(to_sizet(work_size(size)));
    }
    [[nodiscard]] static std::int64_t bytes(Eigen::Index size) noexcept {
        return work_size(size) * static_cast<std::int64_t>(sizeof(double));
    }
    /// Iterations of the last solve() that converged.
    [[nodiscard]] MKL_INT iterations() const noexcept { return _iterations; }

    /// Solves matrix x = b from the x given, on `threads` threads (0:
    /// pycanha::solver_threads()). multiply(in, out) sets out = matrix in;
    /// precondition(in, out) sets out to the solve of in on the earlier
    /// factors and returns false when that fails. Both take
    /// Eigen::Map<Eigen::VectorXd>. False when FGMRES does not converge.
    template <typename Multiply, typename Precondition>
    [[nodiscard]] bool solve(Eigen::VectorXd& b, Eigen::VectorXd& x,
                             int threads, Multiply&& multiply,
                             Precondition&& precondition) {
        // MKL ends at once on a residual that is not finite, as if zero.
        if (!b.allFinite()) {
            return false;
        }
        const auto size = static_cast<MKL_INT>(b.size());
        const auto needed = to_sizet(work_size(size));
        if (_work.size() < needed) {
            _work.resize(needed);
        }
        const std::span<double> work(_work);
        MKL_INT request = 0;
        const ThreadScope scope(threads);
        dfgmres_init(&size, x.data(), b.data(), &request, _ipar.data(),
                     _dpar.data(), work.data());
        if (request != 0) {
            return false;
        }
        _ipar[maximum_iterations] = max_iterations;
        _ipar[stop_at_maximum] = 1;
        _ipar[residual_test] = 1;
        _ipar[user_test] = 0;
        _ipar[preconditioned] = 1;
        _ipar[zero_norm_test] = 1;
        _ipar[restart] = max_iterations;
        _dpar[relative_tolerance] = _tolerance;
        if (!divide_work(size, b, x)) {
            return false;
        }
        // FGMRES first asks for the matrix times the x given: zero for an x
        // of zeros, from which every solve for a temperature change starts.
        bool from_zero = x.isZero(0.0);
        while (true) {
            dfgmres(&size, x.data(), b.data(), &request, _ipar.data(),
                    _dpar.data(), work.data());
            if (request != multiply_request &&
                request != precondition_request) {
                break;
            }
            Eigen::Map<Eigen::VectorXd> input(
                work.subspan(to_sizet(_ipar[input_position] - 1)).data(), size);
            Eigen::Map<Eigen::VectorXd> output(
                work.subspan(to_sizet(_ipar[output_position] - 1)).data(),
                size);
            if (request == multiply_request &&
                std::exchange(from_zero, false)) {
                output.setZero();
            } else if (request == multiply_request) {
                multiply(input, output);
            } else if (!precondition(input, output)) {
                return false;
            }
        }
        if (request != 0) {
            return false;
        }
        MKL_INT done = 0;
        dfgmres_get(&size, x.data(), b.data(), &request, _ipar.data(),
                    _dpar.data(), work.data(), &done);
        _iterations = done;
        return request == 0;
    }

  private:
    // Divides the work array for the restart set in ipar; false when MKL
    // finds anything else to change. dfgmres_init divided it (ipar[15..20])
    // for MKL's default restart, min(150, n), whose parts can lie beyond this
    // array. dfgmres_check divides it again, but reports that as parameters
    // it corrected, with a printed warning at every solve: so it runs first
    // with the warnings off, accepting that correction only, and then again
    // with them on, when nothing may be left to correct.
    [[nodiscard]] bool divide_work(MKL_INT size, const Eigen::VectorXd& b,
                                   const Eigen::VectorXd& x) {
        MKL_INT request = 0;
        _ipar[print_warnings] = 0;
        dfgmres_check(&size, x.data(), b.data(), &request, _ipar.data(),
                      _dpar.data(), _work.data());
        _ipar[print_warnings] = 1;
        if (request != 0 && request != work_divided_again) {
            return false;
        }
        dfgmres_check(&size, x.data(), b.data(), &request, _ipar.data(),
                      _dpar.data(), _work.data());
        return request == 0;
    }

    // Indices into ipar and dpar (zero-based) and the request codes, from
    // MKL's FGMRES interface.
    static constexpr std::size_t maximum_iterations = 4;
    static constexpr std::size_t print_warnings = 6;
    static constexpr std::size_t stop_at_maximum = 7;
    static constexpr std::size_t residual_test = 8;
    static constexpr std::size_t user_test = 9;
    static constexpr std::size_t preconditioned = 10;
    // FGMRES checks the norm of each new basis vector itself instead of
    // asking for it.
    static constexpr std::size_t zero_norm_test = 11;
    static constexpr std::size_t restart = 14;
    static constexpr std::size_t input_position = 21;
    static constexpr std::size_t output_position = 22;
    static constexpr std::size_t relative_tolerance = 0;
    static constexpr MKL_INT multiply_request = 1;
    static constexpr MKL_INT precondition_request = 3;
    static constexpr MKL_INT work_divided_again = -1001;

    // The size of tmp that FGMRES needs for a restart length m:
    // (2 m + 1) n + m (m + 9) / 2 + 1.
    [[nodiscard]] static std::int64_t work_size(Eigen::Index size) noexcept {
        constexpr std::int64_t m = max_iterations;
        return (((2 * m) + 1) * static_cast<std::int64_t>(size)) +
               ((m * (m + 9)) / 2) + 1;
    }

    std::vector<double> _work;
    double _tolerance = 0.0;
    MKL_INT _iterations = 0;
    std::array<MKL_INT, 128> _ipar{};
    std::array<double, 128> _dpar{};
};

}  // namespace pycanha::solvers::detail

#endif  // PYCANHA_USE_MKL
