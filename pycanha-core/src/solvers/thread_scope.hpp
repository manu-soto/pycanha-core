#pragma once

#include <mkl_service.h>

#include "pycanha-core/utils/threads.hpp"

// The OpenMP runtime MKL is linked with (Intel's). Declared here instead of
// including <omp.h>, which may belong to the compiler's own runtime.
extern "C" {
void omp_set_num_threads(int num_threads);
int omp_get_max_threads();
int kmp_get_blocktime();
void kmp_set_blocktime(int msec);
}

namespace pycanha::solvers::detail {

/// Sets the threads of the calling thread for one MKL call and restores the
/// previous setting afterwards. MKL's LAPACK follows MKL's setting, but the
/// two-level PARDISO factorization follows OpenMP's, which defaults to every
/// logical CPU: both are set. 0 uses pycanha::solver_threads().
/**
 * With more than one thread, the threads of the call sleep as soon as a
 * parallel region ends (OpenMP blocktime wait_milliseconds) instead of
 * spinning for the runtime's default 200 ms. Spinning threads take the CPUs
 * the next region, or another process, needs: on a PC whose CPUs other
 * processes keep busy, a PARDISO or LAPACK call on several threads ran 3 to
 * 50 times slower than on one; sleeping, about as fast as on one.
 */
class ThreadScope {
  public:
    static constexpr int wait_milliseconds = 0;

    explicit ThreadScope(int threads)
        : _count(threads > 0 ? threads : pycanha::solver_threads()),
          _previous_mkl(mkl_set_num_threads_local(_count)),
          _previous_openmp(omp_get_max_threads()),
          _previous_blocktime(kmp_get_blocktime()) {
        omp_set_num_threads(_count);
        if (_count > 1) {
            kmp_set_blocktime(wait_milliseconds);
        }
    }
    ~ThreadScope() {
        if (_count > 1) {
            kmp_set_blocktime(_previous_blocktime);
        }
        omp_set_num_threads(_previous_openmp);
        mkl_set_num_threads_local(_previous_mkl);
    }
    ThreadScope(const ThreadScope&) = delete;
    ThreadScope& operator=(const ThreadScope&) = delete;
    ThreadScope(ThreadScope&&) = delete;
    ThreadScope& operator=(ThreadScope&&) = delete;

  private:
    int _count;
    int _previous_mkl;
    int _previous_openmp;
    int _previous_blocktime;
};

}  // namespace pycanha::solvers::detail
