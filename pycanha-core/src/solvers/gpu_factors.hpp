#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "linearized_network.hpp"
#include "pycanha-core/globals.hpp"

namespace pycanha::solvers::detail {

/// Shared factors on a GPU (Vulkan compute): the matrix in FP32, inverted in
/// place by blocked Gauss-Jordan elimination without row exchanges, and the
/// inverse applied to up to 32 right-hand sides per pass. The matrices of a
/// Crank-Nicolson step are diagonally dominant by columns, which keeps the
/// elimination without exchanges stable; a pivot below 1e-6 of the largest
/// diagonal entry fails factorize(). FP32 is enough for a preconditioner:
/// the Krylov iteration it serves works in FP64.
///
/// `device` is a position in pycanha::radiative::enumerate_devices(), or -1
/// for the best hardware device. Returns null, and says why in `why`, when
/// the build has no Vulkan, no device fits (Vulkan 1.2 with buffer device
/// addresses and the scalar block layout), or the matrix is too large for
/// 32-bit offsets (more than 65 536 rows).
[[nodiscard]] std::unique_ptr<SharedFactors> make_gpu_shared_factors(
    Index size, bool symmetric, std::int32_t device, std::string& why);

}  // namespace pycanha::solvers::detail
