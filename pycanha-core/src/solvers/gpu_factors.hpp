#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <string>

#include "linearized_network.hpp"
#include "pycanha-core/globals.hpp"

namespace pycanha::solvers::detail {

/// Shared factors on a GPU (Vulkan compute): the matrix in FP32 with each
/// column divided by its diagonal entry, inverted in place by blocked
/// Gauss-Jordan elimination without row exchanges, and the inverse applied
/// to up to 32 right-hand sides per pass. The matrices of a Crank-Nicolson
/// step are diagonally dominant by columns, which the scaling keeps and
/// which keeps the elimination without exchanges stable; a scaled pivot
/// below 1e-6, or a diagonal entry that is not positive, fails factorize().
/// FP32 is enough for a preconditioner: the Krylov iteration it serves works
/// in FP64.
///
/// `device` is a position in pycanha::radiative::enumerate_devices(), or -1
/// for the best hardware device. Returns null, and says why in `why`, when
/// the build has no Vulkan, no device fits (Vulkan 1.2 with buffer device
/// addresses and the scalar block layout), or the matrix is too large for
/// 32-bit offsets (more than 65 536 rows).
[[nodiscard]] std::unique_ptr<SharedFactors> make_gpu_shared_factors(
    Index size, bool symmetric, std::int32_t device, std::string& why);

/// The radiative matrix K0 that the cases of a set share (SharedRadiation),
/// on the GPU of their shared factors: its products with the scaled vectors
/// of up to 32 cases per pass, in FP32 for the Krylov directions and, where
/// the device runs FP64 kernels, in FP64 for the linearisations.
class GpuRadiation {
  public:
    GpuRadiation() = default;
    virtual ~GpuRadiation() = default;
    GpuRadiation(const GpuRadiation&) = delete;
    GpuRadiation& operator=(const GpuRadiation&) = delete;
    GpuRadiation(GpuRadiation&&) = delete;
    GpuRadiation& operator=(GpuRadiation&&) = delete;

    /// y = K0 (t3 .* x), column by column, in FP32.
    virtual void multiply(const Eigen::MatrixXd& t3, const Eigen::MatrixXd& x,
                          Eigen::MatrixXd& y) = 0;
    /// The same in FP64; only when exact().
    virtual void multiply_exact(const Eigen::MatrixXd& t3,
                                const Eigen::MatrixXd& x,
                                Eigen::MatrixXd& y) = 0;
    /// The device runs the FP64 products.
    [[nodiscard]] virtual bool exact() const noexcept = 0;
};

/// K0 (`laplacian`, SharedRadiation::laplacian()) on the GPU of `factors`;
/// null, saying why in `why`, when `factors` are not on a GPU or the upload
/// fails.
[[nodiscard]] std::unique_ptr<GpuRadiation> make_gpu_radiation(
    SharedFactors& factors, const SparseMatrix& laplacian, std::string& why);

}  // namespace pycanha::solvers::detail
