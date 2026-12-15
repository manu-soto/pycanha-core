#pragma once

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <cstdint>
#include <memory>

#include "linearized_network.hpp"
#include "pycanha-core/solvers/settings.hpp"

namespace pycanha::solvers::detail {

/// The radiative part of the linearised matrix, shared by networks whose
/// radiative couplings have the same values (the cases of a
/// CrankNicolsonSet).
/**
 * With t3 = 4 sigma T^3 the radiative part of A is K0 diag(t3): K0 holds
 * -GR off the diagonal and the sums of each row's GR, boundary couplings
 * included, on it, as the network's own assembly writes them before the
 * T^3 factor. A network that shares K0 never assembles it, and the products
 * of several networks are one sparse x dense product.
 */
class SharedRadiation {
  public:
    /// From the radiative couplings of one case: the upper triangle of the
    /// diffusive block and the diffusive x boundary block [m^2], both
    /// compressed.
    SharedRadiation(const SparseMatrix& radiative,
                    const SparseMatrix& radiative_boundary);

    /// Whether these couplings are, bit for bit, the ones it was built from.
    [[nodiscard]] bool matches(const SparseMatrix& radiative,
                               const SparseMatrix& radiative_boundary) const;

    /// y = K0 (t3 .* x).
    void multiply(const Eigen::VectorXd& t3, const Eigen::VectorXd& x,
                  Eigen::VectorXd& y) const;
    /// y = K0 (t3 .* x) for every column, in row blocks on `threads`
    /// threads (1: the calling thread alone).
    void multiply(const Eigen::MatrixXd& t3, const Eigen::MatrixXd& x,
                  Eigen::MatrixXd& y, int threads) const;

    /// rest + K0 diag(t3), with the pattern of both: the whole matrix of a
    /// network whose own matrix is `rest`, for a factorization.
    [[nodiscard]] SparseMatrix add_to(const SparseMatrix& rest,
                                      const Eigen::VectorXd& t3) const;

    [[nodiscard]] Index size() const noexcept { return _laplacian.rows(); }
    /// K0, both triangles, compressed.
    [[nodiscard]] const SparseMatrix& laplacian() const noexcept {
        return _laplacian;
    }
    [[nodiscard]] std::int64_t bytes() const noexcept;

  private:
    SparseMatrix _laplacian;
    // Copies of the couplings it was built from, for matches().
    SparseMatrix _radiative;
    SparseMatrix _radiative_boundary;
};

/// A network that builds and multiplies a matrix without factors
/// (NetworkOptions::matrix_only), with its radiative part taken from
/// `radiation`: it assembles the conductive part, the one-way couplings and
/// the diagonal only, and computes K0 diag(t3) x with the shared K0. The
/// product K0 (t3 .* t) of each linearize() is kept, and may be offered
/// beforehand by offer_radiation_product() (the products of several cases
/// computed together). `radiation` must outlive the network.
[[nodiscard]] std::unique_ptr<LinearizedNetwork> make_shared_radiation_network(
    const ResolvedSettings& settings, const NetworkCouplings& couplings,
    const NetworkOptions& options, const SharedRadiation& radiation);

}  // namespace pycanha::solvers::detail
