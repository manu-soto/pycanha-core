#include "shared_radiation.hpp"

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#include "linearized_network.hpp"
#include "memory.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/utils/thread_pool.hpp"
#include "pycanha-core/utils/threads.hpp"

namespace pycanha::solvers::detail {

namespace {

// The same bytes in `count` elements; nothing to compare for none (an empty
// matrix or vector may hold null pointers, which memcmp must not get).
template <class T>
[[nodiscard]] bool same_bytes(const T* lhs, const T* rhs, std::size_t count) {
    return count == 0 || std::memcmp(lhs, rhs, count * sizeof(T)) == 0;
}

// Bit for bit: the same pattern and the same value bits (memcmp tells -0.0
// from 0.0, as a change of sign must count).
[[nodiscard]] bool same_matrix(const SparseMatrix& lhs,
                               const SparseMatrix& rhs) {
    if (lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols() ||
        lhs.nonZeros() != rhs.nonZeros() || !lhs.isCompressed() ||
        !rhs.isCompressed()) {
        return false;
    }
    const auto entries = to_sizet(lhs.nonZeros());
    const auto outer = to_sizet(lhs.outerSize() + 1);
    return same_bytes(lhs.outerIndexPtr(), rhs.outerIndexPtr(), outer) &&
           same_bytes(lhs.innerIndexPtr(), rhs.innerIndexPtr(), entries) &&
           same_bytes(lhs.valuePtr(), rhs.valuePtr(), entries);
}

[[nodiscard]] bool same_vector(const Eigen::VectorXd& lhs,
                               const Eigen::VectorXd& rhs) {
    return lhs.size() == rhs.size() &&
           same_bytes(lhs.data(), rhs.data(), to_sizet(lhs.size()));
}

// -GR off the diagonal in both triangles and, on it, the sums of each row's
// couplings, boundary couplings included: the values the network's own
// assembly writes before the 4 sigma T^3 factor.
[[nodiscard]] SparseMatrix radiative_laplacian(const SparseMatrix& radiative,
                                               const SparseMatrix& boundary) {
    SparseMatrix laplacian = radiative.selfadjointView<Eigen::Upper>();
    laplacian *= -1.0;
    Eigen::VectorXd sums = radiative.selfadjointView<Eigen::Upper>() *
                           Eigen::VectorXd::Ones(radiative.cols());
    sums.noalias() += boundary * Eigen::VectorXd::Ones(boundary.cols());
    SparseMatrix diagonal(radiative.rows(), radiative.cols());
    diagonal.reserve(Eigen::VectorXi::Ones(radiative.rows()));
    for (Index row = 0; row < radiative.rows(); ++row) {
        diagonal.insert(row, row) = sums(row);
    }
    // The diagonal of the couplings, if any, gives way to the sums.
    laplacian.prune(
        [](Index row, Index col, double /*value*/) { return row != col; });
    laplacian += diagonal;
    laplacian.makeCompressed();
    return laplacian;
}

// The rows of a product split into this many blocks per thread, so that
// rows of uneven length balance.
constexpr int blocks_per_thread = 4;

// A network whose radiative part is a SharedRadiation: the conductive part,
// the one-way couplings and the diagonal are a matrix-only sparse network of
// its own.
class SharedRadiationNetwork final : public LinearizedNetwork {
  public:
    SharedRadiationNetwork(const ResolvedSettings& settings,
                           const NetworkCouplings& couplings,
                           const NetworkOptions& options,
                           const SharedRadiation& radiation)
        : _radiation(radiation),
          _rest(make_sparse_network(settings, couplings,
                                    rest_options(options))) {}

    bool analyze() override { return _rest->analyze(); }
    void allocate() override { _rest->allocate(); }
    void begin_solve() override {
        _rest->begin_solve();
        _offered = false;
    }

    void linearize(const Eigen::VectorXd& t3, const Eigen::VectorXd& t,
                   const Eigen::VectorXd& diagonal,
                   Eigen::VectorXd& radiation) override {
        // Without radiation the rest leaves `radiation` zero.
        _rest->linearize(t3, t, diagonal, radiation);
        if (_offered && same_vector(t3, _offered_t3) &&
            same_vector(t, _offered_t)) {
            _product.swap(_offered_product);
        } else {
            _radiation.multiply(t3, t, _product);
        }
        _offered = false;
        _t3 = t3;
        _t = t;
        radiation = 0.75 * _product;
    }

    void multiply(const Eigen::VectorXd& x, Eigen::VectorXd& y) const override {
        _rest->multiply(x, y);
        if (same_vector(x, _t)) {
            y += _product;
            return;
        }
        _radiation.multiply(_t3, x, _scratch);
        y += _scratch;
    }

    void multiply(const Eigen::MatrixXd& x, Eigen::MatrixXd& y) const override {
        _rest->multiply(x, y);
        Eigen::MatrixXd radiative;
        _radiation.multiply(_t3.replicate(1, x.cols()), x, radiative,
                            /*threads=*/1);
        y += radiative;
    }

    void multiply_unshared(const Eigen::VectorXd& x,
                           Eigen::VectorXd& y) const override {
        _rest->multiply(x, y);
    }

    void offer_radiation_product(const Eigen::VectorXd& t3,
                                 const Eigen::VectorXd& t,
                                 const Eigen::VectorXd& product) override {
        _offered_t3 = t3;
        _offered_t = t;
        _offered_product = product;
        _offered = true;
    }

    [[nodiscard]] const SharedRadiation* shared_radiation()
        const noexcept override {
        return &_radiation;
    }

    SolveOutcome solve(Eigen::VectorXd& /*b*/,
                       Eigen::VectorXd& /*x*/) override {
        return {.succeeded = false, .factorized = false};
    }
    bool solve(Eigen::MatrixXd& /*b*/, Eigen::MatrixXd& /*x*/) override {
        return false;
    }
    void discard_factors() noexcept override {}

    void apply_live_settings(const ResolvedSettings& settings) override {
        _rest->apply_live_settings(settings);
    }

    [[nodiscard]] bool zero_pivot() const noexcept override { return false; }
    [[nodiscard]] std::string error_message() const override {
        return "the network has no factors";
    }

    [[nodiscard]] std::int64_t factor_bytes() const noexcept override {
        return 0;
    }
    [[nodiscard]] bool factor_bytes_exact() const noexcept override {
        return true;
    }
    [[nodiscard]] std::int64_t matrix_bytes() const noexcept override {
        return _rest->matrix_bytes() + bytes_of(_t3) + bytes_of(_t) +
               bytes_of(_product) + bytes_of(_scratch) + bytes_of(_offered_t3) +
               bytes_of(_offered_t) + bytes_of(_offered_product);
    }

    [[nodiscard]] SparseMatrix full_matrix() const override {
        return _radiation.add_to(*_rest->sparse_matrix(), _t3);
    }

  private:
    [[nodiscard]] static NetworkOptions rest_options(NetworkOptions options) {
        options.radiation = false;
        options.matrix_only = true;
        return options;
    }

    const SharedRadiation& _radiation;
    std::unique_ptr<LinearizedNetwork> _rest;
    // The arguments of the last linearize() and K0 (t3 .* t) there.
    Eigen::VectorXd _t3;
    Eigen::VectorXd _t;
    Eigen::VectorXd _product;
    mutable Eigen::VectorXd _scratch;
    // A product offered for the next linearize(), with its arguments.
    Eigen::VectorXd _offered_t3;
    Eigen::VectorXd _offered_t;
    Eigen::VectorXd _offered_product;
    bool _offered = false;
};

}  // namespace

SharedRadiation::SharedRadiation(const SparseMatrix& radiative,
                                 const SparseMatrix& radiative_boundary)
    : _laplacian(radiative_laplacian(radiative, radiative_boundary)),
      _radiative(radiative),
      _radiative_boundary(radiative_boundary) {
    _radiative.makeCompressed();
    _radiative_boundary.makeCompressed();
}

bool SharedRadiation::matches(const SparseMatrix& radiative,
                              const SparseMatrix& radiative_boundary) const {
    return same_matrix(radiative, _radiative) &&
           same_matrix(radiative_boundary, _radiative_boundary);
}

void SharedRadiation::multiply(const Eigen::VectorXd& t3,
                               const Eigen::VectorXd& x,
                               Eigen::VectorXd& y) const {
    const Eigen::VectorXd scaled = t3.cwiseProduct(x);
    y.noalias() = _laplacian * scaled;
}

void SharedRadiation::multiply(const Eigen::MatrixXd& t3,
                               const Eigen::MatrixXd& x, Eigen::MatrixXd& y,
                               int threads) const {
    const Eigen::MatrixXd scaled = t3.cwiseProduct(x);
    y.resize(_laplacian.rows(), x.cols());
    const int workers = threads > 0 ? threads : pycanha::solver_threads();
    const Index rows = _laplacian.rows();
    const Index blocks =
        std::min<Index>(rows, static_cast<Index>(workers) * blocks_per_thread);
    if (workers <= 1 || blocks <= 1) {
        y.noalias() = _laplacian * scaled;
        return;
    }
    pycanha::detail::ThreadPool::shared().run(
        to_sizet(blocks), workers,
        [&](std::size_t block, std::size_t /*worker*/) {
            const Index first = rows * to_idx(block) / blocks;
            const Index last = rows * (to_idx(block) + 1) / blocks;
            y.middleRows(first, last - first).noalias() =
                _laplacian.middleRows(first, last - first) * scaled;
        });
}

SparseMatrix SharedRadiation::add_to(const SparseMatrix& rest,
                                     const Eigen::VectorXd& t3) const {
    SparseMatrix whole = rest;
    whole += SparseMatrix(_laplacian * t3.asDiagonal());
    whole.makeCompressed();
    return whole;
}

std::int64_t SharedRadiation::bytes() const noexcept {
    return bytes_of(_laplacian) + bytes_of(_radiative) +
           bytes_of(_radiative_boundary);
}

std::unique_ptr<LinearizedNetwork> make_shared_radiation_network(
    const ResolvedSettings& settings, const NetworkCouplings& couplings,
    const NetworkOptions& options, const SharedRadiation& radiation) {
    return std::make_unique<SharedRadiationNetwork>(settings, couplings,
                                                    options, radiation);
}

}  // namespace pycanha::solvers::detail
