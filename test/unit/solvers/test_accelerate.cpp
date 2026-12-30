#include <Eigen/Core>
#include <Eigen/LU>
#include <Eigen/SparseCore>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <limits>
#include <memory>

#include "pycanha-core/solvers/settings.hpp"
#include "solvers/factorizer.hpp"

namespace {

using pycanha::solvers::AccelerateOrdering;
using pycanha::solvers::Backend;
using pycanha::solvers::Factorization;
using pycanha::solvers::ResolvedSettings;
using SparseMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;

// The matrix of a side x side grid of nodes, each coupled to its neighbours
// (0.5), to a boundary and to its own past (both on the diagonal). With
// `unsymmetric` the couplings of column j grow with j, as a radiative
// coupling linearised at the temperature of its upstream node.
SparseMatrix grid_matrix(int side, bool unsymmetric) {
    const int n = side * side;
    SparseMatrix matrix(n, n);
    matrix.reserve(Eigen::VectorXi::Constant(n, 5));
    const auto coupling = [n, unsymmetric](int col) {
        return unsymmetric ? 0.5 * (1.0 + (static_cast<double>(col) / n)) : 0.5;
    };
    for (int node = 0; node < n; ++node) {
        const int row = node / side;
        const int col = node % side;
        double sum = 0.3;
        const auto couple = [&matrix, &sum, &coupling, node](int other) {
            matrix.insert(node, other) = -coupling(other);
            sum += coupling(other);
        };
        if (row > 0) {
            couple(node - side);
        }
        if (col > 0) {
            couple(node - 1);
        }
        if (col + 1 < side) {
            couple(node + 1);
        }
        if (row + 1 < side) {
            couple(node + side);
        }
        matrix.insert(node, node) = sum;
    }
    matrix.makeCompressed();
    return matrix;
}

}  // namespace

TEST_CASE("Accelerate solves every right-hand side", "[solver][accelerate]") {
    if (!pycanha::solvers::accelerate_available()) {
        SKIP("Accelerate not available");
    }
    // The Cholesky takes the upper triangle and only a symmetric matrix.
    const bool cholesky = GENERATE(false, true);
    const bool unsymmetric = GENERATE(false, true);
    if (cholesky && unsymmetric) {
        return;
    }
    const auto ordering =
        GENERATE(AccelerateOrdering::METIS, AccelerateOrdering::AMD);
    const int columns = GENERATE(1, 4);
    INFO((cholesky ? "Cholesky" : "LU")
         << ", unsymmetric " << unsymmetric << ", "
         << pycanha::solvers::to_string(ordering) << ", " << columns
         << " right-hand sides");
    const SparseMatrix full = grid_matrix(6, unsymmetric);
    const Eigen::Index n = full.rows();
    SparseMatrix matrix = full;
    if (cholesky) {
        matrix = full.triangularView<Eigen::Upper>();
    }

    ResolvedSettings settings;
    settings.backend = Backend::ACCELERATE;
    settings.factorization =
        cholesky ? Factorization::CHOLESKY : Factorization::LU;
    settings.accelerate.ordering = ordering;
    const auto factorizer =
        pycanha::solvers::detail::make_factorizer(settings, cholesky);
    factorizer->analyze_pattern(matrix);
    factorizer->factorize(matrix);
    REQUIRE(factorizer->succeeded());

    Eigen::MatrixXd b(n, columns);
    for (Eigen::Index col = 0; col < columns; ++col) {
        for (Eigen::Index row = 0; row < n; ++row) {
            b(row, col) = 1.0 + static_cast<double>((row * (col + 1)) % 7);
        }
    }
    const Eigen::MatrixXd expected =
        Eigen::PartialPivLU<Eigen::MatrixXd>(Eigen::MatrixXd(full)).solve(b);
    Eigen::MatrixXd x;
    factorizer->solve(matrix, b, x);
    REQUIRE(factorizer->succeeded());
    REQUIRE((x - expected).cwiseAbs().maxCoeff() < 1e-10);
}

TEST_CASE("Accelerate does not take a NaN for a singular matrix",
          "[solver][accelerate][nan]") {
    if (!pycanha::solvers::accelerate_available()) {
        SKIP("Accelerate not available");
    }
    constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();
    SparseMatrix matrix = grid_matrix(3, /*unsymmetric=*/true);
    ResolvedSettings settings;
    settings.backend = Backend::ACCELERATE;
    settings.factorization = Factorization::LU;
    const auto factorizer = pycanha::solvers::detail::make_factorizer(
        settings, /*symmetric=*/false);
    factorizer->analyze_pattern(matrix);
    Eigen::VectorXd b = Eigen::VectorXd::Ones(matrix.rows());
    Eigen::VectorXd x;

    SECTION("in the right-hand side") { b(4) = not_a_number; }
    SECTION("in the matrix") { matrix.coeffRef(4, 4) = not_a_number; }
    factorizer->factorize(matrix);
    factorizer->solve(matrix, b, x);
    CHECK(factorizer->succeeded());
    CHECK_FALSE(factorizer->zero_pivot());
    CHECK_FALSE(x.allFinite());
}
