#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <catch2/catch_test_macros.hpp>
#include <memory>

#include "pycanha-core/config.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/utils/threads.hpp"
#include "solvers/factorizer.hpp"

#if PYCANHA_USE_MKL
#include "solvers/thread_scope.hpp"
#endif

namespace {

using pycanha::solvers::Backend;
using pycanha::solvers::ResolveContext;
using pycanha::solvers::ResolvedSettings;
using pycanha::solvers::Settings;
using pycanha::solvers::SolverType;
using pycanha::solvers::detail::factor_threads;
using pycanha::solvers::detail::Factorizer;
using pycanha::solvers::detail::one_thread_factor_entries;
using SparseMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;

// The 5-point Laplacian of a side x side grid plus the identity: symmetric
// positive definite, with both triangles stored.
SparseMatrix grid_matrix(int side) {
    const int n = side * side;
    SparseMatrix matrix(n, n);
    matrix.reserve(Eigen::VectorXi::Constant(n, 5));
    for (int row = 0; row < side; ++row) {
        for (int col = 0; col < side; ++col) {
            const int node = (row * side) + col;
            if (row > 0) {
                matrix.insert(node, node - side) = -1.0;
            }
            if (col > 0) {
                matrix.insert(node, node - 1) = -1.0;
            }
            matrix.insert(node, node) = 5.0;
            if (col + 1 < side) {
                matrix.insert(node, node + 1) = -1.0;
            }
            if (row + 1 < side) {
                matrix.insert(node, node + side) = -1.0;
            }
        }
    }
    matrix.makeCompressed();
    return matrix;
}

// A 30 x 30 grid has factors of a few thousand entries; a 500 x 500 grid,
// millions with any fill-reducing ordering.
constexpr int small_side = 30;
constexpr int large_side = 500;

ResolvedSettings pardiso_settings(int threads) {
    Settings settings;
    settings.backend = Backend::PARDISO;
    settings.threads = threads;
    return pycanha::solvers::resolve(
        settings, ResolveContext{.solver_type = SolverType::STEADY_STATE,
                                 .has_radiation = false,
                                 .mkl_available = true,
                                 .accelerate_available = false});
}

// A PARDISO handle for `threads` that has analysed the grid of `side`.
std::unique_ptr<Factorizer> analysed(int threads, int side) {
    auto factorizer = pycanha::solvers::detail::make_factorizer(
        pardiso_settings(threads), /*symmetric=*/false);
    factorizer->analyze_pattern(grid_matrix(side));
    return factorizer;
}

double factor_entries(const Factorizer& factorizer) {
    return static_cast<double>(factorizer.factor_nonzeros());
}

// The solution of the small grid with all ones on the right.
Eigen::VectorXd solve_small(Factorizer& factorizer) {
    const SparseMatrix matrix = grid_matrix(small_side);
    Eigen::VectorXd b = Eigen::VectorXd::Ones(matrix.rows());
    Eigen::VectorXd x(matrix.rows());
    factorizer.analyze_pattern(matrix);
    factorizer.factorize(matrix);
    factorizer.solve(matrix, b, x);
    return x;
}

}  // namespace

TEST_CASE("Small factors run on one thread unless threads says otherwise",
          "[solver][threads]") {
    REQUIRE(factor_threads(3, 10.0) == 3);
    REQUIRE(factor_threads(3, 1e9) == 3);
    REQUIRE(factor_threads(0, 0.0) == 1);
    REQUIRE(factor_threads(0, one_thread_factor_entries - 1.0) == 1);
    REQUIRE(factor_threads(0, one_thread_factor_entries) ==
            pycanha::solver_threads());
    // Not known yet: the global setting.
    REQUIRE(factor_threads(0, -1.0) == pycanha::solver_threads());
}

TEST_CASE("PARDISO runs small factors on one thread", "[solver][threads]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const auto factorizer = analysed(0, small_side);
    REQUIRE(factorizer->succeeded());
    REQUIRE(factor_entries(*factorizer) < one_thread_factor_entries);
    REQUIRE(factorizer->threads() == 1);
}

TEST_CASE("PARDISO runs large factors on the solver threads",
          "[solver][threads]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const auto factorizer = analysed(0, large_side);
    REQUIRE(factorizer->succeeded());
    REQUIRE(factor_entries(*factorizer) >= one_thread_factor_entries);
    REQUIRE(factorizer->threads() == pycanha::solver_threads());
}

TEST_CASE("PARDISO counts the factor again at every analysis",
          "[solver][threads]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const auto factorizer = analysed(0, small_side);
    const double small = factor_entries(*factorizer);
    factorizer->analyze_pattern(grid_matrix(large_side));
    REQUIRE(factor_entries(*factorizer) > small);
    REQUIRE(factorizer->threads() == pycanha::solver_threads());
}

TEST_CASE("A threads setting overrides the size rule", "[solver][threads]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    REQUIRE(analysed(2, small_side)->threads() == 2);
}

TEST_CASE("One thread solves as several do", "[solver][threads]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const auto automatic = analysed(0, small_side);
    const auto chosen = analysed(2, small_side);
    const Eigen::VectorXd one = solve_small(*automatic);
    const Eigen::VectorXd two = solve_small(*chosen);
    REQUIRE((automatic->succeeded() && chosen->succeeded()));
    REQUIRE((one - two).cwiseAbs().maxCoeff() < 1e-12);
}

#if PYCANHA_USE_MKL
TEST_CASE("Threads of an MKL call sleep as soon as a region ends",
          "[solver][threads]") {
    using pycanha::solvers::detail::ThreadScope;
    const int before = kmp_get_blocktime();
    {
        const ThreadScope one(1);
        // One thread has nothing to wait for: the setting stays.
        REQUIRE(kmp_get_blocktime() == before);
    }
    {
        const ThreadScope two(2);
        REQUIRE(kmp_get_blocktime() == ThreadScope::wait_milliseconds);
    }
    REQUIRE(kmp_get_blocktime() == before);
}
#endif
