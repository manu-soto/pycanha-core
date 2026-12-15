#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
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

struct Neighbour {
    int dx;
    int dy;
    int dz;
    bool conductive;
};

// The next neighbours (conductive), the second along each axis and the
// diagonal ones in each plane (radiative), after a node.
constexpr std::array<Neighbour, 9> neighbours{{{1, 0, 0, true},
                                               {0, 1, 0, true},
                                               {0, 0, 1, true},
                                               {2, 0, 0, false},
                                               {0, 2, 0, false},
                                               {0, 0, 2, false},
                                               {1, 1, 0, false},
                                               {1, 0, 1, false},
                                               {0, 1, 1, false}}};

struct Pairs {
    std::vector<pycanha::NodeNum> first;
    std::vector<pycanha::NodeNum> second;
};

struct LatticeCouplings {
    Pairs conductive;
    Pairs radiative;
};

pycanha::NodeNum lattice_number(int side, int x, int y, int z) {
    return 1 + x + (side * (y + (side * z)));
}

// The couplings of node (x, y, z) to its neighbours after it, and to the
// boundary `space` when it is on a face.
void add_couplings_of(int side, int x, int y, int z, pycanha::NodeNum space,
                      LatticeCouplings& couplings) {
    for (const Neighbour& n : neighbours) {
        if (x + n.dx >= side || y + n.dy >= side || z + n.dz >= side) {
            continue;
        }
        Pairs& pairs =
            n.conductive ? couplings.conductive : couplings.radiative;
        pairs.first.push_back(lattice_number(side, x, y, z));
        pairs.second.push_back(
            lattice_number(side, x + n.dx, y + n.dy, z + n.dz));
    }
    const int last = side - 1;
    if (x == 0 || y == 0 || z == 0 || x == last || y == last || z == last) {
        couplings.radiative.first.push_back(lattice_number(side, x, y, z));
        couplings.radiative.second.push_back(space);
    }
}

// side^3 diffusive nodes, a fifth of them with a load, coupled to their
// neighbours; the nodes of the faces radiate to a boundary at 3 K.
std::shared_ptr<pycanha::ThermalMathematicalModel> radiative_lattice(int side) {
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("lattice");
    const int count = side * side * side;
    for (int k = 0; k < count; ++k) {
        pycanha::Node node(k + 1);
        node.set_T(270.0 + static_cast<double>(k % 20));
        node.set_qi(k % 5 == 1 ? 0.5 : 0.0);
        model->add_node(node);
    }
    const pycanha::NodeNum space = count + 1;
    pycanha::Node space_node(space);
    space_node.set_type(pycanha::BOUNDARY_NODE);
    space_node.set_T(3.0);
    model->add_node(space_node);
    LatticeCouplings couplings;
    for (int z = 0; z < side; ++z) {
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                add_couplings_of(side, x, y, z, space, couplings);
            }
        }
    }
    const std::vector<double> conductances(couplings.conductive.first.size(),
                                           0.3);
    const std::vector<double> exchanges(couplings.radiative.first.size(), 2e-3);
    static_cast<void>(model->add_conductive_couplings(
        couplings.conductive.first, couplings.conductive.second, conductances));
    static_cast<void>(model->add_radiative_couplings(
        couplings.radiative.first, couplings.radiative.second, exchanges));
    return model;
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

TEST_CASE(
    "A factor analysed on more threads than it runs on is analysed "
    "again",
    "[solver][threads]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    // With threads = 0 the analysis runs on the solver threads, and this
    // lattice of 1728 nodes has a factor small enough for one. The first
    // factorization on one thread of the pattern analysed on all of them
    // never ended (MKL 2025.3); the analysis is made again on one.
    const auto model = radiative_lattice(12);
    pycanha::solvers::steady::SteadyState solver(model);
    Settings settings;
    settings.backend = Backend::PARDISO;
    settings.threads = 0;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().converged());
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
