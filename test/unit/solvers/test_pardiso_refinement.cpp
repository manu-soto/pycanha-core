// NOLINTBEGIN(readability-function-cognitive-complexity)
#include <Eigen/Core>
#include <Eigen/Sparse>
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <map>
#include <optional>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "solvers/factorizer.hpp"
#if PYCANHA_USE_MKL
#include <memory>

#include "solvers/pardiso.hpp"
#endif

// pardisoinit() asks for two steps of iterative refinement in every PARDISO
// solve, and PARDISO takes both even on the factors of the matrix itself.
// When reuse_factors iterates with FGMRES on the two-level factors, the
// preconditioner of each FGMRES iteration is such a solve on earlier
// factors: the refinement only repeats, at the price of two more solves,
// what FGMRES does. These tests pin that the FGMRES route asks PARDISO for
// no refinement and that the other routes keep PARDISO's own.

namespace {

using pycanha::solvers::Backend;
using pycanha::solvers::PardisoLevel;
using pycanha::solvers::ResolveContext;
using pycanha::solvers::ResolvedSettings;
using pycanha::solvers::Settings;
using pycanha::solvers::SolverType;
using pycanha::solvers::detail::IparmEntry;
using pycanha::solvers::detail::pardiso_iparm;

constexpr int refinement_index = 7;

ResolvedSettings radiative_transient(const Settings& settings) {
    Settings with_step = settings;
    with_step.time_step = 1.0;
    return pycanha::solvers::resolve(
        with_step, ResolveContext{.solver_type = SolverType::CRANK_NICOLSON,
                                  .has_radiation = true,
                                  .mkl_available = true,
                                  .accelerate_available = false});
}

Settings reuse_on(PardisoLevel level) {
    Settings settings;
    settings.backend = Backend::PARDISO;
    settings.reuse_factors = true;
    settings.pardiso.level = level;
    return settings;
}

// iparm[7] as make_factorizer() passes it, if it passes it.
std::optional<int> refinement(const ResolvedSettings& resolved) {
    const std::vector<IparmEntry> entries =
        pardiso_iparm(resolved, /*symmetric=*/false);
    const auto found =
        std::ranges::find(entries, refinement_index, &IparmEntry::index);
    if (found == entries.end()) {
        return std::nullopt;
    }
    return found->value;
}

}  // namespace

TEST_CASE("FGMRES reuse asks PARDISO for no iterative refinement",
          "[solver][reuse][pardiso]") {
    const ResolvedSettings fgmres =
        radiative_transient(reuse_on(PardisoLevel::TWO_LEVEL));
    REQUIRE(fgmres.reuse_factors);
    REQUIRE(refinement(fgmres) == 0);

    // FGMRES on the one-level factors too; PARDISO's own iteration
    // (pardiso.iparm[3]) and direct solves keep PARDISO's default.
    REQUIRE(refinement(
                radiative_transient(reuse_on(PardisoLevel::ONE_LEVEL))) == 0);
    Settings cgs = reuse_on(PardisoLevel::ONE_LEVEL);
    cgs.pardiso.iparm = std::map<int, int>{{3, 41}};
    REQUIRE_FALSE(refinement(radiative_transient(cgs)).has_value());
    Settings direct;
    direct.backend = Backend::PARDISO;
    direct.reuse_factors = false;
    REQUIRE_FALSE(refinement(radiative_transient(direct)).has_value());

    // pardiso.iparm still has the last word.
    Settings pinned = reuse_on(PardisoLevel::TWO_LEVEL);
    pinned.pardiso.iparm = std::map<int, int>{{refinement_index, 2}};
    REQUIRE(refinement(radiative_transient(pinned)) == 2);
}

TEST_CASE("PARDISO's solves under FGMRES reuse refine nothing",
          "[solver][reuse][pardiso]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
#if PYCANHA_USE_MKL
    using pycanha::solvers::detail::PardisoSolver;
    // A chain with unsymmetric values, as a radiative linearisation gives.
    constexpr Eigen::Index size = 200;
    std::vector<Eigen::Triplet<double>> entries;
    for (Eigen::Index i = 0; i < size; ++i) {
        entries.emplace_back(i, i, 4.0);
        if (i + 1 < size) {
            entries.emplace_back(i, i + 1, -1.0);
            entries.emplace_back(i + 1, i, -1.5);
        }
    }
    PardisoSolver::SparseMatrix matrix(size, size);
    matrix.setFromTriplets(entries.begin(), entries.end());
    matrix.makeCompressed();

    auto factorizer = pycanha::solvers::detail::make_factorizer(
        radiative_transient(reuse_on(PardisoLevel::TWO_LEVEL)),
        /*symmetric=*/false);
    const auto* pardiso = dynamic_cast<const PardisoSolver*>(factorizer.get());
    REQUIRE(pardiso != nullptr);
    REQUIRE(pardiso->iparm(refinement_index) == 0);
    factorizer->analyze_pattern(matrix);
    factorizer->factorize(matrix);
    REQUIRE(factorizer->succeeded());
    Eigen::VectorXd b = Eigen::VectorXd::Ones(size);
    Eigen::VectorXd x(size);
    factorizer->solve(matrix, b, x);
    REQUIRE(factorizer->succeeded());
    // iparm[6]: refinement steps done in the last solve.
    REQUIRE(pardiso->iparm(6) == 0);
    REQUIRE((matrix * x - Eigen::VectorXd::Ones(size)).cwiseAbs().maxCoeff() <
            1e-12);
#endif
}
// NOLINTEND(readability-function-cognitive-complexity)
