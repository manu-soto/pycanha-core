#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <map>
#include <memory>
#include <optional>
#include <string>

#include "pycanha-core/config.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "solver_test_models.hpp"
#include "solvers/factorizer.hpp"

namespace {

using pycanha::Node;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Backend;
using pycanha::solvers::Origin;
using pycanha::solvers::PardisoLevel;
using pycanha::solvers::PardisoOrdering;
using pycanha::solvers::ResolveContext;
using pycanha::solvers::ResolvedSettings;
using pycanha::solvers::Settings;
using pycanha::solvers::SolverReport;
using pycanha::solvers::SolverType;
using pycanha::solvers::Storage;
using pycanha::solvers::transient::CrankNicolson;
namespace models = pycanha::test_models;

// A context that does not depend on the build: PARDISO and LAPACK are
// available, Accelerate is not.
ResolveContext context(SolverType type, std::optional<bool> radiation) {
    return {.solver_type = type,
            .has_radiation = radiation,
            .mkl_available = true,
            .accelerate_available = false};
}

ResolvedSettings resolve_with(const Settings& settings, SolverType type,
                              std::optional<bool> radiation) {
    Settings with_step = settings;
    with_step.time_step = 1.0;
    return pycanha::solvers::resolve(with_step, context(type, radiation));
}

ResolvedSettings transient_with(const Settings& settings) {
    return resolve_with(settings, SolverType::CRANK_NICOLSON, true);
}

// The reason explain_settings() gives for the default of reuse_factors.
std::string reuse_reason(const Settings& settings,
                         std::optional<bool> radiation) {
    Settings with_step = settings;
    with_step.time_step = 1.0;
    const auto explanation = pycanha::solvers::explain_settings(
        with_step, context(SolverType::CRANK_NICOLSON, radiation));
    const auto found =
        std::ranges::find(explanation.fields, std::string{"reuse_factors"},
                          &pycanha::solvers::FieldExplanation::name);
    return found == explanation.fields.end() ? std::string{} : found->reason;
}

// Two nodes radiating to space, one of them heated, conductively coupled:
// from 100 K they warm up to about 284 K, so the cube of node 1 grows about
// 23-fold.
std::shared_ptr<ThermalMathematicalModel> make_warming_pair() {
    auto model = std::make_shared<ThermalMathematicalModel>("warming");
    for (const int num : {1, 2}) {
        Node node(num);
        node.set_T(100.0);
        node.set_C(100.0);
        model->add_node(node);
    }
    Node space(9);
    space.set_type(pycanha::BOUNDARY_NODE);
    space.set_T(3.0);
    model->add_node(space);
    model->nodes().set_qi(1, 400.0);
    model->add_conductive_coupling(1, 2, 5.0);
    model->add_radiative_coupling(1, 9, 1.0);
    model->add_radiative_coupling(2, 9, 0.1);
    return model;
}

struct Run {
    SolverReport report;
    Eigen::VectorXd temperatures;
    bool reused = false;
};

Run solve_transient(const models::Model& model, const Settings& settings,
                    double end, double step) {
    CrankNicolson solver(model);
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, end, step, end);
    solver.initialize();
    const bool reused = solver.resolved_settings().reuse_factors;
    solver.solve();
    return {.report = solver.report(),
            .temperatures = models::temperatures(model),
            .reused = reused};
}

// 300 steps of 1 s of the warming pair.
Run warm_up(Backend backend, std::optional<bool> reuse) {
    Settings settings;
    settings.backend = backend;
    settings.reuse_factors = reuse;
    settings.tolerance = 1e-8;
    return solve_transient(make_warming_pair(), settings, 300.0, 1.0);
}

// 20 steps of 5 s of an 8 x 8 radiative plate.
Run plate_run(std::optional<bool> reuse) {
    Settings settings;
    settings.reuse_factors = reuse;
    settings.tolerance = 1e-10;
    return solve_transient(models::make_plate(8, /*radiation=*/true), settings,
                           100.0, 5.0);
}

// A load that falls steeply as node 1 warms (as a heater that a
// controller turns down), applied at every iteration: the iteration then
// converges linearly, at a rate the factors cannot change (the gain over
// 2C/dt plus the couplings of node 1, about 80 / 208).
void steep_load(ThermalMathematicalModel* model) {
    constexpr double gain = 80.0;
    constexpr double set_point = 250.0;
    const double temperature = model->nodes().get_T(1);
    model->nodes().set_qi(1, std::max(0.0, gain * (set_point - temperature)));
}

// 10 steps of 1 s of the warming pair held near 240 K by its load, with or
// without the steep load, on LAPACK's factors: the iteration on them is
// pycanha's own (FGMRES), so each factorization after the first is one the
// rules asked for. PARDISO's iteration on old factors is MKL's, and so are
// the factors it computes again when it judges that iteration failing (one
// CI runner took 4 factorizations where the smooth run takes 1 elsewhere).
Run near_balance(bool steep) {
    auto model = make_warming_pair();
    model->nodes().set_T(1, 240.0);
    model->nodes().set_T(2, 240.0);
    // About what both nodes radiate at 240 K: they stay within a few
    // kelvin of it.
    model->nodes().set_qi(1, 207.0);
    if (steep) {
        model->c_extern_callback_solver_loop = &steep_load;
        model->c_callbacks_active = true;
    }
    Settings settings;
    settings.backend = Backend::LAPACK;
    settings.tolerance = 1e-8;
    settings.max_iterations = 100;
    settings.relaxation_mode = pycanha::solvers::RelaxationMode::FIXED;
    return solve_transient(model, settings, 10.0, 1.0);
}

void require_warm_up_refactorized(Backend backend) {
    const Run reference = warm_up(backend, false);
    const Run warmed = warm_up(backend, std::nullopt);
    REQUIRE((warmed.reused && warmed.report.converged()));
    REQUIRE(warmed.temperatures(0) > 270.0);
    REQUIRE(models::max_difference(warmed.temperatures,
                                   reference.temperatures) < 1e-6);
    // From 100 K to about 284 K the cube of node 1 grows past 1.15 times its
    // value at the last factorization at least 12 times (a step moves it by
    // up to 12 %), whoever computes the factors again.
    REQUIRE(warmed.report.factorizations >= 12);
    // The iteration on LAPACK's factors is pycanha's own and solves a 2 x 2
    // matrix exactly on any factors: only the rule computes them again (24
    // times on one PC). With PARDISO the count also has the factors MKL
    // computes again when it judges its iteration on old factors failing: 24
    // times on one PC, 181 times on one CI runner. Reuse promises fewer
    // factorizations than the direct solve, and answers within the tolerance
    // (above).
    const auto most = backend == Backend::LAPACK
                          ? reference.report.factorizations / 4
                          : reference.report.factorizations;
    REQUIRE(warmed.report.factorizations < most);
}

using SparseMatrix = pycanha::solvers::detail::Factorizer::SparseMatrix;

// An 8 x 8 grid with unequal couplings in each direction and its diagonal
// times `scale` on every other node: the factors of one scale precondition
// another well, but do not solve it.
SparseMatrix scaled_grid(double scale) {
    constexpr int side = 8;
    constexpr int n = side * side;
    SparseMatrix matrix(n, n);
    matrix.reserve(Eigen::VectorXi::Constant(n, 5));
    for (int row = 0; row < side; ++row) {
        for (int col = 0; col < side; ++col) {
            const int node = (row * side) + col;
            if (row > 0) {
                matrix.insert(node, node - side) = -1.2;
            }
            if (col > 0) {
                matrix.insert(node, node - 1) = -0.8;
            }
            matrix.insert(node, node) =
                (4.5 + (0.01 * node)) * (node % 2 == 0 ? scale : 1.0);
            if (col + 1 < side) {
                matrix.insert(node, node + 1) = -1.1;
            }
            if (row + 1 < side) {
                matrix.insert(node, node + side) = -0.9;
            }
        }
    }
    matrix.makeCompressed();
    return matrix;
}

double relative_residual(const SparseMatrix& matrix, const Eigen::VectorXd& x,
                         const Eigen::VectorXd& b) {
    return (matrix * x - b).norm() / b.norm();
}

// The residual of the solve just made, or 1 when it failed.
double if_solved(const pycanha::solvers::detail::Factorizer& factorizer,
                 double residual) {
    return factorizer.succeeded() ? residual : 1.0;
}

// The factorizer's answers in the sequence below; a failed solve leaves a
// residual of 1.
struct ReuseSequence {
    bool reuses = false;
    double first = 1.0;     // direct solve of the first matrix
    double second = 1.0;    // the worst of one and of two right-hand sides
                            // on the second's factors
    bool iterated = false;  // the third solved on the second's factors
    double third = 1.0;     // that solve
};

// Factors of a first matrix and a solve on them; then the factors of a
// second matrix and direct solves on them (the reuse rules and the
// steady-state tangent need both: after a solve PARDISO, asked to iterate,
// had kept the first factors in phase 22 and iterated on them in phase 33);
// then phase 23 on a third matrix, which iterates on the second's factors.
ReuseSequence run_reuse_sequence() {
    const auto factorizer = pycanha::solvers::detail::make_factorizer(
        transient_with(Settings{}), /*symmetric=*/false);
    const SparseMatrix first = scaled_grid(1.0);
    const SparseMatrix second = scaled_grid(1.3);
    const SparseMatrix third = scaled_grid(1.6);
    Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(first.rows(), 1.0, 2.0);
    Eigen::VectorXd x = Eigen::VectorXd::Zero(first.rows());
    ReuseSequence result;
    result.reuses = factorizer->reuses_factors();
    factorizer->analyze_pattern(first);
    factorizer->factorize(first);
    factorizer->solve(first, b, x);
    result.first = if_solved(*factorizer, relative_residual(first, x, b));
    x.setZero();
    factorizer->factorize(second);
    factorizer->solve(second, b, x);
    const double one = if_solved(*factorizer, relative_residual(second, x, b));
    Eigen::MatrixXd columns(first.rows(), 2);
    columns.col(0) = b;
    columns.col(1) = Eigen::VectorXd::Ones(first.rows());
    Eigen::MatrixXd solutions = Eigen::MatrixXd::Zero(first.rows(), 2);
    factorizer->solve(second, columns, solutions);
    const double two = if_solved(
        *factorizer, (second * solutions - columns).norm() / columns.norm());
    result.second = std::max(one, two);
    x.setZero();
    factorizer->factorize_and_solve(third, b, x);
    result.iterated =
        factorizer->succeeded() && !factorizer->factors_recomputed();
    result.third = relative_residual(third, x, b);
    return result;
}

}  // namespace

TEST_CASE("PARDISO computes the factors it is asked for while reusing them",
          "[solver][reuse]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const ReuseSequence sequence = run_reuse_sequence();
    REQUIRE(sequence.reuses);
    REQUIRE(sequence.first < 1e-12);
    REQUIRE(sequence.second < 1e-12);
    REQUIRE(sequence.iterated);
    REQUIRE(sequence.third < 1e-3);
}

TEST_CASE("reuse_factors is true by default for a radiative transient",
          "[solver][settings][reuse]") {
    const ResolvedSettings resolved = transient_with(Settings{});
    REQUIRE(resolved.backend == Backend::PARDISO);
    REQUIRE(resolved.reuse_factors);
    REQUIRE(resolved.origin("reuse_factors") == Origin::DEFAULT);
    // FGMRES iterates on the two-level factors, the factorization that does
    // not livelock.
    REQUIRE(resolved.pardiso.level == PardisoLevel::TWO_LEVEL);
    REQUIRE(resolved.pardiso.ordering == PardisoOrdering::NESTED_DISSECTION);
    REQUIRE(resolved.warnings.empty());
}

TEST_CASE("Reuse by default iterates to a tighter residual",
          "[solver][settings][reuse]") {
    // The default promises the direct solve's answer within the tolerance,
    // also on weakly coupled nodes without capacity.
    REQUIRE(transient_with(Settings{}).reuse_tolerance == 1e-4);
    REQUIRE(transient_with(Settings{}).origin("reuse_tolerance") ==
            Origin::DEFAULT);
    Settings chosen;
    chosen.reuse_factors = true;
    REQUIRE(transient_with(chosen).reuse_tolerance == 1e-2);
}

TEST_CASE("reuse_factors is true by default with LAPACK",
          "[solver][settings][reuse]") {
    Settings dense;
    dense.backend = Backend::LAPACK;
    REQUIRE(transient_with(dense).storage == Storage::DENSE);
    REQUIRE(transient_with(dense).reuse_factors);
}

TEST_CASE("reuse_factors stays false without radiative couplings",
          "[solver][settings][reuse]") {
    const auto transient = SolverType::CRANK_NICOLSON;
    REQUIRE_FALSE(resolve_with(Settings{}, transient, false).reuse_factors);
    REQUIRE(resolve_with(Settings{}, transient, false).pardiso.level ==
            PardisoLevel::TWO_LEVEL);
    // No model to tell.
    REQUIRE_FALSE(
        resolve_with(Settings{}, transient, std::nullopt).reuse_factors);
}

TEST_CASE(
    "reuse_factors stays false for the steady state and the "
    "sensitivities",
    "[solver][settings][reuse]") {
    const auto steady = SolverType::STEADY_STATE;
    REQUIRE_FALSE(resolve_with(Settings{}, steady, true).reuse_factors);
    REQUIRE(resolve_with(Settings{}, steady, true).pardiso.level ==
            PardisoLevel::TWO_LEVEL);
    Settings dense;
    dense.backend = Backend::LAPACK;
    REQUIRE_FALSE(resolve_with(dense, steady, true).reuse_factors);
    // The sensitivities need the factors of the current matrix.
    REQUIRE_FALSE(
        resolve_with(Settings{}, SolverType::JACOBIAN_PROPAGATION, true)
            .reuse_factors);
}

TEST_CASE("reuse_factors stays false with a library that cannot reuse",
          "[solver][settings][reuse]") {
    Settings eigen;
    eigen.backend = Backend::EIGEN;
    REQUIRE_FALSE(transient_with(eigen).reuse_factors);
    ResolveContext without_mkl = context(SolverType::CRANK_NICOLSON, true);
    without_mkl.mkl_available = false;
    Settings with_step;
    with_step.time_step = 1.0;
    REQUIRE_FALSE(
        pycanha::solvers::resolve(with_step, without_mkl).reuse_factors);
}

TEST_CASE("reuse_factors gives way to iparm entries of the iteration",
          "[solver][settings][reuse]") {
    // pardiso.iparm[3] and iparm[23] decide the iteration on earlier factors
    // and the level themselves.
    Settings iterative_step;
    iterative_step.pardiso.iparm = std::map<int, int>{{3, 0}};
    Settings level_step;
    level_step.pardiso.iparm = std::map<int, int>{{23, 1}};
    for (const Settings& settings : {iterative_step, level_step}) {
        REQUIRE_FALSE(transient_with(settings).reuse_factors);
    }
}

TEST_CASE("reuse_factors stays true with a pinned PARDISO factorization",
          "[solver][settings][reuse]") {
    // FGMRES iterates on the factors of either level and ordering.
    Settings two_level;
    two_level.pardiso.level = PardisoLevel::TWO_LEVEL;
    Settings one_level;
    one_level.pardiso.level = PardisoLevel::ONE_LEVEL;
    Settings nested;
    nested.pardiso.ordering = PardisoOrdering::NESTED_DISSECTION;
    Settings min_degree;
    min_degree.pardiso.ordering = PardisoOrdering::MIN_DEGREE;
    for (const Settings& settings :
         {two_level, one_level, nested, min_degree}) {
        REQUIRE(transient_with(settings).reuse_factors);
    }
}

TEST_CASE("A densely coupled transient reuses the one-level factors",
          "[solver][settings][reuse]") {
    // PARDISO's own iteration on the one-level, minimum degree factors is
    // faster there than FGMRES on the two-level ones.
    ResolveContext dense =
        context(SolverType::CRANK_NICOLSON, /*radiation=*/true);
    dense.couplings_per_node = pycanha::solvers::dense_couplings_per_node;
    Settings with_step;
    with_step.time_step = 1.0;
    const ResolvedSettings resolved =
        pycanha::solvers::resolve(with_step, dense);
    REQUIRE(resolved.reuse_factors);
    REQUIRE(resolved.pardiso.level == PardisoLevel::ONE_LEVEL);
    REQUIRE(resolved.pardiso.ordering == PardisoOrdering::MIN_DEGREE);
    const auto explanation =
        pycanha::solvers::explain_settings(with_step, dense);
    const auto level =
        std::ranges::find(explanation.fields, "pardiso.level",
                          &pycanha::solvers::FieldExplanation::name);
    REQUIRE(level->reason.contains("densely coupled"));
    // Below it, and with the level or the ordering pinned, the two-level
    // factors.
    dense.couplings_per_node = pycanha::solvers::dense_couplings_per_node - 1.0;
    REQUIRE(pycanha::solvers::resolve(with_step, dense).pardiso.level ==
            PardisoLevel::TWO_LEVEL);
    dense.couplings_per_node = pycanha::solvers::dense_couplings_per_node;
    Settings nested = with_step;
    nested.pardiso.ordering = PardisoOrdering::NESTED_DISSECTION;
    REQUIRE(pycanha::solvers::resolve(nested, dense).pardiso.level ==
            PardisoLevel::TWO_LEVEL);
}

TEST_CASE("reuse_factors set to false stays false",
          "[solver][settings][reuse]") {
    Settings user_false;
    user_false.reuse_factors = false;
    const ResolvedSettings resolved = transient_with(user_false);
    REQUIRE_FALSE(resolved.reuse_factors);
    REQUIRE(resolved.origin("reuse_factors") == Origin::USER);
}

TEST_CASE("explain() says why reuse_factors has its default",
          "[solver][settings][reuse]") {
    REQUIRE(reuse_reason(Settings{}, true)
                .contains("radiative couplings change the matrix"));
    REQUIRE(reuse_reason(Settings{}, false).contains("no radiative couplings"));
    REQUIRE(
        reuse_reason(Settings{}, std::nullopt).contains("once the model is"));
    Settings set;
    set.reuse_factors = true;
    REQUIRE(reuse_reason(set, true).empty());
}

TEST_CASE(
    "A radiative transient reusing factors by default matches the "
    "direct solve",
    "[solver][transient][reuse]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const Run reference = plate_run(false);
    const Run by_default = plate_run(std::nullopt);
    REQUIRE((by_default.reused && by_default.report.converged()));
    REQUIRE(models::max_difference(by_default.temperatures,
                                   reference.temperatures) < 1e-8);
    REQUIRE(reference.report.factorizations == reference.report.solves);
    REQUIRE(by_default.report.factorizations < by_default.report.solves);
}

TEST_CASE("A radiative transient reuses the two-level factors",
          "[solver][transient][reuse]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    // FGMRES on the two-level factors, which PARDISO's own iteration
    // (iparm[3]) cannot use, gives the direct solve's answer with a few
    // factorizations.
    Settings two_level;
    two_level.pardiso.level = PardisoLevel::TWO_LEVEL;
    two_level.reuse_factors = true;
    two_level.reuse_tolerance = 1e-4;
    two_level.tolerance = 1e-10;
    const Run reused = solve_transient(
        models::make_plate(8, /*radiation=*/true), two_level, 100.0, 5.0);
    const Run reference = plate_run(false);
    REQUIRE((reused.reused && reused.report.converged()));
    REQUIRE(models::max_difference(reused.temperatures,
                                   reference.temperatures) < 1e-8);
    REQUIRE(reused.report.factorizations < reused.report.solves);
}

TEST_CASE(
    "PARDISO factors are computed again when the temperatures moved "
    "far",
    "[solver][transient][reuse]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    require_warm_up_refactorized(Backend::PARDISO);
}

TEST_CASE(
    "LAPACK factors are computed again when the temperatures moved "
    "far",
    "[solver][transient][reuse]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    require_warm_up_refactorized(Backend::LAPACK);
}

TEST_CASE("Factors are computed again when an iteration on them is slow",
          "[solver][transient][reuse]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const Run smooth = near_balance(/*steep=*/false);
    const Run steep = near_balance(/*steep=*/true);
    REQUIRE((smooth.report.converged() && steep.report.converged()));
    // Without the steep load the temperatures move little and every step
    // iterates on the first factors.
    REQUIRE(smooth.report.factorizations == 1);
    // With it each iteration shrinks the change by about 0.38 whatever the
    // factors, so the rule computes them again after every iteration that
    // used old ones: about every other solve.
    REQUIRE(steep.report.iterations > 3 * steep.report.steps);
    REQUIRE(steep.report.factorizations > steep.report.steps);
}
