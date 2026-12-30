// Factors in FP32, corrected in FP64: the solves on them must be a direct
// FP64 solve's, and a matrix FP32 does not resolve must be factorized in FP64
// and judged there. A wrong temperature or a singular network accepted in
// silence would be the price of the time they save.

#include <Eigen/Core>
#include <Eigen/LU>
#include <Eigen/SparseCore>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/crank_nicolson_set.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "solver_test_models.hpp"

#if PYCANHA_USE_MKL
#include <xmmintrin.h>

#include "solvers/factorizer.hpp"
#include "solvers/linearized_network.hpp"
#include "solvers/pardiso.hpp"
#include "solvers/single_precision.hpp"
#endif

namespace models = pycanha::test_models;

namespace {

using pycanha::Node;
using pycanha::ThermalMathematicalModel;
using pycanha::solvers::Backend;
using pycanha::solvers::Factorization;
using pycanha::solvers::PardisoLevel;
using pycanha::solvers::Settings;
using pycanha::solvers::Storage;
using pycanha::solvers::transient::CrankNicolson;
using pycanha::solvers::transient::CrankNicolsonSet;

using Model = std::shared_ptr<ThermalMathematicalModel>;

Settings transient(Backend backend, bool reuse_factors) {
    Settings settings;
    settings.backend = backend;
    settings.storage =
        backend == Backend::LAPACK ? Storage::DENSE : Storage::SPARSE;
    settings.factorization = Factorization::LU;
    settings.reuse_factors = reuse_factors;
    settings.reuse_tolerance = 1e-6;
    settings.tolerance = 1e-7;
    settings.end_time = 50.0;
    settings.time_step = 5.0;
    settings.output_interval = 50.0;
    return settings;
}

// The temperatures at the end and the bytes of the factors, or what the
// solver threw.
struct Ending {
    Eigen::VectorXd temperatures;
    std::int64_t factor_bytes = 0;
    std::string refusal;
};

// Of n x n factors with entries of `entry` bytes, and their row exchanges.
constexpr std::int64_t dense_bytes(std::int64_t n, std::int64_t entry) {
    constexpr std::int64_t pivot = 4;
    return (n * n * entry) + (n * pivot);
}

Ending run(const Model& model, const Settings& settings) {
    CrankNicolson solver(model);
    solver.set_settings(settings);
    solver.initialize();
    try {
        solver.solve();
    } catch (const std::runtime_error& error) {
        return {.temperatures = {}, .factor_bytes = 0, .refusal = error.what()};
    }
    REQUIRE(solver.converged());
    return {.temperatures = models::temperatures(model),
            .factor_bytes = solver.report().memory.factors,
            .refusal = {}};
}

constexpr int side = 8;
constexpr std::int64_t plate_nodes = side * side;

// A coupling whose factors go to FP64 for the rest of the run: FP32 has 7
// digits, and rounds it by a tenth of the plate's other couplings. FP64 still
// solves for the temperatures to 1e-7 K.
constexpr double lost_tie = 1.0e6;

// A radiating plate with two neighbours tied by a coupling of `tie` W/K.
Model make_tied_plate(double tie, bool radiation = true) {
    auto model = models::make_plate(side, radiation);
    *model->conductive_couplings().get_coupling_value_ref(1, 2) = tie;
    return model;
}

#if PYCANHA_USE_MKL

using pycanha::solvers::ResolveContext;
using pycanha::solvers::ResolvedSettings;
using pycanha::solvers::SolverType;
using pycanha::solvers::detail::PardisoSolver;
using SparseMatrix = PardisoSolver::SparseMatrix;

// A coupling between neighbours i and i + 1 that leaves no exact pivot in any
// order of elimination.
double uneven(Eigen::Index i) {
    constexpr Eigen::Index period = 7;
    return 0.3 + (0.137 * static_cast<double>(i % period));
}

// A closed chain of `size` nodes with uneven couplings between neighbours,
// `ground` W/K from the first one to a sink, and `tie` W/K between the second
// and the third unless it is 0.
SparseMatrix chain(Eigen::Index size, double ground, double tie = 0.0) {
    std::vector<Eigen::Triplet<double>> entries;
    Eigen::VectorXd diagonal = Eigen::VectorXd::Zero(size);
    diagonal(0) = ground;
    for (Eigen::Index i = 0; i + 1 < size; ++i) {
        const double coupling = i == 1 && tie != 0.0 ? tie : uneven(i);
        entries.emplace_back(i, i + 1, -coupling);
        entries.emplace_back(i + 1, i, -coupling);
        diagonal(i) += coupling;
        diagonal(i + 1) += coupling;
    }
    for (Eigen::Index i = 0; i < size; ++i) {
        entries.emplace_back(i, i, diagonal(i));
    }
    SparseMatrix matrix(size, size);
    matrix.setFromTriplets(entries.begin(), entries.end());
    matrix.makeCompressed();
    return matrix;
}

ResolvedSettings resolved(const Settings& settings, bool symmetric) {
    return pycanha::solvers::resolve(
        settings, ResolveContext{.solver_type = SolverType::CRANK_NICOLSON,
                                 .has_radiation = !symmetric,
                                 .mkl_available = true,
                                 .accelerate_available = false});
}

// PARDISO as a transient that reuses factors makes it.
std::unique_ptr<PardisoSolver> make_pardiso(const Settings& settings,
                                            bool symmetric = false) {
    auto factorizer = pycanha::solvers::detail::make_factorizer(
        resolved(settings, symmetric), symmetric);
    auto* pardiso = dynamic_cast<PardisoSolver*>(factorizer.release());
    REQUIRE(pardiso != nullptr);
    return std::unique_ptr<PardisoSolver>(pardiso);
}

// The largest error of the solve for a solution that grows along the rows
// from `scale` to twice as much, relative to its largest entry. A matrix of
// one triangle stands for the symmetric one.
double solve_error(PardisoSolver& pardiso, const SparseMatrix& matrix,
                   double scale = 1.0, bool symmetric = false) {
    const Eigen::VectorXd expected =
        Eigen::VectorXd::LinSpaced(matrix.rows(), scale, 2.0 * scale);
    Eigen::VectorXd b = matrix * expected;
    if (symmetric) {
        b = matrix.selfadjointView<Eigen::Upper>() * expected;
    }
    Eigen::VectorXd x(matrix.rows());
    pardiso.solve(matrix, b, x);
    REQUIRE(pardiso.succeeded());
    return (x - expected).lpNorm<Eigen::Infinity>() / (2.0 * scale);
}

// Whether FP32 factors that solve for the matrix's diagonal with `response`
// would be kept.
bool resolved_in_single(const Eigen::MatrixXd& matrix,
                        const Eigen::VectorXd& response) {
    const SparseMatrix sparse = matrix.sparseView();
    return pycanha::solvers::detail::resolved_in_single(
        sparse,
        [&matrix](const Eigen::VectorXd& in, Eigen::VectorXd& out) {
            out = matrix * in;
        },
        [&response](const Eigen::VectorXd& /*in*/, Eigen::VectorXd& out) {
            out = response;
        });
}

// The same, with the exact response.
bool resolved_in_single(const Eigen::MatrixXd& matrix) {
    const Eigen::VectorXd diagonal = matrix.diagonal();
    return resolved_in_single(matrix, matrix.fullPivLu().solve(diagonal));
}

// The network of the plate, as a transient that reuses factors makes it.
class TestedNetwork {
  public:
    TestedNetwork(Backend backend, bool symmetric)
        : _model(make_tied_plate(0.5, /*radiation=*/!symmetric)) {
        auto& couplings = _model->network();
        couplings.synchronize_structure();
        auto& conductive = couplings.conductive_matrices();
        auto& radiative = couplings.radiative_matrices();
        conductive.compress();
        radiative.compress();
        Settings settings = transient(backend, /*reuse_factors=*/true);
        settings.factorization =
            symmetric ? Factorization::CHOLESKY : Factorization::LU;
        _network = pycanha::solvers::detail::make_network(
            resolved(settings, symmetric),
            {.conductive = &conductive.sparse_dd(),
             .conductive_boundary = &conductive.sparse_db(),
             .radiative = &radiative.sparse_dd(),
             .radiative_boundary = &radiative.sparse_db()},
            {.symmetric = symmetric, .radiation = !symmetric});
        REQUIRE(_network->analyze());
        _network->allocate();
        _network->begin_solve();
    }

    // The matrix with every node at `temperature`.
    void linearize(double temperature) {
        constexpr double sigma = 5.670374419e-8;
        const Eigen::VectorXd t =
            Eigen::VectorXd::Constant(plate_nodes, temperature);
        const Eigen::VectorXd t3 = 4.0 * sigma * t.array().cube();
        const Eigen::VectorXd diagonal =
            Eigen::VectorXd::Constant(plate_nodes, 0.1);
        Eigen::VectorXd radiation = Eigen::VectorXd::Zero(plate_nodes);
        _network->linearize(t3, t, diagonal, radiation);
    }

    // The largest error, relative to the solution, of a solve for one that
    // grows along the nodes from `scale` to twice as much; and of a solve for
    // three.
    [[nodiscard]] double error_of_one(double scale = 1.0) {
        const Eigen::VectorXd expected =
            Eigen::VectorXd::LinSpaced(plate_nodes, scale, 2.0 * scale);
        Eigen::VectorXd b(plate_nodes);
        _network->multiply(expected, b);
        Eigen::VectorXd x = Eigen::VectorXd::Zero(plate_nodes);
        REQUIRE(_network->solve(b, x).succeeded);
        return (x - expected).lpNorm<Eigen::Infinity>() / (2.0 * scale);
    }
    [[nodiscard]] double error_of_three(double scale = 1.0) {
        const Eigen::MatrixXd expected =
            Eigen::VectorXd::LinSpaced(plate_nodes, scale, 2.0 * scale) *
            Eigen::RowVector3d(1.0, -0.5, 0.25);
        Eigen::MatrixXd b(plate_nodes, 3);
        _network->multiply(expected, b);
        Eigen::MatrixXd x;
        REQUIRE(_network->solve(b, x));
        return (x - expected).cwiseAbs().maxCoeff() / (2.0 * scale);
    }

    [[nodiscard]] std::int64_t factor_bytes() const {
        return _network->factor_bytes();
    }

  private:
    Model _model;
    std::unique_ptr<pycanha::solvers::detail::LinearizedNetwork> _network;
};

#endif

}  // namespace

// NOLINTBEGIN(readability-function-cognitive-complexity)

TEST_CASE("Solves on FP32 factors are a direct solve's",
          "[solver][reuse][fp32]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
#if PYCANHA_USE_MKL
    Settings settings = transient(Backend::PARDISO, /*reuse_factors=*/true);
    settings.pardiso.level =
        GENERATE(PardisoLevel::ONE_LEVEL, PardisoLevel::TWO_LEVEL);
    const auto pardiso = make_pardiso(settings);
    const SparseMatrix matrix = chain(100, 1.0);
    pardiso->analyze_pattern(matrix);
    pardiso->factorize(matrix);
    REQUIRE(pardiso->succeeded());
    REQUIRE(pardiso->single_precision());
    REQUIRE(solve_error(*pardiso, matrix) < 1e-10);
    REQUIRE(pardiso->single_precision());

    // Several right-hand sides too. One solve on the factors, as a caller
    // that corrects it itself asks for, has FP32's rounding: the factors are
    // in FP32 indeed.
    Eigen::MatrixXd b = matrix * Eigen::MatrixXd::Ones(matrix.rows(), 3);
    Eigen::MatrixXd x;
    pardiso->solve(matrix, b, x);
    REQUIRE((x.array() - 1.0).abs().maxCoeff() < 1e-10);
    pardiso->apply(matrix, b, x);
    const double rounding = (x.array() - 1.0).abs().maxCoeff();
    REQUIRE(rounding > 1e-9);
    REQUIRE(rounding < 1e-2);
#endif
}

TEST_CASE("Solves on the upper triangle's FP32 factors are a direct solve's",
          "[solver][reuse][fp32]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
#if PYCANHA_USE_MKL
    Settings settings = transient(Backend::PARDISO, /*reuse_factors=*/true);
    settings.factorization = Factorization::CHOLESKY;
    const auto pardiso = make_pardiso(settings, /*symmetric=*/true);
    const SparseMatrix upper = chain(100, 1.0).triangularView<Eigen::Upper>();
    pardiso->analyze_pattern(upper);
    pardiso->factorize(upper);
    REQUIRE(pardiso->succeeded());
    REQUIRE(pardiso->single_precision());
    REQUIRE(solve_error(*pardiso, upper, 1.0, /*symmetric=*/true) < 1e-10);
    REQUIRE(pardiso->single_precision());
#endif
}

TEST_CASE("FP32 factors give way to FP64 on a matrix they do not resolve",
          "[solver][reuse][fp32]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
#if PYCANHA_USE_MKL
    Settings settings = transient(Backend::PARDISO, /*reuse_factors=*/true);
    settings.pardiso.level =
        GENERATE(PardisoLevel::ONE_LEVEL, PardisoLevel::TWO_LEVEL);
    const auto pardiso = make_pardiso(settings);
    const SparseMatrix resolves = chain(100, 1.0);
    pardiso->analyze_pattern(resolves);
    pardiso->factorize(resolves);
    REQUIRE(pardiso->single_precision());

    SECTION("a coupling beyond FP32's digits") {
        const SparseMatrix tied = chain(100, 1.0, 1.0e9);
        pardiso->factorize(tied);
        REQUIRE(pardiso->succeeded());
        REQUIRE_FALSE(pardiso->single_precision());
        REQUIRE(solve_error(*pardiso, tied) < 1e-6);
    }
    SECTION("a solution beyond FP32's range, when it is solved for") {
        REQUIRE(solve_error(*pardiso, resolves, 1.0e39) < 1e-10);
        REQUIRE_FALSE(pardiso->single_precision());
        REQUIRE(solve_error(*pardiso, resolves) < 1e-10);
    }
    SECTION("a coupling beyond FP32's range") {
        const SparseMatrix huge = chain(100, 1.0, 1.0e39);
        pardiso->factorize(huge);
        REQUIRE_FALSE(pardiso->single_precision());
    }
    SECTION("a singular one") {
        // Its last pivot is the rounding of FP32, too large for PARDISO to
        // replace it: only FP64 counts it.
        const SparseMatrix floating = chain(100, 0.0);
        pardiso->factorize(floating);
        REQUIRE_FALSE(pardiso->single_precision());
        REQUIRE((!pardiso->succeeded() || pardiso->perturbed_pivots() > 0));
    }
    // The next analysis starts in FP32 again.
    pardiso->analyze_pattern(resolves);
    pardiso->factorize(resolves);
    REQUIRE(pardiso->single_precision());
    REQUIRE(solve_error(*pardiso, resolves) < 1e-10);
#endif
}

TEST_CASE("pardiso.iparm decides the precision of the factors",
          "[solver][reuse][fp32]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
#if PYCANHA_USE_MKL
    const SparseMatrix matrix = chain(100, 1.0);
    const auto in_single = [&matrix](bool reuse, std::map<int, int> iparm) {
        Settings settings = transient(Backend::PARDISO, reuse);
        if (!iparm.empty()) {
            settings.pardiso.iparm = std::move(iparm);
        }
        const auto pardiso = make_pardiso(settings);
        pardiso->analyze_pattern(matrix);
        pardiso->factorize(matrix);
        REQUIRE(solve_error(*pardiso, matrix) < 1e-10);
        return pardiso->single_precision();
    };
    REQUIRE(in_single(true, {}));
    REQUIRE_FALSE(in_single(true, {{27, 0}}));
    // PARDISO's own refinement and iteration work in the factors' precision.
    REQUIRE_FALSE(in_single(true, {{7, 2}}));
    REQUIRE_FALSE(in_single(true, {{3, 61}}));
    REQUIRE_FALSE(in_single(true, {{3, 61}, {27, 1}}));
    // Direct factorizations stay in FP64 unless they are asked for.
    REQUIRE_FALSE(in_single(false, {}));
    REQUIRE(in_single(false, {{27, 1}}));
#endif
}

TEST_CASE("A transient on FP32 factors gives the direct solve's temperatures",
          "[solver][transient][reuse][fp32]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const auto backend = GENERATE(Backend::PARDISO, Backend::LAPACK);
    const double tie = GENERATE(0.5, lost_tie);
    CAPTURE(backend, tie);
    const Ending direct =
        run(make_tied_plate(tie), transient(backend, /*reuse_factors=*/false));
    const Ending reused =
        run(make_tied_plate(tie), transient(backend, /*reuse_factors=*/true));
    REQUIRE(direct.refusal.empty());
    REQUIRE(reused.refusal.empty());
    REQUIRE(models::max_difference(reused.temperatures, direct.temperatures) <
            1e-6);
    if (backend == Backend::LAPACK) {
        REQUIRE(direct.factor_bytes == dense_bytes(plate_nodes, 8));
        REQUIRE(reused.factor_bytes ==
                dense_bytes(plate_nodes, tie == lost_tie ? 8 : 4));
    }
}

TEST_CASE("A linear transient corrects every solve on FP32 factors",
          "[solver][transient][reuse][fp32]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    // The matrix never changes: one factorization, and every solve is on the
    // factors of the matrix itself.
    const auto backend = GENERATE(Backend::PARDISO, Backend::LAPACK);
    const auto factorization =
        GENERATE(Factorization::LU, Factorization::CHOLESKY);
    CAPTURE(backend, factorization);
    const auto temperatures = [&](bool reuse_factors) {
        Settings settings = transient(backend, reuse_factors);
        settings.factorization = factorization;
        return run(models::make_plate(side, /*radiation=*/false), settings)
            .temperatures;
    };
    REQUIRE(models::max_difference(temperatures(true), temperatures(false)) <
            1e-8);
}

TEST_CASE("A dense transient starts in FP32 again when it is initialized",
          "[solver][transient][reuse][dense][fp32]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const Model model = make_tied_plate(lost_tie);
    CrankNicolson solver(model);
    solver.set_settings(transient(Backend::LAPACK, /*reuse_factors=*/true));
    solver.initialize();
    solver.solve();
    REQUIRE(solver.report().memory.factors == dense_bytes(plate_nodes, 8));
    *model->conductive_couplings().get_coupling_value_ref(1, 2) = 0.5;
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    REQUIRE(solver.report().memory.factors == dense_bytes(plate_nodes, 4));
}

TEST_CASE("A transient on FP32 factors refuses a singular network",
          "[solver][transient][reuse][fp32]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    // Ten nodes without capacity that only see each other. Without heat
    // their balance holds at any common temperature: nothing but the factors
    // shows that it is undetermined, and in FP32 their last pivot is rounding.
    const auto backend = GENERATE(Backend::PARDISO, Backend::LAPACK);
    const bool reuse_factors = GENERATE(false, true);
    CAPTURE(backend, reuse_factors);
    const auto model = models::make_plate(side, /*radiation=*/true);
    constexpr int first = 101;
    constexpr int last = 110;
    for (int num = first; num <= last; ++num) {
        Node node(num);
        node.set_T(300.0);
        model->add_node(node);
    }
    for (int num = first; num < last; ++num) {
        model->add_conductive_coupling(num, num + 1,
                                       0.3 + (0.137 * (num - first)));
    }
    Settings settings = transient(backend, reuse_factors);
    settings.capacity_delta = 0.0;
    const Ending ending = run(model, settings);
    INFO(ending.refusal);
    REQUIRE_FALSE(ending.refusal.empty());
}

TEST_CASE("A set of transients shares FP32 factors, or FP64 ones when needed",
          "[solver][transient][fp32]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const auto backend = GENERATE(Backend::PARDISO, Backend::LAPACK);
    const double tie = GENERATE(0.5, lost_tie);
    CAPTURE(backend, tie);
    const Ending direct =
        run(make_tied_plate(tie), transient(backend, /*reuse_factors=*/false));
    const Model first = make_tied_plate(tie);
    const Model second = make_tied_plate(tie);
    CrankNicolsonSet set({first, second});
    Settings settings = transient(backend, /*reuse_factors=*/true);
    set.set_settings(settings);
    set.initialize();
    set.solve();
    for (const Model& model : {first, second}) {
        REQUIRE(models::max_difference(models::temperatures(model),
                                       direct.temperatures) < 1e-6);
    }
}

#if PYCANHA_USE_MKL

TEST_CASE("A network solves on FP32 factors as on FP64 ones",
          "[solver][reuse][fp32]") {
    const auto backend = GENERATE(Backend::PARDISO, Backend::LAPACK);
    const bool symmetric = GENERATE(false, true);
    CAPTURE(backend, symmetric);
    // A solve is exact to 1e-10 of its solution.
    constexpr double exact = 1e-10;
    TestedNetwork network(backend, symmetric);
    network.linearize(250.0);
    REQUIRE(network.error_of_one() < exact);
    REQUIRE(network.error_of_three() < exact);
    const std::int64_t in_single = network.factor_bytes();

    SECTION("a solution beyond FP32's range") {
        constexpr double huge = 1.0e39;
        SECTION("alone") { REQUIRE(network.error_of_one(huge) < exact); }
        SECTION("among several") {
            REQUIRE(network.error_of_three(huge) < exact);
        }
        if (backend == Backend::LAPACK) {
            REQUIRE(network.factor_bytes() > in_single);
        }
        REQUIRE(network.error_of_one() < exact);
        REQUIRE(network.error_of_three() < exact);
    }
    SECTION("factors of an earlier matrix") {
        // The solve on them is for the caller to correct: it neither gives up
        // FP32 nor factorizes.
        if (!symmetric) {
            network.linearize(300.0);
            const double off = network.error_of_three();
            REQUIRE(off > 1e-6);
            REQUIRE(off < 1.0);
            REQUIRE(network.factor_bytes() == in_single);
        }
    }
}

TEST_CASE("Subnormal numbers are zero during one FP32 call only",
          "[solver][fp32]") {
    using pycanha::solvers::detail::FlushSubnormals;
    const unsigned int before = _mm_getcsr();
    const volatile float tiny = 1.0e-30F;
    {
        const FlushSubnormals flush;
        const float below = tiny * 1.0e-10F;
        REQUIRE(below == 0.0F);
    }
    const float below = tiny * 1.0e-10F;
    REQUIRE(below != 0.0F);
    REQUIRE((_mm_getcsr() & 0x8040U) == (before & 0x8040U));
}

TEST_CASE("Only a network matrix far from singular is left to FP32",
          "[solver][fp32]") {
    // Three nodes in a row, held by `ground` W/K at the first one.
    const auto row = [](double ground) {
        return Eigen::MatrixXd{
            {1.0 + ground, -1.0, 0.0}, {-1.0, 3.0, -2.0}, {0.0, -2.0, 2.0}};
    };
    REQUIRE(resolved_in_single(row(1.0)));
    REQUIRE(resolved_in_single(row(1.0e-3)));
    // A response of 6e6 to its diagonal.
    REQUIRE_FALSE(resolved_in_single(row(1.0e-6)));
    // A response that is positive and wrong, one with a negative entry and
    // one that is not a number.
    REQUIRE_FALSE(resolved_in_single(row(1.0), Eigen::Vector3d::Ones()));
    REQUIRE_FALSE(
        resolved_in_single(row(1.0), Eigen::Vector3d(7.0, -1.0, 9.0)));
    REQUIRE_FALSE(resolved_in_single(
        row(1.0),
        Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN())));
    // A negative coupling: a positive response proves nothing.
    REQUIRE_FALSE(resolved_in_single(Eigen::MatrixXd{
        {3.0, 0.5, -1.0}, {0.5, 3.0, -1.0}, {-1.0, -1.0, 3.0}}));
    REQUIRE_FALSE(resolved_in_single(Eigen::MatrixXd{{-1.0, 0.0}, {0.0, 1.0}}));
}

TEST_CASE("A solve is corrected until it is a direct one, or refused",
          "[solver][fp32]") {
    using pycanha::solvers::detail::solve_corrected;
    // The identity, and factors that solve it with a relative error.
    const auto solve = [](double error, Eigen::VectorXd& b,
                          Eigen::VectorXd& x) {
        int solves = 0;
        const bool solved = solve_corrected(
            b, x,
            [](const Eigen::VectorXd& in, Eigen::VectorXd& out) { out = in; },
            [&solves, error](const Eigen::VectorXd& in, Eigen::VectorXd& out) {
                ++solves;
                out = (1.0 + error) * in;
            });
        return solved ? solves : 0;
    };
    Eigen::VectorXd b = Eigen::VectorXd::LinSpaced(10, -1.0, 2.0);
    Eigen::VectorXd x;
    REQUIRE(solve(1e-7, b, x) == 2);
    REQUIRE((x - b).lpNorm<Eigen::Infinity>() < 1e-12);
    REQUIRE(solve(1e-2, b, x) > 2);
    REQUIRE((x - b).lpNorm<Eigen::Infinity>() < 1e-9);
    // Corrections that shrink too slowly.
    REQUIRE(solve(0.5, b, x) == 0);

    Eigen::VectorXd zero = Eigen::VectorXd::Zero(10);
    REQUIRE(solve(1e-7, zero, x) == 1);
    REQUIRE(x.isZero(0.0));
    // As with FP64 factors, a right-hand side that is not finite gives a
    // solution that is not: it says nothing about the factors.
    Eigen::VectorXd broken = b;
    broken(3) = std::numeric_limits<double>::quiet_NaN();
    REQUIRE(solve(1e-7, broken, x) == 1);
    REQUIRE_FALSE(x.allFinite());
}

#endif
// NOLINTEND(readability-function-cognitive-complexity)
