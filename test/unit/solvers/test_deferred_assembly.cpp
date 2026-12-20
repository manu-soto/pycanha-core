// NOLINTBEGIN(readability-function-cognitive-complexity)
#include <Eigen/Core>
#include <Eigen/Sparse>
#include <bit>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <ios>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "solvers/linearized_network.hpp"

// When FGMRES iterates on PARDISO's two-level factors, the sparse network
// writes its matrix only to factorize it or to hand it out: linearize()
// defers it, and the radiation term and the products are computed from the
// couplings. These tests pin that the deferred results are those of the
// written matrix bit for bit, and that an iteration on old factors writes no
// matrix.

namespace {

using pycanha::Index;
using pycanha::solvers::Backend;
using pycanha::solvers::PardisoLevel;
using pycanha::solvers::PardisoOrdering;
using pycanha::solvers::ResolvedSettings;
using pycanha::solvers::Storage;
using pycanha::solvers::detail::LinearizedNetwork;
using pycanha::solvers::detail::make_network;
using pycanha::solvers::detail::NetworkCouplings;
using pycanha::solvers::detail::SparseMatrix;

constexpr double sigma = 5.670374419e-8;
// Enough nodes for the rows to be split among threads (every pair
// exchanges), and too few for that.
constexpr Index threaded_nodes = 420;
constexpr Index serial_nodes = 40;

// A chain of conductive couplings, radiation between every pair of nodes and
// to one boundary node, and, when asked, one-way couplings two nodes down
// the chain and from the boundary node into node 3.
struct Enclosure {
    SparseMatrix conductive;
    SparseMatrix conductive_boundary;
    SparseMatrix radiative;
    SparseMatrix radiative_boundary;
    SparseMatrix one_way;
    SparseMatrix one_way_boundary;
    bool with_one_way = false;

    [[nodiscard]] NetworkCouplings couplings() const {
        return {.conductive = &conductive,
                .conductive_boundary = &conductive_boundary,
                .radiative = &radiative,
                .radiative_boundary = &radiative_boundary,
                .one_way = with_one_way ? &one_way : nullptr,
                .one_way_boundary = with_one_way ? &one_way_boundary : nullptr};
    }
};

double exchange(Index first, Index second) {
    return 1e-4 *
           (1.0 + static_cast<double>(((first * 7) + (second * 3)) % 11));
}

Enclosure enclosure(Index nodes, bool with_one_way) {
    using Triplet = Eigen::Triplet<double>;
    std::vector<Triplet> conductive;
    std::vector<Triplet> radiative;
    std::vector<Triplet> to_space;
    std::vector<Triplet> one_way;
    for (Index i = 0; i < nodes; ++i) {
        if (i + 1 < nodes) {
            conductive.emplace_back(i, i + 1,
                                    0.5 + (1e-3 * static_cast<double>(i)));
        }
        for (Index j = i + 1; j < nodes; ++j) {
            radiative.emplace_back(i, j, exchange(i, j));
        }
        to_space.emplace_back(i, 0, 0.01 + (1e-5 * static_cast<double>(i)));
        if (i % 5 == 0 && i + 2 < nodes) {
            one_way.emplace_back(i + 2, i,
                                 0.3 + (1e-3 * static_cast<double>(i)));
        }
    }
    Enclosure out;
    out.with_one_way = with_one_way;
    out.conductive.resize(nodes, nodes);
    out.conductive.setFromTriplets(conductive.begin(), conductive.end());
    out.conductive_boundary.resize(nodes, 1);
    out.conductive_boundary.insert(0, 0) = 2.0;
    out.conductive_boundary.makeCompressed();
    out.radiative.resize(nodes, nodes);
    out.radiative.setFromTriplets(radiative.begin(), radiative.end());
    out.radiative_boundary.resize(nodes, 1);
    out.radiative_boundary.setFromTriplets(to_space.begin(), to_space.end());
    out.one_way.resize(nodes, nodes);
    out.one_way.setFromTriplets(one_way.begin(), one_way.end());
    out.one_way_boundary.resize(nodes, 1);
    out.one_way_boundary.insert(3, 0) = 0.2;
    out.one_way_boundary.makeCompressed();
    return out;
}

// FGMRES on PARDISO's two-level factors without iterative refinement
// (iparm[7] = 0), which defers the matrix; or Eigen's sparse LU, which
// writes it at every linearisation.
ResolvedSettings settings(bool deferred, int threads) {
    ResolvedSettings out;
    out.storage = Storage::SPARSE;
    out.threads = threads;
    if (deferred) {
        out.backend = Backend::PARDISO;
        out.pardiso.level = PardisoLevel::TWO_LEVEL;
        out.pardiso.ordering = PardisoOrdering::NESTED_DISSECTION;
        out.reuse_factors = true;
        out.reuse_tolerance = 1e-10;
        out.pardiso.iparm = std::map<int, int>{{7, 0}};
    } else {
        out.backend = Backend::EIGEN;
    }
    return out;
}

std::unique_ptr<LinearizedNetwork> network(const Enclosure& model,
                                           bool deferred, int threads,
                                           bool fixed) {
    const ResolvedSettings resolved = settings(deferred, threads);
    auto out = make_network(resolved, model.couplings(),
                            {.symmetric = false,
                             .radiation = true,
                             .one_way = model.with_one_way,
                             .skip_unchanged = false,
                             .keep_matrix = true,
                             .fixed_couplings = fixed});
    out->apply_live_settings(resolved);
    REQUIRE(out->analyze());
    out->begin_solve();
    return out;
}

Eigen::VectorXd temperatures(Index nodes, double base) {
    Eigen::VectorXd t(nodes);
    for (Index i = 0; i < nodes; ++i) {
        t[i] = base + (3.0 * static_cast<double>(i % 37));
    }
    return t;
}

Eigen::VectorXd cubes(const Eigen::VectorXd& t) {
    return (4.0 * sigma) * t.array().cube();
}

Eigen::VectorXd capacities(Index nodes) {
    return Eigen::VectorXd::LinSpaced(nodes, 0.1, 0.5);
}

Eigen::VectorXd probe(Index nodes) {
    Eigen::VectorXd x(nodes);
    for (Index i = 0; i < nodes; ++i) {
        x[i] = (static_cast<double>(i % 5) - 2.0) +
               (1.0 / static_cast<double>(i + 1));
    }
    return x;
}

template <typename Lhs, typename Rhs>
bool same_bits(const Eigen::DenseBase<Lhs>& lhs,
               const Eigen::DenseBase<Rhs>& rhs) {
    if (lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols()) {
        return false;
    }
    for (Index col = 0; col < lhs.cols(); ++col) {
        for (Index row = 0; row < lhs.rows(); ++row) {
            if (std::bit_cast<std::uint64_t>(lhs(row, col)) !=
                std::bit_cast<std::uint64_t>(rhs(row, col))) {
                return false;
            }
        }
    }
    return true;
}

bool same_values(const SparseMatrix& lhs, const SparseMatrix& rhs) {
    if (lhs.nonZeros() != rhs.nonZeros()) {
        return false;
    }
    const Eigen::Map<const Eigen::VectorXd> left(lhs.valuePtr(),
                                                 lhs.nonZeros());
    const Eigen::Map<const Eigen::VectorXd> right(rhs.valuePtr(),
                                                  rhs.nonZeros());
    return same_bits(left, right);
}

// What a network gives after a linearisation at t, before its matrix is
// read: the radiation term and two products.
struct Deferred {
    Eigen::VectorXd radiation;
    Eigen::VectorXd at_t;
    Eigen::VectorXd at_probe;
};

Deferred linearize(LinearizedNetwork& net, const Eigen::VectorXd& t) {
    Deferred out;
    out.radiation = Eigen::VectorXd::Zero(t.size());
    net.linearize(cubes(t), t, capacities(t.size()), out.radiation);
    net.multiply(t, out.at_t);
    net.multiply(probe(t.size()), out.at_probe);
    return out;
}

bool same_bits(const Deferred& lhs, const Deferred& rhs) {
    return same_bits(lhs.radiation, rhs.radiation) &&
           same_bits(lhs.at_t, rhs.at_t) &&
           same_bits(lhs.at_probe, rhs.at_probe);
}

// The product of `matrix` with x, each row summed as Eigen 5's sparse
// product sums it: two running sums over alternate entries.
Eigen::VectorXd two_sum_product(const SparseMatrix& matrix,
                                const Eigen::VectorXd& x) {
    Eigen::VectorXd y(matrix.rows());
    for (Index row = 0; row < matrix.rows(); ++row) {
        double first = 0.0;
        double second = 0.0;
        bool odd = false;
        for (SparseMatrix::InnerIterator it(matrix, row); it; ++it) {
            (odd ? second : first) += it.value() * x[it.col()];
            odd = !odd;
        }
        y[row] = first + second;
    }
    return y;
}

// "none", or the first entry where the two differ, both in hexadecimal.
std::string first_difference(const Eigen::VectorXd& lhs,
                             const Eigen::VectorXd& rhs) {
    for (Index i = 0; i < lhs.size(); ++i) {
        if (std::bit_cast<std::uint64_t>(lhs[i]) !=
            std::bit_cast<std::uint64_t>(rhs[i])) {
            std::ostringstream out;
            out << std::hexfloat << "entry " << i << ": " << lhs[i] << " vs "
                << rhs[i];
            return out.str();
        }
    }
    return "none";
}

// Two linearisations of a deferring network against a writing one: the
// deferred results, then the written matrix, bit for bit, and no write
// before the matrix is read.
void check_against_written(const Enclosure& model, int threads, bool fixed) {
    const Index nodes = model.radiative.rows();
    auto deferring = network(model, /*deferred=*/true, threads, fixed);
    auto writing = network(model, /*deferred=*/false, threads, fixed);
    for (const double base : {200.0, 260.0}) {
        const Eigen::VectorXd t = temperatures(nodes, base);
        const std::int64_t writes = deferring->matrix_writes();
        const Deferred deferred = linearize(*deferring, t);
        const Deferred written = linearize(*writing, t);
        REQUIRE(deferring->matrix_writes() == writes);
        INFO("radiation: " << first_difference(deferred.radiation,
                                               written.radiation));
        INFO("A t: " << first_difference(deferred.at_t, written.at_t));
        INFO("A probe: " << first_difference(deferred.at_probe,
                                             written.at_probe));
        INFO("written A probe against two sums: " << first_difference(
                 written.at_probe,
                 two_sum_product(*writing->sparse_matrix(), probe(nodes))));
        REQUIRE(same_bits(deferred, written));
        REQUIRE(same_values(*deferring->sparse_matrix(),
                            *writing->sparse_matrix()));
        REQUIRE(deferring->matrix_writes() == writes + 1);
    }
}

}  // namespace

TEST_CASE("A deferred matrix multiplies and is written as the assembled one",
          "[solvers][deferred]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    for (const bool fixed : {false, true}) {
        for (const bool with_one_way : {false, true}) {
            CAPTURE(fixed, with_one_way);
            for (const Index nodes : {serial_nodes, threaded_nodes}) {
                CAPTURE(nodes);
                const Enclosure model = enclosure(nodes, with_one_way);
                check_against_written(model, 1, fixed);
                check_against_written(model, 4, fixed);
            }
        }
    }
}

TEST_CASE("PARDISO's iterative refinement keeps the matrix written",
          "[solvers][deferred][reuse]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    // A refinement reads the matrix of the solve phase: with it the matrix
    // is written at every linearisation, as before.
    const Enclosure model = enclosure(serial_nodes, /*with_one_way=*/false);
    ResolvedSettings refined = settings(/*deferred=*/true, 1);
    refined.pardiso.iparm = std::map<int, int>{{7, 2}};
    auto net = make_network(refined, model.couplings(),
                            {.symmetric = false,
                             .radiation = true,
                             .skip_unchanged = false,
                             .keep_matrix = true});
    net->apply_live_settings(refined);
    REQUIRE(net->analyze());
    net->begin_solve();
    for (const double base : {200.0, 260.0}) {
        const Eigen::VectorXd t = temperatures(serial_nodes, base);
        Eigen::VectorXd radiation = Eigen::VectorXd::Zero(serial_nodes);
        const std::int64_t writes = net->matrix_writes();
        net->linearize(cubes(t), t, capacities(serial_nodes), radiation);
        REQUIRE(net->matrix_writes() == writes + 1);
    }
}

TEST_CASE("An iteration on old factors writes no matrix",
          "[solvers][deferred][reuse]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("MKL not built");
    }
    const Enclosure model = enclosure(threaded_nodes, /*with_one_way=*/true);
    auto net = network(model, /*deferred=*/true, 0, /*fixed=*/false);
    auto reference = network(model, /*deferred=*/false, 0, /*fixed=*/false);
    const Eigen::VectorXd rhs = probe(threaded_nodes);

    // The first solve factorizes the matrix, which it writes once.
    Eigen::VectorXd radiation = Eigen::VectorXd::Zero(threaded_nodes);
    const Eigen::VectorXd first = temperatures(threaded_nodes, 200.0);
    net->linearize(cubes(first), first, capacities(threaded_nodes), radiation);
    Eigen::VectorXd b = rhs;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(threaded_nodes);
    auto outcome = net->solve(b, x);
    REQUIRE(outcome.succeeded);
    REQUIRE(outcome.factorized);
    REQUIRE(net->matrix_writes() == 1);

    // Close temperatures: FGMRES on the first factors, without a write.
    const Eigen::VectorXd second = first.array() + 0.5;
    net->linearize(cubes(second), second, capacities(threaded_nodes),
                   radiation);
    Eigen::VectorXd product;
    net->multiply(second, product);
    b = rhs;
    x.setZero();
    outcome = net->solve(b, x);
    REQUIRE(outcome.succeeded);
    REQUIRE(outcome.iterated);
    REQUIRE_FALSE(outcome.factorized);
    REQUIRE(net->matrix_writes() == 1);

    // The solution of the second matrix, as a direct solve gives it.
    Eigen::VectorXd reference_radiation = Eigen::VectorXd::Zero(threaded_nodes);
    reference->linearize(cubes(second), second, capacities(threaded_nodes),
                         reference_radiation);
    Eigen::VectorXd reference_b = rhs;
    Eigen::VectorXd expected = Eigen::VectorXd::Zero(threaded_nodes);
    REQUIRE(reference->solve(reference_b, expected).succeeded);
    REQUIRE((x - expected).cwiseAbs().maxCoeff() <=
            1e-8 * expected.cwiseAbs().maxCoeff());

    // New factors are computed from the matrix, written for them.
    net->discard_factors();
    b = rhs;
    x.setZero();
    outcome = net->solve(b, x);
    REQUIRE(outcome.succeeded);
    REQUIRE(outcome.factorized);
    REQUIRE(net->matrix_writes() == 2);
    REQUIRE(same_values(*net->sparse_matrix(), *reference->sparse_matrix()));
    REQUIRE(net->matrix_writes() == 2);
}
// NOLINTEND(readability-function-cognitive-complexity)
