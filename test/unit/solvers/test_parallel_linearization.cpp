// NOLINTBEGIN(readability-function-cognitive-complexity)
#include <Eigen/Core>
#include <Eigen/Sparse>
#include <bit>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstdint>
#include <memory>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/utils/thread_pool.hpp"
#include "pycanha-core/utils/threads.hpp"
#include "solver_test_models.hpp"
#include "solvers/linearized_network.hpp"

// The sparse network splits the Newton linearisation of the radiation and
// its products with the matrix among the solver's threads. These tests pin
// that it does, that the values are those of one thread bit for bit, and
// that they are the linearisation LinearizedNetwork describes.

namespace {

using pycanha::Index;
using pycanha::solvers::Backend;
using pycanha::solvers::ResolvedSettings;
using pycanha::solvers::Settings;
using pycanha::solvers::Storage;
using pycanha::solvers::detail::LinearizedNetwork;
using pycanha::solvers::detail::make_network;
using pycanha::solvers::detail::NetworkCouplings;
using pycanha::solvers::detail::SparseMatrix;
using pycanha::solvers::transient::CrankNicolson;
namespace models = pycanha::test_models;

constexpr double sigma = 5.670374419e-8;
// Nodes enough for the assembly to split the rows: every pair exchanges,
// so the matrix stores nodes^2 entries.
constexpr Index threaded_nodes = 420;
// Too few for that: the work stays on the calling thread.
constexpr Index serial_nodes = 40;

// A chain of conductive couplings, radiation between every pair of nodes
// and from each node to one boundary node, to which node 0 also conducts.
struct Enclosure {
    SparseMatrix conductive;
    SparseMatrix conductive_boundary;
    SparseMatrix radiative;
    SparseMatrix radiative_boundary;

    [[nodiscard]] NetworkCouplings couplings() const {
        return {.conductive = &conductive,
                .conductive_boundary = &conductive_boundary,
                .radiative = &radiative,
                .radiative_boundary = &radiative_boundary};
    }
};

double exchange(Index first, Index second) {
    return 1e-4 *
           (1.0 + static_cast<double>(((first * 7) + (second * 3)) % 11));
}

Enclosure enclosure(Index nodes) {
    using Triplet = Eigen::Triplet<double>;
    std::vector<Triplet> conductive;
    std::vector<Triplet> radiative;
    std::vector<Triplet> to_space;
    for (Index i = 0; i < nodes; ++i) {
        if (i + 1 < nodes) {
            conductive.emplace_back(i, i + 1,
                                    0.5 + (1e-3 * static_cast<double>(i)));
        }
        for (Index j = i + 1; j < nodes; ++j) {
            radiative.emplace_back(i, j, exchange(i, j));
        }
        to_space.emplace_back(i, 0, 0.01 + (1e-5 * static_cast<double>(i)));
    }
    Enclosure out;
    out.conductive.resize(nodes, nodes);
    out.conductive.setFromTriplets(conductive.begin(), conductive.end());
    out.conductive_boundary.resize(nodes, 1);
    out.conductive_boundary.insert(0, 0) = 2.0;
    out.conductive_boundary.makeCompressed();
    out.radiative.resize(nodes, nodes);
    out.radiative.setFromTriplets(radiative.begin(), radiative.end());
    out.radiative_boundary.resize(nodes, 1);
    out.radiative_boundary.setFromTriplets(to_space.begin(), to_space.end());
    return out;
}

std::unique_ptr<LinearizedNetwork> network(const Enclosure& model, int threads,
                                           bool fixed,
                                           Storage storage = Storage::SPARSE) {
    ResolvedSettings settings;
    settings.storage = storage;
    settings.backend = Backend::EIGEN;
    settings.threads = threads;
    auto out = make_network(settings, model.couplings(),
                            {.symmetric = false,
                             .radiation = true,
                             .skip_unchanged = false,
                             .keep_matrix = true,
                             .fixed_couplings = fixed});
    out->apply_live_settings(settings);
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

// Three columns to multiply the matrix with.
Eigen::MatrixXd probes(Index nodes) {
    Eigen::MatrixXd x(nodes, 3);
    for (Index i = 0; i < nodes; ++i) {
        x(i, 0) = 1.0;
        x(i, 1) = static_cast<double>(i % 5) - 2.0;
        x(i, 2) = 1.0 / static_cast<double>(i + 1);
    }
    return x;
}

// What the network gives after one linearisation.
struct Linearized {
    Eigen::VectorXd radiation;
    Eigen::VectorXd product;
    Eigen::MatrixXd products;
};

Linearized linearize(LinearizedNetwork& net, const Eigen::VectorXd& t) {
    Linearized out;
    // Sized, as the solvers pass it.
    out.radiation = Eigen::VectorXd::Zero(t.size());
    net.linearize(cubes(t), t, capacities(t.size()), out.radiation);
    net.multiply(t, out.product);
    net.multiply(probes(t.size()), out.products);
    return out;
}

// Two linearisations: the second at other temperatures, which the fixed
// assembly writes from its kept constants.
std::vector<Linearized> two_linearizations(const Enclosure& model, int threads,
                                           bool fixed, Storage storage) {
    const Index nodes = model.radiative.rows();
    auto net = network(model, threads, fixed, storage);
    std::vector<Linearized> out;
    out.push_back(linearize(*net, temperatures(nodes, 200.0)));
    out.push_back(linearize(*net, temperatures(nodes, 260.0)));
    return out;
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

bool same_bits(const Linearized& lhs, const Linearized& rhs) {
    return same_bits(lhs.radiation, rhs.radiation) &&
           same_bits(lhs.product, rhs.product) &&
           same_bits(lhs.products, rhs.products);
}

// A + D of LinearizedNetwork, written out densely from the couplings.
Eigen::MatrixXd dense_matrix(const Enclosure& model, const Eigen::VectorXd& t,
                             const Eigen::VectorXd& diagonal) {
    const Index nodes = t.size();
    const Eigen::VectorXd t3 = cubes(t);
    const Eigen::MatrixXd gl =
        SparseMatrix(model.conductive.selfadjointView<Eigen::Upper>())
            .toDense();
    const Eigen::MatrixXd gr =
        SparseMatrix(model.radiative.selfadjointView<Eigen::Upper>()).toDense();
    const Eigen::VectorXd gl_boundary =
        model.conductive_boundary.toDense().rowwise().sum();
    const Eigen::VectorXd gr_boundary =
        model.radiative_boundary.toDense().rowwise().sum();
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(nodes, nodes);
    for (Index i = 0; i < nodes; ++i) {
        for (Index j = 0; j < nodes; ++j) {
            if (i != j) {
                a(i, j) = -(gl(i, j) + (gr(i, j) * t3[j]));
            }
        }
        a(i, i) = gl.row(i).sum() + gl_boundary[i] +
                  ((gr.row(i).sum() + gr_boundary[i]) * t3[i]) + diagonal[i];
    }
    return a;
}

bool close(const Eigen::MatrixXd& value, const Eigen::MatrixXd& expected) {
    const double scale = expected.cwiseAbs().maxCoeff();
    return (value - expected).cwiseAbs().maxCoeff() <= 1e-12 * scale;
}

}  // namespace

TEST_CASE("The sparse linearization runs on the solver's threads",
          "[solvers][threads]") {
    // Dense storage keeps its matrix sparse too, until it factorizes it.
    const auto storage = GENERATE(Storage::SPARSE, Storage::DENSE);
    CAPTURE(pycanha::solvers::to_string(storage));
    auto& pool = pycanha::detail::ThreadPool::shared();
    const auto model = enclosure(threaded_nodes);
    const Eigen::VectorXd t = temperatures(threaded_nodes, 200.0);
    for (const bool fixed : {false, true}) {
        CAPTURE(fixed);
        auto serial = network(model, 1, fixed, storage);
        const auto before = pool.jobs();
        static_cast<void>(linearize(*serial, t));
        REQUIRE(pool.jobs() == before);

        auto threaded = network(model, 4, fixed, storage);
        Eigen::VectorXd radiation = Eigen::VectorXd::Zero(threaded_nodes);
        const auto start = pool.jobs();
        threaded->linearize(cubes(t), t, capacities(threaded_nodes), radiation);
        const auto linearized = pool.jobs();
        REQUIRE(linearized > start);
        Eigen::VectorXd product;
        threaded->multiply(t, product);
        REQUIRE(pool.jobs() > linearized);
    }
}

TEST_CASE("A small sparse network is linearized on the calling thread",
          "[solvers][threads]") {
    auto& pool = pycanha::detail::ThreadPool::shared();
    const auto model = enclosure(serial_nodes);
    auto net = network(model, 4, /*fixed=*/false);
    const auto before = pool.jobs();
    static_cast<void>(linearize(*net, temperatures(serial_nodes, 200.0)));
    REQUIRE(pool.jobs() == before);
}

TEST_CASE("The sparse linearization gives the same bits on any thread count",
          "[solvers][threads]") {
    const auto storage = GENERATE(Storage::SPARSE, Storage::DENSE);
    CAPTURE(pycanha::solvers::to_string(storage));
    const auto model = enclosure(threaded_nodes);
    for (const bool fixed : {false, true}) {
        CAPTURE(fixed);
        const auto reference = two_linearizations(model, 1, fixed, storage);
        for (const int threads : {2, 3, 4, 7}) {
            CAPTURE(threads);
            const auto threaded =
                two_linearizations(model, threads, fixed, storage);
            REQUIRE(same_bits(threaded[0], reference[0]));
            REQUIRE(same_bits(threaded[1], reference[1]));
        }
    }
}

TEST_CASE("The threaded sparse linearization is the Newton linearization",
          "[solvers][threads]") {
    const auto model = enclosure(threaded_nodes);
    const Eigen::VectorXd t = temperatures(threaded_nodes, 230.0);
    const Eigen::MatrixXd a =
        dense_matrix(model, t, capacities(threaded_nodes));
    // 0.75 A_rad t: the radiative part of A alone.
    Enclosure radiation_only = model;
    radiation_only.conductive.setZero();
    radiation_only.conductive_boundary.setZero();
    const Eigen::VectorXd expected_radiation =
        0.75 * (dense_matrix(radiation_only, t,
                             Eigen::VectorXd::Zero(threaded_nodes)) *
                t);
    for (const bool fixed : {false, true}) {
        CAPTURE(fixed);
        auto net = network(model, 4, fixed);
        const auto linearized = linearize(*net, t);
        REQUIRE(close(linearized.radiation, expected_radiation));
        REQUIRE(close(linearized.product, a * t));
        REQUIRE(close(linearized.products, a * probes(threaded_nodes)));
    }
}

TEST_CASE("A radiative transient ends at the same bits on one and four threads",
          "[solvers][threads]") {
    constexpr int nodes = 380;
    constexpr int space = 1000;
    auto model =
        std::make_shared<pycanha::ThermalMathematicalModel>("enclosure");
    for (int num = 1; num <= nodes; ++num) {
        pycanha::Node node(num);
        node.set_T(250.0);
        node.set_C(50.0 + static_cast<double>(num));
        model->add_node(node);
    }
    pycanha::Node sink(space);
    sink.set_type(pycanha::BOUNDARY_NODE);
    sink.set_T(3.0);
    model->add_node(sink);
    for (int first = 1; first <= nodes; ++first) {
        model->nodes().set_qi(first, 0.5);
        if (first < nodes) {
            model->add_conductive_coupling(first, first + 1, 0.5);
        }
        for (int second = first + 1; second <= nodes; ++second) {
            model->add_radiative_coupling(first, second,
                                          exchange(first, second));
        }
        model->add_radiative_coupling(first, space, 0.01);
    }

    // The `threads` setting only applies to the MKL backends, whose
    // factorizations may round differently on another thread count: the
    // serial Eigen factorization with the global solver threads leaves the
    // assembly the only part the thread count reaches.
    auto& pool = pycanha::detail::ThreadPool::shared();
    std::vector<Eigen::VectorXd> ends;
    for (const int threads : {1, 4}) {
        pycanha::set_solver_threads(threads);
        models::reset_temperatures(model, 250.0);
        Settings settings;
        settings.storage = Storage::SPARSE;
        settings.backend = Backend::EIGEN;
        settings.max_iterations = 20;
        settings.tolerance = 1e-8;
        CrankNicolson solver(model);
        solver.set_settings(settings);
        solver.set_simulation_time(0.0, 30.0, 10.0, 0.0);
        solver.initialize();
        const auto before = pool.jobs();
        solver.solve();
        const bool threaded = pool.jobs() > before;
        pycanha::set_solver_threads(0);
        REQUIRE(threaded == (threads > 1));
        ends.push_back(models::temperatures(model));
    }
    REQUIRE(same_bits(ends[1], ends[0]));
}
// NOLINTEND(readability-function-cognitive-complexity)
