// NOLINTBEGIN(readability-function-cognitive-complexity)
#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/radiative/aggregate.hpp"
#include "pycanha-core/radiative/gebhart.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "radiative/gebhart_condensed.hpp"
#include "radiative/retracer_network.hpp"

namespace {

namespace rad = pycanha::radiative;
using pycanha::Index;
using Triplet = Eigen::Triplet<double, rad::SparseIndex>;

// A synthetic enclosure: symmetric arrivals K = A E between faces, the
// escape of each face split over the three buckets, and the paths
// P = A c E c in the layout of an exchange result.
struct Enclosure {
    Eigen::VectorXd area;
    Eigen::VectorXd capture;
    Eigen::VectorXd emissivity;
    Eigen::MatrixXd arrivals;  // K
    Eigen::MatrixXd escape;    // faces x 3
    std::vector<Index> node;
    std::vector<std::uint8_t> variable;
    rad::SparseMatrix paths;
    Index num_nodes = 0;
};

struct Shape {
    int faces = 0;
    int nodes = 0;
    double variable_share = 0.0;
    double no_node_share = 0.0;
    double specular_share = 0.0;
    unsigned seed = 1;
};

Enclosure make_enclosure(const Shape& shape) {
    std::mt19937 rng(shape.seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const int n = shape.faces;
    Enclosure e;
    e.area.resize(n);
    e.capture.resize(n);
    e.emissivity.resize(n);
    e.node.resize(static_cast<std::size_t>(n));
    e.variable.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto f = static_cast<std::size_t>(i);
        e.area(i) = 0.1 + uniform(rng);
        const bool specular = uniform(rng) < shape.specular_share;
        e.capture(i) = specular ? 1.0 - (0.6 * uniform(rng)) : 1.0;
        if (uniform(rng) < 0.03) {
            e.capture(i) = 0.0;  // a perfect mirror, or an inactive face
        }
        e.emissivity(i) = e.capture(i) * (0.05 + (0.9 * uniform(rng)));
        e.node[f] = uniform(rng) < shape.no_node_share
                        ? -1
                        : static_cast<Index>(i % shape.nodes);
        e.variable[f] = uniform(rng) < shape.variable_share ? 1 : 0;
    }
    e.arrivals = Eigen::MatrixXd::Zero(n, n);
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            if (uniform(rng) < 0.3 && e.capture(i) > 0.0 &&
                e.capture(j) > 0.0) {
                e.arrivals(i, j) = uniform(rng);
                e.arrivals(j, i) = e.arrivals(i, j);
            }
        }
    }
    // Scale so that every face sends at most 93 % of its emission to the
    // others: the rest escapes.
    const Eigen::VectorXd sent = (e.arrivals * e.capture).cwiseQuotient(e.area);
    e.arrivals *= 0.93 / sent.maxCoeff();
    e.escape = Eigen::MatrixXd::Zero(n, 3);
    const Eigen::VectorXd reached =
        (e.arrivals * e.capture).cwiseQuotient(e.area);
    for (int i = 0; i < n; ++i) {
        if (e.capture(i) > 0.0) {
            const double rest = 1.0 - reached(i);
            e.escape.row(i) << 0.7 * rest, 0.2 * rest, 0.1 * rest;
        }
    }
    std::vector<Triplet> triplets;
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            if (e.arrivals(i, j) != 0.0) {
                triplets.emplace_back(
                    i, j, e.capture(i) * e.capture(j) * e.arrivals(i, j));
            }
        }
        for (int b = 0; b < 3; ++b) {
            if (e.escape(i, b) != 0.0) {
                triplets.emplace_back(
                    i, n + b, e.area(i) * e.capture(i) * e.escape(i, b));
            }
        }
    }
    e.paths.resize(n, n + rad::num_virtual_columns);
    e.paths.setFromTriplets(triplets.begin(), triplets.end());
    e.num_nodes = shape.nodes + 1;  // the last one is the space node
    return e;
}

// GR = diag(A eps) (I - E diag(c - eps))^-1 [E diag(eps) | escape],
// summed over the faces of each node: the dense solve the condensed one
// must reproduce.
struct Reference {
    Eigen::MatrixXd couplings;  // nodes x nodes, both triangles
    Eigen::VectorXd space;
    double inactive = 0.0;
    double lost = 0.0;
};

Reference dense_reference(const Enclosure& e) {
    const auto n = e.area.size();
    const Eigen::MatrixXd arrival_share =
        e.area.cwiseInverse().asDiagonal() * e.arrivals;
    const Eigen::VectorXd diffuse = e.capture - e.emissivity;
    const Eigen::MatrixXd system =
        Eigen::MatrixXd::Identity(n, n) - arrival_share * diffuse.asDiagonal();
    const auto lu = system.partialPivLu();
    const Eigen::MatrixXd absorbed =
        lu.solve(Eigen::MatrixXd(arrival_share * e.emissivity.asDiagonal()));
    const Eigen::MatrixXd escaped = lu.solve(e.escape);
    Reference ref;
    ref.couplings = Eigen::MatrixXd::Zero(e.num_nodes, e.num_nodes);
    ref.space = Eigen::VectorXd::Zero(e.num_nodes);
    for (Index i = 0; i < n; ++i) {
        const Index node = e.node[static_cast<std::size_t>(i)];
        if (node < 0 || e.capture(i) == 0.0) {
            continue;
        }
        const double emitted = e.area(i) * e.emissivity(i);
        for (Index j = 0; j < n; ++j) {
            const Index other = e.node[static_cast<std::size_t>(j)];
            if (other >= 0 && e.capture(j) > 0.0) {
                ref.couplings(node, other) += emitted * absorbed(i, j);
            }
        }
        ref.space(node) += emitted * escaped(i, 0);
        ref.inactive += emitted * escaped(i, 1);
        ref.lost += emitted * escaped(i, 2);
    }
    return ref;
}

rad::detail::GebhartInput input_of(const Enclosure& e,
                                   std::span<const double> capture,
                                   std::span<const double> area,
                                   std::span<const double> emissivity) {
    return rad::detail::GebhartInput{.paths = &e.paths,
                                     .capture = capture,
                                     .area = area,
                                     .face_node = e.node,
                                     .variable = e.variable,
                                     .emissivity = emissivity,
                                     .num_nodes = e.num_nodes,
                                     .space_index = e.num_nodes - 1};
}

// The emissivities of `faces` in `e`, in that order.
std::vector<double> emissivities_of(const Enclosure& e,
                                    std::span<const Index> faces) {
    std::vector<double> emissivity(faces.size());
    std::ranges::transform(faces, emissivity.begin(),
                           [&e](Index face) { return e.emissivity(face); });
    return emissivity;
}

std::vector<double> as_vector(const Eigen::VectorXd& values) {
    return {values.begin(), values.end()};
}

// The largest difference between condensed and dense, relative to the
// largest coupling.
double compare(const rad::detail::NodeCouplings& got, const Reference& ref) {
    const Eigen::MatrixXd dense(got.couplings);
    const Index space = dense.rows() - 1;
    double difference = 0.0;
    double scale = 0.0;
    for (Index m = 0; m < space; ++m) {
        for (Index n = m + 1; n < space; ++n) {
            const double expected =
                0.5 * (ref.couplings(m, n) + ref.couplings(n, m));
            difference = std::max(difference, std::abs(dense(m, n) - expected));
            scale = std::max(scale, expected);
        }
        difference =
            std::max(difference, std::abs(dense(m, space) - ref.space(m)));
    }
    difference =
        std::max(difference, std::abs(got.space_total - ref.space.sum()));
    difference =
        std::max(difference, std::abs(got.inactive_total - ref.inactive));
    difference = std::max(difference, std::abs(got.lost_total - ref.lost));
    return difference / scale;
}

}  // namespace

TEST_CASE("The condensed Gebhart recompute equals the dense solve",
          "[radiative][gebhart][recompute]") {
    const std::vector<Shape> shapes{
        {.faces = 40, .nodes = 15, .seed = 1},
        {.faces = 40, .nodes = 15, .variable_share = 1.0, .seed = 2},
        {.faces = 40, .nodes = 15, .variable_share = 0.3, .seed = 3},
        {.faces = 60,
         .nodes = 20,
         .variable_share = 0.3,
         .no_node_share = 0.1,
         .specular_share = 0.3,
         .seed = 4},
        {.faces = 80,
         .nodes = 80,
         .variable_share = 0.5,
         .no_node_share = 0.1,
         .specular_share = 0.5,
         .seed = 5},
        {.faces = 80,
         .nodes = 7,
         .variable_share = 0.2,
         .no_node_share = 0.2,
         .specular_share = 0.5,
         .seed = 6},
        {.faces = 120,
         .nodes = 50,
         .variable_share = 0.9,
         .specular_share = 0.2,
         .seed = 7},
        // A node per face, every face variable: solved through the inverse,
        // over more than one of its blocks.
        {.faces = 260,
         .nodes = 260,
         .variable_share = 1.0,
         .specular_share = 0.2,
         .seed = 8}};
    for (const Shape& shape : shapes) {
        CAPTURE(shape.seed);
        Enclosure e = make_enclosure(shape);
        const std::vector<double> capture = as_vector(e.capture);
        const std::vector<double> area = as_vector(e.area);
        const std::vector<double> built_with = as_vector(e.emissivity);
        const rad::detail::CondensedGebhart condensed(
            input_of(e, capture, area, built_with));

        // New emissivities for the variable faces.
        std::mt19937 rng(shape.seed + 100);
        std::uniform_real_distribution<double> uniform(0.05, 0.95);
        std::vector<double> emissivity;
        for (const Index face : condensed.variable_faces()) {
            e.emissivity(face) = e.capture(face) * uniform(rng);
            emissivity.push_back(e.emissivity(face));
        }
        const rad::detail::NodeCouplings got = condensed.couplings(emissivity);
        // Rounding only: up to 1.2e-12 measured, where reflectances near 1
        // make the system least well conditioned.
        REQUIRE(compare(got, dense_reference(e)) < 1e-10);

        // Energy: when every face has a node, what the faces emit is
        // absorbed by a face or ends in a bucket. The node block holds each
        // pair once, the intra-node total half of each node's own coupling.
        if (shape.no_node_share == 0.0) {
            const Eigen::MatrixXd dense(got.couplings);
            const double emitted = e.area.dot(e.emissivity);
            const double balance =
                (2.0 * dense.topLeftCorner(shape.nodes, shape.nodes).sum()) +
                (2.0 * got.intra_node_total) + got.space_total +
                got.inactive_total + got.lost_total;
            CHECK(balance == Catch::Approx(emitted).epsilon(1e-12));
        }
    }
}

TEST_CASE("The recompute holds while faces turn black",
          "[radiative][gebhart][recompute]") {
    // The inverse form divides by the root of the diffuse reflectance, so
    // near a black face the recompute takes the other form: both sides of
    // the change, and the face exactly black, against the dense solve.
    Enclosure e = make_enclosure({.faces = 90,
                                  .nodes = 90,
                                  .variable_share = 0.7,
                                  .specular_share = 0.3,
                                  .seed = 41});
    const std::vector<double> capture = as_vector(e.capture);
    const std::vector<double> area = as_vector(e.area);
    const std::vector<double> built_with = as_vector(e.emissivity);
    const rad::detail::CondensedGebhart condensed(
        input_of(e, capture, area, built_with));
    REQUIRE(condensed.variable_faces().size() > 30);
    for (const double reflected : {1e-2, 1e-6, 2e-8, 5e-9, 1e-12, 0.0}) {
        CAPTURE(reflected);
        std::vector<double> emissivity;
        for (const Index face : condensed.variable_faces()) {
            if (emissivity.size() % 3 == 0) {
                e.emissivity(face) = e.capture(face) * (1.0 - reflected);
            }
            emissivity.push_back(e.emissivity(face));
        }
        CHECK(compare(condensed.couplings(emissivity), dense_reference(e)) <
              1e-10);
    }
}

TEST_CASE("Which faces are eliminated does not change the couplings",
          "[radiative][gebhart][recompute]") {
    Enclosure e = make_enclosure({.faces = 70,
                                  .nodes = 25,
                                  .variable_share = 0.4,
                                  .no_node_share = 0.05,
                                  .specular_share = 0.4,
                                  .seed = 11});
    const std::vector<double> capture = as_vector(e.capture);
    const std::vector<double> area = as_vector(e.area);
    const std::vector<double> emissivity = as_vector(e.emissivity);
    const rad::detail::CondensedGebhart partial(
        input_of(e, capture, area, emissivity));
    REQUIRE(partial.eliminated_faces() > 0);
    const std::vector<double> variable_emissivity =
        emissivities_of(e, partial.variable_faces());
    const rad::detail::NodeCouplings condensed =
        partial.couplings(variable_emissivity);

    // Every face variable, with the same emissivities: only the faces
    // without a node, which stay fixed, are eliminated.
    std::ranges::fill(e.variable, std::uint8_t{1});
    const rad::detail::CondensedGebhart whole(
        input_of(e, capture, area, emissivity));
    Index without_node = 0;
    for (std::size_t face = 0; face < e.node.size(); ++face) {
        if (e.node[face] < 0 && e.capture(static_cast<Index>(face)) > 0.0) {
            ++without_node;
        }
    }
    REQUIRE(whole.eliminated_faces() == without_node);
    REQUIRE(without_node < partial.eliminated_faces());
    const std::vector<double> all = emissivities_of(e, whole.variable_faces());
    const rad::detail::NodeCouplings direct = whole.couplings(all);

    const Eigen::MatrixXd difference = Eigen::MatrixXd(condensed.couplings) -
                                       Eigen::MatrixXd(direct.couplings);
    const double scale = Eigen::MatrixXd(direct.couplings).maxCoeff();
    REQUIRE(difference.cwiseAbs().maxCoeff() < 1e-12 * scale);
    REQUIRE(condensed.space_total == Catch::Approx(direct.space_total));
}

TEST_CASE("Two facing faces exchange A / (1/eps1 + 1/eps2 - 1)",
          "[radiative][gebhart][recompute]") {
    // Infinite parallel plates of 2 m^2: each sees only the other.
    constexpr double area = 2.0;
    rad::SparseMatrix paths(2, 2 + rad::num_virtual_columns);
    paths.insert(0, 1) = area;
    paths.makeCompressed();
    const std::vector<double> capture{1.0, 1.0};
    const std::vector<double> areas{area, area};
    const std::vector<Index> nodes{0, 1};
    const std::vector<std::uint8_t> variable{1, 0};
    const std::vector<double> fixed{0.0, 0.3};
    const rad::detail::CondensedGebhart condensed({.paths = &paths,
                                                   .capture = capture,
                                                   .area = areas,
                                                   .face_node = nodes,
                                                   .variable = variable,
                                                   .emissivity = fixed,
                                                   .num_nodes = 2});
    for (const double eps : {0.05, 0.5, 1.0}) {
        const std::vector<double> emissivity{eps};
        const rad::detail::NodeCouplings got = condensed.couplings(emissivity);
        const double expected = area / ((1.0 / eps) + (1.0 / 0.3) - 1.0);
        REQUIRE(got.couplings.coeff(0, 1) ==
                Catch::Approx(expected).epsilon(1e-14));
    }
    // A face that emits nothing couples to nothing.
    const std::vector<double> dark{0.0};
    REQUIRE(condensed.couplings(dark).couplings.nonZeros() == 0);
}

TEST_CASE("Without specular paths the recompute is gebhart_node_factors",
          "[radiative][gebhart][recompute]") {
    // With every capture at 1 the paths are the view factors G = A F, the
    // input of gebhart_node_factors, which solves the same equations
    // another way (sparse LU of I - F R over every face).
    const Enclosure e = make_enclosure(
        {.faces = 90, .nodes = 30, .variable_share = 0.5, .seed = 21});
    for (Index i = 0; i < e.capture.size(); ++i) {
        REQUIRE((e.capture(i) == 1.0 || e.capture(i) == 0.0));
    }
    const std::vector<double> capture = as_vector(e.capture);
    const std::vector<double> area = as_vector(e.area);
    const std::vector<double> emissivity = as_vector(e.emissivity);
    const rad::detail::CondensedGebhart condensed(
        input_of(e, capture, area, emissivity));
    const std::vector<double> variable_emissivity =
        emissivities_of(e, condensed.variable_faces());
    const Eigen::MatrixXd got(
        condensed.couplings(variable_emissivity).couplings);

    // gebhart_node_factors reads node numbers (internal index + 1 here) and
    // takes a face that takes no part as one without a node, with no view.
    std::vector<pycanha::NodeNum> numbers;
    for (std::size_t face = 0; face < e.node.size(); ++face) {
        const bool part = e.capture(static_cast<Index>(face)) > 0.0;
        numbers.push_back(part && e.node[face] >= 0 ? e.node[face] + 1
                                                    : pycanha::gmm::NO_NODE);
    }
    const Eigen::MatrixXd expected(
        rad::gebhart_node_factors(e.paths, e.emissivity, numbers, area));
    const std::vector<pycanha::NodeNum> order = rad::aggregate_nodes(numbers);
    REQUIRE(expected.rows() == static_cast<Index>(order.size()));
    double difference = 0.0;
    for (std::size_t p = 0; p < order.size(); ++p) {
        for (std::size_t q = p + 1; q < order.size(); ++q) {
            const auto pp = static_cast<Index>(p);
            const auto qq = static_cast<Index>(q);
            // One triangle or both: the larger of the two is the coupling.
            const double value = std::max(expected(pp, qq), expected(qq, pp));
            const double mine = got(order[p] - 1, order[q] - 1);
            difference = std::max(difference, std::abs(mine - value));
        }
    }
    REQUIRE(difference < 1e-12 * got.maxCoeff());
}

TEST_CASE("The condensed Gebhart recompute refuses bad input",
          "[radiative][gebhart][recompute]") {
    const Enclosure e = make_enclosure(
        {.faces = 12, .nodes = 4, .variable_share = 0.5, .seed = 31});
    const std::vector<double> capture = as_vector(e.capture);
    const std::vector<double> area = as_vector(e.area);
    const std::vector<double> emissivity = as_vector(e.emissivity);
    const rad::detail::CondensedGebhart condensed(
        input_of(e, capture, area, emissivity));

    SECTION("one emissivity per variable face") {
        const std::vector<double> short_list(
            condensed.variable_faces().size() + 1, 0.5);
        REQUIRE_THROWS_AS(condensed.couplings(short_list),
                          std::invalid_argument);
    }
    SECTION("an emissivity above the capture") {
        std::vector<double> high(condensed.variable_faces().size(), 0.1);
        REQUIRE_FALSE(high.empty());
        high.front() = 1.1;
        REQUIRE_THROWS_AS(condensed.couplings(high), std::invalid_argument);
    }
    SECTION("an entry below the diagonal") {
        rad::SparseMatrix lower = e.paths;
        lower.coeffRef(3, 1) = 0.1;
        lower.makeCompressed();
        REQUIRE_THROWS_AS(
            rad::detail::CondensedGebhart(
                rad::detail::GebhartInput{.paths = &lower,
                                          .capture = capture,
                                          .area = area,
                                          .face_node = e.node,
                                          .variable = e.variable,
                                          .emissivity = emissivity,
                                          .num_nodes = e.num_nodes}),
            std::invalid_argument);
    }
    SECTION("sizes that do not match") {
        const std::vector<double> fewer(area.begin(), area.end() - 1);
        REQUIRE_THROWS_AS(rad::detail::CondensedGebhart(
                              input_of(e, capture, fewer, emissivity)),
                          std::invalid_argument);
    }
}
// NOLINTEND(readability-function-cognitive-complexity)
