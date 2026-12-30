#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/aggregate.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/gebhart.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "scene_fixtures.hpp"

namespace rad = pycanha::radiative;
using pycanha::NodeNum;
using pycanha::gmm::NO_NODE;
using radiative_fixtures::csr_value;
using radiative_fixtures::gray_row;
using radiative_fixtures::make_materials;
using radiative_fixtures::make_parallel_plates;

namespace {

// Square row-major CSR from (row, col, value) triplets.
[[nodiscard]] rad::SparseMatrix make_csr(
    Eigen::Index size, const std::vector<Eigen::Triplet<double>>& entries) {
    rad::SparseMatrix out(size, size);
    out.setFromTriplets(entries.begin(), entries.end());
    return out;
}

// Two facing unit surfaces (faces 0 and 2) seeing each other with F = 0.4;
// faces 1 and 3 look into space. Unit areas make the stored extensive
// coupling numerically equal to the view factor.
constexpr std::array<double, 4> unit_areas{1.0, 1.0, 1.0, 1.0};

[[nodiscard]] rad::SparseMatrix two_surface_vf() {
    return make_csr(4, {{0, 2, 0.4}});
}

// GR per unit depth between two facing strips of length 8 at distance 1,
// infinite in the third direction, with emissivity 0.1. Each strip is one node
// split into `faces` equal faces. The view factors are exact (crossed strings).
[[nodiscard]] double facing_strips_gr(int faces) {
    const double width = 8.0 / faces;
    // Length of the string between the edges `offset` face widths apart.
    const auto string_length = [width](int offset) {
        return std::hypot(offset * width, 1.0);
    };
    std::vector<Eigen::Triplet<double>> entries;
    for (int lower = 0; lower < faces; ++lower) {
        for (int upper = 0; upper < faces; ++upper) {
            const int offset = upper - lower;
            const double area_view_factor =
                0.5 * (string_length(offset + 1) + string_length(offset - 1) -
                       (2.0 * string_length(offset)));
            entries.emplace_back(lower, faces + upper, area_view_factor);
        }
    }
    const auto count = static_cast<std::size_t>(faces);
    std::vector<NodeNum> node_numbers(count, 1);
    node_numbers.insert(node_numbers.end(), count, 2);
    const std::vector<double> areas(2 * count, width);
    const Eigen::Index size = 2 * static_cast<Eigen::Index>(faces);
    const rad::SparseMatrix node_gr = rad::gebhart_node_factors(
        make_csr(size, entries), Eigen::VectorXd::Constant(size, 0.1),
        node_numbers, areas);
    return csr_value(node_gr, 0, 1);
}

// In-place row scaling: GR aggregation needs A_i * eps_i * B_ij.
void scale_rows_by_emissivity(rad::SparseMatrix& matrix,
                              const Eigen::VectorXd& emissivity) {
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
        for (rad::SparseMatrix::InnerIterator entry(matrix, row); entry;
             ++entry) {
            entry.valueRef() *= emissivity(row);
        }
    }
}

}  // namespace

TEST_CASE("radiative gebhart: two-surface factors match the closed form",
          "[radiative][gebhart]") {
    const rad::SparseMatrix vf = two_surface_vf();
    const Eigen::VectorXd emissivity = Eigen::VectorXd::Constant(4, 0.5);

    const rad::SparseMatrix factors =
        rad::gebhart_factors(vf, emissivity, unit_areas);
    // B02 = eps * F / (1 - rho^2 F^2), B00 = eps * rho * F^2 / (same).
    REQUIRE(csr_value(factors, 0, 2) == Catch::Approx(0.2 / 0.96));
    REQUIRE(csr_value(factors, 0, 0) == Catch::Approx(0.04 / 0.96));
    REQUIRE(csr_value(factors, 2, 0) == Catch::Approx(0.2 / 0.96));

    // policy = 0 renormalizes each row to one (deficit treated as noise):
    // effectively F = 1 between the two surfaces.
    const rad::SparseMatrix closed = rad::gebhart_factors(
        vf, emissivity, unit_areas, /*space_fraction_policy=*/0.0);
    REQUIRE(csr_value(closed, 0, 2) == Catch::Approx(0.5 / 0.75));
    REQUIRE(csr_value(closed, 0, 0) == Catch::Approx(0.25 / 0.75));
}

TEST_CASE("radiative gebhart: node factors equal the aggregated dense path",
          "[radiative][gebhart]") {
    const rad::SparseMatrix vf = two_surface_vf();
    const Eigen::VectorXd emissivity = Eigen::VectorXd::Constant(4, 0.5);
    const std::array<NodeNum, 4> node_numbers{10, NO_NODE, 20, NO_NODE};

    const rad::SparseMatrix node_gr =
        rad::gebhart_node_factors(vf, emissivity, node_numbers, unit_areas);
    REQUIRE(node_gr.rows() == 2);
    REQUIRE(node_gr.cols() == 2);

    // Reference: dense face-level Gebhart, rows scaled by A_i eps_i to make
    // them extensive, then condensed to nodes.
    rad::SparseMatrix scaled = rad::gebhart_factors(vf, emissivity, unit_areas);
    scale_rows_by_emissivity(scaled, emissivity);
    const rad::AggregateResult reference =
        rad::aggregate_matrix(scaled, node_numbers);

    // The node path keeps both triangles; the condensed reference folds them
    // into one, so compare the off-diagonal coupling through that.
    REQUIRE(csr_value(node_gr, 0, 1) + csr_value(node_gr, 1, 0) ==
            Catch::Approx(csr_value(reference.matrix, 0, 1)).margin(1e-12));
    // Diffuse-gray GR is symmetric when the VF matrix is reciprocal. Storing
    // one symmetric coupling per pair leaves only the round-off of the sparse
    // solve, so this holds three orders of magnitude tighter than the 1e-12
    // an independently-estimated pair of directions could support.
    REQUIRE(csr_value(node_gr, 0, 1) ==
            Catch::Approx(csr_value(node_gr, 1, 0)).margin(1e-15));
    REQUIRE(csr_value(node_gr, 0, 1) == Catch::Approx(0.1 / 0.96));
}

TEST_CASE("radiative gebhart: refining the faces removes the shortfall",
          "[radiative][gebhart]") {
    // The limit of infinitely small faces: the integral equation of the
    // radiosity along the strips, solved by Gauss-Legendre quadrature.
    const double limit = 0.214393085293;
    const auto shortfall = [limit](int faces) {
        return 1.0 - (facing_strips_gr(faces) / limit);
    };
    REQUIRE(shortfall(1) > 0.1);
    const double faces_4 = shortfall(4);
    const double faces_8 = shortfall(8);
    const double faces_16 = shortfall(16);
    const double faces_32 = shortfall(32);
    REQUIRE(faces_8 < 0.5 * faces_4);
    REQUIRE(faces_16 < 0.5 * faces_8);
    REQUIRE(faces_32 < 0.5 * faces_16);
    REQUIRE(faces_32 > 0.0);
    REQUIRE(faces_32 < 0.002);
}

TEST_CASE("radiative gebhart: the dense path guards its size",
          "[radiative][gebhart]") {
    const Eigen::Index huge = 20'001;
    const rad::SparseMatrix vf(huge, huge);
    const Eigen::VectorXd emissivity = Eigen::VectorXd::Constant(huge, 0.5);
    const std::vector<double> areas(static_cast<std::size_t>(huge), 1.0);
    REQUIRE_THROWS_WITH(
        rad::gebhart_factors(vf, emissivity, areas),
        Catch::Matchers::ContainsSubstring("gebhart_node_factors"));
}

TEST_CASE("radiative gebhart: invalid inputs are rejected",
          "[radiative][gebhart]") {
    const rad::SparseMatrix vf = two_surface_vf();
    // Wrong emissivity size.
    REQUIRE_THROWS_AS(
        rad::gebhart_factors(vf, Eigen::VectorXd::Constant(3, 0.5), unit_areas),
        std::invalid_argument);
    // Emissivity outside [0, 1].
    REQUIRE_THROWS_AS(
        rad::gebhart_factors(vf, Eigen::VectorXd::Constant(4, 1.5), unit_areas),
        std::invalid_argument);
    // Policy outside [0, 1].
    REQUIRE_THROWS_AS(
        rad::gebhart_factors(vf, Eigen::VectorXd::Constant(4, 0.5), unit_areas,
                             2.0),
        std::invalid_argument);
    // A stored entry below the diagonal duplicates a coupling.
    REQUIRE_THROWS_AS(
        rad::gebhart_factors(make_csr(4, {{0, 2, 0.4}, {2, 0, 0.4}}),
                             Eigen::VectorXd::Constant(4, 0.5), unit_areas),
        std::invalid_argument);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("radiative gebhart: areas and view factors that are not are refused",
          "[radiative][gebhart]") {
    const Eigen::VectorXd emissivity = Eigen::VectorXd::Constant(4, 0.5);
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double infinity = std::numeric_limits<double>::infinity();
    const auto by_face = [&](const rad::SparseMatrix& vf,
                             const std::vector<double>& areas) {
        static_cast<void>(rad::gebhart_factors(vf, emissivity, areas));
    };
    const auto by_node = [&](const rad::SparseMatrix& vf,
                             const std::vector<double>& areas) {
        static_cast<void>(rad::gebhart_node_factors(
            vf, emissivity, std::vector<NodeNum>{1, 2, 3, 4}, areas));
    };
    // Faces 0 and 2 see each other; 1 and 3 see nothing.
    const rad::SparseMatrix vf = make_csr(4, {{0, 2, 0.4}});
    const double area = GENERATE_COPY(nan, infinity, -1.0, 0.0);
    CAPTURE(area);
    const std::vector<double> areas{area, 1.0, 1.0, 1.0};
    REQUIRE_THROWS_AS(by_face(vf, areas), std::invalid_argument);
    REQUIRE_THROWS_AS(by_node(vf, areas), std::invalid_argument);
    const std::vector<double> ones(4, 1.0);
    for (const double entry : {nan, infinity, -0.4}) {
        const rad::SparseMatrix wrong = make_csr(4, {{0, 2, entry}});
        REQUIRE_THROWS_AS(by_face(wrong, ones), std::invalid_argument);
        REQUIRE_THROWS_AS(by_node(wrong, ones), std::invalid_argument);
    }
    // A face without area that sees nothing changes nothing.
    REQUIRE_NOTHROW(by_face(vf, {1.0, 0.0, 1.0, 1.0}));
    REQUIRE_NOTHROW(by_node(vf, {1.0, 0.0, 1.0, 1.0}));
}

TEST_CASE("radiative gebhart: matrix path agrees with the MCRT kernel",
          "[radiative][gpu][gebhart]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const double eps = 0.6;
    const auto model = make_parallel_plates(1.0);
    const std::array<std::array<float, 6>, 1> rows{
        gray_row(static_cast<float>(eps))};
    const std::array<int, 2> pair_rows{0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));

    rad::TraceSettings settings;
    settings.rays_per_face = 100'000;
    settings.seed = 61;

    // Path A: MCRT exchange factors, traced directly with materials.
    rad::ExchangeAccumulator exchange_acc(scene, rad::Band::IR);
    scene.accumulate_exchange(exchange_acc, settings);
    const rad::ExchangeResult mcrt = exchange_acc.result();

    // Path B: geometric VF matrix + CPU Gebhart solve. Its own seed: with the
    // same one both paths follow the same first hits and share their noise.
    settings.seed = 62;
    rad::VfAccumulator vf_acc(scene);
    scene.accumulate_vf(vf_acc, settings);
    const rad::VfResult vf = vf_acc.result();
    const Eigen::VectorXd emissivity = Eigen::VectorXd::Constant(
        static_cast<Eigen::Index>(scene.num_faces()), eps);
    const rad::SparseMatrix gebhart =
        rad::gebhart_factors(vf.vf, emissivity, scene.face_areas());

    // The MCRT matrix stores the extensive A_i eps_i B_ij, the Gebhart solve
    // the intensive B, so the emissive area comes back out before comparing.
    const double emissive = scene.face_areas()[0] * eps;
    REQUIRE(csr_value(mcrt.factors, 0, 2) / emissive ==
            Catch::Approx(csr_value(gebhart, 0, 2)).epsilon(0.02));
    // B00 is about 0.01: only 1 ray in 100 comes back to its plate, so it is
    // the noisier one. The Gebhart method also takes the radiosity of a plate
    // as uniform, which makes it 1.3 % low here (and B02 only 0.02 %).
    REQUIRE(csr_value(mcrt.factors, 0, 0) / emissive ==
            Catch::Approx(csr_value(gebhart, 0, 0)).epsilon(0.1));
}

// ---- absorb_diffuse_sources: diffuse light spread by an exchange result ----

namespace {

// Three faces of areas 1, 2 and 0.5 with solar absorptances 0.5, 0.25 and 0
// (A a = 0.5, 0.5 and 0; IR emissivity 0.9 everywhere), and a solar-band
// exchange result whose upper triangle gives B_00 = 0.1, B_01 = B_10 = 0.2
// and B_11 = 0.04, the rest of each row going to space.
struct DiffuseFixture {
    rad::ExchangeResult exchange;
    rad::MaterialTable materials;
    std::array<double, 3> areas{1.0, 2.0, 0.5};
};

[[nodiscard]] DiffuseFixture make_diffuse_fixture() {
    DiffuseFixture fixture;
    fixture.exchange.band = rad::Band::Solar;
    fixture.exchange.factors.resize(3, 3 + rad::num_virtual_columns);
    const std::vector<Eigen::Triplet<double>> entries{
        {0, 0, 0.05}, {0, 1, 0.1}, {1, 1, 0.02}, {0, 3, 0.35}, {1, 3, 0.38}};
    fixture.exchange.factors.setFromTriplets(entries.begin(), entries.end());
    fixture.materials.properties.resize(3, 6);
    fixture.materials.properties << 0.9F, 0.0F, 0.0F, 0.5F, 0.0F, 0.0F,  //
        0.9F, 0.0F, 0.0F, 0.25F, 0.0F, 0.0F,                             //
        0.9F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F;
    fixture.materials.face_material.resize(3);
    fixture.materials.face_material << 0, 1, 2;
    fixture.materials.face_active.setConstant(3, true);
    return fixture;
}

}  // namespace

TEST_CASE("radiative gebhart: diffuse sources are spread by the exchange",
          "[radiative][gebhart]") {
    const DiffuseFixture fixture = make_diffuse_fixture();
    Eigen::VectorXd sources(3);
    sources << 2.0, 4.0, 0.0;
    const Eigen::VectorXd absorbed = rad::absorb_diffuse_sources(
        fixture.exchange, fixture.materials, fixture.areas, sources);
    // Q_0 = 2 B_00 + 4 B_10, Q_1 = 2 B_01 + 4 B_11; the space column and the
    // face that absorbs nothing take no share.
    REQUIRE(absorbed(0) == Catch::Approx(1.0).epsilon(1e-12));
    REQUIRE(absorbed(1) == Catch::Approx(0.56).epsilon(1e-12));
    REQUIRE(absorbed(2) == 0.0);

    // The band picks the absorptance: in the IR band the same matrix means
    // weights A eps = 0.9, 1.8 and 0.45.
    rad::ExchangeResult infrared = fixture.exchange;
    infrared.band = rad::Band::IR;
    const Eigen::VectorXd absorbed_ir = rad::absorb_diffuse_sources(
        infrared, fixture.materials, fixture.areas, sources);
    REQUIRE(absorbed_ir(0) ==
            Catch::Approx((2.0 * 0.05 / 0.9) + (4.0 * 0.1 / 1.8)));
}

namespace {

// Whether spreading `sources` with `exchange` is refused as an invalid
// argument.
[[nodiscard]] bool spreading_refused(const DiffuseFixture& fixture,
                                     const rad::ExchangeResult& exchange,
                                     const Eigen::VectorXd& sources) {
    try {
        static_cast<void>(rad::absorb_diffuse_sources(
            exchange, fixture.materials, fixture.areas, sources));
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

TEST_CASE("radiative gebhart: diffuse sources refuse what cannot be spread",
          "[radiative][gebhart]") {
    const DiffuseFixture fixture = make_diffuse_fixture();
    // An area that is none: its share of the light would be lost.
    for (const double area : {std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN(), -1.0}) {
        DiffuseFixture wrong = make_diffuse_fixture();
        wrong.areas.front() = area;
        REQUIRE(spreading_refused(wrong, wrong.exchange,
                                  Eigen::Vector3d(0.0, 1.0, 0.0)));
    }
    // Light from the face that absorbs nothing: its row is empty.
    REQUIRE(spreading_refused(fixture, fixture.exchange,
                              Eigen::Vector3d(0.0, 0.0, 1.0)));
    // A negative source, and one of the wrong size.
    REQUIRE(spreading_refused(fixture, fixture.exchange,
                              Eigen::Vector3d(-1.0, 0.0, 0.0)));
    REQUIRE(
        spreading_refused(fixture, fixture.exchange, Eigen::VectorXd::Ones(2)));
    // An entry below the diagonal.
    rad::ExchangeResult lower = fixture.exchange;
    lower.factors.coeffRef(1, 0) = 0.1;
    lower.factors.makeCompressed();
    REQUIRE(spreading_refused(fixture, lower, Eigen::Vector3d(1.0, 1.0, 0.0)));
}
