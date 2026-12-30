// Vulkan-only: NodeExchangeAccumulator sums the exchange trace to nodes on
// the device. Its result must be what a consumer of ExchangeAccumulator gets
// by summing the face result with aggregate_matrix - the same combination of
// each face pair's two directions - up to the float rounding of the kernel's
// scaled deposits; its Dense and Tiled node layouts hold the same integer
// cells and must agree bit for bit.

#include <algorithm>
#include <array>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/aggregate.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "radiative/vk_test_hooks.hpp"
#include "scene_fixtures.hpp"

namespace rad = pycanha::radiative;
using pycanha::NodeNum;
using radiative_fixtures::csr_bit_identical;
using radiative_fixtures::csr_value;
using radiative_fixtures::gray_row;
using radiative_fixtures::make_materials;

namespace {

constexpr std::size_t cells_per_side = 16;
constexpr std::size_t num_pairs = 2 * cells_per_side * cells_per_side;
constexpr auto num_faces = static_cast<std::uint32_t>(2 * num_pairs);
constexpr std::array<float, 2> absorptivity = {0.5F, 0.85F};

// Graded cuts: the cells grow along each side (1/256 to 31/256), so the faces
// of a node differ in area and so do their emission shares and blend weights.
[[nodiscard]] std::vector<double> graded_cuts() {
    std::vector<double> cuts(cells_per_side + 1);
    for (std::size_t i = 0; i < cuts.size(); ++i) {
        const double t =
            static_cast<double>(i) / static_cast<double>(cells_per_side);
        cuts[i] = t * t;
    }
    return cuts;
}

// Two meshed unit plates half a unit apart, facing each other; the open
// sides let rays escape, so the space column is filled too.
[[nodiscard]] std::unique_ptr<pycanha::gmm::GeometryModel> make_plates() {
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    const ThermalMesh mesh(graded_cuts(), graded_cuts());
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("plates");
    model->add(std::make_shared<GeometryItem>(
        "plate_a", Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        mesh));
    model->add(std::make_shared<GeometryItem>(
        "plate_b", Rectangle({0.0, 0.0, 0.5}, {0.0, 1.0, 0.5}, {1.0, 0.0, 0.5}),
        mesh));
    return model;
}

[[nodiscard]] int pair_material(std::size_t index) {
    return index % 3 == 0 ? 1 : 0;
}

// Nodes of unequal size, each gathering scattered faces of both plates (so a
// node also exchanges with itself), the two sides of a pair in different
// nodes, every 11th face in no node; the numbers are not contiguous.
[[nodiscard]] std::vector<NodeNum> node_numbers() {
    std::vector<NodeNum> nodes(num_faces);
    for (std::uint32_t face = 0; face < num_faces; ++face) {
        if (face % 11 == 5) {
            nodes[face] = pycanha::gmm::NO_NODE;
            continue;
        }
        const std::uint32_t pair_index = face / 2;
        nodes[face] = static_cast<NodeNum>((10 * ((pair_index * 7) % 61)) +
                                           (3 * (face % 2)) + 1);
    }
    return nodes;
}

// The face result summed to nodes as a consumer of ExchangeAccumulator does
// it, plus what the node result reports beside the couplings.
struct Summed {
    std::vector<NodeNum> nodes;
    rad::SparseMatrix couplings;
    // Per node pair: the two forward estimates' sum, both directions, before
    // they are combined (the scale a weight's error multiplies).
    rad::SparseMatrix forward;
    double intra_node_total = 0.0;
    // Per node: space, inactive, lost, unassigned.
    std::vector<std::array<double, 4>> buckets;
};

// `face` must have kept its full matrix: the unassigned column is the
// forward estimate, A_i eps_i B_ij over the faces j in no node.
[[nodiscard]] Summed sum_to_nodes(const rad::RadiativeScene& scene,
                                  const rad::ExchangeResult& face,
                                  std::span<const NodeNum> node_of) {
    Summed out;
    REQUIRE(face.full_factors.has_value());
    if (!face.full_factors.has_value()) {
        return out;  // the REQUIRE above already failed; do not dereference
    }
    const rad::SparseMatrix& full = *face.full_factors;
    out.nodes = rad::aggregate_nodes(node_of);
    const rad::AggregateResult aggregated =
        rad::aggregate_matrix(face.factors, node_of);
    out.couplings = aggregated.matrix;
    out.intra_node_total = aggregated.intra_node_total;
    out.buckets.assign(out.nodes.size(), {0.0, 0.0, 0.0, 0.0});
    const auto slot = [&](NodeNum node) {
        return static_cast<std::size_t>(
            std::ranges::lower_bound(out.nodes, node) - out.nodes.begin());
    };
    const std::span<const double> areas = scene.face_areas();
    // Both triangles of A_i eps_i B_ij: aggregate_matrix folds each entry to
    // its node pair, so the two directions add up.
    Eigen::VectorXd emissive_area(num_faces);
    for (std::uint32_t row = 0; row < num_faces; ++row) {
        emissive_area(row) =
            areas[row] *
            absorptivity.at(static_cast<std::size_t>(pair_material(row / 2)));
    }
    const rad::SparseMatrix forward = emissive_area.asDiagonal() * full;
    out.forward = rad::aggregate_matrix(forward, node_of).matrix;
    for (std::uint32_t row = 0; row < num_faces; ++row) {
        if (node_of[row] == pycanha::gmm::NO_NODE) {
            continue;
        }
        std::array<double, 4>& bucket = out.buckets[slot(node_of[row])];
        for (std::size_t k = 0; k < 3; ++k) {
            bucket.at(k) += csr_value(face.factors, row,
                                      static_cast<Eigen::Index>(num_faces + k));
        }
        const double emissive =
            areas[row] *
            absorptivity.at(static_cast<std::size_t>(pair_material(row / 2)));
        for (rad::SparseMatrix::InnerIterator entry(full, row); entry;
             ++entry) {
            if (entry.col() < static_cast<Eigen::Index>(num_faces) &&
                node_of[static_cast<std::size_t>(entry.col())] ==
                    pycanha::gmm::NO_NODE) {
                bucket[3] += emissive * entry.value();
            }
        }
    }
    return out;
}

// Float rounding of the scaled deposits, never Monte-Carlo noise: both
// results come from the same rays. `forward` is the pair's two forward
// estimates summed: both sides compute the blend weight to about 1e-7 in
// absolute terms (the face side from a table rounded to 24 bits, the kernel
// with float pow), which on a pair whose combined value is far below its
// forward estimates (one direction weighted near 0) is more than 2e-6 of it.
[[nodiscard]] bool close(double lhs, double rhs, double forward = 0.0) {
    constexpr double relative = 2e-6;
    constexpr double weight = 5e-7;
    constexpr double absolute = 1e-16;  // the lost column is ~1e-12 a node
    return std::abs(lhs - rhs) <=
           (relative * std::max(std::abs(lhs), std::abs(rhs))) +
               (weight * forward) + absolute;
}

// Upper triangle only, the diagonal left out.
void require_upper_triangle(const rad::SparseMatrix& factors,
                            Eigen::Index row) {
    for (rad::SparseMatrix::InnerIterator entry(factors, row); entry; ++entry) {
        REQUIRE(entry.col() > row);
    }
}

void require_couplings_match(const rad::NodeExchangeResult& node,
                             const Summed& face, Eigen::Index row) {
    const auto nodes = static_cast<Eigen::Index>(face.nodes.size());
    for (Eigen::Index col = row + 1; col < nodes; ++col) {
        const double expected = csr_value(face.couplings, row, col);
        const double actual = csr_value(node.factors, row, col);
        const double forward = csr_value(face.forward, row, col);
        if (!close(actual, expected, forward)) {
            INFO("node pair " << row << ", " << col << ": " << actual
                              << " against " << expected << ", forward "
                              << forward);
            REQUIRE(close(actual, expected, forward));
        }
    }
}

void require_buckets_match(const rad::NodeExchangeResult& node,
                           const Summed& face, Eigen::Index row) {
    const auto nodes = static_cast<Eigen::Index>(face.nodes.size());
    const auto& bucket = face.buckets[static_cast<std::size_t>(row)];
    bool buckets_close = true;
    for (std::size_t k = 0; k < 4; ++k) {
        const double actual =
            csr_value(node.factors, row, nodes + static_cast<Eigen::Index>(k));
        INFO("node " << row << ", virtual column " << k << ": " << actual
                     << " against " << bucket.at(k));
        CHECK(close(actual, bucket.at(k)));
        buckets_close = buckets_close && close(actual, bucket.at(k));
    }
    REQUIRE(buckets_close);
}

void require_matches(const rad::NodeExchangeResult& node, const Summed& face) {
    REQUIRE(node.nodes == face.nodes);
    const auto nodes = static_cast<Eigen::Index>(face.nodes.size());
    REQUIRE(node.factors.rows() == nodes);
    REQUIRE(node.factors.cols() == nodes + rad::num_node_virtual_columns);
    REQUIRE(face.couplings.nonZeros() > 0);
    for (Eigen::Index row = 0; row < nodes; ++row) {
        require_upper_triangle(node.factors, row);
        require_couplings_match(node, face, row);
        require_buckets_match(node, face, row);
    }
    REQUIRE(face.intra_node_total > 0.0);
    REQUIRE(close(node.intra_node_total, face.intra_node_total));
}

struct Bench {
    std::unique_ptr<pycanha::gmm::GeometryModel> model = make_plates();
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene;
    std::vector<NodeNum> nodes = node_numbers();

    Bench() : scene(device, model->mesh_parts(), materials()) {}

    [[nodiscard]] static rad::MaterialTable materials() {
        const std::array<std::array<float, 6>, 2> rows{
            gray_row(absorptivity[0]), gray_row(absorptivity[1])};
        std::vector<int> pair_rows(num_pairs);
        for (std::size_t index = 0; index < num_pairs; ++index) {
            pair_rows[index] = pair_material(index);
        }
        return make_materials(rows, pair_rows);
    }
};

// Two batches with different seeds into each accumulator.
template <class Accumulator>
void trace_two_batches(rad::RadiativeScene& scene, Accumulator& acc,
                       std::span<const std::uint32_t> emitters) {
    rad::TraceSettings settings;
    settings.rays_per_face = 2'000;
    settings.seed = 3;
    scene.accumulate_exchange(acc, settings, emitters);
    settings.seed = 4;
    scene.accumulate_exchange(acc, settings, emitters);
}

[[nodiscard]] rad::AccumConfig with_triangulation(rad::TriangulationMode mode,
                                                  bool area_weights,
                                                  bool keep_full) {
    rad::AccumConfig config;
    config.triangulation.mode = mode;
    config.triangulation.area_weights = area_weights;
    config.triangulation.keep_full_matrix = keep_full;
    return config;
}

// The node rows of `mode` with or without area weights, traced from
// `emitters` (every face when empty): the Dense layout against the face
// result summed to nodes, then the Tiled layout in several block sizes
// against the Dense one.
void require_node_rows_match(Bench& bench, rad::TriangulationMode mode,
                             bool area_weights,
                             std::span<const std::uint32_t> emitters) {
    rad::ExchangeAccumulator face(
        bench.scene, rad::Band::IR,
        with_triangulation(mode, area_weights, /*keep_full=*/true));
    trace_two_batches(bench.scene, face, emitters);
    const Summed summed = sum_to_nodes(bench.scene, face.result(), bench.nodes);

    rad::NodeExchangeAccumulator dense(
        bench.scene, rad::Band::IR, bench.nodes,
        with_triangulation(mode, area_weights, /*keep_full=*/false));
    trace_two_batches(bench.scene, dense, emitters);
    const rad::NodeExchangeResult reference = dense.result();
    require_matches(reference, summed);
    REQUIRE(reference.stats.rays_per_face == 4'000);

    // Tiled node rows: the same integer cells, block by block.
    for (const std::uint32_t tile_rows : {7U, 50U, 1000U}) {
        rad::AccumConfig config =
            with_triangulation(mode, area_weights, /*keep_full=*/false);
        config.layout = rad::AccumLayout::Tiled;
        config.tile_rows = tile_rows;
        rad::NodeExchangeAccumulator tiled(bench.scene, rad::Band::IR,
                                           bench.nodes, config);
        trace_two_batches(bench.scene, tiled, emitters);
        const rad::NodeExchangeResult result = tiled.result();
        REQUIRE(csr_bit_identical(result.factors, reference.factors));
        REQUIRE(result.intra_node_total == reference.intra_node_total);
    }
}

// No node accumulator is built on the bench's nodes with `config`, the
// absorptance groups and the rays per face (none of either when empty).
void require_config_refused(const Bench& bench, const rad::AccumConfig& config,
                            std::span<const std::int32_t> groups = {},
                            std::span<const std::uint64_t> rays = {}) {
    REQUIRE_THROWS_AS(
        rad::NodeExchangeAccumulator(bench.scene, rad::Band::IR, bench.nodes,
                                     config, groups, rays),
        std::invalid_argument);
}

// `acc` does not take a batch traced from `emitters`.
void require_emitters_refused(rad::RadiativeScene& scene,
                              rad::NodeExchangeAccumulator& acc,
                              const rad::TraceSettings& settings,
                              std::span<const std::uint32_t> emitters) {
    REQUIRE_THROWS_AS(scene.accumulate_exchange(acc, settings, emitters),
                      std::invalid_argument);
}

// `acc` gives no result: part of its allocation is not traced yet.
void require_no_result(const rad::NodeExchangeAccumulator& acc) {
    REQUIRE_THROWS_AS(acc.result(), std::logic_error);
}

}  // namespace

TEST_CASE("radiative vulkan: node rows match the face result summed to nodes",
          "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Bench bench;
    REQUIRE(bench.scene.num_faces() == num_faces);
    std::vector<std::uint32_t> subset;
    for (std::uint32_t face = 0; face < num_faces; face += 3) {
        subset.push_back(face);
    }
    struct Mode {
        rad::TriangulationMode mode;
        bool area_weights;
    };
    for (const Mode mode :
         {Mode{.mode = rad::TriangulationMode::RayDensity,
               .area_weights = false},
          Mode{.mode = rad::TriangulationMode::RayDensity,
               .area_weights = true},
          Mode{.mode = rad::TriangulationMode::None, .area_weights = false}}) {
        for (const bool all_faces : {true, false}) {
            const std::span<const std::uint32_t> emitters =
                all_faces ? std::span<const std::uint32_t>{}
                          : std::span<const std::uint32_t>(subset);
            INFO("mode " << static_cast<int>(mode.mode) << ", area weights "
                         << mode.area_weights << ", all faces " << all_faces);
            require_node_rows_match(bench, mode.mode, mode.area_weights,
                                    emitters);
        }
    }
}

TEST_CASE("radiative vulkan: node rows refuse what they cannot reproduce",
          "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Bench bench;
    require_config_refused(
        bench,
        with_triangulation(rad::TriangulationMode::ConstrainedLeastSquares,
                           /*area_weights=*/false, /*keep_full=*/false));
    require_config_refused(
        bench, with_triangulation(rad::TriangulationMode::RayDensity,
                                  /*area_weights=*/false, /*keep_full=*/true));
    rad::AccumConfig with_cutoff =
        with_triangulation(rad::TriangulationMode::RayDensity,
                           /*area_weights=*/false, /*keep_full=*/false);
    with_cutoff.cutoff.fraction = 0.01;
    require_config_refused(bench, with_cutoff);
    const std::vector<NodeNum> short_nodes(num_faces - 1, 1);
    REQUIRE_THROWS_AS(
        rad::NodeExchangeAccumulator(bench.scene, rad::Band::IR, short_nodes),
        std::invalid_argument);

    rad::TraceSettings settings;
    settings.rays_per_face = 100;
    const std::vector<std::uint32_t> first = {0, 1, 2, 3};
    const std::vector<std::uint32_t> other = {0, 1, 2, 4};
    const std::vector<std::uint32_t> twice = {0, 1, 1, 2};
    rad::NodeExchangeAccumulator acc(bench.scene, rad::Band::IR, bench.nodes);
    require_emitters_refused(bench.scene, acc, settings, twice);
    bench.scene.accumulate_exchange(acc, settings, first);
    // The same set in another order is the same set.
    const std::vector<std::uint32_t> reordered = {3, 2, 1, 0};
    bench.scene.accumulate_exchange(acc, settings, reordered);
    require_emitters_refused(bench.scene, acc, settings, other);
    // A reset accumulator takes a new set.
    acc.reset();
    bench.scene.accumulate_exchange(acc, settings, other);
    // The same faces in another scene are not its own.
    Bench elsewhere;
    require_emitters_refused(elsewhere.scene, acc, settings, other);
    REQUIRE(acc.result().stats.rays_per_face == 100);
}

TEST_CASE("radiative vulkan: one face a node gives the face rows' balances",
          "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // Every face its own node: each deposit's share is exactly 1 and the
    // fixed-point scale is the face accumulator's, so the virtual columns
    // hold the face rows' cells themselves (the couplings still differ by
    // the float blend weight).
    Bench bench;
    std::vector<NodeNum> nodes(num_faces);
    for (std::uint32_t face = 0; face < num_faces; ++face) {
        nodes[face] = static_cast<NodeNum>(face);
    }
    rad::ExchangeAccumulator face(
        bench.scene, rad::Band::IR,
        with_triangulation(rad::TriangulationMode::RayDensity,
                           /*area_weights=*/false, /*keep_full=*/true));
    trace_two_batches(bench.scene, face, {});
    const Summed summed = sum_to_nodes(bench.scene, face.result(), nodes);
    rad::NodeExchangeAccumulator acc(bench.scene, rad::Band::IR, nodes);
    trace_two_batches(bench.scene, acc, {});
    const rad::NodeExchangeResult result = acc.result();
    require_matches(result, summed);
    const auto n = static_cast<Eigen::Index>(num_faces);
    for (Eigen::Index row = 0; row < n; ++row) {
        for (std::size_t k = 0; k < 3; ++k) {
            const double actual = csr_value(result.factors, row,
                                            n + static_cast<Eigen::Index>(k));
            const double expected =
                summed.buckets[static_cast<std::size_t>(row)].at(k);
            INFO("face " << row << ", virtual column " << k << ": " << actual
                         << " against " << expected);
            REQUIRE(std::abs(actual - expected) <= 1e-12 * std::abs(expected));
        }
    }
}

TEST_CASE(
    "radiative vulkan: node rows read back whole where blocks cannot "
    "be compacted",
    "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // Launches of at most 5 emitter rows: every Tiled block of 50 node rows
    // is then refused by the compaction and read back whole (absorb_block,
    // whose host mirror is only allocated here).
    Bench bench;
    rad::NodeExchangeAccumulator dense(bench.scene, rad::Band::IR, bench.nodes);
    trace_two_batches(bench.scene, dense, {});
    const rad::NodeExchangeResult reference = dense.result();
    rad::detail::lower_max_dispatch_emitters(bench.device, 5U);
    rad::AccumConfig config;
    config.layout = rad::AccumLayout::Tiled;
    config.tile_rows = 50;
    rad::NodeExchangeAccumulator tiled(bench.scene, rad::Band::IR, bench.nodes,
                                       config);
    trace_two_batches(bench.scene, tiled, {});
    const rad::NodeExchangeResult result = tiled.result();
    REQUIRE(reference.factors.nonZeros() > 0);
    REQUIRE(csr_bit_identical(result.factors, reference.factors));
    REQUIRE(result.intra_node_total == reference.intra_node_total);
}

namespace {

// Absorptance derivatives. Two traces with the same seed follow the same
// paths when no choice along them depends on a: no Russian roulette
// (energy_threshold 0), and on the faces whose a moves no transmission and a
// specular share of the reflectance that the shifted rows keep exactly (s = d,
// in dyadic values, so the kernel's choice is u < 1/2 in all three traces).
// Their central difference is then the derivative of the very estimator the
// kernel scores, up to its float rounding and the step's second order.
// Material 0 (group 0) reflects half specularly, material 2 (group 1) is
// diffuse, material 1 (no group) also transmits.
constexpr std::array<std::array<float, 3>, 3> optics = {
    {{0.5F, 0.25F, 0.0F}, {0.75F, 0.0625F, 0.0625F}, {0.375F, 0.0F, 0.0F}}};
constexpr std::array<int, 3> material_group = {0, -1, 1};
constexpr float absorptance_step = 1.0F / 1024.0F;

[[nodiscard]] int optics_material(std::size_t pair_index) {
    return static_cast<int>(pair_index % 3);
}

// The rows with material `shifted`'s a moved by `step`, its specular share of
// the reflectance kept and its transmittance fixed; both bands alike.
[[nodiscard]] rad::MaterialTable optics_materials(int shifted, float step) {
    std::array<std::array<float, 6>, 3> rows{};
    for (std::size_t m = 0; m < rows.size(); ++m) {
        float a = optics.at(m)[0];
        float s = optics.at(m)[1];
        const float t = optics.at(m)[2];
        if (std::cmp_equal(m, shifted)) {
            const float share = s / (1.0F - a - t);
            a += step;
            s = share * (1.0F - a - t);
        }
        rows.at(m) = {a, s, t, a, s, t};
    }
    std::vector<int> pair_rows(num_pairs);
    for (std::size_t index = 0; index < num_pairs; ++index) {
        pair_rows[index] = optics_material(index);
    }
    return make_materials(rows, pair_rows);
}

[[nodiscard]] std::vector<std::int32_t> material_groups() {
    std::vector<std::int32_t> groups(num_faces);
    for (std::uint32_t face = 0; face < num_faces; ++face) {
        groups[face] = material_group.at(
            static_cast<std::size_t>(optics_material(face / 2)));
    }
    return groups;
}

[[nodiscard]] rad::NodeExchangeResult trace_without_roulette(
    rad::RadiativeScene& scene, std::span<const NodeNum> nodes,
    std::span<const std::int32_t> groups) {
    rad::NodeExchangeAccumulator acc(scene, rad::Band::IR, nodes, {}, groups);
    rad::TraceSettings settings;
    settings.rays_per_face = 1'000;
    settings.energy_threshold = 0.0F;
    for (const std::uint32_t seed : {5U, 6U}) {
        settings.seed = seed;
        scene.accumulate_exchange(acc, settings, {});
    }
    return acc.result();
}

// Whether an entry of a group's derivative is within tolerance of its central
// difference. Float rounding of the deposits and shares, amplified by
// a / (2 step), and the step's second order: both well below 1e-3 of the
// entry `value`.
[[nodiscard]] bool derivative_close(double actual, double expected,
                                    double value) {
    const double tolerance = 2e-3 * (std::abs(expected) + std::abs(value));
    return !(std::abs(actual - expected) > tolerance);
}

// One entry of a group's derivative against its central difference.
void require_derivative_close(double actual, double expected, double value,
                              int group, Eigen::Index row, Eigen::Index col) {
    if (!derivative_close(actual, expected, value)) {
        INFO("group " << group << ", node " << row << ", column " << col << ": "
                      << actual << " against " << expected << " (entry "
                      << value << ")");
        REQUIRE(derivative_close(actual, expected, value));
    }
}

// The derivative of `central` with respect to `group` against the central
// difference of the factors traced with the group's absorptance moved up and
// down, `span` apart: the node columns' upper triangle and the buckets.
void require_derivative_matches(const rad::NodeExchangeResult& central,
                                const rad::NodeExchangeResult& up,
                                const rad::NodeExchangeResult& down, int group,
                                double span) {
    const Eigen::Index rows = central.factors.rows();
    const Eigen::Index cols = central.factors.cols();
    const rad::SparseMatrix& derivative =
        central.absorptance_derivatives[static_cast<std::size_t>(group)];
    REQUIRE(derivative.rows() == rows);
    REQUIRE(derivative.cols() == cols);
    std::size_t compared = 0;
    double largest = 0.0;
    for (Eigen::Index row = 0; row < rows; ++row) {
        for (Eigen::Index col = row + 1; col < cols; ++col) {
            const double expected = (csr_value(up.factors, row, col) -
                                     csr_value(down.factors, row, col)) /
                                    span;
            const double actual = csr_value(derivative, row, col);
            const double value = csr_value(central.factors, row, col);
            require_derivative_close(actual, expected, value, group, row, col);
            compared += value != 0.0 ? 1 : 0;
            largest = std::max(largest, std::abs(expected));
        }
    }
    REQUIRE(compared > 1'000);
    REQUIRE(largest > 0.0);
}

// The derivatives of the two halves of a group add up to the whole group's,
// entry by entry.
void require_halves_add_up(const rad::SparseMatrix& sum,
                           const rad::SparseMatrix& first,
                           const rad::SparseMatrix& second, std::size_t group) {
    REQUIRE(sum.nonZeros() > 0);
    for (Eigen::Index row = 0; row < sum.rows(); ++row) {
        for (Eigen::Index col = row + 1; col < sum.cols(); ++col) {
            const double expected = csr_value(sum, row, col);
            const double parts =
                csr_value(first, row, col) + csr_value(second, row, col);
            const double scale = std::abs(csr_value(first, row, col)) +
                                 std::abs(csr_value(second, row, col)) +
                                 std::abs(expected);
            INFO("group " << group << ", node " << row << ", column " << col
                          << ": " << parts << " against " << expected);
            REQUIRE(std::abs(parts - expected) <= (1e-5 * scale) + 1e-18);
        }
    }
}

// Every third face traced, in two sets: `alike` gives each of them the same
// rays, `uneven` gives the faces of `fewer` 1 000 rays and those of `more`
// 4 000.
struct RayAllocation {
    std::vector<std::uint32_t> subset;
    std::vector<std::uint32_t> fewer;
    std::vector<std::uint32_t> more;
    std::vector<std::uint64_t> alike = std::vector<std::uint64_t>(num_faces, 0);
    std::vector<std::uint64_t> uneven =
        std::vector<std::uint64_t>(num_faces, 0);
};

RayAllocation every_third_face() {
    RayAllocation plan;
    for (std::uint32_t face = 0; face < num_faces; face += 3) {
        plan.subset.push_back(face);
        plan.alike[face] = 2'000;
        const bool few = (face / 3) % 2 == 0;
        plan.uneven[face] = few ? 1'000 : 4'000;
        (few ? plan.fewer : plan.more).push_back(face);
    }
    return plan;
}

double csr_row_sum(const rad::SparseMatrix& matrix, Eigen::Index row) {
    double total = 0.0;
    for (rad::SparseMatrix::InnerIterator entry(matrix, row); entry; ++entry) {
        total += entry.value();
    }
    return total;
}

// Each row of an escape tally sums to its node's space column, and the
// total escape is the uniform trace's within 2 %.
void require_escape_rows(const rad::SparseMatrix& escape,
                         const rad::SparseMatrix& factors,
                         const rad::SparseMatrix& uniform_escape,
                         Eigen::Index nodes) {
    double uniform_total = 0.0;
    double total = 0.0;
    for (Eigen::Index row = 0; row < nodes; ++row) {
        const double row_total = csr_row_sum(escape, row);
        const double space =
            csr_value(factors, row, nodes + rad::space_column_offset);
        REQUIRE(std::abs(row_total - space) <= 1e-12 * std::abs(space));
        total += row_total;
        uniform_total += csr_row_sum(uniform_escape, row);
    }
    REQUIRE(uniform_total > 0.0);
    REQUIRE(std::abs(total - uniform_total) <= 0.02 * uniform_total);
}

}  // namespace

TEST_CASE(
    "radiative vulkan: absorptance derivatives match a same-seed central "
    "difference",
    "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const std::unique_ptr<pycanha::gmm::GeometryModel> model = make_plates();
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              optics_materials(-1, 0.0F));
    const std::vector<NodeNum> nodes = node_numbers();
    const std::vector<std::int32_t> groups = material_groups();

    const rad::NodeExchangeResult central =
        trace_without_roulette(scene, nodes, groups);
    REQUIRE(central.absorptance_derivatives.size() == 2);
    // The groups leave the factors as a trace without them makes them.
    const rad::NodeExchangeResult plain =
        trace_without_roulette(scene, nodes, {});
    REQUIRE(plain.absorptance_derivatives.empty());
    REQUIRE(csr_bit_identical(central.factors, plain.factors));

    for (std::size_t m = 0; m < optics.size(); ++m) {
        const int group = material_group.at(m);
        if (group < 0) {
            continue;
        }
        const auto shifted = static_cast<int>(m);
        scene.update_materials(optics_materials(shifted, absorptance_step));
        const rad::NodeExchangeResult up =
            trace_without_roulette(scene, nodes, {});
        scene.update_materials(optics_materials(shifted, -absorptance_step));
        const rad::NodeExchangeResult down =
            trace_without_roulette(scene, nodes, {});
        scene.update_materials(optics_materials(-1, 0.0F));
        // The step as the float rows hold it.
        const double span =
            static_cast<double>(optics.at(m)[0] + absorptance_step) -
            static_cast<double>(optics.at(m)[0] - absorptance_step);
        require_derivative_matches(central, up, down, group, span);
    }
}

TEST_CASE("radiative vulkan: absorptance derivatives add up across groups",
          "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // Each material's group split in two by face parity (four groups, the
    // most a trace takes): the halves' derivatives sum to the whole's, ray
    // for ray, since a path's score is a sum over its faces.
    const std::unique_ptr<pycanha::gmm::GeometryModel> model = make_plates();
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              optics_materials(-1, 0.0F));
    const std::vector<NodeNum> nodes = node_numbers();
    const std::vector<std::int32_t> whole = material_groups();
    std::vector<std::int32_t> halves(num_faces);
    for (std::uint32_t face = 0; face < num_faces; ++face) {
        halves[face] =
            whole[face] < 0
                ? -1
                : (2 * whole[face]) + static_cast<std::int32_t>(face % 2);
    }
    const rad::NodeExchangeResult by_whole =
        trace_without_roulette(scene, nodes, whole);
    const rad::NodeExchangeResult by_halves =
        trace_without_roulette(scene, nodes, halves);
    REQUIRE(by_halves.absorptance_derivatives.size() ==
            static_cast<std::size_t>(rad::max_absorptance_groups));
    REQUIRE(csr_bit_identical(by_whole.factors, by_halves.factors));
    for (std::size_t group = 0; group < 2; ++group) {
        require_halves_add_up(
            by_whole.absorptance_derivatives[group],
            by_halves.absorptance_derivatives[2 * group],
            by_halves.absorptance_derivatives[(2 * group) + 1], group);
    }
}

TEST_CASE("radiative vulkan: absorptance groups refuse what they cannot trace",
          "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Bench bench;
    const auto make = [&](std::span<const std::int32_t> groups,
                          const rad::AccumConfig& config) {
        return rad::NodeExchangeAccumulator(bench.scene, rad::Band::IR,
                                            bench.nodes, config, groups);
    };
    std::vector<std::int32_t> groups(num_faces, -1);
    groups[0] = 0;
    REQUIRE_NOTHROW(make(groups, {}));
    const std::vector<std::int32_t> short_groups(num_faces - 1, 0);
    require_config_refused(bench, {}, short_groups);
    groups[1] = rad::max_absorptance_groups;
    require_config_refused(bench, {}, groups);
    groups[1] = -2;
    require_config_refused(bench, {}, groups);
    groups[1] = 1;
    rad::AccumConfig tiled;
    tiled.layout = rad::AccumLayout::Tiled;
    tiled.tile_rows = 50;
    require_config_refused(bench, tiled, groups);
    // No face in a group: nothing to trace, any layout.
    const std::vector<std::int32_t> none(num_faces, -1);
    rad::NodeExchangeAccumulator acc = make(none, tiled);
    rad::TraceSettings settings;
    settings.rays_per_face = 100;
    bench.scene.accumulate_exchange(acc, settings, {});
    REQUIRE(acc.result().absorptance_derivatives.empty());
}

TEST_CASE(
    "radiative vulkan: rays per face sum to the face result with area "
    "weights",
    "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Bench bench;
    // Two ray levels, a face of every third pair given 4x the rays of the
    // others, and a face of every 13th not traced at all.
    constexpr std::uint64_t low = 1'000;
    constexpr std::uint64_t high = 4'000;
    std::vector<std::uint64_t> rays(num_faces, low);
    std::vector<std::uint32_t> many;
    std::vector<std::uint32_t> few;
    for (std::uint32_t face = 0; face < num_faces; ++face) {
        if (face % 13 == 7) {
            rays[face] = 0;
        } else if ((face / 2) % 3 == 1) {
            rays[face] = high;
            many.push_back(face);
        } else {
            few.push_back(face);
        }
    }
    rad::TraceSettings settings;
    settings.seed = 3;
    // The face rows: the larger batch first (it sets their fixed-point
    // scale), each row normalised by its own rays, the directions of a pair
    // weighed by area.
    rad::ExchangeAccumulator face(
        bench.scene, rad::Band::IR,
        with_triangulation(rad::TriangulationMode::RayDensity,
                           /*area_weights=*/true, /*keep_full=*/true));
    settings.rays_per_face = high;
    bench.scene.accumulate_exchange(face, settings, many);
    settings.rays_per_face = low;
    bench.scene.accumulate_exchange(face, settings, few);
    const Summed summed = sum_to_nodes(bench.scene, face.result(), bench.nodes);

    // The node rows, the batches in the other order: the allocation fixes
    // the weights and the scale, not the first batch.
    const auto trace = [&](rad::NodeExchangeAccumulator& acc) {
        settings.rays_per_face = low;
        bench.scene.accumulate_exchange(acc, settings, few);
        settings.rays_per_face = high;
        bench.scene.accumulate_exchange(acc, settings, many);
        return acc.result();
    };
    rad::NodeExchangeAccumulator dense(
        bench.scene, rad::Band::IR, bench.nodes,
        with_triangulation(rad::TriangulationMode::RayDensity,
                           /*area_weights=*/true, /*keep_full=*/false),
        {}, rays);
    const rad::NodeExchangeResult reference = trace(dense);
    require_matches(reference, summed);
    REQUIRE(reference.stats.rays_per_face == low);

    rad::AccumConfig config =
        with_triangulation(rad::TriangulationMode::RayDensity,
                           /*area_weights=*/true, /*keep_full=*/false);
    config.layout = rad::AccumLayout::Tiled;
    config.tile_rows = 7;
    rad::NodeExchangeAccumulator tiled(bench.scene, rad::Band::IR, bench.nodes,
                                       config, {}, rays);
    const rad::NodeExchangeResult result = trace(tiled);
    REQUIRE(csr_bit_identical(result.factors, reference.factors));
}

TEST_CASE("radiative vulkan: rays per face alike give the uniform trace",
          "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Bench bench;
    std::vector<std::uint32_t> subset;
    std::vector<std::uint64_t> rays(num_faces, 0);
    for (std::uint32_t face = 0; face < num_faces; face += 3) {
        subset.push_back(face);
        rays[face] = 2'000;
    }
    rad::TraceSettings settings;
    settings.rays_per_face = 2'000;
    settings.seed = 5;
    for (const bool area_weights : {false, true}) {
        INFO("area weights " << area_weights);
        const rad::AccumConfig config =
            with_triangulation(area_weights ? rad::TriangulationMode::RayDensity
                                            : rad::TriangulationMode::None,
                               area_weights, /*keep_full=*/false);
        rad::NodeExchangeAccumulator uniform(bench.scene, rad::Band::IR,
                                             bench.nodes, config);
        bench.scene.accumulate_exchange(uniform, settings, subset);
        rad::NodeExchangeAccumulator allocated(bench.scene, rad::Band::IR,
                                               bench.nodes, config, {}, rays);
        bench.scene.accumulate_exchange(allocated, settings, subset);
        const rad::NodeExchangeResult a = uniform.result();
        const rad::NodeExchangeResult b = allocated.result();
        REQUIRE(csr_bit_identical(b.factors, a.factors));
        REQUIRE(b.intra_node_total == a.intra_node_total);
        REQUIRE(b.stats.rays_per_face == a.stats.rays_per_face);
    }
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("radiative vulkan: node rows take the optics of their first batch",
          "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Bench bench;
    const std::array<std::array<float, 6>, 2> other_rows{gray_row(0.9F),
                                                         gray_row(0.35F)};
    rad::MaterialTable other = Bench::materials();
    for (Eigen::Index row = 0; row < other.properties.rows(); ++row) {
        for (Eigen::Index column = 0; column < 6; ++column) {
            other.properties(row, column) =
                other_rows.at(static_cast<std::size_t>(row))
                    .at(static_cast<std::size_t>(column));
        }
    }
    rad::TraceSettings settings;
    settings.rays_per_face = 2'000;
    settings.seed = 5;
    const std::vector<std::uint64_t> rays(num_faces, settings.rays_per_face);
    const rad::AccumConfig config =
        with_triangulation(rad::TriangulationMode::RayDensity,
                           /*area_weights=*/true, /*keep_full=*/false);
    // Without and with rays_per_face, which lists the emitters at once.
    for (const std::vector<std::uint64_t>& allocation :
         {std::vector<std::uint64_t>{}, rays}) {
        INFO("allocated " << !allocation.empty());
        bench.scene.update_materials(Bench::materials());
        rad::NodeExchangeAccumulator early(bench.scene, rad::Band::IR,
                                           bench.nodes, config, {}, allocation);
        bench.scene.update_materials(other);
        rad::NodeExchangeAccumulator late(bench.scene, rad::Band::IR,
                                          bench.nodes, config, {}, allocation);
        bench.scene.accumulate_exchange(early, settings);
        bench.scene.accumulate_exchange(late, settings);
        const rad::NodeExchangeResult expected = late.result();
        REQUIRE(csr_bit_identical(early.result().factors, expected.factors));

        // Read, and refused another batch, once the scene has other optics.
        bench.scene.update_materials(Bench::materials());
        REQUIRE(csr_bit_identical(early.result().factors, expected.factors));
        REQUIRE_THROWS_AS(bench.scene.accumulate_exchange(early, settings),
                          std::invalid_argument);
    }
}

TEST_CASE("radiative vulkan: a batch of faces in no node changes nothing",
          "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Bench bench;
    std::vector<std::uint32_t> outside;
    for (std::uint32_t face = 0; face < num_faces; ++face) {
        if (bench.nodes[face] == pycanha::gmm::NO_NODE) {
            outside.push_back(face);
        }
    }
    REQUIRE_FALSE(outside.empty());
    rad::TraceSettings settings;
    settings.rays_per_face = 2'000;
    settings.seed = 5;
    const rad::AccumConfig config =
        with_triangulation(rad::TriangulationMode::RayDensity,
                           /*area_weights=*/true, /*keep_full=*/false);
    rad::NodeExchangeAccumulator plain(bench.scene, rad::Band::IR, bench.nodes,
                                       config);
    rad::NodeExchangeAccumulator late(bench.scene, rad::Band::IR, bench.nodes,
                                      config);
    bench.scene.accumulate_exchange(late, settings, outside);
    REQUIRE(late.result().stats.total_rays == 0);
    bench.scene.accumulate_exchange(plain, settings);
    bench.scene.accumulate_exchange(late, settings);
    REQUIRE(csr_bit_identical(late.result().factors, plain.result().factors));
}

TEST_CASE("radiative vulkan: rays per face refuse what they cannot trace",
          "[radiative][gpu][vulkan][nodes]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    Bench bench;
    const rad::AccumConfig area =
        with_triangulation(rad::TriangulationMode::RayDensity,
                           /*area_weights=*/true, /*keep_full=*/false);
    const std::vector<std::uint64_t> short_rays(num_faces - 1, 100);
    require_config_refused(bench, area, {}, short_rays);
    const std::vector<std::uint64_t> none(num_faces, 0);
    require_config_refused(bench, area, {}, none);
    std::vector<std::uint64_t> rays(num_faces, 0);
    rays[0] = 100;
    rays[1] = 100;
    rays[2] = 400;
    // RayDensity weighing each face by its own rays: not node rows' weights.
    require_config_refused(
        bench,
        with_triangulation(rad::TriangulationMode::RayDensity,
                           /*area_weights=*/false, /*keep_full=*/false),
        {}, rays);

    rad::NodeExchangeAccumulator acc(bench.scene, rad::Band::IR, bench.nodes,
                                     area, {}, rays);
    rad::TraceSettings settings;
    settings.rays_per_face = 100;
    const std::vector<std::uint32_t> first = {0, 1};
    const std::vector<std::uint32_t> wrong_rays = {2};
    const std::vector<std::uint32_t> not_allocated = {3};
    require_emitters_refused(bench.scene, acc, settings, wrong_rays);
    require_emitters_refused(bench.scene, acc, settings, not_allocated);
    bench.scene.accumulate_exchange(acc, settings, first);
    require_emitters_refused(bench.scene, acc, settings, first);
    // Face 2 not traced yet.
    require_no_result(acc);
    settings.rays_per_face = 400;
    bench.scene.accumulate_exchange(acc, settings, wrong_rays);
    REQUIRE(acc.result().stats.rays_per_face == 100);
    // A reset accumulator traces the allocation again.
    acc.reset();
    require_no_result(acc);
    bench.scene.accumulate_exchange(acc, settings, wrong_rays);
    settings.rays_per_face = 100;
    bench.scene.accumulate_exchange(acc, settings, first);
    REQUIRE_NOTHROW(acc.result());
}

// Catch2's assertion macros expand to branches, which the complexity check
// counts against the test case.
// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE(
    "radiative vulkan: node rows tally the escapes as the face rows summed "
    "to nodes",
    "[radiative][gpu][vulkan][nodes][escape]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // The same rays in face rows and in node rows: the node tally is the
    // face tally summed to nodes, up to the float rounding of the emission
    // shares; a node row sums to the node's space bucket; and the Dense and
    // Tiled node layouts hold the same cells.
    Bench bench;
    constexpr std::uint32_t resolution = 8;
    const rad::EscapeTallyConfig tally{.resolution = resolution};
    rad::ExchangeAccumulator face(bench.scene, rad::Band::IR,
                                  rad::AccumConfig{}, tally);
    trace_two_batches(bench.scene, face, {});
    const rad::ExchangeResult face_result = face.result();
    REQUIRE(face.conservation_error() == 0);
    REQUIRE(face_result.escape.has_value());

    rad::NodeExchangeAccumulator dense(bench.scene, rad::Band::IR, bench.nodes,
                                       rad::AccumConfig{}, {}, {}, tally);
    trace_two_batches(bench.scene, dense, {});
    const rad::NodeExchangeResult node = dense.result();
    // Every escape went to the node's space cell and to one tally cell.
    REQUIRE(dense.escape_balance_error() == 0);
    REQUIRE(node.escape.has_value());
    if (!face_result.escape.has_value() || !node.escape.has_value()) {
        return;  // the REQUIREs above already failed; do not dereference
    }
    const rad::SparseMatrix& face_escape = *face_result.escape;
    const rad::SparseMatrix& node_escape = *node.escape;
    const auto nodes = static_cast<Eigen::Index>(node.nodes.size());
    const auto bins = static_cast<Eigen::Index>(resolution * resolution);
    REQUIRE(node_escape.rows() == nodes);
    REQUIRE(node_escape.cols() == bins);

    Eigen::MatrixXd summed = Eigen::MatrixXd::Zero(nodes, bins);
    for (std::uint32_t row = 0; row < num_faces; ++row) {
        if (bench.nodes[row] == pycanha::gmm::NO_NODE) {
            continue;
        }
        const auto slot = static_cast<Eigen::Index>(
            std::ranges::lower_bound(node.nodes, bench.nodes[row]) -
            node.nodes.begin());
        for (rad::SparseMatrix::InnerIterator entry(
                 face_escape, static_cast<Eigen::Index>(row));
             entry; ++entry) {
            summed(slot, entry.col()) += entry.value();
        }
    }
    double total = 0.0;
    for (Eigen::Index row = 0; row < nodes; ++row) {
        double row_total = 0.0;
        for (Eigen::Index bin = 0; bin < bins; ++bin) {
            const double actual = csr_value(node_escape, row, bin);
            INFO("node " << row << ", cell " << bin << ": " << actual
                         << " against " << summed(row, bin));
            REQUIRE(close(actual, summed(row, bin)));
            row_total += actual;
        }
        const double space =
            csr_value(node.factors, row, nodes + rad::space_column_offset);
        REQUIRE(std::abs(row_total - space) <= 1e-12 * std::abs(space));
        total += row_total;
    }
    REQUIRE(total > 0.0);

    rad::AccumConfig config;
    config.layout = rad::AccumLayout::Tiled;
    config.tile_rows = 50;
    rad::NodeExchangeAccumulator tiled(bench.scene, rad::Band::IR, bench.nodes,
                                       config, {}, {}, tally);
    trace_two_batches(bench.scene, tiled, {});
    const rad::NodeExchangeResult tiled_result = tiled.result();
    REQUIRE(tiled.escape_balance_error() == 0);
    REQUIRE(tiled_result.escape.has_value());
    if (!tiled_result.escape.has_value()) {
        return;  // the REQUIRE above already failed; do not dereference
    }
    REQUIRE(csr_bit_identical(*tiled_result.escape, node_escape));
    REQUIRE(csr_bit_identical(tiled_result.factors, node.factors));
}

TEST_CASE("radiative vulkan: node rows tally escapes with rays per face",
          "[radiative][gpu][vulkan][nodes][escape]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    // A ray of a face traced N times carries N_ref / N of the unit, and so
    // does its escape: with every face allocated the uniform rays the tally
    // is the uniform trace's to the bit; with uneven rays its rows still
    // sum exactly to the space buckets and its total escape is the uniform
    // trace's within the noise (342 faces x 1 000 to 4 000 rays, a few
    // hundred thousand escapes each: 2 % is well beyond 5 sigma of the
    // difference).
    Bench bench;
    const rad::EscapeTallyConfig tally{.resolution = 8};
    const rad::AccumConfig config =
        with_triangulation(rad::TriangulationMode::RayDensity,
                           /*area_weights=*/true, /*keep_full=*/false);
    const RayAllocation plan = every_third_face();
    rad::TraceSettings settings;
    settings.rays_per_face = 2'000;
    settings.seed = 5;
    rad::NodeExchangeAccumulator uniform(bench.scene, rad::Band::IR,
                                         bench.nodes, config, {}, {}, tally);
    bench.scene.accumulate_exchange(uniform, settings, plan.subset);
    rad::NodeExchangeAccumulator same(bench.scene, rad::Band::IR, bench.nodes,
                                      config, {}, plan.alike, tally);
    bench.scene.accumulate_exchange(same, settings, plan.subset);
    rad::NodeExchangeAccumulator allocated(bench.scene, rad::Band::IR,
                                           bench.nodes, config, {}, plan.uneven,
                                           tally);
    settings.rays_per_face = 1'000;
    bench.scene.accumulate_exchange(allocated, settings, plan.fewer);
    settings.rays_per_face = 4'000;
    bench.scene.accumulate_exchange(allocated, settings, plan.more);

    const rad::NodeExchangeResult a = uniform.result();
    const rad::NodeExchangeResult b = same.result();
    const rad::NodeExchangeResult c = allocated.result();
    REQUIRE(same.escape_balance_error() == 0);
    REQUIRE(allocated.escape_balance_error() == 0);
    REQUIRE(a.escape.has_value());
    REQUIRE(b.escape.has_value());
    REQUIRE(c.escape.has_value());
    if (!a.escape.has_value() || !b.escape.has_value() ||
        !c.escape.has_value()) {
        return;  // the REQUIREs above already failed; do not dereference
    }
    REQUIRE(csr_bit_identical(*b.escape, *a.escape));
    require_escape_rows(*c.escape, c.factors, *a.escape,
                        static_cast<Eigen::Index>(c.nodes.size()));
}
