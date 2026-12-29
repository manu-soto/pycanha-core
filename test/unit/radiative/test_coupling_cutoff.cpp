// Tests of the coupling cut-off. The rule itself is checked exactly on small
// hand-made matrices whose values are dyadic, so every budget and every sum
// is exact and the expected matrices are written out entry by entry. Larger
// pseudo-random matrices then check the invariants the rule promises (the
// bookkeeping of every face, the budget bound, independence of the worker
// count), and a traced enclosure checks the wiring through the accumulators.

#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/cutoff.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "radiative/cutoff_impl.hpp"
#include "scene_fixtures.hpp"

namespace rad = pycanha::radiative;
namespace detail = pycanha::radiative::detail;
using radiative_fixtures::csr_bit_identical;
using radiative_fixtures::csr_value;
using radiative_fixtures::gray_row;
using radiative_fixtures::make_materials;

namespace {

using Triplet = Eigen::Triplet<double>;

constexpr auto buckets = static_cast<Eigen::Index>(rad::num_virtual_columns);

[[nodiscard]] rad::SparseMatrix matrix_of(Eigen::Index rows, Eigen::Index cols,
                                          const std::vector<Triplet>& entries) {
    rad::SparseMatrix matrix(rows, cols);
    matrix.setFromTriplets(entries.begin(), entries.end());
    matrix.makeCompressed();
    return matrix;
}

[[nodiscard]] rad::CouplingCutoff cutoff_of(
    double fraction, rad::CutoffLimit limit = rad::CutoffLimit::AtMost,
    rad::CutoffPairRule rule = rad::CutoffPairRule::EitherFace,
    rad::CutoffRemainder remainder = rad::CutoffRemainder::Lost) {
    return rad::CouplingCutoff{.fraction = fraction,
                               .limit = limit,
                               .pair_rule = rule,
                               .remainder = remainder};
}

// Four faces in the layout of an accumulator result (columns 4, 5, 6 are the
// space, inactive and lost buckets). The couplings to other faces are
//
//     H01 = 4,  H02 = 1,  H03 = 2,  H12 = 1/2,  H13 = 8,  H23 = 4,
//
// so the face sums are S0 = 7, S1 = 25/2, S2 = 11/2 and S3 = 14, and a
// quarter of each is exact. Face 0 also has a self coupling and every bucket
// is used somewhere; none of them may be ranked or touched.
[[nodiscard]] rad::SparseMatrix four_faces() {
    return matrix_of(4, 4 + buckets,
                     {{0, 0, 1.0},
                      {0, 1, 4.0},
                      {0, 2, 1.0},
                      {0, 3, 2.0},
                      {0, 4, 2.0},
                      {1, 2, 0.5},
                      {1, 3, 8.0},
                      {1, 6, 0.25},
                      {2, 3, 4.0},
                      {3, 5, 1.0}});
}

// The same couplings as a square node matrix with the space node in the
// middle, at row 2: the faces 0, 1, 2, 3 above are the nodes 0, 1, 3, 4.
// Node 0 and node 3 already couple to space; the cut-off must neither rank
// those couplings nor remove them.
[[nodiscard]] rad::SparseMatrix five_nodes() {
    return matrix_of(5, 5,
                     {{0, 0, 1.0},
                      {0, 1, 4.0},
                      {0, 2, 2.0},
                      {0, 3, 1.0},
                      {0, 4, 2.0},
                      {1, 3, 0.5},
                      {1, 4, 8.0},
                      {2, 3, 0.75},
                      {3, 4, 4.0}});
}

// The total of face `face` over everything it takes part in: its own row,
// buckets included, plus the entries of the rows above it in its column.
[[nodiscard]] double face_total(const rad::SparseMatrix& matrix,
                                Eigen::Index face) {
    double total = 0.0;
    for (rad::SparseMatrix::InnerIterator entry(matrix, face); entry; ++entry) {
        total += entry.value();
    }
    for (Eigen::Index above = 0; above < face; ++above) {
        total += csr_value(matrix, above, face);
    }
    return total;
}

// A pseudo-random upper-triangular result: about half the pairs coupled,
// values in (0, 1) with a few small negative ones (as a closure projection
// may leave), and a space and a lost entry on most rows.
[[nodiscard]] rad::SparseMatrix random_result(int faces) {
    std::uint32_t state = 20261208U;
    const auto next = [&state]() {
        state = (state * 1664525U) + 1013904223U;
        return static_cast<double>(state >> 8U) / 16777216.0;
    };
    // Triplet indices are the sparse index type, so the loops count in it.
    std::vector<Triplet> entries;
    for (int row = 0; row < faces; ++row) {
        for (int column = row + 1; column < faces; ++column) {
            const double draw = next();
            if (draw < 0.5) {
                continue;
            }
            const double value = draw < 0.52 ? -0.01 * next() : next();
            entries.emplace_back(row, column, value);
        }
        if (next() < 0.8) {
            entries.emplace_back(row, faces, next());
        }
        if (next() < 0.5) {
            entries.emplace_back(row, faces + 2, next() - 0.5);
        }
    }
    return matrix_of(faces, faces + buckets, entries);
}

}  // namespace

// NOLINTBEGIN(readability-function-cognitive-complexity)
TEST_CASE("coupling cutoff: a zero fraction changes nothing",
          "[radiative][cutoff]") {
    for (const rad::CutoffLimit limit :
         {rad::CutoffLimit::AtMost, rad::CutoffLimit::AtLeast}) {
        for (const rad::CutoffPairRule rule :
             {rad::CutoffPairRule::EitherFace,
              rad::CutoffPairRule::BothFaces}) {
            for (const rad::CutoffRemainder remainder :
                 {rad::CutoffRemainder::Lost, rad::CutoffRemainder::Space}) {
                rad::SparseMatrix matrix = four_faces();
                const rad::CutoffSummary summary = rad::cut_couplings(
                    matrix, cutoff_of(0.0, limit, rule, remainder));
                REQUIRE(summary.removed == 0);
                REQUIRE(summary.removed_total == 0.0);
                REQUIRE(csr_bit_identical(matrix, four_faces()));
            }
        }
    }
}

TEST_CASE("coupling cutoff: the default rule on four faces",
          "[radiative][cutoff]") {
    // A quarter of each face sum: face 0 can give up H02 (1 <= 7/4), face 1
    // and face 2 H12, face 3 H03 (2 <= 7/2); the next coupling of each would
    // cross its budget. Either face's mark removes, so H02, H03 and H12 go,
    // and what each face lost lands in its lost column.
    rad::SparseMatrix matrix = four_faces();
    const rad::CutoffSummary summary =
        rad::cut_couplings(matrix, cutoff_of(0.25));
    REQUIRE(summary.removed == 3);
    REQUIRE(summary.removed_total == 3.5);
    const rad::SparseMatrix expected = matrix_of(4, 4 + buckets,
                                                 {{0, 0, 1.0},
                                                  {0, 1, 4.0},
                                                  {0, 4, 2.0},
                                                  {0, 6, 3.0},
                                                  {1, 3, 8.0},
                                                  {1, 6, 0.75},
                                                  {2, 3, 4.0},
                                                  {2, 6, 1.5},
                                                  {3, 5, 1.0},
                                                  {3, 6, 2.0}});
    REQUIRE(csr_bit_identical(matrix, expected));
}

TEST_CASE("coupling cutoff: the space remainder on four faces",
          "[radiative][cutoff]") {
    rad::SparseMatrix matrix = four_faces();
    static_cast<void>(
        rad::cut_couplings(matrix, cutoff_of(0.25, rad::CutoffLimit::AtMost,
                                             rad::CutoffPairRule::EitherFace,
                                             rad::CutoffRemainder::Space)));
    const rad::SparseMatrix expected = matrix_of(4, 4 + buckets,
                                                 {{0, 0, 1.0},
                                                  {0, 1, 4.0},
                                                  {0, 4, 5.0},
                                                  {1, 3, 8.0},
                                                  {1, 4, 0.5},
                                                  {1, 6, 0.25},
                                                  {2, 3, 4.0},
                                                  {2, 4, 1.5},
                                                  {3, 4, 2.0},
                                                  {3, 5, 1.0}});
    REQUIRE(csr_bit_identical(matrix, expected));
}

TEST_CASE("coupling cutoff: both faces must agree under BothFaces",
          "[radiative][cutoff]") {
    // Only H12 is marked by both of its faces.
    rad::SparseMatrix matrix = four_faces();
    const rad::CutoffSummary summary =
        rad::cut_couplings(matrix, cutoff_of(0.25, rad::CutoffLimit::AtMost,
                                             rad::CutoffPairRule::BothFaces));
    REQUIRE(summary.removed == 1);
    REQUIRE(summary.removed_total == 0.5);
    const rad::SparseMatrix expected = matrix_of(4, 4 + buckets,
                                                 {{0, 0, 1.0},
                                                  {0, 1, 4.0},
                                                  {0, 2, 1.0},
                                                  {0, 3, 2.0},
                                                  {0, 4, 2.0},
                                                  {1, 3, 8.0},
                                                  {1, 6, 0.75},
                                                  {2, 3, 4.0},
                                                  {2, 6, 0.5},
                                                  {3, 5, 1.0}});
    REQUIRE(csr_bit_identical(matrix, expected));
}

TEST_CASE("coupling cutoff: AtLeast takes the coupling that crosses",
          "[radiative][cutoff]") {
    // Each face now also gives up the coupling that crosses its budget:
    // face 0 H02 and H03, face 1 H12 and H01, face 2 H12 and H02, face 3 H03
    // and H23. Only H13 is marked by neither face.
    rad::SparseMatrix either = four_faces();
    const rad::CutoffSummary summary =
        rad::cut_couplings(either, cutoff_of(0.25, rad::CutoffLimit::AtLeast));
    REQUIRE(summary.removed == 5);
    REQUIRE(summary.removed_total == 11.5);
    const rad::SparseMatrix expected = matrix_of(4, 4 + buckets,
                                                 {{0, 0, 1.0},
                                                  {0, 4, 2.0},
                                                  {0, 6, 7.0},
                                                  {1, 3, 8.0},
                                                  {1, 6, 4.75},
                                                  {2, 6, 5.5},
                                                  {3, 5, 1.0},
                                                  {3, 6, 6.0}});
    REQUIRE(csr_bit_identical(either, expected));

    // Marked by both faces: H02, H03 and H12 — the same set the default
    // rule removes, reached another way.
    rad::SparseMatrix both = four_faces();
    static_cast<void>(
        rad::cut_couplings(both, cutoff_of(0.25, rad::CutoffLimit::AtLeast,
                                           rad::CutoffPairRule::BothFaces)));
    rad::SparseMatrix reference = four_faces();
    static_cast<void>(rad::cut_couplings(reference, cutoff_of(0.25)));
    REQUIRE(csr_bit_identical(both, reference));
}

TEST_CASE("coupling cutoff: a node matrix keeps its space node",
          "[radiative][cutoff]") {
    // The space couplings of nodes 0 and 3 are not ranked: were they, node
    // 3 (face 2 above) would also give up its coupling of 3/4 to space.
    rad::SparseMatrix lost = five_nodes();
    const rad::CutoffSummary summary =
        rad::cut_couplings(lost, cutoff_of(0.25), /*space_node=*/2);
    REQUIRE(summary.removed == 3);
    REQUIRE(summary.removed_total == 3.5);
    // Without bucket columns the lost remainder leaves the matrix.
    REQUIRE(csr_bit_identical(lost, matrix_of(5, 5,
                                              {{0, 0, 1.0},
                                               {0, 1, 4.0},
                                               {0, 2, 2.0},
                                               {1, 4, 8.0},
                                               {2, 3, 0.75},
                                               {3, 4, 4.0}})));

    // The space remainder lands on each node's coupling to space, which for
    // the nodes after the space node is stored in the space node's row.
    rad::SparseMatrix space = five_nodes();
    static_cast<void>(rad::cut_couplings(
        space,
        cutoff_of(0.25, rad::CutoffLimit::AtMost,
                  rad::CutoffPairRule::EitherFace, rad::CutoffRemainder::Space),
        /*space_node=*/2));
    REQUIRE(csr_bit_identical(space, matrix_of(5, 5,
                                               {{0, 0, 1.0},
                                                {0, 1, 4.0},
                                                {0, 2, 5.0},
                                                {1, 2, 0.5},
                                                {1, 4, 8.0},
                                                {2, 3, 2.25},
                                                {2, 4, 2.0},
                                                {3, 4, 4.0}})));
}

TEST_CASE("coupling cutoff: a node matrix without a space node",
          "[radiative][cutoff]") {
    rad::SparseMatrix matrix = matrix_of(4, 4,
                                         {{0, 1, 4.0},
                                          {0, 2, 1.0},
                                          {0, 3, 2.0},
                                          {1, 2, 0.5},
                                          {1, 3, 8.0},
                                          {2, 3, 4.0}});
    static_cast<void>(rad::cut_couplings(matrix, cutoff_of(0.25)));
    REQUIRE(csr_bit_identical(
        matrix, matrix_of(4, 4, {{0, 1, 4.0}, {1, 3, 8.0}, {2, 3, 4.0}})));
}

TEST_CASE("coupling cutoff: what cannot be applied is refused",
          "[radiative][cutoff]") {
    const auto refused = [](rad::SparseMatrix matrix,
                            const rad::CouplingCutoff& cutoff,
                            Eigen::Index space_node = -1) {
        REQUIRE_THROWS_AS(rad::cut_couplings(matrix, cutoff, space_node),
                          std::invalid_argument);
    };
    for (const double fraction :
         {-0.1, 1.0, 2.0, std::numeric_limits<double>::quiet_NaN()}) {
        refused(four_faces(), cutoff_of(fraction));
        REQUIRE_THROWS_AS(detail::validate_cutoff(cutoff_of(fraction)),
                          std::invalid_argument);
    }
    // Neither a square matrix nor one with the bucket columns.
    refused(matrix_of(2, 3, {{0, 1, 1.0}}), cutoff_of(0.1));
    // An entry below the diagonal.
    refused(matrix_of(3, 3, {{1, 0, 1.0}, {0, 2, 1.0}}), cutoff_of(0.1));
    // A space node with the bucket layout, or out of range.
    refused(four_faces(), cutoff_of(0.1), 0);
    refused(five_nodes(), cutoff_of(0.1), 5);
    // The space remainder of a square matrix needs its space node.
    refused(five_nodes(), cutoff_of(0.1, rad::CutoffLimit::AtMost,
                                    rad::CutoffPairRule::EitherFace,
                                    rad::CutoffRemainder::Space));
    // A coupling that is not finite.
    refused(matrix_of(2, 2, {{0, 1, std::numeric_limits<double>::infinity()}}),
            cutoff_of(0.1));
}

TEST_CASE("coupling cutoff: every face keeps its total",
          "[radiative][cutoff]") {
    // The energy statement: a removed coupling is booked in a bucket of both
    // of its faces, so every face's total is what it was, up to rounding.
    const rad::SparseMatrix original = random_result(60);
    for (const rad::CutoffRemainder remainder :
         {rad::CutoffRemainder::Lost, rad::CutoffRemainder::Space}) {
        for (const rad::CutoffLimit limit :
             {rad::CutoffLimit::AtMost, rad::CutoffLimit::AtLeast}) {
            rad::SparseMatrix matrix = original;
            const rad::CutoffSummary summary = rad::cut_couplings(
                matrix, cutoff_of(0.1, limit, rad::CutoffPairRule::EitherFace,
                                  remainder));
            REQUIRE(summary.removed > 0);
            REQUIRE(original.nonZeros() - matrix.nonZeros() <=
                    static_cast<Eigen::Index>(summary.removed));
            for (Eigen::Index face = 0; face < original.rows(); ++face) {
                REQUIRE(
                    face_total(matrix, face) ==
                    Catch::Approx(face_total(original, face)).margin(1e-12));
            }
        }
    }
}

TEST_CASE("coupling cutoff: BothFaces with AtMost stays within each budget",
          "[radiative][cutoff]") {
    const rad::SparseMatrix original = random_result(60);
    const double fraction = 0.1;
    rad::SparseMatrix matrix = original;
    static_cast<void>(
        rad::cut_couplings(matrix, cutoff_of(fraction, rad::CutoffLimit::AtMost,
                                             rad::CutoffPairRule::BothFaces)));
    const Eigen::Index faces = original.rows();
    for (Eigen::Index face = 0; face < faces; ++face) {
        double sum = 0.0;
        double removed = 0.0;
        for (Eigen::Index other = 0; other < faces; ++other) {
            if (other == face) {
                continue;
            }
            const Eigen::Index row = std::min(face, other);
            const Eigen::Index col = std::max(face, other);
            const double before = csr_value(original, row, col);
            sum += std::abs(before);
            if (before != 0.0 && csr_value(matrix, row, col) == 0.0) {
                removed += std::abs(before);
            }
        }
        REQUIRE(removed <= (fraction * sum) + 1e-12);
    }
}

TEST_CASE("coupling cutoff: EitherFace removes what BothFaces removes and more",
          "[radiative][cutoff]") {
    const rad::SparseMatrix original = random_result(60);
    rad::SparseMatrix either = original;
    rad::SparseMatrix both = original;
    const rad::CutoffSummary wide = rad::cut_couplings(either, cutoff_of(0.1));
    const rad::CutoffSummary narrow =
        rad::cut_couplings(both, cutoff_of(0.1, rad::CutoffLimit::AtMost,
                                           rad::CutoffPairRule::BothFaces));
    REQUIRE(wide.removed > narrow.removed);
    const Eigen::Index faces = original.rows();
    for (Eigen::Index row = 0; row < faces; ++row) {
        for (Eigen::Index col = row + 1; col < faces; ++col) {
            if (csr_value(both, row, col) == 0.0) {
                REQUIRE(csr_value(either, row, col) == 0.0);
            }
        }
    }
}

TEST_CASE("coupling cutoff: the worker count cannot change the result",
          "[radiative][cutoff]") {
    const rad::SparseMatrix original = random_result(120);
    for (const rad::CutoffRemainder remainder :
         {rad::CutoffRemainder::Lost, rad::CutoffRemainder::Space}) {
        const rad::CouplingCutoff cutoff =
            cutoff_of(0.2, rad::CutoffLimit::AtMost,
                      rad::CutoffPairRule::EitherFace, remainder);
        rad::SparseMatrix serial = original;
        const rad::CutoffSummary reference =
            detail::cut_couplings(serial, cutoff, -1, 1);
        for (const unsigned threads : {2U, 3U, 8U}) {
            rad::SparseMatrix parallel = original;
            const rad::CutoffSummary summary =
                detail::cut_couplings(parallel, cutoff, -1, threads);
            REQUIRE(csr_bit_identical(parallel, serial));
            REQUIRE(summary.removed == reference.removed);
            REQUIRE(summary.removed_total == reference.removed_total);
        }
    }
}

namespace {

// A closed 1 x 1 x 3 box, one face per wall side, side 1 facing inward:
// the two ends (faces 0 and 2) and the four long sides (faces 4, 6, 8, 10).
// For black walls the coupling of the two ends is A F = 0.0331, about 3.3 %
// of what an end exchanges; an end and a side exchange 0.2417, so a side's
// smallest coupling is 8 % of its sum of 3.
[[nodiscard]] std::unique_ptr<pycanha::gmm::GeometryModel> make_long_box() {
    using pycanha::gmm::GeometryItem;
    using pycanha::gmm::Rectangle;
    using pycanha::gmm::ThermalMesh;
    auto model = std::make_unique<pycanha::gmm::GeometryModel>("long_box");
    const std::array<Rectangle, 6> walls{
        Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}),
        Rectangle({0.0, 0.0, 3.0}, {0.0, 1.0, 3.0}, {1.0, 0.0, 3.0}),
        Rectangle({0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 3.0}),
        Rectangle({1.0, 0.0, 0.0}, {1.0, 0.0, 3.0}, {1.0, 1.0, 0.0}),
        Rectangle({0.0, 0.0, 0.0}, {0.0, 0.0, 3.0}, {1.0, 0.0, 0.0}),
        Rectangle({0.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 3.0})};
    for (std::size_t wall = 0; wall < walls.size(); ++wall) {
        model->add(std::make_shared<GeometryItem>(
            "wall_" + std::to_string(wall), walls.at(wall), ThermalMesh{}));
    }
    return model;
}

}  // namespace

TEST_CASE("coupling cutoff: a traced enclosure loses only its weakest pair",
          "[radiative][gpu][cutoff]") {
    if (!rad::is_available()) {
        SUCCEED("no RT-capable GPU device: skipped");
        return;
    }
    const auto model = make_long_box();
    const std::array<std::array<float, 6>, 1> rows{gray_row(1.0F)};
    const std::array<int, 6> pair_rows{0, 0, 0, 0, 0, 0};
    rad::Device device = rad::Device::create();
    rad::RadiativeScene scene(device, model->mesh_parts(),
                              make_materials(rows, pair_rows));
    rad::TraceSettings settings;
    settings.rays_per_face = 20'000;
    settings.seed = 3;

    const rad::AccumConfig plain{};
    rad::AccumConfig idle;
    idle.cutoff.limit = rad::CutoffLimit::AtLeast;
    idle.cutoff.remainder = rad::CutoffRemainder::Space;
    idle.cutoff.stage = rad::CutoffStage::AfterCombining;
    rad::AccumConfig cut;
    cut.cutoff.fraction = 0.05;
    cut.cutoff.stage = rad::CutoffStage::AfterCombining;
    rad::AccumConfig own;
    own.cutoff.fraction = 0.05;

    const auto exchange = [&](const rad::AccumConfig& config) {
        rad::ExchangeAccumulator accumulator(scene, rad::Band::IR, config);
        scene.accumulate_exchange(accumulator, settings);
        return accumulator.result();
    };
    const auto view_factors = [&](const rad::AccumConfig& config) {
        rad::VfAccumulator accumulator(scene, config);
        scene.accumulate_vf(accumulator, settings);
        return accumulator.result();
    };

    const rad::ExchangeResult reference = exchange(plain);
    // Off: the same bits whatever the other switches say.
    REQUIRE(csr_bit_identical(exchange(idle).factors, reference.factors));
    REQUIRE(csr_bit_identical(view_factors(idle).vf, view_factors(plain).vf));

    // After combining: exactly the cut of the plain result, and that cut
    // removes the end-to-end coupling and nothing else.
    for (const bool vf : {false, true}) {
        const rad::SparseMatrix before =
            vf ? view_factors(plain).vf : reference.factors;
        const rad::TraceStats stats =
            vf ? view_factors(cut).stats : exchange(cut).stats;
        const rad::SparseMatrix after =
            vf ? view_factors(cut).vf : exchange(cut).factors;
        rad::SparseMatrix expected = before;
        static_cast<void>(rad::cut_couplings(expected, cut.cutoff));
        REQUIRE(csr_bit_identical(after, expected));

        const double ends = csr_value(before, 0, 2);
        REQUIRE(ends == Catch::Approx(0.0331).margin(0.004));
        REQUIRE(stats.cutoff_removed == 1);
        REQUIRE(stats.cutoff_removed_total == ends);
        REQUIRE(csr_value(after, 0, 2) == 0.0);
        for (const Eigen::Index end : {0, 2}) {
            const Eigen::Index lost = 12 + rad::lost_column_offset;
            REQUIRE(csr_value(after, end, lost) ==
                    csr_value(before, end, lost) + ends);
        }
        for (Eigen::Index row = 0; row < 12; ++row) {
            for (Eigen::Index col = row; col < 12; ++col) {
                if (row != 0 || col != 2) {
                    REQUIRE(csr_value(after, row, col) ==
                            csr_value(before, row, col));
                }
            }
        }

        // Before combining, each end gives up its own estimate of the other
        // end, so the pair goes too; nothing is booked anywhere, so every
        // other entry, buckets included, keeps its bits.
        const rad::TraceStats own_stats =
            vf ? view_factors(own).stats : exchange(own).stats;
        rad::SparseMatrix own_expected = before;
        own_expected.prune([](Eigen::Index row, Eigen::Index col, double) {
            return row != 0 || col != 2;
        });
        REQUIRE(csr_bit_identical(
            vf ? view_factors(own).vf : exchange(own).factors, own_expected));
        REQUIRE(own_stats.cutoff_removed == 2);
        REQUIRE(own_stats.cutoff_removed_total ==
                Catch::Approx(2.0 * ends).epsilon(0.15));
    }
}
// NOLINTEND(readability-function-cognitive-complexity)
