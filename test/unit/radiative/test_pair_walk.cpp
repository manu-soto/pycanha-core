// White-box tests of the sparse building blocks the exchange and view-factor
// assemblies share: the transpose of the tiled rows and the packing of the
// assembled rows into one compressed matrix. Both run on several workers;
// each must give exactly what one pass in order gives, whatever the worker
// count.

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <algorithm>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "pycanha-core/radiative/results.hpp"
#include "radiative/pair_walk.hpp"

namespace rad = pycanha::radiative;
namespace detail = pycanha::radiative::detail;

namespace {

constexpr std::size_t no_cells_every = 7;  // rows 3, 10, 17... hold no cell
constexpr std::size_t max_cells = 60;
constexpr std::uint64_t max_cell = 1000;

// Tiled rows of a scene of `faces` faces: each row holds up to a few dozen
// cells at random columns, the virtual (space and lost) columns included.
[[nodiscard]] std::vector<detail::HostCountRow> random_rows(std::size_t faces) {
    std::seed_seq seed{static_cast<unsigned>(faces)};
    std::mt19937 engine(seed);
    const std::size_t columns = detail::matrix_columns(faces);
    std::uniform_int_distribution<std::size_t> column(0, columns - 1);
    std::uniform_int_distribution<std::size_t> entries(0, max_cells);
    std::uniform_int_distribution<std::uint64_t> cell(1, max_cell);
    std::vector<detail::HostCountRow> rows(faces);
    for (std::size_t row = 0; row < faces; ++row) {
        const std::size_t count =
            row % no_cells_every == 3 ? 0 : entries(engine);
        for (std::size_t k = 0; k < count; ++k) {
            rows[row][static_cast<std::uint32_t>(column(engine))] +=
                cell(engine);
        }
    }
    return rows;
}

// The transpose as one pass over the rows in order builds it: for each real
// column, the rows that hold it, ascending, with their cells.
struct Transposed {
    std::vector<std::size_t> start;
    std::vector<std::uint32_t> row;
    std::vector<std::uint64_t> value;
};

[[nodiscard]] Transposed reference_transpose(const detail::SparseCells& cells,
                                             std::size_t faces) {
    std::vector<std::vector<std::uint32_t>> rows(faces);
    std::vector<std::vector<std::uint64_t>> values(faces);
    for (std::size_t row = 0; row < faces; ++row) {
        for (std::size_t at = cells.row_start[row];
             at < cells.row_start[row + 1]; ++at) {
            const std::uint32_t column = cells.column[at];
            if (column < faces) {
                rows[column].push_back(static_cast<std::uint32_t>(row));
                values[column].push_back(cells.value[at]);
            }
        }
    }
    Transposed out;
    out.start.push_back(0);
    for (std::size_t column = 0; column < faces; ++column) {
        out.row.insert(out.row.end(), rows[column].begin(), rows[column].end());
        out.value.insert(out.value.end(), values[column].begin(),
                         values[column].end());
        out.start.push_back(out.row.size());
    }
    return out;
}

[[nodiscard]] bool transposes_as(const detail::SparseCells& cells,
                                 const Transposed& expected) {
    return cells.transposed_start == expected.start &&
           std::ranges::equal(cells.transposed_row.span(), expected.row) &&
           std::ranges::equal(cells.transposed_value.span(), expected.value);
}

[[nodiscard]] bool same_rows(const detail::SparseCells& lhs,
                             const detail::SparseCells& rhs) {
    return lhs.row_start == rhs.row_start &&
           std::ranges::equal(lhs.column.span(), rhs.column.span()) &&
           std::ranges::equal(lhs.value.span(), rhs.value.span());
}

// A hash map of a row lists its cells in no particular order; the rows the
// tests build are maps or sorted stores alike, and must come out sorted.
[[nodiscard]] bool rows_sorted(const detail::SparseCells& cells,
                               std::size_t faces) {
    for (std::size_t row = 0; row < faces; ++row) {
        const std::size_t first = cells.row_start[row];
        if (!std::ranges::is_sorted(cells.column.span().subspan(
                first, cells.row_start[row + 1] - first))) {
            return false;
        }
    }
    return true;
}

// The worker counts whose build of `faces` random rows differs from the
// reference, rows or transpose.
[[nodiscard]] std::vector<unsigned> workers_that_differ(std::size_t faces) {
    const std::vector<detail::HostCountRow> rows = random_rows(faces);
    const detail::SparseCells serial = detail::build_sparse(rows, faces, 1);
    const Transposed expected = reference_transpose(serial, faces);
    std::vector<unsigned> differ;
    for (const unsigned threads : {1U, 2U, 3U, 7U, 16U, 1000U}) {
        const detail::SparseCells cells =
            detail::build_sparse(rows, faces, threads);
        if (!same_rows(cells, serial) || !transposes_as(cells, expected) ||
            !rows_sorted(cells, faces)) {
            differ.push_back(threads);
        }
    }
    return differ;
}

[[nodiscard]] bool same_matrix(const rad::SparseMatrix& lhs,
                               const rad::SparseMatrix& rhs) {
    if (lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols() ||
        lhs.nonZeros() != rhs.nonZeros()) {
        return false;
    }
    for (Eigen::Index row = 0; row < lhs.rows(); ++row) {
        rad::SparseMatrix::InnerIterator left(lhs, row);
        rad::SparseMatrix::InnerIterator right(rhs, row);
        for (; left && right; ++left, ++right) {
            if (left.col() != right.col() || left.value() != right.value()) {
                return false;
            }
        }
        if (left || right) {
            return false;
        }
    }
    return true;
}

// Rows of a few hundred entries at regular columns, every fifth row empty,
// and the same entries as a matrix built from triplets.
struct PackCase {
    std::vector<detail::RowEntries> rows;
    rad::SparseMatrix expected;
};

[[nodiscard]] PackCase pack_case(std::size_t row_count, Eigen::Index cols) {
    constexpr std::size_t empty_every = 5;
    constexpr std::size_t offsets = 11;
    constexpr std::size_t strides = 13;
    std::seed_seq seed{2026U};
    std::mt19937 engine(seed);
    std::uniform_real_distribution<double> value(-1.0, 1.0);
    PackCase out{.rows = std::vector<detail::RowEntries>(row_count),
                 .expected = rad::SparseMatrix(
                     static_cast<Eigen::Index>(row_count), cols)};
    std::vector<Eigen::Triplet<double>> triplets;
    for (std::size_t row = 0; row < row_count; ++row) {
        if (row % empty_every == 2) {
            continue;
        }
        const auto stride = static_cast<Eigen::Index>(1 + (row % strides));
        for (auto col = static_cast<Eigen::Index>(row % offsets); col < cols;
             col += stride) {
            const double entry = value(engine);
            out.rows[row].push(static_cast<std::size_t>(col), entry);
            triplets.emplace_back(static_cast<Eigen::Index>(row), col, entry);
        }
    }
    out.expected.setFromTriplets(triplets.begin(), triplets.end());
    return out;
}

}  // namespace

TEST_CASE(
    "radiative pair walk: the transpose lists each column's rows in order "
    "on any number of workers",
    "[radiative][assemble][pair_walk]") {
    for (const std::size_t faces :
         {std::size_t{1}, std::size_t{5}, std::size_t{97}, std::size_t{400}}) {
        CAPTURE(faces);
        CHECK(workers_that_differ(faces).empty());
    }
}

TEST_CASE("radiative pair walk: a scene without cells has an empty transpose",
          "[radiative][assemble][pair_walk]") {
    const std::vector<detail::HostCountRow> rows(6);
    const detail::SparseCells cells = detail::build_sparse(rows, 6, 4);
    REQUIRE(cells.transposed_start == std::vector<std::size_t>(7, 0));
    REQUIRE(cells.transposed_row.empty());
    REQUIRE(cells.transposed_value.empty());
}

TEST_CASE(
    "radiative pair walk: packed rows make the compressed matrix of their "
    "entries on any number of workers",
    "[radiative][assemble][pair_walk]") {
    constexpr std::size_t row_count = 300;
    constexpr Eigen::Index cols = 320;
    const PackCase data = pack_case(row_count, cols);
    for (const unsigned threads : {1U, 2U, 5U, 32U}) {
        CAPTURE(threads);
        const rad::SparseMatrix packed =
            detail::pack_rows(data.rows, cols, threads);
        CHECK(packed.isCompressed());
        CHECK(same_matrix(packed, data.expected));
    }
}

TEST_CASE("radiative pair walk: rows without entries pack to an empty matrix",
          "[radiative][assemble][pair_walk]") {
    const std::vector<detail::RowEntries> rows(4);
    const rad::SparseMatrix packed = detail::pack_rows(rows, 9, 3);
    REQUIRE(packed.rows() == 4);
    REQUIRE(packed.cols() == 9);
    REQUIRE(packed.nonZeros() == 0);
    REQUIRE(packed.isCompressed());
    const std::vector<detail::RowEntries> none;
    const rad::SparseMatrix nothing = detail::pack_rows(none, 2, 3);
    REQUIRE(nothing.rows() == 0);
    REQUIRE(nothing.nonZeros() == 0);
}
