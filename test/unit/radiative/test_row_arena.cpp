// The arena the radiative rows take their storage from, and the per-row
// bounds that let an assembly cut all of its rows from one block of it: the
// arena hands out aligned, disjoint storage from any number of threads, rows
// on it hold exactly what rows on the heap hold, and the bounds are never
// below what the pair walk emits into a row.

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <algorithm>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/utils/parallel_for.hpp"
#include "radiative/pair_walk.hpp"
#include "radiative/row_arena.hpp"

namespace rad = pycanha::radiative;
namespace detail = pycanha::radiative::detail;

namespace {

constexpr std::size_t max_cells = 40;
constexpr std::uint64_t max_cell = 1000;

[[nodiscard]] bool aligned(void* pointer, std::size_t alignment) {
    void* moved = pointer;
    std::size_t space = alignment;
    return std::align(alignment, 1, moved, space) != nullptr &&
           moved == pointer;
}

// Tiled rows of `faces` faces: a few dozen cells per row at random columns,
// virtual columns included, every seventh row empty. Cells are >= 1 and their
// sums stay far from wrapping, so every stored cell is nonzero.
[[nodiscard]] std::vector<detail::HostCountRow> random_rows(std::size_t faces) {
    std::seed_seq seed{static_cast<unsigned>(faces) + 17U};
    std::mt19937 engine(seed);
    std::uniform_int_distribution<std::size_t> column(
        0, detail::matrix_columns(faces) - 1);
    std::uniform_int_distribution<std::size_t> entries(0, max_cells);
    std::uniform_int_distribution<std::uint64_t> cell(1, max_cell);
    std::vector<detail::HostCountRow> rows(faces);
    for (std::size_t row = 0; row < faces; ++row) {
        const std::size_t count = row % 7 == 3 ? 0 : entries(engine);
        for (std::size_t k = 0; k < count; ++k) {
            rows[row][static_cast<std::uint32_t>(column(engine))] +=
                cell(engine);
        }
    }
    return rows;
}

[[nodiscard]] detail::DenseCells<std::uint64_t> dense_of(
    const std::vector<detail::HostCountRow>& rows) {
    const std::size_t faces = rows.size();
    const std::size_t cols = detail::matrix_columns(faces);
    std::vector<std::uint64_t> mapped(faces * cols, 0);
    for (std::size_t row = 0; row < faces; ++row) {
        for (const auto& [column, cell] : rows[row]) {
            mapped[(row * cols) + column] = cell;
        }
    }
    return detail::copy_dense(std::span<const std::uint64_t>(mapped), faces);
}

// Counts what the pair walk emits into each row.
struct CountingEmit {
    std::span<std::size_t> emitted;

    void pair(std::size_t row, std::size_t /*column*/,
              std::uint64_t /*forward*/, std::uint64_t /*backward*/) const {
        ++emitted[row];
    }
    void bucket(std::size_t row, std::size_t /*column*/,
                std::uint64_t /*cell*/) const {
        ++emitted[row];
    }
};

// Stores what the pair walk emits, as an assembly does.
struct PushEmit {
    std::span<detail::RowEntries> rows;

    void pair(std::size_t row, std::size_t column, std::uint64_t forward,
              std::uint64_t backward) const {
        rows[row].push(column, static_cast<double>(forward + backward),
                       static_cast<double>(forward));
    }
    void bucket(std::size_t row, std::size_t column, std::uint64_t cell) const {
        rows[row].push(column, static_cast<double>(cell), 1.0);
    }
};

[[nodiscard]] detail::AssemblyTuning tuning(unsigned threads) {
    detail::AssemblyTuning out;
    out.threads = threads;
    out.tile = 16;
    return out;
}

[[nodiscard]] bool within(std::span<const std::size_t> counts,
                          std::span<const std::size_t> bounds) {
    return std::ranges::equal(counts, bounds, std::ranges::less_equal{});
}

struct BoundCheck {
    bool sparse_pairs_hold = false;
    bool dense_pairs_hold = false;
    bool layouts_agree = false;
    bool sum_is_stored = false;
    bool cells_exact = false;
};

[[nodiscard]] BoundCheck check_bounds(std::size_t faces, unsigned threads) {
    const std::vector<detail::HostCountRow> rows = random_rows(faces);
    const detail::SparseCells sparse = detail::build_sparse(rows, faces, 3);
    const detail::DenseCells<std::uint64_t> dense = dense_of(rows);
    const detail::RowBounds bounds = detail::row_bounds(sparse, faces, threads);
    const detail::RowBounds dense_bounds =
        detail::row_bounds(dense, faces, threads);
    std::vector<std::size_t> sparse_emitted(faces, 0);
    detail::walk_sparse_pairs(sparse, faces, tuning(threads),
                              CountingEmit{.emitted = sparse_emitted});
    std::vector<std::size_t> dense_emitted(faces, 0);
    detail::walk_dense_pairs(dense, faces, tuning(threads),
                             CountingEmit{.emitted = dense_emitted});
    std::vector<std::size_t> visited(faces, 0);
    for (std::size_t row = 0; row < faces; ++row) {
        detail::visit_row(sparse, row,
                          [&](std::size_t /*column*/, std::uint64_t /*cell*/) {
                              ++visited[row];
                          });
    }
    return {.sparse_pairs_hold = within(sparse_emitted, bounds.pairs),
            .dense_pairs_hold = within(dense_emitted, dense_bounds.pairs),
            .layouts_agree = bounds.pairs == dense_bounds.pairs &&
                             bounds.cells == dense_bounds.cells,
            .sum_is_stored =
                std::accumulate(bounds.pairs.begin(), bounds.pairs.end(),
                                std::size_t{0}) == sparse.row_start[faces],
            .cells_exact = visited == bounds.cells};
}

// The rows an assembly fills, once cut from one arena block and once on the
// heap, and what that left in the arena.
struct FillCheck {
    std::size_t chunks = 0;
    bool packs_alike = false;
    bool room_reserved = false;
};

[[nodiscard]] bool same_matrix(const rad::SparseMatrix& lhs,
                               const rad::SparseMatrix& rhs) {
    if (lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols() ||
        lhs.nonZeros() != rhs.nonZeros()) {
        return false;
    }
    return std::ranges::equal(
               std::span(lhs.innerIndexPtr(),
                         static_cast<std::size_t>(lhs.nonZeros())),
               std::span(rhs.innerIndexPtr(),
                         static_cast<std::size_t>(rhs.nonZeros()))) &&
           std::ranges::equal(
               std::span(lhs.valuePtr(),
                         static_cast<std::size_t>(lhs.nonZeros())),
               std::span(rhs.valuePtr(),
                         static_cast<std::size_t>(rhs.nonZeros())));
}

[[nodiscard]] bool rows_have_room(std::span<const detail::RowEntries> rows,
                                  std::span<const std::size_t> bounds) {
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (rows[row].columns.capacity() < bounds[row] ||
            rows[row].values.capacity() < bounds[row] ||
            rows[row].variances.capacity() < bounds[row]) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] FillCheck fill_from_one_block(std::size_t faces) {
    constexpr unsigned threads = 4;
    const std::vector<detail::HostCountRow> rows = random_rows(faces);
    const detail::SparseCells sparse = detail::build_sparse(rows, faces, 2);
    const detail::RowBounds bounds = detail::row_bounds(sparse, faces, 2);
    detail::RowArena arena;
    std::vector<detail::RowEntries> on_arena(faces);
    std::vector<detail::RowEntries> full(faces);
    detail::reserve_rows(bounds, /*with_variances=*/true, arena, on_arena,
                         full);
    const bool room = rows_have_room(on_arena, bounds.pairs);
    std::vector<detail::RowEntries> on_heap(faces);
    detail::walk_sparse_pairs(sparse, faces, tuning(threads),
                              PushEmit{.rows = on_arena});
    detail::walk_sparse_pairs(sparse, faces, tuning(threads),
                              PushEmit{.rows = on_heap});
    const auto cols = static_cast<Eigen::Index>(detail::matrix_columns(faces));
    return {.chunks = arena.chunk_count(),
            .packs_alike = same_matrix(detail::pack_rows(on_arena, cols, 3),
                                       detail::pack_rows(on_heap, cols, 3)),
            .room_reserved = room};
}

// Each of `tasks` tasks allocates blocks of assorted sizes and alignments and
// fills them with its own byte; true when every block still holds its byte,
// is aligned, and the live bytes add up.
[[nodiscard]] bool concurrent_blocks_are_disjoint(detail::RowArena& arena) {
    constexpr std::size_t tasks = 64;
    constexpr std::size_t blocks = 150;
    struct Block {
        std::span<std::byte> bytes;
        std::size_t alignment = 1;
    };
    std::vector<std::vector<Block>> made(tasks);
    pycanha::utils::parallel_for_index(tasks, 8, [&](std::size_t task) {
        for (std::size_t k = 0; k < blocks; ++k) {
            const std::size_t size = 1 + (((task * 31) + (k * 17)) % 300);
            const std::size_t alignment = std::size_t{1} << (k % 5);
            auto* start =
                static_cast<std::byte*>(arena.allocate(size, alignment));
            const std::span<std::byte> bytes(start, size);
            std::ranges::fill(bytes, static_cast<std::byte>(task));
            made[task].push_back({.bytes = bytes, .alignment = alignment});
        }
    });
    std::size_t total = 0;
    for (std::size_t task = 0; task < tasks; ++task) {
        for (const Block& block : made[task]) {
            total += block.bytes.size();
            if (!aligned(block.bytes.data(), block.alignment) ||
                !std::ranges::all_of(block.bytes, [&](std::byte value) {
                    return value == static_cast<std::byte>(task);
                })) {
                return false;
            }
        }
    }
    return arena.live_bytes() == total;
}

// The same random batches added to a row on the heap and to one on `arena`.
struct RowPair {
    detail::HostCountRow heap;
    detail::HostCountRow arena;
};

void add_batches(RowPair& rows, std::size_t seed_value, std::size_t batches) {
    std::seed_seq seed{static_cast<unsigned>(seed_value)};
    std::mt19937 engine(seed);
    std::uniform_int_distribution<std::uint32_t> column(0, 199);
    std::uniform_int_distribution<std::uint64_t> cell(1, max_cell);
    for (std::size_t batch = 0; batch < batches; ++batch) {
        std::vector<std::uint64_t> dense(200, 0);
        for (std::size_t k = 0; k < 25; ++k) {
            dense[column(engine)] += cell(engine);
        }
        if (batch % 2 == 0) {
            rows.heap.add_dense(std::span<const std::uint64_t>(dense));
            rows.arena.add_dense(std::span<const std::uint64_t>(dense));
            continue;
        }
        std::vector<std::uint64_t> entries;
        for (std::uint32_t col = 0; col < dense.size(); ++col) {
            if (dense[col] != 0) {
                entries.push_back(col);
                entries.push_back(dense[col]);
            }
        }
        rows.heap.add_sparse(entries);
        rows.arena.add_sparse(entries);
    }
}

[[nodiscard]] bool same_entries(const detail::HostCountRow& lhs,
                                const detail::HostCountRow& rhs) {
    return std::ranges::equal(lhs, rhs);
}

}  // namespace

TEST_CASE("radiative row arena: blocks are aligned and grow chunk by chunk",
          "[radiative][assemble][row_arena]") {
    detail::RowArena arena;
    REQUIRE(arena.chunk_count() == 0);
    void* first = arena.allocate(3, 1);
    void* second = arena.allocate(40, 16);
    CHECK(aligned(second, 16));
    CHECK(second != first);
    CHECK(arena.chunk_count() == 1);
    // More than the first chunk holds: a second, larger one.
    void* big = arena.allocate(detail::RowArena::default_first_chunk, 8);
    CHECK(aligned(big, 8));
    CHECK(arena.chunk_count() == 2);
    CHECK(arena.live_bytes() ==
          std::size_t{43} + detail::RowArena::default_first_chunk);
    arena.deallocate(second, 40);
    CHECK(arena.abandoned_bytes() == 40);
    CHECK(arena.live_bytes() ==
          std::size_t{3} + detail::RowArena::default_first_chunk);
}

TEST_CASE("radiative row arena: a reserved total comes in one block",
          "[radiative][assemble][row_arena]") {
    constexpr std::size_t pieces = 1000;
    constexpr std::size_t piece = 24;
    detail::RowArena arena;
    // Every piece may need up to an alignment of padding.
    arena.reserve(pieces * (piece + alignof(double)));
    for (std::size_t k = 0; k < pieces; ++k) {
        CHECK(aligned(arena.allocate(piece - (k % 3), alignof(double)),
                      alignof(double)));
    }
    REQUIRE(arena.chunk_count() == 1);
}

TEST_CASE(
    "radiative row arena: rewinding waits for every block and keeps the "
    "largest chunk",
    "[radiative][assemble][row_arena]") {
    detail::RowArena arena;
    constexpr std::size_t big_bytes = 4 * detail::RowArena::default_first_chunk;
    void* little_block = arena.allocate(64, 8);
    void* big_block = arena.allocate(big_bytes, 8);
    const std::size_t largest =
        arena.reserved_bytes() - detail::RowArena::default_first_chunk;
    CHECK_FALSE(arena.rewind());
    CHECK(arena.chunk_count() == 2);
    arena.deallocate(little_block, 64);
    arena.deallocate(big_block, big_bytes);
    REQUIRE(arena.rewind());
    CHECK(arena.chunk_count() == 1);
    CHECK(arena.reserved_bytes() == largest);
    CHECK(arena.live_bytes() == 0);
    CHECK(arena.abandoned_bytes() == 0);
    // Starts over at the beginning of the kept chunk.
    CHECK(arena.allocate(16, 8) != nullptr);
    CHECK(arena.chunk_count() == 1);
}

TEST_CASE("radiative row arena: many threads get disjoint blocks",
          "[radiative][assemble][row_arena]") {
    detail::RowArena arena;
    REQUIRE(concurrent_blocks_are_disjoint(arena));
    CHECK(arena.chunk_count() >= 1);
}

TEST_CASE(
    "radiative row arena: a vector on the arena keeps it when moved and "
    "leaves it when copied",
    "[radiative][assemble][row_arena]") {
    detail::RowArena arena;
    using Vector = std::vector<int, detail::ArenaAllocator<int>>;
    {
        Vector values{detail::ArenaAllocator<int>(&arena)};
        for (int k = 0; k < 1000; ++k) {
            values.push_back(k);
        }
        CHECK(arena.live_bytes() >= std::size_t{1000} * sizeof(int));
        const Vector copy(values);
        CHECK(copy.get_allocator().arena() == nullptr);
        CHECK(std::ranges::equal(copy, values));
        Vector moved;
        moved = std::move(values);
        CHECK(moved.get_allocator().arena() == &arena);
    }
    // Checked only once the containers are gone: a checked standard library
    // keeps some bookkeeping per container with its allocator.
    CHECK(arena.live_bytes() == 0);
}

TEST_CASE(
    "radiative row arena: a host row on the arena holds what one on the heap "
    "holds, batch after batch",
    "[radiative][assemble][row_arena]") {
    detail::RowArena arena;
    {
        RowPair rows{.heap = detail::HostCountRow(),
                     .arena = detail::HostCountRow(arena)};
        add_batches(rows, 5, 9);
        REQUIRE(same_entries(rows.heap, rows.arena));
        // Each batch after the first moved the row and left the old block.
        CHECK(arena.abandoned_bytes() > 0);
        const std::size_t held = arena.live_bytes();
        rows.arena.clear();
        CHECK(rows.arena.empty());
        CHECK(arena.live_bytes() < held);
    }
    CHECK(arena.live_bytes() == 0);
}

TEST_CASE(
    "radiative row arena: an accumulator's rows move to a fresh arena once "
    "their left-overs outweigh them",
    "[radiative][assemble][row_arena]") {
    constexpr std::size_t count = 40;
    detail::HostRows rows;
    rows.resize(count);
    std::vector<RowPair> expected(count);
    for (std::size_t row = 0; row < count; ++row) {
        RowPair pair{.heap = detail::HostCountRow(),
                     .arena = std::move(rows[row])};
        add_batches(pair, row, 8);
        rows[row] = std::move(pair.arena);
        expected[row].heap = std::move(pair.heap);
    }
    REQUIRE(rows.arena().abandoned_bytes() > rows.arena().live_bytes());
    // Below the floor nothing moves.
    rows.compact(3);
    CHECK(rows.arena().abandoned_bytes() > 0);
    rows.compact(3, 0);
    // Nothing of the rows is left behind any more (a checked standard
    // library's bookkeeping aside).
    CHECK(rows.arena().abandoned_bytes() < rows.arena().live_bytes());
    CHECK(rows.arena().chunk_count() == 1);
    for (std::size_t row = 0; row < count; ++row) {
        CAPTURE(row);
        CHECK(same_entries(rows[row], expected[row].heap));
    }
    rows.clear();
    CHECK(rows.size() == count);
    CHECK(std::ranges::all_of(
        rows.rows(), [](const detail::HostCountRow& r) { return r.empty(); }));
    // Rewound: one chunk, nothing given up yet.
    CHECK(rows.arena().abandoned_bytes() == 0);
    CHECK(rows.arena().chunk_count() <= 1);
}

TEST_CASE(
    "radiative row arena: the row bounds hold what the pair walk emits, in "
    "both layouts",
    "[radiative][assemble][row_arena]") {
    for (const std::size_t faces :
         {std::size_t{1}, std::size_t{2}, std::size_t{9}, std::size_t{70},
          std::size_t{300}}) {
        for (const unsigned threads : {1U, 4U}) {
            CAPTURE(faces, threads);
            const BoundCheck check = check_bounds(faces, threads);
            CHECK(check.sparse_pairs_hold);
            CHECK(check.dense_pairs_hold);
            CHECK(check.layouts_agree);
            CHECK(check.sum_is_stored);
            CHECK(check.cells_exact);
        }
    }
}

TEST_CASE(
    "radiative row arena: an assembly's rows fit in one block and pack to "
    "the matrix heap rows make",
    "[radiative][assemble][row_arena]") {
    for (const std::size_t faces : {std::size_t{3}, std::size_t{150}}) {
        CAPTURE(faces);
        const FillCheck check = fill_from_one_block(faces);
        CHECK(check.room_reserved);
        CHECK(check.chunks == 1);
        CHECK(check.packs_alike);
    }
}
