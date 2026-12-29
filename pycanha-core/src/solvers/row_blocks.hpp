#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

#include "linearized_network.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/utils/thread_pool.hpp"
#include "pycanha-core/utils/threads.hpp"

namespace pycanha::solvers::detail {

/// Stored entries a thread takes at a time in the loops over a sparse
/// matrix: enough that handing out the pieces costs little against the work,
/// few enough that the threads share it evenly.
inline constexpr std::size_t entries_per_block = std::size_t{1} << 14U;

/// Below this many stored entries a loop stays on the calling thread: waking
/// the workers would cost about as much as it saves.
inline constexpr std::size_t threaded_entries = std::size_t{1} << 17U;

/// The thread count a setting stands for: pycanha::solver_threads() for 0.
[[nodiscard]] inline int resolved_threads(int threads) noexcept {
    return threads > 0 ? threads : pycanha::solver_threads();
}

/// Runs body(first, last) over consecutive pieces of [0, count) on up to
/// `threads` threads of the shared pool, or once over all of it on the
/// calling thread when the count is small. Every item must be written by
/// its own piece only; then which thread takes which piece cannot change
/// the result.
template <typename Body>
void for_each_piece(std::size_t count, int threads, const Body& body) {
    const std::size_t pieces =
        count < threaded_entries
            ? 1U
            : (count + entries_per_block - 1U) / entries_per_block;
    const auto workers = static_cast<std::size_t>(std::max(threads, 1));
    if (pieces == 1U || workers == 1U) {
        body(std::size_t{0}, count);
        return;
    }
    pycanha::detail::ThreadPool::shared().run(
        pieces, static_cast<int>(std::min(workers, pieces)),
        [&](std::size_t piece, std::size_t /*worker*/) {
            const std::size_t first = piece * entries_per_block;
            body(first, std::min(first + entries_per_block, count));
        });
}

/// Consecutive rows of a compressed row-major matrix in blocks of about
/// entries_per_block stored entries, so that the threads of a row-wise loop
/// share the work evenly however the entries are spread over the rows.
/**
 * Each block is handled by one thread and each row is worked through in
 * storage order, as a serial loop does: the values do not depend on the
 * thread count. The blocks only depend on the pattern, which is fixed when
 * they are made.
 */
class RowBlocks {
  public:
    RowBlocks() = default;

    explicit RowBlocks(const SparseMatrix& matrix) : _starts{0} {
        const Index rows = matrix.rows();
        if (to_sizet(matrix.nonZeros()) >= threaded_entries) {
            const std::span<const int> outer(matrix.outerIndexPtr(),
                                             to_sizet(rows + 1));
            Index block_start = 0;
            for (Index row = 1; row < rows; ++row) {
                if (to_sizet(outer[to_sizet(row)] -
                             outer[to_sizet(block_start)]) >=
                    entries_per_block) {
                    _starts.push_back(row);
                    block_start = row;
                }
            }
        }
        _starts.push_back(rows);
    }

    /// Runs body(first_row, end_row) for every block, on up to `threads`
    /// threads of the shared pool; once for all the rows on the calling
    /// thread when there is one block or one thread.
    template <typename Body>
    void run(int threads, const Body& body) const {
        const std::size_t blocks = _starts.size() - 1U;
        const auto workers = static_cast<std::size_t>(std::max(threads, 1));
        if (blocks <= 1U || workers == 1U) {
            body(_starts.front(), _starts.back());
            return;
        }
        pycanha::detail::ThreadPool::shared().run(
            blocks, static_cast<int>(std::min(workers, blocks)),
            [&](std::size_t block, std::size_t /*worker*/) {
                body(_starts[block], _starts[block + 1U]);
            });
    }

    /// The blocks: 1 below threaded_entries stored entries.
    [[nodiscard]] std::size_t size() const noexcept {
        return _starts.size() - 1U;
    }

  private:
    // The first row of each block, then the row count.
    std::vector<Index> _starts{0, 0};
};

}  // namespace pycanha::solvers::detail
