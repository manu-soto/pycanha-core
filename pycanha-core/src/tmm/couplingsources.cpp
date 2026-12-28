#include "pycanha-core/tmm/couplingsources.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"

namespace pycanha {

namespace {

using SparseRowMatrix = CouplingSources::SparseRowMatrix;
using StorageIndex = CouplingSources::StorageIndex;

[[nodiscard]] std::uint64_t pair_key(StorageIndex row,
                                     StorageIndex col) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(row))
            << 32U) |
           static_cast<std::uint32_t>(col);
}
[[nodiscard]] StorageIndex row_of(std::uint64_t key) noexcept {
    return static_cast<StorageIndex>(key >> 32U);
}
[[nodiscard]] StorageIndex col_of(std::uint64_t key) noexcept {
    return static_cast<StorageIndex>(static_cast<std::uint32_t>(key));
}

// The row starts and the columns of a compressed block. Eigen's nonZeros()
// reads the row starts; the storage size is what the arrays hold.
struct Pattern {
    std::span<const StorageIndex> outer;
    std::span<const StorageIndex> inner;

    explicit Pattern(const SparseRowMatrix& block)
        : outer(block.outerIndexPtr(), to_sizet(block.outerSize()) + 1U),
          inner(block.innerIndexPtr(), to_sizet(block.data().size())) {}

    // The position of an entry that must be stored.
    [[nodiscard]] std::size_t at(StorageIndex row, StorageIndex col) const {
        const auto begin = to_sizet(outer[to_sizet(row)]);
        const auto end = to_sizet(outer[to_sizet(row) + 1U]);
        const auto cols = inner.subspan(begin, end - begin);
        const auto found = std::ranges::lower_bound(cols, col);
        if (found == cols.end() || *found != col) {
            throw std::logic_error(
                "CouplingSources: the block does not store a coupling that "
                "has a pending source");
        }
        return begin + to_sizet(std::ranges::distance(cols.begin(), found));
    }
};

}  // namespace

std::size_t CouplingSources::memory_bytes() const noexcept {
    // A set entry is a list node of two words with its allocation header,
    // and about one bucket.
    constexpr std::size_t override_bytes = 5U * sizeof(void*);
    return (_origins.capacity() * sizeof(Origin)) +
           (_pending.capacity() * sizeof(PendingInsert)) +
           (_pending_overrides.size() * override_bytes);
}

void CouplingSources::record_override(StorageIndex row, StorageIndex col) {
    if (!_has_other_than_user.has_value()) {
        _has_other_than_user = find_other(Origin::user, 0U) < _origins.size();
    }
    if (*_has_other_than_user) {
        _pending_overrides.insert(pair_key(row, col));
    }
}

void CouplingSources::apply_pending(const SparseRowMatrix& block) {
    _has_other_than_user.reset();
    if (is_laid_out()) {
        return;
    }
    const auto same_position = [](const PendingInsert& lhs,
                                  const PendingInsert& rhs) {
        return lhs.row == rhs.row && lhs.col == rhs.col;
    };
    // By position; a pair recorded twice keeps the origin recorded last.
    std::ranges::stable_sort(_pending, [](const PendingInsert& lhs,
                                          const PendingInsert& rhs) {
        return lhs.row < rhs.row || (lhs.row == rhs.row && lhs.col < rhs.col);
    });
    std::size_t kept = 0;
    for (std::size_t next = 0; next < _pending.size(); ++next) {
        if (next + 1 < _pending.size() &&
            same_position(_pending[next], _pending[next + 1])) {
            continue;
        }
        _pending[kept] = _pending[next];
        ++kept;
    }
    _pending.resize(kept);

    const Pattern pattern(block);
    const std::size_t stored = pattern.inner.size();
    if (!block.isCompressed() || stored != _origins.size() + _pending.size()) {
        throw std::logic_error(
            "CouplingSources: the block does not hold the laid-out entries "
            "plus the pending inserts");
    }

    // From the last pending insert back: every source after an insert moves
    // up by the inserts after it, in runs, so nothing is overwritten before
    // it is read.
    std::size_t read_end = _origins.size();
    resize_to(stored);
    const std::span<Origin> origins(_origins);
    std::size_t write_end = stored;
    for (const PendingInsert& pending : std::views::reverse(_pending)) {
        const std::size_t position = pattern.at(pending.row, pending.col);
        if (position >= write_end || write_end - position - 1U > read_end) {
            throw std::logic_error(
                "CouplingSources: the pending inserts do not match the block");
        }
        const std::size_t moved = write_end - position - 1U;
        std::ranges::copy_backward(origins.subspan(read_end - moved, moved),
                                   origins.first(write_end).end());
        read_end -= moved;
        write_end = position;
        origins[position] = pending.origin;
    }
    if (read_end != write_end) {
        throw std::logic_error(
            "CouplingSources: the pending inserts do not match the block");
    }
    _pending.clear();

    for (const std::uint64_t key : _pending_overrides) {
        Origin& source = origins[pattern.at(row_of(key), col_of(key))];
        source = detail::with_mark_of(Origin::user, source);
    }
    // A fresh set, so that its buckets are freed as well.
    _pending_overrides = {};
}

std::size_t CouplingSources::find_other(Origin origin, std::size_t from) const {
    // Chunks of a fixed size whose differences are or-ed together, which the
    // compiler vectorises; the chunk with a difference is then searched.
    constexpr std::size_t chunk = 64U;
    const std::span<const Origin> origins(_origins);
    std::size_t position = from;
    while (position + chunk <= origins.size()) {
        const auto stored = origins.subspan(position).first<chunk>();
        const unsigned different = std::accumulate(
            stored.begin(), stored.end(), 0U,
            [origin](unsigned found, Origin source) {
                return found | static_cast<unsigned>(
                                   detail::origin_in(source) != origin);
            });
        if (different != 0U) {
            break;
        }
        position += chunk;
    }
    // Then eight at a time, each byte of the word zero where the source is
    // `origin`.
    constexpr std::size_t word = sizeof(std::uint64_t);
    constexpr std::uint64_t every_byte = 0x0101010101010101U;
    static_assert(sizeof(Origin) == 1U);
    const std::uint64_t same = every_byte * static_cast<std::uint8_t>(origin);
    const std::uint64_t without_marks = every_byte * detail::origin_bits;
    while (position + word <= origins.size()) {
        std::array<Origin, word> stored{};
        std::ranges::copy(origins.subspan(position).first<word>(),
                          stored.begin());
        const std::uint64_t different =
            (std::bit_cast<std::uint64_t>(stored) & without_marks) ^ same;
        if (different != 0U) {
            static_assert(std::endian::native == std::endian::little);
            return position +
                   (static_cast<std::size_t>(std::countr_zero(different)) / 8U);
        }
        position += word;
    }
    while (position < origins.size() &&
           detail::origin_in(origins[position]) == origin) {
        ++position;
    }
    return position;
}

}  // namespace pycanha
