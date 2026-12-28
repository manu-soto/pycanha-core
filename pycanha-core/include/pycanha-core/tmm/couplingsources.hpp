#pragma once

#include <Eigen/Sparse>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_set>
#include <vector>

#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"

namespace pycanha {

namespace detail {
class CouplingClaim;
class NetworkMerge;
}  // namespace detail

/**
 * Who made each stored coupling of one block (dd, db or bb) of a
 * CouplingMatrices, so that a producer knows which ones it may overwrite.
 *
 * An overwrite is final: the value and the source that were there are gone.
 *
 * Only CouplingMatrices changes it: every path that moves the stored entries
 * of a block (bulk append and merge, single inserts, compress(), node
 * removal, reorder, copy) moves their sources with them. A path that only
 * writes values through a pointer or a view leaves the sources alone.
 *
 * The sources are dense: one Origin per stored entry, in the order of the
 * block's values once the block is compressed. A coupling inserted one at a
 * time (Eigen's insert, which leaves the block uncompressed) is only
 * recorded, as (row, column, origin), and laid into place at the next
 * compress, so that a single insert stays O(1) amortised instead of shifting
 * every source after it. A user write to a stored coupling of such a block
 * is recorded in the same way.
 */
class CouplingSources {
  public:
    using SparseRowMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;
    using StorageIndex = SparseRowMatrix::StorageIndex;

    /// How the sources of a block are stored. Internal: no API chooses it.
    enum class Form : std::uint8_t {
        /// One Origin per stored entry, aligned with the block's values.
        dense,
    };

    /// The one rule of which producer may write a stored coupling: it may
    /// when the stored source ranks at most as high as the producer's. A
    /// producer can therefore always rewrite its own couplings.
    [[nodiscard]] static constexpr bool may_overwrite(Origin producer,
                                                      Origin stored) noexcept {
        return pycanha::may_overwrite(producer, stored);
    }

    [[nodiscard]] Form form() const noexcept { return _form; }

    /// The sources laid out so far, one per stored entry of the compressed
    /// block; the pending single inserts are not among them. Each may carry
    /// the formula mark: detail::origin_in() reads the source.
    [[nodiscard]] std::span<const Origin> laid_out() const noexcept {
        return _origins;
    }

    /// Couplings inserted one at a time since the block was last compressed
    /// by CouplingMatrices, whose source is not laid out yet.
    [[nodiscard]] std::size_t pending_count() const noexcept {
        return _pending.size();
    }

    /// Bytes held, reserved capacity included; those of the pending user
    /// writes are estimated from their number.
    [[nodiscard]] std::size_t memory_bytes() const noexcept;

  private:
    friend class CouplingMatrices;
    friend struct CouplingMatricesTestAccess;
    friend class detail::CouplingClaim;
    friend class detail::NetworkMerge;

    // A coupling inserted one at a time, in block coordinates.
    struct PendingInsert {
        StorageIndex row;
        StorageIndex col;
        Origin origin;
    };

    void record_insert(StorageIndex row, StorageIndex col, Origin origin) {
        _pending.push_back({.row = row, .col = col, .origin = origin});
    }

    // A user write to a stored coupling of a block whose sources are not all
    // laid out.
    void record_override(StorageIndex row, StorageIndex col);

    // Whether the sources are laid out, so that the entry at position p of
    // a compressed block has source laid_out()[p].
    [[nodiscard]] bool is_laid_out() const noexcept {
        return _pending.empty() && _pending_overrides.empty();
    }

    // Lays the pending inserts and overrides into place. `block` must be
    // compressed and hold the entries laid out before, in the same relative
    // order, plus exactly the pending ones: inserting never removes or
    // reorders a stored entry. Throws std::logic_error when it does not.
    void apply_pending(const SparseRowMatrix& block);

    // Writes `value` onto a stored coupling, given as its value `stored` and
    // its `source`, as `producer` does under `merge`. Returns false, and
    // changes nothing, when the stored source outranks the producer.
    // Otherwise the coupling takes the value and the producer as its source,
    // which keeps the formula mark; during a solve only the value changes.
    static bool write(Origin& source, double& stored, double value,
                      Origin producer, CouplingMerge merge, bool solving) {
        const Origin held = source;
        if (!may_overwrite(producer, detail::origin_in(held))) {
            return false;
        }
        if (merge == CouplingMerge::NEW) {
            return true;
        }
        if (!solving) {
            source = detail::with_mark_of(producer, held);
        }
        stored = merge == CouplingMerge::SUM ? stored + value : value;
        return true;
    }

    // The first position from `from` on whose source (without its formula
    // mark) is not `origin`, or the number of sources.
    [[nodiscard]] std::size_t find_other(Origin origin, std::size_t from) const;

    // Gives the sources one slot per entry the block stores. Grows to the
    // exact size, as Eigen grows the block's own arrays, so the sources hold
    // one byte per stored entry rather than a geometric reserve.
    void resize_to(std::size_t stored) {
        if (stored > _origins.capacity()) {
            _origins.reserve(stored);
        }
        _origins.resize(stored);
    }

    // The block holds no entry any more.
    void clear() noexcept {
        _origins.clear();
        _pending.clear();
        _pending_overrides.clear();
        _has_other_than_user.reset();
    }

    Form _form = Form::dense;
    std::vector<Origin> _origins;
    std::vector<PendingInsert> _pending;
    // The (row, column) of every user write since the sources were last laid
    // out, as one key. A set, because a coupling may be written many times.
    std::unordered_set<std::uint64_t> _pending_overrides;
    // Whether a laid-out source is not the user's; unknown until a pending
    // override asks. Without one an override changes no source.
    std::optional<bool> _has_other_than_user;
};

}  // namespace pycanha
