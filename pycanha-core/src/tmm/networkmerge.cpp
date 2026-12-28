#include "pycanha-core/tmm/networkmerge.hpp"

#include <spdlog/spdlog.h>

#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula_shape.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/couplingsources.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/nodesources.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace pycanha::detail {

namespace {

using SpMat = CouplingMatrices::SparseRowMatrix;
using StorageIndex = CouplingMatrices::StorageIndex;

// How many items an exception message names.
constexpr std::size_t quoted_items = 5;

// The first items of a list and how many there are, as text.
[[nodiscard]] std::string quote(std::span<const std::string> items) {
    std::string text;
    for (std::size_t item = 0; item < std::min(items.size(), quoted_items);
         ++item) {
        text += (item == 0U ? "" : ", ") + items[item];
    }
    if (items.size() > quoted_items) {
        text += ", ...";
    }
    return text;
}

// The new network, by node position over all batches.
class Generated {
  public:
    Generated(std::span<const NodeBatch> batches,
              std::span<const CouplingChunk> chunks)
        : _batches(batches), _chunks(chunks), _starts(batches.size() + 1U) {
        for (std::size_t batch = 0; batch < batches.size(); ++batch) {
            _starts[batch + 1U] =
                _starts[batch] + batches[batch].numbers.size();
        }
    }

    [[nodiscard]] std::size_t size() const noexcept { return _starts.back(); }
    [[nodiscard]] std::span<const NodeBatch> batches() const noexcept {
        return _batches;
    }
    [[nodiscard]] std::span<const CouplingChunk> chunks() const noexcept {
        return _chunks;
    }
    [[nodiscard]] std::size_t start(std::size_t batch) const {
        return _starts[batch];
    }
    [[nodiscard]] std::size_t coupling_count() const noexcept {
        return std::accumulate(
            _chunks.begin(), _chunks.end(), std::size_t{0},
            [](std::size_t count, const CouplingChunk& chunk) {
                return count + chunk.values.size();
            });
    }

    // The batch and the position in it of node `node`.
    [[nodiscard]] std::pair<std::size_t, std::size_t> locate(
        std::size_t node) const {
        const auto after = std::ranges::upper_bound(_starts, node);
        const auto batch =
            static_cast<std::size_t>(std::distance(_starts.begin(), after)) -
            1U;
        return {batch, node - _starts[batch]};
    }
    [[nodiscard]] NodeNum number(std::size_t node) const {
        const auto [batch, local] = locate(node);
        return _batches[batch].numbers[local];
    }
    // Calls `visit(node, batch, local)` for every node, in order.
    template <typename Visit>
    void for_each_node(const Visit& visit) const {
        for (std::size_t batch = 0; batch < _batches.size(); ++batch) {
            for (std::size_t local = 0; local < _batches[batch].numbers.size();
                 ++local) {
                visit(_starts[batch] + local, batch, local);
            }
        }
    }
    // The position of the node with this number, if the network makes it:
    // a binary search over every node, the numbers being sorted.
    [[nodiscard]] std::optional<std::size_t> find(NodeNum number) const {
        std::size_t low = 0U;
        std::size_t high = size();
        while (low < high) {
            const std::size_t middle = low + ((high - low) / 2U);
            if (this->number(middle) < number) {
                low = middle + 1U;
            } else {
                high = middle;
            }
        }
        if (low < size() && this->number(low) == number) {
            return low;
        }
        return std::nullopt;
    }
    // Whether the network couples its nodes at positions `first` and
    // `second`.
    [[nodiscard]] bool couples(std::size_t first, std::size_t second) const {
        const auto low = std::min(first, second);
        const auto high = std::max(first, second);
        const auto [batch, local_low] = locate(low);
        if (high >= _starts[batch + 1U]) {
            return false;
        }
        const auto local_high = high - _starts[batch];
        const std::span<const std::int32_t> firsts = _chunks[batch].idx_1;
        const std::span<const std::int32_t> seconds = _chunks[batch].idx_2;
        const auto first_local = static_cast<std::int32_t>(local_low);
        const auto begin = static_cast<std::size_t>(
            std::ranges::lower_bound(firsts, first_local) - firsts.begin());
        const auto end = static_cast<std::size_t>(
            std::ranges::upper_bound(firsts, first_local) - firsts.begin());
        return std::ranges::binary_search(
            seconds.subspan(begin, end - begin),
            static_cast<std::int32_t>(local_high));
    }

    // Why the network is malformed (see merge_generated_network), if it is.
    [[nodiscard]] std::optional<std::string> problem(Origin source) const {
        if (_chunks.size() != _batches.size()) {
            return "one coupling chunk per node batch is needed";
        }
        std::optional<NodeNum> previous;
        for (std::size_t batch = 0; batch < _batches.size(); ++batch) {
            if (auto found = batch_problem(batch, source, previous)) {
                return found;
            }
            if (!_batches[batch].numbers.empty()) {
                previous = _batches[batch].numbers.back();
            }
            if (auto found = chunk_problem(batch)) {
                return found;
            }
        }
        return std::nullopt;
    }

  private:
    [[nodiscard]] std::optional<std::string> batch_problem(
        std::size_t batch, Origin source,
        std::optional<NodeNum> previous) const {
        const NodeBatch& nodes = _batches[batch];
        const std::string where = "batch " + std::to_string(batch);
        if (nodes.type != 'D' || nodes.source != source) {
            return where + " is not of diffusive nodes of the generator";
        }
        const std::array<std::span<const double>, 5> columns{
            nodes.temperature, nodes.capacity, nodes.fx, nodes.fy, nodes.fz};
        const bool mismatched = std::ranges::any_of(
            columns, [&nodes](std::span<const double> column) {
                return column.size() != nodes.numbers.size();
            });
        const bool other_columns = !nodes.qs.empty() || !nodes.qa.empty() ||
                                   !nodes.qe.empty() || !nodes.qi.empty() ||
                                   !nodes.qr.empty() || !nodes.a.empty() ||
                                   !nodes.eps.empty() || !nodes.aph.empty();
        if (mismatched || other_columns) {
            return where +
                   " does not give exactly the temperature, the capacity and "
                   "the position of each of its nodes";
        }
        for (const NodeNum node_number : nodes.numbers) {
            if (!is_valid_node_num(node_number) ||
                (previous.has_value() && node_number <= *previous)) {
                return where + ": node " + std::to_string(node_number) +
                       " is out of range, repeated or out of order";
            }
            previous = node_number;
        }
        return std::nullopt;
    }

    [[nodiscard]] std::optional<std::string> chunk_problem(
        std::size_t batch) const {
        const CouplingChunk& chunk = _chunks[batch];
        const auto batch_size =
            static_cast<std::int64_t>(_batches[batch].numbers.size());
        const std::string where = "chunk " + std::to_string(batch);
        if (chunk.idx_2.size() != chunk.idx_1.size() ||
            chunk.values.size() != chunk.idx_1.size() ||
            std::cmp_not_equal(chunk.offset, _starts[batch])) {
            return where + " does not match its batch";
        }
        for (std::size_t entry = 0; entry < chunk.idx_1.size(); ++entry) {
            const std::int32_t first = chunk.idx_1[entry];
            const std::int32_t second = chunk.idx_2[entry];
            const bool ordered = entry == 0U ||
                                 first > chunk.idx_1[entry - 1U] ||
                                 (first == chunk.idx_1[entry - 1U] &&
                                  second > chunk.idx_2[entry - 1U]);
            const double value = chunk.values[entry];
            if (first < 0 || second <= first || second >= batch_size ||
                !ordered || !std::isfinite(value) || value < 0.0) {
                return where + ", entry " + std::to_string(entry) +
                       ": bad index or value, or out of order";
            }
        }
        return std::nullopt;
    }

    std::span<const NodeBatch> _batches;
    std::span<const CouplingChunk> _chunks;
    // Position of the first node of each batch, and the total at the end.
    std::vector<std::size_t> _starts;
};

// One coupling of a block, in block coordinates.
struct BlockEntry {
    StorageIndex row;
    StorageIndex col;
    double value;
};

// The new network's couplings between two diffusive nodes, in the storage
// order of the dd block, read from the chunks one entry at a time.
class DiffusiveEntries {
  public:
    DiffusiveEntries(const Generated& generated,
                     std::span<const Index> final_index, Index diff_count)
        : _generated(&generated), _final(final_index), _diff_count(diff_count) {
        settle();
    }

    [[nodiscard]] bool done() const noexcept {
        return _chunk >= _generated->chunks().size();
    }
    [[nodiscard]] const BlockEntry& peek() const noexcept { return _current; }
    void next() {
        ++_entry;
        settle();
    }

  private:
    // Moves to the first entry from the current one on whose two nodes are
    // diffusive.
    void settle() {
        const auto chunks = _generated->chunks();
        while (_chunk < chunks.size()) {
            const CouplingChunk& chunk = chunks[_chunk];
            const std::size_t start = _generated->start(_chunk);
            for (; _entry < chunk.idx_1.size(); ++_entry) {
                const Index first = _final[start + static_cast<std::size_t>(
                                                       chunk.idx_1[_entry])];
                const Index second = _final[start + static_cast<std::size_t>(
                                                        chunk.idx_2[_entry])];
                if (first < _diff_count && second < _diff_count) {
                    _current = {.row = static_cast<StorageIndex>(first),
                                .col = static_cast<StorageIndex>(second),
                                .value = chunk.values[_entry]};
                    return;
                }
            }
            ++_chunk;
            _entry = 0U;
        }
    }

    const Generated* _generated;
    std::span<const Index> _final;
    Index _diff_count;
    std::size_t _chunk = 0U;
    std::size_t _entry = 0U;
    BlockEntry _current{.row = 0, .col = 0, .value = 0.0};
};

// Entries already sorted in storage order, read one at a time.
class SortedEntries {
  public:
    explicit SortedEntries(std::span<const BlockEntry> entries)
        : _entries(entries) {}

    [[nodiscard]] bool done() const noexcept {
        return _next >= _entries.size();
    }
    [[nodiscard]] const BlockEntry& peek() const { return _entries[_next]; }
    void next() noexcept { ++_next; }

  private:
    std::span<const BlockEntry> _entries;
    std::size_t _next = 0U;
};

// What a merge of a block counts.
struct BlockTally {
    std::size_t added = 0U;
    std::size_t removed = 0U;
    std::size_t user_kept = 0U;
    std::size_t file_kept = 0U;
    std::size_t replaced = 0U;
};

// What a generator does with a stored value it meets.
enum class Meeting : std::uint8_t { WRITE, KEEP, REPLACE };

// The rule for a stored value made by `stored` that the generator `source`
// makes again; `zero` says whether the stored value is 0.
[[nodiscard]] Meeting meet(Origin source, Origin stored, ExistingValues values,
                           bool zero) noexcept {
    if (may_overwrite(source, stored)) {
        return Meeting::WRITE;
    }
    switch (values) {
        case ExistingValues::keep:
            return Meeting::KEEP;
        case ExistingValues::replace_zero:
            return zero ? Meeting::REPLACE : Meeting::KEEP;
        case ExistingValues::replace_all:
            break;
    }
    return Meeting::REPLACE;
}

// Counts a value kept or replaced at a meeting.
void tally_meeting(Meeting meeting, Origin stored, std::size_t& user_kept,
                   std::size_t& file_kept, std::size_t& replaced) noexcept {
    if (meeting == Meeting::REPLACE) {
        ++replaced;
    } else if (meeting == Meeting::KEEP) {
        ++(rank(stored) == OriginRank::user ? user_kept : file_kept);
    }
}

// How a merge treats the stored entries of a block, and what it counts
// (nothing when `tally` is null).
struct MergeRule {
    Origin source;
    ExistingValues values;
    BlockTally* tally;
};

// A stored entry the generator does not make again: it stays, unless the
// generator made it.
template <typename Emit>
void keep_stored(const MergeRule& rule, StorageIndex col, double value,
                 Origin made_by, const Emit& emit) {
    if (origin_in(made_by) != rule.source) {
        emit(col, value, made_by);
    } else if (rule.tally != nullptr) {
        ++rule.tally->removed;
    }
}

// A stored entry the generator makes again, with `value`: met as meet()
// says.
template <typename Emit>
void meet_stored(const MergeRule& rule, StorageIndex col, double stored,
                 Origin made_by, double value, const Emit& emit) {
    const Origin maker = origin_in(made_by);
    const Meeting meeting =
        meet(rule.source, maker, rule.values, stored == 0.0);
    if (rule.tally != nullptr) {
        tally_meeting(meeting, maker, rule.tally->user_kept,
                      rule.tally->file_kept, rule.tally->replaced);
    }
    if (meeting == Meeting::KEEP) {
        emit(col, stored, made_by);
    } else {
        emit(col, value, with_mark_of(rule.source, made_by));
    }
}

// One row of a block: its stored entries [position, row_end) merged with the
// generator's entries of the row, in column order.
template <typename Entries, typename Emit>
void merge_row(std::span<const StorageIndex> inner,
               std::span<const double> stored_values,
               std::span<const Origin> origins, std::size_t position,
               std::size_t row_end, Index row, Entries& entries,
               const MergeRule& rule, const Emit& emit) {
    const auto has_new = [&entries, row] {
        return !entries.done() && entries.peek().row == row;
    };
    while (position < row_end || has_new()) {
        if (position < row_end &&
            (!has_new() || inner[position] < entries.peek().col)) {
            keep_stored(rule, inner[position], stored_values[position],
                        origins[position], emit);
            ++position;
            continue;
        }
        const BlockEntry& entry = entries.peek();
        if (position < row_end && inner[position] == entry.col) {
            meet_stored(rule, entry.col, stored_values[position],
                        origins[position], entry.value, emit);
            ++position;
        } else {
            if (rule.tally != nullptr) {
                ++rule.tally->added;
            }
            emit(entry.col, entry.value, rule.source);
        }
        entries.next();
    }
}

// One block of stored couplings merged with the generator's entries of that
// block, both in storage order: `emit(col, value, origin)` gets every entry
// of the merged block, row by row, and `end_row(row)` closes each row.
// Stored entries of the generator that it does not make again go; a stored
// value it makes again is met as meet() says. Returns false when some of the
// generator's entries lie outside the rows, or out of order.
template <typename Entries, typename Emit, typename EndRow>
[[nodiscard]] bool merge_block(const SpMat& stored,
                               std::span<const Origin> origins, Entries entries,
                               const MergeRule& rule, const Emit& emit,
                               const EndRow& end_row) {
    const std::span<const StorageIndex> outer(
        stored.outerIndexPtr(),
        static_cast<std::size_t>(stored.outerSize()) + 1U);
    const std::span<const StorageIndex> inner(
        stored.innerIndexPtr(), static_cast<std::size_t>(stored.nonZeros()));
    const std::span<const double> stored_values(
        stored.valuePtr(), static_cast<std::size_t>(stored.nonZeros()));
    for (Index row = 0; row < stored.outerSize(); ++row) {
        merge_row(inner, stored_values, origins,
                  static_cast<std::size_t>(outer[to_sizet(row)]),
                  static_cast<std::size_t>(outer[to_sizet(row) + 1U]), row,
                  entries, rule, emit);
        end_row(row);
    }
    return entries.done();
}

// The merged block, built in new storage in two passes: one sizes the rows,
// the other writes them.
template <typename Entries>
void merged_block(const SpMat& stored, std::span<const Origin> origins,
                  const Entries& entries, Origin source, ExistingValues values,
                  BlockTally& tally, SpMat& merged,
                  std::vector<Origin>& merged_origins) {
    merged = SpMat(stored.rows(), stored.cols());
    const std::span<StorageIndex> outer(
        merged.outerIndexPtr(),
        static_cast<std::size_t>(merged.outerSize()) + 1U);
    StorageIndex count = 0;
    const bool complete = merge_block(
        stored, origins, entries,
        MergeRule{.source = source, .values = values, .tally = nullptr},
        [&count](StorageIndex /*col*/, double /*value*/, Origin /*origin*/) {
            ++count;
        },
        [&outer, &count](Index row) { outer[to_sizet(row) + 1U] = count; });
    if (!complete) {
        throw std::logic_error(
            "a generated coupling lies outside its block or out of order");
    }

    merged.resizeNonZeros(count);
    merged_origins.resize(static_cast<std::size_t>(count));
    const std::span<StorageIndex> inner(merged.innerIndexPtr(),
                                        static_cast<std::size_t>(count));
    const std::span<double> merged_values(merged.valuePtr(),
                                          static_cast<std::size_t>(count));
    std::size_t write = 0U;
    static_cast<void>(merge_block(
        stored, origins, entries,
        MergeRule{.source = source, .values = values, .tally = &tally},
        [&](StorageIndex col, double value, Origin origin) {
            inner[write] = col;
            merged_values[write] = value;
            merged_origins[write] = origin;
            ++write;
        },
        [](Index /*row*/) {}));
}

// Calls `visit(position, value)` for every one of the generator's entries of
// a block, in storage order, with its position in the block's storage.
// Returns false, without visiting the rest, at the first entry the block does
// not store. Only the rows of those entries are read.
template <typename Entries, typename Visit>
[[nodiscard]] bool visit_stored(const SpMat& stored, Entries entries,
                                const Visit& visit) {
    const std::span<const StorageIndex> outer(
        stored.outerIndexPtr(),
        static_cast<std::size_t>(stored.outerSize()) + 1U);
    const std::span<const StorageIndex> inner(
        stored.innerIndexPtr(), static_cast<std::size_t>(stored.nonZeros()));
    StorageIndex row = -1;
    std::size_t position = 0U;
    std::size_t row_end = 0U;
    for (; !entries.done(); entries.next()) {
        const BlockEntry& entry = entries.peek();
        if (entry.row != row) {
            row = entry.row;
            position = static_cast<std::size_t>(outer[to_sizet(row)]);
            row_end = static_cast<std::size_t>(outer[to_sizet(row) + 1U]);
        }
        while (position < row_end && inner[position] < entry.col) {
            ++position;
        }
        if (position == row_end || inner[position] != entry.col) {
            return false;
        }
        visit(position, entry.value);
        ++position;
    }
    return true;
}

// Writes values into a sparse attribute in place while they come by
// increasing index and each meets a stored entry and stays stored, or meets
// none and is not stored (at or below ZERO_THR_ATTR in magnitude). The
// attribute must not change while it is in use.
class SparseCursor {
  public:
    explicit SparseCursor(Eigen::SparseVector<double>& sparse)
        : _indices(sparse.innerIndexPtr(),
                   static_cast<std::size_t>(sparse.nonZeros())),
          _values(sparse.valuePtr(),
                  static_cast<std::size_t>(sparse.nonZeros())) {}

    // Whether the value at `index` now is `value`; false when it needs an
    // entry added or removed, or comes out of order (see write_sparse).
    [[nodiscard]] bool write(Index index, double value) {
        if (index < _last) {
            return false;
        }
        _last = index;
        while (_cursor < _indices.size() && _indices[_cursor] < index) {
            ++_cursor;
        }
        const bool found =
            _cursor < _indices.size() && _indices[_cursor] == index;
        const bool stored = std::abs(value) > ZERO_THR_ATTR;
        if (found && stored) {
            _values[_cursor] = value;
        }
        return found == stored;
    }

  private:
    std::span<const int> _indices;
    std::span<double> _values;
    std::size_t _cursor = 0U;
    Index _last = -1;
};

// Writes `updates` (by increasing index, each index once) into a sparse
// attribute: a value at or below ZERO_THR_ATTR in magnitude is not stored.
// In place when every update meets a stored entry and is stored, or meets
// none and is not; rebuilt in one pass otherwise.
void write_sparse(Eigen::SparseVector<double>& sparse,
                  std::span<const std::pair<Index, double>> updates) {
    const auto stored = static_cast<std::size_t>(sparse.nonZeros());
    const std::span<const int> indices(sparse.innerIndexPtr(), stored);
    const std::span<double> values(sparse.valuePtr(), stored);
    std::size_t cursor = 0U;
    bool in_place = true;
    for (const auto& [index, value] : updates) {
        while (cursor < stored && indices[cursor] < index) {
            ++cursor;
        }
        const bool found = cursor < stored && indices[cursor] == index;
        const bool kept = std::abs(value) > ZERO_THR_ATTR;
        if (found != kept) {
            in_place = false;
            break;
        }
        if (found) {
            values[cursor] = value;
        }
    }
    if (in_place) {
        return;
    }
    Eigen::SparseVector<double> rebuilt(sparse.size());
    rebuilt.reserve(sparse.nonZeros() + to_idx(updates.size()));
    std::size_t next = 0U;
    for (std::size_t entry = 0U; entry < stored || next < updates.size();) {
        const Index old_index =
            entry < stored ? Index{indices[entry]} : sparse.size();
        const Index new_index =
            next < updates.size() ? updates[next].first : sparse.size();
        if (old_index < new_index) {
            rebuilt.insertBack(old_index) = values[entry];
            ++entry;
            continue;
        }
        const double value = updates[next].second;
        if (std::abs(value) > ZERO_THR_ATTR) {
            rebuilt.insertBack(new_index) = value;
        }
        entry += old_index == new_index ? 1U : 0U;
        ++next;
    }
    sparse.swap(rebuilt);
}

}  // namespace

// The merge of one call: every check, then every write.
class NetworkMerge {
  public:
    NetworkMerge(ThermalMathematicalModel& tmm,
                 std::span<const NodeBatch> nodes,
                 std::span<const CouplingChunk> couplings, Origin source,
                 const ExistingDataOptions& options, std::string_view caller)
        : _tmm(&tmm),
          _nodes(&tmm.nodes()),
          _formulas(&tmm.formulas()),
          _generated(nodes, couplings),
          _source(source),
          _options(options),
          _caller(caller) {}

    ExistingDataReport run() {
        check_call();
        find_couplings();
        plan_nodes();
        _report.in_place = same_pattern();
        check_removed_couplings();
        plan_formulas();
        refuse();

        _report.merged = true;
        write_formulas();
        write_nodes();
        // Without a node added or removed, every node keeps its index.
        _final = _report.nodes_added + _report.nodes_removed == 0U
                     ? std::move(_match)
                     : final_indices();
        update_made_nodes();
        update_released_nodes();
        if (_report.in_place) {
            write_conductive();
        } else {
            merge_conductive();
        }
        log_lists();
        return _report;
    }

  private:
    // ----- checks, nothing written ---------------------------------------

    void check_call() const {
        if (_nodes->solving()) {
            throw std::logic_error(std::string(_caller) +
                                   ": the network cannot be rebuilt during a "
                                   "solve");
        }
        if (const auto problem = _generated.problem(_source)) {
            throw std::logic_error(
                std::string(_caller) +
                ": malformed generated network: " + *problem);
        }
    }

    // The conductive couplings, which the merge rewrites, and every other
    // coupling container of the nodes, which follows them.
    void find_couplings() {
        const CouplingMatrices* conductive =
            &_tmm->conductive_couplings().matrices();
        const CouplingMatrices* radiative =
            &_tmm->radiative_couplings().matrices();
        // Compressed, so that their sources line up with their values; not
        // sized to the nodes, which an empty block would pay for nothing.
        for (Couplings* observer = _nodes->_first_observer; observer != nullptr;
             observer = observer->_next_observer) {
            for (int block_id = 0; block_id < 3; ++block_id) {
                observer->_matrices.compress_block(block_id);
            }
            if (&observer->_matrices == conductive) {
                _conductive = observer;
            } else {
                _others.push_back(
                    OtherCouplings{.couplings = observer,
                                   .kind = &observer->_matrices == radiative
                                               ? "radiative coupling"
                                               : "coupling"});
            }
        }
        if (_conductive == nullptr) {
            throw std::logic_error(std::string(_caller) +
                                   ": the conductive couplings do not follow "
                                   "the nodes");
        }
    }

    // Which old nodes the network makes again, which go, which are released
    // and which it shares.
    void plan_nodes() {
        const auto& diff = _nodes->_diff_node_keys;
        const auto& bound = _nodes->_bound_node_keys;
        const std::span<const std::uint8_t> owners(_nodes->_sources._owners);
        _match = indices_in(diff, bound);
        std::vector<std::uint8_t> made(diff.size() + bound.size(), 0U);
        for (std::size_t node = 0; node < _generated.size(); ++node) {
            if (_match[node] < 0) {
                ++_report.nodes_added;
                continue;
            }
            const auto old = to_sizet(_match[node]);
            made[old] = 1U;
            if ((owners[old] & others_flags) != 0U) {
                _shared.push_back(std::to_string(_nodes->key_at(_match[node])));
            }
        }
        _report.nodes_shared = _shared.size();

        _removed.assign(made.size(), 0U);
        for (std::size_t old = 0; old < made.size(); ++old) {
            if (made[old] != 0U ||
                (owners[old] & NodeSources::owner_geometry) == 0U) {
                continue;
            }
            if ((owners[old] & others_flags) != 0U) {
                _released.push_back(_nodes->key_at(to_idx(old)));
            } else {
                _removed[old] = 1U;
                ++_report.nodes_removed;
            }
        }
        _report.nodes_released = _released.size();
    }

    // Whether every node and coupling of the network is in the model
    // already, whoever made it, and the generator made none before that the
    // network lacks: then only values change. Reads only the rows of the
    // network's own couplings, and stops at the first one missing.
    [[nodiscard]] bool same_pattern() {
        if (_report.nodes_added + _report.nodes_removed +
                _report.nodes_released >
            0U) {
            return false;
        }
        // Without a node added or removed, _match holds the final indices.
        _conductive->synchronize_structure();
        const CouplingMatrices& matrices = _conductive->_matrices;
        std::size_t visited = 0U;
        std::size_t met = 0U;
        const auto stores = [&](int block_id, const auto& entries) {
            const std::span<const Origin> origins =
                matrices.sources_of(block_id).laid_out();
            return visit_stored(
                matrices.block(block_id), entries,
                [&, origins](std::size_t position, double /*value*/) {
                    ++visited;
                    met += origin_in(origins[position]) == _source ? 1U : 0U;
                });
        };
        if (!stores(0,
                    DiffusiveEntries(_generated, _match,
                                     to_idx(_nodes->_diff_node_keys.size())))) {
            return false;
        }
        // The rest, if any, has an end the user made boundary.
        if (visited < _generated.coupling_count()) {
            _boundary_entries = boundary_entries(_match);
            for (int block_id = 1; block_id < 3; ++block_id) {
                if (!stores(block_id,
                            SortedEntries(_boundary_entries.at(
                                static_cast<std::size_t>(block_id))))) {
                    return false;
                }
            }
        }
        // A coupling of the generator that was not met is one it no longer
        // makes.
        std::size_t made = 0U;
        for (int block_id = 0; block_id < 3; ++block_id) {
            made += static_cast<std::size_t>(
                std::ranges::count_if(matrices.sources_of(block_id).laid_out(),
                                      [this](Origin made_by) {
                                          return origin_in(made_by) == _source;
                                      }));
        }
        return made == met;
    }

    // The network's couplings with a boundary end, which only nodes the user
    // made boundary have, in the storage order of the db and bb blocks.
    [[nodiscard]] std::array<std::vector<BlockEntry>, 3> boundary_entries(
        std::span<const Index> final_index) const {
        const CouplingMatrices& matrices = _conductive->_matrices;
        const auto diff_count = to_idx(_nodes->_diff_node_keys.size());
        std::array<std::vector<BlockEntry>, 3> others;
        const auto chunks = _generated.chunks();
        for (std::size_t chunk_id = 0; chunk_id < chunks.size(); ++chunk_id) {
            const CouplingChunk& chunk = chunks[chunk_id];
            const std::size_t start = _generated.start(chunk_id);
            for (std::size_t entry = 0; entry < chunk.idx_1.size(); ++entry) {
                const Index first =
                    final_index[start +
                                static_cast<std::size_t>(chunk.idx_1[entry])];
                const Index second =
                    final_index[start +
                                static_cast<std::size_t>(chunk.idx_2[entry])];
                if (first < diff_count && second < diff_count) {
                    continue;
                }
                const auto resolved = matrices.resolve(first, second);
                others.at(static_cast<std::size_t>(resolved.block_id))
                    .push_back({.row = resolved.position.row,
                                .col = resolved.position.col,
                                .value = chunk.values[entry]});
            }
        }
        for (auto& entries : others) {
            std::ranges::sort(entries, {}, [](const BlockEntry& entry) {
                return std::pair{entry.row, entry.col};
            });
        }
        return others;
    }

    // The couplings with an end on a node that goes: those of the user or a
    // file are lost, the others go with the node.
    void check_removed_couplings() {
        if (_report.nodes_removed == 0U) {
            return;
        }
        check_removed_couplings_of(*_conductive, "conductive coupling");
        for (const auto& [couplings, kind] : _others) {
            check_removed_couplings_of(*couplings, kind);
        }
    }

    void check_removed_couplings_of(const Couplings& couplings,
                                    const char* kind) {
        const CouplingMatrices& matrices = couplings._matrices;
        const auto diff_count = to_idx(_nodes->_diff_node_keys.size());
        const std::array<std::pair<Index, Index>, 3> offsets{
            {{0, 0}, {0, diff_count}, {diff_count, diff_count}}};
        for (int block_id = 0; block_id < 3; ++block_id) {
            const SpMat& block = matrices.block(block_id);
            const std::span<const Origin> origins =
                matrices.sources_of(block_id).laid_out();
            const auto [row_offset, col_offset] =
                offsets.at(static_cast<std::size_t>(block_id));
            const std::span<const StorageIndex> outer(
                block.outerIndexPtr(),
                static_cast<std::size_t>(block.outerSize()) + 1U);
            const std::span<const StorageIndex> inner(
                block.innerIndexPtr(),
                static_cast<std::size_t>(block.nonZeros()));
            for (Index row = 0; row < block.outerSize(); ++row) {
                const Index first = row + row_offset;
                for (auto position =
                         static_cast<std::size_t>(outer[to_sizet(row)]);
                     std::cmp_less(position, outer[to_sizet(row) + 1U]);
                     ++position) {
                    const Index second = Index{inner[position]} + col_offset;
                    if (_removed[to_sizet(first)] == 0U &&
                        _removed[to_sizet(second)] == 0U) {
                        continue;
                    }
                    const Origin made_by = origin_in(origins[position]);
                    if (rank(made_by) == OriginRank::generated) {
                        ++_report.couplings_removed;
                        continue;
                    }
                    _lost.push_back(std::string(kind) + " (" +
                                    _nodes->node_label_from_idx(first) + ", " +
                                    _nodes->node_label_from_idx(second) +
                                    "), " + std::string(to_string(made_by)));
                    ++_lost_couplings;
                }
            }
        }
    }

    // The formulas: those of the generator go; those of other generators
    // that use something that goes go too; those of the user or a file that
    // use it are lost; with replace_all, those of the user or a file on what
    // the generator writes are deleted.
    //
    // Nothing goes when the pattern stays, so only replace_all needs to look
    // at the formulas then.
    void plan_formulas() {
        if (_formulas->size() == 0U ||
            (_report.in_place &&
             _options.values != ExistingValues::replace_all)) {
            return;
        }
        if (!_report.in_place) {
            _nodes->ensure_node_map();
        }
        for (const auto formula : _formulas->_order) {
            if (!_formulas->is_alive(formula)) {
                continue;
            }
            const auto& batch = _formulas->_batches[formula.batch];
            if (batch.origin == _source) {
                continue;
            }
            const bool gone = !_report.in_place && uses_gone(formula);
            const bool ranked = rank(batch.origin) != OriginRank::generated;
            if (gone && ranked) {
                const Entity target = _formulas->target_of(formula);
                _lost.push_back("formula of " + target.string_representation());
                _lost_formulas.push_back(target);
            } else if (gone) {
                _gone_formulas.push_back(_formulas->target_of(formula));
            } else if (ranked &&
                       _options.values == ExistingValues::replace_all) {
                const Entity target = _formulas->target_of(formula);
                if (written_by_generator(target)) {
                    _deleted_formulas.push_back(target);
                }
            }
        }
    }

    // Whether a formula writes or reads something that goes.
    [[nodiscard]] bool uses_gone(detail::FormulaRef formula) const {
        const auto& batch = _formulas->_batches[formula.batch];
        if (batch.shape == nullptr) {
            const Entity& target = batch.callable->entity();
            return entity_gone(target.type(), target.key_1(), target.key_2());
        }
        const auto keys = batch.nodes_of(formula.instance);
        return pattern_gone(batch.shape->text.target, keys) ||
               std::ranges::any_of(batch.shape->entities,
                                   [&](const EntityPattern& read) {
                                       return pattern_gone(read, keys);
                                   });
    }

    [[nodiscard]] bool pattern_gone(const EntityPattern& pattern,
                                    std::span<const NodeKey> keys) const {
        return entity_gone(pattern.type, pattern.node_1.node(keys),
                           pattern.node_2.node(keys));
    }

    // Whether the entity of this type on these node keys goes: a node
    // quantity of a node that goes, a coupling with an end on one, or a
    // conductive coupling of the generator that it no longer makes.
    [[nodiscard]] bool entity_gone(EntityType type, NodeKey key_1,
                                   NodeKey key_2) const {
        if (node_goes(key_1)) {
            return true;
        }
        if (type == EntityType::gr || type == EntityType::gf) {
            return node_goes(key_2);
        }
        if (type != EntityType::gl) {
            return false;
        }
        if (node_goes(key_2)) {
            return true;
        }
        const auto first = _nodes->lookup_key(key_1);
        const auto second = _nodes->lookup_key(key_2);
        if (!first.has_value() || !second.has_value()) {
            return false;
        }
        const auto stored =
            _conductive->_matrices.stored_source_from_idx(*first, *second);
        return stored.has_value() && origin_in(*stored) == _source &&
               !generator_couples(key_1, key_2);
    }

    [[nodiscard]] bool node_goes(NodeKey key) const {
        if (_report.nodes_removed == 0U) {
            return false;
        }
        const auto index = _nodes->lookup_key(key);
        return index.has_value() && _removed[to_sizet(*index)] != 0U;
    }

    [[nodiscard]] bool generator_couples(NodeKey key_1, NodeKey key_2) const {
        if (node_key::in_submodel(key_1) || node_key::in_submodel(key_2)) {
            return false;
        }
        const auto first = _generated.find(key_1);
        const auto second = _generated.find(key_2);
        return first.has_value() && second.has_value() &&
               _generated.couples(*first, *second);
    }

    // Whether the generator writes the value a formula on `target` writes.
    [[nodiscard]] bool written_by_generator(const Entity& target) const {
        switch (target.type()) {
            case EntityType::c:
                return !node_key::in_submodel(target.key_1()) &&
                       _generated.find(target.key_1()).has_value();
            case EntityType::gl:
                return generator_couples(target.key_1(), target.key_2());
            default:
                break;
        }
        return false;
    }

    void refuse() const {
        if (!_shared.empty() && _options.shared_nodes == SharedNodes::raise) {
            throw std::invalid_argument(
                std::string(_caller) + ": " + std::to_string(_shared.size()) +
                " nodes it makes were also made by the user or a file (" +
                quote(_shared) +
                "); allow it with existing.shared_nodes = share");
        }
        if (!_lost.empty() && _options.lost_items == LostItems::raise) {
            throw std::invalid_argument(
                std::string(_caller) + ": " + std::to_string(_lost.size()) +
                " couplings or formulas of the user or a file use nodes or "
                "couplings it no longer makes (" +
                quote(_lost) +
                "); remove them with existing.lost_items = drop");
        }
    }

    // ----- writes ---------------------------------------------------------

    void write_formulas() {
        _report.formulas_removed += _formulas->remove_formulas(_source);
        for (const Entity& target : _gone_formulas) {
            _report.formulas_removed +=
                _formulas->remove_formula(target) ? 1U : 0U;
        }
        for (const Entity& target : _lost_formulas) {
            _report.lost_items_dropped +=
                _formulas->remove_formula(target) ? 1U : 0U;
        }
        for (const Entity& target : _deleted_formulas) {
            _report.formulas_deleted +=
                _formulas->remove_formula(target) ? 1U : 0U;
        }
    }

    void write_nodes() {
        if (_report.nodes_removed > 0U) {
            _nodes->remove_marked(_removed);
            _report.lost_items_dropped += _lost_couplings;
        }
        if (_report.nodes_added == 0U) {
            return;
        }
        const auto batches = _generated.batches();
        if (batches.size() == 1U && _report.nodes_added == _generated.size()) {
            check_added(_nodes->add_nodes(batches.front()));
            return;
        }
        NewNodes added;
        _generated.for_each_node(
            [&](std::size_t node, std::size_t batch, std::size_t local) {
                if (_match[node] >= 0) {
                    return;
                }
                const NodeBatch& from = batches[batch];
                added.numbers.push_back(from.numbers[local]);
                added.temperature.push_back(from.temperature[local]);
                added.capacity.push_back(from.capacity[local]);
                added.fx.push_back(from.fx[local]);
                added.fy.push_back(from.fy[local]);
                added.fz.push_back(from.fz[local]);
            });
        check_added(
            _nodes->add_nodes(NodeBatch{.type = 'D',
                                        .numbers = added.numbers,
                                        .temperature = added.temperature,
                                        .capacity = added.capacity,
                                        .fx = added.fx,
                                        .fy = added.fy,
                                        .fz = added.fz,
                                        .source = _source}));
    }

    void check_added(const BulkReport& added) const {
        if (added.accepted != _report.nodes_added) {
            throw std::logic_error(std::string(_caller) +
                                   ": the new nodes were not all added");
        }
    }

    // The nodes the network makes again: the geometry owner, and the
    // capacity and the position as their makers and the values option say.
    // Their temperature stays.
    void update_made_nodes() {
        std::vector<std::uint8_t>& owners = _nodes->_sources._owners;
        std::vector<std::uint8_t>& capacity_made =
            _nodes->_sources.of(NodeQuantity::C);
        std::vector<std::uint8_t>& position_made =
            _nodes->_sources.of(NodeQuantity::POSITION);
        const auto batches = _generated.batches();
        // The positions are written in place as the nodes come; the few
        // that need an entry added or removed wait for write_sparse.
        std::array<SparseCursor, 3> positions{SparseCursor(_nodes->fx_vector),
                                              SparseCursor(_nodes->fy_vector),
                                              SparseCursor(_nodes->fz_vector)};
        _generated.for_each_node(
            [&](std::size_t node, std::size_t batch, std::size_t local) {
                // A new node got everything from its batch. (Without new
                // nodes, the old indices became _final.)
                if (_report.nodes_added > 0U && _match[node] < 0) {
                    return;
                }
                const NodeBatch& from = batches[batch];
                const auto index = to_sizet(_final[node]);
                owners[index] |= NodeSources::owner_geometry;

                if (write_value(capacity_made[index],
                                _nodes->C_vector[index] == 0.0)) {
                    _nodes->C_vector[index] = from.capacity[local];
                }
                const auto zero_position = [this, index] {
                    const auto at = to_idx(index);
                    return _nodes->fx_vector.coeff(at) == 0.0 &&
                           _nodes->fy_vector.coeff(at) == 0.0 &&
                           _nodes->fz_vector.coeff(at) == 0.0;
                };
                if (!write_value(position_made[index], zero_position)) {
                    return;
                }
                const std::array<double, 3> position{
                    from.fx[local], from.fy[local], from.fz[local]};
                for (std::size_t axis = 0; axis < position.size(); ++axis) {
                    if (!positions.at(axis).write(to_idx(index),
                                                  position.at(axis))) {
                        _positions.at(axis).emplace_back(to_idx(index),
                                                         position.at(axis));
                    }
                }
            });
    }

    // Whether the generator writes a value whose maker is held in `made_by`;
    // when it does, the generator becomes its maker. `zero` says (or tells
    // on demand) whether the value is 0, which only replace_zero asks.
    template <typename Zero>
    [[nodiscard]] bool write_value(std::uint8_t& made_by, const Zero& zero) {
        const Origin stored = origin_in(made_by);
        const bool asks_zero = !may_overwrite(_source, stored) &&
                               _options.values == ExistingValues::replace_zero;
        bool is_zero = false;
        if constexpr (std::is_same_v<Zero, bool>) {
            is_zero = zero;
        } else {
            is_zero = asks_zero && zero();
        }
        const Meeting meeting = meet(_source, stored, _options.values, is_zero);
        tally_meeting(meeting, stored, _report.user_values_kept,
                      _report.file_values_kept, _report.values_replaced);
        if (meeting == Meeting::KEEP) {
            return false;
        }
        made_by = std::to_underlying(
            with_mark_of(_source, static_cast<Origin>(made_by)));
        return true;
    }

    // The nodes the network no longer makes but that the user or a file
    // made too: the geometry owner goes, and so do the generator's
    // capacity, area and position.
    void update_released_nodes() {
        std::vector<std::pair<Index, double>> areas;
        if (!_released.empty()) {
            // Only here does the merge look a node up by its key, so the
            // node map is not rebuilt for a merge that releases none.
            _nodes->ensure_node_map();
        }
        for (const NodeKey key : _released) {
            const std::optional<Index> found = _nodes->lookup_key(key);
            if (!found.has_value()) {
                throw std::logic_error(std::string(_caller) +
                                       ": a released node is missing");
            }
            const auto index = to_sizet(*found);
            _nodes->_sources._owners[index] &=
                static_cast<std::uint8_t>(~NodeSources::owner_geometry);
            if (release(NodeQuantity::C, index)) {
                _nodes->C_vector[index] = 0.0;
            }
            if (release(NodeQuantity::A, index)) {
                areas.emplace_back(to_idx(index), 0.0);
            }
            if (release(NodeQuantity::POSITION, index)) {
                for (auto& positions : _positions) {
                    positions.emplace_back(to_idx(index), 0.0);
                }
            }
        }
        write_sparse(_nodes->a_vector, sorted(std::move(areas)));
        const std::array<Eigen::SparseVector<double>*, 3> coordinates{
            &_nodes->fx_vector, &_nodes->fy_vector, &_nodes->fz_vector};
        for (std::size_t axis = 0; axis < coordinates.size(); ++axis) {
            write_sparse(*coordinates.at(axis),
                         sorted(std::move(_positions.at(axis))));
        }
    }

    // Whether the generator made `quantity` of the node at `index`: then
    // nobody made it any more.
    [[nodiscard]] bool release(NodeQuantity quantity, std::size_t index) {
        std::uint8_t& made_by = _nodes->_sources.of(quantity)[index];
        if (origin_in(made_by) != _source) {
            return false;
        }
        made_by = std::to_underlying(
            with_mark_of(Origin::none, static_cast<Origin>(made_by)));
        return true;
    }

    [[nodiscard]] static std::vector<std::pair<Index, double>> sorted(
        std::vector<std::pair<Index, double>> updates) {
        if (!std::ranges::is_sorted(updates)) {
            std::ranges::sort(updates);
        }
        return updates;
    }

    // The conductive blocks merged with the network's couplings, in new
    // storage, then put in place of the old ones.
    void merge_conductive() {
        _conductive->synchronize_structure();
        CouplingMatrices& matrices = _conductive->_matrices;
        for (int block_id = 0; block_id < 3; ++block_id) {
            matrices.compress_block(block_id);
        }
        const std::span<const Index> final_index(_final);
        const auto diff_count = to_idx(_nodes->_diff_node_keys.size());
        const auto others = boundary_entries(final_index);

        BlockTally tally;
        std::array<SpMat, 3> merged;
        std::array<std::vector<Origin>, 3> merged_origins;
        merged_block(matrices.block(0), matrices.sources_of(0).laid_out(),
                     DiffusiveEntries(_generated, final_index, diff_count),
                     _source, _options.values, tally, merged[0],
                     merged_origins[0]);
        for (int block_id = 1; block_id < 3; ++block_id) {
            const auto id = static_cast<std::size_t>(block_id);
            merged_block(matrices.block(block_id),
                         matrices.sources_of(block_id).laid_out(),
                         SortedEntries(others.at(id)), _source, _options.values,
                         tally, merged.at(id), merged_origins.at(id));
        }

        for (int block_id = 0; block_id < 3; ++block_id) {
            const auto id = static_cast<std::size_t>(block_id);
            matrices.block(block_id).swap(merged.at(id));
            CouplingSources& sources = matrices.sources_of(block_id);
            sources.clear();
            sources._origins.swap(merged_origins.at(id));
        }
        matrices.note_structure_change();
        add_to_report(tally);
    }

    // The network's values written over the ones stored, as meet() says:
    // same_pattern() found every one of them. The structure, and with it
    // every pointer to a value, stays.
    void write_conductive() {
        BlockTally tally;
        write_block(0,
                    DiffusiveEntries(_generated, _final,
                                     to_idx(_nodes->_diff_node_keys.size())),
                    tally);
        for (int block_id = 1; block_id < 3; ++block_id) {
            write_block(block_id,
                        SortedEntries(_boundary_entries.at(
                            static_cast<std::size_t>(block_id))),
                        tally);
        }
        add_to_report(tally);
    }

    template <typename Entries>
    void write_block(int block_id, const Entries& entries, BlockTally& tally) {
        const CouplingMatrices& matrices = _conductive->_matrices;
        SpMat& block = matrices.block(block_id);
        CouplingSources& sources = matrices.sources_of(block_id);
        const std::span<double> values(
            block.valuePtr(), static_cast<std::size_t>(block.nonZeros()));
        const std::span<Origin> origins(sources._origins);
        const bool complete = visit_stored(
            block, entries, [&](std::size_t position, double value) {
                Origin& made_by = origins[position];
                const Origin maker = origin_in(made_by);
                const Meeting meeting = meet(_source, maker, _options.values,
                                             values[position] == 0.0);
                tally_meeting(meeting, maker, tally.user_kept, tally.file_kept,
                              tally.replaced);
                if (meeting != Meeting::KEEP) {
                    values[position] = value;
                    made_by = with_mark_of(_source, made_by);
                }
            });
        if (!complete) {
            throw std::logic_error(std::string(_caller) +
                                   ": a coupling to write in place is missing");
        }
        // A value of the user may be the generator's now.
        sources._has_other_than_user.reset();
    }

    void add_to_report(const BlockTally& tally) {
        _report.couplings_added += tally.added;
        _report.couplings_removed += tally.removed;
        _report.user_values_kept += tally.user_kept;
        _report.file_values_kept += tally.file_kept;
        _report.values_replaced += tally.replaced;
    }

    // The internal index of every node of the network, now that they are
    // all in the model.
    [[nodiscard]] std::vector<Index> final_indices() const {
        std::vector<Index> final_index =
            indices_in(_nodes->_diff_node_keys, _nodes->_bound_node_keys);
        if (std::ranges::any_of(final_index,
                                [](Index index) { return index < 0; })) {
            throw std::logic_error(std::string(_caller) +
                                   ": a node of the network is missing");
        }
        return final_index;
    }

    // The internal index, among the diffusive keys `diff` and then the
    // boundary keys `bound`, of every node of the network: one walk, both
    // being sorted; -1 for a node that is in neither.
    [[nodiscard]] std::vector<Index> indices_in(
        const std::vector<NodeKey>& diff,
        const std::vector<NodeKey>& bound) const {
        std::vector<Index> indices(_generated.size(), Index{-1});
        std::size_t in_diff = 0U;
        std::size_t in_bound = 0U;
        const auto batches = _generated.batches();
        _generated.for_each_node(
            [&](std::size_t node, std::size_t batch, std::size_t local) {
                const NodeKey key = batches[batch].numbers[local];
                while (in_diff < diff.size() && diff[in_diff] < key) {
                    ++in_diff;
                }
                while (in_bound < bound.size() && bound[in_bound] < key) {
                    ++in_bound;
                }
                if (in_diff < diff.size() && diff[in_diff] == key) {
                    indices[node] = to_idx(in_diff);
                } else if (in_bound < bound.size() && bound[in_bound] == key) {
                    indices[node] = to_idx(diff.size() + in_bound);
                }
            });
        return indices;
    }

    // The lists behind the counts, at DEBUG.
    void log_lists() const {
        if (!_shared.empty()) {
            SPDLOG_LOGGER_DEBUG(get_logger(),
                                "{}: nodes shared with the user "
                                "or a file: {}",
                                _caller, join(_shared));
        }
        if (!_released.empty()) {
            SPDLOG_LOGGER_DEBUG(get_logger(),
                                "{}: nodes released to the user or a file: {}",
                                _caller, released_labels());
        }
        if (!_lost.empty()) {
            SPDLOG_LOGGER_DEBUG(get_logger(), "{}: lost items removed: {}",
                                _caller, join(_lost));
        }
        if (!_deleted_formulas.empty()) {
            SPDLOG_LOGGER_DEBUG(get_logger(), "{}: formulas deleted: {}",
                                _caller, formula_labels(_deleted_formulas));
        }
    }

    // Every item of a list, as text, for a DEBUG record.
    [[nodiscard]] static std::string join(std::span<const std::string> items) {
        std::string text;
        for (const std::string& item : items) {
            text += (text.empty() ? "" : ", ") + item;
        }
        return text;
    }

    [[nodiscard]] std::string released_labels() const {
        std::vector<std::string> labels(_released.size());
        std::ranges::transform(_released, labels.begin(), [this](NodeKey key) {
            return node_key_label(_nodes, key);
        });
        return join(labels);
    }

    [[nodiscard]] static std::string formula_labels(
        std::span<const Entity> targets) {
        std::vector<std::string> labels(targets.size());
        std::ranges::transform(targets, labels.begin(),
                               [](const Entity& target) {
                                   return target.string_representation();
                               });
        return join(labels);
    }

    // The owner flags of the user and of a file.
    static constexpr std::uint8_t others_flags =
        NodeSources::owner_user | NodeSources::owner_file;

    // The new nodes, gathered into one batch.
    struct NewNodes {
        std::vector<NodeNum> numbers;
        std::vector<double> temperature;
        std::vector<double> capacity;
        std::vector<double> fx;
        std::vector<double> fy;
        std::vector<double> fz;
    };

    struct OtherCouplings {
        Couplings* couplings;
        const char* kind;
    };

    ThermalMathematicalModel* _tmm;
    Nodes* _nodes;
    Formulas* _formulas;
    Generated _generated;
    Origin _source;
    ExistingDataOptions _options;
    std::string_view _caller;
    ExistingDataReport _report;

    Couplings* _conductive = nullptr;
    std::vector<OtherCouplings> _others;
    // Per node of the network: its old internal index, -1 for a new node,
    // and its internal index once the nodes are written (the old one,
    // moved, when no node was added or removed).
    std::vector<Index> _match;
    std::vector<Index> _final;
    // The couplings with a boundary end, by block, found by same_pattern().
    std::array<std::vector<BlockEntry>, 3> _boundary_entries;
    // Per old node: it goes.
    std::vector<std::uint8_t> _removed;
    std::vector<NodeKey> _released;
    std::vector<std::string> _shared;
    // Everything of the user or a file that is lost, described, and how many
    // of them are couplings.
    std::vector<std::string> _lost;
    std::size_t _lost_couplings = 0U;
    std::vector<Entity> _lost_formulas;
    std::vector<Entity> _gone_formulas;
    std::vector<Entity> _deleted_formulas;
    // The position updates that could not be written in place, per
    // coordinate.
    std::array<std::vector<std::pair<Index, double>>, 3> _positions;
};

ExistingDataReport merge_generated_network(
    ThermalMathematicalModel& tmm, std::span<const NodeBatch> nodes,
    std::span<const CouplingChunk> couplings, Origin source,
    const ExistingDataOptions& options, std::string_view caller) {
    return NetworkMerge(tmm, nodes, couplings, source, options, caller).run();
}

}  // namespace pycanha::detail
