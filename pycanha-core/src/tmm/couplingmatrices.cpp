#include "pycanha-core/tmm/couplingmatrices.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/couplingsources.hpp"
#include "pycanha-core/utils/SparseUtils.hpp"
#include "pycanha-core/utils/logger.hpp"

using namespace pycanha;  // NOLINT(build/namespaces)

namespace {
bool are_coupling_values_almost_equal(double val1, double val2) {
    return fabs(val1 - val2) <=
           ((fabs(val1) < fabs(val2) ? fabs(val2) : fabs(val1)) *
            ALMOST_EQUAL_COUPLING_EPSILON);
}
}  // namespace

CouplingMatrices::CouplingMatrices() = default;

inline Index CouplingMatrices::get_num_diff_nodes() const {
    return _sparse_dd.rows();
}

inline Index CouplingMatrices::get_num_bound_nodes() const {
    return _sparse_db.cols();
}

inline Index CouplingMatrices::get_num_nodes() const {
    return _sparse_db.rows() + _sparse_db.cols();
}

const CouplingMatrices::SparseRowMatrix& CouplingMatrices::sparse(
    CouplingBlock block) const {
    switch (block) {
        case CouplingBlock::dd:
            return sparse_dd();
        case CouplingBlock::db:
            return sparse_db();
        case CouplingBlock::bb:
            return sparse_bb();
    }
    return sparse_dd();
}

const CouplingSources& CouplingMatrices::sources(
    CouplingBlock block) const noexcept {
    switch (block) {
        case CouplingBlock::dd:
            return _sources[0];
        case CouplingBlock::db:
            return _sources[1];
        case CouplingBlock::bb:
            return _sources[2];
    }
    return _sources[0];
}

CouplingMatrices::BlockStorage CouplingMatrices::value_storage(
    CouplingBlock block) {
    const auto block_id = static_cast<int>(block);
    compress_block(block_id);
    SparseRowMatrix& matrix = this->block(block_id);
    const auto stored = to_sizet(matrix.data().size());
    return {
        .outer = std::span<const StorageIndex>(
            matrix.outerIndexPtr(), to_sizet(matrix.outerSize()) + 1U),
        .inner = std::span<const StorageIndex>(matrix.innerIndexPtr(), stored),
        .values = std::span<double>(matrix.valuePtr(), stored)};
}

void CouplingMatrices::restore_sources(CouplingBlock block,
                                       std::span<const Origin> kept) {
    const auto block_id = static_cast<int>(block);
    compress_block(block_id);
    CouplingSources& sources = sources_of(block_id);
    std::ranges::transform(sources._origins, kept, sources._origins.begin(),
                           &detail::restored_maker);
    sources._has_other_than_user.reset();
}

void CouplingMatrices::give_up(Origin maker, Origin next) {
    for (std::size_t block_id = 0; block_id < _sources.size(); ++block_id) {
        const std::span<double> values =
            value_storage(static_cast<CouplingBlock>(block_id)).values;
        const std::span<Origin> origins(_sources.at(block_id)._origins);
        for (std::size_t entry = 0; entry < values.size(); ++entry) {
            if (detail::origin_in(origins[entry]) == maker) {
                values[entry] = 0.0;
                origins[entry] = detail::with_mark_of(next, origins[entry]);
            }
        }
    }
}

const Eigen::SparseMatrix<double, Eigen::RowMajor>*
CouplingMatrices::return_sparse_dd() {
    compress_block(0);
    return &_sparse_dd;
}

Eigen::SparseMatrix<double, Eigen::RowMajor> CouplingMatrices::get_sparse_dd()
    const {
    return sparse_dd();
}

bool CouplingMatrices::add_ovw_coupling_from_node_idxs(Index idx1, Index idx2,
                                                       double val) {
    return add_single(idx1, idx2, val, CouplingMerge::OVERWRITE,
                      /*verbose=*/false);
}
bool CouplingMatrices::add_ovw_coupling_from_node_idxs_verbose(Index idx1,
                                                               Index idx2,
                                                               double val) {
    return add_single(idx1, idx2, val, CouplingMerge::OVERWRITE,
                      /*verbose=*/true);
}
bool CouplingMatrices::add_sum_coupling_from_node_idxs(Index idx1, Index idx2,
                                                       double val) {
    return add_single(idx1, idx2, val, CouplingMerge::SUM, /*verbose=*/false);
}
bool CouplingMatrices::add_sum_coupling_from_node_idxs_verbose(Index idx1,
                                                               Index idx2,
                                                               double val) {
    return add_single(idx1, idx2, val, CouplingMerge::SUM, /*verbose=*/true);
}
bool CouplingMatrices::add_new_coupling_from_node_idxs(Index idx1, Index idx2,
                                                       double val) {
    return add_single(idx1, idx2, val, CouplingMerge::NEW, /*verbose=*/true);
}

double CouplingMatrices::get_conductor_value_from_idx(Index idx1, Index idx2) {
    auto [sp_ptr, sp_idx1, sp_idx2] = _get_sp_ptr_and_sp_idx(idx1, idx2);
    if (sp_ptr == nullptr) {
        SPDLOG_LOGGER_ERROR(pycanha::get_logger(), "Invalid indexes.");
        return nan("");
    }
    // A coupling that does not exist reads as zero.
    const double* const value =
        find_coupling(block_id_of(sp_ptr), sp_idx1, sp_idx2);
    return value != nullptr ? *value : 0.0;
}

std::optional<Origin> CouplingMatrices::get_source_from_idx(Index idx1,
                                                            Index idx2) {
    const auto stored = stored_source_from_idx(idx1, idx2);
    if (!stored.has_value()) {
        return std::nullopt;
    }
    return detail::origin_in(*stored);
}

std::optional<Origin> CouplingMatrices::stored_source_from_idx(Index idx1,
                                                               Index idx2) {
    auto [sp_ptr, sp_idx1, sp_idx2] = _get_sp_ptr_and_sp_idx(idx1, idx2);
    if (sp_ptr == nullptr) {
        return std::nullopt;
    }
    const int block_id = block_id_of(sp_ptr);
    compress_block(block_id);
    const double* const stored = find_value(*sp_ptr, sp_idx1, sp_idx2);
    if (stored == nullptr) {
        return std::nullopt;
    }
    return source_of(block_id, stored);
}

void CouplingMatrices::set_formula_mark(const double* value,
                                        bool marked) noexcept {
    for (int block_id = 0; block_id < 3; ++block_id) {
        const auto& matrix = block(block_id);
        const std::span<const double> values(matrix.valuePtr(),
                                             to_sizet(matrix.nonZeros()));
        // std::less orders pointers into different arrays too.
        const std::less<> before;
        if (before(value, values.data()) ||
            !before(value, std::to_address(values.end()))) {
            continue;
        }
        auto& origins = sources_of(block_id)._origins;
        const auto position = to_sizet(std::distance(values.data(), value));
        if (position >= origins.size()) {
            return;
        }
        const auto stored = std::to_underlying(origins[position]);
        origins[position] =
            static_cast<Origin>(marked ? (stored | detail::formula_mark)
                                       : (stored & detail::origin_bits));
        _marks_in_use = _marks_in_use || marked;
        return;
    }
}

CouplingMatrices::FormulaMarker CouplingMatrices::formula_marker() noexcept {
    using Block = FormulaMarker::Block;
    return FormulaMarker(std::array<Block, 3>{
        Block{
            .values = {_sparse_dd.valuePtr(), to_sizet(_sparse_dd.nonZeros())},
            .origins = _sources[0]._origins},
        Block{
            .values = {_sparse_db.valuePtr(), to_sizet(_sparse_db.nonZeros())},
            .origins = _sources[1]._origins},
        Block{
            .values = {_sparse_bb.valuePtr(), to_sizet(_sparse_bb.nonZeros())},
            .origins = _sources[2]._origins}});
}

void CouplingMatrices::clear_formula_mark(Index idx1, Index idx2) {
    auto [sp_ptr, sp_idx1, sp_idx2] = _get_sp_ptr_and_sp_idx(idx1, idx2);
    if (sp_ptr == nullptr || !sp_ptr->isCompressed()) {
        return;
    }
    const int block_id = block_id_of(sp_ptr);
    if (!sources_of(block_id).is_laid_out()) {
        return;
    }
    if (const double* stored = find_value(*sp_ptr, sp_idx1, sp_idx2);
        stored != nullptr) {
        Origin& source = source_of(block_id, stored);
        source = detail::origin_in(source);
    }
}

bool CouplingMatrices::set_conductor_value_from_idx(Index idx1, Index idx2,
                                                    double val) {
    // This method will change the conductor value only if it was previously
    // created

    auto [sp_ptr, sp_idx1, sp_idx2] = _get_sp_ptr_and_sp_idx(idx1, idx2);

    if (sp_ptr == nullptr) {
        SPDLOG_LOGGER_ERROR(pycanha::get_logger(),
                            "Conductor has not been set.");
        return false;
    }

    if (!_validate_conductor_value(val)) {
        // TODO: Error/log handling
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "Conductor should be positive.");
        return false;
    }

    double* const stored = find_coupling(block_id_of(sp_ptr), sp_idx1, sp_idx2);
    if (stored == nullptr) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "Conductor does not exist. Value has not been set. "
                           "Add it before trying to change the value.");
        return false;
    }
    write_user_value(*sp_ptr, sp_idx1, sp_idx2, *stored, val,
                     CouplingMerge::OVERWRITE);
    return true;
}

double* CouplingMatrices::get_conductor_value_ref_from_idx(Index idx1,
                                                           Index idx2) {
    // TODO: make this method const, it does not change the model

    // Obtain where the value should be
    auto [sp_ptr, sp_idx1, sp_idx2] = _get_sp_ptr_and_sp_idx(idx1, idx2);

    // Invalid indexes return nullptr
    if (sp_ptr == nullptr) {
        return nullptr;
    }

    // The pointer is into the stored values of its block, which only move
    // again for an insertion into that block (a new structure version): the
    // block's pending couplings are stored first.
    store_pending(block_id_of(sp_ptr));
    sp_ptr->makeCompressed();
    return find_value(*sp_ptr, sp_idx1, sp_idx2);
}

IntAddress CouplingMatrices::get_conductor_value_address_from_idx(Index idx1,
                                                                  Index idx2) {
    // TODO: make this method const, it does not change the model
    auto* ptr = get_conductor_value_ref_from_idx(idx1, idx2);  // double*
    static_assert(sizeof(IntAddress) >= sizeof(ptr),
                  "IntAddress must be at least pointer-sized.");

    const auto addr = std::bit_cast<std::uintptr_t>(ptr);
    return static_cast<IntAddress>(addr);  // IntAddress == uint64_t
}

Eigen::SparseMatrix<double, Eigen::RowMajor>
CouplingMatrices::sparse_dd_copy() {
    compress_block(0);
    return _sparse_dd;
}

Eigen::SparseMatrix<double, Eigen::RowMajor>
CouplingMatrices::sparse_db_copy() {
    compress_block(1);
    return _sparse_db;
}

Eigen::SparseMatrix<double, Eigen::RowMajor>
CouplingMatrices::sparse_bb_copy() {
    compress_block(2);
    return _sparse_bb;
}

void CouplingMatrices::compress() {
    compress_block(0);
    compress_block(1);
    compress_block(2);
}

void CouplingMatrices::compress_block(int block_id) {
    store_pending(block_id);
    SparseRowMatrix& matrix = block(block_id);
    matrix.makeCompressed();
    sources_of(block_id).apply_pending(matrix);
}

Index CouplingMatrices::get_num_diff_diff_couplings() const {
    return _sparse_dd.nonZeros() + std::ssize(_pending[0].entries);
}

Index CouplingMatrices::get_num_diff_bound_couplings() const {
    return _sparse_db.nonZeros() + std::ssize(_pending[1].entries);
}

Index CouplingMatrices::get_num_bound_bound_couplings() const {
    return _sparse_bb.nonZeros() + std::ssize(_pending[2].entries);
}

Index CouplingMatrices::get_num_total_couplings() const {
    return get_num_diff_diff_couplings() + get_num_diff_bound_couplings() +
           get_num_bound_bound_couplings();
}

std::tuple<Index, Index, double>
CouplingMatrices::get_idxs_and_coupling_value_from_coupling_idx(
    Index cidx) const {
    if (cidx < 0) {
        SPDLOG_LOGGER_ERROR(pycanha::get_logger(),
                            "Invalid coupling index: {}. Should be positive.",
                            cidx);
        return std::make_tuple(-1, -1, nan(""));
    }

    if (cidx < get_num_diff_diff_couplings()) {
        // The cidx is less than the number of dd couplings, so return value
        // from sparse_dd
        return sparse_utils::get_row_col_value_from_value_idx(sparse_dd(),
                                                              cidx);
    }

    cidx -= get_num_diff_diff_couplings();

    if (cidx < get_num_diff_bound_couplings()) {
        // The cidx is between dd couplings and dd + db couplings, so return
        // value from sparse_
        auto [row, col, val] =
            sparse_utils::get_row_col_value_from_value_idx(sparse_db(), cidx);

        // Col need to be increased to the number of diffusive nodes
        return std::make_tuple(row, col + _sparse_dd.cols(), val);
    }

    cidx -= get_num_diff_bound_couplings();
    if (cidx < get_num_bound_bound_couplings()) {
        // The cidx is between dd couplings and dd + db couplings, so return
        // value from sparse_
        auto [row, col, val] =
            sparse_utils::get_row_col_value_from_value_idx(sparse_bb(), cidx);

        // Col need to be increased to the number of diffusive nodes
        return std::make_tuple(row + _sparse_dd.rows(), col + _sparse_dd.cols(),
                               val);
    }

    // cidx is out of bounds
    SPDLOG_LOGGER_ERROR(
        pycanha::get_logger(),
        "Invalid coupling index: {}. Index >= total num couplings.",
        cidx + get_num_total_couplings());
    return std::make_tuple(-1, -1, nan(""));
}

bool CouplingMatrices::coupling_exists_from_idxs(Index idx1, Index idx2) {
    // Stored or pending; wrong indices do not exist.
    auto [sp_ptr, sp_idx1, sp_idx2] = _get_sp_ptr_and_sp_idx(idx1, idx2);
    return sp_ptr != nullptr &&
           find_coupling(block_id_of(sp_ptr), sp_idx1, sp_idx2) != nullptr;
}

void CouplingMatrices::_move_node([[maybe_unused]] Index to_idx,
                                  [[maybe_unused]] Index from_idx) {
    // TODO
}

// Writes to stdout rather than through the logger: the caller asked for the
// dump, so it must appear whatever the log thresholds are set to.
void CouplingMatrices::print_sparse() const {
    std::cout << "     Kdd matrix\n-------------------\n";
    sparse_utils::print_sparse(sparse_dd());

    std::cout << "     Kdb matrix\n-------------------\n";
    sparse_utils::print_sparse(sparse_db());

    std::cout << "     Kbb matrix\n-------------------\n";
    sparse_utils::print_sparse(sparse_bb());
}

// ---------------------------------------------------------------------------
// Single insertions
// ---------------------------------------------------------------------------

const std::uint32_t* CouplingMatrices::PendingIndex::find(
    std::uint64_t key) const noexcept {
    if (_count == 0) {
        return nullptr;
    }
    const std::size_t mask = _keys.size() - 1;
    for (std::size_t slot = first_slot(key);; slot = (slot + 1) & mask) {
        if (_keys[slot] == key) {
            return &_entries[slot];
        }
        if (_keys[slot] == empty_key) {
            return nullptr;
        }
    }
}

void CouplingMatrices::PendingIndex::insert(std::uint64_t key,
                                            std::uint32_t entry) {
    if (2 * (_count + 1) > _keys.size()) {
        // Twice the table, every key placed again.
        constexpr std::size_t smallest = 16;
        std::vector<std::uint64_t> keys(std::max(smallest, 2 * _keys.size()),
                                        empty_key);
        std::vector<std::uint32_t> entries(keys.size(), 0U);
        keys.swap(_keys);
        entries.swap(_entries);
        for (std::size_t slot = 0; slot < keys.size(); ++slot) {
            if (keys[slot] != empty_key) {
                place(keys[slot], entries[slot]);
            }
        }
    }
    place(key, entry);
    ++_count;
}

std::size_t CouplingMatrices::PendingIndex::first_slot(
    std::uint64_t key) const noexcept {
    // Fibonacci hashing, with the high bits folded onto the low ones that
    // the mask keeps.
    constexpr std::uint64_t golden = 0x9E3779B97F4A7C15U;
    std::uint64_t mixed = key * golden;
    mixed ^= mixed >> 32U;
    return static_cast<std::size_t>(mixed) & (_keys.size() - 1);
}

void CouplingMatrices::PendingIndex::place(std::uint64_t key,
                                           std::uint32_t entry) noexcept {
    const std::size_t mask = _keys.size() - 1;
    std::size_t slot = first_slot(key);
    while (_keys[slot] != empty_key) {
        slot = (slot + 1) & mask;
    }
    _keys[slot] = key;
    _entries[slot] = entry;
}

std::uint64_t CouplingMatrices::pending_key(Index row, Index col) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(row))
            << 32U) |
           static_cast<std::uint32_t>(col);
}

double* CouplingMatrices::find_pending(int block_id, Index row, Index col) {
    PendingBlock& pending = _pending.at(to_sizet(block_id));
    const std::uint32_t* const entry =
        pending.where.find(pending_key(row, col));
    return entry != nullptr ? &pending.values[*entry] : nullptr;
}

double* CouplingMatrices::find_coupling(int block_id, Index row, Index col) {
    double* const stored = find_value(block(block_id), row, col);
    return stored != nullptr ? stored : find_pending(block_id, row, col);
}

void CouplingMatrices::store_pending(int block_id) const {
    PendingBlock& pending = _pending.at(to_sizet(block_id));
    if (pending.entries.empty()) {
        return;
    }
    // Every position is new to the block and given once, so the merge only
    // inserts, and lays the user as their source: the sources have no insert
    // left to place. The memory of the list is released.
    CouplingSources& block_sources = sources_of(block_id);
    block_sources._pending.clear();
    BulkReport report;
    static_cast<void>(merge_entries(block(block_id), block_sources,
                                    pending.entries, pending.values,
                                    MergeRule{}, report));
    pending = PendingBlock{};
}

inline std::tuple<Eigen::SparseMatrix<double, Eigen::RowMajor>*, Index, Index>
CouplingMatrices::_get_sp_ptr_and_sp_idx(Index idx1, Index idx2) {
    if (!_validate_idxs(idx1, idx2)) {
        return {nullptr, -1, -1};
    }

    // Initialize to silence cppcoreguidelines-init-variables
    auto* sparse_ptr =
        static_cast<Eigen::SparseMatrix<double, Eigen::RowMajor>*>(nullptr);
    const Index num_diff_nodes = get_num_diff_nodes();  // no narrowing

    if (idx2 < num_diff_nodes) {
        sparse_ptr = &_sparse_dd;
    } else if (idx1 < num_diff_nodes) {
        sparse_ptr = &_sparse_db;
        idx2 = idx2 - num_diff_nodes;
    } else {
        sparse_ptr = &_sparse_bb;
        idx2 = idx2 - num_diff_nodes;
        idx1 = idx1 - num_diff_nodes;
    }

    return {sparse_ptr, idx1, idx2};
}

inline bool CouplingMatrices::_validate_idxs(Index& idx1, Index& idx2) const {
    if (idx1 < 0 || idx2 < 0 || idx2 >= get_num_nodes() ||
        idx1 >= get_num_nodes()) {
        return false;
    }

    if (idx1 > idx2) {
        std::swap(idx1, idx2);
    }

    return true;
}

inline bool CouplingMatrices::_validate_idx(Index idx) const {
    // return !(idx < 0 || idx > get_num_nodes());
    return idx >= 0 && idx <= get_num_nodes();
}

inline bool CouplingMatrices::_validate_conductor_value(double value) {
    return value >= 0.0;
}

bool CouplingMatrices::add_single(Index idx1, Index idx2, double val,
                                  CouplingMerge merge, bool verbose) {
    auto [sp_ptr, sp_idx1, sp_idx2] = _get_sp_ptr_and_sp_idx(idx1, idx2);
    if (sp_ptr == nullptr) {
        SPDLOG_LOGGER_ERROR(pycanha::get_logger(), "Invalid indexes.");
        return false;
    }
    if (idx1 == idx2) {
        // Its place is on the diagonal, which the blocks do not hold.
        SPDLOG_LOGGER_ERROR(pycanha::get_logger(),
                            "A node has no coupling with itself (index {}).",
                            idx1);
        return false;
    }
    if (!_validate_conductor_value(val)) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "Coupling should be positive.");
        return false;
    }

    const int block_id = block_id_of(sp_ptr);
    double* const stored = find_coupling(block_id, sp_idx1, sp_idx2);
    if (stored == nullptr) {
        // Not there yet: it joins the pending insertions of its block, which
        // are stored together, with their sources, at the first access that
        // needs them. One list holds at most 2^32 - 1 entries (their
        // positions are 32-bit).
        PendingBlock& pending = _pending.at(to_sizet(block_id));
        if (pending.values.size() >=
            std::numeric_limits<std::uint32_t>::max()) {
            store_pending(block_id);
        }
        const auto value_id = static_cast<std::uint32_t>(pending.values.size());
        const auto row = static_cast<StorageIndex>(sp_idx1);
        const auto col = static_cast<StorageIndex>(sp_idx2);
        pending.entries.push_back(
            {.row = row, .col = col, .value_id = value_id});
        pending.values.push_back(val);
        pending.where.insert(pending_key(sp_idx1, sp_idx2), value_id);
        sources_of(block_id).record_insert(row, col, Origin::user);
        note_structure_change();
        return true;
    }
    if (merge == CouplingMerge::NEW) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "Duplicated coupling at indexes ({}, {}). "
                           "Old value: {} left unchanged.",
                           sp_idx1, sp_idx2, *stored);
        return false;
    }
    if (verbose && merge == CouplingMerge::SUM) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "Duplicated coupling at indexes ({}, {}). "
                           "Adding up old value: {} with: {}",
                           sp_idx1, sp_idx2, *stored, val);
    } else if (verbose && !are_coupling_values_almost_equal(*stored, val)) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "Duplicated coupling at indexes ({}, {}). "
                           "Overwriting old value: {} with: {}",
                           sp_idx1, sp_idx2, *stored, val);
    }
    write_user_value(*sp_ptr, sp_idx1, sp_idx2, *stored, val, merge);
    return true;
}

// ---------------------------------------------------------------------------
// Bulk insertion
// ---------------------------------------------------------------------------

namespace {

using SpMat = Eigen::SparseMatrix<double, Eigen::RowMajor>;

// The compressed storage of a block as spans, valid until it is resized.
[[nodiscard]] std::span<SpMat::StorageIndex> outer_of(SpMat& matrix) {
    return {matrix.outerIndexPtr(), to_sizet(matrix.outerSize() + 1)};
}
[[nodiscard]] std::span<SpMat::StorageIndex> inner_of(SpMat& matrix) {
    return {matrix.innerIndexPtr(), to_sizet(matrix.data().size())};
}
[[nodiscard]] std::span<double> values_of(SpMat& matrix) {
    return {matrix.valuePtr(), to_sizet(matrix.data().size())};
}

[[nodiscard]] bool is_valid_coupling_value(double value) noexcept {
    return std::isfinite(value) && value >= 0.0;
}

// Grows the storage of a compressed block, and its sources, by `count`;
// returns the number of entries it held.
[[nodiscard]] Index grow_storage(SpMat& matrix, Index count) {
    const Index stored = matrix.nonZeros();
    matrix.resizeNonZeros(stored + count);
    return stored;
}

void note(BulkReport& report, std::string text) {
    if (report.first_rejections.size() < BulkReport::max_reported_rejections) {
        report.first_rejections.push_back(std::move(text));
    }
}

}  // namespace

CouplingMatrices::Appender::Appender(SpMat& matrix, CouplingSources& sources,
                                     Index count)
    : _write([&matrix, &sources, count] {
          const Index stored = grow_storage(matrix, count);
          // Eigen's nonZeros() still reads the old row pointers here: the
          // storage size is what the values array holds now.
          sources.resize_to(to_sizet(matrix.data().size()));
          return stored;
      }()),
      _outer(outer_of(matrix)),
      _inner(inner_of(matrix)),
      _values(values_of(matrix)),
      _origins(sources._origins) {}

void CouplingMatrices::Appender::push(StorageIndex row, StorageIndex col,
                                      double value, Origin origin) noexcept {
    if (_fill_row < 0) {
        _fill_row = row;
    }
    // Every row passed over ends where the next entry starts.
    while (_fill_row < row) {
        ++_fill_row;
        _outer[to_sizet(_fill_row)] = static_cast<StorageIndex>(_write);
    }
    _inner[to_sizet(_write)] = col;
    _values[to_sizet(_write)] = value;
    _origins[to_sizet(_write)] = origin;
    ++_write;
}

void CouplingMatrices::Appender::finish() noexcept {
    if (_fill_row < 0) {
        return;
    }
    const Index rows = to_idx(_outer.size()) - 1;
    while (_fill_row < rows) {
        ++_fill_row;
        _outer[to_sizet(_fill_row)] = static_cast<StorageIndex>(_write);
    }
}

CouplingMatrices::BlockAppenders::BlockAppenders(
    const CouplingMatrices& matrices, const std::array<Index, 3>& counts) {
    for (std::size_t block_id = 0; block_id < counts.size(); ++block_id) {
        if (counts.at(block_id) > 0) {
            _appenders.at(block_id).emplace(
                matrices.block(static_cast<int>(block_id)),
                matrices.sources_of(static_cast<int>(block_id)),
                counts.at(block_id));
        }
    }
}

void CouplingMatrices::BlockAppenders::push(const Resolved& resolved,
                                            double value, Origin origin) {
    auto& appender = _appenders.at(to_sizet(resolved.block_id));
    if (appender.has_value()) {
        appender->push(resolved.position.row, resolved.position.col, value,
                       origin);
    }
}

void CouplingMatrices::BlockAppenders::finish() noexcept {
    for (auto& appender : _appenders) {
        if (appender.has_value()) {
            appender->finish();
        }
    }
}

SpMat& CouplingMatrices::block(int block_id) const noexcept {
    if (block_id == 0) {
        return _sparse_dd;
    }
    return block_id == 1 ? _sparse_db : _sparse_bb;
}

CouplingSources& CouplingMatrices::sources_of(int block_id) const noexcept {
    if (block_id == 0) {
        return _sources[0];
    }
    return block_id == 1 ? _sources[1] : _sources[2];
}

int CouplingMatrices::block_id_of(const SpMat* matrix) const noexcept {
    if (matrix == &_sparse_dd) {
        return 0;
    }
    return matrix == &_sparse_db ? 1 : 2;
}

double* CouplingMatrices::find_value(SpMat& matrix, Index row, Index col) {
    const auto outer = outer_of(matrix);
    const auto begin = to_sizet(outer[to_sizet(row)]);
    // An uncompressed row ends before the start of the next one.
    const std::size_t end =
        matrix.isCompressed()
            ? to_sizet(outer[to_sizet(row) + 1U])
            : begin + to_sizet(std::span<const StorageIndex>(
                          matrix.innerNonZeroPtr(),
                          to_sizet(matrix.outerSize()))[to_sizet(row)]);
    const std::span<const StorageIndex> cols =
        std::span<const StorageIndex>(matrix.innerIndexPtr(), end)
            .subspan(begin);
    const auto stored_col = static_cast<StorageIndex>(col);
    const auto found = std::ranges::lower_bound(cols, stored_col);
    if (found == cols.end() || *found != stored_col) {
        return nullptr;
    }
    const std::span<double> values(matrix.valuePtr(), end);
    return &values[begin +
                   to_sizet(std::ranges::distance(cols.begin(), found))];
}

Origin& CouplingMatrices::source_of(int block_id, const double* value) {
    const double* const first = block(block_id).valuePtr();
    return sources_of(block_id)._origins[to_sizet(std::distance(first, value))];
}

void CouplingMatrices::write_user_value(SpMat& matrix, Index row, Index col,
                                        double& stored, double value,
                                        CouplingMerge merge) {
    stored = merge == CouplingMerge::SUM ? stored + value : value;
    if (solving()) {
        return;
    }
    const int block_id = block_id_of(&matrix);
    if (find_pending(block_id, row, col) != nullptr) {
        // Not stored yet: it is the user's already, and no formula marked it.
        _write_marked = false;
        return;
    }
    CouplingSources& block_sources = sources_of(block_id);
    if (matrix.isCompressed() && block_sources.is_laid_out()) {
        // A user value drops the formula mark: Couplings releases the
        // formula of a lower rank there, and nothing below the user goes
        // on a user's value again without marking it. The mark is read only
        // where one can be.
        Origin& source = source_of(block_id, &stored);
        _write_marked = _marks_in_use && detail::has_formula_mark(source);
        source = Origin::user;
        return;
    }
    _write_marked = false;
    // Compressing here would cost a pass over the block for every write that
    // follows an insert, and would move the values.
    block_sources.record_override(static_cast<StorageIndex>(row),
                                  static_cast<StorageIndex>(col));
}

CouplingMatrices::ValueWrite CouplingMatrices::write_value(Index idx1,
                                                           Index idx2,
                                                           double value,
                                                           Origin producer) {
    auto [sp_ptr, sp_idx1, sp_idx2] = _get_sp_ptr_and_sp_idx(idx1, idx2);
    if (sp_ptr == nullptr) {
        return ValueWrite::missing;
    }
    store_pending(block_id_of(sp_ptr));
    double* stored = find_value(*sp_ptr, sp_idx1, sp_idx2);
    if (stored == nullptr) {
        return ValueWrite::missing;
    }
    if (producer == Origin::user) {
        write_user_value(*sp_ptr, sp_idx1, sp_idx2, *stored, value,
                         CouplingMerge::OVERWRITE);
        return ValueWrite::written;
    }
    const int block_id = block_id_of(sp_ptr);
    if (!sp_ptr->isCompressed() || !sources_of(block_id).is_laid_out()) {
        compress_block(block_id);
        stored = find_value(*sp_ptr, sp_idx1, sp_idx2);
    }
    Origin& source = source_of(block_id, stored);
    const bool written = CouplingSources::write(
        source, *stored, value, producer, CouplingMerge::OVERWRITE, solving());
    _write_marked = !solving() && detail::has_formula_mark(source);
    return written ? ValueWrite::written : ValueWrite::kept;
}

CouplingMatrices::RowGuard::RowGuard(CouplingMatrices& matrices,
                                     CouplingBlock block, Origin generator)
    : RowGuard(matrices.value_storage(block), matrices.sources(block),
               generator) {}

CouplingMatrices::RowGuard::RowGuard(const BlockStorage& storage,
                                     const CouplingSources& sources,
                                     Origin generator)
    : _sources(&sources),
      _generator(generator),
      _outer(storage.outer),
      _inner(storage.inner),
      _values(storage.values),
      _next(find_protected(0U)),
      _next_row(find_row(0)) {}

std::size_t CouplingMatrices::RowGuard::find_protected(std::size_t from) const {
    return _sources->find_other(_generator, from);
}

Index CouplingMatrices::RowGuard::find_row(Index from) const {
    const auto num_rows = std::ssize(_outer) - 1;
    if (!has_next()) {
        return num_rows;
    }
    // Usually near when there are many, so a few rows are tried first.
    constexpr Index near = 8;
    const Index near_end = std::min<Index>(from + near, num_rows);
    for (Index row = from; row < near_end; ++row) {
        if (_next < to_sizet(_outer[to_sizet(row) + 1U])) {
            return row;
        }
    }
    const auto later = _outer.subspan(to_sizet(near_end) + 1U);
    const auto found =
        std::ranges::upper_bound(later, static_cast<StorageIndex>(_next));
    return near_end + std::ranges::distance(later.begin(), found);
}

void CouplingMatrices::RowGuard::before_row(Index row) {
    if (!has_next() || row != _next_row) {
        return;
    }
    const auto row_end = to_sizet(_outer[to_sizet(row) + 1U]);
    while (_next < row_end) {
        const Origin made_by = detail::origin_in(_sources->laid_out()[_next]);
        _kept.push_back({.position = _next,
                         .value = _values[_next],
                         .generated = rank(made_by) == OriginRank::generated});
        _next = find_protected(_next + 1U);
    }
    _next_row = find_row(row + 1);
}

void CouplingMatrices::RowGuard::after_row(const HandOver& hand_over) {
    for (const Kept& kept : _kept) {
        if (kept.generated && _values[kept.position] != 0.0) {
            hand_over(Index{_inner[kept.position]}, _values[kept.position]);
        }
        _values[kept.position] = kept.value;
    }
    _kept.clear();
}

CouplingMatrices::Resolved CouplingMatrices::resolve(Index first,
                                                     Index second) const {
    const Index num_diff = _sparse_dd.rows();
    const Index num_nodes = num_diff + _sparse_db.cols();
    if (first < 0 || second < 0 || first >= num_nodes || second >= num_nodes ||
        first == second) {
        return {};
    }
    const Index low = std::min(first, second);
    const Index high = std::max(first, second);
    if (high < num_diff) {
        return {.block_id = 0,
                .position = {.row = static_cast<StorageIndex>(low),
                             .col = static_cast<StorageIndex>(high)}};
    }
    if (low < num_diff) {
        return {
            .block_id = 1,
            .position = {.row = static_cast<StorageIndex>(low),
                         .col = static_cast<StorageIndex>(high - num_diff)}};
    }
    return {.block_id = 2,
            .position = {.row = static_cast<StorageIndex>(low - num_diff),
                         .col = static_cast<StorageIndex>(high - num_diff)}};
}

CouplingMatrices::BlockPosition CouplingMatrices::last_stored(
    const SpMat& matrix) {
    const Index stored = matrix.nonZeros();
    if (stored == 0) {
        return {};
    }
    const std::span<const StorageIndex> outer(matrix.outerIndexPtr(),
                                              to_sizet(matrix.outerSize() + 1));
    // The last row whose start lies before the last entry.
    const auto row_end =
        std::ranges::upper_bound(outer, static_cast<StorageIndex>(stored - 1));
    const auto row =
        static_cast<StorageIndex>(std::distance(outer.begin(), row_end) - 1);
    const std::span<const StorageIndex> inner(matrix.innerIndexPtr(),
                                              to_sizet(stored));
    return {.row = row, .col = inner.back()};
}

bool CouplingMatrices::check_chunk(const CouplingChunk& chunk,
                                   std::size_t chunk_id,
                                   std::array<BlockPosition, 3>& last,
                                   std::array<Index, 3>& counts,
                                   BulkReport& report) const {
    const std::size_t size = chunk.idx_1.size();
    if (chunk.idx_2.size() != size || chunk.values.size() != size) {
        report.rejected += size;
        note(report, "chunk " + std::to_string(chunk_id) +
                         ": index and value arrays differ in length");
        return false;
    }
    std::array<BlockPosition, 3> chunk_last = last;
    std::array<Index, 3> chunk_counts{};
    for (std::size_t entry = 0; entry < size; ++entry) {
        const Resolved resolved =
            resolve(Index{chunk.offset} + chunk.idx_1[entry],
                    Index{chunk.offset} + chunk.idx_2[entry]);
        if (resolved.block_id < 0 ||
            !is_valid_coupling_value(chunk.values[entry]) ||
            !(chunk_last.at(to_sizet(resolved.block_id)) < resolved.position)) {
            report.rejected += size;
            note(report, "chunk " + std::to_string(chunk_id) + ", entry " +
                             std::to_string(entry) +
                             ": bad index or value, or out of order");
            return false;
        }
        chunk_last.at(to_sizet(resolved.block_id)) = resolved.position;
        ++chunk_counts.at(to_sizet(resolved.block_id));
    }
    last = chunk_last;
    for (std::size_t block_id = 0; block_id < counts.size(); ++block_id) {
        counts.at(block_id) += chunk_counts.at(block_id);
    }
    return true;
}

BulkReport CouplingMatrices::append_couplings(
    std::span<const CouplingChunk> chunks, Origin source) {
    BulkReport report;
    std::array<BlockPosition, 3> last{};
    for (std::size_t block_id = 0; block_id < last.size(); ++block_id) {
        compress_block(static_cast<int>(block_id));
        last.at(block_id) = last_stored(block(static_cast<int>(block_id)));
    }

    // Pass 1: every chunk is checked whole, before anything is written.
    std::array<Index, 3> counts{};
    std::vector<bool> accepted(chunks.size(), false);
    for (std::size_t chunk_id = 0; chunk_id < chunks.size(); ++chunk_id) {
        accepted[chunk_id] =
            check_chunk(chunks[chunk_id], chunk_id, last, counts, report);
    }

    // Pass 2: straight into the storage.
    BlockAppenders appenders(*this, counts);
    for (std::size_t chunk_id = 0; chunk_id < chunks.size(); ++chunk_id) {
        if (!accepted[chunk_id]) {
            continue;
        }
        const CouplingChunk& chunk = chunks[chunk_id];
        for (std::size_t entry = 0; entry < chunk.idx_1.size(); ++entry) {
            appenders.push(resolve(Index{chunk.offset} + chunk.idx_1[entry],
                                   Index{chunk.offset} + chunk.idx_2[entry]),
                           chunk.values[entry], source);
        }
        report.accepted += chunk.idx_1.size();
    }
    appenders.finish();
    if (report.accepted > 0) {
        note_structure_change();
    }

    if (report.rejected > 0) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "append_couplings: {} couplings rejected, e.g. {}",
                           report.rejected, report.first_rejections.front());
    }
    return report;
}

void CouplingMatrices::BulkWriter::plan(const Resolved& resolved) {
    Block& target = _blocks.at(to_sizet(resolved.block_id));
    if (target.count == 0) {
        target.first = resolved.position;
    } else {
        target.in_order = target.in_order && target.last < resolved.position;
    }
    target.last = resolved.position;
    ++target.count;
}

void CouplingMatrices::BulkWriter::open() {
    for (std::size_t block_id = 0; block_id < _blocks.size(); ++block_id) {
        Block& target = _blocks.at(block_id);
        if (target.count == 0) {
            continue;
        }
        const auto id = static_cast<int>(block_id);
        _matrices->compress_block(id);
        SpMat& matrix = _matrices->block(id);
        if (target.in_order && last_stored(matrix) < target.first) {
            target.appender.emplace(matrix, _matrices->sources_of(id),
                                    target.count);
        } else {
            target.pending.reserve(to_sizet(target.count));
        }
    }
}

void CouplingMatrices::BulkWriter::put(const Resolved& resolved, double value,
                                       std::uint32_t value_id) {
    Block& target = _blocks.at(to_sizet(resolved.block_id));
    if (target.appender.has_value()) {
        target.appender->push(resolved.position.row, resolved.position.col,
                              value, _origins.of(value_id));
    } else {
        target.pending.push_back({.row = resolved.position.row,
                                  .col = resolved.position.col,
                                  .value_id = value_id});
    }
}

std::size_t CouplingMatrices::BulkWriter::finish(std::span<const double> values,
                                                 CouplingMerge merge,
                                                 BulkReport& report) {
    std::size_t taken = 0;
    Index inserted = 0;
    for (std::size_t block_id = 0; block_id < _blocks.size(); ++block_id) {
        Block& target = _blocks.at(block_id);
        if (target.appender.has_value()) {
            target.appender->finish();
            // Appended entries all come after what the block stored.
            inserted += target.count;
        } else {
            const auto id = static_cast<int>(block_id);
            inserted +=
                merge_entries(_matrices->block(id), _matrices->sources_of(id),
                              target.pending, values,
                              MergeRule{.origins = _origins,
                                        .merge = merge,
                                        .solving = _matrices->solving()},
                              report);
        }
        taken += to_sizet(target.count);
    }
    if (inserted > 0) {
        _matrices->note_structure_change();
    }
    return taken;
}

void CouplingMatrices::sort_entries(std::vector<BlockEntry>& entries,
                                    Index rows) {
    // A stable counting sort on the rows, then each row on its columns.
    // Stable both times, so duplicates keep the call order.
    const auto by_position = [](const BlockEntry& lhs, const BlockEntry& rhs) {
        return lhs.row < rhs.row || (lhs.row == rhs.row && lhs.col < rhs.col);
    };
    if (std::ranges::is_sorted(entries, by_position)) {
        return;
    }
    std::vector<Index> row_start(to_sizet(rows + 1), 0);
    for (const BlockEntry& entry : entries) {
        ++row_start[to_sizet(entry.row + 1)];
    }
    std::partial_sum(row_start.begin(), row_start.end(), row_start.begin());
    std::vector<BlockEntry> sorted(entries.size());
    for (const BlockEntry& entry : entries) {
        sorted[to_sizet(row_start[to_sizet(entry.row)]++)] = entry;
    }
    entries.swap(sorted);
    auto begin = entries.begin();
    while (begin != entries.end()) {
        const auto end = std::ranges::find_if(
            begin, entries.end(), [row = begin->row](const BlockEntry& entry) {
                return entry.row != row;
            });
        std::stable_sort(begin, end, by_position);
        begin = end;
    }
}

std::vector<CouplingMatrices::RowGrowth> CouplingMatrices::count_growth(
    SpMat& matrix, std::span<const BlockEntry> entries, BulkReport& report) {
    const auto outer = outer_of(matrix);
    const auto inner = inner_of(matrix);
    std::vector<RowGrowth> growth;
    std::size_t next = 0;
    while (next < entries.size()) {
        const StorageIndex row = entries[next].row;
        Index stored = outer[to_sizet(row)];
        const Index stored_end = outer[to_sizet(row) + 1];
        Index added = 0;
        while (next < entries.size() && entries[next].row == row) {
            // A group of entries for the same column counts once.
            const StorageIndex col = entries[next].col;
            // Measured within the tail: iterators of two different spans
            // cannot be subtracted, and MSVC's debug STL asserts on it.
            const auto tail = entries.subspan(next);
            const std::size_t group_end =
                next + to_sizet(std::ranges::find_if(
                                    tail,
                                    [row, col](const BlockEntry& entry) {
                                        return entry.row != row ||
                                               entry.col != col;
                                    }) -
                                tail.begin());
            while (stored < stored_end && inner[to_sizet(stored)] < col) {
                ++stored;
            }
            const bool exists =
                stored < stored_end && inner[to_sizet(stored)] == col;
            report.merged += (group_end - next) - (exists ? 0U : 1U);
            added += exists ? 0 : 1;
            next = group_end;
        }
        growth.push_back({.row = row, .added = added});
    }
    return growth;
}

Index CouplingMatrices::merge_row(SpMat& matrix, CouplingSources& sources,
                                  std::span<const BlockEntry> row_entries,
                                  std::span<const double> values,
                                  const MergeRule& rule, Index old_begin,
                                  Index old_end, Index write,
                                  BulkReport& report) {
    const auto inner = inner_of(matrix);
    const auto stored_values = values_of(matrix);
    const std::span<Origin> origins(sources._origins);
    // Moves the last unread stored entry to its new place.
    const auto move_entry = [&](std::size_t from, std::size_t to) {
        stored_values[to] = stored_values[from];
        origins[to] = origins[from];
    };
    Index read = old_end;
    std::size_t next = row_entries.size();
    while (next > 0 || read > old_begin) {
        const StorageIndex new_col =
            next > 0 ? row_entries[next - 1].col : StorageIndex{-1};
        const StorageIndex old_col =
            read > old_begin ? inner[to_sizet(read - 1)] : StorageIndex{-1};
        --write;
        const std::size_t to = to_sizet(write);
        if (old_col > new_col) {
            inner[to] = old_col;
            move_entry(to_sizet(read - 1), to);
            --read;
            continue;
        }
        // The group of entries for this column, in call order.
        std::size_t group_begin = next;
        while (group_begin > 0 && row_entries[group_begin - 1].col == new_col) {
            --group_begin;
        }
        auto group = row_entries.subspan(group_begin, next - group_begin);
        if (old_col == new_col) {
            move_entry(to_sizet(read - 1), to);
            --read;
        } else {
            // A new coupling takes the first entry's value and source.
            const std::uint32_t value_id = group.front().value_id;
            stored_values[to] = values[value_id];
            origins[to] = rule.origins.of(value_id);
            group = group.subspan(1);
        }
        inner[to] = new_col;
        // One write after the other, as the same number of single calls.
        for (const BlockEntry& entry : group) {
            const bool written = CouplingSources::write(
                origins[to], stored_values[to], values[entry.value_id],
                rule.origins.of(entry.value_id), rule.merge, rule.solving);
            report.kept += written ? 0U : 1U;
        }
        next = group_begin;
    }
    return write;
}

Index CouplingMatrices::merge_entries(SpMat& matrix, CouplingSources& sources,
                                      std::vector<BlockEntry>& entries,
                                      std::span<const double> values,
                                      const MergeRule& rule,
                                      BulkReport& report) {
    if (entries.empty()) {
        return 0;
    }
    matrix.makeCompressed();
    sources.apply_pending(matrix);
    sort_entries(entries, matrix.outerSize());
    const std::vector<RowGrowth> growth = count_growth(matrix, entries, report);
    const Index inserted = std::accumulate(
        growth.begin(), growth.end(), Index{0},
        [](Index sum, const RowGrowth& row) { return sum + row.added; });
    Index shift = inserted;
    matrix.resizeNonZeros(matrix.nonZeros() + shift);
    // Eigen's nonZeros() still reads the old row pointers here: the storage
    // size is what the values array holds now.
    sources.resize_to(to_sizet(matrix.data().size()));
    const auto outer = outer_of(matrix);
    const auto inner = inner_of(matrix);
    const auto stored_values = values_of(matrix);
    const std::span<Origin> stored_origins(sources._origins);

    // From the last row up: rows only ever move towards the end, by the
    // growth of the rows before them, so nothing is overwritten before it is
    // read and no second buffer is needed.
    std::size_t pending_rows = growth.size();
    std::size_t entry_end = entries.size();
    // The rows between two merged rows all move by the same shift: their
    // sources move as one run, [run_begin, run_end), just before the merged
    // row below them writes into the place they leave.
    Index run_begin = 0;
    Index run_end = 0;
    const auto move_run = [&] {
        std::copy_backward(stored_origins.begin() + run_begin,
                           stored_origins.begin() + run_end,
                           stored_origins.begin() + run_end + shift);
        run_end = run_begin;
    };
    for (Index row = matrix.outerSize() - 1;
         row >= 0 && (shift > 0 || pending_rows > 0); --row) {
        const Index old_begin = outer[to_sizet(row)];
        const Index old_end = outer[to_sizet(row) + 1];
        outer[to_sizet(row) + 1] = static_cast<StorageIndex>(old_end + shift);
        if (pending_rows == 0 || growth[pending_rows - 1].row != row) {
            std::copy_backward(inner.begin() + old_begin,
                               inner.begin() + old_end,
                               inner.begin() + old_end + shift);
            std::copy_backward(stored_values.begin() + old_begin,
                               stored_values.begin() + old_end,
                               stored_values.begin() + old_end + shift);
            if (run_end == run_begin) {
                run_end = old_end;
            }
            run_begin = old_begin;
            continue;
        }
        move_run();
        run_begin = old_begin;
        run_end = old_begin;
        std::size_t entry_begin = entry_end;
        while (entry_begin > 0 && entries[entry_begin - 1].row == row) {
            --entry_begin;
        }
        static_cast<void>(merge_row(
            matrix, sources,
            std::span(entries).subspan(entry_begin, entry_end - entry_begin),
            values, rule, old_begin, old_end, old_end + shift, report));
        shift -= growth[pending_rows - 1].added;
        --pending_rows;
        entry_end = entry_begin;
    }
    move_run();
    return inserted;
}

void CouplingMatrices::reorder(std::span<const Index> old_to_new,
                               Index old_diff_count, Index diff_count,
                               Index bound_count) {
    // The old blocks are read; fresh blocks of the new sizes are written.
    compress();
    std::array<SpMat, 3> old_blocks{
        std::move(_sparse_dd), std::move(_sparse_db), std::move(_sparse_bb)};
    // The sources of every stored entry, in storage order block after block:
    // the order in which for_each_entry below visits the entries.
    std::vector<Origin> origins;
    origins.reserve(to_sizet(old_blocks[0].nonZeros() +
                             old_blocks[1].nonZeros() +
                             old_blocks[2].nonZeros()));
    for (const CouplingSources& block_sources : _sources) {
        const std::span<const Origin> laid_out = block_sources.laid_out();
        origins.insert(origins.end(), laid_out.begin(), laid_out.end());
    }
    _sparse_dd = SpMat(diff_count, diff_count);
    _sparse_db = SpMat(diff_count, bound_count);
    _sparse_bb = SpMat(bound_count, bound_count);
    _sources = {};

    // Where each old block's rows and columns start in the old order.
    const std::array<std::pair<Index, Index>, 3> offsets{
        {{0, 0}, {0, old_diff_count}, {old_diff_count, old_diff_count}}};
    // Every stored entry in storage order, with its value.
    const auto for_each_entry = [&](const auto& visit) {
        for (std::size_t block_id = 0; block_id < old_blocks.size();
             ++block_id) {
            SpMat& old_block = old_blocks.at(block_id);
            const auto [row_offset, col_offset] = offsets.at(block_id);
            const auto outer = outer_of(old_block);
            const auto inner = inner_of(old_block);
            const auto stored_values = values_of(old_block);
            for (Index row = 0; row < old_block.outerSize(); ++row) {
                const Index new_row = old_to_new[to_sizet(row + row_offset)];
                for (auto entry = to_sizet(outer[to_sizet(row)]);
                     entry < to_sizet(outer[to_sizet(row) + 1]); ++entry) {
                    visit(resolve(new_row,
                                  old_to_new[to_sizet(Index{inner[entry]} +
                                                      col_offset)]),
                          stored_values[entry]);
                }
            }
        }
    };

    // The bulk writer appends a block whose entries arrive in storage order
    // and sorts the others; its sort reads the values and the sources by
    // position.
    std::vector<double> values;
    values.reserve(origins.size());
    BulkWriter writer(*this,
                      EntryOrigins{.all = Origin::user, .each = origins});
    for_each_entry([&](const Resolved& resolved, double value) {
        writer.plan(resolved);
        values.push_back(value);
    });
    writer.open();
    std::uint32_t value_id = 0;
    for_each_entry([&](const Resolved& resolved, double value) {
        writer.put(resolved, value, value_id++);
    });
    // Every stored coupling is written again into the fresh blocks, so the
    // writer bumps the structure version once when there is any.
    BulkReport report;
    static_cast<void>(writer.finish(values, CouplingMerge::OVERWRITE, report));
}

void CouplingMatrices::remap_block(int block_id, std::span<const Index> row_map,
                                   std::span<const Index> col_map, Index rows,
                                   Index cols) {
    compress_block(block_id);
    SpMat& matrix = block(block_id);
    std::vector<Origin>& kept_origins = sources_of(block_id)._origins;
    const std::span<Origin> origins(kept_origins);
    const auto map_row = [&row_map](Index row) {
        return row_map.empty() ? row : row_map[to_sizet(row)];
    };
    const auto map_col = [&col_map](Index col) {
        return col_map.empty() ? col : col_map[to_sizet(col)];
    };

    const auto outer = outer_of(matrix);
    const auto inner = inner_of(matrix);
    const auto values = values_of(matrix);
    std::vector<StorageIndex> new_outer(to_sizet(rows + 1), 0);
    Index write = 0;
    // Both maps are monotone, so the rows keep their order and every row
    // keeps its columns sorted: one forward compaction, never a sort.
    for (Index row = 0; row < matrix.outerSize(); ++row) {
        const Index new_row = map_row(row);
        if (new_row < 0) {
            continue;
        }
        StorageIndex kept = 0;
        for (Index read = outer[to_sizet(row)]; read < outer[to_sizet(row) + 1];
             ++read) {
            const Index new_col = map_col(inner[to_sizet(read)]);
            if (new_col < 0) {
                continue;
            }
            inner[to_sizet(write)] = static_cast<StorageIndex>(new_col);
            values[to_sizet(write)] = values[to_sizet(read)];
            origins[to_sizet(write)] = origins[to_sizet(read)];
            ++write;
            ++kept;
        }
        new_outer[to_sizet(new_row + 1)] = kept;
    }
    std::partial_sum(new_outer.begin(), new_outer.end(), new_outer.begin());

    // Hand the compacted storage to a matrix of the new size: the index and
    // value arrays change owner, they are not copied.
    SpMat resized(rows, cols);
    resized.data().swap(matrix.data());
    resized.data().resize(write);
    std::ranges::copy(new_outer, resized.outerIndexPtr());
    matrix.swap(resized);
    kept_origins.resize(to_sizet(write));
}

void CouplingMatrices::resize_block(int block_id, Index rows, Index cols) {
    SpMat& matrix = block(block_id);
    if (matrix.rows() == rows && matrix.cols() == cols) {
        return;
    }
    if (rows < matrix.rows() || cols < matrix.cols()) {
        // The rows and columns that stay keep their index.
        const auto keep_first = [](Index old_size, Index new_size) {
            std::vector<Index> map(to_sizet(old_size), Index{-1});
            std::iota(map.begin(), map.begin() + std::min(old_size, new_size),
                      Index{0});
            return map;
        };
        remap_block(block_id, keep_first(matrix.rows(), rows),
                    keep_first(matrix.cols(), cols), rows, cols);
        return;
    }
    // Nodes appended at the end of their block only add empty rows and
    // columns, which a conservative resize adds in place: the stored entries
    // and their sources do not move. Eigen empties a block that gets no row
    // or no column, which can only be a block that held nothing.
    matrix.conservativeResize(rows, cols);
    if (rows == 0 || cols == 0) {
        sources_of(block_id).clear();
    }
}

void CouplingMatrices::resize_blocks(Index diff_count, Index bound_count) {
    resize_block(0, diff_count, diff_count);
    resize_block(1, diff_count, bound_count);
    resize_block(2, bound_count, bound_count);
}
