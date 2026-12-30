
/// C++ Implementation of ThermalConductos (TCs)
/**
 * Contain all the information regarding the thermal conductors in such a way
 * that it can be easily an efficiently readed by the solvers. The information
 * is stored in sparse matrices as defined by Eigen
 * (Eigen::SparseMatrix<double>).
 *
 */

#pragma once

#include <Eigen/Sparse>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/couplingsources.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/solvedepth.hpp"

namespace pycanha {

namespace detail {
class CouplingClaim;
class NetworkMerge;
}  // namespace detail

/// The three blocks of a CouplingMatrices: diffusive-diffusive,
/// diffusive-boundary and boundary-boundary.
enum class CouplingBlock : std::uint8_t {
    dd,
    db,
    bb,
};

class CouplingMatrices {
    friend class Nodes;
    friend class Couplings;
    // Marks the couplings its formulas target (see formula_mark).
    friend class Formulas;
    friend class ThermalNetwork;
    friend struct CouplingMatricesTestAccess;
    friend class detail::CouplingClaim;
    friend class detail::NetworkMerge;

  public:
    using SparseRowMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;
    using StorageIndex = SparseRowMatrix::StorageIndex;

    // Interface
    [[nodiscard]] inline Index get_num_diff_nodes() const;
    [[nodiscard]] inline Index get_num_bound_nodes() const;
    [[nodiscard]] inline Index get_num_nodes() const;

    /// The blocks, read only. Only CouplingMatrices and Couplings change
    /// which couplings they store, so that the source of every stored
    /// coupling moves with it.
    ///
    /// A coupling added one at a time (add_*_coupling_from_node_idxs) that is
    /// not stored yet waits in a list of pending insertions; a block receives
    /// its own at the first access that needs the stored entries, reading the
    /// block among them, so every block read here holds every coupling. The
    /// value, existence and count accessors see the pending insertions
    /// without storing them. Storing them moves the stored values, like any
    /// insertion: the value pointers taken before are lost.
    [[nodiscard]] const SparseRowMatrix& sparse_dd() const {
        store_pending(0);
        return _sparse_dd;
    }
    [[nodiscard]] const SparseRowMatrix& sparse_db() const {
        store_pending(1);
        return _sparse_db;
    }
    [[nodiscard]] const SparseRowMatrix& sparse_bb() const {
        store_pending(2);
        return _sparse_bb;
    }
    [[nodiscard]] const SparseRowMatrix& sparse(CouplingBlock block) const;

    /// Who made each stored coupling of a block, see CouplingSources.
    [[nodiscard]] const CouplingSources& sources(
        CouplingBlock block) const noexcept;

    /// The compressed storage of one block, with the values writable in
    /// place and the pattern read only. Valid until the block's structure
    /// changes. Writing a value this way changes no source.
    struct BlockStorage {
        std::span<const StorageIndex> outer;
        std::span<const StorageIndex> inner;
        std::span<double> values;
    };
    /// Compresses the block first (see compress()).
    [[nodiscard]] BlockStorage value_storage(CouplingBlock block);

    /// Gives every coupling of a block the maker it had when `kept` was
    /// copied from the sources of the same stored couplings; one that a
    /// compiled formula of a generator or a file gives now keeps its own.
    void restore_sources(CouplingBlock block, std::span<const Origin> kept);

    /// Sets to 0 every coupling that `maker` made and leaves it to the
    /// generator `next`. The couplings stay stored: no structure changes.
    void give_up(Origin maker, Origin next);

    /// For a generator that rewrites every value of a block through
    /// value_storage(), row by row: keeps the couplings that another made.
    ///
    /// Call before_row() and after_row() around the write of next_row(); the
    /// rows are written in increasing order and the others need no call. The
    /// kept couplings get their value back. What the generator wrote on one
    /// of a user or a file, which stands for the whole coupling, is dropped;
    /// what it wrote on one of another generator, which is one more path
    /// between the two nodes, is handed over: after_row() passes its column
    /// in the block and its value. The block's structure must not change in
    /// between.
    class RowGuard {
      public:
        using HandOver = std::function<void(Index column, double value)>;

        RowGuard(CouplingMatrices& matrices, CouplingBlock block,
                 Origin generator);

        /// The next row with a coupling to keep, when there is one.
        [[nodiscard]] bool has_next() const noexcept {
            return _next < _values.size();
        }
        [[nodiscard]] Index next_row() const noexcept { return _next_row; }
        /// Nothing happens for a row other than next_row().
        void before_row(Index row);
        void after_row(const HandOver& hand_over);

      private:
        struct Kept {
            std::size_t position;
            double value;
            bool generated;
        };
        RowGuard(const BlockStorage& storage, const CouplingSources& sources,
                 Origin generator);
        // The first coupling from `from` on that the generator did not make.
        [[nodiscard]] std::size_t find_protected(std::size_t from) const;
        // The row of _next, which is `from` or a later one.
        [[nodiscard]] Index find_row(Index from) const;

        const CouplingSources* _sources;
        Origin _generator;
        std::span<const StorageIndex> _outer;
        std::span<const StorageIndex> _inner;
        std::span<double> _values;
        // The protected couplings of the row being written.
        std::vector<Kept> _kept;
        std::size_t _next = 0;
        Index _next_row = 0;
    };

    /// Between enter_solve() and leave_solve(), which a solver calls once
    /// per solve, a write changes values only, never a source. A coupling
    /// inserted then still gets the source of its writer. Solves may nest.
    void enter_solve() noexcept { _solve_depth.enter(); }
    void leave_solve() noexcept { _solve_depth.leave(); }
    [[nodiscard]] bool solving() const noexcept {
        return _solve_depth.solving();
    }

    // Constructors
    CouplingMatrices();

    // Add couplings. Each call is a user write and returns whether it wrote
    // the value; see CouplingSources for what it does to the source. A new
    // value for a stored coupling is written in place; a coupling that is not
    // stored yet joins the pending insertions, in amortised constant time,
    // and changes structure_version() at once. Indices out of range, the same
    // index twice and a negative value are refused: false, with a log message.
    bool add_ovw_coupling_from_node_idxs(
        Index idx1, Index idx2,
        double val);  ///< Add coupling, overwriting if already exists.
    bool add_ovw_coupling_from_node_idxs_verbose(
        Index idx1, Index idx2,
        double val);  ///< Add coupling, overwriting if already exists. Prints
                      ///< message if overwrite.
    bool add_sum_coupling_from_node_idxs(
        Index idx1, Index idx2,
        double val);  ///< Add coupling, sum the values if already exists.
    bool add_sum_coupling_from_node_idxs_verbose(
        Index idx1, Index idx2,
        double val);  ///< Add coupling, sum the values if already exists.
                      ///< Prints message if sum.
    bool add_new_coupling_from_node_idxs(
        Index idx1, Index idx2,
        double val);  ///< Add coupling, only if wasn't there already.

    // Get value
    double get_conductor_value_from_idx(Index idx1, Index idx2);

    /// Who made the coupling between internal nodes idx1 and idx2; nullopt
    /// when it is not stored or an index is invalid. Lays out the sources of
    /// couplings inserted one at a time first, which compresses the block.
    [[nodiscard]] std::optional<Origin> get_source_from_idx(Index idx1,
                                                            Index idx2);

    // Set value, a user write; returns whether the value was written.
    bool set_conductor_value_from_idx(Index idx1, Index idx2, double val);

    // Get value ref. Stores the pending insertions of the block first, so the
    // pointer is into the stored values and stays valid until
    // structure_version() changes.
    double* get_conductor_value_ref_from_idx(Index idx1, Index idx2);

    // Get address of value
    IntAddress get_conductor_value_address_from_idx(Index idx1, Index idx2);

    // Return the sparse matrix representation
    const Eigen::SparseMatrix<double, Eigen::RowMajor>* return_sparse_dd();
    [[nodiscard]] Eigen::SparseMatrix<double, Eigen::RowMajor> get_sparse_dd()
        const;

    // Return a copy of the sparse matrix
    Eigen::SparseMatrix<double, Eigen::RowMajor> sparse_dd_copy();
    Eigen::SparseMatrix<double, Eigen::RowMajor> sparse_db_copy();
    Eigen::SparseMatrix<double, Eigen::RowMajor> sparse_bb_copy();

    /// Stores the pending insertions and puts the three blocks in compressed
    /// storage. Both move the stored values, so a value pointer taken before
    /// it is lost, while one taken after it stays valid until
    /// structure_version() changes: only an insertion makes a block change
    /// again. The sources of couplings inserted one at a time are laid into
    /// place at the same time. Does nothing to a block already compressed
    /// with nothing pending.
    void compress();

    /// Changes whenever a coupling is inserted or removed, or the stored
    /// couplings move for a new node order; a bulk call changes it once. A
    /// new value for an existing coupling leaves it unchanged. Solvers compare
    /// it with the value seen by initialize(), because their patterns and index
    /// tables are built from the stored entries.
    [[nodiscard]] std::uint64_t structure_version() const noexcept {
        return _structure_version;
    }

    // Num couplings, the pending insertions included
    [[nodiscard]] Index get_num_diff_diff_couplings() const;
    [[nodiscard]] Index get_num_diff_bound_couplings() const;
    [[nodiscard]] Index get_num_bound_bound_couplings() const;
    [[nodiscard]] Index get_num_total_couplings() const;

    // For coupling iteration, in storage order.
    [[nodiscard]] std::tuple<Index, Index, double>
    get_idxs_and_coupling_value_from_coupling_idx(Index cidx) const;
    bool coupling_exists_from_idxs(Index idx1, Index idx2);

    void print_sparse() const;

    /// Specific bulk insertion by internal node index.
    /**
     * Writes the chunks straight into the compressed storage, in one pass and
     * without any temporary: no node-number lookup, no sorting, no merging.
     * The caller is in charge of the order. Within each block (dd, db, bb)
     * the entries of all the chunks, taken in turn, must be strictly
     * increasing in (lower index, higher index) and come after every
     * coupling already stored in that block; the row pointers are finalised
     * once, after the last chunk.
     *
     * That order is checked, O(k): a chunk that breaks it, or that holds an
     * index out of range, the same node twice or a negative or non-finite
     * value, is rejected whole and reported, never written. The matrices
     * must already have the size of the nodes (Couplings::append_couplings
     * sees to it). The couplings take @p source as their source.
     */
    BulkReport append_couplings(std::span<const CouplingChunk> chunks,
                                Origin source = Origin::user);

  private:
    // Mutable, with their sources: reading a block stores its pending
    // insertions first (see store_pending).
    mutable SparseRowMatrix _sparse_dd;
    mutable SparseRowMatrix _sparse_db;
    mutable SparseRowMatrix _sparse_bb;
    // One per block, in block order (dd, db, bb).
    mutable std::array<CouplingSources, 3> _sources;
    SolveDepth _solve_depth;

    std::uint64_t _structure_version = 0;

    void note_structure_change() noexcept { ++_structure_version; }

    // The structure version for which the formulas marked every coupling
    // they target (see formula_mark); no_marks when they have not.
    static constexpr std::uint64_t no_marks = ~std::uint64_t{0};
    // Mutable: forgetting the marks changes no coupling, so it goes through
    // the read-only access, which leaves the blocks as they are (the
    // writable access sizes them to the nodes).
    mutable std::uint64_t _formula_marks_at = no_marks;
    // Whether the coupling the last value write outside a solve wrote
    // carried the formula mark: Couplings reads it right after the write.
    bool _write_marked = false;
    // Whether a coupling of these blocks may carry the formula mark. Without
    // one a user write stores its source without reading the one there: on
    // a large model the read would be a cache miss.
    bool _marks_in_use = false;

    // Whether every coupling that a formula of a generator or a file
    // targets carries the mark: the formulas marked them for this structure.
    [[nodiscard]] bool formula_marks_complete() const noexcept {
        return _formula_marks_at == _structure_version;
    }
    // The formulas marked every coupling they target, for this structure;
    // `any_marked` says whether they marked one.
    void complete_formula_marks(bool any_marked) noexcept {
        _formula_marks_at = _structure_version;
        _marks_in_use = any_marked;
    }
    // The marks no longer tell where the formulas are.
    void forget_formula_marks() const noexcept { _formula_marks_at = no_marks; }
    // Sets or clears the formula mark of the stored coupling whose value is
    // at `value`, which a compiled formula holds; nothing for a pointer into
    // no block. The blocks are compressed with their sources laid out.
    void set_formula_mark(const double* value, bool marked) noexcept;
    // Sets the formula mark of stored couplings one value at a time: a
    // compile marks the target of each formula as the formula joins the
    // program. The blocks must not change while it is in use; a default one
    // marks nothing.
    class FormulaMarker {
      public:
        struct Block {
            std::span<const double> values;
            std::span<Origin> origins;
        };

        FormulaMarker() noexcept = default;
        explicit FormulaMarker(const std::array<Block, 3>& blocks) noexcept
            : _blocks(blocks) {}

        // Marks the stored coupling whose value is at `value`; nothing for
        // a pointer into no block.
        void mark(const double* value) noexcept {
            // std::less orders pointers into different arrays too.
            const std::less<> before;
            for (const Block& stored : _blocks) {
                if (before(value, stored.values.data()) ||
                    !before(value, std::to_address(stored.values.end()))) {
                    continue;
                }
                const auto position =
                    to_sizet(std::distance(stored.values.data(), value));
                if (position < stored.origins.size()) {
                    Origin& source = stored.origins[position];
                    source = static_cast<Origin>(std::to_underlying(source) |
                                                 detail::formula_mark);
                    _any = true;
                }
                return;
            }
        }
        // Whether it marked a coupling.
        [[nodiscard]] bool any() const noexcept { return _any; }

      private:
        std::array<Block, 3> _blocks{};
        bool _any = false;
    };
    // A marker over the three blocks as they are now.
    [[nodiscard]] FormulaMarker formula_marker() noexcept;
    // Clears the formula mark of the coupling between internal nodes idx1
    // and idx2, if it is stored and its block is laid out.
    void clear_formula_mark(Index idx1, Index idx2);
    // The source of the coupling between internal nodes idx1 and idx2 as it
    // is stored, with its formula mark (see get_source_from_idx).
    [[nodiscard]] std::optional<Origin> stored_source_from_idx(Index idx1,
                                                               Index idx2);

    // A coupling position in one block, compared in storage order.
    struct BlockPosition {
        StorageIndex row = -1;
        StorageIndex col = -1;

        [[nodiscard]] bool operator<(
            const BlockPosition& other) const noexcept {
            return row < other.row || (row == other.row && col < other.col);
        }
    };

    // A pair of internal node indices placed in its block (0 dd, 1 db, 2 bb);
    // block -1 when the pair cannot be stored.
    struct Resolved {
        int block_id = -1;
        BlockPosition position;
    };

    // One entry of a block, as (row, col) in that block, with the position
    // of its value in the caller's value array.
    struct BlockEntry {
        StorageIndex row;
        StorageIndex col;
        std::uint32_t value_id;
    };

    // The origin of each entry of a bulk call: one for all of them, or one
    // per entry, read by the entry's position in the value array.
    struct EntryOrigins {
        Origin all = Origin::user;
        std::span<const Origin> each{};

        [[nodiscard]] Origin of(std::uint32_t value_id) const {
            return each.empty() ? all : each[value_id];
        }
    };

    // How a bulk call writes onto the couplings already stored.
    struct MergeRule {
        EntryOrigins origins;
        CouplingMerge merge = CouplingMerge::OVERWRITE;
        bool solving = false;
    };

    // What became of an existing coupling given a value.
    enum class ValueWrite : std::uint8_t {
        // The coupling is not stored.
        missing,
        written,
        // The stored source outranks the producer, see
        // CouplingSources::write.
        kept,
    };

    // The entry of a position among the pending ones: open addressing with
    // linear probing over a power-of-two table kept at most half full.
    class PendingIndex {
      public:
        [[nodiscard]] const std::uint32_t* find(
            std::uint64_t key) const noexcept;
        // The key must not be there yet.
        void insert(std::uint64_t key, std::uint32_t entry);

      private:
        static constexpr std::uint64_t empty_key =
            std::numeric_limits<std::uint64_t>::max();
        [[nodiscard]] std::size_t first_slot(std::uint64_t key) const noexcept;
        void place(std::uint64_t key, std::uint32_t entry) noexcept;

        std::vector<std::uint64_t> _keys;
        std::vector<std::uint32_t> _entries;
        std::size_t _count = 0;
    };

    // The couplings of one block added one at a time and not stored yet, all
    // of them the user's: entry i has value values[i], and `where` finds an
    // entry by position. Each position appears once. Their sources are
    // recorded as the pending inserts of the block's CouplingSources.
    struct PendingBlock {
        std::vector<BlockEntry> entries;
        std::vector<double> values;
        PendingIndex where;
    };
    // Mutable: a read-only access to a block stores them.
    mutable std::array<PendingBlock, 3> _pending;

    [[nodiscard]] static std::uint64_t pending_key(Index row,
                                                   Index col) noexcept;
    // The value of a pending coupling of a block, or nullptr.
    [[nodiscard]] double* find_pending(int block_id, Index row, Index col);
    // The value of a coupling of a block, stored or pending, or nullptr.
    [[nodiscard]] double* find_coupling(int block_id, Index row, Index col);
    // Stores the pending insertions of one block, with their sources, in one
    // merge. The structure version was bumped when they were added.
    void store_pending(int block_id) const;

    // How many entries a merge adds to one row.
    struct RowGrowth {
        StorageIndex row;
        Index added;
    };

    // Writes entries given in (row, col) order after the last stored entry
    // of a compressed block: grows the storage once, fills the row pointers
    // as the rows go by and closes them in finish().
    class Appender {
      public:
        Appender(SparseRowMatrix& matrix, CouplingSources& sources,
                 Index count);
        void push(StorageIndex row, StorageIndex col, double value,
                  Origin origin) noexcept;
        void finish() noexcept;

      private:
        Index _write;
        std::span<StorageIndex> _outer;
        std::span<StorageIndex> _inner;
        std::span<double> _values;
        std::span<Origin> _origins;
        Index _fill_row{-1};
    };

    // One appender per block that receives entries.
    class BlockAppenders {
      public:
        BlockAppenders(const CouplingMatrices& matrices,
                       const std::array<Index, 3>& counts);
        void push(const Resolved& resolved, double value, Origin origin);
        void finish() noexcept;

      private:
        std::array<std::optional<Appender>, 3> _appenders;
    };

    // The general bulk path of Couplings::add_couplings, block by block:
    // every valid entry is first planned (to learn whether a block's entries
    // come in storage order after what it holds), then put: appended straight
    // into the block when they do, collected and merged in place otherwise.
    class BulkWriter {
      public:
        BulkWriter(CouplingMatrices& matrices,
                   const EntryOrigins& origins) noexcept
            : _matrices(&matrices), _origins(origins) {}
        void plan(const Resolved& resolved);
        void open();
        void put(const Resolved& resolved, double value,
                 std::uint32_t value_id);
        // Closes the appends and runs the merges; returns the entries taken.
        // Bumps the structure version once when a coupling that was not
        // stored before is stored.
        std::size_t finish(std::span<const double> values, CouplingMerge merge,
                           BulkReport& report);

      private:
        struct Block {
            Index count = 0;
            bool in_order = true;
            BlockPosition first;
            BlockPosition last;
            std::optional<Appender> appender;
            std::vector<BlockEntry> pending;
        };
        CouplingMatrices* _matrices;
        EntryOrigins _origins;
        std::array<Block, 3> _blocks;
    };

    // Block 0 is dd, 1 db, 2 bb.
    [[nodiscard]] SparseRowMatrix& block(int block_id) const noexcept;
    [[nodiscard]] CouplingSources& sources_of(int block_id) const noexcept;
    // The value of a stored entry of a block, compressed or not, or nullptr.
    [[nodiscard]] static double* find_value(SparseRowMatrix& matrix, Index row,
                                            Index col);
    // The source of a stored value of a block, which is compressed with its
    // sources laid out.
    [[nodiscard]] Origin& source_of(int block_id, const double* value);
    // Writes a user value onto a stored coupling. The source changes now
    // when the block's sources are laid out, else at the next compress.
    void write_user_value(SparseRowMatrix& matrix, Index row, Index col,
                          double& stored, double value, CouplingMerge merge);
    // Gives an existing coupling a value, as `producer`. The block must be
    // compressed unless a solve is running.
    ValueWrite write_value(Index idx1, Index idx2, double value,
                           Origin producer);
    // The block id of one of the three blocks.
    [[nodiscard]] int block_id_of(const SparseRowMatrix* matrix) const noexcept;

    // Stores the pending insertions of one block, compresses it and lays out
    // its sources.
    // Every path that moves stored entries starts here, so that the sources
    // are aligned with the values before they move.
    void compress_block(int block_id);

    // Places a pair of internal node indices in its block.
    [[nodiscard]] Resolved resolve(Index first, Index second) const;

    // Last stored entry of a compressed block, or (-1, -1) when it is empty.
    [[nodiscard]] static BlockPosition last_stored(
        const SparseRowMatrix& matrix);

    // Checks one chunk of append_couplings against the order left by the
    // chunks accepted before it, and accounts for it when it passes.
    [[nodiscard]] bool check_chunk(const CouplingChunk& chunk,
                                   std::size_t chunk_id,
                                   std::array<BlockPosition, 3>& last,
                                   std::array<Index, 3>& counts,
                                   BulkReport& report) const;

    // General bulk path: sorts `entries` by (row, col), keeping call order
    // among duplicates, and merges them into the block in place, from the
    // back, after one growth of the storage, moving the sources with the
    // values. Returns how many couplings it inserted (the others were
    // already stored).
    static Index merge_entries(SparseRowMatrix& matrix,
                               CouplingSources& sources,
                               std::vector<BlockEntry>& entries,
                               std::span<const double> values,
                               const MergeRule& rule, BulkReport& report);
    static void sort_entries(std::vector<BlockEntry>& entries, Index rows);
    [[nodiscard]] static std::vector<RowGrowth> count_growth(
        SparseRowMatrix& matrix, std::span<const BlockEntry> entries,
        BulkReport& report);
    // Merges one row's sorted entries with its stored ones, writing from
    // `write` down; returns where the row now starts.
    static Index merge_row(SparseRowMatrix& matrix, CouplingSources& sources,
                           std::span<const BlockEntry> row_entries,
                           std::span<const double> values,
                           const MergeRule& rule, Index old_begin,
                           Index old_end, Index write, BulkReport& report);

    // Rebuilds the three blocks for a new node order that may move nodes
    // across blocks (old_to_new over all internal indices, old_diff_count
    // diffusive nodes before, diff_count and bound_count after).
    void reorder(std::span<const Index> old_to_new, Index old_diff_count,
                 Index diff_count, Index bound_count);

    // Moves every stored entry of a block to its new (row, col) under two
    // monotone maps (old index -> new index, -1 to drop it; an empty map is
    // the identity) and resizes the block. The values and their sources are
    // never copied, only compacted.
    void remap_block(int block_id, std::span<const Index> row_map,
                     std::span<const Index> col_map, Index rows, Index cols);

    // Sizes a block to rows x cols. Growing (nodes appended at the end of
    // their block) adds empty rows and columns in place and moves nothing;
    // shrinking drops the entries outside, with their sources.
    void resize_block(int block_id, Index rows, Index cols);
    // Sizes the three blocks to the counts of nodes.
    void resize_blocks(Index diff_count, Index bound_count);

    static void _move_node(Index to_idx, Index from_idx);

    inline bool _is_thermal_nodes_valid();

    inline std::tuple<Index, Index, bool> _get_internal_node_numbers(Index i,
                                                                     Index j);

    inline std::tuple<Eigen::SparseMatrix<double, Eigen::RowMajor>*, Index,
                      Index>
    _get_sp_ptr_and_sp_idx(Index idx1, Index idx2);

    // These don’t mutate object state -> const
    inline bool _validate_idxs(Index& idx1, Index& idx2) const;
    inline bool _validate_idx(Index idx) const;

    // Doesn’t depend on object state -> static
    static inline bool _validate_conductor_value(double value);

    // The single add: a coupling that is not there joins the pending ones,
    // else the value is merged into the stored or pending one. `verbose`
    // warns about a duplicate.
    bool add_single(Index idx1, Index idx2, double val, CouplingMerge merge,
                    bool verbose);

    // TODO
    void _diff_to_bound(Index insert_position, Index int_bound_num);
};

}  // namespace pycanha
