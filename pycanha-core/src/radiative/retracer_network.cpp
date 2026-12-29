#include "retracer_network.hpp"

#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/modelstatus.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace pycanha::radiative::detail {

namespace {

using Triplet = Eigen::Triplet<double, SparseIndex>;

void add_pair(std::vector<Triplet>& triplets, Index first, Index second,
              double value) {
    triplets.emplace_back(static_cast<SparseIndex>(std::min(first, second)),
                          static_cast<SparseIndex>(std::max(first, second)),
                          value);
}

// One entry of a virtual bucket column of the faces of `node`: the space
// column becomes a coupling to the space node (when there is one), and
// every bucket is totalled.
void add_bucket(Index bucket, Index node, Index space_index, double value,
                NodeCouplings& result, std::vector<Triplet>& triplets) {
    if (bucket == space_column_offset) {
        result.space_total += value;
        if (space_index >= 0 && space_index != node) {
            add_pair(triplets, node, space_index, value);
        }
    } else if (bucket == inactive_column_offset) {
        result.inactive_total += value;
    } else {
        result.lost_total += value;
    }
}

// The stored columns and values of a compressed row-major matrix.
struct RowStorage {
    std::span<const SparseIndex> outer;
    std::span<const SparseIndex> inner;
    std::span<double> values;
};

// Only the values of a block are written: its pattern and the source of each
// coupling stay as they are.
RowStorage storage_of(CouplingMatrices& matrices, CouplingBlock block) {
    const CouplingMatrices::BlockStorage storage =
        matrices.value_storage(block);
    return {.outer = storage.outer,
            .inner = storage.inner,
            .values = storage.values};
}

// Writes the trace entries of one row, `cols` (block columns are `cols` minus
// `col_offset`) and `values`, into the slots of row `row` of `block`. Slots
// without an entry get 0; entries without a slot are appended to `overflow`
// at their global position.
void merge_row(std::span<const SparseIndex> cols,
               std::span<const double> values, SparseIndex col_offset,
               const RowStorage& block, Index row, Index global_row,
               std::vector<Triplet>& overflow, double& overflow_total) {
    const auto first =
        static_cast<std::size_t>(block.outer[static_cast<std::size_t>(row)]);
    const auto last = static_cast<std::size_t>(
        block.outer[static_cast<std::size_t>(row) + 1U]);
    const std::span<const SparseIndex> slot_cols =
        block.inner.subspan(first, last - first);
    const std::span<double> slots = block.values.subspan(first, last - first);

    std::size_t entry = 0;
    std::size_t slot = 0;
    while (entry < cols.size() || slot < slot_cols.size()) {
        const bool entry_left = entry < cols.size();
        const bool slot_left = slot < slot_cols.size();
        const SparseIndex entry_col =
            entry_left ? cols[entry] - col_offset : SparseIndex{0};
        if (slot_left && (!entry_left || slot_cols[slot] < entry_col)) {
            slots[slot] = 0.0;
            ++slot;
        } else if (slot_left && slot_cols[slot] == entry_col) {
            slots[slot] = values[entry];
            ++slot;
            ++entry;
        } else {
            overflow.emplace_back(static_cast<SparseIndex>(global_row),
                                  cols[entry], values[entry]);
            overflow_total += values[entry];
            ++entry;
        }
    }
}

// The three blocks of the couplings and the trace written into them.
struct TraceWrite {
    RowStorage dd;
    RowStorage db;
    RowStorage bb;
    std::span<const SparseIndex> outer;
    std::span<const SparseIndex> inner;
    std::span<const double> values;
    Index num_diffusive;
};

// Writes the rows [first, last) of the trace into their slots.
void write_rows(const TraceWrite& write, Index first, Index last,
                std::vector<Triplet>& overflow, SplitResult& result) {
    const auto boundary_offset = static_cast<SparseIndex>(write.num_diffusive);
    double trace_total = result.trace_total;
    double overflow_total = result.overflow_total;
    for (Index row = first; row < last; ++row) {
        const auto begin = static_cast<std::size_t>(
            write.outer[static_cast<std::size_t>(row)]);
        const auto end = static_cast<std::size_t>(
            write.outer[static_cast<std::size_t>(row) + 1U]);
        const std::span<const SparseIndex> cols =
            write.inner.subspan(begin, end - begin);
        const std::span<const double> row_values =
            write.values.subspan(begin, end - begin);
        trace_total =
            std::accumulate(row_values.begin(), row_values.end(), trace_total);
        if (row < write.num_diffusive) {
            // Columns below the offset are diffusive (the dd block), the rest
            // boundary (the db block); both runs are sorted.
            const auto split = static_cast<std::size_t>(
                std::ranges::lower_bound(cols, boundary_offset) - cols.begin());
            merge_row(cols.first(split), row_values.first(split), 0, write.dd,
                      row, row, overflow, overflow_total);
            merge_row(cols.subspan(split), row_values.subspan(split),
                      boundary_offset, write.db, row, row, overflow,
                      overflow_total);
        } else {
            merge_row(cols, row_values, boundary_offset, write.bb,
                      row - write.num_diffusive, row, overflow, overflow_total);
        }
    }
    result.trace_total = trace_total;
    result.overflow_total = overflow_total;
}

// The stored columns of one row of a compressed coupling block, to be asked
// for in ascending order. `offset` is the internal index of the node of the
// block's first column. Without a block, no column is stored.
class StoredColumns {
  public:
    StoredColumns() = default;
    StoredColumns(const SparseMatrix& block, Index row, Index offset)
        : _offset(offset) {
        const std::span<const SparseIndex> outer(
            block.outerIndexPtr(),
            static_cast<std::size_t>(block.outerSize()) + 1U);
        const std::span<const SparseIndex> inner(
            block.innerIndexPtr(), static_cast<std::size_t>(block.nonZeros()));
        const auto first =
            static_cast<std::size_t>(outer[static_cast<std::size_t>(row)]);
        const auto last =
            static_cast<std::size_t>(outer[static_cast<std::size_t>(row) + 1U]);
        _columns = inner.subspan(first, last - first);
    }

    // Whether the block stores the column of the node `index`.
    [[nodiscard]] bool contains(Index index) {
        while (_next < _columns.size() && _columns[_next] + _offset < index) {
            ++_next;
        }
        return _next < _columns.size() && _columns[_next] + _offset == index;
    }

  private:
    std::span<const SparseIndex> _columns;
    std::size_t _next = 0;
    Index _offset = 0;
};

// Node pairs as node numbers with their values, and the submodels of the
// nodes when the model has nodes in submodels (else empty).
struct NodePairs {
    std::vector<NodeNum> first;
    std::vector<NodeNum> second;
    std::vector<double> values;
    std::vector<SubmodelId> first_submodel;
    std::vector<SubmodelId> second_submodel;
};

// The pairs of `matrix`, an upper triangle by internal node index, that the
// compressed blocks of `stored` do not hold.
NodePairs new_pairs(const SparseMatrix& matrix, const CouplingMatrices& stored,
                    const Nodes& nodes) {
    const Index num_diffusive = stored.sparse_dd().rows();
    const bool with_submodels = nodes.has_submodel_nodes();
    const auto [numbers, submodels] = nodes.node_numbers_sm();
    NodePairs pairs;
    const auto entries = static_cast<std::size_t>(matrix.nonZeros());
    pairs.first.reserve(entries);
    pairs.second.reserve(entries);
    pairs.values.reserve(entries);
    for (Index row = 0; row < matrix.outerSize(); ++row) {
        const bool diffusive = row < num_diffusive;
        StoredColumns to_diffusive =
            diffusive ? StoredColumns(stored.sparse_dd(), row, 0)
                      : StoredColumns();
        StoredColumns to_boundary =
            diffusive ? StoredColumns(stored.sparse_db(), row, num_diffusive)
                      : StoredColumns(stored.sparse_bb(), row - num_diffusive,
                                      num_diffusive);
        const auto first = static_cast<std::size_t>(row);
        for (SparseMatrix::InnerIterator it(matrix, row); it; ++it) {
            StoredColumns& columns =
                it.col() < num_diffusive ? to_diffusive : to_boundary;
            if (columns.contains(it.col())) {
                continue;
            }
            const auto second = static_cast<std::size_t>(it.col());
            pairs.first.push_back(numbers[first]);
            pairs.second.push_back(numbers[second]);
            pairs.values.push_back(it.value());
            if (with_submodels) {
                pairs.first_submodel.push_back(submodels[first]);
                pairs.second_submodel.push_back(submodels[second]);
            }
        }
    }
    return pairs;
}

}  // namespace

NodeCouplings reduce_to_nodes(const SparseMatrix& factors,
                              std::span<const Index> face_node,
                              Index space_index, Index num_nodes) {
    const Index num_faces = factors.rows();
    if (std::cmp_not_equal(face_node.size(), num_faces) ||
        factors.cols() != num_faces + num_virtual_columns) {
        throw std::invalid_argument(
            "reduce_to_nodes: the face node map does not match the factors");
    }
    NodeCouplings result;
    std::vector<Triplet> triplets;
    triplets.reserve(static_cast<std::size_t>(factors.nonZeros()));
    for (Index face = 0; face < num_faces; ++face) {
        const Index node = face_node[static_cast<std::size_t>(face)];
        if (node < 0) {
            continue;
        }
        for (SparseMatrix::InnerIterator it(factors, face); it; ++it) {
            const Index col = it.col();
            const double value = it.value();
            if (col >= num_faces) {
                add_bucket(col - num_faces, node, space_index, value, result,
                           triplets);
                continue;
            }
            const Index other = face_node[static_cast<std::size_t>(col)];
            if (other < 0) {
                continue;
            }
            if (other == node) {
                result.intra_node_total += value;
            } else {
                add_pair(triplets, node, other, value);
            }
        }
    }
    result.couplings.resize(num_nodes, num_nodes);
    result.couplings.setFromTriplets(triplets.begin(), triplets.end());
    result.couplings.makeCompressed();
    return result;
}

SparseMatrix pattern_union(std::span<const SparseMatrix* const> traces,
                           Index num_nodes) {
    std::vector<Triplet> triplets;
    for (const SparseMatrix* trace : traces) {
        for (Index row = 0; row < trace->outerSize(); ++row) {
            for (SparseMatrix::InnerIterator it(*trace, row); it; ++it) {
                triplets.emplace_back(static_cast<SparseIndex>(row),
                                      static_cast<SparseIndex>(it.col()), 0.0);
            }
        }
    }
    SparseMatrix pattern(num_nodes, num_nodes);
    pattern.setFromTriplets(triplets.begin(), triplets.end());
    pattern.makeCompressed();
    return pattern;
}

SplitResult split_into_slots(const SparseMatrix& trace,
                             CouplingMatrices& matrices,
                             const StandsAlone& stands_alone) {
    const SparseMatrix& dd = matrices.sparse_dd();
    const SparseMatrix& db = matrices.sparse_db();
    const SparseMatrix& bb = matrices.sparse_bb();
    const Index nd = dd.rows();
    const Index num_nodes = nd + db.cols();
    if (trace.rows() != num_nodes || !trace.isCompressed() ||
        !dd.isCompressed() || !db.isCompressed() || !bb.isCompressed()) {
        throw std::invalid_argument(
            "split_into_slots: the trace does not match the compressed "
            "coupling blocks");
    }

    SplitResult result;
    std::vector<Triplet> overflow;
    const auto stored = static_cast<std::size_t>(trace.nonZeros());
    const TraceWrite write{
        .dd = storage_of(matrices, CouplingBlock::dd),
        .db = storage_of(matrices, CouplingBlock::db),
        .bb = storage_of(matrices, CouplingBlock::bb),
        .outer = std::span<const SparseIndex>(
            trace.outerIndexPtr(), static_cast<std::size_t>(num_nodes) + 1U),
        .inner = std::span<const SparseIndex>(trace.innerIndexPtr(), stored),
        .values = std::span<const double>(trace.valuePtr(), stored),
        .num_diffusive = nd};

    // The couplings a user or a file set keep their value, and so do those
    // of the network builder, the radiation across a blanket: what the trace
    // finds between the same two nodes joins the overflow. They are few, so
    // the rows between them are written without a test, and they get it back
    // once their own row is written.
    using RowGuard = CouplingMatrices::RowGuard;
    struct Guard {
        RowGuard rows;
        // The trace row and column of the block's first row and column.
        Index row_offset = 0;
        Index col_offset = 0;
    };
    std::array<Guard, 3> guards{
        {{.rows = RowGuard(matrices, CouplingBlock::dd, Origin::radiative)},
         {.rows = RowGuard(matrices, CouplingBlock::db, Origin::radiative),
          .col_offset = nd},
         {.rows = RowGuard(matrices, CouplingBlock::bb, Origin::radiative),
          .row_offset = nd,
          .col_offset = nd}}};
    Index written = 0;
    while (written < num_nodes) {
        Index guarded = num_nodes;
        for (const Guard& guard : guards) {
            if (guard.rows.has_next()) {
                guarded =
                    std::min(guarded, guard.row_offset + guard.rows.next_row());
            }
        }
        write_rows(write, written, guarded, overflow, result);
        if (guarded == num_nodes) {
            break;
        }
        for (Guard& guard : guards) {
            guard.rows.before_row(guarded - guard.row_offset);
        }
        write_rows(write, guarded, guarded + 1, overflow, result);
        for (Guard& guard : guards) {
            guard.rows.after_row([&](Index block_column, double value) {
                const Index column = block_column + guard.col_offset;
                if (stands_alone && stands_alone(guarded, column)) {
                    return;
                }
                overflow.emplace_back(static_cast<SparseIndex>(guarded),
                                      static_cast<SparseIndex>(column), value);
                result.overflow_total += value;
                ++result.aside;
            });
        }
        written = guarded + 1;
    }
    if (!overflow.empty()) {
        result.overflow.resize(num_nodes, num_nodes);
        result.overflow.setFromTriplets(overflow.begin(), overflow.end());
        result.overflow.makeCompressed();
    }
    return result;
}

bool insert_new_pairs(ThermalMathematicalModel& tmm,
                      const SparseMatrix& couplings) {
    ThermalNetwork& network = tmm.network();
    network.synchronize_structure();
    network.radiative_matrices().compress();
    const NodePairs pairs =
        new_pairs(couplings, network.radiative_matrices(), tmm.nodes());
    if (pairs.first.empty()) {
        return false;
    }
    RadiativeCouplings& stored = tmm.radiative_couplings();
    if (pairs.first_submodel.empty()) {
        static_cast<void>(stored.add_couplings(pairs.first, pairs.second,
                                               pairs.values, CouplingMerge::NEW,
                                               Origin::radiative));
        return true;
    }
    static_cast<void>(stored.add_couplings(
        pairs.first, pairs.second, pairs.values, CouplingMerge::NEW,
        pairs.first_submodel, pairs.second_submodel, Origin::radiative));
    return true;
}

ExistingCouplingReport prepare_couplings(
    ThermalMathematicalModel& tmm, const SparseMatrix& pattern,
    const ExistingCouplingOptions& options) {
    const ExistingCouplingReport report =
        pycanha::detail::claim_radiative_couplings(tmm, pattern,
                                                   Origin::radiative, options);
    insert_new_pairs(tmm, pattern);
    tmm.network().radiative_matrices().compress();
    return report;
}

void overflow_load(const SparseMatrix& overflow, std::span<const double> t,
                   double sigma, std::vector<double>& load) {
    load.assign(t.size(), 0.0);
    for (Index row = 0; row < overflow.outerSize(); ++row) {
        const double t_row = t[static_cast<std::size_t>(row)];
        const double t4_row = t_row * t_row * t_row * t_row;
        for (SparseMatrix::InnerIterator it(overflow, row); it; ++it) {
            const auto col = static_cast<std::size_t>(it.col());
            const double t_col = t[col];
            const double flow =
                sigma * it.value() * ((t_col * t_col * t_col * t_col) - t4_row);
            load[static_cast<std::size_t>(row)] += flow;
            load[col] -= flow;
        }
    }
}

ModelFit::ModelFit(const ThermalMathematicalModel& tmm,
                   std::span<const Table* const> tables) {
    const ModelStatus status = tmm.status();
    _nodes = status.structure.nodes;
    _radiative = status.structure.radiative;
    _parameters = status.parameters;
    _tables.reserve(tables.size());
    std::ranges::transform(
        tables, std::back_inserter(_tables), [](const Table* table) {
            const std::uint64_t* const changes =
                pycanha::detail::ParameterAccess::changed(*table);
            return TableData{.now = changes, .before = *changes};
        });
}

std::string_view ModelFit::changed(
    const ThermalMathematicalModel& tmm) const noexcept {
    const ModelStatus status = tmm.status();
    if (status.structure.nodes != _nodes) {
        return "nodes";
    }
    if (status.structure.radiative != _radiative) {
        return "radiative couplings";
    }
    // Before the tables: a table can only move or go with this change.
    if (status.parameters != _parameters) {
        return "parameters or tables";
    }
    const bool same_tables = std::ranges::all_of(
        _tables,
        [](const TableData& table) { return *table.now == table.before; });
    return same_tables ? "" : "emissivity table values";
}

}  // namespace pycanha::radiative::detail
