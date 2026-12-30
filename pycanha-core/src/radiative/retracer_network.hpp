#pragma once

// The CPU side of RadiativeRetracer: reducing a face-level exchange result to
// node couplings in the model's internal node order, making the slots for
// them in the model and writing them there, the load of the couplings that
// have no slot, and whether the model still fits what the retracer built on
// it. Kept apart from the retracer so it can be tested without a GPU.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"

namespace pycanha {
class CouplingMatrices;
class Table;
class ThermalMathematicalModel;
}  // namespace pycanha

namespace pycanha::radiative::detail {

// One trace reduced to nodes.
struct NodeCouplings {
    // Upper triangle by internal node index, num_nodes x num_nodes [m^2].
    SparseMatrix couplings;
    // Totals of the space, inactive and lost columns of the faces with a
    // node [m^2]; the space total is in `couplings` too, when there is a
    // space node.
    double space_total = 0.0;
    double inactive_total = 0.0;
    double lost_total = 0.0;
    // Couplings between two faces of the same node, which transport no heat.
    double intra_node_total = 0.0;
};

// Reduces the extensive face factors of an exchange result (upper triangle,
// num_faces + num_virtual_columns columns) to nodes. `face_node` holds the
// internal node index of every face, or -1 for a face without a node, whose
// couplings are dropped. The space column goes to `space_index` (-1 drops
// it); the inactive and lost columns are only totalled.
[[nodiscard]] NodeCouplings reduce_to_nodes(const SparseMatrix& factors,
                                            std::span<const Index> face_node,
                                            Index space_index, Index num_nodes);

// The union of the patterns of `traces` (all num_nodes x num_nodes, upper
// triangle), as an upper-triangular pattern with zero values.
[[nodiscard]] SparseMatrix pattern_union(
    std::span<const SparseMatrix* const> traces, Index num_nodes);

// What split_into_slots() did.
struct SplitResult {
    // The entries of the trace with no slot, upper triangle by internal node
    // index, num_nodes x num_nodes; 0 x 0 when every entry had a slot.
    SparseMatrix overflow;
    double overflow_total = 0.0;
    double trace_total = 0.0;
    // The entries of the overflow whose slot holds a coupling of the
    // network builder.
    std::size_t aside = 0;
};

// Whether the coupling of two nodes, by internal index, stands for
// everything between them: a formula of the user or a file gives it.
using StandsAlone = std::function<bool(Index row, Index col)>;

// Writes every entry of `trace` (upper triangle by internal node index) into
// its slot of the radiative coupling blocks, and 0 into every slot the trace
// has no entry for. A coupling of the user or a file keeps its value, and the
// entry is dropped; one of the network builder keeps it too, and the entry,
// one more path between its nodes, has no slot, unless `stands_alone` says
// that the coupling is the whole one. The blocks must be compressed; their
// structure is not changed. One merge per row, O(entries + slots).
[[nodiscard]] SplitResult split_into_slots(
    const SparseMatrix& trace, CouplingMatrices& matrices,
    const StandsAlone& stands_alone = {});

// Inserts the couplings of `couplings` (upper triangle by internal node index)
// that the model does not store yet, as couplings of the retracer; those it
// stores stay as they are. Returns whether it inserted any.
bool insert_new_pairs(ThermalMathematicalModel& tmm,
                      const SparseMatrix& couplings);

// Makes the model ready for traces with the pairs of `pattern` (from
// pattern_union()): treats the couplings of the user or a file on those pairs
// as `options` says, and inserts the pairs the model lacks, with the values of
// `pattern`. The couplings of the retracer that the model already had keep
// their value until a trace is written with split_into_slots(). The blocks are
// left compressed.
ExistingCouplingReport prepare_couplings(
    ThermalMathematicalModel& tmm, const SparseMatrix& pattern,
    const ExistingCouplingOptions& options);

// The load [W] of the overflow couplings at the temperatures `t` [K], with
// the Stefan-Boltzmann constant `sigma` of the model:
// load_i = sigma * sum_j R_ij (T_j^4 - T_i^4). `load` is resized to t.size()
// and overwritten.
void overflow_load(const SparseMatrix& overflow, std::span<const double> t,
                   double sigma, std::vector<double>& load);

// What the retracer's initialize() relied on in the model: its nodes, which
// radiative couplings it stores, its parameters and tables, and the values
// of the tables it reads. The conductive couplings are not part of it.
class ModelFit {
  public:
    ModelFit() = default;
    // `tables` are tables of `tmm`'s parameters.
    ModelFit(const ThermalMathematicalModel& tmm,
             std::span<const Table* const> tables);

    // What changed in `tmm` since, for a message, or empty when nothing did.
    [[nodiscard]] std::string_view changed(
        const ThermalMathematicalModel& tmm) const noexcept;

  private:
    // The number of the last change of a table's data, where it is kept and
    // as it was.
    struct TableData {
        const std::uint64_t* now;
        std::uint64_t before;
    };
    std::uint64_t _nodes = 0;
    std::uint64_t _radiative = 0;
    std::uint64_t _parameters = 0;
    std::vector<TableData> _tables;
};

}  // namespace pycanha::radiative::detail
