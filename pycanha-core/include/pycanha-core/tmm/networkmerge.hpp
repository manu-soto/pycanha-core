#pragma once

#include <Eigen/Sparse>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"

namespace pycanha {

class ThermalMathematicalModel;

/// What a generator does with a value that the user or a file gave to
/// something it makes again: a coupling, or the capacity or the position of
/// a node.
enum class ExistingValues : std::uint8_t {
    /// The user's or the file's value stays; the generator's is dropped.
    keep,
    /// A value of exactly 0 is replaced by the generator's; any other stays.
    /// Formulas stay.
    replace_zero,
    /// Every such value is replaced by the generator's, and a formula of the
    /// user or a file on anything the generator writes is deleted.
    replace_all,
};

/// What a generator does when the nodes it no longer makes are used by
/// something of the user or a file: a coupling with an end on one of them,
/// or a formula that writes or reads one of them, or that writes or reads a
/// coupling of the generator that it no longer makes.
enum class LostItems : std::uint8_t {
    /// Throws std::invalid_argument, listing them; nothing is written.
    raise,
    /// Removes them too, with one WARN giving the counts.
    drop,
};

/// What a generator does with a node number that the user or a file also
/// made.
enum class SharedNodes : std::uint8_t {
    /// Throws std::invalid_argument, listing them; nothing is written.
    raise,
    /// The node has both makers. It keeps its type and the values of a
    /// higher rank, and takes the generator's couplings and its other values.
    share,
};

/// How a generator's build treats what a model that is not empty already
/// holds. The three options are independent: any combination is valid.
struct ExistingDataOptions {
    ExistingValues values = ExistingValues::keep;
    LostItems lost_items = LostItems::raise;
    SharedNodes shared_nodes = SharedNodes::raise;
};

/// What a generator's build did to a model that was not empty. All zero, and
/// `merged` false, for a build into an empty model.
struct ExistingDataReport {
    /// The model held nodes or conductive couplings, and the build was
    /// merged into them.
    bool merged = false;
    /// The model already held every node and coupling the generator makes,
    /// and none of the generator that it no longer makes: only values were
    /// written, in place, and no structure changed.
    bool in_place = false;
    /// Nodes the generator makes that were not in the model.
    std::size_t nodes_added = 0;
    /// Nodes that only the generator made and that it no longer makes. They
    /// went with their couplings.
    std::size_t nodes_removed = 0;
    /// Nodes that the generator and the user or a file made, and that the
    /// generator no longer makes. They stay as the user's or the file's, and
    /// their values of the generator are reset to 0.
    std::size_t nodes_released = 0;
    /// Nodes the generator makes that the user or a file also made (see
    /// SharedNodes::share).
    std::size_t nodes_shared = 0;
    /// Couplings of the generator that were not stored.
    std::size_t couplings_added = 0;
    /// Couplings of the generator that it no longer makes, and computed
    /// couplings with an end on a removed node.
    std::size_t couplings_removed = 0;
    /// Values of the user, and of a file, on something the generator makes,
    /// which stayed (see ExistingValues).
    std::size_t user_values_kept = 0;
    std::size_t file_values_kept = 0;
    /// Values of the user or a file that the generator's replaced.
    std::size_t values_replaced = 0;
    /// Formulas of the generator, all removed, and formulas of other
    /// generators on what went.
    std::size_t formulas_removed = 0;
    /// Formulas of the user or a file deleted by ExistingValues::replace_all.
    std::size_t formulas_deleted = 0;
    /// Couplings and formulas of the user or a file removed by
    /// LostItems::drop.
    std::size_t lost_items_dropped = 0;
};

/// How a radiative computation treats the radiative couplings that the user
/// or a file already gave: ExistingDataOptions for a generator that makes
/// couplings only.
struct ExistingCouplingOptions {
    ExistingValues values = ExistingValues::keep;
};

/// What a radiative computation did to the radiative couplings of the user
/// or a file between nodes that it couples.
struct ExistingCouplingReport {
    /// Values of the user, and of a file, which stayed.
    std::size_t user_values_kept = 0;
    std::size_t file_values_kept = 0;
    /// Values of the user or a file that the computed ones replaced.
    std::size_t values_replaced = 0;
    /// Formulas of the user or a file deleted by ExistingValues::replace_all.
    std::size_t formulas_deleted = 0;
};

namespace detail {

class NetworkMerge;

/**
 * @brief Replaces what `source` made in a model that is not empty with a new
 * network of `source`.
 *
 * `nodes` are diffusive ROOT nodes of `source`, sorted by number and unique
 * across all batches, each batch with its temperature, capacity and position.
 * `couplings` has one chunk per batch: the couplings between the nodes of
 * that batch, by their position in it (index_1 < index_2), sorted and
 * unique, with the batch's first position over all batches as the offset.
 *
 * Nodes, couplings and formulas of `source` that the new network does not
 * make again go, and the new ones come in; what the user, a file or another
 * generator made stays, as `options` says. Everything is checked before
 * anything is written: a refused merge throws std::invalid_argument and
 * leaves the model as it was. A malformed network throws std::logic_error,
 * also before anything is written. `caller` starts the messages.
 *
 * When the model already holds every node and coupling of the network, and
 * none of `source` that the network lacks, only values are written, in place:
 * no structure changes, and a solver initialised before can go on (see
 * solvers::Solver::is_initialized). Otherwise the structures of the
 * conductive couplings, and of the nodes when they change, are new.
 */
ExistingDataReport merge_generated_network(
    ThermalMathematicalModel& tmm, std::span<const NodeBatch> nodes,
    std::span<const CouplingChunk> couplings, Origin source,
    const ExistingDataOptions& options, std::string_view caller);

/**
 * @brief Applies `options` to the stored radiative couplings of the user or
 * a file that `source` is about to compute, before it writes them.
 *
 * `computed` holds the pairs that `source` computes: a compressed upper
 * triangle by internal node index, num_nodes x num_nodes, whose values are
 * not read. A coupling to replace becomes one of `source`, which may then
 * write it; its value does not change here. With ExistingValues::replace_all
 * the formulas of the user or a file on those pairs are deleted, also where
 * the value is already one of a generator. No coupling is added or removed,
 * and a coupling on another pair stays as it is.
 *
 * Throws std::invalid_argument when `computed` does not have the size of the
 * model or is not compressed.
 */
ExistingCouplingReport claim_radiative_couplings(
    ThermalMathematicalModel& tmm,
    const Eigen::SparseMatrix<double, Eigen::RowMajor>& computed, Origin source,
    const ExistingCouplingOptions& options);

}  // namespace detail

}  // namespace pycanha
