#pragma once

#include <Eigen/Sparse>
#include <cstddef>
#include <cstdint>
#include <functional>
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
#include "pycanha-core/tmm/coupling.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha {

class Formulas;
enum class EntityType : std::uint8_t;
namespace detail {
class NetworkMerge;
}  // namespace detail

/// A coupling between two nodes of any submodel.
struct CouplingSm {
    NodeNum node_1 = 0;
    NodeNum node_2 = 0;
    double value = 0.0;
    SubmodelId submodel_1 = ROOT_SUBMODEL;
    SubmodelId submodel_2 = ROOT_SUBMODEL;
};

/**
 * Aggregates the thermal coupling matrices for a network of `Nodes`.
 *
 * The class preserves the legacy public interface while delegating the actual
 * matrix management to a composed `CouplingMatrices` instance.
 */
class Couplings {
    friend class Nodes;
    friend class CouplingMatrices;
    friend class ConductiveCouplings;
    friend class RadiativeCouplings;
    friend class ThermalNetwork;
    friend class OneWayCouplings;
    friend class SteadyStateNonSymmetricSolver;
    friend class detail::NetworkMerge;

  public:
    explicit Couplings(std::shared_ptr<Nodes> nodes) noexcept;
    ~Couplings();

    // Each instance registers itself with its Nodes, so that a node inserted
    // in the middle of its block, or removed, remaps the stored couplings.
    Couplings(const Couplings& other);
    Couplings& operator=(const Couplings& other);
    Couplings(Couplings&& other) noexcept;
    Couplings& operator=(Couplings&& other) noexcept;

    [[nodiscard]] const CouplingMatrices& get_coupling_matrices()
        const noexcept;
    [[nodiscard]] CouplingMatrices& get_coupling_matrices() noexcept;

    [[nodiscard]] double get_coupling_value(Index node_num_1, Index node_num_2);
    void set_coupling_value(Index node_num_1, Index node_num_2, double value);

    void add_ovw_coupling(Index node_num_1, Index node_num_2, double value);
    void add_ovw_coupling(const Coupling& coupling);
    void add_ovw_coupling_verbose(Index node_num_1, Index node_num_2,
                                  double value);
    void add_ovw_coupling_verbose(const Coupling& coupling);
    void add_sum_coupling(Index node_num_1, Index node_num_2, double value);
    void add_sum_coupling(const Coupling& coupling);
    void add_sum_coupling_verbose(Index node_num_1, Index node_num_2,
                                  double value);
    void add_sum_coupling_verbose(const Coupling& coupling);
    void add_new_coupling(Index node_num_1, Index node_num_2, double value);
    void add_new_coupling(const Coupling& coupling);
    void add_coupling(Index node_num_1, Index node_num_2, double value);
    void add_coupling(const Coupling& coupling);

    /// The address of the stored value of a coupling; nullptr when it is not
    /// stored. For the library and for advanced users: nothing checks what
    /// is done with it. It stays valid from the solver's initialize(), which
    /// puts the couplings in compressed storage, until a coupling is inserted
    /// or removed or the nodes change, which also makes the solver need
    /// initialize() again. Before initialize(), any call that compresses the
    /// couplings may move the value it points to: an insertion, compress(), a
    /// bulk call, source(), or generated formulas added on couplings.
    [[nodiscard]] double* get_coupling_value_ref(Index node_num_1,
                                                 Index node_num_2);
    [[nodiscard]] IntAddress get_coupling_value_address(Index node_num_1,
                                                        Index node_num_2);

    [[nodiscard]] bool coupling_exists(Index node_num_1, Index node_num_2);

    /// Who made the coupling between two nodes; nullopt when it is not
    /// stored or a node is unknown.
    [[nodiscard]] std::optional<Origin> source(Index node_num_1,
                                               Index node_num_2);

    // The same for nodes of submodels: the submodel of each node comes after
    // the other arguments, in node order.
    [[nodiscard]] double get_coupling_value(NodeNum node_num_1,
                                            NodeNum node_num_2,
                                            SubmodelId submodel_1,
                                            SubmodelId submodel_2);
    void set_coupling_value(NodeNum node_num_1, NodeNum node_num_2,
                            double value, SubmodelId submodel_1,
                            SubmodelId submodel_2);
    void add_ovw_coupling(NodeNum node_num_1, NodeNum node_num_2, double value,
                          SubmodelId submodel_1, SubmodelId submodel_2);
    void add_ovw_coupling_verbose(NodeNum node_num_1, NodeNum node_num_2,
                                  double value, SubmodelId submodel_1,
                                  SubmodelId submodel_2);
    void add_sum_coupling(NodeNum node_num_1, NodeNum node_num_2, double value,
                          SubmodelId submodel_1, SubmodelId submodel_2);
    void add_sum_coupling_verbose(NodeNum node_num_1, NodeNum node_num_2,
                                  double value, SubmodelId submodel_1,
                                  SubmodelId submodel_2);
    void add_new_coupling(NodeNum node_num_1, NodeNum node_num_2, double value,
                          SubmodelId submodel_1, SubmodelId submodel_2);
    void add_coupling(NodeNum node_num_1, NodeNum node_num_2, double value,
                      SubmodelId submodel_1, SubmodelId submodel_2);
    [[nodiscard]] double* get_coupling_value_ref(NodeNum node_num_1,
                                                 NodeNum node_num_2,
                                                 SubmodelId submodel_1,
                                                 SubmodelId submodel_2);
    [[nodiscard]] IntAddress get_coupling_value_address(NodeNum node_num_1,
                                                        NodeNum node_num_2,
                                                        SubmodelId submodel_1,
                                                        SubmodelId submodel_2);
    [[nodiscard]] bool coupling_exists(NodeNum node_num_1, NodeNum node_num_2,
                                       SubmodelId submodel_1,
                                       SubmodelId submodel_2);
    [[nodiscard]] std::optional<Origin> source(NodeNum node_num_1,
                                               NodeNum node_num_2,
                                               SubmodelId submodel_1,
                                               SubmodelId submodel_2);

    /// The coupling stored at position @p cidx. Throws std::logic_error when
    /// one of its nodes belongs to a submodel: use
    /// get_coupling_sm_from_coupling_idx.
    [[nodiscard]] Coupling get_coupling_from_coupling_idx(Index cidx);
    /// The coupling stored at position @p cidx, with the submodels of its
    /// nodes; nullopt for a bad position.
    [[nodiscard]] std::optional<CouplingSm> get_coupling_sm_from_coupling_idx(
        Index cidx);

    /// General bulk insertion by node number.
    /**
     * The arrays are read in place, never copied, and every value is written
     * once, into the matrix storage. Entry i couples node_nums_1[i] and
     * node_nums_2[i], in either order. Dropped, and reported: an unknown
     * node, the same node on both ends, a negative or non-finite value, and
     * the whole call when the three arrays differ in length.
     *
     * The fastest path is taken per block (dd, db, bb) when the call's
     * entries of that block are sorted by (lower internal index, higher
     * internal index) and come after every coupling already stored there --
     * for an all-diffusive model simply "sorted by (smaller node number,
     * larger node number)", as a builder or a numpy grid produces them. They
     * are then appended directly, O(k). Otherwise they are sorted (O(k) by
     * row plus a sort inside each row) and merged into the block in place,
     * O(stored + k). A coupling that already exists, or that the call gives
     * more than once, is resolved by @p merge.
     *
     * @p source says who writes. It may write the new couplings and those
     * whose source does not outrank it (user over file over generated), and
     * becomes their source; the value that was there is gone. The other
     * couplings keep their value and are counted in BulkReport::kept.
     * Origin::none writes nothing: every entry is rejected.
     *
     * Pointers into the coupling values (get_coupling_value_ref) are
     * invalidated.
     */
    BulkReport add_couplings(std::span<const NodeNum> node_nums_1,
                             std::span<const NodeNum> node_nums_2,
                             std::span<const double> values,
                             CouplingMerge merge = CouplingMerge::OVERWRITE,
                             Origin source = Origin::user);
    /// The same, reading 32-bit node numbers in place.
    BulkReport add_couplings(std::span<const std::int32_t> node_nums_1,
                             std::span<const std::int32_t> node_nums_2,
                             std::span<const double> values,
                             CouplingMerge merge = CouplingMerge::OVERWRITE,
                             Origin source = Origin::user);
    /// The same for nodes of submodels: one submodel for each end of every
    /// coupling, or one per coupling and end (arrays as long as the values).
    BulkReport add_couplings(std::span<const NodeNum> node_nums_1,
                             std::span<const NodeNum> node_nums_2,
                             std::span<const double> values,
                             CouplingMerge merge, SubmodelId submodel_1,
                             SubmodelId submodel_2,
                             Origin source = Origin::user);
    BulkReport add_couplings(std::span<const NodeNum> node_nums_1,
                             std::span<const NodeNum> node_nums_2,
                             std::span<const double> values,
                             CouplingMerge merge,
                             std::span<const SubmodelId> submodels_1,
                             std::span<const SubmodelId> submodels_2,
                             Origin source = Origin::user);
    BulkReport add_couplings(std::span<const std::int32_t> node_nums_1,
                             std::span<const std::int32_t> node_nums_2,
                             std::span<const double> values,
                             CouplingMerge merge, SubmodelId submodel_1,
                             SubmodelId submodel_2,
                             Origin source = Origin::user);
    BulkReport add_couplings(std::span<const std::int32_t> node_nums_1,
                             std::span<const std::int32_t> node_nums_2,
                             std::span<const double> values,
                             CouplingMerge merge,
                             std::span<const SubmodelId> submodels_1,
                             std::span<const SubmodelId> submodels_2,
                             Origin source = Origin::user);

    /// Specific bulk insertion by internal node index, see
    /// CouplingMatrices::append_couplings. The matrices are first sized to
    /// the current nodes.
    BulkReport append_couplings(std::span<const CouplingChunk> chunks,
                                Origin source = Origin::user);

    /// Values of many couplings; a missing coupling or node reads as NaN
    /// and is reported.
    BulkReport get_values(std::span<const NodeNum> node_nums_1,
                          std::span<const NodeNum> node_nums_2,
                          std::span<double> values);
    /// Changes the values of existing couplings, as set_coupling_value does;
    /// a missing coupling or node, or a negative value, is skipped and
    /// reported. @p source as in add_couplings. Outside a solve it
    /// compresses the matrices first, which moves the values when couplings
    /// were inserted one at a time before.
    BulkReport set_values(std::span<const NodeNum> node_nums_1,
                          std::span<const NodeNum> node_nums_2,
                          std::span<const double> values,
                          Origin source = Origin::user);
    /// get_values and set_values for nodes of submodels, with submodels as
    /// in add_couplings.
    BulkReport get_values(std::span<const NodeNum> node_nums_1,
                          std::span<const NodeNum> node_nums_2,
                          std::span<double> values, SubmodelId submodel_1,
                          SubmodelId submodel_2);
    BulkReport get_values(std::span<const NodeNum> node_nums_1,
                          std::span<const NodeNum> node_nums_2,
                          std::span<double> values,
                          std::span<const SubmodelId> submodels_1,
                          std::span<const SubmodelId> submodels_2);
    BulkReport set_values(std::span<const NodeNum> node_nums_1,
                          std::span<const NodeNum> node_nums_2,
                          std::span<const double> values, SubmodelId submodel_1,
                          SubmodelId submodel_2, Origin source = Origin::user);
    BulkReport set_values(std::span<const NodeNum> node_nums_1,
                          std::span<const NodeNum> node_nums_2,
                          std::span<const double> values,
                          std::span<const SubmodelId> submodels_1,
                          std::span<const SubmodelId> submodels_2,
                          Origin source = Origin::user);

    /// Every stored coupling as three arrays, in internal order (the dd,
    /// then the db, then the bb block, each row by row).
    struct CouplingArrays {
        std::vector<NodeNum> node_1;
        std::vector<NodeNum> node_2;
        std::vector<double> values;
    };
    /// Throws std::logic_error when a node belongs to a submodel: the
    /// numbers alone do not tell those nodes apart; use to_arrays_sm.
    [[nodiscard]] CouplingArrays to_arrays();

    /// Every stored coupling with the submodels of its nodes, in the order
    /// of to_arrays.
    struct CouplingArraysSm {
        std::vector<NodeNum> node_1;
        std::vector<NodeNum> node_2;
        std::vector<double> values;
        std::vector<SubmodelId> submodel_1;
        std::vector<SubmodelId> submodel_2;
    };
    [[nodiscard]] CouplingArraysSm to_arrays_sm();

    /// Sizes the matrices to the current nodes. Nodes appended at the end of
    /// their block grow the matrices lazily, here; every accessor calls it.
    void synchronize_structure();

  private:
    // The formulas of the model these couplings belong to, and the entity
    // type (GL, GR or GF) their targets have there. A value written outside
    // a solve removes a formula of a lower rank on its coupling, which would
    // overwrite it. The target of a one-way coupling names its upstream node
    // first, which in one container of OneWayCouplings has the higher number
    // (`higher_first`). The link is this object's, not its couplings': a
    // copy has none.
    void link_formulas(std::weak_ptr<Formulas> formulas, EntityType target,
                       bool higher_first = false) noexcept;
    // The linked formulas when a write by `source` may meet a formula it
    // removes: by a user or file, outside a solve, and when the formulas
    // hold one of a lower rank on these couplings.
    [[nodiscard]] std::shared_ptr<Formulas> formulas_to_release(
        Origin source) const;
    // Removes the formula of the coupling of two internal nodes when it
    // ranks below `source` (see Formulas::remove_formula_below). After a
    // write of a file the coupling's formula mark is cleared unless a
    // formula of a file or the user stays; a user write dropped it already,
    // since nothing below the user goes back on a user's value without
    // marking it again.
    void release_formula(Formulas& formulas, Index idx1, Index idx2,
                         Origin source);
    // After a bulk call by `source` with `count` entries; `index_of(entry,
    // end)` is the internal index of the first (0) or second (1) node of an
    // entry.
    void release_formulas(
        std::size_t count, Origin source,
        const std::function<std::optional<Index>(std::size_t, int)>& index_of);
    // After a single user write onto the coupling of two internal nodes.
    // Outside a solve a formula is looked up only where the coupling carries
    // the formula mark, or where the marks are not complete.
    void after_user_write(bool written, Index idx1, Index idx2);
    [[nodiscard]] NodeNum key_at(Index idx) const;

    // Called by Nodes when the nodes of `type`'s block move: old_to_new maps
    // each old position in the block to its new one, -1 when removed.
    void remap_nodes(char type, std::span<const Index> old_to_new);
    // Called by Nodes when nodes change type and move across blocks:
    // old_to_new maps every old internal index to its new one, and the old
    // order had old_diff_count diffusive nodes.
    void reorder_nodes(std::span<const Index> old_to_new, Index old_diff_count);
    // Called by Nodes when nodes of either block or of both went: each map
    // gives every old position in its block the new one, -1 when removed;
    // an empty map keeps the block's positions, and a block whose maps are
    // both empty is only sized. A block not yet sized to the nodes before
    // (nodes appended at the end of their block grow it lazily) has no entry
    // in the rows and columns it lacks, so the maps apply to it as well.
    void remap_both_blocks(std::span<const Index> diff_old_to_new,
                           std::span<const Index> bound_old_to_new);

    // Bulk helpers. index_of(entry, end) is the internal index of the node
    // at end 0 or 1 of entry `entry`, if it exists, and describe(entry)
    // names the entry's two nodes.
    template <typename IndexOf, typename Describe>
    BulkReport add_couplings_impl(std::span<const double> values,
                                  CouplingMerge merge, Origin source,
                                  const IndexOf& index_of,
                                  const Describe& describe);
    template <typename NodeNumber>
    BulkReport add_couplings_sm(std::span<const NodeNumber> node_nums_1,
                                std::span<const NodeNumber> node_nums_2,
                                std::span<const double> values,
                                CouplingMerge merge, Origin source,
                                const SubmodelColumn& submodels_1,
                                const SubmodelColumn& submodels_2);
    template <typename IndexOf, typename Describe>
    BulkReport get_values_impl(std::span<double> values,
                               const IndexOf& index_of,
                               const Describe& describe);
    template <typename IndexOf, typename Describe>
    BulkReport set_values_impl(std::span<const double> values, Origin source,
                               const IndexOf& index_of,
                               const Describe& describe);
    BulkReport get_values_sm(std::span<const NodeNum> node_nums_1,
                             std::span<const NodeNum> node_nums_2,
                             std::span<double> values,
                             const SubmodelColumn& submodels_1,
                             const SubmodelColumn& submodels_2);
    BulkReport set_values_sm(std::span<const NodeNum> node_nums_1,
                             std::span<const NodeNum> node_nums_2,
                             std::span<const double> values, Origin source,
                             const SubmodelColumn& submodels_1,
                             const SubmodelColumn& submodels_2);

    [[nodiscard]] std::optional<std::pair<Index, Index>>
    get_indices_from_node_numbers(Index node_num_1, Index node_num_2);
    [[nodiscard]] std::optional<std::pair<Index, Index>>
    get_indices_from_node_numbers(NodeNum node_num_1, NodeNum node_num_2,
                                  SubmodelId submodel_1, SubmodelId submodel_2);
    // Orders two found indices; nullopt (with a WARN) for the same node.
    [[nodiscard]] static std::optional<std::pair<Index, Index>> ordered_pair(
        Index idx1, Index idx2);

    [[nodiscard]] std::tuple<
        Index, Index, const Eigen::SparseMatrix<double, Eigen::RowMajor>*>
    get_indices_and_sparse_from_node_numbers(Index node_num_1,
                                             Index node_num_2);

    [[nodiscard]] bool is_coupling_trivial_zero_from_node_numbers(
        Index node_num_1, Index node_num_2);

    std::shared_ptr<Nodes> _nodes;
    // Leaves the container without couplings.
    void remove_all();

    CouplingMatrices _matrices;
    std::weak_ptr<Formulas> _formulas;
    EntityType _formula_target{};
    bool _higher_first = false;

    // Nodes::structure_version() the matrix sizes correspond to.
    std::uint64_t _synced_version = std::numeric_limits<std::uint64_t>::max();

    // Links of the intrusive observer list kept by _nodes.
    Couplings* _previous_observer = nullptr;
    Couplings* _next_observer = nullptr;
};

}  // namespace pycanha
