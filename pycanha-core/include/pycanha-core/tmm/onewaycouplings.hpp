#pragma once

#include <Eigen/Sparse>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/nodes.hpp"

namespace pycanha {

/// The one-way couplings that reach a diffusive node, as the solvers read
/// them: row = downstream node, column = upstream node [W/K].
/**
 * Built by OneWayCouplings::solver_matrices() for the current nodes and
 * couplings; a coupling into a boundary node changes no temperature and is
 * left out. refresh() copies the current values of the stored couplings
 * (formulas and callbacks may change them at any time). The matrices are
 * valid until a node or a one-way coupling is inserted or removed or a node
 * changes type, which the solvers detect through the structure versions.
 */
class OneWayMatrices {
    friend class OneWayCouplings;

  public:
    using SparseRowMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;

    /// Diffusive downstream node x diffusive upstream node.
    SparseRowMatrix domain;
    /// Diffusive downstream node x boundary upstream node.
    SparseRowMatrix boundary;

    /// Copies the current values of the stored couplings.
    void refresh() noexcept;

    /// No coupling reaches a diffusive node.
    [[nodiscard]] bool empty() const noexcept {
        return domain.nonZeros() == 0 && boundary.nonZeros() == 0;
    }

  private:
    // The stored value behind each entry, in the order of the value arrays.
    std::vector<const double*> _domain_sources;
    std::vector<const double*> _boundary_sources;
};

/// One-way couplings: heat carried by a flow from an upstream node to a
/// downstream node, G = mass flow x specific heat [W/K].
/**
 * A one-way coupling G from node u to node d adds G (T_u - T_d) to the
 * balance of d and nothing to the balance of u: the heat is advected, not
 * conducted, so the network matrix is no longer symmetric and the solvers
 * factorize it with LU. The pair is ordered: the couplings from u to d and
 * from d to u are two different couplings and may both exist.
 *
 * The couplings are kept in two Couplings containers, one for those whose
 * upstream node has the lower node number and one for the others, so that
 * inserting, removing or retyping a node moves them exactly as it moves the
 * conductive and radiative couplings. A value pointer
 * (get_coupling_value_ref) stays valid as theirs do, until
 * structure_version() changes.
 *
 * As for the other couplings, a value written outside a solve removes the
 * formula of a file or a generator on its coupling. The couplings keep no
 * record of who made them.
 */
class OneWayCouplings {
    friend class ThermalMathematicalModel;
    friend class ThermalNetwork;

  public:
    explicit OneWayCouplings(std::shared_ptr<Nodes> nodes) noexcept;

    /// Adds the coupling from `upstream` to `downstream`, overwriting the
    /// value of an existing one. An unknown node, the same node twice or a
    /// negative or non-finite value is refused as for the conductive
    /// couplings.
    void add_coupling(Index upstream, Index downstream, double value);
    /// Adds `value` to the coupling from `upstream` to `downstream`, which
    /// is created when it does not exist: parallel flows add up.
    void add_sum_coupling(Index upstream, Index downstream, double value);

    /// Changes the value of an existing coupling; nothing happens when it
    /// does not exist.
    void set_coupling_value(Index upstream, Index downstream, double value);
    /// The value of the coupling, 0 when it does not exist and NaN for an
    /// unknown node.
    [[nodiscard]] double get_coupling_value(Index upstream, Index downstream);
    /// A pointer to the stored value, nullptr when the coupling does not
    /// exist.
    [[nodiscard]] double* get_coupling_value_ref(Index upstream,
                                                 Index downstream);
    [[nodiscard]] bool coupling_exists(Index upstream, Index downstream);

    /// Bulk insertion by node number: entry i goes from upstream[i] to
    /// downstream[i]. See Couplings::add_couplings for what is refused and
    /// how @p merge resolves a coupling given twice or already stored.
    BulkReport add_couplings(std::span<const NodeNum> upstream,
                             std::span<const NodeNum> downstream,
                             std::span<const double> values,
                             CouplingMerge merge = CouplingMerge::OVERWRITE);

    /// Every stored coupling as three arrays.
    struct CouplingArrays {
        std::vector<NodeNum> upstream;
        std::vector<NodeNum> downstream;
        std::vector<double> values;
    };
    [[nodiscard]] CouplingArrays to_arrays();

    [[nodiscard]] Index get_num_couplings() const;
    /// Couplings with a diffusive node at one end at least (the others
    /// change no temperature).
    [[nodiscard]] Index get_num_diffusive_couplings() const;

    /// Changes whenever a coupling is inserted or removed or the stored
    /// couplings move for a new node order, see
    /// CouplingMatrices::structure_version.
    [[nodiscard]] std::uint64_t structure_version() const noexcept;

    /// Between them, which a solver calls once per solve, a write changes
    /// values only (see CouplingMatrices::enter_solve).
    void enter_solve() noexcept {
        _from_lower.get_coupling_matrices().enter_solve();
        _from_higher.get_coupling_matrices().enter_solve();
    }
    void leave_solve() noexcept {
        _from_lower.get_coupling_matrices().leave_solve();
        _from_higher.get_coupling_matrices().leave_solve();
    }

    /// Sizes the storage to the current nodes and puts it in compressed
    /// form, see CouplingMatrices::compress.
    void compress();

    /// The couplings into the diffusive nodes in solver order, with their
    /// current values. Compresses the storage first.
    [[nodiscard]] OneWayMatrices solver_matrices();

    /// The storage of the two containers, from the lower and from the higher
    /// node number: for a copy of every value (see ModelState).
    [[nodiscard]] std::array<CouplingMatrices*, 2> stored_matrices() noexcept {
        return {&_from_lower.get_coupling_matrices(),
                &_from_higher.get_coupling_matrices()};
    }

  private:
    // A stored coupling by the internal indices of its nodes.
    struct Flow {
        Index upstream = 0;
        Index downstream = 0;
        double value = 0.0;
    };
    [[nodiscard]] std::vector<Flow> flows();
    // Stores `flows` and nothing else, after a renumbering that put the
    // nodes of one in another order: node i of theirs is now `keys[i]`.
    void store_again(std::span<const Flow> flows,
                     std::span<const NodeKey> keys);

    // The container of the coupling from `upstream` to `downstream`.
    [[nodiscard]] Couplings& container(Index upstream,
                                       Index downstream) noexcept {
        return upstream < downstream ? _from_lower : _from_higher;
    }

    std::shared_ptr<Nodes> _nodes;
    // Upstream node with the lower node number.
    Couplings _from_lower;
    // Upstream node with the higher node number.
    Couplings _from_higher;
};

}  // namespace pycanha
