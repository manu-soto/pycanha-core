#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha {

class Formulas;
class Node;
class Nodes;
class ConductiveCouplings;
class RadiativeCouplings;
class OneWayCouplings;
class CouplingMatrices;
class SteadyStateNonSymmetricSolver;

/// Structure versions of the four parts of a network: the nodes (see
/// Nodes::structure_version) and the conductive, radiative and one-way
/// coupling patterns (see CouplingMatrices::structure_version). Two equal
/// snapshots of one network mean the same nodes in the same order and the
/// same stored couplings; values may differ.
struct StructureVersions {
    std::uint64_t nodes = 0;
    std::uint64_t conductive = 0;
    std::uint64_t radiative = 0;
    std::uint64_t one_way = 0;

    [[nodiscard]] bool operator==(const StructureVersions&) const = default;
};

class ThermalNetwork {
    friend class Nodes;
    friend class CouplingMatrices;
    friend class SteadyStateNonSymmetricSolver;
    friend class ThermalMathematicalModel;

  public:
    ThermalNetwork();
    ThermalNetwork(std::shared_ptr<Nodes> nodes,
                   std::shared_ptr<ConductiveCouplings> conductive,
                   std::shared_ptr<RadiativeCouplings> radiative);

    ThermalNetwork(const ThermalNetwork&) = delete;
    ThermalNetwork& operator=(const ThermalNetwork&) = delete;
    ThermalNetwork(ThermalNetwork&&) noexcept = default;
    ThermalNetwork& operator=(ThermalNetwork&&) noexcept = default;
    ~ThermalNetwork() = default;

    void add_node(Node& node);
    /// Adds a node to a submodel, see Nodes::add_node.
    void add_node(Node& node, SubmodelId submodel);
    /// Bulk node insertion, see Nodes::add_nodes.
    BulkReport add_nodes(const NodeBatch& batch);
    BulkReport add_nodes(const NodeBatch& batch, SubmodelId submodel);
    BulkReport add_nodes(const NodeBatch& batch,
                         std::span<const SubmodelId> submodels);
    void remove_node(Index node_num);
    void remove_node(NodeNum node_num, SubmodelId submodel);

    /// Sizes both coupling containers to the current nodes (nodes appended
    /// at the end of their block grow them lazily) and stores the couplings
    /// added one at a time (see CouplingMatrices).
    void synchronize_structure();

    /// Snapshot of the structure versions of the nodes and both coupling
    /// containers.
    [[nodiscard]] StructureVersions structure_versions() const noexcept;

    [[nodiscard]] Nodes& nodes() noexcept;
    [[nodiscard]] const Nodes& nodes() const noexcept;

    /// The coupling matrices. The writable access sizes every block to the
    /// current nodes first (see synchronize_structure); the read-only one
    /// returns them as they are, so its blocks miss the rows and columns of
    /// nodes appended at the end of their block since the last writable
    /// access. Coupling values, counts and structure versions are the same
    /// either way.
    [[nodiscard]] CouplingMatrices& conductive_matrices() noexcept;
    [[nodiscard]] const CouplingMatrices& conductive_matrices() const noexcept;
    [[nodiscard]] CouplingMatrices& radiative_matrices() noexcept;
    [[nodiscard]] const CouplingMatrices& radiative_matrices() const noexcept;

    [[nodiscard]] ConductiveCouplings& conductive_couplings() noexcept;
    [[nodiscard]] const ConductiveCouplings& conductive_couplings()
        const noexcept;

    [[nodiscard]] RadiativeCouplings& radiative_couplings() noexcept;
    [[nodiscard]] const RadiativeCouplings& radiative_couplings()
        const noexcept;

    [[nodiscard]] OneWayCouplings& one_way_couplings() noexcept;
    [[nodiscard]] const OneWayCouplings& one_way_couplings() const noexcept;

    [[nodiscard]] double flow_conductive(Index node_num_1, Index node_num_2);
    [[nodiscard]] double flow_conductive(const std::vector<Index>& node_nums_1,
                                         const std::vector<Index>& node_nums_2);

    [[nodiscard]] double flow_radiative(Index node_num_1, Index node_num_2);
    [[nodiscard]] double flow_radiative(const std::vector<Index>& node_nums_1,
                                        const std::vector<Index>& node_nums_2);

    /// Heat the one-way coupling from `upstream` carries into `downstream`,
    /// G (T_upstream - T_downstream) [W]: advected, so the upstream node
    /// does not lose it. 0 without the coupling, NaN for an unknown node.
    [[nodiscard]] double flow_one_way(Index upstream, Index downstream);

    // The same for nodes of submodels. The group versions take one submodel
    // per group: the flow from the nodes node_nums_1 of submodel_1 to the
    // nodes node_nums_2 of submodel_2.
    [[nodiscard]] double flow_conductive(NodeNum node_num_1, NodeNum node_num_2,
                                         SubmodelId submodel_1,
                                         SubmodelId submodel_2);
    [[nodiscard]] double flow_conductive(
        const std::vector<NodeNum>& node_nums_1,
        const std::vector<NodeNum>& node_nums_2, SubmodelId submodel_1,
        SubmodelId submodel_2);
    [[nodiscard]] double flow_radiative(NodeNum node_num_1, NodeNum node_num_2,
                                        SubmodelId submodel_1,
                                        SubmodelId submodel_2);
    [[nodiscard]] double flow_radiative(const std::vector<NodeNum>& node_nums_1,
                                        const std::vector<NodeNum>& node_nums_2,
                                        SubmodelId submodel_1,
                                        SubmodelId submodel_2);

    [[nodiscard]] std::shared_ptr<Nodes> nodes_ptr() noexcept;
    [[nodiscard]] std::shared_ptr<const Nodes> nodes_ptr() const noexcept;

    /// The Stefan-Boltzmann constant [W m^-2 K^-4] of this network: the
    /// radiative coupling GR_ij carries sigma GR_ij (T_j^4 - T_i^4) from node
    /// j to node i, in the solvers and in flow_radiative() alike. STF_BOLTZ
    /// unless set.
    [[nodiscard]] double stefan_boltzmann() const noexcept;
    /// Sets the constant, for a network whose radiative couplings come with
    /// another value (a model read from another tool keeps that tool's
    /// value). Read at every linearization: it may change between solves.
    /// Throws std::invalid_argument unless the value is finite and positive.
    void set_stefan_boltzmann(double value);

    /// The couplings of the last trace of a RadiativeRetracer that are not
    /// among the radiative couplings, since the network builder had coupled
    /// their nodes already, across a blanket: only that retracer adds them.
    /// A solve without a retracer warns of them.
    [[nodiscard]] std::size_t traced_aside() const noexcept {
        return _traced_aside;
    }
    void set_traced_aside(std::size_t count) noexcept { _traced_aside = count; }

  private:
    // An independent copy: nodes, the conductive, radiative and one-way
    // couplings attached to the copied nodes, and the Stefan-Boltzmann
    // constant.
    [[nodiscard]] std::shared_ptr<ThermalNetwork> copy() const;

    // Tells the couplings which formulas belong to the model, see
    // Couplings::link_formulas.
    void link_formulas(const std::weak_ptr<Formulas>& formulas) noexcept;

    std::shared_ptr<Nodes> _nodes;
    std::shared_ptr<ConductiveCouplings> _conductive_couplings;
    std::shared_ptr<RadiativeCouplings> _radiative_couplings;
    std::shared_ptr<OneWayCouplings> _one_way_couplings;
    double _stefan_boltzmann = STF_BOLTZ;
    std::size_t _traced_aside = 0;
};

}  // namespace pycanha
