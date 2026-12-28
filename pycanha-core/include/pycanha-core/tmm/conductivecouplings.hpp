#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/coupling.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha {

class ConductiveCouplings {
    friend class ThermalNetwork;

  public:
    explicit ConductiveCouplings(std::shared_ptr<Nodes> nodes) noexcept;
    ConductiveCouplings(const ConductiveCouplings&) = default;
    ConductiveCouplings& operator=(const ConductiveCouplings&) = default;
    ConductiveCouplings(ConductiveCouplings&&) noexcept = default;
    ConductiveCouplings& operator=(ConductiveCouplings&&) noexcept = default;
    ~ConductiveCouplings() = default;

    void add_coupling(Index node_num_1, Index node_num_2, double value);
    void add_coupling(const Coupling& coupling);

    void set_coupling_value(Index node_num_1, Index node_num_2, double value);
    [[nodiscard]] double get_coupling_value(Index node_num_1, Index node_num_2);
    /// Valid from the solver's initialize() until the next structural change,
    /// see Couplings::get_coupling_value_ref.
    [[nodiscard]] double* get_coupling_value_ref(Index node_num_1,
                                                 Index node_num_2);

    /// Who made the coupling between two nodes, see Couplings::source.
    [[nodiscard]] std::optional<Origin> source(Index node_num_1,
                                               Index node_num_2);

    // The same for nodes of submodels: the submodel of each node comes after
    // the other arguments, in node order.
    void add_coupling(NodeNum node_num_1, NodeNum node_num_2, double value,
                      SubmodelId submodel_1, SubmodelId submodel_2);
    void set_coupling_value(NodeNum node_num_1, NodeNum node_num_2,
                            double value, SubmodelId submodel_1,
                            SubmodelId submodel_2);
    [[nodiscard]] double get_coupling_value(NodeNum node_num_1,
                                            NodeNum node_num_2,
                                            SubmodelId submodel_1,
                                            SubmodelId submodel_2);
    [[nodiscard]] double* get_coupling_value_ref(NodeNum node_num_1,
                                                 NodeNum node_num_2,
                                                 SubmodelId submodel_1,
                                                 SubmodelId submodel_2);
    [[nodiscard]] std::optional<Origin> source(NodeNum node_num_1,
                                               NodeNum node_num_2,
                                               SubmodelId submodel_1,
                                               SubmodelId submodel_2);

    /// Bulk insertion by node number, see Couplings::add_couplings. The
    /// default merge overwrites, as add_coupling does.
    BulkReport add_couplings(std::span<const NodeNum> node_nums_1,
                             std::span<const NodeNum> node_nums_2,
                             std::span<const double> values,
                             CouplingMerge merge = CouplingMerge::OVERWRITE,
                             Origin source = Origin::user);
    BulkReport add_couplings(std::span<const std::int32_t> node_nums_1,
                             std::span<const std::int32_t> node_nums_2,
                             std::span<const double> values,
                             CouplingMerge merge = CouplingMerge::OVERWRITE,
                             Origin source = Origin::user);
    /// Bulk insertion by internal index, see Couplings::append_couplings.
    BulkReport append_couplings(std::span<const CouplingChunk> chunks,
                                Origin source = Origin::user);
    /// Bulk getters and setters, see Couplings::get_values / set_values.
    BulkReport get_values(std::span<const NodeNum> node_nums_1,
                          std::span<const NodeNum> node_nums_2,
                          std::span<double> values);
    BulkReport set_values(std::span<const NodeNum> node_nums_1,
                          std::span<const NodeNum> node_nums_2,
                          std::span<const double> values,
                          Origin source = Origin::user);
    [[nodiscard]] Couplings::CouplingArrays to_arrays();

    /// Bulk calls for nodes of submodels, see Couplings::add_couplings.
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
    [[nodiscard]] Couplings::CouplingArraysSm to_arrays_sm();

    [[nodiscard]] CouplingMatrices& matrices() noexcept {
        return _couplings.get_coupling_matrices();
    }
    [[nodiscard]] const CouplingMatrices& matrices() const noexcept {
        return _couplings.get_coupling_matrices();
    }

  private:
    [[nodiscard]] Couplings& couplings() noexcept { return _couplings; }
    [[nodiscard]] const Couplings& couplings() const noexcept {
        return _couplings;
    }

    Couplings _couplings;
};

}  // namespace pycanha
