#include "pycanha-core/tmm/conductivecouplings.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/coupling.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha {

ConductiveCouplings::ConductiveCouplings(std::shared_ptr<Nodes> nodes) noexcept
    : _couplings(std::move(nodes)) {}

void ConductiveCouplings::add_coupling(Index node_num_1, Index node_num_2,
                                       double value) {
    _couplings.add_ovw_coupling(node_num_1, node_num_2, value);
}

void ConductiveCouplings::add_coupling(const Coupling& coupling) {
    _couplings.add_ovw_coupling(coupling);
}

void ConductiveCouplings::set_coupling_value(Index node_num_1, Index node_num_2,
                                             double value) {
    _couplings.set_coupling_value(node_num_1, node_num_2, value);
}

std::optional<Origin> ConductiveCouplings::source(Index node_num_1,
                                                  Index node_num_2) {
    return _couplings.source(node_num_1, node_num_2);
}

std::optional<Origin> ConductiveCouplings::source(NodeNum node_num_1,
                                                  NodeNum node_num_2,
                                                  SubmodelId submodel_1,
                                                  SubmodelId submodel_2) {
    return _couplings.source(node_num_1, node_num_2, submodel_1, submodel_2);
}

double ConductiveCouplings::get_coupling_value(Index node_num_1,
                                               Index node_num_2) {
    return _couplings.get_coupling_value(node_num_1, node_num_2);
}

BulkReport ConductiveCouplings::add_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge, Origin source) {
    return _couplings.add_couplings(node_nums_1, node_nums_2, values, merge,
                                    source);
}

BulkReport ConductiveCouplings::add_couplings(
    std::span<const std::int32_t> node_nums_1,
    std::span<const std::int32_t> node_nums_2, std::span<const double> values,
    CouplingMerge merge, Origin source) {
    return _couplings.add_couplings(node_nums_1, node_nums_2, values, merge,
                                    source);
}

BulkReport ConductiveCouplings::append_couplings(
    std::span<const CouplingChunk> chunks, Origin source) {
    return _couplings.append_couplings(chunks, source);
}

BulkReport ConductiveCouplings::get_values(std::span<const NodeNum> node_nums_1,
                                           std::span<const NodeNum> node_nums_2,
                                           std::span<double> values) {
    return _couplings.get_values(node_nums_1, node_nums_2, values);
}

BulkReport ConductiveCouplings::set_values(std::span<const NodeNum> node_nums_1,
                                           std::span<const NodeNum> node_nums_2,
                                           std::span<const double> values,
                                           Origin source) {
    return _couplings.set_values(node_nums_1, node_nums_2, values, source);
}

Couplings::CouplingArrays ConductiveCouplings::to_arrays() {
    return _couplings.to_arrays();
}

double* ConductiveCouplings::get_coupling_value_ref(Index node_num_1,
                                                    Index node_num_2) {
    return _couplings.get_coupling_value_ref(node_num_1, node_num_2);
}

void ConductiveCouplings::add_coupling(NodeNum node_num_1, NodeNum node_num_2,
                                       double value, SubmodelId submodel_1,
                                       SubmodelId submodel_2) {
    _couplings.add_ovw_coupling(node_num_1, node_num_2, value, submodel_1,
                                submodel_2);
}

void ConductiveCouplings::set_coupling_value(NodeNum node_num_1,
                                             NodeNum node_num_2, double value,
                                             SubmodelId submodel_1,
                                             SubmodelId submodel_2) {
    _couplings.set_coupling_value(node_num_1, node_num_2, value, submodel_1,
                                  submodel_2);
}

double ConductiveCouplings::get_coupling_value(NodeNum node_num_1,
                                               NodeNum node_num_2,
                                               SubmodelId submodel_1,
                                               SubmodelId submodel_2) {
    return _couplings.get_coupling_value(node_num_1, node_num_2, submodel_1,
                                         submodel_2);
}

double* ConductiveCouplings::get_coupling_value_ref(NodeNum node_num_1,
                                                    NodeNum node_num_2,
                                                    SubmodelId submodel_1,
                                                    SubmodelId submodel_2) {
    return _couplings.get_coupling_value_ref(node_num_1, node_num_2, submodel_1,
                                             submodel_2);
}

BulkReport ConductiveCouplings::add_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge, SubmodelId submodel_1,
    SubmodelId submodel_2, Origin source) {
    return _couplings.add_couplings(node_nums_1, node_nums_2, values, merge,
                                    submodel_1, submodel_2, source);
}

BulkReport ConductiveCouplings::add_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge,
    std::span<const SubmodelId> submodels_1,
    std::span<const SubmodelId> submodels_2, Origin source) {
    return _couplings.add_couplings(node_nums_1, node_nums_2, values, merge,
                                    submodels_1, submodels_2, source);
}

BulkReport ConductiveCouplings::add_couplings(
    std::span<const std::int32_t> node_nums_1,
    std::span<const std::int32_t> node_nums_2, std::span<const double> values,
    CouplingMerge merge, SubmodelId submodel_1, SubmodelId submodel_2,
    Origin source) {
    return _couplings.add_couplings(node_nums_1, node_nums_2, values, merge,
                                    submodel_1, submodel_2, source);
}

BulkReport ConductiveCouplings::add_couplings(
    std::span<const std::int32_t> node_nums_1,
    std::span<const std::int32_t> node_nums_2, std::span<const double> values,
    CouplingMerge merge, std::span<const SubmodelId> submodels_1,
    std::span<const SubmodelId> submodels_2, Origin source) {
    return _couplings.add_couplings(node_nums_1, node_nums_2, values, merge,
                                    submodels_1, submodels_2, source);
}

BulkReport ConductiveCouplings::get_values(std::span<const NodeNum> node_nums_1,
                                           std::span<const NodeNum> node_nums_2,
                                           std::span<double> values,
                                           SubmodelId submodel_1,
                                           SubmodelId submodel_2) {
    return _couplings.get_values(node_nums_1, node_nums_2, values, submodel_1,
                                 submodel_2);
}

BulkReport ConductiveCouplings::get_values(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<double> values, std::span<const SubmodelId> submodels_1,
    std::span<const SubmodelId> submodels_2) {
    return _couplings.get_values(node_nums_1, node_nums_2, values, submodels_1,
                                 submodels_2);
}

BulkReport ConductiveCouplings::set_values(std::span<const NodeNum> node_nums_1,
                                           std::span<const NodeNum> node_nums_2,
                                           std::span<const double> values,
                                           SubmodelId submodel_1,
                                           SubmodelId submodel_2,
                                           Origin source) {
    return _couplings.set_values(node_nums_1, node_nums_2, values, submodel_1,
                                 submodel_2, source);
}

BulkReport ConductiveCouplings::set_values(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, std::span<const SubmodelId> submodels_1,
    std::span<const SubmodelId> submodels_2, Origin source) {
    return _couplings.set_values(node_nums_1, node_nums_2, values, submodels_1,
                                 submodels_2, source);
}

Couplings::CouplingArraysSm ConductiveCouplings::to_arrays_sm() {
    return _couplings.to_arrays_sm();
}

}  // namespace pycanha
