#include "pycanha-core/tmm/thermalnetwork.hpp"

#include <spdlog/spdlog.h>

#include <cmath>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace pycanha {

namespace {

[[nodiscard]] NodeNum to_node_num(Index node_num) {
    if (!is_valid_node_num(static_cast<NodeNum>(node_num))) {
        throw std::out_of_range(
            "ThermalNetwork node number is outside the node number range "
            "(-2^47, 2^47)");
    }
    return static_cast<NodeNum>(node_num);
}

template <typename Number, typename FlowFunction>
[[nodiscard]] double sum_flow_over_node_groups(
    const std::vector<Number>& node_nums_1,
    const std::vector<Number>& node_nums_2, const FlowFunction& flow_function) {
    double total_flow = 0.0;

    for (const Number node_num_1 : node_nums_1) {
        for (const Number node_num_2 : node_nums_2) {
            const double pair_flow = flow_function(node_num_1, node_num_2);
            if (std::isnan(pair_flow)) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            total_flow += pair_flow;
        }
    }

    return total_flow;
}

}  // namespace

ThermalNetwork::ThermalNetwork()
    : _nodes(std::make_shared<Nodes>()),
      _conductive_couplings(std::make_shared<ConductiveCouplings>(_nodes)),
      _radiative_couplings(std::make_shared<RadiativeCouplings>(_nodes)),
      _one_way_couplings(std::make_shared<OneWayCouplings>(_nodes)) {
    SPDLOG_LOGGER_TRACE(pycanha::get_logger(),
                        "ThermalNetwork: default constructor");
}

ThermalNetwork::ThermalNetwork(std::shared_ptr<Nodes> nodes,
                               std::shared_ptr<ConductiveCouplings> conductive,
                               std::shared_ptr<RadiativeCouplings> radiative)
    : _nodes(std::move(nodes)),
      _conductive_couplings(std::move(conductive)),
      _radiative_couplings(std::move(radiative)),
      _one_way_couplings(std::make_shared<OneWayCouplings>(_nodes)) {
    if (_nodes == nullptr || _conductive_couplings == nullptr ||
        _radiative_couplings == nullptr) {
        throw std::invalid_argument(
            "ThermalNetwork requires nodes and both coupling containers");
    }

    SPDLOG_LOGGER_TRACE(pycanha::get_logger(),
                        "ThermalNetwork: constructor with shared resources");
}

std::shared_ptr<ThermalNetwork> ThermalNetwork::copy() const {
    auto copied_nodes = std::make_shared<Nodes>(*_nodes);
    auto conductive = std::make_shared<ConductiveCouplings>(copied_nodes);
    auto radiative = std::make_shared<RadiativeCouplings>(copied_nodes);
    const auto copy_matrices = [](const Couplings& from, Couplings& to) {
        to._matrices = from._matrices;
        to._synced_version = from._synced_version;
    };
    copy_matrices(_conductive_couplings->couplings(), conductive->couplings());
    copy_matrices(_radiative_couplings->couplings(), radiative->couplings());
    auto network = std::make_shared<ThermalNetwork>(
        std::move(copied_nodes), std::move(conductive), std::move(radiative));
    copy_matrices(_one_way_couplings->_from_lower,
                  network->_one_way_couplings->_from_lower);
    copy_matrices(_one_way_couplings->_from_higher,
                  network->_one_way_couplings->_from_higher);
    network->_stefan_boltzmann = _stefan_boltzmann;
    network->_traced_aside = _traced_aside;
    return network;
}

void ThermalNetwork::link_formulas(
    const std::weak_ptr<Formulas>& formulas) noexcept {
    _conductive_couplings->couplings().link_formulas(formulas, EntityType::gl);
    _radiative_couplings->couplings().link_formulas(formulas, EntityType::gr);
    _one_way_couplings->_from_lower.link_formulas(formulas, EntityType::gf);
    _one_way_couplings->_from_higher.link_formulas(formulas, EntityType::gf,
                                                   /*higher_first=*/true);
    _nodes->link_formulas(formulas);
}

void ThermalNetwork::add_node(Node& node) {
    if (_nodes == nullptr || _conductive_couplings == nullptr ||
        _radiative_couplings == nullptr) {
        return;
    }

    const char type = node.get_type();
    const NodeNum user_node_num = node.get_node_num();

    // Checked on the sorted key vectors, so adding a node never forces a
    // rebuild of the node number map. A ROOT node's key is its number.
    if (_nodes->has_node_key(user_node_num)) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "ThermalNetwork: node {} already exists.",
                           user_node_num);
        return;
    }
    if (type != 'D' && type != 'B') {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "ThermalNetwork: wrong node type for {}",
                           user_node_num);
        return;
    }

    // The coupling containers follow through Nodes' notifications.
    _nodes->add_node(node);
}

void ThermalNetwork::add_node(Node& node, SubmodelId submodel) {
    if (submodel == ROOT_SUBMODEL) {
        add_node(node);
        return;
    }
    const char type = node.get_type();
    if (type != 'D' && type != 'B') {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "ThermalNetwork: wrong node type for {}",
                           _nodes->node_label(node.get_node_num(), submodel));
        return;
    }
    // Nodes checks the submodel and refuses a node that already exists.
    _nodes->add_node(node, submodel);
}

BulkReport ThermalNetwork::add_nodes(const NodeBatch& batch) {
    return _nodes->add_nodes(batch);
}

BulkReport ThermalNetwork::add_nodes(const NodeBatch& batch,
                                     SubmodelId submodel) {
    return _nodes->add_nodes(batch, submodel);
}

BulkReport ThermalNetwork::add_nodes(const NodeBatch& batch,
                                     std::span<const SubmodelId> submodels) {
    return _nodes->add_nodes(batch, submodels);
}

void ThermalNetwork::synchronize_structure() {
    // Sized, and with the couplings added one at a time stored: the callers
    // (solvers, formulas, the retracer) read the blocks next.
    _conductive_couplings->_couplings.synchronize_structure();
    _conductive_couplings->_couplings._matrices.compress();
    _radiative_couplings->_couplings.synchronize_structure();
    _radiative_couplings->_couplings._matrices.compress();
    _one_way_couplings->_from_lower.synchronize_structure();
    _one_way_couplings->_from_lower._matrices.compress();
    _one_way_couplings->_from_higher.synchronize_structure();
    _one_way_couplings->_from_higher._matrices.compress();
}

StructureVersions ThermalNetwork::structure_versions() const noexcept {
    return {.nodes = _nodes->structure_version(),
            .conductive = conductive_matrices().structure_version(),
            .radiative = radiative_matrices().structure_version(),
            .one_way = _one_way_couplings->structure_version()};
}

void ThermalNetwork::remove_node(Index node_num) {
    if (_nodes == nullptr || _conductive_couplings == nullptr ||
        _radiative_couplings == nullptr) {
        return;
    }

    // The coupling containers drop the node's couplings through Nodes'
    // notifications.
    _nodes->remove_node(to_node_num(node_num));
}

void ThermalNetwork::remove_node(NodeNum node_num, SubmodelId submodel) {
    // The coupling containers drop the node's couplings through Nodes'
    // notifications.
    _nodes->remove_node(node_num, submodel);
}

Nodes& ThermalNetwork::nodes() noexcept { return *_nodes; }

const Nodes& ThermalNetwork::nodes() const noexcept { return *_nodes; }

CouplingMatrices& ThermalNetwork::conductive_matrices() noexcept {
    return _conductive_couplings->matrices();
}

const CouplingMatrices& ThermalNetwork::conductive_matrices() const noexcept {
    // Through the read-only couplings: `->` on the pointer would reach their
    // writable access, which sizes every block to the nodes.
    return conductive_couplings().matrices();
}

CouplingMatrices& ThermalNetwork::radiative_matrices() noexcept {
    return _radiative_couplings->matrices();
}

const CouplingMatrices& ThermalNetwork::radiative_matrices() const noexcept {
    // Through the read-only couplings, as conductive_matrices() const.
    return radiative_couplings().matrices();
}

ConductiveCouplings& ThermalNetwork::conductive_couplings() noexcept {
    return *_conductive_couplings;
}

const ConductiveCouplings& ThermalNetwork::conductive_couplings()
    const noexcept {
    return *_conductive_couplings;
}

RadiativeCouplings& ThermalNetwork::radiative_couplings() noexcept {
    return *_radiative_couplings;
}

const RadiativeCouplings& ThermalNetwork::radiative_couplings() const noexcept {
    return *_radiative_couplings;
}

OneWayCouplings& ThermalNetwork::one_way_couplings() noexcept {
    return *_one_way_couplings;
}

const OneWayCouplings& ThermalNetwork::one_way_couplings() const noexcept {
    return *_one_way_couplings;
}

double ThermalNetwork::flow_conductive(Index node_num_1, Index node_num_2) {
    if (node_num_1 == node_num_2) {
        return 0.0;
    }

    const NodeNum inttype_node_num_1 = to_node_num(node_num_1);
    const NodeNum inttype_node_num_2 = to_node_num(node_num_2);

    if (!_nodes->is_node(inttype_node_num_1) ||
        !_nodes->is_node(inttype_node_num_2)) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "ThermalNetwork: invalid node numbers {}, {}",
                           node_num_1, node_num_2);
        return std::numeric_limits<double>::quiet_NaN();
    }

    const double temperature_1 = _nodes->get_T(inttype_node_num_1);
    const double temperature_2 = _nodes->get_T(inttype_node_num_2);
    const double conductance =
        _conductive_couplings->get_coupling_value(node_num_1, node_num_2);

    return conductance * (temperature_2 - temperature_1);
}

double ThermalNetwork::flow_conductive(const std::vector<Index>& node_nums_1,
                                       const std::vector<Index>& node_nums_2) {
    return sum_flow_over_node_groups(
        node_nums_1, node_nums_2, [this](Index node_num_1, Index node_num_2) {
            return flow_conductive(node_num_1, node_num_2);
        });
}

double ThermalNetwork::flow_radiative(Index node_num_1, Index node_num_2) {
    if (node_num_1 == node_num_2) {
        return 0.0;
    }

    const NodeNum inttype_node_num_1 = to_node_num(node_num_1);
    const NodeNum inttype_node_num_2 = to_node_num(node_num_2);

    if (!_nodes->is_node(inttype_node_num_1) ||
        !_nodes->is_node(inttype_node_num_2)) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "ThermalNetwork: invalid node numbers {}, {}",
                           node_num_1, node_num_2);
        return std::numeric_limits<double>::quiet_NaN();
    }

    const double temperature_1 = _nodes->get_T(inttype_node_num_1);
    const double temperature_2 = _nodes->get_T(inttype_node_num_2);
    const double radiative_conductance =
        _radiative_couplings->get_coupling_value(node_num_1, node_num_2);

    return radiative_conductance * _stefan_boltzmann *
           (std::pow(temperature_2, 4) - std::pow(temperature_1, 4));
}

double ThermalNetwork::flow_radiative(const std::vector<Index>& node_nums_1,
                                      const std::vector<Index>& node_nums_2) {
    return sum_flow_over_node_groups(
        node_nums_1, node_nums_2, [this](Index node_num_1, Index node_num_2) {
            return flow_radiative(node_num_1, node_num_2);
        });
}

double ThermalNetwork::flow_one_way(Index upstream, Index downstream) {
    const NodeNum upstream_num = to_node_num(upstream);
    const NodeNum downstream_num = to_node_num(downstream);
    if (!_nodes->is_node(upstream_num) || !_nodes->is_node(downstream_num)) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "ThermalNetwork: invalid node numbers {}, {}",
                           upstream, downstream);
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (upstream == downstream) {
        return 0.0;
    }
    const double conductance =
        _one_way_couplings->get_coupling_value(upstream, downstream);
    return conductance *
           (_nodes->get_T(upstream_num) - _nodes->get_T(downstream_num));
}

double ThermalNetwork::flow_conductive(NodeNum node_num_1, NodeNum node_num_2,
                                       SubmodelId submodel_1,
                                       SubmodelId submodel_2) {
    if (node_num_1 == node_num_2 && submodel_1 == submodel_2) {
        return 0.0;
    }
    if (!_nodes->is_node(node_num_1, submodel_1) ||
        !_nodes->is_node(node_num_2, submodel_2)) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "ThermalNetwork: invalid nodes {}, {}",
                           _nodes->node_label(node_num_1, submodel_1),
                           _nodes->node_label(node_num_2, submodel_2));
        return std::numeric_limits<double>::quiet_NaN();
    }

    const double temperature_1 = _nodes->get_T(node_num_1, submodel_1);
    const double temperature_2 = _nodes->get_T(node_num_2, submodel_2);
    const double conductance = _conductive_couplings->get_coupling_value(
        node_num_1, node_num_2, submodel_1, submodel_2);

    return conductance * (temperature_2 - temperature_1);
}

double ThermalNetwork::flow_conductive(const std::vector<NodeNum>& node_nums_1,
                                       const std::vector<NodeNum>& node_nums_2,
                                       SubmodelId submodel_1,
                                       SubmodelId submodel_2) {
    return sum_flow_over_node_groups(
        node_nums_1, node_nums_2,
        [this, submodel_1, submodel_2](NodeNum node_num_1, NodeNum node_num_2) {
            return flow_conductive(node_num_1, node_num_2, submodel_1,
                                   submodel_2);
        });
}

double ThermalNetwork::flow_radiative(NodeNum node_num_1, NodeNum node_num_2,
                                      SubmodelId submodel_1,
                                      SubmodelId submodel_2) {
    if (node_num_1 == node_num_2 && submodel_1 == submodel_2) {
        return 0.0;
    }
    if (!_nodes->is_node(node_num_1, submodel_1) ||
        !_nodes->is_node(node_num_2, submodel_2)) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "ThermalNetwork: invalid nodes {}, {}",
                           _nodes->node_label(node_num_1, submodel_1),
                           _nodes->node_label(node_num_2, submodel_2));
        return std::numeric_limits<double>::quiet_NaN();
    }

    const double temperature_1 = _nodes->get_T(node_num_1, submodel_1);
    const double temperature_2 = _nodes->get_T(node_num_2, submodel_2);
    const double radiative_conductance =
        _radiative_couplings->get_coupling_value(node_num_1, node_num_2,
                                                 submodel_1, submodel_2);

    return radiative_conductance * _stefan_boltzmann *
           (std::pow(temperature_2, 4) - std::pow(temperature_1, 4));
}

double ThermalNetwork::flow_radiative(const std::vector<NodeNum>& node_nums_1,
                                      const std::vector<NodeNum>& node_nums_2,
                                      SubmodelId submodel_1,
                                      SubmodelId submodel_2) {
    return sum_flow_over_node_groups(
        node_nums_1, node_nums_2,
        [this, submodel_1, submodel_2](NodeNum node_num_1, NodeNum node_num_2) {
            return flow_radiative(node_num_1, node_num_2, submodel_1,
                                  submodel_2);
        });
}

std::shared_ptr<Nodes> ThermalNetwork::nodes_ptr() noexcept { return _nodes; }

std::shared_ptr<const Nodes> ThermalNetwork::nodes_ptr() const noexcept {
    return _nodes;
}

double ThermalNetwork::stefan_boltzmann() const noexcept {
    return _stefan_boltzmann;
}

void ThermalNetwork::set_stefan_boltzmann(double value) {
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(
            "ThermalNetwork: the Stefan-Boltzmann constant must be finite and "
            "positive");
    }
    _stefan_boltzmann = value;
}

}  // namespace pycanha
