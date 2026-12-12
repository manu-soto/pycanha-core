#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

#include <spdlog/spdlog.h>

#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/solver_registry.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/coupling.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace pycanha {

namespace {

[[nodiscard]] std::shared_ptr<ThermalNetwork> require_network(
    std::shared_ptr<ThermalNetwork> network) {
    if (network == nullptr) {
        throw std::invalid_argument(
            "ThermalMathematicalModel requires a ThermalNetwork");
    }

    return network;
}

[[nodiscard]] std::shared_ptr<Parameters> require_parameters(
    std::shared_ptr<Parameters> parameters) {
    if (parameters == nullptr) {
        throw std::invalid_argument(
            "ThermalMathematicalModel requires Parameters");
    }

    return parameters;
}

[[nodiscard]] std::shared_ptr<Formulas> require_formulas(
    std::shared_ptr<Formulas> formulas) {
    if (formulas == nullptr) {
        throw std::invalid_argument(
            "ThermalMathematicalModel requires Formulas");
    }

    return formulas;
}

[[nodiscard]] std::shared_ptr<ThermalData> require_thermal_data(
    std::shared_ptr<ThermalData> thermal_data) {
    if (thermal_data == nullptr) {
        throw std::invalid_argument(
            "ThermalMathematicalModel requires ThermalData");
    }

    return thermal_data;
}

}  // namespace

ThermalMathematicalModel::ThermalMathematicalModel(std::string model_name)
    : _network(std::make_shared<ThermalNetwork>()),
      _parameters_shptr(std::make_shared<Parameters>()),
      _formulas_shptr(std::make_shared<Formulas>()),
      _thermal_data_shptr(std::make_shared<ThermalData>()),
      name(std::move(model_name)) {
    associate_resources();
    initialize_internal_time_parameter();
    const auto logger = get_logger();

    SPDLOG_LOGGER_TRACE(logger,
                        "ThermalMathematicalModel: default constructor");
}

ThermalMathematicalModel::ThermalMathematicalModel(
    std::string model_name, std::shared_ptr<ThermalNetwork> network,
    std::shared_ptr<Parameters> parameters, std::shared_ptr<Formulas> formulas,
    std::shared_ptr<ThermalData> thermal_data)
    : _network(require_network(std::move(network))),
      _parameters_shptr(require_parameters(std::move(parameters))),
      _formulas_shptr(require_formulas(std::move(formulas))),
      _thermal_data_shptr(require_thermal_data(std::move(thermal_data))),
      name(std::move(model_name)) {
    associate_resources();
    initialize_internal_time_parameter();
    const auto logger = get_logger();

    SPDLOG_LOGGER_TRACE(
        logger, "ThermalMathematicalModel: constructor with custom resources");
}

ThermalMathematicalModel::~ThermalMathematicalModel() {
    const auto logger = get_logger();
    SPDLOG_LOGGER_TRACE(logger, "ThermalMathematicalModel: destructor");
}

ThermalNetwork& ThermalMathematicalModel::network() noexcept {
    return *_network;
}

const ThermalNetwork& ThermalMathematicalModel::network() const noexcept {
    return *_network;
}

std::shared_ptr<ThermalNetwork>
ThermalMathematicalModel::network_ptr() noexcept {
    return _network;
}

std::shared_ptr<const ThermalNetwork> ThermalMathematicalModel::network_ptr()
    const noexcept {
    return _network;
}

Nodes& ThermalMathematicalModel::nodes() noexcept { return _network->nodes(); }

const Nodes& ThermalMathematicalModel::nodes() const noexcept {
    return _network->nodes();
}

std::shared_ptr<Nodes> ThermalMathematicalModel::nodes_ptr() noexcept {
    return _network->nodes_ptr();
}

std::shared_ptr<const Nodes> ThermalMathematicalModel::nodes_ptr()
    const noexcept {
    return _network->nodes_ptr();
}

std::shared_ptr<Parameters>
ThermalMathematicalModel::parameters_ptr() noexcept {
    return _parameters_shptr;
}

std::shared_ptr<const Parameters> ThermalMathematicalModel::parameters_ptr()
    const noexcept {
    return _parameters_shptr;
}

std::shared_ptr<Formulas> ThermalMathematicalModel::formulas_ptr() noexcept {
    return _formulas_shptr;
}

std::shared_ptr<const Formulas> ThermalMathematicalModel::formulas_ptr()
    const noexcept {
    return _formulas_shptr;
}

std::shared_ptr<ThermalData>
ThermalMathematicalModel::thermal_data_ptr() noexcept {
    return _thermal_data_shptr;
}

std::shared_ptr<const ThermalData> ThermalMathematicalModel::thermal_data_ptr()
    const noexcept {
    return _thermal_data_shptr;
}

Parameters& ThermalMathematicalModel::parameters() noexcept {
    return *_parameters_shptr;
}

const Parameters& ThermalMathematicalModel::parameters() const noexcept {
    return *_parameters_shptr;
}

Formulas& ThermalMathematicalModel::formulas() noexcept {
    return *_formulas_shptr;
}

const Formulas& ThermalMathematicalModel::formulas() const noexcept {
    return *_formulas_shptr;
}

ThermalData& ThermalMathematicalModel::thermal_data() noexcept {
    return *_thermal_data_shptr;
}

const ThermalData& ThermalMathematicalModel::thermal_data() const noexcept {
    return *_thermal_data_shptr;
}

StructureVersions ThermalMathematicalModel::structure_versions()
    const noexcept {
    return _network->structure_versions();
}

ConductiveCouplings& ThermalMathematicalModel::conductive_couplings() noexcept {
    return _network->conductive_couplings();
}

const ConductiveCouplings& ThermalMathematicalModel::conductive_couplings()
    const noexcept {
    return _network->conductive_couplings();
}

RadiativeCouplings& ThermalMathematicalModel::radiative_couplings() noexcept {
    return _network->radiative_couplings();
}

const RadiativeCouplings& ThermalMathematicalModel::radiative_couplings()
    const noexcept {
    return _network->radiative_couplings();
}

void ThermalMathematicalModel::add_node(Node node) { _network->add_node(node); }

void ThermalMathematicalModel::add_node(Index node_num) {
    Node node(static_cast<NodeNum>(node_num));
    _network->add_node(node);
}

void ThermalMathematicalModel::add_node(Node node, SubmodelId submodel) {
    _network->add_node(node, submodel);
}

void ThermalMathematicalModel::add_node(NodeNum node_num, SubmodelId submodel) {
    Node node(node_num);
    _network->add_node(node, submodel);
}

BulkReport ThermalMathematicalModel::add_nodes(const NodeBatch& batch) {
    return _network->add_nodes(batch);
}

BulkReport ThermalMathematicalModel::add_nodes(const NodeBatch& batch,
                                               SubmodelId submodel) {
    return _network->add_nodes(batch, submodel);
}

BulkReport ThermalMathematicalModel::add_nodes(
    const NodeBatch& batch, std::span<const SubmodelId> submodels) {
    return _network->add_nodes(batch, submodels);
}

SubmodelId ThermalMathematicalModel::add_submodel(std::string_view new_name) {
    return nodes().add_submodel(new_name);
}

void ThermalMathematicalModel::rename_submodel(SubmodelId submodel,
                                               std::string_view new_name) {
    nodes().rename_submodel(submodel, new_name);
}

void ThermalMathematicalModel::remove_submodel(SubmodelId submodel) {
    nodes().remove_submodel(submodel);
}

std::optional<SubmodelId> ThermalMathematicalModel::submodel_id(
    std::string_view wanted_name) const {
    return nodes().submodel_id(wanted_name);
}

const std::string& ThermalMathematicalModel::submodel_name(
    SubmodelId submodel) const {
    return nodes().submodel_name(submodel);
}

std::vector<SubmodelId> ThermalMathematicalModel::submodel_ids() const {
    return nodes().submodel_ids();
}

BulkReport ThermalMathematicalModel::add_conductive_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge) {
    return conductive_couplings().add_couplings(node_nums_1, node_nums_2,
                                                values, merge);
}

BulkReport ThermalMathematicalModel::add_radiative_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge) {
    return radiative_couplings().add_couplings(node_nums_1, node_nums_2, values,
                                               merge);
}

void ThermalMathematicalModel::add_conductive_coupling(Index node_num_1,
                                                       Index node_num_2,
                                                       double value) {
    conductive_couplings().add_coupling(node_num_1, node_num_2, value);
}

void ThermalMathematicalModel::add_radiative_coupling(Index node_num_1,
                                                      Index node_num_2,
                                                      double value) {
    radiative_couplings().add_coupling(node_num_1, node_num_2, value);
}

BulkReport ThermalMathematicalModel::add_conductive_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge, SubmodelId submodel_1,
    SubmodelId submodel_2) {
    return conductive_couplings().add_couplings(
        node_nums_1, node_nums_2, values, merge, submodel_1, submodel_2);
}

BulkReport ThermalMathematicalModel::add_conductive_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge,
    std::span<const SubmodelId> submodels_1,
    std::span<const SubmodelId> submodels_2) {
    return conductive_couplings().add_couplings(
        node_nums_1, node_nums_2, values, merge, submodels_1, submodels_2);
}

BulkReport ThermalMathematicalModel::add_radiative_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge, SubmodelId submodel_1,
    SubmodelId submodel_2) {
    return radiative_couplings().add_couplings(node_nums_1, node_nums_2, values,
                                               merge, submodel_1, submodel_2);
}

BulkReport ThermalMathematicalModel::add_radiative_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge,
    std::span<const SubmodelId> submodels_1,
    std::span<const SubmodelId> submodels_2) {
    return radiative_couplings().add_couplings(node_nums_1, node_nums_2, values,
                                               merge, submodels_1, submodels_2);
}

void ThermalMathematicalModel::add_conductive_coupling(NodeNum node_num_1,
                                                       NodeNum node_num_2,
                                                       double value,
                                                       SubmodelId submodel_1,
                                                       SubmodelId submodel_2) {
    conductive_couplings().add_coupling(node_num_1, node_num_2, value,
                                        submodel_1, submodel_2);
}

void ThermalMathematicalModel::add_radiative_coupling(NodeNum node_num_1,
                                                      NodeNum node_num_2,
                                                      double value,
                                                      SubmodelId submodel_1,
                                                      SubmodelId submodel_2) {
    radiative_couplings().add_coupling(node_num_1, node_num_2, value,
                                       submodel_1, submodel_2);
}

void ThermalMathematicalModel::add_conductive_coupling(Coupling coupling) {
    conductive_couplings().add_coupling(coupling);
}

void ThermalMathematicalModel::add_radiative_coupling(Coupling coupling) {
    radiative_couplings().add_coupling(coupling);
}

double ThermalMathematicalModel::flow_conductive(Index node_num_1,
                                                 Index node_num_2) {
    return network().flow_conductive(node_num_1, node_num_2);
}

double ThermalMathematicalModel::flow_conductive(
    const std::vector<Index>& node_nums_1,
    const std::vector<Index>& node_nums_2) {
    return network().flow_conductive(node_nums_1, node_nums_2);
}

double ThermalMathematicalModel::flow_radiative(Index node_num_1,
                                                Index node_num_2) {
    return network().flow_radiative(node_num_1, node_num_2);
}

double ThermalMathematicalModel::flow_radiative(
    const std::vector<Index>& node_nums_1,
    const std::vector<Index>& node_nums_2) {
    return network().flow_radiative(node_nums_1, node_nums_2);
}

double ThermalMathematicalModel::flow_conductive(NodeNum node_num_1,
                                                 NodeNum node_num_2,
                                                 SubmodelId submodel_1,
                                                 SubmodelId submodel_2) {
    return network().flow_conductive(node_num_1, node_num_2, submodel_1,
                                     submodel_2);
}

double ThermalMathematicalModel::flow_conductive(
    const std::vector<NodeNum>& node_nums_1,
    const std::vector<NodeNum>& node_nums_2, SubmodelId submodel_1,
    SubmodelId submodel_2) {
    return network().flow_conductive(node_nums_1, node_nums_2, submodel_1,
                                     submodel_2);
}

double ThermalMathematicalModel::flow_radiative(NodeNum node_num_1,
                                                NodeNum node_num_2,
                                                SubmodelId submodel_1,
                                                SubmodelId submodel_2) {
    return network().flow_radiative(node_num_1, node_num_2, submodel_1,
                                    submodel_2);
}

double ThermalMathematicalModel::flow_radiative(
    const std::vector<NodeNum>& node_nums_1,
    const std::vector<NodeNum>& node_nums_2, SubmodelId submodel_1,
    SubmodelId submodel_2) {
    return network().flow_radiative(node_nums_1, node_nums_2, submodel_1,
                                    submodel_2);
}

void ThermalMathematicalModel::callback_solver_loop() {
    const auto logger = get_logger();
    SPDLOG_LOGGER_DEBUG(logger,
                        "ThermalMathematicalModel: callback_solver_loop");

    // Time and formulas run whatever the user callbacks do.
    internal_callback_solver_loop();
    if (!callbacks_active) {
        return;
    }
    if (c_callbacks_active) {
        c_extern_callback_solver_loop(this);
    }
    if (python_callbacks_active) {
        python_extern_callback_solver_loop();
    }
}

void ThermalMathematicalModel::callback_transient_time_change() {
    const auto logger = get_logger();
    SPDLOG_LOGGER_DEBUG(
        logger, "ThermalMathematicalModel: callback_transient_time_change");

    // Time and formulas run whatever the user callbacks do.
    internal_callback_transient_time_change();
    if (!callbacks_active) {
        return;
    }
    if (c_callbacks_active) {
        c_extern_callback_transient_time_change(this);
    }
    if (python_callbacks_active) {
        python_extern_callback_transient_time_change();
    }
}

void ThermalMathematicalModel::callback_transient_after_timestep() {
    const auto logger = get_logger();
    SPDLOG_LOGGER_DEBUG(
        logger, "ThermalMathematicalModel: callback_transient_after_timestep");

    // Time and formulas run whatever the user callbacks do.
    internal_callback_transient_after_timestep();
    if (!callbacks_active) {
        return;
    }
    if (c_callbacks_active) {
        c_extern_callback_transient_after_timestep(this);
    }
    if (python_callbacks_active) {
        python_extern_callback_transient_after_timestep();
    }
}

void ThermalMathematicalModel::associate_solvers(
    solvers::SolverRegistry& solvers) noexcept {
    _solvers = std::addressof(solvers);
}

void ThermalMathematicalModel::set_current_callback_solver(
    solvers::Solver* solver) noexcept {
    _current_callback_solver = solver;
}

solvers::Solver* ThermalMathematicalModel::current_callback_solver()
    const noexcept {
    return _current_callback_solver;
}

solvers::SolverRegistry& ThermalMathematicalModel::solvers() {
    if (_solvers == nullptr) {
        throw std::runtime_error(
            "ThermalMathematicalModel is not associated with a SolverRegistry");
    }

    return *_solvers;
}

const solvers::SolverRegistry& ThermalMathematicalModel::solvers() const {
    if (_solvers == nullptr) {
        throw std::runtime_error(
            "ThermalMathematicalModel is not associated with a SolverRegistry");
    }

    return *_solvers;
}

std::optional<Entity> ThermalMathematicalModel::find_entity(
    std::string_view text) const {
    return Entity::from_string(*_network, text);
}

Entity ThermalMathematicalModel::entity(std::string_view text) const {
    const auto resolved = find_entity(text);
    if (!resolved.has_value()) {
        throw std::invalid_argument("Unknown thermal entity '" +
                                    std::string(text) + "'");
    }

    return *resolved;
}

EntitiesHelper& ThermalMathematicalModel::entities() noexcept {
    return _entities;
}

const EntitiesHelper& ThermalMathematicalModel::entities() const noexcept {
    return _entities;
}

void ThermalMathematicalModel::internal_callback_common() {
    if (_time_synchronized) {
        parameters().set_internal_parameter("time", time);
    }

    formulas().apply_formulas();
}

void ThermalMathematicalModel::internal_callback_solver_loop() {
    internal_callback_common();
}

void ThermalMathematicalModel::internal_callback_transient_time_change() {
    const auto logger = get_logger();
    SPDLOG_LOGGER_DEBUG(logger,
                        "ThermalMathematicalModel: internal transient change");

    internal_callback_common();
}

void ThermalMathematicalModel::internal_callback_transient_after_timestep() {
    const auto logger = get_logger();
    SPDLOG_LOGGER_DEBUG(logger,
                        "ThermalMathematicalModel: internal after timestep");

    internal_callback_common();
}

void ThermalMathematicalModel::associate_resources() {
    _formulas_shptr->associate(_network, _parameters_shptr);
    _thermal_data_shptr->associate(_network);
}

void ThermalMathematicalModel::initialize_internal_time_parameter() {
    if (!parameters().contains("time")) {
        parameters().add_internal_parameter("time", 0.0);
    }

    if (!parameters().is_internal_parameter("time")) {
        SPDLOG_LOGGER_WARN(get_logger(),
                           "Parameter 'time' already exists and is not an "
                           "internal parameter; runtime time synchronization "
                           "is disabled");
        _time_synchronized = false;
        return;
    }
    _time_synchronized = true;
}

Entity EntitiesHelper::attribute(std::string_view token,
                                 NodeNum node_num) const {
    return attribute(token, node_num, ROOT_SUBMODEL);
}

Entity EntitiesHelper::attribute(std::string_view token, NodeNum node_num,
                                 SubmodelId submodel) const {
    const auto type =
        detail::lookup_entity_type(detail::normalize_entity_text(token));
    if (!type.has_value() || (detail::entity_ops(*type).node_count != 1U)) {
        throw std::invalid_argument(
            "Unknown thermal entity '" + std::string(token) +
            _tmm->nodes().node_label(node_num, submodel) + "'");
    }
    return Entity::make(_tmm->network(), *type, node_num, Entity::invalid_node,
                        submodel, ROOT_SUBMODEL);
}

Entity EntitiesHelper::temperature(NodeNum node_num) const {
    return Entity::t(_tmm->network(), node_num);
}

Entity EntitiesHelper::temperature(NodeNum node_num,
                                   SubmodelId submodel) const {
    return Entity::t(_tmm->network(), node_num, submodel);
}

Entity EntitiesHelper::capacity(NodeNum node_num) const {
    return Entity::c(_tmm->network(), node_num);
}

Entity EntitiesHelper::capacity(NodeNum node_num, SubmodelId submodel) const {
    return Entity::c(_tmm->network(), node_num, submodel);
}

Entity EntitiesHelper::solar_heat(NodeNum node_num) const {
    return Entity::qs(_tmm->network(), node_num);
}

Entity EntitiesHelper::solar_heat(NodeNum node_num, SubmodelId submodel) const {
    return Entity::qs(_tmm->network(), node_num, submodel);
}

Entity EntitiesHelper::albedo_heat(NodeNum node_num) const {
    return Entity::qa(_tmm->network(), node_num);
}

Entity EntitiesHelper::albedo_heat(NodeNum node_num,
                                   SubmodelId submodel) const {
    return Entity::qa(_tmm->network(), node_num, submodel);
}

Entity EntitiesHelper::earth_ir(NodeNum node_num) const {
    return Entity::qe(_tmm->network(), node_num);
}

Entity EntitiesHelper::earth_ir(NodeNum node_num, SubmodelId submodel) const {
    return Entity::qe(_tmm->network(), node_num, submodel);
}

Entity EntitiesHelper::internal_heat(NodeNum node_num) const {
    return Entity::qi(_tmm->network(), node_num);
}

Entity EntitiesHelper::internal_heat(NodeNum node_num,
                                     SubmodelId submodel) const {
    return Entity::qi(_tmm->network(), node_num, submodel);
}

Entity EntitiesHelper::other_heat(NodeNum node_num) const {
    return Entity::qr(_tmm->network(), node_num);
}

Entity EntitiesHelper::other_heat(NodeNum node_num, SubmodelId submodel) const {
    return Entity::qr(_tmm->network(), node_num, submodel);
}

Entity EntitiesHelper::conductive_coupling(NodeNum node_num_1,
                                           NodeNum node_num_2) const {
    return Entity::gl(_tmm->network(), node_num_1, node_num_2);
}

Entity EntitiesHelper::conductive_coupling(NodeNum node_num_1,
                                           NodeNum node_num_2,
                                           SubmodelId submodel_1,
                                           SubmodelId submodel_2) const {
    return Entity::gl(_tmm->network(), node_num_1, node_num_2, submodel_1,
                      submodel_2);
}

Entity EntitiesHelper::radiative_coupling(NodeNum node_num_1,
                                          NodeNum node_num_2) const {
    return Entity::gr(_tmm->network(), node_num_1, node_num_2);
}

Entity EntitiesHelper::radiative_coupling(NodeNum node_num_1,
                                          NodeNum node_num_2,
                                          SubmodelId submodel_1,
                                          SubmodelId submodel_2) const {
    return Entity::gr(_tmm->network(), node_num_1, node_num_2, submodel_1,
                      submodel_2);
}

}  // namespace pycanha
