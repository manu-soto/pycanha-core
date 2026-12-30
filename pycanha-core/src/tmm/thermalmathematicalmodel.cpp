#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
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
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/callback_registry.hpp"
#include "pycanha-core/solvers/solver_registry.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/coupling.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/modelstatus.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace pycanha {

namespace {

// The number of decimal digits of |number|, at least 1.
[[nodiscard]] int decimal_digits(NodeNum number) {
    int digits = 1;
    for (NodeNum rest = number < 0 ? -number : number; rest >= 10; rest /= 10) {
        ++digits;
    }
    return digits;
}

using KeyPairs = std::vector<std::pair<NodeKey, NodeKey>>;

// The pairs of both runs sorted by their first key. Each run is usually
// sorted already, and is then merged in one pass.
[[nodiscard]] KeyPairs sorted_pairs(const KeyPairs& first,
                                    const KeyPairs& second) {
    KeyPairs pairs;
    pairs.reserve(first.size() + second.size());
    if (std::ranges::is_sorted(first) && std::ranges::is_sorted(second)) {
        std::ranges::merge(first, second, std::back_inserter(pairs));
        return pairs;
    }
    pairs.insert(pairs.end(), first.begin(), first.end());
    pairs.insert(pairs.end(), second.begin(), second.end());
    std::ranges::sort(pairs);
    return pairs;
}

// Whether the keys strictly increase.
[[nodiscard]] bool strictly_sorted(std::span<const NodeKey> keys) {
    return std::ranges::adjacent_find(keys, std::greater_equal{}) == keys.end();
}

// A key two of `keys` share, if any. The diffusive keys are the first
// `diff_count`; each block is usually sorted, and then not copied.
[[nodiscard]] std::optional<NodeKey> shared_key(std::span<const NodeKey> keys,
                                                std::size_t diff_count) {
    std::array<std::vector<NodeKey>, 2> copies;
    std::array<std::span<const NodeKey>, 2> blocks{keys.first(diff_count),
                                                   keys.subspan(diff_count)};
    for (std::size_t b = 0U; b < blocks.size(); ++b) {
        if (strictly_sorted(blocks.at(b))) {
            continue;
        }
        copies.at(b).assign(blocks.at(b).begin(), blocks.at(b).end());
        std::ranges::sort(copies.at(b));
        const auto repeated = std::ranges::adjacent_find(copies.at(b));
        if (repeated != copies.at(b).end()) {
            return *repeated;
        }
        blocks.at(b) = copies.at(b);
    }
    const auto diffusive = blocks.at(0);
    const auto boundary = blocks.at(1);
    std::size_t d = 0U;
    std::size_t b = 0U;
    while ((d < diffusive.size()) && (b < boundary.size())) {
        if (diffusive[d] < boundary[b]) {
            ++d;
        } else if (boundary[b] < diffusive[d]) {
            ++b;
        } else {
            return diffusive[d];
        }
    }
    return std::nullopt;
}

// The (old, new) pairs of the nodes whose key changes, per block, sorted by
// old key (the blocks are sorted by key). `old_keys` holds both blocks.
[[nodiscard]] std::pair<KeyPairs, KeyPairs> moved_pairs(
    std::span<const NodeKey> old_keys, std::span<const NodeKey> new_keys,
    std::size_t diff_count) {
    std::pair<KeyPairs, KeyPairs> moved;
    for (std::size_t i = 0U; i < old_keys.size(); ++i) {
        if (old_keys[i] != new_keys[i]) {
            (i < diff_count ? moved.first : moved.second)
                .emplace_back(old_keys[i], new_keys[i]);
        }
    }
    return moved;
}

[[nodiscard]] KeyPairs swapped(KeyPairs pairs) {
    for (auto& [first, second] : pairs) {
        std::swap(first, second);
    }
    return pairs;
}

// Both blocks of keys, diffusive first, in one vector.
[[nodiscard]] std::vector<NodeKey> joined(const std::vector<NodeKey>& first,
                                          const std::vector<NodeKey>& second) {
    std::vector<NodeKey> keys;
    keys.reserve(first.size() + second.size());
    keys.insert(keys.end(), first.begin(), first.end());
    keys.insert(keys.end(), second.begin(), second.end());
    return keys;
}

// Writes the flat number of each submodel key of `keys` (offset of its
// submodel + number), or throws std::invalid_argument.
void flatten_keys(const Nodes& nodes, std::span<NodeKey> keys,
                  std::span<const std::optional<NodeNum>> offsets) {
    for (NodeKey& key : keys) {
        const SubmodelId id = node_key::submodel(key);
        const auto& offset = offsets[std::to_underlying(id)];
        if (!offset.has_value()) {
            throw std::invalid_argument("flatten: submodel '" +
                                        nodes.submodel_name(id) +
                                        "' has nodes but no offset");
        }
        const NodeNum number = node_key::number(key);
        if (!is_valid_node_num(*offset) ||
            !is_valid_node_num(*offset + number)) {
            throw std::invalid_argument(
                "flatten: node " + detail::node_key_label(&nodes, key) +
                " would be outside the range of node numbers");
        }
        key = *offset + number;
    }
}

using Runs = std::array<std::pair<std::size_t, std::size_t>, 2>;

// The mapping of the nodes at positions [first, last) of both runs, sorted by
// new key: the runs are merged when each is sorted.
template <typename OldKey>
[[nodiscard]] FlattenMapping mapping_of(std::span<const NodeKey> new_keys,
                                        const Runs& runs,
                                        const OldKey& old_key) {
    const auto run = [&](std::size_t b) {
        return new_keys.subspan(runs.at(b).first,
                                runs.at(b).second - runs.at(b).first);
    };
    FlattenMapping mapping;
    const std::size_t count = run(0).size() + run(1).size();
    mapping.numbers.reserve(count);
    mapping.keys.reserve(count);
    const auto add = [&](std::size_t i) {
        mapping.numbers.push_back(new_keys[i]);
        mapping.keys.push_back(old_key(i));
    };
    if (strictly_sorted(run(0)) && strictly_sorted(run(1))) {
        std::size_t d = runs[0].first;
        std::size_t b = runs[1].first;
        while ((d < runs[0].second) || (b < runs[1].second)) {
            const bool take_d =
                (b == runs[1].second) ||
                ((d < runs[0].second) && (new_keys[d] < new_keys[b]));
            add(take_d ? d++ : b++);
        }
        return mapping;
    }
    std::vector<std::size_t> order;
    order.reserve(count);
    for (const auto& [first, last] : runs) {
        for (std::size_t i = first; i < last; ++i) {
            order.push_back(i);
        }
    }
    std::ranges::sort(order, {},
                      [new_keys](std::size_t i) { return new_keys[i]; });
    std::ranges::for_each(order, add);
    return mapping;
}

// Throws std::invalid_argument for a mapping unflatten cannot use.
void check_mapping(const FlattenMapping& mapping) {
    if (mapping.numbers.size() != mapping.keys.size()) {
        throw std::invalid_argument(
            "unflatten: the mapping has " +
            std::to_string(mapping.numbers.size()) + " numbers but " +
            std::to_string(mapping.keys.size()) + " keys");
    }
    for (std::size_t entry = 0U; entry < mapping.numbers.size(); ++entry) {
        const NodeNum number = mapping.numbers[entry];
        if (!is_valid_node_num(number) ||
            ((entry > 0U) && (number <= mapping.numbers[entry - 1U]))) {
            throw std::invalid_argument(
                "unflatten: the mapping numbers are not valid node numbers "
                "sorted in increasing order");
        }
        if (!node_key::in_submodel(mapping.keys[entry])) {
            throw std::invalid_argument("unflatten: the mapping returns node " +
                                        std::to_string(number) + " to ROOT");
        }
    }
}

// Position of the first key of a submodel in a block (ROOT keys come first).
[[nodiscard]] std::size_t first_submodel_key(
    const std::vector<NodeKey>& block) {
    return static_cast<std::size_t>(
        std::ranges::lower_bound(block, node_key::submodel_base) -
        block.begin());
}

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
      _heaters(std::make_shared<Heaters>()),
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
      _heaters(std::make_shared<Heaters>()),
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

Heaters& ThermalMathematicalModel::heaters() noexcept { return *_heaters; }

const Heaters& ThermalMathematicalModel::heaters() const noexcept {
    return *_heaters;
}

StructureVersions ThermalMathematicalModel::structure_versions()
    const noexcept {
    return _network->structure_versions();
}

ModelStatus ThermalMathematicalModel::status() const noexcept {
    return {.structure = structure_versions(),
            .formulas = _formulas_shptr->structure_version(),
            .parameters = _parameters_shptr->get_structure_version()};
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

OneWayCouplings& ThermalMathematicalModel::one_way_couplings() noexcept {
    return _network->one_way_couplings();
}

const OneWayCouplings& ThermalMathematicalModel::one_way_couplings()
    const noexcept {
    return _network->one_way_couplings();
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

std::shared_ptr<ThermalMathematicalModel> ThermalMathematicalModel::copy(
    const std::optional<std::string>& new_name, bool with_thermal_data) const {
    auto copied_network = _network->copy();
    auto copied_parameters =
        std::make_shared<Parameters>(Parameters::CopyKey{}, *_parameters_shptr);
    auto copied_formulas =
        std::make_shared<Formulas>(Formulas::CopyKey{}, *_formulas_shptr,
                                   copied_network, copied_parameters);
    auto copied_thermal_data =
        with_thermal_data ? std::make_shared<ThermalData>(*_thermal_data_shptr)
                          : std::make_shared<ThermalData>();
    auto model = std::make_shared<ThermalMathematicalModel>(
        new_name.value_or(name + "_copy"), std::move(copied_network),
        std::move(copied_parameters), std::move(copied_formulas),
        std::move(copied_thermal_data));
    model->time = time;
    // The heaters' definitions; their state and totals start again.
    for (const std::string& heater : _heaters->names()) {
        if (const auto* thermostat = _heaters->find_thermostat(heater)) {
            model->_heaters->define(heater, *thermostat);
        } else if (const auto* pid = _heaters->find_pid(heater)) {
            model->_heaters->define(heater, *pid);
        }
    }
    model->_heaters->active = _heaters->active;
    SPDLOG_LOGGER_INFO(get_logger(), "copy: model '{}' copied as '{}'", name,
                       model->name);
    return model;
}

std::pair<std::shared_ptr<ThermalMathematicalModel>, FlattenMapping>
ThermalMathematicalModel::flattened(const std::optional<std::string>& new_name,
                                    bool with_thermal_data) const {
    auto flat = copy(new_name, with_thermal_data);
    auto mapping = flat->flatten();
    return {std::move(flat), std::move(mapping)};
}

std::pair<std::shared_ptr<ThermalMathematicalModel>, FlattenMapping>
ThermalMathematicalModel::flattened(std::span<const SubmodelId> submodels,
                                    std::span<const NodeNum> offsets,
                                    const std::optional<std::string>& new_name,
                                    bool with_thermal_data) const {
    auto flat = copy(new_name, with_thermal_data);
    auto mapping = flat->flatten(submodels, offsets);
    return {std::move(flat), std::move(mapping)};
}

FlattenMapping ThermalMathematicalModel::flatten() {
    const Nodes& stored = nodes();
    NodeNum largest = 0;
    for (const auto* block :
         {&stored._diff_node_keys, &stored._bound_node_keys}) {
        for (const NodeKey key : *block) {
            const NodeNum number = node_key::number(key);
            largest = std::max(largest, number < 0 ? -number : number);
        }
    }
    NodeNum block_size = 1;
    for (int digit = 0; digit < decimal_digits(largest); ++digit) {
        block_size *= 10;
    }
    std::vector<std::optional<NodeNum>> offsets(MAX_SUBMODEL_ID + 1U);
    NodeNum position = 0;
    for (const SubmodelId id : stored.submodel_ids()) {
        if (id == ROOT_SUBMODEL) {
            continue;
        }
        ++position;
        offsets[std::to_underlying(id)] =
            position <= MAX_NODE_NUM / block_size
                ? position * block_size
                : std::numeric_limits<NodeNum>::max();
    }
    return flatten_with(offsets);
}

FlattenMapping ThermalMathematicalModel::flatten(
    std::span<const SubmodelId> submodels, std::span<const NodeNum> offsets) {
    if (submodels.size() != offsets.size()) {
        throw std::invalid_argument(
            "flatten: " + std::to_string(submodels.size()) + " submodels but " +
            std::to_string(offsets.size()) + " offsets");
    }
    std::vector<std::optional<NodeNum>> by_id(MAX_SUBMODEL_ID + 1U);
    for (std::size_t entry = 0U; entry < submodels.size(); ++entry) {
        const SubmodelId id = submodels[entry];
        if (id == ROOT_SUBMODEL) {
            throw std::invalid_argument("flatten: ROOT takes no offset");
        }
        if (!nodes().submodels().contains(id)) {
            throw std::invalid_argument("flatten: unknown submodel id " +
                                        std::to_string(std::to_underlying(id)));
        }
        auto& offset = by_id[std::to_underlying(id)];
        if (offset.has_value()) {
            throw std::invalid_argument("flatten: two offsets for submodel '" +
                                        nodes().submodel_name(id) + "'");
        }
        offset = offsets[entry];
    }
    return flatten_with(by_id);
}

FlattenMapping ThermalMathematicalModel::flatten_with(
    std::span<const std::optional<NodeNum>> offsets) {
    const Nodes& stored = nodes();
    const auto& diffusive = stored._diff_node_keys;
    const auto& boundary = stored._bound_node_keys;
    const std::size_t diff_count = diffusive.size();
    // The submodel nodes of each block are its last ones: [first, last).
    const Runs moved{std::pair{first_submodel_key(diffusive), diff_count},
                     std::pair{diff_count + first_submodel_key(boundary),
                               diff_count + boundary.size()}};
    if ((moved[0].first == moved[0].second) &&
        (moved[1].first == moved[1].second)) {
        SPDLOG_LOGGER_INFO(get_logger(), "flatten: no node of a submodel");
        return {};
    }

    std::vector<NodeKey> new_keys = joined(diffusive, boundary);
    for (const auto& [first, last] : moved) {
        flatten_keys(stored, std::span(new_keys).subspan(first, last - first),
                     offsets);
    }
    const auto old_key = [&](std::size_t i) {
        return i < diff_count ? diffusive[i] : boundary[i - diff_count];
    };
    FlattenMapping mapping = mapping_of(new_keys, moved, old_key);
    const std::size_t count = mapping.numbers.size();

    renumber(new_keys, "flatten");
    SPDLOG_LOGGER_INFO(get_logger(), "flatten: {} nodes moved to ROOT", count);
    return mapping;
}

void ThermalMathematicalModel::unflatten(const FlattenMapping& mapping) {
    check_mapping(mapping);

    const Nodes& stored = nodes();
    const auto& diffusive = stored._diff_node_keys;
    const auto& boundary = stored._bound_node_keys;
    const std::size_t diff_count = diffusive.size();
    std::vector<NodeKey> new_keys = joined(diffusive, boundary);
    std::size_t moved = 0U;
    std::size_t left_in_root = 0U;
    // ROOT keys come first in each block, sorted, as do the numbers.
    const std::array<std::pair<std::size_t, std::size_t>, 2> roots{
        std::pair{std::size_t{0U}, first_submodel_key(diffusive)},
        std::pair{diff_count, diff_count + first_submodel_key(boundary)}};
    for (const auto& [first, last] : roots) {
        std::size_t entry = 0U;
        for (std::size_t i = first; i < last; ++i) {
            const NodeKey key = new_keys[i];
            while ((entry < mapping.numbers.size()) &&
                   (mapping.numbers[entry] < key)) {
                ++entry;
            }
            if (entry == mapping.numbers.size()) {
                break;
            }
            if (mapping.numbers[entry] != key) {
                continue;
            }
            const NodeKey restored = mapping.keys[entry];
            if (stored.submodels().contains(node_key::submodel(restored))) {
                new_keys[i] = restored;
                ++moved;
            } else {
                ++left_in_root;
            }
        }
    }
    if (moved > 0U) {
        renumber(new_keys, "unflatten");
    }
    if (left_in_root > 0U) {
        SPDLOG_LOGGER_WARN(get_logger(),
                           "unflatten: {} nodes stay in ROOT: their "
                           "submodel was removed",
                           left_in_root);
    }
    SPDLOG_LOGGER_INFO(
        get_logger(), "unflatten: {} nodes returned to their submodels", moved);
}

void ThermalMathematicalModel::renumber(std::span<const NodeKey> new_keys,
                                        std::string_view operation) {
    Nodes& stored = nodes();
    const std::size_t diff_count = stored._diff_node_keys.size();
    const auto old_key = [&stored, diff_count](std::size_t i) {
        return i < diff_count ? stored._diff_node_keys[i]
                              : stored._bound_node_keys[i - diff_count];
    };
    if (const auto shared = shared_key(new_keys, diff_count)) {
        std::vector<std::string> owners;
        for (std::size_t i = 0U; (i < new_keys.size()) && (owners.size() < 2U);
             ++i) {
            if (new_keys[i] == *shared) {
                owners.push_back(detail::node_key_label(&stored, old_key(i)));
            }
        }
        throw std::invalid_argument(std::string(operation) + ": nodes " +
                                    owners.front() + " and " + owners.back() +
                                    " would both be node " +
                                    detail::node_key_label(&stored, *shared));
    }

    const bool with_formulas = formulas().size() != 0U;
    detail::NodeRenumbering renumbering;
    if (with_formulas) {
        const std::vector<NodeKey> old_keys =
            joined(stored._diff_node_keys, stored._bound_node_keys);
        const auto [diffusive, boundary] =
            moved_pairs(old_keys, new_keys, diff_count);
        for (const auto& [old_number, new_number] :
             sorted_pairs(diffusive, boundary)) {
            renumbering.old_keys.push_back(old_number);
            renumbering.new_keys.push_back(new_number);
        }
        for (const auto& [new_number, old_number] :
             sorted_pairs(swapped(diffusive), swapped(boundary))) {
            renumbering.taken_keys.push_back(new_number);
            renumbering.taken_from.push_back(old_number);
        }
        if (const auto conflict =
                formulas().renumbering_conflict(renumbering)) {
            throw std::invalid_argument(std::string(operation) + ": " +
                                        *conflict);
        }
    }

    // The direction of a one-way coupling is kept by which of its nodes comes
    // first: one whose nodes change places has to be stored again.
    const auto flows = one_way_couplings().flows();
    const bool turned =
        std::ranges::any_of(flows, [&](const OneWayCouplings::Flow& flow) {
            const std::size_t up = to_sizet(flow.upstream);
            const std::size_t down = to_sizet(flow.downstream);
            return (old_key(up) < old_key(down)) !=
                   (new_keys[up] < new_keys[down]);
        });
    stored.assign_keys(new_keys);
    if (turned) {
        one_way_couplings().store_again(flows, new_keys);
    }
    if (with_formulas) {
        formulas().renumber_nodes(renumbering);
    }
}

BulkReport ThermalMathematicalModel::add_conductive_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge, Origin source) {
    return conductive_couplings().add_couplings(node_nums_1, node_nums_2,
                                                values, merge, source);
}

BulkReport ThermalMathematicalModel::add_radiative_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge, Origin source) {
    return radiative_couplings().add_couplings(node_nums_1, node_nums_2, values,
                                               merge, source);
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
    SubmodelId submodel_2, Origin source) {
    return conductive_couplings().add_couplings(node_nums_1, node_nums_2,
                                                values, merge, submodel_1,
                                                submodel_2, source);
}

BulkReport ThermalMathematicalModel::add_conductive_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge,
    std::span<const SubmodelId> submodels_1,
    std::span<const SubmodelId> submodels_2, Origin source) {
    return conductive_couplings().add_couplings(node_nums_1, node_nums_2,
                                                values, merge, submodels_1,
                                                submodels_2, source);
}

BulkReport ThermalMathematicalModel::add_radiative_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge, SubmodelId submodel_1,
    SubmodelId submodel_2, Origin source) {
    return radiative_couplings().add_couplings(node_nums_1, node_nums_2, values,
                                               merge, submodel_1, submodel_2,
                                               source);
}

BulkReport ThermalMathematicalModel::add_radiative_couplings(
    std::span<const NodeNum> node_nums_1, std::span<const NodeNum> node_nums_2,
    std::span<const double> values, CouplingMerge merge,
    std::span<const SubmodelId> submodels_1,
    std::span<const SubmodelId> submodels_2, Origin source) {
    return radiative_couplings().add_couplings(node_nums_1, node_nums_2, values,
                                               merge, submodels_1, submodels_2,
                                               source);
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

void ThermalMathematicalModel::add_one_way_coupling(Index upstream,
                                                    Index downstream,
                                                    double value) {
    one_way_couplings().add_coupling(upstream, downstream, value);
}

BulkReport ThermalMathematicalModel::add_one_way_couplings(
    std::span<const NodeNum> upstream, std::span<const NodeNum> downstream,
    std::span<const double> values, CouplingMerge merge) {
    return one_way_couplings().add_couplings(upstream, downstream, values,
                                             merge);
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

double ThermalMathematicalModel::stefan_boltzmann() const noexcept {
    return _network->stefan_boltzmann();
}

void ThermalMathematicalModel::set_stefan_boltzmann(double value) {
    _network->set_stefan_boltzmann(value);
}

double ThermalMathematicalModel::flow_one_way(Index upstream,
                                              Index downstream) {
    return network().flow_one_way(upstream, downstream);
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

bool ThermalMathematicalModel::runs_callbacks() const {
    if (!callbacks_active || c_callbacks_active || !python_callbacks_active) {
        return callbacks_active && c_callbacks_active;
    }
    // A ThermalModel always gives the calls of its registry, which may have
    // nothing to run.
    const std::array calls{&python_extern_callback_solver_loop,
                           &python_extern_callback_transient_time_change,
                           &python_extern_callback_transient_after_timestep};
    return std::ranges::any_of(calls, [](const std::function<void()>* call) {
        const auto* registered = call->target<CallbackRegistry::Call>();
        return static_cast<bool>(*call) &&
               (registered == nullptr || registered->runs());
    });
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
    if (python_callbacks_active && python_extern_callback_solver_loop) {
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
    if (python_callbacks_active &&
        python_extern_callback_transient_time_change) {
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
    if (python_callbacks_active &&
        python_extern_callback_transient_after_timestep) {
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
    // After the formulas: a heater overwrites the loads it heats.
    _heaters->update(*this);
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
    _heaters->end_step(*this);
}

void ThermalMathematicalModel::associate_resources() {
    _formulas_shptr->associate(_network, _parameters_shptr);
    _thermal_data_shptr->associate(_network);
    _network->link_formulas(_formulas_shptr);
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

Entity EntitiesHelper::one_way_coupling(NodeNum upstream,
                                        NodeNum downstream) const {
    return _tmm->entity("GF(" + std::to_string(upstream) + "," +
                        std::to_string(downstream) + ")");
}

}  // namespace pycanha
