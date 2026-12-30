#include "pycanha-core/parameters/formulas.hpp"

#include <spdlog/common.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ratio>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formula_derivatives.hpp"
#include "pycanha-core/parameters/formula_kind.hpp"
#include "pycanha-core/parameters/formula_program.hpp"
#include "pycanha-core/parameters/formula_shape.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/thermaldata/timed_table.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/modelstatus.hpp"
#include "pycanha-core/tmm/nodesources.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "pycanha-core/utils/thread_pool.hpp"

namespace pycanha {

void DerivativeParameterRegistry::add_parameter(
    const std::string& parameter_name) {
    if (_parameters == nullptr) {
        throw std::runtime_error(
            "Derivative parameter registry requires parameter storage");
    }
    if (!_parameters->contains(parameter_name)) {
        throw std::invalid_argument("Unknown parameter '" + parameter_name +
                                    "' cannot be added to the derivative set");
    }

    const auto parameter_idx = _parameters->get_idx(parameter_name);
    if (!parameter_idx.has_value()) {
        throw std::invalid_argument("Unknown parameter '" + parameter_name +
                                    "' cannot be added to the derivative set");
    }

    const auto resolved_name = _parameters->get_parameter_name(*parameter_idx);
    if (!resolved_name.has_value()) {
        throw std::invalid_argument("Unknown parameter '" + parameter_name +
                                    "' cannot be added to the derivative set");
    }

    if (contains(*resolved_name)) {
        return;
    }

    _selected.push_back({.parameter = *parameter_idx, .name = *resolved_name});
}

std::vector<std::string> DerivativeParameterRegistry::parameter_names() const {
    std::vector<std::string> names;
    names.reserve(_selected.size());
    std::ranges::transform(
        _selected, std::back_inserter(names), [this](const Selected& entry) {
            return _parameters->get_parameter_name(entry.parameter)
                .value_or(entry.name);
        });
    return names;
}

bool DerivativeParameterRegistry::remove_parameter(
    const std::string& parameter_name) noexcept {
    if (_parameters == nullptr) {
        return false;
    }

    const auto parameter_idx = _parameters->get_idx(parameter_name);
    if (!parameter_idx.has_value()) {
        return false;
    }

    const auto resolved_name = _parameters->get_parameter_name(*parameter_idx);
    if (!resolved_name.has_value()) {
        return false;
    }

    const auto names = parameter_names();
    const auto found = std::ranges::find(names, *resolved_name);
    if (found == names.end()) {
        return false;
    }

    _selected.erase(_selected.begin() + std::distance(names.begin(), found));
    return true;
}

bool DerivativeParameterRegistry::contains(
    const std::string& parameter_name) const noexcept {
    if (_parameters == nullptr) {
        return false;
    }

    const auto parameter_idx = _parameters->get_idx(parameter_name);
    if (!parameter_idx.has_value()) {
        return false;
    }

    const auto resolved_name = _parameters->get_parameter_name(*parameter_idx);
    if (!resolved_name.has_value()) {
        return false;
    }

    const auto names = parameter_names();
    return std::ranges::find(names, *resolved_name) != names.end();
}

namespace {

// Sets a flag for the scope, and clears it when the scope ends, also on an
// exception.
class FlagScope {
  public:
    explicit FlagScope(bool& flag) noexcept : _flag(flag) { _flag = true; }
    ~FlagScope() { _flag = false; }

    FlagScope(const FlagScope&) = delete;
    FlagScope& operator=(const FlagScope&) = delete;
    FlagScope(FlagScope&&) = delete;
    FlagScope& operator=(FlagScope&&) = delete;

  private:
    bool& _flag;
};

// The node attribute a formula of type `type` targets; nullopt for a
// coupling.
[[nodiscard]] std::optional<NodeAttribute> node_attribute_of(
    EntityType type) noexcept {
    switch (type) {
        case EntityType::t:
            return NodeAttribute::T;
        case EntityType::c:
            return NodeAttribute::C;
        case EntityType::qs:
            return NodeAttribute::QS;
        case EntityType::qa:
            return NodeAttribute::QA;
        case EntityType::qe:
            return NodeAttribute::QE;
        case EntityType::qi:
            return NodeAttribute::QI;
        case EntityType::qr:
            return NodeAttribute::QR;
        case EntityType::gl:
        case EntityType::gr:
        case EntityType::gf:
            break;
    }
    return std::nullopt;
}

// The node quantity a formula of type `type` targets; nullopt for a
// coupling.
[[nodiscard]] std::optional<NodeQuantity> node_quantity_of(
    EntityType type) noexcept {
    const auto attribute = node_attribute_of(type);
    if (!attribute.has_value()) {
        return std::nullopt;
    }
    return quantity_of(*attribute);
}

// How a compile marks the target of a formula (see formula_mark).
enum class TargetMark : std::uint8_t { NONE, CONDUCTIVE, RADIATIVE, NODE };

[[nodiscard]] TargetMark target_mark(EntityType type) noexcept {
    switch (type) {
        case EntityType::gl:
            return TargetMark::CONDUCTIVE;
        case EntityType::gr:
            return TargetMark::RADIATIVE;
        case EntityType::gf:
            // Every value written on a one-way coupling looks its formula
            // up, when there is a formula on any: they are few.
            return TargetMark::NONE;
        default:
            return TargetMark::NODE;
    }
}

// Who made the value `target` writes: a stored coupling or a node quantity;
// nullopt for a coupling that is not stored or a node that does not exist, and
// for a one-way coupling, whose values keep no source.
[[nodiscard]] std::optional<Origin> value_source(ThermalNetwork& network,
                                                 const Entity& target) {
    const EntityType type = target.type();
    if (type == EntityType::gf) {
        return std::nullopt;
    }
    if (const auto attribute = node_attribute_of(type); attribute.has_value()) {
        return detail::at_node(
            target.key_1(),
            [&network, &attribute](NodeNum number, auto... submodel) {
                return network.nodes().source(number, *attribute, submodel...);
            });
    }
    return detail::at_pair(
        target.key_1(), target.key_2(), [&network, type](auto... where) {
            return type == EntityType::gl
                       ? network.conductive_couplings().source(where...)
                       : network.radiative_couplings().source(where...);
        });
}

constexpr std::uint32_t dropped = std::numeric_limits<std::uint32_t>::max();
// Shorter runs are evaluated one formula at a time: a block's loops cost
// more than they save on a few formulas. Measured: blocks lose on runs of
// 2, break even at 3 and win from 4.
constexpr std::uint32_t block_run_minimum = 4U;

// The first names of a list, for a log line: "a, b, c and 7 more".
[[nodiscard]] std::string joined_names(std::span<const std::string> names) {
    constexpr std::size_t shown = 5U;
    std::string text;
    for (std::size_t i = 0U; i < std::min(names.size(), shown); ++i) {
        text += (i == 0U ? "" : ", ") + names[i];
    }
    if (names.size() > shown) {
        text += " and " + std::to_string(names.size() - shown) + " more";
    }
    return text;
}

[[nodiscard]] std::uint32_t to_u32(std::size_t value) {
    return static_cast<std::uint32_t>(value);
}

[[nodiscard]] bool is_load(EntityType type) noexcept {
    return type == EntityType::qs || type == EntityType::qa ||
           type == EntityType::qe || type == EntityType::qi ||
           type == EntityType::qr;
}

[[nodiscard]] std::shared_ptr<ThermalNetwork> ensure_network(
    const std::shared_ptr<ThermalNetwork>& network) {
    if (network == nullptr) {
        throw std::runtime_error("Formulas requires a thermal network");
    }
    return network;
}

[[nodiscard]] std::shared_ptr<Parameters> ensure_parameters(
    const std::shared_ptr<Parameters>& parameters) {
    if (parameters == nullptr) {
        throw std::runtime_error("Formulas requires parameters");
    }
    return parameters;
}

// A read that is not the target of a formula.
constexpr std::uint32_t no_formula = std::numeric_limits<std::uint32_t>::max();

// The readers of each formula's target, each named once:
// list[first[j], first[j + 1]) read the target of formula j (j itself
// included when it reads its own target).
struct Readers {
    std::vector<std::uint32_t> first;
    std::vector<std::uint32_t> list;
};

// read_formula[read_first[i], read_first[i + 1]) are the formulas whose
// targets formula i reads (no_formula for any other read).
[[nodiscard]] Readers readers_of(std::span<const std::uint32_t> read_first,
                                 std::span<const std::uint32_t> read_formula) {
    const std::size_t count = read_first.size() - 1U;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> edges;
    for (std::size_t reader = 0U; reader < count; ++reader) {
        for (std::uint32_t read = read_first[reader];
             read < read_first[reader + 1U]; ++read) {
            if (read_formula[read] != no_formula) {
                edges.emplace_back(read_formula[read], to_u32(reader));
            }
        }
    }
    std::ranges::sort(edges);
    const auto repeated = std::ranges::unique(edges);
    edges.erase(repeated.begin(), repeated.end());
    Readers readers;
    readers.first.assign(count + 1U, 0U);
    readers.list.reserve(edges.size());
    for (const auto& [source, reader] : edges) {
        ++readers.first[source + 1U];
        readers.list.push_back(reader);
    }
    std::partial_sum(readers.first.begin(), readers.first.end(),
                     readers.first.begin());
    return readers;
}

// `kept` with every formula that reads the target of a kept one added.
[[nodiscard]] std::vector<std::uint8_t> with_readers(
    std::vector<std::uint8_t> kept, const Readers& readers) {
    std::vector<std::uint32_t> pending;
    for (std::size_t formula = 0U; formula < kept.size(); ++formula) {
        if (kept[formula] != 0U) {
            pending.push_back(to_u32(formula));
        }
    }
    while (!pending.empty()) {
        const std::uint32_t source = pending.back();
        pending.pop_back();
        for (std::uint32_t entry = readers.first[source];
             entry < readers.first[source + 1U]; ++entry) {
            const std::uint32_t reader = readers.list[entry];
            if (kept[reader] == 0U) {
                kept[reader] = 1U;
                pending.push_back(reader);
            }
        }
    }
    return kept;
}

// The kept formulas, each after the kept formulas whose targets it reads,
// otherwise in insertion order. A formula in a loop of reads (its own target
// included), or one that depends on such a loop, is left out.
[[nodiscard]] std::vector<std::uint32_t> dependency_order(
    std::span<const std::uint8_t> kept, const Readers& readers) {
    const std::size_t count = kept.size();
    // Per kept formula: the kept formulas it reads that are not placed yet.
    std::vector<std::uint32_t> waiting(count, 0U);
    for (std::size_t source = 0U; source < count; ++source) {
        if (kept[source] == 0U) {
            continue;
        }
        for (std::uint32_t entry = readers.first[source];
             entry < readers.first[source + 1U]; ++entry) {
            ++waiting[readers.list[entry]];
        }
    }
    std::vector<std::uint32_t> order;
    order.reserve(count);
    for (std::size_t formula = 0U; formula < count; ++formula) {
        if ((kept[formula] != 0U) && (waiting[formula] == 0U)) {
            order.push_back(to_u32(formula));
        }
    }
    for (std::size_t next = 0U; next < order.size(); ++next) {
        const std::uint32_t source = order[next];
        for (std::uint32_t entry = readers.first[source];
             entry < readers.first[source + 1U]; ++entry) {
            const std::uint32_t reader = readers.list[entry];
            if (--waiting[reader] == 0U) {
                order.push_back(reader);
            }
        }
    }
    return order;
}

// Appends `target` to `list` unless it is already its last entry: one
// formula may read the same input under two spellings (GL(1,2) and GL(2,1)).
void append_once(std::vector<Entity>& list, const Entity& target) {
    if (list.empty() || !(list.back() == target)) {
        list.push_back(target);
    }
}

[[nodiscard]] std::string already_exists(const Entity& target) {
    return "A formula for entity '" + target.string_representation() +
           "' already exists";
}

void warn_self_reference(const Entity& target) {
    SPDLOG_LOGGER_WARN(get_logger(),
                       "ExpressionFormula for '{}' references itself on the "
                       "right-hand side",
                       target.string_representation());
}

}  // namespace

// The generated formulas that met an existing formula or were refused: each
// one is logged at DEBUG, and the first few are kept for one summary WARN.
class Formulas::Collisions {
  public:
    void note(const Entity& target, const std::string& what) {
        // get_logger() stays inside the macro: a build with DEBUG compiled
        // away must not leave an unused local behind.
        SPDLOG_LOGGER_DEBUG(get_logger(), "Generated formula for '{}': {}",
                            target.string_representation(), what);
        ++_count;
        if (_count <= listed) {
            _first += _first.empty() ? "" : "; ";
            _first += target.string_representation() + " (" + what + ")";
        }
    }

    [[nodiscard]] bool empty() const noexcept { return _count == 0U; }

    void log(Origin origin, const GenerationReport& report) const {
        if (empty()) {
            SPDLOG_LOGGER_INFO(get_logger(), "Added {} generated formulas ({})",
                               report.added, to_string(origin));
            return;
        }
        SPDLOG_LOGGER_WARN(get_logger(),
                           "Generated formulas ({}): {} added, {} replaced a "
                           "formula, {} dropped for a formula and {} for a "
                           "coupling value of a higher rank, {} refused. "
                           "First: {}",
                           to_string(origin), report.added, report.replaced,
                           report.kept_formula, report.kept_value,
                           report.failed.size(), _first);
    }

  private:
    static constexpr std::size_t listed = 5U;
    std::size_t _count{0U};
    std::string _first;
};

// A template call resolved to its shape, with the values of each slot in
// slot order.
struct Formulas::PreparedTemplate {
    std::shared_ptr<const detail::FormulaShape> shape;
    // Node keys per slot: the slot's own numbers for ROOT, else `keys`.
    std::vector<std::span<const NodeNum>> nodes;
    std::vector<std::vector<NodeKey>> keys;
    std::vector<std::span<const double>> numbers;
    std::size_t count{1U};

    [[nodiscard]] detail::ShapeValues values() const {
        return {.nodes = std::vector<NodeNum>(nodes.size()),
                .numbers = std::vector<double>(numbers.size())};
    }
    // Writes the values of formula `formula` into `values`.
    void gather(std::size_t formula, detail::ShapeValues& values) const {
        std::ranges::transform(
            nodes, values.nodes.begin(),
            [formula](std::span<const NodeNum> slot) { return slot[formula]; });
        std::ranges::transform(
            numbers, values.numbers.begin(),
            [formula](std::span<const double> slot) { return slot[formula]; });
    }
};

std::size_t Formulas::TargetKey::Hash::operator()(
    const TargetKey& key) const noexcept {
    // Both node numbers are 64-bit: the first is spread by a multiplication
    // before the second is mixed in, so no bits of either are dropped.
    std::uint64_t value =
        (static_cast<std::uint64_t>(key.node_1) * 0xC2B2AE3D27D4EB4FULL) ^
        static_cast<std::uint64_t>(key.node_2);
    value ^= (static_cast<std::uint64_t>(std::to_underlying(key.type)) + 1U) *
             0x9E3779B97F4A7C15ULL;
    // A 64-bit finalizer, so nearby node numbers spread over the buckets.
    value ^= value >> 33U;
    value *= 0xFF51AFD7ED558CCDULL;
    value ^= value >> 33U;
    return static_cast<std::size_t>(value);
}

std::size_t Formulas::BatchKey::Hash::operator()(
    const BatchKey& key) const noexcept {
    return std::hash<const void*>{}(key.shape) ^
           (static_cast<std::size_t>(std::to_underlying(key.origin)) << 1U);
}

std::size_t Formulas::Batch::node_count() const noexcept {
    return shape == nullptr ? 0U : shape->text.node_slots;
}

std::size_t Formulas::Batch::number_count() const noexcept {
    return shape == nullptr ? 0U : shape->text.numbers.size();
}

std::span<const NodeNum> Formulas::Batch::nodes_of(std::size_t instance) const {
    const auto count = node_count();
    return std::span(nodes).subspan(instance * count, count);
}

std::span<const double> Formulas::Batch::numbers_of(
    std::size_t instance) const {
    const auto count = number_count();
    return std::span(numbers).subspan(instance * count, count);
}

std::shared_ptr<Formula> Formulas::Range::Iterator::operator*() const {
    return _formulas->make_formula(_formulas->_order[_position]);
}

void Formulas::Range::Iterator::skip_removed() {
    while ((_position < _formulas->_order.size()) &&
           !_formulas->is_alive(_formulas->_order[_position])) {
        ++_position;
    }
}

Formulas::Formulas() : _network(nullptr), _parameters(nullptr) {}

Formulas::Formulas(std::shared_ptr<ThermalNetwork> network,
                   std::shared_ptr<Parameters> parameters)
    : _network(std::move(network)),
      _parameters(std::move(parameters)),
      _parameters_with_derivatives(_parameters) {
    // Marks other formulas may have left say nothing about these.
    forget_all_marks();
}

Formulas::Formulas(CopyKey /*key*/, const Formulas& other,
                   std::shared_ptr<ThermalNetwork> network,
                   std::shared_ptr<Parameters> parameters)
    : _network(std::move(network)),
      _parameters(std::move(parameters)),
      _parameters_with_derivatives(other._parameters_with_derivatives),
      _formulas_version(other._formulas_version + 1U) {
    _parameters_with_derivatives.associate(_parameters);

    // Expression batches are copied with their shapes rebuilt on these
    // parameters; callable batches (one formula each) are left out.
    constexpr auto left_out = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> new_batch(other._batches.size(), left_out);
    std::vector<std::string> callables;
    _batches.reserve(other._batches.size());
    for (std::size_t batch = 0U; batch < other._batches.size(); ++batch) {
        const auto& stored = other._batches[batch];
        // One whose formulas are all removed has nothing to copy, and once
        // packed it has no shape either.
        if (stored.live == 0U) {
            continue;
        }
        if (stored.callable != nullptr) {
            callables.push_back(
                stored.callable->entity().string_representation());
            continue;
        }
        new_batch[batch] = to_u32(_batches.size());
        if (auto* count = rank_count(target_type(stored), stored.origin)) {
            *count += stored.live;
        }
        _batches.push_back(stored);
        _batches.back().shape = adopt_shape(stored.shape, _parameters.get());
    }
    const auto moved = [&new_batch](detail::FormulaRef formula) {
        return detail::FormulaRef{.batch = new_batch[formula.batch],
                                  .instance = formula.instance};
    };
    _order.reserve(other._order.size());
    for (const auto formula : other._order) {
        if (new_batch[formula.batch] != left_out) {
            _order.push_back(moved(formula));
            _removed += is_alive(_order.back()) ? 0U : 1U;
        }
    }
    _positions.reserve(other._positions.size());
    for (const auto& [target, formula] : other._positions) {
        if ((new_batch[formula.batch] != left_out) && other.is_alive(formula)) {
            _positions.emplace(target, moved(formula));
        }
    }
    for (const auto& [key, batch] : other._open) {
        if (new_batch[batch] != left_out) {
            const auto& copied = _batches[new_batch[batch]];
            _open.insert_or_assign(
                BatchKey{.shape = copied.shape.get(), .origin = key.origin},
                new_batch[batch]);
        }
    }
    if (!callables.empty()) {
        SPDLOG_LOGGER_WARN(get_logger(),
                           "copy: {} callable formulas left out (a function "
                           "cannot be copied): {}",
                           callables.size(), joined_names(callables));
    }
    // The network is a copy too: its couplings carry the marks of the
    // copied formulas (and of the callables left out, which only cost a
    // lookup), so the marks stand as they were.
    _marks_set = other._marks_set;
}

void Formulas::associate(std::shared_ptr<ThermalNetwork> network,
                         std::shared_ptr<Parameters> parameters) {
    _network = std::move(network);
    _parameters = std::move(parameters);
    _parameters_with_derivatives.associate(_parameters);
    _shapes.clear();
    _validated.reset();
    _compiled.reset();
    forget_all_marks();
}

Entity Formulas::resolve_entity(std::string_view entity) const {
    const auto associated_network = ensure_network(_network);
    const auto resolved = Entity::from_string(*associated_network, entity);
    if (!resolved.has_value()) {
        throw std::invalid_argument("Unknown formula target '" +
                                    std::string(entity) + "'");
    }

    return *resolved;
}

Entity Formulas::own_entity(const Entity& entity) const {
    if (entity.network() == _network.get()) {
        return entity;
    }
    if (node_key::in_submodel(entity.key_1()) ||
        node_key::in_submodel(entity.key_2())) {
        return resolve_entity(entity.string_representation());
    }
    return Entity::from_keys(*ensure_network(_network), entity.type(),
                             entity.key_1(), entity.key_2());
}

std::optional<Entity> Formulas::try_resolve_entity(
    std::string_view entity) const {
    if (_network == nullptr) {
        return std::nullopt;
    }
    return Entity::from_string(*_network, entity);
}

Formulas::TargetKey Formulas::key_of(const Entity& entity) noexcept {
    return {.node_1 = entity.key_1(),
            .node_2 = entity.key_2(),
            .type = entity.type()};
}

Entity Formulas::target_of(const Batch& batch, std::size_t instance) const {
    if (batch.shape != nullptr) {
        return batch.shape->text.target.resolve(*_network,
                                                batch.nodes_of(instance));
    }
    return batch.callable->entity();
}

Entity Formulas::target_of(detail::FormulaRef formula) const {
    return target_of(_batches[formula.batch], formula.instance);
}

bool Formulas::is_alive(detail::FormulaRef formula) const noexcept {
    return _batches[formula.batch].alive[formula.instance] != 0U;
}

std::shared_ptr<Formula> Formulas::make_formula(
    detail::FormulaRef formula) const {
    const auto& batch = _batches[formula.batch];
    if (batch.callable != nullptr) {
        return batch.callable;
    }
    const auto nodes = batch.nodes_of(formula.instance);
    const auto numbers = batch.numbers_of(formula.instance);
    return std::make_shared<ExpressionFormula>(
        ExpressionFormula::Key{}, target_of(batch, formula.instance),
        batch.shape,
        detail::ShapeValues{.nodes = {nodes.begin(), nodes.end()},
                            .numbers = {numbers.begin(), numbers.end()}},
        _parameters.get(), _network.get(), batch.origin);
}

std::shared_ptr<const detail::FormulaShape> Formulas::shape_for(
    detail::ShapeText text, std::string_view display) {
    auto key = text.key();
    const auto version =
        _parameters == nullptr ? 0U : _parameters->get_structure_version();
    if (const auto found = _shapes.find(key); found != _shapes.end()) {
        auto shape = found->second.lock();
        if ((shape != nullptr) && (shape->parameters == _parameters.get()) &&
            (shape->parameters_version == version)) {
            return shape;
        }
    }
    auto shape = detail::build_shape(std::move(text), _parameters.get(),
                                     _network.get(), display);
    _shapes.insert_or_assign(std::move(key), shape);
    return shape;
}

std::shared_ptr<const detail::FormulaShape> Formulas::adopt_shape(
    const std::shared_ptr<const detail::FormulaShape>& shape,
    const Parameters* named) {
    const auto version =
        _parameters == nullptr ? 0U : _parameters->get_structure_version();
    if ((shape->parameters != _parameters.get()) ||
        (shape->parameters_version != version)) {
        return shape_for(named == nullptr
                             ? shape->text
                             : detail::current_text(*shape, *named),
                         shape->key);
    }
    auto& cached = _shapes[shape->key];
    if (auto existing = cached.lock();
        existing != nullptr && existing->parameters_version == version) {
        return existing;
    }
    cached = shape;
    return shape;
}

std::optional<std::string> Formulas::missing_input(
    const detail::FormulaShape& shape, std::span<const NodeNum> nodes) const {
    for (const auto& pattern : shape.entities) {
        const auto input = pattern.resolve(*_network, nodes);
        if (!input.exists()) {
            return "ExpressionFormula references unknown symbol '" +
                   input.string_representation() + "'";
        }
    }
    return std::nullopt;
}

void Formulas::settle_load_storage(const detail::FormulaShape& shape,
                                   std::span<const NodeNum> nodes) {
    // A load is empty until a value pointer into it is taken; taking one
    // here keeps that allocation out of a later solve.
    const auto settle = [this, nodes](const detail::EntityPattern& pattern) {
        if (!is_load(pattern.type)) {
            return;
        }
        const auto entity = pattern.resolve(*_network, nodes);
        if (entity.exists()) {
            static_cast<void>(entity.get_value_ref());
        }
    };
    settle(shape.text.target);
    std::ranges::for_each(shape.entities, settle);
}

std::uint32_t Formulas::batch_for(
    const std::shared_ptr<const detail::FormulaShape>& shape, Origin origin) {
    const BatchKey key{.shape = shape.get(), .origin = origin};
    if (const auto found = _open.find(key); found != _open.end()) {
        return found->second;
    }
    _batches.push_back(Batch{.shape = shape,
                             .callable = nullptr,
                             .nodes = {},
                             .numbers = {},
                             .alive = {},
                             .positions = {},
                             .live = 0U,
                             .origin = origin});
    const auto batch = to_u32(_batches.size() - 1U);
    _open.emplace(key, batch);
    return batch;
}

void Formulas::append(std::uint32_t batch, const Entity& target,
                      std::span<const NodeNum> nodes,
                      std::span<const double> numbers) {
    const bool edit = program_editable();
    auto& stored = _batches[batch];
    const detail::FormulaRef formula{.batch = batch,
                                     .instance = to_u32(stored.alive.size())};
    place(key_of(target), formula);
    stored.nodes.insert(stored.nodes.end(), nodes.begin(), nodes.end());
    stored.numbers.insert(stored.numbers.end(), numbers.begin(), numbers.end());
    stored.alive.push_back(1U);
    stored.positions.push_back(0U);
    ++stored.live;
    if (auto* count = rank_count(target.type(), stored.origin)) {
        ++*count;
    }
    _order.push_back(formula);
    ++_formulas_version;
    if (edit && edit_append(formula)) {
        keep_program_current();
    } else if (_marks_set) {
        forget_all_marks();
    }
}

void Formulas::append_callable(const std::shared_ptr<CallableFormula>& callable,
                               Origin origin) {
    const auto& target = callable->entity();
    if (has_live(key_of(target))) {
        throw std::invalid_argument(already_exists(target));
    }
    if (is_load(target.type()) && target.exists()) {
        static_cast<void>(target.get_value_ref());
    }
    callable->set_origin(origin);
    const bool edit = program_editable();
    if (auto* count = rank_count(target.type(), origin)) {
        ++*count;
    }
    _batches.push_back(Batch{.shape = nullptr,
                             .callable = callable,
                             .nodes = {},
                             .numbers = {},
                             .alive = {1U},
                             .positions = {0U},
                             .live = 1U,
                             .origin = origin});
    const detail::FormulaRef formula{.batch = to_u32(_batches.size() - 1U),
                                     .instance = 0U};
    place(key_of(target), formula);
    _order.push_back(formula);
    ++_formulas_version;
    if (edit && edit_append(formula)) {
        keep_program_current();
    } else if (_marks_set) {
        forget_all_marks();
    }
}

void Formulas::erase(detail::FormulaRef formula) noexcept {
    const bool edit = program_editable();
    auto& batch = _batches[formula.batch];
    batch.alive[formula.instance] = 0U;
    --batch.live;
    if (auto* count = rank_count(target_type(batch), batch.origin)) {
        --*count;
    }
    ++_removed;
    ++_formulas_version;
    if (!edit) {
        return;
    }
    // Silenced at the next run of the program (see silence_removed): the
    // write that removed it pays for no lookup into the program. Its target
    // keeps its mark, which a value write drops itself and which otherwise
    // only costs one lookup more.
    try {
        _removed_since_run.push_back(formula);
    } catch (const std::exception& exception) {
        // The program stays stale: the next initialize() compiles it.
        log_noexcept(spdlog::level::warn,
                     std::string("A removed formula left the compiled "
                                 "formulas stale: ") +
                         exception.what());
        return;
    }
    keep_program_current();
}

void Formulas::silence_removed() {
    for (const auto formula : _removed_since_run) {
        _program.silence(_batches[formula.batch].positions[formula.instance]);
    }
    _removed_since_run.clear();
}

std::pair<std::shared_ptr<const detail::FormulaShape>, detail::ShapeValues>
Formulas::read_formula(const Entity& entity, const std::string& expression) {
    const auto associated_network = ensure_network(_network);
    const auto parameter_storage = ensure_parameters(_parameters);
    auto formula = detail::templatize(
        entity, expression, parameter_storage.get(), associated_network.get());
    auto shape = shape_for(std::move(formula.text), expression);
    if (auto missing = missing_input(*shape, formula.values.nodes);
        missing.has_value()) {
        throw std::invalid_argument(*missing);
    }
    return {std::move(shape), std::move(formula.values)};
}

void Formulas::insert_user(
    const std::shared_ptr<const detail::FormulaShape>& shape,
    const Entity& target, const detail::ShapeValues& values) {
    if (has_live(key_of(target))) {
        throw std::invalid_argument(already_exists(target));
    }
    if (shape->reads_target) {
        warn_self_reference(target);
    }
    settle_load_storage(*shape, values.nodes);
    append(batch_for(shape, Origin::user), target, values.nodes,
           values.numbers);
}

std::shared_ptr<Formula> Formulas::create_formula(
    const Entity& entity, const std::string& formula_string) {
    const Entity target = own_entity(entity);
    auto [shape, values] = read_formula(target, formula_string);
    return std::make_shared<ExpressionFormula>(
        ExpressionFormula::Key{}, target, std::move(shape), std::move(values),
        _parameters.get(), _network.get(), Origin::user);
}

void Formulas::add_formula(const Entity& entity, double value) {
    static_cast<void>(ensure_network(_network));
    const Entity target = own_entity(entity);
    auto formula = detail::constant_formula(target, value);
    const auto shape = shape_for(std::move(formula.text), "constant");
    insert_user(shape, target, formula.values);
}

void Formulas::add_formula(std::string_view entity, double value) {
    add_formula(resolve_entity(entity), value);
}

void Formulas::add_formula(const Entity& entity,
                           const std::string& formula_string) {
    const Entity target = own_entity(entity);
    if (has_live(key_of(target))) {
        throw std::invalid_argument(already_exists(target));
    }
    const auto [shape, values] = read_formula(target, formula_string);
    insert_user(shape, target, values);
}

void Formulas::add_formula(std::string_view entity,
                           const std::string& formula_string) {
    add_formula(resolve_entity(entity), formula_string);
}

void Formulas::add_callable_formula(const Entity& entity,
                                    CallableFormula::Function function) {
    append_callable(std::make_shared<CallableFormula>(own_entity(entity),
                                                      std::move(function)),
                    Origin::user);
}

void Formulas::add_callable_formula(std::string_view entity,
                                    CallableFormula::Function function) {
    add_callable_formula(resolve_entity(entity), std::move(function));
}

void Formulas::add_formula(const Formula& formula) {
    if (const auto* callable = dynamic_cast<const CallableFormula*>(&formula);
        callable != nullptr) {
        add_callable_formula(callable->entity(), callable->function());
        return;
    }
    const auto& expression = dynamic_cast<const ExpressionFormula&>(formula);
    static_cast<void>(ensure_network(_network));
    // The nodes of a formula name their submodels by the ids of its own
    // model. In another one those may be other submodels: read it as text.
    if (expression.entity().network() != _network.get()) {
        const std::vector<std::string> read =
            expression.parameter_dependencies();
        add_formula(
            expression.entity().string_representation(),
            detail::with_own_constants(expression.expression(), read,
                                       *ensure_parameters(_parameters)));
        return;
    }
    const auto shape = adopt_shape(expression._shape, expression._parameters);
    if (auto missing = missing_input(*shape, expression._values.nodes);
        missing.has_value()) {
        throw std::invalid_argument(*missing);
    }
    insert_user(shape, expression.entity(), expression._values);
}

void Formulas::add_formula(const std::shared_ptr<Formula>& formula) {
    if (formula == nullptr) {
        throw std::invalid_argument("Cannot add a null formula");
    }
    // A callable added by pointer is stored as it is, so the caller keeps
    // the same object; one of another model writes there, and is not.
    if (auto callable = std::dynamic_pointer_cast<CallableFormula>(formula);
        callable != nullptr && callable->entity().network() == _network.get()) {
        append_callable(callable, Origin::user);
        return;
    }
    add_formula(*formula);
}

Formulas::PreparedTemplate Formulas::prepare_template(
    const FormulaTemplate& shape, std::span<const NodeSlot> nodes,
    std::span<const NumberSlot> numbers) {
    static_cast<void>(ensure_network(_network));
    static_cast<void>(ensure_parameters(_parameters));
    auto named = detail::parse_template(shape.target, shape.expression);
    named.text.find_symbols(*_parameters);

    PreparedTemplate prepared;
    std::optional<std::size_t> count;
    const auto take = [&count](const std::string& name, auto values) {
        if (count.has_value() && (*count != values.size())) {
            throw std::invalid_argument(
                "Slot '" + name + "' has " + std::to_string(values.size()) +
                " values, the other slots " + std::to_string(*count));
        }
        count = values.size();
        return values;
    };
    const auto values_of =
        [](const auto& slots,
           const std::string& name) -> decltype(slots.front().values) {
        const auto found = std::ranges::find(
            slots, name, [](const auto& slot) { return slot.name; });
        if (found == slots.end()) {
            throw std::invalid_argument("Template slot '" + name +
                                        "' has no values");
        }
        return found->values;
    };
    // A slot with submodels gives its node keys; a ROOT slot's numbers are
    // its keys already.
    prepared.keys.reserve(named.node_slots.size());
    for (const auto& name : named.node_slots) {
        const auto values = take(name, values_of(nodes, name));
        const auto& slot = *std::ranges::find(
            nodes, name, [](const NodeSlot& node) { return node.name; });
        const auto& submodels = slot.submodels;
        if (submodels.array.empty() && (submodels.scalar == ROOT_SUBMODEL)) {
            prepared.nodes.push_back(values);
            continue;
        }
        if (!submodels.array.empty() &&
            (submodels.array.size() != values.size())) {
            throw std::invalid_argument(
                "Slot '" + name + "' has " + std::to_string(values.size()) +
                " node numbers and " + std::to_string(submodels.array.size()) +
                " submodels");
        }
        auto& keys = prepared.keys.emplace_back(values.size());
        for (std::size_t entry = 0U; entry < values.size(); ++entry) {
            keys[entry] = detail::entity_key(values[entry], submodels[entry]);
        }
        prepared.nodes.emplace_back(keys);
    }
    for (const auto& name : named.number_slots) {
        prepared.numbers.push_back(take(name, values_of(numbers, name)));
    }
    const auto unused = [](const auto& slots, const auto& names) {
        const auto extra =
            std::ranges::find_if(slots, [&names](const auto& slot) {
                return std::ranges::find(names, slot.name) == names.end();
            });
        if (extra != slots.end()) {
            throw std::invalid_argument("Slot '" + extra->name +
                                        "' is not a slot of that kind in the "
                                        "template");
        }
    };
    unused(nodes, named.node_slots);
    unused(numbers, named.number_slots);
    prepared.count = count.value_or(1U);
    prepared.shape = shape_for(std::move(named.text), shape.expression);
    return prepared;
}

void Formulas::add_formulas(const FormulaTemplate& shape,
                            std::span<const NodeSlot> nodes,
                            std::span<const NumberSlot> numbers) {
    const auto prepared = prepare_template(shape, nodes, numbers);
    const auto& pattern = prepared.shape->text.target;
    auto values = prepared.values();

    // Everything is checked before anything is added.
    std::vector<TargetKey> keys;
    keys.reserve(prepared.count);
    for (std::size_t formula = 0U; formula < prepared.count; ++formula) {
        prepared.gather(formula, values);
        const auto target = pattern.resolve(*_network, values.nodes);
        if (has_live(key_of(target))) {
            throw std::invalid_argument(already_exists(target));
        }
        if (auto missing = missing_input(*prepared.shape, values.nodes);
            missing.has_value()) {
            throw std::invalid_argument(*missing);
        }
        keys.push_back(key_of(target));
    }
    std::ranges::sort(keys, {}, [](const TargetKey& key) {
        return std::tuple(key.type, key.node_1, key.node_2);
    });
    if (const auto twice = std::ranges::adjacent_find(keys);
        twice != keys.end()) {
        throw std::invalid_argument("The template gives two formulas for '" +
                                    Entity::from_keys(*_network, twice->type,
                                                      twice->node_1,
                                                      twice->node_2)
                                        .string_representation() +
                                    "'");
    }

    if (prepared.shape->reads_target) {
        warn_self_reference(pattern.resolve(*_network, values.nodes));
    }
    const auto batch = batch_for(prepared.shape, Origin::user);
    _batches[batch].positions.reserve(_batches[batch].positions.size() +
                                      prepared.count);
    for (std::size_t formula = 0U; formula < prepared.count; ++formula) {
        prepared.gather(formula, values);
        settle_load_storage(*prepared.shape, values.nodes);
        append(batch, pattern.resolve(*_network, values.nodes), values.nodes,
               values.numbers);
    }
}

void Formulas::insert_generated(std::uint32_t batch, const Entity& target,
                                std::span<const NodeNum> nodes,
                                std::span<const double> numbers,
                                GenerationReport& report,
                                Collisions& collisions) {
    const auto existing = find_live(key_of(target));
    const auto& shape = *_batches[batch].shape;
    if (auto missing = missing_input(shape, nodes); missing.has_value()) {
        collisions.note(target, *missing);
        report.failed.push_back(
            FailedFormula{.target = target, .message = std::move(*missing)});
        return;
    }
    if (existing == _positions.end()) {
        ++report.added;
    } else {
        ++report.replaced;
        collisions.note(target,
                        "replaces a " +
                            std::string(to_string(
                                _batches[existing->second.batch].origin)) +
                            " formula");
        erase(existing->second);
        _positions.erase(existing);
    }
    settle_load_storage(shape, nodes);
    append(batch, target, nodes, numbers);
}

GenerationReport Formulas::add_generated_formulas(
    Origin origin, std::span<const GeneratedFormula> formulas) {
    if (origin == Origin::user || origin == Origin::none) {
        throw std::invalid_argument(
            "Generated formulas need a generator origin; add user formulas "
            "with add_formula");
    }

    GenerationReport report;
    Collisions collisions;
    for (const auto& generated : formulas) {
        const auto& target = generated.target;
        // Before the expression is read: a dropped one is not read.
        if (outranked(target, origin, report, collisions)) {
            continue;
        }

        std::shared_ptr<const detail::FormulaShape> shape;
        detail::ShapeValues values;
        try {
            std::tie(shape, values) =
                read_formula(target, generated.expression);
        } catch (const std::exception& exception) {
            report.failed.push_back(
                FailedFormula{.target = target, .message = exception.what()});
            collisions.note(target, exception.what());
            continue;
        }
        if (shape->reads_target) {
            warn_self_reference(target);
        }
        insert_generated(batch_for(shape, origin), target, values.nodes,
                         values.numbers, report, collisions);
    }
    collisions.log(origin, report);
    return report;
}

GenerationReport Formulas::add_generated_formulas(
    Origin origin, const FormulaTemplate& shape,
    std::span<const NodeSlot> nodes, std::span<const NumberSlot> numbers) {
    if (origin == Origin::user) {
        throw std::invalid_argument(
            "Generated formulas need a generator origin; add user formulas "
            "with add_formulas");
    }
    const auto prepared = prepare_template(shape, nodes, numbers);
    const auto& pattern = prepared.shape->text.target;
    auto values = prepared.values();
    const auto batch = batch_for(prepared.shape, origin);
    _batches[batch].nodes.reserve(_batches[batch].nodes.size() +
                                  (prepared.count * prepared.nodes.size()));
    _batches[batch].numbers.reserve(_batches[batch].numbers.size() +
                                    (prepared.count * prepared.numbers.size()));
    _batches[batch].positions.reserve(_batches[batch].positions.size() +
                                      prepared.count);

    GenerationReport report;
    Collisions collisions;
    for (std::size_t formula = 0U; formula < prepared.count; ++formula) {
        prepared.gather(formula, values);
        const Entity target = pattern.resolve(*_network, values.nodes);
        if (outranked(target, origin, report, collisions)) {
            continue;
        }
        insert_generated(batch, target, values.nodes, values.numbers, report,
                         collisions);
    }
    if (prepared.shape->reads_target && (prepared.count > 0U)) {
        warn_self_reference(pattern.resolve(*_network, values.nodes));
    }
    collisions.log(origin, report);
    return report;
}

std::size_t Formulas::remove_formulas(Origin origin) {
    // A compiled program is edited: each formula removed writes to a scratch
    // value from now on, and the storage is packed at the next compile.
    const bool edit = program_editable();
    std::size_t removed = 0U;
    for (auto& batch : _batches) {
        if ((batch.origin != origin) || (batch.live == 0U)) {
            continue;
        }
        if (auto* count = rank_count(target_type(batch), origin)) {
            *count -= batch.live;
        }
        for (std::size_t instance = 0U; instance < batch.alive.size();
             ++instance) {
            if (batch.alive[instance] == 0U) {
                continue;
            }
            _positions.erase(key_of(target_of(batch, instance)));
            batch.alive[instance] = 0U;
            if (edit) {
                const auto position = batch.positions[instance];
                mark_target(target_type(batch), _program.target_at(position),
                            /*marked=*/false);
                _program.silence(position);
            }
            ++removed;
        }
        batch.live = 0U;
    }

    if (removed > 0U) {
        _removed += removed;
        ++_formulas_version;
        if (edit) {
            keep_program_current();
        } else {
            compact();
        }
    }
    SPDLOG_LOGGER_DEBUG(get_logger(), "Removed {} formulas of origin {}",
                        removed, to_string(origin));
    return removed;
}

std::optional<std::size_t> Formulas::order_position(
    detail::FormulaRef formula) const noexcept {
    const auto found = std::ranges::find(_order, formula);
    if (found == _order.end()) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(
        std::ranges::distance(_order.begin(), found));
}

bool Formulas::move_formula(const Entity& target, const Entity& before) {
    const auto moved = find_live(key_of(target));
    const auto anchor = find_live(key_of(before));
    if ((moved == _positions.end()) || (anchor == _positions.end())) {
        SPDLOG_LOGGER_INFO(get_logger(),
                           "Formula '{}' not moved before '{}': both need a "
                           "formula",
                           target.string_representation(),
                           before.string_representation());
        return false;
    }
    if (moved->second == anchor->second) {
        return true;
    }
    const auto from = order_position(moved->second);
    const auto to = order_position(anchor->second);
    if (!from.has_value() || !to.has_value()) {
        return false;
    }
    const auto formula = moved->second;
    _order.erase(_order.begin() + static_cast<std::ptrdiff_t>(*from));
    // The anchor moved down one place if the formula was before it.
    const auto at = *to > *from ? *to - 1U : *to;
    _order.insert(_order.begin() + static_cast<std::ptrdiff_t>(at), formula);
    ++_formulas_version;
    return true;
}

bool Formulas::move_formula(std::string_view target, std::string_view before) {
    const auto resolved_target = try_resolve_entity(target);
    const auto resolved_before = try_resolve_entity(before);
    if (!resolved_target.has_value() || !resolved_before.has_value()) {
        SPDLOG_LOGGER_INFO(get_logger(),
                           "Formula '{}' not moved before '{}': unknown "
                           "target",
                           target, before);
        return false;
    }
    return move_formula(*resolved_target, *resolved_before);
}

bool Formulas::move_formula_to_end(const Entity& target) {
    const auto moved = find_live(key_of(target));
    if (moved == _positions.end()) {
        SPDLOG_LOGGER_INFO(get_logger(),
                           "Formula '{}' not moved: it has no formula",
                           target.string_representation());
        return false;
    }
    const auto from = order_position(moved->second);
    if (!from.has_value()) {
        return false;
    }
    const auto formula = moved->second;
    _order.erase(_order.begin() + static_cast<std::ptrdiff_t>(*from));
    _order.push_back(formula);
    ++_formulas_version;
    return true;
}

bool Formulas::move_formula_to_end(std::string_view target) {
    const auto resolved = try_resolve_entity(target);
    if (!resolved.has_value()) {
        SPDLOG_LOGGER_INFO(get_logger(),
                           "Formula '{}' not moved: unknown target", target);
        return false;
    }
    return move_formula_to_end(*resolved);
}

bool Formulas::contains(const Entity& entity) const noexcept {
    return has_live(key_of(entity));
}

bool Formulas::contains(std::string_view entity) const {
    const auto resolved = try_resolve_entity(entity);
    return resolved.has_value() && contains(*resolved);
}

std::shared_ptr<Formula> Formulas::find(const Entity& entity) const {
    const auto position = find_live(key_of(entity));
    if (position == _positions.end()) {
        return nullptr;
    }
    return make_formula(position->second);
}

std::shared_ptr<Formula> Formulas::find(std::string_view entity) const {
    const auto resolved = try_resolve_entity(entity);
    return resolved.has_value() ? find(*resolved) : nullptr;
}

EntityType Formulas::target_type(const Batch& batch) noexcept {
    return batch.shape != nullptr ? batch.shape->text.target.type
                                  : batch.callable->entity().type();
}

std::size_t* Formulas::rank_count(EntityType type, Origin origin) noexcept {
    RankCounts* counts = nullptr;
    NodeFormulaCounts::RankCounts* node_counts = nullptr;
    if (type == EntityType::gl) {
        counts = &_conductive_formulas;
    } else if (type == EntityType::gr) {
        counts = &_radiative_formulas;
    } else if (type == EntityType::gf) {
        counts = &_one_way_formulas;
    } else if (const auto quantity = node_quantity_of(type);
               quantity.has_value() && _node_counts != nullptr) {
        node_counts = _node_counts->of(*quantity);
    }
    if (node_counts != nullptr) {
        switch (rank(origin)) {
            case OriginRank::generated:
                return &node_counts->generated;
            case OriginRank::file:
                return &node_counts->file;
            case OriginRank::user:
                break;
        }
        return nullptr;
    }
    if (counts == nullptr) {
        return nullptr;
    }
    switch (rank(origin)) {
        case OriginRank::generated:
            return &counts->generated;
        case OriginRank::file:
            return &counts->file;
        case OriginRank::user:
            break;
    }
    return nullptr;
}

bool Formulas::outranked(const Entity& target, Origin origin,
                         GenerationReport& report, Collisions& collisions) {
    if (const auto existing = find_live(key_of(target));
        existing != _positions.end()) {
        const Origin held = _batches[existing->second.batch].origin;
        if (rank(held) > rank(origin)) {
            ++report.kept_formula;
            collisions.note(target, "the " + std::string(to_string(held)) +
                                        " formula stays");
            return true;
        }
    }
    if (_network == nullptr) {
        return false;
    }
    if (const auto source = value_source(*_network, target);
        source.has_value() && (rank(*source) > rank(origin))) {
        ++report.kept_value;
        collisions.note(
            target, "the " + std::string(to_string(*source)) + " value stays");
        return true;
    }
    return false;
}

bool Formulas::watches_writes(EntityType type,
                              OriginRank writer) const noexcept {
    const RankCounts* counts = nullptr;
    if (type == EntityType::gl) {
        counts = &_conductive_formulas;
    } else if (type == EntityType::gr) {
        counts = &_radiative_formulas;
    } else if (type == EntityType::gf) {
        counts = &_one_way_formulas;
    } else {
        return false;
    }
    switch (writer) {
        case OriginRank::user:
            return (counts->generated + counts->file) > 0U;
        case OriginRank::file:
            return counts->generated > 0U;
        case OriginRank::generated:
            break;
    }
    return false;
}

Formulas::Release Formulas::remove_formula_below(EntityType type, NodeNum key_1,
                                                 NodeNum key_2,
                                                 OriginRank writer) {
    // A coupling target holds the smaller key first, a one-way coupling's the
    // upstream node's; a node quantity's has one key.
    const bool coupling = (type == EntityType::gl) || (type == EntityType::gr);
    const auto position =
        find_live(TargetKey{.node_1 = coupling ? std::min(key_1, key_2) : key_1,
                            .node_2 = coupling ? std::max(key_1, key_2) : key_2,
                            .type = type});
    if (position == _positions.end()) {
        return Release::none;
    }
    const Origin held = _batches[position->second.batch].origin;
    if (rank(held) >= writer) {
        return Release::kept;
    }
    SPDLOG_LOGGER_DEBUG(get_logger(),
                        "The {} formula of {} is removed: a value of a "
                        "higher rank replaced its target",
                        to_string(held),
                        target_of(position->second).string_representation());
    erase(position->second);
    ++_tombstones;
    _tombstone_keys.push_back(position->first);
    return Release::removed;
}

Formulas::PositionMap::iterator Formulas::find_live(const TargetKey& key) {
    const auto found = _positions.find(key);
    return (found != _positions.end()) && is_alive(found->second)
               ? found
               : _positions.end();
}

Formulas::PositionMap::const_iterator Formulas::find_live(
    const TargetKey& key) const {
    const auto found = _positions.find(key);
    return (found != _positions.end()) && is_alive(found->second)
               ? found
               : _positions.end();
}

void Formulas::place(const TargetKey& key, detail::FormulaRef formula) {
    const auto [entry, added] = _positions.try_emplace(key, formula);
    if (!added) {
        // Only a tombstone can be there: the callers checked for a live
        // formula.
        entry->second = formula;
        --_tombstones;
    }
}

bool Formulas::remove_formula(const Entity& entity) noexcept {
    const auto position = find_live(key_of(entity));
    if (position == _positions.end()) {
        // noexcept function: compose without std::format and use the
        // non-formatting log path (see pycanha::log_noexcept).
        log_noexcept(spdlog::level::info, "Formula '" +
                                              entity.string_representation() +
                                              "' was not present for removal");
        return false;
    }

    erase(position->second);
    _positions.erase(position);
    return true;
}

bool Formulas::remove_formula(std::string_view entity) noexcept {
    // Resolve without throwing (resolve_entity throws on unknown targets):
    // an unresolvable target simply means there is nothing to remove.
    if (_network == nullptr) {
        return false;
    }
    const auto resolved = Entity::from_string(*_network, entity);
    if (!resolved.has_value()) {
        // noexcept function: compose without std::format and use the
        // non-formatting log path (see pycanha::log_noexcept).
        log_noexcept(spdlog::level::info, "Formula target '" +
                                              std::string(entity) +
                                              "' was not present for removal");
        return false;
    }
    return remove_formula(*resolved);
}

void Formulas::pack(std::uint32_t batch, std::vector<std::uint32_t>& moved) {
    auto& stored = _batches[batch];
    const auto node_count = stored.node_count();
    const auto number_count = stored.number_count();
    moved.assign(stored.alive.size(), dropped);
    std::size_t kept = 0U;
    for (std::size_t instance = 0U; instance < stored.alive.size();
         ++instance) {
        if (stored.alive[instance] == 0U) {
            continue;
        }
        moved[instance] = to_u32(kept);
        if (kept != instance) {
            const auto nodes = stored.nodes_of(instance);
            const auto numbers = stored.numbers_of(instance);
            std::ranges::copy(
                nodes, stored.nodes.begin() +
                           static_cast<std::ptrdiff_t>(kept * node_count));
            std::ranges::copy(
                numbers, stored.numbers.begin() +
                             static_cast<std::ptrdiff_t>(kept * number_count));
        }
        ++kept;
    }
    stored.nodes.resize(kept * node_count);
    stored.numbers.resize(kept * number_count);
    stored.alive.assign(kept, 1U);
    stored.positions.assign(kept, 0U);
    stored.live = kept;
    if (kept > 0U) {
        return;
    }
    // Empty: the batch takes no more formulas and frees its storage.
    if (const auto open = _open.find(
            BatchKey{.shape = stored.shape.get(), .origin = stored.origin});
        (open != _open.end()) && (open->second == batch)) {
        _open.erase(open);
    }
    stored = Batch{};
}

std::optional<std::string> Formulas::renumbering_conflict(
    const detail::NodeRenumbering& renumbering) const {
    if (_network == nullptr) {
        return std::nullopt;
    }
    // A message for the first node of `keys` that does not exist and whose
    // key a renumbered node would take.
    const auto first_conflict =
        [&](std::span<const NodeKey> keys,
            detail::FormulaRef formula) -> std::optional<std::string> {
        for (const NodeKey key : keys) {
            if (renumbering.find(key).has_value()) {
                continue;
            }
            if (const auto taker = renumbering.taker(key)) {
                const Nodes& nodes = std::as_const(*_network).nodes();
                return "the formula of " +
                       target_of(formula).string_representation() +
                       " uses node " + detail::node_key_label(&nodes, key) +
                       ", which does not exist, and node " +
                       detail::node_key_label(&nodes, *taker) +
                       " would take its number";
            }
        }
        return std::nullopt;
    };
    for (const auto formula : _order) {
        if (!is_alive(formula)) {
            continue;
        }
        const auto& batch = _batches[formula.batch];
        std::optional<std::string> found;
        if (batch.shape != nullptr) {
            found = first_conflict(batch.nodes_of(formula.instance), formula);
        } else {
            const auto& entity = batch.callable->entity();
            const std::array<NodeKey, 2> keys{entity.key_1(), entity.key_2()};
            found = first_conflict(
                std::span<const NodeKey>(keys).first(
                    detail::entity_ops(entity.type()).node_count),
                formula);
        }
        if (found.has_value()) {
            return found;
        }
    }
    return std::nullopt;
}

void Formulas::renumber_nodes(const detail::NodeRenumbering& renumbering) {
    if (_network == nullptr) {
        return;
    }
    const auto renumbered = [&renumbering](NodeKey key) {
        return renumbering.find(key).value_or(key);
    };
    for (auto& batch : _batches) {
        if (batch.shape != nullptr) {
            std::ranges::transform(batch.nodes, batch.nodes.begin(),
                                   renumbered);
        } else if (batch.callable != nullptr) {
            Formula& formula = *batch.callable;
            const Entity& entity = formula.entity();
            const auto count = detail::entity_ops(entity.type()).node_count;
            formula._entity = Entity::from_keys(
                *_network, entity.type(),
                count >= 1U ? renumbered(entity.key_1()) : entity.key_1(),
                count == 2U ? renumbered(entity.key_2()) : entity.key_2());
        }
    }
    _positions.clear();
    _tombstones = 0U;
    _tombstone_keys.clear();
    for (const auto formula : _order) {
        if (is_alive(formula)) {
            _positions.emplace(key_of(target_of(formula)), formula);
        }
    }
    ++_formulas_version;
}

void Formulas::compact() {
    if (_removed == 0U) {
        return;
    }
    // Before any batch is packed, while the tombstones still name the dead
    // formulas.
    for (const TargetKey& key : _tombstone_keys) {
        if (const auto entry = _positions.find(key);
            (entry != _positions.end()) && !is_alive(entry->second)) {
            _positions.erase(entry);
        }
    }
    _tombstone_keys.clear();
    _tombstones = 0U;

    // A batch more than half removed is packed; the others keep their
    // holes, which cost a byte each, until they are.
    std::vector<std::vector<std::uint32_t>> moved(_batches.size());
    for (std::size_t batch = 0U; batch < _batches.size(); ++batch) {
        const auto& stored = _batches[batch];
        const auto removed = stored.alive.size() - stored.live;
        if (removed > stored.live) {
            pack(to_u32(batch), moved[batch]);
        }
    }

    std::erase_if(_order, [this, &moved](detail::FormulaRef& formula) {
        const auto& remap = moved[formula.batch];
        if (remap.empty()) {
            return !is_alive(formula);
        }
        formula.instance = remap[formula.instance];
        return formula.instance == dropped;
    });
    for (std::size_t batch = 0U; batch < _batches.size(); ++batch) {
        if (moved[batch].empty()) {
            continue;
        }
        for (std::size_t instance = 0U; instance < _batches[batch].live;
             ++instance) {
            _positions.at(key_of(target_of(_batches[batch], instance))) = {
                .batch = to_u32(batch), .instance = to_u32(instance)};
        }
    }
    std::erase_if(_shapes,
                  [](const auto& entry) { return entry.second.expired(); });
    _removed = 0U;
}

FormulaDependencies Formulas::dependencies() const {
    FormulaDependencies dependencies;
    for (const auto formula : _order) {
        const auto& batch = _batches[formula.batch];
        if (!is_alive(formula) || (batch.shape == nullptr)) {
            continue;
        }
        const auto& shape = *batch.shape;
        const auto nodes = batch.nodes_of(formula.instance);
        const auto target = shape.text.target.resolve(*_network, nodes);
        for (std::size_t i = 0U; i < shape.parameter_names.size(); ++i) {
            const auto name =
                _parameters->get_parameter_name(shape.parameter_indices[i]);
            append_once(
                dependencies
                    .parameters[name.value_or(shape.parameter_names[i])],
                target);
        }
        for (const auto& pattern : shape.entities) {
            append_once(
                dependencies.entities[pattern.resolve(*_network, nodes)],
                target);
        }
        for (const auto& name : shape.lowered.tables) {
            append_once(dependencies.tables[name], target);
        }
    }
    return dependencies;
}

namespace {

using EvaluatedTables = std::unordered_map<Index, Parameters::EvaluatedTable>;

// Calls visit(table) for the table that publishes `parameter`, for the one
// that publishes the parameter this is evaluated at, and so on, until it
// returns true. Returns whether it did.
template <typename Visit>
bool visit_tables_behind(const EvaluatedTables& tables, Index parameter,
                         Visit visit) {
    // A table is published after the parameter it is evaluated at, so there
    // are no more steps than tables.
    for (std::size_t step = 0U; step < tables.size(); ++step) {
        const auto found = tables.find(parameter);
        if (found == tables.end()) {
            return false;
        }
        if (visit(found->second)) {
            return true;
        }
        parameter = found->second.argument;
    }
    return false;
}

}  // namespace

bool Formulas::reads_parameter(const std::string& name) const {
    if (_parameters == nullptr) {
        return false;
    }
    const auto index = _parameters->get_idx(name);
    if (!index.has_value()) {
        return false;
    }
    const EvaluatedTables tables = _parameters->evaluated_tables();
    const auto follows = [&index, &tables](const Index parameter) {
        return parameter == *index ||
               visit_tables_behind(tables, parameter,
                                   [&index](const auto& table) {
                                       return table.argument == *index;
                                   });
    };
    return std::ranges::any_of(_batches, [&follows](const auto& batch) {
        return (batch.shape != nullptr) && (batch.live > 0U) &&
               std::ranges::any_of(batch.shape->parameter_indices, follows);
    });
}

namespace {

// The tables of time that a model reads, each line in time of one once: many
// formulas may read it.
class TimedTableReaders {
  public:
    TimedTableReaders(const Parameters& parameters, double start, double end)
        : _parameters(&parameters), _start(start), _end(end) {}

    // A reader of the table `name`: a heat load that follows it, or anything
    // else.
    void add(const std::string& name, const TimedTable::Reading& reading,
             const std::optional<TimedTable::Load>& load) {
        const Table* table = _parameters->find_table(name);
        if (table == nullptr) {
            return;
        }
        const std::tuple key{name, reading.rate, reading.offset};
        auto found = _lines.find(key);
        if (found == _lines.end()) {
            // The others jump at their points, and which side of the jump a
            // step reads there is theirs to say.
            const bool linear = table->lookup_table().interpolation_method() ==
                                InterpolationMethod::Linear;
            Line first{.table = TimedTable(table->lookup_table(), reading,
                                           _start, _end),
                       .loads = {},
                       .loads_alone = linear};
            found = _lines.emplace(key, std::move(first)).first;
        }
        Line& line = found->second;
        if (load.has_value()) {
            line.loads.push_back(*load);
        } else {
            line.loads_alone = false;
        }
    }

    // The tables that change, with their loads when nothing else reads them.
    [[nodiscard]] std::vector<TimedTable> take() {
        std::vector<TimedTable> tables;
        for (auto& [key, line] : _lines) {
            if (line.table.constant()) {
                continue;
            }
            if (line.loads_alone) {
                line.table.set_loads(std::move(line.loads));
            }
            tables.push_back(std::move(line.table));
        }
        return tables;
    }

  private:
    struct Line {
        TimedTable table;
        std::vector<TimedTable::Load> loads;
        bool loads_alone{false};
    };

    const Parameters* _parameters;
    double _start;
    double _end;
    // By name, rate and offset.
    std::map<std::tuple<std::string, double, double>, Line> _lines;
};

// The loads that formulas read: what they do is not known from the load alone.
class LoadsRead {
  public:
    // Those of `batch`; a callable formula may read any.
    template <typename FormulaBatch>
    void add(const FormulaBatch& batch) {
        if (batch.shape == nullptr) {
            _any = true;
            return;
        }
        for (const detail::EntityPattern& entity : batch.shape->entities) {
            if (!is_load(entity.type)) {
                continue;
            }
            for (std::size_t instance = 0U; instance < batch.alive.size();
                 ++instance) {
                if (batch.alive[instance] != 0U) {
                    _loads.emplace(entity.type, entity.node_1.node(
                                                    batch.nodes_of(instance)));
                }
            }
        }
    }

    [[nodiscard]] bool contain(EntityType type, NodeNum node) const {
        return _any || _loads.contains({type, node});
    }

  private:
    std::set<std::pair<EntityType, NodeNum>> _loads;
    bool _any{false};
};

// The formulas of `batch` as readers of the table that `call` names.
template <typename FormulaBatch>
void add_readers(const FormulaBatch& batch, const detail::TimedCall& call,
                 const Parameters& parameters, const LoadsRead& loads_read,
                 TimedTableReaders& readers) {
    const detail::EntityPattern& target = batch.shape->text.target;
    std::optional<detail::TimedLine> line;
    bool found = false;
    for (std::size_t instance = 0U; instance < batch.alive.size(); ++instance) {
        if (batch.alive[instance] == 0U) {
            continue;
        }
        // One stands for all, unless each has numbers of its own there.
        if (!found || call.own_numbers) {
            line = detail::line_in_time(*batch.shape, call,
                                        batch.numbers_of(instance), parameters);
            found = true;
        }
        if (!line.has_value()) {
            continue;
        }
        std::optional<TimedTable::Load> load;
        if (line->factor.has_value() && is_load(target.type)) {
            const NodeNum node = target.node_1.node(batch.nodes_of(instance));
            if (!loads_read.contain(target.type, node)) {
                load = {.node = node, .factor = *line->factor};
            }
        }
        readers.add(call.table, {.rate = line->rate, .offset = line->offset},
                    load);
    }
}

}  // namespace

std::vector<TimedTable> Formulas::timed_tables(double start, double end) const {
    if (_parameters == nullptr) {
        return {};
    }
    TimedTableReaders readers(*_parameters, start, end);
    for (const std::string& name : _parameters->table_names()) {
        if (_parameters->table(name).evaluated_at() == "time") {
            readers.add(name, {}, std::nullopt);
        }
    }
    if (!active) {
        return readers.take();
    }
    LoadsRead loads_read;
    for (const Batch& batch : _batches) {
        if (batch.live > 0U) {
            loads_read.add(batch);
        }
    }
    for (const Batch& batch : _batches) {
        if (batch.shape == nullptr || batch.live == 0U) {
            continue;
        }
        for (const auto& call : detail::timed_calls(*batch.shape)) {
            add_readers(batch, call, *_parameters, loads_read, readers);
        }
    }
    return readers.take();
}

namespace {

[[nodiscard]] bool reads_temperature(const detail::FormulaShape& shape) {
    return std::ranges::any_of(shape.entities,
                               [](const detail::EntityPattern& entity) {
                                   return entity.type == EntityType::t;
                               });
}

}  // namespace

bool Formulas::may_follow_temperatures() const {
    return active && std::ranges::any_of(_batches, [](const Batch& batch) {
               return batch.live > 0U && (batch.shape == nullptr ||
                                          reads_temperature(*batch.shape));
           });
}

std::pair<std::size_t, std::optional<Entity>> Formulas::temperature_formulas_on(
    std::span<const EntityType> types) const {
    std::pair<std::size_t, std::optional<Entity>> found{0U, std::nullopt};
    if (!active) {
        return found;
    }
    for (const Batch& stored : _batches) {
        if ((stored.shape == nullptr) || (stored.live == 0U) ||
            (std::ranges::find(types, stored.shape->text.target.type) ==
             types.end()) ||
            !reads_temperature(*stored.shape)) {
            continue;
        }
        found.first += stored.live;
        if (!found.second.has_value()) {
            const auto alive =
                std::ranges::find(stored.alive, std::uint8_t{1U});
            found.second = target_of(
                stored, static_cast<std::size_t>(alive - stored.alive.begin()));
        }
    }
    return found;
}

void Formulas::settle_network_storage() {
    if (_network == nullptr) {
        return;
    }
    // Size the coupling matrices to the nodes and compress them before any
    // value pointer is taken: after that, their values only move when a
    // structure version changes, which makes the compiled state stale.
    _network->synchronize_structure();
    _network->conductive_matrices().compress();
    _network->radiative_matrices().compress();
    _network->one_way_couplings().compress();
}

ModelStatus Formulas::current_status() const noexcept {
    ModelStatus status;
    status.formulas = _formulas_version;
    if (_parameters != nullptr) {
        status.parameters = _parameters->get_structure_version();
    }
    if (_network != nullptr) {
        status.structure = _network->structure_versions();
    }
    return status;
}

std::optional<std::string> Formulas::problem(detail::FormulaRef formula) const {
    const auto& batch = _batches[formula.batch];
    const auto target = target_of(batch, formula.instance);
    if (!target.exists()) {
        return "its target does not exist";
    }
    if (!target.writable()) {
        return "its target cannot be written";
    }
    if (batch.shape == nullptr) {
        return std::nullopt;
    }
    const auto& shape = *batch.shape;
    for (std::size_t input = 0U; input < shape.parameter_indices.size();
         ++input) {
        if (detail::ParameterAccess::value(
                *_parameters, shape.parameter_indices[input]) == nullptr) {
            return "it reads '" + shape.parameter_names[input] +
                   "', which does not exist";
        }
    }
    const auto nodes = batch.nodes_of(formula.instance);
    for (const auto& pattern : shape.entities) {
        const auto input = pattern.resolve(*_network, nodes);
        if (!input.exists()) {
            return "it reads '" + input.string_representation() +
                   "', which does not exist";
        }
    }
    const auto absent = std::ranges::find_if(
        shape.lowered.tables,
        [this](const auto& name) { return !_parameters->has_table(name); });
    if (absent != shape.lowered.tables.end()) {
        return "it calls table '" + *absent + "', which does not exist";
    }
    return std::nullopt;
}

void Formulas::validate_for_execution() {
    static_cast<void>(ensure_parameters(_parameters));
    settle_network_storage();
    if (is_validation_current()) {
        return;
    }
    compact();

    // Every broken formula is counted, so one error covers them all.
    constexpr std::size_t listed_formulas = 5U;
    std::size_t broken = 0U;
    std::string listing;
    for (const auto formula : _order) {
        const auto reason = problem(formula);
        if (!reason.has_value()) {
            continue;
        }
        ++broken;
        if (broken <= listed_formulas) {
            listing += "\n  " + target_of(formula).string_representation() +
                       ": " + *reason;
        }
    }
    if (broken > 0U) {
        throw std::runtime_error(std::to_string(broken) + " of " +
                                 std::to_string(_order.size()) +
                                 " formulas cannot run; remove or fix them. "
                                 "First:" +
                                 listing);
    }

    _validated = current_status();
    _compiled.reset();
}

void Formulas::compile_formulas() {
    validate_for_execution();
    if (is_compiled_current() && !_edited) {
        return;
    }

    // An edited program still holds the removed formulas.
    _removed_since_run.clear();
    compact();
    build_program();
    _compiled = current_status();
    _edited = false;
    _append_warned = false;
}

bool Formulas::program_editable() const noexcept {
    return !_running && is_compiled_current();
}

void Formulas::keep_program_current() noexcept {
    if (_validated.has_value()) {
        _validated->formulas = _formulas_version;
    }
    if (_compiled.has_value()) {
        _compiled->formulas = _formulas_version;
    }
    _edited = true;
}

bool Formulas::edit_append(detail::FormulaRef formula) {
    if (problem(formula).has_value()) {
        return false;
    }
    const std::array<detail::FormulaRef, 1> added{formula};
    const auto pointers = collect_pointers(added);
    auto& batch = _batches[formula.batch];
    const auto position = to_u32(_program.size());
    if (batch.shape == nullptr) {
        _program.append_callable(*batch.callable, formula,
                                 pointers.targets.front());
    } else {
        const auto& shape = *batch.shape;
        const double* time = _parameters->time_ptr();
        std::vector<detail::TableView> tables;
        std::ranges::transform(shape.lowered.tables, std::back_inserter(tables),
                               [this, time](const std::string& name) {
                                   return _parameters->table(name).view(time);
                               });
        _program.append_formula(&shape, shape.lowered,
                                to_u32(shape.inputs.size()), tables, formula,
                                pointers.targets.front(), pointers.inputs,
                                batch.numbers_of(formula.instance));
    }
    batch.positions[formula.instance] = position;
    // Only a value write of a higher rank removes a formula: the user's
    // need no mark.
    if (rank(batch.origin) != OriginRank::user) {
        mark_target(target_type(batch), pointers.targets.front(),
                    /*marked=*/true);
    }
    if (!_append_warned) {
        warn_first_append(formula);
    }
    return true;
}

void Formulas::warn_first_append(detail::FormulaRef formula) {
    _append_warned = true;
    SPDLOG_LOGGER_WARN(
        get_logger(),
        "The formula of {} was added after the formulas were compiled (a "
        "solver's initialize() compiles them): it and every formula added "
        "after it run one at a time, slower than compiled ones, until the "
        "next initialize(). Add formulas before initialize() (one warning "
        "per compile)",
        target_of(formula).string_representation());
}

void Formulas::mark_target(EntityType type, const double* value, bool marked) {
    if (_network == nullptr) {
        return;
    }
    if (type == EntityType::gl) {
        _network->conductive_matrices().set_formula_mark(value, marked);
    } else if (type == EntityType::gr) {
        _network->radiative_matrices().set_formula_mark(value, marked);
    } else if (const auto quantity = node_quantity_of(type);
               quantity.has_value()) {
        _network->nodes().set_formula_mark(*quantity, value, marked);
    }
}

void Formulas::forget_all_marks() noexcept {
    _marks_set = false;
    if (_network == nullptr) {
        return;
    }
    // Through the read-only access, which leaves the coupling blocks as they
    // are: the writable one sizes every block to the nodes, and an empty
    // block of a model with 1e7 nodes would allocate 40 MB.
    const ThermalNetwork& read_only = *_network;
    read_only.conductive_matrices().forget_formula_marks();
    read_only.radiative_matrices().forget_formula_marks();
    _network->nodes().forget_formula_marks();
}

detail::FormulaPointers Formulas::collect_pointers(
    std::span<const detail::FormulaRef> formulas) const {
    const std::size_t count = formulas.size();
    detail::FormulaPointers pointers;
    pointers.targets.resize(count, nullptr);
    pointers.first_input.resize(count + 1U, 0U);
    pointers.first_callable = count;
    for (std::size_t index = 0U; index < count; ++index) {
        const auto formula = formulas[index];
        const auto& batch = _batches[formula.batch];
        pointers.targets[index] =
            target_of(batch, formula.instance).get_value_ref();
        pointers.first_input[index] = pointers.inputs.size();
        if (batch.shape == nullptr) {
            pointers.first_callable = std::min(pointers.first_callable, index);
            continue;
        }
        const auto& shape = *batch.shape;
        const auto nodes = batch.nodes_of(formula.instance);
        for (const auto& input : shape.inputs) {
            if (input.kind == detail::ShapeInput::Kind::Parameter) {
                pointers.inputs.push_back(detail::ParameterAccess::value(
                    *_parameters, shape.parameter_indices[input.index]));
                continue;
            }
            auto* value = shape.entities[input.index]
                              .resolve(*_network, nodes)
                              .get_value_ref();
            pointers.inputs.push_back(value);
            pointers.entity_reads.emplace_back(value, index);
        }
    }
    pointers.first_input[count] = pointers.inputs.size();
    return pointers;
}

void Formulas::build_program() {
    const auto pointers = collect_pointers(_order);
    auto execution = detail::execution_order(pointers);
    auto& order = execution.order;

    // One id per shape, so the independent formulas can be grouped by it.
    std::unordered_map<const detail::FormulaShape*, std::uint32_t> ids;
    std::vector<std::uint32_t> shape_ids(_batches.size(), 0U);
    // How each batch's targets are marked as its formulas join the program:
    // only a value write of a higher rank removes a formula, so the user's
    // need no mark.
    std::vector<TargetMark> marks(_batches.size(), TargetMark::NONE);
    std::size_t total_numbers = 0U;
    for (std::size_t batch = 0U; batch < _batches.size(); ++batch) {
        const auto& stored = _batches[batch];
        shape_ids[batch] =
            ids.try_emplace(stored.shape.get(), to_u32(ids.size()))
                .first->second;
        total_numbers += stored.numbers.size();
        if ((_network != nullptr) &&
            (rank(stored.origin) != OriginRank::user)) {
            marks[batch] = target_mark(target_type(stored));
        }
    }
    CouplingMatrices::FormulaMarker conductive;
    CouplingMatrices::FormulaMarker radiative;
    if (_network != nullptr) {
        conductive = _network->conductive_matrices().formula_marker();
        radiative = _network->radiative_matrices().formula_marker();
    }
    const auto mark = [&](detail::FormulaRef formula, const double* target) {
        switch (marks[formula.batch]) {
            case TargetMark::CONDUCTIVE:
                conductive.mark(target);
                return;
            case TargetMark::RADIATIVE:
                radiative.mark(target);
                return;
            case TargetMark::NODE:
                mark_target(target_type(_batches[formula.batch]), target,
                            /*marked=*/true);
                return;
            case TargetMark::NONE:
                return;
        }
    };
    const auto shape_of = [&](std::size_t index) {
        return shape_ids[_order[index].batch];
    };

    // Independent formulas may run in any order: grouping them by shape
    // (a stable counting sort) gives one run per shape.
    std::vector<std::size_t> first(ids.size() + 1U, 0U);
    for (std::size_t position = 0U; position < execution.independent;
         ++position) {
        ++first[shape_of(order[position]) + 1U];
    }
    std::partial_sum(first.begin(), first.end(), first.begin());
    std::vector<std::size_t> grouped(execution.independent);
    for (std::size_t position = 0U; position < execution.independent;
         ++position) {
        grouped[first[shape_of(order[position])]++] = order[position];
    }
    std::ranges::copy(grouped, order.begin());

    detail::FormulaProgram program;
    program.reserve(_order.size(), pointers.inputs.size(), total_numbers);
    const double* time = _parameters->time_ptr();
    std::vector<detail::TableView> tables;
    std::size_t begin = 0U;
    while (begin < order.size()) {
        if (begin == execution.independent) {
            program.end_independent();
        }
        const auto formula = _order[order[begin]];
        const auto& batch = _batches[formula.batch];
        if (batch.shape == nullptr) {
            program.add_callable(*batch.callable, formula,
                                 pointers.targets[order[begin]]);
            mark(formula, pointers.targets[order[begin]]);
            ++begin;
            continue;
        }
        // The formulas of one shape that run one after another, without
        // mixing independent formulas with the others.
        const std::size_t limit = begin < execution.independent
                                      ? execution.independent
                                      : order.size();
        std::size_t end = begin + 1U;
        while ((end < limit) && (shape_ids[_order[order[end]].batch] ==
                                 shape_ids[formula.batch])) {
            ++end;
        }
        const auto run = std::span(order).subspan(begin, end - begin);
        const auto& shape = *batch.shape;
        tables.clear();
        std::ranges::transform(shape.lowered.tables, std::back_inserter(tables),
                               [this, time](const std::string& name) {
                                   return _parameters->table(name).view(time);
                               });
        program.open_run(shape.lowered, to_u32(shape.inputs.size()),
                         shared_numbers(run), tables);
        for (const std::size_t index : run) {
            const auto member = _order[index];
            program.add_formula(
                member, pointers.targets[index],
                std::span(pointers.inputs)
                    .subspan(pointers.first_input[index],
                             pointers.first_input[index + 1U] -
                                 pointers.first_input[index]),
                _batches[member.batch].numbers_of(member.instance));
            mark(member, pointers.targets[index]);
        }
        if (shape.kind == FormulaKind::Parameters) {
            // Evaluated again only when what it reads changed.
            std::vector<const std::uint64_t*> changed;
            changed.reserve(shape.parameter_indices.size() +
                            shape.lowered.tables.size());
            std::ranges::transform(shape.parameter_indices,
                                   std::back_inserter(changed),
                                   [this](Index index) {
                                       return detail::ParameterAccess::changed(
                                           *_parameters, index);
                                   });
            std::ranges::transform(shape.lowered.tables,
                                   std::back_inserter(changed),
                                   [this](const std::string& name) {
                                       return detail::ParameterAccess::changed(
                                           _parameters->table(name));
                                   });
            program.watch_run(changed);
        }
        begin = end;
    }
    program.finish();
    _program = std::move(program);
    for (std::size_t position = 0U; position < _program.size(); ++position) {
        const auto formula = _program.formula_at(position);
        _batches[formula.batch].positions[formula.instance] = to_u32(position);
    }
    if (_network != nullptr) {
        // The marks are complete for the network's structure as it is.
        _network->conductive_matrices().complete_formula_marks(
            conductive.any());
        _network->radiative_matrices().complete_formula_marks(radiative.any());
        _network->nodes().complete_formula_marks();
        _marks_set = true;
    }
}

std::vector<std::optional<double>> Formulas::shared_numbers(
    std::span<const std::size_t> run) const {
    const auto first = _order[run.front()];
    const auto numbers = _batches[first.batch].numbers_of(first.instance);
    std::vector<std::optional<double>> shared(numbers.begin(), numbers.end());
    for (const std::size_t index : run.subspan(1U)) {
        const auto formula = _order[index];
        const auto own = _batches[formula.batch].numbers_of(formula.instance);
        for (std::size_t slot = 0U; slot < shared.size(); ++slot) {
            auto& value = shared[slot];
            if (value.has_value() && (*value != own[slot])) {
                value.reset();
            }
        }
    }
    return shared;
}

void Formulas::apply_formulas() {
    if (_parameters == nullptr) {
        if (size() > 0U) {
            throw std::runtime_error("Formulas requires parameters");
        }
        return;
    }

    _parameters->update_evaluated_tables();
    if (!active) {
        return;
    }
    if (!is_compiled_current()) {
        if (_executing) {
            throw solvers::ModelChangedError(
                "The formulas changed during the solve in a way that cannot "
                "be edited in place (a formula moved, or one added whose "
                "target or inputs do not exist); a solve never compiles them: "
                "call initialize() again");
        }
        compile_formulas();
    }
    if (debug_formulas) {
        run_program_logged();
        return;
    }
    run_program();
}

void Formulas::run_program() {
    silence_removed();
    const FlagScope running(_running);
    const int threads = detail::active_threads();
    _program.reserve_workers(static_cast<std::size_t>(threads));
    const auto program = _program.view();
    // Read at each use: a callable formula may set a parameter.
    const std::uint64_t& changes =
        *detail::ParameterAccess::changes(*_parameters);
    const auto runs = _program.runs();
    const std::size_t independent = _program.independent_runs();
    if (independent > 0U) {
        run_group(program, runs.first(independent), _program.plan(0U), changes,
                  threads);
    }
    for (std::size_t index = independent; index < runs.size(); ++index) {
        const auto& run = runs[index];
        // Often a formula or two: straight to the evaluator.
        if (!run.callables && (run.watch == detail::no_watch) &&
            (!run.blocks || (run.count < block_run_minimum))) {
            static_cast<void>(detail::run_formulas(program, run));
            continue;
        }
        // Only a run of several blocks can be shared among threads.
        if (run.callables || !run.blocks ||
            (run.count <= detail::block_formulas)) {
            run_alone(program, run, changes);
        } else {
            run_group(program, runs.subspan(index, 1U), _program.plan(index),
                      changes, threads);
        }
    }
}

void Formulas::call_run(const detail::ProgramView& program,
                        const detail::ProgramRun& run) {
    // Local views: read through `program`, they would be read again after
    // every call, which the compiler cannot see into.
    const auto targets = program.targets.subspan(run.first, run.count);
    const auto callables =
        program.callables.subspan(run.callable_begin, run.count);
    for (std::size_t formula = 0U; formula < targets.size(); ++formula) {
        // A removed callable is not called (see FormulaProgram::silence).
        if (callables[formula] != nullptr) {
            *targets[formula] = callables[formula]->call();
        }
    }
}

void Formulas::run_alone(const detail::ProgramView& program,
                         const detail::ProgramRun& run,
                         const std::uint64_t& changes) {
    if (run.callables) {
        call_run(program, run);
        return;
    }
    const bool watched = run.watch != detail::no_watch;
    if (watched && _program.replay(run, changes)) {
        return;
    }
    if (run.blocks && (run.count >= block_run_minimum)) {
        for (std::size_t begin = 0U; begin < run.count;
             begin += detail::block_formulas) {
            detail::run_block(program, run, begin,
                              std::min<std::size_t>(detail::block_formulas,
                                                    run.count - begin),
                              program.columns.first(program.column_count),
                              program.scratch.first(program.scratch_count));
        }
    } else {
        static_cast<void>(detail::run_formulas(program, run));
    }
    if (watched) {
        _program.record(run, changes);
    }
}

void Formulas::run_group(const detail::ProgramView& program,
                         std::span<const detail::ProgramRun> runs,
                         detail::GroupPlan& plan, const std::uint64_t& changes,
                         int threads) {
    _block_tasks.clear();
    _evaluated_watches.clear();
    for (const auto& run : runs) {
        if (run.callables) {
            call_run(program, run);
            continue;
        }
        if (run.watch != detail::no_watch) {
            if (_program.replay(run, changes)) {
                continue;
            }
            _evaluated_watches.push_back(&run);
        }
        if (run.blocks && (run.count >= block_run_minimum)) {
            for (std::size_t begin = 0U; begin < run.count;
                 begin += detail::block_formulas) {
                _block_tasks.push_back(
                    {.run = &run,
                     .begin = begin,
                     .count = std::min<std::size_t>(detail::block_formulas,
                                                    run.count - begin)});
            }
        } else {
            static_cast<void>(detail::run_formulas(program, run));
        }
    }
    run_block_tasks(program, plan, threads);
    for (const auto* run : _evaluated_watches) {
        _program.record(*run, changes);
    }
}

void Formulas::run_block_tasks(const detail::ProgramView& program,
                               detail::GroupPlan& plan, int threads) {
    const auto run_task = [&program, this](std::size_t index,
                                           std::size_t worker) {
        const auto& task = _block_tasks[index];
        detail::run_block(
            program, *task.run, task.begin, task.count,
            program.columns.subspan(worker * program.column_count,
                                    program.column_count),
            program.scratch.subspan(worker * program.scratch_count,
                                    program.scratch_count));
    };
    const auto serially = [&run_task, this] {
        for (std::size_t index = 0U; index < _block_tasks.size(); ++index) {
            run_task(index, 0U);
        }
    };
    const std::size_t tasks = _block_tasks.size();
    if ((threads < 2) || (tasks < 2U)) {
        serially();
        return;
    }
    if (plan.applies == 0U) {
        // Warms the caches for the timed apply.
        serially();
        plan.applies = 1U;
        return;
    }
    if (plan.applies == 1U) {
        const auto start = std::chrono::steady_clock::now();
        serially();
        const std::chrono::duration<double, std::nano> serial =
            std::chrono::steady_clock::now() - start;
        plan.block_ns = serial.count() / static_cast<double>(tasks);
        plan.applies = 2U;
        return;
    }
    const int count =
        fastest_threads(plan.block_ns * static_cast<double>(tasks), threads);
    if (count > 1) {
        detail::ThreadPool::shared().run(tasks, count, run_task);
    } else {
        serially();
    }
}

int Formulas::fastest_threads(double serial_ns, int threads) {
    // The counts weighed are the powers of two up to `threads` and `threads`
    // itself, each costing the pool's overhead plus its share of the work.
    if (_thread_costs_for != threads) {
        _thread_costs.clear();
        auto& pool = detail::ThreadPool::shared();
        for (int count = 2;; count = std::min(2 * count, threads)) {
            const auto overhead = pool.overhead_ns(count);
            if (!overhead.has_value()) {
                // The pool runs another job: one thread now, and the
                // overheads are fetched again at the next apply.
                _thread_costs_for = 0;
                return 1;
            }
            _thread_costs.push_back(
                {.threads = count, .overhead_ns = *overhead});
            if (count >= threads) {
                break;
            }
        }
        _thread_costs_for = threads;
    }
    // More threads must save at least a fifth of the time.
    int best = 1;
    double best_ns = 0.8 * serial_ns;
    for (const auto& cost : _thread_costs) {
        const double time_ns =
            cost.overhead_ns + (serial_ns / static_cast<double>(cost.threads));
        if (time_ns < best_ns) {
            best = cost.threads;
            best_ns = time_ns;
        }
    }
    return best;
}

void Formulas::run_program_logged() {
    silence_removed();
    const FlagScope running(_running);
    const auto program = _program.view();
    // A removed formula still runs until the next compile, into a scratch
    // value: it is not logged.
    const auto log = [this](std::size_t position) {
        const auto formula = _program.formula_at(position);
        if (!is_alive(formula)) {
            return;
        }
        SPDLOG_LOGGER_INFO(get_logger(), "{} = {}",
                           target_of(formula).string_representation(),
                           _program.value_at(position));
    };
    for (const auto& run : _program.runs()) {
        if (run.callables) {
            for (std::uint32_t formula = 0U; formula < run.count; ++formula) {
                auto* const callable =
                    program.callables[run.callable_begin + formula];
                if (callable != nullptr) {
                    *program.targets[run.first + formula] = callable->call();
                    log(run.first + formula);
                }
            }
            continue;
        }
        // One formula at a time.
        auto single = run;
        single.count = 1U;
        for (std::uint32_t formula = 0U; formula < run.count; ++formula) {
            single.first = run.first + formula;
            single.input_begin = run.input_begin + (formula * run.input_stride);
            single.slot_begin = run.slot_begin + (formula * run.slot_stride);
            static_cast<void>(detail::run_formulas(program, single));
            log(single.first);
        }
    }
}

void Formulas::calculate_derivatives() {
    for (const auto& batch : _batches) {
        if ((batch.shape != nullptr) && (batch.live > 0U) &&
            (batch.shape->kind == FormulaKind::Parameters)) {
            for (std::size_t input = 0U; input < batch.shape->inputs.size();
                 ++input) {
                static_cast<void>(
                    detail::require_derivative(*batch.shape, input));
            }
        }
    }
}

struct Formulas::DerivativeGraph {
    // The live expression formulas in insertion order; a callable formula
    // has no derivatives, so its target is a constant to them.
    std::vector<detail::FormulaRef> formulas;
    std::vector<Entity> targets;
    // Formula i reads reads[read_first[i], read_first[i + 1]), in the order
    // of its shape's entities; read_formula holds, per read, the formula
    // that sets it, or no_formula.
    std::vector<Entity> reads;
    std::vector<std::uint32_t> read_first;
    std::vector<std::uint32_t> read_formula;
    // Formula i reads a selected parameter or a node temperature.
    std::vector<std::uint8_t> seeds;
    // Per input of the result: its formula and that formula's input (LOAD
    // order).
    struct Slot {
        std::uint32_t formula{0U};
        std::uint32_t input{0U};
    };
    std::vector<Slot> slots;
    // The tables evaluated at a parameter, by the parameter they publish.
    std::unordered_map<Index, Parameters::EvaluatedTable> tables;
};

Formulas::DerivativeGraph Formulas::derivative_graph(
    const SelectedParameters& selected) const {
    DerivativeGraph graph;
    std::unordered_map<const double*, std::uint32_t> by_value;
    for (const auto formula : _order) {
        const auto& batch = _batches[formula.batch];
        if (!is_alive(formula) || (batch.shape == nullptr)) {
            continue;
        }
        graph.targets.push_back(target_of(batch, formula.instance));
        by_value.emplace(graph.targets.back().get_value_ref(),
                         to_u32(graph.formulas.size()));
        graph.formulas.push_back(formula);
    }
    graph.tables = _parameters->evaluated_tables();
    const auto follows = [&selected, &graph](const Index parameter) {
        return selected.contains(parameter) ||
               visit_tables_behind(graph.tables, parameter,
                                   [&selected](const auto& table) {
                                       return selected.contains(table.argument);
                                   });
    };
    const std::size_t count = graph.formulas.size();
    graph.read_first.reserve(count + 1U);
    graph.seeds.assign(count, 0U);
    for (std::size_t formula = 0U; formula < count; ++formula) {
        const auto ref = graph.formulas[formula];
        const auto& batch = _batches[ref.batch];
        const auto& shape = *batch.shape;
        const auto nodes = batch.nodes_of(ref.instance);
        graph.read_first.push_back(to_u32(graph.reads.size()));
        bool seed = std::ranges::any_of(shape.parameter_indices, follows);
        for (const auto& pattern : shape.entities) {
            const Entity read = pattern.resolve(*_network, nodes);
            const auto found = by_value.find(read.get_value_ref());
            graph.read_formula.push_back(
                found == by_value.end() ? no_formula : found->second);
            seed = seed || (read.type() == EntityType::t);
            graph.reads.push_back(read);
        }
        graph.seeds[formula] = seed ? 1U : 0U;
    }
    graph.read_first.push_back(to_u32(graph.reads.size()));
    return graph;
}

std::optional<FormulaDerivatives::Input> Formulas::derivative_input(
    const DerivativeGraph& graph, std::uint32_t formula,
    const detail::FormulaShape& shape, std::size_t input,
    const SelectedParameters& selected,
    std::span<const std::uint32_t> position) {
    using Kind = FormulaDerivatives::Input::Kind;
    const auto& where = shape.inputs[input];
    if (where.kind == detail::ShapeInput::Kind::Parameter) {
        const auto found = selected.find(shape.parameter_indices[where.index]);
        if (found == selected.end()) {
            return std::nullopt;
        }
        return FormulaDerivatives::Input{.kind = Kind::PARAMETER,
                                         .index = found->second};
    }
    const std::uint32_t read = graph.read_first[formula] + where.index;
    const std::uint32_t source = graph.read_formula[read];
    // A kept formula is placed before its readers, so it has a position.
    if ((source != no_formula) && (position[source] != no_formula)) {
        return FormulaDerivatives::Input{.kind = Kind::FORMULA,
                                         .index = position[source]};
    }
    const auto& entity = graph.reads[read];
    if (entity.type() == EntityType::t) {
        return FormulaDerivatives::Input{
            .kind = Kind::TEMPERATURE, .index = 0U, .node = entity.key_1()};
    }
    return std::nullopt;
}

bool Formulas::add_derivative_input(const detail::FormulaShape& shape,
                                    std::size_t input,
                                    const FormulaDerivatives::Input& found,
                                    std::uint32_t formula,
                                    DerivativeGraph& graph,
                                    FormulaDerivatives& result) {
    using Kind = FormulaDerivatives::Input::Kind;
    const auto& derivatives = detail::shape_derivatives(shape);
    if (!derivatives.has(input)) {
        // A selected parameter needs its derivative; a temperature left out
        // only loses that part of the sensitivity.
        if (found.kind == Kind::PARAMETER) {
            throw std::runtime_error(derivatives.missing[input]);
        }
        if (result._left_out.count++ == 0U) {
            result._left_out.example = derivatives.missing[input];
        }
        return false;
    }
    result._reads_temperatures =
        result._reads_temperatures || (found.kind == Kind::TEMPERATURE);
    result._inputs.push_back(found);
    graph.slots.push_back({.formula = formula, .input = to_u32(input)});
    return true;
}

void Formulas::add_table_inputs(const detail::FormulaShape& shape,
                                std::size_t input, std::uint32_t formula,
                                const SelectedParameters& selected,
                                DerivativeGraph& graph,
                                FormulaDerivatives& result) const {
    const auto& where = shape.inputs[input];
    if (where.kind != detail::ShapeInput::Kind::Parameter) {
        return;
    }
    std::vector<Parameters::EvaluatedTable> passed;
    static_cast<void>(visit_tables_behind(
        graph.tables, shape.parameter_indices[where.index],
        [&](const Parameters::EvaluatedTable& table) {
            passed.push_back(table);
            const auto found = selected.find(table.argument);
            if (found == selected.end() ||
                !add_derivative_input(
                    shape, input,
                    {.kind = FormulaDerivatives::Input::Kind::PARAMETER,
                     .index = found->second},
                    formula, graph, result)) {
                return false;
            }
            for (const auto& [slope_of, argument] : passed) {
                result._table_slopes.push_back(
                    {.value = result._inputs.size() - 1U,
                     .table = slope_of,
                     .argument = detail::ParameterAccess::value(*_parameters,
                                                                argument)});
            }
            return false;
        }));
}

void Formulas::add_derivative_items(DerivativeGraph& graph,
                                    std::span<const std::uint32_t> order,
                                    const SelectedParameters& selected,
                                    FormulaDerivatives& result) const {
    std::vector<std::uint32_t> position(graph.formulas.size(), no_formula);
    for (std::size_t item = 0U; item < order.size(); ++item) {
        position[order[item]] = to_u32(item);
    }
    for (const std::uint32_t formula : order) {
        const auto& shape = *_batches[graph.formulas[formula].batch].shape;
        const auto first = to_u32(result._inputs.size());
        for (std::size_t input = 0U; input < shape.inputs.size(); ++input) {
            const auto found = derivative_input(graph, formula, shape, input,
                                                selected, position);
            if (found.has_value()) {
                static_cast<void>(add_derivative_input(shape, input, *found,
                                                       formula, graph, result));
            }
            add_table_inputs(shape, input, formula, selected, graph, result);
        }
        result._items.push_back(
            {.target = graph.targets[formula],
             .first = first,
             .count = to_u32(result._inputs.size()) - first});
    }
}

void Formulas::derivative_pointers(const DerivativeGraph& graph,
                                   std::uint32_t formula,
                                   std::vector<const double*>& pointers) const {
    const auto& shape = *_batches[graph.formulas[formula].batch].shape;
    pointers.clear();
    for (const auto& input : shape.inputs) {
        if (input.kind == detail::ShapeInput::Kind::Parameter) {
            pointers.push_back(detail::ParameterAccess::value(
                *_parameters, shape.parameter_indices[input.index]));
            continue;
        }
        pointers.push_back(graph.reads[graph.read_first[formula] + input.index]
                               .get_value_ref());
    }
}

void Formulas::build_derivative_program(const DerivativeGraph& graph,
                                        FormulaDerivatives& result) const {
    // The program writes straight into the values: sized once, never moved.
    result._values.assign(result._inputs.size(), 0.0);
    // One run per shape and input, its slots in the order first met.
    std::map<std::pair<const detail::FormulaShape*, std::uint32_t>,
             std::uint32_t>
        group_of;
    std::vector<std::vector<std::uint32_t>> groups;
    for (std::size_t slot = 0U; slot < graph.slots.size(); ++slot) {
        const auto& where = graph.slots[slot];
        const auto* shape =
            _batches[graph.formulas[where.formula].batch].shape.get();
        const auto [entry, added] =
            group_of.try_emplace({shape, where.input}, to_u32(groups.size()));
        if (added) {
            groups.emplace_back();
        }
        groups[entry->second].push_back(to_u32(slot));
    }

    detail::FormulaProgram program;
    program.reserve(graph.slots.size(), graph.slots.size() * 2U,
                    graph.slots.size());
    const double* time = _parameters->time_ptr();
    std::vector<detail::TableView> tables;
    std::vector<const double*> pointers;
    for (const auto& group : groups) {
        const auto& where = graph.slots[group.front()];
        const auto& batch = _batches[graph.formulas[where.formula].batch];
        const auto& shape = *batch.shape;
        const auto& lowered =
            detail::shape_derivatives(shape).lowered[where.input];
        tables.clear();
        std::ranges::transform(lowered.tables, std::back_inserter(tables),
                               [this, time](const std::string& name) {
                                   return _parameters->table(name).view(time);
                               });
        // No number is folded into the run: every formula keeps its own.
        const std::vector<std::optional<double>> shared(batch.number_count());
        program.open_run(lowered, to_u32(shape.inputs.size()), shared, tables);
        for (const std::uint32_t slot : group) {
            const auto formula = graph.slots[slot].formula;
            const auto ref = graph.formulas[formula];
            derivative_pointers(graph, formula, pointers);
            program.add_formula(ref, &result._values[slot], pointers,
                                _batches[ref.batch].numbers_of(ref.instance));
        }
    }
    program.finish();
    result._program = std::move(program);
}

FormulaDerivatives Formulas::compile_derivatives(
    std::span<const std::string> parameters) {
    validate_for_execution();
    FormulaDerivatives result;
    result._parameter_names.assign(parameters.begin(), parameters.end());
    SelectedParameters selected;
    for (std::size_t position = 0U; position < parameters.size(); ++position) {
        if (const auto index = _parameters->get_idx(parameters[position]);
            index.has_value()) {
            selected.emplace(*index, to_u32(position));
        }
    }

    DerivativeGraph graph = derivative_graph(selected);
    const Readers readers = readers_of(graph.read_first, graph.read_formula);
    const auto kept = with_readers(graph.seeds, readers);
    const auto order = dependency_order(kept, readers);
    if (order.size() !=
        static_cast<std::size_t>(std::ranges::count(kept, 1U))) {
        std::vector<std::uint8_t> placed(kept.size(), 0U);
        for (const auto formula : order) {
            placed[formula] = 1U;
        }
        std::size_t first = 0U;
        while ((kept[first] == 0U) || (placed[first] != 0U)) {
            ++first;
        }
        throw std::invalid_argument(
            "The derivatives of the formula of " +
            graph.targets[first].string_representation() +
            " have no order: it depends, through the targets it reads, on a "
            "formula that reads its own target, directly or through other "
            "formulas");
    }
    add_derivative_items(graph, order, selected, result);
    build_derivative_program(graph, result);
    return result;
}

void Formulas::lock_parameters_for_execution() {
    auto parameter_storage = ensure_parameters(_parameters);
    if (!is_validation_current()) {
        throw std::runtime_error(
            "Formulas validation is stale; validate before locking "
            "parameters for execution");
    }

    parameter_storage->lock_structure();
    _executing = true;
}

void Formulas::unlock_parameters() noexcept {
    _executing = false;
    if (_parameters == nullptr) {
        return;
    }

    _parameters->unlock_structure();
}

bool Formulas::is_validation_current() const noexcept {
    return (_parameters != nullptr) && _validated.has_value() &&
           (*_validated == current_status());
}

bool Formulas::is_compiled_current() const noexcept {
    return (_parameters != nullptr) && _compiled.has_value() &&
           (*_compiled == current_status());
}

}  // namespace pycanha
