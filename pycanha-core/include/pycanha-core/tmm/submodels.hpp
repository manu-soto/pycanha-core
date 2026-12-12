/// Submodels: the submodel id, the internal node key and the registry.
/**
 * A submodel lets two nodes share a node number: every node belongs to
 * exactly one submodel, and a node is identified by its (number, submodel)
 * pair. A model always has the fixed submodel ROOT (id 0); the named ones
 * get ids 1..32767. Without a submodel argument, every function of the
 * library means ROOT.
 *
 * Internally a node is identified by one 64-bit key:
 *
 *     key(ROOT, n) = n
 *     key(s, n)    = s * 2^48 + (n + 2^47)    for s >= 1
 *
 * A ROOT key is the node number itself, so a model without submodels stores
 * and compares plain node numbers. The bias keeps the numeric order of n,
 * negative numbers included, so sorting by key gives every ROOT node first
 * and then each submodel in id order, each sorted by number.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"

namespace pycanha {

/// Id of a submodel. A strong type, so a node number and a submodel id
/// cannot be swapped without the compiler noticing.
enum class SubmodelId : std::uint16_t {};

/// The fixed submodel every node without an explicit submodel belongs to.
inline constexpr SubmodelId ROOT_SUBMODEL{0};

/// Largest submodel id.
inline constexpr std::uint16_t MAX_SUBMODEL_ID = 32767;

/// Internal 64-bit node identity (see the file comment).
using NodeKey = std::int64_t;

namespace node_key {

/// Bits of a key that hold the (biased) node number.
inline constexpr unsigned number_bits = 48U;
/// First key of submodel 1 (2^48); every ROOT key is below it.
inline constexpr NodeKey submodel_base = 281'474'976'710'656;
/// Bias (2^47) that maps a valid node number to [1, 2^48).
inline constexpr NodeKey number_bias = 140'737'488'355'328;
static_assert(number_bias == MAX_NODE_NUM + 1);
static_assert(submodel_base == 2 * number_bias);

/// Key of node `number` in `submodel`. The arithmetic is unsigned, so an
/// invalid number wraps instead of overflowing; callers validate first.
[[nodiscard]] constexpr NodeKey make(NodeNum number,
                                     SubmodelId submodel) noexcept {
    const auto id = std::uint64_t{std::to_underlying(submodel)};
    if (id == 0U) {
        return number;
    }
    return static_cast<NodeKey>((id << number_bits) +
                                static_cast<std::uint64_t>(number) +
                                static_cast<std::uint64_t>(number_bias));
}

/// Whether the key belongs to a named submodel (not ROOT).
[[nodiscard]] constexpr bool in_submodel(NodeKey key) noexcept {
    return key >= submodel_base;
}

/// The submodel of a key.
[[nodiscard]] constexpr SubmodelId submodel(NodeKey key) noexcept {
    return in_submodel(key)
               ? static_cast<SubmodelId>(static_cast<std::uint16_t>(
                     static_cast<std::uint64_t>(key) >> number_bits))
               : ROOT_SUBMODEL;
}

/// The node number of a key.
[[nodiscard]] constexpr NodeNum number(NodeKey key) noexcept {
    constexpr auto number_mask = static_cast<std::uint64_t>(submodel_base) - 1U;
    return in_submodel(key)
               ? static_cast<NodeNum>(static_cast<std::uint64_t>(key) &
                                      number_mask) -
                     number_bias
               : key;
}

/// First key of submodel `submodel` (ROOT: the smallest valid number), and
/// one past its last key.
[[nodiscard]] constexpr std::pair<NodeKey, NodeKey> range(
    SubmodelId submodel) noexcept {
    const auto id = static_cast<NodeKey>(std::to_underlying(submodel));
    if (id == 0) {
        return {MIN_NODE_NUM, MAX_NODE_NUM + 1};
    }
    return {id * submodel_base, (id + 1) * submodel_base};
}

}  // namespace node_key

/// The submodels of the entries of a bulk call: @c scalar for every entry
/// when @c array is empty, else one per entry.
struct SubmodelColumn {
    SubmodelId scalar = ROOT_SUBMODEL;
    std::span<const SubmodelId> array;

    [[nodiscard]] constexpr SubmodelId operator[](
        std::size_t entry) const noexcept {
        return array.empty() ? scalar : array[entry];
    }
};

/**
 * @brief Names and ids of the submodels of one model.
 *
 * Names are case-insensitive: they are stored in lower case, must start with
 * a letter and contain only letters, digits and '_'. "root" is reserved for
 * ROOT, which cannot be renamed or removed. Ids are given in creation order,
 * are stable, and are never reused: removing a submodel does not renumber the
 * others.
 */
class SubmodelRegistry {
  public:
    SubmodelRegistry();

    /// Adds a submodel and returns its id. Throws std::invalid_argument for
    /// an invalid or taken name, std::length_error when every id is used.
    SubmodelId add(std::string_view name);

    /// Renames a submodel. Throws std::invalid_argument for ROOT, an unknown
    /// id, or an invalid or taken name.
    void rename(SubmodelId id, std::string_view name);

    /// Forgets a submodel (its nodes are removed by the caller). Throws
    /// std::invalid_argument for ROOT or an unknown id.
    void remove(SubmodelId id);

    /// The id of a submodel name (any case), if it exists. "root" gives ROOT.
    [[nodiscard]] std::optional<SubmodelId> find(std::string_view name) const;

    /// Whether `id` names an existing submodel (ROOT included).
    [[nodiscard]] bool contains(SubmodelId id) const noexcept;

    /// The stored (lower-case) name. Throws std::invalid_argument for an
    /// unknown id.
    [[nodiscard]] const std::string& name(SubmodelId id) const;

    /// The existing submodels, ROOT first, then by id.
    [[nodiscard]] std::vector<SubmodelId> ids() const;

    /// Number of existing submodels, ROOT included.
    [[nodiscard]] std::size_t size() const noexcept {
        return _ids_by_name.size();
    }

    /// One past the largest id ever given: the size a table indexed by id
    /// needs.
    [[nodiscard]] std::size_t id_bound() const noexcept {
        return _names.size();
    }

    /// The lower-case form of `name` if it is a valid submodel name.
    [[nodiscard]] static std::optional<std::string> normalize(
        std::string_view name);

  private:
    // Indexed by id; an empty string marks a removed id.
    std::vector<std::string> _names;
    std::unordered_map<std::string, SubmodelId> _ids_by_name;
};

/**
 * @brief What flattening a model did: for every node it moved to ROOT, the
 * number it got there and the key it had before, sorted by number.
 *
 * ThermalMathematicalModel::unflatten takes it to move those nodes back.
 */
struct FlattenMapping {
    std::vector<NodeNum> numbers;
    std::vector<NodeKey> keys;
};

namespace detail {

/// The nodes a renumbering gives a new key: their old keys, sorted, with the
/// new key of each; and the same pairs sorted by new key.
struct NodeRenumbering {
    std::vector<NodeKey> old_keys;
    std::vector<NodeKey> new_keys;
    std::vector<NodeKey> taken_keys;
    std::vector<NodeKey> taken_from;

    /// The new key of node `key`, if the renumbering moves it.
    [[nodiscard]] std::optional<NodeKey> find(NodeKey key) const {
        const auto found = std::ranges::lower_bound(old_keys, key);
        if ((found == old_keys.end()) || (*found != key)) {
            return std::nullopt;
        }
        return new_keys[static_cast<std::size_t>(found - old_keys.begin())];
    }

    /// The old key of the node that takes key `key`, if one does.
    [[nodiscard]] std::optional<NodeKey> taker(NodeKey key) const {
        const auto found = std::ranges::lower_bound(taken_keys, key);
        if ((found == taken_keys.end()) || (*found != key)) {
            return std::nullopt;
        }
        return taken_from[static_cast<std::size_t>(found - taken_keys.begin())];
    }
};

}  // namespace detail

}  // namespace pycanha
