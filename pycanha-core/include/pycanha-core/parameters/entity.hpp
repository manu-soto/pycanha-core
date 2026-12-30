
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace pycanha {

enum class EntityType : std::uint8_t {
    t,
    c,
    qs,
    qa,
    qe,
    qi,
    qr,
    gl,
    gr,
    gf,
};

namespace detail {

// The nodes of an entity are node keys (see node_key): the number itself for
// a ROOT node.
using GetValueFn = double (*)(ThermalNetwork&, NodeKey, NodeKey);
using GetValueRefFn = double* (*)(ThermalNetwork&, NodeKey, NodeKey);
using SetValueFn = bool (*)(ThermalNetwork&, NodeKey, NodeKey, double);
using ExistsFn = bool (*)(ThermalNetwork&, NodeKey, NodeKey);

struct EntityOps {
    std::string_view token;
    std::uint8_t node_count;
    bool writable;
    GetValueFn get_value;
    GetValueRefFn get_value_ref;
    SetValueFn set_value;
    ExistsFn exists;
    /// The two nodes are kept in the order given (a one-way coupling goes
    /// from the first to the second); otherwise the lower number comes
    /// first.
    bool ordered = false;
};

// A key no node can have: it reads as a ROOT number outside the node number
// range, so every lookup of it finds nothing.
inline constexpr NodeKey unreachable_key = node_key::submodel_base - 1;

// The key an entity stores for node `number` of `submodel`. A number outside
// the node number range never reaches a node: a ROOT one is kept as written
// unless it would read as a submodel key.
[[nodiscard]] constexpr NodeKey entity_key(NodeNum number,
                                           SubmodelId submodel) noexcept {
    if (is_valid_node_num(number)) {
        return node_key::make(number, submodel);
    }
    if ((submodel == ROOT_SUBMODEL) && (number < node_key::submodel_base)) {
        return number;
    }
    return unreachable_key;
}

// Calls `call(number)` for a ROOT key and `call(number, submodel)` for a
// submodel key, so a ROOT entity keeps the ROOT overloads.
template <typename Call>
[[nodiscard]] decltype(auto) at_node(NodeKey key, Call call) {
    if (node_key::in_submodel(key)) {
        return call(node_key::number(key), node_key::submodel(key));
    }
    return call(key);
}

// As at_node for the two nodes of a coupling: the submodel overload when
// either node is in a submodel.
template <typename Call>
[[nodiscard]] decltype(auto) at_pair(NodeKey key_1, NodeKey key_2, Call call) {
    if (node_key::in_submodel(key_1) || node_key::in_submodel(key_2)) {
        return call(node_key::number(key_1), node_key::number(key_2),
                    node_key::submodel(key_1), node_key::submodel(key_2));
    }
    return call(key_1, key_2);
}

[[nodiscard]] inline bool node_exists(ThermalNetwork& network, NodeKey node_1,
                                      NodeKey /*unused*/) {
    return at_node(node_1, [&network](NodeNum number, auto... submodel) {
        return network.nodes()
            .get_idx_from_node_num(number, submodel...)
            .has_value();
    });
}

[[nodiscard]] inline bool conductive_coupling_exists(ThermalNetwork& network,
                                                     NodeKey node_1,
                                                     NodeKey node_2) {
    return at_pair(node_1, node_2, [&network](auto... where) {
        return network.conductive_couplings().get_coupling_value_ref(
                   where...) != nullptr;
    });
}

[[nodiscard]] inline bool radiative_coupling_exists(ThermalNetwork& network,
                                                    NodeKey node_1,
                                                    NodeKey node_2) {
    return at_pair(node_1, node_2, [&network](auto... where) {
        return network.radiative_couplings().get_coupling_value_ref(where...) !=
               nullptr;
    });
}

[[nodiscard]] inline bool one_way_coupling_exists(ThermalNetwork& network,
                                                  NodeNum upstream,
                                                  NodeNum downstream) {
    return network.one_way_couplings().get_coupling_value_ref(
               upstream, downstream) != nullptr;
}

using std::literals::string_view_literals::operator""sv;

constexpr std::array<EntityOps, 10> entity_ops_table{{
    {.token = "T"sv,
     .node_count = 1U,
     .writable = true,
     .get_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(
                 node_1, [&network](NodeNum number, auto... submodel) {
                     return network.nodes().get_T(number, submodel...);
                 });
         },
     .get_value_ref =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(node_1, [&network](NodeNum number,
                                               auto... submodel) {
                 return network.nodes().get_T_value_ref(number, submodel...);
             });
         },
     .set_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/,
            double value) {
             return at_node(
                 node_1, [&network, value](NodeNum number, auto... submodel) {
                     return network.nodes().set_T(number, value, submodel...);
                 });
         },
     .exists = node_exists},
    {.token = "C"sv,
     .node_count = 1U,
     .writable = true,
     .get_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(
                 node_1, [&network](NodeNum number, auto... submodel) {
                     return network.nodes().get_C(number, submodel...);
                 });
         },
     .get_value_ref =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(node_1, [&network](NodeNum number,
                                               auto... submodel) {
                 return network.nodes().get_C_value_ref(number, submodel...);
             });
         },
     .set_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/,
            double value) {
             return at_node(
                 node_1, [&network, value](NodeNum number, auto... submodel) {
                     return network.nodes().set_C(number, value, submodel...);
                 });
         },
     .exists = node_exists},
    {.token = "QS"sv,
     .node_count = 1U,
     .writable = true,
     .get_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(
                 node_1, [&network](NodeNum number, auto... submodel) {
                     return network.nodes().get_qs(number, submodel...);
                 });
         },
     .get_value_ref =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(node_1, [&network](NodeNum number,
                                               auto... submodel) {
                 return network.nodes().get_qs_value_ref(number, submodel...);
             });
         },
     .set_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/,
            double value) {
             return at_node(
                 node_1, [&network, value](NodeNum number, auto... submodel) {
                     return network.nodes().set_qs(number, value, submodel...);
                 });
         },
     .exists = node_exists},
    {.token = "QA"sv,
     .node_count = 1U,
     .writable = true,
     .get_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(
                 node_1, [&network](NodeNum number, auto... submodel) {
                     return network.nodes().get_qa(number, submodel...);
                 });
         },
     .get_value_ref =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(node_1, [&network](NodeNum number,
                                               auto... submodel) {
                 return network.nodes().get_qa_value_ref(number, submodel...);
             });
         },
     .set_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/,
            double value) {
             return at_node(
                 node_1, [&network, value](NodeNum number, auto... submodel) {
                     return network.nodes().set_qa(number, value, submodel...);
                 });
         },
     .exists = node_exists},
    {.token = "QE"sv,
     .node_count = 1U,
     .writable = true,
     .get_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(
                 node_1, [&network](NodeNum number, auto... submodel) {
                     return network.nodes().get_qe(number, submodel...);
                 });
         },
     .get_value_ref =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(node_1, [&network](NodeNum number,
                                               auto... submodel) {
                 return network.nodes().get_qe_value_ref(number, submodel...);
             });
         },
     .set_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/,
            double value) {
             return at_node(
                 node_1, [&network, value](NodeNum number, auto... submodel) {
                     return network.nodes().set_qe(number, value, submodel...);
                 });
         },
     .exists = node_exists},
    {.token = "QI"sv,
     .node_count = 1U,
     .writable = true,
     .get_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(
                 node_1, [&network](NodeNum number, auto... submodel) {
                     return network.nodes().get_qi(number, submodel...);
                 });
         },
     .get_value_ref =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(node_1, [&network](NodeNum number,
                                               auto... submodel) {
                 return network.nodes().get_qi_value_ref(number, submodel...);
             });
         },
     .set_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/,
            double value) {
             return at_node(
                 node_1, [&network, value](NodeNum number, auto... submodel) {
                     return network.nodes().set_qi(number, value, submodel...);
                 });
         },
     .exists = node_exists},
    {.token = "QR"sv,
     .node_count = 1U,
     .writable = true,
     .get_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(
                 node_1, [&network](NodeNum number, auto... submodel) {
                     return network.nodes().get_qr(number, submodel...);
                 });
         },
     .get_value_ref =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/) {
             return at_node(node_1, [&network](NodeNum number,
                                               auto... submodel) {
                 return network.nodes().get_qr_value_ref(number, submodel...);
             });
         },
     .set_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey /*unused*/,
            double value) {
             return at_node(
                 node_1, [&network, value](NodeNum number, auto... submodel) {
                     return network.nodes().set_qr(number, value, submodel...);
                 });
         },
     .exists = node_exists},
    {.token = "GL"sv,
     .node_count = 2U,
     .writable = true,
     .get_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey node_2) {
             return at_pair(node_1, node_2, [&network](auto... where) {
                 return network.conductive_couplings().get_coupling_value(
                     where...);
             });
         },
     .get_value_ref =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey node_2) {
             return at_pair(node_1, node_2, [&network](auto... where) {
                 return network.conductive_couplings().get_coupling_value_ref(
                     where...);
             });
         },
     .set_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey node_2,
            double value) {
             auto& couplings = network.conductive_couplings();
             return at_pair(
                 node_1, node_2,
                 [&couplings, value](NodeNum number_1, NodeNum number_2,
                                     auto... submodels) {
                     if (couplings.get_coupling_value_ref(
                             number_1, number_2, submodels...) == nullptr) {
                         return false;
                     }
                     couplings.set_coupling_value(number_1, number_2, value,
                                                  submodels...);
                     return true;
                 });
         },
     .exists = conductive_coupling_exists},
    {.token = "GR"sv,
     .node_count = 2U,
     .writable = true,
     .get_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey node_2) {
             return at_pair(node_1, node_2, [&network](auto... where) {
                 return network.radiative_couplings().get_coupling_value(
                     where...);
             });
         },
     .get_value_ref =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey node_2) {
             return at_pair(node_1, node_2, [&network](auto... where) {
                 return network.radiative_couplings().get_coupling_value_ref(
                     where...);
             });
         },
     .set_value =
         [](ThermalNetwork& network, NodeKey node_1, NodeKey node_2,
            double value) {
             auto& couplings = network.radiative_couplings();
             return at_pair(
                 node_1, node_2,
                 [&couplings, value](NodeNum number_1, NodeNum number_2,
                                     auto... submodels) {
                     if (couplings.get_coupling_value_ref(
                             number_1, number_2, submodels...) == nullptr) {
                         return false;
                     }
                     couplings.set_coupling_value(number_1, number_2, value,
                                                  submodels...);
                     return true;
                 });
         },
     .exists = radiative_coupling_exists},
    {.token = "GF"sv,
     .node_count = 2U,
     .writable = true,
     .get_value =
         [](ThermalNetwork& network, NodeNum upstream, NodeNum downstream) {
             return network.one_way_couplings().get_coupling_value(upstream,
                                                                   downstream);
         },
     .get_value_ref =
         [](ThermalNetwork& network, NodeNum upstream, NodeNum downstream) {
             return network.one_way_couplings().get_coupling_value_ref(
                 upstream, downstream);
         },
     .set_value =
         [](ThermalNetwork& network, NodeNum upstream, NodeNum downstream,
            double value) {
             if (network.one_way_couplings().get_coupling_value_ref(
                     upstream, downstream) == nullptr) {
                 return false;
             }
             network.one_way_couplings().set_coupling_value(upstream,
                                                            downstream, value);
             return true;
         },
     .exists = one_way_coupling_exists,
     .ordered = true},
}};

[[nodiscard]] constexpr const EntityOps& entity_ops(EntityType type) {
    return entity_ops_table[std::to_underlying(type)];
}

[[nodiscard]] inline std::optional<EntityType> lookup_entity_type(
    std::string_view token) {
    const auto match =
        std::ranges::find(entity_ops_table, token, &EntityOps::token);
    if (match != entity_ops_table.end()) {
        return static_cast<EntityType>(match - entity_ops_table.begin());
    }
    return std::nullopt;
}

[[nodiscard]] inline std::string normalize_entity_text(std::string_view text) {
    std::string normalized;
    normalized.reserve(text.size());

    for (const char ch : text) {
        if (std::isspace(static_cast<unsigned char>(ch)) != 0) {
            continue;
        }

        normalized.push_back(
            static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    }

    return normalized;
}

[[nodiscard]] inline std::optional<NodeNum> parse_node_num(
    std::string_view text) {
    NodeNum value = 0;
    const auto* begin = text.data();
    const auto* end = begin + text.size();
    const auto [ptr, err] = std::from_chars(begin, end, value);
    if (err != std::errc{} || ptr != end) {
        return std::nullopt;
    }
    return value;
}

// The key of a node written "number" (ROOT) or "name:number" (a submodel,
// any case). Nothing for a malformed node or an unknown submodel.
[[nodiscard]] inline std::optional<NodeKey> parse_node_ref(
    const Nodes& nodes, std::string_view text) {
    const auto colon = text.find(':');
    if (colon == std::string_view::npos) {
        const auto number = parse_node_num(text);
        if (!number.has_value()) {
            return std::nullopt;
        }
        return entity_key(*number, ROOT_SUBMODEL);
    }
    const auto submodel = nodes.submodel_id(text.substr(0U, colon));
    const auto number = parse_node_num(text.substr(colon + 1U));
    if (!submodel.has_value() || !number.has_value()) {
        return std::nullopt;
    }
    return entity_key(*number, *submodel);
}

// A node key as text: "12" for ROOT, "panel:12" for a node of submodel
// "panel", "#7:12" for an unknown submodel id 7 (or without `nodes`).
[[nodiscard]] inline std::string node_key_label(const Nodes* nodes,
                                                NodeKey key) {
    if (!node_key::in_submodel(key)) {
        return std::to_string(key);
    }
    const auto number = node_key::number(key);
    const auto submodel = node_key::submodel(key);
    if (nodes != nullptr) {
        return nodes->node_label(number, submodel);
    }
    return "#" + std::to_string(std::to_underlying(submodel)) + ":" +
           std::to_string(number);
}

[[nodiscard]] inline bool is_symbol_char(char ch) {
    return std::isalnum(static_cast<unsigned char>(ch)) != 0 || ch == '_';
}

[[nodiscard]] inline std::optional<std::pair<std::string, std::size_t>>
parse_internal_coupling_symbol(std::string_view input, std::size_t position) {
    if ((position > 0U) && is_symbol_char(input[position - 1U])) {
        return std::nullopt;
    }
    if ((position + 1U) >= input.size()) {
        return std::nullopt;
    }

    const char first = static_cast<char>(
        std::toupper(static_cast<unsigned char>(input[position])));
    const char second = static_cast<char>(
        std::toupper(static_cast<unsigned char>(input[position + 1U])));
    if (first != 'G' ||
        ((second != 'L') && (second != 'R') && (second != 'F'))) {
        return std::nullopt;
    }

    std::size_t cursor = position + 2U;
    while ((cursor < input.size()) &&
           (std::isspace(static_cast<unsigned char>(input[cursor])) != 0)) {
        ++cursor;
    }
    if ((cursor >= input.size()) || input[cursor] != '(') {
        return std::nullopt;
    }
    ++cursor;

    while ((cursor < input.size()) &&
           (std::isspace(static_cast<unsigned char>(input[cursor])) != 0)) {
        ++cursor;
    }

    const auto node_1_begin = cursor;
    while ((cursor < input.size()) &&
           (std::isdigit(static_cast<unsigned char>(input[cursor])) != 0)) {
        ++cursor;
    }
    if (node_1_begin == cursor) {
        return std::nullopt;
    }
    const auto node_1_end = cursor;

    while ((cursor < input.size()) &&
           (std::isspace(static_cast<unsigned char>(input[cursor])) != 0)) {
        ++cursor;
    }
    if ((cursor >= input.size()) || input[cursor] != ',') {
        return std::nullopt;
    }
    ++cursor;

    while ((cursor < input.size()) &&
           (std::isspace(static_cast<unsigned char>(input[cursor])) != 0)) {
        ++cursor;
    }

    const auto node_2_begin = cursor;
    while ((cursor < input.size()) &&
           (std::isdigit(static_cast<unsigned char>(input[cursor])) != 0)) {
        ++cursor;
    }
    if (node_2_begin == cursor) {
        return std::nullopt;
    }
    const auto node_2_end = cursor;

    while ((cursor < input.size()) &&
           (std::isspace(static_cast<unsigned char>(input[cursor])) != 0)) {
        ++cursor;
    }
    if ((cursor >= input.size()) || input[cursor] != ')') {
        return std::nullopt;
    }

    const auto node_1 =
        parse_node_num(input.substr(node_1_begin, node_1_end - node_1_begin));
    const auto node_2 =
        parse_node_num(input.substr(node_2_begin, node_2_end - node_2_begin));
    if (!node_1.has_value() || !node_2.has_value()) {
        return std::nullopt;
    }

    ++cursor;

    return std::make_pair(std::string{} + first + second + "_" +
                              std::to_string(*node_1) + "_" +
                              std::to_string(*node_2) + "_",
                          cursor - position);
}

[[nodiscard]] inline std::string preprocess_formula_symbols(
    const std::string& input) {
    std::string output;
    output.reserve(input.size());

    std::size_t position = 0U;
    while (position < input.size()) {
        const auto parsed =
            parse_internal_coupling_symbol(std::string_view(input), position);
        if (parsed.has_value()) {
            output += parsed->first;
            position += parsed->second;
            continue;
        }

        output.push_back(input[position]);
        ++position;
    }

    return output;
}

}  // namespace detail

/**
 * @brief One value of a model that formulas read and write: a node
 * attribute (T, C, QS, QA, QE, QI, QR) or a coupling (GL, GR).
 *
 * The nodes are held as node keys, so a node of a submodel is told apart from
 * the ROOT node with the same number, and the entity keeps addressing the
 * same node when its submodel is renamed. As text, a submodel node is written
 * "name:number": T:panel:5, GL(panel:5,12).
 */
class Entity {
  public:
    static constexpr NodeNum invalid_node = NodeNum{-1};

    Entity() = default;
    Entity(const Entity&) = default;
    Entity& operator=(const Entity&) = default;
    Entity(Entity&&) noexcept = default;
    Entity& operator=(Entity&&) noexcept = default;
    ~Entity() = default;

    /// An entity of ROOT nodes.
    [[nodiscard]] static Entity make(ThermalNetwork& network, EntityType type,
                                     NodeNum node_1 = invalid_node,
                                     NodeNum node_2 = invalid_node) {
        return from_keys(network, type,
                         detail::entity_key(node_1, ROOT_SUBMODEL),
                         detail::entity_key(node_2, ROOT_SUBMODEL));
    }

    /// An entity of nodes `node_1` of `submodel_1` and `node_2` of
    /// `submodel_2` (`node_2` and `submodel_2` are ignored for a one-node
    /// type).
    [[nodiscard]] static Entity make(ThermalNetwork& network, EntityType type,
                                     NodeNum node_1, NodeNum node_2,
                                     SubmodelId submodel_1,
                                     SubmodelId submodel_2) {
        return from_keys(network, type, detail::entity_key(node_1, submodel_1),
                         detail::entity_key(node_2, submodel_2));
    }

    /// An entity of the nodes with keys `key_1` and `key_2` (see node_key).
    [[nodiscard]] static Entity from_keys(ThermalNetwork& network,
                                          EntityType type,
                                          NodeKey key_1 = invalid_node,
                                          NodeKey key_2 = invalid_node) {
        Entity entity;
        entity._network = &network;
        entity._type = type;
        entity._ops = &detail::entity_ops(type);

        if (entity._ops->node_count == 2U && !entity._ops->ordered &&
            key_1 > key_2) {
            std::swap(key_1, key_2);
        }

        if (entity._ops->node_count == 0U) {
            key_1 = invalid_node;
            key_2 = invalid_node;
        } else if (entity._ops->node_count == 1U) {
            key_2 = invalid_node;
        }

        entity._key_1 = key_1;
        entity._key_2 = key_2;
        return entity;
    }

    /// Reads "T5", "T:panel:5", "GL(1,2)", "GL(panel:5,12)", any case and
    /// spacing. Nothing for a malformed text or an unknown submodel.
    [[nodiscard]] static std::optional<Entity> from_string(
        ThermalNetwork& network, std::string_view text) {
        const std::string normalized = detail::normalize_entity_text(text);
        if (normalized.empty()) {
            return std::nullopt;
        }
        const std::string_view view(normalized);

        if (const auto open = normalized.find('('); open != std::string::npos) {
            const auto comma = normalized.find(',', open + 1U);
            const auto close = normalized.find(
                ')', comma == std::string::npos ? open + 1U : comma + 1U);
            if (comma == std::string::npos || close == std::string::npos ||
                close != normalized.size() - 1U) {
                return std::nullopt;
            }

            const auto parsed_type =
                detail::lookup_entity_type(view.substr(0U, open));
            if (!parsed_type.has_value() ||
                detail::entity_ops(*parsed_type).node_count != 2U) {
                return std::nullopt;
            }

            const auto key_1 = detail::parse_node_ref(
                network.nodes(), view.substr(open + 1U, comma - open - 1U));
            const auto key_2 = detail::parse_node_ref(
                network.nodes(), view.substr(comma + 1U, close - comma - 1U));
            if (!key_1.has_value() || !key_2.has_value()) {
                return std::nullopt;
            }

            return from_keys(network, *parsed_type, *key_1, *key_2);
        }

        std::size_t token_length = 0U;
        while (token_length < normalized.size() &&
               std::isalpha(
                   static_cast<unsigned char>(normalized[token_length])) != 0) {
            ++token_length;
        }

        const auto parsed_type =
            detail::lookup_entity_type(view.substr(0U, token_length));
        if (!parsed_type.has_value()) {
            return std::nullopt;
        }

        const auto expected_node_count =
            detail::entity_ops(*parsed_type).node_count;
        if (token_length == normalized.size()) {
            return expected_node_count == 0U
                       ? std::optional<Entity>(make(network, *parsed_type))
                       : std::nullopt;
        }

        if (expected_node_count != 1U) {
            return std::nullopt;
        }

        // T5, or T:panel:5 for a node of a submodel.
        auto node = view.substr(token_length);
        if (node.front() != ':') {
            const auto number = detail::parse_node_num(node);
            if (!number.has_value()) {
                return std::nullopt;
            }
            return make(network, *parsed_type, *number);
        }
        node.remove_prefix(1U);
        if (!node.contains(':')) {
            return std::nullopt;
        }
        const auto key = detail::parse_node_ref(network.nodes(), node);
        if (!key.has_value()) {
            return std::nullopt;
        }

        return from_keys(network, *parsed_type, *key);
    }

    [[nodiscard]] static Entity t(ThermalNetwork& network, NodeNum node) {
        return make(network, EntityType::t, node);
    }

    [[nodiscard]] static Entity c(ThermalNetwork& network, NodeNum node) {
        return make(network, EntityType::c, node);
    }

    [[nodiscard]] static Entity qs(ThermalNetwork& network, NodeNum node) {
        return make(network, EntityType::qs, node);
    }

    [[nodiscard]] static Entity qa(ThermalNetwork& network, NodeNum node) {
        return make(network, EntityType::qa, node);
    }

    [[nodiscard]] static Entity qe(ThermalNetwork& network, NodeNum node) {
        return make(network, EntityType::qe, node);
    }

    [[nodiscard]] static Entity qi(ThermalNetwork& network, NodeNum node) {
        return make(network, EntityType::qi, node);
    }

    [[nodiscard]] static Entity qr(ThermalNetwork& network, NodeNum node) {
        return make(network, EntityType::qr, node);
    }

    [[nodiscard]] static Entity gl(ThermalNetwork& network, NodeNum node_1,
                                   NodeNum node_2) {
        return make(network, EntityType::gl, node_1, node_2);
    }

    [[nodiscard]] static Entity gr(ThermalNetwork& network, NodeNum node_1,
                                   NodeNum node_2) {
        return make(network, EntityType::gr, node_1, node_2);
    }

    /// The one-way coupling from `upstream` to `downstream`.
    [[nodiscard]] static Entity gf(ThermalNetwork& network, NodeNum upstream,
                                   NodeNum downstream) {
        return make(network, EntityType::gf, upstream, downstream);
    }

    // The same, for nodes of a submodel.
    [[nodiscard]] static Entity t(ThermalNetwork& network, NodeNum node,
                                  SubmodelId submodel) {
        return make(network, EntityType::t, node, invalid_node, submodel,
                    ROOT_SUBMODEL);
    }

    [[nodiscard]] static Entity c(ThermalNetwork& network, NodeNum node,
                                  SubmodelId submodel) {
        return make(network, EntityType::c, node, invalid_node, submodel,
                    ROOT_SUBMODEL);
    }

    [[nodiscard]] static Entity qs(ThermalNetwork& network, NodeNum node,
                                   SubmodelId submodel) {
        return make(network, EntityType::qs, node, invalid_node, submodel,
                    ROOT_SUBMODEL);
    }

    [[nodiscard]] static Entity qa(ThermalNetwork& network, NodeNum node,
                                   SubmodelId submodel) {
        return make(network, EntityType::qa, node, invalid_node, submodel,
                    ROOT_SUBMODEL);
    }

    [[nodiscard]] static Entity qe(ThermalNetwork& network, NodeNum node,
                                   SubmodelId submodel) {
        return make(network, EntityType::qe, node, invalid_node, submodel,
                    ROOT_SUBMODEL);
    }

    [[nodiscard]] static Entity qi(ThermalNetwork& network, NodeNum node,
                                   SubmodelId submodel) {
        return make(network, EntityType::qi, node, invalid_node, submodel,
                    ROOT_SUBMODEL);
    }

    [[nodiscard]] static Entity qr(ThermalNetwork& network, NodeNum node,
                                   SubmodelId submodel) {
        return make(network, EntityType::qr, node, invalid_node, submodel,
                    ROOT_SUBMODEL);
    }

    [[nodiscard]] static Entity gl(ThermalNetwork& network, NodeNum node_1,
                                   NodeNum node_2, SubmodelId submodel_1,
                                   SubmodelId submodel_2) {
        return make(network, EntityType::gl, node_1, node_2, submodel_1,
                    submodel_2);
    }

    [[nodiscard]] static Entity gr(ThermalNetwork& network, NodeNum node_1,
                                   NodeNum node_2, SubmodelId submodel_1,
                                   SubmodelId submodel_2) {
        return make(network, EntityType::gr, node_1, node_2, submodel_1,
                    submodel_2);
    }

    [[nodiscard]] static Entity temperature(ThermalNetwork& network,
                                            NodeNum node) {
        return t(network, node);
    }

    [[nodiscard]] static Entity capacity(ThermalNetwork& network,
                                         NodeNum node) {
        return c(network, node);
    }

    [[nodiscard]] static Entity solar_heat(ThermalNetwork& network,
                                           NodeNum node) {
        return qs(network, node);
    }

    [[nodiscard]] static Entity albedo_heat(ThermalNetwork& network,
                                            NodeNum node) {
        return qa(network, node);
    }

    [[nodiscard]] static Entity earth_ir(ThermalNetwork& network,
                                         NodeNum node) {
        return qe(network, node);
    }

    [[nodiscard]] static Entity internal_heat(ThermalNetwork& network,
                                              NodeNum node) {
        return qi(network, node);
    }

    [[nodiscard]] static Entity other_heat(ThermalNetwork& network,
                                           NodeNum node) {
        return qr(network, node);
    }

    [[nodiscard]] static Entity conductive(ThermalNetwork& network,
                                           NodeNum node_1, NodeNum node_2) {
        return gl(network, node_1, node_2);
    }

    [[nodiscard]] static Entity radiative(ThermalNetwork& network,
                                          NodeNum node_1, NodeNum node_2) {
        return gr(network, node_1, node_2);
    }

    [[nodiscard]] static Entity one_way(ThermalNetwork& network,
                                        NodeNum upstream, NodeNum downstream) {
        return gf(network, upstream, downstream);
    }

    [[nodiscard]] EntityType type() const noexcept { return _type; }
    [[nodiscard]] std::string_view token() const noexcept {
        return _ops != nullptr ? _ops->token : std::string_view{};
    }
    /// The node numbers; their submodels are submodel_1() and submodel_2().
    [[nodiscard]] NodeNum node_1() const noexcept {
        return node_key::number(_key_1);
    }
    [[nodiscard]] NodeNum node_2() const noexcept {
        return node_key::number(_key_2);
    }
    [[nodiscard]] SubmodelId submodel_1() const noexcept {
        return node_key::submodel(_key_1);
    }
    [[nodiscard]] SubmodelId submodel_2() const noexcept {
        return node_key::submodel(_key_2);
    }
    /// The node keys (see node_key); equal to the numbers for ROOT nodes.
    [[nodiscard]] NodeKey key_1() const noexcept { return _key_1; }
    [[nodiscard]] NodeKey key_2() const noexcept { return _key_2; }
    [[nodiscard]] ThermalNetwork* network() const noexcept { return _network; }
    [[nodiscard]] int node_count() const noexcept {
        return _ops != nullptr ? static_cast<int>(_ops->node_count) : 0;
    }
    [[nodiscard]] bool writable() const noexcept {
        return _ops != nullptr && _ops->writable;
    }

    bool operator==(const Entity& other) const noexcept {
        return _network == other._network && _type == other._type &&
               _key_1 == other._key_1 && _key_2 == other._key_2;
    }

    [[nodiscard]] bool is_same_as(const Entity& other) const noexcept {
        return *this == other;
    }

    [[nodiscard]] bool exists() const {
        return _network != nullptr && _ops != nullptr &&
               _ops->exists(*_network, _key_1, _key_2);
    }

    [[nodiscard]] double get_value() const {
        if (_network == nullptr || _ops == nullptr) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return _ops->get_value(*_network, _key_1, _key_2);
    }

    [[nodiscard]] double* get_value_ref() const {
        if (_network == nullptr || _ops == nullptr || !_ops->writable) {
            return nullptr;
        }

        return _ops->get_value_ref(*_network, _key_1, _key_2);
    }

    [[nodiscard]] bool set_value(double value) const {
        if (_network == nullptr || _ops == nullptr || !_ops->writable) {
            return false;
        }

        return _ops->set_value(*_network, _key_1, _key_2, value);
    }

    /// "T5", "GL(1,2)"; a submodel node with its submodel's current name:
    /// "T:panel:5", "GL(panel:5,12)".
    [[nodiscard]] std::string string_representation() const {
        if (_ops == nullptr) {
            return {};
        }

        if (_ops->node_count == 0U) {
            return std::string(_ops->token);
        }

        const Nodes* nodes =
            _network != nullptr ? &std::as_const(*_network).nodes() : nullptr;
        if (_ops->node_count == 1U) {
            return std::string(_ops->token) +
                   (node_key::in_submodel(_key_1) ? ":" : "") +
                   detail::node_key_label(nodes, _key_1);
        }

        return std::string(_ops->token) + "(" +
               detail::node_key_label(nodes, _key_1) + "," +
               detail::node_key_label(nodes, _key_2) + ")";
    }

    /// A name the expression parser reads as one symbol: "T5" and
    /// "GL_1_2_" for ROOT nodes. A submodel node is written by its key, which
    /// holds the submodel id, so the name survives a rename and never equals
    /// the name of a ROOT entity: "T_<key>_", "GL_<key>_<key>_".
    [[nodiscard]] std::string internal_symbol_name() const {
        if (_ops == nullptr) {
            return {};
        }

        if (_ops->node_count == 2U) {
            return std::string(_ops->token) + "_" + std::to_string(_key_1) +
                   "_" + std::to_string(_key_2) + "_";
        }
        if ((_ops->node_count == 1U) && node_key::in_submodel(_key_1)) {
            return std::string(_ops->token) + "_" + std::to_string(_key_1) +
                   "_";
        }

        return string_representation();
    }

    [[nodiscard]] static std::optional<Entity> from_internal_symbol(
        ThermalNetwork& network, const std::string& symbol_name) {
        const auto underscore = symbol_name.find('_');
        if ((underscore != std::string::npos) &&
            (symbol_name.size() > underscore + 2U) &&
            (symbol_name.back() == '_')) {
            const std::string_view view(symbol_name);
            const auto parsed_type =
                detail::lookup_entity_type(view.substr(0U, underscore));
            if (parsed_type.has_value()) {
                const auto middle = view.substr(
                    underscore + 1U, symbol_name.size() - underscore - 2U);
                return from_internal_keys(network, *parsed_type, middle);
            }
        }

        return from_string(network, symbol_name);
    }

    struct Hash {
        [[nodiscard]] std::size_t operator()(const Entity& entity) const {
            std::size_t seed =
                std::hash<const ThermalNetwork*>()(entity._network);
            seed ^= static_cast<std::size_t>(entity._type) + 0x9e3779b9U +
                    (seed << 6U) + (seed >> 2U);
            seed ^= std::hash<NodeKey>()(entity._key_1) + 0x9e3779b9U +
                    (seed << 6U) + (seed >> 2U);
            seed ^= std::hash<NodeKey>()(entity._key_2) + 0x9e3779b9U +
                    (seed << 6U) + (seed >> 2U);
            return seed;
        }
    };

  private:
    // The keys of "GL_<key>_<key>_" or "T_<key>_" (a submodel node only),
    // given what lies between the first and the last underscore.
    [[nodiscard]] static std::optional<Entity> from_internal_keys(
        ThermalNetwork& network, EntityType type, std::string_view keys) {
        const auto count = detail::entity_ops(type).node_count;
        const auto separator = keys.find('_');
        if ((count == 2U) && (separator != std::string_view::npos)) {
            const auto first =
                detail::parse_node_num(keys.substr(0U, separator));
            const auto second =
                detail::parse_node_num(keys.substr(separator + 1U));
            if (!first.has_value() || !second.has_value()) {
                return std::nullopt;
            }
            return from_keys(network, type, *first, *second);
        }
        if ((count == 1U) && (separator == std::string_view::npos)) {
            const auto key = detail::parse_node_num(keys);
            if (!key.has_value() || !node_key::in_submodel(*key)) {
                return std::nullopt;
            }
            return from_keys(network, type, *key);
        }
        return std::nullopt;
    }

    ThermalNetwork* _network{nullptr};
    EntityType _type{EntityType::t};
    NodeKey _key_1{invalid_node};
    NodeKey _key_2{invalid_node};
    const detail::EntityOps* _ops{nullptr};
};

}  // namespace pycanha
