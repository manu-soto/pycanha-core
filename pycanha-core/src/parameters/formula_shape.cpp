#include "pycanha-core/parameters/formula_shape.hpp"

#include <symengine/basic.h>
#include <symengine/derivative.h>
#include <symengine/dict.h>
#include <symengine/eval_double.h>
#include <symengine/functions.h>
#include <symengine/integer.h>
#include <symengine/parser.h>
#include <symengine/real_double.h>
#include <symengine/symbol.h>
#include <symengine/symengine_casts.h>
#include <symengine/symengine_exception.h>
#include <symengine/symengine_rcp.h>
#include <symengine/visitor.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula_kind.hpp"
#include "pycanha-core/parameters/formula_program.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace pycanha::detail {

namespace {

using ExpressionNode = SymEngine::RCP<const SymEngine::Basic>;
using SymbolNode = SymEngine::RCP<const SymEngine::Symbol>;

// Placeholder symbols start with this, or with more leading underscores
// when a name of the formula already does.
constexpr std::string_view default_prefix = "_f";

[[nodiscard]] std::uint32_t to_u32(std::size_t value) {
    return static_cast<std::uint32_t>(value);
}

[[nodiscard]] std::string replace_python_power(std::string expression) {
    std::size_t position = 0U;
    while ((position = expression.find("**", position)) != std::string::npos) {
        expression.replace(position, 2U, "^");
        position += 1U;
    }
    return expression;
}

[[nodiscard]] std::string preprocess_expression(const std::string& expression) {
    if ((expression.contains('[')) || (expression.contains(']'))) {
        throw std::invalid_argument(
            "Formulas do not support matrix or array access yet");
    }

    return replace_python_power(expression);
}

// Free symbols of `expr`, unique and sorted by name. The names of called
// functions are not symbols.
[[nodiscard]] std::vector<SymbolNode> collect_symbols(
    const ExpressionNode& expr) {
    std::map<std::string, SymbolNode> symbols;
    std::vector<ExpressionNode> pending{expr};

    while (!pending.empty()) {
        const ExpressionNode current = pending.back();
        pending.pop_back();

        if (const auto* symbol =
                dynamic_cast<const SymEngine::Symbol*>(current.get());
            symbol != nullptr) {
            symbols.emplace(
                symbol->get_name(),
                SymEngine::rcp_static_cast<const SymEngine::Symbol>(current));
            continue;
        }

        const auto arguments = current->get_args();
        std::ranges::copy(std::views::reverse(arguments),
                          std::back_inserter(pending));
    }

    std::vector<SymbolNode> sorted;
    sorted.reserve(symbols.size());
    std::ranges::copy(std::views::values(symbols), std::back_inserter(sorted));
    return sorted;
}

[[nodiscard]] bool is_blank(char ch) {
    return std::isspace(static_cast<unsigned char>(ch)) != 0;
}

[[nodiscard]] bool is_digit(char ch) {
    return std::isdigit(static_cast<unsigned char>(ch)) != 0;
}

[[nodiscard]] bool starts_identifier(char ch) {
    return (std::isalpha(static_cast<unsigned char>(ch)) != 0) || (ch == '_');
}

[[nodiscard]] std::size_t skip_blanks(std::string_view text,
                                      std::size_t position) {
    while ((position < text.size()) && is_blank(text[position])) {
        ++position;
    }
    return position;
}

[[nodiscard]] std::size_t scan_identifier(std::string_view text,
                                          std::size_t position) {
    while ((position < text.size()) && is_symbol_char(text[position])) {
        ++position;
    }
    return position;
}

[[nodiscard]] std::size_t scan_digits(std::string_view text,
                                      std::size_t position) {
    while ((position < text.size()) && is_digit(text[position])) {
        ++position;
    }
    return position;
}

// A number: digits, an optional fraction and an optional exponent.
[[nodiscard]] std::size_t scan_number(std::string_view text,
                                      std::size_t position) {
    position = scan_digits(text, position);
    if ((position < text.size()) && (text[position] == '.')) {
        position = scan_digits(text, position + 1U);
    }
    if ((position < text.size()) &&
        ((text[position] == 'e') || (text[position] == 'E'))) {
        std::size_t exponent = position + 1U;
        if ((exponent < text.size()) &&
            ((text[exponent] == '+') || (text[exponent] == '-'))) {
            ++exponent;
        }
        if ((exponent < text.size()) && is_digit(text[exponent])) {
            position = scan_digits(text, exponent);
        }
    }
    return position;
}

// The last character before `position` that is not blank, or '\0'.
[[nodiscard]] char previous_char(std::string_view text, std::size_t& position) {
    while ((position > 0U) && is_blank(text[position - 1U])) {
        --position;
    }
    return position == 0U ? '\0' : text[position - 1U];
}

// Whether the number at `position` is an exponent: after ^ or **, perhaps
// behind a sign or an opening parenthesis.
[[nodiscard]] bool is_exponent(std::string_view text, std::size_t position) {
    char before = previous_char(text, position);
    if ((before == '-') || (before == '+') || (before == '(')) {
        --position;
        before = previous_char(text, position);
    }
    return (before == '^') || ((before == '*') && (position >= 2U) &&
                               (text[position - 2U] == '*'));
}

[[nodiscard]] std::optional<double> parse_double(std::string_view token) {
    const std::string owned(token);
    double value = 0.0;
    const auto* const end = std::to_address(owned.end());
    const auto [stop, error] = std::from_chars(owned.data(), end, value);
    if ((error != std::errc{}) || (stop != end)) {
        return std::nullopt;
    }
    return value;
}

// A slot index written by this file: digits only.
[[nodiscard]] std::size_t to_index(std::string_view digits) {
    return std::accumulate(digits.begin(), digits.end(), std::size_t{0U},
                           [](std::size_t value, char ch) {
                               return (value * 10U) +
                                      static_cast<std::size_t>(ch - '0');
                           });
}

[[nodiscard]] std::string upper(std::string_view text) {
    std::string result(text);
    std::ranges::transform(result, result.begin(), [](char ch) {
        return static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    });
    return result;
}

// The type of a one-node entity token (T, C, QS, ...), any case.
[[nodiscard]] std::optional<EntityType> one_node_type(std::string_view token) {
    const auto type = lookup_entity_type(upper(token));
    if (!type.has_value() || (entity_ops(*type).node_count != 1U)) {
        return std::nullopt;
    }
    return type;
}

[[nodiscard]] std::string ref_text(const NodeRef& ref) {
    return ref.slot ? "{" + std::to_string(ref.value) + "}"
                    : std::to_string(ref.value);
}

[[nodiscard]] std::string entity_text(const EntityPattern& pattern) {
    const auto& ops = entity_ops(pattern.type);
    std::string text(ops.token);
    if (ops.node_count == 1U) {
        return text + ref_text(pattern.node_1);
    }
    if (ops.node_count == 2U) {
        return text + "(" + ref_text(pattern.node_1) + "," +
               ref_text(pattern.node_2) + ")";
    }
    return text;
}

[[nodiscard]] std::string format_number(double value) {
    auto text = std::format("{}", value);
    return value < 0.0 ? "(" + text + ")" : text;
}

// The end of a node number of a submodel node written name:number, from the
// ':' at `colon` (a '-' may lead the digits); `colon` when there are no
// digits.
[[nodiscard]] std::size_t submodel_number_end(std::string_view text,
                                              std::size_t colon) {
    std::size_t digits = colon + 1U;
    if ((digits < text.size()) && (text[digits] == '-')) {
        ++digits;
    }
    const auto end = scan_digits(text, digits);
    return end == digits ? colon : end;
}

// The node token of a coupling written GL(a, b) / GR(a, b): digits, a node
// of a submodel written name:number or, when `named`, {name}. Returns where
// the token ends (== position when there is none).
[[nodiscard]] std::size_t node_token_end(std::string_view text,
                                         std::size_t position, bool named) {
    if (named && (position < text.size()) && (text[position] == '{')) {
        const auto close = text.find('}', position);
        return close == std::string_view::npos ? position : close + 1U;
    }
    if ((position < text.size()) && starts_identifier(text[position])) {
        const auto colon = scan_identifier(text, position);
        if ((colon >= text.size()) || (text[colon] != ':')) {
            return position;
        }
        const auto end = submodel_number_end(text, colon);
        return end == colon ? position : end;
    }
    return scan_digits(text, position);
}

struct CouplingCall {
    EntityType type{EntityType::gl};
    std::string_view node_1;
    std::string_view node_2;
    std::size_t end{0U};
};

// One node of a coupling call at `cursor` (just after '(' or ','), followed
// by `separator`. Advances `cursor` past the separator.
[[nodiscard]] std::optional<std::string_view> coupling_node(
    std::string_view text, std::size_t& cursor, bool named, char separator) {
    const auto begin = skip_blanks(text, cursor);
    const auto end = node_token_end(text, begin, named);
    if (end == begin) {
        return std::nullopt;
    }
    const auto after = skip_blanks(text, end);
    if ((after >= text.size()) || (text[after] != separator)) {
        return std::nullopt;
    }
    cursor = after + 1U;
    return text.substr(begin, end - begin);
}

// A coupling GL(a, b) / GR(a, b) / GF(a, b) whose name is
// text[position, name_end).
[[nodiscard]] std::optional<CouplingCall> parse_coupling(std::string_view text,
                                                         std::size_t position,
                                                         std::size_t name_end,
                                                         bool named) {
    const auto type =
        lookup_entity_type(upper(text.substr(position, name_end - position)));
    if (!type.has_value() || (entity_ops(*type).node_count != 2U)) {
        return std::nullopt;
    }
    std::size_t cursor = skip_blanks(text, name_end);
    if ((cursor >= text.size()) || (text[cursor] != '(')) {
        return std::nullopt;
    }
    ++cursor;
    const auto node_1 = coupling_node(text, cursor, named, ',');
    if (!node_1.has_value()) {
        return std::nullopt;
    }
    const auto node_2 = coupling_node(text, cursor, named, ')');
    if (!node_2.has_value()) {
        return std::nullopt;
    }
    return CouplingCall{
        .type = *type, .node_1 = *node_1, .node_2 = *node_2, .end = cursor};
}

// Writes the two texts of a shape as the formula is read.
class ShapeWriter {
  public:
    explicit ShapeWriter(std::string prefix) : _prefix(std::move(prefix)) {}

  protected:
    void copy(std::string_view piece) {
        _text.print += piece;
        _text.expression += piece;
    }

    void add_entity(const EntityPattern& pattern) {
        auto found =
            std::ranges::find(_text.entities, pattern,
                              &std::pair<std::string, EntityPattern>::second);
        if (found == _text.entities.end()) {
            _text.entities.emplace_back(
                _prefix + "e" + std::to_string(_text.entities.size()), pattern);
            found = std::prev(_text.entities.end());
        }
        _text.expression += found->first;
        _text.print += entity_text(pattern);
    }

    // Number slot `slot`, read at this point.
    void add_number(std::size_t slot) {
        while (_text.numbers.size() <= slot) {
            _text.numbers.push_back(_prefix + "n" +
                                    std::to_string(_text.numbers.size()));
        }
        _text.expression += _text.numbers[slot];
        _text.print += "{#" + std::to_string(slot) + "}";
    }

    // Notes a name of the formula, which placeholders must not start with.
    void note_name(std::string_view name) {
        if (name.starts_with(_prefix)) {
            _collided = true;
        }
    }

    [[nodiscard]] bool collided() const noexcept { return _collided; }
    [[nodiscard]] ShapeText& text() noexcept { return _text; }

  private:
    std::string _prefix;
    ShapeText _text;
    bool _collided{false};
};

// Reads a formula, taking its numbers and node numbers out.
class Templatizer : public ShapeWriter {
  public:
    Templatizer(std::string_view expression, const Parameters* parameters,
                ThermalNetwork* network, std::string prefix)
        : ShapeWriter(std::move(prefix)),
          _expression(expression),
          _parameters(parameters),
          _network(network) {}

    // False when a name of the formula starts with the placeholder prefix.
    [[nodiscard]] bool run(const Entity& target) {
        text().target = target_pattern(target);
        std::size_t position = 0U;
        while (position < _expression.size()) {
            const char ch = _expression[position];
            if (is_digit(ch) ||
                ((ch == '.') && (position + 1U < _expression.size()) &&
                 is_digit(_expression[position + 1U]))) {
                position = number(position);
            } else if (starts_identifier(ch)) {
                position = identifier(position);
            } else {
                copy(_expression.substr(position, 1U));
                ++position;
            }
        }
        text().node_slots = to_u32(_values.nodes.size());
        return !collided();
    }

    [[nodiscard]] TemplatedFormula take() {
        return {.text = std::move(text()), .values = std::move(_values)};
    }

    [[nodiscard]] EntityPattern target_pattern(const Entity& target) {
        EntityPattern pattern{
            .type = target.type(), .node_1 = {}, .node_2 = {}};
        if (target.node_count() >= 1) {
            pattern.node_1 = slot_of(target.key_1());
        }
        if (target.node_count() == 2) {
            pattern.node_2 = slot_of(target.key_2());
        }
        return pattern;
    }

  private:
    // Equal node keys share a slot, so a formula reading its target's
    // node refers to the same slot as the target.
    [[nodiscard]] NodeRef slot_of(NodeKey node) {
        const auto found = std::ranges::find(_values.nodes, node);
        const auto slot = static_cast<std::size_t>(
            std::ranges::distance(_values.nodes.begin(), found));
        if (found == _values.nodes.end()) {
            _values.nodes.push_back(node);
        }
        return {.value = static_cast<NodeNum>(slot), .slot = true};
    }

    [[nodiscard]] std::size_t number(std::size_t position) {
        const auto end = scan_number(_expression, position);
        const auto token = _expression.substr(position, end - position);
        const bool glued =
            (end < _expression.size()) &&
            (is_symbol_char(_expression[end]) || (_expression[end] == '(') ||
             (_expression[end] == '.'));
        const auto value = (glued || is_exponent(_expression, position))
                               ? std::nullopt
                               : parse_double(token);
        if (!value.has_value()) {
            copy(token);
            return end;
        }
        add_number(_values.numbers.size());
        _values.numbers.push_back(*value);
        return end;
    }

    [[nodiscard]] std::size_t identifier(std::size_t position) {
        const auto end = scan_identifier(_expression, position);
        const auto name = _expression.substr(position, end - position);
        note_name(name);
        if (_network != nullptr) {
            if (const auto call = parse_coupling(_expression, position, end,
                                                 /*named=*/false);
                call.has_value() && add_coupling(*call)) {
                return call->end;
            }
            if (const auto after = submodel_node(name, end);
                after.has_value()) {
                return *after;
            }
        }
        const auto next = skip_blanks(_expression, end);
        const bool called =
            (next < _expression.size()) && (_expression[next] == '(');
        if (called || !lift_entity(name)) {
            copy(name);
        }
        return end;
    }

    // The key of a node written "number" or "name:number"; nothing when a
    // number does not fit. Throws for a submodel the model does not have.
    [[nodiscard]] std::optional<NodeKey> node_key_of(std::string_view token) {
        const auto key = parse_node_ref(_network->nodes(), token);
        if (!key.has_value() && token.contains(':')) {
            throw std::invalid_argument(
                "Formula '" + std::string(_expression) + "' reads node '" +
                std::string(token) +
                "', which names no submodel of the model or no node number");
        }
        return key;
    }

    // T:name:number (any one-node entity) at `end`, just past its token
    // `name`: where it ends, or nothing when the token is not followed by
    // ':'. Throws when it is malformed or names an unknown submodel.
    [[nodiscard]] std::optional<std::size_t> submodel_node(
        std::string_view name, std::size_t end) {
        if ((end >= _expression.size()) || (_expression[end] != ':')) {
            return std::nullopt;
        }
        const auto type = one_node_type(name);
        const auto colon = scan_identifier(_expression, end + 1U);
        const auto stop = submodel_number_end(_expression, colon);
        if (!type.has_value() || (colon == end + 1U) ||
            (colon >= _expression.size()) || (_expression[colon] != ':') ||
            (stop == colon)) {
            throw std::invalid_argument(
                "Formula '" + std::string(_expression) +
                "': a node of a submodel is written T:name:number, as in "
                "T:panel:5");
        }
        const auto key =
            node_key_of(_expression.substr(end + 1U, stop - end - 1U));
        if (!key.has_value()) {
            return std::nullopt;
        }
        EntityPattern pattern{.type = *type, .node_1 = {}, .node_2 = {}};
        pattern.node_1 = slot_of(*key);
        add_entity(pattern);
        return stop;
    }

    // False when a node number does not fit, which leaves the call as
    // written.
    [[nodiscard]] bool add_coupling(const CouplingCall& call) {
        const auto node_1 = node_key_of(call.node_1);
        const auto node_2 = node_key_of(call.node_2);
        if (!node_1.has_value() || !node_2.has_value()) {
            return false;
        }
        add_entity({.type = call.type,
                    .node_1 = slot_of(*node_1),
                    .node_2 = slot_of(*node_2)});
        return true;
    }

    // An entity name (not a parameter) becomes an entity with node slots.
    [[nodiscard]] bool lift_entity(std::string_view name) {
        if (_network == nullptr) {
            return false;
        }
        const std::string owned(name);
        if ((_parameters != nullptr) && _parameters->contains(owned)) {
            return false;
        }
        const auto entity = Entity::from_internal_symbol(*_network, owned);
        if (!entity.has_value() || (entity->node_count() == 0)) {
            return false;
        }
        add_entity(target_pattern(*entity));
        return true;
    }

    std::string_view _expression;
    const Parameters* _parameters;
    ThermalNetwork* _network;
    ShapeValues _values;
};

// Reads a template with named slots.
class NamedParser : public ShapeWriter {
  public:
    explicit NamedParser(std::string prefix) : ShapeWriter(std::move(prefix)) {}

    // False when a name of the template starts with the placeholder prefix.
    [[nodiscard]] bool run(std::string_view target,
                           std::string_view expression) {
        text().target = parse_target(target);
        std::size_t position = 0U;
        while (position < expression.size()) {
            const char ch = expression[position];
            if (ch == '{') {
                position = number_slot(expression, position);
            } else if (starts_identifier(ch)) {
                position = identifier(expression, position);
            } else {
                copy(expression.substr(position, 1U));
                ++position;
            }
        }
        text().node_slots = to_u32(_node_slots.size());
        return !collided();
    }

    [[nodiscard]] NamedTemplate take() {
        return {.text = std::move(text()),
                .node_slots = std::move(_node_slots),
                .number_slots = std::move(_number_slots)};
    }

  private:
    // The name inside {name} at `position`; throws when it is malformed.
    [[nodiscard]] static std::string_view slot_name(std::string_view text,
                                                    std::size_t position,
                                                    std::size_t& end) {
        const auto close = text.find('}', position);
        if (close == std::string_view::npos) {
            throw std::invalid_argument("Unclosed slot in formula template '" +
                                        std::string(text) + "'");
        }
        const auto name = text.substr(position + 1U, close - position - 1U);
        if (name.empty() || !starts_identifier(name.front()) ||
            (scan_identifier(name, 0U) != name.size())) {
            throw std::invalid_argument("Slot '{" + std::string(name) +
                                        "}' must be a name, in '" +
                                        std::string(text) + "'");
        }
        end = close + 1U;
        return name;
    }

    [[nodiscard]] NodeRef node_slot(std::string_view name) {
        if (std::ranges::find(_number_slots, name) != _number_slots.end()) {
            throw std::invalid_argument(
                "Slot '" + std::string(name) +
                "' is used both as a node number and as a number");
        }
        const auto found = std::ranges::find(_node_slots, name);
        const auto slot = static_cast<std::size_t>(
            std::ranges::distance(_node_slots.begin(), found));
        if (found == _node_slots.end()) {
            _node_slots.emplace_back(name);
        }
        return {.value = static_cast<NodeNum>(slot), .slot = true};
    }

    // A node written as {name} or as a node number.
    [[nodiscard]] NodeRef node_ref(std::string_view token) {
        if (token.starts_with('{')) {
            std::size_t end = 0U;
            return node_slot(slot_name(token, 0U, end));
        }
        if (token.contains(':')) {
            throw std::invalid_argument(
                "A formula template cannot name a node of a submodel ('" +
                std::string(token) +
                "'): give it through a node slot with its submodels");
        }
        const auto node = parse_node_num(token);
        if (!node.has_value()) {
            throw std::invalid_argument("'" + std::string(token) +
                                        "' is not a node number");
        }
        return {.value = *node, .slot = false};
    }

    [[nodiscard]] EntityPattern parse_target(std::string_view target) {
        const auto start = skip_blanks(target, 0U);
        const auto name_end = scan_identifier(target, start);
        const auto name = target.substr(start, name_end - start);
        std::optional<EntityPattern> pattern;
        std::size_t end = name_end;
        if (const auto call =
                parse_coupling(target, start, name_end, /*named=*/true);
            call.has_value()) {
            pattern = EntityPattern{.type = call->type,
                                    .node_1 = node_ref(call->node_1),
                                    .node_2 = node_ref(call->node_2)};
            end = call->end;
        } else if ((name_end < target.size()) && (target[name_end] == '{')) {
            pattern = single_node(name, target, name_end, end);
        } else {
            pattern = fixed_single_node(name);
        }
        if (!pattern.has_value() ||
            (skip_blanks(target, end) != target.size())) {
            throw std::invalid_argument(
                "Formula template target '" + std::string(target) +
                "' must be one entity, such as T{a} or GL({a},{b})");
        }
        return *pattern;
    }

    // T{a}, C{a}, QI{a}, ...: the name is text[.., brace) and `end` is set
    // past the closing brace.
    [[nodiscard]] EntityPattern single_node(std::string_view name,
                                            std::string_view text,
                                            std::size_t brace,
                                            std::size_t& end) {
        const auto type = one_node_type(name);
        if (!type.has_value()) {
            throw std::invalid_argument(
                "Only T, C, QS, QA, QE, QI and QR take a node slot, not '" +
                std::string(name) + "'");
        }
        return EntityPattern{.type = *type,
                             .node_1 = node_slot(slot_name(text, brace, end)),
                             .node_2 = {}};
    }

    // A fixed one-node entity such as T7.
    [[nodiscard]] static std::optional<EntityPattern> fixed_single_node(
        std::string_view name) {
        std::size_t letters = 0U;
        while ((letters < name.size()) &&
               (std::isalpha(static_cast<unsigned char>(name[letters])) != 0)) {
            ++letters;
        }
        const auto type = one_node_type(name.substr(0U, letters));
        const auto node = parse_node_num(name.substr(letters));
        if (!type.has_value() || !node.has_value()) {
            return std::nullopt;
        }
        return EntityPattern{.type = *type,
                             .node_1 = {.value = *node, .slot = false},
                             .node_2 = {}};
    }

    [[nodiscard]] std::size_t number_slot(std::string_view expression,
                                          std::size_t position) {
        std::size_t end = 0U;
        const auto name = slot_name(expression, position, end);
        if (std::ranges::find(_node_slots, name) != _node_slots.end()) {
            throw std::invalid_argument(
                "Slot '" + std::string(name) +
                "' is used both as a node number and as a number");
        }
        const auto found = std::ranges::find(_number_slots, name);
        const auto slot = static_cast<std::size_t>(
            std::ranges::distance(_number_slots.begin(), found));
        if (found == _number_slots.end()) {
            _number_slots.emplace_back(name);
        }
        add_number(slot);
        return end;
    }

    [[nodiscard]] std::size_t identifier(std::string_view expression,
                                         std::size_t position) {
        const auto end = scan_identifier(expression, position);
        const auto name = expression.substr(position, end - position);
        note_name(name);
        if (const auto call =
                parse_coupling(expression, position, end, /*named=*/true);
            call.has_value()) {
            add_entity({.type = call->type,
                        .node_1 = node_ref(call->node_1),
                        .node_2 = node_ref(call->node_2)});
            return call->end;
        }
        if ((end < expression.size()) && (expression[end] == '{')) {
            std::size_t after = end;
            add_entity(single_node(name, expression, end, after));
            return after;
        }
        copy(name);
        return end;
    }

    std::vector<std::string> _node_slots;
    std::vector<std::string> _number_slots;
};

// How a symbol of a parsed shape is read: as a parameter (its index), or
// else as an entity.
struct SymbolRole {
    std::optional<Index> parameter;
    EntityPattern pattern;
};

[[nodiscard]] SymbolRole symbol_role(const ShapeText& text,
                                     const std::string& name,
                                     const Parameters* parameters,
                                     ThermalNetwork* network) {
    const auto entity = std::ranges::find(
        text.entities, name, &std::pair<std::string, EntityPattern>::first);
    if (entity != text.entities.end()) {
        return {.parameter = std::nullopt, .pattern = entity->second};
    }
    if ((parameters != nullptr) && parameters->contains(name)) {
        const auto index = parameters->get_idx(name);
        if (!index.has_value() ||
            (detail::ParameterAccess::value(*parameters, *index) == nullptr)) {
            throw std::invalid_argument(
                "ExpressionFormula expects parameter '" + name +
                "' to store a double");
        }
        return {.parameter = index, .pattern = {}};
    }
    if ((parameters != nullptr) && parameters->has_table(name)) {
        throw std::invalid_argument(
            std::format("'{0}' is a table; call it as {0}(argument)", name));
    }
    if (network == nullptr) {
        throw std::invalid_argument(
            "ExpressionFormula references unknown parameter '" + name + "'");
    }
    const auto input = Entity::from_internal_symbol(*network, name);
    if (!input.has_value() || !input->exists()) {
        throw std::invalid_argument(
            "ExpressionFormula references unknown symbol '" + name + "'");
    }
    EntityPattern pattern{.type = input->type(),
                          .node_1 = {.value = input->key_1(), .slot = false},
                          .node_2 = {}};
    if (input->node_count() == 2) {
        pattern.node_2 = {.value = input->key_2(), .slot = false};
    }
    return {.parameter = std::nullopt, .pattern = pattern};
}

// The symbols a shape loads (every symbol but its numbers), in LOAD order.
[[nodiscard]] std::vector<SymbolNode> input_symbols(
    const ShapeText& text, const ParsedExpression& parsed) {
    std::vector<SymbolNode> inputs;
    std::ranges::copy_if(parsed.symbols, std::back_inserter(inputs),
                         [&text](const SymbolNode& symbol) {
                             return std::ranges::find(text.numbers,
                                                      symbol->get_name()) ==
                                    text.numbers.end();
                         });
    return inputs;
}

// The names that SymEngine's parser reads as constants.
constexpr std::array<std::string_view, 13> parser_constants = {
    "e",  "E",   "EulerGamma", "Catalan", "GoldenRatio", "pi",   "I",
    "oo", "inf", "zoo",        "nan",     "True",        "False"};

// Whether `name` is one of the parser's constants in `text`, and not a
// parameter that has its name.
[[nodiscard]] bool is_constant(const ShapeText& text, std::string_view name) {
    return std::ranges::contains(parser_constants, name) &&
           !std::ranges::contains(text.symbols, name);
}

// The value of a constant of the parser as a number to parse; its name when
// it is not one real number.
[[nodiscard]] std::string constant_text(std::string_view name) {
    if (name == "I" || name == "True" || name == "False") {
        return std::string(name);
    }
    const double value = SymEngine::eval_double(
        *parse_expression(std::string(name), name, {}).tree);
    return std::isfinite(value) ? std::format("{}", value) : std::string(name);
}

// `text` with every name replaced by what `written` gives for it. A name that
// opens a slot or a parenthesis is an entity or a function, and one before a
// colon belongs to a node of a submodel.
template <typename Written>
[[nodiscard]] std::string with_names(std::string_view text,
                                     const Written& written) {
    std::string result;
    std::size_t position = 0U;
    while (position < text.size()) {
        const char ch = text[position];
        if (!starts_identifier(ch)) {
            // A number whole, so that its exponent is not taken for a name.
            const auto end =
                std::max(scan_number(text, position), position + 1U);
            result += text.substr(position, end - position);
            position = end;
            continue;
        }
        const auto end = scan_identifier(text, position);
        const auto name = text.substr(position, end - position);
        const auto after = skip_blanks(text, end);
        const bool opens = (after < text.size()) &&
                           ((text[after] == '{') || (text[after] == '(') ||
                            (text[after] == ':'));
        result += opens ? std::string(name) : written(name);
        position = end;
    }
    return result;
}

[[nodiscard]] FormulaKind kind_of(const FormulaShape& shape) {
    if (!shape.entities.empty()) {
        return FormulaKind::Entities;
    }
    if (!shape.parameter_names.empty() || !shape.lowered.tables.empty()) {
        return FormulaKind::Parameters;
    }
    return FormulaKind::Constant;
}

}  // namespace

ParsedExpression parse_expression(const std::string& expression,
                                  std::string_view display,
                                  std::span<const std::string> symbols) {
    const auto normalized =
        preprocess_expression(preprocess_formula_symbols(expression));

    std::map<const std::string, const ExpressionNode> own;
    for (const auto& name : symbols) {
        own.emplace(name, SymEngine::symbol(name));
    }

    ParsedExpression parsed;
    try {
        parsed.tree = SymEngine::parse(normalized, /*convert_xor=*/true, own);
    } catch (const std::exception& exception) {
        throw std::invalid_argument(
            "Formula could not parse '" +
            (display.empty() ? expression : std::string(display)) +
            "': " + exception.what());
    }
    parsed.symbols = collect_symbols(parsed.tree);
    return parsed;
}

Entity EntityPattern::resolve(ThermalNetwork& network,
                              std::span<const NodeNum> nodes) const {
    return Entity::from_keys(network, type, node_1.node(nodes),
                             node_2.node(nodes));
}

void ShapeText::find_symbols(const Parameters& parameters) {
    symbols.clear();
    const std::string_view text = expression;
    std::size_t position = 0U;
    while (position < text.size()) {
        if (is_digit(text[position])) {
            position = scan_number(text, position);
            continue;
        }
        if (!starts_identifier(text[position])) {
            ++position;
            continue;
        }
        const auto end = scan_identifier(text, position);
        const auto name = text.substr(position, end - position);
        position = end;
        if ((std::ranges::find(parser_constants, name) !=
             parser_constants.end()) &&
            (std::ranges::find(symbols, name) == symbols.end()) &&
            parameters.contains(std::string(name))) {
            symbols.emplace_back(name);
        }
    }
}

std::string ShapeText::key() const {
    std::string result = entity_text(target);
    result += '=';
    std::ranges::copy_if(print, std::back_inserter(result),
                         [](char ch) { return !is_blank(ch); });
    for (const auto& name : symbols) {
        result += '|';
        result += name;
    }
    return result;
}

TemplatedFormula templatize(const Entity& target, std::string_view expression,
                            const Parameters* parameters,
                            ThermalNetwork* network) {
    std::string prefix(default_prefix);
    while (true) {
        Templatizer reader(expression, parameters, network, prefix);
        if (reader.run(target)) {
            auto formula = reader.take();
            if (parameters != nullptr) {
                formula.text.find_symbols(*parameters);
            }
            return formula;
        }
        prefix.insert(0U, "_");
    }
}

TemplatedFormula constant_formula(const Entity& target, double value) {
    Templatizer reader({}, nullptr, nullptr, std::string(default_prefix));
    static_cast<void>(reader.run(target));
    auto formula = reader.take();
    formula.text.numbers.push_back(std::string(default_prefix) + "n0");
    formula.text.expression = formula.text.numbers.front();
    formula.text.print = "{#0}";
    formula.values.numbers.push_back(value);
    return formula;
}

NamedTemplate parse_template(std::string_view target,
                             std::string_view expression) {
    std::string prefix(default_prefix);
    while (true) {
        NamedParser reader(prefix);
        if (reader.run(target, expression)) {
            return reader.take();
        }
        prefix.insert(0U, "_");
    }
}

std::shared_ptr<const FormulaShape> build_shape(ShapeText text,
                                                const Parameters* parameters,
                                                ThermalNetwork* network,
                                                std::string_view display) {
    const auto parsed =
        parse_expression(text.expression, display, text.symbols);
    auto shape = std::make_shared<FormulaShape>();
    const auto inputs = input_symbols(text, parsed);
    for (const auto& symbol : inputs) {
        const auto role =
            symbol_role(text, symbol->get_name(), parameters, network);
        if (const auto& index = role.parameter; index.has_value()) {
            shape->inputs.push_back(
                {.kind = ShapeInput::Kind::Parameter,
                 .index = to_u32(shape->parameter_names.size())});
            shape->parameter_names.push_back(
                parameters->get_parameter_name(*index).value_or(
                    symbol->get_name()));
            shape->parameter_indices.push_back(*index);
            continue;
        }
        shape->inputs.push_back({.kind = ShapeInput::Kind::Entity,
                                 .index = to_u32(shape->entities.size())});
        shape->entities.push_back(role.pattern);
    }

    try {
        shape->lowered =
            lower_expression(*parsed.tree, inputs, text.numbers, parameters);
    } catch (const std::invalid_argument& exception) {
        throw std::invalid_argument("Formula '" + std::string(display) +
                                    "': " + exception.what());
    }
    shape->kind = kind_of(*shape);
    shape->reads_target = std::ranges::find(shape->entities, text.target) !=
                          shape->entities.end();
    shape->parameters = parameters;
    shape->parameters_version =
        parameters == nullptr ? 0U : parameters->get_structure_version();
    shape->key = text.key();
    shape->text = std::move(text);
    return shape;
}

namespace {

// What `tree` changes by per unit of `call`, a function call in it, or null
// unless that is one expression whatever the call gives.
[[nodiscard]] ExpressionNode factor_of(const ExpressionNode& tree,
                                       const ExpressionNode& call) {
    const SymbolNode unit = SymEngine::symbol("the value of the table");
    try {
        const ExpressionNode factor =
            SymEngine::diff(tree->subs({{call, unit}}), unit);
        if (!SymEngine::free_symbols(*factor).contains(unit)) {
            return factor;
        }
    } catch (const SymEngine::SymEngineException&) {
        // It has no derivative.
        return {};
    }
    return {};
}

// Nothing when it reads what is not in `values`: a node, a coupling or a
// table.
[[nodiscard]] std::optional<double> number_of(
    const ExpressionNode& expression,
    const SymEngine::map_basic_basic& values) {
    try {
        return SymEngine::eval_double(*expression->subs(values));
    } catch (const SymEngine::SymEngineException&) {
        return std::nullopt;
    }
}

}  // namespace

std::vector<TimedCall> timed_calls(const FormulaShape& shape) {
    std::vector<TimedCall> calls;
    if (shape.lowered.tables.empty() ||
        std::ranges::find(shape.parameter_names, "time") ==
            shape.parameter_names.end()) {
        return calls;
    }
    const auto parsed =
        parse_expression(shape.text.expression, {}, shape.text.symbols);
    const auto inputs = input_symbols(shape.text, parsed);
    SymEngine::RCP<const SymEngine::Basic> time;
    TimedCall call;
    for (std::size_t input = 0U; input < inputs.size(); ++input) {
        if (shape.inputs[input].kind != ShapeInput::Kind::Parameter) {
            continue;
        }
        const std::string& name =
            shape.parameter_names[shape.inputs[input].index];
        if (name == "time") {
            time = inputs[input];
        } else {
            call.parameters.emplace_back(inputs[input], name);
        }
    }

    const SymEngine::RCP<const SymEngine::Basic> zero = SymEngine::integer(0);
    std::vector<SymEngine::RCP<const SymEngine::Basic>> open{parsed.tree};
    SymEngine::set_basic done;
    while (!open.empty()) {
        const SymEngine::RCP<const SymEngine::Basic> node = open.back();
        open.pop_back();
        const auto arguments = node->get_args();
        open.insert(open.end(), arguments.begin(), arguments.end());
        // The same call at two places is one: its factor has both.
        if (node->get_type_code() != SymEngine::SYMENGINE_FUNCTIONSYMBOL ||
            !done.insert(node).second) {
            continue;
        }
        call.table =
            SymEngine::down_cast<const SymEngine::FunctionSymbol&>(*node)
                .get_name();
        // The mean of a table between two arguments is not one value of it.
        call.factor = {};
        if (arguments.size() == 1U) {
            call.factor = factor_of(parsed.tree, node);
        }
        for (const auto& argument : arguments) {
            auto symbols = SymEngine::free_symbols(*argument);
            if (!symbols.contains(time)) {
                continue;
            }
            if (!call.factor.is_null()) {
                symbols.merge(SymEngine::free_symbols(*call.factor));
            }
            call.own_numbers = std::ranges::any_of(
                shape.text.numbers, [&symbols](const std::string& number) {
                    return symbols.contains(SymEngine::symbol(number));
                });
            call.rate = SymEngine::diff(
                argument,
                SymEngine::rcp_static_cast<const SymEngine::Symbol>(time));
            if (!SymEngine::free_symbols(*call.rate).contains(time)) {
                call.offset = argument->subs({{time, zero}});
                calls.push_back(call);
            }
        }
    }
    return calls;
}

std::optional<TimedLine> line_in_time(const FormulaShape& shape,
                                      const TimedCall& call,
                                      std::span<const double> numbers,
                                      const Parameters& parameters) {
    SymEngine::map_basic_basic values;
    for (std::size_t slot = 0U; slot < numbers.size(); ++slot) {
        values[SymEngine::symbol(shape.text.numbers[slot])] =
            SymEngine::real_double(numbers[slot]);
    }
    TimedLine line;
    if (!call.factor.is_null()) {
        line.factor = number_of(call.factor, values);
        if (line.factor == 0.0) {
            line.factor.reset();
        }
    }
    for (const auto& [symbol, name] : call.parameters) {
        const auto value = parameters.get_parameter_optional(name);
        if (!value.has_value()) {
            return std::nullopt;
        }
        if (const auto* real = std::get_if<double>(&*value); real != nullptr) {
            values[symbol] = SymEngine::real_double(*real);
        } else if (const auto* whole = std::get_if<std::int64_t>(&*value);
                   whole != nullptr) {
            values[symbol] =
                SymEngine::real_double(static_cast<double>(*whole));
        }
    }
    const auto rate = number_of(call.rate, values);
    const auto offset = number_of(call.offset, values);
    if (!rate.has_value() || !offset.has_value()) {
        return std::nullopt;
    }
    line.rate = *rate;
    line.offset = *offset;
    return line;
}

const ShapeDerivatives& shape_derivatives(const FormulaShape& shape) {
    if (shape.derivatives != nullptr) {
        return *shape.derivatives;
    }
    // Parsed again: derivatives are rarely needed, so nothing is kept for
    // them until they are.
    const auto parsed =
        parse_expression(shape.text.expression, {}, shape.text.symbols);
    const auto inputs = input_symbols(shape.text, parsed);
    auto derivatives = std::make_shared<ShapeDerivatives>();
    derivatives->lowered.resize(inputs.size());
    derivatives->missing.resize(inputs.size());
    for (std::size_t input = 0U; input < inputs.size(); ++input) {
        const auto& symbol = inputs[input];
        const auto derivative = SymEngine::diff(parsed.tree, symbol);
        try {
            derivatives->lowered[input] = lower_expression(
                *derivative, inputs, shape.text.numbers, shape.parameters);
        } catch (const std::invalid_argument& exception) {
            derivatives->missing[input] =
                "Formula '" + shape.key +
                "' has no derivative with respect to '" + symbol->get_name() +
                "': " + exception.what();
        }
    }
    shape.derivatives = std::move(derivatives);
    return *shape.derivatives;
}

const LoweredExpression& require_derivative(const FormulaShape& shape,
                                            std::size_t input) {
    const auto& derivatives = shape_derivatives(shape);
    if (!derivatives.has(input)) {
        throw std::runtime_error(derivatives.missing[input]);
    }
    return derivatives.lowered[input];
}

std::vector<std::string> current_names(const FormulaShape& shape,
                                       const Parameters& parameters) {
    std::vector<std::string> names = shape.parameter_names;
    for (std::size_t i = 0U; i < names.size(); ++i) {
        if (auto name =
                parameters.get_parameter_name(shape.parameter_indices[i]);
            name.has_value()) {
            names[i] = *std::move(name);
        }
    }
    return names;
}

ShapeText current_text(const FormulaShape& shape,
                       const Parameters& parameters) {
    ShapeText text = shape.text;
    // By name in capitals: the text may write a parameter in another case.
    std::map<std::string, std::string> renamed;
    const auto names = current_names(shape, parameters);
    for (std::size_t i = 0U; i < names.size(); ++i) {
        if (upper(names[i]) != upper(shape.parameter_names[i])) {
            renamed.emplace(upper(shape.parameter_names[i]), names[i]);
        }
    }
    // Another parameter may have the name of a constant read here by now.
    const auto is_taken = [&parameters](std::string_view name) {
        return parameters.contains(std::string(name));
    };
    if (renamed.empty() && std::ranges::none_of(parser_constants, is_taken)) {
        return text;
    }
    const auto is_new = [&renamed](std::string_view name) {
        return std::ranges::contains(std::views::values(renamed), name);
    };
    const auto written = [&](std::string_view name) {
        if (is_constant(shape.text, name)) {
            return is_taken(name) ? constant_text(name) : std::string(name);
        }
        const auto found = renamed.find(upper(name));
        return found == renamed.end() ? std::string(name) : found->second;
    };
    text.print = with_names(shape.text.print, written);
    text.expression = with_names(shape.text.expression, written);
    std::erase_if(text.symbols, [&renamed](const std::string& symbol) {
        return renamed.contains(upper(symbol));
    });
    for (const auto name : parser_constants) {
        if (is_new(name)) {
            text.symbols.emplace_back(name);
        }
    }
    return text;
}

std::string with_own_constants(std::string_view expression,
                               std::span<const std::string> read,
                               const Parameters& parameters) {
    return with_names(expression, [&](std::string_view name) {
        const bool constant =
            std::ranges::contains(parser_constants, name) &&
            std::ranges::none_of(read, [name](const std::string& parameter) {
                return upper(parameter) == upper(name);
            });
        return constant && parameters.contains(std::string(name))
                   ? constant_text(name)
                   : std::string(name);
    });
}

std::string print_expression(const FormulaShape& shape,
                             std::span<const NodeNum> nodes,
                             std::span<const double> numbers,
                             const Nodes* names, const Parameters* parameters) {
    const std::string print = parameters == nullptr
                                  ? shape.text.print
                                  : current_text(shape, *parameters).print;
    std::string result;
    result.reserve(print.size() + 16U);
    std::size_t position = 0U;
    while (position < print.size()) {
        const auto open = print.find('{', position);
        result.append(print, position, open - position);
        if (open == std::string::npos) {
            break;
        }
        const auto close = print.find('}', open);
        const auto inside =
            std::string_view(print).substr(open + 1U, close - open - 1U);
        if (inside.starts_with('#')) {
            result += format_number(numbers[to_index(inside.substr(1U))]);
        } else {
            const NodeKey key = nodes[to_index(inside)];
            // A one-node entity (its token ends in a letter) reads
            // T:panel:5; a coupling GL(panel:5,12).
            if (node_key::in_submodel(key) && !result.empty() &&
                (std::isalpha(static_cast<unsigned char>(result.back())) !=
                 0)) {
                result += ':';
            }
            result += node_key_label(names, key);
        }
        position = close + 1U;
    }
    return result;
}

}  // namespace pycanha::detail
