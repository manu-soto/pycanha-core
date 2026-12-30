#pragma once

#include <symengine/basic.h>
#include <symengine/symbol.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula_kind.hpp"
#include "pycanha-core/parameters/formula_program.hpp"

namespace pycanha {

class Parameters;

namespace detail {

// A formula expression after parsing: the expression tree and its free
// symbols, unique and sorted by name.
struct ParsedExpression {
    SymEngine::RCP<const SymEngine::Basic> tree;
    std::vector<SymEngine::RCP<const SymEngine::Symbol>> symbols;
};

// Parses a formula expression. Python's `**` is accepted for powers and
// GL(i,j) / GR(i,j) for couplings. Throws std::invalid_argument when the text
// does not parse or uses array access; the message quotes `display`, or the
// expression itself when `display` is empty. The names in `symbols` are read
// as symbols where the parser has a constant of that name, such as `pi`.
[[nodiscard]] ParsedExpression parse_expression(
    const std::string& expression, std::string_view display = {},
    std::span<const std::string> symbols = {});

// A node of an entity in a formula shape: one of the formula's own nodes
// (`slot` true, `value` is the slot), or a node fixed by the shape (`value`
// is its key). Formulas hold node keys (see node_key), so a node of a
// submodel stays apart from the ROOT node with the same number and a
// renamed submodel changes nothing.
struct NodeRef {
    NodeNum value{0};
    bool slot{false};

    [[nodiscard]] bool operator==(const NodeRef&) const = default;
    [[nodiscard]] NodeNum node(std::span<const NodeNum> nodes) const {
        return slot ? nodes[static_cast<std::size_t>(value)] : value;
    }
};

// An entity in a formula shape: its type and its nodes (node_2 for the
// couplings only).
struct EntityPattern {
    EntityType type{EntityType::t};
    NodeRef node_1;
    NodeRef node_2;

    [[nodiscard]] bool operator==(const EntityPattern&) const = default;
    // The entity of a formula with these node keys.
    [[nodiscard]] Entity resolve(ThermalNetwork& network,
                                 std::span<const NodeNum> nodes) const;
};

// A formula's text with the parts that differ between formulas of the same
// shape taken out: its node numbers and numbers.
struct ShapeText {
    EntityPattern target;
    // The expression to parse, with placeholder symbols for the entities
    // and numbers of the formula.
    std::string expression;
    // The expression to print: "{k}" stands for node slot k and "{#j}" for
    // number slot j.
    std::string print;
    // The placeholder symbols of the entities read, and of the numbers by
    // slot.
    std::vector<std::pair<std::string, EntityPattern>> entities;
    std::vector<std::string> numbers;
    std::uint32_t node_slots{0U};
    // The names in the expression of constants of the parser, such as `pi`,
    // that it reads as parameters. Kept, so that a copy means the same
    // whatever parameters there are by then.
    std::vector<std::string> symbols;

    // Fills `symbols` with those that are parameters now.
    void find_symbols(const Parameters& parameters);

    // Identifies the shape: its target and printed expression without
    // blanks, and its symbols.
    [[nodiscard]] std::string key() const;
};

// The node keys and numbers of one formula of a shape.
struct ShapeValues {
    std::vector<NodeNum> nodes;
    std::vector<double> numbers;
};

struct TemplatedFormula {
    ShapeText text;
    ShapeValues values;
};

// Takes the numbers and node numbers out of a formula's expression, so that
// every formula written the same way, whatever its numbers, shares one
// parse. Names are read as the parser reads them: a parameter or a function
// stays in the shape, an entity becomes node slots. A number that is an
// exponent stays too, so integer powers keep their own operation.
[[nodiscard]] TemplatedFormula templatize(const Entity& target,
                                          std::string_view expression,
                                          const Parameters* parameters,
                                          ThermalNetwork* network);

// A formula that is a number.
[[nodiscard]] TemplatedFormula constant_formula(const Entity& target,
                                                double value);

// A formula template with named slots: `{a}` inside an entity
// (T{a}, GL({a},{b})) is a node slot, `{g}` on its own a number slot. The
// names are listed in slot order.
struct NamedTemplate {
    ShapeText text;
    std::vector<std::string> node_slots;
    std::vector<std::string> number_slots;
};
// Throws std::invalid_argument when the target is not one entity, a slot is
// malformed or a name is both a node and a number slot.
[[nodiscard]] NamedTemplate parse_template(std::string_view target,
                                           std::string_view expression);

// One input of a shape, read by LOAD.
struct ShapeInput {
    enum class Kind : std::uint8_t { Parameter, Entity };
    Kind kind{Kind::Parameter};
    // Into parameter_names / parameter_indices, or into entities.
    std::uint32_t index{0U};
};

// The derivatives of a shape with respect to each of its inputs, in LOAD
// order. An input without a closed-form derivative (a function the lowering
// cannot differentiate) has an empty expression and the reason in `missing`.
struct ShapeDerivatives {
    std::vector<LoweredExpression> lowered;
    std::vector<std::string> missing;

    [[nodiscard]] bool has(std::size_t input) const noexcept {
        return missing[input].empty();
    }
};

// A parsed and lowered formula shape, shared by the formulas of that shape.
struct FormulaShape {
    ShapeText text;
    std::string key;
    // In LOAD order.
    std::vector<ShapeInput> inputs;
    std::vector<std::string> parameter_names;
    std::vector<Index> parameter_indices;
    std::vector<EntityPattern> entities;
    LoweredExpression lowered;
    FormulaKind kind{FormulaKind::Constant};
    // An entity read is the target itself.
    bool reads_target{false};
    const Parameters* parameters{nullptr};
    // The parameters' structure version the shape was built against.
    std::uint64_t parameters_version{0U};
    // The derivatives with respect to each input, lowered on first use.
    mutable std::shared_ptr<const ShapeDerivatives> derivatives;
};

// Parses and lowers a shape. Every name that is not a placeholder must be a
// parameter or, with a network, an existing entity. `display` is the formula
// as written, for the messages. Throws std::invalid_argument.
[[nodiscard]] std::shared_ptr<const FormulaShape> build_shape(
    ShapeText text, const Parameters* parameters, ThermalNetwork* network,
    std::string_view display);

// The derivatives of `shape`, built on the first call for any formula of the
// shape and kept with it.
[[nodiscard]] const ShapeDerivatives& shape_derivatives(
    const FormulaShape& shape);
// The derivative with respect to input `input` (LOAD order). Throws
// std::runtime_error, naming the shape and the input, when it has none.
[[nodiscard]] const LoweredExpression& require_derivative(
    const FormulaShape& shape, std::size_t input);

// A table call of a shape whose argument is a line in the model time,
// rate * time + offset. Both are expressions of the shape's numbers and of
// other parameters.
struct TimedCall {
    std::string table;
    SymEngine::RCP<const SymEngine::Basic> rate;
    SymEngine::RCP<const SymEngine::Basic> offset;
    // What the formula changes by per unit of the table, an expression
    // without the table; null when it follows the table in any other way.
    SymEngine::RCP<const SymEngine::Basic> factor;
    // Whether any of them holds a number of the shape, which differs between
    // its formulas.
    bool own_numbers{false};
    // The parameters that the shape reads, `time` apart, with their symbols.
    std::vector<std::pair<SymEngine::RCP<const SymEngine::Symbol>, std::string>>
        parameters;
};
// The arguments of a table mean count one by one. Parses the shape again.
[[nodiscard]] std::vector<TimedCall> timed_calls(const FormulaShape& shape);

// What `call` is in one formula of `shape`. `factor` is empty unless the
// numbers of the formula alone give it, and are not 0: a parameter may change
// during a solve.
struct TimedLine {
    double rate{0.0};
    double offset{0.0};
    std::optional<double> factor;
};
// Nothing when the rate and the offset have no number.
[[nodiscard]] std::optional<TimedLine> line_in_time(
    const FormulaShape& shape, const TimedCall& call,
    std::span<const double> numbers, const Parameters& parameters);

// The names that the parameters of `shape` have now in `parameters`, which are
// those it was built on or a copy of them. One removed has the name it had when
// the formula was written.
[[nodiscard]] std::vector<std::string> current_names(
    const FormulaShape& shape, const Parameters& parameters);
// The text of `shape` with those names: a formula goes on reading a parameter
// that is renamed, and its text must say so.
[[nodiscard]] ShapeText current_text(const FormulaShape& shape,
                                     const Parameters& parameters);
// The text of a formula that reads the parameters `read`, for another model
// with these `parameters`: a constant of the parser whose name one of them has
// is written as its number.
[[nodiscard]] std::string with_own_constants(std::string_view expression,
                                             std::span<const std::string> read,
                                             const Parameters& parameters);

// The expression of one formula of `shape`. Negative numbers are put in
// parentheses; a node of a submodel is written with the name `names` gives
// its submodel now (T:panel:5, GL(panel:5,12)), and a parameter with the one
// `parameters` gives it, when there are any.
[[nodiscard]] std::string print_expression(const FormulaShape& shape,
                                           std::span<const NodeNum> nodes,
                                           std::span<const double> numbers,
                                           const Nodes* names,
                                           const Parameters* parameters);

}  // namespace detail

}  // namespace pycanha
