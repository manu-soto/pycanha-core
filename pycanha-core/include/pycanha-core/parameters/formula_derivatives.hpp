#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula_program.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha {

class Formulas;

/// The partial derivatives of the formulas a sensitivity depends on, with
/// respect to what each of them reads, compiled once
/// (Formulas::compile_derivatives()) and evaluated at the current model
/// values as often as needed.
/**
 * A formula is kept when it reads one of the selected parameters, a node
 * temperature, or the target of another kept formula. Its partial
 * derivatives are formed with respect to each selected parameter it reads,
 * each node temperature it reads and each target of a kept formula it reads;
 * every other input (a parameter not selected, a coupling, load or capacity
 * no kept formula sets, the target of a callable formula) is a constant to
 * the sensitivities. The formulas come in an order where each one follows
 * every kept formula it reads, so a total derivative is accumulated in one
 * pass. Formulas of one shape share their derivative operations, evaluated
 * a block of formulas at a time, as the formulas themselves are.
 *
 * The derivatives point into the model's values: compile again after a
 * change of the formulas, the parameters' structure or the network's.
 */
class FormulaDerivatives {
  public:
    /// One input of a kept formula with a partial derivative.
    struct Input {
        enum class Kind : std::uint8_t {
            /// A selected parameter: `index` is its position in
            /// parameter_names(). The formula reads it, or a table that is
            /// evaluated at it.
            PARAMETER,
            /// The temperature of node `node`, which no kept formula sets.
            TEMPERATURE,
            /// The target of the kept formula at position `index` of
            /// items(), an earlier one.
            FORMULA,
        };
        Kind kind{Kind::PARAMETER};
        std::uint32_t index{0U};
        /// The node of a TEMPERATURE input.
        NodeKey node{0};
    };

    /// A kept formula: its target and its inputs
    /// inputs()[first, first + count), whose partial derivatives are
    /// values()[first, first + count).
    struct Item {
        Entity target;
        std::uint32_t first{0U};
        std::uint32_t count{0U};
    };

    /// Partial derivatives with respect to a temperature or a formula target
    /// that have no closed form (a function the evaluator cannot
    /// differentiate): they are left out, as zero. A selected parameter
    /// without one makes compile_derivatives() throw instead.
    struct LeftOut {
        std::size_t count{0U};
        /// Why the first one has none.
        std::string example;
    };

    FormulaDerivatives() = default;
    FormulaDerivatives(const FormulaDerivatives&) = delete;
    FormulaDerivatives& operator=(const FormulaDerivatives&) = delete;
    FormulaDerivatives(FormulaDerivatives&&) noexcept = default;
    FormulaDerivatives& operator=(FormulaDerivatives&&) noexcept = default;
    ~FormulaDerivatives() = default;

    /// The selected parameters, in the order given to
    /// compile_derivatives().
    [[nodiscard]] const std::vector<std::string>& parameter_names()
        const noexcept {
        return _parameter_names;
    }
    [[nodiscard]] std::span<const Item> items() const noexcept {
        return _items;
    }
    [[nodiscard]] std::span<const Input> inputs() const noexcept {
        return _inputs;
    }
    /// The partial derivatives of the last evaluate(), in the order of
    /// inputs().
    [[nodiscard]] std::span<const double> values() const noexcept {
        return _values;
    }
    [[nodiscard]] const LeftOut& left_out() const noexcept { return _left_out; }
    /// Whether a kept formula reads a node temperature, directly or through
    /// another kept formula.
    [[nodiscard]] bool reads_temperatures() const noexcept {
        return _reads_temperatures;
    }

    /// Evaluates every partial derivative at the current model values.
    void evaluate();

  private:
    friend class Formulas;

    std::vector<std::string> _parameter_names;
    std::vector<Item> _items;
    std::vector<Input> _inputs;
    std::vector<double> _values;
    LeftOut _left_out;
    bool _reads_temperatures{false};
    detail::FormulaProgram _program;
    // By what a derivative with respect to the value of a table evaluated at
    // a parameter is multiplied, to be the one with respect to that
    // parameter: the slope of the table there.
    struct TableSlope {
        std::size_t value{0U};
        const Table* table{nullptr};
        const double* argument{nullptr};
    };
    std::vector<TableSlope> _table_slopes;
};

}  // namespace pycanha
