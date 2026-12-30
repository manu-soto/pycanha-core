#include "pycanha-core/parameters/formula_derivatives.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "pycanha-core/parameters/formula_program.hpp"

namespace pycanha {

namespace {

// As Formulas::run_alone: a block's loops cost more than they save on fewer
// formulas.
constexpr std::uint32_t block_run_minimum = 4U;

}  // namespace

void FormulaDerivatives::evaluate() {
    // Every run writes partial derivatives, which no derivative reads, so
    // the runs are independent and each may go a block at a time.
    const detail::ProgramView program = _program.view();
    for (const auto& run : _program.runs()) {
        if (run.count >= block_run_minimum) {
            for (std::size_t begin = 0U; begin < run.count;
                 begin += detail::block_formulas) {
                detail::run_block(program, run, begin,
                                  std::min<std::size_t>(detail::block_formulas,
                                                        run.count - begin),
                                  program.columns.first(program.column_count),
                                  program.scratch.first(program.scratch_count));
            }
        } else if (run.count > 0U) {
            static_cast<void>(detail::run_formulas(program, run));
        }
    }
    for (const auto& [value, table, argument] : _table_slopes) {
        _values[value] *= table->slope(*argument);
    }
}

}  // namespace pycanha
