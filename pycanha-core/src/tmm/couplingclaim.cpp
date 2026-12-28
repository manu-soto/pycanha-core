// claim_radiative_couplings(). Apart from networkmerge.cpp, whose merge loops
// the compiler inlines less when other code shares their file.

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/couplingsources.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace pycanha::detail {

namespace {

using SpMat = CouplingMatrices::SparseRowMatrix;
using StorageIndex = CouplingMatrices::StorageIndex;

// Whether a compressed upper-triangular matrix has an entry at (row, col).
[[nodiscard]] bool has_entry(const SpMat& matrix, Index row, Index col) {
    const std::span<const StorageIndex> outer(
        matrix.outerIndexPtr(), to_sizet(matrix.outerSize()) + 1U);
    const std::span<const StorageIndex> inner(matrix.innerIndexPtr(),
                                              to_sizet(matrix.nonZeros()));
    const auto begin = to_sizet(outer[to_sizet(row)]);
    const auto end = to_sizet(outer[to_sizet(row) + 1U]);
    return std::ranges::binary_search(inner.subspan(begin, end - begin),
                                      static_cast<StorageIndex>(col));
}

}  // namespace

// One call of claim_radiative_couplings().
class CouplingClaim {
  public:
    CouplingClaim(ThermalMathematicalModel& tmm, const SpMat& computed,
                  Origin source, ExistingValues values)
        : _tmm(&tmm), _computed(&computed), _source(source), _values(values) {}

    ExistingCouplingReport run() {
        CouplingMatrices& matrices = _tmm->network().radiative_matrices();
        const Index diff_count = matrices.sparse_dd().rows();
        // Where the first row and column of each block are in `computed`.
        const std::array<std::pair<Index, Index>, 3> offsets{
            {{0, 0}, {0, diff_count}, {diff_count, diff_count}}};
        for (std::size_t block = 0; block < offsets.size(); ++block) {
            const auto block_id = static_cast<int>(block);
            matrices.compress_block(block_id);
            claim_block(matrices.block(block_id), matrices.sources_of(block_id),
                        offsets.at(block));
        }
        if (_values == ExistingValues::replace_all) {
            delete_formulas();
        }
        return _report;
    }

  private:
    // Meets every coupling of a higher rank in one block, whose first row
    // and column are at `offset` in the computed pairs, that is one of them.
    void claim_block(const SpMat& block, CouplingSources& sources,
                     const std::pair<Index, Index>& offset) {
        const auto stored = to_sizet(block.nonZeros());
        const std::span<const StorageIndex> outer(
            block.outerIndexPtr(), to_sizet(block.outerSize()) + 1U);
        const std::span<const StorageIndex> inner(block.innerIndexPtr(),
                                                  stored);
        const std::span<const double> couplings(block.valuePtr(), stored);
        std::size_t row = 0U;
        for (std::size_t position = sources.find_other(_source, 0U);
             position < stored;
             position = sources.find_other(_source, position + 1U)) {
            Origin& made_by = sources._origins[position];
            if (may_overwrite(_source, origin_in(made_by))) {
                continue;
            }
            while (to_sizet(outer[row + 1U]) <= position) {
                ++row;
            }
            if (has_entry(*_computed, to_idx(row) + offset.first,
                          Index{inner[position]} + offset.second)) {
                meet(made_by, couplings[position]);
            }
        }
    }

    // Applies the option to one coupling, as a rebuild does.
    void meet(Origin& made_by, double value) {
        if (_values == ExistingValues::replace_all ||
            (_values == ExistingValues::replace_zero && value == 0.0)) {
            made_by = with_mark_of(_source, made_by);
            ++_report.values_replaced;
        } else if (rank(origin_in(made_by)) == OriginRank::user) {
            ++_report.user_values_kept;
        } else {
            ++_report.file_values_kept;
        }
    }

    // Deletes the formulas of the user or a file on the computed pairs.
    void delete_formulas() {
        Formulas& formulas = _tmm->formulas();
        const Nodes& nodes = _tmm->nodes();
        nodes.ensure_node_map();
        std::vector<Entity> targets;
        for (const auto formula : formulas._order) {
            if (!formulas.is_alive(formula) ||
                may_overwrite(_source,
                              formulas._batches[formula.batch].origin)) {
                continue;
            }
            const Entity target = formulas.target_of(formula);
            if (target.type() != EntityType::gr) {
                continue;
            }
            const auto first = nodes.lookup_key(target.key_1());
            const auto second = nodes.lookup_key(target.key_2());
            if (first.has_value() && second.has_value() &&
                has_entry(*_computed, std::min(*first, *second),
                          std::max(*first, *second))) {
                targets.push_back(target);
            }
        }
        for (const Entity& target : targets) {
            formulas.remove_formula(target);
        }
        _report.formulas_deleted = targets.size();
        if (!targets.empty()) {
            SPDLOG_LOGGER_DEBUG(get_logger(),
                                "Formulas deleted for the {} couplings: {}",
                                to_string(_source), names_of(targets));
        }
    }

    [[nodiscard]] static std::string names_of(std::span<const Entity> targets) {
        return std::accumulate(targets.begin(), targets.end(), std::string(),
                               [](std::string text, const Entity& target) {
                                   text += (text.empty() ? "" : ", ");
                                   text += target.string_representation();
                                   return text;
                               });
    }

    ThermalMathematicalModel* _tmm;
    const SpMat* _computed;
    Origin _source;
    ExistingValues _values;
    ExistingCouplingReport _report;
};

ExistingCouplingReport claim_radiative_couplings(
    ThermalMathematicalModel& tmm, const SpMat& computed, Origin source,
    const ExistingCouplingOptions& options) {
    const auto num_nodes = std::ssize(tmm.nodes().T_vector);
    if (computed.rows() != num_nodes || computed.cols() != num_nodes ||
        !computed.isCompressed()) {
        throw std::invalid_argument(
            "claim_radiative_couplings: the computed couplings do not match "
            "the nodes of the model");
    }
    tmm.network().synchronize_structure();
    return CouplingClaim(tmm, computed, source, options.values).run();
}

}  // namespace pycanha::detail
