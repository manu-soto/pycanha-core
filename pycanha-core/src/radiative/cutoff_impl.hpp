#pragma once

// src-private side of the coupling cut-off (public entry point and rule in
// pycanha-core/radiative/cutoff.hpp and settings.hpp).

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "pair_walk.hpp"
#include "pycanha-core/radiative/cutoff.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/settings.hpp"

namespace pycanha::radiative::detail {

// Throws std::invalid_argument unless the fraction is in [0, 1). Called where
// a configuration enters (the accumulator constructors) so a bad value fails
// before anything is traced, not when the result is assembled.
void validate_cutoff(const CouplingCutoff& cutoff);

// cut_couplings() with the worker count pinned: 0 picks it from the matrix
// size, 1 runs inline. The result does not depend on it, which is what the
// tests check through this overload.
CutoffSummary cut_couplings(SparseMatrix& matrix, const CouplingCutoff& cutoff,
                            Eigen::Index space_node, unsigned threads);

// Applies an AfterCombining `cutoff` to an assembled VF or exchange result
// and records what it removed in `stats`. Does nothing, and touches nothing,
// when the cut-off is off or works at the other stage.
void apply_cutoff(SparseMatrix& matrix, const CouplingCutoff& cutoff,
                  TraceStats& stats, unsigned threads);

// The BeforeCombining stage. Every face ranks its own row of accumulated
// cells: the estimates of its couplings to the faces, itself included, all in
// the one scale of that row, so the integer cells rank and sum exactly. The
// walk that combines the two estimates of a pair then counts an estimate its
// face gave up as 0. What a face gives up is a prefix of its ranked order,
// so it is kept as the first estimate the face keeps: one key per face, and
// one comparison per estimate in the walk.
class DirectionalCut {
  public:
    // Gives up nothing.
    DirectionalCut() = default;

    // Ranks every row of `cells` (DenseCells or SparseCells). Gives up
    // nothing unless `cutoff` is on and works at the BeforeCombining stage.
    template <typename Cells>
    DirectionalCut(const Cells& cells, std::size_t faces,
                   const CouplingCutoff& cutoff, unsigned threads);

    [[nodiscard]] bool active() const noexcept { return !_keys.empty(); }

    // Whether `face` gave up its estimate `cell` of the coupling to
    // `partner`. An empty cell is no estimate and is never given up.
    [[nodiscard]] bool drops(std::size_t face, std::size_t partner,
                             std::uint64_t cell) const noexcept {
        if (_keys.empty() || cell == 0) {
            return false;
        }
        const Key& key = _keys[face];
        return cell < key.cell || (cell == key.cell && partner < key.column);
    }

    // Writes what the faces gave up into `stats`: the number of estimates and
    // the sum of their values, face f's cells counting `scale[f] *
    // inv_scale` each (the factor its own assembly turns a cell into a
    // stored value with). Leaves `stats` alone when inactive.
    void record(std::span<const double> scale, double inv_scale,
                TraceStats& stats) const;

  private:
    // An estimate as its face ranks it.
    using Estimate = std::pair<std::uint64_t, std::size_t>;
    // The first estimate the face keeps, in ranked order.
    struct Key {
        std::uint64_t cell = 0;
        std::size_t column = 0;
    };

    void rank(std::size_t row, std::vector<Estimate>& estimates,
              const CouplingCutoff& cutoff);

    static void row_estimates(const DenseCells<std::uint32_t>& cells,
                              std::size_t row, std::size_t faces,
                              std::vector<Estimate>& estimates);
    static void row_estimates(const DenseCells<std::uint64_t>& cells,
                              std::size_t row, std::size_t faces,
                              std::vector<Estimate>& estimates);
    static void row_estimates(const SparseCells& cells, std::size_t row,
                              std::size_t faces,
                              std::vector<Estimate>& estimates);

    std::vector<Key> _keys;
    std::vector<std::uint64_t> _given_up_cells;
    std::vector<std::uint64_t> _given_up_counts;
};

template <typename Cells>
DirectionalCut::DirectionalCut(const Cells& cells, std::size_t faces,
                               const CouplingCutoff& cutoff, unsigned threads) {
    if (cutoff.fraction == 0.0 ||
        cutoff.stage != CutoffStage::BeforeCombining || faces == 0) {
        return;
    }
    _keys.assign(faces, Key{});
    _given_up_cells.assign(faces, 0);
    _given_up_counts.assign(faces, 0);
    parallel_for_index(faces, threads, [&](std::size_t row) {
        std::vector<Estimate> estimates;
        row_estimates(cells, row, faces, estimates);
        rank(row, estimates, cutoff);
    });
}

}  // namespace pycanha::radiative::detail
