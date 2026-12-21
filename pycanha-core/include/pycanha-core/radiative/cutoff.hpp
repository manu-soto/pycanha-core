#pragma once

#include <Eigen/Core>
#include <cstdint>

#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/settings.hpp"

namespace pycanha::radiative {

// What cut_couplings() took out of a matrix.
struct CutoffSummary {
    // Stored couplings removed.
    std::uint64_t removed = 0;
    // Sum of their values, in the matrix's own unit (m^2 for the VF and the
    // exchange results).
    double removed_total = 0.0;
};

// Applies the coupling cut-off rule of CouplingCutoff (settings.hpp) to an
// upper-triangular coupling matrix, in place, at the AfterCombining stage
// whatever `cutoff.stage` says (a matrix no longer holds the two estimates of
// a pair). The accumulators apply the rule to their own rows through
// AccumConfig::cutoff; this entry point is for a matrix built some other way,
// typically the node matrix aggregate_matrix() condenses from a face result.
// Cutting a node matrix ranks whole node couplings, so a node pair goes or
// stays as one; ranking faces instead, as the accumulators and ESATAN-TMS do,
// may lower a node coupling through some of its face pairs without removing
// it.
//
// Two layouts are accepted:
//  - rows x (rows + num_virtual_columns), the layout of the VF and exchange
//    results: the bucket columns are never ranked or cut, and the removed
//    value is booked in the lost or the space column, as `remainder` says;
//  - rows x rows: a node matrix. `space_node`, when given (>= 0), is the
//    row of the space node: its couplings are kept and never counted, and
//    the Space remainder is booked on them. Without bucket columns the Lost
//    remainder has nowhere to go and the removed value simply leaves the
//    matrix; the Space remainder then needs `space_node`.
//
// Entries below the diagonal are refused (std::invalid_argument), as are a
// fraction outside [0, 1), a value that is not finite, and a `space_node`
// out of range or given with the bucket layout. A fraction of 0 returns at
// once and leaves the matrix untouched.
CutoffSummary cut_couplings(SparseMatrix& matrix, const CouplingCutoff& cutoff,
                            Eigen::Index space_node = -1);

}  // namespace pycanha::radiative
