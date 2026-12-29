#pragma once

#include <Eigen/Core>

#include "pycanha-core/globals.hpp"

namespace pycanha::solvers::detail {

/// The largest magnitude of `values`, and in `row` where it is: NaN when any
/// of them is NaN, so that no tolerance accepts it. Eigen's maxCoeff() alone
/// passes over a NaN that is not the first value. 0 for no values.
[[nodiscard]] inline double largest_magnitude(
    const Eigen::Ref<const Eigen::VectorXd>& values, Index* row = nullptr) {
    Index at = 0;
    const double largest =
        values.size() > 0 ? values.cwiseAbs().maxCoeff<Eigen::PropagateNaN>(&at)
                          : 0.0;
    if (row != nullptr) {
        *row = at;
    }
    return largest;
}

}  // namespace pycanha::solvers::detail
