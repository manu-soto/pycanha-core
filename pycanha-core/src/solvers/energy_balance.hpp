#pragma once

// The energy balance of the diffusive nodes at given temperatures, read from
// the coupling matrices themselves (not from a linearisation): what a
// converged solution must bring to zero, node by node and in total.

#include <Eigen/Core>
#include <Eigen/Sparse>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"

namespace pycanha::solvers::detail {

struct BalanceInputs {
    // Diffusive x diffusive upper triangles and diffusive x boundary blocks,
    // as the solvers hold them.
    const Eigen::SparseMatrix<double, Eigen::RowMajor>* conductive = nullptr;
    const Eigen::SparseMatrix<double, Eigen::RowMajor>* conductive_boundary =
        nullptr;
    const Eigen::SparseMatrix<double, Eigen::RowMajor>* radiative = nullptr;
    const Eigen::SparseMatrix<double, Eigen::RowMajor>* radiative_boundary =
        nullptr;
    // nullptr: no one-way couplings.
    const OneWayMatrices* one_way = nullptr;
    double stefan_boltzmann = 0.0;
};

// Net heat flowing into each diffusive node, and the heat through it.
struct EnergyBalance {
    // Q_i + sum_j (heat flowing into i from j) [W]: zero at a steady state.
    Eigen::VectorXd net;
    // |Q_i| + sum_j |heat flowing between i and j| [W]: the scale of node
    // i's balance.
    Eigen::VectorXd through;
    // The rounding error net carries [W]: a few units in the last place of
    // the products g T it is the difference of.
    Eigen::VectorXd rounding;
    // Heat flowing from the diffusive nodes into the boundary nodes [W].
    double to_boundary = 0.0;
    // Heat entering or leaving the diffusive nodes, each term counted by its
    // size: loads, flows from and to boundary nodes, one-way flows [W].
    double external = 0.0;
};

[[nodiscard]] EnergyBalance energy_balance(
    const BalanceInputs& inputs, const Eigen::Ref<const Eigen::VectorXd>& td,
    const Eigen::Ref<const Eigen::VectorXd>& tb,
    const Eigen::Ref<const Eigen::VectorXd>& qd);

// The largest residual of a balance relative to its node's own scale: the
// node and the ratio |net_i| / (through_i + floor), floor a billionth of
// the largest through_j, so that a node through which almost no heat flows
// is judged against the model's scale instead of nothing. A net flow within
// its rounding error counts as zero, and one that is NaN is the largest.
struct RelativeResidual {
    Index node = -1;
    double value = 0.0;
};

[[nodiscard]] RelativeResidual largest_relative_residual(
    const EnergyBalance& balance);

}  // namespace pycanha::solvers::detail
