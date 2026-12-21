#include "energy_balance.hpp"

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <cmath>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"

namespace pycanha::solvers::detail {

namespace {

using RowMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;

// Flow g (x_j - x_i) between the diffusive nodes of an upper triangle, x the
// temperature (conduction) or sigma T^4 (radiation).
void add_domain(const RowMatrix* matrix, const Eigen::VectorXd& x,
                EnergyBalance& balance) {
    if (matrix == nullptr) {
        return;
    }
    for (Index row = 0; row < matrix->outerSize(); ++row) {
        for (RowMatrix::InnerIterator it(*matrix, row); it; ++it) {
            const Index column = it.col();
            if (column == row || column >= x.size()) {
                continue;
            }
            const double flow = it.value() * (x(column) - x(row));
            balance.net(row) += flow;
            balance.net(column) -= flow;
            balance.through(row) += std::abs(flow);
            balance.through(column) += std::abs(flow);
        }
    }
}

// Flow g (x_b - x_i) from boundary node b into diffusive node i.
void add_boundary(const RowMatrix* matrix, const Eigen::VectorXd& x_domain,
                  const Eigen::VectorXd& x_boundary, EnergyBalance& balance) {
    if (matrix == nullptr) {
        return;
    }
    for (Index row = 0; row < matrix->outerSize(); ++row) {
        for (RowMatrix::InnerIterator it(*matrix, row); it; ++it) {
            const double flow =
                it.value() * (x_boundary(it.col()) - x_domain(row));
            balance.net(row) += flow;
            balance.through(row) += std::abs(flow);
            balance.to_boundary -= flow;
            balance.external += std::abs(flow);
        }
    }
}

// A one-way coupling carries g (T_u - T_d) into its downstream node only.
void add_one_way(const RowMatrix& matrix, const Eigen::VectorXd& upstream,
                 const Eigen::VectorXd& td, EnergyBalance& balance) {
    for (Index row = 0; row < matrix.outerSize(); ++row) {
        for (RowMatrix::InnerIterator it(matrix, row); it; ++it) {
            const double flow = it.value() * (upstream(it.col()) - td(row));
            balance.net(row) += flow;
            balance.through(row) += std::abs(flow);
            balance.external += std::abs(flow);
        }
    }
}

}  // namespace

EnergyBalance energy_balance(const BalanceInputs& inputs,
                             const Eigen::Ref<const Eigen::VectorXd>& td,
                             const Eigen::Ref<const Eigen::VectorXd>& tb,
                             const Eigen::Ref<const Eigen::VectorXd>& qd) {
    EnergyBalance balance;
    balance.net = qd;
    balance.through = qd.cwiseAbs();
    balance.external = balance.through.sum();
    const Eigen::VectorXd t_domain = td;
    const Eigen::VectorXd t_boundary = tb;
    add_domain(inputs.conductive, t_domain, balance);
    add_boundary(inputs.conductive_boundary, t_domain, t_boundary, balance);
    if (inputs.radiative != nullptr || inputs.radiative_boundary != nullptr) {
        const Eigen::VectorXd e_domain =
            inputs.stefan_boltzmann * t_domain.array().square().square();
        const Eigen::VectorXd e_boundary =
            inputs.stefan_boltzmann * t_boundary.array().square().square();
        add_domain(inputs.radiative, e_domain, balance);
        add_boundary(inputs.radiative_boundary, e_domain, e_boundary, balance);
    }
    if (inputs.one_way != nullptr) {
        add_one_way(inputs.one_way->domain, t_domain, t_domain, balance);
        add_one_way(inputs.one_way->boundary, t_boundary, t_domain, balance);
    }
    return balance;
}

RelativeResidual largest_relative_residual(const EnergyBalance& balance) {
    RelativeResidual largest;
    if (balance.net.size() == 0) {
        return largest;
    }
    constexpr double floor_share = 1e-9;
    const double floor = floor_share * balance.through.maxCoeff();
    for (Index node = 0; node < balance.net.size(); ++node) {
        const double scale = balance.through(node) + floor;
        const double ratio =
            scale > 0.0 ? std::abs(balance.net(node)) / scale : 0.0;
        if (ratio > largest.value || largest.node < 0) {
            largest = {.node = node, .value = ratio};
        }
    }
    return largest;
}

}  // namespace pycanha::solvers::detail
