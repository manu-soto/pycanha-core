#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "linearized_network.hpp"
#include "pycanha-core/globals.hpp"

namespace pycanha::solvers::detail {

/// ESATAN-TMS's iteration of a Crank-Nicolson time step (iteration_method =
/// ESATAN): node by node, on the couplings as the model holds them.
/**
 * Per step, from the temperatures T^n, the boundary temperatures, the loads
 * Q^n and the capacities C^n at its start, a node with C^n > 0 has capacity
 * and the others are balanced:
 * - f^n_i = Q^n_i + sum_j GL_ij (T^n_j - T^n_i) + sigma sum_j GR_ij
 *   (T^n_j^4 - T^n_i^4) for each node with capacity;
 * - the first iterate is a forward step: each node with capacity, in
 *   ascending node number, P_i = (C_i/dt T^n_i + Q_i + sum_j g_ij T^n_j) /
 *   (C_i/dt + sum_j g_ij), with g = GL, or for a radiative coupling
 *   GR sigma (T^n_i^2 + T^n_j^2)(T^n_i + T^n_j); then each node without in
 *   balance with the latest P: P_k = (Q_k + sum_j GL_kj P_j) / sum_j GL_kj,
 *   or, when it radiates, the root of its balance (below).
 *
 * Iteration k = 1, 2, ... is a Gauss-Seidel sweep, the nodes with capacity
 * in ascending node number and then those without, with the current loads,
 * capacities and boundary temperatures:
 *   (T_i - T^n_i) / dt = (f^n_i / C^n_i + f_i / C_i) / 2  and  0 = f_k,
 * the rates of change at both ends of the step, each with its own capacity
 * (C_i the current one), with the radiation of f_i linearised at the node's
 * current temperature t
 * against the cube S it stored at its last update:
 *   sigma GR (T_j^4 - T_i^4) ~ sigma GR (T_j^4 + 3 t S - 4 S T_i).
 * After its update a node stores S = T_i^3, so that S = t^3 and this is the
 * tangent of the radiation, except after an extrapolated iteration. The cubes
 * start from the first iterate as the first iteration finds it. A node
 * without capacity that radiates is not linearised: its balance
 *   Q_k + sum_j GL_kj (T_j - T_k) + sigma sum_j GR_kj (T_j^4 - T_k^4) = 0
 * is solved for T_k (Newton's method to rounding), in the forward step and
 * in every sweep.
 *
 * Every fourth iteration (k = 4, 8, 12, ...) is extrapolated node by node
 * with Aitken's formula from the last three iterates, x_{k+1} = x_k + d1 /
 * (1 - d1/d0) with d1 = g - x_k and d0 = x_k - x_{k-1}, where g is the
 * sweep's result, for a node whose iterates
 * rise, d0 > 0 and d1 > 0, whether its changes shrink or grow. The factor
 * 1 / (1 - d1/d0) is capped at largest_factor (from d1/d0 = 10/11 on, a
 * growing change included). A node whose iterates fall, or change direction,
 * keeps g. The cubes keep the sweep's values. A node without capacity and
 * without couplings keeps its temperature.
 *
 * A one-way coupling G from node u to node d enters the balance of d alone,
 * as a conductance G to u does: in f^n, in the forward step and in every
 * sweep. The balance of u does not see it.
 *
 * Temperatures are absolute [K]; sigma is the value of the last
 * set_stefan_boltzmann() (STF_BOLTZ until then).
 */
class EsatanIteration {
  public:
    using Vector = Eigen::VectorXd;
    using ConstRef = Eigen::Ref<const Vector>;

    /// Every extrapolation_interval-th iteration is extrapolated (4, 8, ...).
    static constexpr int extrapolation_interval = 4;
    /// The largest factor of the extrapolation, 1 / (1 - d1/d0).
    static constexpr double largest_factor = 11.0;

    /// Index tables of the couplings of the nd diffusive nodes. The
    /// matrices must keep their pattern (the solver is initialised again
    /// when it changes); their values are read at every use. The one-way
    /// couplings are read when they are given (not null).
    EsatanIteration(const NetworkCouplings& couplings, Index nd);

    /// The Stefan-Boltzmann constant of the next begin_step() and iterate().
    void set_stefan_boltzmann(double sigma) noexcept { _sigma = sigma; }

    /// The start of a step of dt [s]: f^n and the forward step from the
    /// temperatures `t`, boundary temperatures `tb`, loads `q` (diffusive
    /// nodes, without the solver's linearisation terms) and capacities `c`.
    void begin_step(const ConstRef& t, const ConstRef& tb, const ConstRef& q,
                    const ConstRef& c, double dt);

    /// The forward step of the last begin_step(): the first iterate.
    [[nodiscard]] const Vector& first_iterate() const noexcept {
        return _first;
    }

    /// Iteration k (from 1) of the step: `t` holds the iterate x_k and
    /// receives x_{k+1}, `change` x_{k+1} - x_k. Returns the largest
    /// |change| (0 without diffusive nodes).
    double iterate(int k, Eigen::Ref<Vector> t, const ConstRef& tb,
                   const ConstRef& q, const ConstRef& c, Vector& change);

    /// Memory of the index tables and vectors [bytes].
    [[nodiscard]] std::int64_t bytes() const noexcept;

  private:
    // The couplings of each diffusive node to the other diffusive nodes in
    // an upper-triangle matrix, both triangles: node i's neighbours are
    // node[start[i] .. start[i + 1]), with their position in the matrix's
    // values.
    struct Neighbours {
        std::vector<std::size_t> start;
        std::vector<Index> node;
        std::vector<std::size_t> slot;
    };

    // The sums of the couplings of one node at the given temperatures.
    struct Sums {
        double conductance = 0.0;   // sum GL
        double conductive = 0.0;    // sum GL T_j
        double radiative = 0.0;     // sum GR
        double radiative_t4 = 0.0;  // sum GR T_j^4
    };

    [[nodiscard]] static Neighbours neighbours_of(const SparseMatrix& upper,
                                                  Index nd);
    [[nodiscard]] Sums sums_at(Index i, const ConstRef& t,
                               const ConstRef& tb) const;
    [[nodiscard]] static double radiating_load(double load, const Sums& sums,
                                               double sigma) noexcept;
    void forward_step(const ConstRef& q, const ConstRef& c);
    [[nodiscard]] double start_flux(Index i, const ConstRef& q) const;
    void update(Index i, Eigen::Ref<Vector> t, const ConstRef& tb,
                const ConstRef& q, const ConstRef& c);
    void extrapolate(Eigen::Ref<Vector> t) const;

    NetworkCouplings _couplings;
    Neighbours _conductive;
    Neighbours _radiative;
    Index _nd = 0;
    double _dt = 0.0;
    double _sigma = STF_BOLTZ;

    // The nodes with capacity at the start of the step, then those without.
    std::vector<Index> _order;
    std::vector<bool> _has_capacity;
    // T^n, the boundary temperatures at the start of the step, f^n, C^n and
    // the forward step.
    Vector _t_start;
    Vector _tb_start;
    Vector _f_start;
    Vector _c_start;
    Vector _first;
    // The cube each node stored at its last update.
    Vector _cube;
    // x_{k-1} and x_k of the current iteration.
    Vector _previous;
    Vector _current;
};

}  // namespace pycanha::solvers::detail
