#include "esatan_iteration.hpp"

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "linearized_network.hpp"
#include "memory.hpp"
#include "pycanha-core/globals.hpp"

namespace pycanha::solvers::detail {

namespace {

double fourth(double t) {
    const double square = t * t;
    return square * square;
}

// sigma GR (Ti^2 + Tj^2)(Ti + Tj): the radiative exchange written as a
// conductance between two absolute temperatures.
double radiative_conductance(double sigma, double coupling, double ti,
                             double tj) {
    return sigma * coupling * ((ti * ti) + (tj * tj)) * (ti + tj);
}

std::span<const double> values_of(const SparseMatrix& matrix) {
    return {matrix.valuePtr(), to_sizet(matrix.nonZeros())};
}

// The temperature T > 0 of a node without capacity that radiates, from its
// balance a T^4 + b T = c (a = sigma sum GR, b = sum G, c = Q + sum G T_j +
// sigma sum GR T_j^4, with c > 0), by Newton's method from t. The left side
// grows and is convex for T > 0, so the steps shrink from any start above
// zero; they stop when one no longer does (the root to rounding).
double balanced_temperature(double a, double b, double c, double t) {
    constexpr int max_steps = 100;
    if (!(t > 0.0)) {
        // Above the root: a T^4 <= c and b T <= c there.
        t = std::sqrt(std::sqrt(c / a));
        if (b > 0.0) {
            t = std::min(t, c / b);
        }
    }
    double last = std::numeric_limits<double>::infinity();
    for (int n = 0; n < max_steps; ++n) {
        const double t3 = t * t * t;
        const double step = ((a * t3 * t) + (b * t) - c) / ((4.0 * a * t3) + b);
        if (!(std::abs(step) < last)) {
            break;
        }
        t -= step;
        last = std::abs(step);
    }
    return t;
}

}  // namespace

EsatanIteration::EsatanIteration(const NetworkCouplings& couplings, Index nd)
    : _couplings(couplings),
      _conductive(neighbours_of(*couplings.conductive, nd)),
      _radiative(neighbours_of(*couplings.radiative, nd)),
      _nd(nd),
      _t_start(Vector::Zero(nd)),
      _tb_start(Vector::Zero(couplings.conductive_boundary->cols())),
      _f_start(Vector::Zero(nd)),
      _c_start(Vector::Zero(nd)),
      _first(Vector::Zero(nd)),
      _cube(Vector::Zero(nd)),
      _earlier(Vector::Zero(nd)),
      _previous(Vector::Zero(nd)),
      _current(Vector::Zero(nd)) {
    _order.reserve(to_sizet(nd));
    _has_capacity.assign(to_sizet(nd), false);
}

EsatanIteration::Neighbours EsatanIteration::neighbours_of(
    const SparseMatrix& upper, Index nd) {
    const auto rows = to_sizet(nd);
    const std::span<const int> outer(upper.outerIndexPtr(), rows + 1);
    const std::span<const int> inner(upper.innerIndexPtr(),
                                     to_sizet(upper.nonZeros()));
    Neighbours table;
    table.start.assign(rows + 1, 0);
    for (std::size_t row = 0; row < rows; ++row) {
        for (auto k = to_sizet(outer[row]); k < to_sizet(outer[row + 1]); ++k) {
            const auto col = to_sizet(inner[k]);
            if (col != row) {
                ++table.start[row + 1];
                ++table.start[col + 1];
            }
        }
    }
    for (std::size_t row = 1; row <= rows; ++row) {
        table.start[row] += table.start[row - 1];
    }
    table.node.resize(table.start.back());
    table.slot.resize(table.start.back());
    // Row by row: each node gets its lower neighbours (from the rows above)
    // before its upper ones (its own row), in ascending order.
    std::vector<std::size_t> next(table.start.begin(), table.start.end() - 1);
    for (std::size_t row = 0; row < rows; ++row) {
        for (auto k = to_sizet(outer[row]); k < to_sizet(outer[row + 1]); ++k) {
            const auto col = to_sizet(inner[k]);
            if (col == row) {
                continue;
            }
            for (const auto& [from, to] : {std::pair{row, col}, {col, row}}) {
                const std::size_t position = next[from]++;
                table.node[position] = to_idx(to);
                table.slot[position] = k;
            }
        }
    }
    return table;
}

EsatanIteration::Sums EsatanIteration::sums_at(Index i, const ConstRef& t,
                                               const ConstRef& tb) const {
    Sums sums;
    const auto row = to_sizet(i);
    const std::span<const double> conductive =
        values_of(*_couplings.conductive);
    for (std::size_t p = _conductive.start[row]; p < _conductive.start[row + 1];
         ++p) {
        const double coupling = conductive[_conductive.slot[p]];
        sums.conductance += coupling;
        sums.conductive += coupling * t(_conductive.node[p]);
    }
    for (SparseMatrix::InnerIterator it(*_couplings.conductive_boundary, i); it;
         ++it) {
        sums.conductance += it.value();
        sums.conductive += it.value() * tb(it.col());
    }
    if (_couplings.one_way != nullptr) {
        for (SparseMatrix::InnerIterator it(*_couplings.one_way, i); it; ++it) {
            sums.conductance += it.value();
            sums.conductive += it.value() * t(it.col());
        }
        for (SparseMatrix::InnerIterator it(*_couplings.one_way_boundary, i);
             it; ++it) {
            sums.conductance += it.value();
            sums.conductive += it.value() * tb(it.col());
        }
    }
    const std::span<const double> radiative = values_of(*_couplings.radiative);
    for (std::size_t p = _radiative.start[row]; p < _radiative.start[row + 1];
         ++p) {
        const double coupling = radiative[_radiative.slot[p]];
        sums.radiative += coupling;
        sums.radiative_t4 += coupling * fourth(t(_radiative.node[p]));
    }
    for (SparseMatrix::InnerIterator it(*_couplings.radiative_boundary, i); it;
         ++it) {
        sums.radiative += it.value();
        sums.radiative_t4 += it.value() * fourth(tb(it.col()));
    }
    return sums;
}

void EsatanIteration::begin_step(const ConstRef& t, const ConstRef& tb,
                                 const ConstRef& q, const ConstRef& c,
                                 double dt) {
    _dt = dt;
    _t_start = t;
    _tb_start = tb;
    _c_start = c;
    _order.clear();
    for (Index i = 0; i < _nd; ++i) {
        _has_capacity[to_sizet(i)] = c(i) > 0.0;
        if (c(i) > 0.0) {
            _order.push_back(i);
        }
    }
    for (Index i = 0; i < _nd; ++i) {
        if (!_has_capacity[to_sizet(i)]) {
            _order.push_back(i);
        }
    }
    for (Index i = 0; i < _nd; ++i) {
        _f_start(i) = _has_capacity[to_sizet(i)] ? start_flux(i, q) : 0.0;
    }
    forward_step(q, c);
}

// f^n_i, coupling by coupling.
double EsatanIteration::start_flux(Index i, const ConstRef& q) const {
    const auto row = to_sizet(i);
    const double ti = _t_start(i);
    const double ti4 = fourth(ti);
    double flux = q(i);
    const std::span<const double> conductive =
        values_of(*_couplings.conductive);
    for (std::size_t p = _conductive.start[row]; p < _conductive.start[row + 1];
         ++p) {
        flux += conductive[_conductive.slot[p]] *
                (_t_start(_conductive.node[p]) - ti);
    }
    for (SparseMatrix::InnerIterator it(*_couplings.conductive_boundary, i); it;
         ++it) {
        flux += it.value() * (_tb_start(it.col()) - ti);
    }
    if (_couplings.one_way != nullptr) {
        for (SparseMatrix::InnerIterator it(*_couplings.one_way, i); it; ++it) {
            flux += it.value() * (_t_start(it.col()) - ti);
        }
        for (SparseMatrix::InnerIterator it(*_couplings.one_way_boundary, i);
             it; ++it) {
            flux += it.value() * (_tb_start(it.col()) - ti);
        }
    }
    const std::span<const double> radiative = values_of(*_couplings.radiative);
    for (std::size_t p = _radiative.start[row]; p < _radiative.start[row + 1];
         ++p) {
        flux += _sigma * radiative[_radiative.slot[p]] *
                (fourth(_t_start(_radiative.node[p])) - ti4);
    }
    for (SparseMatrix::InnerIterator it(*_couplings.radiative_boundary, i); it;
         ++it) {
        flux += _sigma * it.value() * (fourth(_tb_start(it.col())) - ti4);
    }
    return flux;
}

// The nodes with capacity from T^n alone; then each node without capacity
// against the latest values. The boundary nodes stay at their start
// temperatures and every radiative conductance is taken at T^n.
void EsatanIteration::forward_step(const ConstRef& q, const ConstRef& c) {
    _first = _t_start;
    const std::span<const double> conductive =
        values_of(*_couplings.conductive);
    const std::span<const double> radiative = values_of(*_couplings.radiative);
    for (const Index i : _order) {
        const auto row = to_sizet(i);
        const bool capacity = _has_capacity[row];
        const Vector& neighbour = capacity ? _t_start : _first;
        const double ti = _t_start(i);
        double conductance = 0.0;
        double flow = 0.0;
        for (std::size_t p = _conductive.start[row];
             p < _conductive.start[row + 1]; ++p) {
            const double g = conductive[_conductive.slot[p]];
            conductance += g;
            flow += g * neighbour(_conductive.node[p]);
        }
        for (SparseMatrix::InnerIterator it(*_couplings.conductive_boundary, i);
             it; ++it) {
            conductance += it.value();
            flow += it.value() * _tb_start(it.col());
        }
        if (_couplings.one_way != nullptr) {
            for (SparseMatrix::InnerIterator it(*_couplings.one_way, i); it;
                 ++it) {
                conductance += it.value();
                flow += it.value() * neighbour(it.col());
            }
            for (SparseMatrix::InnerIterator it(*_couplings.one_way_boundary,
                                                i);
                 it; ++it) {
                conductance += it.value();
                flow += it.value() * _tb_start(it.col());
            }
        }
        // A node without capacity balances its radiation exactly, against
        // the latest values of its neighbours.
        Sums balance{.conductance = conductance, .conductive = flow};
        for (std::size_t p = _radiative.start[row];
             p < _radiative.start[row + 1]; ++p) {
            const Index j = _radiative.node[p];
            const double coupling = radiative[_radiative.slot[p]];
            const double g =
                radiative_conductance(_sigma, coupling, ti, _t_start(j));
            conductance += g;
            flow += g * neighbour(j);
            balance.radiative += coupling;
            balance.radiative_t4 += coupling * fourth(neighbour(j));
        }
        for (SparseMatrix::InnerIterator it(*_couplings.radiative_boundary, i);
             it; ++it) {
            const double tj = _tb_start(it.col());
            const double g = radiative_conductance(_sigma, it.value(), ti, tj);
            conductance += g;
            flow += g * tj;
            balance.radiative += it.value();
            balance.radiative_t4 += it.value() * fourth(tj);
        }
        if (capacity) {
            const double capacity_rate = c(i) / _dt;
            _first(i) = ((capacity_rate * ti) + q(i) + flow) /
                        (capacity_rate + conductance);
        } else if (const double load = radiating_load(q(i), balance, _sigma);
                   load > 0.0) {
            _first(i) = balanced_temperature(_sigma * balance.radiative,
                                             balance.conductance, load, ti);
        } else if (conductance > 0.0) {
            _first(i) = (q(i) + flow) / conductance;
        }
    }
}

// c = Q + sum G T_j + sigma sum GR T_j^4 of the balance of a node without
// capacity that radiates; 0 for a node without radiative couplings.
double EsatanIteration::radiating_load(double load, const Sums& sums,
                                       double sigma) noexcept {
    if (!(sums.radiative > 0.0)) {
        return 0.0;
    }
    return load + sums.conductive + (sigma * sums.radiative_t4);
}

void EsatanIteration::update(Index i, Eigen::Ref<Vector> t, const ConstRef& tb,
                             const ConstRef& q, const ConstRef& c) {
    const Sums sums = sums_at(i, t, tb);
    const double ti = t(i);
    const double cube = _cube(i);
    const double conductance =
        sums.conductance + (4.0 * _sigma * cube * sums.radiative);
    const double flow =
        sums.conductive +
        (_sigma * (sums.radiative_t4 + (3.0 * ti * cube * sums.radiative)));
    if (_has_capacity[to_sizet(i)]) {
        // The rate of change at the start, f^n / C^n, carried by the current
        // capacity: exactly f^n while C does not change.
        const double capacity_rate = c(i) / _dt;
        const double start = _f_start(i) * (c(i) / _c_start(i));
        t(i) = ((capacity_rate * _t_start(i)) + (0.5 * start) +
                (0.5 * (q(i) + flow))) /
               (capacity_rate + (0.5 * conductance));
    } else if (const double load = radiating_load(q(i), sums, _sigma);
               load > 0.0) {
        t(i) = balanced_temperature(_sigma * sums.radiative, sums.conductance,
                                    load, ti);
    } else if (conductance > 0.0) {
        t(i) = (q(i) + flow) / conductance;
    }
    _cube(i) = t(i) * t(i) * t(i);
}

// x5 = x4 + d1 / (1 - d1/d0), node by node, where the ratio of the node's
// changes has settled; the cubes stay.
void EsatanIteration::extrapolate(Eigen::Ref<Vector> t) const {
    for (Index i = 0; i < _nd; ++i) {
        const double d1 = t(i) - _current(i);
        const double d0 = _current(i) - _previous(i);
        const double before = _previous(i) - _earlier(i);
        if (d0 == 0.0 || d1 == d0 || before == 0.0) {
            continue;
        }
        const double ratio = d1 / d0;
        if (std::abs(ratio - (d0 / before)) <=
            settled_ratio * std::abs(ratio)) {
            t(i) = _current(i) + (d1 / (1.0 - ratio));
        }
    }
}

double EsatanIteration::iterate(int k, Eigen::Ref<Vector> t, const ConstRef& tb,
                                const ConstRef& q, const ConstRef& c,
                                Vector& change) {
    if (k == 1) {
        _cube = t.array().cube();
    }
    // x_{k-2}, x_{k-1} and x_k: the extrapolation reads all three.
    std::swap(_earlier, _previous);
    std::swap(_previous, _current);
    _current = t;
    for (const Index i : _order) {
        update(i, t, tb, q, c);
    }
    if (k == extrapolated_iteration) {
        extrapolate(t);
    }
    change = t - _current;
    return _nd > 0 ? change.cwiseAbs().maxCoeff() : 0.0;
}

std::int64_t EsatanIteration::bytes() const noexcept {
    return bytes_of(_conductive.start) + bytes_of(_conductive.node) +
           bytes_of(_conductive.slot) + bytes_of(_radiative.start) +
           bytes_of(_radiative.node) + bytes_of(_radiative.slot) +
           bytes_of(_order) +
           static_cast<std::int64_t>(_has_capacity.size() / 8) +
           bytes_of(_t_start) + bytes_of(_tb_start) + bytes_of(_f_start) +
           bytes_of(_c_start) + bytes_of(_first) + bytes_of(_cube) +
           bytes_of(_earlier) + bytes_of(_previous) + bytes_of(_current);
}

}  // namespace pycanha::solvers::detail
