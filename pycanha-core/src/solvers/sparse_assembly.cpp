#include "sparse_assembly.hpp"

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "linearized_network.hpp"
#include "memory.hpp"
#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/utils/SparseUtils.hpp"
#include "row_blocks.hpp"

namespace pycanha::solvers::detail {

namespace {

// Position in the value array of the stored entry (row, col) of a compressed
// row-major matrix.
int value_index(const SparseMatrix& matrix, Index row, Index col) {
    const std::span<const int> outer(matrix.outerIndexPtr(),
                                     to_sizet(matrix.outerSize() + 1));
    const std::span<const int> inner(matrix.innerIndexPtr(),
                                     to_sizet(matrix.nonZeros()));
    const auto first = inner.begin() + outer[to_sizet(row)];
    const auto last = inner.begin() + outer[to_sizet(row + 1)];
    const auto found = std::lower_bound(first, last, static_cast<int>(col));
    PYCANHA_ASSERT(found != last && *found == col,
                   "Entry missing from the solver matrix pattern");
    return static_cast<int>(found - inner.begin());
}

// For every stored value of source, in storage order, the position in
// target's value array of the same entry, or of its transpose.
std::vector<int> map_values(const SparseMatrix& source,
                            const SparseMatrix& target, bool transposed) {
    std::vector<int> indices;
    indices.reserve(to_sizet(source.nonZeros()));
    for (Index row = 0; row < source.outerSize(); ++row) {
        for (SparseMatrix::InnerIterator it(source, row); it; ++it) {
            indices.push_back(transposed ? value_index(target, it.col(), row)
                                         : value_index(target, row, it.col()));
        }
    }
    return indices;
}

std::span<const double> values_of(const SparseMatrix& matrix) {
    return {matrix.valuePtr(), to_sizet(matrix.nonZeros())};
}

std::span<double> mutable_values_of(SparseMatrix& matrix) {
    return {matrix.valuePtr(), to_sizet(matrix.nonZeros())};
}

// Where each coupling and each diagonal entry is in the value array of the
// pattern. The lower triangle is empty in the Cholesky form, and so are the
// radiative positions without radiation and the one-way ones without
// one-way couplings.
struct ValuePositions {
    std::vector<int> upper_kl;
    std::vector<int> lower_kl;
    std::vector<int> upper_kr;
    std::vector<int> lower_kr;
    std::vector<int> one_way;
    std::vector<int> diagonal;

    [[nodiscard]] std::int64_t bytes() const noexcept {
        return bytes_of(upper_kl) + bytes_of(lower_kl) + bytes_of(upper_kr) +
               bytes_of(lower_kr) + bytes_of(one_way) + bytes_of(diagonal);
    }
};

ValuePositions value_positions(const SparseMatrix& pattern,
                               const NetworkCouplings& couplings,
                               const NetworkOptions& options) {
    const SparseMatrix& conductive = *couplings.conductive;
    ValuePositions positions;
    positions.upper_kl = map_values(conductive, pattern, /*transposed=*/false);
    if (!options.symmetric) {
        positions.lower_kl =
            map_values(conductive, pattern, /*transposed=*/true);
        if (options.radiation) {
            positions.upper_kr = map_values(*couplings.radiative, pattern,
                                            /*transposed=*/false);
            positions.lower_kr = map_values(*couplings.radiative, pattern,
                                            /*transposed=*/true);
        }
        if (options.one_way) {
            positions.one_way = map_values(*couplings.one_way, pattern,
                                           /*transposed=*/false);
        }
    }
    positions.diagonal.resize(to_sizet(pattern.rows()));
    for (Index row = 0; row < pattern.rows(); ++row) {
        positions.diagonal[to_sizet(row)] = value_index(pattern, row, row);
    }
    return positions;
}

// The sums of the couplings of each row, boundary couplings included.
Eigen::VectorXd row_sums(const SparseMatrix& domain,
                         const SparseMatrix& boundary) {
    Eigen::VectorXd sums = domain.selfadjointView<Eigen::Upper>() *
                           Eigen::VectorXd::Ones(domain.cols());
    sums.noalias() += boundary * Eigen::VectorXd::Ones(boundary.cols());
    return sums;
}

void add_at(std::span<double> values, const std::vector<int>& positions,
            const Eigen::VectorXd& added) {
    for (std::size_t row = 0; row < positions.size(); ++row) {
        values[to_sizet(positions[row])] += added[to_idx(row)];
    }
}

// The one-way couplings: -G at (downstream, upstream) and, on the diagonal
// of the downstream node, the sum of the couplings into it, boundary
// upstream nodes included. `sums` is work storage.
void add_one_way(std::span<double> values, const NetworkCouplings& couplings,
                 const ValuePositions& positions,
                 const Eigen::VectorXd& ones_domain,
                 const Eigen::VectorXd& ones_boundary, Eigen::VectorXd& sums) {
    const auto one_way = values_of(*couplings.one_way);
    for (std::size_t k = 0; k < one_way.size(); ++k) {
        values[to_sizet(positions.one_way[k])] -= one_way[k];
    }
    sums.noalias() = *couplings.one_way * ones_domain;
    sums.noalias() += *couplings.one_way_boundary * ones_boundary;
    add_at(values, positions.diagonal, sums);
}

// The bits of a value, so that a comparison tells apart every change that
// could change a result (-0.0 from 0.0, one NaN from another).
[[nodiscard]] std::uint64_t bits_of(double value) noexcept {
    return std::bit_cast<std::uint64_t>(value);
}

// Bit for bit. Every pair is read, without an early exit, so that the loop is
// a plain reduction the compiler can vectorise.
[[nodiscard]] bool same_bits(std::span<const double> lhs,
                             std::span<const double> rhs) noexcept {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    std::uint64_t differ = 0U;
    for (std::size_t k = 0; k < lhs.size(); ++k) {
        differ |= bits_of(lhs[k]) ^ bits_of(rhs[k]);
    }
    return differ == 0U;
}

// Bit for bit, in pieces on up to `threads` threads.
[[nodiscard]] bool same_bits(std::span<const double> lhs,
                             std::span<const double> rhs, int threads) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    std::atomic<bool> differ{false};
    for_each_piece(lhs.size(), threads,
                   [&](std::size_t first, std::size_t last) {
                       if (!same_bits(lhs.subspan(first, last - first),
                                      rhs.subspan(first, last - first))) {
                           differ.store(true, std::memory_order_relaxed);
                       }
                   });
    return !differ.load(std::memory_order_relaxed);
}

[[nodiscard]] std::span<const double> span_of(const Eigen::VectorXd& vector) {
    return {vector.data(), to_sizet(vector.size())};
}

// The sum of one row of a product. The entries go in turn to two running
// sums, as in Eigen's product of the written matrix, so that an addition does
// not wait for the previous one. The two products agree to rounding, not
// always to the last bit: that depends on how the compiler evaluates each.
class RowSum {
  public:
    // One entry: its value times the vector's entry.
    void add(double value, double factor) noexcept {
        (_odd ? _second : _first) += value * factor;
        _odd = !_odd;
    }

    [[nodiscard]] double value() const noexcept { return _first + _second; }

  private:
    double _first = 0.0;
    double _second = 0.0;
    bool _odd = false;
};

// A stored entry that takes a coupling value: its position in the value
// array and the coupling's index in the couplings' own value array.
struct CouplingPosition {
    int position = 0;
    int index = 0;
};

// The positions of `upper` and `lower` (one per coupling, as map_values()
// gives them) by position.
std::vector<CouplingPosition> sorted_positions(const std::vector<int>& upper,
                                               const std::vector<int>& lower) {
    std::vector<CouplingPosition> out;
    out.reserve(upper.size() + lower.size());
    for (std::size_t k = 0; k < upper.size(); ++k) {
        out.push_back({.position = upper[k], .index = static_cast<int>(k)});
    }
    for (std::size_t k = 0; k < lower.size(); ++k) {
        out.push_back({.position = lower[k], .index = static_cast<int>(k)});
    }
    std::ranges::stable_sort(out, {}, &CouplingPosition::position);
    return out;
}

// The first entry at or after the stored entry `position`.
std::vector<CouplingPosition>::const_iterator first_at(
    const std::vector<CouplingPosition>& positions, int position) {
    return std::ranges::lower_bound(positions, position, {},
                                    &CouplingPosition::position);
}

// Walks, in storage order from the stored entry `start` on, the entries that
// take a coupling value, and subtracts the couplings from their values.
class CouplingCursor {
  public:
    CouplingCursor(const std::vector<CouplingPosition>& positions,
                   std::span<const double> values, int start)
        : _next(first_at(positions, start)),
          _end(positions.end()),
          _values(values) {}

    // `value` minus the couplings at the stored entry k, one after the
    // other; k never goes back.
    [[nodiscard]] double subtract(double value, int k) {
        while (_next != _end && _next->position == k) {
            value -= _values[to_sizet(_next->index)];
            ++_next;
        }
        return value;
    }

  private:
    std::vector<CouplingPosition>::const_iterator _next;
    std::vector<CouplingPosition>::const_iterator _end;
    std::span<const double> _values;
};

// Newton linearisation of sigma T^4 on the rows [first, last), whose stored
// entries hold the couplings before the 4 sigma T^3 factor in `kept` (which
// may be the values themselves): column j is multiplied by 4 sigma Tj^3, and
// those rows times t, times 0.75, go to `radiation`. A row is summed as the
// product of the whole matrix sums it, so the rows may be split among
// threads without changing a bit.
void linearize_rows(SparseMatrix& matrix, std::span<const double> kept,
                    const Eigen::VectorXd& t3, const Eigen::VectorXd& t,
                    Eigen::VectorXd& radiation, Index first, Index last) {
    const std::span<const int> outer(matrix.outerIndexPtr(),
                                     to_sizet(matrix.rows() + 1));
    const std::span<const int> inner(matrix.innerIndexPtr(),
                                     to_sizet(matrix.nonZeros()));
    const std::span<double> values = mutable_values_of(matrix);
    const auto end = to_sizet(outer[to_sizet(last)]);
    for (auto k = to_sizet(outer[to_sizet(first)]); k < end; ++k) {
        values[k] = kept[k] * t3[to_idx(inner[k])];
    }
    const Index rows = last - first;
    const SparseMatrix& linearized = matrix;
    radiation.segment(first, rows).noalias() =
        linearized.middleRows(first, rows) * t;
    radiation.segment(first, rows) *= 0.75;
}

// A copy of some coupling values, to tell when they change.
class SeenValues {
  public:
    explicit SeenValues(Index count) : _values(to_sizet(count)) {}

    // Whether the values differ from the ones seen last (always, the first
    // time); if they do, they are the ones seen now. Compared and copied on
    // up to `threads` threads.
    bool changed(const SparseMatrix& matrix, int threads) {
        const auto now = values_of(matrix);
        if (_seen && same_bits(now, _values, threads)) {
            return false;
        }
        const std::span<double> seen(_values);
        for_each_piece(
            now.size(), threads, [&](std::size_t first, std::size_t last) {
                std::ranges::copy(now.subspan(first, last - first),
                                  seen.subspan(first, last - first).begin());
            });
        _seen = true;
        return true;
    }

    [[nodiscard]] std::int64_t bytes() const noexcept {
        return bytes_of(_values);
    }

    /// The values seen last.
    [[nodiscard]] std::span<const double> values() const noexcept {
        return _values;
    }

  private:
    std::vector<double> _values;
    bool _seen = false;
};

// The couplings may change at any time (formulas, callbacks, writes through
// value pointers): every assemble() looks at them again. What only depends
// on them is kept and rebuilt when their values change: the radiative values
// with their row sums, before the 4 sigma T^3 factor, and the conductive row
// sums. The values are then those of building everything again, bit for
// bit, since every kept number is computed and combined as before. When the
// couplings (one-way couplings included) and the arguments are all as at the
// previous call, the matrix and the radiation term are left as they are. The
// comparisons with the couplings seen last and the linearisation of the
// radiative rows, the bulk of the work on a radiative model, are split among
// the threads.
class VaryingSparseAssembly final : public SparseAssembly {
  public:
    VaryingSparseAssembly(const SparseMatrix& pattern,
                          const NetworkCouplings& couplings,
                          const NetworkOptions& options)
        : _couplings(couplings),
          _options(options),
          _positions(value_positions(pattern, couplings, options)),
          _blocks(pattern),
          _seen_conductive(couplings.conductive->nonZeros()),
          _seen_conductive_boundary(couplings.conductive_boundary->nonZeros()),
          _seen_radiative(options.radiation ? couplings.radiative->nonZeros()
                                            : 0),
          _seen_radiative_boundary(
              options.radiation ? couplings.radiative_boundary->nonZeros() : 0),
          _seen_one_way(options.one_way ? couplings.one_way->nonZeros() : 0),
          _seen_one_way_boundary(
              options.one_way ? couplings.one_way_boundary->nonZeros() : 0),
          _coupling_values(to_sizet(pattern.nonZeros()), 0.0) {
        const Index nd = pattern.rows();
        _row_sums = Eigen::VectorXd::Zero(nd);
        _conductive_sums = Eigen::VectorXd::Zero(nd);
        _ones_domain = Eigen::VectorXd::Ones(nd);
        _ones_boundary =
            Eigen::VectorXd::Ones(couplings.conductive_boundary->cols());
        // Sized as assemble() leaves them, so that a memory estimate made
        // before the first call holds (they are read only once written).
        if (options.radiation) {
            _last_t3.resize(nd);
            _last_t.resize(nd);
        }
        _last_radiation.resize(nd);
    }

    bool assemble(SparseMatrix& matrix, const Eigen::VectorXd& t3,
                  const Eigen::VectorXd& t, const Eigen::VectorXd& diagonal,
                  Eigen::VectorXd& radiation) override {
        const int thread_count = resolved_threads(threads());
        const bool conductive_changed =
            conductive_couplings_changed(thread_count);
        const bool radiative_changed =
            _options.radiation && radiative_couplings_changed(thread_count);
        const bool one_way_changed =
            _options.one_way && one_way_couplings_changed(thread_count);
        if (!conductive_changed && !radiative_changed && !one_way_changed &&
            same_arguments(t3, t, diagonal)) {
            radiation = _last_radiation;
            return true;
        }
        if (conductive_changed || radiative_changed || one_way_changed) {
            build_coupling_values();
        }

        const std::span<double> values = mutable_values_of(matrix);
        if (_options.radiation) {
            radiation.resize(matrix.rows());
            _blocks.run(thread_count, [&](Index first, Index last) {
                linearize_rows(matrix, _coupling_values, t3, t, radiation,
                               first, last);
            });
        } else {
            std::ranges::copy(_coupling_values, values.begin());
            radiation.setZero();
        }

        if (_options.radiation) {
            subtract_conductive(values);
            add_at(values, _positions.diagonal, _conductive_sums);
            if (_options.one_way) {
                add_one_way(values, _couplings, _positions, _ones_domain,
                            _ones_boundary, _row_sums);
            }
        }
        if (diagonal.size() != 0) {
            add_at(values, _positions.diagonal, diagonal);
        }
        remember_arguments(t3, t, diagonal, radiation);
        return true;
    }

    [[nodiscard]] bool can_defer() const noexcept override {
        return _options.radiation && !_options.symmetric;
    }

    // The couplings are looked at as assemble() looks at them; the radiation
    // term is summed as assemble() sums it from the values it writes.
    bool defer(const SparseMatrix& matrix, const Eigen::VectorXd& t3,
               const Eigen::VectorXd& t, const Eigen::VectorXd& diagonal,
               Eigen::VectorXd& radiation) override {
        PYCANHA_ASSERT(can_defer(),
                       "defer() needs a radiative, unsymmetric network");
        const int thread_count = resolved_threads(threads());
        const bool conductive_changed =
            conductive_couplings_changed(thread_count);
        const bool radiative_changed =
            radiative_couplings_changed(thread_count);
        const bool one_way_changed =
            _options.one_way && one_way_couplings_changed(thread_count);
        if (conductive_changed || radiative_changed || one_way_changed) {
            build_coupling_values();
            _changed_since_written = true;
        }
        if (!_deferred_positions) {
            _conductive_positions =
                sorted_positions(_positions.upper_kl, _positions.lower_kl);
            _one_way_positions = sorted_positions(_positions.one_way, {});
            _deferred_positions = true;
        }
        _deferred_t3 = t3;
        _deferred_t = t;
        _deferred_diagonal = diagonal;
        if (_options.one_way) {
            // As add_one_way() sums them.
            _deferred_one_way_sums.noalias() =
                *_couplings.one_way * _ones_domain;
            _deferred_one_way_sums.noalias() +=
                *_couplings.one_way_boundary * _ones_boundary;
        }
        const std::span<const int> outer(matrix.outerIndexPtr(),
                                         to_sizet(matrix.rows() + 1));
        const std::span<const int> inner(matrix.innerIndexPtr(),
                                         to_sizet(matrix.nonZeros()));
        const std::span<const double> kept(_coupling_values);
        radiation.resize(matrix.rows());
        _blocks.run(thread_count, [&](Index first, Index last) {
            for (Index row = first; row < last; ++row) {
                RowSum sum;
                const auto end = to_sizet(outer[to_sizet(row) + 1]);
                for (auto k = to_sizet(outer[to_sizet(row)]); k < end; ++k) {
                    const auto col = to_idx(inner[k]);
                    const double value = kept[k] * t3[col];
                    sum.add(value, t[col]);
                }
                radiation[row] = sum.value() * 0.75;
            }
        });
        _deferred_radiation = radiation;
        _deferred = true;
        return _changed_since_written || !same_arguments(t3, t, diagonal);
    }

    // Each value is computed with the operations, in the order, that
    // assemble() and write_deferred() write it with.
    void multiply_deferred(const SparseMatrix& matrix, const double* x,
                           double* y) const override {
        PYCANHA_ASSERT(_deferred, "multiply_deferred() before defer()");
        const std::span<const int> outer(matrix.outerIndexPtr(),
                                         to_sizet(matrix.rows() + 1));
        const std::span<const int> inner(matrix.innerIndexPtr(),
                                         to_sizet(matrix.nonZeros()));
        const std::span<const double> kept(_coupling_values);
        const auto rows = to_sizet(matrix.rows());
        const std::span<const double> in(x, rows);
        const std::span<double> out(y, rows);
        _blocks.run(resolved_threads(threads()), [&](Index first, Index last) {
            const int start = outer[to_sizet(first)];
            CouplingCursor conductive(_conductive_positions,
                                      _seen_conductive.values(), start);
            CouplingCursor one_way(_one_way_positions, _seen_one_way.values(),
                                   start);
            for (Index row = first; row < last; ++row) {
                const int diagonal = _positions.diagonal[to_sizet(row)];
                RowSum sum;
                const int end = outer[to_sizet(row) + 1];
                for (int k = outer[to_sizet(row)]; k < end; ++k) {
                    const auto col = to_idx(inner[to_sizet(k)]);
                    double value = conductive.subtract(
                        kept[to_sizet(k)] * _deferred_t3[col], k);
                    if (k == diagonal) {
                        value += _conductive_sums[row];
                    }
                    value = one_way.subtract(value, k);
                    if (k == diagonal) {
                        value = add_deferred_diagonal(value, row);
                    }
                    sum.add(value, in[to_sizet(col)]);
                }
                out[to_sizet(row)] = sum.value();
            }
        });
    }

    // assemble()'s writes, with the couplings and arguments defer() kept.
    void write_deferred(SparseMatrix& matrix) override {
        PYCANHA_ASSERT(_deferred, "write_deferred() before defer()");
        const std::span<double> values = mutable_values_of(matrix);
        const std::span<const int> outer(matrix.outerIndexPtr(),
                                         to_sizet(matrix.rows() + 1));
        const std::span<const int> inner(matrix.innerIndexPtr(), values.size());
        _blocks.run(resolved_threads(threads()), [&](Index first, Index last) {
            const auto end = to_sizet(outer[to_sizet(last)]);
            for (auto k = to_sizet(outer[to_sizet(first)]); k < end; ++k) {
                values[k] =
                    _coupling_values[k] * _deferred_t3[to_idx(inner[k])];
            }
        });
        subtract_conductive(values, _seen_conductive.values());
        add_at(values, _positions.diagonal, _conductive_sums);
        if (_options.one_way) {
            const auto one_way = _seen_one_way.values();
            for (std::size_t k = 0; k < one_way.size(); ++k) {
                values[to_sizet(_positions.one_way[k])] -= one_way[k];
            }
            add_at(values, _positions.diagonal, _deferred_one_way_sums);
        }
        if (_deferred_diagonal.size() != 0) {
            add_at(values, _positions.diagonal, _deferred_diagonal);
        }
        remember_arguments(_deferred_t3, _deferred_t, _deferred_diagonal,
                           _deferred_radiation);
    }

    [[nodiscard]] std::int64_t bytes() const noexcept override {
        return _positions.bytes() + bytes_of(_row_sums) +
               bytes_of(_conductive_sums) + bytes_of(_ones_domain) +
               bytes_of(_ones_boundary) + _seen_conductive.bytes() +
               _seen_conductive_boundary.bytes() + _seen_radiative.bytes() +
               _seen_radiative_boundary.bytes() + _seen_one_way.bytes() +
               _seen_one_way_boundary.bytes() + bytes_of(_coupling_values) +
               bytes_of(_last_t3) + bytes_of(_last_t) +
               bytes_of(_last_diagonal) + bytes_of(_last_radiation) +
               bytes_of(_conductive_positions) + bytes_of(_one_way_positions) +
               bytes_of(_deferred_t3) + bytes_of(_deferred_t) +
               bytes_of(_deferred_diagonal) + bytes_of(_deferred_one_way_sums) +
               bytes_of(_deferred_radiation);
    }

  private:
    // What assemble() adds to a diagonal value after the conductive row sum
    // and the one-way couplings, for the arguments of the last defer().
    [[nodiscard]] double add_deferred_diagonal(double value, Index row) const {
        if (_options.one_way) {
            value += _deferred_one_way_sums[row];
        }
        if (_deferred_diagonal.size() != 0) {
            value += _deferred_diagonal[row];
        }
        return value;
    }

    // Both checked every time, so that each keeps the values seen last.
    bool conductive_couplings_changed(int thread_count) {
        const bool domain =
            _seen_conductive.changed(*_couplings.conductive, thread_count);
        const bool boundary = _seen_conductive_boundary.changed(
            *_couplings.conductive_boundary, thread_count);
        return domain || boundary;
    }

    bool radiative_couplings_changed(int thread_count) {
        const bool domain =
            _seen_radiative.changed(*_couplings.radiative, thread_count);
        const bool boundary = _seen_radiative_boundary.changed(
            *_couplings.radiative_boundary, thread_count);
        return domain || boundary;
    }

    bool one_way_couplings_changed(int thread_count) {
        const bool domain =
            _seen_one_way.changed(*_couplings.one_way, thread_count);
        const bool boundary = _seen_one_way_boundary.changed(
            *_couplings.one_way_boundary, thread_count);
        return domain || boundary;
    }

    // The matrix values that only depend on the couplings, in the order of
    // the value array: with radiation, -GR off the diagonal and the GR row
    // sums on it (the 4 sigma T^3 factor still to apply), with the conductive
    // row sums kept apart and the one-way couplings added at each call;
    // without radiation, the whole matrix but the diagonal argument.
    void build_coupling_values() {
        const std::span<double> values(_coupling_values);
        std::ranges::fill(values, 0.0);
        if (_options.radiation) {
            const auto radiative = values_of(*_couplings.radiative);
            for (std::size_t k = 0; k < radiative.size(); ++k) {
                values[to_sizet(_positions.upper_kr[k])] = -radiative[k];
                values[to_sizet(_positions.lower_kr[k])] = -radiative[k];
            }
            _row_sums.noalias() =
                _couplings.radiative->selfadjointView<Eigen::Upper>() *
                _ones_domain;
            _row_sums.noalias() +=
                *_couplings.radiative_boundary * _ones_boundary;
            for (std::size_t row = 0; row < _positions.diagonal.size(); ++row) {
                values[to_sizet(_positions.diagonal[row])] =
                    _row_sums[to_idx(row)];
            }
        } else {
            subtract_conductive(values);
        }
        _conductive_sums.noalias() =
            _couplings.conductive->selfadjointView<Eigen::Upper>() *
            _ones_domain;
        _conductive_sums.noalias() +=
            *_couplings.conductive_boundary * _ones_boundary;
        if (!_options.radiation) {
            add_at(values, _positions.diagonal, _conductive_sums);
            if (_options.one_way) {
                add_one_way(values, _couplings, _positions, _ones_domain,
                            _ones_boundary, _row_sums);
            }
        }
    }

    void subtract_conductive(std::span<double> values) const {
        subtract_conductive(values, values_of(*_couplings.conductive));
    }

    // `conductive`: the values of the conductive couplings (domain).
    void subtract_conductive(std::span<double> values,
                             std::span<const double> conductive) const {
        for (std::size_t k = 0; k < conductive.size(); ++k) {
            values[to_sizet(_positions.upper_kl[k])] -= conductive[k];
        }
        for (std::size_t k = 0; k < _positions.lower_kl.size(); ++k) {
            values[to_sizet(_positions.lower_kl[k])] -= conductive[k];
        }
    }

    // The arguments of the previous call, bit for bit; the temperatures only
    // count with radiation.
    [[nodiscard]] bool same_arguments(const Eigen::VectorXd& t3,
                                      const Eigen::VectorXd& t,
                                      const Eigen::VectorXd& diagonal) const {
        if (!_written ||
            !same_bits(span_of(diagonal), span_of(_last_diagonal))) {
            return false;
        }
        return !_options.radiation ||
               (same_bits(span_of(t3), span_of(_last_t3)) &&
                same_bits(span_of(t), span_of(_last_t)));
    }

    void remember_arguments(const Eigen::VectorXd& t3, const Eigen::VectorXd& t,
                            const Eigen::VectorXd& diagonal,
                            const Eigen::VectorXd& radiation) {
        _last_diagonal = diagonal;
        if (_options.radiation) {
            _last_t3 = t3;
            _last_t = t;
        }
        _last_radiation = radiation;
        _written = true;
        _changed_since_written = false;
    }

    NetworkCouplings _couplings;
    NetworkOptions _options;
    ValuePositions _positions;
    RowBlocks _blocks;
    SeenValues _seen_conductive;
    SeenValues _seen_conductive_boundary;
    SeenValues _seen_radiative;
    SeenValues _seen_radiative_boundary;
    SeenValues _seen_one_way;
    SeenValues _seen_one_way_boundary;
    // What only depends on the couplings, in the order of the value array.
    std::vector<double> _coupling_values;
    Eigen::VectorXd _row_sums;
    Eigen::VectorXd _conductive_sums;
    Eigen::VectorXd _ones_domain;
    Eigen::VectorXd _ones_boundary;
    // The arguments and the radiation term of the previous call.
    Eigen::VectorXd _last_t3;
    Eigen::VectorXd _last_t;
    Eigen::VectorXd _last_diagonal;
    Eigen::VectorXd _last_radiation;
    bool _written = false;
    // The couplings changed after the matrix was last written.
    bool _changed_since_written = false;
    // defer(): the stored entries that take a conductive or a one-way
    // coupling, by position (made at the first defer()), and the arguments,
    // the sums of the one-way couplings and the radiation term of the last
    // call.
    std::vector<CouplingPosition> _conductive_positions;
    std::vector<CouplingPosition> _one_way_positions;
    bool _deferred_positions = false;
    Eigen::VectorXd _deferred_t3;
    Eigen::VectorXd _deferred_t;
    Eigen::VectorXd _deferred_diagonal;
    Eigen::VectorXd _deferred_one_way_sums;
    Eigen::VectorXd _deferred_radiation;
    bool _deferred = false;
};

// fixed_couplings: the couplings and the diagonal are trusted to stay as they
// are at the first assemble() of a solve(). The values are then
// base + g * t3[col], with base (conduction, one-way couplings and diagonal)
// and g (radiation) built once in the order of the value array; the rows are
// split among the threads. Without radiation the matrix is written once per
// solve().
class FixedSparseAssembly final : public SparseAssembly {
  public:
    FixedSparseAssembly(const SparseMatrix& pattern,
                        const NetworkCouplings& couplings,
                        const NetworkOptions& options)
        : _couplings(couplings),
          _options(options),
          _positions(value_positions(pattern, couplings, options)),
          _blocks(pattern),
          _base(to_sizet(pattern.nonZeros()), 0.0) {
        if (options.radiation) {
            _g.assign(to_sizet(pattern.nonZeros()), 0.0);
            // Sized as assemble() leaves them, so that a memory estimate
            // made before the first call holds (read only once written).
            const Index nd = pattern.rows();
            _t3_t.resize(nd);
            _last_t3.resize(nd);
            _last_radiation.resize(nd);
        }
    }

    void begin_solve() noexcept override { _built = false; }

    bool assemble(SparseMatrix& matrix, const Eigen::VectorXd& t3,
                  const Eigen::VectorXd& t, const Eigen::VectorXd& diagonal,
                  Eigen::VectorXd& radiation) override {
        if (!_built) {
            build(diagonal);
        }
        const std::span<double> values = mutable_values_of(matrix);
        if (!_options.radiation) {
            radiation.setZero();
            if (_written) {
                return false;
            }
            std::ranges::copy(_base, values.begin());
            _written = true;
            return true;
        }
        if (_written && t3 == _last_t3) {
            radiation = _last_radiation;
            return false;
        }
        _t3_t = t3.cwiseProduct(t);
        const std::span<const int> outer(matrix.outerIndexPtr(),
                                         to_sizet(matrix.rows() + 1));
        const std::span<const int> inner(matrix.innerIndexPtr(), values.size());
        radiation.resize(matrix.rows());
        _blocks.run(resolved_threads(threads()), [&](Index first, Index last) {
            for (Index row = first; row < last; ++row) {
                double sum = 0.0;
                for (int k = outer[to_sizet(row)]; k < outer[to_sizet(row) + 1];
                     ++k) {
                    const auto col = to_idx(inner[to_sizet(k)]);
                    const double g = _g[to_sizet(k)];
                    values[to_sizet(k)] = _base[to_sizet(k)] + (g * t3[col]);
                    sum += g * _t3_t[col];
                }
                radiation[row] = 0.75 * sum;
            }
        });
        _last_t3 = t3;
        _last_radiation = radiation;
        _written = true;
        return true;
    }

    [[nodiscard]] bool can_defer() const noexcept override {
        return _options.radiation;
    }

    // The radiation term summed as assemble() sums it.
    bool defer(const SparseMatrix& matrix, const Eigen::VectorXd& t3,
               const Eigen::VectorXd& t, const Eigen::VectorXd& diagonal,
               Eigen::VectorXd& radiation) override {
        PYCANHA_ASSERT(can_defer(), "defer() needs a radiative network");
        if (!_built) {
            build(diagonal);
        }
        _deferred = true;
        _deferred_t3 = t3;
        if (_written && t3 == _last_t3) {
            radiation = _last_radiation;
            _deferred_radiation = radiation;
            return false;
        }
        _t3_t = t3.cwiseProduct(t);
        const std::span<const int> outer(matrix.outerIndexPtr(),
                                         to_sizet(matrix.rows() + 1));
        const std::span<const int> inner(matrix.innerIndexPtr(),
                                         to_sizet(matrix.nonZeros()));
        radiation.resize(matrix.rows());
        _blocks.run(resolved_threads(threads()), [&](Index first, Index last) {
            for (Index row = first; row < last; ++row) {
                double sum = 0.0;
                for (int k = outer[to_sizet(row)]; k < outer[to_sizet(row) + 1];
                     ++k) {
                    const auto col = to_idx(inner[to_sizet(k)]);
                    const double g = _g[to_sizet(k)];
                    sum += g * _t3_t[col];
                }
                radiation[row] = 0.75 * sum;
            }
        });
        _deferred_radiation = radiation;
        return true;
    }

    // Each value base + g t3 written as assemble() writes it.
    void multiply_deferred(const SparseMatrix& matrix, const double* x,
                           double* y) const override {
        PYCANHA_ASSERT(_deferred, "multiply_deferred() before defer()");
        const std::span<const int> outer(matrix.outerIndexPtr(),
                                         to_sizet(matrix.rows() + 1));
        const std::span<const int> inner(matrix.innerIndexPtr(),
                                         to_sizet(matrix.nonZeros()));
        const auto rows = to_sizet(matrix.rows());
        const std::span<const double> in(x, rows);
        const std::span<double> out(y, rows);
        _blocks.run(resolved_threads(threads()), [&](Index first, Index last) {
            for (Index row = first; row < last; ++row) {
                RowSum sum;
                for (int k = outer[to_sizet(row)]; k < outer[to_sizet(row) + 1];
                     ++k) {
                    const auto col = to_idx(inner[to_sizet(k)]);
                    const double value = _base[to_sizet(k)] +
                                         (_g[to_sizet(k)] * _deferred_t3[col]);
                    sum.add(value, in[to_sizet(col)]);
                }
                out[to_sizet(row)] = sum.value();
            }
        });
    }

    void write_deferred(SparseMatrix& matrix) override {
        PYCANHA_ASSERT(_deferred, "write_deferred() before defer()");
        const std::span<double> values = mutable_values_of(matrix);
        const std::span<const int> outer(matrix.outerIndexPtr(),
                                         to_sizet(matrix.rows() + 1));
        const std::span<const int> inner(matrix.innerIndexPtr(), values.size());
        _blocks.run(resolved_threads(threads()), [&](Index first, Index last) {
            const auto end = to_sizet(outer[to_sizet(last)]);
            for (auto k = to_sizet(outer[to_sizet(first)]); k < end; ++k) {
                const auto col = to_idx(inner[k]);
                values[k] = _base[k] + (_g[k] * _deferred_t3[col]);
            }
        });
        _last_t3 = _deferred_t3;
        _last_radiation = _deferred_radiation;
        _written = true;
    }

    [[nodiscard]] std::int64_t bytes() const noexcept override {
        return _positions.bytes() + bytes_of(_base) + bytes_of(_g) +
               bytes_of(_t3_t) + bytes_of(_last_t3) +
               bytes_of(_last_radiation) + bytes_of(_deferred_t3) +
               bytes_of(_deferred_radiation);
    }

  private:
    // base and g from the couplings and the diagonal of this solve().
    void build(const Eigen::VectorXd& diagonal) {
        const std::span<double> base(_base);
        std::ranges::fill(base, 0.0);
        const auto conductive = values_of(*_couplings.conductive);
        for (std::size_t k = 0; k < conductive.size(); ++k) {
            base[to_sizet(_positions.upper_kl[k])] -= conductive[k];
        }
        for (std::size_t k = 0; k < _positions.lower_kl.size(); ++k) {
            base[to_sizet(_positions.lower_kl[k])] -= conductive[k];
        }
        add_at(
            base, _positions.diagonal,
            row_sums(*_couplings.conductive, *_couplings.conductive_boundary));
        if (_options.one_way) {
            const SparseMatrix& one_way = *_couplings.one_way;
            Eigen::VectorXd sums(one_way.rows());
            add_one_way(
                base, _couplings, _positions,
                Eigen::VectorXd::Ones(one_way.cols()),
                Eigen::VectorXd::Ones(_couplings.one_way_boundary->cols()),
                sums);
        }
        if (diagonal.size() != 0) {
            add_at(base, _positions.diagonal, diagonal);
        }
        if (_options.radiation) {
            const std::span<double> g(_g);
            std::ranges::fill(g, 0.0);
            const auto radiative = values_of(*_couplings.radiative);
            for (std::size_t k = 0; k < radiative.size(); ++k) {
                g[to_sizet(_positions.upper_kr[k])] = -radiative[k];
                g[to_sizet(_positions.lower_kr[k])] = -radiative[k];
            }
            // Assigned, like the varying assembly: a radiative coupling of
            // a node with itself does not reach the matrix.
            const Eigen::VectorXd sums =
                row_sums(*_couplings.radiative, *_couplings.radiative_boundary);
            for (std::size_t row = 0; row < _positions.diagonal.size(); ++row) {
                g[to_sizet(_positions.diagonal[row])] = sums[to_idx(row)];
            }
        }
        _built = true;
        _written = false;
    }

    NetworkCouplings _couplings;
    NetworkOptions _options;
    ValuePositions _positions;
    RowBlocks _blocks;
    std::vector<double> _base;
    std::vector<double> _g;
    Eigen::VectorXd _t3_t;
    // The temperatures and radiation term of the values written last.
    Eigen::VectorXd _last_t3;
    Eigen::VectorXd _last_radiation;
    bool _built = false;
    bool _written = false;
    // defer(): the temperatures and radiation term of the last call.
    Eigen::VectorXd _deferred_t3;
    Eigen::VectorXd _deferred_radiation;
    bool _deferred = false;
};

}  // namespace

bool SparseAssembly::defer(const SparseMatrix& /*matrix*/,
                           const Eigen::VectorXd& /*t3*/,
                           const Eigen::VectorXd& /*t*/,
                           const Eigen::VectorXd& /*diagonal*/,
                           Eigen::VectorXd& /*radiation*/) {
    throw std::logic_error("this assembly cannot defer its matrix");
}

void SparseAssembly::multiply_deferred(const SparseMatrix& /*matrix*/,
                                       const double* /*x*/,
                                       double* /*y*/) const {
    throw std::logic_error("this assembly cannot defer its matrix");
}

void SparseAssembly::write_deferred(SparseMatrix& /*matrix*/) {
    throw std::logic_error("this assembly cannot defer its matrix");
}

SparseMatrix sparse_pattern(const NetworkCouplings& couplings,
                            const NetworkOptions& options) {
    const SparseMatrix& conductive = *couplings.conductive;
    PYCANHA_ASSERT(!(options.symmetric && options.one_way),
                   "One-way couplings need the unsymmetric form");
    SparseMatrix pattern;
    if (options.symmetric) {
        // Upper triangle with the diagonal: the conductive couplings are
        // already stored that way.
        pattern = conductive;
    } else {
        pattern = conductive.selfadjointView<Eigen::Upper>();
        if (options.radiation) {
            pattern += couplings.radiative->selfadjointView<Eigen::Upper>();
        }
        if (options.one_way) {
            // With the transposed positions too: the pattern stays
            // structurally symmetric, as PARDISO's matrix type 1 needs.
            pattern += *couplings.one_way;
            pattern += SparseMatrix(couplings.one_way->transpose());
        }
    }
    sparse_utils::add_zero_diag_square(pattern);
    sparse_utils::set_to_zero(pattern);
    return pattern;
}

std::unique_ptr<SparseAssembly> make_sparse_assembly(
    const SparseMatrix& pattern, const NetworkCouplings& couplings,
    const NetworkOptions& options) {
    if (options.fixed_couplings) {
        return std::make_unique<FixedSparseAssembly>(pattern, couplings,
                                                     options);
    }
    return std::make_unique<VaryingSparseAssembly>(pattern, couplings, options);
}

}  // namespace pycanha::solvers::detail
