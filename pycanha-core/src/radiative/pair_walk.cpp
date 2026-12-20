// Non-template part of the shared pair-walk machinery (see pair_walk.hpp).
//
// The weight table interpolates as a + f * (b - a). GCC and Clang default to
// contracting that into an FMA, which rounds once instead of twice — a
// different result from a compiler that does not contract, which would
// silently cost the reproducibility the assemblies are written to guarantee.
// The build therefore compiles this file with -ffp-contract=off; MSVC does
// not contract under its default /fp:precise, so no equivalent flag is
// needed there.

#include "pair_walk.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "csr_assembly.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "pycanha-core/utils/threads.hpp"
#include "row_arena.hpp"

namespace pycanha::radiative::detail {

namespace {

// Nodes across m in [1, 2] for the tabulated m^n.
constexpr std::size_t mantissa_nodes = 1U << 12U;
// Smallest binary exponent a positive double can carry (the smallest
// subnormal is 2^-1074).
constexpr int min_binary_exponent = -1074;
// Significand bits kept in the tables (see the WeightTable comment).
constexpr int table_significand_bits = 24;

// Rounds to table_significand_bits using only exactly-representable
// operations, so the rounded value cannot depend on the platform.
[[nodiscard]] double quantize(double value) {
    if (!(value > 0.0) || !std::isfinite(value)) {
        return value;
    }
    int exponent = 0;
    const double fraction = std::frexp(value, &exponent);
    const double scaled = std::ldexp(fraction, table_significand_bits);
    return std::ldexp(std::round(scaled), exponent - table_significand_bits);
}

}  // namespace

std::size_t matrix_columns(std::size_t faces) {
    return faces + static_cast<std::size_t>(num_virtual_columns);
}

void throw_dense_size_mismatch() {
    throw std::invalid_argument(
        "pycanha::radiative: the dense cell buffer does not match the "
        "face count");
}

WeightTable::WeightTable(double exponent) : _exponent(exponent) {
    if (!std::isfinite(exponent) || exponent <= 0.0) {
        throw std::invalid_argument(
            "pycanha::radiative: the triangulation exponent must be finite "
            "and greater than zero");
    }
    _mantissa.resize(mantissa_nodes + 1);
    for (std::size_t node = 0; node <= mantissa_nodes; ++node) {
        const double mantissa = 1.0 + (static_cast<double>(node) /
                                       static_cast<double>(mantissa_nodes));
        _mantissa[node] = quantize(std::pow(mantissa, exponent));
    }
    _scale.resize(static_cast<std::size_t>(-min_binary_exponent) + 1);
    for (int binary = min_binary_exponent; binary <= 0; ++binary) {
        _scale[static_cast<std::size_t>(binary - min_binary_exponent)] =
            quantize(std::pow(2.0, exponent * static_cast<double>(binary)));
    }
}

double WeightTable::unit_pow(double t) const noexcept {
    if (!(t > 0.0)) {
        return 0.0;
    }
    if (t >= 1.0) {
        return 1.0;
    }
    if (_exponent == 1.0) {
        // Exact, and it is what makes exponent 1 reduce to inverse-variance
        // weighting itself rather than to an interpolation of it.
        return t;
    }
    int exponent = 0;
    const double fraction = std::frexp(t, &exponent);  // in [0.5, 1)
    const double mantissa = fraction * 2.0;            // in [1, 2)
    const double position =
        (mantissa - 1.0) * static_cast<double>(mantissa_nodes);
    const auto node = static_cast<std::size_t>(position);
    const double offset = position - static_cast<double>(node);
    const double lower = _mantissa[node];
    const double step = _mantissa[node + 1] - lower;
    const double mantissa_pow = lower + (offset * step);
    // t = mantissa * 2^(exponent - 1), so the binary factor is 2^(n(e - 1)).
    return mantissa_pow *
           _scale[static_cast<std::size_t>(exponent - 1 - min_binary_exponent)];
}

double WeightTable::forward_weight(double u, double v) const noexcept {
    const double sum = u + v;
    if (!(sum > 0.0)) {
        return 0.5;  // no sampling either way: nothing to prefer
    }
    const double ratio = (v - u) / sum;
    const double magnitude = unit_pow(std::abs(ratio));
    return 0.5 * (1.0 + (ratio < 0.0 ? -magnitude : magnitude));
}

double WeightTable::naive_forward_weight(double u, double v,
                                         double exponent) noexcept {
    const double sum = u + v;
    if (!(sum > 0.0)) {
        return 0.5;
    }
    const double ratio = (v - u) / sum;
    const double magnitude = std::pow(std::abs(ratio), exponent);
    return 0.5 * (1.0 + (ratio < 0.0 ? -magnitude : magnitude));
}

Weighting::Weighting(const TriangulationConfig& config,
                     const AssemblyTuning& tuning)
    : _mode(config.mode),
      _exponent(config.exponent),
      _tabulated(tuning.tabulated_weight),
      _table(config.exponent) {}

std::vector<double> weight_ratios(std::span<const double> areas,
                                  std::span<const std::uint64_t> rays_per_row,
                                  bool area_weights) {
    std::vector<double> ratio(areas.size(), 0.0);
    double rays_used = 0.0;
    if (area_weights) {
        // An integer sum and count, then one division: for N rays on each of
        // k faces this is (N k) / k, which is N exactly, so a uniform trace
        // divides by the same double as with the actual counts.
        std::uint64_t total = 0;
        std::uint64_t emitting = 0;
        for (const std::uint64_t rays : rays_per_row) {
            total += rays;
            emitting += rays > 0 ? 1U : 0U;
        }
        if (emitting > 0) {
            rays_used =
                static_cast<double>(total) / static_cast<double>(emitting);
        }
    }
    for (std::size_t face = 0; face < areas.size(); ++face) {
        if (rays_per_row[face] > 0) {
            ratio[face] =
                areas[face] / (area_weights
                                   ? rays_used
                                   : static_cast<double>(rays_per_row[face]));
        }
    }
    return ratio;
}

unsigned worker_count(const AssemblyTuning& tuning, std::size_t work_items,
                      std::size_t cells) {
    constexpr std::size_t parallel_cell_threshold = 1U << 18U;
    unsigned count = tuning.threads;
    if (count == 0) {
        if (cells < parallel_cell_threshold) {
            return 1;
        }
        count = static_cast<unsigned>(pycanha::application_threads());
    }
    count = std::max(count, 1U);
    return static_cast<unsigned>(
        std::min<std::size_t>(count, std::max<std::size_t>(work_items, 1)));
}

SparseMatrix pack_rows(std::span<const RowEntries> rows, Eigen::Index cols,
                       unsigned threads) {
    // The rows go straight into the matrix's own arrays: no intermediate
    // copy of the whole result.
    SparseMatrix matrix(static_cast<Eigen::Index>(rows.size()), cols);
    const std::span<SparseIndex> row_starts(matrix.outerIndexPtr(),
                                            rows.size() + 1);
    row_starts[0] = 0;
    std::size_t total = 0;
    for (std::size_t row = 0; row < rows.size(); ++row) {
        total += rows[row].columns.size();
        check_sparse_capacity(total);
        row_starts[row + 1] = static_cast<SparseIndex>(total);
    }
    if (total == 0) {
        return matrix;
    }
    matrix.resizeNonZeros(static_cast<Eigen::Index>(total));
    const std::span<SparseIndex> columns(matrix.innerIndexPtr(), total);
    const std::span<double> values(matrix.valuePtr(), total);
    parallel_for_index(rows.size(), threads, [&](std::size_t row) {
        const auto at = static_cast<std::size_t>(row_starts[row]);
        const std::size_t size = rows[row].columns.size();
        std::ranges::copy(rows[row].columns, columns.subspan(at, size).begin());
        std::ranges::copy(rows[row].values, values.subspan(at, size).begin());
    });
    return matrix;
}

namespace {

void sort_sparse_rows(SparseCells& cells,
                      std::span<const HostCountRow> host_rows,
                      unsigned threads) {
    const std::size_t faces = host_rows.size();
    cells.row_start.assign(faces + 1, 0);
    for (std::size_t row = 0; row < faces; ++row) {
        cells.row_start[row + 1] = cells.row_start[row] + host_rows[row].size();
    }
    cells.column = UninitArray<std::uint32_t>(cells.row_start[faces]);
    cells.value = UninitArray<std::uint64_t>(cells.row_start[faces]);
    parallel_for_index(faces, threads, [&](std::size_t row) {
        const std::size_t first = cells.row_start[row];
        const std::size_t size = cells.row_start[row + 1] - first;
        std::size_t at = first;
        for (const auto& [column, cell] : host_rows[row]) {
            cells.column[at] = column;
            cells.value[at] = cell;
            ++at;
        }
        // A row that comes in column order (a sorted row store) is done; one
        // that does not (a hash map) is sorted by column.
        if (std::ranges::is_sorted(cells.column.span().subspan(first, size))) {
            return;
        }
        using Entry = std::pair<std::uint32_t, std::uint64_t>;
        std::vector<Entry> entries(host_rows[row].begin(),
                                   host_rows[row].end());
        std::ranges::sort(entries, {}, &Entry::first);
        at = first;
        for (const auto& [column, cell] : entries) {
            cells.column[at] = column;
            cells.value[at] = cell;
            ++at;
        }
    });
}

// Bounds of `parts` runs of consecutive indices in [0, count) holding about
// the same share of `starts` (count + 1 ascending offsets): parts + 1
// ascending bounds from 0 to count; a run may be empty.
std::vector<std::size_t> balanced_runs(std::span<const std::size_t> starts,
                                       std::size_t count, std::size_t parts) {
    std::vector<std::size_t> bounds(parts + 1, count);
    bounds[0] = 0;
    const std::size_t total = starts[count];
    const auto offsets = starts.first(count + 1);
    for (std::size_t part = 1; part < parts; ++part) {
        const std::size_t target = total / parts * part;
        const auto index = static_cast<std::size_t>(
            std::ranges::lower_bound(offsets, target) - offsets.begin());
        bounds[part] = std::clamp(index, bounds[part - 1], count);
    }
    return bounds;
}

// Counting sort of the real-column block by column. Each worker owns a range
// of columns: it counts them, and after the offsets are laid out it scans
// every row in order and writes the entries of its own columns only. Every
// transposed row therefore lists its source rows in ascending order, exactly
// as one pass over all rows would, whatever the worker count; and each
// worker writes one compact stretch of the transpose, whose open cursors
// stay in its cache, instead of scattering over all of it.
void transpose_sparse_rows(SparseCells& cells, std::size_t faces,
                           unsigned threads) {
    const std::size_t parts =
        std::clamp<std::size_t>(threads, 1, std::max<std::size_t>(faces, 1));
    const auto workers = static_cast<unsigned>(parts);
    const std::span<const std::uint32_t> columns = cells.column.span();

    // transposed_start[column + 1] counts the column first.
    cells.transposed_start.assign(faces + 1, 0);
    parallel_for_index(parts, workers, [&](std::size_t part) {
        const std::size_t first = faces * part / parts;
        const std::size_t last = faces * (part + 1) / parts;
        for (const std::uint32_t column : columns) {
            if (column >= first && column < last) {
                ++cells.transposed_start[column + 1];
            }
        }
    });
    for (std::size_t column = 0; column < faces; ++column) {
        cells.transposed_start[column + 1] += cells.transposed_start[column];
    }
    const std::size_t total = cells.transposed_start[faces];
    cells.transposed_row = UninitArray<std::uint32_t>(total);
    cells.transposed_value = UninitArray<std::uint64_t>(total);

    const std::vector<std::size_t> owned =
        balanced_runs(cells.transposed_start, faces, parts);
    parallel_for_index(parts, workers, [&](std::size_t part) {
        const std::size_t first = owned[part];
        const std::size_t last = owned[part + 1];
        if (first == last) {
            return;
        }
        std::vector<std::size_t> cursor(
            cells.transposed_start.begin() + static_cast<std::ptrdiff_t>(first),
            cells.transposed_start.begin() + static_cast<std::ptrdiff_t>(last));
        for (std::size_t row = 0; row < faces; ++row) {
            for (std::size_t at = cells.row_start[row];
                 at < cells.row_start[row + 1]; ++at) {
                const std::uint32_t column = columns[at];
                if (column < first || column >= last) {
                    continue;
                }
                const std::size_t target = cursor[column - first]++;
                cells.transposed_row[target] = static_cast<std::uint32_t>(row);
                cells.transposed_value[target] = cells.value[at];
            }
        }
    });
}

}  // namespace

SparseCells build_sparse(std::span<const HostCountRow> host_rows,
                         std::size_t faces, unsigned threads) {
    if (host_rows.size() != faces) {
        throw std::invalid_argument(
            "pycanha::radiative: the tiled cell rows do not match the "
            "face count");
    }
    SparseCells cells;
    sort_sparse_rows(cells, host_rows, threads);
    transpose_sparse_rows(cells, faces, threads);
    return cells;
}

RowBounds row_bounds(const SparseCells& cells, std::size_t faces,
                     unsigned threads) {
    RowBounds bounds;
    bounds.pairs.assign(faces, 0);
    bounds.cells.assign(faces, 0);
    const std::span<const std::uint32_t> columns = cells.column.span();
    const std::span<const std::uint32_t> sources = cells.transposed_row.span();
    parallel_for_index(faces, threads, [&](std::size_t row) {
        const std::size_t first = cells.row_start[row];
        const std::size_t last = cells.row_start[row + 1];
        // Both runs are sorted: the forward one by column, the transposed
        // one by source row.
        const auto forward = columns.subspan(first, last - first);
        const auto upper = std::ranges::lower_bound(forward, row);
        const std::size_t begin = cells.transposed_start[row];
        const auto backward =
            sources.subspan(begin, cells.transposed_start[row + 1] - begin);
        const auto below = std::ranges::upper_bound(backward, row);
        bounds.pairs[row] = static_cast<std::size_t>(forward.end() - upper) +
                            static_cast<std::size_t>(backward.end() - below);
        bounds.cells[row] = last - first;
    });
    return bounds;
}

void reserve_rows(const RowBounds& bounds, bool with_variances, RowArena& arena,
                  std::span<RowEntries> rows, std::span<RowEntries> full_rows) {
    // Room per array beyond its entries: it can start up to an alignment past
    // where the last one ended, and a checked standard library keeps some
    // bookkeeping per container with its allocator. Unused room is only
    // reserved, at the end of the block, never touched.
    constexpr std::size_t padding = 3 * alignof(std::max_align_t);
    const std::size_t entry_bytes = sizeof(SparseIndex) + sizeof(double);
    const std::size_t pair_bytes =
        entry_bytes + (with_variances ? sizeof(double) : 0);
    const std::size_t pair_arrays = with_variances ? 3 : 2;
    std::size_t bytes = 0;
    for (std::size_t row = 0; row < rows.size(); ++row) {
        bytes += (bounds.pairs[row] * pair_bytes) + (pair_arrays * padding);
    }
    for (std::size_t row = 0; row < full_rows.size(); ++row) {
        bytes += (bounds.cells[row] * entry_bytes) + (2 * padding);
    }
    arena.reserve(bytes);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        rows[row] = RowEntries(arena, bounds.pairs[row], with_variances);
    }
    for (std::size_t row = 0; row < full_rows.size(); ++row) {
        full_rows[row] =
            RowEntries(arena, bounds.cells[row], /*with_variances=*/false);
    }
}

HostRows::HostRows(ChunkPool* pool) : _pool(pool) {
    _arenas.push_back(std::make_unique<RowArena>(_pool));
}

void HostRows::resize(std::size_t count) {
    _rows.clear();
    _rows.reserve(count);
    for (std::size_t row = 0; row < count; ++row) {
        _rows.emplace_back(*_arenas.back());
    }
}

void HostRows::clear() {
    const std::size_t count = _rows.size();
    // The rows go first, whatever their containers still hold of the arena
    // (a checked standard library keeps a proxy per container there), so
    // the arena can start over.
    _rows.clear();
    _arenas.erase(_arenas.begin(), _arenas.end() - 1);
    if (!_arenas.back()->rewind()) {
        _arenas.back() = std::make_unique<RowArena>(_pool);
    }
    resize(count);
}

void HostRows::compact(unsigned threads, std::size_t floor) {
    const RowArena& current = *_arenas.back();
    const std::size_t abandoned = current.abandoned_bytes();
    const std::size_t live = current.live_bytes();
    if (abandoned < floor || abandoned <= live) {
        return;
    }
    // Room per row as in reserve_rows: padding and a checked library's
    // bookkeeping.
    auto fresh = std::make_unique<RowArena>(_pool);
    fresh->reserve(live + (_rows.size() * 3 * alignof(std::max_align_t)));
    _arenas.push_back(std::move(fresh));
    RowArena& target = *_arenas.back();
    // A failure here leaves each row in one of the two arenas, both kept.
    parallel_for_index(_rows.size(), threads,
                       [&](std::size_t row) { _rows[row].move_to(target); });
    _arenas.erase(_arenas.begin(), _arenas.end() - 1);
}

}  // namespace pycanha::radiative::detail
