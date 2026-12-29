// Coupling cut-off (rule and switches in settings.hpp, entry point in
// cutoff.hpp).
//
// Three passes over the stored couplings, each deterministic whatever the
// worker count:
//  1. every ranked coupling is listed under both of its faces;
//  2. each face sorts its own list and marks, against its own budget, the
//     couplings it would give up. A face writes only the marks of its own
//     side of an entry, so the faces run in parallel without sharing state;
//  3. each row is rebuilt without the removed couplings, with what its face
//     lost booked in the column the remainder switch names.
// Every face decides on the matrix as it was handed in, so no decision
// depends on another one or on the order the faces are visited in.

#include "pycanha-core/radiative/cutoff.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "csr_assembly.hpp"
#include "cutoff_impl.hpp"
#include "pair_walk.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "pycanha-core/utils/parallel_for.hpp"

namespace pycanha::radiative {

namespace detail {

namespace {

// Below this many stored couplings the passes run inline: starting workers
// would cost more than the work.
constexpr std::size_t parallel_entry_threshold = std::size_t{1} << 18U;

// One coupling as one of its two faces sees it.
struct Candidate {
    double magnitude = 0.0;
    std::size_t partner = 0;
    std::size_t entry = 0;
};

// One value a row gains, at `column`.
struct Addition {
    SparseIndex column = 0;
    double value = 0.0;
};

// The stored arrays of a compressed row-major matrix.
struct Storage {
    std::span<const SparseIndex> outer;
    std::span<const SparseIndex> inner;
    std::span<const double> values;

    [[nodiscard]] std::size_t first(std::size_t row) const {
        return static_cast<std::size_t>(outer[row]);
    }
    [[nodiscard]] std::size_t last(std::size_t row) const {
        return static_cast<std::size_t>(outer[row + 1]);
    }
};

struct Shape {
    std::size_t rows = 0;
    // The three bucket columns follow the coupling block.
    bool buckets = false;
    // Row of the space node of a square matrix; `rows` when there is none.
    std::size_t space = 0;
};

// Whether the coupling at (row, column) takes part in the ranking: a real
// coupling between two different faces, neither of them the space node.
[[nodiscard]] bool ranked(const Shape& shape, std::size_t row,
                          std::size_t column) {
    return column < shape.rows && column != row && row != shape.space &&
           column != shape.space;
}

// Throws unless the matrix and the arguments fit together; returns whether
// the matrix has the bucket columns.
bool check_arguments(const SparseMatrix& matrix, const CouplingCutoff& cutoff,
                     Eigen::Index space_node) {
    validate_cutoff(cutoff);
    const Eigen::Index rows = matrix.rows();
    const bool buckets = matrix.cols() == rows + num_virtual_columns;
    if (!buckets && matrix.cols() != rows) {
        throw std::invalid_argument(
            "pycanha::radiative: cut_couplings needs a square coupling "
            "matrix or one with the three bucket columns after it");
    }
    if (space_node >= 0 && (buckets || space_node >= rows)) {
        throw std::invalid_argument(
            "pycanha::radiative: space_node must be a row of a square "
            "coupling matrix (with the bucket columns, space is the space "
            "column)");
    }
    if (!buckets && space_node < 0 &&
        cutoff.remainder == CutoffRemainder::Space) {
        throw std::invalid_argument(
            "pycanha::radiative: the Space remainder of a square coupling "
            "matrix needs its space_node");
    }
    return buckets;
}

// Every ranked coupling, once under each of its faces. A face's list comes
// out in ascending partner order: first the entries of the rows above it
// that reach its column, then the entries of its own row.
struct Lists {
    std::vector<std::size_t> start;
    std::vector<Candidate> items;

    [[nodiscard]] std::span<Candidate> of(std::size_t face) {
        return std::span<Candidate>(items).subspan(
            start[face], start[face + 1] - start[face]);
    }
};

// Counts the ranked couplings of every face into `start` (not yet summed),
// refusing a matrix the rule cannot read.
void count_candidates(const Storage& storage, const Shape& shape,
                      std::vector<std::size_t>& start) {
    for (std::size_t row = 0; row < shape.rows; ++row) {
        for (std::size_t entry = storage.first(row); entry < storage.last(row);
             ++entry) {
            const auto column = static_cast<std::size_t>(storage.inner[entry]);
            if (column < row) {
                throw std::invalid_argument(
                    "pycanha::radiative: cut_couplings expects an "
                    "upper-triangular matrix, and an entry lies below the "
                    "diagonal");
            }
            if (!ranked(shape, row, column)) {
                continue;
            }
            if (!std::isfinite(storage.values[entry])) {
                throw std::invalid_argument(
                    "pycanha::radiative: cut_couplings met a coupling that "
                    "is not finite");
            }
            ++start[row + 1];
            ++start[column + 1];
        }
    }
}

[[nodiscard]] Lists list_candidates(const Storage& storage,
                                    const Shape& shape) {
    Lists lists;
    lists.start.assign(shape.rows + 1, 0);
    count_candidates(storage, shape, lists.start);
    for (std::size_t row = 0; row < shape.rows; ++row) {
        lists.start[row + 1] += lists.start[row];
    }
    lists.items.resize(lists.start[shape.rows]);
    std::vector<std::size_t> next(
        lists.start.begin(),
        lists.start.begin() + static_cast<std::ptrdiff_t>(shape.rows));
    for (std::size_t row = 0; row < shape.rows; ++row) {
        for (std::size_t entry = storage.first(row); entry < storage.last(row);
             ++entry) {
            const auto column = static_cast<std::size_t>(storage.inner[entry]);
            if (!ranked(shape, row, column)) {
                continue;
            }
            const double magnitude = std::abs(storage.values[entry]);
            lists.items[next[row]++] = {
                .magnitude = magnitude, .partner = column, .entry = entry};
            lists.items[next[column]++] = {
                .magnitude = magnitude, .partner = row, .entry = entry};
        }
    }
    return lists;
}

// The two marks of an entry, one written by each of its faces.
struct Marks {
    std::vector<std::uint8_t> by_row;
    std::vector<std::uint8_t> by_column;
};

// Ranks one face's couplings from the smallest up and marks those its budget
// lets go. Ties are broken by the partner's index so the outcome is fixed.
void mark_face(std::span<Candidate> own, std::size_t face,
               const CouplingCutoff& cutoff, Marks& marks) {
    std::ranges::sort(own, [](const Candidate& lhs, const Candidate& rhs) {
        if (lhs.magnitude != rhs.magnitude) {
            return lhs.magnitude < rhs.magnitude;
        }
        return lhs.partner < rhs.partner;
    });
    const double total =
        std::accumulate(own.begin(), own.end(), 0.0,
                        [](double sum, const Candidate& candidate) {
                            return sum + candidate.magnitude;
                        });
    const double budget = cutoff.fraction * total;
    double marked = 0.0;
    for (const Candidate& candidate : own) {
        if (cutoff.limit == CutoffLimit::AtMost) {
            const double reached = marked + candidate.magnitude;
            if (reached > budget) {
                break;
            }
            marked = reached;
        } else {
            if (marked >= budget) {
                break;
            }
            marked += candidate.magnitude;
        }
        // In the upper triangle a face is the row of an entry exactly when
        // its partner lies to its right.
        if (candidate.partner > face) {
            marks.by_row[candidate.entry] = 1;
        } else {
            marks.by_column[candidate.entry] = 1;
        }
    }
}

// What the marks remove under the pair rule.
struct Removal {
    std::vector<std::uint8_t> gone;
    CutoffSummary summary;
};

[[nodiscard]] Removal select_removed(const Marks& marks,
                                     std::span<const double> values,
                                     CutoffPairRule rule) {
    Removal removal;
    removal.gone.assign(values.size(), 0);
    const bool either = rule == CutoffPairRule::EitherFace;
    for (std::size_t entry = 0; entry < values.size(); ++entry) {
        const bool by_row = marks.by_row[entry] != 0;
        const bool by_column = marks.by_column[entry] != 0;
        if (either ? (by_row || by_column) : (by_row && by_column)) {
            removal.gone[entry] = 1;
            ++removal.summary.removed;
            removal.summary.removed_total += values[entry];
        }
    }
    return removal;
}

// What each face lost, summed over its own list in its ranked order.
[[nodiscard]] std::vector<double> face_losses(
    Lists& lists, std::span<const std::uint8_t> gone,
    std::span<const double> values, unsigned threads) {
    const std::size_t faces = lists.start.size() - 1;
    std::vector<double> lost(faces, 0.0);
    parallel_for_index(faces, threads, [&](std::size_t face) {
        const std::span<Candidate> own = lists.of(face);
        lost[face] =
            std::accumulate(own.begin(), own.end(), 0.0,
                            [&](double sum, const Candidate& candidate) {
                                return gone[candidate.entry] != 0
                                           ? sum + values[candidate.entry]
                                           : sum;
                            });
    });
    return lost;
}

// Where the loss of each row is booked. With bucket columns each row books
// its own loss in its own row. In a square matrix the coupling of node n to
// the space node s sits in row min(n, s), so the rows before s book there,
// and the space row collects the losses of every node after it.
struct Booking {
    Shape shape;
    // Nothing is booked: the Lost remainder of a square matrix.
    bool nowhere = false;
    SparseIndex bucket_column = 0;
    std::vector<double> lost;
    std::vector<Addition> space_row;
};

[[nodiscard]] Booking make_booking(const Shape& shape,
                                   CutoffRemainder remainder,
                                   std::vector<double> lost) {
    Booking booking;
    booking.shape = shape;
    const bool to_space = remainder == CutoffRemainder::Space;
    booking.nowhere = !shape.buckets && !to_space;
    booking.bucket_column = static_cast<SparseIndex>(
        shape.rows + static_cast<std::size_t>(to_space ? space_column_offset
                                                       : lost_column_offset));
    booking.lost = std::move(lost);
    if (!shape.buckets && to_space) {
        for (std::size_t node = shape.space + 1; node < shape.rows; ++node) {
            if (booking.lost[node] != 0.0) {
                booking.space_row.push_back(
                    {.column = static_cast<SparseIndex>(node),
                     .value = booking.lost[node]});
            }
        }
    }
    return booking;
}

// The additions of row `row`, ascending in column; `single` is the storage
// of a row that gains one value.
[[nodiscard]] std::span<const Addition> additions_of(
    const Booking& booking, std::size_t row, std::array<Addition, 1>& single) {
    const Shape& shape = booking.shape;
    if (booking.nowhere) {
        return {};
    }
    if (!shape.buckets && row == shape.space) {
        return booking.space_row;
    }
    if (booking.lost[row] == 0.0 || (!shape.buckets && row > shape.space)) {
        return {};
    }
    single[0] = {.column = shape.buckets
                               ? booking.bucket_column
                               : static_cast<SparseIndex>(shape.space),
                 .value = booking.lost[row]};
    return single;
}

// Writes row `row` without its removed entries and with `additions` merged
// in (both ascending in column), handing each (column, value) to `sink`.
template <typename Sink>
void rebuild_row(const Storage& storage, std::size_t row,
                 std::span<const std::uint8_t> gone,
                 std::span<const Addition> additions, const Sink& sink) {
    std::size_t next = 0;
    for (std::size_t entry = storage.first(row); entry < storage.last(row);
         ++entry) {
        if (gone[entry] != 0) {
            continue;
        }
        const SparseIndex column = storage.inner[entry];
        double value = storage.values[entry];
        while (next < additions.size() && additions[next].column < column) {
            sink(additions[next].column, additions[next].value);
            ++next;
        }
        if (next < additions.size() && additions[next].column == column) {
            value += additions[next].value;
            ++next;
        }
        sink(column, value);
    }
    for (; next < additions.size(); ++next) {
        sink(additions[next].column, additions[next].value);
    }
}

// The matrix without the removed entries and with the losses booked: every
// row is sized first, then filled at its offset.
[[nodiscard]] SparseMatrix rebuild(const Storage& storage, Eigen::Index cols,
                                   std::span<const std::uint8_t> gone,
                                   const Booking& booking, unsigned threads) {
    const std::size_t faces = booking.shape.rows;
    std::vector<std::size_t> sizes(faces, 0);
    parallel_for_index(faces, threads, [&](std::size_t row) {
        std::array<Addition, 1> single{};
        std::size_t count = 0;
        rebuild_row(
            storage, row, gone, additions_of(booking, row, single),
            [&count](SparseIndex /*column*/, double /*value*/) { ++count; });
        sizes[row] = count;
    });
    std::vector<SparseIndex> row_starts(faces + 1, 0);
    std::size_t total = 0;
    for (std::size_t row = 0; row < faces; ++row) {
        total += sizes[row];
        check_sparse_capacity(total);
        row_starts[row + 1] = static_cast<SparseIndex>(total);
    }
    std::vector<SparseIndex> columns(total);
    std::vector<double> values(total);
    parallel_for_index(faces, threads, [&](std::size_t row) {
        std::array<Addition, 1> single{};
        auto at = static_cast<std::size_t>(row_starts[row]);
        rebuild_row(storage, row, gone, additions_of(booking, row, single),
                    [&](SparseIndex column, double value) {
                        columns[at] = column;
                        values[at] = value;
                        ++at;
                    });
    });
    return make_csr(static_cast<Eigen::Index>(faces), cols, row_starts, columns,
                    values);
}

}  // namespace

void validate_cutoff(const CouplingCutoff& cutoff) {
    if (std::isnan(cutoff.fraction) || cutoff.fraction < 0.0 ||
        cutoff.fraction >= 1.0) {
        throw std::invalid_argument(
            "pycanha::radiative: the coupling cut-off fraction must be in "
            "[0, 1)");
    }
}

CutoffSummary cut_couplings(SparseMatrix& matrix, const CouplingCutoff& cutoff,
                            Eigen::Index space_node, unsigned threads) {
    const bool buckets = check_arguments(matrix, cutoff, space_node);
    if (cutoff.fraction == 0.0) {
        return {};
    }

    matrix.makeCompressed();
    const auto faces = static_cast<std::size_t>(matrix.rows());
    const auto stored = static_cast<std::size_t>(matrix.nonZeros());
    const Storage storage{
        .outer =
            std::span<const SparseIndex>(matrix.outerIndexPtr(), faces + 1),
        .inner = std::span<const SparseIndex>(matrix.innerIndexPtr(), stored),
        .values = std::span<const double>(matrix.valuePtr(), stored)};
    const Shape shape{.rows = faces,
                      .buckets = buckets,
                      .space = space_node >= 0
                                   ? static_cast<std::size_t>(space_node)
                                   : faces};
    if (threads == 0) {
        threads = stored < parallel_entry_threshold
                      ? 1U
                      : pycanha::utils::workers_for(faces);
    }

    Lists lists = list_candidates(storage, shape);
    Marks marks{.by_row = std::vector<std::uint8_t>(stored, 0),
                .by_column = std::vector<std::uint8_t>(stored, 0)};
    parallel_for_index(faces, threads, [&](std::size_t face) {
        mark_face(lists.of(face), face, cutoff, marks);
    });
    const Removal removal =
        select_removed(marks, storage.values, cutoff.pair_rule);
    if (removal.summary.removed == 0) {
        return removal.summary;
    }
    const Booking booking =
        make_booking(shape, cutoff.remainder,
                     face_losses(lists, removal.gone, storage.values, threads));
    matrix = rebuild(storage, matrix.cols(), removal.gone, booking, threads);
    return removal.summary;
}

void apply_cutoff(SparseMatrix& matrix, const CouplingCutoff& cutoff,
                  TraceStats& stats, unsigned threads) {
    if (cutoff.fraction == 0.0 || cutoff.stage != CutoffStage::AfterCombining) {
        return;
    }
    const CutoffSummary summary = cut_couplings(matrix, cutoff, -1, threads);
    stats.cutoff_removed = summary.removed;
    stats.cutoff_removed_total = summary.removed_total;
}

void DirectionalCut::record(std::span<const double> scale, double inv_scale,
                            TraceStats& stats) const {
    if (!active()) {
        return;
    }
    std::uint64_t count = 0;
    double total = 0.0;
    for (std::size_t face = 0; face < _keys.size(); ++face) {
        count += _given_up_counts[face];
        total += scale[face] *
                 (static_cast<double>(_given_up_cells[face]) * inv_scale);
    }
    stats.cutoff_removed = count;
    stats.cutoff_removed_total = total;
}

void DirectionalCut::rank(std::size_t row, std::vector<Estimate>& estimates,
                          const CouplingCutoff& cutoff) {
    std::ranges::sort(estimates);
    const double total =
        std::accumulate(estimates.begin(), estimates.end(), 0.0,
                        [](double sum, const Estimate& estimate) {
                            return sum + static_cast<double>(estimate.first);
                        });
    const double budget = cutoff.fraction * total;
    std::uint64_t given_up = 0;
    std::size_t count = 0;
    for (const Estimate& estimate : estimates) {
        if (cutoff.limit == CutoffLimit::AtMost) {
            if (static_cast<double>(given_up + estimate.first) > budget) {
                break;
            }
        } else if (static_cast<double>(given_up) >= budget) {
            break;
        }
        given_up += estimate.first;
        ++count;
    }
    if (count < estimates.size()) {
        _keys[row] = {.cell = estimates[count].first,
                      .column = estimates[count].second};
    } else {
        _keys[row] = {.cell = std::numeric_limits<std::uint64_t>::max(),
                      .column = std::numeric_limits<std::size_t>::max()};
    }
    _given_up_cells[row] = given_up;
    _given_up_counts[row] = count;
}

namespace {

template <typename Cell>
void dense_row_estimates(
    const DenseCells<Cell>& cells, std::size_t row, std::size_t faces,
    std::vector<std::pair<std::uint64_t, std::size_t>>& estimates) {
    const std::span<const Cell> cell_row = cells.row(row).first(faces);
    for (std::size_t column = 0; column < faces; ++column) {
        if (cell_row[column] != 0) {
            estimates.emplace_back(static_cast<std::uint64_t>(cell_row[column]),
                                   column);
        }
    }
}

}  // namespace

void DirectionalCut::row_estimates(const DenseCells<std::uint32_t>& cells,
                                   std::size_t row, std::size_t faces,
                                   std::vector<Estimate>& estimates) {
    dense_row_estimates(cells, row, faces, estimates);
}

void DirectionalCut::row_estimates(const DenseCells<std::uint64_t>& cells,
                                   std::size_t row, std::size_t faces,
                                   std::vector<Estimate>& estimates) {
    dense_row_estimates(cells, row, faces, estimates);
}

void DirectionalCut::row_estimates(const SparseCells& cells, std::size_t row,
                                   std::size_t faces,
                                   std::vector<Estimate>& estimates) {
    for (std::size_t at = cells.row_start[row]; at < cells.row_start[row + 1];
         ++at) {
        const std::size_t column = cells.column[at];
        if (column < faces && cells.value[at] != 0) {
            estimates.emplace_back(cells.value[at], column);
        }
    }
}

}  // namespace detail

CutoffSummary cut_couplings(SparseMatrix& matrix, const CouplingCutoff& cutoff,
                            Eigen::Index space_node) {
    return detail::cut_couplings(matrix, cutoff, space_node, 0);
}

}  // namespace pycanha::radiative
