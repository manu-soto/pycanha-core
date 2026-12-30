#include "pycanha-core/parameters/table.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/thermaldata/interpolation_utils.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"

namespace pycanha {

namespace {

constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();

[[nodiscard]] std::span<const double> x_of(const detail::TableView& table) {
    // A named span: some analyzers read `return {pointer, size}` as a list
    // of two elements.
    const std::span<const double> values(table.x,
                                         static_cast<std::size_t>(table.size));
    return values;
}

[[nodiscard]] std::span<const double> y_of(const detail::TableView& table) {
    // A named span: some analyzers read `return {pointer, size}` as a list
    // of two elements.
    const std::span<const double> values(table.y,
                                         static_cast<std::size_t>(table.size));
    return values;
}

// The segment [i, i + 1] that holds `argument`, which is inside the range,
// and the position in it. A breakpoint starts the segment above it, except
// the last one.
struct Segment {
    std::size_t lower{0U};
    double fraction{0.0};
};

[[nodiscard]] Segment find_segment(std::span<const double> x, double argument) {
    const auto above = std::ranges::upper_bound(x, argument);
    const auto bound = static_cast<std::size_t>(above - x.begin());
    const std::size_t lower = std::min(bound, x.size() - 1U) - 1U;
    return {.lower = lower,
            .fraction = (argument - x[lower]) / (x[lower + 1U] - x[lower])};
}

[[nodiscard]] double segment_slope(std::span<const double> x,
                                   std::span<const double> y,
                                   std::size_t lower) {
    return (y[lower + 1U] - y[lower]) / (x[lower + 1U] - x[lower]);
}

[[noreturn]] void throw_out_of_range(const detail::TableView& table,
                                     double argument) {
    const auto x = x_of(table);
    throw std::out_of_range(
        std::format("Table '{}' was queried at {}, outside its range [{}, {}]",
                    table.name == nullptr ? std::string("?") : *table.name,
                    argument, x.front(), x.back()));
}

// The argument a periodic table is looked up at; other tables keep theirs.
[[nodiscard]] double wrap_argument(const detail::TableView& table,
                                   double argument) {
    const auto x = x_of(table);
    return table.extrap == ExtrapolationMethod::Periodic
               ? detail::wrap_periodic(argument, x.front(), x.back())
               : argument;
}

// The out-of-range branch of table_value, kept apart from the lookup.
[[nodiscard]] double value_outside(const detail::TableView& table,
                                   double argument) {
    const auto x = x_of(table);
    const auto y = y_of(table);
    if (std::isnan(argument)) {
        if (table.extrap == ExtrapolationMethod::Throw) {
            throw_out_of_range(table, argument);
        }
        if (table.range != nullptr) {
            table.range->note(argument, table.time);
        }
        return nan_value;
    }
    switch (table.extrap) {
        case ExtrapolationMethod::Linear: {
            if (x.size() == 1U) {
                return y.front();
            }
            const std::size_t lower = argument < x.front() ? 0U : x.size() - 2U;
            return y[lower] +
                   ((argument - x[lower]) * segment_slope(x, y, lower));
        }
        case ExtrapolationMethod::Constant:
            if (table.range != nullptr) {
                table.range->note(argument, table.time);
            }
            return argument < x.front() ? y.front() : y.back();
        case ExtrapolationMethod::Throw:
            throw_out_of_range(table, argument);
        case ExtrapolationMethod::Periodic:
            // Wrapped before the lookup, so never outside the range.
            break;
    }
    return nan_value;
}

[[nodiscard]] double slope_outside(const detail::TableView& table,
                                   double argument) {
    const auto x = x_of(table);
    if (std::isnan(argument)) {
        return value_outside(table, argument);
    }
    switch (table.extrap) {
        case ExtrapolationMethod::Linear:
            // A stepped table extends its end segment as a linear one does.
            if (x.size() == 1U) {
                return 0.0;
            }
            return segment_slope(x, y_of(table),
                                 argument < x.front() ? 0U : x.size() - 2U);
        case ExtrapolationMethod::Constant:
            if (table.range != nullptr) {
                table.range->note(argument, table.time);
            }
            return 0.0;
        case ExtrapolationMethod::Throw:
            throw_out_of_range(table, argument);
        case ExtrapolationMethod::Periodic:
            // Wrapped before the lookup, so never outside the range.
            break;
    }
    return nan_value;
}

// The integral of table_value over [from, to], inside the range (x has at
// least two points), segment by segment from the one holding `from`. On a
// linear segment the integral is the length times the mean of the end
// values; a stepped segment holds one value.
[[nodiscard]] double integral_inside(const detail::TableView& table,
                                     double from, double to) {
    if (!(to > from)) {
        return 0.0;
    }
    const auto x = x_of(table);
    const auto y = y_of(table);
    const std::span<const double> slopes(table.slopes, x.size() - 1U);
    double integral = 0.0;
    std::size_t lower = find_segment(x, from).lower;
    double start = from;
    while (true) {
        const double end = std::min(to, x[lower + 1U]);
        const double length = end - start;
        switch (table.interp) {
            case InterpolationMethod::Linear: {
                const double middle = 0.5 * (start + end);
                integral +=
                    length * (y[lower] + ((middle - x[lower]) * slopes[lower]));
                break;
            }
            case InterpolationMethod::NearestLower:
            case InterpolationMethod::Step:
                integral += length * y[lower];
                break;
            case InterpolationMethod::NearestUpper:
                integral += length * y[lower + 1U];
                break;
        }
        if (end >= to) {
            return integral;
        }
        start = end;
        ++lower;
    }
}

// The integral of table_value over [from, to], which lies wholly below or
// wholly above the range of a table that is not periodic. Records or throws
// at the outer end as table_value does there.
[[nodiscard]] double integral_outside(const detail::TableView& table,
                                      double from, double to) {
    const auto x = x_of(table);
    const auto y = y_of(table);
    const bool below = to <= x.front();
    const double outer = below ? from : to;
    switch (table.extrap) {
        case ExtrapolationMethod::Linear: {
            if (x.size() == 1U) {
                return (to - from) * y.front();
            }
            const std::size_t lower = below ? 0U : x.size() - 2U;
            const double middle = 0.5 * (from + to);
            return (to - from) * (y[lower] + ((middle - x[lower]) *
                                              segment_slope(x, y, lower)));
        }
        case ExtrapolationMethod::Constant:
            if (table.range != nullptr) {
                table.range->note(outer, table.time);
            }
            return (to - from) * (below ? y.front() : y.back());
        case ExtrapolationMethod::Throw:
            throw_out_of_range(table, outer);
        case ExtrapolationMethod::Periodic:
            break;
    }
    return nan_value;
}

// The integral of a periodic table over [from, to]: its whole periods
// between the two, counted from where each argument wraps to, plus the
// signed integral between the wrapped arguments.
[[nodiscard]] double integral_periodic(const detail::TableView& table,
                                       double from, double to) {
    const auto x = x_of(table);
    const double period = x.back() - x.front();
    const double wrapped_from =
        detail::wrap_periodic(from, x.front(), x.back());
    const double wrapped_to = detail::wrap_periodic(to, x.front(), x.back());
    // From the wrapped arguments themselves, so that a rounding of the wrap
    // at the seam cannot lose or add a period.
    const double periods =
        std::round(((to - wrapped_to) - (from - wrapped_from)) / period);
    double integral =
        periods == 0.0 ? 0.0
                       : periods * integral_inside(table, x.front(), x.back());
    if (wrapped_to >= wrapped_from) {
        integral += integral_inside(table, wrapped_from, wrapped_to);
    } else {
        integral -= integral_inside(table, wrapped_to, wrapped_from);
    }
    return integral;
}

// Writes through atomic references: note() reads the range without the lock.
// The flag is set last, so a reader that sees it also sees the range.
void record_query(detail::TableRangeRecord& record, double argument,
                  const double* time) noexcept {
    const std::atomic_ref<double> min_argument(record.min_argument);
    const std::atomic_ref<double> max_argument(record.max_argument);
    const std::atomic_ref<bool> out_of_range(record.out_of_range);
    if (!out_of_range.load(std::memory_order_relaxed)) {
        record.first_time = time == nullptr ? nan_value : *time;
        record.first_argument = argument;
        min_argument.store(argument, std::memory_order_relaxed);
        max_argument.store(argument, std::memory_order_relaxed);
        out_of_range.store(true, std::memory_order_release);
        return;
    }
    // fmin / fmax ignore a NaN operand, so a NaN query never hides the range.
    min_argument.store(
        std::fmin(min_argument.load(std::memory_order_relaxed), argument),
        std::memory_order_relaxed);
    max_argument.store(
        std::fmax(max_argument.load(std::memory_order_relaxed), argument),
        std::memory_order_relaxed);
}

}  // namespace

namespace detail {

void TableRangeRecord::note(double argument, const double* time) noexcept {
    // Formulas may be evaluated on several threads, which may all keep
    // querying outside the range: a query the record already covers writes
    // nothing and takes no lock.
    if (std::atomic_ref<bool>(out_of_range).load(std::memory_order_acquire) &&
        (argument >= std::atomic_ref<double>(min_argument)
                         .load(std::memory_order_relaxed)) &&
        (argument <= std::atomic_ref<double>(max_argument)
                         .load(std::memory_order_relaxed))) {
        return;
    }
    // The others are rare, so one lock for every record is enough.
    static std::atomic_flag busy;
    while (busy.test_and_set(std::memory_order_acquire)) {
        busy.wait(true, std::memory_order_relaxed);
    }
    record_query(*this, argument, time);
    busy.clear(std::memory_order_release);
    busy.notify_one();
}

double table_value_general(const TableView& table, double argument) {
    const auto x = x_of(table);
    const double wrapped = wrap_argument(table, argument);
    // False for a NaN argument too, which then takes the out-of-range branch.
    const bool inside = (wrapped >= x.front()) && (wrapped <= x.back());
    if (!inside) {
        return value_outside(table, wrapped);
    }
    const auto y = y_of(table);
    if (x.size() == 1U) {
        return y.front();
    }

    const auto [lower, fraction] = find_segment(x, wrapped);
    switch (table.interp) {
        case InterpolationMethod::Linear: {
            // As in table_value, so both paths give the same bits.
            const std::span<const double> slopes(table.slopes, x.size() - 1U);
            return y[lower] + ((wrapped - x[lower]) * slopes[lower]);
        }
        case InterpolationMethod::NearestLower:
        case InterpolationMethod::Step:
            return fraction >= 1.0 ? y[lower + 1U] : y[lower];
        case InterpolationMethod::NearestUpper:
            return fraction <= 0.0 ? y[lower] : y[lower + 1U];
    }
    return nan_value;
}

double table_slope(const TableView& table, double argument) {
    const auto x = x_of(table);
    const double wrapped = wrap_argument(table, argument);
    const bool inside = (wrapped >= x.front()) && (wrapped <= x.back());
    if (!inside) {
        return slope_outside(table, wrapped);
    }
    if ((x.size() == 1U) || (table.interp != InterpolationMethod::Linear)) {
        return 0.0;
    }
    const std::span<const double> slopes(table.slopes, x.size() - 1U);
    return slopes[find_segment(x, wrapped).lower];
}

double table_mean(const TableView& table, double from, double to) {
    if (std::isnan(from) || std::isnan(to)) {
        return value_outside(table, nan_value);
    }
    if ((from == to) || !std::isfinite(from) || !std::isfinite(to)) {
        return table_value(table, std::isfinite(to) ? from : to);
    }
    const double low = std::min(from, to);
    const double high = std::max(from, to);
    if (table.extrap == ExtrapolationMethod::Periodic) {
        return integral_periodic(table, low, high) / (high - low);
    }
    const auto x = x_of(table);
    double integral = 0.0;
    if (low < x.front()) {
        integral += integral_outside(table, low, std::min(high, x.front()));
    }
    if (high > x.back()) {
        integral += integral_outside(table, std::max(low, x.back()), high);
    }
    if (x.size() > 1U) {
        integral += integral_inside(table, std::max(low, x.front()),
                                    std::min(high, x.back()));
    }
    return integral / (high - low);
}

double table_mean_slope(const TableView& table, double from, double to) {
    if (std::isnan(from) || std::isnan(to)) {
        return value_outside(table, nan_value);
    }
    if (from == to) {
        return 0.5 * table_slope(table, from);
    }
    if (!std::isfinite(from) || !std::isfinite(to)) {
        return 0.0;
    }
    const auto x = x_of(table);
    // Inside one linear segment the mean is the value at the midpoint, whose
    // derivative is half the slope: no difference of nearby values there.
    const bool inside = (std::min(from, to) >= x.front()) &&
                        (std::max(from, to) <= x.back()) &&
                        (table.extrap != ExtrapolationMethod::Periodic);
    if (inside && (x.size() > 1U) &&
        (table.interp == InterpolationMethod::Linear)) {
        const std::size_t lower = find_segment(x, from).lower;
        if (lower == find_segment(x, to).lower) {
            const std::span<const double> slopes(table.slopes, x.size() - 1U);
            return 0.5 * slopes[lower];
        }
    }
    return (table_mean(table, from, to) - table_value(table, from)) /
           (to - from);
}

}  // namespace detail

Table::Table(std::string name, LookupTable1D lookup_table, Origin origin,
             std::string evaluated_at)
    : _name(std::move(name)),
      _lookup_table(std::move(lookup_table)),
      _evaluated_at(std::move(evaluated_at)),
      _origin(origin) {
    if (_lookup_table.size() == 0) {
        throw std::invalid_argument("Table '" + _name + "' has no data");
    }
    update_slopes();
}

void Table::update_slopes() {
    const std::span<const double> x(
        _lookup_table.x().data(),
        static_cast<std::size_t>(_lookup_table.size()));
    const std::span<const double> y(_lookup_table.y().data(), x.size());
    _slopes.resize(x.size() - 1U);
    for (std::size_t lower = 0U; lower < _slopes.size(); ++lower) {
        _slopes[lower] = segment_slope(x, y, lower);
    }
}

double Table::evaluate(double argument) const {
    auto table = view(nullptr);
    table.range = nullptr;
    return detail::table_value(table, argument);
}

double Table::slope(double argument) const {
    auto table = view(nullptr);
    table.range = nullptr;
    return detail::table_slope(table, argument);
}

double Table::mean(double from, double to) const {
    auto table = view(nullptr);
    table.range = nullptr;
    return detail::table_mean(table, from, to);
}

detail::TableView Table::view(const double* time) const noexcept {
    return {.x = _lookup_table.x().data(),
            .y = _lookup_table.y().data(),
            .slopes = _slopes.data(),
            .size = _lookup_table.size(),
            .interp = _lookup_table.interpolation_method(),
            .extrap = _lookup_table.extrapolation_method(),
            .range = &_range,
            .time = time,
            .name = &_name};
}

std::string_view to_string(Origin origin) noexcept {
    switch (origin) {
        case Origin::user:
            return "user";
        case Origin::conduction_builder:
            return "conduction_builder";
        case Origin::etms_reader:
            return "etms_reader";
        case Origin::esatan_tmm_reader:
            return "esatan_tmm_reader";
        case Origin::steptas_gmm_reader:
            return "steptas_gmm_reader";
        case Origin::orbital_loads:
            return "orbital_loads";
        case Origin::radiative:
            return "radiative";
        case Origin::none:
            return "none";
    }
    return "unknown";
}

}  // namespace pycanha
