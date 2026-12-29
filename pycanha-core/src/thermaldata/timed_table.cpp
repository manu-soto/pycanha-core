#include "pycanha-core/thermaldata/timed_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"

namespace pycanha {

namespace {

// The share of its range by which a table may leave the straight line between
// the ends of a step. A smooth curve given at many points then asks for some
// sixteen steps a turn, and a smaller noise for none.
constexpr double least_share = 1.0e-2;

}  // namespace

TimedTable::TimedTable(const LookupTable1D& table, const Reading& reading,
                       double start, double end)
    : _rate(reading.rate), _offset(reading.offset) {
    const auto points = static_cast<std::size_t>(table.size());
    if (points < 2U || _rate == 0.0 || !std::isfinite(_rate) ||
        !std::isfinite(_offset)) {
        return;
    }
    const std::span<const double> x(table.x().data(), points);
    const std::span<const double> y(table.y().data(), points);
    const auto method = table.interpolation_method();
    _points.reserve(method == InterpolationMethod::Linear ? points
                                                          : 2U * points);
    for (std::size_t point = 0U; point < points; ++point) {
        if (point > 0U && (method == InterpolationMethod::NearestLower ||
                           method == InterpolationMethod::Step)) {
            _points.push_back({.x = x[point], .y = y[point - 1U]});
        }
        _points.push_back({.x = x[point], .y = y[point]});
        if (point + 1U < points &&
            method == InterpolationMethod::NearestUpper) {
            _points.push_back({.x = x[point], .y = y[point + 1U]});
        }
    }
    if (table.extrapolation_method() == ExtrapolationMethod::Periodic) {
        _cycle = x.back() - x.front();
    } else if (table.extrapolation_method() == ExtrapolationMethod::Linear) {
        _slope_before = (y[1] - y[0]) / (x[1] - x[0]);
        _slope_after =
            (y.back() - y[points - 2U]) / (x.back() - x[points - 2U]);
    }
    if (reading.period > 0.0) {
        const double turn = std::floor(start / reading.period);
        if (std::floor(end / reading.period) > turn) {
            repeat_every(reading.period);
        } else {
            _offset = -turn * reading.period;
        }
    }
    if (_rate < 0.0) {
        // The same table read forwards along -x.
        std::ranges::reverse(_points);
        for (Point& point : _points) {
            point.x = -point.x;
        }
        std::swap(_slope_before, _slope_after);
        _slope_before = -_slope_before;
        _slope_after = -_slope_after;
        _rate = -_rate;
        _offset = -_offset;
    }
    set_least();
}

TimedTable::Place TimedTable::place_after(double argument) const {
    Place place;
    if (_cycle > 0.0) {
        place.shift =
            _cycle * std::floor((argument - _points.front().x) / _cycle);
    }
    const auto next = std::ranges::upper_bound(_points, argument - place.shift,
                                               {}, &Point::x);
    place.next = static_cast<std::size_t>(next - _points.begin());
    if (_cycle > 0.0 && place.next == _points.size()) {
        place.next = 0U;
        place.shift += _cycle;
    }
    return place;
}

void TimedTable::advance(Place& place) const noexcept {
    ++place.next;
    if (_cycle > 0.0 && place.next == _points.size()) {
        place.next = 0U;
        place.shift += _cycle;
    }
}

double TimedTable::value_at(const Place& place, double argument) const {
    const double x = argument - place.shift;
    if (place.next == 0U) {
        const Point& first = _points.front();
        return first.y + (_slope_before * (x - first.x));
    }
    if (place.next == _points.size()) {
        const Point& last = _points.back();
        return last.y + (_slope_after * (x - last.x));
    }
    const Point& before = _points[place.next - 1U];
    const Point& after = _points[place.next];
    const double share = std::max(x - before.x, 0.0) / (after.x - before.x);
    return before.y + (share * (after.y - before.y));
}

void TimedTable::repeat_every(double period) {
    Place place = place_after(0.0);
    std::vector<Point> one{{.x = 0.0, .y = value_at(place, 0.0)}};
    while (has_point(place)) {
        const Point& point = _points[place.next];
        if (point.x + place.shift >= period) {
            break;
        }
        one.push_back({.x = point.x + place.shift, .y = point.y});
        advance(place);
    }
    one.push_back({.x = period, .y = value_at(place, period)});
    _points = std::move(one);
    _cycle = period;
    _slope_before = 0.0;
    _slope_after = 0.0;
}

void TimedTable::set_least() {
    const auto [low, high] = std::ranges::minmax(_points, {}, &Point::y);
    _least = least_share * (high.y - low.y);
    if (!(_least > 0.0)) {
        _points.clear();
    }
}

double TimedTable::straight_until(double from, double limit,
                                  double near) const {
    if (constant() || limit <= from + near) {
        return limit;
    }
    const double start = (_rate * from) + _offset;
    const double end = (_rate * limit) + _offset;
    Place place = place_after(start + (_rate * near));
    const double value = value_at(place, start);
    // The slopes of the lines from the start that pass every point so far
    // near enough, and the last point such a line ended at.
    double lowest = -std::numeric_limits<double>::infinity();
    double highest = std::numeric_limits<double>::infinity();
    double reached = start;
    while (lowest <= highest) {
        Point point{.x = end, .y = 0.0};
        if (has_point(place)) {
            point.x = std::min(point.x, _points[place.next].x + place.shift);
        }
        const bool at_end = point.x >= end;
        point.y = at_end ? value_at(place, end) : _points[place.next].y;
        const double ahead = point.x - start;
        const double slope = (point.y - value) / ahead;
        if (slope >= lowest && slope <= highest) {
            if (at_end) {
                return limit;
            }
            reached = point.x;
        } else if (at_end) {
            break;
        }
        lowest = std::max(lowest, (point.y - _least - value) / ahead);
        highest = std::min(highest, (point.y + _least - value) / ahead);
        advance(place);
    }
    return (reached - _offset) / _rate;
}

}  // namespace pycanha
