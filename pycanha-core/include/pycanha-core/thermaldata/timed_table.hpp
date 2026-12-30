#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"

namespace pycanha {

// A table read along a line in time, for a solver that chooses its steps: how
// far a step may go before its ends no longer tell what the table does in
// between. Keeps a copy of the table's points.
class TimedTable {
  public:
    // The argument at which the table is read: rate * time + offset, modulo
    // `period` when it is positive (then with rate = 1 and offset = 0).
    struct Reading {
        double rate = 1.0;
        double offset = 0.0;
        double period = 0.0;
    };
    // A heat load that is `factor` [W] per unit of the table, on the node of
    // this key.
    struct Load {
        NodeNum node = 0;
        double factor = 0.0;
    };

    // For the times between `start` and `end`.
    TimedTable(const LookupTable1D& table, const Reading& reading, double start,
               double end);

    // Whether the table takes one value alone, or is read at one argument.
    [[nodiscard]] bool constant() const noexcept { return _points.empty(); }

    // The loads that follow the table when nothing else is known to read it;
    // empty otherwise.
    [[nodiscard]] const std::vector<Load>& loads() const noexcept {
        return _loads;
    }
    void set_loads(std::vector<Load> loads) { _loads = std::move(loads); }

    // The latest time, up to `limit`, such that the table stays within a
    // hundredth of its range (largest value - smallest value) of the straight
    // line between its values at `from` and at that time: `limit`, or a point
    // of the table. Or, when that is later, the last one before the first
    // whose line has an integral over the time that differs by more than
    // `left_out` from that of the table. Points nearer to `from` than `near`
    // count as passed.
    [[nodiscard]] double straight_until(double from, double limit, double near,
                                        double left_out = 0.0) const;

    // What the integral of the table over the time from `from` to `to` has
    // beyond Simpson's rule on its values at both and in the middle: what a
    // step of two halves, which reads those three alone, cannot see.
    [[nodiscard]] double unseen(double from, double to) const;

  private:
    // The table as a line of straight segments, vertical where it jumps: two
    // points with one x.
    struct Point {
        double x = 0.0;
        double y = 0.0;
    };
    // The first point past an argument, and what the turns of a table that
    // repeats add to its x.
    struct Place {
        std::size_t next = 0U;
        double shift = 0.0;
    };

    [[nodiscard]] Place place_after(double argument) const;
    void advance(Place& place) const noexcept;
    // Whether the table has a point at the place (always, when it repeats).
    [[nodiscard]] bool has_point(const Place& place) const noexcept {
        return place.next < _points.size();
    }
    // The value at an argument between the point before the place and it.
    [[nodiscard]] double value_at(const Place& place, double argument) const;
    // The point at the place, or that of the argument `end` when it comes
    // first.
    [[nodiscard]] Point point_until(const Place& place, double end) const;
    // straight_until() by each of its rules, in arguments: from `start`,
    // with the first point past it at `place`, to `end` or less.
    [[nodiscard]] double reach_by_value(Place place, double start,
                                        double end) const;
    [[nodiscard]] double reach_by_integral(Place place, double start,
                                           double end, double left_out) const;
    void repeat_every(double period);
    void set_least();

    std::vector<Point> _points;
    std::vector<Load> _loads;
    double _rate = 1.0;
    double _offset = 0.0;
    // What the table repeats after. When it does not (0), its slopes before
    // the first point and after the last one.
    double _cycle = 0.0;
    double _slope_before = 0.0;
    double _slope_after = 0.0;
    // A hundredth of the range.
    double _least = 0.0;
};

}  // namespace pycanha
