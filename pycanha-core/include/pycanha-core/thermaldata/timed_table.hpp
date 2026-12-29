#pragma once

#include <cstddef>
#include <vector>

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

    // For the times between `start` and `end`.
    TimedTable(const LookupTable1D& table, const Reading& reading, double start,
               double end);

    // Whether the table takes one value alone, or is read at one argument.
    [[nodiscard]] bool constant() const noexcept { return _points.empty(); }

    // The latest time, up to `limit`, such that the table stays within a
    // hundredth of its range (largest value - smallest value) of the straight
    // line between its values at `from` and at that time: `limit`, or a point
    // of the table. Points nearer to `from` than `near` count as passed.
    [[nodiscard]] double straight_until(double from, double limit,
                                        double near) const;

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
    void repeat_every(double period);
    void set_least();

    std::vector<Point> _points;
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
