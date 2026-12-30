#include <Eigen/Core>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"

using namespace pycanha;  // NOLINT(build/namespaces)

namespace {

// y = 10 * x on [1, 3], sampled at 1, 2, 3.
LookupTable1D linear_table(
    ExtrapolationMethod extrap = ExtrapolationMethod::Constant,
    InterpolationMethod interp = InterpolationMethod::Linear) {
    return {Eigen::Vector3d(1.0, 2.0, 3.0), Eigen::Vector3d(10.0, 20.0, 30.0),
            interp, extrap};
}

// A load over a period of 100 s starting at x = 0, uneven steps.
LookupTable1D periodic_table(
    ExtrapolationMethod extrap = ExtrapolationMethod::Periodic,
    InterpolationMethod interp = InterpolationMethod::Linear) {
    return {Eigen::Vector4d(0.0, 25.0, 60.0, 100.0),
            Eigen::Vector4d(3.0, 8.0, -1.0, 3.0), interp, extrap};
}

// `x` in [0, 100), by the remainder of the standard library.
double wrapped_by_hand(double x) {
    const double remainder = std::fmod(x, 100.0);
    return remainder < 0.0 ? remainder + 100.0 : remainder;
}

// Inside, on every breakpoint, on the seam, several periods away and at
// negative x.
const std::vector<double>& periodic_arguments() {
    static const std::vector<double> arguments{
        0.0,   12.5,  25.0,   60.0,  99.75,  100.0, 100.5,  125.0,
        160.0, 200.0, 712.25, -0.25, -100.0, -40.0, -337.5, -1000.0};
    return arguments;
}

// The mean of `table` between `from` and `to` by the midpoint rule on
// 40 000 steps: exact on a linear piece, within a step's share of a jump or
// a kink elsewhere.
double mean_by_steps(const Table& table, double from, double to) {
    constexpr int steps = 40'000;
    const double step = (to - from) / steps;
    double sum = 0.0;
    for (int index = 0; index < steps; ++index) {
        sum += table.evaluate(from + ((index + 0.5) * step));
    }
    return sum / steps;
}

// A kink at 1 (slopes 2 and 0.5), the three extrapolations, a periodic
// table, then the stepped ones from position first_stepped.
constexpr std::size_t first_stepped = 4U;
std::vector<Table> mean_tables() {
    const LookupTable1D kinked(Eigen::Vector3d(0.0, 1.0, 3.0),
                               Eigen::Vector3d(0.0, 2.0, 3.0));
    return {Table("kinked", kinked, Origin::user, ""),
            Table("held", linear_table(), Origin::user, ""),
            Table("extended", linear_table(ExtrapolationMethod::Linear),
                  Origin::user, ""),
            Table("periodic", periodic_table(), Origin::user, ""),
            Table("lower",
                  linear_table(ExtrapolationMethod::Constant,
                               InterpolationMethod::NearestLower),
                  Origin::user, ""),
            Table("upper",
                  linear_table(ExtrapolationMethod::Linear,
                               InterpolationMethod::NearestUpper),
                  Origin::user, ""),
            Table("periodic_steps",
                  periodic_table(ExtrapolationMethod::Periodic,
                                 InterpolationMethod::Step),
                  Origin::user, "")};
}

double published(const Parameters& parameters, const std::string& name) {
    return std::get<double>(parameters.get_parameter(name));
}

// Whether add_table refuses `name` as an argument error.
bool refuses_table_name(Parameters& parameters, const std::string& name) {
    try {
        parameters.add_table(name, linear_table());
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

TEST_CASE("Table values follow the interpolation and extrapolation",
          "[tables]") {
    const Table held("held", linear_table(), Origin::user, "");
    REQUIRE(held.evaluate(1.5) == Catch::Approx(15.0));
    REQUIRE(held.evaluate(3.0) == Catch::Approx(30.0));
    REQUIRE(held.evaluate(0.0) == Catch::Approx(10.0));
    REQUIRE(held.evaluate(5.0) == Catch::Approx(30.0));

    const Table extrapolated("extrapolated",
                             linear_table(ExtrapolationMethod::Linear),
                             Origin::user, "");
    REQUIRE(extrapolated.evaluate(5.0) == Catch::Approx(50.0));
    REQUIRE(extrapolated.evaluate(0.0) == Catch::Approx(0.0));

    const Table strict("strict", linear_table(ExtrapolationMethod::Throw),
                       Origin::user, "");
    REQUIRE_THROWS_AS(strict.evaluate(3.5), std::out_of_range);
    REQUIRE(std::isnan(held.evaluate(std::nan(""))));
}

TEST_CASE("Stepped tables hold values between breakpoints", "[tables]") {
    const Table lower(
        "lower",
        linear_table(ExtrapolationMethod::Constant, InterpolationMethod::Step),
        Origin::user, "");
    REQUIRE(lower.evaluate(1.9) == Catch::Approx(10.0));
    REQUIRE(lower.evaluate(2.0) == Catch::Approx(20.0));
    REQUIRE(lower.slope(1.5) == 0.0);

    const Table upper("upper",
                      linear_table(ExtrapolationMethod::Constant,
                                   InterpolationMethod::NearestUpper),
                      Origin::user, "");
    REQUIRE(upper.evaluate(1.1) == Catch::Approx(20.0));
    REQUIRE(upper.evaluate(1.0) == Catch::Approx(10.0));
}

TEST_CASE("A stepped table extended by a line has the slope of that line",
          "[tables]") {
    const auto interpolation =
        GENERATE(InterpolationMethod::Step, InterpolationMethod::NearestLower,
                 InterpolationMethod::NearestUpper);
    const Table table("extended",
                      linear_table(ExtrapolationMethod::Linear, interpolation),
                      Origin::user, "");
    // Ten per unit beyond each end, none between the points.
    REQUIRE(table.evaluate(5.0) - table.evaluate(4.0) == Catch::Approx(10.0));
    REQUIRE(table.slope(4.0) == Catch::Approx(10.0));
    REQUIRE(table.slope(0.0) == Catch::Approx(10.0));
    REQUIRE(table.slope(2.5) == 0.0);
}

TEST_CASE("Table slopes are the segment slopes", "[tables]") {
    const LookupTable1D data(Eigen::Vector3d(0.0, 1.0, 3.0),
                             Eigen::Vector3d(0.0, 2.0, 3.0));
    const Table table("k", data, Origin::user, "");
    REQUIRE(table.slope(0.5) == Catch::Approx(2.0));
    // A breakpoint takes the slope of the segment above it.
    REQUIRE(table.slope(1.0) == Catch::Approx(0.5));
    REQUIRE(table.slope(3.0) == Catch::Approx(0.5));
    REQUIRE(table.slope(4.0) == 0.0);
}

TEST_CASE("The mean of a table is its integral over the interval", "[tables]") {
    const std::vector<Table> tables = mean_tables();
    // Inside one segment, across breakpoints, out on either side, across
    // the whole range, reversed, and over many periods.
    const std::vector<std::pair<double, double>> intervals{
        {1.2, 1.7},    {0.5, 2.0},       {1.5, 2.5},   {-2.0, 0.5},
        {2.5, 4.0},    {-1.0, 5.0},      {2.0, 0.25},  {3.0, 3.5},
        {10.0, 110.0}, {-337.5, 712.25}, {95.0, 130.0}};
    for (std::size_t entry = 0U; entry < tables.size(); ++entry) {
        const Table& table = tables[entry];
        // The midpoint rule is exact on a linear piece and nearly so over a
        // kink; a jump inside one of its steps costs up to half a step
        // times the jump.
        const double tolerance = entry < first_stepped ? 1e-6 : 5e-3;
        for (const auto& [from, to] : intervals) {
            INFO(table.name() << " over [" << from << ", " << to << "]");
            const double expected = mean_by_steps(table, from, to);
            REQUIRE(
                table.mean(from, to) ==
                Catch::Approx(expected).epsilon(tolerance).margin(tolerance));
            REQUIRE(table.mean(to, from) == table.mean(from, to));
        }
    }
}

TEST_CASE("The mean of a table at its breakpoints, ends and limits",
          "[tables]") {
    const std::vector<Table> tables = mean_tables();
    REQUIRE(tables[4].mean(1.5, 2.5) == Catch::Approx(15.0));
    REQUIRE(tables[5].mean(1.5, 2.5) == Catch::Approx(25.0));
    REQUIRE(tables[6].mean(10.0, 50.0) ==
            Catch::Approx(((15.0 * 3.0) + (25.0 * 8.0)) / 40.0));

    const Table& table = tables.front();
    // The kink at 1: over [0.5, 2] the mean is 2, the value at the midpoint
    // 2.125, within (2 - 0.5) * 1.5 / 8 of each other.
    REQUIRE(table.mean(0.5, 2.0) == Catch::Approx(2.0));
    // Inside one segment, the value at the midpoint; the limit of a
    // vanishing interval, the value.
    REQUIRE(table.mean(1.5, 2.5) == Catch::Approx(table.evaluate(2.0)));
    REQUIRE(table.mean(0.75, 0.75) == table.evaluate(0.75));
    REQUIRE(table.mean(1.0, 1.0 + 1e-12) == Catch::Approx(2.0));
    // One whole period of the periodic table: (137.5 + 122.5 + 40) / 100.
    REQUIRE(tables[3].mean(-60.0, 40.0) == Catch::Approx(3.0));
}

TEST_CASE("The mean of a table at odd arguments and outside a strict one",
          "[tables]") {
    const std::vector<Table> tables = mean_tables();
    REQUIRE(std::isnan(tables.front().mean(std::nan(""), 1.0)));
    REQUIRE(tables[1].mean(2.0, std::numeric_limits<double>::infinity()) ==
            Catch::Approx(30.0));
    // A one-point table holds its value.
    const Table point("point",
                      LookupTable1D(Eigen::VectorXd::Constant(1, 5.0),
                                    Eigen::VectorXd::Constant(1, 7.0)),
                      Origin::user, "");
    REQUIRE(point.mean(1.0, 9.0) == Catch::Approx(7.0));
    const Table strict("strict", linear_table(ExtrapolationMethod::Throw),
                       Origin::user, "");
    REQUIRE(strict.mean(1.0, 3.0) == Catch::Approx(20.0));
    REQUIRE_THROWS_AS(strict.mean(1.0, 3.5), std::out_of_range);
    REQUIRE_THROWS_AS(strict.mean(0.5, 2.0), std::out_of_range);
}

TEST_CASE("A mean outside a held table is recorded at its outer end",
          "[tables]") {
    Parameters parameters;
    parameters.add_table("k", linear_table());
    const Table* table = parameters.find_table("k");
    REQUIRE(table != nullptr);
    const detail::TableView view = table->view(nullptr);
    // [0.5, 1] lies below the range, held at 10; [1, 2] inside.
    REQUIRE(detail::table_mean(view, 0.5, 2.0) ==
            Catch::Approx(((0.5 * 10.0) + (1.0 * 15.0)) / 1.5));
    REQUIRE(detail::table_mean(view, 2.5, 3.5) ==
            Catch::Approx(((0.5 * 27.5) + (0.5 * 30.0)) / 1.0));
    const auto ranges = parameters.table_ranges();
    REQUIRE(ranges.size() == 1U);
    REQUIRE(ranges.front().min_argument == Catch::Approx(0.5));
    REQUIRE(ranges.front().max_argument == Catch::Approx(3.5));
    // Inside the range nothing more is recorded.
    REQUIRE(detail::table_mean(view, 1.5, 2.5) == Catch::Approx(20.0));
    REQUIRE(parameters.table_ranges().front().max_argument ==
            Catch::Approx(3.5));
}

TEST_CASE("Table names share the parameters' name space", "[tables]") {
    Parameters parameters;
    parameters.add_parameter("gain", 1.0);
    const std::vector<std::string> refused{"T",  "gl",  "Qi",  "time", "sin",
                                           "pi", "max", "T10", "gain", "2k"};
    REQUIRE(std::ranges::all_of(refused, [&](const std::string& name) {
        return refuses_table_name(parameters, name);
    }));

    parameters.add_table("cp_al", linear_table());
    REQUIRE(parameters.has_table("CP_AL"));
    REQUIRE_THROWS_AS(parameters.add_table("Cp_Al", linear_table()),
                      std::invalid_argument);
    parameters.add_parameter("cp_al", 2.0);
    REQUIRE_FALSE(parameters.contains("cp_al"));
    REQUIRE(parameters.table_names() == std::vector<std::string>{"cp_al"});
}

TEST_CASE("Adding and removing tables changes the structure version",
          "[tables]") {
    Parameters parameters;
    const std::uint64_t before = parameters.get_structure_version();
    parameters.add_table("k", linear_table());
    const std::uint64_t added = parameters.get_structure_version();
    REQUIRE(added != before);

    REQUIRE(parameters.remove_table("k"));
    REQUIRE(parameters.get_structure_version() != added);
    REQUIRE_FALSE(parameters.remove_table("k"));
    REQUIRE_THROWS_AS(static_cast<void>(parameters.table("k")),
                      std::out_of_range);
}

TEST_CASE("Table values are edited in place", "[tables]") {
    Parameters parameters;
    parameters.add_table("k", linear_table());
    const double* data = parameters.table("k").lookup_table().y().data();
    const std::uint64_t version = parameters.get_structure_version();

    const std::vector<double> values{1.0, 2.0, 4.0};
    parameters.set_table_values("k", values);
    REQUIRE(parameters.table("k").evaluate(2.5) == Catch::Approx(3.0));
    REQUIRE(parameters.table("k").lookup_table().y().data() == data);
    REQUIRE(parameters.get_structure_version() == version);

    const std::vector<double> x{0.0, 1.0, 2.0};
    parameters.set_table_x("k", x);
    REQUIRE(parameters.table("k").evaluate(1.5) == Catch::Approx(3.0));

    const std::vector<double> short_values{1.0, 2.0};
    REQUIRE_THROWS_AS(parameters.set_table_values("k", short_values),
                      std::invalid_argument);
    const std::vector<double> unsorted{0.0, 2.0, 1.0};
    REQUIRE_THROWS_AS(parameters.set_table_x("k", unsorted),
                      std::invalid_argument);
    REQUIRE(parameters.table("k").lookup_table().x()(2) == Catch::Approx(2.0));
}

TEST_CASE("Writing the values a table holds is no change", "[tables]") {
    Parameters parameters;
    parameters.add_table("k", linear_table());
    const std::uint64_t* changed =
        detail::ParameterAccess::changed(parameters.table("k"));
    const std::uint64_t before = *changed;

    const std::vector<double> same_y{10.0, 20.0, 30.0};
    const std::vector<double> same_x{1.0, 2.0, 3.0};
    parameters.set_table_values("k", same_y);
    parameters.set_table_x("k", same_x);
    REQUIRE(*changed == before);

    const std::vector<double> other_y{10.0, 20.0, 31.0};
    parameters.set_table_values("k", other_y);
    REQUIRE(*changed != before);
    const std::uint64_t edited = *changed;
    const std::vector<double> other_x{1.0, 2.5, 3.0};
    parameters.set_table_x("k", other_x);
    // The table writes the counter; cppcheck does not follow the pointer.
    // cppcheck-suppress knownConditionTrueFalse
    REQUIRE(*changed != edited);
}

TEST_CASE("Generated tables never replace a user table", "[tables]") {
    Parameters parameters;
    parameters.add_table("k_user", linear_table());
    REQUIRE(parameters.add_generated_table(Origin::conduction_builder, "k_user",
                                           linear_table()) ==
            TableGeneration::kept_user);
    REQUIRE(parameters.table("k_user").origin() == Origin::user);

    REQUIRE(parameters.add_generated_table(Origin::conduction_builder, "k_gen",
                                           linear_table()) ==
            TableGeneration::added);
    REQUIRE(parameters.table("k_gen").origin() == Origin::conduction_builder);

    const std::uint64_t version = parameters.get_structure_version();
    const LookupTable1D wider(Eigen::Vector2d(0.0, 10.0),
                              Eigen::Vector2d(0.0, 1.0));
    REQUIRE(
        parameters.add_generated_table(Origin::etms_reader, "k_gen", wider) ==
        TableGeneration::overwritten);
    REQUIRE(parameters.table("k_gen").origin() == Origin::etms_reader);
    REQUIRE(parameters.table("k_gen").evaluate(5.0) == Catch::Approx(0.5));
    REQUIRE(parameters.get_structure_version() != version);

    REQUIRE_THROWS_AS(
        parameters.add_generated_table(Origin::user, "k_new", linear_table()),
        std::invalid_argument);
}

TEST_CASE("Generated tables follow the ranks of their origins", "[tables]") {
    Parameters parameters;
    REQUIRE(parameters.add_generated_table(Origin::esatan_tmm_reader, "k",
                                           linear_table()) ==
            TableGeneration::added);
    const LookupTable1D wider(Eigen::Vector2d(0.0, 10.0),
                              Eigen::Vector2d(0.0, 1.0));
    REQUIRE(parameters.add_generated_table(Origin::conduction_builder, "k",
                                           wider) ==
            TableGeneration::kept_file);
    REQUIRE(parameters.table("k").origin() == Origin::esatan_tmm_reader);
    REQUIRE(parameters.table("k").evaluate(2.0) == Catch::Approx(20.0));

    REQUIRE(parameters.add_generated_table(Origin::etms_reader, "k", wider) ==
            TableGeneration::overwritten);
    REQUIRE(parameters.table("k").origin() == Origin::etms_reader);
    REQUIRE(parameters.add_generated_table(Origin::conduction_builder, "k_gen",
                                           linear_table()) ==
            TableGeneration::added);
    REQUIRE(parameters.add_generated_table(Origin::radiative, "k_gen", wider) ==
            TableGeneration::overwritten);
}

TEST_CASE("Tables cannot change structure while it is locked", "[tables]") {
    Parameters parameters;
    parameters.add_table("k", linear_table());
    parameters.lock_structure();
    REQUIRE_THROWS_AS(parameters.add_table("k2", linear_table()),
                      std::runtime_error);
    REQUIRE_THROWS_AS(parameters.remove_table("k"), std::runtime_error);

    const std::vector<double> values{1.0, 2.0, 3.0};
    parameters.set_table_values("k", values);
    REQUIRE(parameters.table("k").evaluate(2.0) == Catch::Approx(2.0));
    parameters.unlock_structure();
}

TEST_CASE("A table evaluated at a parameter publishes its value", "[tables]") {
    Parameters parameters;
    parameters.add_internal_parameter("time", 1.5);
    parameters.add_table("heater", linear_table(), "time");
    REQUIRE(published(parameters, "heater") == Catch::Approx(15.0));
    REQUIRE(parameters.is_internal_parameter("heater"));

    parameters.set_internal_parameter("time", 2.5);
    parameters.update_evaluated_tables();
    REQUIRE(published(parameters, "heater") == Catch::Approx(25.0));

    // The published value goes with the table.
    parameters.remove_internal_parameter("heater");
    REQUIRE(parameters.contains("heater"));
    REQUIRE(parameters.remove_table("heater"));
    REQUIRE_FALSE(parameters.contains("heater"));

    REQUIRE_THROWS_AS(parameters.add_table("bad", linear_table(), "missing"),
                      std::invalid_argument);
}

TEST_CASE("Out-of-range queries are recorded per table", "[tables]") {
    Parameters parameters;
    parameters.add_internal_parameter("time", 0.0);
    parameters.add_table("held", linear_table());
    parameters.add_table("extrapolated",
                         linear_table(ExtrapolationMethod::Linear));
    const double* time = parameters.time_ptr();
    REQUIRE(time != nullptr);

    const auto held = parameters.table("held").view(time);
    const auto extrapolated = parameters.table("extrapolated").view(time);
    REQUIRE(detail::table_value(held, 2.0) == Catch::Approx(20.0));
    REQUIRE(parameters.table_ranges().empty());

    parameters.set_internal_parameter("time", 60.0);
    static_cast<void>(detail::table_value(held, 4.0));
    parameters.set_internal_parameter("time", 120.0);
    static_cast<void>(detail::table_value(held, 0.5));
    static_cast<void>(detail::table_value(held, 7.0));
    static_cast<void>(detail::table_value(extrapolated, 9.0));

    const auto ranges = parameters.table_ranges();
    REQUIRE(ranges.size() == 1U);
    REQUIRE(ranges.front().table == "held");
    REQUIRE(ranges.front().first_time == Catch::Approx(60.0));
    REQUIRE(ranges.front().first_argument == Catch::Approx(4.0));
    REQUIRE(ranges.front().min_argument == Catch::Approx(0.5));
    REQUIRE(ranges.front().max_argument == Catch::Approx(7.0));
    REQUIRE(ranges.front().x_max == Catch::Approx(3.0));

    parameters.reset_table_ranges();
    REQUIRE(parameters.table_ranges().empty());
}

TEST_CASE("A periodic table equals a table called with the remainder",
          "[tables]") {
    for (const auto interp :
         {InterpolationMethod::Linear, InterpolationMethod::NearestLower,
          InterpolationMethod::NearestUpper, InterpolationMethod::Step}) {
        const Table periodic(
            "periodic", periodic_table(ExtrapolationMethod::Periodic, interp),
            Origin::user, "");
        const Table held("held",
                         periodic_table(ExtrapolationMethod::Constant, interp),
                         Origin::user, "");
        const auto view = periodic.view(nullptr);
        REQUIRE(std::ranges::all_of(periodic_arguments(), [&](double x) {
            const double by_hand = wrapped_by_hand(x);
            // Bit for bit, through the inline lookup and the stored table.
            return (periodic.evaluate(x) == held.evaluate(by_hand)) &&
                   (detail::table_value(view, x) == held.evaluate(by_hand)) &&
                   (periodic.lookup_table().evaluate(x) ==
                    held.lookup_table().evaluate(by_hand)) &&
                   (periodic.slope(x) == held.slope(by_hand));
        }));
    }
}

TEST_CASE("A periodic table has the values and slopes of its segments",
          "[tables]") {
    const Table table("load", periodic_table(), Origin::user, "");
    // A fifth of the first segment, two periods later and three before.
    REQUIRE(table.evaluate(205.0) == Catch::Approx(4.0));
    REQUIRE(table.evaluate(-295.0) == Catch::Approx(4.0));
    REQUIRE(table.slope(205.0) == Catch::Approx(0.2));
    REQUIRE(table.slope(-10.0) == Catch::Approx(0.1));
    // The seam is the first point: its value, and the slope above it.
    REQUIRE(table.evaluate(100.0) == 3.0);
    REQUIRE(table.evaluate(-100.0) == 3.0);
    REQUIRE(table.slope(100.0) == Catch::Approx(0.2));
    REQUIRE(table.slope(0.0) == Catch::Approx(0.2));

    const Table strict("strict", linear_table(ExtrapolationMethod::Constant),
                       Origin::user, "");
    // The last point of the other tables keeps the slope below it.
    REQUIRE(strict.slope(3.0) == Catch::Approx(10.0));
}

TEST_CASE("The argument of a periodic table stays below the last point",
          "[tables]") {
    // Period 0.7 from x = 0.1: neither the ends nor the period is exact.
    const LookupTable1D data(
        Eigen::Vector3d(0.1, 0.3, 0.8), Eigen::Vector3d(1.0, 2.0, 1.0),
        InterpolationMethod::Linear, ExtrapolationMethod::Periodic);
    const Table table("load", data, Origin::user, "");
    for (int period = -50; period <= 50; ++period) {
        const double seam = 0.1 + (0.7 * period);
        for (const double x :
             {std::nextafter(seam, -1e3), seam, std::nextafter(seam, 1e3)}) {
            REQUIRE(table.evaluate(x) == Catch::Approx(1.0));
        }
    }
    // Far below the first point the sum rounds up to a whole period.
    REQUIRE(table.evaluate(std::nextafter(0.1, 0.0)) == Catch::Approx(1.0));
    REQUIRE(table.evaluate(-std::numeric_limits<double>::denorm_min()) ==
            Catch::Approx(1.2));
}

TEST_CASE("Periodic tables are never out of range", "[tables]") {
    Parameters parameters;
    parameters.add_internal_parameter("time", 0.0);
    parameters.add_table("load", periodic_table());
    const auto view = parameters.table("load").view(parameters.time_ptr());
    for (const double x : periodic_arguments()) {
        static_cast<void>(detail::table_value(view, x));
        static_cast<void>(detail::table_slope(view, x));
    }
    REQUIRE(parameters.table_ranges().empty());

    // No remainder exists for these.
    REQUIRE(std::isnan(detail::table_value(view, std::nan(""))));
    REQUIRE(parameters.table_ranges().size() == 1U);
    parameters.reset_table_ranges();
    constexpr double infinity = std::numeric_limits<double>::infinity();
    REQUIRE(std::isnan(detail::table_value(view, infinity)));
    REQUIRE(std::isnan(detail::table_slope(view, -infinity)));
    REQUIRE(parameters.table_ranges().size() == 1U);
}

TEST_CASE("Editing a periodic table keeps it closed", "[tables]") {
    Parameters parameters;
    parameters.add_table("load", periodic_table());
    const std::vector<double> open{3.0, 8.0, -1.0, 4.0};
    REQUIRE_THROWS_AS(parameters.set_table_values("load", open),
                      std::invalid_argument);
    REQUIRE(parameters.table("load").evaluate(100.0) == 3.0);

    const std::vector<double> closed{4.0, 8.0, -1.0, 4.0};
    parameters.set_table_values("load", closed);
    REQUIRE(parameters.table("load").evaluate(300.0) == 4.0);

    // The period follows x.
    const std::vector<double> x{0.0, 10.0, 20.0, 50.0};
    parameters.set_table_x("load", x);
    REQUIRE(parameters.table("load").evaluate(110.0) == Catch::Approx(8.0));
    REQUIRE(parameters.table("load").slope(50.0) == Catch::Approx(0.4));
}

TEST_CASE("Orbital load tables have their own origin", "[tables]") {
    Parameters parameters;
    parameters.add_internal_parameter("time", 225.0);
    REQUIRE(parameters.add_generated_table(Origin::orbital_loads, "qs_1",
                                           periodic_table(),
                                           "time") == TableGeneration::added);
    REQUIRE(parameters.table("qs_1").origin() == Origin::orbital_loads);
    REQUIRE(to_string(Origin::orbital_loads) == "orbital_loads");
    REQUIRE(published(parameters, "qs_1") == 8.0);
}

TEST_CASE("A chain of evaluated tables is up to date after one update",
          "[tables]") {
    // Each table adds one to the value of the one before it.
    Parameters parameters;
    parameters.add_parameter("angle", 0.0);
    const LookupTable1D plus_one{Eigen::Vector2d(0.0, 100.0),
                                 Eigen::Vector2d(1.0, 101.0)};
    const std::vector<std::string> names{"first",   "second", "third",
                                         "fourth",  "fifth",  "sixth",
                                         "seventh", "eighth"};
    std::string argument = "angle";
    for (const auto& name : names) {
        parameters.add_table(name, plus_one, argument);
        argument = name;
    }

    for (const double angle : {10.0, 20.0}) {
        parameters.set_parameter("angle", angle);
        parameters.update_evaluated_tables();
        double expected = angle;
        for (const auto& name : names) {
            expected += 1.0;
            CAPTURE(angle, name);
            CHECK(published(parameters, name) == Catch::Approx(expected));
        }
    }
}
