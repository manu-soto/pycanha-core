#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <vector>

#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/sphere_fold.hpp"
#include "pycanha-core/utils/threads.hpp"

namespace rad = pycanha::radiative;

namespace {

using RowPoints = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
constexpr double pi = std::numbers::pi;
constexpr double planet = 6.4e6;
constexpr double distance = 7.1e6;

// Cells of equal steps in longitude and in the sine of latitude (equal solid
// angles), each sampled by side x side directions of equal weight.
[[nodiscard]] rad::DirectionSamples lat_long(int longitudes, int latitudes,
                                             int side) {
    const int per_cell = side * side;
    const int count = longitudes * latitudes * per_cell;
    rad::DirectionSamples samples;
    samples.directions.resize(count, 3);
    samples.share.resize(count);
    samples.radius.resize(count);
    samples.cell.resize(count);
    const double d_lon = 2.0 * pi / longitudes;
    const double d_z = 2.0 / latitudes;
    const double weight = d_lon * d_z / per_cell;
    int s = 0;
    for (int lat = 0; lat < latitudes; ++lat) {
        for (int lon = 0; lon < longitudes; ++lon) {
            for (int a = 0; a < side; ++a) {
                for (int b = 0; b < side; ++b) {
                    const double z = -1.0 + (d_z * (lat + ((a + 0.5) / side)));
                    const double phi = d_lon * (lon + ((b + 0.5) / side));
                    const double rho = std::sqrt(1.0 - (z * z));
                    samples.directions.row(s) << rho * std::cos(phi),
                        rho * std::sin(phi), z;
                    samples.share(s) = 1.0 / per_cell;
                    samples.radius(s) =
                        2.0 * std::asin(std::sqrt(weight / (4.0 * pi)));
                    samples.cell(s) = (lat * longitudes) + lon;
                    ++s;
                }
            }
        }
    }
    return samples;
}

// One row: a black plate facing `normal`, power per unit radiosity seen
// through each cell, (1 / pi) * sum of weight * max(0, cos).
[[nodiscard]] rad::SparseMatrix plate_map(const rad::DirectionSamples& samples,
                                          int cells,
                                          const Eigen::Vector3d& normal) {
    const double weight = 4.0 * pi / static_cast<double>(samples.cell.size());
    std::vector<double> per_cell(static_cast<std::size_t>(cells), 0.0);
    for (Eigen::Index s = 0; s < samples.cell.size(); ++s) {
        const double c = samples.directions.row(s).dot(normal);
        per_cell[static_cast<std::size_t>(samples.cell(s))] +=
            weight * std::max(c, 0.0) / pi;
    }
    std::vector<Eigen::Triplet<double>> entries;
    for (int c = 0; c < cells; ++c) {
        if (per_cell[static_cast<std::size_t>(c)] > 0.0) {
            entries.emplace_back(0, c, per_cell[static_cast<std::size_t>(c)]);
        }
    }
    rad::SparseMatrix map(1, cells);
    map.setFromTriplets(entries.begin(), entries.end());
    return map;
}

// (1 / pi) * integral over the visible cap of max(0, n_plate . d) * J(point),
// J = 1 (emitted) or max(0, n_point . sun) (reflected); polar midpoint rule.
[[nodiscard]] double quadrature(const Eigen::Vector3d& centre,
                                const Eigen::Vector3d& plate,
                                const std::optional<Eigen::Vector3d>& sun) {
    const double dist = centre.norm();
    const Eigen::Vector3d axis = centre / dist;
    const Eigen::Vector3d e1 = axis.unitOrthogonal();
    const Eigen::Vector3d e2 = axis.cross(e1);
    const double alpha = std::asin(planet / dist);
    constexpr int n_eta = 1500;
    constexpr int n_psi = 1500;
    double sum = 0.0;
    for (int i = 0; i < n_eta; ++i) {
        const double eta = alpha * (i + 0.5) / n_eta;
        const double w = std::sin(eta) * (alpha / n_eta) * (2.0 * pi / n_psi);
        for (int j = 0; j < n_psi; ++j) {
            const double psi = 2.0 * pi * (j + 0.5) / n_psi;
            const Eigen::Vector3d d =
                (std::cos(eta) * axis) +
                (std::sin(eta) * ((std::cos(psi) * e1) + (std::sin(psi) * e2)));
            const double cos_plate = std::max(d.dot(plate), 0.0);
            double j_point = 1.0;
            if (sun.has_value()) {
                const double b = d.dot(centre);
                const double t =
                    b -
                    std::sqrt(std::max(
                        (b * b) - ((dist * dist) - (planet * planet)), 0.0));
                const Eigen::Vector3d n = ((t * d) - centre) / planet;
                j_point = std::max(n.dot(*sun), 0.0);
            }
            sum += w * cos_plate * j_point;
        }
    }
    return sum / pi;
}

}  // namespace

TEST_CASE("A plate facing the sphere sees (R / r)^2 of it",
          "[radiative][sphere_fold]") {
    const auto samples = lat_long(180, 90, 2);
    const Eigen::Vector3d down(0.0, 0.0, -1.0);
    const auto map = plate_map(samples, 180 * 90, down);
    RowPoints centres(1, 3);
    centres << 0.0, 0.0, -distance;
    RowPoints sun(1, 3);
    sun << 0.0, 0.0, 1.0;
    const auto fold =
        rad::fold_distant_sphere(samples, centres, sun, planet, map, map);
    const double expected = (planet / distance) * (planet / distance);
    CHECK(fold.emitted(0, 0) == Catch::Approx(expected).epsilon(1e-3));
    // Sun overhead: the reflected load against a quadrature of the visible cap
    const double reflected = quadrature(centres.row(0).transpose(), down,
                                        Eigen::Vector3d(0.0, 0.0, 1.0));
    CHECK(fold.reflected(0, 0) == Catch::Approx(reflected).epsilon(2e-3));
    CHECK(fold.reflected(0, 0) < fold.emitted(0, 0));
}

TEST_CASE("Tilted plates and a sphere off every axis match a quadrature",
          "[radiative][sphere_fold]") {
    const auto samples = lat_long(180, 90, 2);
    const Eigen::Vector3d plate = Eigen::Vector3d(0.3, -0.5, 0.6).normalized();
    const auto map = plate_map(samples, 180 * 90, plate);
    const Eigen::Vector3d centre =
        Eigen::Vector3d(0.2, -0.7, 0.4).normalized() * distance;
    const Eigen::Vector3d light = Eigen::Vector3d(-0.6, 0.1, 0.5).normalized();
    RowPoints centres(1, 3);
    centres.row(0) = centre.transpose();
    RowPoints sun(1, 3);
    sun.row(0) = light.transpose();
    const auto fold =
        rad::fold_distant_sphere(samples, centres, sun, planet, map, map);
    const double emitted = quadrature(centre, plate, std::nullopt);
    CHECK(fold.emitted(0, 0) == Catch::Approx(emitted).epsilon(2e-3));
    // Only a thin lit crescent is in view (the reflected load is about 3 % of
    // the emitted one), where the cells the terminator and the limb cross
    // weigh most: judged against the plate's whole view, 2.6e-4 measured.
    const double reflected = quadrature(centre, plate, light);
    CHECK(reflected > 0.01 * emitted);
    CHECK(std::abs(fold.reflected(0, 0) - reflected) <= 1e-3 * emitted);
}

TEST_CASE("The night side reflects nothing", "[radiative][sphere_fold]") {
    const auto samples = lat_long(36, 18, 2);
    const auto map =
        plate_map(samples, 36 * 18, Eigen::Vector3d(0.0, 0.0, -1.0));
    RowPoints centres(1, 3);
    centres << 0.0, 0.0, -distance;
    RowPoints sun(1, 3);
    sun << 0.0, 0.0,
        -1.0;  // the Sun beyond the sphere: only its dark side shows
    const auto fold =
        rad::fold_distant_sphere(samples, centres, sun, planet, map, map);
    CHECK(fold.emitted(0, 0) > 0.0);
    CHECK(fold.reflected(0, 0) == 0.0);
}

TEST_CASE("A shared view gives each position what it gives alone",
          "[radiative][sphere_fold]") {
    const auto samples = lat_long(72, 36, 3);
    const Eigen::Vector3d plate = Eigen::Vector3d(0.2, 0.1, -1.0).normalized();
    rad::SparseMatrix map = plate_map(samples, 72 * 36, plate);
    constexpr int count = 20;  // above the count at which cells are summed once
    RowPoints centres(count, 3);
    RowPoints sun(count, 3);
    for (int p = 0; p < count; ++p) {
        centres.row(p) << 1.0e5, -2.0e5, -distance;
        const double angle = 2.0 * pi * p / count;
        sun.row(p) << std::cos(angle), 0.4, std::sin(angle);
        sun.row(p).normalize();
    }
    const auto together =
        rad::fold_distant_sphere(samples, centres, sun, planet, map, map);
    for (int p = 0; p < count; ++p) {
        const auto alone = rad::fold_distant_sphere(
            samples, centres.row(p), sun.row(p), planet, map, map);
        CHECK(together.emitted(p, 0) == Catch::Approx(alone.emitted(0, 0)));
        CHECK(std::abs(together.reflected(p, 0) - alone.reflected(0, 0)) <=
              1e-12 * alone.emitted(0, 0));
    }
}

TEST_CASE("The fold does not depend on the threads",
          "[radiative][sphere_fold]") {
    const auto samples = lat_long(72, 36, 2);
    const auto map =
        plate_map(samples, 72 * 36, Eigen::Vector3d(1.0, 0.0, 0.0));
    constexpr int count = 40;
    RowPoints centres(count, 3);
    RowPoints sun(count, 3);
    for (int p = 0; p < count; ++p) {
        const double angle = 2.0 * pi * p / count;
        centres.row(p) << distance * std::cos(angle),
            distance * std::sin(angle), 1.0e6;
        sun.row(p) << 0.0, 0.6, 0.8;
    }
    pycanha::set_application_threads(1);
    const auto one =
        rad::fold_distant_sphere(samples, centres, sun, planet, map, map);
    pycanha::set_application_threads(0);
    const auto many =
        rad::fold_distant_sphere(samples, centres, sun, planet, map, map);
    CHECK(one.emitted == many.emitted);
    CHECK(one.reflected == many.reflected);
    CHECK(one.emitted.maxCoeff() > 0.0);
}

TEST_CASE("A band left out and wrong arguments", "[radiative][sphere_fold]") {
    const auto samples = lat_long(12, 6, 1);
    const auto map = plate_map(samples, 72, Eigen::Vector3d(0.0, 0.0, -1.0));
    RowPoints centres(2, 3);
    centres << 0.0, 0.0, -distance, 0.0, 0.0, -2.0 * distance;
    RowPoints sun(2, 3);
    sun << 0.0, 0.0, 1.0, 0.0, 0.0, 1.0;
    const auto ir_only = rad::fold_distant_sphere(samples, centres, sun, planet,
                                                  map, std::nullopt);
    CHECK(ir_only.emitted.rows() == 2);
    CHECK(ir_only.reflected.size() == 0);
    CHECK(ir_only.emitted(1, 0) < ir_only.emitted(0, 0));

    CHECK_THROWS_AS(rad::fold_distant_sphere(samples, centres, sun.topRows(1),
                                             planet, map, map),
                    std::invalid_argument);
    CHECK_THROWS_AS(
        rad::fold_distant_sphere(samples, centres, sun, 0.0, map, map),
        std::invalid_argument);
    auto unordered = samples;
    unordered.cell(1) = 5;  // cell 5 before cell 0
    CHECK_THROWS_AS(
        rad::fold_distant_sphere(unordered, centres, sun, planet, map, map),
        std::invalid_argument);
    auto negative = samples;
    negative.share(0) = -1.0;
    CHECK_THROWS_AS(
        rad::fold_distant_sphere(negative, centres, sun, planet, map, map),
        std::invalid_argument);
    rad::SparseMatrix narrow(1, 10);
    CHECK_THROWS_AS(rad::fold_distant_sphere(samples, centres, sun, planet,
                                             narrow, std::nullopt),
                    std::invalid_argument);
}

TEST_CASE("Each band has the rows of its own map", "[radiative][sphere_fold]") {
    const auto samples = lat_long(36, 18, 2);
    const auto map = plate_map(samples, 36 * 18,
                               Eigen::Vector3d(0.3, 0.0, -1.0).normalized());
    // the plate's row, then the same row doubled
    std::vector<Eigen::Triplet<double>> entries;
    for (rad::SparseMatrix::InnerIterator it(map, 0); it; ++it) {
        entries.emplace_back(0, static_cast<int>(it.col()), it.value());
        entries.emplace_back(1, static_cast<int>(it.col()), 2.0 * it.value());
    }
    rad::SparseMatrix two_rows(2, map.cols());
    two_rows.setFromTriplets(entries.begin(), entries.end());
    RowPoints centres(2, 3);
    centres << 0.0, 0.0, -distance, 1.0e6, 0.0, -distance;
    RowPoints sun(2, 3);
    sun << 0.6, 0.0, 0.8, 0.0, 0.6, 0.8;
    const auto one =
        rad::fold_distant_sphere(samples, centres, sun, planet, map, map);
    const auto two =
        rad::fold_distant_sphere(samples, centres, sun, planet, map, two_rows);
    CHECK(two.emitted.cols() == 1);
    CHECK(two.reflected.cols() == 2);
    CHECK(two.emitted == one.emitted);
    CHECK(two.reflected.col(0) == one.reflected.col(0));
    CHECK(two.reflected.col(1) == 2.0 * one.reflected.col(0));
    CHECK(one.reflected.minCoeff() > 0.0);
}

TEST_CASE("A map read in place gives what the matrix gives",
          "[radiative][sphere_fold]") {
    const auto samples = lat_long(36, 18, 2);
    rad::SparseMatrix map = plate_map(
        samples, 36 * 18, Eigen::Vector3d(0.0, 0.3, -1.0).normalized());
    map.makeCompressed();
    const Eigen::Map<const rad::SparseMatrix> arrays(
        map.rows(), map.cols(), map.nonZeros(), map.outerIndexPtr(),
        map.innerIndexPtr(), map.valuePtr());
    const rad::SparseMatrixRef read(arrays);
    CHECK(read.valuePtr() == map.valuePtr());  // not a copy
    RowPoints centres(1, 3);
    centres << 2.0e5, 0.0, -distance;
    RowPoints sun(1, 3);
    sun << 0.0, 0.6, 0.8;
    const auto in_place =
        rad::fold_distant_sphere(samples, centres, sun, planet, arrays, arrays);
    const auto from_matrix =
        rad::fold_distant_sphere(samples, centres, sun, planet, map, map);
    CHECK(in_place.emitted == from_matrix.emitted);
    CHECK(in_place.reflected == from_matrix.reflected);
}

namespace {

// Three positions the fold accepts, to spoil one value at a time.
struct Arguments {
    rad::DirectionSamples samples;
    RowPoints centres;
    RowPoints sun;
};

[[nodiscard]] Arguments three_positions() {
    Arguments good{.samples = lat_long(12, 6, 1),
                   .centres = RowPoints(3, 3),
                   .sun = RowPoints(3, 3)};
    good.centres << 0.0, 0.0, -distance, 1.0e5, 0.0, -distance, 0.0, 2.0e5,
        -distance;
    good.sun << 0.0, 0.0, 1.0, 0.0, 0.6, 0.8, 0.6, 0.0, 0.8;
    return good;
}

// True when the fold refuses the arguments with std::invalid_argument.
[[nodiscard]] bool refused(const Arguments& arguments) {
    const auto map =
        plate_map(arguments.samples, 72, Eigen::Vector3d(0.0, 0.0, -1.0));
    try {
        static_cast<void>(
            rad::fold_distant_sphere(arguments.samples, arguments.centres,
                                     arguments.sun, planet, map, map));
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

TEST_CASE("Values that are not finite are refused",
          "[radiative][sphere_fold]") {
    const Arguments good = three_positions();
    CHECK_FALSE(refused(good));
    std::vector<Arguments> bad;
    for (const double value : {std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity()}) {
        bad.push_back(good);
        bad.back().centres(1, 0) = value;
        bad.push_back(good);
        bad.back().sun(2, 1) = value;
        bad.push_back(good);
        bad.back().samples.directions(3, 2) = value;
        bad.push_back(good);
        bad.back().samples.share(4) = value;
        bad.push_back(good);
        bad.back().samples.radius(5) = value;
    }
    for (const Arguments& arguments : bad) {
        CHECK(refused(arguments));
    }
}

TEST_CASE("A spacecraft not outside the sphere is refused",
          "[radiative][sphere_fold]") {
    // inside the sphere, on it, at its centre
    for (const double depth : {0.5 * planet, planet, 0.0}) {
        Arguments arguments = three_positions();
        arguments.centres.row(1) << 0.0, 0.0, -depth;
        CHECK(refused(arguments));
    }
}

TEST_CASE("Directions that are not unit vectors are refused",
          "[radiative][sphere_fold]") {
    Arguments longer_sun = three_positions();
    longer_sun.sun.row(0) *= 2.0;
    CHECK(refused(longer_sun));
    Arguments no_sun = three_positions();
    no_sun.sun.row(0).setZero();
    CHECK(refused(no_sun));
    Arguments longer_sample = three_positions();
    longer_sample.samples.directions.row(7) *= 1.01;
    CHECK(refused(longer_sample));
}
