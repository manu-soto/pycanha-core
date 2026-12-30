#include "pycanha-core/radiative/sphere_fold.hpp"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pycanha-core/utils/parallel_for.hpp"

namespace pycanha::radiative {
namespace {

using RowPoints = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
using ColumnMap = Eigen::SparseMatrix<double, Eigen::ColMajor>;
using Output = SphereFold::Matrix;

constexpr double pi = std::numbers::pi;
// Angular margin of the cell tests [rad]: far above round-off, far below a
// cell, so that a cell taken as wholly inside the disc (or wholly outside it)
// is so for every one of its samples.
constexpr double margin = 1e-9;
// A view seen from at least this many positions sums each cell once for all
// of them.
constexpr std::size_t shared_view = 8;
// Positions of a shared view folded by one task.
constexpr std::size_t positions_per_task = 64;
// Floor of the squared distance to a limb point (a sample passing by).
constexpr double tiny = 1e-300;
// How far from 1 the length of a unit direction may be.
constexpr double unit_tolerance = 1e-6;

// The runs of samples of each cell, with what the cell tests need.
struct Cells {
    std::vector<Eigen::Index> first;
    std::vector<Eigen::Index> count;
    std::vector<Eigen::Index> column;
    RowPoints centre;  // unit direction of the cell's centre
    std::vector<double> share_sum;
    // every sample's cap lies within this angle of its cell's centre
    double widest = 0.0;
};

[[nodiscard]] Cells cells_of(const DirectionSamples& samples) {
    Cells cells;
    const Eigen::Index count = samples.cell.size();
    for (Eigen::Index s = 0; s < count; ++s) {
        if (s == 0 || samples.cell(s) != samples.cell(s - 1)) {
            cells.first.push_back(s);
            cells.column.push_back(samples.cell(s));
        }
    }
    const auto n_cells = static_cast<Eigen::Index>(cells.first.size());
    cells.centre.resize(n_cells, 3);
    cells.share_sum.assign(cells.first.size(), 0.0);
    cells.count.resize(cells.first.size());
    for (Eigen::Index c = 0; c < n_cells; ++c) {
        const auto k = static_cast<std::size_t>(c);
        const Eigen::Index begin = cells.first[k];
        const Eigen::Index end = (c + 1 < n_cells) ? cells.first[k + 1] : count;
        cells.count[k] = end - begin;
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        for (Eigen::Index s = begin; s < end; ++s) {
            sum += samples.directions.row(s).transpose();
            cells.share_sum[k] += samples.share(s);
        }
        const Eigen::Vector3d centre = sum.normalized();
        cells.centre.row(c) = centre.transpose();
        for (Eigen::Index s = begin; s < end; ++s) {
            const double chord =
                (samples.directions.row(s).transpose() - centre).norm();
            const double angle =
                2.0 * std::asin(std::clamp(0.5 * chord, 0.0, 1.0));
            cells.widest = std::max(cells.widest, angle + samples.radius(s));
        }
    }
    return cells;
}

// Solid angle [sr] shared by two caps of angular radii a and b whose centres
// are g apart (each up to a hemisphere).
[[nodiscard]] double cap_overlap(double a, double b, double g) {
    if (g <= std::abs(a - b)) {
        const double half = std::sin(std::min(a, b) / 2.0);
        return 4.0 * pi * half * half;
    }
    if (!(g < a + b)) {
        return 0.0;
    }
    const double ca = std::cos(a);
    const double cb = std::cos(b);
    const double cg = std::cos(g);
    const double sa = std::sin(a);
    const double sb = std::sin(b);
    const double sg = std::sin(g);
    const auto arc = [](double x) {
        return std::acos(std::clamp(x, -1.0, 1.0));
    };
    return 2.0 * (pi - arc((cg - (ca * cb)) / (sa * sb)) -
                  (ca * arc((cb - (cg * ca)) / (sg * sa))) -
                  (cb * arc((ca - (cg * cb)) / (sg * sb))));
}

// One view of the sphere: the cells near its disc and, per sample of those
// cells, what the reflected load needs.
struct View {
    Eigen::Vector3d centre;
    std::vector<Eigen::Index> cells;
    std::vector<double> covered;      // per near cell: sum of share * cover
    std::vector<Eigen::Index> begin;  // per near cell: its first sample below
    std::vector<Eigen::Index> sample;
    // per sample: the Sun's cosine at the point seen is
    // (coef (d . s) - c . s) inv; weight = share * cover * inv
    std::vector<double> coef;
    std::vector<double> inv;
    std::vector<double> weight;
};

// The sphere as seen from the spacecraft, with the thresholds of the tests.
struct Disc {
    double radius = 0.0;
    double dist = 0.0;
    Eigen::Vector3d axis;
    double alpha = 0.0;  // angular radius of the disc
    double cos_a = 0.0;
    double sin_a = 0.0;
    double near = 0.0;  // a cell is examined when cos(to its centre) > near
    double inside_from =
        0.0;  // ... and wholly inside when it is >= inside_from
    double far_squared = 0.0;  // dist^2 - radius^2
};

[[nodiscard]] Disc disc_of(const Eigen::Vector3d& centre, double radius,
                           double widest) {
    Disc disc;
    disc.radius = radius;
    disc.dist = centre.norm();
    disc.axis = centre / disc.dist;
    disc.alpha = std::asin(std::min(1.0, radius / disc.dist));
    disc.cos_a = std::cos(disc.alpha);
    disc.sin_a = std::sin(disc.alpha);
    disc.near = std::cos(std::min(pi, disc.alpha + widest + margin));
    const double reach = disc.alpha - widest - margin;
    disc.inside_from = reach > 0.0 ? std::cos(reach) : 2.0;
    disc.far_squared = (disc.dist * disc.dist) - (radius * radius);
    return disc;
}

// The share of a sample's cap the disc covers; cg is the cosine of the angle
// between the sample's direction and the disc's centre.
[[nodiscard]] double limb_cover(const Disc& disc, double cg, double rho) {
    const double cr = std::cos(rho);
    const double sr = std::sin(rho);
    if (cg >=
        (sr <= disc.sin_a ? (disc.cos_a * cr) + (disc.sin_a * sr) : 2.0)) {
        return 1.0;
    }
    if (cg <= (disc.cos_a * cr) - (disc.sin_a * sr)) {
        return 0.0;
    }
    const double half = std::sin(rho / 2.0);
    return cap_overlap(disc.alpha, rho, std::acos(std::clamp(cg, -1.0, 1.0))) /
           (4.0 * pi * half * half);
}

// The point seen: on the sphere, or the limb point nearest to a sample that
// passes by. Returns (coef, inv): the Sun's cosine there is
// (coef (d . s) - c . s) inv.
[[nodiscard]] std::pair<double, double> point_seen(const Disc& disc, double cg,
                                                   bool limb) {
    const double b = cg * disc.dist;
    const double discriminant = (b * b) - disc.far_squared;
    if (limb && discriminant < 0.0) {
        return {b, 1.0 / std::sqrt(std::max((disc.dist * disc.dist) - (b * b),
                                            tiny))};
    }
    return {b - std::sqrt(std::max(discriminant, 0.0)), 1.0 / disc.radius};
}

[[nodiscard]] View view_of(const DirectionSamples& samples, const Cells& cells,
                           const Eigen::Vector3d& centre, double radius,
                           bool with_samples) {
    View view;
    view.centre = centre;
    const Disc disc = disc_of(centre, radius, cells.widest);
    const auto n_cells = static_cast<Eigen::Index>(cells.first.size());
    for (Eigen::Index c = 0; c < n_cells; ++c) {
        const double toward = cells.centre.row(c).dot(disc.axis);
        if (!(toward > disc.near)) {
            continue;
        }
        const auto k = static_cast<std::size_t>(c);
        // a cell wholly inside the disc: every sample covered
        const bool limb = toward < disc.inside_from;
        double covered = 0.0;
        view.cells.push_back(c);
        view.begin.push_back(static_cast<Eigen::Index>(view.sample.size()));
        const Eigen::Index end = cells.first[k] + cells.count[k];
        for (Eigen::Index s = cells.first[k]; s < end; ++s) {
            const double cg = samples.directions.row(s).dot(disc.axis);
            const double cover =
                limb ? limb_cover(disc, cg, samples.radius(s)) : 1.0;
            covered += samples.share(s) * cover;
            if (with_samples) {
                const auto [coef, inv] = point_seen(disc, cg, limb);
                view.sample.push_back(s);
                view.coef.push_back(coef);
                view.inv.push_back(inv);
                view.weight.push_back(samples.share(s) * cover * inv);
            }
        }
        view.covered.push_back(limb ? covered : cells.share_sum[k]);
    }
    view.begin.push_back(static_cast<Eigen::Index>(view.sample.size()));
    return view;
}

// sum over the samples j of near cell k of weight_j max(0, coef_j (d_j.s) -
// c.s)
[[nodiscard]] double reflected_cell(const DirectionSamples& samples,
                                    const View& view, std::size_t k,
                                    const Eigen::Vector3d& sun, double c_sun) {
    double value = 0.0;
    const auto end = static_cast<std::size_t>(view.begin[k + 1]);
    for (auto j = static_cast<std::size_t>(view.begin[k]); j < end; ++j) {
        const double ds = samples.directions.row(view.sample[j]).dot(sun);
        const double x = (view.coef[j] * ds) - c_sun;
        if (x > 0.0) {
            value += view.weight[j] * x;
        }
    }
    return value;
}

// Adds map(:, column) * value to `out`.
void add_column(const ColumnMap& map, Eigen::Index column, double value,
                Eigen::Ref<Eigen::VectorXd> out) {
    if (value == 0.0) {
        return;
    }
    for (ColumnMap::InnerIterator it(map, column); it; ++it) {
        out(it.row()) += it.value() * value;
    }
}

// Per near cell of a view shared by many positions: the cell's points are all
// lit when mean . s > spread, all dark when mean . s < -spread, and then the
// cell is worth total . s, or nothing.
struct CellSums {
    RowPoints mean;
    std::vector<double> spread;
    RowPoints total;
};

[[nodiscard]] CellSums cell_sums(const DirectionSamples& samples,
                                 const View& view) {
    CellSums sums;
    const auto n = static_cast<Eigen::Index>(view.cells.size());
    sums.mean.resize(n, 3);
    sums.total.resize(n, 3);
    sums.spread.assign(view.cells.size(), 0.0);
    std::vector<Eigen::Vector3d> normal;
    for (Eigen::Index c = 0; c < n; ++c) {
        const auto k = static_cast<std::size_t>(c);
        const auto begin = static_cast<std::size_t>(view.begin[k]);
        const auto end = static_cast<std::size_t>(view.begin[k + 1]);
        normal.clear();
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        Eigen::Vector3d total = Eigen::Vector3d::Zero();
        for (std::size_t j = begin; j < end; ++j) {
            const Eigen::Vector3d d =
                samples.directions.row(view.sample[j]).transpose();
            const Eigen::Vector3d point = (view.coef[j] * d) - view.centre;
            normal.emplace_back(point * view.inv[j]);
            mean += normal.back();
            total += view.weight[j] * point;
        }
        mean.normalize();
        const double spread =
            std::accumulate(normal.begin(), normal.end(), 0.0,
                            [&mean](double widest, const Eigen::Vector3d& n_j) {
                                return std::max(widest, (n_j - mean).norm());
                            });
        sums.mean.row(c) = mean.transpose();
        sums.total.row(c) = total.transpose();
        sums.spread[k] = spread;
    }
    return sums;
}

// Every row a unit vector, within unit_tolerance.
[[nodiscard]] bool unit_rows(const RowPoints& points) {
    return ((points.rowwise().norm().array() - 1.0).abs() <= unit_tolerance)
        .all();
}

void check_samples(const DirectionSamples& samples) {
    const Eigen::Index count = samples.directions.rows();
    if (samples.share.size() != count || samples.radius.size() != count ||
        samples.cell.size() != count) {
        throw std::invalid_argument(
            "pycanha::radiative: fold_distant_sphere needs one share, radius "
            "and cell per sample direction");
    }
    if (!samples.directions.allFinite() || !samples.share.allFinite() ||
        !samples.radius.allFinite()) {
        throw std::invalid_argument(
            "pycanha::radiative: sample directions, shares and radii must be "
            "finite");
    }
    if (!unit_rows(samples.directions)) {
        throw std::invalid_argument(
            "pycanha::radiative: sample directions must be unit vectors");
    }
    if ((samples.share.array() < 0.0).any() ||
        (samples.radius.array() < 0.0).any()) {
        throw std::invalid_argument(
            "pycanha::radiative: sample shares and radii must not be negative");
    }
    for (Eigen::Index s = 0; s < count; ++s) {
        if (samples.cell(s) < 0 ||
            (s > 0 && samples.cell(s) < samples.cell(s - 1))) {
            throw std::invalid_argument(
                "pycanha::radiative: sample cells must be non-negative and in "
                "ascending order");
        }
    }
}

// Also what the ordering of the positions needs: no NaN in a centre.
void check_positions(const RowPoints& centres, const RowPoints& sun,
                     double radius) {
    if (centres.rows() != sun.rows()) {
        throw std::invalid_argument(
            "pycanha::radiative: fold_distant_sphere needs one Sun direction "
            "per position");
    }
    if (!(radius > 0.0) || !std::isfinite(radius)) {
        throw std::invalid_argument(
            "pycanha::radiative: the sphere's radius must be positive");
    }
    if (!centres.allFinite() || !sun.allFinite()) {
        throw std::invalid_argument(
            "pycanha::radiative: centres and Sun directions must be finite");
    }
    if (!unit_rows(sun)) {
        throw std::invalid_argument(
            "pycanha::radiative: Sun directions must be unit vectors");
    }
    if ((centres.rowwise().norm().array() <= radius).any()) {
        throw std::invalid_argument(
            "pycanha::radiative: every centre must be farther than the "
            "sphere's radius (the spacecraft outside the sphere)");
    }
}

void check_maps(const DirectionSamples& samples,
                const std::optional<SparseMatrixRef>& emitted_map,
                const std::optional<SparseMatrixRef>& reflected_map) {
    const Eigen::Index count = samples.cell.size();
    const Eigen::Index columns = count == 0 ? 0 : samples.cell(count - 1) + 1;
    for (const auto* map : {&emitted_map, &reflected_map}) {
        if (map->has_value() && (*map)->cols() < columns) {
            throw std::invalid_argument(
                "pycanha::radiative: a map has fewer columns than the samples "
                "have cells");
        }
    }
}

// One unit of work: positions sharing a view (all of them, or a block of a
// view shared by many).
struct Task {
    std::vector<Eigen::Index> positions;
    bool shared = false;
};

// Positions with the same centre share a view; a view of many positions is
// split into blocks.
[[nodiscard]] std::vector<Task> tasks_of(const RowPoints& centres) {
    std::vector<Eigen::Index> order(static_cast<std::size_t>(centres.rows()));
    std::ranges::iota(order, Eigen::Index{0});
    std::ranges::sort(order, [&](Eigen::Index a, Eigen::Index b) {
        for (Eigen::Index axis = 0; axis < 3; ++axis) {
            if (centres(a, axis) != centres(b, axis)) {
                return centres(a, axis) < centres(b, axis);
            }
        }
        return a < b;
    });
    std::vector<Task> tasks;
    for (std::size_t start = 0; start < order.size();) {
        std::size_t stop = start + 1;
        while (stop < order.size() &&
               centres.row(order[stop]) == centres.row(order[start])) {
            ++stop;
        }
        const bool shared = stop - start >= shared_view;
        const std::size_t step = shared ? positions_per_task : stop - start;
        for (std::size_t block = start; block < stop; block += step) {
            Task task;
            task.shared = shared;
            const std::size_t end = std::min(stop, block + step);
            task.positions.assign(
                order.begin() + static_cast<std::ptrdiff_t>(block),
                order.begin() + static_cast<std::ptrdiff_t>(end));
            tasks.push_back(std::move(task));
        }
        start = stop;
    }
    return tasks;
}

// What one task needs, and where it writes.
struct Fold {
    const DirectionSamples* samples = nullptr;
    const Cells* cells = nullptr;
    const RowPoints* centres = nullptr;
    const RowPoints* sun = nullptr;
    double radius = 0.0;
    std::optional<ColumnMap> emitted;
    std::optional<ColumnMap> reflected;
    SphereFold* out = nullptr;
};

// The reflected value of near cell k at a Sun direction.
[[nodiscard]] double reflected_value(const Fold& fold, const View& view,
                                     const std::optional<CellSums>& sums,
                                     std::size_t k, const Eigen::Vector3d& s,
                                     double c_sun) {
    if (!sums.has_value()) {
        return reflected_cell(*fold.samples, view, k, s, c_sun);
    }
    const auto c = static_cast<Eigen::Index>(k);
    const double y = sums->mean.row(c).dot(s);
    if (y > sums->spread[k]) {
        return sums->total.row(c).dot(s);  // every point lit
    }
    if (y < -sums->spread[k]) {
        return 0.0;  // every point dark
    }
    return reflected_cell(*fold.samples, view, k, s, c_sun);
}

void fold_task(const Fold& fold, const Task& task) {
    const Eigen::Vector3d centre =
        fold.centres->row(task.positions.front()).transpose();
    const View view = view_of(*fold.samples, *fold.cells, centre, fold.radius,
                              fold.reflected.has_value());
    const auto column = [&](std::size_t k) {
        return fold.cells->column[static_cast<std::size_t>(view.cells[k])];
    };
    Eigen::VectorXd q;
    if (fold.emitted.has_value()) {
        q.setZero(fold.out->emitted.cols());
        for (std::size_t k = 0; k < view.cells.size(); ++k) {
            add_column(*fold.emitted, column(k), view.covered[k], q);
        }
        for (const Eigen::Index p : task.positions) {
            fold.out->emitted.row(p) = q.transpose();
        }
    }
    if (!fold.reflected.has_value()) {
        return;
    }
    std::optional<CellSums> sums;
    if (task.shared) {
        sums = cell_sums(*fold.samples, view);
    }
    for (const Eigen::Index p : task.positions) {
        const Eigen::Vector3d s = fold.sun->row(p).transpose();
        const double c_sun = view.centre.dot(s);
        q.setZero(fold.out->reflected.cols());
        for (std::size_t k = 0; k < view.cells.size(); ++k) {
            add_column(*fold.reflected, column(k),
                       reflected_value(fold, view, sums, k, s, c_sun), q);
        }
        fold.out->reflected.row(p) = q.transpose();
    }
}

}  // namespace

SphereFold fold_distant_sphere(
    const DirectionSamples& samples, const RowPoints& centres,
    const RowPoints& sun, double radius,
    const std::optional<SparseMatrixRef>& emitted_map,
    const std::optional<SparseMatrixRef>& reflected_map) {
    check_samples(samples);
    check_positions(centres, sun, radius);
    check_maps(samples, emitted_map, reflected_map);
    const Eigen::Index positions = centres.rows();
    const Cells cells = cells_of(samples);
    SphereFold out;
    Fold fold{.samples = &samples,
              .cells = &cells,
              .centres = &centres,
              .sun = &sun,
              .radius = radius,
              .emitted = std::nullopt,
              .reflected = std::nullopt,
              .out = &out};
    if (emitted_map.has_value()) {
        fold.emitted = ColumnMap(*emitted_map);
        out.emitted = Output::Zero(positions, emitted_map->rows());
    }
    if (reflected_map.has_value()) {
        fold.reflected = ColumnMap(*reflected_map);
        out.reflected = Output::Zero(positions, reflected_map->rows());
    }
    if (positions == 0 || cells.first.empty() ||
        (!fold.emitted.has_value() && !fold.reflected.has_value())) {
        return out;
    }
    const std::vector<Task> tasks = tasks_of(centres);
    utils::parallel_for_index(
        tasks.size(), utils::workers_for(tasks.size()),
        [&](std::size_t t) { fold_task(fold, tasks[t]); });
    return out;
}

}  // namespace pycanha::radiative
