#include "cut_samples.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/cutting/cut_mesh_ops.hpp"
#include "pycanha-core/gmm/cutting/cutter.hpp"
#include "pycanha-core/gmm/primitives/cone.hpp"
#include "pycanha-core/gmm/primitives/cube.hpp"
#include "pycanha-core/gmm/primitives/cylinder.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/primitives/sphere.hpp"
#include "pycanha-core/gmm/primitives/triangular_prism.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/gmm/scene/resolve.hpp"

namespace pycanha::conduction::detail {

namespace {

// Relative slack of the inside tests: a point on a cutter's boundary counts
// as inside it.
constexpr double boundary_slack = 1e-12;

// Height along the axis from p1 to p2 as a fraction of its length, and the
// distance from the axis.
struct AxialPosition {
    double fraction = 0.0;
    double radial = 0.0;
};

[[nodiscard]] AxialPosition axial_position(const Point3D& first,
                                           const Point3D& second,
                                           const Point3D& point) {
    const Vector3D axis = second - first;
    const double length_squared = axis.squaredNorm();
    if (!(length_squared > 0.0)) {
        return {.fraction = std::numeric_limits<double>::quiet_NaN(),
                .radial = 0.0};
    }
    const Vector3D offset = point - first;
    const double fraction = offset.dot(axis) / length_squared;
    return {.fraction = fraction,
            .radial = (offset - (fraction * axis)).norm()};
}

[[nodiscard]] bool within_unit(double value) {
    return value >= -boundary_slack && value <= 1.0 + boundary_slack;
}

[[nodiscard]] bool inside(const gmm::Cube& cube, const Point3D& point) {
    const Vector3D local = cube.orientation().toRotationMatrix().transpose() *
                           (point - cube.center());
    const Vector3D half = 0.5 * cube.extent();
    for (Eigen::Index axis = 0; axis < 3; ++axis) {
        if (std::abs(local(axis)) >
            (half(axis) * (1.0 + boundary_slack)) + boundary_slack) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool inside(const gmm::Cylinder& cylinder, const Point3D& point) {
    const AxialPosition position =
        axial_position(cylinder.p1(), cylinder.p2(), point);
    return within_unit(position.fraction) &&
           position.radial <= cylinder.radius() * (1.0 + boundary_slack);
}

[[nodiscard]] bool inside(const gmm::Cone& cone, const Point3D& point) {
    const AxialPosition position = axial_position(cone.p1(), cone.p2(), point);
    const double radius =
        cone.radius1() + (std::clamp(position.fraction, 0.0, 1.0) *
                          (cone.radius2() - cone.radius1()));
    return within_unit(position.fraction) &&
           position.radial <= radius * (1.0 + boundary_slack);
}

[[nodiscard]] bool inside(const gmm::Sphere& sphere, const Point3D& point) {
    return (point - sphere.p1()).norm() <=
           sphere.radius() * (1.0 + boundary_slack);
}

// The base triangle's two edges and the extrusion as a basis: inside when the
// extrusion coordinate is in [0, 1] and the base ones lie in the triangle.
[[nodiscard]] bool inside(const gmm::TriangularPrism& prism,
                          const Point3D& point) {
    Eigen::Matrix3d basis;
    basis.col(0) = prism.p2() - prism.p1();
    basis.col(1) = prism.p3() - prism.p1();
    basis.col(2) = prism.height();
    const Eigen::FullPivLU<Eigen::Matrix3d> solver(basis);
    if (!solver.isInvertible()) {
        return false;
    }
    const Vector3D local = solver.solve(Vector3D{point - prism.p1()});
    return within_unit(local(2)) && local(0) >= -boundary_slack &&
           local(1) >= -boundary_slack &&
           local(0) + local(1) <= 1.0 + boundary_slack;
}

[[nodiscard]] bool kept_by(std::span<const gmm::detail::ResolvedCutter> cutters,
                           const Point3D& point) {
    return std::ranges::all_of(
        cutters, [&point](const gmm::detail::ResolvedCutter& cutter) {
            return inside_solid(cutter.primitive, point) ==
                   (cutter.sense == gmm::CutSense::KeepInside);
        });
}

}  // namespace

bool inside_solid(const gmm::Primitive& solid, const Point3D& point) {
    return std::visit(
        [&point]([[maybe_unused]] const auto& concrete) {
            using T = std::decay_t<decltype(concrete)>;
            if constexpr (std::is_same_v<T, gmm::Cube> ||
                          std::is_same_v<T, gmm::Cylinder> ||
                          std::is_same_v<T, gmm::Cone> ||
                          std::is_same_v<T, gmm::Sphere> ||
                          std::is_same_v<T, gmm::TriangularPrism>) {
                return inside(concrete, point);
            } else {
                return false;
            }
        },
        solid);
}

std::vector<std::vector<std::uint8_t>> kept_samples(
    const gmm::detail::ResolvedTarget& target, std::size_t samples,
    std::span<const std::uint8_t> wanted) {
    std::vector<std::vector<std::uint8_t>> flags(wanted.size());
    if (samples == 0U) {
        return flags;
    }
    const gmm::GeometryItem& item = target.item;
    const std::span<const double> dir1_cuts =
        item.thermal_mesh().get_dir1_mesh();
    const std::span<const double> dir2_cuts =
        item.thermal_mesh().get_dir2_mesh();
    const std::size_t dir1_face_pairs = dir1_cuts.size() - 1U;
    const auto count = static_cast<double>(samples);
    for (std::size_t face_pair = 0; face_pair < wanted.size(); ++face_pair) {
        if (wanted[face_pair] == 0U) {
            continue;
        }
        const std::size_t i = face_pair % dir1_face_pairs;
        const std::size_t j = face_pair / dir1_face_pairs;
        const double step_1 = (dir1_cuts[i + 1U] - dir1_cuts[i]) / count;
        const double step_2 = (dir2_cuts[j + 1U] - dir2_cuts[j]) / count;
        std::vector<std::uint8_t>& face_flags = flags[face_pair];
        face_flags.assign(samples * samples, 0U);
        for (std::size_t row = 0; row < samples; ++row) {
            for (std::size_t column = 0; column < samples; ++column) {
                const Point2D fractions{
                    dir1_cuts[i] +
                        ((static_cast<double>(column) + 0.5) * step_1),
                    dir2_cuts[j] + ((static_cast<double>(row) + 0.5) * step_2)};
                const Point3D point =
                    target.to_root.apply(gmm::cutting::point_at_fractions(
                        item.primitive(), fractions));
                face_flags[column + (row * samples)] =
                    static_cast<std::uint8_t>(kept_by(target.cutters, point));
            }
        }
    }
    return flags;
}

bool kept_by_cuts(const gmm::detail::ResolvedTarget& target,
                  const Point3D& point) {
    return kept_by(target.cutters, point);
}

std::vector<std::uint8_t> partly_cut(std::span<const double> fraction) {
    std::vector<std::uint8_t> wanted(fraction.size(), 0U);
    for (std::size_t face_pair = 0; face_pair < fraction.size(); ++face_pair) {
        wanted[face_pair] = static_cast<std::uint8_t>(
            fraction[face_pair] > removed_fraction &&
            fraction[face_pair] < 1.0 - removed_fraction);
    }
    return wanted;
}

void sample_cut_fractions(const gmm::detail::ResolvedTarget& target,
                          std::size_t samples, std::span<double> fraction) {
    if (samples == 0U) {
        return;
    }
    const std::vector<std::uint8_t> wanted = partly_cut(fraction);
    const std::vector<std::vector<std::uint8_t>> flags =
        kept_samples(target, samples, wanted);
    const auto total = static_cast<double>(samples * samples);
    for (std::size_t face_pair = 0; face_pair < fraction.size(); ++face_pair) {
        if (wanted[face_pair] == 0U) {
            continue;
        }
        const auto kept = static_cast<double>(
            std::ranges::count(flags[face_pair], std::uint8_t{1U}));
        fraction[face_pair] = kept / total;
    }
}

}  // namespace pycanha::conduction::detail
