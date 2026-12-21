#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <optional>

#include "pycanha-core/radiative/results.hpp"

namespace pycanha::radiative {

// Folding direction maps with a distant sphere: the loads a planet (or any
// distant sphere) sends to a spacecraft at many positions, from maps that
// say how much each node absorbs per unit radiosity of a diffuse surface
// seen through each cell of a direction grid (an escape-direction tally, or
// maps computed in closed form).
//
// Seen from the sphere the spacecraft is a point at the origin of the scene
// frame. A cell is represented by sample directions; each sample stands for
// a spherical cap of its own solid angle, and the share of that cap the
// sphere's disc covers is computed exactly (the overlap of two caps). The
// point seen through a sample is where its direction meets the sphere, or,
// for a sample that passes by the limb, the limb point nearest to its
// direction.

// Directions that sample the cells of a grid. The samples of a cell are
// consecutive, and cells come in ascending order.
struct DirectionSamples {
    // (S, 3) unit directions, scene frame.
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor> directions;
    // (S) each sample's share of its cell's solid angle; a cell's shares add
    // up to 1.
    Eigen::VectorXd share;
    // (S) angular radius [rad] of a spherical cap of the sample's solid angle.
    Eigen::VectorXd radius;
    // (S) the cell of each sample: a column of the maps, non-decreasing.
    Eigen::VectorXi cell;
};

// Per position (rows) and row of the band's map (columns), row-major; empty
// for a map that was not given.
struct SphereFold {
    using Matrix =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    // sum over cells c of map(row, c) * sum over the samples s of c of
    // share_s * cover_s: the load of a uniform diffuse emitter of unit
    // radiosity.
    Matrix emitted;
    // The same with each sample weighted by max(0, n_s . sun), n_s the outward
    // normal of the sphere at the point seen: the load of a diffuse reflector
    // of unit albedo under unit irradiance from `sun`.
    Matrix reflected;
};

// A map as the fold reads it: a SparseMatrix, or a row-major map of arrays
// held elsewhere, read in place.
using SparseMatrixRef = Eigen::Ref<const SparseMatrix>;

// The fold at every position: `centres` (P, 3) is the sphere's centre seen
// from the spacecraft, scene frame [m]; `sun` (P, 3) the unit direction
// towards the source that lights it; `radius` the sphere's radius [m]. The
// maps have one column per cell; each has its own rows, the columns of its
// result. The fold holds a column-major copy of each map while it runs.
// Positions with the same centre share the geometry; positions are folded in
// parallel, each writing only its own rows, so the result does not depend on
// the threads. Throws std::invalid_argument for inconsistent sizes, cells out
// of order or beyond the maps' columns, a negative share or radius, a value
// that is not finite, a direction that is not a unit vector, a radius not
// positive or a centre not outside the sphere.
[[nodiscard]] SphereFold fold_distant_sphere(
    const DirectionSamples& samples,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& centres,
    const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& sun,
    double radius, const std::optional<SparseMatrixRef>& emitted_map,
    const std::optional<SparseMatrixRef>& reflected_map);

}  // namespace pycanha::radiative
