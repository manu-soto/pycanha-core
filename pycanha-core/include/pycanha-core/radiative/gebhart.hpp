#pragma once

#include <Eigen/Dense>
#include <span>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"

namespace pycanha::radiative {

// CPU Gebhart services (no Vulkan, built unconditionally): re-derive
// radiative exchange factors from a geometric VF matrix and per-face
// band emissivities without re-tracing — the diffuse-gray fast path.
//
// The solve assumes each face re-emits what it reflects uniformly over its
// area, while the MCRT exchange kernel re-emits from each hit point. On faces
// that are large compared with how fast their irradiation varies, the two
// differ by more than the ray noise. Refining the faces brings this result to
// the trace; the nodes can stay the same (node1_step = node2_step = 0).

// Both solves read the VF matrix in the form VfResult stores it: the UPPER
// TRIANGLE of the symmetric, extensive G_ij = A_i F_ij. Face areas are
// therefore required, since recovering the two view factors from one stored
// entry is exactly F_ij = G_ij/A_i and F_ji = G_ij/A_j. A stored entry below
// the diagonal is rejected rather than folded in: it would double-count the
// coupling it duplicates.
//
// An area and an entry must be finite and not negative, and the area positive
// for a face with a view factor: std::invalid_argument otherwise.
//
// `space_fraction_policy` decides what each row's deficit (1 - row_sum)
// means: 1.0 (default) treats it as a real view to space; 0.0 renormalizes
// the row to sum to one (closed-enclosure assumption, i.e. the deficit is
// Monte-Carlo noise); values in between scale the deficit accordingly. Note
// that renormalizing rows partly undoes the reciprocity the stored G
// enforces — the two corrections pull against each other, and only a joint
// reciprocity-and-closure projection resolves that properly.

// Face-level Gebhart factors B = (I - F R)^-1 F E with R = diag(1 - eps),
// E = diag(eps). The dense solve limits this to small models (the guard
// throws above ~20k faces, pointing at gebhart_node_factors).
[[nodiscard]] SparseMatrix gebhart_factors(const SparseMatrix& vf,
                                           const Eigen::VectorXd& emissivity,
                                           std::span<const double> face_areas,
                                           double space_fraction_policy = 1.0);

// Node-level Gebhart GR matrix (m^2) for ANY model size:
// GR(m, n) = sum_{i in m} sum_{j in n} A_i eps_i B_ij, computed with one
// sparse factorization of (I - F R) and n_nodes sparse solves instead of a
// dense inverse. Rows/cols are indexed by position in
// aggregate_nodes(node_numbers); NO_NODE faces are dropped.
[[nodiscard]] SparseMatrix gebhart_node_factors(
    const SparseMatrix& vf, const Eigen::VectorXd& emissivity,
    std::span<const NodeNum> node_numbers, std::span<const double> face_areas,
    double space_fraction_policy = 1.0);

// The power each face absorbs of the light that faces send out diffusely,
// spread with a traced exchange result of the light's band instead of
// tracing it: the radiosity step of a sunlight trace that tallied its diffuse
// reflections (SolarDiffuse::Tally, whose SolarResult::diffuse is `sources`;
// add the result to SolarResult::total). Face j sending out P_j watts gives
// face i the share B_ji of it that the exchange trace found for j's diffuse
// emission, after every later reflection, and the stored value is
// H_ij = A_j a_j B_ji (results.hpp), so
//
//     Q_i = sum_j P_j H_ij / (A_j a_j),
//
// a_j the face's absorptance in the exchange's band, read from `materials`
// as the kernels read it (alpha_sol in the solar band, eps_ir in the IR band;
// 1 for a face without a material). `materials` and `face_areas` are the
// ones the exchange was traced with (RadiativeScene::materials() and
// face_areas()). Only face columns spread light: what the exchange sent to
// space, to inactive faces or lost is absorbed by no face.
//
// The exchange trace emits evenly over each face's area, so this takes a
// face to send its diffuse light out evenly too. On a face partly in shade
// the light leaves from the lit part only, and the shares differ from the
// traced ones by how much the face's view of the rest changes across it:
// refining such faces brings this to the trace. The exchange's own noise is
// common to every source vector spread with it.
//
// Refused: sizes that do not match, an entry below the diagonal, an area or a
// source that is negative or not finite, and a source on a face with A_j a_j =
// 0 (its row of the exchange is empty, so nothing says where its light goes).
[[nodiscard]] Eigen::VectorXd absorb_diffuse_sources(
    const ExchangeResult& exchange, const MaterialTable& materials,
    std::span<const double> face_areas, const Eigen::VectorXd& sources);

}  // namespace pycanha::radiative
