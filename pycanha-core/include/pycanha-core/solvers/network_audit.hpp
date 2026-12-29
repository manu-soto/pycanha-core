#pragma once

#include <Eigen/Sparse>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"

namespace pycanha::solvers {

/// A node named by the network audit.
struct AuditNode {
    NodeNum node = 0;
    SubmodelId submodel = ROOT_SUBMODEL;
    /// "12" for a ROOT node, "panel:12" for one of submodel "panel".
    std::string label;
};

/// The kind of a coupling named by the network audit.
enum class CouplingKind : std::uint8_t {
    CONDUCTIVE,  ///< GL [W/K]
    RADIATIVE,   ///< GR [m^2]
    ONE_WAY,     ///< GF [W/K]
};

/// "GL", "GR", "GF".
[[nodiscard]] std::string_view to_string(CouplingKind kind) noexcept;

/// A coupling named by the network audit.
struct AuditCoupling {
    CouplingKind kind = CouplingKind::CONDUCTIVE;
    AuditNode first;
    AuditNode second;
    double value = 0.0;
};

/// Diffusive nodes joined to each other by couplings and to no boundary node.
struct FloatingGroup {
    /// Nodes in the group.
    std::int64_t size = 0;
    /// Some node of the group has a capacity, so a transient can still solve
    /// it; a steady state cannot.
    bool has_capacity = false;
    /// The first NetworkAudit::max_listed nodes, in internal order.
    std::vector<AuditNode> nodes;
};

/// A diffusive node whose radiative couplings add up to more than both faces
/// of the node can emit.
struct RadiativeExcess {
    AuditNode node;
    /// Sum of the node's radiative couplings [m^2].
    double couplings = 0.0;
    /// Its area times its emissivity [m^2] (the bound is twice this).
    double emissive_area = 0.0;
};

/// The checks every solver runs on the network at initialize(), before
/// anything is factorised.
/**
 * - Floating groups: diffusive nodes joined by conductive, radiative or
 *   one-way couplings to each other and to no boundary node. The steady
 *   state has no unique solution for them (the matrix is singular). In a
 *   transient a group in which no node has a capacity is held by the
 *   setting capacity_delta alone, and its matrix is singular without it; a
 *   group with a capacity follows its loads. A one-way coupling
 *   joins its two nodes like the others here, so a flow loop fed by no
 *   boundary node is floating too. The couplings are read from the matrix
 *   patterns, so a coupling stored with a zero value still joins its nodes:
 *   a formula or a callback may give it a value before the solve. A single
 *   node with no coupling at all is reported as uncoupled only.
 * - Uncoupled nodes: diffusive nodes with no conductive or radiative
 *   coupling and no one-way coupling into them, whose row of the matrix is
 *   empty but for its capacity, with the same consequences.
 * - Negative and non-finite couplings, and couplings stored as zero, by the
 *   values held at initialize(): adding a coupling refuses a negative value,
 *   a formula or a callback that writes one does not.
 * - Large couplings: above large_ratio times the median of their kind (a
 *   sample of up to median_sample values), which leaves the matrix badly
 *   conditioned.
 * - Radiative excess: a node whose radiative couplings add up to more than
 *   2 (1 + closure_tolerance) times its area times its emissivity, more than
 *   both faces of the node can emit (a unit error, or couplings computed for
 *   other optical properties). Nodes without an area or an emissivity are
 *   not checked; a node whose couplings miss its emissive area is not
 *   flagged, since its coupling to itself is not stored.
 *
 * Each list keeps the first max_listed items; the counters count them all.
 */
struct NetworkAudit {
    static constexpr std::size_t max_listed = 10;
    static constexpr double large_ratio = 1.0e12;
    static constexpr std::size_t median_sample = 100000;
    static constexpr double closure_tolerance = 0.01;

    /// Stored couplings read (diffusive-diffusive once, diffusive-boundary).
    std::int64_t couplings = 0;

    std::int64_t floating_groups = 0;
    /// Floating groups in which no node has a capacity.
    std::int64_t floating_groups_without_capacity = 0;
    std::vector<FloatingGroup> floating;

    std::int64_t uncoupled_nodes = 0;
    std::vector<AuditNode> uncoupled;
    /// Uncoupled nodes without capacity.
    std::int64_t uncoupled_nodes_without_capacity = 0;
    std::vector<AuditNode> uncoupled_without_capacity;

    std::int64_t negative_couplings = 0;
    std::vector<AuditCoupling> negative;

    std::int64_t nonfinite_couplings = 0;
    std::vector<AuditCoupling> nonfinite;

    std::int64_t zero_couplings = 0;

    std::int64_t large_couplings = 0;
    std::vector<AuditCoupling> large;

    std::int64_t radiative_excess_nodes = 0;
    std::vector<RadiativeExcess> radiative_excess;

    /// Nothing to report: every count is zero (zero couplings aside).
    [[nodiscard]] bool clean() const noexcept;
    /// The warnings a solver gives for this audit: `steady` for a steady
    /// state, whose floating groups have no solution.
    [[nodiscard]] std::vector<std::string> warnings(bool steady) const;
    /// The floating groups as text ("2 groups ...: 1, 2 | 7"), empty when
    /// there are none; `without_capacity` lists only the groups in which no
    /// node has a capacity.
    [[nodiscard]] std::string describe_floating(bool without_capacity) const;
    /// Why the matrix of a steady state (`steady`) or of a transient step is
    /// singular, as far as the audit tells: its floating groups and empty
    /// rows; empty when it finds none.
    [[nodiscard]] std::string singular_cause(bool steady) const;
    /// The matrix is singular whatever the coupling values: a steady state
    /// with a floating group or an uncoupled node.
    [[nodiscard]] bool steady_singular() const noexcept {
        return floating_groups > 0 || uncoupled_nodes > 0;
    }
};

namespace detail {

/// The matrices of a network as the solvers hold them: diffusive x diffusive
/// upper triangles, diffusive x boundary blocks, the one-way couplings into
/// the diffusive nodes (nullptr: none).
struct AuditMatrices {
    const Eigen::SparseMatrix<double, Eigen::RowMajor>* conductive = nullptr;
    const Eigen::SparseMatrix<double, Eigen::RowMajor>* conductive_boundary =
        nullptr;
    const Eigen::SparseMatrix<double, Eigen::RowMajor>* radiative = nullptr;
    const Eigen::SparseMatrix<double, Eigen::RowMajor>* radiative_boundary =
        nullptr;
    const OneWayMatrices* one_way = nullptr;
};

/// What joins two nodes in the search for floating groups.
enum class AuditEdges : std::uint8_t {
    /// Every stored coupling (initialize(): values may change later).
    PATTERN,
    /// Only the couplings whose value is not zero now (after a failed
    /// factorization, to name its cause).
    NONZERO,
};

/// The audit of the network; `capacity` holds one value per diffusive node.
[[nodiscard]] NetworkAudit audit_network(const AuditMatrices& matrices,
                                         const Nodes& nodes,
                                         std::span<const double> capacity,
                                         AuditEdges edges);

}  // namespace detail

}  // namespace pycanha::solvers
