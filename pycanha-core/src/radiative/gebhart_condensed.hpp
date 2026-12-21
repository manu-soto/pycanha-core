#pragma once

// The radiative couplings of a RadiativeRetracer recomputed for new
// emissivities without tracing (RetraceMethod::GEBHART). Kept apart from the
// retracer so that it can be tested without a GPU.
//
// One trace in which every face absorbs all it does not reflect specularly or
// transmit (absorptance c = 1 - s - t, no diffuse reflection) gives, for each
// pair of faces, the extensive factor
//
//     P_ij = A_i c_i E_ij c_j        (symmetric, m^2)
//
// where E_ij is the share of i's diffuse emission that reaches j directly or
// through specular reflections and transmissions. Those paths do not depend
// on the emissivities. For any emissivities eps (with the diffuse
// reflectance r = c - eps), the couplings follow from the radiosity
// equations, assuming that a face sends out what it reflects diffusely evenly
// over its area:
//
//     GR = diag(A eps) (I - E diag(r))^-1 E diag(eps).
//
// With a = eps / c and b = sqrt(r) / c this is, for the node couplings,
//
//     GR = S' diag(a) Y + Y_n' diag(b) M^-1 diag(b) Y,
//     M  = diag(A) - diag(b) P diag(b)        (symmetric positive definite),
//     Y  = P [diag(a) S | buckets],
//
// S the face-to-node map and Y_n the node columns of Y. M is factorized by
// Cholesky. The faces whose emissivity never changes (no table, or no node)
// are eliminated once, at construction (static condensation); a recompute
// then factorizes only the Schur complement on the faces whose emissivity
// changes. That is exact: the result does not depend on which faces were
// eliminated, only the work does.

#include <Eigen/Dense>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "retracer_network.hpp"

namespace pycanha::radiative::detail {

// What a CondensedGebhart is built from. Spans are per face and must all
// have one entry per row of `paths`.
struct GebhartInput {
    // The extensive factors of a trace in which every face absorbs what it
    // does not reflect specularly or transmit, in the layout of
    // ExchangeResult::factors: upper triangle, num_faces +
    // num_virtual_columns columns [m^2].
    const SparseMatrix* paths = nullptr;
    // The absorptance each face was traced with, 1 - specular - transmissivity
    // [-]. A face with 0 takes no part (an inactive face, a perfect mirror).
    std::span<const double> capture;
    // Face areas [m^2].
    std::span<const double> area;
    // Internal node index of each face, or -1: a face without a node still
    // reflects, but its couplings are dropped.
    std::span<const Index> face_node;
    // 1 for a face whose emissivity changes between recomputes, else 0. A
    // face without a node is taken as fixed whatever this says.
    std::span<const std::uint8_t> variable;
    // The emissivity of every fixed face, in [0, capture]; not read for the
    // variable faces.
    std::span<const double> emissivity;
    Index num_nodes = 0;
    // Internal index of the node that receives the space column, or -1.
    Index space_index = -1;
    // AccumConfig::sparse_threshold, compared on the intensive node value
    // GR_mn / min(sum A eps of m, sum A eps of n). 0 keeps every positive
    // coupling.
    double sparse_threshold = 0.0;
};

// A face whose emissivity changes between recomputes.
struct GebhartVariable {
    Index face = 0;
    // Node column; a variable face always has a node.
    Index column = 0;
    double area = 0.0;
    double capture = 0.0;
};

// An entry of a variable face's row of the paths: a node column (or a
// bucket column, at or above the number of node columns) and the factor;
// for a variable partner its position among the variable faces, else -1
// and the factor already holds the partner's emissivity share.
struct GebhartRowEntry {
    Index column = 0;
    Index partner = -1;
    double value = 0.0;
};

class CondensedGebhart {
  public:
    // Throws std::invalid_argument for sizes that do not match, a capture or
    // emissivity outside [0, 1], an emissivity above its face's capture, a
    // stored entry below the diagonal, more than 20000 reflecting faces or
    // radiating nodes, and when the system is not positive definite (energy
    // reflected for ever: a closed group of faces that reflect all they
    // receive).
    explicit CondensedGebhart(const GebhartInput& input);

    // The faces whose emissivity changes, in face order: the order of the
    // emissivities couplings() takes.
    [[nodiscard]] std::span<const Index> variable_faces() const noexcept {
        return _variable_faces;
    }
    // How many faces of fixed emissivity that reflect were eliminated at
    // construction.
    [[nodiscard]] Index eliminated_faces() const noexcept {
        return _eliminated;
    }

    // The node couplings for the emissivities of the variable faces, one
    // per entry of variable_faces(), each in [0, capture]. The intra-node
    // total counts every pair of faces of a node once and the coupling of a
    // face with itself half.
    [[nodiscard]] NodeCouplings couplings(
        std::span<const double> emissivity) const;

  private:
    void add_direct(Eigen::MatrixXd& gr, std::span<const double> a) const;
    void add_eliminated(Eigen::MatrixXd& gr, std::span<const double> a) const;
    void add_schur(Eigen::MatrixXd& gr, std::span<const double> a,
                   std::span<const double> b) const;
    [[nodiscard]] NodeCouplings to_nodes(const Eigen::MatrixXd& gr,
                                         std::span<const double> a) const;

    Index _num_nodes = 0;
    Index _space_index = -1;
    double _sparse_threshold = 0.0;
    // Node columns: the internal node index of each, ascending.
    std::vector<Index> _columns;
    // Sum of A eps over the fixed faces of each node column.
    std::vector<double> _fixed_emission;
    std::vector<Index> _variable_faces;
    std::vector<GebhartVariable> _variables;
    // Start of each variable face's entries in _row_entries.
    std::vector<std::size_t> _row_starts;
    std::vector<GebhartRowEntry> _row_entries;
    Index _eliminated = 0;
    // Node columns x (node columns + buckets): the couplings of the fixed
    // faces alone, direct and through the eliminated faces.
    Eigen::MatrixXd _fixed;
    // Variable faces x (node columns + buckets), and variable x variable:
    // what the eliminated faces add to the variable faces' rows.
    Eigen::MatrixXd _through;
    Eigen::MatrixXd _through_pairs;
    // The Schur system's constant parts: right-hand side and matrix.
    Eigen::MatrixXd _schur_rhs;
    Eigen::MatrixXd _schur_matrix;
};

}  // namespace pycanha::radiative::detail
