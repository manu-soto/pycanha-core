#include "gebhart_condensed.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <Eigen/SparseCore>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "retracer_network.hpp"

namespace pycanha::radiative::detail {

namespace {

using Triplet = Eigen::Triplet<double, SparseIndex>;

// An emissivity may exceed its face's capture by this much, as a face's
// properties may add up to 1 plus the same slack in the scene.
constexpr double capture_slack = 1e-6;
// Dense systems or node blocks above this size run to gigabytes: refused
// rather than left to exhaust the memory.
constexpr Index max_dense = 20'000;

enum class Role : std::uint8_t { OUT, FIXED, VARIABLE };

// How each face takes part, and where it sits in each block.
struct Faces {
    std::vector<Role> role;
    // Fixed faces: eps / capture and sqrt(capture - eps) / capture.
    std::vector<double> a;
    std::vector<double> b;
    // Node column, or -1.
    std::vector<Index> column;
    // Position among the eliminated (fixed, reflecting) faces, or -1.
    std::vector<Index> eliminated;
    // Position among the variable faces, or -1.
    std::vector<Index> variable;
    std::vector<Index> eliminated_faces;
    std::vector<Index> variable_faces;
};

void check_sizes(const GebhartInput& input) {
    if (input.paths == nullptr) {
        throw std::invalid_argument("CondensedGebhart: no paths");
    }
    const Index num_faces = input.paths->rows();
    const auto faces = static_cast<std::size_t>(num_faces);
    if (input.paths->cols() != num_faces + num_virtual_columns ||
        input.capture.size() != faces || input.area.size() != faces ||
        input.face_node.size() != faces || input.variable.size() != faces ||
        input.emissivity.size() != faces) {
        throw std::invalid_argument(
            "CondensedGebhart: the face data do not match the paths");
    }
    if (input.num_nodes < 0 || input.space_index >= input.num_nodes ||
        !(input.sparse_threshold >= 0.0)) {
        throw std::invalid_argument(
            "CondensedGebhart: bad node count, space index or threshold");
    }
}

// Throws for an emissivity outside [0, capture]; returns it clamped to the
// capture (it may exceed it by the slack).
double checked_emissivity(double emissivity, double capture) {
    if (!(emissivity >= 0.0) || !(emissivity <= capture + capture_slack)) {
        throw std::invalid_argument(
            "CondensedGebhart: an emissivity is outside [0, 1 - specular - "
            "transmissivity] of its face: " +
            std::to_string(emissivity));
    }
    return std::min(emissivity, capture);
}

// Share of the paths the face absorbs, and the root of the share it
// reflects diffusely, both over its capture.
std::pair<double, double> shares(double emissivity, double capture) {
    const double eps = checked_emissivity(emissivity, capture);
    return {eps / capture, std::sqrt(capture - eps) / capture};
}

void check_face(double capture, Index node, Index num_nodes) {
    if (!(capture >= 0.0) || !(capture <= 1.0)) {
        throw std::invalid_argument(
            "CondensedGebhart: a capture is outside [0, 1]");
    }
    if (node >= num_nodes) {
        throw std::invalid_argument(
            "CondensedGebhart: a face node is outside the model");
    }
}

// Each face's role, shares and positions; `columns` receives the internal
// index of every node with a face that takes part, ascending.
Faces classify(const GebhartInput& input, std::vector<Index>& columns) {
    const auto num_faces = static_cast<std::size_t>(input.paths->rows());
    Faces faces;
    faces.role.assign(num_faces, Role::OUT);
    faces.a.assign(num_faces, 0.0);
    faces.b.assign(num_faces, 0.0);
    faces.column.assign(num_faces, -1);
    faces.eliminated.assign(num_faces, -1);
    faces.variable.assign(num_faces, -1);
    std::vector<Index> node_column(static_cast<std::size_t>(input.num_nodes),
                                   -1);
    for (std::size_t face = 0; face < num_faces; ++face) {
        const double capture = input.capture[face];
        const Index node = input.face_node[face];
        check_face(capture, node, input.num_nodes);
        if (capture == 0.0) {
            continue;
        }
        if (node >= 0) {
            node_column[static_cast<std::size_t>(node)] = 0;
        }
        if (input.variable[face] != 0 && node >= 0) {
            faces.role[face] = Role::VARIABLE;
            faces.variable[face] =
                static_cast<Index>(faces.variable_faces.size());
            faces.variable_faces.push_back(static_cast<Index>(face));
            continue;
        }
        faces.role[face] = Role::FIXED;
        std::tie(faces.a[face], faces.b[face]) =
            shares(input.emissivity[face], capture);
        if (faces.b[face] > 0.0) {
            faces.eliminated[face] =
                static_cast<Index>(faces.eliminated_faces.size());
            faces.eliminated_faces.push_back(static_cast<Index>(face));
        }
    }
    // Node columns in ascending internal order.
    for (std::size_t node = 0; node < node_column.size(); ++node) {
        if (node_column[node] == 0) {
            node_column[node] = static_cast<Index>(columns.size());
            columns.push_back(static_cast<Index>(node));
        }
    }
    for (std::size_t face = 0; face < num_faces; ++face) {
        const Index node = input.face_node[face];
        if (faces.role[face] != Role::OUT && node >= 0) {
            faces.column[face] = node_column[static_cast<std::size_t>(node)];
        }
    }
    return faces;
}

// The paths with both triangles of the face columns, so that row i holds
// every partner of face i; the bucket columns as they are.
SparseMatrix mirrored(const SparseMatrix& paths) {
    const Index num_faces = paths.rows();
    std::vector<Triplet> triplets;
    triplets.reserve(2 * static_cast<std::size_t>(paths.nonZeros()));
    for (Index row = 0; row < paths.outerSize(); ++row) {
        for (SparseMatrix::InnerIterator it(paths, row); it; ++it) {
            const Index col = it.col();
            if (col < row) {
                throw std::invalid_argument(
                    "CondensedGebhart: the paths hold an entry below the "
                    "diagonal");
            }
            triplets.emplace_back(static_cast<SparseIndex>(row),
                                  static_cast<SparseIndex>(col), it.value());
            if (col != row && col < num_faces) {
                triplets.emplace_back(static_cast<SparseIndex>(col),
                                      static_cast<SparseIndex>(row),
                                      it.value());
            }
        }
    }
    SparseMatrix full(num_faces, paths.cols());
    full.setFromTriplets(triplets.begin(), triplets.end());
    return full;
}

// Adds `scale` times face's row of Y over its fixed partners (P_ij a_j at
// the node column of each fixed partner j with one) and the bucket columns
// (P_ib at num_columns + b) to row `row` of `out`.
void add_fixed_partners(const SparseMatrix& full, const Faces& faces,
                        Index face, Index num_columns, double scale,
                        Eigen::MatrixXd& out, Index row) {
    const Index num_faces = full.rows();
    for (SparseMatrix::InnerIterator it(full, face); it; ++it) {
        const Index col = it.col();
        if (col >= num_faces) {
            out(row, num_columns + (col - num_faces)) += scale * it.value();
            continue;
        }
        const auto partner = static_cast<std::size_t>(col);
        if (faces.role[partner] == Role::FIXED && faces.column[partner] >= 0) {
            out(row, faces.column[partner]) +=
                scale * it.value() * faces.a[partner];
        }
    }
}

// The values of `full` between two lists of faces.
// `col_position` holds every face's column in the block, or -1.
Eigen::MatrixXd block(const SparseMatrix& full, std::span<const Index> rows,
                      std::span<const Index> col_position, Index num_cols) {
    Eigen::MatrixXd out =
        Eigen::MatrixXd::Zero(static_cast<Index>(rows.size()), num_cols);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        for (SparseMatrix::InnerIterator it(full, rows[row]); it; ++it) {
            if (it.col() >= full.rows()) {
                continue;
            }
            const Index col = col_position[static_cast<std::size_t>(it.col())];
            if (col >= 0) {
                out(static_cast<Index>(row), col) = it.value();
            }
        }
    }
    return out;
}

// Lower Cholesky factor of `matrix`, in place; throws when it is not
// positive definite.
void factorize(Eigen::MatrixXd& matrix) {
    const Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>, Eigen::Lower> llt(matrix);
    if (llt.info() != Eigen::Success) {
        throw std::invalid_argument(
            "CondensedGebhart: the radiosity system is not positive definite "
            "(a closed group of faces that reflect all they receive?)");
    }
}

void solve_lower(const Eigen::MatrixXd& factor, Eigen::MatrixXd& rhs) {
    factor.triangularView<Eigen::Lower>().solveInPlace(rhs);
}

// What each fixed face emits, A a c = A eps, summed per node column.
std::vector<double> fixed_emission(const Faces& faces,
                                   const GebhartInput& input,
                                   std::size_t num_columns) {
    std::vector<double> emission(num_columns, 0.0);
    for (std::size_t face = 0; face < faces.role.size(); ++face) {
        if (faces.role[face] == Role::FIXED && faces.column[face] >= 0) {
            emission[static_cast<std::size_t>(faces.column[face])] +=
                input.area[face] * faces.a[face] * input.capture[face];
        }
    }
    return emission;
}

// The direct couplings of the fixed faces with each other and the buckets.
Eigen::MatrixXd fixed_direct(const SparseMatrix& full, const Faces& faces,
                             Index num_columns) {
    Eigen::MatrixXd direct =
        Eigen::MatrixXd::Zero(num_columns, num_columns + num_virtual_columns);
    for (std::size_t face = 0; face < faces.role.size(); ++face) {
        if (faces.role[face] == Role::FIXED && faces.column[face] >= 0) {
            add_fixed_partners(full, faces, static_cast<Index>(face),
                               num_columns, faces.a[face], direct,
                               faces.column[face]);
        }
    }
    return direct;
}

// The partners of a variable face that can take a coupling.
void add_row_entries(const SparseMatrix& full, const Faces& faces, Index face,
                     Index num_columns, std::vector<GebhartRowEntry>& entries) {
    const Index num_faces = full.rows();
    for (SparseMatrix::InnerIterator it(full, face); it; ++it) {
        const Index col = it.col();
        if (col >= num_faces) {
            entries.push_back({.column = num_columns + (col - num_faces),
                               .partner = -1,
                               .value = it.value()});
            continue;
        }
        const auto partner = static_cast<std::size_t>(col);
        if (faces.role[partner] == Role::VARIABLE) {
            entries.push_back({.column = faces.column[partner],
                               .partner = faces.variable[partner],
                               .value = it.value()});
        } else if (faces.role[partner] == Role::FIXED &&
                   faces.column[partner] >= 0) {
            entries.push_back({.column = faces.column[partner],
                               .partner = -1,
                               .value = it.value() * faces.a[partner]});
        }
    }
}

// The variable faces: their data, their partners and the right-hand side of
// the Schur system before the elimination.
struct VariableRows {
    std::vector<GebhartVariable> variables;
    std::vector<std::size_t> starts;
    std::vector<GebhartRowEntry> entries;
    Eigen::MatrixXd rhs;
};

VariableRows variable_rows(const SparseMatrix& full, const Faces& faces,
                           const GebhartInput& input, Index num_columns) {
    const std::size_t count = faces.variable_faces.size();
    VariableRows rows;
    rows.variables.resize(count);
    rows.starts.assign(count + 1, 0);
    rows.rhs = Eigen::MatrixXd::Zero(static_cast<Index>(count),
                                     num_columns + num_virtual_columns);
    for (std::size_t k = 0; k < count; ++k) {
        const Index face = faces.variable_faces[k];
        const auto f = static_cast<std::size_t>(face);
        rows.variables[k] = {.face = face,
                             .column = faces.column[f],
                             .area = input.area[f],
                             .capture = input.capture[f]};
        add_fixed_partners(full, faces, face, num_columns, 1.0, rows.rhs,
                           static_cast<Index>(k));
        add_row_entries(full, faces, face, num_columns, rows.entries);
        rows.starts[k + 1] = rows.entries.size();
    }
    return rows;
}

// What eliminating the fixed reflecting faces adds: to the fixed couplings
// (U0' U0), to the variable faces' right-hand side (H0 = B~' U0) and to
// their matrix (G = B~' B~), with M_ff = L L', U0 = L^-1 X_f0 and
// B~ = L^-1 B.
struct Elimination {
    Eigen::MatrixXd fixed;
    Eigen::MatrixXd through;
    Eigen::MatrixXd through_pairs;
};

Elimination eliminate(const SparseMatrix& full, const Faces& faces,
                      const GebhartInput& input, Index num_columns) {
    const auto count = static_cast<Index>(faces.eliminated_faces.size());
    const auto num_variable = static_cast<Index>(faces.variable_faces.size());
    // M_ff = diag(A) - diag(b) P_ff diag(b), its right-hand sides b_i y_i
    // and the coupling to the variable faces, B = diag(b) P_fv.
    Eigen::MatrixXd system =
        block(full, faces.eliminated_faces, faces.eliminated, count);
    Eigen::MatrixXd rhs =
        Eigen::MatrixXd::Zero(count, num_columns + num_virtual_columns);
    Eigen::MatrixXd coupling =
        block(full, faces.eliminated_faces, faces.variable, num_variable);
    for (Index k = 0; k < count; ++k) {
        const auto face = static_cast<std::size_t>(
            faces.eliminated_faces[static_cast<std::size_t>(k)]);
        const double bk = faces.b[face];
        add_fixed_partners(full, faces, static_cast<Index>(face), num_columns,
                           bk, rhs, k);
        system.row(k) *= -bk;
        system.col(k) *= bk;
        system(k, k) += input.area[face];
        coupling.row(k) *= bk;
    }
    factorize(system);
    solve_lower(system, rhs);
    solve_lower(system, coupling);
    Elimination result;
    result.fixed.noalias() = rhs.leftCols(num_columns).transpose() * rhs;
    result.through.noalias() = coupling.transpose() * rhs;
    result.through_pairs.noalias() = coupling.transpose() * coupling;
    return result;
}

}  // namespace

CondensedGebhart::CondensedGebhart(const GebhartInput& input)
    : _num_nodes(input.num_nodes),
      _space_index(input.space_index),
      _sparse_threshold(input.sparse_threshold) {
    check_sizes(input);
    const Faces faces = classify(input, _columns);
    const auto num_columns = static_cast<Index>(_columns.size());
    const auto num_eliminated =
        static_cast<Index>(faces.eliminated_faces.size());
    const auto num_variable = static_cast<Index>(faces.variable_faces.size());
    if (num_eliminated + num_variable > max_dense || num_columns > max_dense) {
        throw std::invalid_argument(
            "CondensedGebhart: too many reflecting faces or radiating nodes "
            "for the dense recompute (above 20000); trace instead");
    }
    _eliminated = num_eliminated;
    _variable_faces = faces.variable_faces;
    const SparseMatrix full = mirrored(*input.paths);
    _fixed_emission = fixed_emission(faces, input, _columns.size());
    _fixed = fixed_direct(full, faces, num_columns);
    VariableRows rows = variable_rows(full, faces, input, num_columns);
    _variables = std::move(rows.variables);
    _row_starts = std::move(rows.starts);
    _row_entries = std::move(rows.entries);
    _schur_rhs = std::move(rows.rhs);
    _schur_matrix =
        block(full, faces.variable_faces, faces.variable, num_variable);
    if (num_eliminated == 0) {
        return;
    }
    Elimination elimination = eliminate(full, faces, input, num_columns);
    _fixed += elimination.fixed;
    _schur_rhs += elimination.through;
    _schur_matrix += elimination.through_pairs;
    _through = std::move(elimination.through);
    _through_pairs = std::move(elimination.through_pairs);
}

void CondensedGebhart::add_direct(Eigen::MatrixXd& gr,
                                  std::span<const double> a) const {
    const auto num_columns = static_cast<Index>(_columns.size());
    for (std::size_t k = 0; k < _variables.size(); ++k) {
        const Index row = _variables[k].column;
        for (std::size_t entry = _row_starts[k]; entry < _row_starts[k + 1];
             ++entry) {
            const GebhartRowEntry& e = _row_entries[entry];
            if (e.partner >= 0) {
                gr(row, e.column) +=
                    a[k] * a[static_cast<std::size_t>(e.partner)] * e.value;
                continue;
            }
            const double value = a[k] * e.value;
            gr(row, e.column) += value;
            if (e.column < num_columns) {
                gr(e.column, row) += value;
            }
        }
    }
}

void CondensedGebhart::add_eliminated(Eigen::MatrixXd& gr,
                                      std::span<const double> a) const {
    const auto num_columns = static_cast<Index>(_columns.size());
    for (std::size_t k = 0; k < _variables.size(); ++k) {
        const Index row = _variables[k].column;
        const auto kk = static_cast<Index>(k);
        gr.row(row) += a[k] * _through.row(kk);
        gr.col(row).head(num_columns) +=
            a[k] * _through.row(kk).head(num_columns).transpose();
        for (std::size_t l = 0; l < _variables.size(); ++l) {
            gr(row, _variables[l].column) +=
                a[k] * a[l] * _through_pairs(kk, static_cast<Index>(l));
        }
    }
}

void CondensedGebhart::add_schur(Eigen::MatrixXd& gr, std::span<const double> a,
                                 std::span<const double> b) const {
    const auto num_variable = static_cast<Index>(_variables.size());
    if (num_variable == 0 ||
        std::ranges::none_of(b, [](double value) { return value > 0.0; })) {
        return;
    }
    const auto num_columns = static_cast<Index>(_columns.size());
    Eigen::MatrixXd rhs = _schur_rhs;
    for (Index l = 0; l < num_variable; ++l) {
        const auto ll = static_cast<std::size_t>(l);
        rhs.col(_variables[ll].column) += a[ll] * _schur_matrix.col(l);
    }
    Eigen::MatrixXd system(num_variable, num_variable);
    for (Index l = 0; l < num_variable; ++l) {
        const auto ll = static_cast<std::size_t>(l);
        rhs.row(l) *= b[ll];
        for (Index k = 0; k < num_variable; ++k) {
            system(k, l) =
                -b[static_cast<std::size_t>(k)] * _schur_matrix(k, l) * b[ll];
        }
        system(l, l) += _variables[ll].area;
    }
    factorize(system);
    solve_lower(system, rhs);
    // The node block is symmetric: only its lower triangle is added (half
    // the product), and to_nodes() reads only that triangle.
    const auto nodes = rhs.leftCols(num_columns);
    gr.leftCols(num_columns)
        .selfadjointView<Eigen::Lower>()
        .rankUpdate(nodes.transpose());
    gr.rightCols(num_virtual_columns).noalias() +=
        nodes.transpose() * rhs.rightCols(num_virtual_columns);
}

NodeCouplings CondensedGebhart::couplings(
    std::span<const double> emissivity) const {
    if (emissivity.size() != _variables.size()) {
        throw std::invalid_argument(
            "CondensedGebhart: one emissivity per variable face is needed");
    }
    std::vector<double> a(_variables.size());
    std::vector<double> b(_variables.size());
    for (std::size_t k = 0; k < _variables.size(); ++k) {
        std::tie(a[k], b[k]) = shares(emissivity[k], _variables[k].capture);
    }
    Eigen::MatrixXd gr = _fixed;
    add_direct(gr, a);
    if (_eliminated > 0) {
        add_eliminated(gr, a);
    }
    add_schur(gr, a, b);
    return to_nodes(gr, a);
}

NodeCouplings CondensedGebhart::to_nodes(const Eigen::MatrixXd& gr,
                                         std::span<const double> a) const {
    const auto num_columns = static_cast<Index>(_columns.size());
    std::vector<double> emission = _fixed_emission;
    for (std::size_t k = 0; k < _variables.size(); ++k) {
        emission[static_cast<std::size_t>(_variables[k].column)] +=
            _variables[k].area * a[k] * _variables[k].capture;
    }
    NodeCouplings result;
    SparseMatrix& couplings = result.couplings;
    couplings.resize(_num_nodes, _num_nodes);
    couplings.reserve(num_columns * (num_columns - 1) / 2);
    std::vector<Triplet> space;
    Index next = 0;
    for (Index row = 0; row < _num_nodes; ++row) {
        couplings.startVec(row);
        if (next >= num_columns ||
            _columns[static_cast<std::size_t>(next)] != row) {
            continue;
        }
        const Index m = next++;
        const double own = emission[static_cast<std::size_t>(m)];
        result.intra_node_total += 0.5 * gr(m, m);
        for (Index n = m + 1; n < num_columns; ++n) {
            // The lower triangle: add_schur() fills only that one.
            const double value = gr(n, m);
            const double smaller =
                std::min(own, emission[static_cast<std::size_t>(n)]);
            if (value > 0.0 && value > _sparse_threshold * smaller) {
                couplings.insertBack(
                    row, _columns[static_cast<std::size_t>(n)]) = value;
            }
        }
        const double to_space = gr(m, num_columns + space_column_offset);
        result.space_total += to_space;
        result.inactive_total += gr(m, num_columns + inactive_column_offset);
        result.lost_total += gr(m, num_columns + lost_column_offset);
        if (_space_index >= 0 && _space_index != row && to_space > 0.0) {
            space.emplace_back(
                static_cast<SparseIndex>(std::min(row, _space_index)),
                static_cast<SparseIndex>(std::max(row, _space_index)),
                to_space);
        }
    }
    couplings.finalize();
    if (!space.empty()) {
        SparseMatrix to_space(_num_nodes, _num_nodes);
        to_space.setFromTriplets(space.begin(), space.end());
        couplings += to_space;
    }
    couplings.makeCompressed();
    return result;
}

}  // namespace pycanha::radiative::detail
