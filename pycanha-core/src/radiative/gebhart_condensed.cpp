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
// The inverse form divides by the root b of the diffuse reflectance over the
// capture; below this, as for a face that has turned black, the form that
// only multiplies by b is taken.
constexpr double min_root = 1e-4;
// Columns per block of the triangular inverse and its product.
constexpr Index block_columns = 192;

enum class Role : std::uint8_t { OUT, FIXED, VARIABLE };

// How each face takes part, and where it sits in each block.
struct Faces {
    std::vector<Role> role;
    // Fixed faces: eps / capture and sqrt(capture - eps) / capture.
    std::vector<double> a;
    std::vector<double> b;
    // Variable faces: the node column. Fixed faces: the position of their
    // node among the constant columns, or -1 without a node.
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

// Numbers, in ascending internal order, the nodes marked 0 in `node_column`
// (a face that takes part) and, among them, those with a fixed face; gives
// each face its column: a variable face its node column, a fixed face its
// constant column.
void number_columns(const GebhartInput& input, std::vector<Index>& node_column,
                    std::vector<Index>& columns,
                    std::vector<Index>& constant_columns, Faces& faces) {
    for (std::size_t node = 0; node < node_column.size(); ++node) {
        if (node_column[node] == 0) {
            node_column[node] = static_cast<Index>(columns.size());
            columns.push_back(static_cast<Index>(node));
        }
    }
    std::vector<Index> constant(columns.size(), -1);
    for (std::size_t face = 0; face < faces.role.size(); ++face) {
        const Index node = input.face_node[face];
        if (faces.role[face] == Role::OUT || node < 0) {
            continue;
        }
        faces.column[face] = node_column[static_cast<std::size_t>(node)];
        if (faces.role[face] == Role::FIXED) {
            constant[static_cast<std::size_t>(faces.column[face])] = 0;
        }
    }
    for (std::size_t column = 0; column < constant.size(); ++column) {
        if (constant[column] == 0) {
            constant[column] = static_cast<Index>(constant_columns.size());
            constant_columns.push_back(static_cast<Index>(column));
        }
    }
    for (std::size_t face = 0; face < faces.role.size(); ++face) {
        if (faces.role[face] == Role::FIXED && faces.column[face] >= 0) {
            faces.column[face] =
                constant[static_cast<std::size_t>(faces.column[face])];
        }
    }
}

// Each face's role, shares and positions; `columns` receives the internal
// index of every node with a face that takes part, ascending, and
// `constant_columns` the positions in it of the nodes with a fixed face.
Faces classify(const GebhartInput& input, std::vector<Index>& columns,
               std::vector<Index>& constant_columns) {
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
    number_columns(input, node_column, columns, constant_columns, faces);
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
// the constant column of each fixed partner j with one) and the bucket
// columns (P_ib at num_constant + b) to row `row` of `out`.
void add_fixed_partners(const SparseMatrix& full, const Faces& faces,
                        Index face, Index num_constant, double scale,
                        // Written through operator().
                        // cppcheck-suppress constParameterReference
                        Eigen::MatrixXd& out, Index row) {
    const Index num_faces = full.rows();
    for (SparseMatrix::InnerIterator it(full, face); it; ++it) {
        const Index col = it.col();
        if (col >= num_faces) {
            out(row, num_constant + (col - num_faces)) += scale * it.value();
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

// Replaces the lower Cholesky factor in `matrix` by the lower triangle of
// the inverse of the factorized matrix. By blocks, each taking only the rows
// the triangular inverse has: 2/3 n^3 operations, nearly all in triangular
// solves and matrix products.
void invert_from_factor(Eigen::MatrixXd& matrix) {
    const Index size = matrix.rows();
    Eigen::MatrixXd inverse = Eigen::MatrixXd::Identity(size, size);
    for (Index first = 0; first < size; first += block_columns) {
        const Index rest = size - first;
        matrix.bottomRightCorner(rest, rest)
            .triangularView<Eigen::Lower>()
            .solveInPlace(inverse.block(first, first, rest,
                                        std::min(block_columns, rest)));
    }
    for (Index first = 0; first < size; first += block_columns) {
        const Index rest = size - first;
        const Index width = std::min(block_columns, rest);
        matrix.block(first, 0, width, first + width).noalias() =
            inverse.block(first, first, rest, width).transpose() *
            inverse.block(first, 0, rest, first + width);
    }
}

// What each fixed face emits, A a c = A eps, summed per constant column.
std::vector<double> fixed_emission(const Faces& faces,
                                   const GebhartInput& input,
                                   std::size_t num_constant) {
    std::vector<double> emission(num_constant, 0.0);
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
                             Index num_constant) {
    Eigen::MatrixXd direct =
        Eigen::MatrixXd::Zero(num_constant, num_constant + num_virtual_columns);
    for (std::size_t face = 0; face < faces.role.size(); ++face) {
        if (faces.role[face] == Role::FIXED && faces.column[face] >= 0) {
            add_fixed_partners(full, faces, static_cast<Index>(face),
                               num_constant, faces.a[face], direct,
                               faces.column[face]);
        }
    }
    return direct;
}

// What eliminating the fixed reflecting faces adds to the couplings of the
// fixed faces (U' U), to the rows of the variable faces (V' U) and to the
// matrix between them (V' V), with M_ff = L L', U = L^-1 X_f and
// V = L^-1 diag(b) P_fv.
struct Elimination {
    Eigen::MatrixXd fixed;
    Eigen::MatrixXd rows;
    Eigen::MatrixXd pairs;
};

Elimination eliminate(const SparseMatrix& full, const Faces& faces,
                      const GebhartInput& input, Index num_constant) {
    const auto count = static_cast<Index>(faces.eliminated_faces.size());
    const auto num_variable = static_cast<Index>(faces.variable_faces.size());
    // M_ff = diag(A) - diag(b) P_ff diag(b), its right-hand sides b_i y_i
    // and the coupling to the variable faces, diag(b) P_fv.
    Eigen::MatrixXd system =
        block(full, faces.eliminated_faces, faces.eliminated, count);
    Eigen::MatrixXd rhs =
        Eigen::MatrixXd::Zero(count, num_constant + num_virtual_columns);
    Eigen::MatrixXd coupling =
        block(full, faces.eliminated_faces, faces.variable, num_variable);
    for (Index k = 0; k < count; ++k) {
        const auto face = static_cast<std::size_t>(
            faces.eliminated_faces[static_cast<std::size_t>(k)]);
        const double bk = faces.b[face];
        add_fixed_partners(full, faces, static_cast<Index>(face), num_constant,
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
    result.fixed.noalias() = rhs.leftCols(num_constant).transpose() * rhs;
    result.rows.noalias() = coupling.transpose() * rhs;
    result.pairs.noalias() = coupling.transpose() * coupling;
    return result;
}

}  // namespace

CondensedGebhart::CondensedGebhart(const GebhartInput& input)
    : _num_nodes(input.num_nodes),
      _space_index(input.space_index),
      _sparse_threshold(input.sparse_threshold) {
    check_sizes(input);
    const Faces faces = classify(input, _columns, _constant_columns);
    const auto num_constant = static_cast<Index>(_constant_columns.size());
    const auto num_eliminated =
        static_cast<Index>(faces.eliminated_faces.size());
    const auto num_variable = static_cast<Index>(faces.variable_faces.size());
    if (num_eliminated + num_variable > max_dense ||
        std::cmp_greater(_columns.size(), max_dense)) {
        throw std::invalid_argument(
            "CondensedGebhart: too many reflecting faces or radiating nodes "
            "for the dense recompute (above 20000); trace instead");
    }
    _eliminated = num_eliminated;
    _variable_faces = faces.variable_faces;
    const SparseMatrix full = mirrored(*input.paths);
    _fixed_emission = fixed_emission(faces, input, _constant_columns.size());
    _fixed = fixed_direct(full, faces, num_constant);
    _rows =
        Eigen::MatrixXd::Zero(num_variable, num_constant + num_virtual_columns);
    std::vector<bool> owned(_columns.size(), false);
    for (std::size_t k = 0; k < _variable_faces.size(); ++k) {
        const Index face = _variable_faces[k];
        const auto f = static_cast<std::size_t>(face);
        _variables.push_back({.column = faces.column[f],
                              .area = input.area[f],
                              .capture = input.capture[f]});
        owned[static_cast<std::size_t>(faces.column[f])] = true;
        add_fixed_partners(full, faces, face, num_constant, 1.0, _rows,
                           static_cast<Index>(k));
    }
    _variable_columns = std::ranges::count(owned, true);
    _pairs = block(full, faces.variable_faces, faces.variable, num_variable);
    if (num_eliminated > 0) {
        const Elimination elimination =
            eliminate(full, faces, input, num_constant);
        _fixed += elimination.fixed;
        _rows += elimination.rows;
        _pairs += elimination.pairs;
    }
}

Eigen::MatrixXd CondensedGebhart::schur_factor(
    std::span<const double> b) const {
    const auto num_variable = static_cast<Index>(_variables.size());
    Eigen::MatrixXd system(num_variable, num_variable);
    for (Index l = 0; l < num_variable; ++l) {
        const auto ll = static_cast<std::size_t>(l);
        for (Index k = l; k < num_variable; ++k) {
            system(k, l) =
                -b[static_cast<std::size_t>(k)] * _pairs(k, l) * b[ll];
        }
        system(l, l) += _variables[ll].area;
    }
    factorize(system);
    return system;
}

// Written through operator().
// cppcheck-suppress constParameterReference
void CondensedGebhart::add_pair(Eigen::MatrixXd& gr, Index first, Index second,
                                double value) {
    gr(std::max(first, second), std::min(first, second)) +=
        first == second ? 2.0 * value : value;
}

// cppcheck-suppress constParameterReference
void CondensedGebhart::add_constant(Eigen::MatrixXd& gr,
                                    const Eigen::MatrixXd& constant) const {
    const auto num_constant = static_cast<Index>(_constant_columns.size());
    const auto num_columns = static_cast<Index>(_columns.size());
    for (Index n = 0; n < num_constant; ++n) {
        const Index column = _constant_columns[static_cast<std::size_t>(n)];
        for (Index m = n; m < num_constant; ++m) {
            gr(_constant_columns[static_cast<std::size_t>(m)], column) +=
                constant(m, n);
        }
    }
    for (Index bucket = 0; bucket < num_virtual_columns; ++bucket) {
        for (Index m = 0; m < num_constant; ++m) {
            gr(_constant_columns[static_cast<std::size_t>(m)],
               num_columns + bucket) += constant(m, num_constant + bucket);
        }
    }
}

void CondensedGebhart::add_variable(Eigen::MatrixXd& gr,
                                    std::span<const double> scale,
                                    const Eigen::MatrixXd& rows,
                                    const Eigen::MatrixXd& pairs) const {
    const auto num_constant = static_cast<Index>(_constant_columns.size());
    const auto num_columns = static_cast<Index>(_columns.size());
    const auto num_variable = static_cast<Index>(_variables.size());
    const auto at = [this](Index k) {
        return _variables[static_cast<std::size_t>(k)].column;
    };
    const auto scale_of = [scale](Index k) {
        return scale[static_cast<std::size_t>(k)];
    };
    for (Index n = 0; n < num_constant; ++n) {
        const Index column = _constant_columns[static_cast<std::size_t>(n)];
        for (Index k = 0; k < num_variable; ++k) {
            add_pair(gr, at(k), column, scale_of(k) * rows(k, n));
        }
    }
    for (Index bucket = 0; bucket < num_virtual_columns; ++bucket) {
        for (Index k = 0; k < num_variable; ++k) {
            gr(at(k), num_columns + bucket) +=
                scale_of(k) * rows(k, num_constant + bucket);
        }
    }
    for (Index l = 0; l < num_variable; ++l) {
        gr(at(l), at(l)) += scale_of(l) * scale_of(l) * pairs(l, l);
        for (Index k = l + 1; k < num_variable; ++k) {
            add_pair(gr, at(k), at(l), scale_of(k) * scale_of(l) * pairs(k, l));
        }
    }
}

void CondensedGebhart::add_by_solve(Eigen::MatrixXd& gr,
                                    std::span<const double> a,
                                    std::span<const double> b) const {
    add_constant(gr, _fixed);
    add_variable(gr, a, _rows, _pairs);
    const auto num_columns = static_cast<Index>(_columns.size());
    const auto num_constant = static_cast<Index>(_constant_columns.size());
    const auto num_variable = static_cast<Index>(_variables.size());
    // Z = diag(b) (C + G diag(a) S), at the node columns and the buckets.
    Eigen::MatrixXd rhs =
        Eigen::MatrixXd::Zero(num_variable, num_columns + num_virtual_columns);
    for (Index n = 0; n < num_constant; ++n) {
        rhs.col(_constant_columns[static_cast<std::size_t>(n)]) = _rows.col(n);
    }
    rhs.rightCols(num_virtual_columns) = _rows.rightCols(num_virtual_columns);
    for (std::size_t l = 0; l < _variables.size(); ++l) {
        rhs.col(_variables[l].column) +=
            a[l] * _pairs.col(static_cast<Index>(l));
    }
    rhs.array().colwise() *=
        Eigen::Map<const Eigen::ArrayXd>(b.data(), num_variable);
    const Eigen::MatrixXd factor = schur_factor(b);
    solve_lower(factor, rhs);
    const auto nodes = rhs.leftCols(num_columns);
    gr.leftCols(num_columns)
        .selfadjointView<Eigen::Lower>()
        .rankUpdate(nodes.transpose());
    gr.rightCols(num_virtual_columns).noalias() +=
        nodes.transpose() * rhs.rightCols(num_virtual_columns);
}

void CondensedGebhart::add_by_inverse(Eigen::MatrixXd& gr,
                                      std::span<const double> a,
                                      std::span<const double> b) const {
    const auto num_constant = static_cast<Index>(_constant_columns.size());
    Eigen::MatrixXd system = schur_factor(b);
    // N^-1 diag(b) C, by the two triangular solves around U = L^-1 diag(b) C.
    Eigen::MatrixXd rows =
        Eigen::Map<const Eigen::VectorXd>(b.data(), _rows.rows()).asDiagonal() *
        _rows;
    solve_lower(system, rows);
    Eigen::MatrixXd constant = _fixed;
    const auto nodes = rows.leftCols(num_constant);
    if (num_constant > 0) {
        constant.leftCols(num_constant)
            .selfadjointView<Eigen::Lower>()
            .rankUpdate(nodes.transpose());
        constant.rightCols(num_virtual_columns).noalias() +=
            nodes.transpose() * rows.rightCols(num_virtual_columns);
    }
    add_constant(gr, constant);
    system.triangularView<Eigen::Lower>().transpose().solveInPlace(rows);
    invert_from_factor(system);
    // The face's own term, A N^-1 A - A, over the scales below.
    std::vector<double> scale(_variables.size());
    for (std::size_t k = 0; k < _variables.size(); ++k) {
        const auto kk = static_cast<Index>(k);
        scale[k] = a[k] * _variables[k].area / b[k];
        system(kk, kk) -= 1.0 / _variables[k].area;
    }
    add_variable(gr, scale, rows, system);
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
    const auto num_columns = static_cast<Index>(_columns.size());
    Eigen::MatrixXd gr =
        Eigen::MatrixXd::Zero(num_columns, num_columns + num_virtual_columns);
    if (_variables.empty()) {
        add_constant(gr, _fixed);
    } else if (std::cmp_greater_equal(3 * _variable_columns,
                                      2 * _variables.size()) &&
               std::ranges::min(b) >= min_root) {
        add_by_inverse(gr, a, b);
    } else {
        add_by_solve(gr, a, b);
    }
    return to_nodes(gr, a);
}

NodeCouplings CondensedGebhart::to_nodes(const Eigen::MatrixXd& gr,
                                         std::span<const double> a) const {
    const auto num_columns = static_cast<Index>(_columns.size());
    std::vector<double> emission(_columns.size(), 0.0);
    for (std::size_t n = 0; n < _constant_columns.size(); ++n) {
        emission[static_cast<std::size_t>(_constant_columns[n])] =
            _fixed_emission[n];
    }
    for (std::size_t k = 0; k < _variables.size(); ++k) {
        emission[static_cast<std::size_t>(_variables[k].column)] +=
            _variables[k].area * a[k] * _variables[k].capture;
    }
    NodeCouplings result;
    SparseMatrix& matrix = result.couplings;
    matrix.resize(_num_nodes, _num_nodes);
    matrix.reserve(num_columns * (num_columns - 1) / 2);
    std::vector<Triplet> space;
    Index next = 0;
    for (Index row = 0; row < _num_nodes; ++row) {
        matrix.startVec(row);
        if (next >= num_columns ||
            _columns[static_cast<std::size_t>(next)] != row) {
            continue;
        }
        const Index m = next++;
        const double own = emission[static_cast<std::size_t>(m)];
        result.intra_node_total += 0.5 * gr(m, m);
        for (Index n = m + 1; n < num_columns; ++n) {
            // The lower triangle: the only one filled.
            const double value = gr(n, m);
            const double smaller =
                std::min(own, emission[static_cast<std::size_t>(n)]);
            if (value > 0.0 && value > _sparse_threshold * smaller) {
                matrix.insertBack(row, _columns[static_cast<std::size_t>(n)]) =
                    value;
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
    matrix.finalize();
    if (!space.empty()) {
        SparseMatrix to_space(_num_nodes, _num_nodes);
        to_space.setFromTriplets(space.begin(), space.end());
        matrix += to_space;
    }
    matrix.makeCompressed();
    return result;
}

}  // namespace pycanha::radiative::detail
