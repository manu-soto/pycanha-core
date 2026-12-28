#include "pycanha-core/tmm/onewaycouplings.hpp"

#include <Eigen/Sparse>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/couplings.hpp"
#include "pycanha-core/tmm/nodes.hpp"

namespace pycanha {

namespace {

using SparseRowMatrix = OneWayMatrices::SparseRowMatrix;

// One stored coupling placed in the solver matrices.
struct SolverEntry {
    Index row = 0;
    Index col = 0;
    const double* source = nullptr;
};

// Places the couplings of one block of one container: `col_offset` turns
// the block's columns into internal indices (its rows are diffusive nodes),
// and `from_lower` says which end is upstream. A coupling into a boundary
// node is left out.
void place_block(const SparseRowMatrix& block, Index col_offset,
                 bool from_lower, std::span<const NodeNum> numbers,
                 Index diff_count, std::vector<SolverEntry>& domain,
                 std::vector<SolverEntry>& boundary) {
    for (Index row = 0; row < block.outerSize(); ++row) {
        for (SparseRowMatrix::InnerIterator it(block, row); it; ++it) {
            const Index col = it.col() + col_offset;
            const bool row_lower =
                numbers[to_sizet(row)] < numbers[to_sizet(col)];
            const Index upstream = row_lower == from_lower ? row : col;
            const Index downstream = row_lower == from_lower ? col : row;
            if (downstream >= diff_count) {
                continue;
            }
            const double* source = &it.value();
            if (upstream < diff_count) {
                domain.push_back(
                    {.row = downstream, .col = upstream, .source = source});
            } else {
                boundary.push_back({.row = downstream,
                                    .col = upstream - diff_count,
                                    .source = source});
            }
        }
    }
}

// A compressed matrix with the entries' pattern and current values, and
// their sources in the order of its value array. No two entries share a
// position: a pair of nodes is stored once in each container, and the
// direction picks the container.
void build_matrix(std::vector<SolverEntry>& entries, Index rows, Index cols,
                  SparseRowMatrix& matrix,
                  std::vector<const double*>& sources) {
    std::ranges::sort(entries, [](const SolverEntry& lhs,
                                  const SolverEntry& rhs) {
        return lhs.row < rhs.row || (lhs.row == rhs.row && lhs.col < rhs.col);
    });
    using StorageIndex = SparseRowMatrix::StorageIndex;
    std::vector<Eigen::Triplet<double, StorageIndex>> triplets;
    triplets.reserve(entries.size());
    sources.clear();
    sources.reserve(entries.size());
    for (const SolverEntry& entry : entries) {
        triplets.emplace_back(static_cast<StorageIndex>(entry.row),
                              static_cast<StorageIndex>(entry.col),
                              *entry.source);
        sources.push_back(entry.source);
    }
    matrix.resize(rows, cols);
    matrix.setFromTriplets(triplets.begin(), triplets.end());
    matrix.makeCompressed();
}

void merge_reports(BulkReport& total, const BulkReport& part) {
    total.accepted += part.accepted;
    total.merged += part.merged;
    for (const auto& rejection : part.first_rejections) {
        if (total.first_rejections.size() <
            BulkReport::max_reported_rejections) {
            total.first_rejections.push_back(rejection);
        }
    }
    total.rejected += part.rejected;
}

}  // namespace

void OneWayMatrices::refresh() noexcept {
    // The sources are in the order of the value arrays (solver_matrices()).
    const auto read = [](const double* source) { return *source; };
    std::ranges::transform(_domain_sources, domain.valuePtr(), read);
    std::ranges::transform(_boundary_sources, boundary.valuePtr(), read);
}

OneWayCouplings::OneWayCouplings(std::shared_ptr<Nodes> nodes) noexcept
    : _nodes(nodes), _from_lower(nodes), _from_higher(std::move(nodes)) {}

void OneWayCouplings::add_coupling(Index upstream, Index downstream,
                                   double value) {
    container(upstream, downstream)
        .add_ovw_coupling(upstream, downstream, value);
}

void OneWayCouplings::add_sum_coupling(Index upstream, Index downstream,
                                       double value) {
    container(upstream, downstream)
        .add_sum_coupling(upstream, downstream, value);
}

void OneWayCouplings::set_coupling_value(Index upstream, Index downstream,
                                         double value) {
    if (container(upstream, downstream).coupling_exists(upstream, downstream)) {
        container(upstream, downstream)
            .set_coupling_value(upstream, downstream, value);
    }
}

double OneWayCouplings::get_coupling_value(Index upstream, Index downstream) {
    return container(upstream, downstream)
        .get_coupling_value(upstream, downstream);
}

double* OneWayCouplings::get_coupling_value_ref(Index upstream,
                                                Index downstream) {
    return container(upstream, downstream)
        .get_coupling_value_ref(upstream, downstream);
}

bool OneWayCouplings::coupling_exists(Index upstream, Index downstream) {
    return container(upstream, downstream)
        .coupling_exists(upstream, downstream);
}

BulkReport OneWayCouplings::add_couplings(std::span<const NodeNum> upstream,
                                          std::span<const NodeNum> downstream,
                                          std::span<const double> values,
                                          CouplingMerge merge) {
    if (upstream.size() != values.size() ||
        downstream.size() != values.size()) {
        // The container reports the length mismatch.
        return _from_lower.add_couplings(upstream, downstream, values, merge);
    }
    // Split by container, keeping the call order within each: a pair always
    // goes to the same one, so the merge sees its entries in order.
    std::vector<NodeNum> lower_up;
    std::vector<NodeNum> lower_down;
    std::vector<double> lower_values;
    std::vector<NodeNum> higher_up;
    std::vector<NodeNum> higher_down;
    std::vector<double> higher_values;
    for (std::size_t k = 0; k < values.size(); ++k) {
        const bool lower = upstream[k] < downstream[k];
        (lower ? lower_up : higher_up).push_back(upstream[k]);
        (lower ? lower_down : higher_down).push_back(downstream[k]);
        (lower ? lower_values : higher_values).push_back(values[k]);
    }
    BulkReport report;
    if (!lower_values.empty()) {
        merge_reports(report, _from_lower.add_couplings(lower_up, lower_down,
                                                        lower_values, merge));
    }
    if (!higher_values.empty()) {
        merge_reports(report, _from_higher.add_couplings(higher_up, higher_down,
                                                         higher_values, merge));
    }
    return report;
}

OneWayCouplings::CouplingArrays OneWayCouplings::to_arrays() {
    CouplingArrays arrays;
    for (const bool from_lower : {true, false}) {
        const Couplings::CouplingArrays stored =
            (from_lower ? _from_lower : _from_higher).to_arrays();
        for (std::size_t k = 0; k < stored.values.size(); ++k) {
            const NodeNum lower = std::min(stored.node_1[k], stored.node_2[k]);
            const NodeNum higher = std::max(stored.node_1[k], stored.node_2[k]);
            arrays.upstream.push_back(from_lower ? lower : higher);
            arrays.downstream.push_back(from_lower ? higher : lower);
            arrays.values.push_back(stored.values[k]);
        }
    }
    return arrays;
}

Index OneWayCouplings::get_num_couplings() const {
    return _from_lower.get_coupling_matrices().get_num_total_couplings() +
           _from_higher.get_coupling_matrices().get_num_total_couplings();
}

Index OneWayCouplings::get_num_diffusive_couplings() const {
    Index count = 0;
    for (const Couplings* stored : {&_from_lower, &_from_higher}) {
        const CouplingMatrices& matrices = stored->get_coupling_matrices();
        count += matrices.get_num_diff_diff_couplings() +
                 matrices.get_num_diff_bound_couplings();
    }
    return count;
}

std::uint64_t OneWayCouplings::structure_version() const noexcept {
    // Both only grow, so their sum changes whenever one of them does.
    return _from_lower.get_coupling_matrices().structure_version() +
           _from_higher.get_coupling_matrices().structure_version();
}

void OneWayCouplings::compress() {
    _from_lower.get_coupling_matrices().compress();
    _from_higher.get_coupling_matrices().compress();
}

OneWayMatrices OneWayCouplings::solver_matrices() {
    compress();
    const std::vector<NodeNum> numbers = _nodes->node_numbers();
    const Index diff_count = _nodes->get_num_diff_nodes();
    const Index bound_count = _nodes->get_num_bound_nodes();
    std::vector<SolverEntry> domain;
    std::vector<SolverEntry> boundary;
    for (const bool from_lower : {true, false}) {
        const CouplingMatrices& stored =
            (from_lower ? _from_lower : _from_higher).get_coupling_matrices();
        place_block(stored.sparse_dd(), 0, from_lower, numbers, diff_count,
                    domain, boundary);
        place_block(stored.sparse_db(), diff_count, from_lower, numbers,
                    diff_count, domain, boundary);
    }
    OneWayMatrices matrices;
    build_matrix(domain, diff_count, diff_count, matrices.domain,
                 matrices._domain_sources);
    build_matrix(boundary, diff_count, bound_count, matrices.boundary,
                 matrices._boundary_sources);
    return matrices;
}

}  // namespace pycanha
