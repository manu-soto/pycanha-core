#include "pycanha-core/solvers/network_audit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"

namespace pycanha::solvers {

namespace {

using RowMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;
using detail::AuditEdges;

// Union by size with path halving: the groups of a few million nodes in
// one pass over the couplings.
class DisjointSets {
  public:
    explicit DisjointSets(Index count)
        : _parent(to_sizet(count)), _size(to_sizet(count), 1) {
        std::ranges::iota(_parent, Index{0});
    }

    [[nodiscard]] Index find(Index item) {
        while (_parent[to_sizet(item)] != item) {
            const Index grandparent =
                _parent[to_sizet(_parent[to_sizet(item)])];
            _parent[to_sizet(item)] = grandparent;
            item = grandparent;
        }
        return item;
    }

    void unite(Index first, Index second) {
        first = find(first);
        second = find(second);
        if (first == second) {
            return;
        }
        if (_size[to_sizet(first)] < _size[to_sizet(second)]) {
            std::swap(first, second);
        }
        _parent[to_sizet(second)] = first;
        _size[to_sizet(first)] += _size[to_sizet(second)];
    }

  private:
    std::vector<Index> _parent;
    std::vector<Index> _size;
};

[[nodiscard]] AuditNode audit_node(const Nodes& nodes, Index index) {
    AuditNode named;
    if (const auto found = nodes.get_node_num_sm_from_idx(index)) {
        named.node = found->first;
        named.submodel = found->second;
    }
    named.label = nodes.node_label_from_idx(index);
    return named;
}

[[nodiscard]] std::size_t kind_index(CouplingKind kind) noexcept {
    return static_cast<std::size_t>(kind);
}

constexpr std::size_t kind_count = 3;

// One value per diffusive node from a sparse node attribute (area,
// emissivity).
[[nodiscard]] std::vector<double> diffusive_values(
    const Eigen::SparseVector<double>& attribute, Index nd) {
    std::vector<double> values(to_sizet(nd), 0.0);
    for (Eigen::SparseVector<double>::InnerIterator it(attribute); it; ++it) {
        if (it.index() < nd) {
            values[to_sizet(it.index())] = it.value();
        }
    }
    return values;
}

[[nodiscard]] std::string describe_coupling(const AuditCoupling& coupling) {
    return std::format("{} {}-{} = {:.6g}", to_string(coupling.kind),
                       coupling.first.label, coupling.second.label,
                       coupling.value);
}

[[nodiscard]] std::string describe_couplings(
    const std::vector<AuditCoupling>& couplings, std::int64_t count) {
    std::string text;
    for (const auto& coupling : couplings) {
        if (!text.empty()) {
            text += ", ";
        }
        text += describe_coupling(coupling);
    }
    if (std::cmp_greater(count, couplings.size())) {
        text += ", ...";
    }
    return text;
}

[[nodiscard]] std::string describe_nodes(const std::vector<AuditNode>& nodes,
                                         std::int64_t count) {
    std::string text;
    for (const auto& node : nodes) {
        if (!text.empty()) {
            text += ", ";
        }
        text += node.label;
    }
    if (std::cmp_greater(count, nodes.size())) {
        text += ", ...";
    }
    return text;
}

[[nodiscard]] std::string plural(std::int64_t count, std::string_view one,
                                 std::string_view many) {
    return std::format("{} {}", count, count == 1 ? one : many);
}

// The pass over the stored couplings: the groups, the boundary links, the
// rows that hold a coupling, the radiative row sums and the values.
class Auditor {
  public:
    Auditor(const Nodes& nodes, Index nd, AuditEdges edges, NetworkAudit& audit)
        : _nodes(&nodes),
          _nd(nd),
          _edges(edges),
          _audit(&audit),
          _sets(nd),
          _anchored(to_sizet(nd), 0),
          _coupled(to_sizet(nd), 0),
          _radiative_sum(to_sizet(nd), 0.0) {}

    // Diffusive x diffusive, the upper triangle (a lower entry is read the
    // same way).
    void read_domain(const RowMatrix* matrix, CouplingKind kind) {
        if (matrix == nullptr) {
            return;
        }
        for (Index row = 0; row < matrix->outerSize(); ++row) {
            for (RowMatrix::InnerIterator it(*matrix, row); it; ++it) {
                const Index column = it.col();
                if (column == row || column >= _nd) {
                    continue;
                }
                read_value(kind, row, column, it.value());
                if (kind == CouplingKind::RADIATIVE) {
                    _radiative_sum[to_sizet(row)] += it.value();
                    _radiative_sum[to_sizet(column)] += it.value();
                }
                if (joins(it.value())) {
                    _sets.unite(row, column);
                    _coupled[to_sizet(row)] = 1;
                    _coupled[to_sizet(column)] = 1;
                }
            }
        }
    }

    // Diffusive x boundary: column b is the node at internal index nd + b.
    void read_boundary(const RowMatrix* matrix, CouplingKind kind) {
        if (matrix == nullptr) {
            return;
        }
        for (Index row = 0; row < matrix->outerSize(); ++row) {
            for (RowMatrix::InnerIterator it(*matrix, row); it; ++it) {
                read_value(kind, row, _nd + it.col(), it.value());
                if (kind == CouplingKind::RADIATIVE) {
                    _radiative_sum[to_sizet(row)] += it.value();
                }
                if (joins(it.value())) {
                    _anchored[to_sizet(row)] = 1;
                    _coupled[to_sizet(row)] = 1;
                }
            }
        }
    }

    // Row = downstream node: the coupling enters its balance only.
    void read_one_way(const OneWayMatrices* one_way) {
        if (one_way == nullptr) {
            return;
        }
        const auto& domain = one_way->domain;
        for (Index row = 0; row < domain.outerSize(); ++row) {
            for (RowMatrix::InnerIterator it(domain, row); it; ++it) {
                read_value(CouplingKind::ONE_WAY, row, it.col(), it.value());
                if (joins(it.value()) && it.col() != row) {
                    _sets.unite(row, it.col());
                    _coupled[to_sizet(row)] = 1;
                }
            }
        }
        const auto& boundary = one_way->boundary;
        for (Index row = 0; row < boundary.outerSize(); ++row) {
            for (RowMatrix::InnerIterator it(boundary, row); it; ++it) {
                read_value(CouplingKind::ONE_WAY, row, _nd + it.col(),
                           it.value());
                if (joins(it.value())) {
                    _anchored[to_sizet(row)] = 1;
                    _coupled[to_sizet(row)] = 1;
                }
            }
        }
    }

    // A second pass, against the medians of the first one's samples.
    void read_large(const RowMatrix* matrix, CouplingKind kind,
                    Index column_offset) {
        const double median = _medians.at(kind_index(kind));
        if (matrix == nullptr || !(median > 0.0)) {
            return;
        }
        const double limit = NetworkAudit::large_ratio * median;
        for (Index row = 0; row < matrix->outerSize(); ++row) {
            for (RowMatrix::InnerIterator it(*matrix, row); it; ++it) {
                // The diagonal of a diffusive block is no coupling.
                const bool diagonal = column_offset == 0 && it.col() == row;
                if (!diagonal && std::abs(it.value()) > limit) {
                    ++_audit->large_couplings;
                    list(_audit->large,
                         AuditCoupling{.kind = kind,
                                       .first = audit_node(*_nodes, row),
                                       .second = audit_node(
                                           *_nodes, column_offset + it.col()),
                                       .value = it.value()});
                }
            }
        }
    }

    // Sampling stride per kind for the medians, from the stored counts.
    void set_strides(std::int64_t conductive, std::int64_t radiative) {
        const auto stride = [](std::int64_t count) {
            const auto wanted =
                static_cast<std::int64_t>(NetworkAudit::median_sample);
            return std::max<std::int64_t>(1, (count + wanted - 1) / wanted);
        };
        _strides.at(kind_index(CouplingKind::CONDUCTIVE)) = stride(conductive);
        _strides.at(kind_index(CouplingKind::RADIATIVE)) = stride(radiative);
    }

    void compute_medians() {
        for (std::size_t kind = 0; kind < kind_count; ++kind) {
            auto& values = _samples.at(kind);
            if (values.empty()) {
                continue;
            }
            const auto middle =
                values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
            std::nth_element(values.begin(), middle, values.end());
            _medians.at(kind) = *middle;
        }
    }

    void finish(std::span<const double> capacity) {
        find_floating(capacity);
        find_uncoupled(capacity);
        find_radiative_excess();
    }

  private:
    [[nodiscard]] bool joins(double value) const noexcept {
        return _edges == AuditEdges::PATTERN || value != 0.0;
    }

    template <typename Item>
    static void list(std::vector<Item>& items, Item item) {
        if (items.size() < NetworkAudit::max_listed) {
            items.push_back(std::move(item));
        }
    }

    void read_value(CouplingKind kind, Index first, Index second,
                    double value) {
        ++_audit->couplings;
        if (!std::isfinite(value)) {
            ++_audit->nonfinite_couplings;
            list(_audit->nonfinite, make_coupling(kind, first, second, value));
            return;
        }
        if (value < 0.0) {
            ++_audit->negative_couplings;
            list(_audit->negative, make_coupling(kind, first, second, value));
        } else if (value == 0.0) {
            ++_audit->zero_couplings;
            return;
        }
        sample(kind, value);
    }

    void sample(CouplingKind kind, double value) {
        const std::size_t index = kind_index(kind);
        if (kind == CouplingKind::ONE_WAY) {
            return;
        }
        if (_seen.at(index) % _strides.at(index) == 0) {
            _samples.at(index).push_back(std::abs(value));
        }
        ++_seen.at(index);
    }

    [[nodiscard]] AuditCoupling make_coupling(CouplingKind kind, Index first,
                                              Index second,
                                              double value) const {
        return {.kind = kind,
                .first = audit_node(*_nodes, first),
                .second = audit_node(*_nodes, second),
                .value = value};
    }

    // Per group root: its size, a boundary link, a capacity, and whether it
    // is one node that is also uncoupled (reported as uncoupled alone).
    void find_floating(std::span<const double> capacity) {
        const std::size_t count = to_sizet(_nd);
        std::vector<Index> size(count, 0);
        std::vector<char> anchored(count, 0);
        std::vector<char> has_capacity(count, 0);
        std::vector<Index> root_of(count, 0);
        for (Index node = 0; node < _nd; ++node) {
            const auto root = to_sizet(_sets.find(node));
            root_of[to_sizet(node)] = static_cast<Index>(root);
            ++size[root];
            if (_anchored[to_sizet(node)] != 0) {
                anchored[root] = 1;
            }
            if (capacity[to_sizet(node)] > 0.0) {
                has_capacity[root] = 1;
            }
        }
        // The group of each floating root, in order of its first node.
        std::vector<Index> group_of(count, -1);
        for (Index node = 0; node < _nd; ++node) {
            const auto root = to_sizet(root_of[to_sizet(node)]);
            const bool lone_uncoupled =
                size[root] == 1 && _coupled[to_sizet(node)] == 0;
            if (anchored[root] != 0 || lone_uncoupled || group_of[root] >= 0) {
                continue;
            }
            group_of[root] = _audit->floating_groups;
            ++_audit->floating_groups;
            if (has_capacity[root] == 0) {
                ++_audit->floating_groups_without_capacity;
            }
            list(_audit->floating,
                 FloatingGroup{.size = size[root],
                               .has_capacity = has_capacity[root] != 0,
                               .nodes = {}});
        }
        for (Index node = 0; node < _nd; ++node) {
            const Index group = group_of[to_sizet(root_of[to_sizet(node)])];
            if (group < 0 ||
                std::cmp_greater_equal(group, _audit->floating.size())) {
                continue;
            }
            list(_audit->floating[to_sizet(group)].nodes,
                 audit_node(*_nodes, node));
        }
    }

    void find_uncoupled(std::span<const double> capacity) {
        for (Index node = 0; node < _nd; ++node) {
            if (_coupled[to_sizet(node)] != 0) {
                continue;
            }
            ++_audit->uncoupled_nodes;
            list(_audit->uncoupled, audit_node(*_nodes, node));
            if (!(capacity[to_sizet(node)] > 0.0)) {
                ++_audit->uncoupled_nodes_without_capacity;
                list(_audit->uncoupled_without_capacity,
                     audit_node(*_nodes, node));
            }
        }
    }

    void find_radiative_excess() {
        const std::vector<double> area =
            diffusive_values(_nodes->a_vector, _nd);
        const std::vector<double> emissivity =
            diffusive_values(_nodes->eps_vector, _nd);
        for (Index node = 0; node < _nd; ++node) {
            const auto at = to_sizet(node);
            const double emissive_area = area[at] * emissivity[at];
            const double bound =
                2.0 * emissive_area * (1.0 + NetworkAudit::closure_tolerance);
            if (!(emissive_area > 0.0) || !(_radiative_sum[at] > bound)) {
                continue;
            }
            ++_audit->radiative_excess_nodes;
            list(_audit->radiative_excess,
                 RadiativeExcess{.node = audit_node(*_nodes, node),
                                 .couplings = _radiative_sum[at],
                                 .emissive_area = emissive_area});
        }
    }

    const Nodes* _nodes;
    Index _nd;
    AuditEdges _edges;
    NetworkAudit* _audit;
    DisjointSets _sets;
    std::vector<char> _anchored;
    std::vector<char> _coupled;
    std::vector<double> _radiative_sum;
    std::array<std::vector<double>, kind_count> _samples{};
    std::array<std::int64_t, kind_count> _strides{1, 1, 1};
    std::array<std::int64_t, kind_count> _seen{};
    std::array<double, kind_count> _medians{};
};

[[nodiscard]] std::int64_t stored(const RowMatrix* matrix) {
    return matrix == nullptr ? 0
                             : static_cast<std::int64_t>(matrix->nonZeros());
}

}  // namespace

std::string_view to_string(CouplingKind kind) noexcept {
    switch (kind) {
        case CouplingKind::CONDUCTIVE:
            return "GL";
        case CouplingKind::RADIATIVE:
            return "GR";
        case CouplingKind::ONE_WAY:
            return "GF";
    }
    return "?";
}

bool NetworkAudit::clean() const noexcept {
    return floating_groups == 0 && uncoupled_nodes == 0 &&
           negative_couplings == 0 && nonfinite_couplings == 0 &&
           large_couplings == 0 && radiative_excess_nodes == 0;
}

std::string NetworkAudit::describe_floating(bool without_capacity) const {
    std::string text;
    std::size_t number = 0;
    for (const auto& group : floating) {
        ++number;
        if (without_capacity && group.has_capacity) {
            continue;
        }
        if (!text.empty()) {
            text += "; ";
        }
        text += std::format("group {} ({}): {}", number,
                            plural(group.size, "node", "nodes"),
                            describe_nodes(group.nodes, group.size));
    }
    const std::int64_t shown =
        without_capacity ? floating_groups_without_capacity : floating_groups;
    std::int64_t listed = 0;
    for (const auto& group : floating) {
        if (!without_capacity || !group.has_capacity) {
            ++listed;
        }
    }
    if (shown > listed) {
        text += "; ...";
    }
    return text;
}

std::string NetworkAudit::singular_cause(bool steady) const {
    std::string cause;
    if (const std::string groups = describe_floating(!steady);
        !groups.empty()) {
        cause = std::format(
            "diffusive nodes with no coupling to a boundary "
            "node{}: {}",
            steady ? "" : " and no capacity", groups);
    }
    const std::int64_t empty_rows =
        steady ? uncoupled_nodes : uncoupled_nodes_without_capacity;
    if (empty_rows > 0) {
        if (!cause.empty()) {
            cause += "; ";
        }
        cause += std::format(
            "{} with no coupling into {}{}: {}",
            plural(empty_rows, "diffusive node", "diffusive nodes"),
            empty_rows == 1 ? "it" : "them", steady ? "" : " and no capacity",
            describe_nodes(steady ? uncoupled : uncoupled_without_capacity,
                           empty_rows));
    }
    return cause;
}

namespace {

void add_floating_warning(const NetworkAudit& audit, bool steady,
                          std::vector<std::string>& out) {
    if (steady && audit.floating_groups > 0) {
        out.push_back(std::format(
            "{} no coupling to a boundary node, so the steady state has no "
            "unique solution: {}",
            plural(audit.floating_groups, "group of diffusive nodes has",
                   "groups of diffusive nodes have"),
            audit.describe_floating(/*without_capacity=*/false)));
        return;
    }
    if (!steady && audit.floating_groups_without_capacity > 0) {
        out.push_back(std::format(
            "{} no coupling to a boundary node: only capacity_delta holds "
            "their temperatures, and without it the matrix is singular: {}",
            plural(audit.floating_groups_without_capacity,
                   "group of diffusive nodes without capacity has",
                   "groups of diffusive nodes without capacity have"),
            audit.describe_floating(/*without_capacity=*/true)));
    }
}

void add_uncoupled_warning(const NetworkAudit& audit, bool steady,
                           std::vector<std::string>& out) {
    const std::int64_t count = audit.uncoupled_nodes;
    if (count == 0) {
        return;
    }
    std::string consequence;
    if (steady) {
        consequence = ", so the steady state has no unique solution";
    } else if (audit.uncoupled_nodes_without_capacity > 0) {
        consequence = std::format(
            "; {} no capacity either: only capacity_delta holds the "
            "temperature, and without it the matrix is singular",
            plural(audit.uncoupled_nodes_without_capacity, "has", "have"));
    } else if (count == 1) {
        consequence = ": its temperature follows its own loads alone";
    } else {
        consequence = ": their temperatures follow their own loads alone";
    }
    out.push_back(
        std::format("{}{}: {}",
                    plural(count, "diffusive node has no coupling into it",
                           "diffusive nodes have no coupling into them"),
                    consequence, describe_nodes(audit.uncoupled, count)));
}

void add_value_warnings(const NetworkAudit& audit,
                        std::vector<std::string>& out) {
    if (audit.nonfinite_couplings > 0) {
        out.push_back(std::format(
            "{} not finite: {}",
            plural(audit.nonfinite_couplings, "coupling is", "couplings are"),
            describe_couplings(audit.nonfinite, audit.nonfinite_couplings)));
    }
    if (audit.negative_couplings > 0) {
        out.push_back(std::format(
            "{}: {}",
            plural(audit.negative_couplings, "negative coupling",
                   "negative couplings"),
            describe_couplings(audit.negative, audit.negative_couplings)));
    }
    if (audit.large_couplings > 0) {
        out.push_back(std::format(
            "{} more than {:.0e} times the median of their kind, which leaves "
            "the matrix badly conditioned: {}",
            plural(audit.large_couplings, "coupling is", "couplings are"),
            NetworkAudit::large_ratio,
            describe_couplings(audit.large, audit.large_couplings)));
    }
}

void add_excess_warning(const NetworkAudit& audit,
                        std::vector<std::string>& out) {
    if (audit.radiative_excess_nodes == 0) {
        return;
    }
    std::string listed;
    for (const auto& excess : audit.radiative_excess) {
        if (!listed.empty()) {
            listed += ", ";
        }
        listed += std::format("{} ({:.6g} m^2 against 2 x {:.6g} m^2)",
                              excess.node.label, excess.couplings,
                              excess.emissive_area);
    }
    if (std::cmp_greater(audit.radiative_excess_nodes,
                         audit.radiative_excess.size())) {
        listed += ", ...";
    }
    out.push_back(std::format(
        "{} radiative couplings that add up to more than twice the node's "
        "area times its emissivity, more than both faces can emit: {}",
        plural(audit.radiative_excess_nodes, "node has", "nodes have"),
        listed));
}

}  // namespace

std::vector<std::string> NetworkAudit::warnings(bool steady) const {
    std::vector<std::string> out;
    add_floating_warning(*this, steady, out);
    add_uncoupled_warning(*this, steady, out);
    add_value_warnings(*this, out);
    add_excess_warning(*this, out);
    return out;
}

namespace detail {

NetworkAudit audit_network(const AuditMatrices& matrices, const Nodes& nodes,
                           std::span<const double> capacity, AuditEdges edges) {
    NetworkAudit audit;
    const auto nd = static_cast<Index>(capacity.size());
    if (nd == 0) {
        return audit;
    }
    Auditor auditor(nodes, nd, edges, audit);
    auditor.set_strides(
        stored(matrices.conductive) + stored(matrices.conductive_boundary),
        stored(matrices.radiative) + stored(matrices.radiative_boundary));
    auditor.read_domain(matrices.conductive, CouplingKind::CONDUCTIVE);
    auditor.read_boundary(matrices.conductive_boundary,
                          CouplingKind::CONDUCTIVE);
    auditor.read_domain(matrices.radiative, CouplingKind::RADIATIVE);
    auditor.read_boundary(matrices.radiative_boundary, CouplingKind::RADIATIVE);
    auditor.read_one_way(matrices.one_way);
    auditor.compute_medians();
    auditor.read_large(matrices.conductive, CouplingKind::CONDUCTIVE, 0);
    auditor.read_large(matrices.conductive_boundary, CouplingKind::CONDUCTIVE,
                       nd);
    auditor.read_large(matrices.radiative, CouplingKind::RADIATIVE, 0);
    auditor.read_large(matrices.radiative_boundary, CouplingKind::RADIATIVE,
                       nd);
    auditor.finish(capacity);
    return audit;
}

}  // namespace detail

}  // namespace pycanha::solvers
