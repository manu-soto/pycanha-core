#include "pycanha-core/conduction/network_part.hpp"

#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "cut_samples.hpp"
#include "engine_detail.hpp"
#include "pycanha-core/conduction/links.hpp"
#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/conduction/profile.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/mesh/trimesh.hpp"
#include "pycanha-core/gmm/primitives/face_pair_geometry.hpp"
#include "pycanha-core/gmm/primitives/primitive.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/gmm/scene/geometry_group.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/gmm/scene/resolve.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "pycanha-core/utils/parallel_for.hpp"

namespace pycanha::conduction {

namespace detail {

bool is_benign(const DiagnosticCode code) noexcept {
    switch (code) {
        case DiagnosticCode::DiscreteLinkFallback:
        case DiagnosticCode::AxisSingularity:
        case DiagnosticCode::InactiveSideSkipped:
        case DiagnosticCode::NoNodeNumbers:
        case DiagnosticCode::UnmeshedPrimitive:
            return true;
        default:
            return false;
    }
}

void report_diagnostic(TmmBuildReport& report, DiagnosticCode code,
                       std::string geometry_name, std::string message) {
    report.diagnostics.push_back(
        BuildDiagnostic{.code = code,
                        .geometry_name = std::move(geometry_name),
                        .message = std::move(message)});
}

void log_diagnostic(const BuildDiagnostic& diagnostic) {
    if (is_benign(diagnostic.code)) {
        // One record per item, so this scales with the model rather than with
        // the call. The build's summary line carries the outcome instead.
        SPDLOG_LOGGER_DEBUG(pycanha::get_logger(), "build_tmm_from_gmm: {}",
                            diagnostic.message);
        return;
    }
    SPDLOG_LOGGER_WARN(pycanha::get_logger(), "build_tmm_from_gmm: {}",
                       diagnostic.message);
}

}  // namespace detail

namespace {

using detail::removed_fraction;
using detail::report_diagnostic;
using gmm::NO_NODE;

// A face pair of this area or less (a collapsed cut interval) carries nothing:
// the mesher drops triangles below the same area.
constexpr double degenerate_area = LENGTH_TOL * LENGTH_TOL;

// How many node numbers a diagnostic quotes.
constexpr std::size_t quoted_nodes = 5;

enum class FacePairState : std::uint8_t { ABSENT, CUT, WHOLE };

// Everything one side of one item contributes.
struct SideProperties {
    /// Takes part in either physics. That is the "this side of the shell
    /// exists" test, so it is what decides whether the side defines nodes and
    /// hands them its thermal mass and its centroid.
    bool active = false;
    /// Takes part in conduction. Only the conductors depend on this: a
    /// radiative-only side still has a node and still carries its mass.
    bool conductive = false;
    bool has_nodes = false;
    double capacitance_per_area = 0.0;
    const gmm::BulkMaterial* bulk = nullptr;
    std::int64_t node_start = NO_NODE;
    // Node-number steps along direction 1 and direction 2 (ThermalMesh's
    // node_step()), and the face pairs along each.
    std::int64_t dir1_step = 0;
    std::int64_t dir2_step = 0;
    std::size_t dir1_face_pairs = 1;
    std::size_t dir2_face_pairs = 1;
    /// The laws (into NetworkPart::laws) of the side's in-plane conductances
    /// and of its capacity when they follow a table, else -1. A capacity
    /// that follows a table is mass_per_area * cp(T), and then
    /// capacitance_per_area is zero.
    std::int32_t conductivity_law = -1;
    std::int32_t capacity_law = -1;
    double mass_per_area = 0.0;

    [[nodiscard]] bool contributes() const noexcept {
        return active && has_nodes;
    }
    [[nodiscard]] NodeNum node_of(std::size_t face_pair) const noexcept {
        const auto i = static_cast<std::int64_t>(face_pair % dir1_face_pairs);
        const auto j = static_cast<std::int64_t>(face_pair / dir1_face_pairs);
        return static_cast<NodeNum>(node_start + (i * dir1_step) +
                                    (j * dir2_step));
    }
    // Lowest and highest number the steps reach. The number is linear in
    // (i, j), so both extremes sit at corners of the face-pair grid.
    [[nodiscard]] std::pair<std::int64_t, std::int64_t> node_range()
        const noexcept {
        const std::int64_t along_dir1 =
            static_cast<std::int64_t>(dir1_face_pairs - 1U) * dir1_step;
        const std::int64_t along_dir2 =
            static_cast<std::int64_t>(dir2_face_pairs - 1U) * dir2_step;
        return {node_start + std::min<std::int64_t>(along_dir1, 0) +
                    std::min<std::int64_t>(along_dir2, 0),
                node_start + std::max<std::int64_t>(along_dir1, 0) +
                    std::max<std::int64_t>(along_dir2, 0)};
    }
};

// Node numbers quoted in a diagnostic, and whether there were more.
class QuotedNodes {
  public:
    void add(NodeNum node) {
        ++_count;
        if (_quoted.size() < quoted_nodes) {
            _quoted.push_back(node);
        }
    }
    [[nodiscard]] std::size_t count() const noexcept { return _count; }
    [[nodiscard]] std::string text() const {
        std::string text;
        for (const NodeNum node : _quoted) {
            text += (text.empty() ? "" : ", ") + std::to_string(node);
        }
        return _count > _quoted.size() ? text + ", ..." : text;
    }

  private:
    std::vector<NodeNum> _quoted;
    std::size_t _count = 0;
};

// The position of `law` in `laws`, added when it is not there; laws[0] is
// the CONSTANT law.
[[nodiscard]] std::int32_t law_index(std::vector<BulkLaw>& laws,
                                     const BulkLaw& law) {
    if (laws.empty()) {
        laws.emplace_back();
    }
    const auto found = std::ranges::find(laws, law);
    if (found != laws.end()) {
        return static_cast<std::int32_t>(found - laws.begin());
    }
    laws.push_back(law);
    return static_cast<std::int32_t>(laws.size() - 1U);
}

[[nodiscard]] bool follows_tables(const TmmBuildOptions& options) noexcept {
    return options.bulk_tables == BulkTables::FORMULAS;
}

// The side's capacity per area, or, when its specific heat follows a table,
// its mass per area and capacity law; and the law of its in-plane
// conductances when its conductivity follows one.
void assign_capacity_and_laws(const gmm::BulkMaterial& material,
                              double thickness, const TmmBuildOptions& options,
                              std::vector<BulkLaw>& laws,
                              SideProperties& properties) {
    const bool follows = follows_tables(options);
    if (follows && properties.conductive &&
        !material.conductivity_table().empty()) {
        properties.conductivity_law = law_index(
            laws, BulkLaw{.kind = BulkLaw::Kind::CONDUCTIVITY,
                          .tables = {material.conductivity_table(), ""}});
    }
    if (follows && !material.specific_heat_table().empty()) {
        properties.capacity_law = law_index(
            laws, BulkLaw{.kind = BulkLaw::Kind::SPECIFIC_HEAT,
                          .tables = {material.specific_heat_table(), ""}});
        properties.mass_per_area = material.get_density() * thickness;
        return;
    }
    properties.capacitance_per_area =
        material.get_density() * material.get_specific_heat() * thickness;
}

void describe_side(const gmm::ThermalMesh& thermal_mesh, unsigned side,
                   std::size_t face_pairs, const std::string& item_name,
                   const TmmBuildOptions& options, std::vector<BulkLaw>& laws,
                   SideProperties& properties, TmmBuildReport& report) {
    properties.active = thermal_mesh.is_side_active(side);
    properties.conductive = thermal_mesh.is_conductive_active(side);
    properties.node_start = side == 1U ? thermal_mesh.get_node1_start()
                                       : thermal_mesh.get_node2_start();
    properties.dir1_step = thermal_mesh.node_step(1U, side);
    properties.dir2_step = thermal_mesh.node_step(2U, side);
    properties.dir1_face_pairs = thermal_mesh.get_dir1_mesh().size() - 1U;
    properties.dir2_face_pairs = face_pairs / properties.dir1_face_pairs;
    // Some face pair carries a node number: the first one unless it is the
    // unassigned one, and every other one a non-zero step reaches.
    properties.has_nodes =
        properties.node_start != NO_NODE ||
        (properties.dir1_step != 0 && properties.dir1_face_pairs > 1U) ||
        (properties.dir2_step != 0 && properties.dir2_face_pairs > 1U);

    // Only a side that carries node numbers can contribute, so has_nodes gates
    // every diagnostic below: a shell that is simply single-sided must not fill
    // the report with noise.
    if (!properties.has_nodes) {
        return;
    }
    const std::string side_name =
        "'" + item_name + "' side " + std::to_string(side);
    if (!properties.active) {
        report_diagnostic(report, DiagnosticCode::InactiveSideSkipped,
                          item_name,
                          side_name +
                              " carries node numbers but takes part in neither "
                              "physics: no node, no capacitance, no conductor");
        return;
    }
    if (!properties.conductive) {
        report_diagnostic(report, DiagnosticCode::InactiveSideSkipped,
                          item_name,
                          side_name +
                              " is radiative only: it defines nodes and gives "
                              "them its capacitance, but no conductor");
    }

    const auto& material = side == 1U ? thermal_mesh.get_side1_material()
                                      : thermal_mesh.get_side2_material();
    const double thickness = side == 1U ? thermal_mesh.get_side1_thick()
                                        : thermal_mesh.get_side2_thick();
    if (material == nullptr) {
        report_diagnostic(report, DiagnosticCode::MissingBulk, item_name,
                          side_name +
                              " is active but has no bulk material: its nodes "
                              "get no capacitance and no conductors");
        return;
    }
    properties.bulk = material.get();
    if (thickness <= 0.0) {
        report_diagnostic(report, DiagnosticCode::ZeroThickness, item_name,
                          side_name +
                              " has zero thickness: no capacitance and no "
                              "conductors");
        return;
    }
    // Conductivity only ever feeds the conductors, so a side that does not
    // conduct has nothing to say about it. A table makes the number moot.
    if (properties.conductive && material->get_conductivity() <= 0.0 &&
        (!follows_tables(options) || material->conductivity_table().empty())) {
        report_diagnostic(report, DiagnosticCode::ZeroConductivity, item_name,
                          side_name +
                              " has zero conductivity: it carries capacitance "
                              "but no conductors");
    }
    assign_capacity_and_laws(*material, thickness, options, laws, properties);
}

// Worth recording: which items take their conductors from a solved far field
// instead of a closed form.
void report_link_form(const gmm::GeometryItem& item, TmmBuildReport& report) {
    const std::string& item_name = item.name();
    if (!profile_of(item.primitive()).has_value()) {
        report_diagnostic(
            report, DiagnosticCode::DiscreteLinkFallback, item_name,
            "'" + item_name +
                "' has no closed-form conduction profile, so its conductors "
                "come from ESATAN's far field of each face pair");
    }
}

// Every node number a side hands out, NO_NODE excluded.
template <typename Visit>
void for_each_side_node(std::span<const SideProperties* const> sides,
                        std::size_t face_pairs, const Visit& visit) {
    for (const SideProperties* side : sides) {
        for (std::size_t face_pair = 0; face_pair < face_pairs; ++face_pair) {
            const NodeNum node = side->node_of(face_pair);
            if (node != NO_NODE) {
                visit(node);
            }
        }
    }
}

// Local index of every node an item feeds, in increasing number order. A
// flat table over the item's node-number range when it is compact -- the
// usual case, where the numbers step through the face pairs -- the sorted
// numbers and a binary search otherwise.
class NodeIndex {
  public:
    NodeIndex() = default;
    NodeIndex(std::span<const SideProperties* const> sides,
              std::size_t face_pairs) {
        std::int64_t lowest = std::numeric_limits<std::int64_t>::max();
        std::int64_t highest = std::numeric_limits<std::int64_t>::min();
        for (const SideProperties* side : sides) {
            const auto [low, high] = side->node_range();
            lowest = std::min(lowest, low);
            highest = std::max(highest, high);
        }
        _base = lowest;
        _dense = highest - lowest + 1 <=
                 (8 * static_cast<std::int64_t>(face_pairs)) + 1024;
        if (_dense) {
            build_table(sides, face_pairs,
                        static_cast<std::size_t>(highest - lowest + 1));
        } else {
            for_each_side_node(sides, face_pairs, [this](NodeNum node) {
                _numbers.push_back(node);
            });
            std::ranges::sort(_numbers);
            const auto duplicates = std::ranges::unique(_numbers);
            _numbers.erase(duplicates.begin(), duplicates.end());
        }
    }

    // The node numbers, in increasing order. The sorted lookup searches them,
    // so it keeps its own copy.
    [[nodiscard]] std::vector<NodeNum> take_numbers() {
        return _dense ? std::exchange(_numbers, {}) : _numbers;
    }

    // Local index of a node this index was built from.
    [[nodiscard]] std::int32_t operator()(NodeNum node) const {
        const std::int32_t local =
            _dense ? _table[offset(node)]
                   : static_cast<std::int32_t>(
                         std::ranges::lower_bound(_numbers, node) -
                         _numbers.begin());
        return _remap.empty() ? local : _remap[static_cast<std::size_t>(local)];
    }

    // Drops the nodes that received nothing; later lookups of the others
    // return their new position.
    void set_remap(std::vector<std::int32_t> remap) {
        _remap = std::move(remap);
    }

  private:
    void build_table(std::span<const SideProperties* const> sides,
                     std::size_t face_pairs, std::size_t span) {
        _table.assign(span, -1);
        for_each_side_node(sides, face_pairs,
                           [this](NodeNum node) { _table[offset(node)] = 0; });
        std::int32_t next = 0;
        for (std::size_t entry = 0; entry < _table.size(); ++entry) {
            if (_table[entry] == 0) {
                _table[entry] = next++;
                _numbers.push_back(static_cast<NodeNum>(
                    _base + static_cast<std::int64_t>(entry)));
            }
        }
    }

    [[nodiscard]] std::size_t offset(NodeNum node) const noexcept {
        return static_cast<std::size_t>(static_cast<std::int64_t>(node) -
                                        _base);
    }

    std::int64_t _base = 0;
    bool _dense = true;
    std::vector<std::int32_t> _table;
    std::vector<NodeNum> _numbers;
    std::vector<std::int32_t> _remap;
};

// Sorts a row by column, keeping the order of equal columns: that is the order
// their contributions are summed in.
void sort_row(std::span<std::int32_t> cols, std::span<double> values) {
    const std::size_t size = cols.size();
    if (size <= 32U) {
        for (std::size_t next = 1; next < size; ++next) {
            const std::int32_t col = cols[next];
            const double value = values[next];
            std::size_t position = next;
            while (position > 0 && cols[position - 1] > col) {
                cols[position] = cols[position - 1];
                values[position] = values[position - 1];
                --position;
            }
            cols[position] = col;
            values[position] = value;
        }
        return;
    }
    std::vector<std::size_t> order(size);
    std::ranges::iota(order, 0U);
    std::ranges::stable_sort(
        order, {}, [&cols](std::size_t entry) { return cols[entry]; });
    const std::vector<std::int32_t> sorted_cols(cols.begin(), cols.end());
    const std::vector<double> sorted_values(values.begin(), values.end());
    for (std::size_t entry = 0; entry < size; ++entry) {
        cols[entry] = sorted_cols[order[entry]];
        values[entry] = sorted_values[order[entry]];
    }
}

// Conductor contributions collected per row (the lower node), then summed per
// (row, col) in the order they arrived. A few fixed slots per row -- enough
// for the upper-triangle neighbours of a grid -- and a list for the rows that
// have more, so the contributions never go through one big list.
class RowCollector {
  public:
    explicit RowCollector(std::size_t rows)
        : _slot_cols(rows * row_slots),
          _slot_values(rows * row_slots),
          _used(rows, 0U) {}

    void add(std::int32_t local_a, std::int32_t local_b, double value) {
        const std::int32_t row = std::min(local_a, local_b);
        const std::int32_t col = std::max(local_a, local_b);
        std::uint8_t& used = _used[static_cast<std::size_t>(row)];
        if (used < row_slots) {
            const std::size_t slot =
                (static_cast<std::size_t>(row) * row_slots) + used;
            _slot_cols[slot] = col;
            _slot_values[slot] = value;
            ++used;
        } else {
            _overflow.push_back({.row = row, .col = col, .value = value});
        }
    }

    // Sorted, summed couplings into the part's three coupling arrays.
    void reduce_into(NetworkPart& part) {
        // Rows are visited in order, so the overflow is taken in row order
        // too, keeping the order of the entries within a row.
        std::ranges::stable_sort(
            _overflow, {}, [](const Overflow& entry) { return entry.row; });
        const std::size_t total = std::accumulate(
            _used.begin(), _used.end(), _overflow.size(),
            [](std::size_t sum, std::uint8_t used) { return sum + used; });
        part.coupling_index_1.reserve(total);
        part.coupling_index_2.reserve(total);
        part.conductance.reserve(total);
        std::size_t next_overflow = 0;
        for (std::size_t row = 0; row < _used.size(); ++row) {
            const auto [cols, values] = row_entries(row, next_overflow);
            sort_row(cols, values);
            for (std::size_t read = 0; read < cols.size(); ++read) {
                if (read > 0 && cols[read] == cols[read - 1U]) {
                    part.conductance.back() += values[read];
                    continue;
                }
                part.coupling_index_1.push_back(static_cast<std::int32_t>(row));
                part.coupling_index_2.push_back(cols[read]);
                part.conductance.push_back(values[read]);
            }
        }
    }

  private:
    static constexpr std::size_t row_slots = 4U;

    struct Overflow {
        std::int32_t row;
        std::int32_t col;
        double value;
    };

    // One row's contributions, in arrival order: its slots, then its share
    // of the overflow, gathered in a scratch buffer only when there is one.
    [[nodiscard]] std::pair<std::span<std::int32_t>, std::span<double>>
    row_entries(std::size_t row, std::size_t& next_overflow) {
        const std::size_t begin = row * row_slots;
        const std::span<std::int32_t> cols =
            std::span(_slot_cols).subspan(begin, _used[row]);
        const std::span<double> values =
            std::span(_slot_values).subspan(begin, _used[row]);
        const auto in_row = [&](std::size_t entry) {
            return entry < _overflow.size() &&
                   std::cmp_equal(_overflow[entry].row, row);
        };
        if (!in_row(next_overflow)) {
            return {cols, values};
        }
        _row_cols.assign(cols.begin(), cols.end());
        _row_values.assign(values.begin(), values.end());
        for (; in_row(next_overflow); ++next_overflow) {
            _row_cols.push_back(_overflow[next_overflow].col);
            _row_values.push_back(_overflow[next_overflow].value);
        }
        return {_row_cols, _row_values};
    }

    std::vector<std::int32_t> _slot_cols;
    std::vector<double> _slot_values;
    std::vector<std::uint8_t> _used;
    std::vector<Overflow> _overflow;
    std::vector<std::int32_t> _row_cols;
    std::vector<double> _row_values;
};

// Radiative conductors by local node pair, summed per pair in arrival order
// into a part's sorted radiative arrays. There are few: one per face pair
// set to ThroughThickness::Effective.
class RadiativeCollector {
  public:
    void add(std::int32_t local_a, std::int32_t local_b, double value) {
        _entries.push_back({.row = std::min(local_a, local_b),
                            .col = std::max(local_a, local_b),
                            .value = value});
    }

    void reduce_into(NetworkPart& part) {
        std::ranges::stable_sort(_entries, {}, [](const Entry& entry) {
            return std::pair{entry.row, entry.col};
        });
        for (std::size_t read = 0; read < _entries.size(); ++read) {
            const Entry& entry = _entries[read];
            if (read > 0 && entry.row == _entries[read - 1U].row &&
                entry.col == _entries[read - 1U].col) {
                part.radiative_conductance.back() += entry.value;
                continue;
            }
            part.radiative_index_1.push_back(entry.row);
            part.radiative_index_2.push_back(entry.col);
            part.radiative_conductance.push_back(entry.value);
        }
    }

  private:
    struct Entry {
        std::int32_t row;
        std::int32_t col;
        double value;
    };
    std::vector<Entry> _entries;
};

// One share of the conductance between two nodes (row < col, as the
// coupling arrays store them).
struct PairShare {
    std::int32_t row{0};
    std::int32_t col{0};
    std::int32_t law{0};
    double weight{0.0};
};

// The shares of one target, sorted by law, summed per law into `shares` when
// one of them follows a table (a law other than 0, CONSTANT).
void push_summed(std::span<const PairShare> run, std::int32_t target,
                 BulkShares& shares) {
    if (std::ranges::none_of(
            run, [](const PairShare& share) { return share.law != 0; })) {
        return;
    }
    for (std::size_t share = 0; share < run.size();) {
        const std::int32_t law = run[share].law;
        double weight = 0.0;
        for (; share < run.size() && run[share].law == law; ++share) {
            weight += run[share].weight;
        }
        shares.push_back(target, law, weight);
    }
}

// Sorts the shares by (row, col, law), keeping their arrival order within
// each, and returns the runs of one (row, col).
[[nodiscard]] std::vector<std::span<const PairShare>> share_runs(
    std::vector<PairShare>& pair_shares) {
    std::ranges::stable_sort(pair_shares, {}, [](const PairShare& share) {
        return std::tuple(share.row, share.col, share.law);
    });
    std::vector<std::span<const PairShare>> runs;
    const std::span<const PairShare> all(pair_shares);
    for (std::size_t begin = 0; begin < all.size();) {
        std::size_t end = begin + 1U;
        while (end < all.size() && all[end].row == all[begin].row &&
               all[end].col == all[begin].col) {
            ++end;
        }
        runs.push_back(all.subspan(begin, end - begin));
        begin = end;
    }
    return runs;
}

// The shares into `shares` by the entry of their pair in the part's sorted
// coupling arrays; a pair whose shares are all CONSTANT gets none.
void reduce_pair_shares(std::vector<PairShare>& pair_shares,
                        const NetworkPart& part, BulkShares& shares) {
    const std::size_t entries = part.conductance.size();
    std::size_t entry = 0;
    for (const auto run : share_runs(pair_shares)) {
        // Both lists run in (row, col) order, and every pair with a share
        // has an entry.
        while (entry < entries &&
               (part.coupling_index_1[entry] != run.front().row ||
                part.coupling_index_2[entry] != run.front().col)) {
            ++entry;
        }
        if (entry == entries) {
            throw std::logic_error(
                "build_network_part: a conductance share has no coupling");
        }
        push_summed(run, static_cast<std::int32_t>(entry), shares);
    }
}

// The conductor contributions of a part: their sums per node pair and, when
// the part has laws, every one also as a share (one that follows a table
// adds zero to the sums, so that its pair still gets its entry; a constant
// one goes under the CONSTANT law).
class Contributions {
  public:
    Contributions(std::size_t nodes, bool with_laws)
        : _rows(nodes), _with_laws(with_laws) {}

    // `law` is -1 for a constant contribution.
    void add(std::int32_t local_a, std::int32_t local_b, std::int32_t law,
             double value) {
        const bool follows = law >= 0;
        _rows.add(local_a, local_b, follows ? 0.0 : value);
        if (_with_laws) {
            _shares.push_back({.row = std::min(local_a, local_b),
                               .col = std::max(local_a, local_b),
                               .law = follows ? law : 0,
                               .weight = value});
        }
    }

    void reduce_into(NetworkPart& part) {
        _rows.reduce_into(part);
        reduce_pair_shares(_shares, part, part.conductance_shares);
    }

  private:
    RowCollector _rows;
    std::vector<PairShare> _shares;
    bool _with_laws;
};

// The surviving pieces of the edge face pairs a and b share.
[[nodiscard]] std::span<const SharedEdgePiece> pieces_between(
    std::span<const SharedEdgePiece> pieces, MeshIndex face_pair_a,
    MeshIndex face_pair_b) {
    const auto key = [](const SharedEdgePiece& piece) {
        return std::pair{piece.face_pair_a, piece.face_pair_b};
    };
    const auto found =
        std::ranges::equal_range(pieces,
                                 std::pair{std::min(face_pair_a, face_pair_b),
                                           std::max(face_pair_a, face_pair_b)},
                                 {}, key);
    return {found.begin(), found.end()};
}

// The build of one item's network part, one pass per step.
class PartBuilder {
  public:
    PartBuilder(const gmm::GeometryItem& item,
                const gmm::CoordinateTransformation& to_root,
                const TmmBuildOptions& options,
                std::span<const double> surviving_fraction,
                std::span<const Vector3D> surviving_centroid,
                const CutFacePairs* cut = nullptr)
        : _item(&item),
          _to_root(&to_root),
          _options(&options),
          _fraction(surviving_fraction),
          _centroid(surviving_centroid),
          _cut(cut),
          _geometry(item.primitive(), item.thermal_mesh()) {}

    [[nodiscard]] NetworkPart build() {
        if (!describe()) {
            _part.laws.clear();
            return std::move(_part);
        }
        index_nodes();
        accumulate_face_pairs();
        drop_empty_nodes();
        place_nodes();
        collect_couplings();
        collect_capacity_shares();
        report_outcome();
        return std::move(_part);
    }

  private:
    // Checks the item and its sides; false when it contributes nothing.
    [[nodiscard]] bool describe();
    void index_nodes();
    // The laws of the conductance through the two sides when one of them
    // follows a table, else -1: [0] for a face pair whose side-1 node has
    // the lower number (its layer reads T{a}), [1] for the other.
    [[nodiscard]] std::array<std::int32_t, 2> through_laws();
    void accumulate_face_pairs();
    void accumulate_face_pair(std::size_t i, std::size_t j);
    void drop_empty_nodes();
    void place_nodes();
    void collect_couplings();
    [[nodiscard]] double trimmed_link(const FacePairLink& link);
    // The conductances through the two sides, after the in-plane ones.
    void collect_through(Contributions& contributions);
    void collect_capacity_shares();
    void report_outcome();

    [[nodiscard]] const std::string& name() const { return _item->name(); }
    [[nodiscard]] const gmm::ThermalMesh& mesh() const {
        return _item->thermal_mesh();
    }
    // Whether links touching a cut face pair can be kept.
    [[nodiscard]] bool keeps_cut_links() const {
        return _options->cut_face_pair_links && _cut != nullptr &&
               !_cut->whole_centroid.empty();
    }

    const gmm::GeometryItem* _item;
    const gmm::CoordinateTransformation* _to_root;
    const TmmBuildOptions* _options;
    std::span<const double> _fraction;
    std::span<const Vector3D> _centroid;
    const CutFacePairs* _cut;
    gmm::FacePairGeometryEvaluator _geometry;
    // The shape factor of each link a cut touches, by its two face pairs.
    std::map<std::pair<MeshIndex, MeshIndex>, double> _cut_shapes;
    // The pieces of one trimmed link's shared edge, in the item's frame.
    std::vector<std::array<Point3D, 2>> _pieces;

    NetworkPart _part;
    std::array<SideProperties, 2> _sides{};
    std::size_t _dir1_face_pairs = 0;
    std::size_t _face_pairs = 0;
    NodeIndex _index;
    std::vector<FacePairState> _states;
    // Through-thickness conductance of each face pair, kept only when both
    // sides feed nodes and the mesh's ThroughThickness asks for one; its
    // area when it follows a table (_through_laws).
    std::vector<double> _through;
    std::array<std::int32_t, 2> _through_laws{-1, -1};
    // Radiative conductor through the thickness of each face pair
    // (ThroughThickness::Effective with an emittance), else empty.
    std::vector<double> _radiative;
    // Per side, the mass [kg] of each node that follows a specific-heat
    // table; empty for a side that does not.
    std::array<std::vector<double>, 2> _side_mass;
    std::size_t _degenerate = 0;
    QuotedNodes _mixed;
};

bool PartBuilder::describe() {
    TmmBuildReport& report = _part.report;
    if (!_geometry.is_supported() || !mesh().is_valid()) {
        ++report.items_skipped;
        report_diagnostic(report, DiagnosticCode::UnmeshedPrimitive, name(),
                          "'" + name() +
                              "' is cutter-only and produces no faces, nodes "
                              "or conductors");
        return false;
    }
    _dir1_face_pairs = mesh().get_dir1_mesh().size() - 1U;
    _face_pairs = _dir1_face_pairs * (mesh().get_dir2_mesh().size() - 1U);
    if ((!_fraction.empty() && _fraction.size() != _face_pairs) ||
        _centroid.size() != _fraction.size()) {
        throw std::invalid_argument(
            "build_network_part: '" + name() +
            "' needs one surviving fraction and one centroid per face pair");
    }
    if (_cut != nullptr && !_cut->whole_centroid.empty() &&
        _cut->whole_centroid.size() != _face_pairs) {
        throw std::invalid_argument("build_network_part: '" + name() +
                                    "' needs one whole centroid per face pair");
    }

    for (const unsigned side : {1U, 2U}) {
        describe_side(mesh(), side, _face_pairs, name(), *_options, _part.laws,
                      _sides.at(side - 1U), report);
    }
    if (!_sides[0].active && !_sides[1].active) {
        ++report.items_skipped;
        return false;
    }
    if (!_sides[0].contributes() && !_sides[1].contributes()) {
        report_diagnostic(
            report, DiagnosticCode::NoNodeNumbers, name(),
            "'" + name() +
                "' has no node numbers on any active side: it contributes "
                "nothing");
        ++report.items_skipped;
        return false;
    }
    ++report.items_processed;
    if (_options->intra_primitive_conductors &&
        ((_sides[0].has_nodes && _sides[0].conductive) ||
         (_sides[1].has_nodes && _sides[1].conductive))) {
        report_link_form(*_item, report);
    }
    return true;
}

void PartBuilder::index_nodes() {
    std::vector<const SideProperties*> feeding;
    for (const SideProperties& side : _sides) {
        if (side.contributes()) {
            feeding.push_back(&side);
        }
    }
    _index = NodeIndex(feeding, _face_pairs);
    _part.node_numbers = _index.take_numbers();
    const std::size_t num_nodes = _part.node_numbers.size();
    for (auto* column :
         {&_part.thermal_capacity, &_part.position_x, &_part.position_y,
          &_part.position_z, &_part.position_weight}) {
        column->assign(num_nodes, 0.0);
    }
    _part.node_sides.assign(num_nodes, 0U);
    _part.side_bulk = {_sides[0].bulk, _sides[1].bulk};
    for (std::size_t side = 0; side < _sides.size(); ++side) {
        _side_mass.at(side).assign(
            _sides.at(side).capacity_law >= 0 ? num_nodes : 0U, 0.0);
    }

    // Which face pairs get a conductor through the thickness: only those
    // whose two sides both feed nodes, and then as the mesh's setting says.
    const gmm::ThroughThickness mode = mesh().get_through_thickness();
    const bool both_sides = _options->through_thickness_conductors &&
                            _sides[0].contributes() && _sides[1].contributes();
    const bool through_thickness =
        both_sides && mode != gmm::ThroughThickness::None &&
        (mode != gmm::ThroughThickness::ConductiveSides ||
         (_sides[0].conductive && _sides[1].conductive));
    _through.assign(through_thickness ? _face_pairs : 0U, 0.0);
    _through_laws =
        through_thickness && mode != gmm::ThroughThickness::Effective
            ? through_laws()
            : std::array<std::int32_t, 2>{-1, -1};
    const bool radiative = both_sides &&
                           mode == gmm::ThroughThickness::Effective &&
                           mesh().get_through_emittance() > 0.0;
    _radiative.assign(radiative ? _face_pairs : 0U, 0.0);
    _states.assign(_face_pairs, FacePairState::WHOLE);
}

std::array<std::int32_t, 2> PartBuilder::through_laws() {
    constexpr std::array<std::int32_t, 2> none{-1, -1};
    // A side's table counts whether or not the side conducts in plane: with
    // ThroughThickness::Bulk a radiative-only side is still a layer.
    const auto followed = [this](const gmm::BulkMaterial* bulk) {
        return bulk != nullptr && follows_tables(*_options) &&
               !bulk->conductivity_table().empty();
    };
    if (_sides[0].bulk == nullptr || _sides[1].bulk == nullptr ||
        (!followed(_sides[0].bulk) && !followed(_sides[1].bulk))) {
        return none;
    }
    // Each side's whole thickness, its layer at its own node's temperature,
    // as the sides are layers in series between the two nodes.
    BulkLaw law{.kind = BulkLaw::Kind::THROUGH};
    bool resists = false;
    for (std::size_t side = 0; side < _sides.size(); ++side) {
        const gmm::BulkMaterial& bulk = *_sides.at(side).bulk;
        const double thickness =
            side == 0U ? mesh().get_side1_thick() : mesh().get_side2_thick();
        law.thickness.at(side) = std::max(thickness, 0.0);
        resists = resists || (thickness > 0.0);
        if (followed(&bulk)) {
            law.tables.at(side) = bulk.conductivity_table();
        } else if (bulk.get_conductivity() > 0.0) {
            law.conductivity.at(side) = bulk.get_conductivity();
        } else {
            // A side that does not conduct: no conductor, as without tables.
            return none;
        }
    }
    if (!resists) {
        return none;
    }
    // Layer 0 reads the lower-numbered node; when that is side 2's, the
    // layers swap.
    BulkLaw swapped = law;
    std::swap(swapped.tables[0], swapped.tables[1]);
    std::swap(swapped.thickness[0], swapped.thickness[1]);
    std::swap(swapped.conductivity[0], swapped.conductivity[1]);
    return {law_index(_part.laws, law), law_index(_part.laws, swapped)};
}

// Exact geometry of every face pair, scaled by what survives of it.
void PartBuilder::accumulate_face_pairs() {
    for (std::size_t face_pair = 0; face_pair < _face_pairs; ++face_pair) {
        accumulate_face_pair(face_pair % _dir1_face_pairs,
                             face_pair / _dir1_face_pairs);
    }
}

void PartBuilder::accumulate_face_pair(std::size_t i, std::size_t j) {
    const std::size_t face_pair = i + (j * _dir1_face_pairs);
    const gmm::FacePairGeometry face =
        _geometry(static_cast<MeshIndex>(i), static_cast<MeshIndex>(j));
    const double fraction = _fraction.empty() ? 1.0 : _fraction[face_pair];
    if (face.area <= degenerate_area || fraction <= removed_fraction) {
        ++(face.area <= degenerate_area ? _degenerate
                                        : _part.report.face_pairs_removed);
        _states[face_pair] = FacePairState::ABSENT;
        return;
    }
    Point3D centroid = face.centroid;
    if (fraction < 1.0 - removed_fraction) {
        ++_part.report.face_pairs_cut;
        _states[face_pair] = FacePairState::CUT;
        centroid = _to_root->inverse().apply(_centroid[face_pair]);
    }
    const double weight = face.area * std::min(fraction, 1.0);
    for (std::size_t side = 0; side < _sides.size(); ++side) {
        const SideProperties& properties = _sides.at(side);
        const NodeNum node = properties.node_of(face_pair);
        if (!properties.contributes() || node == NO_NODE) {
            continue;
        }
        const auto local = static_cast<std::size_t>(_index(node));
        _part.thermal_capacity[local] +=
            properties.capacitance_per_area * weight;
        if (properties.capacity_law >= 0) {
            _side_mass.at(side)[local] += properties.mass_per_area * weight;
        }
        _part.position_weight[local] += weight;
        _part.position_x[local] += weight * centroid.x();
        _part.position_y[local] += weight * centroid.y();
        _part.position_z[local] += weight * centroid.z();
        _part.node_sides[local] |= static_cast<std::uint8_t>(1U << side);
    }
    const NodeNum node_1 = _sides[0].node_of(face_pair);
    const NodeNum node_2 = _sides[1].node_of(face_pair);
    if (node_1 == NO_NODE || node_2 == NO_NODE || node_1 == node_2) {
        return;
    }
    if (!_through.empty()) {
        _through[face_pair] =
            _through_laws[0] >= 0
                ? weight
                : through_thickness_conductance(mesh(), weight);
    }
    if (!_radiative.empty()) {
        _radiative[face_pair] = through_thickness_radiative(mesh(), weight);
    }
}

// Nodes whose face pairs all collapsed or were cut away are not created.
void PartBuilder::drop_empty_nodes() {
    const std::size_t num_nodes = _part.node_numbers.size();
    if (std::ranges::find(_part.node_sides, std::uint8_t{0U}) ==
        _part.node_sides.end()) {
        return;
    }
    std::vector<std::int32_t> remap(num_nodes, -1);
    std::size_t kept = 0;
    for (std::size_t local = 0; local < num_nodes; ++local) {
        if (_part.node_sides[local] == 0U) {
            continue;
        }
        remap[local] = static_cast<std::int32_t>(kept);
        _part.node_numbers[kept] = _part.node_numbers[local];
        _part.node_sides[kept] = _part.node_sides[local];
        for (auto* column :
             {&_part.thermal_capacity, &_part.position_x, &_part.position_y,
              &_part.position_z, &_part.position_weight}) {
            (*column)[kept] = (*column)[local];
        }
        for (auto& masses : _side_mass) {
            if (!masses.empty()) {
                masses[kept] = masses[local];
            }
        }
        ++kept;
    }
    _part.node_numbers.resize(kept);
    _part.node_sides.resize(kept);
    for (auto* column :
         {&_part.thermal_capacity, &_part.position_x, &_part.position_y,
          &_part.position_z, &_part.position_weight}) {
        column->resize(kept);
    }
    for (auto& masses : _side_mass) {
        if (!masses.empty()) {
            masses.resize(kept);
        }
    }
    _index.set_remap(std::move(remap));
}

// Positions to the root frame, and the nodes gathering two bulk materials.
void PartBuilder::place_nodes() {
    const bool sides_differ = _part.side_bulk[0] != nullptr &&
                              _part.side_bulk[1] != nullptr &&
                              _part.side_bulk[0] != _part.side_bulk[1];
    for (std::size_t local = 0; local < _part.node_numbers.size(); ++local) {
        const Point3D placed = _to_root->apply(
            Point3D{_part.position_x[local], _part.position_y[local],
                    _part.position_z[local]} /
            _part.position_weight[local]);
        _part.position_x[local] = placed.x();
        _part.position_y[local] = placed.y();
        _part.position_z[local] = placed.z();
        if (sides_differ && _part.node_sides[local] == 3U) {
            _mixed.add(_part.node_numbers[local]);
        }
    }
}

// Every conductor contribution, in the order the old per-pair sums added
// them: the in-plane links as generated, then the through-thickness ones.
// With laws, every contribution is also kept as a share: a table's at a
// value of zero in the coupling arrays (its pair still gets its entry), a
// constant one under the CONSTANT law.
void PartBuilder::collect_couplings() {
    Contributions contributions(_part.node_numbers.size(), !_part.laws.empty());
    if (_options->intra_primitive_conductors) {
        TmmBuildReport& report = _part.report;
        for_each_intra_primitive_link(
            _item->primitive(), mesh(), *_options,
            [&](const FacePairLink& link) {
                ++report.face_pair_links_computed;
                const FacePairState state_a = _states[link.face_pair_a];
                const FacePairState state_b = _states[link.face_pair_b];
                if (state_a == FacePairState::ABSENT ||
                    state_b == FacePairState::ABSENT) {
                    return;
                }
                const SideProperties& side = _sides.at(link.side - 1U);
                const NodeNum node_a = side.node_of(link.face_pair_a);
                const NodeNum node_b = side.node_of(link.face_pair_b);
                if (node_a == NO_NODE || node_b == NO_NODE ||
                    node_a == node_b) {
                    return;  // unassigned, or the same node on both ends
                }
                double conductance = link.conductance;
                if (state_a == FacePairState::CUT ||
                    state_b == FacePairState::CUT) {
                    conductance = trimmed_link(link);
                    if (conductance <= 0.0) {
                        ++report.links_removed;
                        return;
                    }
                    ++report.links_trimmed;
                }
                contributions.add(_index(node_a), _index(node_b),
                                  side.conductivity_law, conductance);
            });
    }
    collect_through(contributions);
    contributions.reduce_into(_part);
}

void PartBuilder::collect_through(Contributions& contributions) {
    for (std::size_t face_pair = 0; face_pair < _through.size(); ++face_pair) {
        if (_through[face_pair] <= 0.0) {
            continue;
        }
        const std::int32_t local_1 = _index(_sides[0].node_of(face_pair));
        const std::int32_t local_2 = _index(_sides[1].node_of(face_pair));
        // Local positions follow the node numbers: the law whose first layer
        // is side 1's when its node is the lower.
        const std::size_t orientation = local_1 < local_2 ? 0U : 1U;
        contributions.add(local_1, local_2, _through_laws.at(orientation),
                          _through[face_pair]);
    }
    RadiativeCollector radiative;
    for (std::size_t face_pair = 0; face_pair < _radiative.size();
         ++face_pair) {
        if (_radiative[face_pair] > 0.0) {
            radiative.add(_index(_sides[0].node_of(face_pair)),
                          _index(_sides[1].node_of(face_pair)),
                          _radiative[face_pair]);
        }
    }
    radiative.reduce_into(_part);
}

// Per node, its CONSTANT capacity and each side's mass under its law, when
// one of them follows a table.
void PartBuilder::collect_capacity_shares() {
    if (_side_mass[0].empty() && _side_mass[1].empty()) {
        return;
    }
    std::vector<std::pair<std::int32_t, double>> node_shares;
    for (std::size_t local = 0; local < _part.node_numbers.size(); ++local) {
        node_shares.clear();
        for (std::size_t side = 0; side < _sides.size(); ++side) {
            const auto& masses = _side_mass.at(side);
            if (!masses.empty() && masses[local] > 0.0) {
                node_shares.emplace_back(_sides.at(side).capacity_law,
                                         masses[local]);
            }
        }
        if (node_shares.empty()) {
            continue;
        }
        if (_part.thermal_capacity[local] > 0.0) {
            node_shares.emplace_back(0, _part.thermal_capacity[local]);
        }
        std::ranges::sort(node_shares);
        for (std::size_t share = 0; share < node_shares.size(); ++share) {
            const auto [law, weight] = node_shares[share];
            if (share > 0 && node_shares[share - 1U].first == law) {
                _part.capacity_shares.weight.back() += weight;
                continue;
            }
            _part.capacity_shares.push_back(static_cast<std::int32_t>(local),
                                            law, weight);
        }
    }
}

// A link touching a cut face pair: its conductance over what the cut leaves,
// or zero when it is removed.
double PartBuilder::trimmed_link(const FacePairLink& link) {
    const gmm::Primitive& primitive = _item->primitive();
    if (!keeps_cut_links() && _cut != nullptr && _cut->kept) {
        // ESATAN's far fields of what the cut keeps of the two face pairs;
        // cut_face_pair_links asks for the trimmed estimate instead.
        // The field is geometry: solved for one side, it serves the other.
        const auto [found, is_new] = _cut_shapes.try_emplace(
            std::pair{link.face_pair_a, link.face_pair_b}, 0.0);
        if (is_new) {
            found->second = far_field_cut_shape(
                primitive, mesh(), link, [this](const Point3D& point) {
                    return _cut->kept(_to_root->apply(point));
                });
        }
        return found->second *
               detail::side_conductance_thickness(mesh(), link.side, *_options);
    }
    if (!keeps_cut_links()) {
        return 0.0;
    }
    const gmm::CoordinateTransformation from_root = _to_root->inverse();
    _pieces.clear();
    std::ranges::transform(
        pieces_between(_cut->shared_edges, link.face_pair_a, link.face_pair_b),
        std::back_inserter(_pieces),
        [&from_root](const SharedEdgePiece& piece) {
            return std::array<Point3D, 2>{from_root.apply(piece.ends[0]),
                                          from_root.apply(piece.ends[1])};
        });
    if (_pieces.empty()) {
        return 0.0;
    }
    CutLinkGeometry geometry{.shared_edge = _pieces};
    const std::array<MeshIndex, 2> face_pairs{link.face_pair_a,
                                              link.face_pair_b};
    for (std::size_t end = 0; end < face_pairs.size(); ++end) {
        const auto face_pair = static_cast<std::size_t>(face_pairs.at(end));
        const Point3D whole =
            from_root.apply(_cut->whole_centroid.at(face_pair));
        geometry.whole_centroid.at(end) = whole;
        // A face pair the cut leaves whole keeps its reference exactly.
        geometry.centroid.at(end) =
            _states.at(face_pair) == FacePairState::CUT
                ? Point3D{from_root.apply(_centroid[face_pair])}
                : whole;
    }
    return cut_link_conductance(_item->primitive(), mesh(), *_options, link,
                                geometry);
}

void PartBuilder::report_outcome() {
    TmmBuildReport& report = _part.report;
    report.nodes_created = _part.node_numbers.size();
    report.conductors_created = _part.conductance.size();
    if (_degenerate > 0) {
        report_diagnostic(report, DiagnosticCode::DegenerateFacePair, name(),
                          "'" + name() + "' has " +
                              std::to_string(_degenerate) +
                              " face pairs of zero area: they carry nothing");
    }
    if (report.face_pairs_cut + report.face_pairs_removed > 0) {
        const std::string kept =
            report.links_trimmed > 0
                ? std::to_string(report.links_trimmed) +
                      " in-plane links touching cut face pairs are kept "
                      "over what survives of their shared edge, "
                : std::string{};
        report_diagnostic(
            report, DiagnosticCode::CutFacePairs, name(),
            "'" + name() +
                "' is cut: " + std::to_string(report.face_pairs_cut) +
                " face pairs keep part of their area (capacity scaled), " +
                std::to_string(report.face_pairs_removed) + " are cut away, " +
                kept + "and " + std::to_string(report.links_removed) +
                " in-plane links touching cut face pairs are removed");
    }
    if (_mixed.count() > 0) {
        report_diagnostic(report, DiagnosticCode::MixedBulkOnNode, name(),
                          std::to_string(_mixed.count()) + " nodes of '" +
                              name() +
                              "' gather faces with different bulk materials "
                              "(" +
                              _mixed.text() +
                              "); their capacitances are summed as they stand");
    }
}

}  // namespace

NetworkPart build_network_part(const gmm::GeometryItem& item,
                               const gmm::CoordinateTransformation& to_root,
                               const TmmBuildOptions& options,
                               std::span<const double> surviving_fraction,
                               std::span<const Vector3D> surviving_centroid) {
    return PartBuilder(item, to_root, options, surviving_fraction,
                       surviving_centroid)
        .build();
}

NetworkPart build_network_part(const gmm::GeometryItem& item,
                               const gmm::CoordinateTransformation& to_root,
                               const TmmBuildOptions& options,
                               const CutFacePairs& cut) {
    return PartBuilder(item, to_root, options, cut.fraction, cut.centroid, &cut)
        .build();
}

// ---------------------------------------------------------------------------
// Commit
// ---------------------------------------------------------------------------

namespace {

// Where each part's local node went in the merged node list, with the merged
// nodes' summed attributes.
struct MergedNodes {
    NetworkPart part;
    std::vector<std::vector<std::int32_t>> to_merged;
};

// The merged positions from their weighted sums: a node no part gave a weight
// keeps the position of its first entry.
void place_merged(NetworkPart& out, std::span<const Point3D> unweighted) {
    for (std::size_t node = 0; node < out.node_numbers.size(); ++node) {
        const double weight = out.position_weight[node];
        const Point3D position =
            weight > 0.0
                ? Point3D{Point3D{out.position_x[node], out.position_y[node],
                                  out.position_z[node]} /
                          weight}
                : unweighted[node];
        out.position_x[node] = position.x();
        out.position_y[node] = position.y();
        out.position_z[node] = position.z();
    }
}

// The merged node list of parts that share or interleave node numbers:
// capacities summed in part order, positions combined with their weights.
[[nodiscard]] MergedNodes merge_nodes(std::span<const NetworkPart* const> parts,
                                      TmmBuildReport& report) {
    struct Entry {
        NodeNum number;
        std::uint32_t part;
        std::uint32_t local;
    };
    std::vector<Entry> entries;
    MergedNodes merged;
    merged.to_merged.resize(parts.size());
    for (std::size_t part = 0; part < parts.size(); ++part) {
        const auto& numbers = parts[part]->node_numbers;
        merged.to_merged[part].resize(numbers.size());
        for (std::size_t local = 0; local < numbers.size(); ++local) {
            entries.push_back({.number = numbers[local],
                               .part = static_cast<std::uint32_t>(part),
                               .local = static_cast<std::uint32_t>(local)});
        }
    }
    std::ranges::stable_sort(entries, {},
                             [](const Entry& entry) { return entry.number; });

    // The first bulk material each merged node met, and from which part: a
    // different one from another part mixes materials across items (a node
    // mixed within one part was reported with that part).
    NetworkPart& out = merged.part;
    std::vector<std::pair<const gmm::BulkMaterial*, std::uint32_t>> first_bulk;
    std::vector<bool> reported;
    // The position of the first entry of each node, used when no entry gives
    // it a weight (a node with no face).
    std::vector<Point3D> unweighted;
    QuotedNodes mixed;
    for (const Entry& entry : entries) {
        const NetworkPart& source = *parts[entry.part];
        if (out.node_numbers.empty() ||
            out.node_numbers.back() != entry.number) {
            out.node_numbers.push_back(entry.number);
            for (auto* column :
                 {&out.thermal_capacity, &out.position_x, &out.position_y,
                  &out.position_z, &out.position_weight}) {
                column->push_back(0.0);
            }
            out.node_sides.push_back(0U);
            first_bulk.emplace_back(nullptr, entry.part);
            reported.push_back(false);
            unweighted.emplace_back(source.position_x[entry.local],
                                    source.position_y[entry.local],
                                    source.position_z[entry.local]);
        }
        const std::size_t target = out.node_numbers.size() - 1U;
        merged.to_merged[entry.part][entry.local] =
            static_cast<std::int32_t>(target);
        const double weight = source.position_weight[entry.local];
        out.thermal_capacity[target] += source.thermal_capacity[entry.local];
        out.position_weight[target] += weight;
        out.position_x[target] += weight * source.position_x[entry.local];
        out.position_y[target] += weight * source.position_y[entry.local];
        out.position_z[target] += weight * source.position_z[entry.local];
        out.node_sides[target] |= source.node_sides[entry.local];
        for (std::size_t side = 0; side < source.side_bulk.size(); ++side) {
            const gmm::BulkMaterial* bulk = source.side_bulk.at(side);
            if ((source.node_sides[entry.local] & (1U << side)) == 0U ||
                bulk == nullptr) {
                continue;
            }
            auto& [first, first_part] = first_bulk[target];
            if (first == nullptr) {
                first = bulk;
                first_part = entry.part;
            } else if (first != bulk && first_part != entry.part &&
                       !reported[target]) {
                reported[target] = true;
                mixed.add(entry.number);
            }
        }
    }
    place_merged(out, unweighted);
    if (mixed.count() > 0) {
        report_diagnostic(report, DiagnosticCode::MixedBulkOnNode, "",
                          std::to_string(mixed.count()) +
                              " nodes shared between items gather faces with "
                              "different bulk materials (" +
                              mixed.text() +
                              "); their capacitances are summed as they stand");
    }
    return merged;
}

[[nodiscard]] bool has_laws(std::span<const NetworkPart* const> parts) {
    return std::ranges::any_of(
        parts, [](const NetworkPart* part) { return !part->laws.empty(); });
}

// One part's conductances or capacities (`values`, one per target) as
// shares on the merged laws: a target with shares gives them, the others
// one CONSTANT share of their value. `place` gives the merged share of a
// target, its law and weight still to set.
template <typename Place>
void append_merged_shares(const BulkShares& shares,
                          std::span<const double> values,
                          std::span<const std::int32_t> laws,
                          const Place& place, std::vector<PairShare>& out) {
    std::size_t next = 0;
    for (std::size_t target = 0; target < values.size(); ++target) {
        PairShare share = place(target);
        if (next == shares.size() ||
            std::cmp_not_equal(shares.target[next], target)) {
            share.weight = values[target];
            out.push_back(share);
            continue;
        }
        for (; next < shares.size() &&
               std::cmp_equal(shares.target[next], target);
             ++next) {
            share.law = laws[static_cast<std::size_t>(shares.law[next])];
            share.weight = shares.weight[next];
            out.push_back(share);
        }
    }
}

// The shares of the merged parts, on the merged entries and nodes. Every
// conductance and capacity of every part enters, those without shares as
// one CONSTANT share, so that a merged one that follows a table keeps what
// the other parts add to it.
void merge_shares(std::span<const NetworkPart* const> parts,
                  std::span<const std::vector<std::int32_t>> to_merged,
                  NetworkPart& merged) {
    merged.laws.assign(1U, BulkLaw{});
    std::vector<PairShare> pair_shares;
    std::vector<PairShare> node_shares;
    for (std::size_t part = 0; part < parts.size(); ++part) {
        const NetworkPart& source = *parts[part];
        const std::vector<std::int32_t>& nodes = to_merged[part];
        std::vector<std::int32_t> laws(source.laws.size());
        std::ranges::transform(source.laws, laws.begin(),
                               [&merged](const BulkLaw& law) {
                                   return law_index(merged.laws, law);
                               });
        append_merged_shares(
            source.conductance_shares, source.conductance, laws,
            [&source, &nodes](std::size_t entry) {
                const std::int32_t node_a = nodes[static_cast<std::size_t>(
                    source.coupling_index_1[entry])];
                const std::int32_t node_b = nodes[static_cast<std::size_t>(
                    source.coupling_index_2[entry])];
                return PairShare{.row = std::min(node_a, node_b),
                                 .col = std::max(node_a, node_b),
                                 .law = 0,
                                 .weight = 0.0};
            },
            pair_shares);
        append_merged_shares(
            source.capacity_shares, source.thermal_capacity, laws,
            [&nodes](std::size_t local) {
                return PairShare{
                    .row = nodes[local], .col = 0, .law = 0, .weight = 0.0};
            },
            node_shares);
    }
    reduce_pair_shares(pair_shares, merged, merged.conductance_shares);
    for (const auto run : share_runs(node_shares)) {
        push_summed(run, run.front().row, merged.capacity_shares);
    }
}

// Parts that share or interleave node numbers, merged into one: capacities
// and conductances summed in part order, positions combined with their
// weights, and the shares that follow a table merged.
[[nodiscard]] NetworkPart merge_parts(std::span<const NetworkPart* const> parts,
                                      TmmBuildReport& report) {
    MergedNodes merged = merge_nodes(parts, report);
    RowCollector rows(merged.part.node_numbers.size());
    RadiativeCollector radiative;
    for (std::size_t part = 0; part < parts.size(); ++part) {
        const NetworkPart& source = *parts[part];
        const auto& to_merged = merged.to_merged[part];
        for (std::size_t entry = 0; entry < source.conductance.size();
             ++entry) {
            rows.add(to_merged[static_cast<std::size_t>(
                         source.coupling_index_1[entry])],
                     to_merged[static_cast<std::size_t>(
                         source.coupling_index_2[entry])],
                     source.conductance[entry]);
        }
        for (std::size_t entry = 0; entry < source.radiative_conductance.size();
             ++entry) {
            radiative.add(to_merged[static_cast<std::size_t>(
                              source.radiative_index_1[entry])],
                          to_merged[static_cast<std::size_t>(
                              source.radiative_index_2[entry])],
                          source.radiative_conductance[entry]);
        }
    }
    rows.reduce_into(merged.part);
    radiative.reduce_into(merged.part);
    if (has_laws(parts)) {
        merge_shares(parts, merged.to_merged, merged.part);
    }
    return std::move(merged.part);
}

// A table that a law follows, checked as the formulas need it.
[[nodiscard]] const Table& bulk_table(const Parameters& parameters,
                                      const std::string& name,
                                      std::string_view quantity) {
    const Table* table = parameters.find_table(name);
    if (table == nullptr) {
        throw std::invalid_argument(
            std::format("build_tmm_from_gmm: the {} table '{}' is not in the "
                        "parameters",
                        quantity, name));
    }
    const LookupTable1D& lookup = table->lookup_table();
    const ExtrapolationMethod extrap = lookup.extrapolation_method();
    if ((extrap == ExtrapolationMethod::Linear) ||
        (extrap == ExtrapolationMethod::Periodic)) {
        throw std::invalid_argument(std::format(
            "build_tmm_from_gmm: the {} table '{}' extrapolates {}; use "
            "Constant or Throw",
            quantity, name,
            extrap == ExtrapolationMethod::Linear
                ? "linearly, which can give a negative value"
                : "periodically"));
    }
    for (Eigen::Index point = 0; point < lookup.y().size(); ++point) {
        if (!(lookup.y()(point) >= 0.0)) {
            throw std::invalid_argument(std::format(
                "build_tmm_from_gmm: the {} table '{}' gives {} "
                "at {} K; it must not be negative",
                quantity, name, lookup.y()(point), lookup.x()(point)));
        }
    }
    return *table;
}

// A table's value, held at its ends outside its range (also for a Throw
// table): the value a build writes before any solve.
[[nodiscard]] double held_value(const Table& table, double temperature) {
    const auto& x = table.lookup_table().x();
    return table.evaluate(std::clamp(temperature, x(0), x(x.size() - 1)));
}

// A table's largest value.
[[nodiscard]] double largest_value(const Table& table) {
    return table.lookup_table().y().maxCoeff();
}

// What a law's table gives: at one temperature, held at the ends, or its
// largest value.
enum class LawAt : std::uint8_t { TEMPERATURE, LARGEST };

// Every law of a part at one temperature or at its tables' largest values,
// its tables checked.
[[nodiscard]] std::vector<double> law_values(const Parameters& parameters,
                                             std::span<const BulkLaw> laws,
                                             LawAt at, double temperature) {
    const auto value = [&](const std::string& name, std::string_view quantity) {
        const Table& table = bulk_table(parameters, name, quantity);
        return at == LawAt::LARGEST ? largest_value(table)
                                    : held_value(table, temperature);
    };
    std::vector<double> values(laws.size(), 1.0);
    for (std::size_t index = 0; index < laws.size(); ++index) {
        const BulkLaw& law = laws[index];
        switch (law.kind) {
            case BulkLaw::Kind::CONSTANT:
                break;
            case BulkLaw::Kind::CONDUCTIVITY:
                values[index] = value(law.tables[0], "conductivity");
                break;
            case BulkLaw::Kind::SPECIFIC_HEAT:
                values[index] = value(law.tables[0], "specific-heat");
                break;
            case BulkLaw::Kind::THROUGH: {
                double resistance = 0.0;
                for (std::size_t layer = 0; layer < law.tables.size();
                     ++layer) {
                    const double thickness = law.thickness.at(layer);
                    if (thickness <= 0.0) {
                        continue;
                    }
                    resistance += thickness / (law.tables.at(layer).empty()
                                                   ? law.conductivity.at(layer)
                                                   : value(law.tables.at(layer),
                                                           "conductivity"));
                }
                values[index] = 1.0 / resistance;
                break;
            }
        }
    }
    return values;
}

// The sum of every target's shares, weight times law value, into `targets`
// (the targets without a share keep theirs).
void sum_shares(const BulkShares& shares, std::span<const double> values,
                std::span<double> targets) {
    for (std::size_t share = 0; share < shares.size(); ++share) {
        const auto target = static_cast<std::size_t>(shares.target[share]);
        if (share == 0 || shares.target[share - 1U] != shares.target[share]) {
            targets[target] = 0.0;
        }
        targets[target] += shares.weight[share] *
                           values[static_cast<std::size_t>(shares.law[share])];
    }
}

// Writes the value at `temperature` of every conductance and capacity that
// follows a table: the sum of its shares.
void evaluate_shares(const Parameters& parameters, NetworkPart& part,
                     double temperature) {
    const std::vector<double> values =
        law_values(parameters, part.laws, LawAt::TEMPERATURE, temperature);
    sum_shares(part.conductance_shares, values, part.conductance);
    sum_shares(part.capacity_shares, values, part.thermal_capacity);
}

// What min_conductance judges a conductance by: its value, or for one that
// follows a table its largest, each table at its largest value (a
// conductor small at the initial temperature may grow).
[[nodiscard]] std::vector<double> judged_conductances(
    const Parameters& parameters, const NetworkPart& part) {
    std::vector<double> judged = part.conductance;
    if (!part.conductance_shares.empty()) {
        sum_shares(part.conductance_shares,
                   law_values(parameters, part.laws, LawAt::LARGEST, 0.0),
                   judged);
    }
    return judged;
}

// A number as the formula templates read it back, exactly.
[[nodiscard]] std::string number_text(double value) {
    return std::format("{}", value);
}

// The expression of one share: its weight slot times its law. An in-plane
// conductivity is read at the mean of the two node temperatures, or as the
// table's mean between them, each layer through the sides at its own node's
// temperature, a specific heat at the node's.
[[nodiscard]] std::string share_text(const BulkLaw& law, std::size_t slot,
                                     ConductivityMean mean) {
    std::string weight = "{w" + std::to_string(slot) + "}";
    switch (law.kind) {
        case BulkLaw::Kind::CONSTANT:
            return weight;
        case BulkLaw::Kind::CONDUCTIVITY:
            return weight + " * " + law.tables[0] +
                   (mean == ConductivityMean::INTEGRAL ? "(T{a}, T{b})"
                                                       : "((T{a} + T{b}) / 2)");
        case BulkLaw::Kind::SPECIFIC_HEAT:
            return weight + " * " + law.tables[0] + "(T{a})";
        case BulkLaw::Kind::THROUGH:
            break;
    }
    constexpr std::array<std::string_view, 2> node_temperatures{"(T{a})",
                                                                "(T{b})"};
    std::string resistance;
    for (std::size_t layer = 0; layer < law.tables.size(); ++layer) {
        const double thickness = law.thickness.at(layer);
        if (thickness <= 0.0) {
            continue;
        }
        resistance += resistance.empty() ? "" : " + ";
        resistance += law.tables.at(layer).empty()
                          ? number_text(thickness / law.conductivity.at(layer))
                          : number_text(thickness) + " / " +
                                law.tables.at(layer) +
                                std::string(node_temperatures.at(layer));
    }
    return weight + " / (" + resistance + ")";
}

// What the formulas of a group of shares set.
enum class ShareTarget : std::uint8_t { CONDUCTANCE, CAPACITY };

// The formulas of one template: its expression, the node numbers and, per
// weight slot, the weights.
struct FormulaGroup {
    std::string expression;
    std::vector<NodeNum> first;
    std::vector<NodeNum> second;
    std::vector<std::vector<double>> weights;
};

// The formulas of all parts' shares, one group per expression: within a part
// a target's laws are looked up by their indices, and an expression is
// written once per part and set of laws.
class FormulaGroups {
  public:
    explicit FormulaGroups(ConductivityMean mean) : _mean(mean) {}

    void add_part(const NetworkPart& part, const BulkShares& shares,
                  ShareTarget kind) {
        std::map<std::vector<std::int32_t>, std::size_t> part_groups;
        std::vector<std::int32_t> laws;
        for (std::size_t begin = 0; begin < shares.size();) {
            std::size_t end = begin + 1U;
            while (end < shares.size() &&
                   shares.target[end] == shares.target[begin]) {
                ++end;
            }
            const auto run = std::span(shares.law).subspan(begin, end - begin);
            laws.assign(run.begin(), run.end());
            auto found = part_groups.find(laws);
            if (found == part_groups.end()) {
                found = part_groups.emplace(laws, group_of(part, laws)).first;
            }
            FormulaGroup& group = _groups[found->second];
            const auto target = static_cast<std::size_t>(shares.target[begin]);
            if (kind == ShareTarget::CONDUCTANCE) {
                group.first.push_back(
                    part.node_numbers[static_cast<std::size_t>(
                        part.coupling_index_1[target])]);
                group.second.push_back(
                    part.node_numbers[static_cast<std::size_t>(
                        part.coupling_index_2[target])]);
            } else {
                group.first.push_back(part.node_numbers[target]);
            }
            for (std::size_t share = begin; share < end; ++share) {
                group.weights[share - begin].push_back(shares.weight[share]);
            }
            begin = end;
        }
    }

    [[nodiscard]] const std::vector<FormulaGroup>& groups() const noexcept {
        return _groups;
    }

  private:
    // The group of these laws of `part`, made when new.
    [[nodiscard]] std::size_t group_of(const NetworkPart& part,
                                       std::span<const std::int32_t> laws) {
        std::string expression;
        for (std::size_t slot = 0; slot < laws.size(); ++slot) {
            expression +=
                (expression.empty() ? "" : " + ") +
                share_text(part.laws[static_cast<std::size_t>(laws[slot])],
                           slot, _mean);
        }
        const auto [found, added] =
            _by_expression.try_emplace(expression, _groups.size());
        if (added) {
            _groups.push_back(FormulaGroup{
                .expression = std::move(expression),
                .first = {},
                .second = {},
                .weights = std::vector<std::vector<double>>(laws.size())});
        }
        return found->second;
    }

    ConductivityMean _mean;
    std::vector<FormulaGroup> _groups;
    std::map<std::string, std::size_t> _by_expression;
};

// Adds the formulas of one kind, a template per group; returns how many.
[[nodiscard]] std::size_t add_groups(Formulas& formulas,
                                     std::span<const FormulaGroup> groups,
                                     ShareTarget kind, TmmBuildReport& report) {
    const bool conductances = kind == ShareTarget::CONDUCTANCE;
    std::size_t written = 0;
    std::size_t skipped = 0;
    std::string first_skip;
    for (const FormulaGroup& group : groups) {
        const std::string& expression = group.expression;
        std::vector<NodeSlot> nodes{{.name = "a", .values = group.first}};
        if (conductances) {
            nodes.push_back({.name = "b", .values = group.second});
        }
        std::vector<NumberSlot> numbers;
        numbers.reserve(group.weights.size());
        for (std::size_t slot = 0; slot < group.weights.size(); ++slot) {
            numbers.push_back({.name = "w" + std::to_string(slot),
                               .values = group.weights[slot]});
        }
        const GenerationReport generated = formulas.add_generated_formulas(
            Origin::conduction_builder,
            FormulaTemplate{.target = conductances ? "GL({a},{b})" : "C{a}",
                            .expression = expression},
            nodes, numbers);
        written += generated.added + generated.replaced;
        skipped += generated.kept_formula + generated.kept_value +
                   generated.failed.size();
        if (first_skip.empty() && !generated.failed.empty()) {
            first_skip = generated.failed.front().message;
        }
    }
    if (skipped > 0) {
        report_diagnostic(
            report, DiagnosticCode::TableFormulaSkipped, "",
            std::to_string(skipped) +
                (conductances ? " conductances" : " capacities") +
                " that follow a table got no formula (a value or a formula of "
                "the user or a file on the target, or a refused one" +
                (first_skip.empty() ? std::string() : ": " + first_skip) +
                "); they keep the value or the formula they have");
    }
    return written;
}

// Writes the formulas of every share, after the nodes and couplings they
// target, in place of every formula of origin conduction_builder.
void write_formulas(ThermalMathematicalModel& tmm,
                    std::span<const NetworkPart* const> order,
                    const TmmBuildOptions& options, TmmBuildReport& report) {
    Formulas& formulas = tmm.formulas();
    static_cast<void>(formulas.remove_formulas(Origin::conduction_builder));
    FormulaGroups conductances(options.conductivity_mean);
    FormulaGroups capacities(options.conductivity_mean);
    for (const NetworkPart* part : order) {
        conductances.add_part(*part, part->conductance_shares,
                              ShareTarget::CONDUCTANCE);
        capacities.add_part(*part, part->capacity_shares,
                            ShareTarget::CAPACITY);
    }
    report.conductance_formulas = add_groups(formulas, conductances.groups(),
                                             ShareTarget::CONDUCTANCE, report);
    report.capacity_formulas = add_groups(formulas, capacities.groups(),
                                          ShareTarget::CAPACITY, report);
    if ((report.conductance_formulas + report.capacity_formulas) > 0U) {
        SPDLOG_LOGGER_INFO(
            pycanha::get_logger(),
            "build_tmm_from_gmm: {} conductances and {} "
            "capacities follow bulk tables, in {} formula "
            "templates",
            report.conductance_formulas, report.capacity_formulas,
            conductances.groups().size() + capacities.groups().size());
    }
}

// Drops the conductances whose `judged` value is at or below the threshold,
// in place, with their shares.
void drop_weak_conductances(NetworkPart& part, std::span<const double> judged,
                            double threshold) {
    std::vector<std::int32_t> moved(
        part.conductance_shares.empty() ? 0U : part.conductance.size(), -1);
    std::size_t kept = 0;
    for (std::size_t entry = 0; entry < part.conductance.size(); ++entry) {
        if (judged[entry] <= threshold) {
            continue;
        }
        if (!moved.empty()) {
            moved[entry] = static_cast<std::int32_t>(kept);
        }
        part.coupling_index_1[kept] = part.coupling_index_1[entry];
        part.coupling_index_2[kept] = part.coupling_index_2[entry];
        part.conductance[kept] = part.conductance[entry];
        ++kept;
    }
    part.coupling_index_1.resize(kept);
    part.coupling_index_2.resize(kept);
    part.conductance.resize(kept);
    if (moved.empty()) {
        return;
    }
    BulkShares shares;
    const BulkShares& old = part.conductance_shares;
    for (std::size_t share = 0; share < old.size(); ++share) {
        const std::int32_t entry =
            moved[static_cast<std::size_t>(old.target[share])];
        if (entry >= 0) {
            shares.push_back(entry, old.law[share], old.weight[share]);
        }
    }
    part.conductance_shares = std::move(shares);
}

void add_part_report(TmmBuildReport& report, const TmmBuildReport& part) {
    report.items_processed += part.items_processed;
    report.items_skipped += part.items_skipped;
    report.face_pair_links_computed += part.face_pair_links_computed;
    report.face_pairs_cut += part.face_pairs_cut;
    report.face_pairs_removed += part.face_pairs_removed;
    report.links_removed += part.links_removed;
    report.links_trimmed += part.links_trimmed;
    report.non_geometric_nodes += part.non_geometric_nodes;
    report.volume_nodes += part.volume_nodes;
    report.interface_conductors += part.interface_conductors;
    report.diagnostics.insert(report.diagnostics.end(),
                              part.diagnostics.begin(), part.diagnostics.end());
}

// The parts with nodes, by their first node number; empty when their numbers
// interleave, so that they cannot simply be appended one after the other.
[[nodiscard]] std::vector<const NetworkPart*> append_order(
    std::span<const NetworkPart* const> parts) {
    std::vector<const NetworkPart*> order;
    std::ranges::copy_if(
        parts, std::back_inserter(order),
        [](const NetworkPart* part) { return !part->node_numbers.empty(); });
    std::ranges::stable_sort(order, {}, [](const NetworkPart* part) {
        return part->node_numbers.front();
    });
    for (std::size_t entry = 1; entry < order.size(); ++entry) {
        if (order[entry - 1U]->node_numbers.back() >=
            order[entry]->node_numbers.front()) {
            return {};
        }
    }
    return order;
}

// Every node is an append at the end of the diffusive block, every part's
// couplings one chunk of a single append.
void write_parts(ThermalMathematicalModel& tmm,
                 std::span<const NetworkPart* const> order,
                 const TmmBuildOptions& options, TmmBuildReport& report) {
    Nodes& nodes = tmm.nodes();
    const std::size_t total_nodes =
        std::accumulate(order.begin(), order.end(), std::size_t{0},
                        [](std::size_t sum, const NetworkPart* part) {
                            return sum + part->node_numbers.size();
                        });
    nodes.reserve(to_idx(total_nodes));
    std::vector<CouplingChunk> chunks;
    std::int32_t offset = 0;
    // Every node starts at the initial temperature, given in the batch so
    // that the temperature is the builder's.
    std::vector<double> temperature;
    for (const NetworkPart* part : order) {
        temperature.assign(part->node_numbers.size(),
                           options.initial_temperature);
        report.nodes_created +=
            nodes
                .add_nodes(NodeBatch{.type = 'D',
                                     .numbers = part->node_numbers,
                                     .temperature = temperature,
                                     .capacity = part->thermal_capacity,
                                     .fx = part->position_x,
                                     .fy = part->position_y,
                                     .fz = part->position_z,
                                     .source = Origin::conduction_builder})
                .accepted;
        chunks.push_back(CouplingChunk{.idx_1 = part->coupling_index_1,
                                       .idx_2 = part->coupling_index_2,
                                       .values = part->conductance,
                                       .offset = offset});
        offset += static_cast<std::int32_t>(part->node_numbers.size());
    }
    report.conductors_created =
        tmm.conductive_couplings()
            .append_couplings(chunks, Origin::conduction_builder)
            .accepted;
}

// The network merged into a tmm that holds one already: what the builder made
// before and no longer makes goes, the rest stays as the options say.
void merge_into_tmm(ThermalMathematicalModel& tmm,
                    std::span<const NetworkPart* const> order,
                    const TmmBuildOptions& options, TmmBuildReport& report) {
    const std::size_t largest =
        std::accumulate(order.begin(), order.end(), std::size_t{0},
                        [](std::size_t most, const NetworkPart* part) {
                            return std::max(most, part->node_numbers.size());
                        });
    // Every new node starts at the initial temperature; a node already there
    // keeps its own.
    const std::vector<double> temperature(largest, options.initial_temperature);
    std::vector<NodeBatch> batches;
    std::vector<CouplingChunk> chunks;
    batches.reserve(order.size());
    chunks.reserve(order.size());
    std::int32_t offset = 0;
    for (const NetworkPart* part : order) {
        const std::size_t count = part->node_numbers.size();
        batches.push_back(NodeBatch{
            .type = 'D',
            .numbers = part->node_numbers,
            .temperature = std::span<const double>(temperature).first(count),
            .capacity = part->thermal_capacity,
            .fx = part->position_x,
            .fy = part->position_y,
            .fz = part->position_z,
            .source = Origin::conduction_builder});
        chunks.push_back(CouplingChunk{.idx_1 = part->coupling_index_1,
                                       .idx_2 = part->coupling_index_2,
                                       .values = part->conductance,
                                       .offset = offset});
        offset += static_cast<std::int32_t>(count);
        report.nodes_created += count;
        report.conductors_created += part->conductance.size();
    }
    report.existing = pycanha::detail::merge_generated_network(
        tmm, batches, chunks, Origin::conduction_builder, options.existing,
        "build_tmm_from_gmm");
}

// Sets to 0 the radiative couplings an earlier build made, so that those the
// build no longer makes couple nothing. They stay stored: no structure
// changes for them.
void clear_built_radiative(RadiativeCouplings& couplings) {
    CouplingMatrices& matrices = couplings.matrices();
    for (const CouplingBlock block :
         {CouplingBlock::dd, CouplingBlock::db, CouplingBlock::bb}) {
        const std::span<double> values = matrices.value_storage(block).values;
        const std::span<const Origin> origins =
            matrices.sources(block).laid_out();
        for (std::size_t entry = 0; entry < values.size(); ++entry) {
            if (pycanha::detail::origin_in(origins[entry]) ==
                Origin::conduction_builder) {
                values[entry] = 0.0;
            }
        }
    }
}

// The radiative conductors, by node number. In a tmm that held a network
// already, a value of the user or a file on one of them is treated as
// options.existing says.
void write_radiative(ThermalMathematicalModel& tmm,
                     std::span<const NetworkPart* const> order,
                     const TmmBuildOptions& options, TmmBuildReport& report) {
    std::vector<NodeNum> first;
    std::vector<NodeNum> second;
    std::vector<double> values;
    for (const NetworkPart* part : order) {
        for (std::size_t entry = 0; entry < part->radiative_conductance.size();
             ++entry) {
            first.push_back(part->node_numbers[static_cast<std::size_t>(
                part->radiative_index_1[entry])]);
            second.push_back(part->node_numbers[static_cast<std::size_t>(
                part->radiative_index_2[entry])]);
            values.push_back(part->radiative_conductance[entry]);
        }
    }
    RadiativeCouplings& couplings = tmm.radiative_couplings();
    if (report.existing.merged) {
        clear_built_radiative(couplings);
    }
    if (values.empty()) {
        return;
    }
    if (report.existing.merged) {
        const Nodes& nodes = tmm.nodes();
        const Index num_nodes = nodes.get_num_nodes();
        std::vector<Eigen::Triplet<double>> pairs;
        pairs.reserve(values.size());
        for (std::size_t entry = 0; entry < values.size(); ++entry) {
            const auto index_1 = nodes.get_idx_from_node_num(first[entry]);
            const auto index_2 = nodes.get_idx_from_node_num(second[entry]);
            if (index_1.has_value() && index_2.has_value()) {
                pairs.emplace_back(
                    static_cast<int>(std::min(*index_1, *index_2)),
                    static_cast<int>(std::max(*index_1, *index_2)), 0.0);
            }
        }
        Eigen::SparseMatrix<double, Eigen::RowMajor> made(num_nodes, num_nodes);
        made.setFromTriplets(pairs.begin(), pairs.end());
        made.makeCompressed();
        const ExistingCouplingReport existing =
            pycanha::detail::claim_radiative_couplings(
                tmm, made, Origin::conduction_builder,
                ExistingCouplingOptions{.values = options.existing.values});
        report.existing.user_values_kept += existing.user_values_kept;
        report.existing.file_values_kept += existing.file_values_kept;
        report.existing.values_replaced += existing.values_replaced;
        report.existing.formulas_deleted += existing.formulas_deleted;
    }
    report.radiative_conductors_created =
        couplings
            .add_couplings(first, second, values, CouplingMerge::OVERWRITE,
                           Origin::conduction_builder)
            .accepted;
}

// Nodes a cut left without any conductor.
void report_uncoupled_nodes(std::span<const NetworkPart* const> order,
                            TmmBuildReport& report) {
    QuotedNodes isolated;
    for (const NetworkPart* part : order) {
        if (order.size() > 1U && part->report.links_removed == 0) {
            continue;
        }
        std::vector<bool> coupled(part->node_numbers.size(), false);
        for (std::size_t entry = 0; entry < part->conductance.size(); ++entry) {
            coupled[static_cast<std::size_t>(part->coupling_index_1[entry])] =
                true;
            coupled[static_cast<std::size_t>(part->coupling_index_2[entry])] =
                true;
        }
        for (std::size_t local = 0; local < coupled.size(); ++local) {
            if (!coupled[local]) {
                isolated.add(part->node_numbers[local]);
            }
        }
    }
    if (isolated.count() > 0) {
        report_diagnostic(
            report, DiagnosticCode::UncoupledNodes, "",
            std::to_string(isolated.count()) +
                " nodes of cut items have no conductive coupling left (" +
                isolated.text() +
                "); a steady-state solve is singular unless something else "
                "attaches them");
    }
}

// The summary line of a build into a tmm that was not empty, at WARN when
// data of the user or a file was replaced, deleted or dropped.
void log_merge(const TmmBuildReport& report, const TmmBuildOptions& options,
               std::size_t dropped) {
    const ExistingDataReport& existing = report.existing;
    const bool replaced_all =
        options.existing.values == ExistingValues::replace_all &&
        (existing.values_replaced > 0U || existing.formulas_deleted > 0U);
    const bool warn =
        dropped > 0U || replaced_all || existing.lost_items_dropped > 0U;
    constexpr const char* format =
        "Rebuilt tmm from gmm{} - {} items ({} skipped), {} nodes (+{} -{}), "
        "{} conductors (+{} -{}); {} user and {} file values kept, {} "
        "replaced, {} formulas deleted, {} lost items dropped; {} of {} "
        "diagnostics report something dropped or assumed";
    const char* const how = existing.in_place ? " in place" : "";
    if (!warn) {
        SPDLOG_LOGGER_INFO(
            pycanha::get_logger(), format, how, report.items_processed,
            report.items_skipped, report.nodes_created, existing.nodes_added,
            existing.nodes_removed, report.conductors_created,
            existing.couplings_added, existing.couplings_removed,
            existing.user_values_kept, existing.file_values_kept,
            existing.values_replaced, existing.formulas_deleted,
            existing.lost_items_dropped, dropped, report.diagnostics.size());
        return;
    }
    SPDLOG_LOGGER_WARN(
        pycanha::get_logger(), format, how, report.items_processed,
        report.items_skipped, report.nodes_created, existing.nodes_added,
        existing.nodes_removed, report.conductors_created,
        existing.couplings_added, existing.couplings_removed,
        existing.user_values_kept, existing.file_values_kept,
        existing.values_replaced, existing.formulas_deleted,
        existing.lost_items_dropped, dropped, report.diagnostics.size());
}

// Every diagnostic, then one summary line at the severity of the worst: a
// clean build stays off the console, one that dropped or assumed something
// announces itself there and points at the detail already recorded above.
void log_build(const TmmBuildReport& report, const TmmBuildOptions& options) {
    for (const BuildDiagnostic& diagnostic : report.diagnostics) {
        detail::log_diagnostic(diagnostic);
    }
    const auto dropped = static_cast<std::size_t>(std::ranges::count_if(
        report.diagnostics, [](const BuildDiagnostic& diagnostic) {
            return !detail::is_benign(diagnostic.code);
        }));
    if (report.existing.merged) {
        log_merge(report, options, dropped);
        return;
    }
    if (dropped == 0U) {
        SPDLOG_LOGGER_INFO(pycanha::get_logger(),
                           "Built tmm from gmm - {} items ({} skipped), {} "
                           "nodes, {} conductors; no issues",
                           report.items_processed, report.items_skipped,
                           report.nodes_created, report.conductors_created);
        return;
    }
    SPDLOG_LOGGER_WARN(
        pycanha::get_logger(),
        "Built tmm from gmm - {} items ({} skipped), {} nodes, {} "
        "conductors; {} of {} diagnostics report something dropped or "
        "assumed",
        report.items_processed, report.items_skipped, report.nodes_created,
        report.conductors_created, dropped, report.diagnostics.size());
}

}  // namespace

TmmBuildReport commit_network_parts(ThermalMathematicalModel& tmm,
                                    std::span<const NetworkPart> parts,
                                    const TmmBuildOptions& options) {
    std::vector<const NetworkPart*> pointers(parts.size());
    std::ranges::transform(parts, pointers.begin(),
                           [](const NetworkPart& part) { return &part; });
    return commit_network_parts(tmm, pointers, options);
}

TmmBuildReport commit_network_parts(ThermalMathematicalModel& tmm,
                                    std::span<const NetworkPart* const> parts,
                                    const TmmBuildOptions& options) {
    // An empty tmm is written straight from the parts; one that holds a
    // network already is merged with it.
    const bool empty =
        tmm.nodes().get_num_nodes() == 0 &&
        tmm.conductive_couplings().matrices().get_num_total_couplings() == 0;

    TmmBuildReport report;
    for (const NetworkPart* part : parts) {
        add_part_report(report, part->report);
    }

    // Parts whose numbers do not interleave are written as they are; the
    // others are merged into one first. What follows a table gets its value
    // at the initial temperature before anything is written, which also
    // checks the tables.
    const bool laws = has_laws(parts);
    std::vector<const NetworkPart*> order = append_order(parts);
    NetworkPart merged;
    std::vector<NetworkPart> evaluated;
    if (order.empty() || options.min_conductance > 0.0) {
        merged = merge_parts(parts, report);
        if (laws) {
            evaluate_shares(tmm.parameters(), merged,
                            options.initial_temperature);
        }
        const std::vector<double> judged =
            judged_conductances(tmm.parameters(), merged);
        drop_weak_conductances(merged, judged, options.min_conductance);
        order.assign(1U, &merged);
    } else if (laws) {
        // The parts are the caller's: those with laws are copied to take
        // their values. Reserved first, so the pointers into it stay valid.
        evaluated.reserve(static_cast<std::size_t>(std::ranges::count_if(
            order,
            [](const NetworkPart* part) { return !part->laws.empty(); })));
        for (const NetworkPart*& part : order) {
            if (!part->laws.empty()) {
                evaluated.push_back(*part);
                evaluate_shares(tmm.parameters(), evaluated.back(),
                                options.initial_temperature);
                part = &evaluated.back();
            }
        }
    }
    if (empty) {
        write_parts(tmm, order, options, report);
    } else {
        merge_into_tmm(tmm, order, options, report);
    }
    if (report.links_removed > 0) {
        report_uncoupled_nodes(order, report);
    }
    write_radiative(tmm, order, options, report);
    write_formulas(tmm, order, options, report);
    log_build(report, options);
    return report;
}

// ---------------------------------------------------------------------------
// Node areas
// ---------------------------------------------------------------------------

namespace {

[[nodiscard]] bool has_faces(const gmm::GeometryItem& item) {
    return gmm::FacePairGeometryEvaluator(item.primitive(), item.thermal_mesh())
        .is_supported();
}

// The triangulated area of each face of a mesh.
[[nodiscard]] std::vector<double> triangulated_face_areas(
    const gmm::TriMeshD& mesh) {
    std::vector<double> face_area(mesh.nf(), 0.0);
    for (Eigen::Index triangle = 0; triangle < mesh.triangles.rows();
         ++triangle) {
        const auto corners = mesh.triangles.row(triangle);
        const Point3D vertex_0 = mesh.vertices.row(to_idx(corners(0)));
        const Point3D vertex_1 = mesh.vertices.row(to_idx(corners(1)));
        const Point3D vertex_2 = mesh.vertices.row(to_idx(corners(2)));
        face_area[to_sizet(to_idx(mesh.face_ids(triangle)))] +=
            0.5 * (vertex_1 - vertex_0).cross(vertex_2 - vertex_0).norm();
    }
    return face_area;
}

// The area of each face pair a cut leaves in part (on the side-1 face of
// `face_area`, the cut triangulation's) as its exact area times the share of
// a samples x samples grid of its points that the cuts keep.
void sample_cut_areas(const gmm::detail::ResolvedTarget& target,
                      std::size_t samples, std::vector<double>& face_area) {
    const gmm::GeometryItem& item = target.item;
    const std::vector<double> uncut = triangulated_face_areas(item.mesh());
    std::vector<double> fraction(face_area.size() / 2U, 0.0);
    for (std::size_t face_pair = 0; face_pair < fraction.size(); ++face_pair) {
        const double whole =
            uncut[2U * face_pair] + uncut[(2U * face_pair) + 1U];
        fraction[face_pair] = whole > 0.0 ? (face_area[2U * face_pair] +
                                             face_area[(2U * face_pair) + 1U]) /
                                                whole
                                          : 0.0;
    }
    const std::vector<std::uint8_t> sampled = detail::partly_cut(fraction);
    detail::sample_cut_fractions(target, samples, fraction);
    const gmm::FacePairGeometryEvaluator geometry(item.primitive(),
                                                  item.thermal_mesh());
    const std::size_t dir1_face_pairs =
        item.thermal_mesh().get_dir1_mesh().size() - 1U;
    for (std::size_t face_pair = 0; face_pair < fraction.size(); ++face_pair) {
        if (sampled[face_pair] == 0U) {
            continue;
        }
        face_area[2U * face_pair] =
            fraction[face_pair] *
            geometry(static_cast<MeshIndex>(face_pair % dir1_face_pairs),
                     static_cast<MeshIndex>(face_pair / dir1_face_pairs))
                .area;
        face_area[(2U * face_pair) + 1U] = 0.0;
    }
}

// The area of each face pair, handed to the node of each active side.
void collect_face_areas(
    std::span<const double> face_area, const gmm::TriMeshD& mesh,
    const gmm::ThermalMesh& thermal_mesh,
    std::vector<std::pair<NodeNum, double>>& contributions) {
    for (std::size_t face = 0; face + 1U < face_area.size(); face += 2U) {
        // The triangles carry the side-1 face id; both sides share them.
        const double area = face_area[face] + face_area[face + 1U];
        for (const unsigned side : {1U, 2U}) {
            const NodeNum node = mesh.node_numbers(to_idx(face + side - 1U));
            if (area > 0.0 && node != NO_NODE &&
                thermal_mesh.is_side_active(side)) {
                contributions.emplace_back(node, area);
            }
        }
    }
}

// The exact area of each face pair of an uncut item, from its definition
// rather than its triangulation (which falls short on a curved surface by
// the tessellation error), handed to the node of each active side. The
// capacity of the same face pair is built from the same exact area.
void collect_exact_face_areas(
    const gmm::GeometryItem& item,
    std::vector<std::pair<NodeNum, double>>& contributions) {
    const gmm::ThermalMesh& thermal_mesh = item.thermal_mesh();
    const gmm::FacePairGeometryEvaluator geometry(item.primitive(),
                                                  thermal_mesh);
    const auto dir1_face_pairs =
        static_cast<MeshIndex>(thermal_mesh.get_dir1_mesh().size() - 1U);
    const auto dir2_face_pairs =
        static_cast<MeshIndex>(thermal_mesh.get_dir2_mesh().size() - 1U);
    for (MeshIndex j = 0; j < dir2_face_pairs; ++j) {
        for (MeshIndex i = 0; i < dir1_face_pairs; ++i) {
            const double area = geometry(i, j).area;
            for (const unsigned side : {1U, 2U}) {
                const NodeNum start = side == 1U
                                          ? thermal_mesh.get_node1_start()
                                          : thermal_mesh.get_node2_start();
                if (area > 0.0 && start >= 0 &&
                    thermal_mesh.is_side_active(side)) {
                    contributions.emplace_back(thermal_mesh.node_of(i, j, side),
                                               area);
                }
            }
        }
    }
}

}  // namespace

BulkReport assign_node_areas(ThermalModel& model) {
    return assign_node_areas(model, TmmBuildOptions{});
}

BulkReport assign_node_areas(ThermalModel& model,
                             const TmmBuildOptions& options) {
    const gmm::GeometryGroup& root = *model.gmm().root_group();
    const auto targets = gmm::detail::collect_targets(root, root.transform());

    // Cut targets are meshed (and sampled) in parallel: their area is what the
    // cut leaves of the triangulation, or of the sample grid. An uncut one
    // needs no mesh, its face pairs' areas being exact. Sampling reads the
    // item's cached triangulation, which filling mutates, so it is made here
    // first.
    std::vector<gmm::TriMeshD> cut_meshes(targets.size());
    std::vector<std::vector<double>> cut_areas(targets.size());
    std::vector<std::size_t> cut_targets;
    for (std::size_t target = 0; target < targets.size(); ++target) {
        const gmm::GeometryItem& item = targets[target].item;
        if (!has_faces(item) || targets[target].cutters.empty()) {
            continue;
        }
        if (options.cut_area_samples > 0U) {
            static_cast<void>(item.mesh());
        }
        cut_targets.push_back(target);
    }
    utils::parallel_for_index(
        cut_targets.size(), utils::workers_for(cut_targets.size()),
        [&](std::size_t entry) {
            const std::size_t target = cut_targets[entry];
            cut_meshes[target] = gmm::detail::mesh_target(targets[target]);
            cut_areas[target] = triangulated_face_areas(cut_meshes[target]);
            if (options.cut_area_samples > 0U) {
                sample_cut_areas(targets[target], options.cut_area_samples,
                                 cut_areas[target]);
            }
        });

    std::vector<std::pair<NodeNum, double>> contributions;
    for (std::size_t target = 0; target < targets.size(); ++target) {
        const gmm::GeometryItem& item = targets[target].item;
        if (!has_faces(item)) {
            continue;
        }
        if (targets[target].cutters.empty()) {
            collect_exact_face_areas(item, contributions);
        } else {
            collect_face_areas(cut_areas[target], cut_meshes[target],
                               item.thermal_mesh(), contributions);
        }
    }

    // Summed per node, in target order.
    std::ranges::stable_sort(contributions, {},
                             [](const auto& entry) { return entry.first; });
    std::vector<NodeNum> node_nums;
    std::vector<double> areas;
    for (const auto& [node, area] : contributions) {
        if (!node_nums.empty() && node_nums.back() == node) {
            areas.back() += area;
        } else {
            node_nums.push_back(node);
            areas.push_back(area);
        }
    }
    // A builder value: an area the user or a file set stays.
    return model.tmm().nodes().set_values(NodeAttribute::A, node_nums, areas,
                                          Origin::conduction_builder);
}

}  // namespace pycanha::conduction
