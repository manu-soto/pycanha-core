#include "pycanha-core/radiative/retracer.hpp"

#include <spdlog/common.h>
#include <spdlog/spdlog.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "cutoff_impl.hpp"
#include "gebhart_condensed.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/geometrymodel.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/cutoff.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/solvers/retracer.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "retracer_network.hpp"

namespace pycanha::radiative {

namespace {

// The temperature of a face without a node [K].
constexpr double no_node_temperature = 273.15;
// retrace_d_emissivity is relative to the emissivity at the last trace, or to
// this when the emissivity is lower.
constexpr double relative_emissivity_floor = 0.01;
// The sum of the IR properties may exceed 1 by this much, as the scene
// allows for its single-precision rows.
constexpr double property_sum_slack = 1e-9;
// A face row for a face without a material; never read by the kernels,
// valid for the scene's checks.
constexpr std::array<float, 6> black_row{1.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F};

// The configuration of the accumulator, which holds face rows. The retracer
// writes node couplings, so it applies the coupling cut-off to the node
// couplings it reduces each trace to (trace_nodes()), where a pair goes or
// stays whole, and keeps it off here.
AccumConfig face_rows(AccumConfig config) {
    detail::validate_cutoff(config.cutoff);
    config.cutoff = CouplingCutoff{};
    return config;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start)
        .count();
}

}  // namespace

RadiativeRetracer::RowState RadiativeRetracer::row_state(PatternState state) {
    switch (state) {
        case PatternState::LOW:
            return RowState::LOW;
        case PatternState::MID:
            return RowState::MID;
        case PatternState::HIGH:
            break;
    }
    return RowState::HIGH;
}

RadiativeRetracer::Geometry RadiativeRetracer::read_geometry(
    const gmm::GeometryModel* gmm) {
    if (gmm == nullptr) {
        throw std::invalid_argument(
            "RadiativeRetracer: the geometry model is null");
    }
    const MaterialTable table = gmm->material_table();
    const auto& node_numbers = gmm->mesh().node_numbers;
    const auto num_faces = static_cast<std::size_t>(table.num_faces());
    if (num_faces == 0) {
        throw std::invalid_argument(
            "RadiativeRetracer: the geometry model has no faces");
    }

    Geometry geometry;
    geometry.face_nodes.assign(node_numbers.begin(), node_numbers.end());
    geometry.face_nodes.resize(num_faces, gmm::NO_NODE);
    geometry.face_materials.assign(table.face_material.begin(),
                                   table.face_material.end());
    geometry.face_active.assign(table.face_active.begin(),
                                table.face_active.end());
    geometry.materials.resize(static_cast<std::size_t>(table.num_materials()));
    for (std::size_t row = 0; row < geometry.materials.size(); ++row) {
        Material& material = geometry.materials[row];
        for (std::size_t dof = 0; dof < material.properties.size(); ++dof) {
            material.properties.at(dof) = table.properties(
                static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(dof));
        }
        if (row < table.emissivity_ir_tables.size()) {
            material.emissivity_table = table.emissivity_ir_tables[row];
        }
    }

    // One row per face, so that every face can take its own temperature.
    MaterialTable& rows = geometry.rows;
    rows.properties.resize(table.num_faces(), 6);
    rows.face_material = Eigen::VectorXi::Constant(table.num_faces(), -1);
    rows.face_active = table.face_active;
    for (std::size_t face = 0; face < num_faces; ++face) {
        const auto row = static_cast<Eigen::Index>(face);
        const int material = geometry.face_materials[face];
        const std::array<float, 6>& values =
            material < 0
                ? black_row
                : geometry.materials[static_cast<std::size_t>(material)]
                      .properties;
        if (material >= 0) {
            rows.face_material(row) = static_cast<int>(face);
        }
        for (std::size_t dof = 0; dof < values.size(); ++dof) {
            rows.properties(row, static_cast<Eigen::Index>(dof)) =
                values.at(dof);
        }
    }
    return geometry;
}

RadiativeRetracer::RadiativeRetracer(
    Device& device, const std::shared_ptr<const gmm::GeometryModel>& gmm,
    std::shared_ptr<ThermalMathematicalModel> tmm, NodeNum space_node,
    RetracerOptions options)
    : _tmm(std::move(tmm)),
      _space_node(space_node),
      _options(std::move(options)),
      // Refuses a null geometry, so the scene below has one.
      _geometry(read_geometry(gmm.get())),
      _scene(device, gmm->mesh_parts(), _geometry.rows),
      _accumulator(_scene, Band::IR, face_rows(_options.accum)) {
    if (_tmm == nullptr) {
        throw std::invalid_argument(
            "RadiativeRetracer: the thermal model is null");
    }
    const auto negative = [](double threshold) { return !(threshold >= 0.0); };
    const bool refused = std::visit(
        [&negative](const auto& thresholds) {
            if constexpr (std::is_same_v<std::decay_t<decltype(thresholds)>,
                                         double>) {
                return negative(thresholds);
            } else {
                return std::ranges::any_of(thresholds,
                                           [&negative](const auto& entry) {
                                               return negative(entry.second);
                                           });
            }
        },
        _options.retrace_dT);
    if (refused) {
        throw std::invalid_argument(
            "RadiativeRetracer: retrace_dT must not be negative");
    }
    if (_options.retrace_d_emissivity.has_value() &&
        negative(*_options.retrace_d_emissivity)) {
        throw std::invalid_argument(
            "RadiativeRetracer: retrace_d_emissivity must not be negative");
    }
}

RadiativeRetracer::~RadiativeRetracer() = default;

void RadiativeRetracer::initialize() {
    const auto start = std::chrono::steady_clock::now();
    _fit.reset();
    _statistics = RetracerStatistics{};
    _overflow = SparseMatrix();
    _load.clear();
    _gebhart.reset();
    check_model();
    const std::vector<const Table*> tables = resolve_tables();
    build_checks();
    if (_options.method == RetraceMethod::GEBHART) {
        prepare_gebhart();
    }

    const bool tabled = std::ranges::any_of(
        _geometry.materials,
        [](const Material& material) { return material.view.has_value(); });
    std::vector<SparseMatrix> traces;
    if (tabled) {
        // Without a table every state has the rows of the current one.
        std::ranges::transform(_options.pattern_states,
                               std::back_inserter(traces),
                               [this](PatternState state) {
                                   return couplings_at(row_state(state));
                               });
    }
    traces.push_back(couplings_at(RowState::CURRENT));
    _statistics.initialize_traces = _options.method == RetraceMethod::GEBHART
                                        ? 1
                                        : static_cast<int>(traces.size());
    _statistics.traces = _statistics.initialize_traces;

    std::vector<const SparseMatrix*> patterns(traces.size());
    std::ranges::transform(traces, patterns.begin(),
                           [](const SparseMatrix& trace) { return &trace; });
    const auto num_nodes = static_cast<Index>(_tmm->nodes().T_vector.size());
    _statistics.existing = detail::prepare_couplings(
        *_tmm, detail::pattern_union(patterns, num_nodes), _options.existing);
    write_couplings(traces.back());
    store_trace_temperatures();

    _statistics.pattern_couplings =
        _tmm->network().radiative_matrices().get_num_total_couplings();
    _fit = std::make_unique<const detail::ModelFit>(*_tmm, tables);
    _statistics.initialize_time = seconds_since(start);
    log_initialize(_statistics.initialize_time);
}

// One line at INFO, or at WARN when every value of the user or a file that
// the traces met was replaced or a formula deleted.
void RadiativeRetracer::log_initialize(double seconds) const {
    const ExistingCouplingReport& existing = _statistics.existing;
    const bool warn =
        _options.existing.values == ExistingValues::replace_all &&
        (existing.values_replaced > 0U || existing.formulas_deleted > 0U);
    SPDLOG_LOGGER_CALL(
        get_logger(), warn ? spdlog::level::warn : spdlog::level::info,
        "RadiativeRetracer initialized: {} traces, {} radiative couplings, {} "
        "checked nodes, {:.3g} s; {} user and {} file values kept, {} "
        "replaced, {} formulas deleted",
        _statistics.initialize_traces, _statistics.pattern_couplings,
        _checked.size(), seconds, existing.user_values_kept,
        existing.file_values_kept, existing.values_replaced,
        existing.formulas_deleted);
}

bool RadiativeRetracer::is_initialized() const noexcept {
    return _fit != nullptr && _fit->changed(*_tmm).empty();
}

void RadiativeRetracer::check_model() {
    ThermalNetwork& network = _tmm->network();
    network.synchronize_structure();
    const Nodes& nodes = _tmm->nodes();
    const auto space_index = nodes.get_idx_from_node_num(_space_node);
    if (!space_index.has_value()) {
        throw std::invalid_argument(std::format(
            "RadiativeRetracer: the space node {} is not in the thermal model",
            _space_node));
    }
    _space_index = *space_index;

    const std::size_t num_faces = _geometry.face_nodes.size();
    _face_index.assign(num_faces, -1);
    std::int64_t without_node = 0;
    for (std::size_t face = 0; face < num_faces; ++face) {
        // An inactive face emits nothing and absorbs every ray that hits it,
        // so it gives no coupling to its node, which may not exist.
        if (!_geometry.face_active[face]) {
            continue;
        }
        const NodeNum node = _geometry.face_nodes[face];
        if (node == gmm::NO_NODE) {
            ++without_node;
            continue;
        }
        const auto index = nodes.get_idx_from_node_num(node);
        if (!index.has_value()) {
            throw std::invalid_argument(std::format(
                "RadiativeRetracer: node {} of face {} is not in the thermal "
                "model",
                node, face));
        }
        _face_index[face] = *index;
    }
    _statistics.faces_without_node = without_node;
    if (without_node > 0) {
        SPDLOG_LOGGER_WARN(
            get_logger(),
            "RadiativeRetracer: {} active faces have no node; their optical "
            "properties are taken at {} K and their couplings dropped",
            without_node, no_node_temperature);
    }
}

std::vector<const Table*> RadiativeRetracer::resolve_tables() {
    const Parameters& parameters = _tmm->parameters();
    _table_changes.clear();
    std::vector<const Table*> tables;
    for (Material& material : _geometry.materials) {
        material.view.reset();
        if (material.emissivity_table.empty()) {
            continue;
        }
        const Table* table = parameters.find_table(material.emissivity_table);
        if (table == nullptr) {
            throw std::invalid_argument(std::format(
                "RadiativeRetracer: the emissivity table '{}' is not in the "
                "parameters",
                material.emissivity_table));
        }
        const LookupTable1D& lookup = table->lookup_table();
        if (lookup.extrapolation_method() == ExtrapolationMethod::Linear) {
            throw std::invalid_argument(std::format(
                "RadiativeRetracer: the emissivity table '{}' extrapolates "
                "linearly, which can leave [0, 1]; use Constant or Throw",
                material.emissivity_table));
        }
        if (lookup.extrapolation_method() == ExtrapolationMethod::Periodic) {
            throw std::invalid_argument(std::format(
                "RadiativeRetracer: the emissivity table '{}' is periodic in "
                "the temperature; use Constant or Throw",
                material.emissivity_table));
        }
        // Between breakpoints a table stays within its breakpoint values,
        // and outside them it holds the end values or throws, so checking
        // the breakpoints checks every temperature.
        const double others = static_cast<double>(material.properties[1]) +
                              static_cast<double>(material.properties[2]);
        const auto& x = lookup.x();
        const auto& y = lookup.y();
        Eigen::Index low = 0;
        Eigen::Index high = 0;
        for (Eigen::Index point = 0; point < y.size(); ++point) {
            const double emissivity = y(point);
            const bool in_range = emissivity >= 0.0 && emissivity <= 1.0;
            if (!in_range || emissivity + others > 1.0 + property_sum_slack) {
                throw std::invalid_argument(std::format(
                    "RadiativeRetracer: the emissivity table '{}' gives {} at "
                    "{} K: the emissivity must be in [0, 1] and, with the IR "
                    "specular reflectance and transmissivity ({}), add up to "
                    "at most 1",
                    material.emissivity_table, emissivity, x(point), others));
            }
            low = emissivity < y(low) ? point : low;
            high = emissivity > y(high) ? point : high;
        }
        material.low_temperature = x(low);
        material.high_temperature = x(high);
        material.view = table->view(parameters.time_ptr());
        // set_table_values() edits a table in place, without a change of
        // structure: its change counter tells.
        const std::uint64_t* changed =
            pycanha::detail::ParameterAccess::changed(*table);
        if (std::ranges::find(_table_changes, changed) ==
            _table_changes.end()) {
            _table_changes.push_back(changed);
        }
        tables.push_back(table);
    }
    return tables;
}

std::map<Index, std::vector<pycanha::detail::TableView>>
RadiativeRetracer::checkable_nodes() const {
    // A trace reads the temperatures only through the tabled emissivities
    // (fill_rows), so the couplings follow the temperatures of the nodes
    // owning an active face with a table and of no other node: checking
    // those alone loses nothing. Without the emissivity threshold, every
    // node owning an active face, with no table to look at.
    std::map<Index, std::set<std::size_t>> owners;
    for (std::size_t face = 0; face < _face_index.size(); ++face) {
        const int material = _geometry.face_materials[face];
        if (_face_index[face] < 0 || !_geometry.face_active[face]) {
            continue;
        }
        // The node is listed even when its face has no material.
        auto& materials = owners[_face_index[face]];
        if (material < 0) {
            continue;
        }
        materials.insert(static_cast<std::size_t>(material));
    }
    std::map<Index, std::vector<pycanha::detail::TableView>> checkable;
    for (const auto& [index, materials] : owners) {
        std::vector<pycanha::detail::TableView> tables;
        for (const std::size_t row : materials) {
            const auto& view = _geometry.materials[row].view;
            if (view.has_value()) {
                tables.push_back(*view);
            }
        }
        if (!_options.retrace_d_emissivity.has_value() || !tables.empty()) {
            checkable.emplace(index,
                              _options.retrace_d_emissivity.has_value()
                                  ? std::move(tables)
                                  : std::vector<pycanha::detail::TableView>{});
        }
    }
    return checkable;
}

void RadiativeRetracer::build_checks() {
    const auto checkable = checkable_nodes();
    _checked.clear();
    _thresholds.clear();
    _check_starts.assign(1, 0);
    _check_tables.clear();
    const auto add_check =
        [this](Index index, double threshold,
               const std::vector<pycanha::detail::TableView>& tables) {
            _checked.push_back(index);
            _thresholds.push_back(threshold);
            _check_tables.insert(_check_tables.end(), tables.begin(),
                                 tables.end());
            _check_starts.push_back(_check_tables.size());
        };
    if (const auto* uniform = std::get_if<double>(&_options.retrace_dT)) {
        for (const auto& [index, tables] : checkable) {
            add_check(index, *uniform, tables);
        }
    } else {
        const Nodes& nodes = _tmm->nodes();
        for (const auto& [node, threshold] :
             std::get<std::map<NodeNum, double>>(_options.retrace_dT)) {
            const auto index = nodes.get_idx_from_node_num(node);
            if (!index.has_value()) {
                throw std::invalid_argument(std::format(
                    "RadiativeRetracer: retrace_dT names node {}, which is "
                    "not in the thermal model",
                    node));
            }
            const auto found = checkable.find(*index);
            if (found != checkable.end()) {
                add_check(*index, threshold, found->second);
            } else if (_options.retrace_d_emissivity.has_value()) {
                SPDLOG_LOGGER_WARN(
                    get_logger(),
                    "RadiativeRetracer: retrace_dT names node {}, which owns "
                    "no active face with an emissivity table: its "
                    "temperature changes no coupling and is not checked",
                    node);
            } else {
                // As before the emissivity threshold: checked as listed.
                add_check(*index, threshold, {});
            }
        }
    }
    _statistics.checked_nodes = static_cast<std::int64_t>(_checked.size());
}

double RadiativeRetracer::face_temperature(std::size_t face) const {
    const Index index = _face_index[face];
    return index < 0 ? no_node_temperature
                     : _tmm->nodes().T_vector[static_cast<std::size_t>(index)];
}

double RadiativeRetracer::face_emissivity(std::size_t face,
                                          const Material& material,
                                          RowState state) const {
    if (!material.view.has_value()) {
        return static_cast<double>(material.properties[0]);
    }
    const pycanha::detail::TableView& view = *material.view;
    switch (state) {
        case RowState::LOW:
            return pycanha::detail::table_value(view, material.low_temperature);
        case RowState::HIGH:
            return pycanha::detail::table_value(view,
                                                material.high_temperature);
        case RowState::MID:
            return 0.5 * (pycanha::detail::table_value(
                              view, material.low_temperature) +
                          pycanha::detail::table_value(
                              view, material.high_temperature));
        case RowState::CURRENT:
            break;
    }
    return pycanha::detail::table_value(view, face_temperature(face));
}

void RadiativeRetracer::fill_rows(RowState state) {
    for (std::size_t face = 0; face < _face_index.size(); ++face) {
        // The trace never reads the properties of an inactive face.
        const int material_row = _geometry.face_materials[face];
        if (material_row < 0 || !_geometry.face_active[face]) {
            continue;
        }
        const Material& material =
            _geometry.materials[static_cast<std::size_t>(material_row)];
        if (!material.view.has_value()) {
            continue;
        }
        _geometry.rows.properties(static_cast<Eigen::Index>(face), 0) =
            static_cast<float>(face_emissivity(face, material, state));
    }
}

SparseMatrix RadiativeRetracer::couplings_at(RowState state) {
    if (_options.method == RetraceMethod::GEBHART) {
        return recompute_nodes(state);
    }
    fill_rows(state);
    return trace_nodes();
}

SparseMatrix RadiativeRetracer::trace_nodes() {
    _scene.update_materials(_geometry.rows);
    _accumulator.reset();
    _scene.accumulate_exchange(_accumulator, _options.trace);
    const ExchangeResult result = _accumulator.result();
    _statistics.last_trace = result.stats;
    return finish_nodes(detail::reduce_to_nodes(
        result.factors, _face_index, _space_index,
        static_cast<Index>(_tmm->nodes().T_vector.size())));
}

void RadiativeRetracer::prepare_gebhart() {
    // The paths are traced with every face absorbing what it does not
    // reflect specularly or transmit, so that none reflects diffusely. The
    // capture is kept in double, as the tables were checked against it.
    MaterialTable rows = _geometry.rows;
    const std::size_t num_faces = _face_index.size();
    std::vector<double> capture(num_faces, 0.0);
    std::vector<double> emissivity(num_faces, 0.0);
    std::vector<std::uint8_t> variable(num_faces, 0);
    _tabled_without_node.clear();
    for (std::size_t face = 0; face < num_faces; ++face) {
        const auto row = static_cast<Eigen::Index>(face);
        const float specular = rows.properties(row, 1);
        const float transmitted = rows.properties(row, 2);
        rows.properties(row, 0) = std::max(1.0F - specular - transmitted, 0.0F);
        if (!_geometry.face_active[face]) {
            continue;
        }
        capture[face] = std::max(1.0 - static_cast<double>(specular) -
                                     static_cast<double>(transmitted),
                                 0.0);
        const int material_row = _geometry.face_materials[face];
        if (material_row < 0) {
            emissivity[face] = 1.0;  // a black body
            continue;
        }
        const Material& material =
            _geometry.materials[static_cast<std::size_t>(material_row)];
        if (material.view.has_value() && _face_index[face] >= 0) {
            variable[face] = 1;
        } else {
            emissivity[face] =
                face_emissivity(face, material, RowState::CURRENT);
            if (material.view.has_value()) {
                _tabled_without_node.emplace_back(face, emissivity[face]);
            }
        }
    }
    _scene.update_materials(rows);
    _accumulator.reset();
    _scene.accumulate_exchange(_accumulator, _options.trace);
    const ExchangeResult paths = _accumulator.result();
    _scene.update_materials(_geometry.rows);
    _statistics.last_trace = paths.stats;
    const detail::GebhartInput input{
        .paths = &paths.factors,
        .capture = capture,
        .area = _scene.face_areas(),
        .face_node = _face_index,
        .variable = variable,
        .emissivity = emissivity,
        .num_nodes = static_cast<Index>(_tmm->nodes().T_vector.size()),
        .space_index = _space_index,
        .sparse_threshold = _options.accum.sparse_threshold};
    _gebhart = std::make_unique<detail::CondensedGebhart>(input);
    _statistics.variable_faces =
        static_cast<std::int64_t>(_gebhart->variable_faces().size());
    _statistics.eliminated_faces = _gebhart->eliminated_faces();
}

bool RadiativeRetracer::fixed_emissivity_changed() const {
    return std::ranges::any_of(_tabled_without_node, [this](const auto& held) {
        const auto& [face, emissivity] = held;
        const Material& material = _geometry.materials[static_cast<std::size_t>(
            _geometry.face_materials[face])];
        return face_emissivity(face, material, RowState::CURRENT) != emissivity;
    });
}

SparseMatrix RadiativeRetracer::recompute_nodes(RowState state) {
    if (fixed_emissivity_changed()) {
        prepare_gebhart();
        ++_statistics.traces;
    }
    const std::span<const Index> faces = _gebhart->variable_faces();
    _variable_emissivity.resize(faces.size());
    for (std::size_t k = 0; k < faces.size(); ++k) {
        const auto face = static_cast<std::size_t>(faces[k]);
        const Material& material = _geometry.materials[static_cast<std::size_t>(
            _geometry.face_materials[face])];
        _variable_emissivity[k] = face_emissivity(face, material, state);
    }
    return finish_nodes(_gebhart->couplings(_variable_emissivity));
}

SparseMatrix RadiativeRetracer::finish_nodes(detail::NodeCouplings nodes) {
    _statistics.space_total = nodes.space_total;
    _statistics.inactive_total = nodes.inactive_total;
    _statistics.lost_total = nodes.lost_total;
    _statistics.intra_node_total = nodes.intra_node_total;
    if (_options.accum.cutoff.fraction > 0.0) {
        // The space node is the space column of a face result: kept, and
        // where the Space remainder goes.
        const CutoffSummary cut =
            cut_couplings(nodes.couplings, _options.accum.cutoff, _space_index);
        _statistics.last_trace.cutoff_removed = cut.removed;
        _statistics.last_trace.cutoff_removed_total = cut.removed_total;
    }
    return std::move(nodes.couplings);
}

void RadiativeRetracer::write_couplings(const SparseMatrix& couplings) {
    // A formula of the user or a file on a coupling of the network builder
    // gives the whole coupling, as on any other.
    const Formulas& formulas = _tmm->formulas();
    const auto stands_alone = [this, &formulas](Index row, Index col) {
        const Nodes& nodes = _tmm->nodes();
        const auto first = nodes.get_node_num_sm_from_idx(row);
        const auto second = nodes.get_node_num_sm_from_idx(col);
        if (!first.has_value() || !second.has_value()) {
            return false;
        }
        const std::shared_ptr<Formula> formula =
            formulas.find(_tmm->entities().radiative_coupling(
                first->first, second->first, first->second, second->second));
        return formula != nullptr &&
               rank(formula->origin()) != OriginRank::generated;
    };
    const bool any_formula = formulas.active && formulas.size() > 0U;
    detail::SplitResult split = detail::split_into_slots(
        couplings, _tmm->network().radiative_matrices(),
        any_formula ? detail::StandsAlone(stands_alone)
                    : detail::StandsAlone());
    _tmm->network().set_traced_aside(split.aside);
    _overflow = std::move(split.overflow);
    _statistics.overflow_couplings = _overflow.nonZeros();
    _statistics.overflow_share = split.trace_total > 0.0
                                     ? split.overflow_total / split.trace_total
                                     : 0.0;
    if (&couplings != &_last_couplings) {
        _last_couplings = couplings;
    }
    refresh_load();
}

void RadiativeRetracer::retrace() {
    const auto start = std::chrono::steady_clock::now();
    write_couplings(couplings_at(RowState::CURRENT));
    store_trace_temperatures();
    ++_solve_traces;
    if (_options.method == RetraceMethod::GEBHART) {
        ++_statistics.recomputes;
    } else {
        ++_statistics.traces;
    }
    _statistics.last_trace_time = seconds_since(start);
    _statistics.trace_time += _statistics.last_trace_time;
    SPDLOG_LOGGER_DEBUG(get_logger(),
                        "RadiativeRetracer: update {}, {} overflow couplings, "
                        "{:.3g} s",
                        _solve_traces, _statistics.overflow_couplings,
                        _statistics.last_trace_time);
}

bool RadiativeRetracer::check_due(std::size_t check, double limit) const {
    const double temperature =
        _tmm->nodes().T_vector[static_cast<std::size_t>(_checked[check])];
    if (!(std::abs(temperature - _trace_temperatures[check]) > limit)) {
        return false;
    }
    if (!_options.retrace_d_emissivity.has_value()) {
        return true;
    }
    // The temperature test first: it is cheaper and, with a positive
    // threshold, false on most calls. The emissivities are then looked up
    // through the recording views, as the next trace would, so a temperature
    // outside a table is reported even when no trace follows. The change is
    // relative: a coupling moves with the emissivities about in proportion.
    // Near an emissivity of 0 it is taken relative to the floor instead, so
    // that a tabled emissivity at or near 0 does not trace on every move.
    const double relative = *_options.retrace_d_emissivity;
    for (std::size_t entry = _check_starts[check];
         entry < _check_starts[check + 1]; ++entry) {
        const double traced = _trace_emissivities[entry];
        const double change =
            pycanha::detail::table_value(_check_tables[entry], temperature) -
            traced;
        if (std::abs(change) >
            (relative * std::max(traced, relative_emissivity_floor))) {
            return true;
        }
    }
    return false;
}

bool RadiativeRetracer::tables_edited() const {
    for (std::size_t table = 0; table < _table_changes.size(); ++table) {
        if (*_table_changes[table] != _traced_changes[table]) {
            return true;
        }
    }
    return false;
}

bool RadiativeRetracer::retrace_due() const {
    if (tables_edited()) {
        return true;
    }
    for (std::size_t check = 0; check < _checked.size(); ++check) {
        if (check_due(check, _thresholds[check])) {
            return true;
        }
    }
    return false;
}

void RadiativeRetracer::store_trace_temperatures() {
    const auto& temperatures = _tmm->nodes().T_vector;
    _trace_temperatures.resize(_checked.size());
    _trace_emissivities.resize(_check_tables.size());
    for (std::size_t check = 0; check < _checked.size(); ++check) {
        const double temperature =
            temperatures[static_cast<std::size_t>(_checked[check])];
        _trace_temperatures[check] = temperature;
        // In double precision, as check_due() compares them, rather than
        // the single-precision rows the trace used.
        for (std::size_t entry = _check_starts[check];
             entry < _check_starts[check + 1]; ++entry) {
            _trace_emissivities[entry] =
                pycanha::detail::table_value(_check_tables[entry], temperature);
        }
    }
    _traced_changes.resize(_table_changes.size());
    std::ranges::transform(
        _table_changes, _traced_changes.begin(),
        [](const std::uint64_t* changed) { return *changed; });
}

void RadiativeRetracer::refresh_load() {
    if (_overflow.nonZeros() == 0) {
        _load.clear();
        return;
    }
    detail::overflow_load(_overflow, _tmm->nodes().T_vector,
                          _tmm->network().stefan_boltzmann(), _load);
}

void RadiativeRetracer::begin_solve() {
    if (_fit == nullptr) {
        throw std::runtime_error(
            "RadiativeRetracer: call initialize() before the solve");
    }
    if (const std::string_view changed = _fit->changed(*_tmm);
        !changed.empty()) {
        throw solvers::ModelChangedError(
            std::format("RadiativeRetracer: the model's {} changed after "
                        "initialize(); call initialize() again",
                        changed));
    }
    _solve_traces = 0;
    if (retrace_due()) {
        retrace();
    } else {
        // Formulas or the user may have changed the couplings since.
        write_couplings(_last_couplings);
    }
}

void RadiativeRetracer::update() {
    if (retrace_due()) {
        retrace();
    } else {
        refresh_load();
    }
}

bool RadiativeRetracer::accepts_convergence(double tolerance) const {
    if (tables_edited()) {
        return false;
    }
    for (std::size_t check = 0; check < _checked.size(); ++check) {
        if (check_due(check, std::max(_thresholds[check], tolerance))) {
            return false;
        }
    }
    return true;
}

std::span<const double> RadiativeRetracer::internal_load() const {
    return _load;
}

solvers::RetracerCounters RadiativeRetracer::counters() const {
    return {.retraces = _solve_traces,
            .overflow_couplings = _statistics.overflow_couplings,
            .overflow_share = _statistics.overflow_share};
}

bool RadiativeRetracer::end_solve() {
    if (!_options.write_back || _overflow.nonZeros() == 0) {
        return false;
    }
    if (!detail::insert_new_pairs(*_tmm, _overflow)) {
        return false;
    }
    _overflow = SparseMatrix();
    _load.clear();
    _fit.reset();
    return true;
}

}  // namespace pycanha::radiative
