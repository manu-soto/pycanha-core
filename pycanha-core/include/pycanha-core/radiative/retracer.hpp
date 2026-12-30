#pragma once

#include <Eigen/Dense>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "pycanha-core/solvers/retracer.hpp"
#include "pycanha-core/tmm/networkmerge.hpp"

namespace pycanha {
class ThermalMathematicalModel;
}  // namespace pycanha

namespace pycanha::gmm {
class GeometryModel;
}  // namespace pycanha::gmm

namespace pycanha::radiative::detail {
class CondensedGebhart;
struct NodeCouplings;
}  // namespace pycanha::radiative::detail

namespace pycanha::radiative {

namespace detail {
class ModelFit;
}  // namespace detail

/// Optical states traced by RadiativeRetracer::initialize() to find which
/// node pairs need a radiative coupling. Each material whose IR emissivity
/// is a table takes, in every face:
enum class PatternState : std::uint8_t {
    LOW,   ///< its lowest emissivity (the smallest value of the table),
    MID,   ///< the mean of its lowest and highest emissivity,
    HIGH,  ///< its highest emissivity.
};

/// How a RadiativeRetracer brings the couplings to new emissivities.
enum class RetraceMethod : std::uint8_t {
    /// Traces the geometry again (Monte Carlo on the device). Each trace
    /// costs a full trace and brings rays of its own.
    TRACE,
    /// Traces once, in initialize(), where the light goes when no face
    /// reflects diffusely (the specular reflections and transmissions, which
    /// do not depend on the emissivities), and from then on solves the
    /// radiosity equations for each set of emissivities: exact for those
    /// paths, no new trace and no new noise. A face sends out what it
    /// reflects diffusely evenly over its area (the trace sends it from
    /// where the ray hit): on faces large compared with how their
    /// irradiation varies the two differ by more than the ray noise.
    GEBHART,
};

/// The temperature change [K] that makes a RadiativeRetracer trace again:
/// one value for every checked node, or a value per node number, checked on
/// the listed nodes only. With the emissivity threshold
/// (RetracerOptions::retrace_d_emissivity), the checked nodes own an active
/// face whose emissivity is a table, and a listed node without such a face is
/// dropped with a warning (its temperature changes no coupling).
using RetraceThreshold = std::variant<double, std::map<NodeNum, double>>;

/// Knobs of a RadiativeRetracer, fixed when it is made.
struct RetracerOptions {
    /// Rays per face, seed and the other settings of every trace. The seed
    /// is fixed, so two runs of one model give the same couplings.
    TraceSettings trace{};
    /// Accumulator layout and sparse threshold, as for any exchange trace.
    AccumConfig accum{};
    /// Optical states traced by initialize() to find the pattern.
    std::set<PatternState> pattern_states{PatternState::LOW, PatternState::MID,
                                          PatternState::HIGH};
    /// Must not be negative; 0 traces again on any change.
    RetraceThreshold retrace_dT = 0.0;
    /// Insert the couplings without a slot into the model after a solve.
    bool write_back = true;
    /// What initialize() does with the radiative couplings that the user or
    /// a file gave between nodes that the traces couple. During a solve
    /// they always stay.
    ExistingCouplingOptions existing{};
    /// The change of a face's IR emissivity since the last trace, relative to
    /// its value then, above which a node that moved more than its retrace_dT
    /// traces again; must not be negative. std::nullopt checks every node
    /// owning an active face on its temperature alone.
    std::optional<double> retrace_d_emissivity = 0.0;
    /// How the couplings follow the emissivities.
    RetraceMethod method = RetraceMethod::TRACE;
};

/// What a RadiativeRetracer has done since its last initialize().
struct RetracerStatistics {
    /// Traces made by initialize() (one per pattern state, plus the one at
    /// the current temperatures).
    int initialize_traces = 0;
    /// Every trace since initialize(), those of initialize() included.
    int traces = 0;
    /// Radiative couplings in the model after initialize().
    std::int64_t pattern_couplings = 0;
    /// Nodes whose temperature can trigger a retrace: those owning an active
    /// face whose IR emissivity is a table, or every node owning an active
    /// face without the emissivity threshold (of the listed nodes, with a
    /// threshold per node).
    std::int64_t checked_nodes = 0;
    /// What initialize() did with the couplings of the user or a file (see
    /// RetracerOptions::existing).
    ExistingCouplingReport existing{};
    /// Active faces without a node, whose optical properties are taken at
    /// 273.15 K and whose couplings are dropped.
    std::int64_t faces_without_node = 0;
    /// Of the last trace: couplings with no slot in the model (or whose slot
    /// holds a coupling of the network builder) and their share of the sum of
    /// every coupling [m^2/m^2].
    std::int64_t overflow_couplings = 0;
    double overflow_share = 0.0;
    /// Of the last trace, over the faces with a node [m^2]: the couplings to
    /// space, those absorbed by inactive faces and the Monte-Carlo residue,
    /// the last two dropped from the couplings, and the couplings between
    /// two faces of the same node.
    double space_total = 0.0;
    double inactive_total = 0.0;
    double lost_total = 0.0;
    double intra_node_total = 0.0;
    /// Wall time of the last retrace and of every retrace since
    /// initialize() [s], the traces of initialize() not included: the
    /// property rows, the trace on the device, the read back, the reduction
    /// to nodes and the write into the model. With RetraceMethod::GEBHART,
    /// the same for the recomputes.
    double last_trace_time = 0.0;
    double trace_time = 0.0;
    /// The ray statistics of the last trace.
    TraceStats last_trace;
    /// RetraceMethod::GEBHART: the recomputes since initialize(), those of
    /// initialize() not included; the faces whose emissivity changes, which
    /// each recompute solves for; the faces of fixed emissivity that
    /// reflect, eliminated once by initialize(). A tabled face without a node
    /// is one of these, at 273.15 K: when its table is edited they are
    /// eliminated again, which counts as one more of `traces`.
    int recomputes = 0;
    std::int64_t variable_faces = 0;
    std::int64_t eliminated_faces = 0;
    /// Wall time of initialize() [s].
    double initialize_time = 0.0;
};

/// IR radiative couplings that follow temperature-dependent emissivities.
/**
 * The retracer owns a scene built from the geometry model at construction,
 * with one optical property row per face, and every radiative coupling of
 * the thermal model that neither the user nor a file set. Its RetracerOptions
 * are fixed at construction. A face takes the optical properties of its
 * material, with the IR emissivity read from the material's table (see
 * gmm::OpticalMaterial::emissivity_ir_table) at the temperature of the face's
 * node; an active face without a node is taken at 273.15 K. The node of an
 * active face must be in the thermal model. An inactive face only absorbs the
 * rays that hit it, and its node, if it has one, need not be there.
 *
 * initialize() traces at the selected pattern states and at the current
 * temperatures, inserts into the thermal model the node pairs of the union
 * of those traces (with the couplings to the space node) and writes every
 * radiative coupling of the model it owns: the value of the trace at the
 * current temperatures, or 0 where it has none. A radiative coupling whose
 * value the user or a file set keeps it, here and during a solve, and its
 * traced value is dropped; RetracerOptions::existing can make initialize()
 * replace those the traces find, which are the retracer's from then on. A
 * formula or a callback can still write any of them, because both run after
 * the retracer. Call it before the solver's initialize(), and again when
 * is_initialized() is false.
 *
 * The couplings depend on the temperatures only through the tabled
 * emissivities, so by default only the nodes owning an active face whose
 * emissivity is a table are checked: without a table nothing is traced
 * during a solve. During a solve (Solver::set_retracer) it traces again
 * before a callback when a callback edited an emissivity table (after which
 * the next solve needs initialize() again), or when a checked
 * node's temperature moved more than its threshold since the last trace and
 * the emissivity of one of its tabled faces changed, relative to its value
 * at that trace, by more than the emissivity threshold. With both
 * thresholds at 0 (the default) that is any change of an emissivity, so a
 * flat stretch of a table never traces. Without the emissivity threshold
 * (std::nullopt) every node owning an active face is checked on its
 * temperature alone. It accepts the solver's convergence only when no
 * checked node is due by the same test, with the temperature threshold
 * raised to the solver's tolerance, against the trace the last linear solve
 * used. A traced coupling without a slot in the
 * model's radiative matrices (the overflow) is carried as an internal load,
 * exact at convergence; with write-back, end_solve() inserts the overflow
 * of the last trace into the model, which then needs initialize() again.
 *
 * The radiative couplings that the network builder made (the effective
 * emittance across a blanket) keep their value: no ray sees them. What a
 * trace finds between the two nodes of one, by reflection on the rest of the
 * model, is one more path beside it: it is part of the overflow, and stays
 * out of the model at the end of the solve.
 *
 * Only the IR band is traced: solar loads and solar optical properties are
 * not touched. Inactive faces and the Monte-Carlo residue are dropped from
 * the couplings and totalled in statistics().
 *
 * The coupling cut-off of AccumConfig::cutoff, when set, is applied to the
 * node couplings of every trace, at the AfterCombining stage whatever its
 * `stage` says (with the space node in the role of the space column), not
 * to the face rows the accumulator holds (so not the per-face form
 * ESATAN-TMS uses); what it removed from the last trace is in
 * statistics().last_trace. A pair it removes from
 * one trace and not from another simply gets 0 in that trace, as any pair
 * of the pattern without a coupling does.
 *
 * With RetraceMethod::GEBHART, initialize() makes one trace in which every
 * face absorbs all it does not reflect specularly or transmit, and every
 * later "trace" (pattern states, retraces) is a recompute from it: the
 * radiosity equations solved on the CPU, with the faces of fixed emissivity
 * eliminated once, and again with one more trace when a callback edits the
 * table of a face without a node. The triggers, thresholds, pattern and
 * overflow are those of a trace. The sparse threshold of AccumConfig also drops
 * node couplings whose intensive value GR / min(sum of A eps of either node) is
 * at or below it.
 */
class RadiativeRetracer final : public solvers::Retracer {
  public:
    /// `device` must outlive the retracer. The geometry model is read here
    /// only: later changes to it are not seen, and nothing reports them, not
    /// even after the thermal model was built again from it. After a change
    /// of shape, position or optical properties, make a new retracer. Throws
    /// std::invalid_argument for a null model, a negative threshold, an empty
    /// geometry or a geometry the scene refuses.
    RadiativeRetracer(Device& device,
                      const std::shared_ptr<const gmm::GeometryModel>& gmm,
                      std::shared_ptr<ThermalMathematicalModel> tmm,
                      NodeNum space_node, RetracerOptions options = {});
    ~RadiativeRetracer() override;

    RadiativeRetracer(const RadiativeRetracer&) = delete;
    RadiativeRetracer& operator=(const RadiativeRetracer&) = delete;
    RadiativeRetracer(RadiativeRetracer&&) = delete;
    RadiativeRetracer& operator=(RadiativeRetracer&&) = delete;

    /// Checks the model and the tables, traces at the pattern states and at
    /// the current temperatures, inserts the pattern and writes every
    /// radiative coupling it owns. Logs one WARN when it replaced every value
    /// of the user or a file it met, or deleted a formula
    /// (ExistingValues::replace_all). Throws std::invalid_argument when the
    /// space node or a node of the geometry is not in the thermal model, a
    /// table is missing or extrapolates linearly, an emissivity leaves [0, 1]
    /// or the IR properties of a material add up to more than 1 at a
    /// breakpoint of its table, or a threshold names a node that is not in
    /// the model.
    void initialize();
    /// Whether a solve can start without another initialize().
    /**
     * False before initialize(), after a solve that wrote couplings back,
     * and from the moment the model's nodes or stored radiative couplings
     * change, a parameter or a table is added, removed or resized, or the
     * values of an emissivity table the geometry uses change. New
     * temperatures and coupling values, formulas and conductive couplings
     * never make it false. A change of the geometry model does not either:
     * it is not seen (see the constructor).
     */
    [[nodiscard]] bool is_initialized() const noexcept override;

    [[nodiscard]] NodeNum space_node() const noexcept { return _space_node; }
    [[nodiscard]] const RetracerOptions& options() const noexcept {
        return _options;
    }
    [[nodiscard]] const RetracerStatistics& statistics() const noexcept {
        return _statistics;
    }

    // solvers::Retracer. begin_solve() throws std::runtime_error without an
    // initialize(), and solvers::ModelChangedError, which is one too, when
    // the model changed since.
    void begin_solve() override;
    void update() override;
    [[nodiscard]] bool accepts_convergence(double tolerance) const override;
    [[nodiscard]] std::span<const double> internal_load() const override;
    [[nodiscard]] const SparseMatrix& overflow() const override {
        return _overflow;
    }
    [[nodiscard]] solvers::RetracerCounters counters() const override;
    bool end_solve() override;

  private:
    // The IR properties of one material: its numbers and, when its
    // emissivity is a table, the table's view (resolved by initialize()).
    struct Material {
        std::array<float, 6> properties{};
        std::string emissivity_table;
        std::optional<pycanha::detail::TableView> view;
        // Where the table is lowest and highest [K].
        double low_temperature = 0.0;
        double high_temperature = 0.0;
    };

    // The rows of one optical state; `temperature` is a face's temperature.
    enum class RowState : std::uint8_t { LOW, MID, HIGH, CURRENT };
    [[nodiscard]] static RowState row_state(PatternState state);

    void check_model();
    // The nodes a check may look at, by internal index, with the tables of
    // their tabled faces (none without the emissivity threshold).
    [[nodiscard]] std::map<Index, std::vector<pycanha::detail::TableView>>
    checkable_nodes() const;
    // Returns the tables of the materials, in the thermal model's parameters.
    [[nodiscard]] std::vector<const Table*> resolve_tables();
    void build_checks();
    // The IR emissivity of a face of `material` in `state`: from its table,
    // or the material's number without one.
    [[nodiscard]] double face_emissivity(std::size_t face,
                                         const Material& material,
                                         RowState state) const;
    void fill_rows(RowState state);
    // The node couplings in `state`: traced, or recomputed with
    // RetraceMethod::GEBHART.
    [[nodiscard]] SparseMatrix couplings_at(RowState state);
    // Traces with the current rows and reduces the result to nodes.
    [[nodiscard]] SparseMatrix trace_nodes();
    // RetraceMethod::GEBHART: the trace of the paths without diffuse
    // reflection and the system built from it, and a recompute in `state`.
    void prepare_gebhart();
    // Whether a face that prepare_gebhart() took as of fixed emissivity has
    // another one now.
    [[nodiscard]] bool fixed_emissivity_changed() const;
    [[nodiscard]] SparseMatrix recompute_nodes(RowState state);
    // Totals and cut-off of the node couplings of a trace or recompute.
    [[nodiscard]] SparseMatrix finish_nodes(detail::NodeCouplings nodes);
    // Traces at the current temperatures and writes every coupling.
    void retrace();
    void write_couplings(const SparseMatrix& couplings);
    [[nodiscard]] bool retrace_due() const;
    // Whether checked node `check` moved more than `limit` [K] since the
    // last trace and, with the emissivity threshold, changed the emissivity
    // of one of its tabled faces by more than it.
    [[nodiscard]] bool check_due(std::size_t check, double limit) const;
    // Whether an emissivity table's values were edited since the last trace.
    [[nodiscard]] bool tables_edited() const;
    void store_trace_temperatures();
    void refresh_load();
    [[nodiscard]] double face_temperature(std::size_t face) const;
    void log_initialize(double seconds) const;

    std::shared_ptr<ThermalMathematicalModel> _tmm;
    NodeNum _space_node;
    RetracerOptions _options;

    // What the retracer keeps of the geometry model, per face.
    struct Geometry {
        std::vector<NodeNum> face_nodes;
        // Row of `materials`, or -1 without a material.
        std::vector<int> face_materials;
        std::vector<bool> face_active;
        std::vector<Material> materials;
        // One property row per face (face_material[f] = f, or -1 without a
        // material), so that every face can take its own temperature.
        MaterialTable rows;
    };
    // Throws std::invalid_argument for a null or an empty geometry.
    [[nodiscard]] static Geometry read_geometry(const gmm::GeometryModel* gmm);

    // Declared before the scene, which is built from its rows.
    Geometry _geometry;
    RadiativeScene _scene;
    ExchangeAccumulator _accumulator;

    // Resolved by initialize(). Null until it completes, and again once a
    // solve wrote couplings back.
    std::unique_ptr<const detail::ModelFit> _fit;
    // Per face, the index of its node; -1 without a node or when inactive.
    std::vector<Index> _face_index;
    Index _space_index = -1;
    std::vector<Index> _checked;
    std::vector<double> _thresholds;
    // With the emissivity threshold, the tables of the tabled materials of
    // the active faces of checked node c are _check_tables[_check_starts[c]
    // .. _check_starts[c + 1]), with their emissivities at the last trace in
    // _trace_emissivities.
    std::vector<std::size_t> _check_starts;
    std::vector<pycanha::detail::TableView> _check_tables;
    std::vector<double> _trace_temperatures;
    std::vector<double> _trace_emissivities;
    // The change counter of every emissivity table, and its value at the
    // last trace.
    std::vector<const std::uint64_t*> _table_changes;
    std::vector<std::uint64_t> _traced_changes;
    SparseMatrix _last_couplings;
    SparseMatrix _overflow;
    std::vector<double> _load;
    int _solve_traces = 0;
    RetracerStatistics _statistics;
    // RetraceMethod::GEBHART, built by initialize().
    std::unique_ptr<detail::CondensedGebhart> _gebhart;
    std::vector<double> _variable_emissivity;
    // The active tabled faces without a node, whose temperature is fixed but
    // not their table, and the emissivity that _gebhart has for them.
    std::vector<std::pair<std::size_t, double>> _tabled_without_node;
};

}  // namespace pycanha::radiative
