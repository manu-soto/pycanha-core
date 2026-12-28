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

/// The temperature change [K] that makes a RadiativeRetracer trace again:
/// one value for every node owning an active face whose emissivity is a
/// table, or a value per node number, checked on the listed nodes only.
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
    /// What initialize() did with the couplings of the user or a file (see
    /// RetracerOptions::existing).
    ExistingCouplingReport existing{};
    /// Active faces without a node, whose optical properties are taken at
    /// 273.15 K and whose couplings are dropped.
    std::int64_t faces_without_node = 0;
    /// Of the last trace: couplings with no slot in the model and their
    /// share of the sum of every coupling [m^2/m^2].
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
    /// to nodes and the write into the model.
    double last_trace_time = 0.0;
    double trace_time = 0.0;
    /// The ray statistics of the last trace.
    TraceStats last_trace;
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
 * During a solve (Solver::set_retracer) it traces again before a callback
 * when a checked node's temperature moved more than its threshold since the
 * last trace, and accepts the solver's convergence only when every checked
 * node is within max(threshold, tolerance) of the temperatures of the trace
 * the last linear solve used. A traced coupling without a slot in the
 * model's radiative matrices (the overflow) is carried as an internal load,
 * exact at convergence; with write-back, end_solve() inserts the overflow
 * of the last trace into the model, which then needs initialize() again.
 *
 * Only the IR band is traced: solar loads and solar optical properties are
 * not touched. Inactive faces and the Monte-Carlo residue are dropped from
 * the couplings and totalled in statistics().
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
    // Returns the tables of the materials, in the thermal model's parameters.
    [[nodiscard]] std::vector<const Table*> resolve_tables();
    void build_checks();
    void fill_rows(RowState state);
    // Traces with the current rows and reduces the result to nodes.
    [[nodiscard]] SparseMatrix trace_nodes();
    // Traces at the current temperatures and writes every coupling.
    void retrace();
    void write_couplings(const SparseMatrix& couplings);
    [[nodiscard]] bool retrace_due() const;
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
    std::vector<double> _trace_temperatures;
    SparseMatrix _last_couplings;
    SparseMatrix _overflow;
    std::vector<double> _load;
    int _solve_traces = 0;
    RetracerStatistics _statistics;
};

}  // namespace pycanha::radiative
