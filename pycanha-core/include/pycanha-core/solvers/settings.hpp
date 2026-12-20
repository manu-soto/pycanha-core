#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"

namespace pycanha {
class ThermalMathematicalModel;
}  // namespace pycanha

namespace pycanha::solvers {

/// The solver type a Settings is meant for.
enum class SolverType : std::uint8_t {
    STEADY_STATE,          ///< Steady state of the network.
    CRANK_NICOLSON,        ///< Crank-Nicolson transient.
    JACOBIAN_PROPAGATION,  ///< Crank-Nicolson transient with the derivatives
                           ///< of the temperatures with respect to parameters.
};

/// How the matrix of an implicit solver is stored and factorised.
enum class Storage : std::uint8_t {
    /// Only the non-zero entries: the choice for large models.
    SPARSE,
    /// Every entry of the n x n matrix [n^2 * 8 bytes each]: faster for small
    /// models whose nodes are coupled to most of the others (radiative
    /// enclosures).
    DENSE,
};

/// Library that factorises the matrix of an implicit solver.
enum class Backend : std::uint8_t {
    /// Intel MKL PARDISO: multi-threaded supernodal factorisation, sparse
    /// storage only. Only in builds with MKL.
    PARDISO,
    /// Eigen's sparse or dense solvers: in every build.
    EIGEN,
    /// Intel MKL LAPACK: multi-threaded dense factorisation, dense storage
    /// only. Only in builds with MKL.
    LAPACK,
    /// Apple Accelerate: multi-threaded supernodal factorisation, sparse
    /// storage only. Only in macOS builds with Accelerate, on macOS 15.5 or
    /// newer (see accelerate_available()).
    ACCELERATE,
};

/// Factorisation of the matrix.
enum class Factorization : std::uint8_t {
    /// Cholesky when the matrix is symmetric (no radiative and no one-way
    /// couplings) and the backend has a Cholesky factorisation it prefers:
    /// PARDISO, ACCELERATE, LAPACK and dense Eigen. LU otherwise.
    AUTO,
    /// LU, for any matrix.
    LU,
    /// Cholesky: faster and smaller than LU, only for symmetric matrices
    /// (models without radiative and one-way couplings).
    CHOLESKY,
};

/// Fill-reducing ordering of PARDISO.
enum class PardisoOrdering : std::uint8_t {
    /// Parallel nested dissection (METIS).
    NESTED_DISSECTION,
    /// Minimum degree, with the one-level factorization only. Faster than
    /// the two-level factorization on nearly dense models (many radiative
    /// couplings per node), not than the one-level one with nested
    /// dissection; its analysis is slow on models where a few nodes are
    /// coupled to many.
    MIN_DEGREE,
};

/// Numerical factorisation of PARDISO.
enum class PardisoLevel : std::uint8_t {
    /// Two-level factorisation, with nested dissection only. MKL documents
    /// it as the more scalable beyond eight threads; MKL 2026 did not make
    /// it faster.
    TWO_LEVEL,
    /// Classic one-level factorisation, the default: MKL 2026 made it faster
    /// than the two-level one on every network measured (up to 2.4 times
    /// with nested dissection and its factor-phase optimizations), with
    /// smaller factors. Needed by the minimum degree ordering and by
    /// PARDISO's own iteration on earlier factors (iparm[3]). With nested
    /// dissection the factorisation of MKL 2025.3 could livelock (never
    /// finish) at 4 or more threads on some radiative models; not seen with
    /// MKL 2026.2.1.
    ONE_LEVEL,
};

/// Ordering of Eigen's sparse LU.
enum class EigenOrdering : std::uint8_t {
    /// COLAMD.
    COLAMD,
    /// Approximate minimum degree. It seems faster than COLAMD only on models
    /// where a few nodes are coupled to many.
    AMD,
};

/// Fill-reducing ordering of Accelerate.
enum class AccelerateOrdering : std::uint8_t {
    /// Nested dissection (METIS).
    METIS,
    /// Approximate minimum degree.
    AMD,
};

/// How a Crank-Nicolson transient chooses the length of its time steps.
enum class TimeStepMode : std::uint8_t {
    /// Every step is time_step long, except that when the run is not a whole
    /// number of steps its last one or two steps are shorter, so that it
    /// ends at end_time.
    FIXED,
    /// Each step is as long as an estimate of its local error allows: the
    /// steps grow where the temperatures change smoothly and shorten where
    /// they change fast, such as at the entry to and the exit from an
    /// eclipse. A step whose estimate exceeds step_tolerance, or whose
    /// iterations do not converge, is taken again from its start with a
    /// shorter length. time_step is the length of the first step; the steps
    /// stay within [min_time_step, max_time_step] and end exactly at every
    /// output time.
    ADAPTIVE,
};

/// How a transient integrates a capacity that changes over a time step (a
/// formula or a callback that sets it). Both give the same steps when the
/// capacities are constant.
enum class CapacityScheme : std::uint8_t {
    /// The temperature change is the time step times the average of the
    /// rates of change dT/dt = C^-1 (K T + Q) at the two ends of the step,
    /// each with its own C (the trapezoidal rule on dT/dt). Second order;
    /// when C changes over a step the energy balance has an error that also
    /// shrinks as dt^2. initialize() warns when capacities are formulas of
    /// the temperatures.
    AVERAGE_RATE,
    /// The average of the capacities at the two ends of the step times the
    /// temperature change equals the time step times the average heat flow:
    /// the chord of the enthalpy (the integral of C dT). Second order, and it
    /// conserves energy exactly when C is linear in T over the step.
    AVERAGE_CAPACITY,
};

/// How the iterations of a Crank-Nicolson time step reach the temperatures at
/// its end.
enum class IterationMethod : std::uint8_t {
    /// Each iteration solves the whole network, linearised at the last
    /// iterate, with a direct factorization (see storage and backend).
    DIRECT,
    /// ESATAN-TMS's own iteration of a Crank-Nicolson step, node by node, so
    /// that a callback between iterations sees the temperatures ESATAN's
    /// user logic sees at the same iteration. The first iterate is a forward
    /// step from the start of the step: each node with capacity implicit in
    /// itself against its neighbours at the start, linearised at the start
    /// temperatures; then each node without capacity in balance with them.
    /// Each iteration is then a Gauss-Seidel sweep (the nodes with capacity
    /// in ascending node number, then those without) of
    /// (T - T^n)/dt = (f^n/C^n + f/C)/2, with the radiation of each node
    /// linearised at its current temperature against the cube it stored at
    /// its last update; a node without capacity is in balance, its radiation
    /// included exactly. Every fourth sweep is extrapolated with Aitken's
    /// formula from the last three iterates, node by node where they rise
    /// (its factor at most 11), without updating the cubes. The step ends
    /// after the first sweep that changes no temperature by tolerance or
    /// more.
    ESATAN,
};

/// How an iteration of the steady state, or of a time step, moves the
/// temperatures towards the solution of its linear solve:
/// T <- T + w (T_solve - T), with the relaxation factor w in (0, 1].
/**
 * A coupling or load that depends on the temperatures (a formula, a callback,
 * a retracer) is evaluated at the temperatures of the previous iteration.
 * Near the solution each iteration then multiplies the temperature error by
 * a factor l; for a radiative coupling to space whose emissivity rises with
 * the temperature, l = -(T/4) (deps/dT)/eps, and its magnitude is reduced by
 * the capacities in a time step, more so for short steps. When l < -1 the
 * iteration oscillates and never converges. With w the factor becomes
 * 1 + w (l - 1): the iteration converges for w < 2 / (1 - l), fastest at
 * w = 1 / (1 - l). The converged temperatures do not depend on w.
 */
enum class RelaxationMode : std::uint8_t {
    /// w = relaxation in every iteration. 1 is the plain
    /// iteration; a smaller value makes an oscillating loop converge but
    /// slows the loops that converge without it.
    FIXED,
    /// w starts at relaxation in each loop and is then estimated from the
    /// last two changes (Aitken's dynamic relaxation, also called the
    /// Irons-Tuck method): with r_k the change the linear solve of iteration
    /// k asks for, w_k = -w_{k-1} r_{k-1}.(r_k - r_{k-1}) / |r_k - r_{k-1}|^2,
    /// kept within [0.01, 1]. An undamped loop (w = 1) stays undamped while
    /// its changes shrink four times or more per iteration
    /// (r_k.r_{k-1} / |r_{k-1}|^2 within +-0.25). It approaches the fastest w
    /// of an oscillating loop and stays
    /// at 1 on a loop that converges by itself. Costs two
    /// vectors of the diffusive nodes and a few dot products per iteration.
    ADAPTIVE,
};

/// Whether a setting may change while the solver is initialised.
enum class Mutability : std::uint8_t {
    /// Read at every solve(): it may change at any time.
    LIVE,
    /// Read by initialize(): it is frozen while the solver is initialised.
    INIT,
};

/// Where an effective setting value comes from.
enum class Origin : std::uint8_t {
    DEFAULT,         ///< The solver's default.
    USER,            ///< Set in the Settings.
    AUTO_CONFIGURE,  ///< Set by Solver::auto_configure() and unchanged since.
};

[[nodiscard]] std::string_view to_string(SolverType type) noexcept;
[[nodiscard]] std::string_view to_string(Storage storage) noexcept;
[[nodiscard]] std::string_view to_string(Backend backend) noexcept;
[[nodiscard]] std::string_view to_string(Factorization factorization) noexcept;
[[nodiscard]] std::string_view to_string(PardisoOrdering ordering) noexcept;
[[nodiscard]] std::string_view to_string(PardisoLevel level) noexcept;
[[nodiscard]] std::string_view to_string(EigenOrdering ordering) noexcept;
[[nodiscard]] std::string_view to_string(AccelerateOrdering ordering) noexcept;
[[nodiscard]] std::string_view to_string(TimeStepMode mode) noexcept;
[[nodiscard]] std::string_view to_string(CapacityScheme scheme) noexcept;
[[nodiscard]] std::string_view to_string(IterationMethod method) noexcept;
[[nodiscard]] std::string_view to_string(RelaxationMode mode) noexcept;
[[nodiscard]] std::string_view to_string(Mutability mutability) noexcept;
[[nodiscard]] std::string_view to_string(Origin origin) noexcept;

/// Whether backend = ACCELERATE can be used: the build has Apple Accelerate
/// and the running macOS has its sparse LU (macOS 15.5 or newer).
[[nodiscard]] bool accelerate_available() noexcept;

/// Every temperature, capacity, load and node attribute stored per node.
[[nodiscard]] std::set<DataModelAttribute> all_dense_output_attributes();
/// The dense attributes plus the coupling matrices and the Jacobian.
[[nodiscard]] std::set<DataModelAttribute> all_output_attributes();

/// A setting value as Settings::get and to_dict() give it: enums and output
/// attributes by name, integers as 64-bit.
using SettingValue = std::variant<bool, std::int64_t, double, std::string,
                                  std::map<int, int>, std::vector<std::string>>;
/// Set settings by name ("tolerance", "pardiso.level"), plus "solver_type".
using SettingsDict = std::map<std::string, SettingValue, std::less<>>;

/// PARDISO settings, used only with Backend::PARDISO.
struct PardisoSettings {
    std::optional<PardisoOrdering> ordering;
    std::optional<PardisoLevel> level;
    /// iparm entries (zero-based index, value) applied after every other
    /// setting.
    std::optional<std::map<int, int>> iparm;
    std::optional<bool> verbose;

    [[nodiscard]] bool operator==(const PardisoSettings&) const = default;
};

/// Eigen settings, used only with Backend::EIGEN.
struct EigenSettings {
    std::optional<EigenOrdering> ordering;

    [[nodiscard]] bool operator==(const EigenSettings&) const = default;
};

/// Accelerate settings, used only with Backend::ACCELERATE.
struct AccelerateSettings {
    std::optional<AccelerateOrdering> ordering;

    [[nodiscard]] bool operator==(const AccelerateSettings&) const = default;
};

/// The settings of every solver type.
/**
 * Each field is set (holds a value) or unset (the solver's default, which may
 * depend on the solver type, the build, the other fields and the model). One
 * Settings can be shared by solvers of different types: a set field that does
 * not apply to a solver is ignored there with a warning (see resolve()).
 * setting_fields() lists every field with its documentation.
 */
struct Settings {
    /// The solver type these settings are for; unset for a loose set of
    /// values.
    std::optional<SolverType> solver_type;

    std::optional<double> tolerance;
    std::optional<int> max_iterations;
    std::optional<IterationMethod> iteration_method;
    std::optional<int> formula_iterations;
    std::optional<double> relaxation;
    std::optional<RelaxationMode> relaxation_mode;
    std::optional<Storage> storage;
    std::optional<Backend> backend;
    std::optional<Factorization> factorization;
    std::optional<bool> reuse_factors;
    std::optional<double> reuse_tolerance;
    std::optional<bool> fixed_couplings;
    std::optional<int> threads;
    std::optional<double> start_time;
    std::optional<double> end_time;
    std::optional<double> time_step;
    std::optional<TimeStepMode> time_step_mode;
    std::optional<double> step_tolerance;
    std::optional<double> min_time_step;
    std::optional<double> max_time_step;
    std::optional<double> output_interval;
    std::optional<std::set<DataModelAttribute>> output_attributes;
    std::optional<std::string> output_name;
    std::optional<double> capacity_delta;
    std::optional<CapacityScheme> capacity_scheme;
    PardisoSettings pardiso;
    EigenSettings eigen;
    AccelerateSettings accelerate;

    [[nodiscard]] bool operator==(const Settings&) const = default;

    /// Access by name. Unknown names, values of the wrong type and values
    /// out of range throw std::invalid_argument; the settings are then left
    /// unchanged.
    [[nodiscard]] bool is_set(std::string_view name) const;
    [[nodiscard]] std::optional<SettingValue> get(std::string_view name) const;
    void set(std::string_view name, const SettingValue& value);
    void unset(std::string_view name);

    /// The set fields only. from_dict() throws std::invalid_argument for an
    /// unknown key or a value of the wrong type or out of range.
    [[nodiscard]] SettingsDict to_dict() const;
    [[nodiscard]] static Settings from_dict(const SettingsDict& dict);

    /// Without a solver type, the set fields. With one, every field that
    /// applies to it with its effective value, then the set fields it
    /// ignores and the contradictions.
    [[nodiscard]] std::string to_string() const;
};

/// Documentation of one setting.
struct SettingField {
    std::string_view name;   ///< "tolerance", "pardiso.level"
    std::string_view group;  ///< "", "pardiso", "eigen" or "accelerate"
    std::string_view doc;
    Mutability mutability = Mutability::INIT;
    std::uint8_t solver_types = 0;  ///< One bit per SolverType.

    [[nodiscard]] constexpr bool applies_to(SolverType type) const noexcept {
        return (solver_types & (1U << static_cast<unsigned>(type))) != 0U;
    }
};

/// Every setting, in the order Settings::to_string() prints them.
[[nodiscard]] std::span<const SettingField> setting_fields() noexcept;
/// Throws std::invalid_argument for an unknown name.
[[nodiscard]] const SettingField& setting_field(std::string_view name);

/// Couplings per diffusive node (ResolveContext::couplings_per_node) from
/// which auto_configure() tries PARDISO's own CGS on the one-level, minimum
/// degree factors first. It was the default of reuse_factors there while
/// PARDISO refined every solve on the old factors twice (iparm[7] = 2):
/// FGMRES on the two-level factors then broke even with CGS near 700 on
/// synthetic networks of 5 000 nodes. Without that refinement FGMRES was
/// faster on every network measured, up to 1 500 couplings per node, and
/// resolve() no longer reads it.
inline constexpr double dense_couplings_per_node = 700.0;

/// What the defaults and the checks depend on besides the settings.
struct ResolveContext {
    SolverType solver_type = SolverType::STEADY_STATE;
    /// Whether the model has radiative couplings; unset when no model is
    /// known (factorization AUTO then stays AUTO and the Cholesky check is
    /// skipped).
    std::optional<bool> has_radiation;
    /// Whether the model has one-way couplings, which make the matrix
    /// unsymmetric like radiation does; unset is read as none.
    std::optional<bool> has_one_way{};
    /// Couplings between diffusive nodes, conductive plus radiative, per
    /// diffusive node, each counted at both of its nodes; unset when no model
    /// is known. Not read by the defaults (see dense_couplings_per_node).
    std::optional<double> couplings_per_node{};
    /// Whether this build has MKL (PARDISO and LAPACK).
    bool mkl_available = MKL_ENABLED;
    /// Whether ACCELERATE can be used (see accelerate_available()).
    bool accelerate_available = solvers::accelerate_available();
};

/// The context of a solver of `type` for `model`.
[[nodiscard]] ResolveContext resolve_context(
    SolverType type, const ThermalMathematicalModel& model);

/// A set field that does not apply, with the reason.
struct NotApplied {
    std::string name;
    std::string reason;
};

/// Effective PARDISO settings.
struct ResolvedPardiso {
    PardisoOrdering ordering = PardisoOrdering::NESTED_DISSECTION;
    PardisoLevel level = PardisoLevel::TWO_LEVEL;
    std::map<int, int> iparm;
    bool verbose = false;
};

/// Effective Eigen settings.
struct ResolvedEigen {
    EigenOrdering ordering = EigenOrdering::COLAMD;
};

/// Effective Accelerate settings.
struct ResolvedAccelerate {
    AccelerateOrdering ordering = AccelerateOrdering::METIS;
};

/// The effective value of every setting for one solver type.
struct ResolvedSettings {
    SolverType solver_type = SolverType::STEADY_STATE;

    double tolerance = 0.0;
    int max_iterations = 0;
    IterationMethod iteration_method = IterationMethod::DIRECT;
    int formula_iterations = 0;
    double relaxation = 1.0;
    RelaxationMode relaxation_mode = RelaxationMode::ADAPTIVE;
    Storage storage = Storage::SPARSE;
    Backend backend = Backend::EIGEN;
    Factorization factorization = Factorization::AUTO;
    bool reuse_factors = false;
    double reuse_tolerance = 0.0;
    bool fixed_couplings = false;
    int threads = 0;
    double start_time = 0.0;
    double end_time = 0.0;
    double time_step = 0.0;
    TimeStepMode time_step_mode = TimeStepMode::FIXED;
    double step_tolerance = 0.0;
    double min_time_step = 0.0;
    double max_time_step = 0.0;
    double output_interval = 0.0;
    std::set<DataModelAttribute> output_attributes;
    std::string output_name;
    double capacity_delta = 0.0;
    CapacityScheme capacity_scheme = CapacityScheme::AVERAGE_RATE;
    ResolvedPardiso pardiso;
    ResolvedEigen eigen;
    ResolvedAccelerate accelerate;

    /// Set fields ignored for this solver type or backend.
    std::vector<NotApplied> not_applied;
    /// Accepted combinations that deserve a warning.
    std::vector<std::string> warnings;

    /// Whether the field applies to the solver type and the selected
    /// backend, and where its value comes from (DEFAULT when it does not
    /// apply). Throw std::invalid_argument for an unknown name.
    [[nodiscard]] bool applies(std::string_view name) const;
    [[nodiscard]] Origin origin(std::string_view name) const;
    [[nodiscard]] SettingValue value(std::string_view name) const;

    /// One entry per setting_fields() entry.
    struct FieldState {
        bool applies = false;
        Origin origin = Origin::DEFAULT;
    };
    std::vector<FieldState> fields;
};

/// The effective settings of a solver: each unset field, and each set field
/// that does not apply, takes its default.
/**
 * Throws std::invalid_argument listing every contradiction at once: a value
 * out of range, a combination the backend cannot do (reuse_factors with
 * Eigen or ACCELERATE, minimum degree with the two-level factorisation,
 * PARDISO or ACCELERATE with dense storage), or one the build or the model
 * cannot (PARDISO or LAPACK without MKL, ACCELERATE when
 * accelerate_available() is false, Cholesky with radiation or one-way
 * couplings). The set
 * fields that do not apply are listed in not_applied, for the solver to warn
 * about.
 */
[[nodiscard]] ResolvedSettings resolve(const Settings& settings,
                                       const ResolveContext& context);

/// The effective value of one applicable setting and why it has it.
struct FieldExplanation {
    std::string name;
    SettingValue value;
    /// The value as Settings::to_string() prints it.
    std::string value_text;
    /// DEFAULT or USER; a solver reports AUTO_CONFIGURE for the values its
    /// auto_configure() set.
    Origin origin = Origin::DEFAULT;
    /// Why a default has its value ("reuse_factors needs the one-level
    /// factorization"), or what a set value resolves to; empty when there is
    /// nothing to add.
    std::string reason;
};

/// What resolve() gives, with a reason for every applicable field. The
/// contradictions are listed instead of thrown.
struct SettingsExplanation {
    /// The effective values (each contradicting field keeps its value).
    ResolvedSettings resolved;
    /// The applicable fields, in setting_fields() order.
    std::vector<FieldExplanation> fields;
    std::vector<std::string> contradictions;
};

[[nodiscard]] SettingsExplanation explain_settings(
    const Settings& settings, const ResolveContext& context);

/// The INIT fields whose effective value differs between `before` and
/// `after` (fields that do not apply under both are skipped).
[[nodiscard]] std::vector<std::string_view> changed_init_fields(
    const Settings& before, const Settings& after,
    const ResolveContext& context);

/// Throws std::runtime_error naming the INIT fields that `after` changes,
/// when the solver is initialised: they are read by initialize() only.
void check_settings_change(const Settings& before, const Settings& after,
                           const ResolveContext& context, bool initialized);

}  // namespace pycanha::solvers
