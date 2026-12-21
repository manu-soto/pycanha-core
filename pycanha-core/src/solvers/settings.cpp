#include "pycanha-core/solvers/settings.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <iterator>
#include <limits>
#include <map>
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

#include "pycanha-core/config.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace pycanha::solvers {

namespace {

// ---------------------------------------------------------------------------
// Enum names, indexed by the enumerator's value
// ---------------------------------------------------------------------------

constexpr std::array<std::string_view, 3> names_of(SolverType /*tag*/) {
    return {"STEADY_STATE", "CRANK_NICOLSON", "JACOBIAN_PROPAGATION"};
}
constexpr std::array<std::string_view, 2> names_of(Storage /*tag*/) {
    return {"SPARSE", "DENSE"};
}
constexpr std::array<std::string_view, 4> names_of(Backend /*tag*/) {
    return {"PARDISO", "EIGEN", "LAPACK", "ACCELERATE"};
}
constexpr std::array<std::string_view, 3> names_of(Factorization /*tag*/) {
    return {"AUTO", "LU", "CHOLESKY"};
}
constexpr std::array<std::string_view, 2> names_of(PardisoOrdering /*tag*/) {
    return {"NESTED_DISSECTION", "MIN_DEGREE"};
}
constexpr std::array<std::string_view, 2> names_of(PardisoLevel /*tag*/) {
    return {"TWO_LEVEL", "ONE_LEVEL"};
}
constexpr std::array<std::string_view, 2> names_of(EigenOrdering /*tag*/) {
    return {"COLAMD", "AMD"};
}
constexpr std::array<std::string_view, 2> names_of(AccelerateOrdering /*tag*/) {
    return {"METIS", "AMD"};
}
constexpr std::array<std::string_view, 2> names_of(TimeStepMode /*tag*/) {
    return {"FIXED", "ADAPTIVE"};
}
constexpr std::array<std::string_view, 2> names_of(CapacityScheme /*tag*/) {
    return {"AVERAGE_RATE", "AVERAGE_CAPACITY"};
}
constexpr std::array<std::string_view, 2> names_of(IterationMethod /*tag*/) {
    return {"DIRECT", "ESATAN"};
}
constexpr std::array<std::string_view, 2> names_of(RelaxationMode /*tag*/) {
    return {"FIXED", "ADAPTIVE"};
}
constexpr std::array<std::string_view, 2> names_of(Mutability /*tag*/) {
    return {"LIVE", "INIT"};
}
constexpr std::array<std::string_view, 3> names_of(Origin /*tag*/) {
    return {"DEFAULT", "USER", "AUTO_CONFIGURE"};
}
constexpr std::array<std::string_view, 16> names_of(
    DataModelAttribute /*tag*/) {
    return {"T",   "C",   "QS", "QA", "QE", "QI", "QR", "A",
            "APH", "EPS", "FX", "FY", "FZ", "KL", "KR", "JAC"};
}

template <typename Enum>
std::string_view enum_name(Enum value) noexcept {
    const auto names = names_of(Enum{});
    const auto index = static_cast<std::size_t>(value);
    return index < names.size() ? names.at(index) : std::string_view{"?"};
}

template <typename Enum>
std::optional<Enum> parse_enum(std::string_view text) {
    const auto names = names_of(Enum{});
    for (std::size_t index = 0; index < names.size(); ++index) {
        if (names.at(index) == text) {
            return static_cast<Enum>(index);
        }
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Field values to and from SettingValue
// ---------------------------------------------------------------------------

[[noreturn]] void wrong_type(std::string_view name, std::string_view expected) {
    throw std::invalid_argument(
        std::format("setting '{}' expects {}", name, expected));
}

template <typename T>
struct Codec;

template <>
struct Codec<double> {
    static SettingValue encode(double value) { return value; }
    static double decode(const SettingValue& value, std::string_view name) {
        if (const auto* number = std::get_if<double>(&value)) {
            return *number;
        }
        if (const auto* integer = std::get_if<std::int64_t>(&value)) {
            return static_cast<double>(*integer);
        }
        wrong_type(name, "a number");
    }
};

template <>
struct Codec<int> {
    static SettingValue encode(int value) { return std::int64_t{value}; }
    static int decode(const SettingValue& value, std::string_view name) {
        const auto* integer = std::get_if<std::int64_t>(&value);
        if (integer == nullptr || *integer < std::numeric_limits<int>::min() ||
            *integer > std::numeric_limits<int>::max()) {
            wrong_type(name, "an integer");
        }
        return static_cast<int>(*integer);
    }
};

template <>
struct Codec<bool> {
    static SettingValue encode(bool value) { return value; }
    static bool decode(const SettingValue& value, std::string_view name) {
        if (const auto* flag = std::get_if<bool>(&value)) {
            return *flag;
        }
        wrong_type(name, "true or false");
    }
};

template <>
struct Codec<std::string> {
    static SettingValue encode(const std::string& value) { return value; }
    static std::string decode(const SettingValue& value,
                              std::string_view name) {
        if (const auto* text = std::get_if<std::string>(&value)) {
            return *text;
        }
        wrong_type(name, "a string");
    }
};

template <>
struct Codec<std::map<int, int>> {
    static SettingValue encode(const std::map<int, int>& value) {
        return value;
    }
    static std::map<int, int> decode(const SettingValue& value,
                                     std::string_view name) {
        if (const auto* entries = std::get_if<std::map<int, int>>(&value)) {
            return *entries;
        }
        wrong_type(name, "a map of integers to integers");
    }
};

template <>
struct Codec<std::set<DataModelAttribute>> {
    static SettingValue encode(const std::set<DataModelAttribute>& value) {
        std::vector<std::string> names;
        names.reserve(value.size());
        std::ranges::transform(value, std::back_inserter(names),
                               [](DataModelAttribute attribute) {
                                   return std::string(enum_name(attribute));
                               });
        return names;
    }
    static std::set<DataModelAttribute> decode(const SettingValue& value,
                                               std::string_view name) {
        const auto* names = std::get_if<std::vector<std::string>>(&value);
        if (names == nullptr) {
            wrong_type(name, "a list of output attribute names");
        }
        std::set<DataModelAttribute> attributes;
        for (const std::string& attribute_name : *names) {
            const auto attribute =
                parse_enum<DataModelAttribute>(attribute_name);
            if (!attribute.has_value()) {
                throw std::invalid_argument(
                    std::format("setting '{}': unknown output attribute '{}'",
                                name, attribute_name));
            }
            attributes.insert(*attribute);
        }
        return attributes;
    }
};

template <typename Enum>
    requires std::is_enum_v<Enum>
struct Codec<Enum> {
    static SettingValue encode(Enum value) {
        return std::string(enum_name(value));
    }
    static Enum decode(const SettingValue& value, std::string_view name) {
        const auto* text = std::get_if<std::string>(&value);
        const auto parsed =
            text != nullptr ? parse_enum<Enum>(*text) : std::optional<Enum>{};
        if (!parsed.has_value()) {
            std::string expected = "one of";
            for (const std::string_view option : names_of(Enum{})) {
                expected += std::format(" {}", option);
            }
            wrong_type(name, expected);
        }
        return *parsed;
    }
};

// ---------------------------------------------------------------------------
// Value checks: empty when the value is valid, the requirement otherwise
// ---------------------------------------------------------------------------

template <typename T>
std::string_view any_value(const T& /*value*/) {
    return {};
}
std::string_view positive(const double& value) {
    return value > 0.0 && std::isfinite(value) ? std::string_view{}
                                               : "must be positive";
}
std::string_view non_negative(const double& value) {
    return value >= 0.0 && std::isfinite(value) ? std::string_view{}
                                                : "must not be negative";
}
std::string_view finite(const double& value) {
    return std::isfinite(value) ? std::string_view{} : "must be finite";
}
std::string_view at_least_one(const int& value) {
    return value >= 1 ? std::string_view{} : "must be at least 1";
}
std::string_view non_negative_count(const int& value) {
    return value >= 0 ? std::string_view{} : "must not be negative";
}
std::string_view in_unit_interval(const double& value) {
    return value > 0.0 && value <= 1.0 ? std::string_view{}
                                       : "must be greater than 0 and at most 1";
}
std::string_view below_one(const double& value) {
    return value > 0.0 && value < 1.0 ? std::string_view{}
                                      : "must be between 0 and 1";
}
std::string_view not_empty(const std::string& value) {
    return value.empty() ? "must not be empty" : std::string_view{};
}
std::string_view iparm_indices(const std::map<int, int>& value) {
    // PARDISO's iparm has 64 entries.
    constexpr int iparm_size = 64;
    for (const auto& [index, entry] : value) {
        if (index < 0 || index >= iparm_size) {
            return "indices must be between 0 and 63";
        }
    }
    return {};
}

// ---------------------------------------------------------------------------
// Defaults: (raw settings, the fields resolved so far, context) -> value
// ---------------------------------------------------------------------------

constexpr double default_tolerance = 1e-3;
constexpr double default_residual_tolerance = 0.0;
constexpr int default_max_iterations = 10;
constexpr IterationMethod default_iteration_method = IterationMethod::DIRECT;
constexpr int default_formula_iterations = 0;
constexpr double default_relaxation = 1.0;
constexpr RelaxationMode default_relaxation_mode = RelaxationMode::ADAPTIVE;
constexpr bool default_fixed_couplings = false;
constexpr int default_threads = 0;
constexpr double default_time = 0.0;
constexpr double default_capacity_delta = 1e-7;
constexpr CapacityScheme default_capacity_scheme = CapacityScheme::AVERAGE_RATE;
constexpr TimeStepMode default_time_step_mode = TimeStepMode::FIXED;
constexpr double default_step_tolerance = 1e-2;
// min_time_step = time_step / min_step_divisor by default.
constexpr double min_step_divisor = 1e6;
constexpr bool default_verbose = false;
constexpr Factorization default_factorization = Factorization::AUTO;
constexpr EigenOrdering default_eigen_ordering = EigenOrdering::COLAMD;
constexpr AccelerateOrdering default_accelerate_ordering =
    AccelerateOrdering::METIS;

template <const auto& Value>
std::remove_cvref_t<decltype(Value)> constant(
    const Settings& /*settings*/, const ResolvedSettings& /*resolved*/,
    const ResolveContext& /*context*/) {
    return Value;
}

// Dense when backend = LAPACK asks for it, sparse otherwise.
Storage default_storage(const Settings& settings,
                        const ResolvedSettings& /*resolved*/,
                        const ResolveContext& /*context*/) {
    return settings.backend == Backend::LAPACK ? Storage::DENSE
                                               : Storage::SPARSE;
}

// The MKL library for the storage when the build has MKL. Without it,
// Accelerate for sparse storage when available, Eigen otherwise.
Backend default_backend(const Settings& /*settings*/,
                        const ResolvedSettings& resolved,
                        const ResolveContext& context) {
    const bool dense = resolved.storage == Storage::DENSE;
    if (context.mkl_available) {
        return dense ? Backend::LAPACK : Backend::PARDISO;
    }
    if (context.accelerate_available && !dense) {
        return Backend::ACCELERATE;
    }
    return Backend::EIGEN;
}

std::set<DataModelAttribute> default_output_attributes(
    const Settings& /*settings*/, const ResolvedSettings& /*resolved*/,
    const ResolveContext& /*context*/) {
    return {DataModelAttribute::T};
}

std::string default_output_name(const Settings& /*settings*/,
                                const ResolvedSettings& /*resolved*/,
                                const ResolveContext& context) {
    std::string name(enum_name(context.solver_type));
    std::ranges::transform(name, name.begin(), [](char letter) {
        return letter >= 'A' && letter <= 'Z'
                   ? static_cast<char>(letter - 'A' + 'a')
                   : letter;
    });
    return name;
}

// Whether pardiso.iparm sets the iteration on earlier factors or the level
// itself, which then decide how PARDISO reuses factors.
bool pardiso_pinned_without_reuse(const Settings& settings) {
    constexpr int iterative_step = 3;
    constexpr int two_level_step = 23;
    return settings.pardiso.iparm.has_value() &&
           (settings.pardiso.iparm->contains(iterative_step) ||
            settings.pardiso.iparm->contains(two_level_step));
}

// Iterating on earlier factors pays off where the matrix changes at every
// iteration of many time steps: a Crank-Nicolson transient with radiative
// couplings, whose linearisation follows the temperatures. auto_configure()
// makes the same choice for such a transient. A steady state keeps its
// direct factorizations: a few iterations from a far start, where earlier
// factors help little. Not when pardiso.iparm sets the iteration or the
// level.
bool default_reuse_factors(const Settings& settings,
                           const ResolvedSettings& resolved,
                           const ResolveContext& context) {
    if (context.solver_type != SolverType::CRANK_NICOLSON ||
        !context.has_radiation.value_or(false)) {
        return false;
    }
    if (resolved.backend == Backend::PARDISO) {
        return resolved.storage == Storage::SPARSE &&
               !pardiso_pinned_without_reuse(settings);
    }
    return resolved.backend == Backend::LAPACK &&
           resolved.storage == Storage::DENSE;
}

// The relative residual at which the iteration on old factors stops. It
// stays in each change, and the loop stops on a change below the tolerance,
// so the error it leaves scales with the tolerance: 1e-2 keeps it near 1 %
// of the tolerance on nodes with capacity and is the fastest such value.
// Nodes without capacity that are weakly coupled can carry more of it. When
// reuse_factors is itself the default, the solver promises the direct
// solve's answer, so it takes 1e-4, which costs little more than 1e-2: in
// 60-step transients of a random radiative network of 2 000 nodes and of a
// 10 000-node grid, 13 % and under 1 % more time with PARDISO's CGS; FGMRES
// on the two-level factors took as long at both in 100-step transients of
// the benchmark lattices of 8 000 and 64 000 nodes.
double default_reuse_tolerance(const Settings& settings,
                               const ResolvedSettings& /*resolved*/,
                               const ResolveContext& /*context*/) {
    constexpr double chosen_reuse = 1e-2;
    constexpr double default_reuse = 1e-4;
    return settings.reuse_factors.has_value() ? chosen_reuse : default_reuse;
}

// A millionth of the first step.
double default_min_time_step(const Settings& /*settings*/,
                             const ResolvedSettings& resolved,
                             const ResolveContext& /*context*/) {
    return resolved.time_step / min_step_divisor;
}

// The whole run, and at least the first step.
double default_max_time_step(const Settings& /*settings*/,
                             const ResolvedSettings& resolved,
                             const ResolveContext& /*context*/) {
    return std::max(resolved.end_time - resolved.start_time,
                    resolved.time_step);
}

std::map<int, int> default_iparm(const Settings& /*settings*/,
                                 const ResolvedSettings& /*resolved*/,
                                 const ResolveContext& /*context*/) {
    return {};
}

// Whether pardiso.iparm sets iparm[3] to an iteration on the previous
// factors (10 * L + K with K != 0), which works with the one-level
// factorization only.
bool iparm_iterates(const Settings& settings) {
    if (!settings.pardiso.iparm.has_value()) {
        return false;
    }
    constexpr int iterative_step = 3;
    constexpr int decimal = 10;
    const auto found = settings.pardiso.iparm->find(iterative_step);
    return found != settings.pardiso.iparm->end() &&
           found->second % decimal != 0;
}

// Whether reuse_factors takes PARDISO's own CGS on the one-level, minimum
// degree factors: on a densely coupled model, where it is faster than FGMRES
// on the two-level factors (dense_couplings_per_node), unless the level or
// the ordering is pinned.
bool reuse_on_one_level(const Settings& settings,
                        const ResolvedSettings& resolved,
                        const ResolveContext& context) {
    return resolved.reuse_factors && !settings.pardiso.level.has_value() &&
           settings.pardiso.ordering != PardisoOrdering::NESTED_DISSECTION &&
           context.couplings_per_node.value_or(0.0) >= dense_couplings_per_node;
}

// An iterating iparm[3], the minimum degree ordering and reuse on a densely
// coupled model need the one-level factorization.
bool needs_one_level(const Settings& settings, const ResolvedSettings& resolved,
                     const ResolveContext& context) {
    return iparm_iterates(settings) ||
           reuse_on_one_level(settings, resolved, context);
}

// Minimum degree whenever the factorization is one-level: nested dissection
// one-level can livelock, so it is never a default.
PardisoOrdering default_pardiso_ordering(const Settings& settings,
                                         const ResolvedSettings& resolved,
                                         const ResolveContext& context) {
    const bool one_level = settings.pardiso.level == PardisoLevel::ONE_LEVEL ||
                           needs_one_level(settings, resolved, context);
    return one_level ? PardisoOrdering::MIN_DEGREE
                     : PardisoOrdering::NESTED_DISSECTION;
}

// One-level only when something needs it.
PardisoLevel default_pardiso_level(const Settings& settings,
                                   const ResolvedSettings& resolved,
                                   const ResolveContext& context) {
    const bool one_level =
        settings.pardiso.ordering == PardisoOrdering::MIN_DEGREE ||
        needs_one_level(settings, resolved, context);
    return one_level ? PardisoLevel::ONE_LEVEL : PardisoLevel::TWO_LEVEL;
}

// ---------------------------------------------------------------------------
// Applicability beyond the solver type
// ---------------------------------------------------------------------------

// Every solver factorizes the network, except a transient with
// iteration_method = ESATAN, which iterates node by node.
bool solves_directly(const ResolvedSettings& resolved) {
    return resolved.iteration_method == IterationMethod::DIRECT;
}
bool reuses_factors(const ResolvedSettings& resolved) {
    return resolved.reuse_factors;
}
bool adapts_step(const ResolvedSettings& resolved) {
    return resolved.time_step_mode == TimeStepMode::ADAPTIVE;
}
bool uses_pardiso(const ResolvedSettings& resolved) {
    return solves_directly(resolved) && resolved.backend == Backend::PARDISO;
}
bool uses_mkl(const ResolvedSettings& resolved) {
    return solves_directly(resolved) && (resolved.backend == Backend::PARDISO ||
                                         resolved.backend == Backend::LAPACK);
}
bool uses_accelerate(const ResolvedSettings& resolved) {
    return solves_directly(resolved) && resolved.backend == Backend::ACCELERATE;
}
bool uses_eigen_sparse_lu(const ResolvedSettings& resolved) {
    return solves_directly(resolved) && resolved.backend == Backend::EIGEN &&
           resolved.storage == Storage::SPARSE &&
           resolved.factorization != Factorization::CHOLESKY;
}

// ---------------------------------------------------------------------------
// Reasons: why a default has its value, or what a set value resolves to;
// empty when there is nothing to add to "default" or "set"
// ---------------------------------------------------------------------------

using Reason = std::string (*)(const Settings&, const ResolvedSettings&,
                               const ResolveContext&);

std::string backend_reason(const Settings& /*settings*/,
                           const ResolvedSettings& resolved,
                           const ResolveContext& context) {
    std::string_view library = "this build has MKL";
    if (!context.mkl_available) {
        library = resolved.backend == Backend::ACCELERATE
                      ? "this build has no MKL; Accelerate is available"
                      : "this build has no MKL";
    }
    return std::format("{}; {} storage", library,
                       resolved.storage == Storage::DENSE ? "dense" : "sparse");
}

std::string factorization_reason(const Settings& settings,
                                 const ResolvedSettings& resolved,
                                 const ResolveContext& context) {
    if (settings.factorization.value_or(Factorization::AUTO) !=
        Factorization::AUTO) {
        return {};
    }
    if (resolved.factorization == Factorization::CHOLESKY) {
        return "AUTO: no radiative or one-way couplings, so the matrix is "
               "symmetric";
    }
    if (resolved.factorization == Factorization::AUTO) {
        return "AUTO: Cholesky or LU once the model is known";
    }
    if (context.has_radiation.value_or(false)) {
        return "AUTO: radiative couplings make the matrix unsymmetric";
    }
    if (context.has_one_way.value_or(false)) {
        return "AUTO: one-way couplings make the matrix unsymmetric";
    }
    return "AUTO: Eigen's sparse LU is preferred to its Cholesky";
}

std::string threads_reason(const Settings& settings,
                           const ResolvedSettings& /*resolved*/,
                           const ResolveContext& /*context*/) {
    return settings.threads.value_or(0) == 0
               ? "0: one thread for factors below a million entries, "
                 "otherwise the global setting, pycanha::solver_threads() "
                 "(by default MKL_NUM_THREADS or the physical cores)"
               : std::string{};
}

std::string reuse_factors_reason(const Settings& settings,
                                 const ResolvedSettings& resolved,
                                 const ResolveContext& context) {
    if (settings.reuse_factors.has_value()) {
        return {};
    }
    if (resolved.reuse_factors) {
        return "the radiative couplings change the matrix at every "
               "iteration: iterating on earlier factors avoids most "
               "factorizations";
    }
    if (!context.has_radiation.has_value()) {
        return "true for a transient with radiative couplings once the "
               "model is known";
    }
    if (!*context.has_radiation) {
        return "no radiative couplings: the matrix changes only when the "
               "couplings or the capacities do";
    }
    if (context.solver_type == SolverType::STEADY_STATE) {
        return "a steady state factorizes directly by default";
    }
    if (resolved.backend == Backend::EIGEN ||
        resolved.backend == Backend::ACCELERATE) {
        return std::format("{} cannot reuse factors",
                           enum_name(resolved.backend));
    }
    return "pardiso.iparm sets the iteration on earlier factors or the "
           "level itself";
}

std::string output_name_reason(const Settings& /*settings*/,
                               const ResolvedSettings& /*resolved*/,
                               const ResolveContext& /*context*/) {
    return "the solver type in lower case";
}

std::string min_time_step_reason(const Settings& settings,
                                 const ResolvedSettings& /*resolved*/,
                                 const ResolveContext& /*context*/) {
    return settings.min_time_step.has_value() ? std::string{}
                                              : "time_step / 1e6";
}

std::string max_time_step_reason(const Settings& settings,
                                 const ResolvedSettings& /*resolved*/,
                                 const ResolveContext& /*context*/) {
    return settings.max_time_step.has_value()
               ? std::string{}
               : "the whole run (end_time - start_time), at least time_step; "
                 "the output times also end steps";
}

// Why the one-level factorization is needed, empty when nothing needs it.
std::string one_level_cause(const Settings& settings,
                            const ResolvedSettings& resolved,
                            const ResolveContext& context) {
    if (reuse_on_one_level(settings, resolved, context)) {
        return "reuse_factors on a densely coupled model: PARDISO's own "
               "iteration on the one-level factors is faster there";
    }
    if (iparm_iterates(settings)) {
        return "pardiso.iparm[3] iterates on the previous factors, which "
               "needs the one-level factorization";
    }
    if (settings.pardiso.ordering == PardisoOrdering::MIN_DEGREE) {
        return "pardiso.ordering = MIN_DEGREE needs the one-level "
               "factorization";
    }
    return {};
}

std::string pardiso_level_reason(const Settings& settings,
                                 const ResolvedSettings& resolved,
                                 const ResolveContext& context) {
    if (settings.pardiso.level.has_value()) {
        return {};
    }
    const std::string cause = one_level_cause(settings, resolved, context);
    return cause.empty() ? "the factorization that does not livelock" : cause;
}

std::string pardiso_ordering_reason(const Settings& settings,
                                    const ResolvedSettings& resolved,
                                    const ResolveContext& /*context*/) {
    if (settings.pardiso.ordering.has_value()) {
        return {};
    }
    return resolved.pardiso.ordering == PardisoOrdering::MIN_DEGREE
               ? "one-level factorization: nested dissection with it can "
                 "livelock"
               : "nested dissection, the ordering of the two-level "
                 "factorization";
}

// ---------------------------------------------------------------------------
// The field table
// ---------------------------------------------------------------------------

// A member, or a member of a member group, of Settings or ResolvedSettings.
template <auto... Members>
struct Path;
template <auto Member>
struct Path<Member> {
    template <typename Object>
    static constexpr auto& of(Object& object) noexcept {
        return object.*Member;
    }
};
template <auto Group, auto Member>
struct Path<Group, Member> {
    template <typename Object>
    static constexpr auto& of(Object& object) noexcept {
        return (object.*Group).*Member;
    }
};

struct FieldEntry {
    SettingField info;
    bool (*is_set)(const Settings&);
    void (*unset)(Settings&);
    // Unset when the field is unset.
    std::optional<SettingValue> (*get)(const Settings&);
    void (*set)(Settings&, const SettingValue&, std::string_view);
    // Empty when the set value is valid (or the field unset).
    std::string_view (*check)(const Settings&);
    SettingValue (*get_resolved)(const ResolvedSettings&);
    // Copies the set value, if any.
    void (*take)(const Settings&, ResolvedSettings&);
    void (*take_default)(const Settings&, ResolvedSettings&,
                         const ResolveContext&);
    // Whether the field applies, given the fields resolved before it; null
    // when only the solver type decides.
    bool (*applies)(const ResolvedSettings&);
    std::string_view applies_reason;
    // Null when there is nothing to explain beyond "default" or "set".
    Reason reason;
};

template <typename Raw, typename Resolved, auto Default, auto Check>
struct FieldOps {
    using Value = std::remove_cvref_t<decltype(Raw::of(
        std::declval<Settings&>()))>::value_type;

    static bool is_set(const Settings& settings) {
        return Raw::of(settings).has_value();
    }
    static void unset(Settings& settings) { Raw::of(settings).reset(); }
    static std::optional<SettingValue> get(const Settings& settings) {
        const auto& value = Raw::of(settings);
        if (!value.has_value()) {
            return std::nullopt;
        }
        return Codec<Value>::encode(*value);
    }
    static void set(Settings& settings, const SettingValue& value,
                    std::string_view name) {
        Value decoded = Codec<Value>::decode(value, name);
        if (const std::string_view problem = Check(decoded); !problem.empty()) {
            throw std::invalid_argument(
                std::format("setting '{}' {}", name, problem));
        }
        Raw::of(settings) = std::move(decoded);
    }
    static std::string_view check(const Settings& settings) {
        const auto& value = Raw::of(settings);
        return value.has_value() ? Check(*value) : std::string_view{};
    }
    static SettingValue get_resolved(const ResolvedSettings& resolved) {
        return Codec<Value>::encode(Resolved::of(resolved));
    }
    static void take(const Settings& settings, ResolvedSettings& resolved) {
        if (const auto& value = Raw::of(settings); value.has_value()) {
            Resolved::of(resolved) = *value;
        }
    }
    static void take_default(const Settings& settings,
                             ResolvedSettings& resolved,
                             const ResolveContext& context) {
        Resolved::of(resolved) = Default(settings, resolved, context);
    }
};

template <typename Raw, typename Resolved, auto Default, auto Check>
constexpr FieldEntry field(SettingField info,
                           bool (*applies)(const ResolvedSettings&) = nullptr,
                           std::string_view applies_reason = {},
                           Reason reason = nullptr) {
    using Ops = FieldOps<Raw, Resolved, Default, Check>;
    return {.info = info,
            .is_set = &Ops::is_set,
            .unset = &Ops::unset,
            .get = &Ops::get,
            .set = &Ops::set,
            .check = &Ops::check,
            .get_resolved = &Ops::get_resolved,
            .take = &Ops::take,
            .take_default = &Ops::take_default,
            .applies = applies,
            .applies_reason = applies_reason,
            .reason = reason};
}

constexpr unsigned bit(SolverType type) {
    return 1U << static_cast<unsigned>(type);
}
constexpr auto all_types = static_cast<std::uint8_t>(
    bit(SolverType::STEADY_STATE) | bit(SolverType::CRANK_NICOLSON) |
    bit(SolverType::JACOBIAN_PROPAGATION));
constexpr auto transient_types = static_cast<std::uint8_t>(
    bit(SolverType::CRANK_NICOLSON) | bit(SolverType::JACOBIAN_PROPAGATION));
// The sensitivity solve reuses the factors of the last step for the
// derivatives, so they must belong to the current matrix.
constexpr auto reuse_types = static_cast<std::uint8_t>(
    bit(SolverType::STEADY_STATE) | bit(SolverType::CRANK_NICOLSON));
// The sensitivities of the Jacobian propagation follow the plain iteration.
constexpr auto relaxation_types = reuse_types;

constexpr std::string_view only_pardiso = "only with backend = PARDISO";
constexpr std::string_view only_mkl = "only with backend = PARDISO or LAPACK";
constexpr std::string_view only_direct = "only with iteration_method = DIRECT";
constexpr std::string_view only_adaptive =
    "only with time_step_mode = ADAPTIVE";
constexpr auto crank_nicolson_type =
    static_cast<std::uint8_t>(bit(SolverType::CRANK_NICOLSON));
constexpr auto steady_type =
    static_cast<std::uint8_t>(bit(SolverType::STEADY_STATE));

using S = Settings;
using R = ResolvedSettings;

// Resolution walks the table in order: a default or an applicability rule
// may only read fields above it.
constexpr std::size_t field_count = 32;
constexpr std::array<FieldEntry, field_count> field_table{
    field<Path<&S::tolerance>, Path<&R::tolerance>,
          &constant<default_tolerance>, &positive>(
        {.name = "tolerance",
         .group = "",
         .doc = "Convergence tolerance [K]: the iterations of the steady "
                "state, or of a time step, stop when no diffusive temperature "
                "changes by more than this between two iterations. A "
                "Crank-Nicolson step also stops when, after an undamped "
                "iteration and without reuse_factors, the changes shrink "
                "to at most half per iteration and the changes still to "
                "come, estimated as a geometric series from the last two, "
                "stay below it.",
         .mutability = Mutability::LIVE,
         .solver_types = all_types}),
    field<Path<&S::residual_tolerance>, Path<&R::residual_tolerance>,
          &constant<default_residual_tolerance>, &non_negative>(
        {.name = "residual_tolerance",
         .group = "",
         .doc = "Energy residual the steady state must also meet to be "
                "converged: the largest, over the diffusive nodes, of the "
                "net heat flow into the node over the heat through it (plus "
                "1e-9 of the largest heat through a node), from the "
                "couplings at the temperatures reached. Default: 0, which "
                "judges the convergence on tolerance alone; the residual is "
                "reported either way (SolverReport::max_relative_residual). "
                "A value such as 1e-6 keeps iterating where the temperatures "
                "change less than tolerance but a balance is still open.",
         .mutability = Mutability::LIVE,
         .solver_types = steady_type}),
    field<Path<&S::max_iterations>, Path<&R::max_iterations>,
          &constant<default_max_iterations>, &at_least_one>(
        {.name = "max_iterations",
         .group = "",
         .doc = "Maximum iterations of the steady state, or of each time "
                "step. Default: 10. A model whose couplings or loads depend "
                "steeply on the temperatures may need more, in particular a "
                "relaxed iteration (relaxation).",
         .mutability = Mutability::LIVE,
         .solver_types = all_types}),
    field<Path<&S::iteration_method>, Path<&R::iteration_method>,
          &constant<default_iteration_method>, &any_value<IterationMethod>>(
        {.name = "iteration_method",
         .group = "",
         .doc = "How the iterations of a time step reach its end "
                "temperatures. DIRECT: each iteration solves the network "
                "linearised at the last iterate with a factorization. "
                "ESATAN: ESATAN-TMS's iteration of its Crank-Nicolson "
                "routine, node by node and without a matrix: a forward step "
                "from the start of the step, then Gauss-Seidel sweeps (nodes "
                "with capacity in ascending node number, then those without, "
                "which are balanced, radiation included), every fourth sweep "
                "extrapolated with Aitken's formula for the nodes whose "
                "iterates rise; a node without capacity has C = 0, "
                "and the step ends on the first sweep that changes no "
                "temperature by tolerance or more. A callback before each "
                "iteration then sees the temperatures ESATAN's user logic "
                "sees at the same iteration (see CrankNicolson::iteration()). "
                "The settings of the factorization, the relaxation and the "
                "capacity scheme do not apply to it. Default: DIRECT.",
         .mutability = Mutability::INIT,
         .solver_types =
             static_cast<std::uint8_t>(bit(SolverType::CRANK_NICOLSON))}),
    field<Path<&S::formula_iterations>, Path<&R::formula_iterations>,
          &constant<default_formula_iterations>, &non_negative_count>(
        {.name = "formula_iterations",
         .group = "",
         .doc = "The iterations of a time step before which the formulas are "
                "applied (in the solver_loop callback): 0 before every "
                "iteration; N > 0 before the first N only, so that later "
                "iterations keep the values the formulas gave last, the "
                "temperature-dependent couplings and capacities of the step "
                "frozen after its N-th iteration. They are always applied at "
                "the start of a step, and with N > 0 not at its end: its "
                "outputs and after_timestep callback see those values. "
                "ESATAN-TMS refreshes its "
                "temperature-dependent data this way with N = 2, unless its "
                "METHOD is 2 (every iteration). Default: 0.",
         .mutability = Mutability::LIVE,
         .solver_types =
             static_cast<std::uint8_t>(bit(SolverType::CRANK_NICOLSON))}),
    field<Path<&S::relaxation>, Path<&R::relaxation>,
          &constant<default_relaxation>, &in_unit_interval>(
        {.name = "relaxation",
         .group = "",
         .doc = "Relaxation factor w in (0, 1]: each iteration of the steady "
                "state, or of a time step, moves the temperatures by w times "
                "the change its linear solve asks for; the iteration that "
                "meets the tolerance takes the whole change. With "
                "relaxation_mode = FIXED the factor of every iteration, with "
                "ADAPTIVE the factor of the first iteration of each loop. A "
                "factor below 1 makes a loop converge that oscillates because "
                "a coupling or load depends steeply on the temperatures (a "
                "temperature-dependent emissivity, for instance); the "
                "converged temperatures do not depend on it. Default: 1.",
         .mutability = Mutability::LIVE,
         .solver_types = relaxation_types},
        &solves_directly, only_direct),
    field<Path<&S::relaxation_mode>, Path<&R::relaxation_mode>,
          &constant<default_relaxation_mode>, &any_value<RelaxationMode>>(
        {.name = "relaxation_mode",
         .group = "",
         .doc = "FIXED: every iteration uses relaxation. ADAPTIVE: the first "
                "iteration of each loop uses relaxation, the next ones a "
                "factor estimated from the last two changes (Aitken's "
                "dynamic relaxation), within [0.01, 1]; an undamped loop "
                "stays undamped while its changes shrink four times or more "
                "per iteration. It approaches the fastest factor of an "
                "oscillating loop and stays at 1 on a loop that converges by "
                "itself. The report gives the smallest and the last "
                "factor used. Default: ADAPTIVE, which on models that "
                "converge without relaxation gives the same iterations and "
                "temperatures as FIXED with relaxation = 1.",
         .mutability = Mutability::LIVE,
         .solver_types = relaxation_types},
        &solves_directly, only_direct),
    field<Path<&S::storage>, Path<&R::storage>, &default_storage,
          &any_value<Storage>>(
        {.name = "storage",
         .group = "",
         .doc = "SPARSE or DENSE storage of the matrix. DENSE needs n^2 * 8 "
                "bytes per matrix and pays off for small models whose nodes "
                "are coupled to most of the others. Default: SPARSE, or DENSE "
                "with backend = LAPACK.",
         .mutability = Mutability::INIT,
         .solver_types = all_types},
        &solves_directly, only_direct),
    field<Path<&S::backend>, Path<&R::backend>, &default_backend,
          &any_value<Backend>>(
        {.name = "backend",
         .group = "",
         .doc = "Library that factorizes the matrix: PARDISO (sparse) or "
                "LAPACK (dense) in builds with MKL, ACCELERATE (sparse) in "
                "macOS builds on macOS 15.5 or newer, EIGEN (both) in every "
                "build. Default: the MKL library for the storage in builds "
                "with MKL, otherwise ACCELERATE for sparse storage where "
                "available, EIGEN otherwise.",
         .mutability = Mutability::INIT,
         .solver_types = all_types},
        &solves_directly, only_direct, &backend_reason),
    field<Path<&S::factorization>, Path<&R::factorization>,
          &constant<default_factorization>, &any_value<Factorization>>(
        {.name = "factorization",
         .group = "",
         .doc = "LU, CHOLESKY or AUTO. CHOLESKY needs a model without "
                "radiative couplings. AUTO is Cholesky for such a model with "
                "PARDISO, ACCELERATE, LAPACK or dense Eigen, LU otherwise.",
         .mutability = Mutability::INIT,
         .solver_types = all_types},
        &solves_directly, only_direct, &factorization_reason),
    field<Path<&S::reuse_factors>, Path<&R::reuse_factors>,
          &default_reuse_factors, &any_value<bool>>(
        {.name = "reuse_factors",
         .group = "",
         .doc = "Solve a changed matrix by iterating on the factors of an "
                "earlier one. Faster when the matrix changes little between "
                "iterations or time steps. Each iteration then solves for "
                "the temperature change, A dT = b - A T, so the iteration's "
                "residual (reuse_tolerance) stays in a change that shrinks "
                "as the solve converges, not in the temperatures. LAPACK "
                "and PARDISO's two-level factors iterate with FGMRES, "
                "preconditioned by a solve on the earlier factors, 20 "
                "iterations at most; PARDISO's one-level factors with "
                "PARDISO's own CGS (iparm[3], overridden by pardiso.iparm), "
                "faster on models with at least 700 couplings per diffusive "
                "node, where pardiso.level then defaults to ONE_LEVEL. Not "
                "with EIGEN or ACCELERATE. "
                "The matrix is factorized again when that iteration fails "
                "and, in a Crank-Nicolson transient, when an iteration on "
                "earlier factors shrinks the temperature change by less "
                "than a factor 4, or, with radiative couplings, when the "
                "temperature of a node with capacity has moved since the "
                "factorization by enough to change its cube by more than "
                "15 %. Default: true for a Crank-Nicolson transient of a "
                "model with radiative "
                "couplings with PARDISO (unless pardiso.iparm sets iparm[3] "
                "or iparm[23]) or LAPACK; false otherwise.",
         .mutability = Mutability::INIT,
         .solver_types = reuse_types},
        &solves_directly, only_direct, &reuse_factors_reason),
    field<Path<&S::reuse_tolerance>, Path<&R::reuse_tolerance>,
          &default_reuse_tolerance, &below_one>(
        {.name = "reuse_tolerance",
         .group = "",
         .doc = "Relative residual at which the iteration on old factors "
                "stops (reuse_factors). It is left in each change, so the "
                "temperatures keep about reuse_tolerance x tolerance of it "
                "on nodes with capacity, more on weakly coupled nodes "
                "without capacity. FGMRES stops at it; PARDISO's CGS at the "
                "decade at or below it (iparm[3] = 10 L + 1 for 1e-L). "
                "Default: 1e-2 when reuse_factors is set, 1e-4 when "
                "reuse_factors is true by default (the direct solve's "
                "answer within the tolerance).",
         .mutability = Mutability::INIT,
         .solver_types = reuse_types},
        &reuses_factors, "only with reuse_factors = true"),
    field<Path<&S::fixed_couplings>, Path<&R::fixed_couplings>,
          &constant<default_fixed_couplings>, &any_value<bool>>(
        {.name = "fixed_couplings",
         .group = "",
         .doc = "The user's promise that the conductive, radiative and "
                "one-way couplings and the capacities stay as they are when "
                "solve() starts: no formula or callback changes them during "
                "the run. "
                "The constant part of the matrix is then built once per "
                "solve(), and the matrix is factorized again only when the "
                "temperatures change it (never without radiative couplings). "
                "initialize() and solve() refuse active formulas of the node "
                "temperatures that set couplings or capacities; anything "
                "else is trusted, not checked: a change during the run gives "
                "wrong results. "
                "Default: false, every iteration reads the couplings and the "
                "capacities again. auto_configure() never sets it.",
         .mutability = Mutability::INIT,
         .solver_types = all_types},
        &solves_directly, only_direct),
    field<Path<&S::threads>, Path<&R::threads>, &constant<default_threads>,
          &non_negative_count>(
        {.name = "threads",
         .group = "",
         .doc = "Threads of the PARDISO and LAPACK calls. 0: one thread when "
                "the factors hold fewer than a million entries (PARDISO's "
                "count at the analysis, n^2 for LAPACK), where more threads "
                "cost more than they save; the global setting, "
                "pycanha::solver_threads(), otherwise. With more than one "
                "thread they sleep as soon as a parallel region ends, so "
                "that they do not take the CPUs of other processes, and "
                "initialize() logs a warning when other processes leave "
                "fewer CPUs free. The sparse matrix assembly runs on this "
                "count when it is set, on pycanha::solver_threads() "
                "otherwise (with the other backends too), and on one thread "
                "below 128k stored entries.",
         .mutability = Mutability::LIVE,
         .solver_types = all_types},
        &uses_mkl, only_mkl, &threads_reason),
    field<Path<&S::start_time>, Path<&R::start_time>, &constant<default_time>,
          &finite>({.name = "start_time",
                    .group = "",
                    .doc = "Start of the transient [s].",
                    .mutability = Mutability::INIT,
                    .solver_types = transient_types}),
    field<Path<&S::end_time>, Path<&R::end_time>, &constant<default_time>,
          &finite>({.name = "end_time",
                    .group = "",
                    .doc = "End of the transient [s].",
                    .mutability = Mutability::INIT,
                    .solver_types = transient_types}),
    field<Path<&S::time_step>, Path<&R::time_step>, &constant<default_time>,
          &positive>({.name = "time_step",
                      .group = "",
                      .doc = "Time step [s]. Required. When the run is not "
                             "a whole number of steps, its last one or two "
                             "steps are shorter, so that it ends at "
                             "end_time. With time_step_mode = ADAPTIVE, the "
                             "length of the first step.",
                      .mutability = Mutability::INIT,
                      .solver_types = transient_types}),
    field<Path<&S::time_step_mode>, Path<&R::time_step_mode>,
          &constant<default_time_step_mode>, &any_value<TimeStepMode>>(
        {.name = "time_step_mode",
         .group = "",
         .doc = "FIXED: every step is time_step long. ADAPTIVE: the length "
                "of each step follows an estimate of its local error: each "
                "step is solved whole and again as two halves, which are "
                "kept, and a third of their difference estimates their "
                "error (about three solves per step). The steps grow where "
                "the temperatures change smoothly and shorten where they "
                "change fast, as at the entry to and the exit from an "
                "eclipse. A step whose estimate exceeds step_tolerance on a "
                "node with capacity, or whose iterations stop at "
                "max_iterations, is taken again from its start with a "
                "shorter length; the callbacks before its iterations then "
                "run again, after_timestep and the outputs only once the "
                "step is accepted. Steps stay within [min_time_step, "
                "max_time_step] and end exactly at every output time and at "
                "end_time. The report gives the shortest and the longest "
                "step and the rejected ones. Default: FIXED.",
         .mutability = Mutability::INIT,
         .solver_types = crank_nicolson_type},
        &solves_directly, only_direct),
    field<Path<&S::step_tolerance>, Path<&R::step_tolerance>,
          &constant<default_step_tolerance>, &positive>(
        {.name = "step_tolerance",
         .group = "",
         .doc = "Largest estimated local error of a time step [K] on any node "
                "with capacity (time_step_mode = ADAPTIVE). The error over a "
                "run adds up from these and from the iterations' own error "
                "(tolerance), which the estimate also reads: keep it ten "
                "times the tolerance or more. Default: 0.01.",
         .mutability = Mutability::LIVE,
         .solver_types = crank_nicolson_type},
        &adapts_step, only_adaptive),
    field<Path<&S::min_time_step>, Path<&R::min_time_step>,
          &default_min_time_step, &positive>(
        {.name = "min_time_step",
         .group = "",
         .doc = "Shortest time step [s] (time_step_mode = ADAPTIVE). A step "
                "of this length is accepted whatever its error estimate; the "
                "report counts those steps and the first one logs a WARN. "
                "Only an output time or end_time closer than it ends a "
                "step sooner. Default: time_step / 1e6.",
         .mutability = Mutability::LIVE,
         .solver_types = crank_nicolson_type},
        &adapts_step, only_adaptive, &min_time_step_reason),
    field<Path<&S::max_time_step>, Path<&R::max_time_step>,
          &default_max_time_step, &positive>(
        {.name = "max_time_step",
         .group = "",
         .doc = "Longest time step [s] (time_step_mode = ADAPTIVE). The "
                "callbacks see the temperatures only at the ends of the "
                "steps and of their iterations: bound the step when a "
                "callback switches heaters or other logic. Default: the "
                "whole run, at least time_step; the output times also end "
                "steps.",
         .mutability = Mutability::LIVE,
         .solver_types = crank_nicolson_type},
        &adapts_step, only_adaptive, &max_time_step_reason),
    field<Path<&S::output_interval>, Path<&R::output_interval>,
          &constant<default_time>, &non_negative>(
        {.name = "output_interval",
         .group = "",
         .doc = "Time between stored outputs [s]; 0 stores only the start "
                "and the end.",
         .mutability = Mutability::INIT,
         .solver_types = transient_types}),
    field<Path<&S::output_attributes>, Path<&R::output_attributes>,
          &default_output_attributes, &any_value<std::set<DataModelAttribute>>>(
        {.name = "output_attributes",
         .group = "",
         .doc = "Node attributes stored at each output. Default: the "
                "temperatures only.",
         .mutability = Mutability::INIT,
         .solver_types = transient_types}),
    field<Path<&S::output_name>, Path<&R::output_name>, &default_output_name,
          &not_empty>({.name = "output_name",
                       .group = "",
                       .doc = "Name of the output model in the thermal data. "
                              "Default: the solver type in lower case.",
                       .mutability = Mutability::INIT,
                       .solver_types = transient_types},
                      nullptr, {}, &output_name_reason),
    field<Path<&S::capacity_delta>, Path<&R::capacity_delta>,
          &constant<default_capacity_delta>, &non_negative>(
        {.name = "capacity_delta",
         .group = "",
         .doc = "Added to every thermal capacity [J/K], so that nodes "
                "without capacity can be integrated.",
         .mutability = Mutability::INIT,
         .solver_types = transient_types},
        &solves_directly, only_direct),
    field<Path<&S::capacity_scheme>, Path<&R::capacity_scheme>,
          &constant<default_capacity_scheme>, &any_value<CapacityScheme>>(
        {.name = "capacity_scheme",
         .group = "",
         .doc = "How a capacity that changes over a time step (a formula or "
                "a callback that sets C) is integrated. AVERAGE_RATE: the "
                "temperature change is the time step times the average of "
                "the rates of change dT/dt = C^-1 (K T + Q) at the two ends "
                "of the step, each with its own C. AVERAGE_CAPACITY: the "
                "average of the two end capacities times the temperature "
                "change equals the time step times the average heat flow, "
                "which conserves energy exactly when C is linear in T over "
                "the step. Both are second order and cost the same; they "
                "give the same steps for constant capacities. Default: "
                "AVERAGE_RATE.",
         .mutability = Mutability::LIVE,
         .solver_types = transient_types},
        &solves_directly, only_direct),
    field<Path<&S::pardiso, &PardisoSettings::ordering>,
          Path<&R::pardiso, &ResolvedPardiso::ordering>,
          &default_pardiso_ordering, &any_value<PardisoOrdering>>(
        {.name = "pardiso.ordering",
         .group = "pardiso",
         .doc = "Fill-reducing ordering. Default: NESTED_DISSECTION, or "
                "MIN_DEGREE with the one-level factorization.",
         .mutability = Mutability::INIT,
         .solver_types = all_types},
        &uses_pardiso, only_pardiso, &pardiso_ordering_reason),
    field<Path<&S::pardiso, &PardisoSettings::level>,
          Path<&R::pardiso, &ResolvedPardiso::level>, &default_pardiso_level,
          &any_value<PardisoLevel>>(
        {.name = "pardiso.level",
         .group = "pardiso",
         .doc = "Numerical factorization. Default: TWO_LEVEL, or ONE_LEVEL "
                "when pardiso.ordering is MIN_DEGREE, pardiso.iparm[3] "
                "iterates, or reuse_factors is true on a model with at least "
                "700 couplings per diffusive node.",
         .mutability = Mutability::INIT,
         .solver_types = all_types},
        &uses_pardiso, only_pardiso, &pardiso_level_reason),
    field<Path<&S::pardiso, &PardisoSettings::iparm>,
          Path<&R::pardiso, &ResolvedPardiso::iparm>, &default_iparm,
          &iparm_indices>(
        {.name = "pardiso.iparm",
         .group = "pardiso",
         .doc = "PARDISO iparm entries (zero-based index: value) applied "
                "after every other setting, for diagnosis and workarounds.",
         .mutability = Mutability::INIT,
         .solver_types = all_types},
        &uses_pardiso, only_pardiso),
    field<Path<&S::pardiso, &PardisoSettings::verbose>,
          Path<&R::pardiso, &ResolvedPardiso::verbose>,
          &constant<default_verbose>, &any_value<bool>>(
        {.name = "pardiso.verbose",
         .group = "pardiso",
         .doc = "Print PARDISO's statistics to standard output.",
         .mutability = Mutability::LIVE,
         .solver_types = all_types},
        &uses_pardiso, only_pardiso),
    field<Path<&S::eigen, &EigenSettings::ordering>,
          Path<&R::eigen, &ResolvedEigen::ordering>,
          &constant<default_eigen_ordering>, &any_value<EigenOrdering>>(
        {.name = "eigen.ordering",
         .group = "eigen",
         .doc = "Ordering of Eigen's sparse LU. Default: COLAMD.",
         .mutability = Mutability::INIT,
         .solver_types = all_types},
        &uses_eigen_sparse_lu,
        "only with backend = EIGEN, sparse storage and an LU factorization"),
    field<Path<&S::accelerate, &AccelerateSettings::ordering>,
          Path<&R::accelerate, &ResolvedAccelerate::ordering>,
          &constant<default_accelerate_ordering>,
          &any_value<AccelerateOrdering>>(
        {.name = "accelerate.ordering",
         .group = "accelerate",
         .doc = "Fill-reducing ordering of Accelerate's LU and Cholesky. "
                "Default: METIS.",
         .mutability = Mutability::INIT,
         .solver_types = all_types},
        &uses_accelerate, "only with backend = ACCELERATE"),
};

constexpr std::array<SettingField, field_count> make_public_fields() {
    std::array<SettingField, field_count> fields{};
    for (std::size_t index = 0; index < field_count; ++index) {
        fields.at(index) = field_table.at(index).info;
    }
    return fields;
}

constexpr std::array<SettingField, field_count> public_fields =
    make_public_fields();

std::optional<std::size_t> find_field(std::string_view name) noexcept {
    for (std::size_t index = 0; index < field_table.size(); ++index) {
        if (field_table.at(index).info.name == name) {
            return index;
        }
    }
    return std::nullopt;
}

std::size_t field_index(std::string_view name) {
    const auto index = find_field(name);
    if (!index.has_value()) {
        throw std::invalid_argument(std::format("unknown setting '{}'", name));
    }
    return *index;
}

constexpr std::string_view solver_type_key = "solver_type";

// ---------------------------------------------------------------------------
// Resolution
// ---------------------------------------------------------------------------

struct Resolution {
    ResolvedSettings resolved;
    std::vector<std::string> contradictions;
};

// AUTO becomes LU or Cholesky once the backend and the model are known; it
// stays AUTO without a model. Eigen's sparse LU is preferred to its sparse
// Cholesky (LDLT), which is faster only on some conduction models.
void resolve_auto_factorization(ResolvedSettings& resolved,
                                const ResolveContext& context) {
    if (resolved.factorization != Factorization::AUTO) {
        return;
    }
    if (resolved.backend == Backend::EIGEN &&
        resolved.storage == Storage::SPARSE) {
        resolved.factorization = Factorization::LU;
    } else if (context.has_radiation.has_value()) {
        const bool unsymmetric =
            *context.has_radiation || context.has_one_way.value_or(false);
        resolved.factorization =
            unsymmetric ? Factorization::LU : Factorization::CHOLESKY;
    }
}

void check_pardiso(const Settings& settings, const ResolvedSettings& resolved,
                   const ResolveContext& context,
                   std::vector<std::string>& contradictions) {
    if (!context.mkl_available) {
        contradictions.emplace_back("backend = PARDISO needs a build with MKL");
    }
    if (resolved.storage == Storage::DENSE) {
        contradictions.emplace_back(
            "backend = PARDISO needs storage = SPARSE; use backend = LAPACK "
            "or EIGEN for dense storage");
    }
    if (iparm_iterates(settings) &&
        resolved.pardiso.level == PardisoLevel::TWO_LEVEL) {
        contradictions.emplace_back(
            "pardiso.iparm[3] iterates on the previous factors and needs "
            "pardiso.level = ONE_LEVEL");
    }
    if (resolved.pardiso.ordering == PardisoOrdering::MIN_DEGREE &&
        resolved.pardiso.level == PardisoLevel::TWO_LEVEL) {
        contradictions.emplace_back(
            "pardiso.ordering = MIN_DEGREE needs pardiso.level = ONE_LEVEL: "
            "the two-level factorization uses nested dissection");
    }
}

void check_accelerate(const ResolvedSettings& resolved,
                      const ResolveContext& context,
                      std::vector<std::string>& contradictions) {
    if (!context.accelerate_available) {
        contradictions.emplace_back(
            "backend = ACCELERATE needs a macOS build with Accelerate, "
            "running on macOS 15.5 or newer");
    }
    if (resolved.storage == Storage::DENSE) {
        contradictions.emplace_back(
            "backend = ACCELERATE needs storage = SPARSE; use backend = "
            "LAPACK or EIGEN for dense storage");
    }
    if (resolved.reuse_factors) {
        contradictions.emplace_back(
            "reuse_factors = true needs backend = PARDISO or LAPACK: "
            "Accelerate cannot reuse factors");
    }
}

void check_transient(const Settings& settings, const ResolvedSettings& resolved,
                     const ResolveContext& context,
                     std::vector<std::string>& contradictions) {
    const std::string_view type = enum_name(context.solver_type);
    if (!settings.time_step.has_value()) {
        contradictions.push_back(std::format("{} needs time_step", type));
    }
    if (resolved.end_time < resolved.start_time) {
        contradictions.emplace_back("end_time is before start_time");
    }
}

// The step bounds of time_step_mode = ADAPTIVE, and a step tolerance that
// the iterations' own error would blur.
void check_adaptive_step(Resolution& out) {
    ResolvedSettings& resolved = out.resolved;
    if (resolved.time_step_mode != TimeStepMode::ADAPTIVE) {
        return;
    }
    if (resolved.min_time_step > resolved.max_time_step) {
        out.contradictions.emplace_back("min_time_step is above max_time_step");
    }
    constexpr double tolerance_ratio = 10.0;
    if (resolved.step_tolerance < tolerance_ratio * resolved.tolerance) {
        resolved.warnings.push_back(std::format(
            "step_tolerance = {} is below ten times tolerance = {}: the error "
            "estimate of a step also reads the error its iterations leave, "
            "which may then shorten the steps",
            resolved.step_tolerance, resolved.tolerance));
    }
}

void check_combinations(const Settings& settings, const ResolveContext& context,
                        Resolution& out) {
    const ResolvedSettings& resolved = out.resolved;
    auto& contradictions = out.contradictions;
    if (resolved.backend == Backend::PARDISO) {
        check_pardiso(settings, resolved, context, contradictions);
    } else if (resolved.backend == Backend::LAPACK) {
        if (!context.mkl_available) {
            contradictions.emplace_back(
                "backend = LAPACK needs a build with MKL");
        }
        if (resolved.storage == Storage::SPARSE) {
            contradictions.emplace_back(
                "backend = LAPACK needs storage = DENSE");
        }
    } else if (resolved.backend == Backend::ACCELERATE) {
        check_accelerate(resolved, context, contradictions);
    } else if (resolved.reuse_factors) {
        contradictions.emplace_back(
            "reuse_factors = true needs backend = PARDISO or LAPACK: Eigen "
            "cannot reuse factors");
    }
    if (resolved.factorization == Factorization::CHOLESKY &&
        context.has_radiation.value_or(false)) {
        contradictions.emplace_back(
            "factorization = CHOLESKY needs a model without radiative "
            "couplings");
    }
    if (resolved.factorization == Factorization::CHOLESKY &&
        context.has_one_way.value_or(false)) {
        contradictions.emplace_back(
            "factorization = CHOLESKY needs a model without one-way "
            "couplings: they make the matrix unsymmetric");
    }
    if (context.solver_type != SolverType::STEADY_STATE) {
        check_transient(settings, resolved, context, contradictions);
        check_adaptive_step(out);
    }
    if (resolved.backend == Backend::PARDISO &&
        resolved.pardiso.level == PardisoLevel::ONE_LEVEL &&
        resolved.pardiso.ordering == PardisoOrdering::NESTED_DISSECTION) {
        out.resolved.warnings.emplace_back(
            "pardiso.ordering = NESTED_DISSECTION with pardiso.level = "
            "ONE_LEVEL can livelock with MKL 2025.3 at 4 or more threads on "
            "some radiative models; MIN_DEGREE or TWO_LEVEL avoid it");
    }
}

// Every field takes its value or default; nothing is thrown.
Resolution resolve_unchecked(const Settings& settings,
                             const ResolveContext& context) {
    Resolution out;
    ResolvedSettings& resolved = out.resolved;
    resolved.solver_type = context.solver_type;
    resolved.fields.resize(field_table.size());
    for (std::size_t index = 0; index < field_table.size(); ++index) {
        const FieldEntry& entry = field_table.at(index);
        const bool for_type = entry.info.applies_to(context.solver_type);
        const bool applies =
            for_type && (entry.applies == nullptr || entry.applies(resolved));
        resolved.fields.at(index).applies = applies;
        if (entry.is_set(settings)) {
            if (const auto problem = entry.check(settings); !problem.empty()) {
                out.contradictions.push_back(
                    std::format("{} {}", entry.info.name, problem));
            }
            if (applies) {
                entry.take(settings, resolved);
                resolved.fields.at(index).origin = Origin::USER;
                continue;
            }
            resolved.not_applied.push_back(
                {.name = std::string(entry.info.name),
                 .reason = for_type
                               ? std::string(entry.applies_reason)
                               : std::format("not used by {}",
                                             enum_name(context.solver_type))});
        }
        entry.take_default(settings, resolved, context);
    }
    resolve_auto_factorization(resolved, context);
    check_combinations(settings, context, out);
    return out;
}

// ---------------------------------------------------------------------------
// Printing
// ---------------------------------------------------------------------------

std::string format_value(const SettingValue& value) {
    struct Formatter {
        std::string operator()(bool flag) const {
            return flag ? "true" : "false";
        }
        std::string operator()(std::int64_t integer) const {
            return std::format("{}", integer);
        }
        std::string operator()(double number) const {
            return std::format("{}", number);
        }
        std::string operator()(const std::string& text) const { return text; }
        std::string operator()(const std::map<int, int>& entries) const {
            std::string text = "{";
            for (const auto& [index, entry] : entries) {
                text += std::format("{}{}: {}", text.size() > 1 ? ", " : "",
                                    index, entry);
            }
            return text + "}";
        }
        std::string operator()(const std::vector<std::string>& names) const {
            std::string text = "{";
            for (const std::string& name : names) {
                text += std::format("{}{}", text.size() > 1 ? ", " : "", name);
            }
            return text + "}";
        }
    };
    return std::visit(Formatter{}, value);
}

constexpr int name_width = 19;

std::string print_set_fields(const Settings& settings) {
    std::string text = "Settings (no solver type)";
    bool any = false;
    for (const FieldEntry& entry : field_table) {
        if (const auto value = entry.get(settings); value.has_value()) {
            text += std::format("\n  {:<{}}{}", entry.info.name, name_width,
                                format_value(*value));
            any = true;
        }
    }
    return any ? text : text + ": nothing set";
}

std::string print_for_type(const Settings& settings, SolverType type) {
    const Resolution resolution = resolve_unchecked(
        settings,
        ResolveContext{.solver_type = type,
                       .has_radiation = std::nullopt,
                       .has_one_way = std::nullopt,
                       .mkl_available = MKL_ENABLED,
                       .accelerate_available = accelerate_available()});
    const ResolvedSettings& resolved = resolution.resolved;
    std::string text = std::format("Settings for {}", enum_name(type));
    for (std::size_t index = 0; index < field_table.size(); ++index) {
        const auto& state = resolved.fields.at(index);
        if (!state.applies) {
            continue;
        }
        const FieldEntry& entry = field_table.at(index);
        text +=
            std::format("\n  {:<{}}{}{}", entry.info.name, name_width,
                        format_value(entry.get_resolved(resolved)),
                        state.origin == Origin::DEFAULT ? "  (default)" : "");
    }
    if (!resolved.not_applied.empty()) {
        text += std::format("\nSet but not applied to {}", enum_name(type));
        for (const NotApplied& ignored : resolved.not_applied) {
            const FieldEntry& entry = field_table.at(field_index(ignored.name));
            text += std::format("\n  {:<{}}{}  {}", ignored.name, name_width,
                                format_value(entry.get(settings).value_or(
                                    SettingValue{std::string{}})),
                                ignored.reason);
        }
    }
    for (const std::string& warning : resolved.warnings) {
        text += std::format("\nWarning: {}", warning);
    }
    for (const std::string& contradiction : resolution.contradictions) {
        text += std::format("\nError: {}", contradiction);
    }
    return text;
}

std::string join(const std::vector<std::string>& parts) {
    std::string text;
    for (const std::string& part : parts) {
        text += text.empty() ? part : "; " + part;
    }
    return text;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public functions
// ---------------------------------------------------------------------------

std::string_view to_string(SolverType type) noexcept { return enum_name(type); }
std::string_view to_string(Storage storage) noexcept {
    return enum_name(storage);
}
std::string_view to_string(Backend backend) noexcept {
    return enum_name(backend);
}
std::string_view to_string(Factorization factorization) noexcept {
    return enum_name(factorization);
}
std::string_view to_string(PardisoOrdering ordering) noexcept {
    return enum_name(ordering);
}
std::string_view to_string(PardisoLevel level) noexcept {
    return enum_name(level);
}
std::string_view to_string(EigenOrdering ordering) noexcept {
    return enum_name(ordering);
}
std::string_view to_string(AccelerateOrdering ordering) noexcept {
    return enum_name(ordering);
}
std::string_view to_string(TimeStepMode mode) noexcept {
    return enum_name(mode);
}
std::string_view to_string(CapacityScheme scheme) noexcept {
    return enum_name(scheme);
}
std::string_view to_string(IterationMethod method) noexcept {
    return enum_name(method);
}
std::string_view to_string(RelaxationMode mode) noexcept {
    return enum_name(mode);
}
std::string_view to_string(Mutability mutability) noexcept {
    return enum_name(mutability);
}
std::string_view to_string(Origin origin) noexcept { return enum_name(origin); }

std::set<DataModelAttribute> all_dense_output_attributes() {
    return {DataModelAttribute::T,   DataModelAttribute::C,
            DataModelAttribute::QS,  DataModelAttribute::QA,
            DataModelAttribute::QE,  DataModelAttribute::QI,
            DataModelAttribute::QR,  DataModelAttribute::A,
            DataModelAttribute::APH, DataModelAttribute::EPS,
            DataModelAttribute::FX,  DataModelAttribute::FY,
            DataModelAttribute::FZ};
}

std::set<DataModelAttribute> all_output_attributes() {
    auto attributes = all_dense_output_attributes();
    attributes.insert({DataModelAttribute::KL, DataModelAttribute::KR,
                       DataModelAttribute::JAC});
    return attributes;
}

std::span<const SettingField> setting_fields() noexcept {
    return public_fields;
}

const SettingField& setting_field(std::string_view name) {
    return public_fields.at(field_index(name));
}

bool Settings::is_set(std::string_view name) const {
    if (name == solver_type_key) {
        return solver_type.has_value();
    }
    return field_table.at(field_index(name)).is_set(*this);
}

std::optional<SettingValue> Settings::get(std::string_view name) const {
    if (name == solver_type_key) {
        return solver_type.has_value()
                   ? std::optional<SettingValue>{Codec<SolverType>::encode(
                         *solver_type)}
                   : std::nullopt;
    }
    return field_table.at(field_index(name)).get(*this);
}

void Settings::set(std::string_view name, const SettingValue& value) {
    if (name == solver_type_key) {
        solver_type = Codec<SolverType>::decode(value, name);
        return;
    }
    const FieldEntry& entry = field_table.at(field_index(name));
    entry.set(*this, value, entry.info.name);
}

void Settings::unset(std::string_view name) {
    if (name == solver_type_key) {
        solver_type.reset();
        return;
    }
    field_table.at(field_index(name)).unset(*this);
}

SettingsDict Settings::to_dict() const {
    SettingsDict dict;
    if (solver_type.has_value()) {
        dict.emplace(solver_type_key, Codec<SolverType>::encode(*solver_type));
    }
    for (const FieldEntry& entry : field_table) {
        if (auto value = entry.get(*this); value.has_value()) {
            dict.emplace(entry.info.name, std::move(*value));
        }
    }
    return dict;
}

Settings Settings::from_dict(const SettingsDict& dict) {
    Settings settings;
    for (const auto& [name, value] : dict) {
        settings.set(name, value);
    }
    return settings;
}

std::string Settings::to_string() const {
    return solver_type.has_value() ? print_for_type(*this, *solver_type)
                                   : print_set_fields(*this);
}

ResolveContext resolve_context(SolverType type,
                               const ThermalMathematicalModel& model) {
    const CouplingMatrices& conductive = model.network().conductive_matrices();
    const CouplingMatrices& radiative = model.network().radiative_matrices();
    const auto diffusive =
        static_cast<double>(model.nodes().get_num_diff_nodes());
    const auto couplings =
        static_cast<double>(conductive.get_num_diff_diff_couplings() +
                            radiative.get_num_diff_diff_couplings());
    return {
        .solver_type = type,
        .has_radiation = radiative.get_num_diff_diff_couplings() != 0 ||
                         radiative.get_num_diff_bound_couplings() != 0,
        .has_one_way =
            model.network().one_way_couplings().get_num_diffusive_couplings() !=
            0,
        .couplings_per_node =
            diffusive > 0.0 ? (2.0 * couplings) / diffusive : 0.0,
        .mkl_available = MKL_ENABLED,
        .accelerate_available = accelerate_available()};
}

bool ResolvedSettings::applies(std::string_view name) const {
    return fields.at(field_index(name)).applies;
}

Origin ResolvedSettings::origin(std::string_view name) const {
    return fields.at(field_index(name)).origin;
}

SettingValue ResolvedSettings::value(std::string_view name) const {
    return field_table.at(field_index(name)).get_resolved(*this);
}

ResolvedSettings resolve(const Settings& settings,
                         const ResolveContext& context) {
    Resolution resolution = resolve_unchecked(settings, context);
    if (!resolution.contradictions.empty()) {
        throw std::invalid_argument(
            std::format("settings for {}: {}", enum_name(context.solver_type),
                        join(resolution.contradictions)));
    }
    return std::move(resolution.resolved);
}

SettingsExplanation explain_settings(const Settings& settings,
                                     const ResolveContext& context) {
    Resolution resolution = resolve_unchecked(settings, context);
    SettingsExplanation explanation;
    for (std::size_t index = 0; index < field_table.size(); ++index) {
        const auto& state = resolution.resolved.fields.at(index);
        if (!state.applies) {
            continue;
        }
        const FieldEntry& entry = field_table.at(index);
        SettingValue value = entry.get_resolved(resolution.resolved);
        std::string value_text = format_value(value);
        explanation.fields.push_back(
            {.name = std::string(entry.info.name),
             .value = std::move(value),
             .value_text = std::move(value_text),
             .origin = state.origin,
             .reason =
                 entry.reason == nullptr
                     ? std::string{}
                     : entry.reason(settings, resolution.resolved, context)});
    }
    explanation.resolved = std::move(resolution.resolved);
    explanation.contradictions = std::move(resolution.contradictions);
    return explanation;
}

std::vector<std::string_view> changed_init_fields(
    const Settings& before, const Settings& after,
    const ResolveContext& context) {
    const ResolvedSettings old_values =
        resolve_unchecked(before, context).resolved;
    const ResolvedSettings new_values =
        resolve_unchecked(after, context).resolved;
    std::vector<std::string_view> changed;
    for (std::size_t index = 0; index < field_table.size(); ++index) {
        const FieldEntry& entry = field_table.at(index);
        // A field left at its default in both never counts: a default that
        // follows another field keeps the value initialize() saw.
        const bool user_set = entry.is_set(before) || entry.is_set(after);
        if (entry.info.mutability == Mutability::INIT && user_set &&
            old_values.fields.at(index).applies &&
            new_values.fields.at(index).applies &&
            entry.get_resolved(old_values) != entry.get_resolved(new_values)) {
            changed.push_back(entry.info.name);
        }
    }
    return changed;
}

void check_settings_change(const Settings& before, const Settings& after,
                           const ResolveContext& context, bool initialized) {
    if (!initialized) {
        return;
    }
    const auto changed = changed_init_fields(before, after, context);
    if (changed.empty()) {
        return;
    }
    std::string names;
    for (const std::string_view name : changed) {
        names += names.empty() ? std::string(name) : std::format(", {}", name);
    }
    throw std::runtime_error(std::format(
        "{} can only change while the solver is not initialized: call "
        "deinitialize() first",
        names));
}

}  // namespace pycanha::solvers
