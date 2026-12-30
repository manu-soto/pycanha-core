#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formula.hpp"
#include "pycanha-core/parameters/formula_derivatives.hpp"  // IWYU pragma: export
#include "pycanha-core/parameters/formula_program.hpp"
#include "pycanha-core/parameters/formula_shape.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/thermaldata/timed_table.hpp"
#include "pycanha-core/tmm/modelstatus.hpp"
#include "pycanha-core/tmm/nodesources.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace pycanha {

namespace detail {
class CouplingClaim;
class NetworkMerge;
}  // namespace detail

// The parameters selected for the sensitivities, in the order they were
// added. A parameter renamed after it was selected stays selected.
class DerivativeParameterRegistry {
  public:
    DerivativeParameterRegistry() = default;
    explicit DerivativeParameterRegistry(std::shared_ptr<Parameters> parameters)
        : _parameters(std::move(parameters)) {}

    void associate(std::shared_ptr<Parameters> parameters) noexcept {
        _parameters = std::move(parameters);
        _selected.clear();
    }

    void add_parameter(const std::string& parameter_name);
    bool remove_parameter(const std::string& parameter_name) noexcept;
    [[nodiscard]] bool contains(
        const std::string& parameter_name) const noexcept;
    // Their names as they are now; one removed since has the name it was
    // selected by.
    [[nodiscard]] std::vector<std::string> parameter_names() const;

  private:
    struct Selected {
        Index parameter{0};
        std::string name;
    };

    std::shared_ptr<Parameters> _parameters;
    std::vector<Selected> _selected;
};

// The targets of the formulas grouped by what they read, as built by
// Formulas::dependencies(). Each list keeps insertion order and names a
// target once.
struct FormulaDependencies {
    std::unordered_map<std::string, std::vector<Entity>> parameters;
    std::unordered_map<Entity, std::vector<Entity>, Entity::Hash> entities;
    // By table name as written in the formulas.
    std::unordered_map<std::string, std::vector<Entity>> tables;
};

// One formula a generator writes: the target and the expression text.
struct GeneratedFormula {
    Entity target;
    std::string expression;
};

// A formula written once for many formulas, with named slots: `{a}` inside
// an entity (T{a}, GL({a},{b})) takes a node number, `{g}` on its own a
// number. The target must be one entity, e.g. "GL({a},{b})" with the
// expression "{g} * k_al((T{a} + T{b}) / 2)".
struct FormulaTemplate {
    std::string target;
    std::string expression;
};

// The values of a template slot, one per formula. A node slot holds node
// numbers and their submodels: ROOT by default, one submodel for every
// value (`submodels.scalar`) or one per value (`submodels.array`, as long as
// `values`).
struct NodeSlot {
    std::string name;
    std::span<const NodeNum> values;
    SubmodelColumn submodels{};
};
struct NumberSlot {
    std::string name;
    std::span<const double> values;
};

// A generated formula that was not added, and why.
struct FailedFormula {
    Entity target;
    std::string message;
};

// What Formulas::add_generated_formulas did with each formula it was given.
struct GenerationReport {
    // Added where the target had no formula.
    std::size_t added{0U};
    // Added in place of a generated formula (of any origin) on the same
    // target, which was removed.
    std::size_t replaced{0U};
    // Not added because the target already had a formula whose origin ranks
    // above this one (user over file over generated), which stays.
    std::size_t kept_formula{0U};
    // Not added because the target is a coupling whose value was made by an
    // origin that ranks above this one, which stays.
    std::size_t kept_value{0U};
    // Not added because the expression was refused or reads an entity that
    // does not exist. A formula already on the target stays.
    std::vector<FailedFormula> failed;
};

// The formulas of a model, in insertion order. Formulas written the same
// way apart from their numbers and node numbers share one parsed and
// lowered shape and are stored together, each with only its own numbers;
// Formula objects are built when one is asked for.
class Formulas {
    struct Batch;

  public:
    // The formulas in insertion order, each built as it is reached.
    class Range {
      public:
        class Iterator {
          public:
            using value_type = std::shared_ptr<Formula>;
            using difference_type = std::ptrdiff_t;

            Iterator() = default;
            Iterator(const Formulas* formulas, std::size_t position)
                : _formulas(formulas), _position(position) {
                skip_removed();
            }

            [[nodiscard]] std::shared_ptr<Formula> operator*() const;
            Iterator& operator++() {
                ++_position;
                skip_removed();
                return *this;
            }
            Iterator operator++(int) {
                auto previous = *this;
                ++*this;
                return previous;
            }
            [[nodiscard]] bool operator==(const Iterator&) const = default;

          private:
            void skip_removed();

            const Formulas* _formulas{nullptr};
            std::size_t _position{0U};
        };

        explicit Range(const Formulas& formulas) : _formulas(&formulas) {}

        [[nodiscard]] Iterator begin() const { return {_formulas, 0U}; }
        [[nodiscard]] Iterator end() const {
            return {_formulas, _formulas->_order.size()};
        }
        [[nodiscard]] std::size_t size() const noexcept {
            return _formulas->size();
        }
        [[nodiscard]] bool empty() const noexcept { return size() == 0U; }

      private:
        const Formulas* _formulas;
    };

    Formulas();
    Formulas(std::shared_ptr<ThermalNetwork> network,
             std::shared_ptr<Parameters> parameters);

    Formulas(const Formulas&) = delete;
    Formulas& operator=(const Formulas&) = delete;
    /// Lets only ThermalMathematicalModel::copy call the copying
    /// constructor, so formulas are never copied by accident.
    class CopyKey {
        CopyKey() = default;
        friend class ThermalMathematicalModel;
    };
    /// A copy of the formulas of `other` on `network` and `parameters`.
    /// Callable formulas are left out (a function cannot be copied), with a
    /// warning.
    Formulas(CopyKey key, const Formulas& other,
             std::shared_ptr<ThermalNetwork> network,
             std::shared_ptr<Parameters> parameters);
    Formulas(Formulas&&) noexcept = default;
    Formulas& operator=(Formulas&&) noexcept = default;
    ~Formulas() = default;

    void associate(std::shared_ptr<ThermalNetwork> network,
                   std::shared_ptr<Parameters> parameters);

    [[nodiscard]] std::shared_ptr<ThermalNetwork> network() const noexcept {
        return _network;
    }
    [[nodiscard]] std::shared_ptr<Parameters> parameters() const noexcept {
        return _parameters;
    }

    [[nodiscard]] DerivativeParameterRegistry&
    parameters_with_derivatives() noexcept {
        return _parameters_with_derivatives;
    }
    [[nodiscard]] const DerivativeParameterRegistry&
    parameters_with_derivatives() const noexcept {
        return _parameters_with_derivatives;
    }

    // Turns the formulas off: apply_formulas() then only publishes the
    // tables evaluated at a parameter. Can be changed at any time, also in a
    // callback during a solve; the solve still validates and compiles the
    // formulas, so turning them on again needs no compile in the solve.
    bool active{true};

    // Logs every formula's target and value at INFO as it is applied.
    // Opt-in tracing: INFO so that it also works in builds where DEBUG
    // records are compiled away. Applying formulas one at a time is slower.
    bool debug_formulas{false};

    // Parses the expression and builds its formula, without adding it.
    [[nodiscard]] std::shared_ptr<Formula> create_formula(
        const Entity& entity, const std::string& formula_string);
    // The add_* calls add user formulas and throw std::invalid_argument when
    // the target already has a formula, or for an expression that is
    // refused.
    void add_formula(const Entity& entity, double value);
    void add_formula(std::string_view entity, double value);
    void add_formula(const Entity& entity, const std::string& formula_string);
    void add_formula(std::string_view entity,
                     const std::string& formula_string);
    // Adds a formula that runs `function` at its position in the insertion
    // order and writes the returned value to the target. It counts as
    // reading every entity, so every formula added after it may depend on
    // it.
    void add_callable_formula(const Entity& entity,
                              CallableFormula::Function function);
    void add_callable_formula(std::string_view entity,
                              CallableFormula::Function function);
    // A clone or formula of another origin added here becomes a user
    // formula. One of another model is read again by its text; a callable
    // writes to the same target of this model.
    void add_formula(const Formula& formula);
    void add_formula(const std::shared_ptr<Formula>& formula);
    // Adds one formula per slot value, all of the template's shape. Every
    // formula is checked first; on a problem (a target that already has a
    // formula or appears twice, an entity read that does not exist) nothing
    // is added. Throws std::invalid_argument, also for a malformed call:
    // a slot of the template without values, values for a slot it does not
    // use, or slots of different lengths.
    void add_formulas(const FormulaTemplate& shape,
                      std::span<const NodeSlot> nodes,
                      std::span<const NumberSlot> numbers);
    bool remove_formula(const Entity& entity) noexcept;
    bool remove_formula(std::string_view entity) noexcept;

    // Adds the formulas a generator writes, in order, with their origin
    // (anything but user, which throws std::invalid_argument). Origins rank
    // user over file over generated, and a formula never goes over something
    // of a higher rank:
    // - a formula already on the target whose origin ranks higher stays, and
    //   the new one is dropped;
    // - on a coupling whose value was made by an origin that ranks higher
    //   (a user or a file value), the new one is dropped;
    // - otherwise a formula already on the target is removed and the new one
    //   is added at the end of the list.
    // A formula that is refused is skipped and reported. One WARN per call
    // sums up the collisions and failures.
    GenerationReport add_generated_formulas(
        Origin origin, std::span<const GeneratedFormula> formulas);
    // The same, for one formula per slot value of a template. A malformed
    // call (see add_formulas) throws std::invalid_argument and adds
    // nothing.
    GenerationReport add_generated_formulas(
        Origin origin, const FormulaTemplate& shape,
        std::span<const NodeSlot> nodes, std::span<const NumberSlot> numbers);
    // Removes every formula of `origin` in one pass and returns how many.
    // A regeneration calls it before writing its formulas again.
    std::size_t remove_formulas(Origin origin);

    // Moves the formula of `target` to just before the formula of `before`
    // in the insertion order, or to the end. Returns false, and moves
    // nothing, when either has no formula. O(number of formulas).
    bool move_formula(const Entity& target, const Entity& before);
    bool move_formula(std::string_view target, std::string_view before);
    bool move_formula_to_end(const Entity& target);
    bool move_formula_to_end(std::string_view target);

    // Whether `entity` is the target of a formula. O(1).
    [[nodiscard]] bool contains(const Entity& entity) const noexcept;
    [[nodiscard]] bool contains(std::string_view entity) const;
    // The formula whose target is `entity`, built for this call, or null.
    // O(1).
    [[nodiscard]] std::shared_ptr<Formula> find(const Entity& entity) const;
    [[nodiscard]] std::shared_ptr<Formula> find(std::string_view entity) const;

    // Checks every formula: its target, inputs and called tables must exist.
    // Throws std::runtime_error naming the broken formulas. Does nothing
    // while the validation is current (see is_validation_current).
    void validate_for_execution();
    // Builds the program that evaluates every formula. Formulas of the same
    // shape that run one after another share one run of operations, with
    // their own value pointers and numbers. Formulas that read no formula
    // target, and whose target no earlier formula reads, run first, grouped
    // by shape; the rest keep insertion order. That gives the same results
    // as insertion order. Validates first when needed. A solver's
    // initialize() calls it; a solve never compiles.
    //
    // Once compiled, adding or removing a formula edits the program instead
    // of making it stale: a removed formula writes to a scratch value of its
    // own from then on, and an added one runs after all the others. The
    // values are those of a full compile. Compiling again lays the formulas
    // out anew; it does nothing while the program is current and unedited.
    // A change that cannot be an edit makes the program stale: moving a
    // formula, adding or removing a parameter, changing the network's
    // structure, or adding a formula whose target or inputs do not exist.
    void compile_formulas();
    // Publishes the tables evaluated at a parameter, then, while `active`,
    // runs the program. Outside a solve it compiles first when the program
    // is stale; inside one (see lock_parameters_for_execution) a stale
    // program throws solvers::ModelChangedError, since a solve never
    // compiles.
    void apply_formulas();
    // Builds the derivatives of every shape that reads only parameters, so
    // that a shape without derivatives is reported now.
    void calculate_derivatives();
    // Compiles the partial derivatives a sensitivity to `parameters` needs
    // (see FormulaDerivatives): those of every formula that reads one of
    // them, a node temperature, or the target of such a formula. Validates
    // first. Throws std::invalid_argument when kept formulas read each
    // other's targets in a loop (a formula its own included), and
    // std::runtime_error when a kept formula has no closed-form derivative
    // with respect to a selected parameter it reads.
    [[nodiscard]] FormulaDerivatives compile_derivatives(
        std::span<const std::string> parameters);
    // A solve locks the parameters' structure while it runs, and formulas
    // are not compiled until it unlocks them.
    void lock_parameters_for_execution();
    void unlock_parameters() noexcept;
    // Current while nothing the formulas point into changed since the last
    // validation or compile: the formulas themselves, the parameter
    // structure, and the node and coupling structures of the network. A
    // node removed, or a node or coupling added, makes them stale; values
    // can change freely.
    [[nodiscard]] bool is_validation_current() const noexcept;
    [[nodiscard]] bool is_compiled_current() const noexcept;
    // Changes whenever a formula is added, removed (by remove_formula,
    // remove_formulas, or a value of a higher rank written on its target)
    // or moved, and when the node numbers it uses are rewritten. Compiling
    // and evaluating the formulas leave it unchanged, as do new values. A
    // solver that reads the formulas in its initialize() compares it to
    // know they are still those.
    [[nodiscard]] std::uint64_t structure_version() const noexcept {
        return _formulas_version;
    }

    // The formulas in insertion order. Each is built when the iteration
    // reaches it; nothing is kept.
    [[nodiscard]] Range formulas() const { return Range(*this); }
    [[nodiscard]] std::size_t size() const noexcept {
        return _positions.size() - _tombstones;
    }

    // Built on each call by one pass over the formulas.
    [[nodiscard]] FormulaDependencies dependencies() const;
    // True when a formula reads the parameter named `name` now, also one
    // written before the parameter had that name.
    [[nodiscard]] bool reads_parameter(const std::string& name) const;

    // The tables of time between `start` and `end`, for a solver that
    // chooses its steps: those evaluated at `time`, whoever reads them, and,
    // while the formulas are active, those a formula calls with a line in
    // time (table(time), table(2*time - 100)). A table keeps the loads that
    // follow it when only formulas of heat loads read it, each as a number of
    // times its value, and no formula reads those loads. What a callable
    // formula reads is not known: with one no table keeps its loads. Parses
    // the formulas that call a table again.
    [[nodiscard]] std::vector<TimedTable> timed_tables(double start,
                                                       double end) const;

    // The formulas that read node temperatures, so that their values follow
    // the temperatures during a solve, and whose target is of one of
    // `types`: how many, and the target of one of them. Callable formulas
    // are not counted, and nothing is while the formulas are not `active`.
    // For a solver to refuse, by name, what it cannot follow.
    [[nodiscard]] std::pair<std::size_t, std::optional<Entity>>
    temperature_formulas_on(std::span<const EntityType> types) const;

    // Whether the value of a formula may change with the temperatures during
    // a solve: it reads one, or it is callable and nobody knows what it
    // reads. Never while the formulas are not `active`.
    [[nodiscard]] bool may_follow_temperatures() const;

  private:
    // Renumbering nodes (flattening a model) rewrites the formulas' keys.
    friend class ThermalMathematicalModel;
    // A value written outside a solve removes a formula of a lower rank on
    // its coupling or node quantity.
    friend class Couplings;
    friend class Nodes;
    // A generator's rebuild removes the formulas that lose what they use.
    friend class detail::CouplingClaim;
    friend class detail::NetworkMerge;

    // Whether a value that an origin of rank `writer` writes on a coupling
    // of type `type` may meet a formula it removes. Reads counters only.
    [[nodiscard]] bool watches_writes(EntityType type,
                                      OriginRank writer) const noexcept;
    // What a value write found on its target.
    enum class Release : std::uint8_t {
        // No formula.
        none,
        // A formula of a lower rank, now removed.
        removed,
        // A formula of the writer's rank or above, which stays.
        kept,
    };
    // Removes the formula of type `type` at the nodes with these keys (a
    // coupling's two, those of a one-way coupling upstream first, or a node
    // quantity's one and Entity::invalid_node) when
    // its origin ranks below `writer`; a formula of the writer's rank or
    // above stays.
    Release remove_formula_below(EntityType type, NodeNum key_1, NodeNum key_2,
                                 OriginRank writer);

    // Why the formulas cannot follow `renumbering`: a formula reads or writes
    // a node that does not exist, whose key a renumbered node would take.
    [[nodiscard]] std::optional<std::string> renumbering_conflict(
        const detail::NodeRenumbering& renumbering) const;
    // Gives every node key of the formulas its new key.
    void renumber_nodes(const detail::NodeRenumbering& renumbering);
    // A target as the index stores it (node keys); the network is the
    // collection's.
    struct TargetKey {
        NodeNum node_1{0};
        NodeNum node_2{0};
        EntityType type{EntityType::t};

        [[nodiscard]] bool operator==(const TargetKey&) const = default;
        struct Hash {
            [[nodiscard]] std::size_t operator()(
                const TargetKey& key) const noexcept;
        };
    };

    // Formulas of one shape and origin, or one callable formula. A removed
    // formula keeps its place until the batch is packed.
    struct Batch {
        std::shared_ptr<const detail::FormulaShape> shape;
        std::shared_ptr<CallableFormula> callable;
        // Per formula, shape->text.node_slots node keys and
        // shape->text.numbers.size() numbers.
        std::vector<NodeNum> nodes;
        std::vector<double> numbers;
        std::vector<std::uint8_t> alive;
        // Per formula, its position in the compiled program; meaningful
        // while the program is current.
        std::vector<std::uint32_t> positions;
        std::size_t live{0U};
        Origin origin{Origin::user};

        [[nodiscard]] std::size_t node_count() const noexcept;
        [[nodiscard]] std::size_t number_count() const noexcept;
        [[nodiscard]] std::span<const NodeNum> nodes_of(
            std::size_t instance) const;
        [[nodiscard]] std::span<const double> numbers_of(
            std::size_t instance) const;
    };

    struct BatchKey {
        const detail::FormulaShape* shape{nullptr};
        Origin origin{Origin::user};

        [[nodiscard]] bool operator==(const BatchKey&) const = default;
        struct Hash {
            [[nodiscard]] std::size_t operator()(
                const BatchKey& key) const noexcept;
        };
    };

    // A template call checked and resolved to its shape.
    struct PreparedTemplate;
    class Collisions;

    // The live formulas on the couplings of one kind that a value may
    // remove: those of a generator and those of a file.
    struct RankCounts {
        std::size_t generated{0U};
        std::size_t file{0U};
    };
    [[nodiscard]] static EntityType target_type(const Batch& batch) noexcept;
    // The counter of formulas of `origin` on targets of `type` (couplings
    // or node quantities); nullptr when `origin` is the user.
    [[nodiscard]] std::size_t* rank_count(EntityType type,
                                          Origin origin) noexcept;
    // Whether a formula of `origin` must not go on `target`: the formula
    // there or the value of its coupling ranks higher (see
    // add_generated_formulas). Counts and notes what stays.
    [[nodiscard]] bool outranked(const Entity& target, Origin origin,
                                 GenerationReport& report,
                                 Collisions& collisions);

    [[nodiscard]] Entity resolve_entity(std::string_view entity) const;
    // `entity` in this model: one of another model holds the submodel numbers
    // of that one, and is read again by the names of its submodels.
    [[nodiscard]] Entity own_entity(const Entity& entity) const;
    [[nodiscard]] std::optional<Entity> try_resolve_entity(
        std::string_view entity) const;
    // The status of what the formulas point into: the parameters and the
    // network, as ThermalMathematicalModel::status() gives them.
    [[nodiscard]] ModelStatus current_status() const noexcept;
    [[nodiscard]] static TargetKey key_of(const Entity& entity) noexcept;
    [[nodiscard]] Entity target_of(detail::FormulaRef formula) const;
    [[nodiscard]] Entity target_of(const Batch& batch,
                                   std::size_t instance) const;
    [[nodiscard]] std::shared_ptr<Formula> make_formula(
        detail::FormulaRef formula) const;
    [[nodiscard]] bool is_alive(detail::FormulaRef formula) const noexcept;

    // The shape of `text`: the cached one when it was built for the current
    // parameters, else a new one.
    [[nodiscard]] std::shared_ptr<const detail::FormulaShape> shape_for(
        detail::ShapeText text, std::string_view display);
    // `shape` as a shape of these parameters. `named` are those it was built
    // on, or a copy of them: they have the names of what it reads.
    [[nodiscard]] std::shared_ptr<const detail::FormulaShape> adopt_shape(
        const std::shared_ptr<const detail::FormulaShape>& shape,
        const Parameters* named);
    // Why a formula of `shape` with these node numbers cannot be added (an
    // entity it reads does not exist), if it cannot.
    [[nodiscard]] std::optional<std::string> missing_input(
        const detail::FormulaShape& shape,
        std::span<const NodeNum> nodes) const;
    // Makes the load storage a formula writes or reads dense now, so a solve
    // never allocates it.
    void settle_load_storage(const detail::FormulaShape& shape,
                             std::span<const NodeNum> nodes);
    [[nodiscard]] std::uint32_t batch_for(
        const std::shared_ptr<const detail::FormulaShape>& shape,
        Origin origin);
    // Appends a formula; its target must have none.
    void append(std::uint32_t batch, const Entity& target,
                std::span<const NodeNum> nodes,
                std::span<const double> numbers);
    void append_callable(const std::shared_ptr<CallableFormula>& callable,
                         Origin origin);
    void erase(detail::FormulaRef formula) noexcept;
    // The text of `entity = expression` as a formula, checked.
    [[nodiscard]] std::pair<std::shared_ptr<const detail::FormulaShape>,
                            detail::ShapeValues>
    read_formula(const Entity& entity, const std::string& expression);
    void insert_user(const std::shared_ptr<const detail::FormulaShape>& shape,
                     const Entity& target, const detail::ShapeValues& values);
    // Adds a generated formula to `batch` in place of any formula on its
    // target, once outranked() has let it through.
    void insert_generated(std::uint32_t batch, const Entity& target,
                          std::span<const NodeNum> nodes,
                          std::span<const double> numbers,
                          GenerationReport& report, Collisions& collisions);
    [[nodiscard]] PreparedTemplate prepare_template(
        const FormulaTemplate& shape, std::span<const NodeSlot> nodes,
        std::span<const NumberSlot> numbers);
    [[nodiscard]] std::optional<std::size_t> order_position(
        detail::FormulaRef formula) const noexcept;
    [[nodiscard]] std::optional<std::string> problem(
        detail::FormulaRef formula) const;
    void settle_network_storage();
    using PositionMap =
        std::unordered_map<TargetKey, detail::FormulaRef, TargetKey::Hash>;
    // The entry of the live formula on `key`, or end(): a value write
    // leaves the entry of the formula it removes as a tombstone until the
    // next compact().
    [[nodiscard]] PositionMap::iterator find_live(const TargetKey& key);
    [[nodiscard]] PositionMap::const_iterator find_live(
        const TargetKey& key) const;
    [[nodiscard]] bool has_live(const TargetKey& key) const {
        return find_live(key) != _positions.end();
    }
    // Enters `formula` as the formula of `key`, over a tombstone if there is
    // one.
    void place(const TargetKey& key, detail::FormulaRef formula);
    // Whether a change of the formulas made now can edit the compiled
    // program: it is current and not running.
    [[nodiscard]] bool program_editable() const noexcept;
    // After an edit: the compiled and validated states follow the formula
    // list as it now is.
    void keep_program_current() noexcept;
    // Sets or clears the formula mark (see formula_mark) of the value at
    // `value`, the target of a formula of type `type`.
    void mark_target(EntityType type, const double* value, bool marked);
    // The marks no longer tell where the formulas are: a formula was added
    // without its mark, or these formulas are new on the network.
    void forget_all_marks() noexcept;
    // Appends the formula just added to the compiled program; false, and
    // nothing appended, when it cannot run (see problem()).
    [[nodiscard]] bool edit_append(detail::FormulaRef formula);
    // Warns, once per full compile, that `formula` and every formula added
    // after it run slower than compiled ones until the next compile. Out of
    // line: only the first append after a compile logs.
    void warn_first_append(detail::FormulaRef formula);
    // Silences in the program the formulas removed since it last ran.
    void silence_removed();
    void compact();
    void pack(std::uint32_t batch, std::vector<std::uint32_t>& moved);
    [[nodiscard]] detail::FormulaPointers collect_pointers(
        std::span<const detail::FormulaRef> formulas) const;
    // Per number slot of the run's shape: the value every formula of the
    // run has there, or none.
    [[nodiscard]] std::vector<std::optional<double>> shared_numbers(
        std::span<const std::size_t> run) const;
    void build_program();
    // What compile_derivatives() works on: the expression formulas, what
    // each reads and which formula set it (defined in formulas.cpp).
    struct DerivativeGraph;
    // The position in the selection of each selected parameter, by its index:
    // the name in a formula is the one the parameter had when it was written.
    using SelectedParameters = std::unordered_map<Index, std::uint32_t>;
    [[nodiscard]] DerivativeGraph derivative_graph(
        const SelectedParameters& selected) const;
    // The input `input` (LOAD order) of formula `formula` as a derivative
    // input, or none when it is a constant to the sensitivities (but for the
    // tables evaluated at a parameter, see add_table_inputs()). `position`
    // gives each kept formula's position in the result.
    [[nodiscard]] static std::optional<FormulaDerivatives::Input>
    derivative_input(const DerivativeGraph& graph, std::uint32_t formula,
                     const detail::FormulaShape& shape, std::size_t input,
                     const SelectedParameters& selected,
                     std::span<const std::uint32_t> position);
    // Adds the input to `result`, or throws or notes why its derivative is
    // missing. Returns whether it was added.
    static bool add_derivative_input(const detail::FormulaShape& shape,
                                     std::size_t input,
                                     const FormulaDerivatives::Input& found,
                                     std::uint32_t formula,
                                     DerivativeGraph& graph,
                                     FormulaDerivatives& result);
    // When the input is the value of a table evaluated at a parameter, itself
    // perhaps that of another table: an input for each selected parameter it
    // follows, through the slopes of the tables on the way.
    void add_table_inputs(const detail::FormulaShape& shape, std::size_t input,
                          std::uint32_t formula,
                          const SelectedParameters& selected,
                          DerivativeGraph& graph,
                          FormulaDerivatives& result) const;
    void add_derivative_items(DerivativeGraph& graph,
                              std::span<const std::uint32_t> order,
                              const SelectedParameters& selected,
                              FormulaDerivatives& result) const;
    void derivative_pointers(const DerivativeGraph& graph,
                             std::uint32_t formula,
                             std::vector<const double*>& pointers) const;
    void build_derivative_program(const DerivativeGraph& graph,
                                  FormulaDerivatives& result) const;
    void run_program();
    // Calls every callable formula of a callable run.
    static void call_run(const detail::ProgramView& program,
                         const detail::ProgramRun& run);
    // Evaluates one run on the calling thread.
    void run_alone(const detail::ProgramView& program,
                   const detail::ProgramRun& run, const std::uint64_t& changes);
    // Evaluates `runs`, which may run in any order: the blocks of all of
    // them on up to `threads` threads when that is expected to be faster
    // (see detail::GroupPlan).
    void run_group(const detail::ProgramView& program,
                   std::span<const detail::ProgramRun> runs,
                   detail::GroupPlan& plan, const std::uint64_t& changes,
                   int threads);
    // Runs the block tasks run_group collected, on one thread or several as
    // `plan` predicts is fastest (and records the time it predicts from).
    void run_block_tasks(const detail::ProgramView& program,
                         detail::GroupPlan& plan, int threads);
    // The thread count, up to `threads`, expected to evaluate blocks that
    // take `serial_ns` on one thread fastest.
    [[nodiscard]] int fastest_threads(double serial_ns, int threads);
    void run_program_logged();

    std::shared_ptr<ThermalNetwork> _network;
    std::shared_ptr<Parameters> _parameters;
    DerivativeParameterRegistry _parameters_with_derivatives;
    std::vector<Batch> _batches;
    // Every formula in insertion order. A removed formula stays until the
    // next compile, where the order drops it (see compact()).
    std::vector<detail::FormulaRef> _order;
    std::size_t _removed{0U};
    // Live formulas on the conductive, the radiative and the one-way
    // couplings (see rank_count).
    RankCounts _conductive_formulas;
    RankCounts _radiative_formulas;
    RankCounts _one_way_formulas;
    // Live formulas on each node quantity, shared with the nodes of the
    // model (see Nodes::link_formulas).
    std::shared_ptr<NodeFormulaCounts> _node_counts{
        std::make_shared<NodeFormulaCounts>()};
    // Target -> formula. A value write leaves the entry of the formula it
    // removed in place, pointing at that dead formula (a tombstone), until
    // the next compact(): erasing the entry would cost more than the rest
    // of the write.
    PositionMap _positions;
    std::size_t _tombstones{0U};
    // The keys of the tombstones, so that compact() erases those entries
    // without walking the whole map. A key whose entry took a new formula
    // since is skipped there.
    std::vector<TargetKey> _tombstone_keys;
    // The batch new formulas of a shape and origin go to.
    std::unordered_map<BatchKey, std::uint32_t, BatchKey::Hash> _open;
    // Shapes by key, while a batch uses them.
    std::unordered_map<std::string, std::weak_ptr<const detail::FormulaShape>>
        _shapes;
    // Bumped by every add, removal and move.
    std::uint64_t _formulas_version{0U};
    // The status when the formulas were last validated and compiled.
    std::optional<ModelStatus> _validated;
    std::optional<ModelStatus> _compiled;
    detail::FormulaProgram _program;
    // The program was edited since it was compiled.
    bool _edited{false};
    // A formula was appended to the program since its last full compile,
    // and the warning about it was given (see warn_first_append).
    bool _append_warned{false};
    // Formulas removed from a current program since it last ran, which
    // still write their targets there until silence_removed().
    std::vector<detail::FormulaRef> _removed_since_run;
    // The program is running: a change now cannot edit it.
    bool _running{false};
    // A solve runs (the parameters are locked for it): nothing compiles.
    bool _executing{false};
    // These formulas completed the marks of the network since they were
    // last forgotten, so an add that is not an edit must forget them.
    bool _marks_set{false};
    // Reused by every run_group call.
    std::vector<detail::BlockTask> _block_tasks;
    std::vector<const detail::ProgramRun*> _evaluated_watches;
    // The pool's overhead for each count fastest_threads() weighs with
    // `_thread_costs_for` threads available; 0 while not fetched.
    std::vector<detail::ThreadCost> _thread_costs;
    int _thread_costs_for{0};
};

}  // namespace pycanha
