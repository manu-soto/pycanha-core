#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/modelstatus.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace pycanha::solvers {
class Solver;
class SolverRegistry;
}  // namespace pycanha::solvers

namespace pycanha {

class Coupling;
class ConductiveCouplings;
class Entity;
class Formulas;
class Heaters;
class Node;
class Nodes;
class OneWayCouplings;
class Parameters;
class RadiativeCouplings;
class ThermalData;
class ThermalNetwork;
class ThermalMathematicalModel;

class EntitiesHelper {
  public:
    explicit EntitiesHelper(ThermalMathematicalModel& tmm) noexcept
        : _tmm(&tmm) {}

    [[nodiscard]] Entity attribute(std::string_view token,
                                   NodeNum node_num) const;
    [[nodiscard]] Entity temperature(NodeNum node_num) const;
    [[nodiscard]] Entity capacity(NodeNum node_num) const;
    [[nodiscard]] Entity solar_heat(NodeNum node_num) const;
    [[nodiscard]] Entity albedo_heat(NodeNum node_num) const;
    [[nodiscard]] Entity earth_ir(NodeNum node_num) const;
    [[nodiscard]] Entity internal_heat(NodeNum node_num) const;
    [[nodiscard]] Entity other_heat(NodeNum node_num) const;
    [[nodiscard]] Entity conductive_coupling(NodeNum node_num_1,
                                             NodeNum node_num_2) const;
    [[nodiscard]] Entity radiative_coupling(NodeNum node_num_1,
                                            NodeNum node_num_2) const;
    /// GF(upstream, downstream): the order of the nodes is kept.
    [[nodiscard]] Entity one_way_coupling(NodeNum upstream,
                                          NodeNum downstream) const;

    // The same for nodes of submodels.
    [[nodiscard]] Entity attribute(std::string_view token, NodeNum node_num,
                                   SubmodelId submodel) const;
    [[nodiscard]] Entity temperature(NodeNum node_num,
                                     SubmodelId submodel) const;
    [[nodiscard]] Entity capacity(NodeNum node_num, SubmodelId submodel) const;
    [[nodiscard]] Entity solar_heat(NodeNum node_num,
                                    SubmodelId submodel) const;
    [[nodiscard]] Entity albedo_heat(NodeNum node_num,
                                     SubmodelId submodel) const;
    [[nodiscard]] Entity earth_ir(NodeNum node_num, SubmodelId submodel) const;
    [[nodiscard]] Entity internal_heat(NodeNum node_num,
                                       SubmodelId submodel) const;
    [[nodiscard]] Entity other_heat(NodeNum node_num,
                                    SubmodelId submodel) const;
    [[nodiscard]] Entity conductive_coupling(NodeNum node_num_1,
                                             NodeNum node_num_2,
                                             SubmodelId submodel_1,
                                             SubmodelId submodel_2) const;
    [[nodiscard]] Entity radiative_coupling(NodeNum node_num_1,
                                            NodeNum node_num_2,
                                            SubmodelId submodel_1,
                                            SubmodelId submodel_2) const;

  private:
    ThermalMathematicalModel* _tmm;
};

class ThermalMathematicalModel {
  public:
    ThermalMathematicalModel(const ThermalMathematicalModel&) = delete;
    ThermalMathematicalModel& operator=(const ThermalMathematicalModel&) =
        delete;
    ThermalMathematicalModel(ThermalMathematicalModel&&) noexcept = delete;
    ThermalMathematicalModel& operator=(ThermalMathematicalModel&&) noexcept =
        delete;

    explicit ThermalMathematicalModel(std::string model_name);
    ThermalMathematicalModel(std::string model_name,
                             std::shared_ptr<ThermalNetwork> network,
                             std::shared_ptr<Parameters> parameters,
                             std::shared_ptr<Formulas> formulas,
                             std::shared_ptr<ThermalData> thermal_data);
    ~ThermalMathematicalModel();

    [[nodiscard]] ThermalNetwork& network() noexcept;
    [[nodiscard]] const ThermalNetwork& network() const noexcept;
    [[nodiscard]] std::shared_ptr<ThermalNetwork> network_ptr() noexcept;
    [[nodiscard]] std::shared_ptr<const ThermalNetwork> network_ptr()
        const noexcept;

    [[nodiscard]] Nodes& nodes() noexcept;
    [[nodiscard]] const Nodes& nodes() const noexcept;
    [[nodiscard]] std::shared_ptr<Nodes> nodes_ptr() noexcept;
    [[nodiscard]] std::shared_ptr<const Nodes> nodes_ptr() const noexcept;

    [[nodiscard]] std::shared_ptr<Parameters> parameters_ptr() noexcept;
    [[nodiscard]] std::shared_ptr<const Parameters> parameters_ptr()
        const noexcept;
    [[nodiscard]] std::shared_ptr<Formulas> formulas_ptr() noexcept;
    [[nodiscard]] std::shared_ptr<const Formulas> formulas_ptr() const noexcept;
    [[nodiscard]] std::shared_ptr<ThermalData> thermal_data_ptr() noexcept;
    [[nodiscard]] std::shared_ptr<const ThermalData> thermal_data_ptr()
        const noexcept;

    [[nodiscard]] Parameters& parameters() noexcept;
    [[nodiscard]] const Parameters& parameters() const noexcept;
    [[nodiscard]] Formulas& formulas() noexcept;
    [[nodiscard]] const Formulas& formulas() const noexcept;
    [[nodiscard]] ThermalData& thermal_data() noexcept;
    [[nodiscard]] const ThermalData& thermal_data() const noexcept;
    /// The native heaters, evaluated by the solvers (see Heaters).
    [[nodiscard]] Heaters& heaters() noexcept;
    [[nodiscard]] const Heaters& heaters() const noexcept;

    [[nodiscard]] ConductiveCouplings& conductive_couplings() noexcept;
    [[nodiscard]] const ConductiveCouplings& conductive_couplings()
        const noexcept;

    [[nodiscard]] RadiativeCouplings& radiative_couplings() noexcept;
    [[nodiscard]] const RadiativeCouplings& radiative_couplings()
        const noexcept;

    [[nodiscard]] OneWayCouplings& one_way_couplings() noexcept;
    [[nodiscard]] const OneWayCouplings& one_way_couplings() const noexcept;

    /// Structure versions of the nodes and of the conductive, radiative and
    /// one-way couplings, see ThermalNetwork::structure_versions.
    [[nodiscard]] StructureVersions structure_versions() const noexcept;

    /// The counters of the model as it is now: its nodes, its couplings,
    /// its formulas and its parameters. To know whether a solver must be
    /// initialised again, ask the solver (Solver::is_initialized()): it
    /// compares this status with the one of its initialize().
    [[nodiscard]] ModelStatus status() const noexcept;

    void add_node(Node node);
    void add_node(Index node_num);
    /// Adds a node to a submodel, see Nodes::add_node.
    void add_node(Node node, SubmodelId submodel);
    void add_node(NodeNum node_num, SubmodelId submodel);
    /// Bulk node insertion, see Nodes::add_nodes.
    BulkReport add_nodes(const NodeBatch& batch);
    BulkReport add_nodes(const NodeBatch& batch, SubmodelId submodel);
    BulkReport add_nodes(const NodeBatch& batch,
                         std::span<const SubmodelId> submodels);

    /// Submodels, see Nodes::add_submodel and the functions after it.
    SubmodelId add_submodel(std::string_view new_name);
    void rename_submodel(SubmodelId submodel, std::string_view new_name);
    void remove_submodel(SubmodelId submodel);
    [[nodiscard]] std::optional<SubmodelId> submodel_id(
        std::string_view wanted_name) const;
    [[nodiscard]] const std::string& submodel_name(SubmodelId submodel) const;
    [[nodiscard]] std::vector<SubmodelId> submodel_ids() const;

    /**
     * Moves the nodes of every submodel to ROOT, for tools without
     * submodels; solving needs no flattening. ROOT nodes keep their
     * numbers; node n of the j-th submodel (j = 1, 2, ... in id order)
     * becomes j * 10^k + n, where k is the number of decimal digits of the
     * largest |number| of the model. Couplings, formulas and heaters follow
     * their nodes. The submodels stay registered, empty, so unflatten() returns
     * the nodes to the same ids. Returns what moved, for unflatten().
     *
     * Throws std::invalid_argument, changing nothing, when a new number
     * falls outside the node number range, two nodes would share a number,
     * or a formula uses a node that does not exist and whose number a moved
     * node would take.
     */
    FlattenMapping flatten();
    /// The same with explicit offsets: node n of submodels[i] becomes
    /// offsets[i] + n. Every submodel with nodes needs an offset; ROOT and
    /// unknown or repeated ids are refused.
    FlattenMapping flatten(std::span<const SubmodelId> submodels,
                           std::span<const NodeNum> offsets);
    /**
     * Returns to its submodel every ROOT node whose number `mapping` lists.
     * Nodes added since flatten() stay in ROOT, and nodes removed since are
     * skipped; so are nodes whose submodel was removed (with a warning).
     * A heater of a node that returns cannot solve until the next flatten().
     * Throws std::invalid_argument, changing nothing, for a mapping that is
     * not sorted by number or maps to ROOT, when a node already has the key
     * a node would get back, or for a formula conflict as in flatten().
     */
    void unflatten(const FlattenMapping& mapping);

    /**
     * An independent copy of the model: changing either never changes the
     * other. The only way to copy a model (it has no copy constructor), so
     * no copy is made by accident. The copy is named `new_name`, or the
     * name + "_copy"; it has the nodes, couplings (one-way ones too),
     * submodels, Stefan-Boltzmann constant, parameters, tables, expression
     * formulas, heater definitions (their state starts again) and time of
     * this model, and the thermal
     * data only when `with_thermal_data`. Callable formulas are left out (a
     * function cannot be copied), with a warning; solvers are not copied.
     */
    [[nodiscard]] std::shared_ptr<ThermalMathematicalModel> copy(
        const std::optional<std::string>& new_name = std::nullopt,
        bool with_thermal_data = false) const;

    /**
     * A flattened copy: copy(new_name, with_thermal_data), then flatten() on
     * the copy. Returns the copy and its mapping. This model is never
     * changed, also when the flatten is refused (it throws as flatten does).
     */
    [[nodiscard]] std::pair<std::shared_ptr<ThermalMathematicalModel>,
                            FlattenMapping>
    flattened(const std::optional<std::string>& new_name = std::nullopt,
              bool with_thermal_data = false) const;
    /// The same with the offset of each submodel given, see flatten.
    [[nodiscard]] std::pair<std::shared_ptr<ThermalMathematicalModel>,
                            FlattenMapping>
    flattened(std::span<const SubmodelId> submodels,
              std::span<const NodeNum> offsets,
              const std::optional<std::string>& new_name = std::nullopt,
              bool with_thermal_data = false) const;
    /// Bulk coupling insertion by node number, see Couplings::add_couplings.
    BulkReport add_conductive_couplings(
        std::span<const NodeNum> node_nums_1,
        std::span<const NodeNum> node_nums_2, std::span<const double> values,
        CouplingMerge merge = CouplingMerge::OVERWRITE,
        Origin source = Origin::user);
    BulkReport add_radiative_couplings(
        std::span<const NodeNum> node_nums_1,
        std::span<const NodeNum> node_nums_2, std::span<const double> values,
        CouplingMerge merge = CouplingMerge::OVERWRITE,
        Origin source = Origin::user);
    void add_conductive_coupling(Index node_num_1, Index node_num_2,
                                 double value);
    void add_radiative_coupling(Index node_num_1, Index node_num_2,
                                double value);
    void add_conductive_coupling(Coupling coupling);
    void add_radiative_coupling(Coupling coupling);
    /// A one-way coupling from `upstream` to `downstream` (see
    /// OneWayCouplings), overwriting the value of an existing one.
    void add_one_way_coupling(Index upstream, Index downstream, double value);
    /// Bulk one-way coupling insertion, see OneWayCouplings::add_couplings.
    BulkReport add_one_way_couplings(
        std::span<const NodeNum> upstream, std::span<const NodeNum> downstream,
        std::span<const double> values,
        CouplingMerge merge = CouplingMerge::OVERWRITE);

    // The same for nodes of submodels: one submodel per node, after the
    // other arguments (bulk: one per end, or one per coupling and end).
    BulkReport add_conductive_couplings(std::span<const NodeNum> node_nums_1,
                                        std::span<const NodeNum> node_nums_2,
                                        std::span<const double> values,
                                        CouplingMerge merge,
                                        SubmodelId submodel_1,
                                        SubmodelId submodel_2,
                                        Origin source = Origin::user);
    BulkReport add_conductive_couplings(std::span<const NodeNum> node_nums_1,
                                        std::span<const NodeNum> node_nums_2,
                                        std::span<const double> values,
                                        CouplingMerge merge,
                                        std::span<const SubmodelId> submodels_1,
                                        std::span<const SubmodelId> submodels_2,
                                        Origin source = Origin::user);
    BulkReport add_radiative_couplings(std::span<const NodeNum> node_nums_1,
                                       std::span<const NodeNum> node_nums_2,
                                       std::span<const double> values,
                                       CouplingMerge merge,
                                       SubmodelId submodel_1,
                                       SubmodelId submodel_2,
                                       Origin source = Origin::user);
    BulkReport add_radiative_couplings(std::span<const NodeNum> node_nums_1,
                                       std::span<const NodeNum> node_nums_2,
                                       std::span<const double> values,
                                       CouplingMerge merge,
                                       std::span<const SubmodelId> submodels_1,
                                       std::span<const SubmodelId> submodels_2,
                                       Origin source = Origin::user);
    void add_conductive_coupling(NodeNum node_num_1, NodeNum node_num_2,
                                 double value, SubmodelId submodel_1,
                                 SubmodelId submodel_2);
    void add_radiative_coupling(NodeNum node_num_1, NodeNum node_num_2,
                                double value, SubmodelId submodel_1,
                                SubmodelId submodel_2);
    [[nodiscard]] double flow_conductive(Index node_num_1, Index node_num_2);
    [[nodiscard]] double flow_conductive(const std::vector<Index>& node_nums_1,
                                         const std::vector<Index>& node_nums_2);
    [[nodiscard]] double flow_radiative(Index node_num_1, Index node_num_2);
    [[nodiscard]] double flow_radiative(const std::vector<Index>& node_nums_1,
                                        const std::vector<Index>& node_nums_2);
    /// See ThermalNetwork::flow_one_way.
    [[nodiscard]] double flow_one_way(Index upstream, Index downstream);
    /// The Stefan-Boltzmann constant of the network, see
    /// ThermalNetwork::stefan_boltzmann.
    [[nodiscard]] double stefan_boltzmann() const noexcept;
    /// See ThermalNetwork::set_stefan_boltzmann.
    void set_stefan_boltzmann(double value);
    /// Flows between nodes of submodels, see ThermalNetwork.
    [[nodiscard]] double flow_conductive(NodeNum node_num_1, NodeNum node_num_2,
                                         SubmodelId submodel_1,
                                         SubmodelId submodel_2);
    [[nodiscard]] double flow_conductive(
        const std::vector<NodeNum>& node_nums_1,
        const std::vector<NodeNum>& node_nums_2, SubmodelId submodel_1,
        SubmodelId submodel_2);
    [[nodiscard]] double flow_radiative(NodeNum node_num_1, NodeNum node_num_2,
                                        SubmodelId submodel_1,
                                        SubmodelId submodel_2);
    [[nodiscard]] double flow_radiative(const std::vector<NodeNum>& node_nums_1,
                                        const std::vector<NodeNum>& node_nums_2,
                                        SubmodelId submodel_1,
                                        SubmodelId submodel_2);
    // Turns the user callbacks (C and Python) on or off. The model time, the
    // formulas and the heaters are updated in every callback regardless; the
    // formulas have their own switch, Formulas::active.
    bool callbacks_active = true;
    bool c_callbacks_active = false;
    // On from the start: a function given to one of the three
    // python_extern_callback_* below is called.
    bool python_callbacks_active = true;
    // Whether a solve runs any callback of the user, which may change any
    // value of the model.
    [[nodiscard]] bool runs_callbacks() const;

    void callback_solver_loop();
    void callback_transient_time_change();
    void callback_transient_after_timestep();

    void associate_solvers(solvers::SolverRegistry& solvers) noexcept;
    [[nodiscard]] solvers::SolverRegistry& solvers();
    [[nodiscard]] const solvers::SolverRegistry& solvers() const;
    void set_current_callback_solver(solvers::Solver* solver) noexcept;
    [[nodiscard]] solvers::Solver* current_callback_solver() const noexcept;
    [[nodiscard]] std::optional<Entity> find_entity(
        std::string_view text) const;
    [[nodiscard]] Entity entity(std::string_view text) const;
    [[nodiscard]] EntitiesHelper& entities() noexcept;
    [[nodiscard]] const EntitiesHelper& entities() const noexcept;

    void internal_callback_solver_loop();
    void internal_callback_transient_time_change();
    void internal_callback_transient_after_timestep();

    void (*c_extern_callback_solver_loop)(ThermalMathematicalModel*) =
        [](ThermalMathematicalModel*) {};
    void (*c_extern_callback_transient_time_change)(ThermalMathematicalModel*) =
        [](ThermalMathematicalModel*) {};
    void (*c_extern_callback_transient_after_timestep)(
        ThermalMathematicalModel*) = [](ThermalMathematicalModel*) {};

    // Empty: nothing to call.
    std::function<void()> python_extern_callback_solver_loop;
    std::function<void()> python_extern_callback_transient_time_change;
    std::function<void()> python_extern_callback_transient_after_timestep;

  private:
    std::shared_ptr<ThermalNetwork> _network;
    std::shared_ptr<Parameters> _parameters_shptr;
    std::shared_ptr<Formulas> _formulas_shptr;
    std::shared_ptr<ThermalData> _thermal_data_shptr;
    std::shared_ptr<Heaters> _heaters;
    solvers::SolverRegistry* _solvers{nullptr};
    solvers::Solver* _current_callback_solver{nullptr};
    EntitiesHelper _entities{*this};
    // Whether the internal "time" parameter follows `time`.
    bool _time_synchronized{false};

    void associate_resources();
    // Flattens with offsets[id] for the nodes of submodel id (none when it
    // was not given; one outside the node number range is refused).
    FlattenMapping flatten_with(
        std::span<const std::optional<NodeNum>> offsets);
    // Gives the nodes the keys `new_keys` (in internal order) and rewrites
    // the formulas to match, or throws std::invalid_argument naming
    // `operation` and changes nothing.
    void renumber(std::span<const NodeKey> new_keys,
                  std::string_view operation);
    void initialize_internal_time_parameter();
    inline void internal_callback_common();

  public:
    std::string name;
    double time{0.0};
};

}  // namespace pycanha
