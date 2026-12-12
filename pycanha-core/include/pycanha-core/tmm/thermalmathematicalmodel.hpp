#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/tmm/bulk.hpp"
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
class Node;
class Nodes;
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

    [[nodiscard]] ConductiveCouplings& conductive_couplings() noexcept;
    [[nodiscard]] const ConductiveCouplings& conductive_couplings()
        const noexcept;

    [[nodiscard]] RadiativeCouplings& radiative_couplings() noexcept;
    [[nodiscard]] const RadiativeCouplings& radiative_couplings()
        const noexcept;

    /// Structure versions of the nodes and of the conductive and radiative
    /// couplings, see ThermalNetwork::structure_versions. Solvers compare
    /// them with the snapshot taken by initialize().
    [[nodiscard]] StructureVersions structure_versions() const noexcept;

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
    /// Bulk coupling insertion by node number, see Couplings::add_couplings.
    BulkReport add_conductive_couplings(
        std::span<const NodeNum> node_nums_1,
        std::span<const NodeNum> node_nums_2, std::span<const double> values,
        CouplingMerge merge = CouplingMerge::OVERWRITE);
    BulkReport add_radiative_couplings(
        std::span<const NodeNum> node_nums_1,
        std::span<const NodeNum> node_nums_2, std::span<const double> values,
        CouplingMerge merge = CouplingMerge::OVERWRITE);
    void add_conductive_coupling(Index node_num_1, Index node_num_2,
                                 double value);
    void add_radiative_coupling(Index node_num_1, Index node_num_2,
                                double value);
    void add_conductive_coupling(Coupling coupling);
    void add_radiative_coupling(Coupling coupling);

    // The same for nodes of submodels: one submodel per node, after the
    // other arguments (bulk: one per end, or one per coupling and end).
    BulkReport add_conductive_couplings(std::span<const NodeNum> node_nums_1,
                                        std::span<const NodeNum> node_nums_2,
                                        std::span<const double> values,
                                        CouplingMerge merge,
                                        SubmodelId submodel_1,
                                        SubmodelId submodel_2);
    BulkReport add_conductive_couplings(
        std::span<const NodeNum> node_nums_1,
        std::span<const NodeNum> node_nums_2, std::span<const double> values,
        CouplingMerge merge, std::span<const SubmodelId> submodels_1,
        std::span<const SubmodelId> submodels_2);
    BulkReport add_radiative_couplings(std::span<const NodeNum> node_nums_1,
                                       std::span<const NodeNum> node_nums_2,
                                       std::span<const double> values,
                                       CouplingMerge merge,
                                       SubmodelId submodel_1,
                                       SubmodelId submodel_2);
    BulkReport add_radiative_couplings(std::span<const NodeNum> node_nums_1,
                                       std::span<const NodeNum> node_nums_2,
                                       std::span<const double> values,
                                       CouplingMerge merge,
                                       std::span<const SubmodelId> submodels_1,
                                       std::span<const SubmodelId> submodels_2);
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
    // Turns the user callbacks (C and Python) on or off. The model time and
    // the formulas are updated in every callback regardless; the formulas
    // have their own switch, Formulas::active.
    bool callbacks_active = true;
    bool c_callbacks_active = false;
    bool python_callbacks_active = false;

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

    std::function<void()> python_extern_callback_solver_loop = []() {};
    std::function<void()> python_extern_callback_transient_time_change = []() {
    };
    std::function<void()> python_extern_callback_transient_after_timestep =
        []() {};

  private:
    std::shared_ptr<ThermalNetwork> _network;
    std::shared_ptr<Parameters> _parameters_shptr;
    std::shared_ptr<Formulas> _formulas_shptr;
    std::shared_ptr<ThermalData> _thermal_data_shptr;
    solvers::SolverRegistry* _solvers{nullptr};
    solvers::Solver* _current_callback_solver{nullptr};
    EntitiesHelper _entities{*this};
    // Whether the internal "time" parameter follows `time`.
    bool _time_synchronized{false};

    void associate_resources();
    void initialize_internal_time_parameter();
    inline void internal_callback_common();

  public:
    std::string name;
    double time{0.0};
};

}  // namespace pycanha
