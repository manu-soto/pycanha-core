#include "pycanha-core/solvers/crank_nicolson.hpp"

#include <spdlog/spdlog.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "esatan_iteration.hpp"
#include "factorizer.hpp"
#include "largest_change.hpp"
#include "linearized_network.hpp"
#include "memory.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/sparse_time_series.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/thermaldata/timed_table.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/heaters.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "pycanha-core/utils/profiling.hpp"

namespace pycanha::solvers::transient {

namespace {

constexpr std::array<DataModelAttribute, 13> dense_attributes = {
    DataModelAttribute::T,   DataModelAttribute::C,  DataModelAttribute::QS,
    DataModelAttribute::QA,  DataModelAttribute::QE, DataModelAttribute::QI,
    DataModelAttribute::QR,  DataModelAttribute::A,  DataModelAttribute::APH,
    DataModelAttribute::EPS, DataModelAttribute::FX, DataModelAttribute::FY,
    DataModelAttribute::FZ,
};

// The output model, its columns labelled by node number and submodel in the
// internal node order, with the submodel names of the model now. Without
// submodel nodes the keys are the numbers, which skips decoding them. The
// numbers are copied because NodeNum and Index are distinct types on macOS.
DataModel build_output_labels(const Nodes& nodes) {
    std::vector<std::string> names;
    for (const SubmodelId submodel : nodes.submodel_ids()) {
        const auto id = to_sizet(std::to_underlying(submodel));
        if (names.size() <= id) {
            names.resize(id + 1);
        }
        names[id] = nodes.submodel_name(submodel);
    }
    if (!nodes.has_submodel_nodes()) {
        const auto keys = nodes.node_keys();
        std::vector<Index> numbers(keys.begin(), keys.end());
        std::vector<SubmodelId> submodels(numbers.size(), ROOT_SUBMODEL);
        return {std::move(numbers), std::move(submodels), std::move(names)};
    }
    auto [node_nums, submodels] = nodes.node_numbers_sm();
    std::vector<Index> numbers(node_nums.begin(), node_nums.end());
    return {std::move(numbers), std::move(submodels), std::move(names)};
}

void set_dense_output(DataModel& model, DataModelAttribute attribute,
                      Index row_index, double time,
                      const Eigen::Ref<const Eigen::VectorXd>& values) {
    model.get_dense_attribute(attribute).set_row(row_index, time, values);
}

Eigen::VectorXd densify_sparse_vector(const Eigen::SparseVector<double>& sparse,
                                      Index size) {
    Eigen::VectorXd dense = Eigen::VectorXd::Zero(size);
    for (Eigen::SparseVector<double>::InnerIterator it(sparse); it; ++it) {
        dense(it.index()) = it.value();
    }

    return dense;
}

// The node load behind the attribute (empty or one value per node), null for
// any other attribute.
const std::vector<double>* load_attribute(const Nodes& nodes,
                                          DataModelAttribute attribute) {
    switch (attribute) {
        case DataModelAttribute::QS:
            return &nodes.qs_vector;
        case DataModelAttribute::QA:
            return &nodes.qa_vector;
        case DataModelAttribute::QE:
            return &nodes.qe_vector;
        case DataModelAttribute::QI:
            return &nodes.qi_vector;
        case DataModelAttribute::QR:
            return &nodes.qr_vector;
        default:
            return nullptr;
    }
}

// The node attribute stored as a sparse vector, null for T, C and the loads.
const Eigen::SparseVector<double>* sparse_attribute(
    const Nodes& nodes, DataModelAttribute attribute) {
    switch (attribute) {
        case DataModelAttribute::A:
            return &nodes.a_vector;
        case DataModelAttribute::APH:
            return &nodes.aph_vector;
        case DataModelAttribute::EPS:
            return &nodes.eps_vector;
        case DataModelAttribute::FX:
            return &nodes.fx_vector;
        case DataModelAttribute::FY:
            return &nodes.fy_vector;
        case DataModelAttribute::FZ:
            return &nodes.fz_vector;
        default:
            return nullptr;
    }
}

SparseTimeSeries::SparseMatrixType build_full_coupling_matrix(
    const CouplingMatrices& matrices) {
    using SparseMatrix = SparseTimeSeries::SparseMatrixType;
    using StorageIndex = SparseMatrix::StorageIndex;
    using Triplet = Eigen::Triplet<double, StorageIndex>;

    const Index nd = matrices.sparse_dd().rows();
    const Index total_nodes =
        matrices.sparse_db().rows() + matrices.sparse_db().cols();

    std::vector<Triplet> triplets;
    triplets.reserve(to_sizet((matrices.sparse_dd().nonZeros() * 2) +
                              (matrices.sparse_db().nonZeros() * 2) +
                              (matrices.sparse_bb().nonZeros() * 2)));

    for (Index row = 0; row < matrices.sparse_dd().outerSize(); ++row) {
        for (SparseMatrix::InnerIterator it(matrices.sparse_dd(), row); it;
             ++it) {
            triplets.emplace_back(static_cast<StorageIndex>(it.row()),
                                  static_cast<StorageIndex>(it.col()),
                                  it.value());
            if (it.row() != it.col()) {
                triplets.emplace_back(static_cast<StorageIndex>(it.col()),
                                      static_cast<StorageIndex>(it.row()),
                                      it.value());
            }
        }
    }

    for (Index row = 0; row < matrices.sparse_db().outerSize(); ++row) {
        for (SparseMatrix::InnerIterator it(matrices.sparse_db(), row); it;
             ++it) {
            const Index boundary_col = nd + it.col();
            triplets.emplace_back(static_cast<StorageIndex>(it.row()),
                                  static_cast<StorageIndex>(boundary_col),
                                  it.value());
            triplets.emplace_back(static_cast<StorageIndex>(boundary_col),
                                  static_cast<StorageIndex>(it.row()),
                                  it.value());
        }
    }

    for (Index row = 0; row < matrices.sparse_bb().outerSize(); ++row) {
        for (SparseMatrix::InnerIterator it(matrices.sparse_bb(), row); it;
             ++it) {
            const Index mapped_row = nd + it.row();
            const Index mapped_col = nd + it.col();
            triplets.emplace_back(static_cast<StorageIndex>(mapped_row),
                                  static_cast<StorageIndex>(mapped_col),
                                  it.value());
            if (mapped_row != mapped_col) {
                triplets.emplace_back(static_cast<StorageIndex>(mapped_col),
                                      static_cast<StorageIndex>(mapped_row),
                                      it.value());
            }
        }
    }

    SparseMatrix output(total_nodes, total_nodes);
    output.setFromTriplets(triplets.begin(), triplets.end(),
                           [](double lhs, double rhs) { return lhs + rhs; });
    output.makeCompressed();
    return output;
}

// Bytes of one stored sample of build_full_coupling_matrix(), which holds
// both triangles of every block.
std::int64_t full_coupling_bytes(const CouplingMatrices& matrices,
                                 Index total_nodes) {
    constexpr auto entry_bytes =
        static_cast<std::int64_t>(sizeof(double) + sizeof(int));
    const auto stored = static_cast<std::int64_t>(
        matrices.sparse_dd().nonZeros() + matrices.sparse_db().nonZeros() +
        matrices.sparse_bb().nonZeros());
    return (2 * stored * entry_bytes) +
           ((static_cast<std::int64_t>(total_nodes) + 1) *
            static_cast<std::int64_t>(sizeof(int))) +
           static_cast<std::int64_t>(sizeof(double));
}

void append_or_replace_sparse_sample(SparseTimeSeries& series, double time,
                                     SparseTimeSeries::SparseMatrixType matrix,
                                     double eps_time) {
    if ((series.num_timesteps() > 0) &&
        (std::abs(series.time_at(series.num_timesteps() - 1) - time) <=
         eps_time)) {
        series.at(series.num_timesteps() - 1) = std::move(matrix);
        return;
    }

    series.push_back(time, std::move(matrix));
}

// The step length control of time_step_mode = ADAPTIVE: a new length is the
// old one times step_safety (step_tolerance / estimate)^(1/3), within
// [smallest_cut, largest_cut] for a rejected step and at most largest_growth
// after an accepted one, kept when it would grow by less than kept_growth.
constexpr double step_safety = 0.9;
constexpr double smallest_cut = 0.2;
constexpr double largest_cut = 0.9;
constexpr double largest_growth = 2.0;
constexpr double kept_growth = 1.2;
// A step shorter than this share of the length proposed for it, to end at a
// stop, does not change the proposal.
constexpr double least_share = 0.1;
// The cut of a step whose iterations did not converge.
constexpr double nonconverged_cut = 0.5;
// A half of a step longer than this many times the one before it starts its
// iterations from the change of this many of those.
constexpr double farthest_ahead = 2.0;

// Switches the formulas and the heaters off for its lifetime, then puts their
// switches back as they were, whatever happens in between: the heaters are
// evaluated when the formulas are, as ESATAN-TMS updates both with
// $VARIABLES1.
class FormulaPause {
  public:
    explicit FormulaPause(ThermalMathematicalModel& tmm) noexcept
        : _formulas(&tmm.formulas()),
          _heaters(&tmm.heaters()),
          _active(_formulas->active),
          _heaters_active(_heaters->active) {
        _formulas->active = false;
        _heaters->active = false;
    }
    ~FormulaPause() {
        _formulas->active = _active;
        _heaters->active = _heaters_active;
    }

    FormulaPause(const FormulaPause&) = delete;
    FormulaPause& operator=(const FormulaPause&) = delete;
    FormulaPause(FormulaPause&&) = delete;
    FormulaPause& operator=(FormulaPause&&) = delete;

  private:
    Formulas* _formulas;
    Heaters* _heaters;
    bool _active;
    bool _heaters_active;
};

}  // namespace

CrankNicolson::CrankNicolson(
    std::shared_ptr<ThermalMathematicalModel> tmm_shptr)
    : CrankNicolson(std::move(tmm_shptr), SolverType::CRANK_NICOLSON) {}

CrankNicolson::CrankNicolson(
    std::shared_ptr<ThermalMathematicalModel> tmm_shptr, SolverType type)
    : Solver(std::move(tmm_shptr), type) {}

CrankNicolson::~CrankNicolson() = default;

void CrankNicolson::set_simulation_time(double start_time, double end_time,
                                        double time_step,
                                        double output_interval) {
    if (end_time < start_time) {
        throw std::invalid_argument("end_time must not be before start_time");
    }
    if (!(time_step > 0.0)) {
        throw std::invalid_argument("time_step must be positive");
    }
    if (output_interval < 0.0) {
        throw std::invalid_argument("output_interval must not be negative");
    }
    Settings replacement = settings();
    replacement.start_time = start_time;
    replacement.end_time = end_time;
    replacement.time_step = time_step;
    replacement.output_interval = output_interval;
    set_settings(replacement);
}

// A const solver gives its results to read only.
// NOLINTNEXTLINE(readability-make-member-function-const)
DataModel& CrankNicolson::output_model() { return *output_model_ptr(); }

const DataModel& CrankNicolson::output_model() const {
    return *output_model_ptr();
}

std::shared_ptr<DataModel> CrankNicolson::output_model_ptr() const {
    if (_output == nullptr) {
        throw std::out_of_range(std::string(name()) +
                                " has no results before initialize().");
    }
    return _output;
}

void CrankNicolson::initialize() {
    const auto start = Clock::now();
    begin_initialize_report();
    if (preparation_matches()) {
        // estimate_memory() built the pattern and ran the analysis.
        initialize_common();
    } else {
        prepare(/*log_warnings=*/true);
    }
    compile_formulas();
    if (_network) {
        _network->allocate();
        if (const auto hint = _network->hint(_resolved)) {
            warn(*hint);
        }
        // A solver that builds no network (an iteration without a matrix)
        // has no factorization threads to check.
        warn_if_cpus_busy(_network->threads());
    }
    warn_about_formulas();
    create_output_model();
    SPDLOG_LOGGER_INFO(get_logger(), "{} initializing ({})", name(),
                       _network ? detail::describe(_resolved, _symmetric)
                                : std::string("ESATAN's iteration"));
    _prepared = false;
    _initialized = true;
    end_initialize_report(start);
}

void CrankNicolson::warn_about_formulas() {
    // capacity_scheme does not apply to ESATAN's iteration, whatever its
    // value.
    if (iterates_as_esatan() ||
        _resolved.capacity_scheme != CapacityScheme::AVERAGE_RATE) {
        return;
    }
    static constexpr std::array<EntityType, 1> capacities{EntityType::c};
    const auto [count, example] =
        tmm.formulas().temperature_formulas_on(capacities);
    if (count == 0U || !example.has_value()) {
        return;
    }
    // The trapezoid of the rates stores Q dt (1 + (C1 - C0)^2 / (4 C0 C1))
    // in a step of a lumped node: too much as soon as C changes.
    warn(std::format(
        "{} capacities are formulas of the node temperatures (one is {}); "
        "capacity_scheme = AVERAGE_RATE does not keep their energy over a "
        "time step, AVERAGE_CAPACITY does while C is linear in T over the "
        "step",
        count, example->string_representation()));
}

void CrankNicolson::prepare(bool log_warnings) {
    release();
    // Throws before anything is built when the settings contradict.
    initialize_common(log_warnings);
    compute_output_schedule();
    _symmetric = _resolved.factorization == Factorization::CHOLESKY;
    // The one-way couplings only when there are some: the iteration reads
    // them whenever they are given.
    const bool one_way = has_one_way();
    const detail::NetworkCouplings couplings{
        .conductive = &KLdd,
        .conductive_boundary = &KLdb,
        .radiative = &KRdd,
        .radiative_boundary = &KRdb,
        .one_way = one_way ? &_one_way.domain : nullptr,
        .one_way_boundary = one_way ? &_one_way.boundary : nullptr};
    if (iterates_as_esatan()) {
        _esatan = std::make_unique<detail::EsatanIteration>(couplings, nd);
    } else if (nd == 0) {
        // Not every library takes a matrix without rows.
        throw std::runtime_error(std::string(name()) +
                                 ": the model has no diffusive node, so there "
                                 "is nothing to solve");
    } else {
        _network = build_network(
            couplings, {.symmetric = _symmetric,
                        .radiation = has_radiation(),
                        .one_way = one_way,
                        .skip_unchanged = false,
                        .keep_matrix = keeps_matrix_after_solve(),
                        .fixed_couplings = _resolved.fixed_couplings});
    }

    _rhs = VectorXd::Zero(nd);
    _capacities_n0 = VectorXd::Zero(nd);
    _t_n0 = VectorXd::Zero(nd);
    _start_rate_weight = VectorXd::Ones(nd);
    _capacities = VectorXd::Zero(nd);
    _capacities_inverse = VectorXd::Zero(nd);
    _capacity_diagonal = VectorXd::Zero(nd);
    size_reuse_conductances();
    _radiation_linear_term = VectorXd::Zero(nd);
    _kt_q_n0 = VectorXd::Zero(nd);
    _a_times_t = VectorXd::Zero(nd);
    _ones_domain = VectorXd::Ones(nd);
    _ones_boundary = VectorXd::Ones(nb);
    _t3_domain = VectorXd::Zero(nd);
    _t4_domain = VectorXd::Zero(nd);
    _t4_boundary = VectorXd::Zero(nb);

    if (_network && !_network->analyze()) {
        throw std::runtime_error(std::string(name()) + ": analysis failed (" +
                                 _network->error_message() + ")");
    }
    mark_prepared();
}

std::unique_ptr<detail::LinearizedNetwork> CrankNicolson::build_network(
    const detail::NetworkCouplings& couplings,
    const detail::NetworkOptions& options) const {
    return detail::make_network(_resolved, couplings, options);
}

SolverMemory CrankNicolson::memory_now() const {
    using detail::bytes_of;
    SolverMemory memory;
    if (_network) {
        memory.factors = _network->factor_bytes();
        memory.exact = _network->factor_bytes_exact();
        memory.matrix = _network->matrix_bytes();
    }
    if (_esatan) {
        memory.exact = true;
        memory.matrix = _esatan->bytes();
    }
    memory.matrix += bytes_of(_rhs) + bytes_of(_capacities_n0) +
                     bytes_of(_t_n0) + bytes_of(_start_rate_weight) +
                     bytes_of(_capacities) + bytes_of(_capacities_inverse) +
                     bytes_of(_capacity_diagonal) + bytes_of(_t3_domain) +
                     bytes_of(_t4_domain) + bytes_of(_t4_boundary) +
                     bytes_of(_radiation_linear_term) + bytes_of(_kt_q_n0) +
                     bytes_of(_a_times_t) + bytes_of(_ones_domain) +
                     bytes_of(_ones_boundary) + bytes_of(_kept_t_n0) +
                     bytes_of(_kept_kt_q_n0) + bytes_of(_kept_capacities_n0) +
                     bytes_of(_kept_start_rate_weight) + bytes_of(_step_error) +
                     bytes_of(_t_whole) + bytes_of(_t_past) +
                     bytes_of(_t_ahead) + common_bytes();
    memory.output = output_bytes();
    return memory;
}

std::int64_t CrankNicolson::output_bytes() const {
    const auto samples = static_cast<std::int64_t>(num_outputs);
    const auto& attributes = _resolved.output_attributes;
    // A dense sample stores one value per node and its time.
    const auto dense_sample = static_cast<std::int64_t>(
        (static_cast<std::size_t>(N) + 1) * sizeof(double));
    const auto dense_stored = static_cast<std::int64_t>(
        std::ranges::count_if(dense_attributes, [&attributes](auto attribute) {
            return attributes.contains(attribute);
        }));
    std::int64_t bytes = samples * dense_stored * dense_sample;
    if (attributes.contains(DataModelAttribute::KL)) {
        bytes += samples * full_coupling_bytes(ltcs, N);
    }
    if (attributes.contains(DataModelAttribute::KR)) {
        bytes += samples * full_coupling_bytes(rtcs, N);
    }
    return bytes;
}

void CrankNicolson::compute_output_schedule() {
    const double total_sim_time = _resolved.end_time - _resolved.start_time;
    const double time_step = _resolved.time_step;
    if (adapts_step()) {
        // The start, start_time + k output_interval before end_time, and
        // the end; the number of steps is known only once they are done. A
        // run of no length takes none: its start is its only output.
        const double interval = _resolved.output_interval;
        const int inner =
            interval > 0.0
                ? std::max(static_cast<int>(std::ceil(
                               (total_sim_time - eps_time) / interval)) -
                               1,
                           0)
                : 0;
        num_outputs = total_sim_time > eps_time ? inner + 2 : 1;
        num_time_steps = 0;
        _full_steps = 0;
        _end_step = time_step;
        wait_n_dtimes = 0;
        return;
    }
    const bool only_ends = _resolved.output_interval <= 0.0;
    wait_n_dtimes = std::max(
        static_cast<int>(
            std::ceil((_resolved.output_interval - eps_time) / time_step)),
        1);

    const double whole_steps = std::round(total_sim_time / time_step);
    if (std::abs(total_sim_time - (whole_steps * time_step)) <= eps_time) {
        num_time_steps = std::max(static_cast<int>(whole_steps), 1);
        _full_steps = num_time_steps;
        _end_step = time_step;
    } else {
        // Full steps while at least two remain, then the rest in one step,
        // or in two equal ones when it is longer than a step: ESATAN's end.
        // An output at the last whole step is kept: the rest starts there.
        const int whole =
            static_cast<int>(std::floor(total_sim_time / time_step));
        const bool output_at_whole = !only_ends && whole % wait_n_dtimes == 0;
        _full_steps = output_at_whole ? whole : std::max(whole - 1, 0);
        const double rest =
            total_sim_time - (static_cast<double>(_full_steps) * time_step);
        const int end_steps = rest > (time_step + eps_time) ? 2 : 1;
        _end_step = rest / static_cast<double>(end_steps);
        num_time_steps = _full_steps + end_steps;
    }

    if (only_ends) {
        wait_n_dtimes = num_time_steps;
    }

    // Outputs along the full steps (output_due()), and the first and last.
    num_outputs =
        (std::min(_full_steps, num_time_steps - 1) / wait_n_dtimes) + 2;
    num_outputs = std::max(num_outputs, 2);
}

double CrankNicolson::step_length(int iter) const noexcept {
    return iter < _full_steps ? _resolved.time_step : _end_step;
}

bool CrankNicolson::output_due() const noexcept {
    // The last step always ends at an output; the others when they close an
    // output interval along the full steps.
    return (time_iter == num_time_steps - 1) ||
           ((time_iter < _full_steps) &&
            (((time_iter + 1) % wait_n_dtimes) == 0));
}

void CrankNicolson::set_step_length() {
    set_step_length(step_length(time_iter));
}

void CrankNicolson::set_step_length(double step) {
    if (step != _step && _network) {
        // 2C/dt changes with the step: a network with fixed_couplings reads
        // its couplings and diagonal again at the next linearize(). The
        // ESATAN iteration has no network; it takes the step at each start.
        _network->begin_solve();
    }
    _step = step;
}

void CrankNicolson::advance_time() {
    if (time_iter == num_time_steps - 1 && _full_steps < num_time_steps) {
        time = _resolved.end_time;  // the shortened end, without round-off
    } else {
        time += _step;
    }
    tmm.time = time;
}

void CrankNicolson::create_output_model() {
    // Results that somebody holds, or that are stored under an earlier
    // output_name, are left as they are.
    auto& models = tmm.thermal_data().models();
    const auto& output_name = _resolved.output_name;
    const bool stored =
        _output != nullptr && models.find_model(output_name) == _output;
    if (_output == nullptr || _output.use_count() != (stored ? 2 : 1)) {
        _output = std::make_shared<DataModel>();
    }
    DataModel& model = *_output;
    // This also frees the last results before the new ones take memory.
    model = build_output_labels(tmm.nodes());

    const auto& attributes = _resolved.output_attributes;
    for (const auto attribute : dense_attributes) {
        if (attributes.contains(attribute)) {
            model.get_dense_attribute(attribute).resize(num_outputs, N);
        }
    }
    if (attributes.contains(DataModelAttribute::KL)) {
        model.get_sparse_attribute(DataModelAttribute::KL)
            .reserve(to_sizet(num_outputs));
    }
    if (attributes.contains(DataModelAttribute::KR)) {
        model.get_sparse_attribute(DataModelAttribute::KR)
            .reserve(to_sizet(num_outputs));
    }

    models.add_model(output_name, _output);
    _output_used = false;
}

void CrankNicolson::start_output() {
    if (_output_used && !_continues_output) {
        create_output_model();
    } else {
        for (const auto attribute :
             {DataModelAttribute::KL, DataModelAttribute::KR}) {
            // The couplings of each output time are appended.
            if (_resolved.output_attributes.contains(attribute)) {
                auto& couplings = _output->get_sparse_attribute(attribute);
                couplings = SparseTimeSeries();
                couplings.reserve(to_sizet(num_outputs));
            }
        }
        // Another solver may have taken the name since initialize().
        tmm.thermal_data().models().add_model(_resolved.output_name, _output);
    }
    _output_used = true;
}

void CrankNicolson::save_output_data() {
    auto& model = output_model();
    const auto& attributes = _resolved.output_attributes;
    // The stored radiative couplings give their flows with it.
    model.set_stefan_boltzmann(tnw.stefan_boltzmann());

    for (const auto attribute : dense_attributes) {
        if (!attributes.contains(attribute)) {
            continue;
        }
        if (attribute == DataModelAttribute::T) {
            set_dense_output(model, attribute, idata_out, time, T);
        } else if (attribute == DataModelAttribute::C) {
            set_dense_output(model, attribute, idata_out, time, C);
        } else if (const auto* load = load_attribute(tmm.nodes(), attribute);
                   load != nullptr) {
            if (std::cmp_equal(load->size(), N)) {
                set_dense_output(
                    model, attribute, idata_out, time,
                    Eigen::Map<const Eigen::VectorXd>(load->data(), N));
            } else {
                set_dense_output(model, attribute, idata_out, time,
                                 Eigen::VectorXd::Zero(N));
            }
        } else {
            set_dense_output(model, attribute, idata_out, time,
                             densify_sparse_vector(
                                 *sparse_attribute(tmm.nodes(), attribute), N));
        }
    }
    if (attributes.contains(DataModelAttribute::KL)) {
        append_or_replace_sparse_sample(
            model.get_sparse_attribute(DataModelAttribute::KL), time,
            build_full_coupling_matrix(ltcs), eps_time);
    }
    if (attributes.contains(DataModelAttribute::KR)) {
        auto couplings = build_full_coupling_matrix(rtcs);
        if (_retracer != nullptr) {
            // The overflow is part of the radiative couplings of the step.
            const auto& overflow = _retracer->overflow();
            if (overflow.nonZeros() > 0) {
                couplings += overflow;
                couplings +=
                    SparseTimeSeries::SparseMatrixType(overflow.transpose());
                couplings.makeCompressed();
            }
        }
        append_or_replace_sparse_sample(
            model.get_sparse_attribute(DataModelAttribute::KR), time,
            std::move(couplings), eps_time);
    }
}

void CrankNicolson::outputs_first_last() {
    PYCANHA_PROFILE_SCOPE("Outputs");
    if (idata_out == 0) {
        save_output_data();
    } else if (idata_out < num_outputs - 1) {
        idata_out = num_outputs - 1;
        save_output_data();
    }
}

void CrankNicolson::outputs() {
    PYCANHA_PROFILE_SCOPE("Outputs");
    if (output_due()) {
        ++idata_out;
        save_output_data();
    }
}

void CrankNicolson::restart_solve() {
    _converged = false;
    if (!_initialized) {
        throw std::invalid_argument(
            std::string(name()) +
            " has not been initialized. Call initialize() before solve().");
    }

    _inside_step = false;
    time = _resolved.start_time;
    tmm.time = time;

    time_iter = -1;
    _iteration = 0;
    idata_out = 0;
    _step = step_length(0);

    SPDLOG_LOGGER_DEBUG(pycanha::get_logger(), "(Re)starting solve...");
}

void CrankNicolson::solve() {
    // Throws first when the solver is not initialised.
    restart_solve();
    const auto start = Clock::now();
    begin_solve_report();
    refresh_live_settings();
    if (_network) {
        _network->apply_live_settings(_resolved);
        _network->begin_solve();
    }
    SPDLOG_LOGGER_INFO(get_logger(), "{} solving...", name());

    const FormulaExecutionGuard formula_execution(*this);
    begin_retracer();
    begin_relaxation();
    start_output();

    callback_transient_time_change();
    callback_solver_loop();
    outputs_first_last();

    // A solve that threw may have left it.
    _looks_ahead = false;
    if (adapts_step()) {
        solve_adaptive();
    } else {
        solve_fixed();
    }

    outputs_first_last();
    record_retracer();
    finish_solve_report(start);
    end_retracer();
}

void CrankNicolson::solve_fixed() {
    for (time_iter = 0; time_iter < num_time_steps; ++time_iter) {
        start_step();
        const StepIterations step =
            iterates_as_esatan() ? iterate_step_esatan() : iterate_step();
        finish_step(step);
    }
}

bool CrankNicolson::adapts_step() const noexcept {
    return _resolved.time_step_mode == TimeStepMode::ADAPTIVE;
}

void CrankNicolson::solve_adaptive() {
    _next_output = 1;
    _takes_whole_steps = follows_temperatures();
    _past_time = time;
    find_step_tables();
    _min_step_warned = false;
    tmm.heaters().begin_uneven_steps();
    double proposal = std::clamp(_resolved.time_step, _resolved.min_time_step,
                                 _resolved.max_time_step);
    for (time_iter = 0; time < _resolved.end_time - eps_time; ++time_iter) {
        _iteration = 0;
        const Stop stop = next_stop(proposal);
        choose_step(proposal, stop.time);
        callback_solver_loop();
        begin_step();

        proposal = take_adaptive_step(stop.time);
        _inside_step = false;

        callback_after_step();
        if (_lands && stop.output) {
            ++idata_out;
            save_output_data();
            ++_next_output;
        }
    }
}

void CrankNicolson::find_step_tables() {
    std::vector<TimedTable> tables =
        tmm.formulas().timed_tables(_resolved.start_time, _resolved.end_time);
    tmm.heaters().append_timed_tables(_resolved.start_time, _resolved.end_time,
                                      tables);
    // A callback of the user may read any load, or any table.
    const bool loads_known = !tmm.runs_callbacks();
    _step_tables.clear();
    _step_tables.reserve(tables.size());
    for (TimedTable& table : tables) {
        // Several formulas may load one node.
        std::map<Index, double> loads;
        for (const TimedTable::Load& load : table.loads()) {
            const auto index = tmm.nodes().get_idx_from_node_num(
                node_key::number(load.node), node_key::submodel(load.node));
            if (loads_known && index.has_value() && *index < nd) {
                loads[*index] += load.factor;
            }
        }
        _step_tables.push_back(
            {.table = std::move(table), .loads = {loads.begin(), loads.end()}});
    }
}

double CrankNicolson::most_left_out(const StepTable& step_table) const {
    if (step_table.loads.empty()) {
        return 0.0;
    }
    // Heat on a node without capacity goes to others: only the estimate can
    // tell what it does to them.
    double least = std::numeric_limits<double>::infinity();
    for (const auto& [node, factor] : step_table.loads) {
        const double capacity = Cd[node];
        if (capacity > 0.0) {
            least = std::min(least, capacity / std::abs(factor));
        }
    }
    return _resolved.step_tolerance * least;
}

CrankNicolson::Stop CrankNicolson::next_stop(double proposal) const {
    double output = _resolved.end_time;
    if (_next_output < num_outputs - 1) {
        output = _resolved.start_time + (static_cast<double>(_next_output) *
                                         _resolved.output_interval);
    }
    const double farthest = std::min(output, time + proposal);
    const double reach = std::accumulate(
        _step_tables.begin(), _step_tables.end(), farthest,
        [this](double before, const StepTable& step_table) {
            return step_table.table.straight_until(time, before, eps_time,
                                                   most_left_out(step_table));
        });
    if (reach < farthest) {
        return {.time = reach, .output = false};
    }
    return {.time = output, .output = true};
}

void CrankNicolson::choose_step(double proposal, double stop) {
    const double rest = stop - time;
    _proposal = proposal;
    _lands = rest <= proposal + eps_time;
    double step = proposal;
    if (_lands) {
        step = rest;
    } else if (rest < 2.0 * proposal) {
        // Two equal steps rather than a full one and a short one.
        step = 0.5 * rest;
    }
    set_step_length(0.5 * step);
}

double CrankNicolson::take_adaptive_step(double stop) {
    const double start = time;
    keep_step_start();
    // A NaN at the start of the step stays at any length: the steps left
    // are as long as they can be, none of them converged.
    const bool lost = !_kept_t_n0.allFinite();
    bool rejected = false;
    while (true) {
        const double length = 2.0 * _step;
        const double end = _lands ? stop : start + length;
        // A step at min_time_step, or shortened below it to end at a stop,
        // is taken whatever its estimate.
        const bool last = lost || length <= _resolved.min_time_step;
        const StepAttempt attempt = attempt_step(start, end, last);
        const bool small =
            attempt.converged && attempt.error <= _resolved.step_tolerance;
        if (small || last) {
            // The report's longest loop is one of the two.
            record_step_iterations(time_iter, time, attempt.longest,
                                   attempt.converged);
            _report.iterations += attempt.iterations - attempt.longest;
            record_adaptive_step(length, attempt.error);
            if (lost) {
                return _resolved.max_time_step;
            }
            // The next step is not longer after a rejection or iterations
            // that did not converge.
            return next_step_proposal(length, attempt.error,
                                      rejected || !attempt.converged);
        }

        // Back to the start of the step, which is taken again shorter.
        ++_report.rejected_steps;
        _report.iterations += attempt.iterations;
        rejected = true;
        const double shorter = shorter_step(length, attempt);
        restore_step_start(start);
        // It ends at the stop only when that is shorter than the attempt
        // just rejected, so that every attempt is shorter than the last.
        const double rest = stop - start;
        _lands = rest <= shorter + eps_time && rest < length;
        set_step_length(0.5 * (_lands ? rest : shorter));
    }
}

CrankNicolson::StepAttempt CrankNicolson::attempt_step(double start, double end,
                                                       bool last) {
    StepAttempt attempt;
    const auto count = [&attempt](const StepIterations& loop) {
        attempt.iterations += loop.iterations;
        attempt.longest = std::max(attempt.longest, loop.iterations);
    };
    bool converged = true;
    if (_takes_whole_steps) {
        look_ahead(start, end);
        const StepIterations whole = iterate_whole(start, end);
        count(whole);
        if (!whole.converged && !last) {
            return attempt;
        }
        converged = whole.converged;
        // Both halves are on the way to its end.
        _t_past = _t_whole;
        _past_time = end;
    }

    // The first half, from the start that begin_step() prepared.
    const double middle = start + _step;
    look_ahead(start, middle);
    const StepIterations first = iterate_to(middle);
    count(first);
    if (!first.converged && !last) {
        return attempt;
    }

    // The second half: a step of its own from the middle.
    _inside_step = false;
    _iteration = 0;
    callback_solver_loop();
    begin_step();
    // What the heaters did in the first half: the callback evaluated them at
    // its end. A rejection takes it back.
    tmm.heaters().end_step(tmm);
    if (!_takes_whole_steps) {
        _t_past = _kept_t_n0;
        _past_time = start;
    }
    look_ahead(middle, end);
    const StepIterations second = iterate_to(end);
    count(second);
    // The next half to be solved starts at the end, or at the start again.
    _t_past = _t_n0;
    _past_time = middle;
    attempt.converged = converged && first.converged && second.converged;
    if (attempt.converged && nd > 0) {
        attempt.error = estimate_step_error(start, end);
        if (!std::isfinite(attempt.error)) {
            // It says nothing about the next length either.
            attempt.converged = false;
            attempt.error = 0.0;
        }
    }
    return attempt;
}

// Before the halves, so that the heaters, the formulas and the callbacks end
// where the halves do.
CrankNicolson::StepIterations CrankNicolson::iterate_whole(double start,
                                                           double end) {
    const double half = _step;
    set_step_length(2.0 * half);
    const StepIterations whole = iterate_to(end);
    _t_whole = Td;
    restore_step_start(start);
    set_step_length(half);
    return whole;
}

bool CrankNicolson::follows_temperatures() const {
    return tmm.runs_callbacks() || _retracer != nullptr ||
           tmm.heaters().follow_temperatures() ||
           tmm.formulas().may_follow_temperatures();
}

// The trapezoidal rule leaves an error of c h^3 in a step of length h: the
// whole step about c h^3, the two halves about c h^3 / 4, so their difference
// e is three times the error of the halves. The whole step need not be solved
// to know it, unless the loads, the couplings or the capacities follow the
// temperatures in a way that the matrix K does not have
// (follows_temperatures()). With T0, Tm and T the start, the middle and the end
// of the
// halves, f = K T + Q the heat flows and s = h / 2 = _step, the three steps are
//   (2 C / s) (Tm - T0) = f0 + fm,   (2 C / s) (T - Tm) = fm + f,
//   (C / s) (T + e - T0) = f0 + f(T + e),
// where f(T + e) = f + K e but for terms in e^2, and f follows from the second
// one. What is left is one linear system for e:
//   (C / s - K) e = f0 - fm + (C / s) (T - 2 Tm + T0).
// A capacity that changes over the step enters as in build_rhs().
//
// That is the error of a load that its values at T0, Tm and T tell. A table
// may do more between them: with H the heat [J] that its integral has beyond
// Simpson's rule on the three, which is what the error above makes of them,
// the halves lack (C / s - K)^-1 H / s, so H / s leaves the right-hand side of
// e / 3.
double CrankNicolson::estimate_step_error(double start, double end) {
    PYCANHA_PROFILE_SCOPE("Step error");
    if (_takes_whole_steps) {
        _rhs.setZero(nd);
    } else {
        build_step_error_rhs();
    }
    add_unseen_heat(start, end);
    solve_step_error();
    if (_takes_whole_steps) {
        _step_error += _t_whole - Td;
    }
    constexpr double richardson = 3.0;
    return detail::largest_magnitude(
               _kept_start_rate_weight.cwiseProduct(_step_error)) /
           richardson;
}

void CrankNicolson::build_step_error_rhs() {
    const auto start_rates = _kept_start_rate_weight.array();
    const auto middle_rates = _start_rate_weight.array();
    if (_resolved.capacity_scheme == CapacityScheme::AVERAGE_CAPACITY) {
        _rhs = (_capacities + _capacities_n0).cwiseProduct(Td - _t_n0) -
               0.5 * (_capacities + _kept_capacities_n0)
                         .cwiseProduct(Td - _kept_t_n0);
        _rhs /= _step;
        _rhs.array() += start_rates * _kept_kt_q_n0.array();
        _rhs.array() -= middle_rates * _kt_q_n0.array();
    } else {
        _rhs = _capacities.cwiseProduct(Td - 2.0 * _t_n0 + _kept_t_n0) / _step;
        _rhs.array() +=
            (start_rates > 0.0)
                .select(_capacities.array() * _kept_kt_q_n0.array() /
                            _kept_capacities_n0.array(),
                        0.0);
        _rhs.array() -= (middle_rates > 0.0)
                            .select(_capacities.array() * _kt_q_n0.array() /
                                        _capacities_n0.array(),
                                    0.0);
    }
}

void CrankNicolson::solve_step_error() {
    _step_error.setZero(nd);
    if (_rhs.isZero(0.0)) {
        return;
    }
    if (_resolved.reuse_factors) {
        // The matrix of the whole step, on the factors there are.
        const double half = _step;
        set_step_length(2.0 * half);
        build_conductance_matrix();
        solve_system(_step_error);
        set_step_length(half);
    } else {
        // The factors of the last iteration are those of 2 C / s - K, so
        //   (2 C / s - K) e = rhs + (C / s) e
        // is solved a few times, starting from (C / s) e = rhs. That is right
        // for a node that changes slowly over the step. For one that follows
        // its neighbours at once the first pass gives twice e, and each of
        // the next ones halves what is left or better: 4 % at most after
        // three.
        constexpr int passes = 3;
        const VectorXd right = _rhs;
        _rhs *= 2.0;
        solve_system(_step_error);
        for (int pass = 1; pass < passes; ++pass) {
            _rhs = right + 0.5 * _capacity_diagonal.cwiseProduct(_step_error);
            solve_system(_step_error);
        }
    }
}

void CrankNicolson::add_unseen_heat(double start, double end) {
    for (const StepTable& step_table : _step_tables) {
        if (step_table.loads.empty()) {
            continue;
        }
        const double unseen = step_table.table.unseen(start, end);
        for (const auto& [node, factor] : step_table.loads) {
            _rhs[node] -= 3.0 * factor * unseen / _step;
        }
    }
}

// On the line through the temperatures at `from` and those of the past: ahead
// of them, or between them when the past is later: an attempt that was
// rejected, or the end of the step taken whole.
void CrankNicolson::look_ahead(double from, double to) {
    if (nd == 0 || from == _past_time) {
        return;
    }
    const double share =
        std::min((to - from) / (from - _past_time), farthest_ahead);
    _t_ahead = _t_n0 + share * (_t_n0 - _t_past);
    _looks_ahead =
        (_t_ahead.array() > 0.0).all() &&
        (_t_ahead - _t_n0).cwiseAbs().maxCoeff() >= _resolved.tolerance;
}

CrankNicolson::StepIterations CrankNicolson::iterate_to(double end) {
    time = end;
    tmm.time = time;
    callback_transient_time_change();
    return iterate_step();
}

void CrankNicolson::keep_step_start() {
    _kept_t_n0 = _t_n0;
    _kept_kt_q_n0 = _kt_q_n0;
    _kept_capacities_n0 = _capacities_n0;
    _kept_start_rate_weight = _start_rate_weight;
    // The heaters' switches, terms and totals too: every attempt starts from
    // the same ones.
    tmm.heaters().keep_step_start();
}

// begin_step() needs callbacks at the start of the step; what it computed
// there is kept instead, and the rates at the start do not depend on the
// length of the step.
void CrankNicolson::restore_step_start(double start) {
    time = start;
    tmm.time = time;
    Td = _kept_t_n0;
    _t_n0 = _kept_t_n0;
    _kt_q_n0 = _kept_kt_q_n0;
    _capacities_n0 = _kept_capacities_n0;
    _start_rate_weight = _kept_start_rate_weight;
    tmm.heaters().restore_step_start();
    _inside_step = true;
}

double CrankNicolson::next_step_proposal(double length, double error,
                                         bool no_growth) const {
    const double raw =
        error > 0.0 ? step_safety * std::cbrt(_resolved.step_tolerance / error)
                    : largest_growth;
    double factor = std::min(raw, no_growth ? 1.0 : largest_growth);
    if (factor >= 1.0 && factor < kept_growth) {
        factor = 1.0;
    }
    double next = length * factor;
    if (!no_growth && _proposal > length) {
        // A step shortened to end at a stop says nothing against the length
        // proposed before, and the estimate of a much shorter one is
        // round-off.
        const bool tells = length >= least_share * _proposal;
        next = std::max(next,
                        tells ? std::min(_proposal, length * raw) : _proposal);
    }
    return std::clamp(next, _resolved.min_time_step, _resolved.max_time_step);
}

double CrankNicolson::shorter_step(double length,
                                   const StepAttempt& attempt) const {
    double factor = nonconverged_cut;
    if (attempt.converged) {
        factor = std::clamp(
            step_safety * std::cbrt(_resolved.step_tolerance / attempt.error),
            smallest_cut, largest_cut);
    }
    return std::max(length * factor, _resolved.min_time_step);
}

void CrankNicolson::record_adaptive_step(double length, double error) {
    _report.min_step =
        _report.max_step > 0.0 ? std::min(_report.min_step, length) : length;
    _report.max_step = std::max(_report.max_step, length);
    _report.max_step_error = std::max(_report.max_step_error, error);
    if (error <= _resolved.step_tolerance) {
        return;
    }
    ++_report.steps_at_min;
    if (!_min_step_warned) {
        _min_step_warned = true;
        warn(std::format(
            "a step of {} s ending at t = {} s was accepted at min_time_step "
            "with an error estimate of {:.3g} K, above step_tolerance = {} K",
            length, time, error, _resolved.step_tolerance));
    }
}

bool CrankNicolson::iterates_as_esatan() const noexcept {
    return _resolved.iteration_method == IterationMethod::ESATAN;
}

void CrankNicolson::start_step() {
    _iteration = 0;
    set_step_length();
    callback_solver_loop();
    begin_step();

    advance_time();
    callback_transient_time_change();
}

void CrankNicolson::finish_step(const StepIterations& step) {
    record_step_iterations(time_iter, time, step.iterations, step.converged);
    _inside_step = false;

    callback_after_step();
    outputs();
}

void CrankNicolson::begin_step() {
    if (!iterates_as_esatan()) {
        build_conductance_matrix();
        build_heat_flux();
        store_heat_flux_at_n0();
        return;
    }
    // f^n and the forward step, from the start of the step alone.
    sum_loads();
    refresh_esatan_couplings();
    _t_n0 = Td;
    _esatan->begin_step(Td, Tb, Q.head(nd), Cd, _step);
}

CrankNicolson::StepIterations CrankNicolson::iterate_step() {
    int iterations = 0;
    bool converged = false;
    double previous_change = 0.0;
    begin_relaxation_loop();
    begin_reuse_loop();
    for (solver_iter = 0; solver_iter < _resolved.max_iterations;
         ++solver_iter) {
        iterations = solver_iter + 1;
        prepare_iteration(iterations);
        solve_step();
        converged = accept_iteration(previous_change);
        if (std::exchange(_looks_ahead, false)) {
            // The formulas and the callbacks saw the start of the step, not
            // the temperatures the iteration started from: it is never the
            // last one, and its change says nothing about the next ones.
            converged = false;
            previous_change = 0.0;
            begin_relaxation_loop();
            begin_reuse_loop();
        }
        if (converged || only_lost_nodes_change()) {
            break;
        }
    }
    return {.iterations = iterations, .converged = converged};
}

void CrankNicolson::prepare_iteration(int iteration) {
    _iteration = iteration;
    callback_iteration(iteration);
    if (_looks_ahead) {
        // After the callback: a thermostat, or whatever else keeps a state,
        // must not see temperatures that may never come.
        Td = _t_ahead;
    }
    build_conductance_matrix();
    build_heat_flux();
}

bool CrankNicolson::accept_iteration(double& previous_change) {
    // On the whole change dTd, whatever the relaxation.
    const bool converged = temperature_convergence_check() ||
                           converged_by_contraction(previous_change);
    previous_change = max_dT;
    if (!converged) {
        discard_slow_factors(*_network);
    }

    {
        PYCANHA_PROFILE_SCOPE("Write Td in TMM");
        const double factor = relaxation_factor(converged);
        if (factor >= 1.0) {
            Td = Td_solver;
        } else if (_looks_ahead) {
            // From the temperatures that the formulas saw: a thermostat must
            // not see where the iteration started either.
            Td = _t_n0 + factor * (Td_solver - _t_n0);
        } else {
            Td += factor * dTd;
        }
    }
    // The retracer judges the temperatures this solve produced against the
    // trace whose couplings it used.
    return converged && retracer_accepts();
}

// The first iterate is the forward step; a solver_loop callback before each
// iteration sees the iterate the iteration starts from, and may change it.
CrankNicolson::StepIterations CrankNicolson::iterate_step_esatan() {
    PYCANHA_PROFILE_SCOPE("ESATAN iteration");
    int iterations = 0;
    bool converged = false;
    Td = _esatan->first_iterate();
    for (solver_iter = 0; solver_iter < _resolved.max_iterations;
         ++solver_iter) {
        iterations = solver_iter + 1;
        _iteration = iterations;
        callback_iteration(iterations);
        sum_loads();
        refresh_esatan_couplings();
        max_dT = _esatan->iterate(iterations, Td, Tb, Q.head(nd), Cd, dTd);
        converged = max_dT < _resolved.tolerance && retracer_accepts();
        if (converged || only_lost_nodes_change()) {
            break;
        }
    }
    return {.iterations = iterations, .converged = converged};
}

// What the iteration reads besides the matrices' own values: the one-way
// values a formula or a callback may have changed, and the network's
// Stefan-Boltzmann constant.
void CrankNicolson::refresh_esatan_couplings() {
    _one_way.refresh();
    _esatan->set_stefan_boltzmann(tnw.stefan_boltzmann());
}

void CrankNicolson::callback_iteration(int iteration) {
    const int last = _resolved.formula_iterations;
    if (last == 0 || iteration <= last) {
        callback_solver_loop();
        return;
    }
    const FormulaPause pause(tmm);
    callback_solver_loop();
}

// With formula_iterations > 0 the formulas of a step ran at its start and
// before its first formula_iterations iterations only: the values they gave
// last are those of the step's end, in its outputs and in the callback.
void CrankNicolson::callback_after_step() {
    if (_resolved.formula_iterations == 0) {
        callback_transient_after_timestep();
        return;
    }
    const FormulaPause pause(tmm);
    callback_transient_after_timestep();
}

void CrankNicolson::deinitialize() { release(); }

void CrankNicolson::release() noexcept {
    _network.reset();
    _esatan.reset();
    _symmetric = false;
    _prepared = false;
    _initialized = false;
}

void CrankNicolson::build_capacities() {
    PYCANHA_PROFILE_SCOPE("Build C");
    _capacities = Cd;
    _capacities.array() += _resolved.capacity_delta;
    _capacities_inverse = _capacities.cwiseInverse();
    if (_inside_step &&
        _resolved.capacity_scheme == CapacityScheme::AVERAGE_CAPACITY) {
        // (C^n + C)/2 on the change T - T^n.
        _capacity_diagonal = (_capacities + _capacities_n0) / _step;
    } else {
        _capacity_diagonal = (2.0 / _step) * _capacities;
    }
}

// -K + 2C/dt at the current temperatures, couplings and capacities (with
// capacity_scheme = AVERAGE_CAPACITY, inside a step, the mean of C and C^n).
void CrankNicolson::build_conductance_matrix() {
    build_capacities();
    PYCANHA_PROFILE_SCOPE("Linearization");
    // The values a formula or a callback may have changed; build_heat_flux()
    // reads them too.
    _one_way.refresh();
    const double sigma = tnw.stefan_boltzmann();
    _t3_domain = (4.0 * sigma) * Td.array().cube();
    _t4_domain = sigma * Td.array().square().square();
    _t4_boundary = sigma * Tb.array().square().square();
    _network->linearize(_t3_domain, Td, _capacity_diagonal,
                        _radiation_linear_term);
}

void CrankNicolson::build_heat_flux() {
    PYCANHA_PROFILE_SCOPE("Build Q");
    sum_loads();
    new (&Qd) WrappVectorXd(Q.data(), nd);
    Qd += _radiation_linear_term + KLdb * Tb + KRdb * _t4_boundary;
    if (has_one_way()) {
        // Heat carried in from boundary upstream nodes.
        Qd.noalias() += _one_way.boundary * Tb;
    }
}

void CrankNicolson::store_heat_flux_at_n0() {
    PYCANHA_PROFILE_SCOPE("Store Q_n0");
    // K Td + Qd, with K = -A: the network holds A + 2C/dt.
    _network->multiply(Td, _kt_q_n0);
    _kt_q_n0 = Qd - _kt_q_n0 + _capacity_diagonal.cwiseProduct(Td);
    _capacities_n0 = _capacities;
    _t_n0 = Td;
    // Read from the model's capacities, before capacity_delta: a callback
    // may give a node a capacity, or take it away, during the run.
    _start_rate_weight = (Cd.array() > 0.0).cast<double>().matrix();
    _inside_step = true;
}

bool CrankNicolson::converged_by_contraction(double previous_change) const {
    // Above it two changes say little about the next ones.
    constexpr double largest_rate = 0.5;
    // An iteration on earlier factors leaves a relative residual in each
    // change, so its changes are no geometric series: on a radiative network
    // whose nodes without capacity are weakly coupled, judging them as one
    // left those nodes up to 20 times the tolerance off.
    if (previous_change <= 0.0 || !relaxation_undamped() ||
        _resolved.reuse_factors || _solves_inexactly) {
        return false;
    }
    const double rate = max_dT / previous_change;
    return rate <= largest_rate &&
           (rate / (1.0 - rate)) * max_dT < _resolved.tolerance;
}

// In both schemes an arithmetic node's row leaves out f^n, its heat flow at
// the start of the step: it is in balance at the end of the step (see the
// class documentation).
void CrankNicolson::build_rhs() {
    PYCANHA_PROFILE_SCOPE("Build rhs");
    if (_resolved.capacity_scheme == CapacityScheme::AVERAGE_CAPACITY) {
        // (C^n + C)/dt (T - T^n) = f^n + f, f = K T + Q: the diagonal holds
        // (C^n + C)/dt.
        _rhs = Qd + _start_rate_weight.cwiseProduct(_kt_q_n0) +
               _capacity_diagonal.cwiseProduct(_t_n0);
        return;
    }
    // 2C/dt (T - T^n) = C (f^n / C^n) + f: the rates of change at both ends,
    // thesis eq. 4.24. Where C^n is zero (capacity_delta = 0) the ratio is
    // not formed: that node is arithmetic and its f^n is left out.
    _rhs = Qd + (2.0 / _step) * _capacities.cwiseProduct(_t_n0);
    _rhs.array() +=
        _start_rate_weight.array() *
        (_capacities_n0.array() > 0.0)
            .select(_capacities.array() / _capacities_n0.array(), 1.0) *
        _kt_q_n0.array();
}

void CrankNicolson::solve_step() {
    PYCANHA_PROFILE_SCOPE("Solver Step");
    build_rhs();
    if (_resolved.reuse_factors) {
        // Solved for the change from the last inner iteration: the residual
        // of an iteration on old factors then stays in a change that shrinks
        // as the step converges. It starts from zero, closer to this change
        // than the last one is.
        _network->multiply(Td, _a_times_t);
        _rhs -= _a_times_t;
        if (_rhs.isZero(0.0)) {
            // A zero residual is solved by a zero change, and PARDISO's
            // iteration on old factors fails on a zero right-hand side.
            Td_solver = Td;
            return;
        }
    }

    // The network holds -K + 2C/dt, with a positive diagonal.
    discard_drifted_factors(*_network);
    discard_weakened_factors(*_network);
    solve_system(Td_solver);
    if (_resolved.reuse_factors) {
        Td_solver += Td;
    }
}

void CrankNicolson::solve_system(VectorXd& solution) {
    if (_resolved.reuse_factors) {
        solution.setZero(nd);
    }
    const auto start = Clock::now();
    detail::SolveOutcome outcome = _network->solve(_rhs, solution);
    if (!outcome.succeeded && _resolved.reuse_factors) {
        // A solve on reused factors that fails (PARDISO reports a failed
        // iteration on old factors as error -4 at times) is tried once
        // more on fresh factors of the current matrix.
        _network->discard_factors();
        solution.setZero();
        outcome = _network->solve(_rhs, solution);
    }
    if (!outcome.succeeded) {
        std::string message = std::string(name()) + ": solve failed (" +
                              _network->error_message() + ")";
        if (const std::string cause = singular_network_cause();
            !cause.empty()) {
            message += ". The matrix is singular: " + cause;
        }
        throw std::runtime_error(message);
    }
    if (outcome.factorized && _network->perturbed_pivots() > 0) {
        refuse_perturbed_pivots();
    }
    record_reuse_solve(outcome.factorized, outcome.iterated);
    record_linear_solve(start, outcome.factorized);
}

// PARDISO replaces a pivot below 1e-13 of the matrix and reports no error. A
// matrix diagonally dominant by columns never needs it unless it is singular
// to working precision: nodes nothing holds, or couplings of a group so much
// larger than what holds it that rounding swallows the rest. The solution
// may still satisfy the system to rounding, so its residual tells nothing:
// the temperatures are wrong by hundreds of kelvin all the same. Refused, as
// the steady state does.
void CrankNicolson::refuse_perturbed_pivots() {
    const Index perturbed = _network->perturbed_pivots();
    _network->discard_factors();
    const std::string cause = singular_network_cause();
    throw std::runtime_error(std::format(
        "{}: the matrix of the step ending at t = {} s is singular to working "
        "precision ({} perturbed in the LU factorization): {}",
        name(), time,
        perturbed == 1 ? std::string("1 pivot")
                       : std::format("{} pivots", perturbed),
        cause.empty() ? "a group of nodes is held far more weakly than its "
                        "nodes are coupled to each other"
                      : cause));
}

}  // namespace pycanha::solvers::transient
