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
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "esatan_iteration.hpp"
#include "factorizer.hpp"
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
#include "pycanha-core/tmm/couplingmatrices.hpp"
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

    const Index nd = matrices.sparse_dd.rows();
    const Index total_nodes =
        matrices.sparse_db.rows() + matrices.sparse_db.cols();

    std::vector<Triplet> triplets;
    triplets.reserve(to_sizet((matrices.sparse_dd.nonZeros() * 2) +
                              (matrices.sparse_db.nonZeros() * 2) +
                              (matrices.sparse_bb.nonZeros() * 2)));

    for (Index row = 0; row < matrices.sparse_dd.outerSize(); ++row) {
        for (SparseMatrix::InnerIterator it(matrices.sparse_dd, row); it;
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

    for (Index row = 0; row < matrices.sparse_db.outerSize(); ++row) {
        for (SparseMatrix::InnerIterator it(matrices.sparse_db, row); it;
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

    for (Index row = 0; row < matrices.sparse_bb.outerSize(); ++row) {
        for (SparseMatrix::InnerIterator it(matrices.sparse_bb, row); it;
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
        matrices.sparse_dd.nonZeros() + matrices.sparse_db.nonZeros() +
        matrices.sparse_bb.nonZeros());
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

// Switches the formulas off for its lifetime, then puts their switch back as
// it was, whatever happens in between.
class FormulaPause {
  public:
    explicit FormulaPause(Formulas& formulas) noexcept
        : _formulas(&formulas), _active(formulas.active) {
        _formulas->active = false;
    }
    ~FormulaPause() { _formulas->active = _active; }

    FormulaPause(const FormulaPause&) = delete;
    FormulaPause& operator=(const FormulaPause&) = delete;
    FormulaPause(FormulaPause&&) = delete;
    FormulaPause& operator=(FormulaPause&&) = delete;

  private:
    Formulas* _formulas;
    bool _active;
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

DataModel& CrankNicolson::output_model() {
    return tmm.thermal_data().models().get_model(_resolved.output_name);
}

const DataModel& CrankNicolson::output_model() const {
    return tmm.thermal_data().models().get_model(_resolved.output_name);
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
    } else {
        _network = detail::make_network(
            _resolved, couplings,
            {.symmetric = _symmetric,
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
                     bytes_of(_ones_boundary) + common_bytes();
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
    const double whole_steps = std::round(total_sim_time / time_step);
    if (std::abs(total_sim_time - (whole_steps * time_step)) <= eps_time) {
        num_time_steps = std::max(static_cast<int>(whole_steps), 1);
        _full_steps = num_time_steps;
        _end_step = time_step;
    } else {
        // Full steps while at least two remain, then the rest (between one
        // and two steps, or less than one for a short run) in one step, or
        // in two equal ones when it is longer than a step: ESATAN's end.
        _full_steps = std::max(
            static_cast<int>(std::floor(total_sim_time / time_step)) - 1, 0);
        const double rest =
            total_sim_time - (static_cast<double>(_full_steps) * time_step);
        const int end_steps = rest > (time_step + eps_time) ? 2 : 1;
        _end_step = rest / static_cast<double>(end_steps);
        num_time_steps = _full_steps + end_steps;
    }

    if (_resolved.output_interval <= 0.0) {
        wait_n_dtimes = num_time_steps;
    } else {
        wait_n_dtimes = static_cast<int>(
            std::ceil((_resolved.output_interval - eps_time) / time_step));
        wait_n_dtimes = std::max(wait_n_dtimes, 1);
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
    const double step = step_length(time_iter);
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
    const auto& attributes = _resolved.output_attributes;
    DataModel model = build_output_labels(tmm.nodes());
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

    tmm.thermal_data().models().add_model(_resolved.output_name,
                                          std::move(model));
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
    if (!_initialized) {
        throw std::invalid_argument(
            std::string(name()) +
            " has not been initialized. Call initialize() before solve().");
    }

    _converged = false;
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

    callback_transient_time_change();
    callback_solver_loop();
    outputs_first_last();

    for (time_iter = 0; time_iter < num_time_steps; ++time_iter) {
        _iteration = 0;
        set_step_length();
        callback_solver_loop();
        begin_step();

        advance_time();
        callback_transient_time_change();

        const StepIterations step =
            iterates_as_esatan() ? iterate_step_esatan() : iterate_step();
        record_step_iterations(time_iter, time, step.iterations,
                               step.converged);
        _inside_step = false;

        callback_after_step();
        outputs();
    }

    outputs_first_last();
    record_retracer();
    finish_solve_report(start);
    end_retracer();
}

bool CrankNicolson::iterates_as_esatan() const noexcept {
    return _resolved.iteration_method == IterationMethod::ESATAN;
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
        _iteration = iterations;
        callback_iteration(iterations);
        build_conductance_matrix();
        build_heat_flux();
        solve_step();

        // On the whole change dTd, whatever the relaxation.
        converged = temperature_convergence_check() ||
                    converged_by_contraction(previous_change);
        previous_change = max_dT;
        if (!converged) {
            discard_slow_factors(*_network);
        }

        {
            PYCANHA_PROFILE_SCOPE("Write Td in TMM");
            const double factor = relaxation_factor(converged);
            if (factor < 1.0) {
                Td += factor * dTd;
            } else {
                Td = Td_solver;
            }
        }
        // The retracer judges the temperatures this solve produced
        // against the trace whose couplings it used.
        converged = converged && retracer_accepts();

        if (converged) {
            break;
        }
    }
    return {.iterations = iterations, .converged = converged};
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
        if (converged) {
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
    const FormulaPause pause(tmm.formulas());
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
    const FormulaPause pause(tmm.formulas());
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
        _resolved.reuse_factors) {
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
        Td_solver.setZero();
        if (_rhs.isZero(0.0)) {
            // A zero residual is solved by a zero change, and PARDISO's
            // iteration on old factors fails on a zero right-hand side.
            Td_solver = Td;
            return;
        }
    }

    // The network holds -K + 2C/dt, with a positive diagonal.
    discard_drifted_factors(*_network);
    const auto start = Clock::now();
    detail::SolveOutcome outcome = _network->solve(_rhs, Td_solver);
    if (!outcome.succeeded && _resolved.reuse_factors) {
        // A solve on reused factors that fails (PARDISO reports a failed
        // iteration on old factors as error -4 at times) is tried once
        // more on fresh factors of the current matrix.
        _network->discard_factors();
        Td_solver.setZero();
        outcome = _network->solve(_rhs, Td_solver);
    }
    if (!outcome.succeeded) {
        throw std::runtime_error(std::string(name()) + ": solve failed (" +
                                 _network->error_message() + ")");
    }
    record_reuse_solve(outcome.factorized, outcome.iterated);
    if (_resolved.reuse_factors) {
        Td_solver += Td;
    }
    record_linear_solve(start, outcome.factorized);
}

}  // namespace pycanha::solvers::transient
