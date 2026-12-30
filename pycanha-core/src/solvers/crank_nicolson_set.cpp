#include "pycanha-core/solvers/crank_nicolson_set.hpp"

#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "factorizer.hpp"
#include "gpu_factors.hpp"
#include "linearized_network.hpp"
#include "pycanha-core/config.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "pycanha-core/utils/thread_pool.hpp"
#include "pycanha-core/utils/threads.hpp"
#include "shared_radiation.hpp"

namespace pycanha::solvers::detail {

// One case of a CrankNicolsonSet: a CrankNicolson whose network builds its
// matrix only (its radiative part shared with the other cases when they all
// have the same radiative couplings), and whose solve the set drives step by
// step and iteration by iteration.
class SetMember final : public transient::CrankNicolson {
  public:
    explicit SetMember(std::shared_ptr<ThermalMathematicalModel> tmm_shptr)
        : CrankNicolson(std::move(tmm_shptr)) {
        _solves_inexactly = true;
    }

    using Clock = Solver::Clock;

    // The flexible GMRES of one linear solve (Saad's FGMRES, right
    // preconditioning, modified Gram-Schmidt, Givens rotations), its
    // preconditioner applied by the set to all cases at once.
    struct KrylovSpace {
        // v_0 .. v_m, the orthonormal basis.
        Eigen::MatrixXd basis;
        // z_j = M^-1 v_j: the solution is a combination of them.
        Eigen::MatrixXd directions;
        // The Hessenberg matrix, reduced to upper triangular by the rotations.
        Eigen::MatrixXd hessenberg;
        Eigen::VectorXd cosines;
        Eigen::VectorXd sines;
        // beta e_1 rotated: |g(j + 1)| is the residual after step j.
        Eigen::VectorXd rotated;
        Eigen::VectorXd product;
        Eigen::VectorXd direction;
        double target = 0.0;
        int steps = 0;
        bool done = true;
        bool converged = true;
        // False when the residual is not: the change is then NaN.
        bool finite = true;

        void allocate(Index size, int max_steps) {
            basis.resize(size, max_steps + 1);
            directions.resize(size, max_steps);
            hessenberg.setZero(max_steps + 1, max_steps);
            cosines.resize(max_steps);
            sines.resize(max_steps);
            rotated.resize(max_steps + 1);
            product.resize(size);
            direction.resize(size);
        }

        // Starts the solve for the residual r, to a residual of
        // relative_tolerance |r|.
        void start(const Eigen::VectorXd& residual, double relative_tolerance) {
            const double beta = residual.norm();
            steps = 0;
            rotated.setZero();
            rotated(0) = beta;
            target = relative_tolerance * beta;
            finite = std::isfinite(beta);
            done = !finite || beta == 0.0;
            converged = beta == 0.0;
            if (!done) {
                basis.col(0) = residual / beta;
            }
        }

        // Step `j` once directions.col(j) holds M^-1 v_j and product the
        // matrix times it.
        void step(int j) {
            for (int k = 0; k <= j; ++k) {
                const double h = product.dot(basis.col(k));
                hessenberg(k, j) = h;
                product -= h * basis.col(k);
            }
            const double next = product.norm();
            hessenberg(j + 1, j) = next;
            if (next > 0.0) {
                basis.col(j + 1) = product / next;
            }
            for (int k = 0; k < j; ++k) {
                const double upper = hessenberg(k, j);
                const double lower = hessenberg(k + 1, j);
                hessenberg(k, j) = (cosines(k) * upper) + (sines(k) * lower);
                hessenberg(k + 1, j) =
                    (-sines(k) * upper) + (cosines(k) * lower);
            }
            const double radius = std::hypot(hessenberg(j, j), next);
            cosines(j) = radius > 0.0 ? hessenberg(j, j) / radius : 1.0;
            sines(j) = radius > 0.0 ? next / radius : 0.0;
            hessenberg(j, j) = radius;
            hessenberg(j + 1, j) = 0.0;
            rotated(j + 1) = -sines(j) * rotated(j);
            rotated(j) = cosines(j) * rotated(j);
            steps = j + 1;
            // A zero `next` is the exact solution in the space built so far.
            finite = std::isfinite(next);
            converged = std::abs(rotated(j + 1)) <= target || next == 0.0;
            done = converged || !finite;
        }

        // The solution of the steps taken: Z y, with H y = g.
        void solution(Eigen::VectorXd& change) const {
            if (!finite) {
                change.setConstant(basis.rows(), std::nan(""));
                return;
            }
            change.setZero(basis.rows());
            if (steps == 0) {
                return;
            }
            const Eigen::VectorXd y = hessenberg.topLeftCorner(steps, steps)
                                          .triangularView<Eigen::Upper>()
                                          .solve(rotated.head(steps));
            change.noalias() = directions.leftCols(steps) * y;
        }
    };

    KrylovSpace krylov;

    // Before initialize(): the radiative part the case's network takes from
    // the set (null: its own).
    void share_radiation(const SharedRadiation* radiation) noexcept {
        _radiation = radiation;
    }
    // The network's radiative part is the set's.
    [[nodiscard]] bool shares_radiation() const noexcept {
        return _network && _network->shared_radiation() != nullptr;
    }

    [[nodiscard]] const ResolvedSettings& resolved() const noexcept {
        return _resolved;
    }
    [[nodiscard]] ThermalMathematicalModel& model() const noexcept {
        return tmm;
    }
    [[nodiscard]] Index diffusive_nodes() const noexcept { return nd; }
    [[nodiscard]] int time_steps() const noexcept { return num_time_steps; }
    [[nodiscard]] double current_step() const noexcept { return _step; }
    [[nodiscard]] bool symmetric() const noexcept { return _symmetric; }
    [[nodiscard]] bool step_done() const noexcept { return _step_done; }
    // The step just solved ends at an output time.
    [[nodiscard]] bool at_output() const noexcept { return output_due(); }
    // 4 sigma T^3 of the last linearisation.
    [[nodiscard]] const Eigen::VectorXd& cubes() const noexcept {
        return _t3_domain;
    }

    // The arguments the next linearisation takes, computed as
    // build_conductance_matrix() computes them: t3 = 4 sigma Td^3, t = Td.
    void radiation_arguments(Eigen::VectorXd& t3, Eigen::VectorXd& t) const {
        const double sigma = tnw.stefan_boltzmann();
        t3 = (4.0 * sigma) * Td.array().cube();
        t = Td;
    }
    // The shared radiative product at those arguments, computed by the set.
    void offer_radiation_product(const Eigen::VectorXd& t3,
                                 const Eigen::VectorXd& t,
                                 const Eigen::VectorXd& product) {
        _network->offer_radiation_product(t3, t, product);
    }

    // Throws ModelChangedError when the case cannot be solved.
    void check_set_solve() const { check_model_unchanged(); }
    // solve() up to its first step.
    void begin_set_solve() {
        restart_solve();
        _solve_start = Clock::now();
        _running = true;
        begin_solve_report();
        refresh_live_settings();
        _network->apply_live_settings(_resolved);
        _network->begin_solve();
        _formulas = std::make_unique<FormulaExecutionGuard>(*this);
        begin_retracer();
        begin_relaxation();
        start_output();

        callback_transient_time_change();
        callback_solver_loop();
        outputs_first_last();
    }

    // Step `step` up to the linearisation at its start (CrankNicolson's
    // start_step() in two parts, so that the set can compute the shared
    // products of every case in between).
    void begin_set_step(int step) {
        time_iter = step;
        _iteration = 0;
        set_step_length();
        callback_solver_loop();
    }
    // The linearisation at the step's start (no callback: the set runs the
    // cases' linearisations on several threads).
    void linearize_set_step() { begin_step(); }
    // The rest of the step's start: the time moved to its end and the
    // callback there.
    void continue_set_step() {
        advance_time();
        callback_transient_time_change();
        begin_relaxation_loop();
        _previous_change = 0.0;
        _step_iterations = 0;
        _step_converged = false;
        _step_done = false;
    }

    // The next iteration up to its linearisation: its callback.
    void begin_set_iteration() {
        ++_step_iterations;
        solver_iter = _step_iterations - 1;
        _iteration = _step_iterations;
        callback_iteration(_step_iterations);
    }
    // The iteration's linearisation: residual() is then the right-hand side
    // of the change of the temperatures, (A + D) dT = r.
    void linearize_set_iteration() {
        build_conductance_matrix();
        build_heat_flux();
        build_rhs();
        _network->multiply(Td, _a_times_t);
        _rhs -= _a_times_t;
    }

    [[nodiscard]] const Eigen::VectorXd& residual() const noexcept {
        return _rhs;
    }
    // A + D as the last linearisation left it, for the shared factors.
    [[nodiscard]] SparseMatrix matrix() const {
        return _network->full_matrix();
    }
    // Starts the linear solve on the shared factors. What a conductance far
    // below the one in the factors holds is solved for by the last Krylov
    // steps only, with few watts missing: the residual is asked down to that
    // conductance's part.
    void start_krylov(const FactoredConductances& factored) {
        const double weakest = weakest_conductance(factored);
        const double tolerance = _resolved.reuse_tolerance;
        double asked = tolerance;
        _steps_expected = transient::CrankNicolsonSet::refactor_inner_steps;
        if (weakest < reuse_weakening) {
            asked =
                std::min(tolerance,
                         std::max(tolerance * std::max(weakest, smallest_part),
                                  smallest_residual));
            // Each decade takes about as many steps.
            _steps_expected *= std::log(asked) / std::log(tolerance);
        }
        krylov.start(residual(), asked);
    }
    // The Krylov steps the last solve took, for each one it may take on
    // factors that serve its case well.
    [[nodiscard]] double krylov_effort() const {
        return static_cast<double>(krylov.steps) / _steps_expected;
    }
    void keep_factored(FactoredConductances& kept) const {
        keep_conductances(kept);
    }
    // product = (A + D) direction, for the Krylov space; with
    // `shared_product` = K0 (t3 .* direction) computed by the set, the rest.
    void multiply_direction(const Eigen::VectorXd* shared_product) {
        if (shared_product == nullptr) {
            _network->multiply(krylov.direction, krylov.product);
            return;
        }
        _network->multiply_unshared(krylov.direction, krylov.product);
        krylov.product += *shared_product;
    }

    // The iteration's change of the temperatures, solved by the set since
    // `start`.
    void end_set_iteration(const Eigen::VectorXd& change,
                           Clock::time_point start) {
        Td_solver = Td + change;
        record_linear_solve(start, /*factorized=*/false);
        _step_converged = accept_iteration(_previous_change);
        _step_done =
            _step_converged || _step_iterations >= _resolved.max_iterations;
    }

    void end_set_step() {
        finish_step(
            {.iterations = _step_iterations, .converged = _step_converged});
    }

    void end_set_solve() {
        outputs_first_last();
        record_retracer();
        finish_solve_report(_solve_start);
        _running = false;
        _formulas.reset();
        end_retracer();
    }

    // After an exception in the set's solve: the formulas released and the
    // report marked failed.
    void abort_set_solve() noexcept {
        _formulas.reset();
        if (!_running) {
            return;
        }
        _running = false;
        try {
            finish_solve_report(_solve_start, /*failed=*/true);
        } catch (...) {  // NOLINT(bugprone-empty-catch): already unwinding
        }
    }

  protected:
    [[nodiscard]] std::unique_ptr<LinearizedNetwork> build_network(
        const NetworkCouplings& couplings,
        const NetworkOptions& options) const override {
        NetworkOptions matrix_only = options;
        matrix_only.matrix_only = true;
        if (_radiation != nullptr && options.radiation) {
            return make_shared_radiation_network(_resolved, couplings,
                                                 matrix_only, *_radiation);
        }
        return make_network(_resolved, couplings, matrix_only);
    }

  private:
    // The smallest part of reuse_tolerance start_krylov() asks for, and the
    // smallest residual: rounding is not far below it.
    static constexpr double smallest_part = 1.0e-7;
    static constexpr double smallest_residual = 1.0e-12;
    double _steps_expected = transient::CrankNicolsonSet::refactor_inner_steps;

    const SharedRadiation* _radiation = nullptr;
    std::unique_ptr<FormulaExecutionGuard> _formulas;
    Clock::time_point _solve_start;
    double _previous_change = 0.0;
    int _step_iterations = 0;
    bool _step_converged = false;
    bool _step_done = true;
    bool _running = false;
};

}  // namespace pycanha::solvers::detail

namespace pycanha::solvers::transient {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// task(k) for k = 0 .. count - 1 on up to `threads` threads (0: the solver
// threads): the work of the cases between their callbacks, each task on one
// case's own model and solver, so the order does not change the result.
void run_cases(std::size_t count, int threads,
               const std::function<void(std::size_t)>& task) {
    const int workers = threads > 0 ? threads : pycanha::solver_threads();
    if (workers <= 1 || count <= 1) {
        for (std::size_t k = 0; k < count; ++k) {
            task(k);
        }
        return;
    }
    const auto used = static_cast<int>(
        std::min<std::size_t>(count, static_cast<std::size_t>(workers)));
    pycanha::detail::ThreadPool::shared().run(
        count, used,
        [&task](std::size_t k, std::size_t /*worker*/) { task(k); });
}

// Whether cases like `model` get dense shared factors by default: small
// enough, or coupled enough for their size (see
// CrankNicolsonSet::dense_default_max_nodes).
bool dense_suits(const ThermalMathematicalModel& model) {
    const auto nodes =
        static_cast<std::int64_t>(model.nodes().get_num_diff_nodes());
    if (nodes <= CrankNicolsonSet::dense_default_max_nodes) {
        return true;
    }
    if (nodes > CrankNicolsonSet::dense_default_max_coupled_nodes) {
        return false;
    }
    // Couplings between diffusive nodes, conductive plus radiative, each
    // counted at both of its nodes.
    const auto& network = model.network();
    const auto couplings = static_cast<double>(
        network.conductive_matrices().get_num_diff_diff_couplings() +
        network.radiative_matrices().get_num_diff_diff_couplings());
    return 2.0 * couplings / static_cast<double>(nodes) >=
           CrankNicolsonSet::dense_default_min_couplings;
}

}  // namespace

std::string CrankNicolsonSetReport::to_string() const {
    std::string text = "CrankNicolsonSet report";
    const auto line = [&text](std::string_view label,
                              const std::string& value) {
        text += std::format("\n  {:<20}{}", label, value);
    };
    line("factorizations", std::to_string(factorizations));
    line("applications", std::to_string(applications));
    line("right-hand sides", std::to_string(right_hand_sides));
    line("max. Krylov steps", std::to_string(max_inner_steps));
    line("inner failures", std::to_string(inner_failures));
    line("factorization time", std::format("{:.3f} s", factorization_time));
    line("application time", std::format("{:.3f} s", application_time));
    line("solve time", std::format("{:.3f} s", solve_time));
    line("factor memory", format_bytes(factor_bytes));
    line("factors on", factor_device);
    line("GPU factors", gpu ? "yes" : "no");
    line("GPU refusals", std::to_string(gpu_refusals));
    line("shared radiation", shared_radiation ? "yes" : "no");
    if (gpu_radiation) {
        line("GPU products",
             gpu_exact_products ? "FP32 and FP64" : "FP32 (FP64 on the CPU)");
    }
    if (shared_radiation) {
        line("radiation products", std::to_string(radiation_products));
        line("radiation time", std::format("{:.3f} s", radiation_time));
        line("radiation memory", format_bytes(radiation_bytes));
    }
    return text;
}

CrankNicolsonSet::CrankNicolsonSet(
    std::vector<std::shared_ptr<ThermalMathematicalModel>> cases) {
    if (cases.empty()) {
        throw std::invalid_argument("CrankNicolsonSet needs at least one case");
    }
    for (std::size_t index = 0; index < cases.size(); ++index) {
        if (cases[index] == nullptr) {
            throw std::invalid_argument(
                std::format("CrankNicolsonSet: case {} is null", index));
        }
        const auto earlier = std::ranges::find(
            cases.begin(),
            std::next(cases.begin(), static_cast<std::ptrdiff_t>(index)),
            cases[index]);
        if (earlier !=
            std::next(cases.begin(), static_cast<std::ptrdiff_t>(index))) {
            throw std::invalid_argument(std::format(
                "CrankNicolsonSet: cases {} and {} are the same model; each "
                "case needs a model of its own",
                std::distance(cases.begin(), earlier), index));
        }
    }
    _members.reserve(cases.size());
    std::ranges::transform(
        cases, std::back_inserter(_members),
        [](std::shared_ptr<ThermalMathematicalModel>& model) {
            return std::make_unique<detail::SetMember>(std::move(model));
        });
    _settings = member(0).settings();
}

CrankNicolsonSet::~CrankNicolsonSet() = default;

std::size_t CrankNicolsonSet::size() const noexcept { return _members.size(); }

detail::SetMember& CrankNicolsonSet::member(std::size_t index) const {
    if (index >= _members.size()) {
        throw std::out_of_range(std::format("CrankNicolsonSet: case {} of {}",
                                            index, _members.size()));
    }
    return *_members[index];
}

Settings CrankNicolsonSet::settings() const { return _settings; }

void CrankNicolsonSet::set_settings(const Settings& settings) {
    for (auto& case_solver : _members) {
        case_solver->set_settings(settings);
    }
    _settings = member(0).settings();
}

void CrankNicolsonSet::set_simulation_time(double start_time, double end_time,
                                           double time_step,
                                           double output_interval) {
    for (auto& case_solver : _members) {
        case_solver->set_simulation_time(start_time, end_time, time_step,
                                         output_interval);
    }
    _settings = member(0).settings();
}

void CrankNicolsonSet::initialize() {
    deinitialize();
    Settings chosen = _settings;
    // Dense shared factors unless the user chose a storage or a library:
    // their solves with one right-hand side per case are faster with LAPACK.
    if (MKL_ENABLED && !chosen.storage.has_value() &&
        !chosen.backend.has_value() && dense_suits(member(0).model())) {
        chosen.storage = Storage::DENSE;
    }
    for (auto& case_solver : _members) {
        case_solver->set_settings(chosen);
    }
    if (member(0).resolved_settings().iteration_method ==
        IterationMethod::ESATAN) {
        throw std::invalid_argument(
            "CrankNicolsonSet: iteration_method = ESATAN builds no matrix to "
            "share; use DIRECT");
    }
    if (member(0).resolved_settings().time_step_mode ==
        TimeStepMode::ADAPTIVE) {
        throw std::invalid_argument(
            "CrankNicolsonSet: time_step_mode = ADAPTIVE is not available; "
            "the cases step together, in steps of time_step");
    }
    const bool all_cholesky =
        std::ranges::all_of(_members, [](const auto& case_solver) {
            return case_solver->resolved_settings().factorization ==
                   Factorization::CHOLESKY;
        });
    if (!all_cholesky && (!chosen.factorization.has_value() ||
                          *chosen.factorization == Factorization::AUTO)) {
        chosen.factorization = Factorization::LU;
        for (auto& case_solver : _members) {
            case_solver->set_settings(chosen);
        }
    }
    share_radiation_if_equal();
    for (auto& case_solver : _members) {
        case_solver->initialize();
    }
    check_same_nodes();

    const auto& first = member(0);
    if (std::ranges::any_of(_members, [&first](const auto& case_solver) {
            return case_solver->symmetric() != first.symmetric();
        })) {
        throw std::invalid_argument(
            "CrankNicolsonSet: the cases resolve to different factorizations "
            "(LU and Cholesky); set factorization = LU");
    }
    _factors.reset();
    if (_use_gpu) {
        std::string why;
        _factors = detail::make_gpu_shared_factors(
            first.diffusive_nodes(), first.symmetric(), _gpu_device, why);
        if (!_factors) {
            SPDLOG_LOGGER_WARN(get_logger(),
                               "CrankNicolsonSet: no GPU for the shared "
                               "factors ({}); they stay on the CPU",
                               why);
        }
    }
    const bool gpu = _factors != nullptr;
    if (!gpu) {
        _factors = detail::make_shared_factors(
            first.resolved(), first.symmetric(), first.diffusive_nodes());
    }
    for (const auto& case_solver : _members) {
        case_solver->krylov.allocate(case_solver->diffusive_nodes(),
                                     max_inner_steps);
    }
    _gpu_radiation.reset();
    if (gpu && _radiation) {
        std::string why;
        _gpu_radiation =
            detail::make_gpu_radiation(*_factors, _radiation->laplacian(), why);
        if (!_gpu_radiation) {
            SPDLOG_LOGGER_WARN(get_logger(),
                               "CrankNicolsonSet: the shared radiative "
                               "products stay on the CPU ({})",
                               why);
        }
    }
    _report = CrankNicolsonSetReport{};
    _report.factor_bytes = _factors->bytes();
    _report.gpu = gpu;
    _report.factor_device = _factors->device();
    _gpu_factors = gpu;
    set_gpu_radiation_report();
    _report.shared_radiation = _radiation != nullptr;
    _report.radiation_bytes = _radiation ? _radiation->bytes() : 0;
    SPDLOG_LOGGER_INFO(
        get_logger(), "CrankNicolsonSet initializing: {} cases, shared {}{}",
        _members.size(), detail::describe(first.resolved(), first.symmetric()),
        _radiation ? ", shared radiative couplings" : "");
    _initialized = true;
}

// A formula may change a radiative coupling at any time: such a case keeps
// its own.
namespace {
// Whether two models have the same node at internal index `idx`. Equal
// submodels may have other ids in another model, so they compare by name.
[[nodiscard]] bool same_node(const Nodes& nodes, const Nodes& reference,
                             Index idx) {
    const auto node = nodes.get_node_num_sm_from_idx(idx);
    const auto expected = reference.get_node_num_sm_from_idx(idx);
    if (!node.has_value() || !expected.has_value()) {
        return false;
    }
    if (node->second == ROOT_SUBMODEL && expected->second == ROOT_SUBMODEL) {
        return node->first == expected->first;
    }
    return nodes.node_label_from_idx(idx) == reference.node_label_from_idx(idx);
}

[[nodiscard]] bool formulas_set_radiation(ThermalMathematicalModel& model) {
    return std::ranges::any_of(
        model.formulas().formulas(), [](const auto& formula) {
            return formula->entity().type() == EntityType::gr;
        });
}
}  // namespace

void CrankNicolsonSet::share_radiation_if_equal() {
    _radiation.reset();
    for (auto& case_solver : _members) {
        case_solver->share_radiation(nullptr);
    }
    for (auto& case_solver : _members) {
        auto& network = case_solver->model().network();
        network.synchronize_structure();
        auto& radiative = network.radiative_matrices();
        radiative.compress();
        if (radiative.sparse_dd().nonZeros() +
                    radiative.sparse_db().nonZeros() ==
                0 ||
            formulas_set_radiation(case_solver->model())) {
            return;
        }
    }
    const auto& first = member(0).model().network().radiative_matrices();
    auto shared = std::make_unique<detail::SharedRadiation>(first.sparse_dd(),
                                                            first.sparse_db());
    for (std::size_t index = 1; index < _members.size(); ++index) {
        const auto& radiative =
            member(index).model().network().radiative_matrices();
        if (!shared->matches(radiative.sparse_dd(), radiative.sparse_db())) {
            return;
        }
    }
    _radiation = std::move(shared);
    for (auto& case_solver : _members) {
        case_solver->share_radiation(_radiation.get());
    }
}

void CrankNicolsonSet::set_gpu_radiation_report() noexcept {
    _report.gpu_radiation = _gpu_radiation != nullptr;
    _report.gpu_exact_products = _gpu_radiation && _gpu_radiation->exact();
}

void CrankNicolsonSet::check_shared_radiation(bool with_callbacks_only) const {
    if (!_radiation) {
        return;
    }
    // Written by several threads at once, so no vector<bool>.
    std::vector<char> changed(_members.size(), 0);
    run_cases(changed.size(), threads(), [&](std::size_t index) {
        if (with_callbacks_only && !member(index).model().runs_callbacks()) {
            return;
        }
        const auto& radiative =
            member(index).model().network().radiative_matrices();
        const bool same =
            _radiation->matches(radiative.sparse_dd(), radiative.sparse_db());
        changed[index] = same ? 0 : 1;
    });
    const auto first = std::ranges::find(changed, char{1});
    if (first != changed.end()) {
        throw std::runtime_error(std::format(
            "CrankNicolsonSet: the radiative couplings of case {} changed "
            "during the run; the cases share them, so they must stay as "
            "they were at initialize() (run that case alone)",
            std::distance(changed.begin(), first)));
    }
}

void CrankNicolsonSet::offer_radiation_products(
    const std::vector<std::size_t>& cases) {
    if (!_radiation) {
        return;
    }
    const Index rows = member(0).diffusive_nodes();
    const auto count = static_cast<Index>(cases.size());
    Eigen::MatrixXd cubes(rows, count);
    Eigen::MatrixXd temperatures(rows, count);
    Eigen::VectorXd t3;
    Eigen::VectorXd t;
    for (Index col = 0; col < count; ++col) {
        member(cases[to_sizet(col)]).radiation_arguments(t3, t);
        cubes.col(col) = t3;
        temperatures.col(col) = t;
    }
    Eigen::MatrixXd products;
    const auto start = Clock::now();
    if (_gpu_radiation && _gpu_radiation->exact()) {
        _gpu_radiation->multiply_exact(cubes, temperatures, products);
    } else {
        _radiation->multiply(cubes, temperatures, products,
                             member(0).resolved().threads);
    }
    _report.radiation_time += seconds_since(start);
    ++_report.radiation_products;
    for (Index col = 0; col < count; ++col) {
        member(cases[to_sizet(col)])
            .offer_radiation_product(cubes.col(col), temperatures.col(col),
                                     products.col(col));
    }
}

void CrankNicolsonSet::check_same_nodes() const {
    const auto& first = member(0);
    const auto& reference = first.model().nodes();
    const Index count = reference.num_nodes();
    for (std::size_t index = 1; index < _members.size(); ++index) {
        const auto& other = member(index);
        const auto& nodes = other.model().nodes();
        if (nodes.num_nodes() != count ||
            other.diffusive_nodes() != first.diffusive_nodes()) {
            throw std::invalid_argument(std::format(
                "CrankNicolsonSet: case {} has {} nodes ({} diffusive), case 0 "
                "{} ({}); the cases need the same nodes",
                index, nodes.num_nodes(), other.diffusive_nodes(), count,
                first.diffusive_nodes()));
        }
        for (Index idx = 0; idx < count; ++idx) {
            if (!same_node(nodes, reference, idx)) {
                throw std::invalid_argument(std::format(
                    "CrankNicolsonSet: case {} has node {} where case 0 has "
                    "node {} (position {}); the cases need the same nodes in "
                    "the same order",
                    index, nodes.node_label_from_idx(idx),
                    reference.node_label_from_idx(idx), idx));
            }
        }
    }
}

void CrankNicolsonSet::deinitialize() {
    for (auto& case_solver : _members) {
        case_solver->deinitialize();
    }
    _gpu_radiation.reset();
    _factors.reset();
    _radiation.reset();
    for (auto& case_solver : _members) {
        case_solver->share_radiation(nullptr);
    }
    _initialized = false;
    _converged = false;
}

void CrankNicolsonSet::use_gpu(bool enabled, std::int32_t device) {
    _use_gpu = enabled;
    _gpu_device = device;
}

bool CrankNicolsonSet::is_initialized() const noexcept {
    return _initialized &&
           std::ranges::all_of(_members, [](const auto& case_solver) {
               return case_solver->is_initialized();
           });
}

bool CrankNicolsonSet::converged() const noexcept { return _converged; }

const SolverReport& CrankNicolsonSet::report(std::size_t index) const {
    return member(index).report();
}

const CrankNicolsonSetReport& CrankNicolsonSet::set_report() const noexcept {
    return _report;
}

ResolvedSettings CrankNicolsonSet::resolved_settings() const {
    return member(0).resolved_settings();
}

DataModel& CrankNicolsonSet::output_model(std::size_t index) {
    return member(index).output_model();
}

const DataModel& CrankNicolsonSet::output_model(std::size_t index) const {
    return member(index).output_model();
}

std::shared_ptr<DataModel> CrankNicolsonSet::output_model_ptr(
    std::size_t index) const {
    return member(index).output_model_ptr();
}

void CrankNicolsonSet::solve() {
    if (!_initialized) {
        throw std::invalid_argument(
            "CrankNicolsonSet has not been initialized. Call initialize() "
            "before solve().");
    }
    const auto start = Clock::now();
    const std::int64_t factor_bytes = _report.factor_bytes;
    const std::string factor_device = _report.factor_device;
    _report = CrankNicolsonSetReport{};
    _report.gpu = _gpu_factors;
    _report.factor_device = factor_device;
    set_gpu_radiation_report();
    _converged = false;
    SPDLOG_LOGGER_INFO(get_logger(), "CrankNicolsonSet solving {} cases...",
                       _members.size());
    try {
        // All of them first: a refused solve() leaves the last results.
        for (const auto& case_solver : _members) {
            case_solver->check_set_solve();
        }
        for (auto& case_solver : _members) {
            case_solver->begin_set_solve();
        }
        _factors->apply_live_settings(member(0).resolved());
        _refactor = true;
        _refactor_at = 0;
        _factored_step = 0.0;
        run_steps();
        check_shared_radiation(/*with_callbacks_only=*/false);
        for (auto& case_solver : _members) {
            case_solver->end_set_solve();
        }
    } catch (...) {
        for (auto& case_solver : _members) {
            case_solver->abort_set_solve();
        }
        _report.solve_time = seconds_since(start);
        throw;
    }
    _converged = std::ranges::all_of(_members, [](const auto& case_solver) {
        return case_solver->converged();
    });
    _report.factor_bytes = std::max(factor_bytes, _factors->bytes());
    _report.shared_radiation = _radiation != nullptr;
    _report.radiation_bytes = _radiation ? _radiation->bytes() : 0;
    _report.solve_time = seconds_since(start);
}

void CrankNicolsonSet::run_steps() {
    const int steps = member(0).time_steps();
    std::vector<std::size_t> every(_members.size());
    for (std::size_t index = 0; index < every.size(); ++index) {
        every[index] = index;
    }
    for (int step = 0; step < steps; ++step) {
        for (auto& case_solver : _members) {
            case_solver->begin_set_step(step);
        }
        if (step == 0) {
            // The start of every other step was the end of the one before.
            check_shared_radiation(/*with_callbacks_only=*/true);
        }
        offer_radiation_products(every);
        run_cases(every.size(), threads(), [this](std::size_t index) {
            member(index).linearize_set_step();
        });
        for (auto& case_solver : _members) {
            case_solver->continue_set_step();
        }
        // 2C/dt changed: the factors of the last step length are far off.
        if (member(0).current_step() != _factored_step) {
            _refactor = true;
            _refactor_at = 0;
        }
        while (std::ranges::any_of(_members, [](const auto& case_solver) {
            return !case_solver->step_done();
        })) {
            iterate_together();
        }
        // A callback may have written a radiative coupling, and may put it
        // back before the next output: looked at after the last iteration
        // of each step. Every case, when the cases write their outputs and
        // at the end.
        check_shared_radiation(/*with_callbacks_only=*/true);
        const bool output = member(0).at_output();
        for (auto& case_solver : _members) {
            case_solver->end_set_step();
        }
        if (output) {
            check_shared_radiation(/*with_callbacks_only=*/false);
        }
    }
}

int CrankNicolsonSet::threads() const { return member(0).resolved().threads; }

void CrankNicolsonSet::refactorize(std::size_t index) {
    const auto start = Clock::now();
    const auto& source = member(index);
    const auto matrix = source.matrix();
    bool factorized = _factors->factorize(matrix);
    if (!factorized && _gpu_factors) {
        // The FP32 inversion without row exchanges refused this matrix: the
        // CPU's factorization pivots.
        SPDLOG_LOGGER_WARN(get_logger(),
                           "CrankNicolsonSet: {}; the shared factors move to "
                           "the CPU for the rest of the run",
                           _factors->error_message());
        const auto& first = member(0);
        _factors = detail::make_shared_factors(
            first.resolved(), first.symmetric(), first.diffusive_nodes());
        _factors->apply_live_settings(first.resolved());
        _gpu_factors = false;
        _report.gpu = false;
        ++_report.gpu_refusals;
        factorized = _factors->factorize(matrix);
    }
    if (!factorized) {
        throw std::runtime_error(std::format(
            "CrankNicolsonSet: the factorization at the matrix of case {} "
            "failed ({})",
            index, _factors->error_message()));
    }
    source.keep_factored(_factored);
    ++_report.factorizations;
    _report.factorization_time += seconds_since(start);
    _factored_step = source.current_step();
    _refactor = false;
}

// The matrices and residuals of every case whose step has not ended, then
// their linear solves together.
void CrankNicolsonSet::iterate_together() {
    std::vector<std::size_t> active;
    for (std::size_t index = 0; index < _members.size(); ++index) {
        if (!member(index).step_done()) {
            active.push_back(index);
        }
    }
    for (const std::size_t index : active) {
        member(index).begin_set_iteration();
    }
    offer_radiation_products(active);
    run_cases(active.size(), threads(), [this, &active](std::size_t k) {
        member(active[k]).linearize_set_iteration();
    });
    if (_refactor) {
        // The factors of a case that is not finite would spoil the others.
        const auto finite = [this](std::size_t index) {
            return member(index).residual().allFinite();
        };
        auto chosen = std::ranges::find(active, _refactor_at);
        if (chosen == active.end() || !finite(*chosen)) {
            chosen = std::ranges::find_if(active, finite);
        }
        if (chosen != active.end()) {
            refactorize(*chosen);
        }
    }
    const auto start = Clock::now();
    solve_together(active);
    finish_iterations(active, start);
}

// Step j of every Krylov space still open takes one application of the
// shared factors to all their basis vectors v_j at once.
void CrankNicolsonSet::solve_together(const std::vector<std::size_t>& active) {
    run_cases(active.size(), threads(), [this, &active](std::size_t k) {
        member(active[k]).start_krylov(_factored);
    });
    Eigen::MatrixXd vectors;
    Eigen::MatrixXd preconditioned;
    std::vector<std::size_t> live = active;
    for (int j = 0; j < max_inner_steps; ++j) {
        std::erase_if(live, [this](std::size_t index) {
            return member(index).krylov.done;
        });
        if (live.empty()) {
            break;
        }
        vectors.resize(member(0).diffusive_nodes(),
                       static_cast<Index>(live.size()));
        for (std::size_t col = 0; col < live.size(); ++col) {
            vectors.col(static_cast<Index>(col)) =
                member(live[col]).krylov.basis.col(j);
        }
        const auto apply_start = Clock::now();
        _factors->solve(vectors, preconditioned);
        _report.application_time += seconds_since(apply_start);
        ++_report.applications;
        _report.right_hand_sides += static_cast<std::int64_t>(live.size());
        multiply_directions(live, j, preconditioned);
    }
}

// Each Krylov space's new direction z_j (column `col` of `preconditioned`)
// and the product (A + D) z_j, the shared radiative part of every case
// computed together.
void CrankNicolsonSet::multiply_directions(
    const std::vector<std::size_t>& live, int j,
    const Eigen::MatrixXd& preconditioned) {
    const auto count = static_cast<Index>(live.size());
    for (Index col = 0; col < count; ++col) {
        auto& space = member(live[to_sizet(col)]).krylov;
        space.direction = preconditioned.col(col);
        space.directions.col(j) = space.direction;
    }
    Eigen::MatrixXd shared;
    if (_radiation) {
        Eigen::MatrixXd cubes(preconditioned.rows(), count);
        for (Index col = 0; col < count; ++col) {
            cubes.col(col) = member(live[to_sizet(col)]).cubes();
        }
        const auto start = Clock::now();
        if (_gpu_radiation) {
            _gpu_radiation->multiply(cubes, preconditioned, shared);
        } else {
            _radiation->multiply(cubes, preconditioned, shared,
                                 member(0).resolved().threads);
        }
        _report.radiation_time += seconds_since(start);
        ++_report.radiation_products;
    }
    run_cases(live.size(), threads(), [&](std::size_t k) {
        auto& case_solver = member(live[k]);
        if (_radiation && case_solver.shares_radiation()) {
            const Eigen::VectorXd column = shared.col(static_cast<Index>(k));
            case_solver.multiply_direction(&column);
        } else {
            case_solver.multiply_direction(nullptr);
        }
        case_solver.krylov.step(j);
    });
}

// A solve that needed many Krylov steps, or did not reach its residual,
// renews the factors at its case's matrix before the next iteration.
void CrankNicolsonSet::finish_iterations(
    const std::vector<std::size_t>& active,
    std::chrono::steady_clock::time_point start) {
    std::size_t slowest = active.front();
    int most_steps = 0;
    double most_effort = -1.0;
    bool failed = false;
    for (const std::size_t index : active) {
        const auto& space = member(index).krylov;
        if (!space.converged && space.finite) {
            failed = true;
            ++_report.inner_failures;
        }
        most_steps = std::max(most_steps, space.steps);
        if (member(index).krylov_effort() > most_effort) {
            most_effort = member(index).krylov_effort();
            slowest = index;
        }
    }
    run_cases(active.size(), threads(), [this, &active, start](std::size_t k) {
        auto& case_solver = member(active[k]);
        Eigen::VectorXd change;
        case_solver.krylov.solution(change);
        case_solver.end_set_iteration(change, start);
    });
    _report.max_inner_steps = std::max(_report.max_inner_steps, most_steps);
    if (failed || most_effort > 1.0) {
        _refactor = true;
        _refactor_at = slowest;
    }
}

}  // namespace pycanha::solvers::transient
