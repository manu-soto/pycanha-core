#pragma once

#include <Eigen/Core>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/solver.hpp"

namespace pycanha {
class DataModel;
class ThermalMathematicalModel;
}  // namespace pycanha

namespace pycanha::solvers::detail {
class GpuRadiation;
class SetMember;
class SharedFactors;
class SharedRadiation;
}  // namespace pycanha::solvers::detail

namespace pycanha::solvers::transient {

/// What the last solve() of a CrankNicolsonSet did with its shared factors.
struct CrankNicolsonSetReport {
    /// Factorizations of the shared matrix.
    int factorizations = 0;
    /// Times the factors were applied: each takes the right-hand sides of
    /// every case still iterating at once.
    std::int64_t applications = 0;
    /// Right-hand sides those applications solved, all cases together.
    std::int64_t right_hand_sides = 0;
    /// Linear solves (one per case and iteration) whose Krylov iteration
    /// ended at max_inner_steps above the relative residual.
    std::int64_t inner_failures = 0;
    /// Most Krylov steps one linear solve took.
    int max_inner_steps = 0;
    double factorization_time = 0.0;  ///< [s]
    double application_time = 0.0;    ///< [s]
    double solve_time = 0.0;          ///< [s] the whole solve()
    /// Memory of the shared factors [bytes].
    std::int64_t factor_bytes = 0;
    /// The shared factors are on a GPU (see CrankNicolsonSet::use_gpu()).
    bool gpu = false;
    /// Where the shared factors were at initialize(): "CPU" or a GPU's name.
    std::string factor_device;
    /// Factorizations the GPU refused (the factors then moved to the CPU).
    int gpu_refusals = 0;
    /// The shared radiative products are computed on that GPU: the Krylov
    /// directions' in FP32 and, with gpu_exact_products, the linearisations'
    /// in FP64 (otherwise those on the CPU).
    bool gpu_radiation = false;
    bool gpu_exact_products = false;
    /// The cases share their radiative couplings (see CrankNicolsonSet).
    bool shared_radiation = false;
    /// Products of the shared radiative matrix, each for every case at once,
    /// their time [s] and the matrix's memory [bytes].
    std::int64_t radiation_products = 0;
    double radiation_time = 0.0;
    std::int64_t radiation_bytes = 0;

    /// One line per figure.
    [[nodiscard]] std::string to_string() const;
};

/// Several Crank-Nicolson transients of models with the same nodes, stepped
/// together and solved on one factorization.
/**
 * Each case is a model of its own with everything a CrankNicolson run of it
 * reads: temperatures, capacities, loads, coupling values, formulas,
 * callbacks, and its output model in its own thermal data. Each iterates as
 * CrankNicolson does (the same step, the same balance of the nodes without
 * capacity, the same end steps, callbacks and outputs, see CrankNicolson),
 * with one difference: the linear solve of each iteration. A case's
 * linearised matrix is solved for the change of its temperatures by
 * flexible GMRES, preconditioned with factors that all cases share. The
 * Krylov steps of the cases run together, so the factors are applied to the
 * right-hand sides of every case still iterating at once (one multiple
 * right-hand-side solve). They are in FP32 when the library can (PARDISO,
 * LAPACK or a GPU) and the matrix allows it: GMRES corrects them in FP64.
 * A solve stops at a relative residual of
 * reuse_tolerance, as an iteration on earlier factors does with
 * reuse_factors, and lower for a case with a conductive or one-way coupling,
 * or a heat capacity, below half of what the factors hold; a step is accepted
 * when an iteration changes no temperature by more than the tolerance.
 *
 * The factors are computed from the matrix of one case: the first case at
 * the start of the run and whenever the step length changes, otherwise the
 * case whose solve needed the most Krylov steps once a solve needed more
 * than refactor_inner_steps of them or did not reach its residual in
 * max_inner_steps. Cases close to each other share them for many steps;
 * cases far apart cost more Krylov steps or factorizations, never accuracy.
 *
 * All cases take one Settings and step together: the same start_time,
 * end_time, time_step and output_interval. The storage, backend and
 * factorization of the Settings are those of the shared factors, DENSE
 * (LAPACK) by default in builds with MKL for cases of up to a few thousand
 * diffusive nodes (see settings()); each case keeps its matrix in sparse
 * storage. The cases must have the same node
 * numbers in the same order, with the same diffusive and boundary nodes;
 * their couplings may differ. Not available: iteration_method = ESATAN,
 * which builds no matrix, time_step_mode = ADAPTIVE, since the cases step
 * together, and a retracer.
 *
 * When every case has the same radiative couplings, bit for bit, and no
 * formula sets one, the cases share them: the radiative part of the
 * linearised matrix, K0 diag(4 sigma T^3), is kept once, never assembled per
 * case, and its products with the vectors of all cases are one sparse x dense
 * product (on several threads with threads > 1). Each case still assembles
 * its conductive part, which formulas and callbacks may change. A callback
 * that changes a shared radiative coupling is found at the end of the step
 * where it does, also when it puts the coupling back before the next
 * output, and the run then throws std::runtime_error.
 *
 * The callbacks of the cases run case by case, in the order of the cases, at
 * each point where CrankNicolson runs them. The work of the cases between
 * callbacks (their linearisations and Krylov steps) runs on the solver's
 * threads (the threads setting), each case on its own model, so the results
 * do not depend on the thread count.
 */
class CrankNicolsonSet {
  public:
    /// Throws std::invalid_argument for an empty list, a null model or a
    /// model given twice.
    explicit CrankNicolsonSet(
        std::vector<std::shared_ptr<ThermalMathematicalModel>> cases);
    ~CrankNicolsonSet();

    CrankNicolsonSet(const CrankNicolsonSet&) = delete;
    CrankNicolsonSet& operator=(const CrankNicolsonSet&) = delete;
    CrankNicolsonSet(CrankNicolsonSet&&) = delete;
    CrankNicolsonSet& operator=(CrankNicolsonSet&&) = delete;

    /// Number of cases.
    [[nodiscard]] std::size_t size() const noexcept;

    /// The cases for which initialize() gives the shared factors dense
    /// storage when neither storage nor backend is set (see settings()): at
    /// most dense_default_max_nodes diffusive nodes, or at most
    /// dense_default_max_coupled_nodes with dense_default_min_couplings
    /// couplings per node or more (conductive plus radiative couplings
    /// between diffusive nodes, each counted at both of its nodes).
    static constexpr std::int64_t dense_default_max_nodes = 4000;
    static constexpr std::int64_t dense_default_max_coupled_nodes = 10000;
    static constexpr double dense_default_min_couplings = 100.0;

    /// The settings of every case (solver_type CRANK_NICOLSON). When the
    /// cases do not all resolve to the Cholesky form and factorization is
    /// not set, initialize() gives them factorization = LU: one shared
    /// factorization serves them all. When neither storage nor backend is
    /// set, it gives them storage = DENSE in builds with MKL for cases of
    /// the size dense_default_max_nodes and its companions allow: the dense
    /// factors solve the Krylov steps of all cases at once as one product
    /// with several right-hand sides, which LAPACK does several times faster
    /// than PARDISO. In 100-step sets of 13 cases on one PC, dense took
    /// 9.3 s against 52 s for sparse on a synthetic radiative network of
    /// 2 500 nodes and 240 couplings per node, 5.2 s against 31.5 s on one of
    /// 5 000 nodes and 100 couplings per node, 3.9 s against 5.3 s on the
    /// benchmark lattice of 2 744 nodes (16 couplings per node), and 11.7 s
    /// against 8.2 s on the lattice of 8 000.
    [[nodiscard]] Settings settings() const;
    /// Throws as CrankNicolson::set_settings() does for any case.
    void set_settings(const Settings& settings);
    /// See CrankNicolson::set_simulation_time().
    void set_simulation_time(double start_time, double end_time,
                             double time_step, double output_interval);

    /// Initializes every case and creates the shared factors. Throws
    /// std::invalid_argument when the cases differ in their nodes, for
    /// iteration_method = ESATAN and for settings a case refuses.
    void initialize();
    /// Runs every case from start_time to end_time.
    void solve();
    void deinitialize();

    /// Keeps the shared factors on a GPU from the next initialize(): the
    /// matrix in FP32, inverted in place by blocked Gauss-Jordan elimination
    /// without row exchanges, the inverse applied to the right-hand sides of
    /// all cases at once (Vulkan compute; storage and backend then apply to
    /// nothing). `device` is a position in
    /// pycanha::radiative::enumerate_devices(), or -1 for the best hardware
    /// device. Without a usable device the factors stay on the CPU, with a
    /// WARN. A factorization the GPU refuses (with every column divided by
    /// its diagonal entry, a pivot below 1e-6: the matrix needs row
    /// exchanges) is done on the CPU instead, with a WARN, for the rest of
    /// the run.
    void use_gpu(bool enabled, std::int32_t device = -1);

    [[nodiscard]] bool is_initialized() const noexcept;
    /// The last solve() converged in every step of every case.
    [[nodiscard]] bool converged() const noexcept;

    /// What the last solve() did for case `index`: its iterations, steps,
    /// non-converged steps, linear solves (one per iteration) and warnings;
    /// the factorizations are in set_report().
    [[nodiscard]] const SolverReport& report(std::size_t index) const;
    [[nodiscard]] const CrankNicolsonSetReport& set_report() const noexcept;
    /// The effective settings of the first case, as initialize() gave them
    /// (storage, backend and factorization are those of the shared
    /// factors); before it, those of the settings as set.
    [[nodiscard]] ResolvedSettings resolved_settings() const;

    /// The output model of case `index`, in its own thermal data.
    [[nodiscard]] DataModel& output_model(std::size_t index);
    [[nodiscard]] const DataModel& output_model(std::size_t index) const;
    /// The same as a pointer; see CrankNicolson::output_model_ptr().
    [[nodiscard]] std::shared_ptr<DataModel> output_model_ptr(
        std::size_t index) const;

    /// Krylov steps at most in one linear solve.
    static constexpr int max_inner_steps = 20;
    /// A solve that takes more Krylov steps than this renews the factors at
    /// the matrix of its case before the next iteration. One asked for a
    /// lower residual than reuse_tolerance may take more, in the same
    /// proportion as its decades.
    static constexpr int refactor_inner_steps = 8;

  private:
    [[nodiscard]] detail::SetMember& member(std::size_t index) const;
    void check_same_nodes() const;
    void run_steps();
    // One iteration of every case whose step has not ended.
    void iterate_together();
    // The Krylov steps of the linear solves of `active`, together.
    void solve_together(const std::vector<std::size_t>& active);
    // The changes of `active` to their cases, and whether to refactorize.
    void finish_iterations(const std::vector<std::size_t>& active,
                           std::chrono::steady_clock::time_point start);
    // The new Krylov directions of `live` (columns of `preconditioned`) and
    // their products with each case's matrix.
    void multiply_directions(const std::vector<std::size_t>& live, int j,
                             const Eigen::MatrixXd& preconditioned);
    void refactorize(std::size_t index);
    // The threads setting of the cases (0: the solver threads).
    [[nodiscard]] int threads() const;
    // Shares the radiative couplings when every case has the same ones and
    // no formula sets them.
    void share_radiation_if_equal();
    // The shared radiative products K0 (t3 .* T) of `cases` at their next
    // linearisation, offered to their networks.
    void offer_radiation_products(const std::vector<std::size_t>& cases);
    // Throws when the radiative couplings of a case, or of a case with
    // callbacks, left the shared ones.
    void check_shared_radiation(bool with_callbacks_only) const;
    // The report's account of where the shared radiative products run.
    void set_gpu_radiation_report() noexcept;

    std::vector<std::unique_ptr<detail::SetMember>> _members;
    // As set; the cases take them with factorization = LU when they do not
    // all resolve to Cholesky.
    Settings _settings;
    std::unique_ptr<detail::SharedFactors> _factors;
    // What held the nodes of the case they were computed from.
    detail::FactoredConductances _factored;
    // The radiative part of every case, when they share it; null otherwise.
    std::unique_ptr<detail::SharedRadiation> _radiation;
    // Its products on the GPU of the shared factors, when they are there.
    std::unique_ptr<detail::GpuRadiation> _gpu_radiation;
    CrankNicolsonSetReport _report;
    bool _initialized = false;
    bool _converged = false;
    bool _use_gpu = false;
    std::int32_t _gpu_device = -1;
    // The shared factors in use are on the GPU.
    bool _gpu_factors = false;
    // The step length the factors were computed for (0 before any).
    double _factored_step = 0.0;
    // The case whose matrix the next factorization takes, when the last
    // iteration asked for one; size() when none did.
    std::size_t _refactor_at = 0;
    bool _refactor = true;
};

}  // namespace pycanha::solvers::transient
