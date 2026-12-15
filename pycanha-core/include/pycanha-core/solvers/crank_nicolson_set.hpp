#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"

namespace pycanha {
class DataModel;
class ThermalMathematicalModel;
}  // namespace pycanha

namespace pycanha::solvers::detail {
class SetMember;
class SharedFactors;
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
 * right-hand-side solve). A solve stops at a relative residual of
 * reuse_tolerance, as an iteration on earlier factors does with
 * reuse_factors; a step is accepted when an iteration changes no
 * temperature by more than the tolerance.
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
 * factorization of the Settings are those of the shared factors (DENSE
 * LAPACK suits a set of radiative models of a few thousand nodes); each case
 * keeps its matrix in sparse storage. The cases must have the same node
 * numbers in the same order, with the same diffusive and boundary nodes;
 * their couplings may differ. Not available: iteration_method = ESATAN,
 * which builds no matrix, and a retracer.
 *
 * The callbacks of the cases run case by case, in the order of the cases, at
 * each point where CrankNicolson runs them.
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

    /// The settings of every case (solver_type CRANK_NICOLSON). When the
    /// cases do not all resolve to the Cholesky form and factorization is
    /// not set, initialize() gives them factorization = LU: one shared
    /// factorization serves them all.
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

    [[nodiscard]] bool initialized() const noexcept;
    /// The last solve() converged in every step of every case.
    [[nodiscard]] bool converged() const noexcept;

    /// What the last solve() did for case `index`: its iterations, steps,
    /// non-converged steps, linear solves (one per iteration) and warnings;
    /// the factorizations are in set_report().
    [[nodiscard]] const SolverReport& report(std::size_t index) const;
    [[nodiscard]] const CrankNicolsonSetReport& set_report() const noexcept;

    /// The output model of case `index`, in its own thermal data.
    [[nodiscard]] DataModel& output_model(std::size_t index);
    [[nodiscard]] const DataModel& output_model(std::size_t index) const;

    /// Krylov steps at most in one linear solve.
    static constexpr int max_inner_steps = 20;
    /// A solve that takes more Krylov steps than this renews the factors at
    /// the matrix of its case before the next iteration.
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
    void refactorize(std::size_t index);

    std::vector<std::unique_ptr<detail::SetMember>> _members;
    // As set; the cases take them with factorization = LU when they do not
    // all resolve to Cholesky.
    Settings _settings;
    std::unique_ptr<detail::SharedFactors> _factors;
    CrankNicolsonSetReport _report;
    bool _initialized = false;
    bool _converged = false;
    // The step length the factors were computed for (0 before any).
    double _factored_step = 0.0;
    // The case whose matrix the next factorization takes, when the last
    // iteration asked for one; size() when none did.
    std::size_t _refactor_at = 0;
    bool _refactor = true;
};

}  // namespace pycanha::solvers::transient
