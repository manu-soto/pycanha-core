#include "factorizer.hpp"

#include <Eigen/OrderingMethods>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/utils/threads.hpp"

#if PYCANHA_USE_MKL
#include "pardiso.hpp"
#endif
#if PYCANHA_USE_ACCELERATE
#include "accelerate.hpp"
#endif

namespace pycanha::solvers::detail {

namespace {

using SparseMatrix = Factorizer::SparseMatrix;
using ColumnMajorMatrix = Eigen::SparseMatrix<double>;
using StorageIndex = ColumnMajorMatrix::StorageIndex;

constexpr auto value_bytes =
    static_cast<std::int64_t>(sizeof(double) + sizeof(StorageIndex));
constexpr auto index_bytes = static_cast<std::int64_t>(sizeof(StorageIndex));

// Strictly lower non-zeros of the Cholesky factor of the symmetric pattern of
// matrix + matrix^T, with row and column i moved to new_index[i]: for every
// column k, the rows above it are walked up the elimination tree.
std::int64_t cholesky_off_diagonal(const ColumnMajorMatrix& matrix,
                                   std::span<const StorageIndex> new_index) {
    const auto n = to_sizet(matrix.cols());
    // For every permuted column, the permuted rows above it (duplicates are
    // harmless), stored as compressed lists.
    std::vector<std::size_t> starts(n + 1, 0);
    const auto for_each_pair = [&matrix, new_index](auto&& action) {
        for (Index col = 0; col < matrix.outerSize(); ++col) {
            for (ColumnMajorMatrix::InnerIterator it(matrix, col); it; ++it) {
                const auto row = to_sizet(new_index[to_sizet(it.row())]);
                const auto column = to_sizet(new_index[to_sizet(col)]);
                if (row != column) {
                    action(std::min(row, column), std::max(row, column));
                }
            }
        }
    };
    for_each_pair([&starts](std::size_t /*above*/, std::size_t column) {
        ++starts[column + 1];
    });
    for (std::size_t k = 0; k < n; ++k) {
        starts[k + 1] += starts[k];
    }
    std::vector<std::size_t> rows(starts[n]);
    std::vector<std::size_t> fill(starts.begin(), starts.end() - 1);
    for_each_pair([&rows, &fill](std::size_t above, std::size_t column) {
        rows[fill[column]++] = above;
    });

    constexpr auto none = static_cast<std::size_t>(-1);
    std::vector<std::size_t> parent(n, none);
    std::vector<std::size_t> visited(n, none);
    std::int64_t count = 0;
    for (std::size_t k = 0; k < n; ++k) {
        visited[k] = k;
        for (std::size_t entry = starts[k]; entry < starts[k + 1]; ++entry) {
            for (std::size_t node = rows[entry]; visited[node] != k;
                 node = parent[node]) {
                if (parent[node] == none) {
                    parent[node] = k;
                }
                ++count;
                visited[node] = k;
            }
        }
    }
    return count;
}

// Eigen's sparse solvers read column-major matrices. The factorizer keeps a
// column-major copy of the pattern and, for every one of its values, the
// position of the same entry in the row-major matrix, so each factorization
// only gathers the values.
template <typename EigenFactorization, bool Cholesky>
class EigenFactorizer final : public Factorizer {
  public:
    explicit EigenFactorizer(std::string_view name) : _name(name) {}

    void analyze_pattern(const SparseMatrix& matrix) override {
        // Number the row-major values, convert, and read the numbers back.
        SparseMatrix numbered = matrix;
        const std::span<double> numbers(numbered.valuePtr(),
                                        to_sizet(numbered.nonZeros()));
        for (std::size_t k = 0; k < numbers.size(); ++k) {
            numbers[k] = static_cast<double>(k);
        }
        _column_major = numbered;
        const std::span<const double> sources(
            _column_major.valuePtr(), to_sizet(_column_major.nonZeros()));
        _source.resize(sources.size());
        for (std::size_t k = 0; k < sources.size(); ++k) {
            _source[k] = static_cast<std::size_t>(sources[k]);
        }
        _factorization.analyzePattern(_column_major);
        _info = Eigen::Success;
        _factorized = false;
        _off_diagonal = cholesky_off_diagonal(_column_major, new_index());
    }

    void factorize(const SparseMatrix& matrix) override {
        const std::span<const double> values(matrix.valuePtr(),
                                             to_sizet(matrix.nonZeros()));
        const std::span<double> gathered(_column_major.valuePtr(),
                                         to_sizet(_column_major.nonZeros()));
        for (std::size_t k = 0; k < gathered.size(); ++k) {
            gathered[k] = values[_source[k]];
        }
        _factorization.factorize(_column_major);
        _info = _factorization.info();
        _factorized = _info == Eigen::Success;
    }

    void solve(const SparseMatrix& /*matrix*/, Eigen::VectorXd& b,
               Eigen::VectorXd& x) override {
        x = _factorization.solve(b);
        _info = _factorization.info();
    }

    void solve(const SparseMatrix& /*matrix*/, Eigen::MatrixXd& b,
               Eigen::MatrixXd& x) override {
        x = _factorization.solve(b);
        _info = _factorization.info();
    }

    [[nodiscard]] bool succeeded() const noexcept override {
        return _info == Eigen::Success;
    }
    [[nodiscard]] bool zero_pivot() const noexcept override {
        return _info == Eigen::NumericalIssue;
    }
    [[nodiscard]] std::string error_message() const override {
        return std::format("Eigen {} failed (ComputationInfo {})", _name,
                           static_cast<int>(_info));
    }

    // LDLT stores the strictly lower factor, the diagonal and two
    // permutations; its pattern is the symbolic count. LU is predicted with
    // the same count on both triangles until its factorization is known.
    [[nodiscard]] std::int64_t factor_bytes() const noexcept override {
        const std::int64_t n = _column_major.cols();
        if constexpr (Cholesky) {
            return (_off_diagonal * value_bytes) +
                   (n * static_cast<std::int64_t>(sizeof(double))) +
                   (((3 * n) + 1) * index_bytes);
        } else {
            const std::int64_t entries =
                _factorized ? static_cast<std::int64_t>(_factorization.nnzL() +
                                                        _factorization.nnzU())
                            : (2 * _off_diagonal) + n;
            return (entries * value_bytes) + (2 * (n + 1) * index_bytes);
        }
    }
    [[nodiscard]] bool factor_bytes_exact() const noexcept override {
        return Cholesky || _factorized;
    }
    [[nodiscard]] std::int64_t matrix_copy_bytes() const noexcept override {
        return (_column_major.nonZeros() * value_bytes) +
               ((_column_major.outerSize() + 1) * index_bytes) +
               static_cast<std::int64_t>(_source.size() * sizeof(std::size_t));
    }

  private:
    // Where the analysis moves each row and column.
    [[nodiscard]] std::span<const StorageIndex> new_index() const {
        if constexpr (Cholesky) {
            const auto& indices = _factorization.permutationP().indices();
            return {indices.data(), to_sizet(indices.size())};
        } else {
            const auto& indices = _factorization.colsPermutation().indices();
            return {indices.data(), to_sizet(indices.size())};
        }
    }

    std::string_view _name;
    EigenFactorization _factorization;
    ColumnMajorMatrix _column_major;
    std::vector<std::size_t> _source;
    Eigen::ComputationInfo _info = Eigen::Success;
    bool _factorized = false;
    std::int64_t _off_diagonal = 0;
};

using EigenLuColamd = EigenFactorizer<
    Eigen::SparseLU<ColumnMajorMatrix, Eigen::COLAMDOrdering<int>>, false>;
using EigenLuAmd =
    EigenFactorizer<Eigen::SparseLU<ColumnMajorMatrix, Eigen::AMDOrdering<int>>,
                    false>;
using EigenLdlt =
    EigenFactorizer<Eigen::SimplicialLDLT<ColumnMajorMatrix, Eigen::Upper,
                                          Eigen::AMDOrdering<int>>,
                    true>;

std::unique_ptr<Factorizer> make_eigen(const ResolvedSettings& settings,
                                       bool symmetric) {
    if (symmetric) {
        return std::make_unique<EigenLdlt>("SimplicialLDLT");
    }
    if (settings.eigen.ordering == EigenOrdering::AMD) {
        return std::make_unique<EigenLuAmd>("SparseLU (AMD)");
    }
    return std::make_unique<EigenLuColamd>("SparseLU (COLAMD)");
}

constexpr int iparm_ordering = 1;
constexpr int iparm_iterative = 3;
constexpr int iparm_refinement = 7;
constexpr int iparm_two_level = 23;
constexpr int iparm_single = 27;

// The value of iparm entry `index`; 0 when the settings do not decide it.
int entry_value(const std::vector<IparmEntry>& entries, int index) {
    const auto found = std::ranges::find(entries, index, &IparmEntry::index);
    return found == entries.end() ? 0 : found->value;
}

// Factors in FP32; never with PARDISO's own iteration, which corrects
// nothing in FP64.
bool in_single(const std::vector<IparmEntry>& entries) {
    return entry_value(entries, iparm_single) != 0 &&
           entry_value(entries, iparm_iterative) == 0;
}

#if PYCANHA_USE_MKL
std::unique_ptr<Factorizer> make_pardiso(const ResolvedSettings& settings,
                                         bool symmetric) {
    const std::vector<IparmEntry> entries = pardiso_iparm(settings, symmetric);
    const int iterative = entry_value(entries, iparm_iterative);
    auto pardiso = std::make_unique<PardisoSolver>(
        symmetric ? PardisoSolver::MatrixType::SYMMETRIC_POSITIVE_DEFINITE
                  : PardisoSolver::MatrixType::STRUCTURALLY_SYMMETRIC,
        iterative);
    for (const IparmEntry& entry : entries) {
        // Passed to the constructor, and set_single_precision() below.
        if (entry.index == iparm_iterative || entry.index == iparm_single) {
            continue;
        }
        if (entry.index < 0 ||
            std::cmp_greater_equal(entry.index, PardisoSolver::iparm_size)) {
            throw std::invalid_argument(
                std::format("PARDISO iparm index {} is out of range (0 to {})",
                            entry.index, PardisoSolver::iparm_size - 1));
        }
        pardiso->set_iparm(to_sizet(entry.index), entry.value);
    }
    // FGMRES iterates on the factors whenever PARDISO does not (iparm[3]).
    if (settings.reuse_factors && iterative == 0) {
        pardiso->set_factor_reuse(settings.reuse_tolerance);
    }
    if (in_single(entries)) {
        pardiso->set_single_precision();
    }
    pardiso->apply_live_settings(settings);
    return pardiso;
}
#endif

}  // namespace

void Factorizer::factorize_and_solve(const SparseMatrix& matrix,
                                     Eigen::VectorXd& b, Eigen::VectorXd& x) {
    factorize(matrix);
    if (succeeded()) {
        solve(matrix, b, x);
    }
}

std::unique_ptr<Factorizer> make_factorizer(const ResolvedSettings& settings,
                                            bool symmetric) {
    if (settings.backend == Backend::EIGEN) {
        return make_eigen(settings, symmetric);
    }
    if (settings.backend == Backend::ACCELERATE) {
#if PYCANHA_USE_ACCELERATE
        return make_accelerate_factorizer(settings.accelerate.ordering,
                                          symmetric);
#else
        throw std::invalid_argument(
            "backend = ACCELERATE needs a macOS build with Accelerate; use "
            "backend = EIGEN");
#endif
    }
#if PYCANHA_USE_MKL
    return make_pardiso(settings, symmetric);
#else
    throw std::invalid_argument(
        "backend = PARDISO needs a build with MKL; use backend = EIGEN");
#endif
}

namespace {

std::string_view reused_factors(bool reuse, bool single) {
    if (reuse) {
        return single ? ", reusing FP32 factors" : ", reusing factors";
    }
    return single ? ", FP32 factors" : "";
}

std::string describe_factorization(const ResolvedSettings& settings,
                                   bool symmetric) {
    const std::string_view form = symmetric ? "Cholesky" : "LU";
    if (settings.storage == Storage::DENSE) {
        return std::format("{} dense, {}{}", to_string(settings.backend), form,
                           reused_factors(settings.reuse_factors,
                                          iterates_on_single(settings)));
    }
    if (settings.backend == Backend::EIGEN) {
        return std::format(
            "EIGEN {}, {}",
            symmetric ? "AMD" : to_string(settings.eigen.ordering), form);
    }
    if (settings.backend == Backend::ACCELERATE) {
        return std::format("ACCELERATE {}, {}",
                           to_string(settings.accelerate.ordering), form);
    }
    return std::format(
        "PARDISO {} {}{}, {}", to_string(settings.pardiso.level),
        to_string(settings.pardiso.ordering),
        reused_factors(settings.reuse_factors,
                       in_single(pardiso_iparm(settings, symmetric))),
        form);
}

}  // namespace

std::string describe(const ResolvedSettings& settings, bool symmetric) {
    return describe_factorization(settings, symmetric) +
           (settings.fixed_couplings ? ", fixed couplings" : "");
}

int factor_threads(int requested, double entries) noexcept {
    if (requested > 0) {
        return requested;
    }
    if (entries >= 0.0 && entries < one_thread_factor_entries) {
        return 1;
    }
    return pycanha::solver_threads();
}

bool iterates_on_single(const ResolvedSettings& settings) noexcept {
    return settings.reuse_factors &&
           settings.solver_type == SolverType::CRANK_NICOLSON;
}

int pardiso_matrix_type(bool symmetric) noexcept { return symmetric ? 2 : 1; }

int pardiso_iterative_control(int iparm_3, bool symmetric) noexcept {
    constexpr int decimal = 10;
    const int method = iparm_3 % decimal;
    if (method == 0) {
        return iparm_3;
    }
    const int method_for_type = symmetric ? 2 : 1;
    return (decimal * (iparm_3 / decimal)) + method_for_type;
}

std::vector<IparmEntry> pardiso_iparm(const ResolvedSettings& settings,
                                      bool symmetric) {
    constexpr int parallel_nested_dissection = 3;
    // 10 L + 3: parallel nested dissection with the factor-phase
    // optimizations of level L, which MKL 2026 applies to the one-level
    // factorization only (up to 1.3 times as fast on large synthetic
    // networks as without them, no gain on small ones).
    constexpr int optimized_nested_dissection = 43;
    constexpr int minimum_degree = 0;

    const bool min_degree =
        settings.pardiso.ordering == PardisoOrdering::MIN_DEGREE;
    const bool two_level = settings.pardiso.level == PardisoLevel::TWO_LEVEL;
    std::map<int, IparmEntry> entries;
    if (min_degree) {
        entries[iparm_ordering] = {.index = iparm_ordering,
                                   .value = minimum_degree,
                                   .meaning = "minimum degree ordering"};
    } else if (two_level) {
        entries[iparm_ordering] = {
            .index = iparm_ordering,
            .value = parallel_nested_dissection,
            .meaning = "parallel nested dissection ordering"};
    } else {
        entries[iparm_ordering] = {
            .index = iparm_ordering,
            .value = optimized_nested_dissection,
            .meaning =
                "parallel nested dissection ordering, with the "
                "factor-phase optimizations of level 4"};
    }
    // reuse_factors iterates with FGMRES on the factors held; PARDISO's own
    // CGS (iparm[3] = 10 L + 1) only when pardiso.iparm asks for it.
    entries[iparm_iterative] = {
        .index = iparm_iterative,
        .value = 0,
        .meaning = settings.reuse_factors
                       ? "no iteration in PARDISO: reuse_factors iterates "
                         "with FGMRES on the factors"
                       : "no iteration on the previous factors"};
    entries[iparm_two_level] = {.index = iparm_two_level,
                                .value = two_level ? 1 : 0,
                                .meaning = two_level
                                               ? "two-level factorization"
                                               : "one-level factorization"};
    for (const auto& [index, value] : settings.pardiso.iparm) {
        entries[index] = {
            .index = index,
            .value = index == iparm_iterative
                         ? pardiso_iterative_control(value, symmetric)
                         : value,
            .meaning = "set by pardiso.iparm"};
    }
    // pardisoinit() asks for two steps of iterative refinement in every solve
    // phase, and PARDISO takes both even on the factors of the matrix it is
    // given: each costs a product and a solve, so a solve takes two to three
    // times as long, for a scaled residual of 5e-16 instead of 5e-15. On
    // earlier factors, inside FGMRES, they repeat what FGMRES does itself.
    // PardisoSolver takes them all the same after perturbed pivots.
    // PARDISO's own iteration (iparm[3]) keeps PARDISO's default.
    if (entries[iparm_iterative].value == 0 &&
        !settings.pardiso.iparm.contains(iparm_refinement)) {
        entries[iparm_refinement] = {
            .index = iparm_refinement,
            .value = 0,
            .meaning =
                "no iterative refinement, except two steps after "
                "perturbed pivots"};
        if (iterates_on_single(settings) &&
            !settings.pardiso.iparm.contains(iparm_single)) {
            entries[iparm_single] = {
                .index = iparm_single,
                .value = 1,
                .meaning =
                    "factors in FP32, their solutions corrected in FP64"};
        }
    }
    std::vector<IparmEntry> result;
    result.reserve(entries.size());
    for (auto& [index, entry] : entries) {
        result.push_back(std::move(entry));
    }
    return result;
}

std::optional<std::string> min_degree_hint(const Factorizer& factorizer,
                                           const ResolvedSettings& settings,
                                           bool symmetric, Eigen::Index size) {
    // The advice is to leave the two-level factorization, so there is none
    // on the one-level one.
    if (settings.backend != Backend::PARDISO ||
        settings.pardiso.ordering == PardisoOrdering::MIN_DEGREE ||
        settings.pardiso.level == PardisoLevel::ONE_LEVEL || size <= 0) {
        return std::nullopt;
    }
    // A factor of more than 5e7 non-zeros filling more than a quarter of the
    // dense matrix: many radiative couplings per node, where the one-level
    // factorization is faster than the two-level one.
    constexpr double large_factor = 5.0e7;
    constexpr double near_dense = 0.25;
    const auto factor = static_cast<double>(factorizer.factor_nonzeros());
    const auto n = static_cast<double>(size);
    const double dense = symmetric ? n * (n + 1.0) / 2.0 : n * n;
    const double fraction = factor / dense;
    if (factor > large_factor && fraction > near_dense) {
        return std::format(
            "the factor will have {:.3g} non-zeros, {:.0f} % of a dense "
            "matrix. For such nearly dense models (many radiative couplings "
            "per node) pardiso.level = ONE_LEVEL usually factorizes "
            "faster.",
            factor, 100.0 * fraction);
    }
    return std::nullopt;
}

}  // namespace pycanha::solvers::detail
