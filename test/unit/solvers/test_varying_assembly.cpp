// The sparse assembly without fixed_couplings keeps what only depends on the
// couplings and rebuilds it when their values change. These tests pin that
// it writes what a fresh assembly writes, bit for bit, whatever wrote the
// couplings: the API, a value pointer, a formula or a callback.

#include <Eigen/Core>
#include <algorithm>
#include <bit>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/onewaycouplings.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "solver_test_models.hpp"
#include "solvers/linearized_network.hpp"
#include "solvers/sparse_assembly.hpp"

namespace {

using pycanha::solvers::Settings;
using pycanha::solvers::detail::make_sparse_assembly;
using pycanha::solvers::detail::NetworkCouplings;
using pycanha::solvers::detail::NetworkOptions;
using pycanha::solvers::detail::sparse_pattern;
using pycanha::solvers::detail::SparseAssembly;
using pycanha::solvers::detail::SparseMatrix;
using pycanha::solvers::transient::CrankNicolson;
namespace models = pycanha::test_models;

constexpr int plate_size = 5;

bool same_bits(std::span<const double> lhs, std::span<const double> rhs) {
    return std::ranges::equal(lhs, rhs, [](double left, double right) {
        return std::bit_cast<std::uint64_t>(left) ==
               std::bit_cast<std::uint64_t>(right);
    });
}

std::span<const double> values_of(const SparseMatrix& matrix) {
    return {matrix.valuePtr(), static_cast<std::size_t>(matrix.nonZeros())};
}

std::span<const double> values_of(const Eigen::VectorXd& vector) {
    return {vector.data(), static_cast<std::size_t>(vector.size())};
}

// The arguments of one assemble() call.
struct Arguments {
    Eigen::VectorXd t3;
    Eigen::VectorXd t;
    Eigen::VectorXd diagonal;
};

Arguments arguments_at(pycanha::Index nodes, double temperature,
                       double diagonal) {
    Arguments made;
    made.t = Eigen::VectorXd::LinSpaced(nodes, temperature, temperature + 20.0);
    made.t3 = 4.0 * 5.670374419e-8 * made.t.array().cube();
    made.diagonal = Eigen::VectorXd::Constant(nodes, diagonal);
    return made;
}

// The coupling blocks of a model, stored and compressed, as a solver sees
// them.
NetworkCouplings couplings_of(pycanha::ThermalMathematicalModel& model) {
    auto& network = model.network();
    network.synchronize_structure();
    auto& conductive = network.conductive_matrices();
    auto& radiative = network.radiative_matrices();
    conductive.compress();
    radiative.compress();
    return {.conductive = &conductive.sparse_dd,
            .conductive_boundary = &conductive.sparse_db,
            .radiative = &radiative.sparse_dd,
            .radiative_boundary = &radiative.sparse_db};
}

// One assembly kept over several calls, checked at every call against an
// assembly made for that call.
class KeptAndFresh {
  public:
    KeptAndFresh(pycanha::ThermalMathematicalModel& model, bool symmetric)
        : _couplings(couplings_of(model)),
          _options{.symmetric = symmetric,
                   .radiation = _couplings.radiative->nonZeros() != 0 ||
                                _couplings.radiative_boundary->nonZeros() != 0,
                   .skip_unchanged = false,
                   .keep_matrix = false,
                   .fixed_couplings = false},
          _pattern(sparse_pattern(_couplings, _options)),
          _matrix(_pattern),
          _kept(make_sparse_assembly(_pattern, _couplings, _options)) {}

    [[nodiscard]] pycanha::Index nodes() const { return _pattern.rows(); }

    // Both write the same matrix and radiation term.
    [[nodiscard]] bool agree(const Arguments& arguments) {
        Eigen::VectorXd kept_radiation = Eigen::VectorXd::Zero(nodes());
        static_cast<void>(_kept->assemble(_matrix, arguments.t3, arguments.t,
                                          arguments.diagonal, kept_radiation));
        SparseMatrix fresh_matrix = _pattern;
        Eigen::VectorXd fresh_radiation = Eigen::VectorXd::Zero(nodes());
        const auto fresh = make_sparse_assembly(_pattern, _couplings, _options);
        static_cast<void>(fresh->assemble(fresh_matrix, arguments.t3,
                                          arguments.t, arguments.diagonal,
                                          fresh_radiation));
        return same_bits(values_of(_matrix), values_of(fresh_matrix)) &&
               same_bits(values_of(kept_radiation), values_of(fresh_radiation));
    }

  private:
    NetworkCouplings _couplings;
    NetworkOptions _options;
    SparseMatrix _pattern;
    SparseMatrix _matrix;
    std::unique_ptr<SparseAssembly> _kept;
};

// One call of a sequence: a change to the model (or none), then the
// arguments of the call.
struct Step {
    std::function<void()> change;
    Arguments arguments;
};

// The first step after which the kept assembly writes something else than
// one made for that step, or -1.
int first_disagreement(KeptAndFresh& assemblies,
                       const std::vector<Step>& steps) {
    for (std::size_t step = 0; step < steps.size(); ++step) {
        if (steps[step].change) {
            steps[step].change();
        }
        if (!assemblies.agree(steps[step].arguments)) {
            return static_cast<int>(step);
        }
    }
    return -1;
}

Settings transient_settings() {
    Settings settings;
    settings.storage = pycanha::solvers::Storage::SPARSE;
    settings.max_iterations = 50;
    settings.tolerance = 1e-10;
    return settings;
}

constexpr double change_time = 45.0;

void write_through_pointers(pycanha::ThermalMathematicalModel* model) {
    if (model->time > change_time) {
        *model->conductive_couplings().get_coupling_value_ref(1, 2) = 5.0;
        *model->radiative_couplings().get_coupling_value_ref(
            1, models::space_node) = 0.05;
    }
}

void write_through_api(pycanha::ThermalMathematicalModel* model) {
    if (model->time > change_time) {
        model->conductive_couplings().set_coupling_value(1, 2, 5.0);
        model->radiative_couplings().set_coupling_value(1, models::space_node,
                                                        0.05);
    }
}

// The temperatures of every output of a 100 s transient of a radiating
// plate, with the time-change callback given (or none).
Eigen::MatrixXd run_transient(
    void (*time_change)(pycanha::ThermalMathematicalModel*),
    const Settings& settings) {
    const auto model = models::make_plate(plate_size, /*radiation=*/true);
    if (time_change != nullptr) {
        model->c_extern_callback_transient_time_change = time_change;
        model->c_callbacks_active = true;
    }
    CrankNicolson solver(model);
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, 100.0, 10.0, 10.0);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    return solver.output_model().T().values();
}

bool same_bits(const Eigen::MatrixXd& lhs, const Eigen::MatrixXd& rhs) {
    return lhs.rows() == rhs.rows() && lhs.cols() == rhs.cols() &&
           same_bits(std::span<const double>(
                         lhs.data(), static_cast<std::size_t>(lhs.size())),
                     std::span<const double>(
                         rhs.data(), static_cast<std::size_t>(rhs.size())));
}

}  // namespace

TEST_CASE("The varying sparse assembly writes what a fresh one writes",
          "[solver][assembly]") {
    const bool radiation = GENERATE(false, true);
    const bool cholesky_form = GENERATE(false, true);
    // The Cholesky form is only for a model without radiation.
    const bool symmetric = !radiation && cholesky_form;
    INFO("radiation " << radiation << ", symmetric " << symmetric);
    const auto model = models::make_plate(plate_size, radiation);
    KeptAndFresh assemblies(*model, symmetric);
    const auto nodes = assemblies.nodes();
    const Arguments usual = arguments_at(nodes, 260.0, 0.3);
    Arguments without = usual;
    without.diagonal.resize(0);
    auto& conductive = model->conductive_couplings();
    auto& radiative = model->radiative_couplings();

    const std::vector<Step> steps{
        // The first call, the same call again, new temperatures, a new
        // diagonal, then none.
        {.change = nullptr, .arguments = arguments_at(nodes, 250.0, 0.1)},
        {.change = nullptr, .arguments = arguments_at(nodes, 250.0, 0.1)},
        {.change = nullptr, .arguments = arguments_at(nodes, 260.0, 0.1)},
        {.change = nullptr, .arguments = usual},
        {.change = nullptr, .arguments = without},
        // Couplings written through the API and through value pointers, in
        // every block.
        {.change = [&] { conductive.set_coupling_value(1, 2, 2.0); },
         .arguments = usual},
        {.change =
             [&] {
                 *conductive.get_coupling_value_ref(1, models::boundary_node) =
                     3.0;
             },
         .arguments = usual},
        {.change =
             [&] {
                 if (radiation) {
                     *radiative.get_coupling_value_ref(1, plate_size + 2) =
                         0.004;
                 }
             },
         .arguments = usual},
        {.change =
             [&] {
                 if (radiation) {
                     radiative.set_coupling_value(1, models::space_node, 0.02);
                 }
             },
         .arguments = usual},
        // A value written back to what it was is a change as well.
        {.change = [&] { conductive.set_coupling_value(1, 2, 0.5); },
         .arguments = usual},
        {.change = nullptr, .arguments = usual},
    };
    REQUIRE(first_disagreement(assemblies, steps) == -1);
}

TEST_CASE("The varying sparse assembly follows the one-way couplings",
          "[solver][assembly][oneway]") {
    const bool radiation = GENERATE(false, true);
    INFO("radiation " << radiation);
    const auto model = models::make_plate(plate_size, radiation);
    model->add_one_way_coupling(1, 2, 0.4);
    model->add_one_way_coupling(models::boundary_node, 3, 0.2);
    NetworkCouplings couplings = couplings_of(*model);
    auto one_way = model->one_way_couplings().solver_matrices();
    couplings.one_way = &one_way.domain;
    couplings.one_way_boundary = &one_way.boundary;
    const NetworkOptions options{.symmetric = false,
                                 .radiation = radiation,
                                 .one_way = true,
                                 .skip_unchanged = false,
                                 .keep_matrix = false,
                                 .fixed_couplings = false};
    const SparseMatrix pattern = sparse_pattern(couplings, options);
    SparseMatrix kept_matrix = pattern;
    const auto kept = make_sparse_assembly(pattern, couplings, options);
    const Arguments usual = arguments_at(pattern.rows(), 260.0, 0.3);
    // The kept assembly against one made for the call, and its values.
    const auto assemble = [&] {
        Eigen::VectorXd kept_radiation = Eigen::VectorXd::Zero(pattern.rows());
        static_cast<void>(kept->assemble(kept_matrix, usual.t3, usual.t,
                                         usual.diagonal, kept_radiation));
        SparseMatrix fresh_matrix = pattern;
        Eigen::VectorXd fresh_radiation = Eigen::VectorXd::Zero(pattern.rows());
        const auto fresh = make_sparse_assembly(pattern, couplings, options);
        static_cast<void>(fresh->assemble(fresh_matrix, usual.t3, usual.t,
                                          usual.diagonal, fresh_radiation));
        REQUIRE(same_bits(values_of(kept_matrix), values_of(fresh_matrix)));
        REQUIRE(
            same_bits(values_of(kept_radiation), values_of(fresh_radiation)));
        const auto values = values_of(kept_matrix);
        return std::vector<double>(values.begin(), values.end());
    };
    const std::vector<double> first = assemble();
    REQUIRE(same_bits(assemble(), first));
    // Only a one-way value changes, between diffusive nodes and then from
    // the boundary node, with the same arguments: the matrix follows.
    model->one_way_couplings().set_coupling_value(1, 2, 0.7);
    one_way.refresh();
    const std::vector<double> second = assemble();
    REQUIRE_FALSE(same_bits(second, first));
    model->one_way_couplings().set_coupling_value(models::boundary_node, 3,
                                                  0.1);
    one_way.refresh();
    REQUIRE_FALSE(same_bits(assemble(), second));
}

TEST_CASE("Without fixed_couplings the solver follows writes through pointers",
          "[solver][assembly][transient]") {
    const Settings sparse = transient_settings();
    Settings dense = sparse;
    dense.storage = pycanha::solvers::Storage::DENSE;
    const Eigen::MatrixXd unchanged = run_transient(nullptr, sparse);
    const Eigen::MatrixXd through_api =
        run_transient(&write_through_api, sparse);
    const Eigen::MatrixXd through_pointers =
        run_transient(&write_through_pointers, sparse);
    REQUIRE((through_api - unchanged).cwiseAbs().maxCoeff() > 1e-3);
    REQUIRE(same_bits(through_pointers, through_api));
    // The dense assembly reads every coupling at every call: the same
    // temperatures, to the solver's tolerance.
    const Eigen::MatrixXd dense_pointers =
        run_transient(&write_through_pointers, dense);
    REQUIRE((through_pointers - dense_pointers).cwiseAbs().maxCoeff() < 1e-6);
}

TEST_CASE("Without fixed_couplings the solver follows coupling formulas",
          "[solver][assembly][transient][formulas]") {
    // A conductance that follows a node temperature changes at every
    // iteration. Its first value (T1 starts at 250 K) is the plate's own 0.5,
    // so a run without the formula is what the solver would give if it kept the
    // first value. fixed_couplings itself refuses a formula of the node
    // temperatures, so it cannot serve as the comparison.
    const auto run = [](bool with_formula) {
        const auto model = models::make_plate(plate_size, /*radiation=*/true);
        if (with_formula) {
            model->formulas().add_formula("GL(1,2)",
                                          "0.5 + 0.01 * (T1 - 250.0)");
        }
        CrankNicolson solver(model);
        solver.set_settings(transient_settings());
        solver.set_simulation_time(0.0, 100.0, 10.0, 10.0);
        solver.initialize();
        solver.solve();
        REQUIRE(solver.converged());
        return Eigen::MatrixXd(solver.output_model().T().values());
    };
    const Eigen::MatrixXd followed = run(true);
    const Eigen::MatrixXd kept = run(false);
    REQUIRE((followed - kept).cwiseAbs().maxCoeff() > 1e-9);
}
