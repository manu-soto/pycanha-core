#include <Eigen/Core>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/model_changed_error.hpp"
#include "pycanha-core/solvers/report.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/data_model_store.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace {

std::shared_ptr<pycanha::ThermalMathematicalModel> make_probe_model() {
    auto model =
        std::make_shared<pycanha::ThermalMathematicalModel>("probe_model");

    pycanha::Node node_10(10);
    pycanha::Node node_20(20);
    pycanha::Node node_99(99);

    node_10.set_T(300.0);
    node_20.set_T(310.0);
    node_99.set_T(4.0);

    node_10.set_C(5.0);
    node_20.set_C(7.5);
    node_99.set_type(pycanha::BOUNDARY_NODE);

    model->add_node(node_10);
    model->add_node(node_20);
    model->add_node(node_99);

    model->add_conductive_coupling(10, 20, 2.0);
    model->add_conductive_coupling(10, 99, 3.0);
    model->add_radiative_coupling(20, 99, 4.0);

    return model;
}

// Exposes the output bookkeeping of the Crank-Nicolson solver.
class ProbeSolver final : public pycanha::solvers::transient::CrankNicolson {
  public:
    explicit ProbeSolver(
        std::shared_ptr<pycanha::ThermalMathematicalModel> model)
        : CrankNicolson(std::move(model)) {}

    void set_state(double current_time, int current_iter,
                   int current_output_index) {
        time = current_time;
        tmm.time = current_time;
        time_iter = current_iter;
        idata_out = current_output_index;
    }

    void save_first_or_last_output() { outputs_first_last(); }

    void save_regular_output() { outputs(); }

    void restart_for_test() { restart_solve(); }

    void set_converged(bool value) noexcept { _converged = value; }

    [[nodiscard]] int wait_n_dtimes_value() const noexcept {
        return wait_n_dtimes;
    }

    [[nodiscard]] int num_outputs_value() const noexcept { return num_outputs; }

    [[nodiscard]] double current_time() const noexcept { return time; }

    [[nodiscard]] int current_time_iter() const noexcept { return time_iter; }

    [[nodiscard]] int current_output_index() const noexcept {
        return idata_out;
    }
};

void configure(ProbeSolver& solver, const char* output_name,
               std::set<pycanha::DataModelAttribute> attributes) {
    pycanha::solvers::Settings settings;
    settings.output_name = output_name;
    settings.output_attributes = std::move(attributes);
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, 3.0, 1.0, 2.0);
}

}  // namespace

TEST_CASE("CrankNicolson allocates and writes configured outputs",
          "[solver][transient]") {
    auto model = make_probe_model();
    ProbeSolver solver(model);
    configure(solver, "probe_output",
              {pycanha::DataModelAttribute::T, pycanha::DataModelAttribute::KL,
               pycanha::DataModelAttribute::KR});
    solver.initialize();

    REQUIRE(solver.is_initialized());
    REQUIRE(solver.wait_n_dtimes_value() == 2);
    REQUIRE(solver.num_outputs_value() == 3);

    auto& output = solver.output_model();
    REQUIRE(output.node_numbers() == std::vector<pycanha::Index>{10, 20, 99});
    REQUIRE(output.T().num_timesteps() == 3);
    REQUIRE(output.T().num_columns() == 3);
    REQUIRE(output.conductive_couplings().num_timesteps() == 0);
    REQUIRE(output.radiative_couplings().num_timesteps() == 0);

    solver.set_state(0.0, 0, 0);
    solver.save_first_or_last_output();
    solver.save_first_or_last_output();

    REQUIRE(output.T().times()(0) == Catch::Approx(0.0));
    REQUIRE(output.T().values()(0, 0) == Catch::Approx(300.0));
    REQUIRE(output.T().values()(0, 1) == Catch::Approx(310.0));
    REQUIRE(output.T().values()(0, 2) == Catch::Approx(4.0));
    REQUIRE(output.conductive_couplings().num_timesteps() == 1);
    REQUIRE(output.radiative_couplings().num_timesteps() == 1);
    REQUIRE(output.conductive_couplings().time_at(0) == Catch::Approx(0.0));
    REQUIRE(output.radiative_couplings().time_at(0) == Catch::Approx(0.0));
    REQUIRE(output.conductive_couplings().at(0).coeff(0, 1) ==
            Catch::Approx(2.0));
    REQUIRE(output.conductive_couplings().at(0).coeff(1, 0) ==
            Catch::Approx(2.0));
    REQUIRE(output.conductive_couplings().at(0).coeff(0, 2) ==
            Catch::Approx(3.0));
    REQUIRE(output.radiative_couplings().at(0).coeff(1, 2) ==
            Catch::Approx(4.0));

    REQUIRE(model->nodes().set_T(10, 301.0));
    REQUIRE(model->nodes().set_T(20, 311.0));
    REQUIRE(model->nodes().set_T(99, 5.0));
    solver.set_state(2.0, 1, 0);
    solver.save_regular_output();

    REQUIRE(output.T().times()(1) == Catch::Approx(2.0));
    REQUIRE(output.T().values()(1, 0) == Catch::Approx(301.0));
    REQUIRE(output.T().values()(1, 1) == Catch::Approx(311.0));
    REQUIRE(output.T().values()(1, 2) == Catch::Approx(5.0));
    REQUIRE(output.conductive_couplings().num_timesteps() == 2);
    REQUIRE(output.radiative_couplings().num_timesteps() == 2);

    REQUIRE(model->nodes().set_T(10, 302.0));
    REQUIRE(model->nodes().set_T(20, 312.0));
    REQUIRE(model->nodes().set_T(99, 6.0));
    solver.set_state(3.0, 2, 1);
    solver.save_first_or_last_output();

    REQUIRE(output.T().times()(2) == Catch::Approx(3.0));
    REQUIRE(output.T().values()(2, 0) == Catch::Approx(302.0));
    REQUIRE(output.T().values()(2, 1) == Catch::Approx(312.0));
    REQUIRE(output.T().values()(2, 2) == Catch::Approx(6.0));
    REQUIRE(output.conductive_couplings().num_timesteps() == 3);
    REQUIRE(output.radiative_couplings().num_timesteps() == 3);
    REQUIRE(output.conductive_couplings().time_at(2) == Catch::Approx(3.0));
    REQUIRE(output.radiative_couplings().time_at(2) == Catch::Approx(3.0));
}

TEST_CASE("CrankNicolson restart resets runtime state", "[solver][transient]") {
    auto model = make_probe_model();
    ProbeSolver solver(model);

    REQUIRE_THROWS_AS(solver.restart_for_test(), std::invalid_argument);

    configure(solver, "restart_output", {pycanha::DataModelAttribute::T});
    solver.initialize();

    solver.set_converged(/*value=*/true);
    solver.set_state(2.5, 4, 2);
    solver.restart_for_test();

    REQUIRE_FALSE(solver.converged());
    REQUIRE(solver.current_time() == Catch::Approx(0.0));
    REQUIRE(model->time == Catch::Approx(0.0));
    REQUIRE(solver.current_time_iter() == -1);
    REQUIRE(solver.current_output_index() == 0);
}

TEST_CASE("CrankNicolson writes empty and dense loads", "[solver][transient]") {
    auto model = make_probe_model();
    REQUIRE(model->nodes().set_qi(20, 3.0));
    ProbeSolver solver(model);
    configure(
        solver, "load_output",
        {pycanha::DataModelAttribute::QS, pycanha::DataModelAttribute::QI});
    solver.initialize();
    auto& output = solver.output_model();
    const auto& solar =
        output.get_dense_attribute(pycanha::DataModelAttribute::QS);
    const auto& internal =
        output.get_dense_attribute(pycanha::DataModelAttribute::QI);

    solver.set_state(0.0, 0, 0);
    solver.save_first_or_last_output();
    REQUIRE(model->nodes().qs_vector.empty());
    REQUIRE(solar.values().row(0).isZero(0.0));
    REQUIRE(internal.values()(0, 1) == Catch::Approx(3.0));

    // The solar load becomes dense between two outputs.
    REQUIRE(model->nodes().set_qs(10, 2.0));
    solver.set_state(2.0, 1, 0);
    solver.save_regular_output();
    REQUIRE(solar.values()(1, 0) == Catch::Approx(2.0));
    REQUIRE(solar.values()(1, 1) == 0.0);
    REQUIRE(internal.values()(1, 1) == Catch::Approx(3.0));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("Results that are held do not change with the next solve",
          "[solver][transient]") {
    using pycanha::DataModelAttribute;
    auto model = make_probe_model();
    ProbeSolver solver(model);
    REQUIRE_THROWS_AS(solver.output_model(), std::out_of_range);
    configure(solver, "held", {DataModelAttribute::T, DataModelAttribute::KL});
    solver.initialize();
    solver.solve();

    const auto first = solver.output_model_ptr();
    const Eigen::MatrixXd temperatures = first->T().values();
    REQUIRE(first->conductive_couplings().num_timesteps() == 3);

    // Without and with a new initialize(), from another state.
    for (const bool initialize : {false, true}) {
        REQUIRE(model->nodes().set_T(10, 400.0));
        if (initialize) {
            solver.initialize();
        }
        solver.solve();
        REQUIRE(solver.output_model_ptr() != first);
        REQUIRE(solver.output_model().T().values()(0, 0) == 400.0);
        REQUIRE((first->T().values().array() == temperatures.array()).all());
        REQUIRE(solver.output_model().conductive_couplings().num_timesteps() ==
                3);
    }
    REQUIRE(model->thermal_data().models().size() == 1);

    // Nobody holds the last results: the next solve uses their memory.
    const auto* output = &solver.output_model();
    solver.solve();
    REQUIRE(&solver.output_model() == output);
}

TEST_CASE("A refused solve leaves the last results", "[solver][transient]") {
    using pycanha::DataModelAttribute;
    auto model = make_probe_model();
    ProbeSolver solver(model);
    configure(solver, "refused", {DataModelAttribute::T});
    solver.initialize();
    solver.solve();
    const Eigen::MatrixXd temperatures = solver.output_model().T().values();

    model->add_conductive_coupling(20, 99, 1.0);
    REQUIRE_THROWS_AS(solver.solve(), pycanha::solvers::ModelChangedError);
    REQUIRE((solver.output_model().T().values().array() == temperatures.array())
                .all());
}

TEST_CASE("Two solvers with one output name keep their own results",
          "[solver][transient]") {
    using pycanha::DataModelAttribute;
    auto model = make_probe_model();
    ProbeSolver short_run(model);
    ProbeSolver long_run(model);
    configure(short_run, "shared_name", {DataModelAttribute::T});
    configure(long_run, "shared_name", {DataModelAttribute::T});
    long_run.set_simulation_time(0.0, 10.0, 1.0, 1.0);
    short_run.initialize();
    long_run.initialize();

    const auto& models = model->thermal_data().models();
    short_run.solve();
    REQUIRE(short_run.output_model().T().num_timesteps() == 3);
    REQUIRE(models.find_model("shared_name") == short_run.output_model_ptr());
    const Eigen::MatrixXd temperatures = short_run.output_model().T().values();

    // The name stands for the results of the last solve.
    long_run.solve();
    REQUIRE(long_run.output_model().T().num_timesteps() == 11);
    REQUIRE(models.find_model("shared_name") == long_run.output_model_ptr());
    REQUIRE(
        (short_run.output_model().T().values().array() == temperatures.array())
            .all());
}

TEST_CASE("Results stored under an earlier name stay", "[solver][transient]") {
    using pycanha::DataModelAttribute;
    auto model = make_probe_model();
    ProbeSolver solver(model);
    configure(solver, "one", {DataModelAttribute::T});
    solver.initialize();
    solver.solve();
    auto& models = model->thermal_data().models();
    const Eigen::MatrixXd temperatures = models.get_model("one").T().values();

    solver.deinitialize();
    configure(solver, "two", {DataModelAttribute::T});
    solver.initialize();
    solver.solve();
    REQUIRE(
        (models.get_model("one").T().values().array() == temperatures.array())
            .all());
    REQUIRE(models.find_model("two") == solver.output_model_ptr());

    // A copy of the store has results of its own.
    const pycanha::DataModelStore copied(models);
    REQUIRE(copied.size() == 2);
    REQUIRE(copied.find_model("two") != models.find_model("two"));
    models.get_model("two").T().set_row(0, 0.0, Eigen::VectorXd::Zero(3));
    REQUIRE(copied.get_model("two").T().values()(0, 0) != 0.0);
    REQUIRE(copied.find_model("three") == nullptr);
}

TEST_CASE("A periodic table repeats a load over a transient",
          "[solver][transient]") {
    constexpr double period = 8.0;
    constexpr double dt = 0.5;
    constexpr int periods = 3;
    constexpr auto per_period = static_cast<pycanha::Index>(period / dt);

    auto model = make_probe_model();
    model->parameters().add_table(
        "load",
        pycanha::LookupTable1D(Eigen::Vector4d(0.0, 1.3, 4.7, period),
                               Eigen::Vector4d(1.0, 9.0, 2.0, 1.0),
                               pycanha::InterpolationMethod::Linear,
                               pycanha::ExtrapolationMethod::Periodic),
        "time");
    model->formulas().add_formula("QI10", "load");
    model->formulas().add_formula("QI20", "2 * load(time - 3)");

    pycanha::solvers::transient::CrankNicolson solver(model);
    pycanha::solvers::Settings settings;
    settings.output_name = "periodic_load";
    settings.output_attributes = {pycanha::DataModelAttribute::QI};
    settings.max_iterations = 50;
    solver.set_settings(settings);
    solver.set_simulation_time(0.0, period * periods, dt, dt);
    solver.initialize();
    solver.solve();

    const auto& loads = solver.output_model().get_dense_attribute(
        pycanha::DataModelAttribute::QI);
    REQUIRE(loads.num_timesteps() == (per_period * periods) + 1);
    // Not a constant: the peak of the table is at 9.
    REQUIRE(loads.values().col(0).head(per_period).maxCoeff() > 7.0);
    // Bit for bit, one period later.
    const pycanha::Index compared = (per_period * (periods - 1)) + 1;
    REQUIRE((loads.values().topRows(compared) ==
             loads.values().middleRows(per_period, compared)));
    REQUIRE(model->parameters().table_ranges().empty());
    REQUIRE(solver.report().warnings.empty());
}
