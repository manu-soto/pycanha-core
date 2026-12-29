#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <memory>
#include <vector>

#include "pycanha-core/config.hpp"
#include "pycanha-core/solvers/crank_nicolson.hpp"
#include "pycanha-core/solvers/crank_nicolson_set.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalnetwork.hpp"
#include "solver_test_models.hpp"

// Factors computed before a coupling or a capacity dropped, or from a case
// where it is far larger, say little about what it held: nodes without capacity
// behind it must still end where a direct solve puts them.

namespace {

using pycanha::solvers::Settings;
using pycanha::solvers::Storage;
using pycanha::solvers::transient::CrankNicolson;
using pycanha::solvers::transient::CrankNicolsonSet;
using pycanha::test_models::Model;

constexpr int heavy = 1;
constexpr int light = 2;
constexpr int light_too = 3;
constexpr int sink = 11;
constexpr int drifting = 12;
constexpr double start_temperature = 250.0;
constexpr double rate = 1.0e-4;  // [K/s] of the drifting boundary
constexpr double end_time = 1.0e4;
constexpr double time_step = 10.0;
// A thousand steps of 1e-3 K: nodes 2 and 3, which nothing else heats, are at
// the temperature of the drifting boundary.
constexpr double expected = start_temperature + (rate * end_time);

// Node 1, 1e6 J/K, warms by 10 W; nodes 2, of `capacity` J/K, and 3, without
// any, hang from the drifting boundary by `link`. `more` couples node 1 to that
// boundary too.
Model make_model(double link, bool more = false, double capacity = 0.0) {
    auto model = std::make_shared<pycanha::ThermalMathematicalModel>("switch");
    const auto add = [&model, capacity](int number, double temperature,
                                        bool boundary) {
        pycanha::Node node(number);
        node.set_T(temperature);
        if (boundary) {
            node.set_type(pycanha::BOUNDARY_NODE);
        }
        if (number == heavy) {
            node.set_C(1.0e6);
            node.set_qi(260.0);
        }
        if (number == light) {
            node.set_C(capacity);
        }
        model->add_node(node);
    };
    add(heavy, 300.0, false);
    add(light, start_temperature, false);
    add(light_too, start_temperature, false);
    add(sink, start_temperature, true);
    add(drifting, start_temperature, true);
    model->add_conductive_coupling(heavy, sink, 5.0);
    model->add_radiative_coupling(heavy, sink, 0.001);
    if (more) {
        model->add_conductive_coupling(heavy, drifting, 1.0);
    }
    model->add_conductive_coupling(light, light_too, 10.0);
    model->add_conductive_coupling(light, drifting, link);
    model->python_callbacks_active = true;
    return model;
}

// The boundary drifts, and the link falls to `opened` at 50 s.
void drive(const Model& model, double opened) {
    model->python_extern_callback_transient_time_change = [tmm = model.get(),
                                                           opened]() {
        tmm->nodes().set_T(drifting, start_temperature + (rate * tmm->time));
        if (tmm->time > 45.0) {
            tmm->conductive_couplings().set_coupling_value(light, drifting,
                                                           opened);
        }
    };
}

Settings settings_for(Storage storage) {
    Settings settings;
    settings.storage = storage;
    settings.start_time = 0.0;
    settings.end_time = end_time;
    settings.time_step = time_step;
    settings.output_interval = end_time;
    return settings;
}

}  // namespace

TEST_CASE("Reused factors follow a coupling that drops",
          "[solver][transient][reuse]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("factors are reused with MKL only");
    }
    const Storage storage = GENERATE(Storage::SPARSE, Storage::DENSE);
    const double opened = GENERATE(1.0e-2, 1.0e-4, 0.0);
    CAPTURE(opened);
    const Model model = make_model(1.0);
    drive(model, opened);
    if (opened == 0.0) {
        // Something else has to hold the two nodes.
        model->add_conductive_coupling(light_too, drifting, 1.0e-3);
    }
    CrankNicolson solver(model);
    Settings settings = settings_for(storage);
    settings.reuse_factors = true;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    REQUIRE(model->nodes().get_T(light) ==
            Catch::Approx(expected).margin(3.0e-3));
    REQUIRE(model->nodes().get_T(light_too) ==
            Catch::Approx(expected).margin(3.0e-3));
    // One more factorization, not one per step.
    REQUIRE(solver.report().factorizations < 20);
}

TEST_CASE("Reused factors follow a capacity that drops",
          "[solver][transient][reuse]") {
    if (!pycanha::MKL_ENABLED) {
        SKIP("factors are reused with MKL only");
    }
    const Storage storage = GENERATE(Storage::SPARSE, Storage::DENSE);
    const Model model = make_model(1.0e-2, /*more=*/false, 1.0e3);
    model->python_extern_callback_transient_time_change = [tmm =
                                                               model.get()]() {
        tmm->nodes().set_T(drifting, start_temperature + (rate * tmm->time));
        if (tmm->time > 45.0) {
            tmm->nodes().set_C(light, 0.0);
        }
    };
    CrankNicolson solver(model);
    Settings settings = settings_for(storage);
    settings.reuse_factors = true;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    REQUIRE(model->nodes().get_T(light) ==
            Catch::Approx(expected).margin(3.0e-3));
    REQUIRE(solver.report().factorizations < 20);
}

TEST_CASE("Cases far apart in one coupling keep their own answer",
          "[solver][crank_nicolson_set]") {
    const Storage storage = GENERATE(Storage::SPARSE, Storage::DENSE);
    const double link = GENERATE(1.0e-2, 1.0e-4, 1.0e-6);
    // With a coupling that the first case does not have.
    const bool more = GENERATE(false, true);
    CAPTURE(link, more);
    const std::vector<Model> cases{make_model(1.0), make_model(link, more)};
    drive(cases[0], 1.0);
    drive(cases[1], link);
    CrankNicolsonSet set(cases);
    set.set_settings(settings_for(storage));
    set.initialize();
    set.solve();
    // As close as nodes held by the 1 W/K of the factors are solved: a part
    // reuse_tolerance, 1e-4, of the tens of watts of node 1 missing there.
    for (const auto& model : cases) {
        REQUIRE(model->nodes().get_T(light) ==
                Catch::Approx(expected).margin(1.0e-2));
    }
    REQUIRE(set.set_report().factorizations < 20);
}
