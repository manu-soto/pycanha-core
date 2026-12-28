#include <Eigen/Sparse>
#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/conduction/builder.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"
#include "pycanha-core/gmm/primitives/rectangle.hpp"
#include "pycanha-core/gmm/scene/geometry_item.hpp"
#include "pycanha-core/io/esatan.hpp"
#include "pycanha-core/parameters/entity.hpp"
#include "pycanha-core/parameters/formulas.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/couplingmatrices.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/tmm/thermalmodel.hpp"
#include "radiative/retracer_network.hpp"

using pycanha::BulkReport;
using pycanha::CouplingMerge;
using pycanha::Entity;
using pycanha::GeneratedFormula;
using pycanha::Index;
using pycanha::Node;
using pycanha::NodeNum;
using pycanha::Origin;
using pycanha::RadiativeCouplings;
using pycanha::ROOT_SUBMODEL;
using pycanha::SubmodelId;
using pycanha::ThermalMathematicalModel;
using pycanha::ThermalModel;
using pycanha::solvers::Settings;
using pycanha::solvers::steady::SteadyState;

namespace {

using Model = std::shared_ptr<ThermalMathematicalModel>;
using Trace = Eigen::SparseMatrix<double, Eigen::RowMajor>;

// Diffusive nodes 1 to 4 and boundary node 10. The conductive couplings
// (1, 2), (2, 3) and (3, 10) are the conduction builder's.
[[nodiscard]] Model make_generated_model() {
    auto model = std::make_shared<ThermalMathematicalModel>("generated");
    for (const int number : {1, 2, 3, 4}) {
        Node node(number);
        node.set_T(300.0);
        model->add_node(node);
    }
    Node boundary(10);
    boundary.set_type('B');
    boundary.set_T(280.0);
    model->add_node(boundary);
    model->nodes().set_qi(1, 10.0);
    const std::vector<NodeNum> first{1, 2, 3, 4};
    const std::vector<NodeNum> second{2, 3, 10, 10};
    const std::vector<double> values{1.0, 2.0, 3.0, 4.0};
    REQUIRE(model
                ->add_conductive_couplings(first, second, values,
                                           CouplingMerge::OVERWRITE,
                                           Origin::conduction_builder)
                .accepted == 4U);
    return model;
}

// A generated formula on `target`, as the conduction builder adds for a
// temperature-dependent conductivity.
void add_generated(ThermalMathematicalModel& model, const Entity& target,
                   const std::string& expression,
                   Origin origin = Origin::conduction_builder) {
    const std::vector<GeneratedFormula> generated{
        {.target = target, .expression = expression}};
    REQUIRE(model.formulas().add_generated_formulas(origin, generated).added ==
            1U);
}
void add_generated(ThermalMathematicalModel& model, NodeNum first,
                   NodeNum second, const std::string& expression,
                   Origin origin = Origin::conduction_builder) {
    add_generated(model, Entity::gl(model.network(), first, second), expression,
                  origin);
}

[[nodiscard]] Trace make_trace(Index nodes,
                               const std::vector<Eigen::Triplet<double>>& in) {
    Trace trace(nodes, nodes);
    trace.setFromTriplets(in.begin(), in.end());
    trace.makeCompressed();
    return trace;
}

// Radiative couplings of a model as the retracer leaves them: (1, 2),
// (1, 3) and (2, 10) traced, with (1, 3) set by the user afterwards, and
// (3, 4), which no trace covers, set by the user.
[[nodiscard]] Model make_traced_model() {
    Model model = make_generated_model();
    const std::vector<NodeNum> first{1, 1, 2};
    const std::vector<NodeNum> second{2, 3, 10};
    const std::vector<double> values{0.1, 0.2, 0.3};
    REQUIRE(model
                ->add_radiative_couplings(first, second, values,
                                          CouplingMerge::OVERWRITE,
                                          Origin::radiative)
                .accepted == 3U);
    model->radiative_couplings().set_coupling_value(1, 3, 5.0);
    model->add_radiative_coupling(3, 4, 6.0);
    model->radiative_couplings().matrices().compress();
    return model;
}

// The conductive couplings are all the builder's.
void require_all_generated(ThermalMathematicalModel& model) {
    auto& couplings = model.conductive_couplings();
    const auto arrays = couplings.to_arrays();
    for (std::size_t entry = 0; entry < arrays.values.size(); ++entry) {
        REQUIRE(couplings.source(arrays.node_1[entry], arrays.node_2[entry]) ==
                Origin::conduction_builder);
    }
}

// A solve that runs `callback` on every iteration.
void solve_with(const Model& model, std::function<void()> callback) {
    model->python_extern_callback_solver_loop = std::move(callback);
    model->python_callbacks_active = true;
    SteadyState solver(model);
    Settings settings;
    settings.max_iterations = 100;
    solver.set_settings(settings);
    solver.initialize();
    solver.solve();
    REQUIRE(solver.converged());
    model->python_callbacks_active = false;
}

}  // namespace

TEST_CASE("the conduction builder signs its couplings",
          "[couplings][producers]") {
    ThermalModel model("plate");
    pycanha::gmm::ThermalMesh mesh({0.0, 0.25, 0.5, 1.0}, {0.0, 1.0});
    mesh.set_side1_material(
        std::make_shared<pycanha::gmm::BulkMaterial>("unit", 1.0, 1.0, 1.0));
    mesh.set_side1_thick(1.0);
    mesh.set_node1_start(100);
    mesh.set_node1_step(1);
    mesh.set_conductive_active_side(pycanha::gmm::ActiveSide::Side1);
    model.gmm().add(std::make_shared<pycanha::gmm::GeometryItem>(
        "plate",
        pycanha::gmm::Rectangle({0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                                {0.0, 1.0, 0.0}),
        std::move(mesh)));
    REQUIRE(model.build_tmm_from_gmm().conductors_created == 2U);

    auto& couplings = model.tmm().conductive_couplings();
    REQUIRE(couplings.source(100, 101) == Origin::conduction_builder);
    REQUIRE(couplings.source(101, 102) == Origin::conduction_builder);
    couplings.set_coupling_value(100, 101, 50.0);
    REQUIRE(couplings.source(100, 101) == Origin::user);
    REQUIRE(couplings.source(101, 102) == Origin::conduction_builder);
}

TEST_CASE("the reader of thermal models signs its couplings",
          "[couplings][producers][esatan]") {
    const auto path = std::filesystem::path(__FILE__).parent_path() / ".." /
                      ".." / "data" / "esatan" / "DISCTR_STEADY.TMD";
    REQUIRE(std::filesystem::exists(path));
    ThermalMathematicalModel model("read");
    pycanha::ESATANReader(model).read_tmd(path.string());
    const auto all_from_reader = [](auto& couplings) {
        const auto arrays = couplings.to_arrays();
        for (std::size_t entry = 0; entry < arrays.values.size(); ++entry) {
            REQUIRE(
                couplings.source(arrays.node_1[entry], arrays.node_2[entry]) ==
                Origin::esatan_tmm_reader);
        }
        return arrays.values.size();
    };
    REQUIRE(all_from_reader(model.conductive_couplings()) +
                all_from_reader(model.radiative_couplings()) >
            0U);
}

TEST_CASE("a trace leaves the couplings of the user alone",
          "[couplings][producers][retracer]") {
    const Model model = make_traced_model();
    RadiativeCouplings& couplings = model->radiative_couplings();
    auto& matrices = couplings.matrices();
    const auto version = matrices.structure_version();
    // By internal index: nodes 1 to 4, then 10.
    const Trace trace = make_trace(5, {{0, 1, 1.1}, {0, 2, 1.2}, {1, 4, 1.3}});

    SECTION("between solves") {
        static_cast<void>(
            pycanha::radiative::detail::split_into_slots(trace, matrices));
    }
    SECTION("during a solve") {
        matrices.enter_solve();
        static_cast<void>(
            pycanha::radiative::detail::split_into_slots(trace, matrices));
        matrices.leave_solve();
    }
    REQUIRE(matrices.structure_version() == version);
    REQUIRE(couplings.get_coupling_value(1, 2) == 1.1);
    REQUIRE(couplings.source(1, 2) == Origin::radiative);
    REQUIRE(couplings.get_coupling_value(2, 10) == 1.3);
    // The user's values stay, with a traced value for the pair and without.
    REQUIRE(couplings.get_coupling_value(1, 3) == 5.0);
    REQUIRE(couplings.source(1, 3) == Origin::user);
    REQUIRE(couplings.get_coupling_value(3, 4) == 6.0);
    REQUIRE(couplings.source(3, 4) == Origin::user);

    // A later trace without the pair (2, 10), whose coupling is 0 then.
    static_cast<void>(pycanha::radiative::detail::split_into_slots(
        make_trace(5, {{0, 1, 2.1}}), matrices));
    REQUIRE(couplings.get_coupling_value(1, 2) == 2.1);
    REQUIRE(couplings.get_coupling_value(1, 3) == 5.0);
    REQUIRE(couplings.get_coupling_value(2, 10) == 0.0);
}

TEST_CASE("a value from a file keeps the trace out and the user in",
          "[couplings][producers][retracer]") {
    const Model model = make_traced_model();
    RadiativeCouplings& couplings = model->radiative_couplings();
    const std::vector<NodeNum> first{1, 1};
    const std::vector<NodeNum> second{2, 3};
    const std::vector<double> values{7.0, 8.0};
    const BulkReport report =
        couplings.add_couplings(first, second, values, CouplingMerge::OVERWRITE,
                                Origin::esatan_tmm_reader);
    REQUIRE(report.accepted == 2U);
    REQUIRE(report.kept == 1U);  // (1, 3) is the user's
    REQUIRE(couplings.get_coupling_value(1, 3) == 5.0);
    static_cast<void>(pycanha::radiative::detail::split_into_slots(
        make_trace(5, {{0, 1, 1.1}}), couplings.matrices()));
    REQUIRE(couplings.get_coupling_value(1, 2) == 7.0);
    REQUIRE(couplings.source(1, 2) == Origin::esatan_tmm_reader);
}

TEST_CASE("a user value removes the generated formula of its coupling",
          "[couplings][producers][formulas]") {
    const Model model = make_generated_model();
    add_generated(*model, 1, 2, "0.5 + T1 / 1000");
    add_generated(*model, 3, 10, "0.25 + T3 / 1000");
    model->formulas().apply_formulas();
    auto& couplings = model->conductive_couplings();
    const std::vector<NodeNum> first{10, 2};
    const std::vector<NodeNum> second{3, 1};
    const std::vector<double> values{9.0, 9.5};

    SECTION("set one") { couplings.set_coupling_value(2, 1, 9.5); }
    SECTION("add one") { model->add_conductive_coupling(1, 2, 9.5); }
    SECTION("set many") {
        REQUIRE(couplings.set_values(first, second, values).accepted == 2U);
        REQUIRE_FALSE(model->formulas().contains("GL(3,10)"));
    }
    SECTION("add many") {
        REQUIRE(
            model->add_conductive_couplings(first, second, values).accepted ==
            2U);
        REQUIRE_FALSE(model->formulas().contains("GL(3,10)"));
    }
    SECTION("from a file") {
        REQUIRE(couplings.set_values(first, second, values, Origin::etms_reader)
                    .accepted == 2U);
    }
    REQUIRE_FALSE(model->formulas().contains("GL(1,2)"));
    model->formulas().apply_formulas();
    REQUIRE(couplings.get_coupling_value(1, 2) == 9.5);
}

TEST_CASE("a write that takes no coupling over keeps its formula",
          "[couplings][producers][formulas]") {
    const Model model = make_generated_model();
    add_generated(*model, 1, 2, "0.5");
    auto& couplings = model->conductive_couplings();
    const std::vector<NodeNum> first{1};
    const std::vector<NodeNum> second{2};
    const std::vector<double> values{9.0};

    SECTION("the builder writes again") {
        static_cast<void>(couplings.set_values(first, second, values,
                                               Origin::conduction_builder));
    }
    SECTION("only new couplings are added") {
        static_cast<void>(
            couplings.add_couplings(first, second, values, CouplingMerge::NEW));
    }
    SECTION("an invalid value") { couplings.set_coupling_value(1, 2, -1.0); }
    SECTION("another coupling of the same nodes") {
        model->add_radiative_coupling(1, 2, 1.0);
        couplings.set_coupling_value(2, 3, 1.0);
    }
    SECTION("a copy of the model is written") {
        const auto copy = model->copy();
        copy->conductive_couplings().set_coupling_value(1, 2, 1.0);
        REQUIRE_FALSE(copy->formulas().contains("GL(1,2)"));
    }
    REQUIRE(model->formulas().contains("GL(1,2)"));
    REQUIRE(couplings.source(1, 2) == Origin::conduction_builder);
}

TEST_CASE("a user value removes the file formula of its coupling",
          "[couplings][producers][formulas]") {
    const Model model = make_generated_model();
    add_generated(*model, 1, 2, "0.75", Origin::esatan_tmm_reader);
    add_generated(*model, 3, 10, "0.5", Origin::etms_reader);
    auto& couplings = model->conductive_couplings();
    const std::vector<NodeNum> first{2, 10};
    const std::vector<NodeNum> second{1, 3};
    const std::vector<double> values{9.0, 9.5};

    SECTION("set one") {
        couplings.set_coupling_value(1, 2, 9.0);
        REQUIRE(model->formulas().contains("GL(3,10)"));
    }
    SECTION("set many") {
        REQUIRE(couplings.set_values(first, second, values).accepted == 2U);
        REQUIRE_FALSE(model->formulas().contains("GL(3,10)"));
    }
    SECTION("add many") {
        REQUIRE(
            model->add_conductive_couplings(first, second, values).accepted ==
            2U);
        REQUIRE_FALSE(model->formulas().contains("GL(3,10)"));
    }
    REQUIRE_FALSE(model->formulas().contains("GL(1,2)"));
    model->formulas().apply_formulas();
    REQUIRE(couplings.get_coupling_value(1, 2) == 9.0);
}

TEST_CASE("a file value leaves a file and a user formula in place",
          "[couplings][producers][formulas]") {
    const Model model = make_generated_model();
    add_generated(*model, 1, 2, "0.75", Origin::esatan_tmm_reader);
    model->formulas().add_formula("GL(2,3)", "0.5");
    auto& couplings = model->conductive_couplings();
    const std::vector<NodeNum> first{1, 2};
    const std::vector<NodeNum> second{2, 3};
    const std::vector<double> values{9.0, 9.5};
    REQUIRE(couplings.set_values(first, second, values, Origin::etms_reader)
                .accepted == 2U);
    REQUIRE(model->formulas().contains("GL(1,2)"));
    REQUIRE(model->formulas().contains("GL(2,3)"));
    REQUIRE(couplings.source(1, 2) == Origin::etms_reader);
}

TEST_CASE("a user formula stays under a user value",
          "[couplings][producers][formulas]") {
    const Model model = make_generated_model();
    model->formulas().add_formula("GL(1,2)", "0.5");
    model->formulas().add_formula("GL(2,3)", "0.25");
    auto& couplings = model->conductive_couplings();
    const std::vector<NodeNum> first{1, 2, 3};
    const std::vector<NodeNum> second{2, 3, 10};
    const std::vector<double> values{9.0, 9.5, 8.0};

    SECTION("set one") { couplings.set_coupling_value(1, 2, 9.0); }
    SECTION("set many") {
        REQUIRE(couplings.set_values(first, second, values).accepted == 3U);
    }
    SECTION("add many") {
        REQUIRE(
            model->add_conductive_couplings(first, second, values).accepted ==
            3U);
    }
    REQUIRE(model->formulas().size() == 2U);
    REQUIRE(couplings.source(1, 2) == Origin::user);
    model->formulas().apply_formulas();
    REQUIRE(couplings.get_coupling_value(1, 2) == 0.5);
}

TEST_CASE("a write in a callback removes no formula",
          "[couplings][producers][formulas]") {
    const Model model = make_generated_model();
    model->formulas().add_formula("GL(1,2)", "0.5");
    add_generated(*model, 2, 3, "0.25", Origin::esatan_tmm_reader);
    auto& couplings = model->conductive_couplings();
    solve_with(model, [&] {
        couplings.set_coupling_value(1, 2, 7.0);
        couplings.set_coupling_value(2, 3, 7.5);
    });
    REQUIRE(model->formulas().size() == 2U);
    REQUIRE(couplings.source(2, 3) == Origin::conduction_builder);
}

TEST_CASE("a bulk user call keeps the formula of a coupling it leaves",
          "[couplings][producers][formulas]") {
    const Model model = make_generated_model();
    auto& couplings = model->conductive_couplings();
    const std::vector<NodeNum> first{1};
    const std::vector<NodeNum> second{2};
    const std::vector<double> values{9.0};
    REQUIRE(couplings.set_values(first, second, values, Origin::etms_reader)
                .accepted == 1U);
    add_generated(*model, 1, 2, "0.75", Origin::etms_reader);
    static_cast<void>(
        couplings.add_couplings(first, second, values, CouplingMerge::NEW));
    REQUIRE(model->formulas().contains("GL(1,2)"));
    REQUIRE(couplings.source(1, 2) == Origin::etms_reader);
}

TEST_CASE("a generated formula keeps off a value of a higher rank",
          "[couplings][producers][formulas]") {
    const Model model = make_generated_model();
    auto& couplings = model->conductive_couplings();
    couplings.set_coupling_value(1, 2, 9.0);
    const std::vector<NodeNum> first{2};
    const std::vector<NodeNum> second{3};
    const std::vector<double> values{8.0};
    REQUIRE(
        couplings.set_values(first, second, values, Origin::esatan_tmm_reader)
            .accepted == 1U);
    auto& network = model->network();
    const std::vector<GeneratedFormula> generated{
        {.target = Entity::gl(network, 1, 2), .expression = "0.5"},
        {.target = Entity::gl(network, 2, 3), .expression = "0.5"},
        {.target = Entity::gl(network, 3, 10), .expression = "0.5"}};

    SECTION("from the builder") {
        const auto report = model->formulas().add_generated_formulas(
            Origin::conduction_builder, generated);
        REQUIRE(report.kept_value == 2U);
        REQUIRE(report.added == 1U);
        REQUIRE_FALSE(model->formulas().contains("GL(2,3)"));
    }
    SECTION("from a file") {
        const auto report = model->formulas().add_generated_formulas(
            Origin::etms_reader, generated);
        REQUIRE(report.kept_value == 1U);
        REQUIRE(report.added == 2U);
        REQUIRE(model->formulas().contains("GL(2,3)"));
    }
    REQUIRE_FALSE(model->formulas().contains("GL(1,2)"));
    REQUIRE(model->formulas().contains("GL(3,10)"));
    model->formulas().apply_formulas();
    REQUIRE(couplings.get_coupling_value(1, 2) == 9.0);
}

TEST_CASE("a generated formula keeps off a user radiative coupling",
          "[couplings][producers][formulas]") {
    const Model model = make_traced_model();
    auto& network = model->network();
    const std::vector<GeneratedFormula> generated{
        {.target = Entity::gr(network, 1, 2), .expression = "0.5"},
        {.target = Entity::gr(network, 1, 3), .expression = "0.5"}};
    const auto report =
        model->formulas().add_generated_formulas(Origin::radiative, generated);
    REQUIRE(report.kept_value == 1U);
    REQUIRE(report.added == 1U);
    REQUIRE_FALSE(model->formulas().contains("GR(1,3)"));
}

TEST_CASE("evaluating a formula makes nothing a user value",
          "[couplings][producers][formulas]") {
    const Model model = make_generated_model();
    add_generated(*model, 1, 2, "0.5 + T1 / 1000");
    model->formulas().add_formula("GL(2,3)", "0.25 + T2 / 1000");
    model->formulas().add_callable_formula("GL(4,10)", [] { return 2.5; });
    auto& couplings = model->conductive_couplings();
    model->formulas().apply_formulas();
    REQUIRE(couplings.get_coupling_value(1, 2) == 0.8);
    REQUIRE(couplings.get_coupling_value(4, 10) == 2.5);
    require_all_generated(*model);

    solve_with(model, [] {});
    REQUIRE(couplings.get_coupling_value(1, 2) != 0.8);
    require_all_generated(*model);
    REQUIRE(model->formulas().size() == 3U);
}

TEST_CASE("a callback owns no coupling it writes",
          "[couplings][producers][formulas]") {
    const Model model = make_generated_model();
    add_generated(*model, 3, 10, "0.75");
    auto& couplings = model->conductive_couplings();
    const std::vector<NodeNum> first{1, 3};
    const std::vector<NodeNum> second{2, 10};
    const std::vector<double> values{8.0, 8.5};
    std::size_t written = 0;
    bool solving = true;
    solve_with(model, [&] {
        solving = solving && couplings.matrices().solving();
        written += couplings.set_values(first, second, values).accepted;
        couplings.set_coupling_value(4, 10, 7.0);
    });
    REQUIRE(written > 0U);
    REQUIRE(solving);
    REQUIRE_FALSE(couplings.matrices().solving());
    REQUIRE_FALSE(model->radiative_couplings().matrices().solving());
    require_all_generated(*model);
    REQUIRE(couplings.get_coupling_value(1, 2) == 8.0);
    REQUIRE(couplings.get_coupling_value(4, 10) == 7.0);
    REQUIRE(model->formulas().contains("GL(3,10)"));
}

TEST_CASE("a callback writes the value of a user coupling",
          "[couplings][producers]") {
    const Model model = make_generated_model();
    auto& couplings = model->conductive_couplings();
    couplings.set_coupling_value(2, 3, 6.0);
    solve_with(model, [&] { couplings.set_coupling_value(2, 3, 6.5); });
    REQUIRE(couplings.get_coupling_value(2, 3) == 6.5);
    REQUIRE(couplings.source(2, 3) == Origin::user);
}

TEST_CASE("a generated formula of a submodel node is found by its key",
          "[couplings][producers][formulas][submodels]") {
    ThermalMathematicalModel model("submodels");
    const SubmodelId panel = model.add_submodel("panel");
    for (const SubmodelId part : {ROOT_SUBMODEL, panel}) {
        for (NodeNum number = 1; number <= 2; ++number) {
            Node node(number);
            model.nodes().add_node(node, part);
        }
    }
    const std::vector<NodeNum> first{1};
    const std::vector<NodeNum> second{2};
    const std::vector<double> values{1.0};
    for (const SubmodelId part : {ROOT_SUBMODEL, panel}) {
        REQUIRE(model
                    .add_conductive_couplings(first, second, values,
                                              CouplingMerge::OVERWRITE, part,
                                              part, Origin::conduction_builder)
                    .accepted == 1U);
    }
    add_generated(model, 1, 2, "0.5");
    add_generated(model, Entity::gl(model.network(), 1, 2, panel, panel),
                  "0.75");
    REQUIRE(model.formulas().size() == 2U);
    model.conductive_couplings().set_coupling_value(2, 1, 3.0, panel, panel);
    REQUIRE(model.formulas().size() == 1U);
    REQUIRE(model.formulas().contains("GL(1,2)"));
}
