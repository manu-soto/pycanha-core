#include <H5Cpp.h>  // NOLINT(misc-include-cleaner)

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>  // NOLINT(misc-include-cleaner)
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/io/esatan.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/solvers/steady_state.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/dense_time_series.hpp"
#include "pycanha-core/thermaldata/named_constants.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/conductivecouplings.hpp"
#include "pycanha-core/tmm/node.hpp"
#include "pycanha-core/tmm/nodes.hpp"
#include "pycanha-core/tmm/nodesources.hpp"
#include "pycanha-core/tmm/radiativecouplings.hpp"
#include "pycanha-core/tmm/submodels.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"

namespace {

// A copy of the transient .TMD file with some of its columns of node
// quantities named otherwise.
// NOLINTBEGIN(misc-include-cleaner): of the umbrella header of HDF5.
std::filesystem::path with_columns_renamed(
    const std::filesystem::path& source,
    const std::vector<std::pair<std::string, std::string>>& renamed) {
    auto path = std::filesystem::temp_directory_path() / "pycanha_columns.TMD";
    std::filesystem::copy_file(
        source, path, std::filesystem::copy_options::overwrite_existing);
    const H5::H5File file(path.string(), H5F_ACC_RDWR);
    const H5::DataSet dataset =
        file.openDataSet("AnalysisSet1/thermalNodesRealAttributes");
    const H5::StrType type = dataset.getStrType();
    const std::size_t width = type.getSize();
    const auto count =
        static_cast<std::size_t>(dataset.getSpace().getSimpleExtentNpoints());
    std::string names(count * width, ' ');
    dataset.read(names.data(), type);
    std::string written = names;
    for (auto [from, to] : renamed) {
        const auto place = names.find(from);
        REQUIRE(place != std::string::npos);
        to.resize(width, ' ');
        written.replace(place, width, to);
    }
    dataset.write(written.data(), type);
    return path;
}

// A copy of a .TMD file whose second linear conductor joins the nodes of the
// first, in the other order, and that has no radiative conductors.
std::filesystem::path with_parallel_conductors(
    const std::filesystem::path& source) {
    auto path = std::filesystem::temp_directory_path() / "pycanha_parallel.TMD";
    std::filesystem::copy_file(
        source, path, std::filesystem::copy_options::overwrite_existing);
    const H5::H5File file(path.string(), H5F_ACC_RDWR);
    const H5::Group group = file.openGroup("AnalysisSet1");
    const H5::DataSet links = group.openDataSet("conductorsGL");
    std::array<hsize_t, 2> size{};
    links.getSpace().getSimpleExtentDims(size.data(), nullptr);
    std::vector<int> table(size[0] * size[1]);
    links.read(table.data(), H5::PredType::NATIVE_INT);
    table[size[1]] = table[1];
    table[size[1] + 1U] = table[0];
    links.write(table.data(), H5::PredType::NATIVE_INT);
    group.unlink("conductorsGR");
    return path;
}

// A node of a file: its number there, and its number and submodel in a copy.
struct Place {
    pycanha::NodeNum original;
    pycanha::NodeNum number;
    std::string submodel;
};

// A copy of a .TMD file whose nodes are numbered from 1 in each of three
// models: the main one, PANEL below it (or `below_main`) and EDGE below PANEL.
std::pair<std::filesystem::path, std::vector<Place>> with_submodels(
    const std::filesystem::path& source,
    const std::array<char, 8>& below_main = {'P', 'A', 'N', 'E', 'L', ' ', ' ',
                                             ' '}) {
    // A file for each name: two tests may run at the same time.
    const std::string name(below_main.begin(),
                           std::ranges::find(below_main, ' '));
    auto path = std::filesystem::temp_directory_path() /
                ("pycanha_submodels_" + name + ".TMD");
    std::filesystem::copy_file(
        source, path, std::filesystem::copy_options::overwrite_existing);
    const H5::H5File file(path.string(), H5F_ACC_RDWR);
    const H5::Group group = file.openGroup("AnalysisSet1");
    const H5::DataSet nodes = group.openDataSet("thermalNodes");
    const auto count =
        static_cast<std::size_t>(nodes.getSpace().getSimpleExtentNpoints()) /
        2U;
    std::vector<int> table(count * 2U);
    nodes.read(table.data(), H5::PredType::NATIVE_INT);
    constexpr std::size_t per_model = 40;
    const std::array<std::string, 3> names{"root", "panel", "panel__edge"};
    std::vector<Place> places;
    for (std::size_t row = 0; row < count; ++row) {
        const std::size_t model = row / per_model;
        const auto number = static_cast<int>(row % per_model) + 1;
        places.push_back({.original = table[2U * row],
                          .number = number,
                          .submodel = names.at(model)});
        table[2U * row] = number;
        table[(2U * row) + 1U] = static_cast<int>(model) + 1;
    }
    nodes.write(table.data(), H5::PredType::NATIVE_INT);

    struct Row {
        std::array<char, 8> name;
        int parent;
    };
    const std::array<Row, 3> rows{
        Row{.name = {'M', 'A', 'I', 'N', ' ', ' ', ' ', ' '}, .parent = 0},
        Row{.name = below_main, .parent = 1},
        Row{.name = {'E', 'D', 'G', 'E', ' ', ' ', ' ', ' '}, .parent = 2}};
    const H5::CompType type(sizeof(Row));
    type.insertMember("modelName", HOFFSET(Row, name),
                      H5::StrType(H5::PredType::C_S1, rows[0].name.size()));
    type.insertMember("parentId", HOFFSET(Row, parent),
                      H5::PredType::NATIVE_INT);
    group.unlink("models");
    const hsize_t length = rows.size();
    group.createDataSet("models", type, H5::DataSpace(1, &length))
        .write(rows.data(), type);
    return {path, places};
}
// NOLINTEND(misc-include-cleaner)

// The iteration limit and the convergence tolerance [K] of a solver.
pycanha::solvers::Settings iteration_settings(int max_iterations,
                                              double tolerance) {
    pycanha::solvers::Settings settings;
    settings.max_iterations = max_iterations;
    settings.tolerance = tolerance;
    return settings;
}

std::filesystem::path get_esatan_data_dir() {
    const std::filesystem::path this_file(__FILE__);
    const std::filesystem::path test_root =
        this_file.parent_path().parent_path().parent_path();
    return test_root / "data" / "esatan";
}

std::filesystem::path get_reference_tmd_path() {
    return get_esatan_data_dir() / "DISCTR_TRANSIENT.TMD";
}

std::filesystem::path get_steady_tmd_path() {
    return get_esatan_data_dir() / "DISCTR_STEADY.TMD";
}

// Trims ESATAN space padding from a fixed-width character value. Numeric
// values are right-justified (leading spaces), text values are left-justified
// (trailing spaces), so strip both sides.
std::string_view trim_spaces(std::string_view value) {
    while (!value.empty() && (value.front() == ' ')) {
        value.remove_prefix(1);
    }
    while (!value.empty() && (value.back() == ' ')) {
        value.remove_suffix(1);
    }
    return value;
}

std::unordered_map<pycanha::Index, pycanha::Index> build_column_lookup(
    const std::vector<pycanha::Index>& node_numbers) {
    std::unordered_map<pycanha::Index, pycanha::Index> lookup;
    lookup.reserve(node_numbers.size());

    for (std::size_t i = 0; i < node_numbers.size(); ++i) {
        lookup.emplace(node_numbers[i], static_cast<pycanha::Index>(i));
    }

    return lookup;
}

void require_monotonic_times(const pycanha::DenseTimeSeries& series) {
    for (pycanha::Index i = 1; i < series.num_timesteps(); ++i) {
        REQUIRE(series.times()(i) >= series.times()(i - 1));
    }
}

void require_default_transient_series(
    const pycanha::DataModel& model,
    const std::vector<pycanha::Index>& node_numbers) {
    for (const auto attribute :
         {pycanha::DataModelAttribute::T, pycanha::DataModelAttribute::C,
          pycanha::DataModelAttribute::QA, pycanha::DataModelAttribute::QE,
          pycanha::DataModelAttribute::QI, pycanha::DataModelAttribute::QR,
          pycanha::DataModelAttribute::QS}) {
        const auto& series = model.get_dense_attribute(attribute);
        REQUIRE(series.num_timesteps() > 1);
        REQUIRE(series.num_columns() ==
                static_cast<pycanha::Index>(node_numbers.size()));
        require_monotonic_times(series);
    }
}
}  // namespace

TEST_CASE("ESATANReader can import real TMD and model is solvable",
          "[tmm][esatan]") {
    const std::filesystem::path reference_tmd_path = get_reference_tmd_path();
    REQUIRE(std::filesystem::exists(reference_tmd_path));

    auto model = std::make_shared<pycanha::ThermalMathematicalModel>(
        "esatan-real-file-smoke-test");
    pycanha::ESATANReader reader(*model);
    REQUIRE_NOTHROW(reader.read_tmd(reference_tmd_path.string()));

    REQUIRE(model->nodes().get_num_nodes() > 0);

    pycanha::solvers::steady::SteadyState solver(model);
    solver.set_settings(iteration_settings(2, 1.0));

    REQUIRE_NOTHROW(solver.initialize());
    REQUIRE(solver.is_initialized());
    REQUIRE_NOTHROW(solver.solve());
}

TEST_CASE("read_tmd_transient imports default transient node attributes",
          "[tmm][esatan][thermaldata]") {
    const std::filesystem::path reference_tmd_path = get_reference_tmd_path();
    REQUIRE(std::filesystem::exists(reference_tmd_path));

    pycanha::ThermalData thermal_data;
    const auto node_numbers = pycanha::read_tmd_transient(
        reference_tmd_path.string(), thermal_data, "transient");

    REQUIRE(!node_numbers.empty());
    REQUIRE(thermal_data.models().has_model("transient"));
    require_default_transient_series(
        thermal_data.models().get_model("transient"), node_numbers);
}

TEST_CASE(
    "read_tmd_transient temperature matches steady-state import at the "
    "first timestep",
    "[tmm][esatan][thermaldata]") {
    const std::filesystem::path reference_tmd_path = get_reference_tmd_path();
    REQUIRE(std::filesystem::exists(reference_tmd_path));

    auto model = std::make_shared<pycanha::ThermalMathematicalModel>(
        "esatan-transient-cross-check");
    pycanha::ESATANReader reader(*model);
    REQUIRE_NOTHROW(reader.read_tmd(reference_tmd_path.string()));

    pycanha::ThermalData thermal_data;
    const auto node_numbers = pycanha::read_tmd_transient(
        reference_tmd_path.string(), thermal_data, "transient");
    const auto column_lookup = build_column_lookup(node_numbers);
    const auto& temperature_series =
        thermal_data.models().get_model("transient").T();

    for (pycanha::Index i = 0; i < model->nodes().get_num_nodes(); ++i) {
        pycanha::Node node = model->nodes().get_node_from_idx(i);
        const auto iterator = column_lookup.find(node.get_node_num());
        REQUIRE(iterator != column_lookup.end());
        REQUIRE(temperature_series.values()(0, iterator->second) ==
                Catch::Approx(node.get_T()));
    }
}

TEST_CASE("read_tmd_transient preserves inactive nodes in returned columns",
          "[tmm][esatan][thermaldata]") {
    const std::filesystem::path reference_tmd_path = get_reference_tmd_path();
    REQUIRE(std::filesystem::exists(reference_tmd_path));

    auto model = std::make_shared<pycanha::ThermalMathematicalModel>(
        "esatan-inactive-node-check");
    pycanha::ESATANReader reader(*model);
    REQUIRE_NOTHROW(reader.read_tmd(reference_tmd_path.string()));

    pycanha::ThermalData thermal_data;
    const auto node_numbers = pycanha::read_tmd_transient(
        reference_tmd_path.string(), thermal_data, "transient");

    REQUIRE(node_numbers.size() == 103U);
    REQUIRE(model->nodes().get_num_nodes() == 102);

    const auto& temperature_series =
        thermal_data.models().get_model("transient").T();
    REQUIRE(temperature_series.num_columns() ==
            static_cast<pycanha::Index>(node_numbers.size()));
}

TEST_CASE("a .TMD file with a submodel named ROOT is refused",
          "[tmm][esatan][submodels]") {
    const auto path = with_submodels(get_steady_tmd_path(),
                                     {'R', 'O', 'O', 'T', ' ', ' ', ' ', ' '})
                          .first;
    pycanha::ThermalMathematicalModel model("submodels");
    REQUIRE_THROWS_AS(pycanha::ESATANReader(model).read_tmd(path.string()),
                      std::runtime_error);
    REQUIRE(model.nodes().get_num_nodes() == 0);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
TEST_CASE("a .TMD file whose submodels share node numbers keeps every node",
          "[tmm][esatan][submodels]") {
    const auto source = get_steady_tmd_path();
    const auto [path, places] = with_submodels(source);
    pycanha::ThermalMathematicalModel flat("flat");
    pycanha::ESATANReader(flat).read_tmd(source.string());
    pycanha::ThermalMathematicalModel model("submodels");
    pycanha::ESATANReader(model).read_tmd(path.string());

    REQUIRE(flat.submodel_ids().size() == 1U);
    REQUIRE(model.nodes().get_num_nodes() == flat.nodes().get_num_nodes());
    std::unordered_map<pycanha::NodeNum, const Place*> place_of;
    for (const Place& place : places) {
        place_of.emplace(place.original, &place);
    }
    const auto submodel_of = [&model](const Place& place) {
        const auto submodel = model.submodel_id(place.submodel);
        REQUIRE(submodel.has_value());
        return submodel.value_or(pycanha::ROOT_SUBMODEL);
    };
    for (const Place& place : places) {
        if (flat.nodes().is_node(place.original)) {
            REQUIRE(model.nodes().get_T(place.number, submodel_of(place)) ==
                    flat.nodes().get_T(place.original));
        }
    }
    const auto same_couplings = [&](auto& expected, auto& got) {
        const auto arrays = expected.to_arrays();
        REQUIRE(got.to_arrays_sm().values.size() == arrays.values.size());
        for (std::size_t i = 0; i < arrays.values.size(); ++i) {
            const Place& one = *place_of.at(arrays.node_1[i]);
            const Place& other = *place_of.at(arrays.node_2[i]);
            REQUIRE(got.get_coupling_value(
                        one.number, other.number, submodel_of(one),
                        submodel_of(other)) == arrays.values[i]);
        }
        return arrays.values.size();
    };
    REQUIRE(same_couplings(flat.conductive_couplings(),
                           model.conductive_couplings()) > 100U);
    REQUIRE(same_couplings(flat.radiative_couplings(),
                           model.radiative_couplings()) > 1000U);

    pycanha::ThermalData thermal_data;
    static_cast<void>(
        pycanha::read_tmd_transient(path.string(), thermal_data, "run"));
    const auto& data = thermal_data.models().get_model("run");
    for (std::size_t column = 0; column < places.size(); ++column) {
        REQUIRE(data.node_numbers()[column] == places[column].number);
        const auto id = std::to_underlying(data.node_submodels()[column]);
        REQUIRE(data.submodel_names().at(id) == places[column].submodel);
    }
    std::filesystem::remove(path);
}

TEST_CASE("the parallel conductors of a .TMD file are added", "[tmm][esatan]") {
    const auto source = get_steady_tmd_path();
    const auto path = with_parallel_conductors(source);
    pycanha::ThermalMathematicalModel whole("whole");
    pycanha::ESATANReader(whole).read_tmd(source.string());
    pycanha::ThermalMathematicalModel model("parallel");
    pycanha::ESATANReader(model).read_tmd(path.string());
    std::filesystem::remove(path);

    const auto expected = whole.conductive_couplings().to_arrays();
    const auto got = model.conductive_couplings().to_arrays();
    REQUIRE(got.values.size() == expected.values.size() - 1U);
    REQUIRE(std::accumulate(got.values.begin(), got.values.end(), 0.0) ==
            Catch::Approx(std::accumulate(expected.values.begin(),
                                          expected.values.end(), 0.0)));
    REQUIRE(model.radiative_couplings().to_arrays().values.empty());
}

TEST_CASE("read_tmd_transient can load only requested attributes",
          "[tmm][esatan][thermaldata]") {
    const std::filesystem::path reference_tmd_path = get_reference_tmd_path();
    REQUIRE(std::filesystem::exists(reference_tmd_path));

    pycanha::ThermalData thermal_data;
    const auto node_numbers = pycanha::read_tmd_transient(
        reference_tmd_path.string(), thermal_data, "single",
        /*overwrite=*/false, {pycanha::DataModelAttribute::T});

    REQUIRE(!node_numbers.empty());
    const auto& model_data = thermal_data.models().get_model("single");
    REQUIRE(model_data.T().num_timesteps() > 0);
    REQUIRE(model_data.C().num_timesteps() == 0);
    REQUIRE(model_data.QA().num_timesteps() == 0);
    REQUIRE(model_data.QE().num_timesteps() == 0);
    REQUIRE(model_data.QI().num_timesteps() == 0);
    REQUIRE(model_data.QR().num_timesteps() == 0);
    REQUIRE(model_data.QS().num_timesteps() == 0);
}

TEST_CASE("The columns of a .TMD file are found by their names",
          "[tmm][esatan][thermaldata]") {
    using pycanha::DataModelAttribute;
    const std::filesystem::path reference = get_reference_tmd_path();
    REQUIRE(std::filesystem::exists(reference));

    SECTION("whatever their order") {
        const auto path = with_columns_renamed(
            reference, {{"Capacitance", "Area"}, {"Area", "Capacitance"}});
        pycanha::ThermalData data;
        const std::vector<DataModelAttribute> both{DataModelAttribute::C,
                                                   DataModelAttribute::A};
        static_cast<void>(pycanha::read_tmd_transient(
            reference.string(), data, "whole", /*overwrite=*/false, both));
        const auto numbers = pycanha::read_tmd_transient(
            path.string(), data, "exchanged", /*overwrite=*/false, both);
        const auto& whole = data.models().get_model("whole");
        const auto& exchanged = data.models().get_model("exchanged");
        const auto& area = whole.get_dense_attribute(DataModelAttribute::A);
        REQUIRE(area.values() != whole.C().values());
        CHECK(exchanged.C().values() == area.values());
        CHECK(exchanged.get_dense_attribute(DataModelAttribute::A).values() ==
              whole.C().values());

        pycanha::ThermalMathematicalModel model("exchanged");
        pycanha::ESATANReader(model).read_tmd(path.string());
        const auto node = static_cast<pycanha::NodeNum>(numbers.front());
        CHECK(model.nodes().get_C(node) == area.values()(0, 0));
        CHECK(model.nodes().get_a(node) == whole.C().values()(0, 0));
        std::filesystem::remove(path);
    }
    SECTION("and one the file does not hold is refused by its name") {
        const auto path =
            with_columns_renamed(reference, {{"Capacitance", "Another"}});
        pycanha::ThermalData data;
        CHECK_THROWS_WITH(
            pycanha::read_tmd_transient(path.string(), data, "part"),
            Catch::Matchers::ContainsSubstring("holds no Capacitance"));
        CHECK_FALSE(data.models().has_model("part"));
        std::filesystem::remove(path);
    }
}

TEST_CASE("read_tmd_transient rejects unsupported JAC attribute",
          "[tmm][esatan][thermaldata]") {
    const std::filesystem::path reference_tmd_path = get_reference_tmd_path();
    REQUIRE(std::filesystem::exists(reference_tmd_path));

    pycanha::ThermalData thermal_data;
    REQUIRE_THROWS_AS(
        pycanha::read_tmd_transient(
            reference_tmd_path.string(), thermal_data, "jac",
            /*overwrite=*/false, {pycanha::DataModelAttribute::JAC}),
        std::invalid_argument);
}

TEST_CASE("read_tmd_transient throws before writing when overwrite is disabled",
          "[tmm][esatan][thermaldata]") {
    const std::filesystem::path reference_tmd_path = get_reference_tmd_path();
    REQUIRE(std::filesystem::exists(reference_tmd_path));

    pycanha::ThermalData thermal_data;
    pycanha::DataModel existing_model({1});
    existing_model.QS().resize(1, 1);
    existing_model.QS().times()(0) = 42.0;
    existing_model.QS().values()(0, 0) = 99.0;
    thermal_data.models().add_model("case", std::move(existing_model));

    REQUIRE_THROWS_AS(pycanha::read_tmd_transient(reference_tmd_path.string(),
                                                  thermal_data, "case"),
                      std::runtime_error);

    const auto& model_data = thermal_data.models().get_model("case");
    REQUIRE(model_data.T().num_timesteps() == 0);
    REQUIRE(model_data.C().num_timesteps() == 0);
    REQUIRE(model_data.QS().num_timesteps() == 1);
    REQUIRE(model_data.QS().num_columns() == 1);
    REQUIRE(model_data.QS().times()(0) == Catch::Approx(42.0));
    REQUIRE(model_data.QS().values()(0, 0) == Catch::Approx(99.0));
}

TEST_CASE("read_tmd_transient overwrites existing series when requested",
          "[tmm][esatan][thermaldata]") {
    const std::filesystem::path reference_tmd_path = get_reference_tmd_path();
    REQUIRE(std::filesystem::exists(reference_tmd_path));

    pycanha::ThermalData thermal_data;
    pycanha::DataModel existing_model({1});
    existing_model.QS().resize(1, 1);
    thermal_data.models().add_model("case", std::move(existing_model));

    const auto node_numbers = pycanha::read_tmd_transient(
        reference_tmd_path.string(), thermal_data, "case",
        /*overwrite=*/true);

    REQUIRE(thermal_data.models().has_model("case"));

    const auto& overwritten_series =
        thermal_data.models().get_model("case").QS();
    REQUIRE(overwritten_series.num_timesteps() > 1);
    REQUIRE(overwritten_series.num_columns() ==
            static_cast<pycanha::Index>(node_numbers.size()));
}

TEST_CASE("read_tmd_transient imports user-defined named constants",
          "[tmm][esatan][thermaldata]") {
    const std::filesystem::path reference_tmd_path = get_reference_tmd_path();
    REQUIRE(std::filesystem::exists(reference_tmd_path));

    pycanha::ThermalData thermal_data;
    REQUIRE_NOTHROW(pycanha::read_tmd_transient(reference_tmd_path.string(),
                                                thermal_data, "transient"));

    const auto& constants =
        thermal_data.models().get_model("transient").constants();

    const pycanha::Index num_timesteps = constants.num_timesteps();
    REQUIRE(num_timesteps == 101);
    const pycanha::Index last = num_timesteps - 1;

    // $REAL constants.
    REQUIRE(constants.real_names() ==
            std::vector<std::string>{"TIMECT", "TIME_REAL_CONST_1",
                                     "TIME_REAL_CONST_2"});
    REQUIRE(constants.real_values().rows() == num_timesteps);
    REQUIRE(constants.real_values().cols() == 3);
    REQUIRE(constants.real_values()(0, 0) == Catch::Approx(0.0));
    REQUIRE(constants.real_values()(0, 1) == Catch::Approx(-1.0));
    REQUIRE(constants.real_values()(0, 2) == Catch::Approx(0.0));
    REQUIRE(constants.real_values()(last, 1) == Catch::Approx(10000.0));
    REQUIRE(constants.real_values()(last, 2) == Catch::Approx(10001.0));

    // $INTEGER constants (faithful int64 storage).
    REQUIRE(constants.int_names() ==
            std::vector<std::string>{"TIME_INT_CONST_1", "TIME_INT_CONST_2"});
    REQUIRE(constants.int_values().rows() == num_timesteps);
    REQUIRE(constants.int_values().cols() == 2);
    REQUIRE(constants.int_values()(0, 0) == std::int64_t{-1});
    REQUIRE(constants.int_values()(0, 1) == std::int64_t{0});
    REQUIRE(constants.int_values()(last, 0) == std::int64_t{10001});
    REQUIRE(constants.int_values()(last, 1) == std::int64_t{0});

    // $CHARACTER constants (contiguous fixed-width storage).
    REQUIRE(constants.char_names() ==
            std::vector<std::string>{"TIME_CHAR_CONST_1", "TIME_CHAR_CONST_2"});
    REQUIRE(constants.char_width() > 0);
    REQUIRE(trim_spaces(constants.char_value(0, 0)) == "XXX_XXX_XXX_XXX");
    REQUIRE(trim_spaces(constants.char_value(last, 0)) == "10000.000");
    REQUIRE(trim_spaces(constants.char_value(last, 1)) == "10001.000");

    // Constants share the node-series time axis.
    REQUIRE(constants.times().size() ==
            thermal_data.models().get_model("transient").T().num_timesteps());
}

TEST_CASE("read_tmd_transient imports named constants from a steady file",
          "[tmm][esatan][thermaldata]") {
    const std::filesystem::path steady_tmd_path = get_steady_tmd_path();
    REQUIRE(std::filesystem::exists(steady_tmd_path));

    pycanha::ThermalData thermal_data;
    REQUIRE_NOTHROW(pycanha::read_tmd_transient(steady_tmd_path.string(),
                                                thermal_data, "steady"));

    const auto& constants =
        thermal_data.models().get_model("steady").constants();

    // Steady-state is a single-timestep transient holding the converged
    // snapshot values at time 0.
    REQUIRE(constants.num_timesteps() == 1);
    REQUIRE(constants.real_names() ==
            std::vector<std::string>{"TIMECT", "TIME_REAL_CONST_1",
                                     "TIME_REAL_CONST_2"});
    REQUIRE(constants.real_values().rows() == 1);
    REQUIRE(constants.real_values()(0, 1) == Catch::Approx(0.0));
    REQUIRE(constants.real_values()(0, 2) == Catch::Approx(1.0));
    REQUIRE(constants.int_values()(0, 0) == std::int64_t{1});
    REQUIRE(constants.int_values()(0, 1) == std::int64_t{0});
    REQUIRE(trim_spaces(constants.char_value(0, 0)) == "0.000");
    REQUIRE(trim_spaces(constants.char_value(0, 1)) == "1.000");
}

TEST_CASE("The TMD readers take the Stefan-Boltzmann constant of the file",
          "[tmm][esatan][thermaldata][stefan_boltzmann]") {
    // The StefanBoltzmann attribute of both reference files: the constant
    // of their decks, kept in single precision.
    constexpr double file_sigma = 5.670374392252597e-08;
    REQUIRE(file_sigma != pycanha::STF_BOLTZ);

    auto model =
        std::make_shared<pycanha::ThermalMathematicalModel>("esatan-sigma");
    pycanha::ESATANReader reader(*model);
    reader.read_tmd(get_steady_tmd_path().string());
    REQUIRE(model->stefan_boltzmann() == file_sigma);

    pycanha::ThermalData thermal_data;
    static_cast<void>(pycanha::read_tmd_transient(
        get_reference_tmd_path().string(), thermal_data, "transient"));
    REQUIRE(thermal_data.models().get_model("transient").stefan_boltzmann() ==
            file_sigma);
}

TEST_CASE("a TMD file makes its nodes and every value of them",
          "[tmm][esatan][sources]") {
    auto model =
        std::make_shared<pycanha::ThermalMathematicalModel>("esatan-makers");
    pycanha::ESATANReader reader(*model);
    REQUIRE_NOTHROW(reader.read_tmd(get_reference_tmd_path().string()));
    const pycanha::Nodes& nodes = model->nodes();
    REQUIRE(nodes.get_num_nodes() > 0);
    for (const pycanha::NodeNum number : nodes.node_numbers()) {
        REQUIRE(nodes.owners(number) == pycanha::NodeOwners{.file = true});
        for (const pycanha::NodeAttribute attribute :
             {pycanha::NodeAttribute::T, pycanha::NodeAttribute::C,
              pycanha::NodeAttribute::QS, pycanha::NodeAttribute::FX}) {
            REQUIRE(nodes.source(number, attribute) ==
                    pycanha::Origin::esatan_tmm_reader);
        }
    }
}
