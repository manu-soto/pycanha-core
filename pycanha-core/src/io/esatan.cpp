#include "pycanha-core/io/esatan.hpp"

// HDF5 C++ API symbols are provided through umbrella headers/macros.
// NOLINTBEGIN(misc-include-cleaner)
#include <H5Cpp.h>
#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/thermaldata/data_model.hpp"
#include "pycanha-core/thermaldata/named_constants.hpp"
#include "pycanha-core/thermaldata/thermaldata.hpp"
#include "pycanha-core/tmm/bulk.hpp"
#include "pycanha-core/tmm/thermalmathematicalmodel.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace pycanha {
namespace {

constexpr std::size_t k_num_real_node_attrs = 16;

enum class RealNodeAttrIndex : std::uint8_t {
    T = 0,
    C = 1,
    QA = 2,
    QE = 3,
    QI = 4,
    QR = 5,
    QS = 6,
    A = 7,
    APH = 8,
    EPS = 9,
    FX = 13,
    FY = 14,
    FZ = 15,
};

// The name of each quantity of the nodes, at the column it has in a file that
// holds them all.
constexpr std::array<std::string_view, k_num_real_node_attrs> k_node_quantities{
    "Temperature",
    "Capacitance",
    "Total_Albedo_Heat_Source",
    "Total_Earth_Heat_Source",
    "Total_Internal_Heat_Source",
    "Total_Rest_Heat_Source",
    "Total_Solar_Heat_Source",
    "Area",
    "Solar_Absorptivity",
    "Infra-Red_Emissivity",
    "Incident_Albedo_Heat_Source",
    "Incident_Earth_Heat_Source",
    "Incident_Solar_Heat_Source",
    "X_Coordinate",
    "Y_Coordinate",
    "Z_Coordinate"};

struct TMDNodeAttributeInfo {
    RealNodeAttrIndex attr_index;
};

// The columns of the active nodes of one type, as a .TMD file gives them.
struct TmdNodeColumns {
    std::vector<NodeNum> numbers;
    std::vector<double> t;
    std::vector<double> c;
    std::vector<double> qs;
    std::vector<double> qa;
    std::vector<double> qe;
    std::vector<double> qi;
    std::vector<double> qr;
    std::vector<double> a;
    std::vector<double> fx;
    std::vector<double> fy;
    std::vector<double> fz;
    std::vector<double> eps;
    std::vector<double> aph;

    // Appends node `row` of the file; `tabs` turns its temperature into
    // kelvin.
    template <typename Columns>
    void push(int number, const Columns& attrs, std::size_t row, double tabs) {
        const auto at = [&attrs, row](RealNodeAttrIndex index) {
            return attrs.at(static_cast<std::size_t>(index)).at(row);
        };
        numbers.push_back(number);
        t.push_back(at(RealNodeAttrIndex::T) + tabs);
        c.push_back(at(RealNodeAttrIndex::C));
        qs.push_back(at(RealNodeAttrIndex::QS));
        qa.push_back(at(RealNodeAttrIndex::QA));
        qe.push_back(at(RealNodeAttrIndex::QE));
        qi.push_back(at(RealNodeAttrIndex::QI));
        qr.push_back(at(RealNodeAttrIndex::QR));
        a.push_back(at(RealNodeAttrIndex::A));
        fx.push_back(at(RealNodeAttrIndex::FX));
        fy.push_back(at(RealNodeAttrIndex::FY));
        fz.push_back(at(RealNodeAttrIndex::FZ));
        eps.push_back(at(RealNodeAttrIndex::EPS));
        aph.push_back(at(RealNodeAttrIndex::APH));
    }

    // The batch of these nodes, of type `type`, made by the reader.
    [[nodiscard]] NodeBatch batch(char type) const {
        return NodeBatch{.type = type,
                         .numbers = numbers,
                         .temperature = t,
                         .capacity = c,
                         .qs = qs,
                         .qa = qa,
                         .qe = qe,
                         .qi = qi,
                         .qr = qr,
                         .a = a,
                         .fx = fx,
                         .fy = fy,
                         .fz = fz,
                         .eps = eps,
                         .aph = aph,
                         .source = Origin::esatan_tmm_reader};
    }
};

TMDNodeAttributeInfo get_tmd_node_attribute_info(DataModelAttribute attribute) {
    switch (attribute) {
        case DataModelAttribute::T:
            return {RealNodeAttrIndex::T};
        case DataModelAttribute::C:
            return {RealNodeAttrIndex::C};
        case DataModelAttribute::QA:
            return {RealNodeAttrIndex::QA};
        case DataModelAttribute::QE:
            return {RealNodeAttrIndex::QE};
        case DataModelAttribute::QI:
            return {RealNodeAttrIndex::QI};
        case DataModelAttribute::QR:
            return {RealNodeAttrIndex::QR};
        case DataModelAttribute::QS:
            return {RealNodeAttrIndex::QS};
        case DataModelAttribute::A:
            return {RealNodeAttrIndex::A};
        case DataModelAttribute::APH:
            return {RealNodeAttrIndex::APH};
        case DataModelAttribute::EPS:
            return {RealNodeAttrIndex::EPS};
        case DataModelAttribute::FX:
            return {RealNodeAttrIndex::FX};
        case DataModelAttribute::FY:
            return {RealNodeAttrIndex::FY};
        case DataModelAttribute::FZ:
            return {RealNodeAttrIndex::FZ};
        case DataModelAttribute::KL:
        case DataModelAttribute::KR:
        case DataModelAttribute::JAC:
            break;
    }

    throw std::invalid_argument("Unsupported TMD node attribute.");
}

double read_tabs(const H5::Group& analysis_group) {
    if (!analysis_group.attrExists("TAbs")) {
        throw std::runtime_error("AnalysisSet1 is missing the TAbs attribute.");
    }

    const H5::Attribute tabs_attribute = analysis_group.openAttribute("TAbs");
    double tabs = 0.0;
    tabs_attribute.read(H5::PredType::NATIVE_DOUBLE, &tabs);
    return tabs;
}

// The Stefan-Boltzmann constant the analysis used, when the file has it.
std::optional<double> read_stefan_boltzmann(const H5::Group& analysis_group) {
    if (!analysis_group.attrExists("StefanBoltzmann")) {
        return std::nullopt;
    }

    const H5::Attribute attribute =
        analysis_group.openAttribute("StefanBoltzmann");
    double value = 0.0;
    attribute.read(H5::PredType::NATIVE_DOUBLE, &value);
    return value;
}

void validate_transient_model_request(
    const ThermalData& thermal_data, const std::string& model_name,
    bool overwrite, const std::vector<DataModelAttribute>& attributes) {
    std::unordered_set<DataModelAttribute> requested_attributes;
    requested_attributes.reserve(attributes.size());

    const auto has_duplicates = std::ranges::any_of(
        attributes, [&requested_attributes](const auto attribute) {
            return !requested_attributes.insert(attribute).second;
        });
    if (has_duplicates) {
        throw std::invalid_argument("Duplicate TMD node attribute requested.");
    }

    if (!overwrite && thermal_data.models().has_model(model_name)) {
        throw std::runtime_error("Data model '" + model_name +
                                 "' already exists.");
    }
}

void require_rank(const H5::DataSet& dataset, int expected_rank,
                  const std::string& dataset_name) {
    const int num_dims = dataset.getSpace().getSimpleExtentNdims();
    if (num_dims != expected_rank) {
        throw std::runtime_error("Unexpected rank for dataset '" +
                                 dataset_name + "'.");
    }
}

std::vector<int> read_int_column_2d(H5::DataSet& dataset, hsize_t column_index,
                                    const std::string& dataset_name) {
    require_rank(dataset, 2, dataset_name);

    const H5::DataSpace file_space = dataset.getSpace();
    std::array<hsize_t, 2> dims{0, 0};
    file_space.getSimpleExtentDims(dims.data(), nullptr);

    const hsize_t num_rows = dims[0];
    if (column_index >= dims[1]) {
        throw std::runtime_error("Column index out of bounds in dataset '" +
                                 dataset_name + "'.");
    }

    std::vector<int> out(num_rows);
    if (num_rows == 0) {
        return out;
    }

    const std::array<hsize_t, 2> count{num_rows, 1};
    const std::array<hsize_t, 2> offset{0, column_index};
    file_space.selectHyperslab(H5S_SELECT_SET, count.data(), offset.data());

    const H5::DataSpace mem_space(1, &num_rows);
    dataset.read(out.data(), H5::PredType::NATIVE_INT, mem_space, file_space);
    return out;
}

std::vector<double> read_double_attr_3d(H5::DataSet& dataset,
                                        hsize_t attr_index,
                                        const std::string& dataset_name) {
    require_rank(dataset, 3, dataset_name);

    const H5::DataSpace file_space = dataset.getSpace();
    std::array<hsize_t, 3> dims{0, 0, 0};
    file_space.getSimpleExtentDims(dims.data(), nullptr);

    const hsize_t num_nodes = dims[1];
    if (attr_index >= dims[2]) {
        throw std::runtime_error("Attribute index out of bounds in dataset '" +
                                 dataset_name + "'.");
    }

    std::vector<double> out(num_nodes);
    if (num_nodes == 0) {
        return out;
    }

    const std::array<hsize_t, 3> count{1, num_nodes, 1};
    const std::array<hsize_t, 3> offset{0, 0, attr_index};
    file_space.selectHyperslab(H5S_SELECT_SET, count.data(), offset.data());

    const H5::DataSpace mem_space(1, &num_nodes);
    dataset.read(out.data(), H5::PredType::NATIVE_DOUBLE, mem_space,
                 file_space);
    return out;
}

std::vector<double> read_times(H5::DataSet& dataset,
                               const std::string& dataset_name) {
    require_rank(dataset, 1, dataset_name);

    const H5::DataSpace file_space = dataset.getSpace();
    hsize_t num_timesteps = 0;
    file_space.getSimpleExtentDims(&num_timesteps, nullptr);

    std::vector<double> out(num_timesteps);
    if (num_timesteps == 0) {
        return out;
    }

    const H5::DataSpace mem_space(1, &num_timesteps);
    dataset.read(out.data(), H5::PredType::NATIVE_DOUBLE, mem_space,
                 file_space);
    return out;
}

std::vector<double> read_double_attr_3d_all_timesteps(
    H5::DataSet& dataset, hsize_t attr_index, const std::string& dataset_name) {
    require_rank(dataset, 3, dataset_name);

    const H5::DataSpace file_space = dataset.getSpace();
    std::array<hsize_t, 3> dims{0, 0, 0};
    file_space.getSimpleExtentDims(dims.data(), nullptr);

    const hsize_t num_timesteps = dims[0];
    const hsize_t num_nodes = dims[1];
    if (attr_index >= dims[2]) {
        throw std::runtime_error("Attribute index out of bounds in dataset '" +
                                 dataset_name + "'.");
    }

    const hsize_t total_values = num_timesteps * num_nodes;
    std::vector<double> out(total_values);
    if (total_values == 0) {
        return out;
    }

    const std::array<hsize_t, 3> count{num_timesteps, num_nodes, 1};
    const std::array<hsize_t, 3> offset{0, 0, attr_index};
    file_space.selectHyperslab(H5S_SELECT_SET, count.data(), offset.data());

    const H5::DataSpace mem_space(1, &total_values);
    dataset.read(out.data(), H5::PredType::NATIVE_DOUBLE, mem_space,
                 file_space);
    return out;
}

std::vector<char> read_node_types(H5::DataSet& dataset,
                                  const std::string& dataset_name) {
    require_rank(dataset, 3, dataset_name);

    const H5::DataSpace file_space = dataset.getSpace();
    std::array<hsize_t, 3> dims{0, 0, 0};
    file_space.getSimpleExtentDims(dims.data(), nullptr);

    const hsize_t num_nodes = dims[1];
    if (dims[2] == 0) {
        throw std::runtime_error(
            "Node type dataset has empty third dimension.");
    }

    std::vector<char> out(num_nodes, 'D');
    if (num_nodes == 0) {
        return out;
    }

    const std::array<hsize_t, 3> count{1, num_nodes, 1};
    const std::array<hsize_t, 3> offset{0, 0, 0};
    file_space.selectHyperslab(H5S_SELECT_SET, count.data(), offset.data());

    const H5::DataSpace mem_space(1, &num_nodes);

    const H5::StrType string_type = dataset.getStrType();
    const std::size_t string_size = string_type.getSize();
    if (string_size == 0) {
        throw std::runtime_error("Node type strings have invalid size.");
    }

    std::string buffer;
    buffer.resize(num_nodes * string_size, '\0');
    dataset.read(buffer.data(), string_type, mem_space, file_space);

    for (hsize_t i = 0; i < num_nodes; ++i) {
        out[i] = buffer[i * string_size];
    }

    return out;
}

std::vector<int> map_index_links_to_node_numbers(
    const std::vector<int>& link_idx, const std::vector<int>& node_nums,
    const std::string& link_name) {
    std::vector<int> out;
    out.reserve(link_idx.size());

    for (const int idx_base1 : link_idx) {
        if (idx_base1 <= 0 || to_sizet(idx_base1) > node_nums.size()) {
            throw std::runtime_error("Invalid node index in link dataset '" +
                                     link_name + "'.");
        }
        out.push_back(node_nums[to_sizet(idx_base1 - 1)]);
    }

    return out;
}

bool link_exists(const H5::Group& group, const char* name) {
    return H5Lexists(group.getId(), name, H5P_DEFAULT) > 0;
}

// Extracts a logical string from a fixed-width buffer slice: stops at the
// first NUL terminator and strips ESATAN trailing-space padding.
std::string extract_fixed_string(std::string_view raw) {
    if (const auto nul = raw.find('\0'); nul != std::string_view::npos) {
        raw = raw.substr(0, nul);
    }
    while (!raw.empty() && (raw.back() == ' ')) {
        raw.remove_suffix(1);
    }
    return std::string(raw);
}

// The quantities of the nodes a file holds, in the order of the columns of
// thermalNodesRealData. A file may hold some of them only, as the one of
// DMPTMD with 'NODES(T, QI)'; one that does not name them holds them all.
std::vector<std::string> read_node_quantities(const H5::Group& analysis_group) {
    const char* const name = "thermalNodesRealAttributes";
    if (!link_exists(analysis_group, name)) {
        return {k_node_quantities.begin(), k_node_quantities.end()};
    }
    const H5::DataSet dataset = analysis_group.openDataSet(name);
    require_rank(dataset, 1, name);
    hsize_t count = 0;
    dataset.getSpace().getSimpleExtentDims(&count, nullptr);
    const H5::StrType type = dataset.getStrType();
    if (type.isVariableStr()) {
        throw std::runtime_error(
            "Dataset 'thermalNodesRealAttributes' does not hold fixed-width "
            "names.");
    }
    const std::size_t width = type.getSize();
    std::vector<char> buffer(count * width, '\0');
    std::vector<std::string> held;
    held.reserve(count);
    if (!buffer.empty()) {
        dataset.read(buffer.data(), type);
        for (std::size_t i = 0; i < count; ++i) {
            held.push_back(extract_fixed_string({&buffer[i * width], width}));
        }
    }
    return held;
}

// The column of a quantity among those a file holds, by its name.
hsize_t node_column(const std::vector<std::string>& held,
                    RealNodeAttrIndex quantity) {
    const auto name = k_node_quantities.at(static_cast<std::size_t>(quantity));
    const auto found = std::ranges::find(held, name);
    if (found == held.end()) {
        std::string message = "The .TMD file holds no " + std::string(name) +
                              " of its nodes, only";
        for (const auto& other : held) {
            message += " " + other;
        }
        throw std::runtime_error(message + ".");
    }
    return static_cast<hsize_t>(std::distance(held.begin(), found));
}

// Reads the "name" field of a compound (name, modelId) dataset such as
// userConstantsReal, returning one trimmed name per entry.
std::vector<std::string> read_constant_names(const H5::Group& group,
                                             const std::string& dataset_name) {
    const H5::DataSet dataset = group.openDataSet(dataset_name);

    const H5::DataSpace file_space = dataset.getSpace();
    hsize_t num_names = 0;
    file_space.getSimpleExtentDims(&num_names, nullptr);

    const H5::CompType file_type = dataset.getCompType();
    const auto name_member_index =
        static_cast<unsigned>(file_type.getMemberIndex("name"));
    const H5::StrType name_type = file_type.getMemberStrType(name_member_index);
    const std::size_t name_size = name_type.getSize();

    std::vector<std::string> names;
    names.reserve(num_names);
    if ((num_names == 0) || (name_size == 0)) {
        return names;
    }

    H5::CompType const mem_type(name_size);
    mem_type.insertMember("name", 0, name_type);

    std::vector<char> buffer(num_names * name_size, '\0');
    dataset.read(buffer.data(), mem_type);

    for (hsize_t i = 0; i < num_names; ++i) {
        names.emplace_back(
            extract_fixed_string({&buffer[i * name_size], name_size}));
    }
    return names;
}

std::vector<double> read_double_matrix_2d(const H5::DataSet& dataset,
                                          const std::string& dataset_name,
                                          hsize_t& num_rows,
                                          hsize_t& num_cols) {
    require_rank(dataset, 2, dataset_name);

    const H5::DataSpace file_space = dataset.getSpace();
    std::array<hsize_t, 2> dims{0, 0};
    file_space.getSimpleExtentDims(dims.data(), nullptr);
    num_rows = dims[0];
    num_cols = dims[1];

    std::vector<double> out(num_rows * num_cols);
    if (!out.empty()) {
        dataset.read(out.data(), H5::PredType::NATIVE_DOUBLE);
    }
    return out;
}

std::vector<std::int64_t> read_int64_matrix_2d(const H5::DataSet& dataset,
                                               const std::string& dataset_name,
                                               hsize_t& num_rows,
                                               hsize_t& num_cols) {
    require_rank(dataset, 2, dataset_name);

    const H5::DataSpace file_space = dataset.getSpace();
    std::array<hsize_t, 2> dims{0, 0};
    file_space.getSimpleExtentDims(dims.data(), nullptr);
    num_rows = dims[0];
    num_cols = dims[1];

    std::vector<std::int64_t> out(num_rows * num_cols);
    if (!out.empty()) {
        dataset.read(out.data(), H5::PredType::NATIVE_INT64);
    }
    return out;
}

// Reads a fixed-width string matrix into a contiguous (rows*cols*width) buffer,
// row-major by (row, column). Returns the per-element width via out param.
std::vector<char> read_char_matrix_2d(const H5::DataSet& dataset,
                                      const std::string& dataset_name,
                                      hsize_t& num_rows, hsize_t& num_cols,
                                      std::size_t& width) {
    require_rank(dataset, 2, dataset_name);

    const H5::DataSpace file_space = dataset.getSpace();
    std::array<hsize_t, 2> dims{0, 0};
    file_space.getSimpleExtentDims(dims.data(), nullptr);
    num_rows = dims[0];
    num_cols = dims[1];

    const H5::StrType string_type = dataset.getStrType();
    width = string_type.getSize();

    std::vector<char> out(num_rows * num_cols * width, '\0');
    if (!out.empty()) {
        dataset.read(out.data(), string_type);
    }
    return out;
}

void populate_constants(const H5::Group& analysis_group,
                        const H5::Group& data_group,
                        const std::vector<double>& time_values,
                        DataModel& model) {
    NamedConstants& constants = model.constants();

    const auto num_timesteps = static_cast<Index>(time_values.size());
    if (num_timesteps > 0) {
        constants.times() = Eigen::Map<const Eigen::VectorXd>(
            time_values.data(), num_timesteps);
    }

    if (link_exists(analysis_group, "userConstantsReal") &&
        link_exists(data_group, "userConstantsRealData")) {
        constants.real_names() =
            read_constant_names(analysis_group, "userConstantsReal");
        hsize_t rows = 0;
        hsize_t cols = 0;
        const auto values = read_double_matrix_2d(
            data_group.openDataSet("userConstantsRealData"),
            "userConstantsRealData", rows, cols);
        if (cols != constants.real_names().size()) {
            throw std::runtime_error(
                "Mismatch between userConstantsReal names and data.");
        }
        if (!values.empty()) {
            constants.real_values() =
                Eigen::Map<const NamedConstants::RealMatrix>(
                    values.data(), static_cast<Index>(rows),
                    static_cast<Index>(cols));
        }
    }

    if (link_exists(analysis_group, "userConstantsInteger") &&
        link_exists(data_group, "userConstantsIntegerData")) {
        constants.int_names() =
            read_constant_names(analysis_group, "userConstantsInteger");
        hsize_t rows = 0;
        hsize_t cols = 0;
        const auto values = read_int64_matrix_2d(
            data_group.openDataSet("userConstantsIntegerData"),
            "userConstantsIntegerData", rows, cols);
        if (cols != constants.int_names().size()) {
            throw std::runtime_error(
                "Mismatch between userConstantsInteger names and data.");
        }
        if (!values.empty()) {
            constants.int_values() =
                Eigen::Map<const NamedConstants::IntMatrix>(
                    values.data(), static_cast<Index>(rows),
                    static_cast<Index>(cols));
        }
    }

    if (link_exists(analysis_group, "userConstantsString") &&
        link_exists(data_group, "userConstantsStringData")) {
        constants.char_names() =
            read_constant_names(analysis_group, "userConstantsString");
        hsize_t rows = 0;
        hsize_t cols = 0;
        std::size_t width = 0;
        auto values = read_char_matrix_2d(
            data_group.openDataSet("userConstantsStringData"),
            "userConstantsStringData", rows, cols, width);
        if (cols != constants.char_names().size()) {
            throw std::runtime_error(
                "Mismatch between userConstantsString names and data.");
        }
        constants.set_char_storage(width, std::move(values));
    }
}

// The couplings of a file whose two nodes are active.
struct ActiveCouplings {
    std::vector<NodeNum> node_1;
    std::vector<NodeNum> node_2;
    std::vector<double> values;
};

ActiveCouplings active_couplings(
    const std::vector<int>& node_1, const std::vector<int>& node_2,
    const std::vector<double>& values,
    const std::unordered_set<int>& inactive_nodes) {
    ActiveCouplings active;
    active.node_1.reserve(values.size());
    active.node_2.reserve(values.size());
    active.values.reserve(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (inactive_nodes.contains(node_1[i]) ||
            inactive_nodes.contains(node_2[i])) {
            continue;
        }
        active.node_1.push_back(node_1[i]);
        active.node_2.push_back(node_2[i]);
        active.values.push_back(values[i]);
    }
    return active;
}

}  // namespace

std::vector<Index> read_tmd_transient(
    const std::string& filepath, ThermalData& thermal_data,
    const std::string& model_name, bool overwrite,
    const std::vector<DataModelAttribute>& attributes) {
    validate_transient_model_request(thermal_data, model_name, overwrite,
                                     attributes);

    const H5::H5File tmd_file(filepath, H5F_ACC_RDONLY);

    const H5::Group analysis_group = tmd_file.openGroup("AnalysisSet1");
    const H5::Group data_group = analysis_group.openGroup("DataGroup1");

    H5::DataSet nodes_dataset = analysis_group.openDataSet("thermalNodes");
    H5::DataSet node_real_data_dataset =
        data_group.openDataSet("thermalNodesRealData");
    H5::DataSet node_string_data_dataset =
        data_group.openDataSet("thermalNodesStringData");
    H5::DataSet times_dataset = data_group.openDataSet("times");
    const double tabs = read_tabs(analysis_group);
    const auto held = read_node_quantities(analysis_group);

    const std::vector<int> node_numbers =
        read_int_column_2d(nodes_dataset, 0, "thermalNodes");
    const std::vector<char> node_types =
        read_node_types(node_string_data_dataset, "thermalNodesStringData");

    if (node_numbers.size() != node_types.size()) {
        throw std::runtime_error(
            "Mismatch between thermalNodes and thermalNodesStringData sizes.");
    }

    const std::vector<double> time_values = read_times(times_dataset, "times");
    const auto num_timesteps = static_cast<Index>(time_values.size());
    const auto num_nodes = static_cast<Index>(node_numbers.size());

    std::vector<Index> model_node_numbers;
    model_node_numbers.reserve(node_numbers.size());
    std::ranges::transform(
        node_numbers, std::back_inserter(model_node_numbers),
        [](const auto node_number) { return to_idx(node_number); });

    DataModel model(std::move(model_node_numbers));
    if (const auto sigma = read_stefan_boltzmann(analysis_group)) {
        model.set_stefan_boltzmann(*sigma);
    }

    for (const auto attribute : attributes) {
        const auto info = get_tmd_node_attribute_info(attribute);
        const auto values = read_double_attr_3d_all_timesteps(
            node_real_data_dataset, node_column(held, info.attr_index),
            "thermalNodesRealData");

        auto& series = model.get_dense_attribute(attribute);
        series.resize(num_timesteps, num_nodes);
        if (num_timesteps > 0) {
            series.times() = Eigen::Map<const Eigen::VectorXd>(
                time_values.data(), num_timesteps);
        }
        if ((num_timesteps > 0) && (num_nodes > 0)) {
            const Eigen::Map<const DenseTimeSeries::MatrixType> values_map(
                values.data(), num_timesteps, num_nodes);
            series.values() = values_map;
        }
        if (attribute == DataModelAttribute::T) {
            series.values().array() += tabs;
        }
    }

    populate_constants(analysis_group, data_group, time_values, model);

    thermal_data.models().add_model(model_name, std::move(model));

    return thermal_data.models().get_model(model_name).node_numbers();
}

ESATANReader::ESATANReader(ThermalMathematicalModel& model) : _model(model) {}

void ESATANReader::read_tmd(const std::string& filepath) {
    const H5::H5File tmd_file(filepath, H5F_ACC_RDONLY);

    const H5::Group analysis_group = tmd_file.openGroup("AnalysisSet1");
    const H5::Group data_group = analysis_group.openGroup("DataGroup1");

    H5::DataSet nodes_dataset = analysis_group.openDataSet("thermalNodes");
    H5::DataSet gl_dataset = analysis_group.openDataSet("conductorsGL");
    H5::DataSet gr_dataset = analysis_group.openDataSet("conductorsGR");

    H5::DataSet node_real_data_dataset =
        data_group.openDataSet("thermalNodesRealData");
    H5::DataSet node_string_data_dataset =
        data_group.openDataSet("thermalNodesStringData");
    H5::DataSet gl_data_dataset = data_group.openDataSet("conductorDataGL");
    H5::DataSet gr_data_dataset = data_group.openDataSet("conductorDataGR");
    const double tabs = read_tabs(analysis_group);
    if (const auto sigma = read_stefan_boltzmann(analysis_group)) {
        _model.set_stefan_boltzmann(*sigma);
    }

    const std::vector<int> node_numbers =
        read_int_column_2d(nodes_dataset, 0, "thermalNodes");
    const std::vector<char> node_types =
        read_node_types(node_string_data_dataset, "thermalNodesStringData");

    if (node_numbers.size() != node_types.size()) {
        throw std::runtime_error(
            "Mismatch between thermalNodes and thermalNodesStringData sizes.");
    }

    const auto held = read_node_quantities(analysis_group);
    std::array<std::vector<double>, k_num_real_node_attrs> node_attrs;
    for (const auto quantity :
         {RealNodeAttrIndex::T, RealNodeAttrIndex::C, RealNodeAttrIndex::QA,
          RealNodeAttrIndex::QE, RealNodeAttrIndex::QI, RealNodeAttrIndex::QR,
          RealNodeAttrIndex::QS, RealNodeAttrIndex::A, RealNodeAttrIndex::APH,
          RealNodeAttrIndex::EPS, RealNodeAttrIndex::FX, RealNodeAttrIndex::FY,
          RealNodeAttrIndex::FZ}) {
        node_attrs.at(static_cast<std::size_t>(quantity)) = read_double_attr_3d(
            node_real_data_dataset, node_column(held, quantity),
            "thermalNodesRealData");
    }

    std::unordered_set<int> inactive_nodes;

    // The active nodes go in as two batches, diffusive and boundary, made by
    // the reader. A batch refuses every copy of a repeated number, so the
    // reader keeps the first copy of a node the file gives twice.
    TmdNodeColumns diffusive;
    TmdNodeColumns boundary;
    std::unordered_set<int> active_nodes;
    active_nodes.reserve(node_numbers.size());
    std::size_t repeated = 0;
    int first_repeated = 0;
    for (std::size_t i = 0; i < node_numbers.size(); ++i) {
        const int node_number = node_numbers[i];
        const char node_type = node_types[i];

        if (node_type == 'X') {
            inactive_nodes.insert(node_number);
            continue;
        }
        if (!active_nodes.insert(node_number).second) {
            if (repeated++ == 0) {
                first_repeated = node_number;
            }
            continue;
        }
        (node_type == 'B' ? boundary : diffusive)
            .push(node_number, node_attrs, i, tabs);
    }
    if (repeated > 0) {
        SPDLOG_LOGGER_WARN(pycanha::get_logger(),
                           "Read TMD {}: {} nodes given again, e.g. node {}; "
                           "the first copy of each is kept",
                           filepath, repeated, first_repeated);
    }
    static_cast<void>(_model.add_nodes(diffusive.batch('D')));
    static_cast<void>(_model.add_nodes(boundary.batch('B')));

    const std::vector<int> gl_idx_1 =
        read_int_column_2d(gl_dataset, 0, "conductorsGL");
    const std::vector<int> gl_idx_2 =
        read_int_column_2d(gl_dataset, 1, "conductorsGL");
    const std::vector<double> gl_values =
        read_double_attr_3d(gl_data_dataset, 0, "conductorDataGL");

    const std::vector<int> gl_node_1 =
        map_index_links_to_node_numbers(gl_idx_1, node_numbers, "conductorsGL");
    const std::vector<int> gl_node_2 =
        map_index_links_to_node_numbers(gl_idx_2, node_numbers, "conductorsGL");

    if (gl_node_1.size() != gl_values.size() ||
        gl_node_2.size() != gl_values.size()) {
        throw std::runtime_error("Mismatch in GL dataset sizes.");
    }

    const ActiveCouplings gl =
        active_couplings(gl_node_1, gl_node_2, gl_values, inactive_nodes);
    static_cast<void>(_model.add_conductive_couplings(
        gl.node_1, gl.node_2, gl.values, CouplingMerge::OVERWRITE,
        Origin::esatan_tmm_reader));

    const std::vector<int> gr_idx_1 =
        read_int_column_2d(gr_dataset, 0, "conductorsGR");
    const std::vector<int> gr_idx_2 =
        read_int_column_2d(gr_dataset, 1, "conductorsGR");
    const std::vector<double> gr_values =
        read_double_attr_3d(gr_data_dataset, 0, "conductorDataGR");

    const std::vector<int> gr_node_1 =
        map_index_links_to_node_numbers(gr_idx_1, node_numbers, "conductorsGR");
    const std::vector<int> gr_node_2 =
        map_index_links_to_node_numbers(gr_idx_2, node_numbers, "conductorsGR");

    if (gr_node_1.size() != gr_values.size() ||
        gr_node_2.size() != gr_values.size()) {
        throw std::runtime_error("Mismatch in GR dataset sizes.");
    }

    const ActiveCouplings gr =
        active_couplings(gr_node_1, gr_node_2, gr_values, inactive_nodes);
    static_cast<void>(_model.add_radiative_couplings(
        gr.node_1, gr.node_2, gr.values, CouplingMerge::OVERWRITE,
        Origin::esatan_tmm_reader));

    if (verbose) {
        SPDLOG_LOGGER_INFO(
            pycanha::get_logger(), "Read TMD {} - {} nodes, {} GLs, {} GRs",
            filepath, node_numbers.size(), gl_values.size(), gr_values.size());
    }
}

}  // namespace pycanha
// NOLINTEND(misc-include-cleaner)
