#include "pycanha-core/radiative/optical_tables.hpp"

#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "pycanha-core/parameters/parameters.hpp"
#include "pycanha-core/parameters/table.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/thermaldata/lookup_table.hpp"

namespace pycanha::radiative {

namespace {

// The sum of a band's properties may exceed 1 by this much, as the scene
// allows for its single-precision rows.
constexpr double property_sum_slack = 1e-9;
// The same for a single-precision row of a material table, as the scene's
// own check of its rows allows.
constexpr double row_sum_slack = 1e-6;
// The row of a face without a material; never read by the kernels, valid
// for the scene's checks.
constexpr std::array<float, 6> black_row{1.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F};

// Where a band's three properties sit in a row: absorptance (the IR
// emissivity or the solar absorptivity), specular reflectance,
// transmissivity.
struct BandColumns {
    Eigen::Index absorptance;
    Eigen::Index specular;
    Eigen::Index transmissivity;
};

constexpr BandColumns ir_columns{
    .absorptance = 0, .specular = 1, .transmissivity = 2};
constexpr BandColumns solar_columns{
    .absorptance = 3, .specular = 4, .transmissivity = 5};

constexpr BandColumns columns_of(Band band) {
    return band == Band::IR ? ir_columns : solar_columns;
}

// One tabled property of a material table.
struct TabledProperty {
    std::string_view what;
    const std::vector<std::string>* names;
    BandColumns columns;
};

std::array<TabledProperty, 2> tabled_properties(
    const MaterialTable& materials) {
    return {TabledProperty{.what = "IR emissivity",
                           .names = &materials.emissivity_ir_tables,
                           .columns = ir_columns},
            TabledProperty{.what = "solar absorptivity",
                           .names = &materials.absorptivity_solar_tables,
                           .columns = solar_columns}};
}

// The table a row names for a property, or empty.
const std::string& table_of(const TabledProperty& property, Eigen::Index row) {
    static const std::string none;
    const auto index = static_cast<std::size_t>(row);
    return index < property.names->size() ? (*property.names)[index] : none;
}

void check_table(const TabledProperty& property, const std::string& name,
                 Eigen::Index row, const MaterialTable& materials,
                 const Parameters& parameters) {
    const Table* table = parameters.find_table(name);
    if (table == nullptr) {
        throw std::invalid_argument(std::format(
            "optical tables: the {} table '{}' of material row {} is not in "
            "the parameters",
            property.what, name, row));
    }
    const LookupTable1D& lookup = table->lookup_table();
    const ExtrapolationMethod extrapolation = lookup.extrapolation_method();
    if (extrapolation == ExtrapolationMethod::Linear ||
        extrapolation == ExtrapolationMethod::Periodic) {
        throw std::invalid_argument(std::format(
            "optical tables: the {} table '{}' extrapolates {}; use Constant "
            "or Throw",
            property.what, name,
            extrapolation == ExtrapolationMethod::Linear
                ? "linearly, which can leave [0, 1]"
                : "periodically in the temperature"));
    }
    const double others = static_cast<double>(materials.properties(
                              row, property.columns.specular)) +
                          static_cast<double>(materials.properties(
                              row, property.columns.transmissivity));
    const auto& x = lookup.x();
    const auto& y = lookup.y();
    for (Eigen::Index point = 0; point < y.size(); ++point) {
        const double value = y(point);
        const bool in_range = value >= 0.0 && value <= 1.0;
        if (!in_range || value + others > 1.0 + property_sum_slack) {
            throw std::invalid_argument(std::format(
                "optical tables: the {} table '{}' gives {} at {} K: it must "
                "be in [0, 1] and, with the specular reflectance and "
                "transmissivity of material row {} ({}), add up to at most 1",
                property.what, name, value, x(point), row, others));
        }
    }
}

// The value of a row's tabled property at `temperature`, or its number.
float tabled_value(const TabledProperty& property, Eigen::Index row,
                   double temperature, const MaterialTable& materials,
                   const Parameters& parameters) {
    const std::string& name = table_of(property, row);
    if (name.empty() || std::isnan(temperature)) {
        return materials.properties(row, property.columns.absorptance);
    }
    return static_cast<float>(
        parameters.find_table(name)->evaluate(temperature));
}

// The three properties of a band of a face, as the kernels read them: a
// face without a material is black.
std::array<double, 3> band_row(const MaterialTable& materials,
                               Eigen::Index face, const BandColumns& columns) {
    const int row = materials.face_material(face);
    if (row < 0) {
        return {1.0, 0.0, 0.0};
    }
    return {
        static_cast<double>(materials.properties(row, columns.absorptance)),
        static_cast<double>(materials.properties(row, columns.specular)),
        static_cast<double>(materials.properties(row, columns.transmissivity))};
}

// The scene's own check of a row: an absorptance in [0, 1] that adds up to
// at most 1 with the band's specular reflectance and transmissivity.
void check_band_row(Eigen::Index face, std::string_view which,
                    double absorptance, double others) {
    const bool in_range = absorptance >= 0.0 && absorptance <= 1.0;
    if (!in_range || absorptance + others > 1.0 + row_sum_slack) {
        throw std::invalid_argument(std::format(
            "rescale_absorption: face {} has absorptance {} ({}), which must "
            "be in [0, 1] and add up to at most 1 with the band's specular "
            "reflectance and transmissivity ({})",
            face, absorptance, which, others));
    }
}

}  // namespace

void check_optical_tables(const MaterialTable& materials,
                          const Parameters& parameters) {
    const auto rows = static_cast<std::size_t>(materials.num_materials());
    for (const TabledProperty& property : tabled_properties(materials)) {
        if (!property.names->empty() && property.names->size() != rows) {
            throw std::invalid_argument(std::format(
                "optical tables: {} {} table names for {} material rows; give "
                "none or one per row",
                property.names->size(), property.what, rows));
        }
        for (Eigen::Index row = 0; row < materials.num_materials(); ++row) {
            const std::string& name = table_of(property, row);
            if (!name.empty()) {
                check_table(property, name, row, materials, parameters);
            }
        }
    }
}

MaterialTable materials_at_temperatures(
    const MaterialTable& materials, std::span<const double> face_temperatures,
    const Parameters& parameters) {
    const Eigen::Index faces = materials.num_faces();
    if (face_temperatures.size() != static_cast<std::size_t>(faces)) {
        throw std::invalid_argument(std::format(
            "materials_at_temperatures: {} temperatures for {} faces",
            face_temperatures.size(), faces));
    }
    check_optical_tables(materials, parameters);
    const auto [ir, solar] = tabled_properties(materials);

    MaterialTable rows;
    rows.properties.resize(faces, static_cast<Eigen::Index>(black_row.size()));
    rows.face_material = Eigen::VectorXi::Constant(faces, -1);
    rows.face_active = materials.face_active;
    rows.emissivity_ir_tables.resize(static_cast<std::size_t>(faces));
    rows.absorptivity_solar_tables.resize(static_cast<std::size_t>(faces));
    for (Eigen::Index face = 0; face < faces; ++face) {
        const int material = materials.face_material(face);
        if (material < 0) {
            for (std::size_t dof = 0; dof < black_row.size(); ++dof) {
                rows.properties(face, static_cast<Eigen::Index>(dof)) =
                    black_row.at(dof);
            }
            continue;
        }
        rows.face_material(face) = static_cast<int>(face);
        rows.properties.row(face) = materials.properties.row(material);
        const double temperature =
            face_temperatures[static_cast<std::size_t>(face)];
        const auto out = static_cast<std::size_t>(face);
        for (const TabledProperty& property : {ir, solar}) {
            rows.properties(face, property.columns.absorptance) = tabled_value(
                property, material, temperature, materials, parameters);
        }
        rows.emissivity_ir_tables[out] = table_of(ir, material);
        rows.absorptivity_solar_tables[out] = table_of(solar, material);
    }
    return rows;
}

RescaledAbsorption rescale_absorption(std::span<const double> absorbed,
                                      const MaterialTable& traced,
                                      const MaterialTable& current, Band band) {
    const Eigen::Index faces = traced.num_faces();
    if (current.num_faces() != faces ||
        absorbed.size() != static_cast<std::size_t>(faces)) {
        throw std::invalid_argument(std::format(
            "rescale_absorption: {} absorbed powers, {} traced faces and {} "
            "current faces; all must be equal",
            absorbed.size(), faces, current.num_faces()));
    }
    const BandColumns columns = columns_of(band);
    RescaledAbsorption result{.absorbed = Eigen::VectorXd::Zero(faces)};
    for (Eigen::Index face = 0; face < faces; ++face) {
        const double power = absorbed[static_cast<std::size_t>(face)];
        if (!std::isfinite(power)) {
            throw std::invalid_argument(std::format(
                "rescale_absorption: the absorbed power of face {} is not "
                "finite",
                face));
        }
        const auto [a0, s0, t0] = band_row(traced, face, columns);
        const auto [a1, s1, t1] = band_row(current, face, columns);
        check_band_row(face, "trace", a0, s0 + t0);
        check_band_row(face, "now", a1, s1 + t1);
        if (s1 != s0 || t1 != t0) {
            throw std::invalid_argument(std::format(
                "rescale_absorption: face {} has specular reflectance {} and "
                "transmissivity {} in the trace but {} and {} now; only the "
                "absorptance may change",
                face, s0, t0, s1, t1));
        }
        if (a1 == a0) {
            result.absorbed(face) = power;
            continue;
        }
        if (a0 > 0.0) {
            result.absorbed(face) = power * (a1 / a0);
            result.bound += std::abs(a1 - a0) * std::abs(power) / a0;
        } else {
            // Nothing was absorbed, so the light arriving is unknown.
            result.bound = std::numeric_limits<double>::infinity();
        }
    }
    return result;
}

}  // namespace pycanha::radiative
