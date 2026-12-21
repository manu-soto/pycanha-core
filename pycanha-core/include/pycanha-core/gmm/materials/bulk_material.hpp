#pragma once

#include <string>
#include <utility>

namespace pycanha::gmm {

/**
 * @brief Structural / thermal bulk properties of a material.
 *
 * Restored from the legacy gmm with a name and constructor/setter validation.
 * Density, conductivity and specific heat must all be non-negative; any
 * violation throws std::invalid_argument.
 *
 * The conductivity and the specific heat may also name a table of the
 * model's Parameters, giving them as a function of temperature [K]. The
 * conduction builder follows them (conduction::BulkTables); the material
 * keeps its numbers, which a reader of the material that does not follow
 * the temperature uses. The density stays a number: the mass of a node does
 * not change with its temperature.
 */
class BulkMaterial {
  public:
    /// Default: unnamed black-hole-free material with all properties zero.
    BulkMaterial() = default;

    BulkMaterial(std::string name, double density, double conductivity,
                 double specific_heat);

    [[nodiscard]] const std::string& get_name() const noexcept { return _name; }
    [[nodiscard]] double get_density() const noexcept { return _density; }
    [[nodiscard]] double get_conductivity() const noexcept {
        return _conductivity;
    }
    [[nodiscard]] double get_specific_heat() const noexcept {
        return _specific_heat;
    }

    /// The table giving the conductivity [W/(m K)] against temperature [K],
    /// or empty.
    [[nodiscard]] const std::string& conductivity_table() const noexcept {
        return _conductivity_table;
    }
    /// The table giving the specific heat [J/(kg K)] against temperature
    /// [K], or empty.
    [[nodiscard]] const std::string& specific_heat_table() const noexcept {
        return _specific_heat_table;
    }

    void set_name(std::string name) noexcept { _name = std::move(name); }
    void set_density(double density);
    void set_conductivity(double conductivity);
    void set_specific_heat(double specific_heat);
    /// Names the table of the conductivity; empty removes it. The table is
    /// looked up and checked by the reader that follows the temperature,
    /// not here.
    void set_conductivity_table(std::string table_name) noexcept {
        _conductivity_table = std::move(table_name);
    }
    /// Names the table of the specific heat; empty removes it. Checked as
    /// the conductivity table.
    void set_specific_heat_table(std::string table_name) noexcept {
        _specific_heat_table = std::move(table_name);
    }

  private:
    static void validate(double density, double conductivity,
                         double specific_heat);

    std::string _name;
    double _density = 0.0;
    double _conductivity = 0.0;
    double _specific_heat = 0.0;
    std::string _conductivity_table;
    std::string _specific_heat_table;
};

}  // namespace pycanha::gmm
