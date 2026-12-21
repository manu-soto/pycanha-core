#pragma once

#include <memory>
#include <string>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"

namespace pycanha::gmm {

/**
 * @brief A thermal node with no geometry: a lumped unit, an interface or a
 * boundary node (ESATAN-TMS's NON_GEOMETRIC_THERMAL_NODE).
 *
 * There is no shape to put in the scene tree, so a GeometryModel keeps these
 * beside it, and the conduction build adds each one to the network as a
 * diffusive node with its capacity, at its position, with no area and no
 * conductor of its own.
 *
 * The capacity is volume * density * specific heat of the bulk when there is
 * one -- following the bulk's specific-heat table like a shell does -- and
 * capacitance otherwise. The bulk is shared, not copied, so a change to it
 * after the node was defined is followed.
 */
struct NonGeometricNode {
    std::string name;
    NodeNum node_number = 0;
    /// [J/K], used when there is no bulk.
    double capacitance = 0.0;
    /// [m^3], used with the bulk.
    double volume = 0.0;
    std::shared_ptr<BulkMaterial> bulk{};
    /// Where the node is shown and reported; it carries no area.
    Point3D position{0.0, 0.0, 0.0};
    std::string label{};

    /// The capacity [J/K] from the numbers (the bulk's specific heat, not its
    /// table).
    [[nodiscard]] double capacity() const noexcept {
        if (bulk != nullptr) {
            return volume * bulk->get_density() * bulk->get_specific_heat();
        }
        return capacitance;
    }
};

}  // namespace pycanha::gmm
