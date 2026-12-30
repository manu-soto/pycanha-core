#pragma once

#include <Eigen/Dense>
#include <span>

#include "pycanha-core/radiative/materials.hpp"

namespace pycanha {
class Parameters;
}  // namespace pycanha

namespace pycanha::radiative {

/// Checks every table a material table names, for the IR emissivity and for
/// the solar absorptivity, against `parameters`. A table must be present and
/// extrapolate with Constant or Throw (Linear can leave [0, 1]; Periodic
/// makes no sense in the temperature). At every breakpoint its value must be
/// in [0, 1] and, with the specular reflectance and the transmissivity of
/// the band in the same row, add up to at most 1; between breakpoints a table
/// stays within its breakpoint values, so this checks every temperature.
/// Throws std::invalid_argument naming the table and the row; a list of
/// names that is neither empty nor one per row is refused the same way.
void check_optical_tables(const MaterialTable& materials,
                          const Parameters& parameters);

/// The optical properties of every face at the temperature of its node.
/**
 * Returns a material table with one property row per face (face f uses row
 * f; a face without a material keeps -1 and gets a black row), the face
 * activity of `materials`, and each row's table names copied from the
 * face's material. A face whose material names a table takes the table's
 * value at `face_temperatures[f]` [K] for that property; every other
 * property, and every property of a face whose temperature is NaN (a face
 * without a node), keeps the material's number. Every result for the same
 * `materials` has the same face mapping, so a scene built from one can take
 * any other through RadiativeScene::update_materials().
 *
 * The tables are checked first (check_optical_tables). Throws
 * std::invalid_argument when `face_temperatures` does not hold one value per
 * face; a table that extrapolates with Throw throws for a temperature
 * outside it.
 */
[[nodiscard]] MaterialTable materials_at_temperatures(
    const MaterialTable& materials, std::span<const double> face_temperatures,
    const Parameters& parameters);

/// Absorbed power carried from the absorptances of a trace to others.
struct RescaledAbsorption {
    /// Per face [W]: the traced power times the face's absorptance ratio.
    Eigen::VectorXd absorbed;
    /// Upper bound of the sum over faces of |exact - absorbed| [W], or +inf
    /// when a face that absorbed nothing in the trace (absorptance 0) has a
    /// positive absorptance now.
    double bound = 0.0;
};

/// Carries the power each face absorbed in a trace of one band to other
/// absorptances, without tracing again.
/**
 * `absorbed` is the power per face of a trace made with the properties of
 * `traced` (a SolarResult's `total`, or what a face absorbs from any other
 * source in that band); `current` gives the absorptances now (usually from
 * materials_at_temperatures()). Absorptance means the solar absorptivity for
 * Band::Solar and the IR emissivity for Band::IR. Each face's power is
 * multiplied by current / traced absorptance, which is exact for the light
 * a face takes from its sources and from specular and transmitted paths:
 * the specular reflectance and the transmissivity of the band must be the
 * same in both tables, so a change of absorptance is a change of the
 * diffuse reflectance only.
 *
 * What the ratio misses is the light the other faces now reflect
 * diffusely more or less. That power is |current - traced| times the power
 * arriving at the face, i.e. traced power / traced absorptance, and at most
 * all of it is absorbed somewhere: `bound` is the sum of it over the faces,
 * an upper bound of the total error that holds for any geometry and any
 * number of reflections. Compare it with the absorbed power to decide when
 * to trace again.
 *
 * Throws std::invalid_argument when the sizes differ from the number of
 * faces, when a face's specular reflectance or transmissivity differs
 * between the two tables, when an absorptance of either table leaves
 * [0, 1] or adds up to more than 1 with the band's specular reflectance and
 * transmissivity, or when `absorbed` is not finite. A face without a
 * material counts as black in both.
 */
[[nodiscard]] RescaledAbsorption rescale_absorption(
    std::span<const double> absorbed, const MaterialTable& traced,
    const MaterialTable& current, Band band);

}  // namespace pycanha::radiative
