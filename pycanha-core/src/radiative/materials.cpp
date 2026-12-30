#include "pycanha-core/radiative/materials.hpp"

#include <Eigen/Dense>
#include <format>
#include <stdexcept>

namespace pycanha::radiative {

void check_material_table(const MaterialTable& materials) {
    for (Eigen::Index row = 0; row < materials.num_materials(); ++row) {
        for (const Eigen::Index band : {0, 3}) {
            const auto properties =
                materials.properties.row(row).segment<3>(band).cast<double>();
            // NaN fails every comparison.
            const bool possible = (properties.array() >= 0.0).all() &&
                                  properties.sum() <= 1.0 + PROPERTY_SUM_SLACK;
            if (!possible) {
                throw std::invalid_argument(std::format(
                    "pycanha::radiative: material row {} has an invalid {} "
                    "property triplet (each in [0, 1], sum <= 1)",
                    row, band == 0 ? "IR" : "solar"));
            }
        }
    }
    for (Eigen::Index face = 0; face < materials.num_faces(); ++face) {
        const auto row = materials.face_material(face);
        if (row < -1 || row >= materials.num_materials()) {
            throw std::invalid_argument(std::format(
                "pycanha::radiative: face {} has the material row {}, but the "
                "table has {}",
                face, row, materials.num_materials()));
        }
    }
    if (materials.face_active.size() != materials.num_faces()) {
        throw std::invalid_argument(std::format(
            "pycanha::radiative: a material table with the activity of {} "
            "faces and the material of {}",
            materials.face_active.size(), materials.num_faces()));
    }
}

}  // namespace pycanha::radiative
