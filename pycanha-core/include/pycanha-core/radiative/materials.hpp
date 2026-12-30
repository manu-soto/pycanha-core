#pragma once

#include <Eigen/Dense>
#include <cstdint>
#include <string>
#include <vector>

namespace pycanha::radiative {

// Named radiation bands. Band is a data-model dimension: containers and
// kernel dispatch key on it, so adding bands later is additive rather than
// a redesign.
enum class Band : std::uint8_t { IR = 0, Solar = 1 };

// What the three properties of a band may add up to above 1: they are held in
// single precision, where 0.3 is 0.30000001 and 0.7 + 0.3 more than 1. Every
// check of a sum uses it, so a row that one takes is not refused by another.
inline constexpr double PROPERTY_SUM_SLACK = 1e-6;

// Per-face optical material / activity tables consumed by the raytracer.
// Built by gmm::GeometryModel::material_table() from the per-side ThermalMesh
// data; power users can fill one by hand (geometry-only workflows).
struct MaterialTable {
    // One row per unique OpticalMaterial: the 6 DOF in kernel order
    // [eps_ir, spec_ir, tau_ir, alpha_sol, spec_sol, tau_sol] — matches
    // gmm::OpticalMaterial::Properties exactly.
    Eigen::Matrix<float, Eigen::Dynamic, 6> properties;
    // Per row of `properties`: the table of the model's Parameters that gives
    // the IR emissivity against temperature, or empty. The scene ignores it
    // (a trace reads the numbers above); RadiativeRetracer reads it. Empty,
    // or one entry per row.
    std::vector<std::string> emissivity_ir_tables;
    // Per row of `properties`: the table that gives the solar absorptivity
    // against temperature, or empty; empty, or one entry per row. A trace
    // reads the numbers; see radiative/optical_tables.hpp for the readers.
    std::vector<std::string> absorptivity_solar_tables;
    // Per face (global, both sides): row index into `properties`, or -1
    // for "no material assigned" (treated as blackbody; warned at build).
    Eigen::VectorXi face_material;
    // Per face: emission/reception activity (ThermalMesh side activity).
    Eigen::Matrix<bool, Eigen::Dynamic, 1> face_active;

    [[nodiscard]] Eigen::Index num_materials() const noexcept {
        return properties.rows();
    }
    [[nodiscard]] Eigen::Index num_faces() const noexcept {
        return face_material.rows();
    }
};

/// Throws std::invalid_argument for a table that cannot be read: a property
/// that is negative or not a number, a band that adds up to more than 1, a
/// face of a row that does not exist (-1 is a face without a material), an
/// activity that is not one per face. All the rows are checked, also one that
/// no face has and the numbers that a table of the temperature stands in for.
/// Every function that takes a table calls it.
void check_material_table(const MaterialTable& materials);

}  // namespace pycanha::radiative
