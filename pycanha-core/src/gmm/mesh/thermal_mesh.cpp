#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"

namespace pycanha::gmm {

namespace {

// `cuts` from 0 to 1 but for the rounding of the ends: a mesher may take the
// square root of a cut, or the arc sine of one.
[[nodiscard]] std::vector<double> with_exact_ends(std::vector<double> cuts) {
    if (!cuts.empty() && std::abs(cuts.front()) <= LENGTH_TOL) {
        cuts.front() = 0.0;
    }
    if (!cuts.empty() && std::abs(cuts.back() - 1.0) <= LENGTH_TOL) {
        cuts.back() = 1.0;
    }
    return cuts;
}

}  // namespace

ThermalMesh::ThermalMesh() { validate(); }

ThermalMesh::ThermalMesh(std::vector<double> dir1_mesh,
                         std::vector<double> dir2_mesh)
    : _dir1_mesh(with_exact_ends(std::move(dir1_mesh))),
      _dir2_mesh(with_exact_ends(std::move(dir2_mesh))) {
    validate();
}

std::span<const double> ThermalMesh::get_dir1_mesh() const noexcept {
    return _dir1_mesh;
}

std::span<const double> ThermalMesh::get_dir2_mesh() const noexcept {
    return _dir2_mesh;
}

void ThermalMesh::set_dir1_mesh(std::vector<double> dir1_mesh) {
    std::vector<double> previous = std::move(_dir1_mesh);
    _dir1_mesh = with_exact_ends(std::move(dir1_mesh));
    try {
        validate();
    } catch (...) {
        _dir1_mesh = std::move(previous);
        throw;
    }
}

void ThermalMesh::set_dir2_mesh(std::vector<double> dir2_mesh) {
    std::vector<double> previous = std::move(_dir2_mesh);
    _dir2_mesh = with_exact_ends(std::move(dir2_mesh));
    try {
        validate();
    } catch (...) {
        _dir2_mesh = std::move(previous);
        throw;
    }
}

namespace {

void check_side(unsigned side, const char* who) {
    if (side != 1U && side != 2U) {
        throw std::invalid_argument(std::string(who) + ": side must be 1 or 2");
    }
}

}  // namespace

bool ThermalMesh::is_radiative_active(unsigned side) const {
    check_side(side, "ThermalMesh::is_radiative_active");
    return active_side_includes(_radiative_active_side, side);
}

bool ThermalMesh::is_conductive_active(unsigned side) const {
    check_side(side, "ThermalMesh::is_conductive_active");
    return active_side_includes(_conductive_active_side, side);
}

bool ThermalMesh::is_side_active(unsigned side) const {
    check_side(side, "ThermalMesh::is_side_active");
    return active_side_includes(_radiative_active_side, side) ||
           active_side_includes(_conductive_active_side, side);
}

void ThermalMesh::set_through_conductance(double conductance) {
    if (!(conductance >= 0.0) || !std::isfinite(conductance)) {
        throw std::invalid_argument(
            "ThermalMesh: through-thickness conductance must be finite and "
            ">= 0");
    }
    _through_conductance = conductance;
}

void ThermalMesh::set_through_emittance(double emittance) {
    if (!(emittance >= 0.0) || !std::isfinite(emittance)) {
        throw std::invalid_argument(
            "ThermalMesh: through-thickness emittance must be finite and >= 0");
    }
    _through_emittance = emittance;
}

void ThermalMesh::set_side1_thick(double thick) {
    if (thick < 0.0) {
        throw std::invalid_argument(
            "ThermalMesh: side1 thickness must be >= 0");
    }
    _side1_thick = thick;
}

void ThermalMesh::set_side2_thick(double thick) {
    if (thick < 0.0) {
        throw std::invalid_argument(
            "ThermalMesh: side2 thickness must be >= 0");
    }
    _side2_thick = thick;
}

bool ThermalMesh::is_valid() const noexcept {
    // Guard against face-id overflow: 2 * n1_cells * n2_cells must fit in
    // MeshIndex. Use cut sizes (one more than the face pair count) as a safe
    // bound.
    const bool fits =
        2U * _dir1_mesh.size() * _dir2_mesh.size() <=
        static_cast<std::size_t>(std::numeric_limits<MeshIndex>::max());

    return fits && _dir1_mesh.size() >= 2U && _dir2_mesh.size() >= 2U &&
           std::abs(_dir1_mesh.front()) <= LENGTH_TOL &&
           std::abs(_dir1_mesh.back() - 1.0) <= LENGTH_TOL &&
           std::abs(_dir2_mesh.front()) <= LENGTH_TOL &&
           std::abs(_dir2_mesh.back() - 1.0) <= LENGTH_TOL &&
           std::ranges::is_sorted(_dir1_mesh) &&
           std::ranges::is_sorted(_dir2_mesh);
}

MeshIndex ThermalMesh::get_number_of_pair_faces() const noexcept {
    return to_meshidx((_dir1_mesh.size() - 1U) * (_dir2_mesh.size() - 1U));
}

std::int64_t ThermalMesh::node_step(unsigned direction, unsigned side) const {
    if (direction != 1U && direction != 2U) {
        throw std::invalid_argument(
            "ThermalMesh::node_step: direction must be 1 or 2");
    }
    check_side(side, "ThermalMesh::node_step");
    const std::int64_t step = side == 2U ? _node2_step : _node1_step;
    if (direction == 1U) {
        return step;
    }
    const std::optional<NodeNum>& dir2_step =
        side == 2U ? _node2_dir2_step : _node1_dir2_step;
    if (dir2_step.has_value()) {
        return *dir2_step;
    }
    // Unset, a row of face pairs continues where the previous one ended:
    // direction 1 varies fastest, face_pair = i + j * n1. This is the face
    // order STEP-TAS uses for a meshed surface, so a face's index here is the
    // index it has in an exchanged model.
    return step * static_cast<std::int64_t>(_dir1_mesh.size() - 1U);
}

const std::shared_ptr<OpticalMaterial>& ThermalMesh::get_face_optical(
    MeshIndex face_pair, unsigned side) const {
    if (side != 1U && side != 2U) {
        throw std::invalid_argument(
            "ThermalMesh::get_face_optical: side must be 1 or 2");
    }
    const auto own = _face_opticals.find({face_pair, side});
    if (own != _face_opticals.end()) {
        return own->second;
    }
    return side == 1U ? _side1_optical : _side2_optical;
}

void ThermalMesh::set_face_optical(MeshIndex face_pair, unsigned side,
                                   std::shared_ptr<OpticalMaterial> optical) {
    if (side != 1U && side != 2U) {
        throw std::invalid_argument(
            "ThermalMesh::set_face_optical: side must be 1 or 2");
    }
    if (face_pair >= get_number_of_pair_faces()) {
        throw std::invalid_argument(
            "ThermalMesh::set_face_optical: face_pair is out of range");
    }
    if (optical == nullptr) {
        _face_opticals.erase({face_pair, side});
        return;
    }
    _face_opticals[{face_pair, side}] = std::move(optical);
}

NodeNum ThermalMesh::node_of(MeshIndex i, MeshIndex j, unsigned side) const {
    if (side != 1U && side != 2U) {
        throw std::invalid_argument(
            "ThermalMesh::node_of: side must be 1 or 2");
    }
    if (i >= _dir1_mesh.size() - 1U || j >= _dir2_mesh.size() - 1U) {
        throw std::invalid_argument(
            "ThermalMesh::node_of: face_pair (i, j) is out of range");
    }
    const std::int64_t start = side == 2U ? _node2_start : _node1_start;
    return static_cast<NodeNum>(
        start + (static_cast<std::int64_t>(i) * node_step(1U, side)) +
        (static_cast<std::int64_t>(j) * node_step(2U, side)));
}

void ThermalMesh::validate() const {
    if (!is_valid()) {
        throw std::invalid_argument(
            "Invalid ThermalMesh: UV cuts must be sorted, span [0, 1], and "
            "have at least 2 entries per direction");
    }
}

}  // namespace pycanha::gmm
