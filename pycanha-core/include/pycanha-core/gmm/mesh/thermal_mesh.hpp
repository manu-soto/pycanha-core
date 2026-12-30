#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/gmm/materials/bulk_material.hpp"
#include "pycanha-core/gmm/materials/color.hpp"
#include "pycanha-core/gmm/materials/optical_material.hpp"

namespace pycanha::gmm {

/**
 * @brief Which sides of a shell take part in one physics.
 *
 * The four states are STEP-TAS's `mgm_active_side_type`. A ThermalMesh carries
 * two independent selectors, one for radiation and one for conduction, so a
 * side can radiate, conduct, do both, or do neither. That pair spans exactly
 * the four activity values ESATAN uses ("Active", "Inactive", "Radiative",
 * "Conductive"), which a single selector could not express.
 *
 * The underlying values are a bitmask over the two sides (side 1 = bit 0,
 * side 2 = bit 1), which is what makes active_side_includes() a bit test.
 */
enum class ActiveSide : std::uint8_t {
    None = 0,
    Side1 = 1,
    Side2 = 2,
    Both = 3,
};

/// True if @p side (1 or 2) is selected by @p sides. Any other side is false.
[[nodiscard]] constexpr bool active_side_includes(ActiveSide sides,
                                                  unsigned side) noexcept {
    if (side != 1U && side != 2U) {
        return false;
    }
    const auto mask = static_cast<std::uint8_t>(1U << (side - 1U));
    return (static_cast<std::uint8_t>(sides) & mask) != 0U;
}

/**
 * @brief How the conduction build joins the two sides of a face pair whose
 * sides carry different nodes.
 *
 * A face pair of area A, with thickness t_i and conductivity k_i on side i,
 * scaled by what survives of it when it is cut:
 */
enum class ThroughThickness : std::uint8_t {
    /// The two half-slabs in series, A / (t1 / k1 + t2 / k2), when both
    /// sides conduct; nothing otherwise. The default.
    ConductiveSides = 0,
    /// The two half-slabs in series whenever both sides are active, also
    /// when a side only radiates (ESATAN-TMS's through_cond = "BULK").
    Bulk = 1,
    /// No conductor through the thickness ("NONE").
    None = 2,
    /// A conductor of through_conductance * A and a radiative conductor of
    /// through_emittance * A, each only when not zero, whenever both sides
    /// are active ("EFFECTIVE": an MLI blanket, a gap).
    Effective = 3,
};

/**
 * @brief Per-primitive thermal discretization with full legacy parity.
 *
 * Carries the UV cut vectors in the two parametric directions plus the two
 * per-physics active-side selectors and, per side (side 1 = front, side 2 =
 * back), thickness, color, bulk material and optical material. Adds four
 * NodeNum fields, and an optional direction-2 step per side, driving the
 * face -> tmm-node assignment (see node_of()).
 *
 * NOTE on the public surface: there is intentionally no `Side` enum and no
 * `face_id(i, j, side)` accessor. Internal face numbering (even = side 1,
 * odd = side 2) is an implementation detail of the mesher.
 *
 * Validation is enforced on every setter: an invalid state throws
 * std::invalid_argument (same contract as the legacy implementation). A
 * ThermalMesh shared between two GeometryItems yields the SAME per-face-pair
 * node number on both (the node fields are inputs, not per-item state).
 */
class ThermalMesh {
  public:
    /// Default: unit square, one face pair, all defaults.
    ThermalMesh();

    /// Convenience: build directly from the two cut vectors.
    ThermalMesh(std::vector<double> dir1_mesh, std::vector<double> dir2_mesh);

    // --- UV cuts ---
    /// The first and the last cut are 0 and 1: one given within LENGTH_TOL of
    /// them, as a computed cut may be, is kept as 0 or 1.
    [[nodiscard]] std::span<const double> get_dir1_mesh() const noexcept;
    [[nodiscard]] std::span<const double> get_dir2_mesh() const noexcept;
    void set_dir1_mesh(std::vector<double> dir1_mesh);
    void set_dir2_mesh(std::vector<double> dir2_mesh);

    [[nodiscard]] bool is_valid() const noexcept;

    /// (n1 - 1) * (n2 - 1) face pairs.
    [[nodiscard]] MeshIndex get_number_of_pair_faces() const noexcept;

    // --- Activity, one selector per physics ---
    // Radiative activity gates the optical/view-factor path; conductive
    // activity gates conductor generation. They are independent: neither
    // implies the other. Taking part in either is what makes a side exist for
    // the tmm, so that is what gates its nodes and their capacitance.
    [[nodiscard]] ActiveSide get_radiative_active_side() const noexcept {
        return _radiative_active_side;
    }
    [[nodiscard]] ActiveSide get_conductive_active_side() const noexcept {
        return _conductive_active_side;
    }
    void set_radiative_active_side(ActiveSide sides) noexcept {
        _radiative_active_side = sides;
    }
    void set_conductive_active_side(ActiveSide sides) noexcept {
        _conductive_active_side = sides;
    }

    /// Per-side predicates. @p side must be 1 or 2, else std::invalid_argument.
    [[nodiscard]] bool is_radiative_active(unsigned side) const;
    [[nodiscard]] bool is_conductive_active(unsigned side) const;
    /// True if the side takes part in either physics — the "this side of the
    /// shell exists at all" test.
    [[nodiscard]] bool is_side_active(unsigned side) const;

    // --- Through the thickness ---
    [[nodiscard]] ThroughThickness get_through_thickness() const noexcept {
        return _through_thickness;
    }
    void set_through_thickness(ThroughThickness mode) noexcept {
        _through_thickness = mode;
    }
    /// ThroughThickness::Effective: conductance per unit area [W/(m^2 K)].
    [[nodiscard]] double get_through_conductance() const noexcept {
        return _through_conductance;
    }
    void set_through_conductance(double conductance);
    /// ThroughThickness::Effective: effective emittance of the gap, the
    /// radiative conductor per unit area.
    [[nodiscard]] double get_through_emittance() const noexcept {
        return _through_emittance;
    }
    void set_through_emittance(double emittance);

    // --- Per-side metadata (side1 = front, side2 = back) ---

    [[nodiscard]] double get_side1_thick() const noexcept {
        return _side1_thick;
    }
    [[nodiscard]] double get_side2_thick() const noexcept {
        return _side2_thick;
    }
    void set_side1_thick(double thick);
    void set_side2_thick(double thick);

    [[nodiscard]] const Color& get_side1_color() const noexcept {
        return _side1_color;
    }
    [[nodiscard]] const Color& get_side2_color() const noexcept {
        return _side2_color;
    }
    void set_side1_color(const Color& color) noexcept { _side1_color = color; }
    void set_side2_color(const Color& color) noexcept { _side2_color = color; }

    [[nodiscard]] const std::shared_ptr<BulkMaterial>& get_side1_material()
        const noexcept {
        return _side1_material;
    }
    [[nodiscard]] const std::shared_ptr<BulkMaterial>& get_side2_material()
        const noexcept {
        return _side2_material;
    }
    void set_side1_material(std::shared_ptr<BulkMaterial> material) noexcept {
        _side1_material = std::move(material);
    }
    void set_side2_material(std::shared_ptr<BulkMaterial> material) noexcept {
        _side2_material = std::move(material);
    }

    [[nodiscard]] const std::shared_ptr<OpticalMaterial>& get_side1_optical()
        const noexcept {
        return _side1_optical;
    }
    [[nodiscard]] const std::shared_ptr<OpticalMaterial>& get_side2_optical()
        const noexcept {
        return _side2_optical;
    }
    void set_side1_optical(std::shared_ptr<OpticalMaterial> optical) noexcept {
        _side1_optical = std::move(optical);
    }
    void set_side2_optical(std::shared_ptr<OpticalMaterial> optical) noexcept {
        _side2_optical = std::move(optical);
    }

    // --- Per-face-pair optical materials ---
    // One side of one face pair (k, as below) can take an optical material of
    // its own, as a geometry format may give one to a single face; every other
    // face keeps its side's. Changing the cuts afterwards leaves the entries
    // as they are, by index.
    /// The optical material of @p side (1 or 2) on face pair @p face_pair:
    /// its own if one was set, else the side's.
    /// Throws std::invalid_argument if side is not 1/2.
    [[nodiscard]] const std::shared_ptr<OpticalMaterial>& get_face_optical(
        MeshIndex face_pair, unsigned side) const;
    /// Give @p side of face pair @p face_pair its own optical material;
    /// nullptr returns it to the side's.
    /// Throws std::invalid_argument if side is not 1/2 or the face pair is
    /// outside the face-pair grid.
    void set_face_optical(MeshIndex face_pair, unsigned side,
                          std::shared_ptr<OpticalMaterial> optical);
    /// Give each face side that has an optical material of its own
    /// @p renewed(that material) in its place.
    template <typename Renewed>
    void renew_face_opticals(const Renewed& renewed) {
        for (auto& [face, optical] : _face_opticals) {
            optical = renewed(optical);
        }
    }
    /// How many face sides have an optical material of their own.
    [[nodiscard]] std::size_t num_face_opticals() const noexcept {
        return _face_opticals.size();
    }

    // --- Per-side tmm-node assignment ---
    // Index k of the face pair (i in dir1, j in dir2): k = i + j*(n1-1), i.e.
    // direction 1 varies fastest. That is the order STEP-TAS lists a meshed
    // surface's faces in, so k is also the face's index in an exchanged model.
    //   node_side1(k) = node1_start + k * node1_step
    //   node_side2(k) = node2_start + k * node2_step
    // node_step == 0 means every face on that side shares the same node.
    // The start fields default to NO_NODE (-1) and the steps to 0, so an
    // unconfigured ThermalMesh maps every face to "no node assigned". Note 0
    // is a legal user node number; only NO_NODE means unassigned.
    //
    // A side can also step each direction on its own:
    //   node_side1(i, j) = node1_start + i * node1_step + j * node1_dir2_step
    // node1_step is then the step along direction 1 and node1_dir2_step the
    // step along direction 2; either may be zero (one node across that
    // direction) or negative (numbers counting down). Left unset, the
    // direction-2 step is node1_step * (n1-1), which is the consecutive rule
    // above, and it follows the mesh when the dir1 cuts change. The same holds
    // for side 2.
    [[nodiscard]] NodeNum get_node1_start() const noexcept {
        return _node1_start;
    }
    [[nodiscard]] NodeNum get_node1_step() const noexcept {
        return _node1_step;
    }
    [[nodiscard]] NodeNum get_node2_start() const noexcept {
        return _node2_start;
    }
    [[nodiscard]] NodeNum get_node2_step() const noexcept {
        return _node2_step;
    }
    void set_node1_start(NodeNum value) noexcept { _node1_start = value; }
    void set_node1_step(NodeNum value) noexcept { _node1_step = value; }
    void set_node2_start(NodeNum value) noexcept { _node2_start = value; }
    void set_node2_step(NodeNum value) noexcept { _node2_step = value; }

    /// Step along direction 2, or std::nullopt when it follows node<side>_step
    /// (the consecutive rule).
    [[nodiscard]] std::optional<NodeNum> get_node1_dir2_step() const noexcept {
        return _node1_dir2_step;
    }
    [[nodiscard]] std::optional<NodeNum> get_node2_dir2_step() const noexcept {
        return _node2_dir2_step;
    }
    void set_node1_dir2_step(std::optional<NodeNum> value) noexcept {
        _node1_dir2_step = value;
    }
    void set_node2_dir2_step(std::optional<NodeNum> value) noexcept {
        _node2_dir2_step = value;
    }

    /// Node-number step between neighbouring face pairs along @p direction (1
    /// or 2) on @p side (1 or 2), as node_of() applies it: the unset
    /// direction-2 step is resolved against the current dir1 cuts.
    /// Throws std::invalid_argument if direction or side is not 1/2.
    [[nodiscard]] std::int64_t node_step(unsigned direction,
                                         unsigned side) const;

    /// Node number for face pair (i, j) on @p side (1 or 2).
    /// Throws std::invalid_argument if side is not 1/2 or if (i, j) is outside
    /// the face-pair grid ((dir1-1) x (dir2-1)).
    [[nodiscard]] NodeNum node_of(MeshIndex i, MeshIndex j,
                                  unsigned side) const;

    bool operator==(const ThermalMesh&) const = default;

  private:
    void validate() const;

    ActiveSide _radiative_active_side = ActiveSide::Both;
    ActiveSide _conductive_active_side = ActiveSide::Both;

    ThroughThickness _through_thickness = ThroughThickness::ConductiveSides;
    double _through_conductance = 0.0;
    double _through_emittance = 0.0;

    double _side1_thick = 0.0;
    double _side2_thick = 0.0;

    Color _side1_color{0, 127, 255};
    Color _side2_color{127, 0, 255};

    // Materials are nullable: nullptr = "no material assigned". Presence is
    // validated later by the thermal-analysis layer (a nullptr on an active
    // side is an error there), not here. Keeps ThermalMesh{} cheap (no
    // per-mesh material allocation) and makes "unassigned" explicit.
    std::shared_ptr<BulkMaterial> _side1_material;
    std::shared_ptr<BulkMaterial> _side2_material;

    std::shared_ptr<OpticalMaterial> _side1_optical;
    std::shared_ptr<OpticalMaterial> _side2_optical;
    // (face pair, side) -> the face side's own optical material.
    std::map<std::pair<MeshIndex, unsigned>, std::shared_ptr<OpticalMaterial>>
        _face_opticals;

    std::vector<double> _dir1_mesh{0.0, 1.0};
    std::vector<double> _dir2_mesh{0.0, 1.0};

    NodeNum _node1_start = NO_NODE;
    NodeNum _node1_step = 0;
    NodeNum _node2_start = NO_NODE;
    NodeNum _node2_step = 0;
    std::optional<NodeNum> _node1_dir2_step;
    std::optional<NodeNum> _node2_dir2_step;
};

}  // namespace pycanha::gmm
