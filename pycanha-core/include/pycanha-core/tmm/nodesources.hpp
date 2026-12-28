#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "pycanha-core/globals.hpp"
#include "pycanha-core/parameters/origin.hpp"
#include "pycanha-core/tmm/bulk.hpp"

namespace pycanha {

namespace detail {
class NetworkMerge;
}  // namespace detail

/// The node quantities whose maker every node records. The three
/// coordinates are one quantity, the position: they are made together.
/// The maker of T is who set the initial temperature. Inside a solve the
/// temperatures are the solution: every write to them is taken, and none
/// changes their maker.
enum class NodeQuantity : std::uint8_t {
    T,
    C,
    QS,
    QA,
    QE,
    QI,
    QR,
    A,
    POSITION,
    EPS,
    APH,
};

/// The number of NodeQuantity values.
inline constexpr std::size_t node_quantity_count = 11U;

/// The quantity an attribute belongs to: FX, FY and FZ are the position.
[[nodiscard]] constexpr NodeQuantity quantity_of(
    NodeAttribute attribute) noexcept {
    switch (attribute) {
        case NodeAttribute::T:
            return NodeQuantity::T;
        case NodeAttribute::C:
            return NodeQuantity::C;
        case NodeAttribute::QS:
            return NodeQuantity::QS;
        case NodeAttribute::QA:
            return NodeQuantity::QA;
        case NodeAttribute::QE:
            return NodeQuantity::QE;
        case NodeAttribute::QI:
            return NodeQuantity::QI;
        case NodeAttribute::QR:
            return NodeQuantity::QR;
        case NodeAttribute::A:
            return NodeQuantity::A;
        case NodeAttribute::FX:
        case NodeAttribute::FY:
        case NodeAttribute::FZ:
            return NodeQuantity::POSITION;
        case NodeAttribute::EPS:
            return NodeQuantity::EPS;
        case NodeAttribute::APH:
            return NodeQuantity::APH;
    }
    return NodeQuantity::T;
}

/// Who made a node. A node can have more than one maker: the user can add a
/// node that the geometry also makes.
struct NodeOwners {
    bool geometry{false};  ///< A generator, such as the conduction builder.
    bool file{false};      ///< A reader of a model file.
    bool user{false};      ///< The user.

    [[nodiscard]] bool operator==(const NodeOwners&) const = default;
};

/// Who makes a new node, and each of its values: the node's maker for a
/// value it gives, Origin::none for one it leaves at its default.
struct NodeMakers {
    Origin node{Origin::user};
    std::array<Origin, node_quantity_count> values{};
};

/**
 * Who made each node and each of its quantities, in the internal node order:
 * one byte per node for its makers and one Origin per node and quantity,
 * kept as its byte: a byte vector grows and fills by memset, one of an enum
 * type element by element. A quantity nobody has given holds Origin::none,
 * which anyone may write. The byte of a quantity may also carry the formula
 * mark (see formula_mark), which origin() drops.
 *
 * An overwrite is final: the value and the origin that were there are gone.
 *
 * Only Nodes changes it: every path that adds, removes or moves nodes (single
 * and bulk insertion, removal, retype, renumbering, copy) moves these bytes
 * with the values. A write through a pointer or a view of the values leaves
 * them alone, and so does any write during a solve.
 */
class NodeSources {
  public:
    /// Who made `quantity` of the node at internal index `index`.
    [[nodiscard]] Origin origin(NodeQuantity quantity, Index index) const {
        return detail::origin_in(of(quantity).at(to_sizet(index)));
    }
    /// How many nodes the record of `quantity` holds: one per node.
    [[nodiscard]] std::size_t size(NodeQuantity quantity) const {
        return of(quantity).size();
    }
    /// Who made the node at internal index `index`.
    [[nodiscard]] NodeOwners owners(Index index) const {
        const std::uint8_t flags = _owners.at(to_sizet(index));
        return {.geometry = (flags & owner_geometry) != 0U,
                .file = (flags & owner_file) != 0U,
                .user = (flags & owner_user) != 0U};
    }
    /// Bytes held, reserved capacity included.
    [[nodiscard]] std::size_t memory_bytes() const noexcept {
        return std::accumulate(
            _origins.begin(), _origins.end(), _owners.capacity(),
            [](std::size_t bytes, const std::vector<std::uint8_t>& made_by) {
                return bytes + made_by.capacity();
            });
    }

  private:
    friend class Nodes;
    friend class detail::NetworkMerge;

    static constexpr std::uint8_t owner_geometry = 1U;
    static constexpr std::uint8_t owner_file = 2U;
    static constexpr std::uint8_t owner_user = 4U;

    // The owner flag of a node that `origin` makes.
    [[nodiscard]] static constexpr std::uint8_t owner_flag(
        Origin origin) noexcept {
        switch (rank(origin)) {
            case OriginRank::user:
                return owner_user;
            case OriginRank::file:
                return owner_file;
            case OriginRank::generated:
                break;
        }
        return owner_geometry;
    }

    // Every byte vector: the owner flags, then the origins in NodeQuantity
    // order.
    [[nodiscard]] std::array<std::vector<std::uint8_t>*,
                             node_quantity_count + 1U>
    byte_vectors() noexcept {
        std::array<std::vector<std::uint8_t>*, node_quantity_count + 1U>
            vectors{};
        vectors.front() = &_owners;
        std::ranges::transform(
            _origins, vectors.begin() + 1,
            [](std::vector<std::uint8_t>& made_by) { return &made_by; });
        return vectors;
    }

    [[nodiscard]] std::vector<std::uint8_t>& of(NodeQuantity quantity) {
        return _origins.at(std::to_underlying(quantity));
    }
    [[nodiscard]] const std::vector<std::uint8_t>& of(
        NodeQuantity quantity) const {
        return _origins.at(std::to_underlying(quantity));
    }

    // Calls `visit(vector, value)` for the owner flags and for every origin
    // vector, with the byte a node that `makers` make takes in it.
    template <typename Visit>
    void for_each_with(const NodeMakers& makers, const Visit& visit) {
        visit(_owners, owner_flag(makers.node));
        for (std::size_t quantity = 0U; quantity < node_quantity_count;
             ++quantity) {
            visit(_origins.at(quantity),
                  std::to_underlying(makers.values.at(quantity)));
        }
    }
    // Calls `visit(vector)` for the owner flags and every origin vector.
    template <typename Visit>
    void for_each(const Visit& visit) {
        for (std::vector<std::uint8_t>* made_by : byte_vectors()) {
            visit(*made_by);
        }
    }

    std::vector<std::uint8_t> _owners;
    std::array<std::vector<std::uint8_t>, node_quantity_count> _origins;
};

/**
 * How many formulas of a generator and of a file the node quantities that
 * formulas can target (T, C and the five loads) hold in one model. The
 * formulas of the model count them; the nodes read them on a write outside a
 * solve, and look a formula up only when one of a lower rank may be there.
 * Both hold it, so neither outlives the counts.
 */
class NodeFormulaCounts {
  public:
    /// Whether `quantity` of some node may hold a formula that a value of
    /// rank `writer` removes: one of a lower rank.
    [[nodiscard]] bool may_hold_below(NodeQuantity quantity,
                                      OriginRank writer) const noexcept {
        const RankCounts* counts = of(quantity);
        if (counts == nullptr) {
            return false;
        }
        switch (writer) {
            case OriginRank::user:
                return (counts->generated + counts->file) > 0U;
            case OriginRank::file:
                return counts->generated > 0U;
            case OriginRank::generated:
                break;
        }
        return false;
    }

  private:
    friend class Formulas;

    struct RankCounts {
        std::size_t generated{0U};
        std::size_t file{0U};
    };

    // The counts of `quantity` in `self`; nullptr for a quantity formulas
    // cannot target.
    template <typename Self>
    [[nodiscard]] static auto* counts_of(Self& self,
                                         NodeQuantity quantity) noexcept {
        decltype(&self._t) counts = nullptr;
        switch (quantity) {
            case NodeQuantity::T:
                counts = &self._t;
                break;
            case NodeQuantity::C:
                counts = &self._c;
                break;
            case NodeQuantity::QS:
                counts = &self._qs;
                break;
            case NodeQuantity::QA:
                counts = &self._qa;
                break;
            case NodeQuantity::QE:
                counts = &self._qe;
                break;
            case NodeQuantity::QI:
                counts = &self._qi;
                break;
            case NodeQuantity::QR:
                counts = &self._qr;
                break;
            case NodeQuantity::A:
            case NodeQuantity::POSITION:
            case NodeQuantity::EPS:
            case NodeQuantity::APH:
                break;
        }
        return counts;
    }
    [[nodiscard]] const RankCounts* of(NodeQuantity quantity) const noexcept {
        return counts_of(*this, quantity);
    }
    [[nodiscard]] RankCounts* of(NodeQuantity quantity) noexcept {
        return counts_of(*this, quantity);
    }

    RankCounts _t;
    RankCounts _c;
    RankCounts _qs;
    RankCounts _qa;
    RankCounts _qe;
    RankCounts _qi;
    RankCounts _qr;
};

}  // namespace pycanha
