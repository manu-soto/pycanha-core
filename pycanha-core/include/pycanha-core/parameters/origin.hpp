#pragma once

#include <cstdint>
#include <string_view>
#include <utility>

namespace pycanha {

// Who wrote a formula, a table, a coupling or a node value. A generator owns
// what it wrote under its origin: a regeneration removes or overwrites it,
// then writes it again. Anything added one at a time is the user's.
enum class Origin : std::uint8_t {
    user,
    // The conduction builder that turns the geometry into the network.
    conduction_builder,
    // The reader of geometry models in the .erg / .etms format.
    etms_reader,
    // The readers of thermal models (.d and .TMD files).
    esatan_tmm_reader,
    // The reader of geometry models in the STEP-TAS format.
    steptas_gmm_reader,
    // The writer of the loads of an orbit, as tables against time.
    orbital_loads,
    // The radiative computation and the retracer, which write radiative
    // couplings.
    radiative,
    // Nobody: a node value no one has given, left at its default. Anyone may
    // write it. Never the maker of a write, a formula, a table or a coupling.
    none,
};

// The three precedence ranks of an origin, lowest first: a value made by a
// higher rank is never replaced by one made by a lower rank. A file is the
// user's model, so it ranks above what pycanha computes, and below what the
// user sets by hand.
enum class OriginRank : std::uint8_t {
    generated,
    file,
    user,
};

[[nodiscard]] constexpr OriginRank rank(Origin origin) noexcept {
    switch (origin) {
        case Origin::user:
            return OriginRank::user;
        case Origin::etms_reader:
        case Origin::esatan_tmm_reader:
        case Origin::steptas_gmm_reader:
            return OriginRank::file;
        case Origin::conduction_builder:
        case Origin::orbital_loads:
        case Origin::radiative:
        case Origin::none:
            return OriginRank::generated;
    }
    return OriginRank::generated;
}

// The one rule of which producer may write a stored value: it may when the
// value's maker ranks at most as high as the producer. A producer can
// therefore always rewrite its own values.
[[nodiscard]] constexpr bool may_overwrite(Origin producer,
                                           Origin stored) noexcept {
    return rank(stored) <= rank(producer);
}

namespace detail {

// A maker as stored beside a coupling or a node value: the Origin in the low
// bits (the eight origins take three), and in the top bit a mark that a
// formula of a generator or a file may target the value (a user formula is
// never removed by a value write, so it needs none). The formulas set the
// mark on their targets when they are compiled and keep it while they are
// edited; a value write looks a formula up only where the mark is set, or
// where the marks are not complete. Every read of a stored maker drops the
// mark.
inline constexpr std::uint8_t formula_mark = 0x80U;
inline constexpr std::uint8_t origin_bits = 0x7FU;

// The maker held in a stored byte, without the formula mark.
[[nodiscard]] constexpr Origin origin_in(std::uint8_t stored) noexcept {
    return static_cast<Origin>(stored & origin_bits);
}
[[nodiscard]] constexpr Origin origin_in(Origin stored) noexcept {
    return origin_in(std::to_underlying(stored));
}
// Whether a stored byte carries the formula mark.
[[nodiscard]] constexpr bool has_formula_mark(std::uint8_t stored) noexcept {
    return (stored & formula_mark) != 0U;
}
[[nodiscard]] constexpr bool has_formula_mark(Origin stored) noexcept {
    return has_formula_mark(std::to_underlying(stored));
}
// `maker` as stored in place of `stored`: it keeps the formula mark there.
[[nodiscard]] constexpr Origin with_mark_of(Origin maker,
                                            Origin stored) noexcept {
    const auto mark =
        static_cast<std::uint8_t>(std::to_underlying(stored) & formula_mark);
    return static_cast<Origin>(std::to_underlying(maker) | mark);
}
// What is stored once a value that has `stored` now gets back the maker held
// in `kept`: `stored` when a compiled formula of a generator or a file gives
// the value, whose mark it carries.
[[nodiscard]] constexpr Origin restored_maker(Origin stored,
                                              Origin kept) noexcept {
    return has_formula_mark(stored) ? stored : origin_in(kept);
}

}  // namespace detail

// The enumerator name, e.g. "conduction_builder".
[[nodiscard]] std::string_view to_string(Origin origin) noexcept;

}  // namespace pycanha
