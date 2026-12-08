#pragma once

#include <memory>

#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/settings.hpp"

namespace pycanha::radiative {

class RadiativeScene;

namespace detail {
class VfAccumImpl;
class ExchangeAccumImpl;
class SolarAccumImpl;
}  // namespace detail

// Owns the GPU-side counting buffer plus the bookkeeping needed to turn raw
// counts into a VfResult. Batch-additive: successive accumulate_vf calls add
// up; reset() clears everything. Cells are integers, so results are
// bit-deterministic for a given seed regardless of dispatch shape.
class VfAccumulator {
  public:
    // Dense allocates the full num_num_faces x num_faces buffer up front (the
    // small-model fast path); Tiled bounds GPU memory to tile_rows x
    // num_faces and streams row blocks into host-side sparse storage. Both
    // produce bit-identical results for the same seed.
    explicit VfAccumulator(const RadiativeScene& scene,
                           AccumConfig config = {});
    ~VfAccumulator();
    VfAccumulator(VfAccumulator&&) noexcept;
    VfAccumulator& operator=(VfAccumulator&&) noexcept;
    VfAccumulator(const VfAccumulator&) = delete;
    VfAccumulator& operator=(const VfAccumulator&) = delete;

    void reset();
    // Readback + normalization + statistics. Callable repeatedly; each call
    // reflects everything accumulated so far.
    [[nodiscard]] VfResult result() const;

    [[nodiscard]] detail::VfAccumImpl& impl() noexcept;

  private:
    std::unique_ptr<detail::VfAccumImpl> _impl;
};

// Exchange-factor accumulator: u64 fixed-point energy cells plus per-row
// space/lost balances. The band is fixed at construction (mixing bands in
// one matrix would be meaningless). Same Dense/Tiled layout semantics and
// bit-determinism guarantees as VfAccumulator.
//
// `escape` with a nonzero resolution also tallies the escaping energy by
// direction (EscapeTallyConfig; ExchangeResult::escape), in the same layout
// and with the same guarantees. The constructor throws
// std::invalid_argument for a resolution above
// DirectionGrid::max_resolution, for a tally whose cell index would not fit
// the kernel's 32 bits, for a scene with a planet part and on the Metal
// backend, and std::length_error for a tally buffer beyond the device's
// storage-buffer range (then use the Tiled layout or a coarser grid);
// accumulate_exchange throws std::invalid_argument for a normal_emission
// trace into a tally.
class ExchangeAccumulator {
  public:
    explicit ExchangeAccumulator(const RadiativeScene& scene, Band band,
                                 AccumConfig config = {},
                                 EscapeTallyConfig escape = {});
    ~ExchangeAccumulator();
    ExchangeAccumulator(ExchangeAccumulator&&) noexcept;
    ExchangeAccumulator& operator=(ExchangeAccumulator&&) noexcept;
    ExchangeAccumulator(const ExchangeAccumulator&) = delete;
    ExchangeAccumulator& operator=(const ExchangeAccumulator&) = delete;

    void reset();
    [[nodiscard]] ExchangeResult result() const;
    // Max over rows of |full row sum - rays * scale| in raw fixed-point
    // units (wrapping u64 arithmetic, virtual bucket columns included).
    // Zero by construction — the kernel flushes every ray's remaining
    // balance into a column — so a nonzero value means a broken kernel,
    // not Monte-Carlo noise. With an escape tally, also the max over rows
    // of |tally row sum - space cell|, zero by construction as well.
    [[nodiscard]] std::uint64_t conservation_error() const;

    [[nodiscard]] detail::ExchangeAccumImpl& impl() noexcept;

  private:
    std::unique_ptr<detail::ExchangeAccumImpl> _impl;
};

// Solar-absorption accumulator: per-face direct/total energy vectors
// (the solar kernel is O(Nf); there is no matrix and no layout distinction).
class SolarAccumulator {
  public:
    explicit SolarAccumulator(const RadiativeScene& scene);
    ~SolarAccumulator();
    SolarAccumulator(SolarAccumulator&&) noexcept;
    SolarAccumulator& operator=(SolarAccumulator&&) noexcept;
    SolarAccumulator(const SolarAccumulator&) = delete;
    SolarAccumulator& operator=(const SolarAccumulator&) = delete;

    void reset();
    [[nodiscard]] SolarResult result() const;

    [[nodiscard]] detail::SolarAccumImpl& impl() noexcept;

  private:
    std::unique_ptr<detail::SolarAccumImpl> _impl;
};

}  // namespace pycanha::radiative
