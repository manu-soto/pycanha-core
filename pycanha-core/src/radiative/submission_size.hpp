#pragma once

#include <algorithm>
#include <cstdint>

namespace pycanha::radiative::detail {

// How many rays each emitter sends in the next GPU submission. Windows resets
// a GPU that spends about 2 s on one, and the time a ray takes is not known
// before: in a closed enclosure that absorbs little it bounces until
// max_bounces. So the first submission is sized as if every ray did, down to
// one ray per emitter, and the next ones by the time the one before took. A
// submission may hold several dispatches, each of rays_per_dispatch() rays per
// emitter at most. The results do not depend on it: a ray's random numbers
// follow its index, not its submission.
class SubmissionSize {
  public:
    SubmissionSize(std::uint32_t max_bounces, std::uint64_t emitters,
                   std::uint64_t dispatches = 1)
        : _dispatch(std::max<std::uint64_t>(1, most_rays / emitters)),
          _most(_dispatch * dispatches),
          _rays(std::max<std::uint64_t>(
              1, most_rays * safe_bounces /
                     std::max<std::uint64_t>(max_bounces, safe_bounces) /
                     emitters)) {}

    [[nodiscard]] std::uint64_t rays_per_emitter() const noexcept {
        return _rays;
    }

    [[nodiscard]] std::uint64_t rays_per_dispatch() const noexcept {
        return _dispatch;
    }

    // The last submission, of `rays` per emitter, took `seconds`.
    void took(std::uint64_t rays, double seconds) noexcept {
        const double growth =
            std::min(target_seconds / std::max(seconds, 1.0e-9), most_growth);
        _rays = std::clamp<std::uint64_t>(
            static_cast<std::uint64_t>(static_cast<double>(rays) * growth), 1,
            _most);
    }

  private:
    // This many rays of this many bounces are well under the limit. They are
    // the most one emitter may send in a dispatch on every device: 65 535
    // workgroups, the width Vulkan guarantees, of the kernels' 64 rays.
    static constexpr std::uint64_t most_rays = std::uint64_t{65'535} * 64;
    static constexpr std::uint64_t safe_bounces = 64;
    static constexpr double target_seconds = 0.25;
    static constexpr double most_growth = 8.0;

    std::uint64_t _dispatch;
    std::uint64_t _most;
    std::uint64_t _rays;
};

}  // namespace pycanha::radiative::detail
