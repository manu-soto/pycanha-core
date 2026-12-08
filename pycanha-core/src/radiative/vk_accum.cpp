#include "vk_accum.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "exchange_assemble.hpp"
#include "pair_walk.hpp"
#include "pycanha-core/radiative/direction_grid.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "vf_assemble.hpp"
#include "vk_device.hpp"
#include "vk_scene.hpp"

namespace pycanha::radiative::detail {

namespace {

// Largest power of two S with rays_per_face * S <= 2^58. Powers of two are
// exact in f32 and make to_fp(1.0) == S on the GPU, so a row's expected
// balance is the exact integer rays * S; the 2^58 budget leaves 32x
// cumulative-ray headroom before a u64 row balance could overflow, with a
// deposit resolution (1/S) still far below Monte-Carlo noise.
[[nodiscard]] double select_fp_scale(std::uint64_t rays_per_face) {
    constexpr int budget_bits = 58;
    const int rays_bits =
        rays_per_face > 1 ? std::bit_width(rays_per_face - 1) : 0;
    return std::ldexp(1.0, std::max(budget_bits - rays_bits, 0));
}

// Cumulative rays_per_face a fixed-point accumulator can absorb before its
// u64 balances could overflow.
[[nodiscard]] std::uint64_t max_cumulative_rays(double fp_scale) {
    return (std::uint64_t{1} << 63U) / static_cast<std::uint64_t>(fp_scale);
}

// Usage for a device-local cell buffer: the kernels atomically add into it
// (storage), clear_buffer fills it (transfer dst) and read_back copies out
// of it (transfer src). The casts keep the signed enum constants out of the
// bitwise expression.
constexpr auto accum_usage =
    static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) |
    static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_SRC_BIT) |
    static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_DST_BIT);
constexpr auto readback_usage =
    static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_DST_BIT);

// An accumulator cell buffer is bound as one storage buffer, which a kernel
// can address only up to the device's maxStorageBufferRange: beyond it the
// deposits and the readback cover part of the buffer, with no error (a Dense
// exchange buffer a few GiB beyond a 4 GiB range lost most of its
// couplings). Refused here, with the way out.
void check_storage_range(const SceneImpl& scene, VkDeviceSize bytes) {
    const std::uint64_t range = scene.device().max_storage_buffer_range;
    if (range > 0 && bytes > range) {
        throw std::length_error(
            "pycanha::radiative: the accumulator buffer (" +
            std::to_string(bytes) +
            " bytes) exceeds the device's storage "
            "buffer range (" +
            std::to_string(range) +
            " bytes); use AccumLayout::Tiled with fewer tile_rows");
    }
}

// A host-visible copy of a device buffer that exists only while it is read.
// The escape tally's cells are read once per result (Dense) or per block
// (Tiled), so no mirror of them is held between reads.
class ScopedReadback {
  public:
    ScopedReadback(SceneImpl& scene, const GpuBuffer& source)
        : _scene(scene),
          _staging(scene.create_buffer(source.size, readback_usage,
                                       BufferMemory::HostReadback)) {
        try {
            _scene.read_back(source, _staging);
        } catch (...) {
            _scene.destroy_buffer(_staging);
            throw;
        }
    }
    ~ScopedReadback() { _scene.destroy_buffer(_staging); }
    ScopedReadback(const ScopedReadback&) = delete;
    ScopedReadback& operator=(const ScopedReadback&) = delete;
    ScopedReadback(ScopedReadback&&) = delete;
    ScopedReadback& operator=(ScopedReadback&&) = delete;

    // The first `count` u64 cells.
    [[nodiscard]] std::span<const std::uint64_t> cells(
        std::size_t count) const {
        return {static_cast<const std::uint64_t*>(checked_mapped(_staging)),
                count};
    }

  private:
    SceneImpl& _scene;
    GpuBuffer _staging;
};

// Adds a block's tally rows into the host rows, a dense row allocated the
// first time its face has an escape (a sky-facing row fills about half its
// cells, where a map would cost several times the 8 bytes of a cell).
void merge_escape_rows(std::span<const std::uint64_t> scratch, std::size_t bins,
                       std::span<const std::uint32_t> block_emitters,
                       std::uint32_t row_offset,
                       std::span<std::vector<std::uint64_t>> host_rows) {
    for (const std::uint32_t face : block_emitters) {
        const std::span<const std::uint64_t> line = scratch.subspan(
            static_cast<std::size_t>(face - row_offset) * bins, bins);
        if (std::ranges::all_of(
                line, [](const std::uint64_t cell) { return cell == 0; })) {
            continue;
        }
        std::vector<std::uint64_t>& row = host_rows[face];
        if (row.empty()) {
            row.assign(bins, 0);
        }
        for (std::size_t bin = 0; bin < bins; ++bin) {
            row[bin] += line[bin];
        }
    }
}

}  // namespace

VfAccumImpl::VfAccumImpl(SceneImpl& scene, const AccumConfig& config)
    : _scene(scene), _config(config) {
    const std::uint64_t faces = _scene.num_faces();
    std::uint64_t buffer_rows = faces;
    if (_config.layout == AccumLayout::Tiled) {
        if (_config.tile_rows == 0) {
            throw std::invalid_argument(
                "pycanha::radiative: the Tiled layout needs tile_rows > 0");
        }
        _config.tile_rows = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(_config.tile_rows, faces));
        buffer_rows = _config.tile_rows;
        _host_rows.resize(faces);
    }
    const VkDeviceSize cell_bytes =
        buffer_rows * matrix_columns(faces) * sizeof(std::uint32_t);
    _counts = _scene.create_buffer(cell_bytes, accum_usage,
                                   BufferMemory::DeviceLocal);
    _readback = _scene.create_buffer(cell_bytes, readback_usage,
                                     BufferMemory::HostReadback);
    _rays_per_row.assign(faces, 0);
    reset();
}

VfAccumImpl::~VfAccumImpl() {
    _scene.destroy_buffer(_counts);
    _scene.destroy_buffer(_readback);
}

void VfAccumImpl::reset() {
    clear_block_scratch();
    for (auto& row : _host_rows) {
        row.clear();
    }
    std::ranges::fill(_rays_per_row, 0);
    _rays_per_face = 0;
    _total_rays = 0;
}

void VfAccumImpl::clear_block_scratch() { _scene.clear_buffer(_counts); }

void VfAccumImpl::absorb_block(std::span<const std::uint32_t> block_emitters,
                               std::uint32_t row_offset) {
    _scene.read_back(_counts, _readback);
    const std::size_t cols = matrix_columns(_scene.num_faces());
    const std::span<const std::uint32_t> scratch(
        static_cast<const std::uint32_t*>(checked_mapped(_readback)),
        static_cast<std::size_t>(_config.tile_rows) * cols);
    for (const std::uint32_t face : block_emitters) {
        const std::size_t row = face - row_offset;
        auto& host_row = _host_rows[face];
        for (std::size_t col = 0; col < cols; ++col) {
            const std::uint32_t cell = scratch[(row * cols) + col];
            if (cell != 0) {
                host_row[static_cast<std::uint32_t>(col)] += cell;
            }
        }
    }
}

void VfAccumImpl::record_batch(std::span<const std::uint32_t> emitters,
                               std::uint64_t rays_per_face) {
    for (const std::uint32_t face : emitters) {
        _rays_per_row[face] += rays_per_face;
    }
    _rays_per_face += rays_per_face;
    _total_rays += rays_per_face * emitters.size();
}

VfResult VfAccumImpl::build_result() const {
    const std::size_t faces = _scene.num_faces();
    VfResult result;
    if (_config.layout == AccumLayout::Dense) {
        _scene.read_back(_counts, _readback);
        const std::span<const std::uint32_t> cells(
            static_cast<const std::uint32_t*>(checked_mapped(_readback)),
            faces * matrix_columns(faces));
        result =
            assemble_vf(cells, _scene.face_areas(), _rays_per_row, _config);
    } else {
        result = assemble_vf(std::span<const HostCountRow>(_host_rows),
                             _scene.face_areas(), _rays_per_row, _config);
    }
    result.stats.total_rays = _total_rays;
    result.stats.rays_per_face = _rays_per_face;
    // TODO(radiative): fill gpu_time from timestamp queries around each
    // dispatch chunk.
    return result;
}

ExchangeAccumImpl::ExchangeAccumImpl(SceneImpl& scene, Band band,
                                     const AccumConfig& config,
                                     const EscapeTallyConfig& escape)
    : _scene(scene),
      _band(band),
      _config(config),
      _escape_resolution(escape.resolution) {
    const std::uint64_t faces = _scene.num_faces();
    std::uint64_t buffer_rows = faces;
    if (_config.layout == AccumLayout::Tiled) {
        if (_config.tile_rows == 0) {
            throw std::invalid_argument(
                "pycanha::radiative: the Tiled layout needs tile_rows > 0");
        }
        _config.tile_rows = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(_config.tile_rows, faces));
        buffer_rows = _config.tile_rows;
        _host_rows.resize(faces);
    }
    // The tally's arguments are checked before the first buffer exists.
    VkDeviceSize escape_bytes = 0;
    if (_escape_resolution != 0) {
        if (_scene.has_planet()) {
            throw std::invalid_argument(
                "pycanha::radiative: an escape tally on a scene with a "
                "planet part: the planet absorbs the escapes toward it, so "
                "its loads would be counted twice; tally the spacecraft "
                "alone");
        }
        const std::uint64_t escape_cells =
            buffer_rows * DirectionGrid(_escape_resolution).num_bins();
        // The kernel addresses a tally cell as row * bins + bin in 32 bits.
        if (escape_cells > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument(
                "pycanha::radiative: the escape tally needs more cells than "
                "a 32-bit index reaches; use the Tiled layout (fewer "
                "tile_rows) or a coarser grid");
        }
        escape_bytes = escape_cells * sizeof(std::uint64_t);
        check_storage_range(_scene, escape_bytes);
        if (_config.layout == AccumLayout::Tiled) {
            _escape_host_rows.resize(faces);
        }
    }
    const VkDeviceSize cell_bytes =
        buffer_rows * matrix_columns(faces) * sizeof(std::uint64_t);
    // A throw from a constructor never reaches the destructor, so whatever
    // was allocated before it is freed here.
    try {
        _cells = _scene.create_buffer(cell_bytes, accum_usage,
                                      BufferMemory::DeviceLocal);
        _readback = _scene.create_buffer(cell_bytes, readback_usage,
                                         BufferMemory::HostReadback);
        if (escape_bytes != 0) {
            _escape = _scene.create_buffer(escape_bytes, accum_usage,
                                           BufferMemory::DeviceLocal);
        }
        _rays_per_row.assign(faces, 0);
        reset();
    } catch (...) {
        _scene.destroy_buffer(_escape);
        _scene.destroy_buffer(_readback);
        _scene.destroy_buffer(_cells);
        throw;
    }
}

ExchangeAccumImpl::~ExchangeAccumImpl() {
    _scene.destroy_buffer(_cells);
    _scene.destroy_buffer(_readback);
    _scene.destroy_buffer(_escape);
}

void ExchangeAccumImpl::reset() {
    clear_block_scratch();
    for (auto& row : _host_rows) {
        row.clear();
    }
    for (auto& row : _escape_host_rows) {
        std::vector<std::uint64_t>().swap(row);
    }
    std::ranges::fill(_rays_per_row, 0);
    _fp_scale = 0.0;
    _rays_per_face = 0;
    _total_rays = 0;
}

void ExchangeAccumImpl::clear_block_scratch() {
    _scene.clear_buffer(_cells);
    if (_escape_resolution != 0) {
        _scene.clear_buffer(_escape);
    }
}

void ExchangeAccumImpl::absorb_block(
    std::span<const std::uint32_t> block_emitters, std::uint32_t row_offset) {
    _scene.read_back(_cells, _readback);
    const std::size_t cols = matrix_columns(_scene.num_faces());
    const std::span<const std::uint64_t> scratch(
        static_cast<const std::uint64_t*>(checked_mapped(_readback)),
        static_cast<std::size_t>(_config.tile_rows) * cols);
    for (const std::uint32_t face : block_emitters) {
        const std::size_t row = face - row_offset;
        auto& host_row = _host_rows[face];
        // Cells add with wrap: the lost column may carry negative (wrapped)
        // Russian-roulette adjustments.
        for (std::size_t col = 0; col < cols; ++col) {
            const std::uint64_t cell = scratch[(row * cols) + col];
            if (cell != 0) {
                host_row[static_cast<std::uint32_t>(col)] += cell;
            }
        }
    }
}

void ExchangeAccumImpl::absorb_escape(
    std::span<const std::uint32_t> block_emitters, std::uint32_t row_offset) {
    if (_escape_resolution == 0) {
        return;
    }
    const ScopedReadback staging(_scene, _escape);
    merge_escape_rows(
        staging.cells(static_cast<std::size_t>(_config.tile_rows) *
                      escape_bins()),
        escape_bins(), block_emitters, row_offset, _escape_host_rows);
}

float ExchangeAccumImpl::prepare_batch(std::uint64_t rays_per_face) {
    if (_fp_scale <= 0.0) {
        _fp_scale = select_fp_scale(rays_per_face);
    }
    if (_rays_per_face + rays_per_face > max_cumulative_rays(_fp_scale)) {
        throw std::invalid_argument(
            "pycanha::radiative: cumulative rays_per_face exceeds the "
            "fixed-point accumulation range; reset the accumulator or use "
            "fewer rays");
    }
    return static_cast<float>(_fp_scale);
}

void ExchangeAccumImpl::record_batch(std::span<const std::uint32_t> emitters,
                                     std::uint64_t rays_per_face) {
    for (const std::uint32_t face : emitters) {
        _rays_per_row[face] += rays_per_face;
    }
    _rays_per_face += rays_per_face;
    _total_rays += rays_per_face * emitters.size();
}

ExchangeCellSource ExchangeAccumImpl::cells() const {
    if (_config.layout != AccumLayout::Dense) {
        return std::span<const HostCountRow>(_host_rows);
    }
    _scene.read_back(_cells, _readback);
    const std::size_t faces = _scene.num_faces();
    return std::span<const std::uint64_t>(
        static_cast<const std::uint64_t*>(checked_mapped(_readback)),
        faces * matrix_columns(faces));
}

template <typename Use>
auto ExchangeAccumImpl::with_escape_cells(const Use& use) const {
    if (_config.layout != AccumLayout::Dense) {
        return use(EscapeCellSource(
            std::span<const std::vector<std::uint64_t>>(_escape_host_rows)));
    }
    const ScopedReadback staging(_scene, _escape);
    return use(EscapeCellSource(staging.cells(
        static_cast<std::size_t>(_scene.num_faces()) * escape_bins())));
}

ExchangeResult ExchangeAccumImpl::build_result() const {
    const std::vector<double> emissivity =
        band_emissivity(_scene.materials(), _band);
    ExchangeResult result =
        assemble_exchange(ExchangeInputs{.cells = cells(),
                                         .areas = _scene.face_areas(),
                                         .emissivity = emissivity,
                                         .rays_per_row = _rays_per_row,
                                         .fp_scale = _fp_scale,
                                         .band = _band},
                          _config);
    if (_escape_resolution != 0) {
        SparseMatrix escape =
            with_escape_cells([&](const EscapeCellSource& source) {
                return assemble_escape(
                    EscapeInputs{.cells = source,
                                 .bins = escape_bins(),
                                 .areas = _scene.face_areas(),
                                 .emissivity = emissivity,
                                 .rays_per_row = _rays_per_row,
                                 .fp_scale = _fp_scale});
            });
        if (_config.triangulation.mode ==
            TriangulationMode::ConstrainedLeastSquares) {
            match_stored_space(escape, result.factors);
        }
        result.escape = std::move(escape);
    }
    result.stats.total_rays = _total_rays;
    result.stats.rays_per_face = _rays_per_face;
    return result;
}

std::uint64_t ExchangeAccumImpl::conservation_error() const {
    const ExchangeCellSource matrix = cells();
    std::uint64_t error =
        exchange_conservation_error(matrix, _rays_per_row, _fp_scale);
    if (_escape_resolution != 0) {
        error = std::max(error,
                         with_escape_cells([&](const EscapeCellSource& source) {
                             return escape_balance_error(
                                 matrix, source, escape_bins(), _rays_per_row);
                         }));
    }
    return error;
}

SolarAccumImpl::SolarAccumImpl(SceneImpl& scene) : _scene(scene) {
    const std::uint64_t faces = _scene.num_faces();
    const VkDeviceSize cell_bytes = faces * sizeof(std::uint64_t);
    _direct = _scene.create_buffer(cell_bytes, accum_usage,
                                   BufferMemory::DeviceLocal);
    _total = _scene.create_buffer(cell_bytes, accum_usage,
                                  BufferMemory::DeviceLocal);
    _direct_readback = _scene.create_buffer(cell_bytes, readback_usage,
                                            BufferMemory::HostReadback);
    _total_readback = _scene.create_buffer(cell_bytes, readback_usage,
                                           BufferMemory::HostReadback);
    const std::span<const double> areas = _scene.face_areas();
    const double total_area = std::accumulate(areas.begin(), areas.end(), 0.0);
    _area_units = std::max<std::uint64_t>(
        1, static_cast<std::uint64_t>(std::ceil(total_area)));
    reset();
}

SolarAccumImpl::~SolarAccumImpl() {
    _scene.destroy_buffer(_direct);
    _scene.destroy_buffer(_total);
    _scene.destroy_buffer(_direct_readback);
    _scene.destroy_buffer(_total_readback);
}

void SolarAccumImpl::reset() {
    _scene.clear_buffer(_direct);
    _scene.clear_buffer(_total);
    _sun_recorded = false;
    _fp_scale = 0.0;
    _rays_per_face = 0;
    _total_rays = 0;
}

SolarAccumImpl::BatchSetup SolarAccumImpl::prepare_batch(
    const SolarState& sun, std::uint64_t rays_per_face) {
    const double norm = sun.direction.norm();
    if (!(norm > 0.0)) {
        throw std::invalid_argument(
            "pycanha::radiative: the sun direction must be a nonzero vector");
    }
    if (sun.irradiance < 0.0) {
        throw std::invalid_argument(
            "pycanha::radiative: the solar irradiance cannot be negative");
    }
    const Vector3D direction = sun.direction / norm;
    if (!_sun_recorded) {
        _sun.direction = direction;
        _sun.irradiance = sun.irradiance;
        _sun_recorded = true;
    } else if (!(_sun.direction.array() == direction.array()).all() ||
               _sun.irradiance != sun.irradiance) {
        throw std::invalid_argument(
            "pycanha::radiative: all batches of a solar accumulator must use "
            "the same SolarState; use a fresh accumulator per sun snapshot");
    }
    if (_fp_scale <= 0.0) {
        _fp_scale = select_fp_scale(rays_per_face * _area_units);
    }
    if ((_rays_per_face + rays_per_face) * _area_units >
        max_cumulative_rays(_fp_scale)) {
        throw std::invalid_argument(
            "pycanha::radiative: cumulative rays_per_face exceeds the "
            "fixed-point accumulation range; reset the accumulator or use "
            "fewer rays");
    }
    return BatchSetup{.sun_dir = {static_cast<float>(direction.x()),
                                  static_cast<float>(direction.y()),
                                  static_cast<float>(direction.z())},
                      .fp_scale = static_cast<float>(_fp_scale)};
}

void SolarAccumImpl::record_batch(std::uint64_t rays_per_face,
                                  std::size_t num_emitters) {
    _rays_per_face += rays_per_face;
    _total_rays += rays_per_face * num_emitters;
}

SolarResult SolarAccumImpl::build_result() const {
    const auto faces = static_cast<Eigen::Index>(_scene.num_faces());
    SolarResult result;
    result.direct = Eigen::VectorXd::Zero(faces);
    result.total = Eigen::VectorXd::Zero(faces);
    result.stats.total_rays = _total_rays;
    result.stats.rays_per_face = _rays_per_face;
    if (_rays_per_face == 0 || _fp_scale <= 0.0) {
        return result;
    }

    _scene.read_back(_direct, _direct_readback);
    _scene.read_back(_total, _total_readback);
    const std::span<const std::uint64_t> direct(
        static_cast<const std::uint64_t*>(checked_mapped(_direct_readback)),
        static_cast<std::size_t>(faces));
    const std::span<const std::uint64_t> total(
        static_cast<const std::uint64_t*>(checked_mapped(_total_readback)),
        static_cast<std::size_t>(faces));

    const std::span<const double> areas = _scene.face_areas();
    const auto rays = static_cast<double>(_rays_per_face);
    const double norm = (1.0 / _fp_scale) / rays;
    double stderr_sum = 0.0;
    double stderr_max = 0.0;
    std::size_t stderr_entries = 0;
    for (Eigen::Index face = 0; face < faces; ++face) {
        const auto index = static_cast<std::size_t>(face);
        const double area = areas[index];
        if (area <= 0.0) {
            continue;  // no geometry on this face, nothing was deposited
        }
        // Deposits already carry the emitting face's area, so the
        // accumulated cells ARE the absorbed watts (per unit irradiance).
        const double direct_watts =
            _sun.irradiance * static_cast<double>(direct[index]) * norm;
        const double total_watts =
            _sun.irradiance * static_cast<double>(total[index]) * norm;
        result.direct(face) = direct_watts;
        result.total(face) = total_watts;
        if (total_watts > 0.0) {
            // Advisory precision estimate: the Bernoulli bound on the flux
            // fraction (exact only without concentration above 1 sun),
            // scaled back to watts.
            const double flux_fraction = total_watts / (_sun.irradiance * area);
            const double entry_stderr =
                _sun.irradiance * area *
                std::sqrt(std::min(flux_fraction, 1.0) *
                          std::max(1.0 - flux_fraction, 0.0) / rays);
            stderr_sum += entry_stderr;
            stderr_max = std::max(stderr_max, entry_stderr);
            ++stderr_entries;
        }
    }
    result.stats.mean_stderr =
        stderr_entries > 0 ? stderr_sum / static_cast<double>(stderr_entries)
                           : 0.0;
    result.stats.max_stderr = stderr_max;
    return result;
}

}  // namespace pycanha::radiative::detail
