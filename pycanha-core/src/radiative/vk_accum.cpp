#include "vk_accum.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "exchange_assemble.hpp"
#include "pair_walk.hpp"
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

// Merges one Tiled block (the read-back cells of the block's emitter rows)
// into the host rows. Each emitter adds only into its own host row, so the
// rows merge in parallel without changing any sum (cells add with wrap: the
// exchange lost column may carry negative, wrapped, Russian-roulette
// adjustments). On large scenes this merge, run on one thread, was nearly
// all of a trace's time while the GPU sat idle.
template <typename Cell>
void merge_block_rows(std::span<const Cell> scratch, std::size_t cols,
                      std::span<const std::uint32_t> block_emitters,
                      std::uint32_t row_offset,
                      std::vector<HostCountRow>& host_rows) {
    const unsigned threads =
        worker_count({}, block_emitters.size(), block_emitters.size() * cols);
    parallel_for_index(block_emitters.size(), threads, [&](std::size_t index) {
        const std::uint32_t face = block_emitters[index];
        host_rows[face].add_dense(scratch.subspan(
            static_cast<std::size_t>(face - row_offset) * cols, cols));
    });
}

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
    check_storage_range(_scene, cell_bytes);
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
    merge_block_rows(scratch, cols, block_emitters, row_offset, _host_rows);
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
                                     const AccumConfig& config)
    : _scene(scene), _band(band), _config(config) {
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
        buffer_rows * matrix_columns(faces) * sizeof(std::uint64_t);
    check_storage_range(_scene, cell_bytes);
    _cells = _scene.create_buffer(cell_bytes, accum_usage,
                                  BufferMemory::DeviceLocal);
    _readback = _scene.create_buffer(cell_bytes, readback_usage,
                                     BufferMemory::HostReadback);
    _rays_per_row.assign(faces, 0);
    reset();
}

ExchangeAccumImpl::~ExchangeAccumImpl() {
    _scene.destroy_buffer(_cells);
    _scene.destroy_buffer(_readback);
}

void ExchangeAccumImpl::reset() {
    clear_block_scratch();
    for (auto& row : _host_rows) {
        row.clear();
    }
    std::ranges::fill(_rays_per_row, 0);
    _fp_scale = 0.0;
    _rays_per_face = 0;
    _total_rays = 0;
}

void ExchangeAccumImpl::clear_block_scratch() { _scene.clear_buffer(_cells); }

void ExchangeAccumImpl::absorb_block(
    std::span<const std::uint32_t> block_emitters, std::uint32_t row_offset) {
    _scene.read_back(_cells, _readback);
    const std::size_t cols = matrix_columns(_scene.num_faces());
    const std::span<const std::uint64_t> scratch(
        static_cast<const std::uint64_t*>(checked_mapped(_readback)),
        static_cast<std::size_t>(_config.tile_rows) * cols);
    merge_block_rows(scratch, cols, block_emitters, row_offset, _host_rows);
}

void ExchangeAccumImpl::absorb_compact(
    std::span<const std::uint32_t> block_emitters,
    std::span<const std::uint32_t> first, std::span<const std::uint32_t> counts,
    std::span<const std::uint64_t> entries) {
    const unsigned threads =
        worker_count({}, block_emitters.size(), entries.size());
    parallel_for_index(block_emitters.size(), threads, [&](std::size_t index) {
        _host_rows[block_emitters[index]].add_sparse(
            entries.subspan(static_cast<std::size_t>(first[index]) * 2,
                            static_cast<std::size_t>(counts[index]) * 2));
    });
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
    result.stats.total_rays = _total_rays;
    result.stats.rays_per_face = _rays_per_face;
    return result;
}

std::uint64_t ExchangeAccumImpl::conservation_error() const {
    return exchange_conservation_error(cells(), _rays_per_row, _fp_scale);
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
    // A sun sample carries at most cos * A of the face it is drawn on, and
    // only the default emitters draw samples (a planet's faces never do), so
    // their area bounds every cell. A planet's area here drove the
    // fixed-point scale to 1: one deposit unit per square metre, and every
    // lit face got S A whatever its angle to the sun.
    const std::span<const std::uint32_t> emitters = _scene.default_emitters();
    const double total_area = std::accumulate(
        emitters.begin(), emitters.end(), 0.0,
        [areas](double sum, std::uint32_t face) { return sum + areas[face]; });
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
    const SolarState& sun, std::uint64_t rays_per_face, double ray_area) {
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
    // A sun-plane ray carries its rectangle's area, which can exceed the
    // emitters' total: the deposit units then follow it.
    const auto ray_units = static_cast<std::uint64_t>(std::ceil(ray_area));
    if (_fp_scale <= 0.0) {
        _area_units = std::max(_area_units, ray_units);
        _fp_scale = select_fp_scale(rays_per_face * _area_units);
    } else if (ray_units > _area_units) {
        throw std::invalid_argument(
            "pycanha::radiative: a later solar batch carries more energy per "
            "ray than the accumulator's scale allows; use a fresh accumulator");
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
