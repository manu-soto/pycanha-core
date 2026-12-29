#include "vk_accum.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "exchange_assemble.hpp"
#include "pair_walk.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/ids.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/aggregate.hpp"
#include "pycanha-core/radiative/direction_grid.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "sunlit_area.hpp"
#include "vf_assemble.hpp"
#include "vk_device.hpp"
#include "vk_scene.hpp"
#include "vk_test_hooks.hpp"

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

// The layout as the device can hold it. The cells are bound to a kernel as one
// buffer, so rows beyond the device's limit are traced in blocks, whatever the
// layout asked for: both layouts give the same result to the bit.
[[nodiscard]] AccumConfig fit_to_device(const SceneImpl& scene,
                                        AccumConfig config,
                                        std::uint64_t cell_bytes) {
    const std::uint64_t faces = scene.num_faces();
    const bool tiled = config.layout == AccumLayout::Tiled;
    if (tiled && config.tile_rows == 0) {
        throw std::invalid_argument(
            "pycanha::radiative: the Tiled layout needs tile_rows > 0");
    }
    const std::uint64_t rows =
        tiled ? std::min<std::uint64_t>(config.tile_rows, faces) : faces;
    const std::uint64_t row_bytes = matrix_columns(faces) * cell_bytes;
    const std::uint64_t limit = scene.device().max_buffer_bytes;
    if (rows * row_bytes <= limit) {
        config.tile_rows = tiled ? static_cast<std::uint32_t>(rows) : 0U;
        return config;
    }
    // 512 MiB: larger blocks trace no faster, and a block is held twice, on
    // the device and on the host.
    constexpr std::uint64_t block_bytes = std::uint64_t{512} << 20U;
    config.layout = AccumLayout::Tiled;
    config.tile_rows = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(std::min(limit, block_bytes) / row_bytes, 1));
    SPDLOG_LOGGER_INFO(pycanha::get_logger(),
                       "radiative: {} x {} cells do not fit in one buffer of "
                       "the device ({} MiB); traced in blocks of {} faces",
                       rows, faces, limit >> 20U, config.tile_rows);
    return config;
}

// Merges one Tiled block (the read-back cells of the block's emitter rows)
// into the host rows. Each emitter adds only into its own host row, so the
// rows merge in parallel without changing any sum (cells add with wrap: the
// exchange lost column may carry negative, wrapped, Russian-roulette
// adjustments). On large scenes this merge, run on one thread, was nearly
// all of a trace's time while the GPU sat idle.
template <typename Cell>
void merge_block_rows(std::span<const Cell> scratch, std::size_t cols,
                      std::span<const std::uint32_t> block_emitters,
                      std::uint32_t row_offset, HostRows& host_rows) {
    const unsigned threads =
        worker_count({}, block_emitters.size(), block_emitters.size() * cols);
    parallel_for_index(block_emitters.size(), threads, [&](std::size_t index) {
        const std::uint32_t face = block_emitters[index];
        host_rows[face].add_dense(scratch.subspan(
            static_cast<std::size_t>(face - row_offset) * cols, cols));
    });
    host_rows.compact(threads);
}

// The assembly's rows cut from a block of the scene's pool, which the next
// trace's assembly takes again.
[[nodiscard]] AssemblyTuning pooled_rows(const SceneImpl& scene) {
    AssemblyTuning tuning;
    tuning.chunks = &scene.row_chunks();
    return tuning;
}

// An accumulator cell buffer is bound as one storage buffer, which a kernel
// can address only up to the device's max_buffer_bytes: beyond it the
// deposits and the readback cover part of the buffer, with no error. The
// face rows are traced in blocks that fit (fit_to_device); the node rows,
// their derivatives and the escape tally are refused here, with the way
// out.
void check_storage_range(const SceneImpl& scene, VkDeviceSize bytes) {
    const std::uint64_t range = scene.device().max_buffer_bytes;
    if (bytes > range) {
        throw std::length_error(
            "pycanha::radiative: the accumulator buffer (" +
            std::to_string(bytes) +
            " bytes) exceeds the device's storage "
            "buffer range (" +
            std::to_string(range) +
            " bytes); use AccumLayout::Tiled with fewer tile_rows");
    }
}

// Cells of an escape-direction tally over `rows` accumulator rows (0 without
// a tally), checked before anything is allocated: no planet part, the
// resolution, the kernel's 32-bit cell index (row * bins + bin) and the
// storage range.
[[nodiscard]] std::uint64_t tally_cell_count(const SceneImpl& scene,
                                             std::uint64_t rows,
                                             std::uint32_t resolution) {
    if (resolution == 0) {
        return 0;
    }
    if (scene.has_planet()) {
        throw std::invalid_argument(
            "pycanha::radiative: an escape tally on a scene with a planet "
            "part: the planet absorbs the escapes toward it, so its loads "
            "would be counted twice; tally the spacecraft alone");
    }
    const std::uint64_t cells =
        std::max<std::uint64_t>(rows, 1) * DirectionGrid(resolution).num_bins();
    if (cells > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(
            "pycanha::radiative: the escape tally needs more cells than a "
            "32-bit index reaches; use the Tiled layout (fewer tile_rows) or "
            "a coarser grid");
    }
    check_storage_range(scene, cells * sizeof(std::uint64_t));
    return cells;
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
// first time its row has an escape (a sky-facing row fills about half its
// cells, where a sparse row would cost twice the 8 bytes of a cell). Rows
// are faces, or nodes in node rows.
void merge_escape_rows(std::span<const std::uint64_t> scratch, std::size_t bins,
                       std::span<const std::uint32_t> rows,
                       std::uint32_t row_offset,
                       std::span<std::vector<std::uint64_t>> host_rows) {
    for (const std::uint32_t row : rows) {
        const std::span<const std::uint64_t> line = scratch.subspan(
            static_cast<std::size_t>(row - row_offset) * bins, bins);
        if (std::ranges::all_of(
                line, [](const std::uint64_t cell) { return cell == 0; })) {
            continue;
        }
        std::vector<std::uint64_t>& host = host_rows[row];
        if (host.empty()) {
            host.assign(bins, 0);
        }
        for (std::size_t bin = 0; bin < bins; ++bin) {
            host[bin] += line[bin];
        }
    }
}

// The absorptance group of each face as the kernel reads it (UINT32_MAX:
// none) and the number of groups, the largest + 1.
struct FaceGroups {
    std::vector<std::uint32_t> groups;
    std::uint32_t count = 0;
};

// Throws when `absorptance_groups` is not one group a face or holds a group
// out of range.
[[nodiscard]] FaceGroups face_groups(
    std::span<const std::int32_t> absorptance_groups, std::size_t faces) {
    if (absorptance_groups.size() != faces) {
        throw std::invalid_argument(
            "pycanha::radiative: absorptance_groups size must match the "
            "face count");
    }
    FaceGroups out;
    out.groups.assign(faces, std::numeric_limits<std::uint32_t>::max());
    std::int32_t largest = -1;
    for (std::size_t face = 0; face < faces; ++face) {
        const std::int32_t group = absorptance_groups[face];
        if (group < -1 ||
            group >= static_cast<std::int32_t>(max_absorptance_groups)) {
            throw std::invalid_argument(
                "pycanha::radiative: an absorptance group is -1 (none) or "
                "0 to " +
                std::to_string(max_absorptance_groups - 1));
        }
        if (group >= 0) {
            out.groups[face] = static_cast<std::uint32_t>(group);
            largest = std::max(largest, group);
        }
    }
    out.count = static_cast<std::uint32_t>(largest + 1);
    return out;
}

// The smallest ray count `rays_per_face` gives a face of a node (a face
// whose column is below `nodes`). Throws when it is not one count a face,
// gives no face of a node any rays, or meets RayDensity without area weights.
[[nodiscard]] std::uint64_t allocation_reference(
    std::span<const std::uint64_t> rays_per_face,
    std::span<const std::uint32_t> face_column, std::uint64_t nodes,
    const TriangulationConfig& tri) {
    if (rays_per_face.size() != face_column.size()) {
        throw std::invalid_argument(
            "pycanha::radiative: rays_per_face size must match the face "
            "count");
    }
    std::uint64_t reference = 0;
    for (std::size_t face = 0; face < rays_per_face.size(); ++face) {
        if (rays_per_face[face] > 0 && face_column[face] < nodes) {
            reference = reference == 0
                            ? rays_per_face[face]
                            : std::min(reference, rays_per_face[face]);
        }
    }
    if (reference == 0) {
        throw std::invalid_argument(
            "pycanha::radiative: rays_per_face gives no face of a node "
            "any rays");
    }
    if (tri.mode == TriangulationMode::RayDensity && !tri.area_weights) {
        // The face assembly would weigh a pair's directions by each
        // face's own rays, which node rows cannot know while tracing.
        throw std::invalid_argument(
            "pycanha::radiative: rays_per_face with RayDensity needs "
            "TriangulationConfig::area_weights (the directions weighed "
            "by area, as node rows weigh them)");
    }
    return reference;
}

}  // namespace

VfAccumImpl::VfAccumImpl(SceneImpl& scene, const AccumConfig& config)
    : _scene(scene),
      _config(fit_to_device(scene, config, sizeof(std::uint32_t))),
      _host_rows(&scene.row_chunks()) {
    const std::uint64_t faces = _scene.num_faces();
    std::uint64_t buffer_rows = faces;
    if (_config.layout == AccumLayout::Tiled) {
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
    _host_rows.clear();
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
        result = assemble_vf(cells, _scene.face_areas(), _rays_per_row, _config,
                             pooled_rows(_scene));
    } else {
        result = assemble_vf(_host_rows.rows(), _scene.face_areas(),
                             _rays_per_row, _config, pooled_rows(_scene));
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
      _config(fit_to_device(scene, config, sizeof(std::uint64_t))),
      _host_rows(&scene.row_chunks()),
      _escape_resolution(escape.resolution) {
    const std::uint64_t faces = _scene.num_faces();
    std::uint64_t buffer_rows = faces;
    if (_config.layout == AccumLayout::Tiled) {
        buffer_rows = _config.tile_rows;
        _host_rows.resize(faces);
    }
    const VkDeviceSize cell_bytes =
        buffer_rows * matrix_columns(faces) * sizeof(std::uint64_t);
    // The tally's arguments are checked before the first buffer exists.
    const VkDeviceSize escape_bytes =
        tally_cell_count(_scene, buffer_rows, _escape_resolution) *
        sizeof(std::uint64_t);
    if (escape_bytes != 0 && _config.layout == AccumLayout::Tiled) {
        _escape_host_rows.resize(faces);
    }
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
    _host_rows.clear();
    for (auto& row : _escape_host_rows) {
        std::vector<std::uint64_t>().swap(row);
    }
    std::ranges::fill(_rays_per_row, 0);
    _optics.clear();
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
    _host_rows.compact(threads);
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
    _optics.take(_scene.materials(), _band);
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
        return _host_rows.rows();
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
        _optics.emissivity(_scene.materials(), _band);
    ExchangeResult result =
        assemble_exchange(ExchangeInputs{.cells = cells(),
                                         .areas = _scene.face_areas(),
                                         .emissivity = emissivity,
                                         .rays_per_row = _rays_per_row,
                                         .fp_scale = _fp_scale,
                                         .band = _band},
                          _config, pooled_rows(_scene));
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

NodeExchangeAccumImpl::NodeExchangeAccumImpl(
    SceneImpl& scene, Band band, std::span<const NodeNum> node_numbers,
    const AccumConfig& config, std::span<const std::int32_t> absorptance_groups,
    std::span<const std::uint64_t> rays_per_face,
    const EscapeTallyConfig& escape)
    : _scene(scene),
      _band(band),
      _config(config),
      _host_rows(&scene.row_chunks()),
      _escape_resolution(escape.resolution) {
    const std::size_t faces = _scene.num_faces();
    if (node_numbers.size() != faces) {
        throw std::invalid_argument(
            "pycanha::radiative: node_numbers size must match the face count");
    }
    std::vector<std::uint32_t> groups;
    if (!absorptance_groups.empty()) {
        FaceGroups by_face = face_groups(absorptance_groups, faces);
        _derivative_count = by_face.count;
        groups = std::move(by_face.groups);
        if (_derivative_count > 0 && config.layout != AccumLayout::Dense) {
            throw std::invalid_argument(
                "pycanha::radiative: absorptance derivatives need the Dense "
                "layout");
        }
    }
    const TriangulationConfig& tri = _config.triangulation;
    if (tri.mode == TriangulationMode::ConstrainedLeastSquares) {
        throw std::invalid_argument(
            "pycanha::radiative: NodeExchangeAccumulator takes "
            "TriangulationMode None or RayDensity; ConstrainedLeastSquares "
            "is a projection over the whole face matrix (use "
            "ExchangeAccumulator)");
    }
    if (tri.keep_full_matrix) {
        throw std::invalid_argument(
            "pycanha::radiative: keep_full_matrix is a face matrix; "
            "NodeExchangeAccumulator never holds one (use "
            "ExchangeAccumulator)");
    }
    if (_config.cutoff.fraction != 0.0) {
        throw std::invalid_argument(
            "pycanha::radiative: AccumConfig::cutoff ranks the couplings of "
            "each face; NodeExchangeAccumulator holds node rows only (use "
            "ExchangeAccumulator, or cut_couplings() on the node matrix)");
    }
    if (!std::isfinite(tri.exponent) || tri.exponent <= 0.0) {
        throw std::invalid_argument(
            "pycanha::radiative: the triangulation exponent must be finite "
            "and greater than zero");
    }
    _nodes = aggregate_nodes(node_numbers);
    const std::uint64_t nodes = _nodes.size();
    const std::uint64_t cols =
        nodes + 1 + static_cast<std::uint64_t>(num_virtual_columns);
    if (cols > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("pycanha::radiative: too many nodes");
    }
    _face_column.assign(faces, static_cast<std::uint32_t>(nodes));
    std::vector<std::uint64_t> node_faces(nodes, 0);
    for (std::size_t face = 0; face < faces; ++face) {
        if (node_numbers[face] == gmm::NO_NODE) {
            continue;
        }
        const auto slot = static_cast<std::uint32_t>(std::distance(
            _nodes.begin(),
            std::ranges::lower_bound(_nodes, node_numbers[face])));
        _face_column[face] = slot;
        ++node_faces[slot];
    }
    const std::uint64_t most_faces =
        node_faces.empty() ? std::uint64_t{0}
                           : *std::ranges::max_element(node_faces);
    _max_node_faces = std::max(_max_node_faces, most_faces);
    if (!rays_per_face.empty()) {
        _allocation_ref =
            allocation_reference(rays_per_face, _face_column, nodes, tri);
        _allocation.assign(rays_per_face.begin(), rays_per_face.end());
    }

    std::uint64_t buffer_rows = nodes;
    if (_config.layout == AccumLayout::Tiled) {
        if (_config.tile_rows == 0) {
            throw std::invalid_argument(
                "pycanha::radiative: the Tiled layout needs tile_rows > 0");
        }
        _config.tile_rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            _config.tile_rows, std::max<std::uint64_t>(nodes, 1)));
        buffer_rows = _config.tile_rows;
        _host_rows.resize(nodes);
    }
    const VkDeviceSize cell_bytes =
        std::max<std::uint64_t>(buffer_rows, 1) * cols * sizeof(std::uint64_t);
    check_storage_range(_scene, cell_bytes);
    // Checked before the first buffer exists, as everything above.
    const std::uint64_t escape_cell_count =
        tally_cell_count(_scene, buffer_rows, _escape_resolution);
    _cells = _scene.create_buffer(cell_bytes, accum_usage,
                                  BufferMemory::DeviceLocal);
    // Dense reads its cells back whole; a Tiled block is compacted on the
    // device and only falls back to a whole readback (absorb_block), which
    // allocates the host mirror when it first happens: on the reference
    // scene's 6 053-row blocks it was 2.1 GB of host memory never touched.
    if (_config.layout == AccumLayout::Dense) {
        _readback = _scene.create_buffer(cell_bytes, readback_usage,
                                         BufferMemory::HostReadback);
    }
    _face_columns_buf = _scene.upload_to_new_buffer(
        _face_column.data(), faces * sizeof(std::uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    // Filled by the first batch (fix_weights); zero until then.
    _face_weights_buf = _scene.create_buffer(
        std::max<VkDeviceSize>(faces * 4 * sizeof(float), 16), accum_usage,
        BufferMemory::DeviceLocal);
    _scene.clear_buffer(_face_weights_buf);
    if (_derivative_count > 0) {
        const VkDeviceSize derivative_bytes = cell_bytes * _derivative_count;
        check_storage_range(_scene, derivative_bytes);
        _groups_buf = _scene.upload_to_new_buffer(
            groups.data(), faces * sizeof(std::uint32_t),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        _derivative_cells = _scene.create_buffer(derivative_bytes, accum_usage,
                                                 BufferMemory::DeviceLocal);
        _derivative_readback = _scene.create_buffer(
            derivative_bytes, readback_usage, BufferMemory::HostReadback);
    }
    if (escape_cell_count != 0) {
        _escape =
            _scene.create_buffer(escape_cell_count * sizeof(std::uint64_t),
                                 accum_usage, BufferMemory::DeviceLocal);
        if (_config.layout == AccumLayout::Tiled) {
            _escape_host_rows.resize(nodes);
        }
    }
    reset();
}

NodeExchangeAccumImpl::~NodeExchangeAccumImpl() {
    _scene.destroy_buffer(_cells);
    _scene.destroy_buffer(_readback);
    _scene.destroy_buffer(_face_columns_buf);
    _scene.destroy_buffer(_face_weights_buf);
    _scene.destroy_buffer(_groups_buf);
    _scene.destroy_buffer(_derivative_cells);
    _scene.destroy_buffer(_derivative_readback);
    _scene.destroy_buffer(_escape);
}

void NodeExchangeAccumImpl::reset() {
    clear_block_scratch();
    _host_rows.clear();
    for (auto& row : _escape_host_rows) {
        std::vector<std::uint64_t>().swap(row);
    }
    _emitters.clear();
    _optics.clear();
    _emitted_area = 0.0;
    _fp_scale = 0.0;
    _rays_per_face = 0;
    _total_rays = 0;
    if (!_allocation.empty()) {
        // The emitters are the allocation's, fixed now: each batch traces a
        // part of them, each face once.
        const std::uint32_t none = num_nodes();
        for (std::uint32_t face = 0; face < _allocation.size(); ++face) {
            if (_allocation[face] > 0 && _face_column[face] != none) {
                _emitters.push_back(face);
            }
        }
        std::ranges::sort(_emitters, [this](std::uint32_t a, std::uint32_t b) {
            return _face_column[a] != _face_column[b]
                       ? _face_column[a] < _face_column[b]
                       : a < b;
        });
        _traced.assign(_allocation.size(), 0);
        _rays_per_face = _allocation_ref;
    }
}

void NodeExchangeAccumImpl::clear_block_scratch() {
    _scene.clear_buffer(_cells);
    if (_derivative_count > 0) {
        _scene.clear_buffer(_derivative_cells);
    }
    if (_escape_resolution != 0) {
        _scene.clear_buffer(_escape);
    }
}

void NodeExchangeAccumImpl::absorb_escape(std::span<const std::uint32_t> rows,
                                          std::uint32_t row_offset) {
    if (_escape_resolution == 0) {
        return;
    }
    const ScopedReadback staging(_scene, _escape);
    merge_escape_rows(
        staging.cells(static_cast<std::size_t>(_config.tile_rows) *
                      escape_bins()),
        escape_bins(), rows, row_offset, _escape_host_rows);
}

std::vector<std::uint32_t> NodeExchangeAccumImpl::prepare_emitters(
    std::vector<std::uint32_t> emitters) {
    if (emitters.empty()) {
        return emitters;  // nothing to trace (rays_per_face == 0)
    }
    const std::uint32_t none = num_nodes();
    std::erase_if(emitters, [this, none](const std::uint32_t face) {
        return _face_column[face] == none;
    });
    if (emitters.empty() && (_emitters.empty() || !_allocation.empty())) {
        return emitters;  // no face of a node: not the first batch either
    }
    std::ranges::sort(emitters, [this](std::uint32_t a, std::uint32_t b) {
        return _face_column[a] != _face_column[b]
                   ? _face_column[a] < _face_column[b]
                   : a < b;
    });
    if (std::ranges::adjacent_find(emitters) != emitters.end()) {
        throw std::invalid_argument(
            "pycanha::radiative: an emitter is listed twice; a "
            "NodeExchangeAccumulator needs every emitter to send the same "
            "rays");
    }
    if (!_allocation.empty()) {
        // A part of the allocation, each face once over all batches.
        for (const std::uint32_t face : emitters) {
            if (_allocation[face] == 0) {
                throw std::invalid_argument(
                    "pycanha::radiative: face " + std::to_string(face) +
                    " has no rays in this accumulator's rays_per_face");
            }
            if (_traced[face] != 0) {
                throw std::invalid_argument(
                    "pycanha::radiative: face " + std::to_string(face) +
                    " was traced already; with rays_per_face each face is "
                    "traced once, with its rays");
            }
        }
    } else if (_emitters.empty()) {
        _emitters = emitters;
    } else if (emitters != _emitters) {
        throw std::invalid_argument(
            "pycanha::radiative: every batch of a NodeExchangeAccumulator must "
            "trace the emitters of its first (the face pair weights were "
            "fixed by them); reset it or use another accumulator");
    }
    const bool first_batch = !_optics.taken();
    _optics.take(_scene.materials(), _band);
    if (first_batch) {
        fix_weights();
    }
    return emitters;
}

void NodeExchangeAccumImpl::fix_weights() {
    const std::size_t faces = _face_column.size();
    const std::size_t nodes = _nodes.size();
    const std::vector<double> emissivity =
        _optics.emissivity(_scene.materials(), _band);
    const std::span<const double> areas = _scene.face_areas();
    _node_scale.assign(nodes, 0.0);
    _node_emissive_area.assign(nodes, 0.0);
    for (std::size_t face = 0; face < faces; ++face) {
        const std::uint32_t node = _face_column[face];
        if (node < nodes) {
            const double emissive = areas[face] * emissivity[face];
            _node_scale[node] = std::max(_node_scale[node], emissive);
            _node_emissive_area[node] += emissive;
        }
    }
    // (share, u as a float and the rest of the double, unused) per face. u is
    // the face's area when it emits: on a trace where every emitter sends the
    // same rays, A / N and A over the mean rays (both settings of
    // area_weights) only differ by the common N, which the weight's ratio
    // cancels.
    constexpr std::size_t record = 4;
    std::vector<float> weights(record * faces, 0.0F);
    for (std::size_t face = 0; face < faces; ++face) {
        const std::uint32_t node = _face_column[face];
        if (node < nodes && _node_scale[node] > 0.0) {
            weights[record * face] = static_cast<float>(
                areas[face] * emissivity[face] / _node_scale[node]);
        }
    }
    _emitted_area = 0.0;
    for (const std::uint32_t face : _emitters) {
        const auto high = static_cast<float>(areas[face]);
        weights[(record * face) + 1] = high;
        weights[(record * face) + 2] =
            static_cast<float>(areas[face] - static_cast<double>(high));
        _emitted_area += areas[face] * emissivity[face];
        if (!_allocation.empty()) {
            // A ray of a face traced N times carries N_ref / N of the unit:
            // the face's rays add up to what N_ref uniform rays would. The u
            // above stays the area: the two directions of a pair are weighed
            // by area whatever the rays (TriangulationConfig::area_weights).
            weights[(record * face) + 3] =
                static_cast<float>(static_cast<double>(_allocation_ref) /
                                   static_cast<double>(_allocation[face]));
        }
    }
    _scene.upload_to_device_buffer(_face_weights_buf, weights.data(),
                                   weights.size() * sizeof(float));
}

void NodeExchangeAccumImpl::check_allocation(
    std::span<const std::uint32_t> emitters,
    std::uint64_t rays_per_face) const {
    const auto other = std::ranges::find_if(
        emitters, [this, rays_per_face](std::uint32_t face) {
            return _allocation[face] != rays_per_face;
        });
    if (other != emitters.end()) {
        throw std::invalid_argument(
            "pycanha::radiative: face " + std::to_string(*other) +
            " is allocated " + std::to_string(_allocation[*other]) +
            " rays; this batch traces " + std::to_string(rays_per_face));
    }
}

float NodeExchangeAccumImpl::prepare_batch(std::uint64_t rays_per_face) {
    if (!_allocation.empty()) {
        // Every face's rays add up to N_ref units whatever its N: the row
        // budget is that of a uniform trace of N_ref rays.
        if (_fp_scale <= 0.0) {
            _fp_scale = select_fp_scale(_allocation_ref * _max_node_faces);
        }
        if (_allocation_ref * _max_node_faces >
            max_cumulative_rays(_fp_scale)) {
            throw std::invalid_argument(
                "pycanha::radiative: the allocation exceeds the fixed-point "
                "accumulation range of the largest node");
        }
        return static_cast<float>(_fp_scale);
    }
    // A node row holds the deposits of all its faces' rays.
    if (_fp_scale <= 0.0) {
        _fp_scale = select_fp_scale(rays_per_face * _max_node_faces);
    }
    if ((_rays_per_face + rays_per_face) * _max_node_faces >
        max_cumulative_rays(_fp_scale)) {
        throw std::invalid_argument(
            "pycanha::radiative: cumulative rays_per_face exceeds the "
            "fixed-point accumulation range of the largest node; reset the "
            "accumulator or use fewer rays");
    }
    return static_cast<float>(_fp_scale);
}

void NodeExchangeAccumImpl::absorb_block(std::span<const std::uint32_t> rows,
                                         std::uint32_t row_offset) {
    if (_readback.buffer == VK_NULL_HANDLE) {
        _readback = _scene.create_buffer(_cells.size, readback_usage,
                                         BufferMemory::HostReadback);
    }
    _scene.read_back(_cells, _readback);
    const std::size_t cols =
        columns() + static_cast<std::size_t>(num_virtual_columns);
    const std::span<const std::uint64_t> scratch(
        static_cast<const std::uint64_t*>(checked_mapped(_readback)),
        static_cast<std::size_t>(_config.tile_rows) * cols);
    merge_block_rows(scratch, cols, rows, row_offset, _host_rows);
}

void NodeExchangeAccumImpl::absorb_compact(
    std::span<const std::uint32_t> rows, std::span<const std::uint32_t> first,
    std::span<const std::uint32_t> counts,
    std::span<const std::uint64_t> entries) {
    const unsigned threads = worker_count({}, rows.size(), entries.size());
    parallel_for_index(rows.size(), threads, [&](std::size_t index) {
        _host_rows[rows[index]].add_sparse(
            entries.subspan(static_cast<std::size_t>(first[index]) * 2,
                            static_cast<std::size_t>(counts[index]) * 2));
    });
    _host_rows.compact(threads);
}

void NodeExchangeAccumImpl::record_batch(
    std::span<const std::uint32_t> emitters, std::uint64_t rays_per_face) {
    if (!_allocation.empty()) {
        for (const std::uint32_t face : emitters) {
            _traced[face] = 1;
        }
    } else {
        _rays_per_face += rays_per_face;
    }
    _total_rays += rays_per_face * emitters.size();
}

ExchangeCellSource NodeExchangeAccumImpl::cells() const {
    if (_config.layout != AccumLayout::Dense) {
        return _host_rows.rows();
    }
    const std::size_t nodes = _nodes.size();
    if (nodes == 0) {
        return std::span<const std::uint64_t>();
    }
    _scene.read_back(_cells, _readback);
    return std::span<const std::uint64_t>(
        static_cast<const std::uint64_t*>(checked_mapped(_readback)),
        nodes * (columns() + static_cast<std::size_t>(num_virtual_columns)));
}

template <typename Use>
auto NodeExchangeAccumImpl::with_escape_cells(const Use& use) const {
    if (_config.layout != AccumLayout::Dense) {
        return use(EscapeCellSource(
            std::span<const std::vector<std::uint64_t>>(_escape_host_rows)));
    }
    const ScopedReadback staging(_scene, _escape);
    return use(EscapeCellSource(staging.cells(_nodes.size() * escape_bins())));
}

std::uint64_t NodeExchangeAccumImpl::escape_balance_error() const {
    if (_escape_resolution == 0) {
        return 0;
    }
    const ExchangeCellSource matrix = cells();
    return with_escape_cells([&](const EscapeCellSource& source) {
        return node_escape_balance_error(matrix, source, _nodes.size(),
                                         escape_bins());
    });
}

NodeExchangeResult NodeExchangeAccumImpl::build_result() const {
    if (!_allocation.empty()) {
        // A face left out would leave its node rows short of its share.
        const auto missing = std::ranges::count_if(
            _emitters,
            [this](std::uint32_t face) { return _traced[face] == 0; });
        if (missing > 0) {
            throw std::logic_error(
                "pycanha::radiative: " + std::to_string(missing) +
                " face(s) of rays_per_face not traced yet");
        }
    }
    const std::size_t nodes = _nodes.size();
    const std::size_t cols =
        columns() + static_cast<std::size_t>(num_virtual_columns);
    NodeExchangeResult result = assemble_node_exchange(
        NodeExchangeInputs{.cells = cells(),
                           .num_nodes = nodes,
                           .node_scale = _node_scale,
                           .node_emissive_area = _node_emissive_area,
                           .rays_per_face = _rays_per_face,
                           .emitted_area = _emitted_area,
                           .fp_scale = _fp_scale,
                           .band = _band},
        _config);
    result.nodes = _nodes;
    result.stats.total_rays = _total_rays;
    result.stats.rays_per_face = _rays_per_face;
    if (_escape_resolution != 0) {
        result.escape = with_escape_cells([&](const EscapeCellSource& source) {
            return assemble_node_escape(
                NodeEscapeInputs{.cells = source,
                                 .num_nodes = nodes,
                                 .bins = escape_bins(),
                                 .node_scale = _node_scale,
                                 .rays_per_face = _rays_per_face,
                                 .fp_scale = _fp_scale});
        });
    }
    if (_derivative_count > 0 && nodes > 0) {
        // Each group's cells out of the side-by-side buffer, assembled as the
        // factors are (signed, 1024 deposit units a cell unit), every entry
        // kept: a derivative has no threshold of its own.
        _scene.read_back(_derivative_cells, _derivative_readback);
        const std::span<const std::uint64_t> all(
            static_cast<const std::uint64_t*>(
                checked_mapped(_derivative_readback)),
            nodes * cols * _derivative_count);
        AccumConfig exact = _config;
        exact.sparse_threshold = 0.0;
        std::vector<std::uint64_t> group_cells(nodes * cols);
        for (std::uint32_t group = 0; group < _derivative_count; ++group) {
            for (std::size_t cell = 0; cell < group_cells.size(); ++cell) {
                group_cells[cell] = all[(cell * _derivative_count) + group];
            }
            NodeExchangeResult derivative = assemble_node_exchange(
                NodeExchangeInputs{
                    .cells = std::span<const std::uint64_t>(group_cells),
                    .num_nodes = nodes,
                    .node_scale = _node_scale,
                    .node_emissive_area = _node_emissive_area,
                    .rays_per_face = _rays_per_face,
                    .emitted_area = _emitted_area,
                    .fp_scale = _fp_scale,
                    .band = _band,
                    .signed_cells = true,
                    .cell_multiplier = derivative_cell_multiplier},
                exact);
            result.absorptance_derivatives.push_back(
                std::move(derivative.factors));
        }
    } else if (_derivative_count > 0) {
        result.absorptance_derivatives.assign(
            _derivative_count, SparseMatrix(0, num_node_virtual_columns));
    }
    return result;
}

SolarAccumImpl::SolarAccumImpl(SceneImpl& scene)
    : _scene(scene),
      _sunlit(sunlit_area(scene.face_areas(), scene.default_emitters())) {
    const std::uint64_t faces = _scene.num_faces();
    const VkDeviceSize cell_bytes = faces * sizeof(std::uint64_t);
    _direct = _scene.create_buffer(cell_bytes, accum_usage,
                                   BufferMemory::DeviceLocal);
    _total = _scene.create_buffer(cell_bytes, accum_usage,
                                  BufferMemory::DeviceLocal);
    _diffuse = _scene.create_buffer(cell_bytes, accum_usage,
                                    BufferMemory::DeviceLocal);
    _direct_readback = _scene.create_buffer(cell_bytes, readback_usage,
                                            BufferMemory::HostReadback);
    _total_readback = _scene.create_buffer(cell_bytes, readback_usage,
                                           BufferMemory::HostReadback);
    _diffuse_readback = _scene.create_buffer(cell_bytes, readback_usage,
                                             BufferMemory::HostReadback);
    _area_units = std::max<std::uint64_t>(
        1, static_cast<std::uint64_t>(std::ceil(_sunlit.total)));
    reset();
}

SolarAccumImpl::~SolarAccumImpl() {
    _scene.destroy_buffer(_direct);
    _scene.destroy_buffer(_total);
    _scene.destroy_buffer(_diffuse);
    _scene.destroy_buffer(_direct_readback);
    _scene.destroy_buffer(_total_readback);
    _scene.destroy_buffer(_diffuse_readback);
}

void SolarAccumImpl::reset() {
    _scene.clear_buffer(_direct);
    _scene.clear_buffer(_total);
    _scene.clear_buffer(_diffuse);
    _diffuse_mode = SolarDiffuse::Trace;
    _sun_recorded = false;
    _fp_scale = 0.0;
    _rays_per_face = 0;
    _total_rays = 0;
}

SolarAccumImpl::BatchSetup SolarAccumImpl::prepare_batch(
    const SolarState& sun, SolarDiffuse diffuse, std::uint64_t rays_per_face,
    double ray_area) {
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
        _diffuse_mode = diffuse;
        _sun_recorded = true;
    } else if (!(_sun.direction.array() == direction.array()).all() ||
               _sun.irradiance != sun.irradiance) {
        throw std::invalid_argument(
            "pycanha::radiative: all batches of a solar accumulator must use "
            "the same SolarState; use a fresh accumulator per sun snapshot");
    } else if (diffuse != _diffuse_mode) {
        throw std::invalid_argument(
            "pycanha::radiative: all batches of a solar accumulator must use "
            "the same solar_diffuse (a traced total holds the diffuse light a "
            "tallied one leaves out); use a fresh accumulator");
    }
    // A sun-plane ray carries its rectangle's area, which can exceed the
    // emitters' total: the deposit units then follow it.
    const auto ray_units = static_cast<std::uint64_t>(std::ceil(ray_area));
    if (_fp_scale <= 0.0) {
        _area_units = std::max(_area_units, ray_units);
        _fp_scale = select_fp_scale(rays_per_face * _area_units);
        warn_if_coarse(_sunlit, _fp_scale);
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
    const bool tallied = _sun_recorded && _diffuse_mode == SolarDiffuse::Tally;
    if (tallied) {
        result.diffuse = Eigen::VectorXd::Zero(faces);
    }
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
    if (tallied) {
        // The same fixed-point scale and normalisation as the absorbed cells.
        _scene.read_back(_diffuse, _diffuse_readback);
        const std::span<const std::uint64_t> diffuse(
            static_cast<const std::uint64_t*>(
                checked_mapped(_diffuse_readback)),
            static_cast<std::size_t>(faces));
        for (Eigen::Index face = 0; face < faces; ++face) {
            result.diffuse(face) =
                _sun.irradiance *
                static_cast<double>(diffuse[static_cast<std::size_t>(face)]) *
                norm;
        }
    }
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

std::uint32_t device_rows(ExchangeAccumulator& accumulator) {
    const ExchangeAccumImpl& impl = accumulator.impl();
    return impl.layout() == AccumLayout::Tiled ? impl.tile_rows()
                                               : impl.scene().num_faces();
}

}  // namespace pycanha::radiative::detail
