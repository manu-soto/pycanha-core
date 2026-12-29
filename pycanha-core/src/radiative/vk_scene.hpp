#pragma once

// src-private scene implementation: geometry/material upload, emission
// tables, acceleration structures, the compute pipelines (vf / exchange /
// solar) and their chunked dispatch.

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/scene_part.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "row_arena.hpp"
#include "vk_device.hpp"

namespace pycanha::radiative::detail {

class VfAccumImpl;
class ExchangeAccumImpl;
class NodeExchangeAccumImpl;
class SolarAccumImpl;

// Minimal RAII-by-owner buffer: created/destroyed by SceneImpl helpers.
struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    void* mapped = nullptr;  // non-null only for host-visible buffers
    VkDeviceSize size = 0;
};

// Where a buffer's memory must live. The distinction is not cosmetic: on a
// discrete GPU a host-visible allocation sits in system RAM, so every shader
// access to it crosses PCIe. Measured on an RTX 4070 with an 8000-face model,
// moving the accumulators and the scene tables into VRAM is worth 28x end to
// end; on a 600-face model it is worth nothing, because 117 KB of tables live
// in L2 once they are first touched and never leave.
//
// So the rule is: anything whose size grows with the model is DeviceLocal,
// filled by a staging copy and read back by another. What stays HostUpload is
// only what the host has to rewrite between dispatches and is small enough to
// stay cache-resident whatever the model: the instance records, the TLAS
// build input and the emitter list.
enum class BufferMemory {
    DeviceLocal,   // VRAM, never mapped; reached through transfers
    HostUpload,    // mapped, written by the host and read by the kernels
    HostReadback,  // mapped, written by a transfer and read by the host
};

// Host-visible buffers are created with the mapped flag; a null mapping
// would be a logic error, and checking makes that explicit.
[[nodiscard]] inline void* checked_mapped(const GpuBuffer& buffer) {
    if (buffer.mapped == nullptr) {
        throw std::logic_error("pycanha::radiative: buffer is not host-mapped");
    }
    return buffer.mapped;
}

// C++ mirror of the InstanceData struct in kernels/common.slang — must
// match byte-for-byte (scalar layout, 80 bytes). tf_rows are rotation rows
// with the translation in .w (world = R * p + t).
struct InstanceDataGpu {
    std::uint64_t vertices_addr;
    std::uint64_t indices_addr;
    std::uint64_t tri_face_addr;
    std::uint32_t part_id;
    std::uint32_t flags;
    std::array<std::array<float, 4>, 3> tf_rows;
};
static_assert(sizeof(InstanceDataGpu) == 80);
// InstanceDataGpu::flags bit of a celestial-body part (INSTANCE_FLAG_PLANET).
inline constexpr std::uint32_t instance_flag_planet = 1;

// C++ mirror of the Push struct in kernels/common.slang (scalar layout,
// 96 bytes).
struct PushConstants {
    std::uint32_t row_offset;
    std::uint32_t num_emitters;
    std::uint32_t rays_this_chunk;
    std::uint32_t ray_index_offset;
    std::uint32_t batch_seed;
    std::uint32_t max_bounces;
    std::uint32_t flags;
    std::uint32_t num_faces;
    float energy_threshold;
    float fp_scale;
    float inv_fp_scale;
    float pad0;  // unused: keeps the 64-byte layout
    std::array<float, 3> sun_dir;
    float blend_exponent;  // exchange node rows only
    std::array<float, 3> plane_origin;
    float plane_len1;
    float plane_len2;
    float plane_area;
    // Exchange kernel with the escape tally: cells per side of its grid.
    std::uint32_t escape_resolution;
    // Solar kernel, SolarSource::SunGrid: cells along the plane's first side.
    std::uint32_t sun_grid_cols;
};
static_assert(sizeof(PushConstants) == 96);

class SceneImpl {
  public:
    SceneImpl(DeviceImpl& device, std::vector<ScenePart> parts,
              MaterialTable materials);
    ~SceneImpl();
    SceneImpl(const SceneImpl&) = delete;
    SceneImpl& operator=(const SceneImpl&) = delete;
    SceneImpl(SceneImpl&&) = delete;
    SceneImpl& operator=(SceneImpl&&) = delete;

    void set_part_transform(std::uint32_t part_id,
                            const gmm::CoordinateTransformation& world_tf);
    void commit();

    void accumulate_vf(VfAccumImpl& acc, const TraceSettings& settings,
                       std::span<const std::uint32_t> emitters);
    void accumulate_exchange(ExchangeAccumImpl& acc,
                             const TraceSettings& settings,
                             std::span<const std::uint32_t> emitters);
    // The exchange kernel in node rows (NodeExchangeAccumulator).
    void accumulate_exchange(NodeExchangeAccumImpl& acc,
                             const TraceSettings& settings,
                             std::span<const std::uint32_t> emitters);
    void accumulate_solar(const SolarState& sun, SolarAccumImpl& acc,
                          const TraceSettings& settings);
    // SolarSource::SunPlane (called by accumulate_solar).
    void accumulate_solar_plane(const SolarState& sun, SolarAccumImpl& acc,
                                const TraceSettings& settings);
    void update_materials(const MaterialTable& materials);

    [[nodiscard]] std::uint32_t num_faces() const noexcept {
        return _num_faces;
    }
    [[nodiscard]] const MaterialTable& materials() const noexcept {
        return _materials;
    }
    [[nodiscard]] std::span<const double> face_areas() const noexcept {
        return _face_areas;
    }
    // Active, non-planet faces with geometry: the faces that draw sun samples
    // and the default emitters of the matrix kernels.
    [[nodiscard]] std::span<const std::uint32_t> default_emitters()
        const noexcept {
        return _default_emitters;
    }
    [[nodiscard]] DeviceImpl& device() const noexcept { return _device; }
    // Whether a part of the scene is a celestial body (PartKind).
    [[nodiscard]] bool has_planet() const noexcept {
        return std::ranges::any_of(
            _instances_host, [](const InstanceDataGpu& instance) {
                return (instance.flags & instance_flag_planet) != 0U;
            });
    }
    // GPU bytes resident after construction (geometry, acceleration
    // structures, tables) — the fixed cost of the scene for the memory
    // estimate; accumulators come on top.
    [[nodiscard]] std::uint64_t scene_bytes() const noexcept {
        return _scene_bytes;
    }
    // Where the rows of this scene's accumulators and assemblies take their
    // memory from: one trace's blocks serve the next (each orbit position,
    // each band) instead of going back to the system in between.
    [[nodiscard]] ChunkPool& row_chunks() const noexcept { return _row_chunks; }

    // Buffer helpers shared with the accumulator implementations.
    [[nodiscard]] GpuBuffer create_buffer(VkDeviceSize size,
                                          VkBufferUsageFlags usage,
                                          BufferMemory memory);
    void destroy_buffer(GpuBuffer& buffer) noexcept;
    // Zeroes a DeviceLocal buffer on the device. The accumulators are not
    // mapped, so clearing them is a transfer command, not a memset.
    void clear_buffer(const GpuBuffer& buffer);
    // Copies the whole of `src` into the mapped `staging` buffer and makes
    // it readable on the host. `staging` must be at least as large as
    // `src`; on return `checked_mapped(staging)` holds the contents.
    void read_back(const GpuBuffer& src, const GpuBuffer& staging);
    // Creates a DeviceLocal buffer and fills it through a staging copy.
    // The kernels read these tables on every ray, so on a discrete GPU a
    // host-visible one would put each of those loads on the PCIe bus: on a
    // 8000-face model that is measured at 20x end to end. Empty inputs get a
    // minimal valid buffer (Vulkan forbids zero-sized ones), zeroed.
    [[nodiscard]] GpuBuffer upload_to_new_buffer(const void* data,
                                                 std::size_t bytes,
                                                 VkBufferUsageFlags usage);
    // Refills an existing DeviceLocal buffer created by the above. `target`
    // must already carry VK_BUFFER_USAGE_TRANSFER_DST_BIT.
    void upload_to_device_buffer(const GpuBuffer& target, const void* data,
                                 std::size_t bytes);

  private:
    struct PartGpu {
        GpuBuffer vertices;
        GpuBuffer indices;
        GpuBuffer tri_face;
        GpuBuffer blas_storage;
        VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
        VkDeviceAddress blas_address = 0;
        std::uint32_t num_triangles = 0;
    };

    [[nodiscard]] VkDeviceAddress buffer_address(const GpuBuffer& buffer) const;
    // Scratch memory for acceleration-structure builds of up to `size` bytes,
    // and the address in it that a build uses.
    [[nodiscard]] GpuBuffer create_scratch(VkDeviceSize size);
    [[nodiscard]] VkDeviceAddress scratch_address(
        const GpuBuffer& scratch) const;
    // Records commands into a one-shot command buffer, submits on the
    // compute queue and waits for completion.
    template <class Record>
    void submit_once(Record&& record);

    void upload_geometry(const std::vector<ScenePart>& parts);
    void upload_part(const ScenePart& part, std::size_t index);
    void build_face_tables(const std::vector<ScenePart>& parts);
    void build_emission_tables(const std::vector<ScenePart>& parts);
    void build_blas(const std::vector<ScenePart>& parts);
    void build_tlas_first();
    void rebuild_tlas();
    void write_instance_buffers();
    void create_pipelines();
    [[nodiscard]] VkPipeline build_compute_pipeline(
        std::span<const std::uint32_t> spirv, const char* what) const;
    // The pipeline of a kernel for the settings' sampler: `random` as built
    // by create_pipelines, or the kernel's QMC build (`spirv`, compiled with
    // PYCANHA_QMC), made into a pipeline on first use.
    [[nodiscard]] VkPipeline pipeline_for(VkPipeline random, VkPipeline& sobol,
                                          std::span<const std::uint32_t> spirv,
                                          const char* what,
                                          const TraceSettings& settings);
    // Points descriptor `binding` of the scene's set at `buffer`. Only valid
    // while no submitted work uses the set (every dispatch here is waited).
    void write_storage_descriptor(std::uint32_t binding, VkBuffer buffer) const;
    // Everything about one kernel launch that is not the emitter list or the
    // trace settings. The caller has already pointed descriptors 10-12 at
    // the right accumulator buffers.
    struct KernelDispatch {
        VkPipeline pipeline = VK_NULL_HANDLE;
        std::uint32_t row_offset = 0;
        std::uint32_t flags = 0;
        float fp_scale = 1.0F;
        std::array<float, 3> sun_dir = {0.0F, 0.0F, 0.0F};
        // SolarSource::SunPlane only (see the Push struct).
        std::array<float, 3> plane_origin = {0.0F, 0.0F, 0.0F};
        float plane_len1 = 0.0F;
        float plane_len2 = 0.0F;
        float plane_area = 0.0F;
        // Exchange node rows only: the real columns of a row (nodes + 1;
        // 0 = the scene's faces) and the blend exponent.
        std::uint32_t columns = 0;
        float blend_exponent = 0.0F;
        // Exchange with the escape tally only: cells per side of its grid.
        std::uint32_t escape_resolution = 0;
        // SolarSource::SunGrid only: cells along the plane's first side.
        std::uint32_t sun_grid_cols = 0;
    };
    // The exchange pipeline for a trace: the sampler's build, with or
    // without the escape tally. The tally's builds are created on first use,
    // so a scene that never tallies never compiles them.
    [[nodiscard]] VkPipeline exchange_pipeline(const TraceSettings& settings,
                                               bool escape);
    // The solar pipeline for a trace: the sampler's build, with diffuse
    // reflections followed or tallied (SolarDiffuse). The tallied builds are
    // created on first use.
    [[nodiscard]] VkPipeline solar_pipeline(const TraceSettings& settings);
    // Points descriptors 9-12 at a solar accumulator's buffers (12: its
    // diffuse cells when the settings tally them, else the dummy).
    void write_solar_descriptors(const SolarAccumImpl& acc,
                                 const TraceSettings& settings) const;
    // Traces settings.rays_per_face rays for `emitters` (all within
    // [row_offset, row_offset + accumulator rows)), in batches of at most
    // the device's max_dispatch_emitters.
    void dispatch_rows(const KernelDispatch& kernel,
                       std::span<const std::uint32_t> emitters,
                       const TraceSettings& settings);
    // One batch of the above, split into watchdog-safe ray chunks.
    void dispatch_batch(const KernelDispatch& kernel,
                        std::span<const std::uint32_t> emitters,
                        const TraceSettings& settings);
    // Uploads an emitter list into _emitters_buf (grown when needed) and
    // points descriptor 4 at it.
    void upload_emitters(std::span<const std::uint32_t> emitters);
    // Tiled exchange: compacts the block just traced on the device and merges
    // its non-zero cells into the accumulator's host rows (kernels/
    // compact.slang), instead of reading the whole block back. False when the
    // block cannot go this way (no compaction kernel, more rows than one
    // launch takes, or PYCANHA_TILED_DENSE_READBACK=1): the caller then reads
    // it back whole. The block's cells are left as they were either way.
    // `block` are the block's accumulator rows (absolute: the emitter faces,
    // or in node rows the nodes), `columns` a row's real columns; the
    // accumulator takes them through absorb_compact. Defined in the .cpp,
    // which holds every use.
    template <class Accumulator>
    [[nodiscard]] bool compact_block(Accumulator& acc,
                                     std::span<const std::uint32_t> block,
                                     std::uint32_t row_offset,
                                     std::uint32_t columns);
    // Shared argument validation of the accumulate_* entry points; returns
    // the effective emitter list (the default list when `emitters` is
    // empty). An empty return means there is nothing to trace.
    [[nodiscard]] std::vector<std::uint32_t> resolve_emitters(
        std::span<const std::uint32_t> emitters,
        const TraceSettings& settings) const;

    DeviceImpl& _device;
    MaterialTable _materials;
    std::uint32_t _num_faces = 0;
    std::vector<double> _face_areas;
    std::vector<std::uint32_t> _default_emitters;
    // Live sum of create_buffer allocations; snapshotted into _scene_bytes
    // at the end of construction (build scratch is already freed by then).
    std::uint64_t _allocated_bytes = 0;
    std::uint64_t _scene_bytes = 0;
    // Host memory of the accumulators' and assemblies' rows, kept from one
    // trace for the next (row_arena.hpp).
    mutable ChunkPool _row_chunks;

    std::vector<PartGpu> _parts;
    std::vector<InstanceDataGpu> _instances_host;  // updated by transforms
    // Part-local bounding box of each part (empty for a planet part): the
    // sun-plane source covers their current world boxes.
    std::vector<Eigen::AlignedBox3d> _part_local_boxes;

    GpuBuffer _instance_ssbo;   // InstanceDataGpu[]
    GpuBuffer _tlas_instances;  // VkAccelerationStructureInstanceKHR[]
    GpuBuffer _tlas_storage;
    GpuBuffer _tlas_scratch;
    VkAccelerationStructureKHR _tlas = VK_NULL_HANDLE;

    GpuBuffer _materials_buf;
    GpuBuffer _face_record_buf;
    GpuBuffer _face_areas_buf;  // f32 pair areas (solar kernel weighting)
    GpuBuffer _emit_tri_offset_buf;
    GpuBuffer _emit_tri_part_buf;
    GpuBuffer _emit_tri_prim_buf;
    GpuBuffer _emit_cum_area_buf;
    GpuBuffer _emitters_buf;  // grown on demand per accumulate call
    // Placeholder behind accumulator bindings a kernel does not use — the
    // descriptor set always holds valid buffers.
    GpuBuffer _dummy_buf;

    VkDescriptorSetLayout _set_layout = VK_NULL_HANDLE;
    VkPipelineLayout _pipeline_layout = VK_NULL_HANDLE;
    VkPipeline _vf_pipeline = VK_NULL_HANDLE;
    VkPipeline _exchange_pipeline = VK_NULL_HANDLE;
    VkPipeline _solar_pipeline = VK_NULL_HANDLE;
    // Sampler::Sobol variants, built on the first trace that asks for them.
    VkPipeline _vf_pipeline_qmc = VK_NULL_HANDLE;
    VkPipeline _exchange_pipeline_qmc = VK_NULL_HANDLE;
    VkPipeline _solar_pipeline_qmc = VK_NULL_HANDLE;
    // The exchange kernel with the escape tally, for each sampler; built on
    // the first trace that asks for them.
    VkPipeline _exchange_escape_pipeline = VK_NULL_HANDLE;
    VkPipeline _exchange_escape_pipeline_qmc = VK_NULL_HANDLE;
    // The solar kernel with the diffuse tally (SolarDiffuse::Tally), for each
    // sampler; built on the first trace that asks for them.
    VkPipeline _solar_tally_pipeline = VK_NULL_HANDLE;
    VkPipeline _solar_tally_pipeline_qmc = VK_NULL_HANDLE;
    // Tiled block compaction (compact_block): the kernel, a u32 per block row
    // (counts, then each row's first output pair) on the device and its
    // mapped copy for both directions, and the (column, cell) output pairs
    // with their readback, grown on demand.
    VkPipeline _compact_pipeline = VK_NULL_HANDLE;
    bool _compact_disabled = false;  // PYCANHA_TILED_DENSE_READBACK=1
    GpuBuffer _compact_counts;
    GpuBuffer _compact_counts_io;
    GpuBuffer _compact_entries;
    GpuBuffer _compact_entries_rb;
    VkDescriptorPool _descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet _descriptor_set = VK_NULL_HANDLE;

    VkCommandPool _command_pool = VK_NULL_HANDLE;
    VkFence _fence = VK_NULL_HANDLE;
};

}  // namespace pycanha::radiative::detail
