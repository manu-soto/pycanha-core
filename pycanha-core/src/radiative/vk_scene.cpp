#include "vk_scene.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "face_record.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/mesh/ops/compute_areas.hpp"
#include "pycanha-core/gmm/mesh/trimesh.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/radiative/kernels/compact_spv.h"
#include "pycanha-core/radiative/kernels/exchange_escape_qmc_spv.h"
#include "pycanha-core/radiative/kernels/exchange_escape_spv.h"
#include "pycanha-core/radiative/kernels/exchange_qmc_spv.h"
#include "pycanha-core/radiative/kernels/exchange_spv.h"
#include "pycanha-core/radiative/kernels/solar_qmc_spv.h"
#include "pycanha-core/radiative/kernels/solar_spv.h"
#include "pycanha-core/radiative/kernels/solar_tally_qmc_spv.h"
#include "pycanha-core/radiative/kernels/solar_tally_spv.h"
#include "pycanha-core/radiative/kernels/vf_qmc_spv.h"
#include "pycanha-core/radiative/kernels/vf_spv.h"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/scene.hpp"
#include "pycanha-core/radiative/scene_part.hpp"
#include "pycanha-core/radiative/settings.hpp"
#include "pycanha-core/utils/logger.hpp"
#include "vk_accum.hpp"
#include "vk_device.hpp"

namespace pycanha::radiative::detail {

namespace {

// Keep single GPU submissions well under the ~2 s Windows watchdog (TDR)
// limit by bounding the rays per dispatch. TODO(radiative): replace the
// fixed bound with timestamp-based calibration targeting ~0.25 s chunks.
constexpr std::uint64_t max_rays_per_chunk_total = 1U << 22U;
// Several chunks per submission (dispatch_batch): the target wall time of one
// submission, and a bound on the chunks it may hold.
constexpr double target_submit_seconds = 0.25;
constexpr std::uint64_t max_chunks_per_submit = 256;

constexpr std::uint32_t workgroup_size_x = 64;

// Whether an environment variable is set to "1" (std::getenv is deprecated
// under MSVC, whose builds treat that warning as an error).
[[nodiscard]] bool env_is_one(const char* name) {
#ifdef _MSC_VER
    char* value = nullptr;
    std::size_t length = 0;
    const bool one = _dupenv_s(&value, &length, name) == 0 &&
                     value != nullptr && std::string(value) == "1";
    std::free(
        value);  // NOLINT(cppcoreguidelines-no-malloc): _dupenv_s's buffer
    return one;
#else
    const char* value = std::getenv(name);  // NOLINT(concurrency-mt-unsafe)
    return value != nullptr && std::string(value) == "1";
#endif
}

// Bindings 0-9 are the shared scene tables; 10-11 are the per-kernel
// accumulator buffers (kernels that use fewer leave the rest on a dummy);
// 12-13 the exchange kernel's absorptance groups and their derivative cells;
// 14 the cells of its escape-direction tally.
constexpr std::uint32_t num_bindings = 15;

// Host mirrors of the kernel flag bits in common.slang.
constexpr std::uint32_t flag_normal_emission = 1;
constexpr std::uint32_t flag_solar_band = 2;
constexpr std::uint32_t flag_qmc = 4;
constexpr std::uint32_t flag_sun_plane = 8;
constexpr std::uint32_t flag_scene_has_planet = 16;
// exchange.slang's node rows (64 is compact.slang's write pass).
constexpr std::uint32_t flag_node_rows = 128;
constexpr std::uint32_t flag_node_forward_only = 256;
// exchange.slang's absorptance derivatives; their count in bits 10-12.
constexpr std::uint32_t flag_derivatives = 512;
constexpr std::uint32_t derivative_count_shift = 10;
// Solar kernel, sun plane: SolarSource::SunGrid (bit 13, clear of the bits
// the other kernels use).
constexpr std::uint32_t flag_sun_grid = 8192;

// The escape tally reads as absorption from distant sources only through
// reciprocity, which needs the Lambertian emission.
void refuse_normal_emission_tally(std::uint32_t escape_resolution,
                                  const TraceSettings& settings) {
    if (escape_resolution != 0 && settings.normal_emission) {
        throw std::invalid_argument(
            "pycanha::radiative: an escape tally needs the cosine-weighted "
            "emission; normal_emission traces are refused");
    }
}

std::uint32_t sampler_flags(const TraceSettings& settings) {
    return settings.sampler == Sampler::Sobol ? flag_qmc : 0U;
}

// Tolerated float slack when validating that absorptivity + specular +
// transmission of a band does not exceed one.
constexpr float property_sum_slack = 1e-6F;

// Enum names that do not fit the line-length limit where they are needed.
constexpr VkStructureType stype_triangles_data =
    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
constexpr VkStructureType stype_instances_data =
    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
constexpr VkStructureType stype_accel_address_info =
    VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;

// Named usage combinations (the enum constants are signed, so combining
// them inline would mix signed operands in bitwise expressions).
constexpr auto geometry_usage =
    static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) |
    static_cast<VkBufferUsageFlags>(
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR) |
    static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
constexpr auto accel_storage_usage =
    static_cast<VkBufferUsageFlags>(
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR) |
    static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
constexpr auto scratch_usage =
    static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) |
    static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
constexpr auto instance_input_usage =
    static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) |
    static_cast<VkBufferUsageFlags>(
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);

// Records the build of one acceleration structure and makes it visible to what
// reads it next: the build of the top level, or the rays of a kernel. Waiting
// for the submission to finish does not do that by itself.
void record_build(VkCommandBuffer cmd,
                  const VkAccelerationStructureBuildGeometryInfoKHR& build,
                  std::uint32_t primitive_count) {
    const VkAccelerationStructureBuildRangeInfoKHR range{
        .primitiveCount = primitive_count,
        .primitiveOffset = 0,
        .firstVertex = 0,
        .transformOffset = 0};
    const std::array<const VkAccelerationStructureBuildRangeInfoKHR*, 1>
        ranges = {&range};
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build, ranges.data());
    const VkMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR};
    constexpr auto reader_stages =
        static_cast<VkPipelineStageFlags>(
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR) |
        static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         reader_stages, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void check(VkResult result, const char* what) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(
            std::string("pycanha::radiative: ") + what + " failed (VkResult " +
            std::to_string(static_cast<int>(result)) + ")");
    }
}

void write_transform_rows(const gmm::CoordinateTransformation& tf,
                          std::array<std::array<float, 4>, 3>& rows) {
    const Eigen::Matrix3d& rotation = tf.rotation();
    const Vector3D& translation = tf.translation();
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t col = 0; col < 3; ++col) {
            rows.at(row).at(col) =
                static_cast<float>(rotation(static_cast<Eigen::Index>(row),
                                            static_cast<Eigen::Index>(col)));
        }
        rows.at(row).at(3) =
            static_cast<float>(translation(static_cast<Eigen::Index>(row)));
    }
}

VkTransformMatrixKHR to_vk_transform(const InstanceDataGpu& instance) {
    // VkTransformMatrixKHR is row-major 3x4 — identical to tf_rows.
    VkTransformMatrixKHR out;
    std::memcpy(&out.matrix, instance.tf_rows.data(), sizeof(out.matrix));
    return out;
}

// The kernels assume physically-consistent rows (the shaders never
// renormalize), so reject impossible tables up front for both bands.
void validate_material_properties(const MaterialTable& materials) {
    for (Eigen::Index row = 0; row < materials.properties.rows(); ++row) {
        for (int band_offset = 0; band_offset < 6; band_offset += 3) {
            const float a = materials.properties(row, band_offset);
            const float s = materials.properties(row, band_offset + 1);
            const float t = materials.properties(row, band_offset + 2);
            if (a < 0.0F || s < 0.0F || t < 0.0F ||
                a + s + t > 1.0F + property_sum_slack) {
                throw std::invalid_argument(
                    "pycanha::radiative: material row " + std::to_string(row) +
                    " has an invalid " +
                    (band_offset == 0 ? std::string("IR")
                                      : std::string("solar")) +
                    " property triplet (each in [0, 1], sum <= 1)");
            }
        }
    }
}

// Packs the 6-DOF property rows into the tightly-packed float layout the
// shaders index by flat offset.
[[nodiscard]] std::vector<float> pack_material_rows(
    const MaterialTable& materials) {
    std::vector<float> rows(
        static_cast<std::size_t>(materials.properties.rows()) * 6);
    for (Eigen::Index row = 0; row < materials.properties.rows(); ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * 6;
        for (int dof = 0; dof < 6; ++dof) {
            rows[base + static_cast<std::size_t>(dof)] =
                materials.properties(row, dof);
        }
    }
    return rows;
}

// Corner `corner` of `box` (bit k set: the maximum along axis k), moved by
// the transform rows of its part.
[[nodiscard]] Vector3D world_corner(
    const Eigen::AlignedBox3d& box,
    const std::array<std::array<float, 4>, 3>& rows, unsigned corner) {
    const Vector3D local((corner & 1U) != 0U ? box.max().x() : box.min().x(),
                         (corner & 2U) != 0U ? box.max().y() : box.min().y(),
                         (corner & 4U) != 0U ? box.max().z() : box.min().z());
    Vector3D world;
    for (std::size_t r = 0; r < 3; ++r) {
        world(static_cast<Eigen::Index>(r)) =
            (rows.at(r).at(0) * local.x()) + (rows.at(r).at(1) * local.y()) +
            (rows.at(r).at(2) * local.z()) + rows.at(r).at(3);
    }
    return world;
}

}  // namespace

GpuBuffer SceneImpl::create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                   BufferMemory memory) {
    GpuBuffer out;
    out.size = size;
    const VkBufferCreateInfo buffer_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr};
    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
    if (memory != BufferMemory::DeviceLocal) {
        // Both host directions want the same allocation: mapped, and cached
        // so the host side is not reading or writing uncached device memory.
        // They stay separate enumerators because the direction is what a
        // call site needs to state; asking for DeviceLocal instead is what
        // keeps a kernel's atomics off the PCIe bus.
        alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                           VMA_ALLOCATION_CREATE_MAPPED_BIT;
    }
    VmaAllocationInfo result_info{};
    // Minimum 16-byte placement: several buffers hold u64 cells the kernels
    // InterlockedAdd into, and a 64-bit atomic at a 4-byte-aligned device
    // offset silently misbehaves on some hardware (observed on AMD: the add
    // lands 4 bytes low, so readbacks see the value shifted by 32 bits).
    // The driver-reported requirement can be as small as 4, and odd-sized
    // neighbors (emitter lists, per-face tables) would otherwise leave
    // follow-up allocations on such offsets.
    constexpr VkDeviceSize min_alignment = 16;
    check(vmaCreateBufferWithAlignment(_device.allocator, &buffer_info,
                                       &alloc_info, min_alignment, &out.buffer,
                                       &out.allocation, &result_info),
          "buffer allocation");
    out.mapped = result_info.pMappedData;
    _allocated_bytes += size;
    return out;
}

void SceneImpl::destroy_buffer(GpuBuffer& buffer) noexcept {
    if (buffer.buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(_device.allocator, buffer.buffer, buffer.allocation);
        _allocated_bytes -= buffer.size;
        buffer = GpuBuffer{};
    }
}

GpuBuffer SceneImpl::upload_to_new_buffer(const void* data, std::size_t bytes,
                                          VkBufferUsageFlags usage) {
    constexpr auto transfer_dst =
        static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    GpuBuffer buffer =
        create_buffer(std::max<std::size_t>(bytes, 4), usage | transfer_dst,
                      BufferMemory::DeviceLocal);
    upload_to_device_buffer(buffer, data, bytes);
    return buffer;
}

VkDeviceAddress SceneImpl::buffer_address(const GpuBuffer& buffer) const {
    const VkBufferDeviceAddressInfo info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .pNext = nullptr,
        .buffer = buffer.buffer};
    return vkGetBufferDeviceAddress(_device.device, &info);
}

GpuBuffer SceneImpl::create_scratch(VkDeviceSize size) {
    // The rule is on the address, and the allocator only aligns offsets
    // inside its memory blocks. So the buffer is longer by the alignment, and
    // the build starts at the first address in it that is aligned. At any
    // other address some devices build a wrong structure without an error.
    return create_buffer(size + _device.scratch_alignment, scratch_usage,
                         BufferMemory::DeviceLocal);
}

VkDeviceAddress SceneImpl::scratch_address(const GpuBuffer& scratch) const {
    const VkDeviceSize alignment = _device.scratch_alignment;
    return (buffer_address(scratch) + alignment - 1) / alignment * alignment;
}

template <class Record>
void SceneImpl::submit_once(Record&& record) {
    const VkCommandBufferAllocateInfo alloc_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .pNext = nullptr,
        .commandPool = _command_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    check(vkAllocateCommandBuffers(_device.device, &alloc_info, &cmd),
          "command buffer allocation");
    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr};
    check(vkBeginCommandBuffer(cmd, &begin_info), "command buffer begin");
    std::forward<Record>(record)(cmd);
    check(vkEndCommandBuffer(cmd), "command buffer end");

    const VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                              .pNext = nullptr,
                              .waitSemaphoreCount = 0,
                              .pWaitSemaphores = nullptr,
                              .pWaitDstStageMask = nullptr,
                              .commandBufferCount = 1,
                              .pCommandBuffers = &cmd,
                              .signalSemaphoreCount = 0,
                              .pSignalSemaphores = nullptr};
    check(vkResetFences(_device.device, 1, &_fence), "fence reset");
    check(vkQueueSubmit(_device.compute_queue, 1, &submit, _fence),
          "queue submit");
    check(vkWaitForFences(_device.device, 1, &_fence, VK_TRUE,
                          std::numeric_limits<std::uint64_t>::max()),
          "fence wait");
    vkFreeCommandBuffers(_device.device, _command_pool, 1, &cmd);
}

void SceneImpl::clear_buffer(const GpuBuffer& buffer) {
    submit_once([&buffer](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, buffer.buffer, 0, VK_WHOLE_SIZE, 0);
        // The zeroes must be visible to the atomics of the next dispatch.
        // Separate submissions on one queue do not carry that dependency by
        // themselves, so the barrier belongs here rather than at the call
        // site.
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask =
                static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT) |
                static_cast<VkAccessFlags>(VK_ACCESS_SHADER_WRITE_BIT)};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &barrier, 0, nullptr, 0, nullptr);
    });
}

void SceneImpl::upload_to_device_buffer(const GpuBuffer& target,
                                        const void* data, std::size_t bytes) {
    if (bytes == 0) {
        // An empty table still got a minimal buffer; zero it rather than let
        // a kernel read whatever the allocation happened to contain.
        clear_buffer(target);
        return;
    }
    GpuBuffer staging = create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                      BufferMemory::HostUpload);
    std::memcpy(checked_mapped(staging), data, bytes);
    vmaFlushAllocation(_device.allocator, staging.allocation, 0, VK_WHOLE_SIZE);
    submit_once([&staging, &target, bytes](VkCommandBuffer cmd) {
        const VkBufferCopy region{
            .srcOffset = 0, .dstOffset = 0, .size = bytes};
        vkCmdCopyBuffer(cmd, staging.buffer, target.buffer, 1, &region);
        // These tables are read both by the kernels and, for the geometry
        // ones, by the acceleration-structure build. Separate submissions on
        // one queue carry no memory dependency of their own, so both
        // consumers have to be named here.
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask =
                static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT) |
                static_cast<VkAccessFlags>(
                    VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR)};
        constexpr auto consumer_stages =
            static_cast<VkPipelineStageFlags>(
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) |
            static_cast<VkPipelineStageFlags>(
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             consumer_stages, 0, 1, &barrier, 0, nullptr, 0,
                             nullptr);
    });
    destroy_buffer(staging);
}

void SceneImpl::read_back(const GpuBuffer& src, const GpuBuffer& staging) {
    if (staging.size < src.size) {
        throw std::logic_error(
            "pycanha::radiative: readback staging buffer is too small");
    }
    submit_once([&src, &staging](VkCommandBuffer cmd) {
        const VkMemoryBarrier before{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0,
                             nullptr, 0, nullptr);
        const VkBufferCopy region{
            .srcOffset = 0, .dstOffset = 0, .size = src.size};
        vkCmdCopyBuffer(cmd, src.buffer, staging.buffer, 1, &region);
        const VkMemoryBarrier after{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &after, 0,
                             nullptr, 0, nullptr);
    });
    vmaInvalidateAllocation(_device.allocator, staging.allocation, 0,
                            VK_WHOLE_SIZE);
}

SceneImpl::SceneImpl(DeviceImpl& device, std::vector<ScenePart> parts,
                     MaterialTable materials)
    : _device(device), _materials(std::move(materials)) {
    if (parts.empty()) {
        throw std::invalid_argument(
            "pycanha::radiative: a scene needs at least one part");
    }
    _num_faces = static_cast<std::uint32_t>(_materials.face_material.rows());
    if (_num_faces == 0 || (_num_faces % 2) != 0) {
        throw std::invalid_argument(
            "pycanha::radiative: material table has no faces (build it "
            "from the same model as the parts)");
    }
    validate_material_properties(_materials);
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (parts[i].part_id != i) {
            throw std::invalid_argument(
                "pycanha::radiative: part_id must equal the part's position "
                "in the vector");
        }
        if (parts[i].mesh.nt() == 0) {
            throw std::invalid_argument("pycanha::radiative: part " +
                                        std::to_string(i) +
                                        " has an empty mesh");
        }
        if (static_cast<std::uint32_t>(parts[i].mesh.nf()) > _num_faces) {
            throw std::invalid_argument(
                "pycanha::radiative: part " + std::to_string(i) +
                " has face ids beyond the material table");
        }
    }

    const VkCommandPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = _device.compute_family};
    check(vkCreateCommandPool(_device.device, &pool_info, nullptr,
                              &_command_pool),
          "command pool creation");
    const VkFenceCreateInfo fence_info{
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0};
    check(vkCreateFence(_device.device, &fence_info, nullptr, &_fence),
          "fence creation");

    upload_geometry(parts);
    build_emission_tables(parts);
    build_blas(parts);
    write_instance_buffers();
    build_tlas_first();
    create_pipelines();
    _scene_bytes = _allocated_bytes;

    SPDLOG_LOGGER_INFO(pycanha::get_logger(),
                       "radiative: scene built ({} parts, {} faces)",
                       parts.size(), _num_faces);
}

SceneImpl::~SceneImpl() {
    vkDeviceWaitIdle(_device.device);
    if (_vf_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(_device.device, _vf_pipeline, nullptr);
    }
    if (_exchange_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(_device.device, _exchange_pipeline, nullptr);
    }
    if (_solar_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(_device.device, _solar_pipeline, nullptr);
    }
    for (VkPipeline pipeline :
         {_vf_pipeline_qmc, _exchange_pipeline_qmc, _solar_pipeline_qmc,
          _exchange_escape_pipeline, _exchange_escape_pipeline_qmc,
          _solar_tally_pipeline, _solar_tally_pipeline_qmc}) {
        if (pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(_device.device, pipeline, nullptr);
        }
    }
    if (_compact_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(_device.device, _compact_pipeline, nullptr);
    }
    if (_pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(_device.device, _pipeline_layout, nullptr);
    }
    if (_descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(_device.device, _descriptor_pool, nullptr);
    }
    if (_set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(_device.device, _set_layout, nullptr);
    }
    if (_tlas != VK_NULL_HANDLE) {
        vkDestroyAccelerationStructureKHR(_device.device, _tlas, nullptr);
    }
    for (PartGpu& part : _parts) {
        if (part.blas != VK_NULL_HANDLE) {
            vkDestroyAccelerationStructureKHR(_device.device, part.blas,
                                              nullptr);
        }
        destroy_buffer(part.vertices);
        destroy_buffer(part.indices);
        destroy_buffer(part.tri_face);
        destroy_buffer(part.blas_storage);
    }
    destroy_buffer(_instance_ssbo);
    destroy_buffer(_tlas_instances);
    destroy_buffer(_tlas_storage);
    destroy_buffer(_tlas_scratch);
    destroy_buffer(_materials_buf);
    destroy_buffer(_face_record_buf);
    destroy_buffer(_face_areas_buf);
    destroy_buffer(_emit_tri_offset_buf);
    destroy_buffer(_emit_tri_part_buf);
    destroy_buffer(_emit_tri_prim_buf);
    destroy_buffer(_emit_cum_area_buf);
    destroy_buffer(_emitters_buf);
    destroy_buffer(_dummy_buf);
    destroy_buffer(_compact_counts);
    destroy_buffer(_compact_counts_io);
    destroy_buffer(_compact_entries);
    destroy_buffer(_compact_entries_rb);
    if (_fence != VK_NULL_HANDLE) {
        vkDestroyFence(_device.device, _fence, nullptr);
    }
    if (_command_pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(_device.device, _command_pool, nullptr);
    }
}

void SceneImpl::upload_geometry(const std::vector<ScenePart>& parts) {
    _face_areas.assign(_num_faces, 0.0);
    _parts.resize(parts.size());
    _instances_host.resize(parts.size());
    _part_local_boxes.assign(parts.size(), Eigen::AlignedBox3d());

    for (std::size_t p = 0; p < parts.size(); ++p) {
        upload_part(parts[p], p);
    }

    build_face_tables(parts);
}

void SceneImpl::upload_part(const ScenePart& part, std::size_t index) {
    const gmm::TriMeshF& mesh = part.mesh;
    const auto num_points = static_cast<Eigen::Index>(mesh.np());
    const auto num_triangles = static_cast<Eigen::Index>(mesh.nt());
    PartGpu& gpu = _parts[index];
    gpu.num_triangles = static_cast<std::uint32_t>(num_triangles);

    // Eigen matrices are column-major in memory: repack row by row into the
    // tightly-packed layouts the shaders index by pointer.
    std::vector<float> vertices(static_cast<std::size_t>(num_points) * 3);
    for (Eigen::Index v = 0; v < num_points; ++v) {
        const std::size_t base = static_cast<std::size_t>(v) * 3;
        vertices[base + 0] = mesh.vertices(v, 0);
        vertices[base + 1] = mesh.vertices(v, 1);
        vertices[base + 2] = mesh.vertices(v, 2);
    }
    std::vector<std::uint32_t> indices(static_cast<std::size_t>(num_triangles) *
                                       3);
    std::vector<std::uint32_t> tri_face(
        static_cast<std::size_t>(num_triangles));
    for (Eigen::Index t = 0; t < num_triangles; ++t) {
        const std::size_t base = static_cast<std::size_t>(t) * 3;
        indices[base + 0] = mesh.triangles(t, 0);
        indices[base + 1] = mesh.triangles(t, 1);
        indices[base + 2] = mesh.triangles(t, 2);
        tri_face[static_cast<std::size_t>(t)] = mesh.face_ids(t);
    }

    gpu.vertices = upload_to_new_buffer(
        vertices.data(), vertices.size() * sizeof(float), geometry_usage);
    gpu.indices = upload_to_new_buffer(
        indices.data(), indices.size() * sizeof(std::uint32_t), geometry_usage);
    gpu.tri_face = upload_to_new_buffer(tri_face.data(),
                                        tri_face.size() * sizeof(std::uint32_t),
                                        geometry_usage);

    // Rigid transforms preserve areas: part-local areas are world areas.
    const Eigen::VectorXd part_areas = gmm::mesh::ops::compute_face_areas(mesh);
    for (Eigen::Index face = 0; face < part_areas.rows(); ++face) {
        _face_areas[static_cast<std::size_t>(face)] += part_areas(face);
    }

    InstanceDataGpu& instance = _instances_host[index];
    instance.part_id = part.part_id;
    instance.flags = part.kind == PartKind::CelestialBody ? 1U : 0U;
    write_transform_rows(part.transform, instance.tf_rows);

    // The sun-plane source covers the parts' world boxes (a planet part is
    // left out: its box stays empty).
    if (part.kind != PartKind::CelestialBody) {
        _part_local_boxes[index] = gmm::mesh::ops::bounding_box(mesh);
    }
}

void SceneImpl::build_face_tables(const std::vector<ScenePart>& parts) {
    // Global per-face tables. Missing material (-1) is tolerated (treated
    // as blackbody by the exchange kernels); inactive faces never emit.
    const std::vector<float> material_rows = pack_material_rows(_materials);
    const std::vector<std::uint32_t> face_records =
        detail::pack_face_records(_materials, parts, _num_faces);

    constexpr VkBufferUsageFlags table_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    _materials_buf =
        upload_to_new_buffer(material_rows.data(),
                             material_rows.size() * sizeof(float), table_usage);
    _face_record_buf = upload_to_new_buffer(
        face_records.data(), face_records.size() * sizeof(std::uint32_t),
        table_usage);
    std::vector<float> face_areas_f32(_num_faces);
    for (std::uint32_t face = 0; face < _num_faces; ++face) {
        face_areas_f32[face] = static_cast<float>(_face_areas[face]);
    }
    _face_areas_buf = upload_to_new_buffer(
        face_areas_f32.data(), face_areas_f32.size() * sizeof(float),
        table_usage);

    // Default emitter list: active, non-planet faces with geometry.
    _default_emitters.clear();
    for (std::uint32_t face = 0; face < _num_faces; ++face) {
        if (detail::face_emits(face_records[face]) && _face_areas[face] > 0.0) {
            _default_emitters.push_back(face);
        }
    }
}

void SceneImpl::build_emission_tables(const std::vector<ScenePart>& parts) {
    struct EmitTriangle {
        std::uint32_t pair_base;
        std::uint32_t part;
        std::uint32_t prim;
        double area;
    };
    std::vector<EmitTriangle> triangles;
    for (std::size_t p = 0; p < parts.size(); ++p) {
        const gmm::TriMeshF& mesh = parts[p].mesh;
        const Eigen::VectorXd areas = gmm::mesh::ops::compute_areas(mesh);
        const auto num_triangles = static_cast<Eigen::Index>(mesh.nt());
        for (Eigen::Index t = 0; t < num_triangles; ++t) {
            triangles.push_back(
                EmitTriangle{.pair_base = mesh.face_ids(t),
                             .part = static_cast<std::uint32_t>(p),
                             .prim = static_cast<std::uint32_t>(t),
                             .area = areas(t)});
        }
    }
    // Faces partition across parts, so a stable sort by face keeps the
    // per-part triangle order within each face.
    std::ranges::stable_sort(triangles, {}, &EmitTriangle::pair_base);

    // Per-face offsets: even face = first triangle of the pair, odd face =
    // one past the last (both sides of a pair share the triangle list, so
    // the shader reads [pair_base] and [pair_base + 1]).
    std::vector<std::uint32_t> offsets(_num_faces, 0);
    std::vector<std::uint32_t> part_ids(triangles.size());
    std::vector<std::uint32_t> prim_ids(triangles.size());
    std::vector<float> cum_area(triangles.size());

    std::size_t index = 0;
    for (std::uint32_t pair = 0; pair < _num_faces; pair += 2) {
        offsets[pair] = static_cast<std::uint32_t>(index);
        const std::size_t begin = index;
        double total = 0.0;
        while (index < triangles.size() && triangles[index].pair_base == pair) {
            total += triangles[index].area;
            ++index;
        }
        double running = 0.0;
        for (std::size_t i = begin; i < index; ++i) {
            part_ids[i] = triangles[i].part;
            prim_ids[i] = triangles[i].prim;
            running += triangles[i].area;
            // Normalize to exactly 1.0 at the last triangle so the binary
            // search never falls off the end; zero-area pairs cannot be
            // emitters (filtered by area in the default list).
            cum_area[i] =
                total > 0.0 ? static_cast<float>(running / total) : 1.0F;
        }
        offsets[pair + 1U] = static_cast<std::uint32_t>(index);
    }

    constexpr VkBufferUsageFlags table_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    _emit_tri_offset_buf = upload_to_new_buffer(
        offsets.data(), offsets.size() * sizeof(std::uint32_t), table_usage);
    _emit_tri_part_buf = upload_to_new_buffer(
        part_ids.data(), part_ids.size() * sizeof(std::uint32_t), table_usage);
    _emit_tri_prim_buf = upload_to_new_buffer(
        prim_ids.data(), prim_ids.size() * sizeof(std::uint32_t), table_usage);
    _emit_cum_area_buf = upload_to_new_buffer(
        cum_area.data(), cum_area.size() * sizeof(float), table_usage);
}

void SceneImpl::build_blas(const std::vector<ScenePart>& parts) {
    for (std::size_t p = 0; p < parts.size(); ++p) {
        PartGpu& gpu = _parts[p];

        VkAccelerationStructureGeometryKHR geometry{};
        geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        auto& triangles = geometry.geometry.triangles;
        triangles.sType = stype_triangles_data;
        triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        triangles.vertexData.deviceAddress = buffer_address(gpu.vertices);
        triangles.vertexStride = 3 * sizeof(float);
        triangles.maxVertex = static_cast<std::uint32_t>(
            parts[p].mesh.np() > 0 ? parts[p].mesh.np() - 1 : 0);
        triangles.indexType = VK_INDEX_TYPE_UINT32;
        triangles.indexData.deviceAddress = buffer_address(gpu.indices);

        VkAccelerationStructureBuildGeometryInfoKHR build{};
        build.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build.geometryCount = 1;
        build.pGeometries = &geometry;

        VkAccelerationStructureBuildSizesInfoKHR sizes{};
        sizes.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        vkGetAccelerationStructureBuildSizesKHR(
            _device.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
            &build, &gpu.num_triangles, &sizes);

        gpu.blas_storage =
            create_buffer(sizes.accelerationStructureSize, accel_storage_usage,
                          BufferMemory::DeviceLocal);
        GpuBuffer scratch = create_scratch(sizes.buildScratchSize);

        VkAccelerationStructureCreateInfoKHR create{};
        create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        create.buffer = gpu.blas_storage.buffer;
        create.size = sizes.accelerationStructureSize;
        create.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        check(vkCreateAccelerationStructureKHR(_device.device, &create, nullptr,
                                               &gpu.blas),
              "BLAS creation");

        build.dstAccelerationStructure = gpu.blas;
        build.scratchData.deviceAddress = scratch_address(scratch);
        submit_once([&build, &gpu](VkCommandBuffer cmd) {
            record_build(cmd, build, gpu.num_triangles);
        });
        destroy_buffer(scratch);

        const VkAccelerationStructureDeviceAddressInfoKHR address_info{
            .sType = stype_accel_address_info,
            .pNext = nullptr,
            .accelerationStructure = gpu.blas};
        gpu.blas_address = vkGetAccelerationStructureDeviceAddressKHR(
            _device.device, &address_info);
    }
}

void SceneImpl::write_instance_buffers() {
    const std::size_t count = _instances_host.size();
    if (_instance_ssbo.buffer == VK_NULL_HANDLE) {
        _instance_ssbo = create_buffer(count * sizeof(InstanceDataGpu),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                       BufferMemory::HostUpload);
        _tlas_instances =
            create_buffer(count * sizeof(VkAccelerationStructureInstanceKHR),
                          instance_input_usage, BufferMemory::HostUpload);
    }
    const std::span<VkAccelerationStructureInstanceKHR> tlas_span(
        static_cast<VkAccelerationStructureInstanceKHR*>(
            checked_mapped(_tlas_instances)),
        count);
    for (std::size_t p = 0; p < count; ++p) {
        InstanceDataGpu& instance = _instances_host[p];
        instance.vertices_addr = buffer_address(_parts[p].vertices);
        instance.indices_addr = buffer_address(_parts[p].indices);
        instance.tri_face_addr = buffer_address(_parts[p].tri_face);

        VkAccelerationStructureInstanceKHR vk_instance{};
        vk_instance.transform = to_vk_transform(instance);
        // 24-bit field; part counts are far below the 2^24 limit.
        vk_instance.instanceCustomIndex =
            static_cast<std::uint32_t>(p) & 0xFFFFFFU;
        vk_instance.mask = 0xFF;
        vk_instance.instanceShaderBindingTableRecordOffset = 0;
        vk_instance.flags = 0;
        vk_instance.accelerationStructureReference = _parts[p].blas_address;
        tlas_span[p] = vk_instance;
    }
    std::memcpy(checked_mapped(_instance_ssbo), _instances_host.data(),
                count * sizeof(InstanceDataGpu));
    vmaFlushAllocation(_device.allocator, _instance_ssbo.allocation, 0,
                       VK_WHOLE_SIZE);
    vmaFlushAllocation(_device.allocator, _tlas_instances.allocation, 0,
                       VK_WHOLE_SIZE);
}

void SceneImpl::build_tlas_first() {
    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances.sType = stype_instances_data;
    geometry.geometry.instances.arrayOfPointers = VK_FALSE;
    geometry.geometry.instances.data.deviceAddress =
        buffer_address(_tlas_instances);

    VkAccelerationStructureBuildGeometryInfoKHR build{};
    build.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.geometryCount = 1;
    build.pGeometries = &geometry;

    auto instance_count = static_cast<std::uint32_t>(_parts.size());
    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(
        _device.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build,
        &instance_count, &sizes);

    _tlas_storage =
        create_buffer(sizes.accelerationStructureSize,
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                          VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                      BufferMemory::DeviceLocal);
    _tlas_scratch = create_scratch(
        std::max(sizes.buildScratchSize, sizes.updateScratchSize));

    VkAccelerationStructureCreateInfoKHR create{};
    create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    create.buffer = _tlas_storage.buffer;
    create.size = sizes.accelerationStructureSize;
    create.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    check(vkCreateAccelerationStructureKHR(_device.device, &create, nullptr,
                                           &_tlas),
          "TLAS creation");
    rebuild_tlas();
}

void SceneImpl::rebuild_tlas() {
    // Full rebuild, not refit: N instances is tiny and rebuilds keep
    // traversal quality under large rotations.
    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances.sType = stype_instances_data;
    geometry.geometry.instances.arrayOfPointers = VK_FALSE;
    geometry.geometry.instances.data.deviceAddress =
        buffer_address(_tlas_instances);

    VkAccelerationStructureBuildGeometryInfoKHR build{};
    build.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.dstAccelerationStructure = _tlas;
    build.geometryCount = 1;
    build.pGeometries = &geometry;
    build.scratchData.deviceAddress = scratch_address(_tlas_scratch);
    submit_once([&build, count = static_cast<std::uint32_t>(_parts.size())](
                    VkCommandBuffer cmd) { record_build(cmd, build, count); });
}

void SceneImpl::set_part_transform(
    std::uint32_t part_id, const gmm::CoordinateTransformation& world_tf) {
    if (part_id >= _instances_host.size()) {
        throw std::invalid_argument("pycanha::radiative: unknown part_id " +
                                    std::to_string(part_id));
    }
    write_transform_rows(world_tf, _instances_host[part_id].tf_rows);
}

void SceneImpl::commit() {
    write_instance_buffers();
    rebuild_tlas();
}

VkPipeline SceneImpl::build_compute_pipeline(
    std::span<const std::uint32_t> spirv, const char* what) const {
    const VkShaderModuleCreateInfo module_info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .codeSize = spirv.size_bytes(),
        .pCode = spirv.data()};
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(_device.device, &module_info, nullptr, &module),
          what);

    const VkPipelineShaderStageCreateInfo stage_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = module,
        .pName = "main",  // slangc renames the entry point
        .pSpecializationInfo = nullptr};
    const VkComputePipelineCreateInfo pipeline_info{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stage = stage_info,
        .layout = _pipeline_layout,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = 0};
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult pipeline_result = vkCreateComputePipelines(
        _device.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline);
    vkDestroyShaderModule(_device.device, module, nullptr);
    check(pipeline_result, what);
    return pipeline;
}

VkPipeline SceneImpl::pipeline_for(VkPipeline random, VkPipeline& sobol,
                                   std::span<const std::uint32_t> spirv,
                                   const char* what,
                                   const TraceSettings& settings) {
    if (settings.sampler != Sampler::Sobol) {
        return random;
    }
    if (sobol == VK_NULL_HANDLE) {
        sobol = build_compute_pipeline(spirv, what);
    }
    return sobol;
}

VkPipeline SceneImpl::exchange_pipeline(const TraceSettings& settings,
                                        bool escape) {
    if (!escape) {
        return pipeline_for(_exchange_pipeline, _exchange_pipeline_qmc,
                            kernels::exchange_qmc_spv,
                            "exchange QMC pipeline creation", settings);
    }
    const bool sobol = settings.sampler == Sampler::Sobol;
    VkPipeline& pipeline =
        sobol ? _exchange_escape_pipeline_qmc : _exchange_escape_pipeline;
    if (pipeline == VK_NULL_HANDLE) {
        pipeline = sobol ? build_compute_pipeline(
                               kernels::exchange_escape_qmc_spv,
                               "exchange escape-tally QMC pipeline creation")
                         : build_compute_pipeline(
                               kernels::exchange_escape_spv,
                               "exchange escape-tally pipeline creation");
    }
    return pipeline;
}

VkPipeline SceneImpl::solar_pipeline(const TraceSettings& settings) {
    if (settings.solar_diffuse != SolarDiffuse::Tally) {
        return pipeline_for(_solar_pipeline, _solar_pipeline_qmc,
                            kernels::solar_qmc_spv,
                            "solar QMC pipeline creation", settings);
    }
    const bool sobol = settings.sampler == Sampler::Sobol;
    VkPipeline& pipeline =
        sobol ? _solar_tally_pipeline_qmc : _solar_tally_pipeline;
    if (pipeline == VK_NULL_HANDLE) {
        pipeline = sobol ? build_compute_pipeline(
                               kernels::solar_tally_qmc_spv,
                               "solar diffuse-tally QMC pipeline creation")
                         : build_compute_pipeline(
                               kernels::solar_tally_spv,
                               "solar diffuse-tally pipeline creation");
    }
    return pipeline;
}

void SceneImpl::create_pipelines() {
    std::array<VkDescriptorSetLayoutBinding, num_bindings> bindings{};
    std::uint32_t binding_index = 0;
    for (VkDescriptorSetLayoutBinding& binding : bindings) {
        binding = VkDescriptorSetLayoutBinding{
            .binding = binding_index,
            .descriptorType =
                binding_index == 0
                    ? VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR
                    : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .pImmutableSamplers = nullptr};
        ++binding_index;
    }
    const VkDescriptorSetLayoutCreateInfo layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .bindingCount = num_bindings,
        .pBindings = bindings.data()};
    check(vkCreateDescriptorSetLayout(_device.device, &layout_info, nullptr,
                                      &_set_layout),
          "descriptor set layout creation");

    const VkPushConstantRange push_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(PushConstants)};
    const VkPipelineLayoutCreateInfo pipeline_layout_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = &_set_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push_range};
    check(vkCreatePipelineLayout(_device.device, &pipeline_layout_info, nullptr,
                                 &_pipeline_layout),
          "pipeline layout creation");

    _vf_pipeline =
        build_compute_pipeline(kernels::vf_spv, "VF pipeline creation");
    _exchange_pipeline = build_compute_pipeline(kernels::exchange_spv,
                                                "exchange pipeline creation");
    _solar_pipeline =
        build_compute_pipeline(kernels::solar_spv, "solar pipeline creation");
    _compact_pipeline = build_compute_pipeline(kernels::compact_spv,
                                               "compact pipeline creation");
    // An escape hatch for A/B timing and diagnosis: the Tiled exchange blocks
    // read back whole, as before the compaction kernel.
    _compact_disabled = env_is_one("PYCANHA_TILED_DENSE_READBACK");

    const std::array<VkDescriptorPoolSize, 2> pool_sizes{
        VkDescriptorPoolSize{
            .type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
            .descriptorCount = 1},
        VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                             .descriptorCount = num_bindings - 1}};
    const VkDescriptorPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .maxSets = 1,
        .poolSizeCount = static_cast<std::uint32_t>(pool_sizes.size()),
        .pPoolSizes = pool_sizes.data()};
    check(vkCreateDescriptorPool(_device.device, &pool_info, nullptr,
                                 &_descriptor_pool),
          "descriptor pool creation");
    const VkDescriptorSetAllocateInfo set_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .pNext = nullptr,
        .descriptorPool = _descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &_set_layout};
    check(vkAllocateDescriptorSets(_device.device, &set_info, &_descriptor_set),
          "descriptor set allocation");

    const VkWriteDescriptorSetAccelerationStructureKHR tlas_write_info{
        .sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .pNext = nullptr,
        .accelerationStructureCount = 1,
        .pAccelerationStructures = &_tlas};
    VkWriteDescriptorSet tlas_write{};
    tlas_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    tlas_write.pNext = &tlas_write_info;
    tlas_write.dstSet = _descriptor_set;
    tlas_write.dstBinding = 0;
    tlas_write.descriptorCount = 1;
    tlas_write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    vkUpdateDescriptorSets(_device.device, 1, &tlas_write, 0, nullptr);

    // Static bindings (1-3, 5-8) are written once; the emitter list (4) and
    // the accumulator bindings (9-11) are (re)written per accumulate call.
    // The dummy keeps every binding valid until then.
    _dummy_buf = create_buffer(4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                               BufferMemory::DeviceLocal);
    write_storage_descriptor(1, _instance_ssbo.buffer);
    write_storage_descriptor(2, _materials_buf.buffer);
    write_storage_descriptor(3, _face_record_buf.buffer);
    write_storage_descriptor(4, _dummy_buf.buffer);
    write_storage_descriptor(5, _emit_tri_offset_buf.buffer);
    write_storage_descriptor(6, _emit_tri_part_buf.buffer);
    write_storage_descriptor(7, _emit_tri_prim_buf.buffer);
    write_storage_descriptor(8, _emit_cum_area_buf.buffer);
    write_storage_descriptor(9, _dummy_buf.buffer);
    write_storage_descriptor(10, _dummy_buf.buffer);
    write_storage_descriptor(11, _dummy_buf.buffer);
    write_storage_descriptor(12, _dummy_buf.buffer);
    write_storage_descriptor(13, _dummy_buf.buffer);
    write_storage_descriptor(14, _dummy_buf.buffer);
}

void SceneImpl::write_storage_descriptor(std::uint32_t binding,
                                         VkBuffer buffer) const {
    const VkDescriptorBufferInfo info{
        .buffer = buffer, .offset = 0, .range = VK_WHOLE_SIZE};
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = nullptr,
        .dstSet = _descriptor_set,
        .dstBinding = binding,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pImageInfo = nullptr,
        .pBufferInfo = &info,
        .pTexelBufferView = nullptr};
    vkUpdateDescriptorSets(_device.device, 1, &write, 0, nullptr);
}

std::vector<std::uint32_t> SceneImpl::resolve_emitters(
    std::span<const std::uint32_t> emitters,
    const TraceSettings& settings) const {
    if (settings.rays_per_face == 0) {
        return {};
    }
    std::vector<std::uint32_t> list(emitters.begin(), emitters.end());
    if (list.empty()) {
        list = _default_emitters;
    }
    const std::uint32_t face_count = _num_faces;
    if (std::ranges::any_of(list, [face_count](const std::uint32_t face) {
            return face >= face_count;
        })) {
        throw std::invalid_argument(
            "pycanha::radiative: emitter face out of range");
    }
    return list;
}

void SceneImpl::accumulate_vf(VfAccumImpl& acc, const TraceSettings& settings,
                              std::span<const std::uint32_t> emitters) {
    const std::vector<std::uint32_t> list =
        resolve_emitters(emitters, settings);
    if (list.empty()) {
        return;
    }
    // u32 counting cells: the CUMULATIVE per-face ray count must stay below
    // 2^31 or cells could overflow.
    if (acc.rays_per_face() + settings.rays_per_face > (1ULL << 31U)) {
        throw std::invalid_argument(
            "pycanha::radiative: cumulative rays_per_face exceeds the u32 "
            "counting range; reset the accumulator or use fewer rays");
    }

    KernelDispatch kernel;
    kernel.pipeline =
        pipeline_for(_vf_pipeline, _vf_pipeline_qmc, kernels::vf_qmc_spv,
                     "VF QMC pipeline creation", settings);
    kernel.flags = (settings.normal_emission ? flag_normal_emission : 0U) |
                   sampler_flags(settings);
    write_storage_descriptor(9, acc.buffer());
    write_storage_descriptor(10, _dummy_buf.buffer);
    write_storage_descriptor(11, _dummy_buf.buffer);

    if (acc.layout() == AccumLayout::Dense) {
        dispatch_rows(kernel, list, settings);
    } else {
        // Row blocks of tile_rows emitters; the scratch buffer is zeroed and
        // absorbed into the host accumulation per block. Chunking/tiling
        // never changes results: the RNG is keyed on (face, ray, seed).
        const std::uint32_t tile_rows = acc.tile_rows();
        for (std::uint32_t row_offset = 0; row_offset < _num_faces;
             row_offset += tile_rows) {
            std::vector<std::uint32_t> block;
            std::ranges::copy_if(
                list, std::back_inserter(block),
                [row_offset, tile_rows](const std::uint32_t face) {
                    return face >= row_offset && face < row_offset + tile_rows;
                });
            if (block.empty()) {
                continue;
            }
            acc.clear_block_scratch();
            kernel.row_offset = row_offset;
            dispatch_rows(kernel, block, settings);
            acc.absorb_block(block, row_offset);
        }
    }

    acc.record_batch(list, settings.rays_per_face);
}

void SceneImpl::accumulate_exchange(ExchangeAccumImpl& acc,
                                    const TraceSettings& settings,
                                    std::span<const std::uint32_t> emitters) {
    refuse_normal_emission_tally(acc.escape_resolution(), settings);
    const std::vector<std::uint32_t> list =
        resolve_emitters(emitters, settings);
    if (list.empty()) {
        return;
    }
    const float fp_scale = acc.prepare_batch(settings.rays_per_face);

    KernelDispatch kernel;
    // The escape tally is a separate build of the same kernel, so a trace
    // without it runs exactly the kernel it always ran.
    kernel.pipeline = exchange_pipeline(settings, acc.escape_resolution() != 0);
    kernel.flags = (acc.band() == Band::Solar ? flag_solar_band : 0U) |
                   sampler_flags(settings);
    if (settings.normal_emission) {
        kernel.flags |= flag_normal_emission;
    }
    kernel.fp_scale = fp_scale;
    kernel.escape_resolution = acc.escape_resolution();
    write_storage_descriptor(9, acc.buffer());
    write_storage_descriptor(10, _dummy_buf.buffer);
    write_storage_descriptor(11, _dummy_buf.buffer);
    // The exchange kernel reads 12-13 only with flag_derivatives; a node
    // accumulator may have left them on its own (since freed) buffers.
    write_storage_descriptor(12, _dummy_buf.buffer);
    write_storage_descriptor(13, _dummy_buf.buffer);
    write_storage_descriptor(14, acc.escape_resolution() != 0
                                     ? acc.escape_buffer()
                                     : _dummy_buf.buffer);

    if (acc.layout() == AccumLayout::Dense) {
        dispatch_rows(kernel, list, settings);
    } else {
        const std::uint32_t tile_rows = acc.tile_rows();
        for (std::uint32_t row_offset = 0; row_offset < _num_faces;
             row_offset += tile_rows) {
            std::vector<std::uint32_t> block;
            std::ranges::copy_if(
                list, std::back_inserter(block),
                [row_offset, tile_rows](const std::uint32_t face) {
                    return face >= row_offset && face < row_offset + tile_rows;
                });
            if (block.empty()) {
                continue;
            }
            acc.clear_block_scratch();
            kernel.row_offset = row_offset;
            dispatch_rows(kernel, block, settings);
            // The block's non-zero cells only, compacted on the device; read
            // back whole when that cannot be done (same result either way).
            if (!compact_block(acc, block, row_offset, _num_faces)) {
                acc.absorb_block(block, row_offset);
            }
            acc.absorb_escape(block, row_offset);
        }
    }

    acc.record_batch(list, settings.rays_per_face);
}

namespace {

// The end of the run of `list` (ordered by node row) from `first` whose rows
// fall in the block of `tile_rows` rows from `row_offset`; the block's rows,
// ascending and once each, are added to `rows`.
std::size_t block_end(const NodeExchangeAccumImpl& acc,
                      std::span<const std::uint32_t> list, std::size_t first,
                      std::uint32_t row_offset, std::uint32_t tile_rows,
                      std::vector<std::uint32_t>& rows) {
    std::size_t last = first;
    while (last < list.size() &&
           acc.row_of(list[last]) - row_offset < tile_rows) {
        const std::uint32_t row = acc.row_of(list[last]);
        if (rows.empty() || rows.back() != row) {
            rows.push_back(row);
        }
        ++last;
    }
    return last;
}

}  // namespace

void SceneImpl::accumulate_exchange(NodeExchangeAccumImpl& acc,
                                    const TraceSettings& settings,
                                    std::span<const std::uint32_t> emitters) {
    refuse_normal_emission_tally(acc.escape_resolution(), settings);
    // The emitters that belong to a node, ordered by node so that a block of
    // node rows is one run of the list. The accumulator checks that it is the
    // set every earlier batch traced, and fixes the face weights on the first.
    const std::vector<std::uint32_t> list =
        acc.prepare_emitters(resolve_emitters(emitters, settings));
    if (list.empty()) {
        return;
    }
    if (acc.allocated()) {
        // With rays_per_face, each batch is a part of the allocation traced
        // with the rays allocated to its faces.
        acc.check_allocation(list, settings.rays_per_face);
    }
    const float fp_scale = acc.prepare_batch(settings.rays_per_face);

    KernelDispatch kernel;
    kernel.pipeline = exchange_pipeline(settings, acc.escape_resolution() != 0);
    kernel.flags = (acc.band() == Band::Solar ? flag_solar_band : 0U) |
                   sampler_flags(settings) | flag_node_rows |
                   (acc.forward_only() ? flag_node_forward_only : 0U);
    if (settings.normal_emission) {
        kernel.flags |= flag_normal_emission;
    }
    if (acc.derivative_count() > 0) {
        kernel.flags |= flag_derivatives |
                        (acc.derivative_count() << derivative_count_shift);
    }
    kernel.fp_scale = fp_scale;
    kernel.columns = acc.columns();
    kernel.blend_exponent = acc.blend_exponent();
    kernel.escape_resolution = acc.escape_resolution();
    // compact_block points 9-11 at its own buffers, so every block rebinds.
    const auto bind = [this, &acc] {
        write_storage_descriptor(9, acc.buffer());
        write_storage_descriptor(10, acc.face_columns_buffer());
        write_storage_descriptor(11, acc.face_weights_buffer());
        const bool derivatives = acc.derivative_count() > 0;
        write_storage_descriptor(
            12, derivatives ? acc.groups_buffer() : _dummy_buf.buffer);
        write_storage_descriptor(
            13, derivatives ? acc.derivative_buffer() : _dummy_buf.buffer);
        write_storage_descriptor(14, acc.escape_resolution() != 0
                                         ? acc.escape_buffer()
                                         : _dummy_buf.buffer);
    };

    if (acc.layout() == AccumLayout::Dense) {
        bind();
        dispatch_rows(kernel, list, settings);
    } else {
        const std::uint32_t tile_rows = acc.tile_rows();
        std::size_t first = 0;
        for (std::uint32_t row_offset = 0;
             row_offset < acc.num_nodes() && first < list.size();
             row_offset += tile_rows) {
            std::vector<std::uint32_t> rows;  // the block's nodes, ascending
            const std::size_t last =
                block_end(acc, list, first, row_offset, tile_rows, rows);
            if (last == first) {
                continue;
            }
            const std::span<const std::uint32_t> block =
                std::span<const std::uint32_t>(list).subspan(first,
                                                             last - first);
            first = last;
            acc.clear_block_scratch();
            kernel.row_offset = row_offset;
            bind();
            dispatch_rows(kernel, block, settings);
            if (!compact_block(acc, rows, row_offset, kernel.columns)) {
                acc.absorb_block(rows, row_offset);
            }
            acc.absorb_escape(rows, row_offset);
        }
    }

    acc.record_batch(list, settings.rays_per_face);
}

void SceneImpl::accumulate_solar(const SolarState& sun, SolarAccumImpl& acc,
                                 const TraceSettings& settings) {
    if (settings.solar_source != SolarSource::FaceSamples) {
        accumulate_solar_plane(sun, acc, settings);
        return;
    }
    // Every active non-planet face receives its rays_per_face sun samples;
    // there is no emitter-subset variant (the kernel is O(Nf) already).
    const std::vector<std::uint32_t> list = resolve_emitters({}, settings);
    if (list.empty()) {
        return;
    }
    const SolarAccumImpl::BatchSetup setup =
        acc.prepare_batch(sun, settings.solar_diffuse, settings.rays_per_face);

    KernelDispatch kernel;
    kernel.pipeline = solar_pipeline(settings);
    kernel.flags = flag_solar_band | sampler_flags(settings);
    kernel.fp_scale = setup.fp_scale;
    kernel.sun_dir = setup.sun_dir;
    write_solar_descriptors(acc, settings);
    dispatch_rows(kernel, list, settings);

    acc.record_batch(settings.rays_per_face, list.size());
}

void SceneImpl::write_solar_descriptors(const SolarAccumImpl& acc,
                                        const TraceSettings& settings) const {
    write_storage_descriptor(9, acc.direct_buffer());
    write_storage_descriptor(10, acc.total_buffer());
    write_storage_descriptor(11, _face_areas_buf.buffer);
    write_storage_descriptor(12, settings.solar_diffuse == SolarDiffuse::Tally
                                     ? acc.diffuse_buffer()
                                     : _dummy_buf.buffer);
}

void SceneImpl::accumulate_solar_plane(const SolarState& sun,
                                       SolarAccumImpl& acc,
                                       const TraceSettings& settings) {
    // SolarSource::SunPlane: settings.rays_per_face rays in total from a
    // rectangle square to the sun covering every non-celestial part's
    // current world box (see solar.slang).
    if (settings.rays_per_face == 0 || _default_emitters.empty()) {
        return;
    }
    const double norm = sun.direction.norm();
    if (!(norm > 0.0)) {
        throw std::invalid_argument(
            "pycanha::radiative: the sun direction must be a nonzero vector");
    }
    const Vector3D d = sun.direction / norm;
    // The kernel's onb() (Duff et al. 2017) on the same direction, so the
    // rectangle's sides here are the ones the GPU walks along (the kernel
    // works in float: the margin below covers the rounding).
    const double sign = d.z() >= 0.0 ? 1.0 : -1.0;
    const double a = -1.0 / (sign + d.z());
    const double b = d.x() * d.y() * a;
    const Vector3D e1(1.0 + (sign * d.x() * d.x() * a), sign * b,
                      -sign * d.x());
    const Vector3D e2(b, sign + (d.y() * d.y() * a), -d.y());

    double lo1 = std::numeric_limits<double>::infinity();
    double hi1 = -lo1;
    double lo2 = lo1;
    double hi2 = -lo1;
    double lo0 = lo1;
    double hi0 = -lo1;
    bool any_planet = false;
    for (std::size_t p = 0; p < _part_local_boxes.size(); ++p) {
        if ((_instances_host[p].flags & 1U) != 0U) {
            any_planet = true;
            continue;
        }
        const Eigen::AlignedBox3d& box = _part_local_boxes[p];
        if (box.isEmpty()) {
            continue;
        }
        const auto& rows = _instances_host[p].tf_rows;
        for (unsigned corner = 0; corner < 8; ++corner) {
            const Vector3D world = world_corner(box, rows, corner);
            lo1 = std::min(lo1, world.dot(e1));
            hi1 = std::max(hi1, world.dot(e1));
            lo2 = std::min(lo2, world.dot(e2));
            hi2 = std::max(hi2, world.dot(e2));
            lo0 = std::min(lo0, world.dot(d));
            hi0 = std::max(hi0, world.dot(d));
        }
    }
    if (!(hi1 >= lo1) || !(hi2 >= lo2)) {
        return;  // no non-celestial geometry
    }
    // 0.1 % of the extent on every side (and at least a micrometre): the
    // float basis of the kernel and the float transforms stay inside.
    const double extent = std::max({hi1 - lo1, hi2 - lo2, hi0 - lo0, 1e-6});
    const double margin = 1e-3 * extent;
    double len1 = (hi1 - lo1) + (2.0 * margin);
    double len2 = (hi2 - lo2) + (2.0 * margin);
    Vector3D origin =
        (lo1 - margin) * e1 + (lo2 - margin) * e2 + (lo0 - margin) * d;

    // SolarSource::SunGrid: square cells of the size that gives
    // rays_per_face of them, the sides rounded up to whole cells about the
    // same centre; one ray per cell, so the batch traces cols x rows rays.
    TraceSettings batch = settings;
    std::uint32_t grid_cols = 0;
    if (settings.solar_source == SolarSource::SunGrid) {
        const double cell = std::sqrt(
            len1 * len2 / static_cast<double>(settings.rays_per_face));
        const double cols = std::max(1.0, std::ceil(len1 / cell));
        const double rows = std::max(1.0, std::ceil(len2 / cell));
        if (cols * rows >
            static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::invalid_argument(
                "pycanha::radiative: a SunGrid batch takes at most 2^32 - 1 "
                "rays; split it into batches with different seeds");
        }
        origin -= (0.5 * ((cols * cell) - len1) * e1) +
                  (0.5 * ((rows * cell) - len2) * e2);
        len1 = cols * cell;
        len2 = rows * cell;
        grid_cols = static_cast<std::uint32_t>(cols);
        batch.rays_per_face = static_cast<std::uint64_t>(cols * rows);
    }
    const double area = len1 * len2;

    const SolarAccumImpl::BatchSetup setup = acc.prepare_batch(
        sun, settings.solar_diffuse, batch.rays_per_face, area);

    KernelDispatch kernel;
    kernel.pipeline = solar_pipeline(settings);
    kernel.flags = flag_solar_band | flag_sun_plane | sampler_flags(settings) |
                   (any_planet ? flag_scene_has_planet : 0U) |
                   (grid_cols != 0 ? flag_sun_grid : 0U);
    kernel.fp_scale = setup.fp_scale;
    kernel.sun_dir = setup.sun_dir;
    kernel.plane_origin = {static_cast<float>(origin.x()),
                           static_cast<float>(origin.y()),
                           static_cast<float>(origin.z())};
    kernel.plane_len1 = static_cast<float>(len1);
    kernel.plane_len2 = static_cast<float>(len2);
    kernel.plane_area = static_cast<float>(area);
    kernel.sun_grid_cols = grid_cols;
    write_solar_descriptors(acc, settings);
    // One virtual emitter: the kernel places each ray by its index alone.
    const std::array<std::uint32_t, 1> one_emitter = {0U};
    dispatch_rows(kernel, one_emitter, batch);

    acc.record_batch(batch.rays_per_face, 1);
}

void SceneImpl::update_materials(const MaterialTable& materials) {
    if (materials.face_material.rows() != _materials.face_material.rows() ||
        (materials.face_material.array() != _materials.face_material.array())
            .any()) {
        throw std::invalid_argument(
            "pycanha::radiative: update_materials must keep the same "
            "face_material mapping; changing it needs a scene rebuild");
    }
    if (materials.face_active.rows() != _materials.face_active.rows() ||
        (materials.face_active.array() != _materials.face_active.array())
            .any()) {
        throw std::invalid_argument(
            "pycanha::radiative: update_materials must keep the same "
            "face activity; changing it needs a scene rebuild");
    }
    if (materials.properties.rows() != _materials.properties.rows()) {
        throw std::invalid_argument(
            "pycanha::radiative: update_materials must keep the same number "
            "of material rows (face_material indexes into them)");
    }
    validate_material_properties(materials);

    // Overwrite the property rows in place — geometry, acceleration
    // structures and every other table stay untouched. The buffer is
    // device-local, so this is a staging copy rather than a memcpy.
    const std::vector<float> material_rows = pack_material_rows(materials);
    if (!material_rows.empty()) {
        upload_to_device_buffer(_materials_buf, material_rows.data(),
                                material_rows.size() * sizeof(float));
    }
    _materials.properties = materials.properties;
}

void SceneImpl::dispatch_rows(const KernelDispatch& kernel,
                              std::span<const std::uint32_t> emitters,
                              const TraceSettings& settings) {
    // Each emitter is one workgroup row of the dispatch, and a device caps
    // the rows of one launch (NVIDIA at 65535); past the cap the launch is
    // invalid and most faces are silently never traced. Batching changes
    // nothing the kernels compute: a thread finds its face through the
    // emitters buffer and its accumulator row through face - row_offset,
    // its random stream is keyed on (face, global ray index, seed), and the
    // cells are integer atomics, so the results are bit-identical. Under the
    // cap this is the single launch sequence it always was.
    const std::size_t batch_limit = _device.max_dispatch_emitters;
    for (std::size_t first = 0; first < emitters.size(); first += batch_limit) {
        dispatch_batch(
            kernel,
            emitters.subspan(first,
                             std::min(batch_limit, emitters.size() - first)),
            settings);
    }
}

void SceneImpl::upload_emitters(std::span<const std::uint32_t> emitters) {
    // (Re)upload the emitter list, growing the buffer when needed. Every
    // launch is waited for, so the previous batch is done with the buffer.
    const VkDeviceSize needed = emitters.size() * sizeof(std::uint32_t);
    if (_emitters_buf.buffer == VK_NULL_HANDLE || _emitters_buf.size < needed) {
        destroy_buffer(_emitters_buf);
        _emitters_buf =
            create_buffer(needed, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          BufferMemory::HostUpload);
    }
    std::memcpy(checked_mapped(_emitters_buf), emitters.data(), needed);
    vmaFlushAllocation(_device.allocator, _emitters_buf.allocation, 0,
                       VK_WHOLE_SIZE);

    write_storage_descriptor(4, _emitters_buf.buffer);
}

template <class Accumulator>
bool SceneImpl::compact_block(Accumulator& acc,
                              std::span<const std::uint32_t> block,
                              std::uint32_t row_offset, std::uint32_t columns) {
    if (_compact_disabled || _compact_pipeline == VK_NULL_HANDLE ||
        block.empty() || block.size() > _device.max_dispatch_emitters) {
        return false;
    }
    const auto rows = static_cast<std::uint32_t>(block.size());
    const VkDeviceSize count_bytes = VkDeviceSize{rows} * sizeof(std::uint32_t);
    constexpr auto transfer_both =
        static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_SRC_BIT) |
        static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    constexpr auto storage_and_transfer =
        transfer_both |
        static_cast<VkBufferUsageFlags>(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    if (_compact_counts.buffer == VK_NULL_HANDLE ||
        _compact_counts.size < count_bytes) {
        destroy_buffer(_compact_counts);
        destroy_buffer(_compact_counts_io);
        _compact_counts = create_buffer(count_bytes, storage_and_transfer,
                                        BufferMemory::DeviceLocal);
        _compact_counts_io = create_buffer(count_bytes, transfer_both,
                                           BufferMemory::HostReadback);
    }
    if (_compact_entries.buffer == VK_NULL_HANDLE) {
        constexpr VkDeviceSize initial = VkDeviceSize{1} << 20U;
        _compact_entries = create_buffer(initial, storage_and_transfer,
                                         BufferMemory::DeviceLocal);
        _compact_entries_rb =
            create_buffer(initial, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          BufferMemory::HostReadback);
    }
    upload_emitters(block);
    write_storage_descriptor(9, acc.buffer());
    write_storage_descriptor(10, _compact_counts.buffer);
    write_storage_descriptor(11, _compact_entries.buffer);

    PushConstants push{};
    push.row_offset = row_offset;
    push.num_emitters = rows;
    push.num_faces = columns;
    push.fp_scale = 1.0F;
    push.inv_fp_scale = 1.0F;
    constexpr std::uint32_t flag_compact_write = 64U;  // compact.slang

    const auto shader_to_transfer = [](VkCommandBuffer cmd) {
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0,
                             nullptr, 0, nullptr);
    };
    const auto transfer_to_host = [](VkCommandBuffer cmd) {
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0,
                             nullptr, 0, nullptr);
    };
    const auto launch = [this, &push, rows](VkCommandBuffer cmd) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                          _compact_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                _pipeline_layout, 0, 1, &_descriptor_set, 0,
                                nullptr);
        vkCmdPushConstants(cmd, _pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(PushConstants), &push);
        vkCmdDispatch(cmd, 1, rows, 1);
    };

    // Count pass: each row's non-zero cells, copied to the host.
    submit_once([&](VkCommandBuffer cmd) {
        // The trace's atomics before this kernel's reads.
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &barrier, 0, nullptr, 0, nullptr);
        launch(cmd);
        shader_to_transfer(cmd);
        const VkBufferCopy region{
            .srcOffset = 0, .dstOffset = 0, .size = count_bytes};
        vkCmdCopyBuffer(cmd, _compact_counts.buffer, _compact_counts_io.buffer,
                        1, &region);
        transfer_to_host(cmd);
    });
    vmaInvalidateAllocation(_device.allocator, _compact_counts_io.allocation, 0,
                            VK_WHOLE_SIZE);
    auto* io = static_cast<std::uint32_t*>(checked_mapped(_compact_counts_io));
    const std::span<const std::uint32_t> counted(io, rows);
    const std::vector<std::uint32_t> counts(counted.begin(), counted.end());
    std::vector<std::uint32_t> first(rows);
    std::uint64_t total = 0;
    for (std::uint32_t row = 0; row < rows; ++row) {
        first[row] = static_cast<std::uint32_t>(total);
        total += counts[row];
    }
    if (total == 0) {
        return true;
    }
    // The kernel addresses an entry word with a u32: past that, whole.
    if (2 * total > std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }
    const VkDeviceSize entry_bytes = total * 2 * sizeof(std::uint64_t);
    if (_compact_entries.size < entry_bytes) {
        const VkDeviceSize grown = std::max(
            entry_bytes, _compact_entries.size + (_compact_entries.size / 2));
        destroy_buffer(_compact_entries);
        destroy_buffer(_compact_entries_rb);
        _compact_entries = create_buffer(grown, storage_and_transfer,
                                         BufferMemory::DeviceLocal);
        _compact_entries_rb =
            create_buffer(grown, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          BufferMemory::HostReadback);
        write_storage_descriptor(11, _compact_entries.buffer);
    }

    // Write pass: each row's first output pair in, the pairs out.
    std::memcpy(io, first.data(), count_bytes);
    vmaFlushAllocation(_device.allocator, _compact_counts_io.allocation, 0,
                       VK_WHOLE_SIZE);
    push.flags = flag_compact_write;
    submit_once([&](VkCommandBuffer cmd) {
        const VkBufferCopy in{
            .srcOffset = 0, .dstOffset = 0, .size = count_bytes};
        vkCmdCopyBuffer(cmd, _compact_counts_io.buffer, _compact_counts.buffer,
                        1, &in);
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &barrier, 0, nullptr, 0, nullptr);
        launch(cmd);
        shader_to_transfer(cmd);
        const VkBufferCopy out{
            .srcOffset = 0, .dstOffset = 0, .size = entry_bytes};
        vkCmdCopyBuffer(cmd, _compact_entries.buffer,
                        _compact_entries_rb.buffer, 1, &out);
        transfer_to_host(cmd);
    });
    vmaInvalidateAllocation(_device.allocator, _compact_entries_rb.allocation,
                            0, VK_WHOLE_SIZE);
    const std::span<const std::uint64_t> entries(
        static_cast<const std::uint64_t*>(checked_mapped(_compact_entries_rb)),
        static_cast<std::size_t>(total) * 2);
    acc.absorb_compact(block, first, counts, entries);
    return true;
}

void SceneImpl::dispatch_batch(const KernelDispatch& kernel,
                               std::span<const std::uint32_t> emitters,
                               const TraceSettings& settings) {
    upload_emitters(emitters);

    PushConstants push{
        .row_offset = kernel.row_offset,
        .num_emitters = static_cast<std::uint32_t>(emitters.size()),
        .rays_this_chunk = 0,   // set per chunk below
        .ray_index_offset = 0,  // set per chunk below
        .batch_seed = settings.seed,
        .max_bounces = settings.max_bounces,
        .flags = kernel.flags,
        .num_faces = kernel.columns != 0 ? kernel.columns : _num_faces,
        .energy_threshold = settings.energy_threshold,
        .fp_scale = kernel.fp_scale,
        .inv_fp_scale = 1.0F / kernel.fp_scale,
        .pad0 = 0.0F,
        .sun_dir = kernel.sun_dir,
        .blend_exponent = kernel.blend_exponent,
        .plane_origin = kernel.plane_origin,
        .plane_len1 = kernel.plane_len1,
        .plane_len2 = kernel.plane_len2,
        .plane_area = kernel.plane_area,
        .escape_resolution = kernel.escape_resolution,
        .sun_grid_cols = kernel.sun_grid_cols};

    const std::uint64_t rays_per_chunk =
        std::max<std::uint64_t>(1, max_rays_per_chunk_total / emitters.size());
    // Several chunks go in one submission. The chunks only add to the
    // accumulator with integer atomics, which commute, so nothing between two
    // chunks of a submission needs ordering, and the GPU no longer drains and
    // waits for the host after every chunk (a few milliseconds of work on a
    // current card). The count is calibrated on the first submission's wall
    // time to keep each submission near target_submit_seconds, far below the
    // ~2 s Windows watchdog whatever the device.
    std::uint64_t chunks_per_submit = 1;
    std::uint64_t done = 0;
    while (done < settings.rays_per_face) {
        const auto started = std::chrono::steady_clock::now();
        std::uint64_t chunks_here = 0;
        submit_once([this, &kernel, &push, &done, &chunks_here, &settings,
                     rays_per_chunk, chunks_per_submit](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                              kernel.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    _pipeline_layout, 0, 1, &_descriptor_set, 0,
                                    nullptr);
            while (chunks_here < chunks_per_submit &&
                   done < settings.rays_per_face) {
                const std::uint64_t chunk =
                    std::min(rays_per_chunk, settings.rays_per_face - done);
                push.rays_this_chunk = static_cast<std::uint32_t>(chunk);
                push.ray_index_offset = static_cast<std::uint32_t>(done);
                const auto groups_x = static_cast<std::uint32_t>(
                    (chunk + workgroup_size_x - 1) / workgroup_size_x);
                vkCmdPushConstants(cmd, _pipeline_layout,
                                   VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                   sizeof(PushConstants), &push);
                vkCmdDispatch(cmd, groups_x, push.num_emitters, 1);
                done += chunk;
                ++chunks_here;
            }
            // The accumulator is device-local now, so the host never reads it
            // here; what the next submission needs is to see these atomics.
            // Separate submissions on one queue do not carry that dependency
            // by themselves. The readback adds its own transfer barrier.
            const VkMemoryBarrier barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask =
                    static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT) |
                    static_cast<VkAccessFlags>(VK_ACCESS_SHADER_WRITE_BIT)};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                 &barrier, 0, nullptr, 0, nullptr);
        });
        const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - started)
                                   .count();
        const double per_chunk = seconds / static_cast<double>(chunks_here);
        chunks_per_submit = std::clamp<std::uint64_t>(
            static_cast<std::uint64_t>(target_submit_seconds /
                                       std::max(per_chunk, 1e-6)),
            1, max_chunks_per_submit);
    }
}

}  // namespace pycanha::radiative::detail
