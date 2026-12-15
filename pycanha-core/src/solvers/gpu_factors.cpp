#include "gpu_factors.hpp"

#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// The Vulkan module's gateway: volk before any other Vulkan header.
#include "../radiative/vk_device.hpp"
#include "linearized_network.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/solvers/kernels/csr_scaled_f32_spv.h"
#include "pycanha-core/solvers/kernels/csr_scaled_f64_spv.h"
#include "pycanha-core/solvers/kernels/dense_apply_spv.h"
#include "pycanha-core/solvers/kernels/dense_reduce_spv.h"
#include "pycanha-core/solvers/kernels/gj_col_spv.h"
#include "pycanha-core/solvers/kernels/gj_pivot_spv.h"
#include "pycanha-core/solvers/kernels/gj_row_spv.h"
#include "pycanha-core/solvers/kernels/gj_update_spv.h"
#include "pycanha-core/solvers/settings.hpp"
#include "pycanha-core/utils/logger.hpp"

namespace pycanha::solvers::detail {

namespace {

using radiative::detail::PhysicalDeviceCheck;

// The kernels' block size and workgroup size (dense_common.slang).
constexpr std::uint32_t block = 64;
constexpr std::uint32_t workgroup = 256;
// Right-hand sides one pass of dense_apply takes, and how many parts it
// splits the columns of the inverse into (more workgroups in flight than
// one per row block).
constexpr std::uint32_t max_columns = 32;
constexpr std::uint32_t splits = 8;
// Every kernel's push constants fit in the 128 bytes Vulkan guarantees.
constexpr std::uint32_t push_bytes = 128;
// A pivot below this of the matrix scaled to a unit diagonal fails the
// inversion: FP32 elimination without row exchanges is not trusted past it.
constexpr double smallest_pivot = 1.0e-6;
// Offsets inside a matrix are 32-bit in the kernels.
constexpr Index largest_size = 65536;

// The bitwise or of Vulkan flag bits, each first taken as the unsigned flags
// type (the bits are enumerators of a signed underlying type).
template <class Flags, class... Bits>
[[nodiscard]] constexpr Flags flags(Bits... bits) noexcept {
    return (static_cast<Flags>(bits) | ...);
}

void check(VkResult result, const char* what) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(
            std::format("GPU shared factors: {} failed (VkResult {})", what,
                        static_cast<int>(result)));
    }
}

// The push constants of the kernels, as their Push structs lay them out
// (scalar layout: the device addresses first).
struct PivotPush {
    VkDeviceAddress matrix;
    VkDeviceAddress pivots;
    std::uint32_t ld;
    std::uint32_t k;
};
struct BlockPush {
    VkDeviceAddress matrix;
    std::uint32_t ld;
    std::uint32_t k;
};
struct ApplyPush {
    VkDeviceAddress matrix;
    VkDeviceAddress rhs;
    VkDeviceAddress partial;
    std::uint32_t ld;
    std::uint32_t columns;
    std::uint32_t splits;
    std::uint32_t blocks;
};
struct ReducePush {
    VkDeviceAddress partial;
    VkDeviceAddress result;
    std::uint32_t ld;
    std::uint32_t columns;
    std::uint32_t splits;
    std::uint32_t pad;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
    VkDeviceAddress address = 0;
};

// The device's support for what the kernels need.
struct Support {
    bool usable = false;
    bool int64 = false;
    bool float64 = false;
};

[[nodiscard]] Support support_of(VkPhysicalDevice device) {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(device, &properties);
    VkPhysicalDeviceVulkan12Features vk12{};
    vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceFeatures2 features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &vk12;
    vkGetPhysicalDeviceFeatures2(device, &features);
    return {.usable = properties.apiVersion >= VK_API_VERSION_1_2 &&
                      vk12.bufferDeviceAddress == VK_TRUE &&
                      vk12.scalarBlockLayout == VK_TRUE,
            .int64 = features.features.shaderInt64 == VK_TRUE,
            .float64 = features.features.shaderFloat64 == VK_TRUE};
}

// The device at `index`, or the best hardware one that fits.
[[nodiscard]] const PhysicalDeviceCheck* pick_device(
    const std::vector<PhysicalDeviceCheck>& devices, std::int32_t index,
    std::string& why) {
    if (index >= 0) {
        if (std::cmp_greater_equal(index, devices.size())) {
            why = std::format("no Vulkan device {} ({} found)", index,
                              devices.size());
            return nullptr;
        }
        const auto& picked = devices[static_cast<std::size_t>(index)];
        if (!support_of(picked.physical_device).usable) {
            why = std::format(
                "device '{}' lacks Vulkan 1.2 with buffer "
                "device addresses and the scalar layout",
                picked.info.name);
            return nullptr;
        }
        return &picked;
    }
    const PhysicalDeviceCheck* best = nullptr;
    for (const auto& candidate : devices) {
        if (candidate.info.software ||
            !support_of(candidate.physical_device).usable) {
            continue;
        }
        if (best == nullptr || candidate.score > best->score) {
            best = &candidate;
        }
    }
    if (best == nullptr) {
        why = devices.empty() ? "no Vulkan driver or device"
                              : "no hardware Vulkan device fits";
    }
    return best;
}

// A logical device with one compute queue, its allocator, the kernels'
// pipelines and a command pool: one command buffer at a time, waited for.
class Context {
  public:
    explicit Context(const PhysicalDeviceCheck& picked)
        : _name(picked.info.name), _physical(picked.physical_device) {
        const Support support = support_of(_physical);
        _float64 = support.float64;
        create_device(support.int64);
        create_allocator();
        create_pipelines();
        create_commands();
    }

    ~Context() {
        if (_device == VK_NULL_HANDLE) {
            return;
        }
        _vk.vkDeviceWaitIdle(_device);
        _vk.vkDestroyFence(_device, _fence, nullptr);
        _vk.vkDestroyCommandPool(_device, _pool, nullptr);
        for (VkPipeline pipeline : _pipelines) {
            if (pipeline != VK_NULL_HANDLE) {
                _vk.vkDestroyPipeline(_device, pipeline, nullptr);
            }
        }
        _vk.vkDestroyPipelineLayout(_device, _layout, nullptr);
        if (_allocator != VK_NULL_HANDLE) {
            vmaDestroyAllocator(_allocator);
        }
        _vk.vkDestroyDevice(_device, nullptr);
    }

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&&) = delete;
    Context& operator=(Context&&) = delete;

    enum class Kernel : std::uint8_t {
        PIVOT,
        ROW,
        COL,
        UPDATE,
        APPLY,
        REDUCE,
        SPARSE32,
        SPARSE64
    };

    [[nodiscard]] const std::string& name() const noexcept { return _name; }
    // The device runs FP64 kernels (shaderFloat64).
    [[nodiscard]] bool float64() const noexcept { return _float64; }

    // A device-local buffer holding `bytes` of `data`.
    [[nodiscard]] Buffer upload(const void* data, std::size_t bytes) {
        Buffer staging = allocate(bytes, /*host=*/true);
        if (staging.mapped == nullptr || data == nullptr) {
            release(staging);
            throw std::runtime_error("GPU shared factors: upload not mapped");
        }
        std::memcpy(staging.mapped, data, bytes);
        flush(staging);
        Buffer out = allocate(bytes, /*host=*/false);
        run([&](VkCommandBuffer command) {
            copy(command, staging, out, bytes);
            barrier(command);
        });
        release(staging);
        return out;
    }

    // A buffer the kernels reach by address: device-local, or host-visible
    // and mapped.
    [[nodiscard]] Buffer allocate(VkDeviceSize bytes, bool host) {
        Buffer out;
        out.size = std::max<VkDeviceSize>(bytes, 4);
        const VkBufferCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = out.size,
            .usage = flags<VkBufferUsageFlags>(
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT),
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr};
        VmaAllocationCreateInfo allocation{};
        allocation.usage = VMA_MEMORY_USAGE_AUTO;
        if (host) {
            allocation.flags = flags<VmaAllocationCreateFlags>(
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
                VMA_ALLOCATION_CREATE_MAPPED_BIT);
        }
        VmaAllocationInfo result{};
        check(vmaCreateBuffer(_allocator, &info, &allocation, &out.buffer,
                              &out.allocation, &result),
              "buffer allocation");
        out.mapped = result.pMappedData;
        const VkBufferDeviceAddressInfo address{
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .pNext = nullptr,
            .buffer = out.buffer};
        out.address = _vk.vkGetBufferDeviceAddress(_device, &address);
        return out;
    }

    void release(Buffer& buffer) noexcept {
        if (buffer.buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(_allocator, buffer.buffer, buffer.allocation);
        }
        buffer = Buffer{};
    }

    // Host writes to a mapped buffer become visible to the device.
    void flush(const Buffer& buffer) {
        check(
            vmaFlushAllocation(_allocator, buffer.allocation, 0, VK_WHOLE_SIZE),
            "flush");
    }
    // Device writes to a mapped buffer become visible to the host.
    void invalidate(const Buffer& buffer) {
        check(vmaInvalidateAllocation(_allocator, buffer.allocation, 0,
                                      VK_WHOLE_SIZE),
              "invalidate");
    }

    // Records into a fresh command buffer, submits it and waits.
    template <class Record>
    void run(Record&& record) {
        check(_vk.vkResetCommandPool(_device, _pool, 0), "command pool reset");
        const VkCommandBufferBeginInfo begin{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .pNext = nullptr,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            .pInheritanceInfo = nullptr};
        check(_vk.vkBeginCommandBuffer(_command, &begin),
              "command buffer begin");
        std::forward<Record>(record)(_command);
        check(_vk.vkEndCommandBuffer(_command), "command buffer end");
        const VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                                  .pNext = nullptr,
                                  .waitSemaphoreCount = 0,
                                  .pWaitSemaphores = nullptr,
                                  .pWaitDstStageMask = nullptr,
                                  .commandBufferCount = 1,
                                  .pCommandBuffers = &_command,
                                  .signalSemaphoreCount = 0,
                                  .pSignalSemaphores = nullptr};
        check(_vk.vkResetFences(_device, 1, &_fence), "fence reset");
        check(_vk.vkQueueSubmit(_queue, 1, &submit, _fence), "queue submit");
        check(_vk.vkWaitForFences(_device, 1, &_fence, VK_TRUE,
                                  std::numeric_limits<std::uint64_t>::max()),
              "fence wait");
    }

    template <class Push>
    void dispatch(VkCommandBuffer command, Kernel kernel, const Push& push,
                  std::uint32_t groups_x, std::uint32_t groups_y) const {
        static_assert(sizeof(Push) <= push_bytes);
        _vk.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE,
                              _pipelines.at(index(kernel)));
        _vk.vkCmdPushConstants(command, _layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(Push), &push);
        _vk.vkCmdDispatch(command, groups_x, groups_y, 1);
    }

    // Every write before it (kernels, copies) is seen by every access after
    // it (kernels, copies, the host).
    void barrier(VkCommandBuffer command) const {
        const VkMemoryBarrier memory{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = flags<VkAccessFlags>(VK_ACCESS_SHADER_WRITE_BIT,
                                                  VK_ACCESS_TRANSFER_WRITE_BIT),
            .dstAccessMask = flags<VkAccessFlags>(
                VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_HOST_READ_BIT)};
        constexpr auto stages =
            flags<VkPipelineStageFlags>(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                        VK_PIPELINE_STAGE_TRANSFER_BIT);
        constexpr auto after = flags<VkPipelineStageFlags>(
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT);
        _vk.vkCmdPipelineBarrier(command, stages, after, 0, 1, &memory, 0,
                                 nullptr, 0, nullptr);
    }

    void copy(VkCommandBuffer command, const Buffer& from, const Buffer& to,
              VkDeviceSize bytes) const {
        const VkBufferCopy region{
            .srcOffset = 0, .dstOffset = 0, .size = bytes};
        _vk.vkCmdCopyBuffer(command, from.buffer, to.buffer, 1, &region);
    }

  private:
    void create_device(bool int64) {
        std::uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(_physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(_physical, &count,
                                                 families.data());
        const auto found =
            std::ranges::find_if(families, [](const auto& family) {
                return (family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0U;
            });
        if (found == families.end()) {
            throw std::runtime_error(
                "GPU shared factors: the device has no compute queue");
        }
        _family = static_cast<std::uint32_t>(found - families.begin());
        const float priority = 1.0F;
        const VkDeviceQueueCreateInfo queue{
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .queueFamilyIndex = _family,
            .queueCount = 1,
            .pQueuePriorities = &priority};
        VkPhysicalDeviceVulkan12Features vk12{};
        vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        vk12.bufferDeviceAddress = VK_TRUE;
        vk12.scalarBlockLayout = VK_TRUE;
        VkPhysicalDeviceFeatures2 features{};
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features.pNext = &vk12;
        features.features.shaderInt64 = int64 ? VK_TRUE : VK_FALSE;
        features.features.shaderFloat64 = _float64 ? VK_TRUE : VK_FALSE;
        const VkDeviceCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .pNext = &features,
            .flags = 0,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &queue,
            .enabledLayerCount = 0,
            .ppEnabledLayerNames = nullptr,
            .enabledExtensionCount = 0,
            .ppEnabledExtensionNames = nullptr,
            .pEnabledFeatures = nullptr};
        check(vkCreateDevice(_physical, &info, nullptr, &_device),
              "device creation");
        // A table of its own: volkLoadDevice() would point the process's
        // functions at this device, under any other device's callers.
        volkLoadDeviceTable(&_vk, _device);
        _vk.vkGetDeviceQueue(_device, _family, 0, &_queue);
    }

    void create_allocator() {
        VmaVulkanFunctions functions{};
        functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
        functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
        VmaAllocatorCreateInfo info{};
        info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        info.physicalDevice = _physical;
        info.device = _device;
        info.instance = radiative::detail::shared_instance();
        info.vulkanApiVersion = VK_API_VERSION_1_2;
        info.pVulkanFunctions = &functions;
        check(vmaCreateAllocator(&info, &_allocator), "allocator creation");
    }

    void create_pipelines() {
        const VkPushConstantRange range{
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = push_bytes};
        const VkPipelineLayoutCreateInfo layout{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .setLayoutCount = 0,
            .pSetLayouts = nullptr,
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &range};
        check(_vk.vkCreatePipelineLayout(_device, &layout, nullptr, &_layout),
              "pipeline layout creation");
        _pipelines.at(index(Kernel::PIVOT)) = build(kernels::gj_pivot_spv);
        _pipelines.at(index(Kernel::ROW)) = build(kernels::gj_row_spv);
        _pipelines.at(index(Kernel::COL)) = build(kernels::gj_col_spv);
        _pipelines.at(index(Kernel::UPDATE)) = build(kernels::gj_update_spv);
        _pipelines.at(index(Kernel::APPLY)) = build(kernels::dense_apply_spv);
        _pipelines.at(index(Kernel::REDUCE)) = build(kernels::dense_reduce_spv);
        _pipelines.at(index(Kernel::SPARSE32)) =
            build(kernels::csr_scaled_f32_spv);
        if (_float64) {
            _pipelines.at(index(Kernel::SPARSE64)) =
                build(kernels::csr_scaled_f64_spv);
        }
    }

    [[nodiscard]] VkPipeline build(std::span<const std::uint32_t> spirv) {
        const VkShaderModuleCreateInfo module_info{
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .codeSize = spirv.size_bytes(),
            .pCode = spirv.data()};
        VkShaderModule module = VK_NULL_HANDLE;
        check(_vk.vkCreateShaderModule(_device, &module_info, nullptr, &module),
              "shader module creation");
        const VkComputePipelineCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = {.sType =
                          VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                      .pNext = nullptr,
                      .flags = 0,
                      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                      .module = module,
                      .pName = "main",  // slangc renames the entry point
                      .pSpecializationInfo = nullptr},
            .layout = _layout,
            .basePipelineHandle = VK_NULL_HANDLE,
            .basePipelineIndex = 0};
        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkResult result = _vk.vkCreateComputePipelines(
            _device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
        _vk.vkDestroyShaderModule(_device, module, nullptr);
        check(result, "pipeline creation");
        return pipeline;
    }

    void create_commands() {
        const VkCommandPoolCreateInfo pool{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = _family};
        check(_vk.vkCreateCommandPool(_device, &pool, nullptr, &_pool),
              "command pool creation");
        const VkCommandBufferAllocateInfo command{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .pNext = nullptr,
            .commandPool = _pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1};
        check(_vk.vkAllocateCommandBuffers(_device, &command, &_command),
              "command buffer allocation");
        const VkFenceCreateInfo fence{
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0};
        check(_vk.vkCreateFence(_device, &fence, nullptr, &_fence),
              "fence creation");
    }

    [[nodiscard]] static std::size_t index(Kernel kernel) noexcept {
        return static_cast<std::size_t>(kernel);
    }

    std::string _name;
    VkPhysicalDevice _physical = VK_NULL_HANDLE;
    VkDevice _device = VK_NULL_HANDLE;
    VolkDeviceTable _vk{};
    std::uint32_t _family = 0;
    VkQueue _queue = VK_NULL_HANDLE;
    VmaAllocator _allocator = VK_NULL_HANDLE;
    VkPipelineLayout _layout = VK_NULL_HANDLE;
    std::array<VkPipeline, 8> _pipelines{};
    bool _float64 = false;
    VkCommandPool _pool = VK_NULL_HANDLE;
    VkCommandBuffer _command = VK_NULL_HANDLE;
    VkFence _fence = VK_NULL_HANDLE;
};

// The size padded to whole blocks.
[[nodiscard]] std::uint32_t padded(Index size) {
    const auto rows = static_cast<std::uint32_t>(size);
    return ((rows + block - 1) / block) * block;
}

class GpuSharedFactors final : public SharedFactors {
  public:
    GpuSharedFactors(std::shared_ptr<Context> context, Index size,
                     bool symmetric)
        : _context(std::move(context)),
          _size(size),
          _ld(padded(size)),
          _blocks(_ld / block),
          _symmetric(symmetric) {
        const auto square =
            static_cast<VkDeviceSize>(_ld) * _ld * sizeof(float);
        const auto columns =
            static_cast<VkDeviceSize>(_ld) * max_columns * sizeof(float);
        _matrix = _context->allocate(square, /*host=*/false);
        _pivots = _context->allocate(_blocks * sizeof(float), /*host=*/true);
        _rhs = _context->allocate(columns, /*host=*/false);
        _result = _context->allocate(columns, /*host=*/false);
        _partial = _context->allocate(columns * splits, /*host=*/false);
        _rhs_host = _context->allocate(columns, /*host=*/true);
        _result_host = _context->allocate(columns, /*host=*/true);
    }

    ~GpuSharedFactors() override {
        for (Buffer* buffer : {&_matrix, &_pivots, &_rhs, &_result, &_partial,
                               &_rhs_host, &_result_host, &_staging}) {
            _context->release(*buffer);
        }
    }

    GpuSharedFactors(const GpuSharedFactors&) = delete;
    GpuSharedFactors& operator=(const GpuSharedFactors&) = delete;
    GpuSharedFactors(GpuSharedFactors&&) = delete;
    GpuSharedFactors& operator=(GpuSharedFactors&&) = delete;

    bool factorize(const SparseMatrix& matrix) override {
        if (!write_dense(matrix)) {
            _error = std::format(
                "the matrix has a diagonal entry that is not positive, which "
                "the FP32 inversion on '{}' does not take",
                _context->name());
            return false;
        }
        _context->run([this](VkCommandBuffer command) {
            _context->copy(command, _staging, _matrix, _staging.size);
            _context->barrier(command);
            invert(command);
        });
        _context->invalidate(_pivots);
        const std::span<const float> pivots(
            static_cast<const float*>(_pivots.mapped), _blocks);
        const float smallest = std::ranges::min(pivots);
        if (!std::isfinite(smallest) ||
            static_cast<double>(smallest) <= smallest_pivot) {
            _error = std::format(
                "a pivot of the FP32 inversion on '{}' was {:.3g} with every "
                "column divided by its diagonal entry, below {}: the matrix "
                "needs row exchanges",
                _context->name(), smallest, smallest_pivot);
            return false;
        }
        return true;
    }

    void solve(const Eigen::MatrixXd& b, Eigen::MatrixXd& x) override {
        x.resize(b.rows(), b.cols());
        for (Index first = 0; first < b.cols(); first += max_columns) {
            const Index count = std::min<Index>(max_columns, b.cols() - first);
            apply(b.middleCols(first, count), x.middleCols(first, count));
        }
    }

    void apply_live_settings(const ResolvedSettings& /*settings*/) override {}

    [[nodiscard]] std::string error_message() const override { return _error; }

    [[nodiscard]] std::string device() const override {
        return _context->name();
    }

    [[nodiscard]] const std::shared_ptr<Context>& context() const noexcept {
        return _context;
    }

    [[nodiscard]] std::int64_t bytes() const noexcept override {
        return static_cast<std::int64_t>(
            _matrix.size + _pivots.size + _rhs.size + _result.size +
            _partial.size + _rhs_host.size + _result_host.size + _staging.size);
    }

  private:
    // The matrix in FP32, column major, each column divided by its diagonal
    // entry, padded with an identity, into the staging buffer: S = A D^-1,
    // whose inverse D A^-1 apply() turns back into A^-1. Dividing columns
    // keeps a matrix diagonally dominant by columns so, and makes every
    // pivot comparable with 1. False for a diagonal entry that is not
    // positive.
    bool write_dense(const SparseMatrix& matrix) {
        const auto square =
            static_cast<VkDeviceSize>(_ld) * _ld * sizeof(float);
        if (_staging.buffer == VK_NULL_HANDLE) {
            _staging = _context->allocate(square, /*host=*/true);
        }
        const std::span<float> dense(static_cast<float*>(_staging.mapped),
                                     static_cast<std::size_t>(_ld) * _ld);
        std::ranges::fill(dense, 0.0F);
        // The offset of entry (i, j), column major.
        const auto at = [this](Index i, Index j) {
            return (static_cast<std::size_t>(j) * _ld) +
                   static_cast<std::size_t>(i);
        };
        _inverse_diagonal = Eigen::VectorXd(matrix.diagonal()).cwiseInverse();
        if (!(_inverse_diagonal.array() > 0.0).all() ||
            !_inverse_diagonal.allFinite()) {
            return false;
        }
        for (Index row = 0; row < matrix.outerSize(); ++row) {
            for (SparseMatrix::InnerIterator entry(matrix, row); entry;
                 ++entry) {
                const Index col = entry.col();
                dense[at(row, col)] =
                    static_cast<float>(entry.value() * _inverse_diagonal(col));
                if (_symmetric) {
                    dense[at(col, row)] = static_cast<float>(
                        entry.value() * _inverse_diagonal(row));
                }
            }
        }
        for (Index row = _size; std::cmp_less(row, _ld); ++row) {
            dense[at(row, row)] = 1.0F;
        }
        _context->flush(_staging);
        return true;
    }

    // Blocked Gauss-Jordan inversion in place, block by block.
    void invert(VkCommandBuffer command) const {
        for (std::uint32_t k = 0; k < _blocks; ++k) {
            _context->dispatch(command, Context::Kernel::PIVOT,
                               PivotPush{.matrix = _matrix.address,
                                         .pivots = _pivots.address,
                                         .ld = _ld,
                                         .k = k},
                               1, 1);
            _context->barrier(command);
            const BlockPush push{.matrix = _matrix.address, .ld = _ld, .k = k};
            _context->dispatch(command, Context::Kernel::ROW, push, _blocks, 1);
            _context->barrier(command);
            _context->dispatch(command, Context::Kernel::UPDATE, push, _blocks,
                               _blocks);
            _context->barrier(command);
            _context->dispatch(command, Context::Kernel::COL, push, _blocks, 1);
            _context->barrier(command);
        }
    }

    // x = M^-1 b for at most max_columns columns.
    void apply(const Eigen::Ref<const Eigen::MatrixXd>& b,
               Eigen::Ref<Eigen::MatrixXd> x) {
        const auto columns = static_cast<std::uint32_t>(b.cols());
        auto* rhs = static_cast<float*>(_rhs_host.mapped);
        const std::span<float> host(rhs,
                                    static_cast<std::size_t>(_ld) * columns);
        std::ranges::fill(host, 0.0F);
        for (std::uint32_t col = 0; col < columns; ++col) {
            for (Index row = 0; row < _size; ++row) {
                host[(static_cast<std::size_t>(col) * _ld) +
                     static_cast<std::size_t>(row)] =
                    static_cast<float>(b(row, col));
            }
        }
        _context->flush(_rhs_host);
        const VkDeviceSize moved =
            static_cast<VkDeviceSize>(_ld) * columns * sizeof(float);
        _context->run([&](VkCommandBuffer command) {
            _context->copy(command, _rhs_host, _rhs, moved);
            _context->barrier(command);
            _context->dispatch(command, Context::Kernel::APPLY,
                               ApplyPush{.matrix = _matrix.address,
                                         .rhs = _rhs.address,
                                         .partial = _partial.address,
                                         .ld = _ld,
                                         .columns = columns,
                                         .splits = splits,
                                         .blocks = _blocks},
                               _blocks, splits);
            _context->barrier(command);
            const std::uint32_t entries = _ld * columns;
            _context->dispatch(command, Context::Kernel::REDUCE,
                               ReducePush{.partial = _partial.address,
                                          .result = _result.address,
                                          .ld = _ld,
                                          .columns = columns,
                                          .splits = splits,
                                          .pad = 0},
                               (entries + workgroup - 1) / workgroup, 1);
            _context->barrier(command);
            _context->copy(command, _result, _result_host, moved);
            _context->barrier(command);
        });
        _context->invalidate(_result_host);
        const auto* result = static_cast<const float*>(_result_host.mapped);
        const std::span<const float> out(
            result, static_cast<std::size_t>(_ld) * columns);
        for (std::uint32_t col = 0; col < columns; ++col) {
            for (Index row = 0; row < _size; ++row) {
                x(row, col) = static_cast<double>(
                                  out[(static_cast<std::size_t>(col) * _ld) +
                                      static_cast<std::size_t>(row)]) *
                              _inverse_diagonal(row);
            }
        }
    }

    std::shared_ptr<Context> _context;
    Index _size;
    std::uint32_t _ld;
    std::uint32_t _blocks;
    bool _symmetric;
    Buffer _matrix;
    Buffer _pivots;
    Buffer _rhs;
    Buffer _result;
    Buffer _partial;
    Buffer _rhs_host;
    Buffer _result_host;
    Buffer _staging;
    // 1 / the diagonal entries of the matrix last factorized.
    Eigen::VectorXd _inverse_diagonal;
    std::string _error;
};

struct SparsePush {
    VkDeviceAddress values;
    VkDeviceAddress columns;
    VkDeviceAddress offsets;
    VkDeviceAddress scaled;
    VkDeviceAddress result;
    std::uint32_t rows;
    std::uint32_t ld;
    std::uint32_t count;
    std::uint32_t pad;
};

// K0 on the device of the shared factors: values in FP32 (and FP64 where the
// device has it), the column indices and row offsets as 32-bit integers.
class DeviceRadiation final : public GpuRadiation {
  public:
    DeviceRadiation(std::shared_ptr<Context> context,
                    const SparseMatrix& laplacian)
        : _context(std::move(context)),
          _rows(static_cast<std::uint32_t>(laplacian.rows())) {
        const auto entries = static_cast<std::size_t>(laplacian.nonZeros());
        const std::span<const double> values(laplacian.valuePtr(), entries);
        std::vector<float> single(entries);
        std::ranges::transform(values, single.begin(), [](double value) {
            return static_cast<float>(value);
        });
        _values = _context->upload(single.data(), entries * sizeof(float));
        if (_context->float64()) {
            _values64 =
                _context->upload(values.data(), entries * sizeof(double));
        }
        static_assert(sizeof(*laplacian.innerIndexPtr()) ==
                      sizeof(std::uint32_t));
        _columns = _context->upload(laplacian.innerIndexPtr(),
                                    entries * sizeof(std::uint32_t));
        _offsets = _context->upload(
            laplacian.outerIndexPtr(),
            (static_cast<std::size_t>(_rows) + 1) * sizeof(std::uint32_t));
        const auto columns =
            static_cast<VkDeviceSize>(_rows) * max_columns * sizeof(double);
        _scaled = _context->allocate(columns, /*host=*/false);
        _result = _context->allocate(columns, /*host=*/false);
        _scaled_host = _context->allocate(columns, /*host=*/true);
        _result_host = _context->allocate(columns, /*host=*/true);
    }

    ~DeviceRadiation() override {
        for (Buffer* buffer :
             {&_values, &_values64, &_columns, &_offsets, &_scaled, &_result,
              &_scaled_host, &_result_host}) {
            _context->release(*buffer);
        }
    }

    DeviceRadiation(const DeviceRadiation&) = delete;
    DeviceRadiation& operator=(const DeviceRadiation&) = delete;
    DeviceRadiation(DeviceRadiation&&) = delete;
    DeviceRadiation& operator=(DeviceRadiation&&) = delete;

    void multiply(const Eigen::MatrixXd& t3, const Eigen::MatrixXd& x,
                  Eigen::MatrixXd& y) override {
        product<float>(t3, x, y);
    }

    void multiply_exact(const Eigen::MatrixXd& t3, const Eigen::MatrixXd& x,
                        Eigen::MatrixXd& y) override {
        if (!_context->float64()) {
            throw std::logic_error(
                "GPU radiation: the device has no FP64 kernels");
        }
        product<double>(t3, x, y);
    }

    [[nodiscard]] bool exact() const noexcept override {
        return _context->float64();
    }

  private:
    // y = K0 (t3 .* x) in Scalar, max_columns columns per pass.
    template <class Scalar>
    void product(const Eigen::MatrixXd& t3, const Eigen::MatrixXd& x,
                 Eigen::MatrixXd& y) {
        y.resize(x.rows(), x.cols());
        for (Index first = 0; first < x.cols(); first += max_columns) {
            const Index count = std::min<Index>(max_columns, x.cols() - first);
            pass<Scalar>(t3.middleCols(first, count),
                         x.middleCols(first, count),
                         y.middleCols(first, count));
        }
    }

    template <class Scalar>
    void pass(const Eigen::Ref<const Eigen::MatrixXd>& t3,
              const Eigen::Ref<const Eigen::MatrixXd>& x,
              Eigen::Ref<Eigen::MatrixXd> y) {
        constexpr bool exact = sizeof(Scalar) == sizeof(double);
        const auto count = static_cast<std::uint32_t>(x.cols());
        const std::size_t entries = static_cast<std::size_t>(_rows) * count;
        const std::span<Scalar> scaled(
            static_cast<Scalar*>(_scaled_host.mapped), entries);
        for (std::uint32_t col = 0; col < count; ++col) {
            for (std::uint32_t row = 0; row < _rows; ++row) {
                scaled[(static_cast<std::size_t>(col) * _rows) + row] =
                    static_cast<Scalar>(t3(row, col) * x(row, col));
            }
        }
        _context->flush(_scaled_host);
        const VkDeviceSize bytes = entries * sizeof(Scalar);
        const SparsePush push{
            .values = exact ? _values64.address : _values.address,
            .columns = _columns.address,
            .offsets = _offsets.address,
            .scaled = _scaled.address,
            .result = _result.address,
            .rows = _rows,
            .ld = _rows,
            .count = count,
            .pad = 0};
        const auto kernel =
            exact ? Context::Kernel::SPARSE64 : Context::Kernel::SPARSE32;
        _context->run([&](VkCommandBuffer command) {
            _context->copy(command, _scaled_host, _scaled, bytes);
            _context->barrier(command);
            _context->dispatch(command, kernel, push, _rows, 1);
            _context->barrier(command);
            _context->copy(command, _result, _result_host, bytes);
            _context->barrier(command);
        });
        _context->invalidate(_result_host);
        const std::span<const Scalar> result(
            static_cast<const Scalar*>(_result_host.mapped), entries);
        for (std::uint32_t col = 0; col < count; ++col) {
            for (std::uint32_t row = 0; row < _rows; ++row) {
                y(row, col) = static_cast<double>(
                    result[(static_cast<std::size_t>(col) * _rows) + row]);
            }
        }
    }

    std::shared_ptr<Context> _context;
    std::uint32_t _rows;
    Buffer _values;
    Buffer _values64;
    Buffer _columns;
    Buffer _offsets;
    Buffer _scaled;
    Buffer _result;
    Buffer _scaled_host;
    Buffer _result_host;
};

}  // namespace

std::unique_ptr<GpuRadiation> make_gpu_radiation(SharedFactors& factors,
                                                 const SparseMatrix& laplacian,
                                                 std::string& why) {
    const auto* gpu = dynamic_cast<const GpuSharedFactors*>(&factors);
    if (gpu == nullptr) {
        why = "the shared factors are not on a GPU";
        return nullptr;
    }
    try {
        return std::make_unique<DeviceRadiation>(gpu->context(), laplacian);
    } catch (const std::runtime_error& error) {
        why = error.what();
        return nullptr;
    }
}

std::unique_ptr<SharedFactors> make_gpu_shared_factors(Index size,
                                                       bool symmetric,
                                                       std::int32_t device,
                                                       std::string& why) {
    if (size <= 0 || size > largest_size) {
        why = std::format("{} rows: the GPU inversion takes 1 to {} rows", size,
                          largest_size);
        return nullptr;
    }
    const auto devices = radiative::detail::enumerate_physical_devices();
    const PhysicalDeviceCheck* picked = pick_device(devices, device, why);
    if (picked == nullptr) {
        return nullptr;
    }
    try {
        auto context = std::make_shared<Context>(*picked);
        SPDLOG_LOGGER_INFO(pycanha::get_logger(),
                           "CrankNicolsonSet: shared factors on '{}'",
                           context->name());
        return std::make_unique<GpuSharedFactors>(std::move(context), size,
                                                  symmetric);
    } catch (const std::runtime_error& error) {
        why = error.what();
        return nullptr;
    }
}

}  // namespace pycanha::solvers::detail
