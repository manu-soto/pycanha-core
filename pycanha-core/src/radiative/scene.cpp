// Public RadiativeScene / VfAccumulator API over the src-private backend
// scene and accumulator layers (Vulkan everywhere except macOS, where it is
// Metal). Both backends define the same detail:: class names, so nothing
// below this comment is backend-specific.

#include "pycanha-core/radiative/scene.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cutoff_impl.hpp"
#include "pycanha-core/globals.hpp"
#include "pycanha-core/gmm/scene/coordinate_transformation.hpp"
#include "pycanha-core/radiative/accumulators.hpp"
#include "pycanha-core/radiative/device.hpp"
#include "pycanha-core/radiative/direction_grid.hpp"
#include "pycanha-core/radiative/materials.hpp"
#include "pycanha-core/radiative/memory.hpp"
#include "pycanha-core/radiative/results.hpp"
#include "pycanha-core/radiative/scene_part.hpp"
#include "pycanha-core/radiative/settings.hpp"
#ifdef __APPLE__
#include "mtl_accum.hpp"
#include "mtl_scene.hpp"
#else
#include "vk_accum.hpp"
#include "vk_scene.hpp"
#endif

namespace pycanha::radiative {

namespace {

// An accumulator holds counts of the scene it was made for, whose areas and
// optical properties turn them into its result.
template <typename AccumImpl>
AccumImpl& of_scene(AccumImpl& acc, const detail::SceneImpl& scene) {
    if (&acc.scene() != &scene) {
        throw std::invalid_argument(
            "pycanha::radiative: the accumulator was made for another "
            "RadiativeScene; make one for the scene that traces");
    }
    return acc;
}

}  // namespace

RadiativeScene::RadiativeScene(Device& device, std::vector<ScenePart> parts,
                               MaterialTable materials)
    : _impl(std::make_unique<detail::SceneImpl>(device.impl(), std::move(parts),
                                                std::move(materials))) {}

RadiativeScene::~RadiativeScene() = default;
RadiativeScene::RadiativeScene(RadiativeScene&&) noexcept = default;
RadiativeScene& RadiativeScene::operator=(RadiativeScene&&) noexcept = default;

void RadiativeScene::set_part_transform(
    std::uint32_t part_id, const gmm::CoordinateTransformation& world_tf) {
    _impl->set_part_transform(part_id, world_tf);
}

void RadiativeScene::commit() { _impl->commit(); }

void RadiativeScene::accumulate_vf(VfAccumulator& acc,
                                   const TraceSettings& settings,
                                   std::span<const std::uint32_t> emitters) {
    _impl->accumulate_vf(of_scene(acc.impl(), *_impl), settings, emitters);
}

void RadiativeScene::accumulate_exchange(
    ExchangeAccumulator& acc, const TraceSettings& settings,
    std::span<const std::uint32_t> emitters) {
    _impl->accumulate_exchange(of_scene(acc.impl(), *_impl), settings,
                               emitters);
}

#ifdef __APPLE__
namespace detail {
// The Metal backend has no node accumulator yet; the class only completes
// the public type.
class NodeExchangeAccumImpl {};
}  // namespace detail

namespace {
[[noreturn]] void throw_no_metal_nodes() {
    throw std::runtime_error(
        "pycanha::radiative: NodeExchangeAccumulator is not available on the "
        "Metal backend yet; use ExchangeAccumulator and aggregate_matrix");
}
}  // namespace

void RadiativeScene::accumulate_exchange(
    NodeExchangeAccumulator& /*acc*/, const TraceSettings& /*settings*/,
    std::span<const std::uint32_t> /*emitters*/) {
    throw_no_metal_nodes();
}
#else
void RadiativeScene::accumulate_exchange(
    NodeExchangeAccumulator& acc, const TraceSettings& settings,
    std::span<const std::uint32_t> emitters) {
    _impl->accumulate_exchange(of_scene(acc.impl(), *_impl), settings,
                               emitters);
}
#endif

void RadiativeScene::accumulate_solar(const SolarState& sun,
                                      SolarAccumulator& acc,
                                      const TraceSettings& settings) {
    _impl->accumulate_solar(sun, of_scene(acc.impl(), *_impl), settings);
}

void RadiativeScene::update_materials(const MaterialTable& materials) {
    _impl->update_materials(materials);
}

std::uint32_t RadiativeScene::num_faces() const noexcept {
    return _impl->num_faces();
}

const MaterialTable& RadiativeScene::materials() const noexcept {
    return _impl->materials();
}

std::span<const double> RadiativeScene::face_areas() const noexcept {
    return _impl->face_areas();
}

detail::SceneImpl& RadiativeScene::impl() const noexcept { return *_impl; }

// A configuration that cannot be applied fails when the accumulator is made,
// before anything is traced, rather than when the result is assembled.
VfAccumulator::VfAccumulator(const RadiativeScene& scene, AccumConfig config)
    : _impl(std::make_unique<detail::VfAccumImpl>(scene.impl(), config)) {
    detail::validate_cutoff(config.cutoff);
}

VfAccumulator::~VfAccumulator() = default;
VfAccumulator::VfAccumulator(VfAccumulator&&) noexcept = default;
VfAccumulator& VfAccumulator::operator=(VfAccumulator&&) noexcept = default;

void VfAccumulator::reset() { _impl->reset(); }

VfResult VfAccumulator::result() const { return _impl->build_result(); }

detail::VfAccumImpl& VfAccumulator::impl() noexcept { return *_impl; }

ExchangeAccumulator::ExchangeAccumulator(const RadiativeScene& scene, Band band,
                                         AccumConfig config,
                                         EscapeTallyConfig escape)
    : _impl(std::make_unique<detail::ExchangeAccumImpl>(scene.impl(), band,
                                                        config, escape)) {
    detail::validate_cutoff(config.cutoff);
}

ExchangeAccumulator::~ExchangeAccumulator() = default;
ExchangeAccumulator::ExchangeAccumulator(ExchangeAccumulator&&) noexcept =
    default;
ExchangeAccumulator& ExchangeAccumulator::operator=(
    ExchangeAccumulator&&) noexcept = default;

void ExchangeAccumulator::reset() { _impl->reset(); }

ExchangeResult ExchangeAccumulator::result() const {
    return _impl->build_result();
}

std::uint64_t ExchangeAccumulator::conservation_error() const {
    return _impl->conservation_error();
}

detail::ExchangeAccumImpl& ExchangeAccumulator::impl() noexcept {
    return *_impl;
}

#ifdef __APPLE__
NodeExchangeAccumulator::NodeExchangeAccumulator(
    const RadiativeScene& /*scene*/, Band /*band*/,
    std::span<const NodeNum> /*node_numbers*/, AccumConfig /*config*/,
    std::span<const std::int32_t> /*absorptance_groups*/,
    std::span<const std::uint64_t> /*rays_per_face*/,
    EscapeTallyConfig /*escape*/) {
    throw_no_metal_nodes();
}

void NodeExchangeAccumulator::reset() { throw_no_metal_nodes(); }

NodeExchangeResult NodeExchangeAccumulator::result() const {
    throw_no_metal_nodes();
}

std::uint64_t NodeExchangeAccumulator::escape_balance_error() const {
    throw_no_metal_nodes();
}
#else
NodeExchangeAccumulator::NodeExchangeAccumulator(
    const RadiativeScene& scene, Band band,
    std::span<const NodeNum> node_numbers, AccumConfig config,
    std::span<const std::int32_t> absorptance_groups,
    std::span<const std::uint64_t> rays_per_face, EscapeTallyConfig escape)
    : _impl(std::make_unique<detail::NodeExchangeAccumImpl>(
          scene.impl(), band, node_numbers, config, absorptance_groups,
          rays_per_face, escape)) {}

void NodeExchangeAccumulator::reset() { _impl->reset(); }

NodeExchangeResult NodeExchangeAccumulator::result() const {
    return _impl->build_result();
}

std::uint64_t NodeExchangeAccumulator::escape_balance_error() const {
    return _impl->escape_balance_error();
}
#endif

NodeExchangeAccumulator::~NodeExchangeAccumulator() = default;
NodeExchangeAccumulator::NodeExchangeAccumulator(
    NodeExchangeAccumulator&&) noexcept = default;
NodeExchangeAccumulator& NodeExchangeAccumulator::operator=(
    NodeExchangeAccumulator&&) noexcept = default;

detail::NodeExchangeAccumImpl& NodeExchangeAccumulator::impl() noexcept {
    return *_impl;
}

SolarAccumulator::SolarAccumulator(const RadiativeScene& scene)
    : _impl(std::make_unique<detail::SolarAccumImpl>(scene.impl())) {}

SolarAccumulator::~SolarAccumulator() = default;
SolarAccumulator::SolarAccumulator(SolarAccumulator&&) noexcept = default;
SolarAccumulator& SolarAccumulator::operator=(SolarAccumulator&&) noexcept =
    default;

void SolarAccumulator::reset() { _impl->reset(); }

SolarResult SolarAccumulator::result() const { return _impl->build_result(); }

detail::SolarAccumImpl& SolarAccumulator::impl() noexcept { return *_impl; }

namespace {

// The escape tally's terms of an estimate over `rows` accumulator rows, of
// which `block_rows` are on the device at a time.
void add_escape_memory(MemoryEstimate& out, std::uint64_t rows,
                       std::uint64_t block_rows, const AccumConfig& config,
                       const EscapeTallyConfig& escape) {
    if (escape.resolution == 0) {
        return;
    }
    const std::uint64_t row_bytes =
        std::uint64_t{DirectionGrid(escape.resolution).num_bins()} *
        sizeof(std::uint64_t);
    out.gpu_bytes_escape = row_bytes * block_rows;
    out.host_bytes_escape_readback = out.gpu_bytes_escape;
    out.host_bytes_escape_rows =
        config.layout == AccumLayout::Tiled ? row_bytes * rows : 0;
}

}  // namespace

MemoryEstimate estimate_memory(const RadiativeScene& scene,
                               const AccumConfig& config,
                               const EscapeTallyConfig& escape) {
    const std::uint64_t faces = scene.num_faces();
    const std::uint64_t cols =
        faces + static_cast<std::uint64_t>(num_virtual_columns);
    // Sized for the u64 exchange cells — the worst case (vf uses u32).
    constexpr std::uint64_t cell_bytes = sizeof(std::uint64_t);

    MemoryEstimate out;
    out.gpu_bytes_dense = faces * cols * cell_bytes;
    out.gpu_bytes_per_tile_row = cols * cell_bytes;
    out.gpu_bytes_scene = scene.impl().scene_bytes();
    const std::uint64_t block_rows =
        config.layout == AccumLayout::Tiled
            ? std::min<std::uint64_t>(
                  std::max<std::uint64_t>(config.tile_rows, 1), faces)
            : faces;
    out.host_bytes_block = out.gpu_bytes_per_tile_row * block_rows;
    add_escape_memory(out, faces, block_rows, config, escape);
    return out;
}

MemoryEstimate estimate_node_memory(const RadiativeScene& scene,
                                    std::uint64_t num_nodes,
                                    const AccumConfig& config,
                                    const EscapeTallyConfig& escape) {
    // The node columns, the one shared by faces in no node, the buckets.
    const std::uint64_t cols =
        num_nodes + 1 + static_cast<std::uint64_t>(num_virtual_columns);
    constexpr std::uint64_t cell_bytes = sizeof(std::uint64_t);

    MemoryEstimate out;
    out.gpu_bytes_dense = num_nodes * cols * cell_bytes;
    out.gpu_bytes_per_tile_row = cols * cell_bytes;
    out.gpu_bytes_scene = scene.impl().scene_bytes();
    const std::uint64_t block_rows =
        config.layout == AccumLayout::Tiled
            ? std::min<std::uint64_t>(
                  std::max<std::uint64_t>(config.tile_rows, 1), num_nodes)
            : num_nodes;
    out.host_bytes_block = out.gpu_bytes_per_tile_row * block_rows;
    add_escape_memory(out, num_nodes, block_rows, config, escape);
    return out;
}

}  // namespace pycanha::radiative
