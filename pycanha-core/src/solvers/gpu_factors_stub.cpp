// Builds without the Vulkan backend: the shared factors stay on the CPU.

#include <cstdint>
#include <memory>
#include <string>

#include "gpu_factors.hpp"
#include "linearized_network.hpp"
#include "pycanha-core/globals.hpp"

namespace pycanha::solvers::detail {

std::unique_ptr<SharedFactors> make_gpu_shared_factors(Index /*size*/,
                                                       bool /*symmetric*/,
                                                       std::int32_t /*device*/,
                                                       std::string& why) {
    why = "this build of pycanha-core has no Vulkan backend";
    return nullptr;
}

std::unique_ptr<GpuRadiation> make_gpu_radiation(
    SharedFactors& /*factors*/, const SparseMatrix& /*laplacian*/,
    std::string& why) {
    why = "this build of pycanha-core has no Vulkan backend";
    return nullptr;
}

}  // namespace pycanha::solvers::detail
