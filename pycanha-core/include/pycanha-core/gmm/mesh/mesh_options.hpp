#pragma once

namespace pycanha::gmm {

struct MeshOptions {
    double deviation_tolerance = 1e-3;

    bool operator==(const MeshOptions&) const = default;
};

}  // namespace pycanha::gmm
