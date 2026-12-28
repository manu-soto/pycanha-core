#pragma once

#include <cstdint>

#include "pycanha-core/tmm/thermalnetwork.hpp"

namespace pycanha {

/// The counters of what solvers and compiled formulas are built on, as
/// ThermalMathematicalModel::status() gives them.
///
/// A counter grows when its part changes and never goes back. New values (of
/// couplings, capacities, temperatures, loads or parameters) move none. Two
/// equal statuses of one model therefore mean that everything built on the
/// first still holds. A solver makes that comparison itself, with the
/// status of its own initialize(): see Solver::is_initialized().
struct ModelStatus {
    /// The nodes and the stored couplings of each kind.
    StructureVersions structure;
    /// The formulas added, removed or moved, see
    /// Formulas::structure_version().
    std::uint64_t formulas = 0;
    /// The parameters and tables added, removed or resized, see
    /// Parameters::get_structure_version().
    std::uint64_t parameters = 0;

    [[nodiscard]] bool operator==(const ModelStatus&) const = default;
};

}  // namespace pycanha
