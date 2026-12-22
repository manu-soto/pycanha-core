#pragma once

#include <string>

#include "pycanha-core/conduction/options.hpp"
#include "pycanha-core/gmm/mesh/thermal_mesh.hpp"

namespace pycanha {
class ThermalMathematicalModel;
}  // namespace pycanha

namespace pycanha::conduction::detail {

// Whether a diagnostic describes expected behaviour rather than something the
// build had to drop or assume.
[[nodiscard]] bool is_benign(DiagnosticCode code) noexcept;

// Records a diagnostic in the report; logging happens once the parts are
// committed, in part order, so a parallel build logs deterministically.
void report_diagnostic(TmmBuildReport& report, DiagnosticCode code,
                       std::string geometry_name, std::string message);

void log_diagnostic(const BuildDiagnostic& diagnostic);

// The builder writes into an empty tmm only: there is no merge semantics.
void require_empty_tmm(const ThermalMathematicalModel& tmm);

// Conductivity-thickness product of one side: the only material quantity an
// in-plane conductance depends on. Zero means "this sheet does not conduct".
// The thickness alone for a sheet whose conductivity follows a table: its
// links are then per unit conductivity, and the build multiplies them by the
// table.
[[nodiscard]] double side_conductance_thickness(
    const gmm::ThermalMesh& thermal_mesh, unsigned side,
    const TmmBuildOptions& options);

}  // namespace pycanha::conduction::detail
