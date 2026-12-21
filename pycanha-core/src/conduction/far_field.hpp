#pragma once

namespace pycanha::conduction::detail {

// Conductance, per unit conductivity-thickness, from one straight edge of an
// annular sector -- radii beta * R and R, angle `angle` -- to the sector, by
// ESATAN-TMS's far-field method: the heat enters at the outer corner of the
// opposite edge and the conductance is that heat over the rise of the
// area-averaged temperature above the edge. The closed form the in-plane
// links of a disc and a cone use (links.cpp).
[[nodiscard]] double sector_edge_conductance(double beta, double angle);

}  // namespace pycanha::conduction::detail
