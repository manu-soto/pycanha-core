#pragma once

#include <cstddef>

namespace pycanha::conduction::detail {

// Conductance, per unit conductivity-thickness, from one straight edge of an
// annular sector -- radii beta * R and R, angle `angle` -- to the sector, by
// ESATAN-TMS's far-field method: the heat enters at the outer corner of the
// opposite edge and the conductance is that heat over the rise of the
// area-averaged temperature above the edge. The closed form the in-plane
// links of a disc and a cone use (links.cpp).
[[nodiscard]] double sector_edge_conductance(double beta, double angle);

// The same method on the arcs of an annular sector of angle `span` and radii
// beta * R and R: the conductance, per unit conductivity-thickness, from the
// sector's mean temperature to its outer arc with the heat entering through
// the inner arc (or at the centre when beta is zero), or to its inner arc
// with the heat entering through the outer one (beta > 0). The temperature
// is linear in ln(r), so the closed form is span / (the arc's potential
// minus the area-mean potential), the reference of the in-plane links along
// a disc's radius.
//
// With divisions > 0 the field is instead solved with linear triangles on a
// polar mesh of the sector, `divisions` cells along the radius and around
// it, and the mean taken over that field: ESATAN-TMS's discretisation of the
// same problem for the cells of a lumped solid cylinder, which it solves
// with 12.
[[nodiscard]] double sector_arc_conductance(double span, double beta,
                                            bool to_outer,
                                            std::size_t divisions = 0U);

}  // namespace pycanha::conduction::detail
