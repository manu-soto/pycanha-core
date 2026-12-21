#pragma once

#include "pycanha-core/conduction/options.hpp"

namespace pycanha {
class ThermalModel;
}  // namespace pycanha

namespace pycanha::conduction {

/**
 * @brief Populates a model's tmm from its gmm: nodes and conductive couplings.
 *
 * Every item builds its own network part from its definition alone (see
 * build_network_part): exact thermal capacities from the face pairs' exact
 * areas, the parametric in-plane conductances and the through-thickness ones.
 * No triangulation is made for an item that is not cut. The parts are then
 * merged and written with the bulk calls (commit_network_parts).
 *
 * Every active face that carries a node number contributes its capacitance
 * and its centroid to that node. A face is active when its side takes part in
 * either physics, so a radiative-only side gets its nodes too; a side that
 * takes part in neither contributes nothing, even when the other side of the
 * same face pair carries the same node number.
 *
 * Every pair of adjacent face pairs on a conductively active side contributes
 * an in-plane conductor, and face pairs whose two sides carry different node
 * numbers get what the mesh's gmm::ThroughThickness asks for through the
 * thickness: by default a conductor when both sides conduct, with Bulk also
 * when a side only radiates, with Effective a conductor and a radiative
 * conductor of their own, with None nothing. A node fed by radiative-only
 * faces therefore exists, with capacitance, but with no conductor attached
 * unless its shell asks for one through the thickness.
 *
 * What the gmm holds beside its scene joins the network the same way, each
 * as one network part more (model_parts): its nodes without geometry, the
 * volume nodes and conductors of its lumped solids, and the conductors of its
 * fused edge interfaces between two items. Its temperature tables are given
 * to the tmm's parameters that do not hold them.
 *
 * An item inside a boolean-cut group gets its nodes too: each face pair's
 * capacity and through-thickness conductance are scaled by the fraction of its
 * area that survives the cut, read off the cut triangulation, and the in-plane
 * conductors touching a cut face pair are taken over what the cut keeps
 * (options.cut_face_pair_links chooses the form) and reported. The node area
 * `a` is not set: it is the triangulated area, see assign_node_areas. Thermal
 * data are left untouched,
 * and so are the radiative couplings but for the Effective ones, which are
 * added to them, the parameters but for the tables the gmm gives, and the
 * formulas but for those of origin conduction_builder.
 *
 * A bulk material that names a conductivity or a specific-heat table makes
 * the conductances and capacities it feeds follow the temperatures
 * (options.bulk_tables): they are written with their
 * values at options.initial_temperature and as formulas of origin
 * conduction_builder, which replace every formula of that origin and which
 * every solve applies. A conductance or capacity that gathers several
 * materials sums them: G = G_const + sum of G0 * k(T), C = C_const + sum of
 * mass * cp(T_node).
 *
 * The whole node and coupling set is assembled, and the tables checked,
 * before anything is written, so a throwing build leaves the tmm untouched.
 *
 * @throws std::invalid_argument if the tmm already holds nodes or conductive
 *         couplings, if a node without geometry or a volume node of a lumped
 *         solid has a number another node has, or for a table that cannot be
 *         followed (see commit_network_parts). There is no merge semantics
 *         and no provenance tracking.
 */
[[nodiscard]] TmmBuildReport build_tmm_from_gmm(
    ThermalModel& model, const TmmBuildOptions& options = {});

}  // namespace pycanha::conduction
