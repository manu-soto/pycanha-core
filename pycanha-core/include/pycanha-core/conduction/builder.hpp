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
 * data are left untouched, and so are the radiative couplings but for the
 * Effective ones, the parameters but for the tables the gmm gives, and the
 * formulas but for those of origin conduction_builder.
 *
 * A bulk material that names a conductivity or a specific-heat table makes
 * the conductances and capacities it feeds follow the temperatures
 * (options.bulk_tables): they are written with their
 * values at options.initial_temperature and as formulas of origin
 * conduction_builder, which replace every formula of that origin and which
 * every solve applies. The tables the gmm holds become tables of the builder
 * in the thermal model's parameters: one of the user or a file with the same
 * name stays, and one of an earlier build takes the geometry's data as they
 * are now. A conductance or capacity that gathers several
 * materials sums them: G = G_const + sum of G0 * k(T), C = C_const + sum of
 * mass * cp(T_node).
 *
 * The whole node and coupling set is assembled, and every check runs, before
 * anything is written, so a build that is refused leaves the tmm untouched.
 * One that runs out of memory while it writes may leave it partly written.
 *
 * Into an empty tmm the network is written as it is. A tmm that already
 * holds nodes or conductive couplings (a model built before and then
 * remeshed, a network read from a file, nodes the user added) is rebuilt:
 * - the nodes, conductive couplings and formulas the builder made before and
 *   no longer makes go, and the new ones come in;
 * - everything of the user, of a file or of another generator stays: nodes,
 *   values, couplings, formulas, radiative couplings between nodes that
 *   stay;
 * - a node the builder makes again keeps its type and its temperature; its
 *   capacity and position, and the conductive couplings the builder makes
 *   again, take the builder's values unless the user or a file gave them,
 *   in which case options.existing.values decides;
 * - the radiative conductors (the Effective ones) are treated in the same
 *   way, except that one the builder no longer makes between nodes that stay
 *   keeps its place in the radiative couplings, with the value 0;
 * - a coupling or formula of the user or a file that uses a node or a
 *   coupling the builder no longer makes, and a node number the user or a
 *   file also made, make the build throw, unless options.existing says
 *   otherwise.
 *
 * When the tmm already holds every node and coupling the builder makes, and
 * none of the builder's that it no longer makes (another size, thickness or
 * material on the same mesh), only values are written, in place: a solver
 * initialised before solves again without initialize(). Otherwise the
 * structure of the conductive couplings (and of the nodes when they change)
 * is new, and it needs initialize() again. Solver::is_initialized() tells
 * which.
 *
 * A formula of the user or a file on something the builder writes stays, and
 * its target holds the builder's value until the formulas run again: at the
 * start of the next solve, or at Formulas::apply_formulas().
 *
 * A radiative::RadiativeRetracer reads the geometry when it is made. After a
 * change of shape, position or optical properties, make a new one.
 *
 * @throws std::invalid_argument when a rebuild is refused (see
 *         ExistingDataOptions), if a node without geometry or a volume node
 *         of a lumped solid has a number another node of the gmm has, or for
 *         a table that cannot be followed (see commit_network_parts).
 */
[[nodiscard]] TmmBuildReport build_tmm_from_gmm(
    ThermalModel& model, const TmmBuildOptions& options = {});

}  // namespace pycanha::conduction
