#pragma once

#include <cstdint>

namespace pycanha::radiative {

// How each ray's emission point and direction are drawn (vf, exchange and
// solar kernels; the bounces after the first interaction stay pseudo-random).
enum class Sampler : std::uint8_t {
    // Pseudo-random (PCG) — the default, the stream every golden value pins.
    Random,
    // Randomised quasi-Monte Carlo: the face point and the direction come from
    // a 4-D Sobol' sequence (Joe & Kuo direction numbers) indexed by the ray
    // index, Owen-scrambled per face, dimension and seed (hash-based nested
    // uniform scrambling). Unbiased; still deterministic and invariant under
    // chunking, and batches with different seeds are independent
    // randomisations. Converges faster than Random on exchange integrals.
    Sobol,
};

// Where the solar kernel's rays start (accumulate_solar only).
enum class SolarSource : std::uint8_t {
    // rays_per_face sample points on EVERY emitting face, each with a shadow
    // ray toward the sun — the default, the stream every golden value pins.
    // A face gets the same rays whatever its size or its share of the sun.
    FaceSamples,
    // rays_per_face rays IN TOTAL start on a plane square to the sun that
    // covers the scene's non-celestial parts and travel along the sun
    // direction; each carries the irradiance of its share of the plane's
    // area (its projected area, so the cosine is implicit) to the first face
    // it meets and on through the reflections. Rays go only where the sun
    // reaches: a face receives rays in proportion to its sunlit projected
    // area, and the shadowed or back-facing faces cost nothing.
    SunPlane,
    // The same plane cut into square cells of equal size, at least
    // rays_per_face of them (the sides are rounded up to whole cells, so the
    // batch traces cols x rows rays, which the result's ray count reports),
    // and one ray per cell, at a point drawn for that cell (stratified
    // sampling; the same rays for the same seed). The sun reaches every part
    // of the plane with exactly one ray per cell, so only the cells that an
    // edge of the lit area crosses carry error. The points are not the cell
    // centres: a grid of centres aliases with edges that run along its rows,
    // which measured several percent on single faces of a spacecraft model
    // and did not shrink with more cells. The sampler does not apply to it;
    // the Sobol' SunPlane converges as fast.
    SunGrid,
};

// What the solar kernel does with the light a surface reflects diffusely.
enum class SolarDiffuse : std::uint8_t {
    // Follows it ray by ray through every later reflection — the default,
    // the stream every golden value pins.
    Trace,
    // Does not follow it: the power each face reflects diffusely is added up
    // per face (SolarResult::diffuse) and the path's diffuse share stops
    // there. The specular and transmitted shares go on, each surface they
    // meet absorbing its share and tallying its diffuse share in turn, along
    // one ray (a draw chooses the way only where more than one is open). A
    // surface that absorbs nothing in the band keeps its diffuse share on the
    // path as well (an exchange result holds no row for it). total then
    // holds the direct light and what arrives along those paths; the diffuse
    // light's share of every face comes from a solar-band exchange result
    // (absorb_diffuse_sources, gebhart.hpp), traced once for any number of
    // suns. Its one assumption is that a face sends what it reflects
    // diffusely out from its whole area evenly, as its diffuse emission
    // leaves it; on a face partly in shade that differs from the traced
    // result, more the larger the face. Vulkan only.
    Tally,
};

// Monte-Carlo trace control: a fixed ray count plus a seed make every run
// deterministic and reproducible. Accuracy-targeted convergence is
// intentionally NOT a C++ concept — the accumulate_* calls are
// batch-additive, so callers re-invoke until the reported statistics
// satisfy them.
struct TraceSettings {
    // Rays per emitting face, per accumulate() call.
    std::uint64_t rays_per_face = 10'000;
    // Deterministic seed; batches use seed + batch_index.
    std::uint32_t seed = 0;
    // MCRT ray-kill energy cutoff (exchange kernels).
    float energy_threshold = 1e-4F;
    // Hard safety bound on the bounce loop. Russian roulette below
    // energy_threshold already ends every path whose surfaces absorb
    // anything, so the bound must not be reached before it does: the energy a
    // ray still carries at the bound is dropped (a closed enclosure of
    // emittance 0.05 keeps 0.95^64 = 3.7 % of it after 64 bounces). Only an
    // enclosure that absorbs nothing needs the bound.
    std::uint32_t max_bounces = 10'000;
    // Emit along the face normal instead of the cosine-weighted hemisphere
    // (the legacy `_Nodes` debugging mode; vf/exchange kernels only).
    bool normal_emission = false;
    // Emission sampling (see Sampler).
    Sampler sampler = Sampler::Random;
    // Solar ray origin (see SolarSource); the other kernels ignore it.
    SolarSource solar_source = SolarSource::FaceSamples;
    // Solar kernel: diffuse reflections followed or tallied (see
    // SolarDiffuse); the other kernels ignore it.
    SolarDiffuse solar_diffuse = SolarDiffuse::Trace;
    // Rays leave a surface by the offset of Waechter & Binder 2019, a fixed
    // number of float ULPs of each coordinate (15 to 30 um near 1 m), instead
    // of the default push of 16 float steps of the largest coordinate of the
    // point and its triangle (about 2 um near 1 m). Both follow the precision
    // of the point, not the size of the scene.
    bool robust_offset = false;
};

// Accumulator buffer layout. Kernels are identical in both layouts and cells
// accumulate as integers (integer adds are associative, unlike float adds),
// so Dense and Tiled results are bit-identical for the same seed.
enum class AccumLayout : std::uint8_t {
    Dense,  // one Nf x Nf buffer — the small-model fast path
    Tiled,  // tile_rows x Nf blocks streamed + CPU-sparsified — the big path
};

// How the two independent Monte-Carlo estimates of a face pair are combined
// into the single reciprocity-consistent value that gets stored.
enum class TriangulationMode : std::uint8_t {
    // Keep the forward estimate as traced. Nothing is combined, so the
    // stored triangle is still two independent noisy numbers per pair — the
    // mode to reach for when bisecting a suspected assembly bug.
    None,
    // Weight each direction by how densely it was sampled:
    //   X_i = 1/2 (1 + sign(Y) |Y|^n),  Y = (v - u) / (v + u)
    // with u = A_i/N_i and v = A_j/N_j, the two estimator variances up to a
    // factor that cancels. n = 1 makes this exactly inverse-variance
    // (minimum-variance) weighting; the default n = 0.4 is the more
    // aggressive, empirically tuned rule the reference implementation uses.
    //
    // The SAME proxy applies to the exchange kernel even though that kernel
    // deposits energy rather than unit hits: its per-cell variance carries a
    // further factor eps_i eps_j, which appears in both directions and
    // therefore cancels out of the weight along with everything else.
    RayDensity,
    // Impose reciprocity AND row closure together instead of one after the
    // other. RayDensity blends each pair independently, which leaves rows no
    // longer summing to the energy they emitted; renormalising afterwards
    // then partly undoes the reciprocity. This mode solves for the matrix
    // closest to the raw estimate in the inverse-variance metric among those
    // that close every row exactly, which is a sparse symmetric system of
    // one equation per face.
    //
    // It ignores `exponent`: the combination it starts from has to be the
    // unconstrained minimum-variance one (n = 1) or the result is not the
    // least-squares solution of anything.
    ConstrainedLeastSquares,
};

struct TriangulationConfig {
    TriangulationMode mode = TriangulationMode::RayDensity;
    // Must be > 0. 1.0 reduces the weight to inverse-variance weighting,
    // which measured marginally better than 0.4 on the exchange path (where
    // the ray-density proxy is exact rather than empirical) — 0.4 is kept as
    // the single default for both paths so that a default-constructed config
    // never means two different things.
    double exponent = 0.4;
    // Also keep the raw, untriangulated matrix (both triangles) alongside
    // the combined upper triangle. Off at every model size: it doubles the
    // result memory and exists only for someone debugging a model.
    bool keep_full_matrix = false;
    // RayDensity only: what N_i the weight's u = A_i/N_i reads. false: the
    // rays face i actually emitted, the minimum-variance weight for the
    // allocation that was traced. true: the mean over the emitting faces, so
    // the weight follows the areas alone, as a uniform trace sets it.
    //
    // The combined value's expectation is the weighted mean of the two
    // directions' expectations. Where those differ (faces that touch or
    // overlap, a ray origin offset that leaks), actual-count weights move it
    // whenever the rays are allocated other than uniformly (more rays to
    // some faces, fewer to others) and the result then depends on the
    // allocation. With area weights an uneven allocation changes only the
    // noise. On a uniform trace both settings give the same weights, bit for
    // bit. ConstrainedLeastSquares ignores it.
    bool area_weights = false;
};

// Removal of the weakest face couplings, to shrink the radiative network a
// solver has to carry. It trades accuracy for size: every removed coupling is
// heat that two faces no longer exchange, so it is off unless a fraction is
// set, and with the fraction at 0 the result is bit-identical to a build
// without it.
//
// Each face ranks its couplings by magnitude and gives them up from the
// smallest, against a budget of `fraction` times their sum. The space,
// inactive and lost columns are never counted or removed. Ties are broken by
// the partner's face index, and every face decides on the values as they
// were before anything was removed, so the outcome does not depend on the
// order the faces are visited in. Where the ranking happens is `stage`:
//
//  - BeforeCombining (the default) ranks each face's OWN estimates, one row
//    of the traced matrix, before the two estimates of a pair are combined:
//    the face's couplings to the other faces and to itself (energy it
//    reabsorbs after reflections). An estimate a face gives up counts as 0
//    in the combination that follows, so a pair only one face gave up is
//    lowered to what the other face's estimate contributes, and a pair both
//    gave up is removed. Nothing is redistributed: the removed exchange
//    simply leaves the matrix, and a face's stored total falls by it.
//    `pair_rule` and `remainder` do not apply.
//
//    Measured against ESATAN-TMS's ray total cut-off, with RayDensity at
//    its default exponent, on a closed and an open enclosure (cut-offs from
//    1e-6 to 1e-1, two seeds and two ray counts, equal and unequal ray
//    counts at equal ray density, a node made of two faces): this stage
//    gives the same pairs removed and lowered, and the same lowered values,
//    with AtMost. It is the measured behaviour that a face's sum leaves
//    space out and space is never given up, that the face's self estimate
//    counts in its sum and can be given up, that faces are ranked one by
//    one even when a node spans several of them, and that the combination
//    after the cut weighs the two estimates by ray density as RayDensity
//    does. A pair at the very edge of a face's budget goes one way or the
//    other with the rays, in either program. Not measured: the share of
//    inactive faces in the sum (no face saw one) and ConstrainedLeastSquares,
//    which has no counterpart there.
//  - AfterCombining ranks the combined, symmetric couplings between
//    different faces (the diagonal is not ranked), with `pair_rule` deciding
//    which faces' marks remove a coupling and `remainder` where its value is
//    booked; every face's total is then unchanged.
//
// An accumulator ranks the rows it holds, which are faces, through
// AccumConfig, as ESATAN-TMS does whatever the nodes. cut_couplings()
// (cutoff.hpp, always AfterCombining) ranks the couplings of any matrix, a
// node matrix included: on nodes of several faces that removes whole node
// couplings, which ESATAN-TMS does not do. RadiativeRetracer works that way.
//
// Energy: either stage removes a coupling for both faces at once, or lowers
// it for both, so the network that remains is still reciprocal and conserves
// energy. TraceStats reports what was removed. The raw matrix of
// TriangulationConfig::keep_full_matrix is never cut. With
// ConstrainedLeastSquares the projection closes the rows on what is left of
// the estimates, which moves part of the removed exchange onto the kept
// couplings. For view factors the geometric kernel scores inactive faces at
// their own columns, so couplings to them are ranked like any other.
enum class CutoffStage : std::uint8_t {
    BeforeCombining,
    AfterCombining,
};

enum class CutoffLimit : std::uint8_t {
    // Mark while the running total of marked magnitudes stays within the
    // budget; the coupling that would cross it is kept.
    AtMost,
    // Mark until the running total reaches the budget, the coupling that
    // crosses it included. With any fraction above 0 this always removes at
    // least each face's smallest coupling.
    AtLeast,
};

// AfterCombining only.
enum class CutoffPairRule : std::uint8_t {
    // A coupling goes when either of its two faces marked it. A face can then
    // lose more than its own budget, through couplings its partners marked.
    EitherFace,
    // A coupling goes only when both faces marked it; no face ever loses more
    // than its budget.
    BothFaces,
};

// AfterCombining only.
enum class CutoffRemainder : std::uint8_t {
    // Book the removed value in the lost column of both faces: the network
    // simply no longer carries it.
    Lost,
    // Book it in the space column of both faces instead, so what the two
    // faces no longer exchange with each other they exchange with space.
    Space,
};

struct CouplingCutoff {
    // Share of each face's coupling sum that may be removed, in [0, 1).
    // 0 turns the cut-off off.
    double fraction = 0.0;
    CutoffLimit limit = CutoffLimit::AtMost;
    CutoffPairRule pair_rule = CutoffPairRule::EitherFace;
    CutoffRemainder remainder = CutoffRemainder::Lost;
    CutoffStage stage = CutoffStage::BeforeCombining;
};

struct AccumConfig {
    AccumLayout layout = AccumLayout::Dense;
    // Tiled only; 0 = invalid, must be set (the Python policy derives it).
    std::uint32_t tile_rows = 0;
    // Entries with |value| <= threshold are dropped from the result CSR;
    // row sums and every other statistic are computed BEFORE thresholding,
    // so closure/conservation accounting stays exact. 0 keeps any nonzero.
    //
    // Both matrices compare on the INTENSIVE value: max(F_ij, F_ji) is the
    // stored G_ij over the smaller face area, max(B_ij, B_ji) the stored
    // H_ij over the smaller A*eps. A pair is therefore dropped only when
    // both directions are negligible. That comparison happens AFTER the two
    // directions are combined: dropping them independently first would leave
    // a surviving entry combined against a zero, which re-breaks the
    // reciprocity just imposed and biases the survivor low.
    double sparse_threshold = 0.0;
    // Applies to the VF and the exchange accumulator alike.
    TriangulationConfig triangulation;
    // Applies to the VF and the exchange accumulator alike. Off by default.
    // NodeExchangeAccumulator refuses it: it holds no face rows to rank.
    CouplingCutoff cutoff{};
};

// Escape-direction tally of an exchange accumulator. Besides adding the
// energy a path carries out of the scene to its row's space column, the trace
// bins it by the direction it leaves in (scene frame) on a DirectionGrid
// (direction_grid.hpp): per emitting row, the share of its emission that
// leaves through each cell of the sphere. By reciprocity that is what the row
// absorbs from a distant source in those directions, so the loads of a planet
// or of any other far-away radiance are a sum over the cells for any number
// of positions, without tracing again (ExchangeResult::escape, which also
// says how to fold it and how accurate the fold is; NodeExchangeResult::escape
// in node rows).
//
// Memory (estimate_memory and estimate_node_memory count it): rows x
// resolution^2 u64 cells on the device (rows = the accumulator's rows in the
// Dense layout, tile_rows in the Tiled one), the same in host-visible memory
// only while they are read back, and in the Tiled layout a dense host row for
// each row something escapes from. Refused: a resolution above
// DirectionGrid::max_resolution, a buffer beyond a 32-bit cell index or the
// device's storage-buffer range (use Tiled or a coarser grid), a scene with a
// planet part, normal_emission traces, and the Metal backend, which does not
// trace it yet.
struct EscapeTallyConfig {
    // Cells per side of the grid: resolution^2 cells of solid angle
    // 4 pi / resolution^2 each (resolution 64: 4096 cells of about 3.2
    // degrees). 0, the default, traces no tally: the exchange kernel then
    // runs without it, at the cost it had before the tally existed. At most
    // DirectionGrid::max_resolution.
    std::uint32_t resolution = 0;
};

}  // namespace pycanha::radiative
