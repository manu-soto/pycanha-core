// Solar kernel: direct + reflected absorbed solar energy per face.
// The source is a parallel sun along sun_direction() (unit, sun -> scene); the
// host sets FLAG_SOLAR_BAND so every material lookup uses the solar triplet.
// Each thread samples one point on its face, casts a shadow ray toward the
// sun (any hit — including a planet part — means occluded/eclipsed; the
// stretch next to the face that its origin offset skips is checked by a
// second, short ray traced back toward the face), scores
// the absorbed direct energy, then follows the reflected/transmitted path
// with the shared bounce physics, scoring absorption into total[] at every
// hit.
//
// E0 = cos(theta) * face_area: every face traces the same rays_per_face
// regardless of its size, so a sample of face i represents area_i / rays
// square meters of collector. A ray's deposits are therefore its WATT
// content (per unit irradiance): a cell receives energy from MANY faces'
// rays and reads back directly as absorbed power,
// watts_j = irradiance * cell_j / (fp_scale * rays).
//
// Outputs are per-face vectors (direct absorbed, total absorbed incl.
// reflections); there is no row/matrix concept and no exact-conservation
// bucket accounting — energy that escapes or dies is simply not absorbed.
//
// Built with PYCANHA_SOLAR_TALLY (SolarDiffuse::Tally), the kernel does not
// follow what a surface reflects diffusely: that power goes to a third
// per-face vector, and only the specular and transmitted light goes on.

import common;

// FpBuffer is a u64 cell on SPIR-V and a lo/hi u32 pair on Metal (same bytes);
// deposits go through fp_add, never a raw InterlockedAdd here.
[[vk::binding(9, 0)]] FpBuffer direct_acc;
[[vk::binding(10, 0)]] FpBuffer total_acc;
[[vk::binding(11, 0)]] StructuredBuffer<float> face_areas;

// Post-interaction survival: Russian roulette below the threshold (1 draw
// when triggered). Returns false when the ray dies.
bool roulette(inout float energy, inout Rng rng) {
    if (energy <= 0.0) {
        return false;
    }
    if (energy < pc.energy_threshold) {
        float u_rr = rng_next(rng);
        if (u_rr * pc.energy_threshold >= energy) {
            return false;
        }
        energy = pc.energy_threshold;
    }
    return true;
}

// Event selection among the non-absorbed part (1 draw + 2 when diffuse):
// updates the outgoing direction and `from`, which comes in on the side the
// light arrived at and goes out on the side the ray leaves by.
void scatter(inout Departure from, inout float3 dir, float s, float t, float d,
             inout Rng rng) {
    float u_event = rng_next(rng) * (s + t + d);
    if (u_event < s) {
        dir = normalize(reflect(dir, from.normal));
    } else if (u_event < s + t) {
        // Thin-surface transmission: leave from the far side.
        from.normal = -from.normal;
    } else {
        dir = cosine_hemisphere(from.normal, rng);
    }
}

// The first interaction, on the sunlit face itself. In QMC mode a diffuse
// reflection takes its direction from Sobol' dimensions 2-3 of the ray, which
// the sun's fixed direction leaves unused (the face point uses 0-1), so the
// first reflected rays of a face are as evenly spread as its points; the
// event draw and every later bounce stay on the PCG stream. Face samples
// only: a sun-plane ray keeps scatter() for its first interaction.
void scatter_first(inout Departure from, inout float3 dir, float s, float t,
                   float d, inout Rng rng, uint face, uint ray_index) {
    if (!qmc_mode()) {
        scatter(from, dir, s, t, d, rng);
        return;
    }
    float u_event = rng_next(rng) * (s + t + d);
    if (u_event < s) {
        dir = normalize(reflect(dir, from.normal));
    } else if (u_event < s + t) {
        // Thin-surface transmission: leave from the far side.
        from.normal = -from.normal;
    } else {
        dir = cosine_hemisphere_from(from.normal,
                                     qmc_sample(face, ray_index, 2u),
                                     qmc_sample(face, ray_index, 3u));
    }
}

// The reflected / transmitted path after the first interaction, shared by
// both ray sources: absorption scored into total[] at every hit.
void follow_reflections(Departure from, float3 dir, float energy,
                        inout Rng rng) {
    float push = RAY_PUSH_STEPS;
    for (uint bounce = 0u; bounce < pc.max_bounces;) {
        Hit hit = trace_ray(pushed_origin(from, push), dir);
        if (must_push_farther(from, hit, push)) {
            continue;  // the same ray again, not a bounce
        }
        ++bounce;
        if (hit.miss) {
            return;  // escaped to space
        }
        // One load per bounce: both tests and the optical lookup share it.
        uint record = face_record[hit.face];
        if ((record & FACE_FLAG_PLANET) != 0u) {
            return;  // the planet absorbs everything, nothing to score
        }
        if ((record & FACE_FLAG_ACTIVE) == 0u) {
            return;
        }
        float a;
        float s;
        float t;
        band_properties_of(record, a, s, t);
        float d = max(1.0 - a - s - t, 0.0);

        fp_add(total_acc, hit.face, energy * a);
        energy *= (1.0 - a);
        if (!roulette(energy, rng)) {
            return;
        }
        from = leave(hit, hit.normal);
        scatter(from, dir, s, t, d, rng);
    }
}

#if defined(PYCANHA_SOLAR_TALLY)
// SolarDiffuse::Tally, built into pipelines of its own so that a traced run
// keeps the kernel without it. Binding 12, past the ones the kernels share.
[[vk::binding(12, 0)]] FpBuffer diffuse_acc;

// One interaction of a tallied path, at `face`, after the caller has scored
// the absorbed share of `energy` (the energy that arrived): the rest is split
// as the traced kernel's event draw splits it on average (shares s, t, d of
// s + t + d). The diffuse share is added to the face's diffuse cell and not
// followed. The specular and transmitted shares go on as one ray with their
// sum. A face that absorbs nothing in the band (a = 0) has no row in an
// exchange result to spread its diffuse light with, so there the diffuse
// share goes on with the path too, in a cosine-weighted direction. A draw
// picks the way only where more than one is open: a path through mirrors or
// through clear sheets alone is followed without any. Russian roulette as in
// the traced kernel. False when nothing goes on.
bool tally_interaction(inout Departure from, inout float3 dir,
                       inout float energy, uint face, float a, float s,
                       float t, float d, inout Rng rng) {
    float rest = energy * (1.0 - a);
    float shares = s + t + d;
    if (!(rest > 0.0) || !(shares > 0.0)) {
        return false;
    }
    float kept = d;  // the diffuse share that goes on with the path
    if (a > 0.0) {
        kept = 0.0;
        if (d > 0.0) {
            fp_add(diffuse_acc, face, rest * (d / shares));
        }
    }
    float onward = s + t + kept;
    if (!(onward > 0.0)) {
        return false;
    }
    energy = rest * (onward / shares);
    if (!roulette(energy, rng)) {
        return false;
    }
    // Written out so that the draw is taken only where two or more ways are
    // open (no short-circuit is assumed of the shader's || and &&).
    uint ways = 0u;
    if (s > 0.0) {
        ways += 1u;
    }
    if (t > 0.0) {
        ways += 1u;
    }
    if (kept > 0.0) {
        ways += 1u;
    }
    // Where in [0, onward) the path goes: s, then t, then kept. With one way
    // open, 0 lands in it (the shares before it are zero).
    float pick = 0.0;
    if (ways > 1u) {
        pick = rng_next(rng) * onward;
    }
    if (pick < s) {
        dir = normalize(reflect(dir, from.normal));
    } else if (pick < s + t) {
        // Thin-surface transmission: leave from the far side.
        from.normal = -from.normal;
    } else {
        dir = cosine_hemisphere(from.normal, rng);
    }
    return true;
}

// The specular / transmitted path of a tallied ray: absorption scored into
// total[] and the diffuse share into diffuse[] at every hit.
void follow_specular(Departure from, float3 dir, float energy,
                     inout Rng rng) {
    float push = RAY_PUSH_STEPS;
    for (uint bounce = 0u; bounce < pc.max_bounces;) {
        Hit hit = trace_ray(pushed_origin(from, push), dir);
        if (must_push_farther(from, hit, push)) {
            continue;  // the same ray again, not a bounce
        }
        ++bounce;
        if (hit.miss) {
            return;  // escaped to space
        }
        uint record = face_record[hit.face];
        if ((record & FACE_FLAG_PLANET) != 0u ||
            (record & FACE_FLAG_ACTIVE) == 0u) {
            return;
        }
        float a;
        float s;
        float t;
        band_properties_of(record, a, s, t);
        float d = max(1.0 - a - s - t, 0.0);
        fp_add(total_acc, hit.face, energy * a);
        from = leave(hit, hit.normal);
        if (!tally_interaction(from, dir, energy, hit.face, a, s, t, d, rng)) {
            return;
        }
    }
}
#endif

// What follows the absorbed share of the first interaction (both ray
// sources): the traced kernel draws the event and follows every reflection;
// the tallied one splits the rest as tally_interaction does.
// `from` is the point on the side the light arrived at.
void continue_from_first(Departure from, float3 dir, float e0, float a,
                         float s, float t, float d, uint face,
                         inout Rng rng) {
#if defined(PYCANHA_SOLAR_TALLY)
    float energy = e0;
    if (tally_interaction(from, dir, energy, face, a, s, t, d, rng)) {
        follow_specular(from, dir, energy, rng);
    }
#else
    float energy = e0 * (1.0 - a);
    if (!roulette(energy, rng)) {
        return;
    }
    scatter(from, dir, s, t, d, rng);
    follow_reflections(from, dir, energy, rng);
#endif
}

// Stream id of the sun-plane rays (rng_init / qmc_sample take a face; no face
// owns these rays, and no real face id reaches 2^32 - 1).
static const uint SUN_PLANE_STREAM = 0xFFFFFFFFu;

// SolarSource::SunPlane: the ray starts at a point of the source rectangle
// (corner plane_o, sides plane_len1 / plane_len2 along onb(sun direction))
// and travels along the sun direction. It stands for plane_area of collector
// (the rectangle's area; the host divides by the batch's total rays), so the
// first face it meets absorbs alpha * plane_area — that face's sunlit
// projected area, sampled in proportion — and the rest goes on as in csMain.
// SolarSource::SunGrid (FLAG_SUN_GRID): the host made both sides whole cells
// of the grid, pc.sun_grid_cols cells along the first, and ray k starts in
// cell (k mod cols, k div cols) at a point drawn for that cell from its own
// stream (stratified sampling: two draws, as the pseudo-random plane takes).
// Not at the cell centres: a grid of centres aliases with every edge that
// runs along its rows, and that error does not shrink with more cells.
void trace_from_sun_plane(uint ray_index) {
    float3 sun_dir = sun_direction();
    Rng rng = rng_init(SUN_PLANE_STREAM, ray_index, pc.batch_seed);
    float along1;
    float along2;
    if ((pc.flags & FLAG_SUN_GRID) != 0u) {
        uint cols = pc.sun_grid_cols;
        uint row = ray_index / cols;
        uint col = ray_index - (row * cols);
        float cell = pc.plane_len1 / float(cols);
        float u = rng_next(rng);
        float v = rng_next(rng);
        along1 = (float(col) + u) * cell;
        along2 = (float(row) + v) * cell;
    } else if (qmc_mode()) {
        along1 = qmc_sample(SUN_PLANE_STREAM, ray_index, 0u) * pc.plane_len1;
        along2 = qmc_sample(SUN_PLANE_STREAM, ray_index, 1u) * pc.plane_len2;
    } else {
        float u = rng_next(rng);
        float v = rng_next(rng);
        along1 = u * pc.plane_len1;
        along2 = v * pc.plane_len2;
    }
    float3 e1;
    float3 e2;
    onb(sun_dir, e1, e2);
    float3 origin = float3(pc.plane_ox, pc.plane_oy, pc.plane_oz) +
                    along1 * e1 + along2 * e2;
    // A planet lies upstream of the plane, not between it and the parts: the
    // sun is eclipsed for this ray when the way back toward it meets one.
    if ((pc.flags & FLAG_SCENE_HAS_PLANET) != 0u &&
        occluded(origin, -sun_dir)) {
        return;
    }
    Hit hit = trace_ray(origin, sun_dir);
    if (hit.miss) {
        return;  // passes beside every part
    }
    uint record = face_record[hit.face];
    if ((record & FACE_FLAG_PLANET) != 0u ||
        (record & FACE_FLAG_ACTIVE) == 0u) {
        return;  // as a shadow ray meeting them in csMain: nothing scored
    }
    float a;
    float s;
    float t;
    band_properties_of(record, a, s, t);
    float d = max(1.0 - a - s - t, 0.0);

    float e0 = pc.plane_area;
    fp_add(direct_acc, hit.face, e0 * a);
    fp_add(total_acc, hit.face, e0 * a);

    continue_from_first(leave(hit, hit.normal), sun_dir, e0, a, s, t, d,
                        hit.face, rng);
}

// Longest lift of a face sample's shadow-ray origin along its shadow line, in
// ray offsets (csMain): with the default offset, about 2 % of the largest
// coordinate of the point and its triangle.
static const float MAX_SHADOW_LIFT = 1.0e4;

[shader("compute")]
[numthreads(64, 1, 1)]
void csMain(uint3 gid: SV_DispatchThreadID) {
    uint ray_local = gid.x;
    uint e = gid.y;
    if (ray_local >= pc.rays_this_chunk || e >= pc.num_emitters) {
        return;
    }
    if ((pc.flags & FLAG_SUN_PLANE) != 0u) {
        // One virtual emitter; the ray index alone places the ray.
        trace_from_sun_plane(pc.ray_index_offset + ray_local);
        return;
    }
    uint face = emitters[e];
    uint ray_index = pc.ray_index_offset + ray_local;
    Rng rng = rng_init(face, ray_index, pc.batch_seed);
    // The push constant stores the direction as three scalars (identical
    // layout on both backends); rebuild the vector once per thread.
    float3 sun_dir = sun_direction();

    SurfaceSample sample = sample_face_point(face, ray_index, rng);
    float cos_theta = dot(sample.normal, -sun_dir);
    if (cos_theta <= 0.0) {
        return;  // this side faces away from the sun
    }
    // The shadow ray cannot start on the face (it would hit it again), and an
    // origin pushed off along the normal starts beyond any layer nearer to
    // the face than the offset: the face then counts itself sunlit behind
    // that layer, so an opaque sheet that close lets the sun through and a
    // pair of clear sheets that close passes it twice. The ray starts on the
    // shadow line instead, as high above the face as the offset (lift along
    // it), and a second ray traced back from there checks the stretch the
    // first one skips: the first face it meets must be this one.
    float3 lifted =
        offset_origin(sample.position, sample.normal, sample.magnitude);
    float rise = dot(lifted - sample.position, sample.normal);
    // At grazing sun the shadow line gains that height only far from the
    // face: the origin then lies outside the scene, where a position has no
    // precision left and the ray traced back walks most of the acceleration
    // structure (walls edge-on to the sun made a trace hundreds of times
    // slower). The lift therefore stops at MAX_SHADOW_LIFT offsets. Below
    // cos(theta) = 1 / MAX_SHADOW_LIFT the origin is lower than the offset,
    // still on the shadow line, which the two rays cover as before; such a
    // sample carries less than that fraction of the energy of full sun.
    float lift = min(rise / cos_theta, MAX_SHADOW_LIFT * rise);
    float3 origin = sample.position - sun_dir * lift;
    if (occluded(origin, -sun_dir)) {
        return;  // occluded by other geometry (or eclipsed by the planet)
    }
    Hit below = trace_ray(origin, sun_dir);
    if (!below.miss && below.face != face &&
        dot(below.position - origin, sun_dir) < lift) {
        return;  // occluded by a layer between the face and `origin`
    }

    float a;
    float s;
    float t;
    band_properties(face, a, s, t);
    float d = max(1.0 - a - s - t, 0.0);

    float e0 = cos_theta * face_areas[face];
    fp_add(direct_acc, face, e0 * a);
    fp_add(total_acc, face, e0 * a);

    // Follow the non-absorbed part: the incoming light travels along the sun
    // direction when it interacts with the surface.
#if defined(PYCANHA_SOLAR_TALLY)
    continue_from_first(leave(sample, sample.normal), sun_dir, e0, a, s, t, d,
                        face, rng);
#else
    float energy = e0 * (1.0 - a);
    if (!roulette(energy, rng)) {
        return;
    }
    float3 dir = sun_dir;
    Departure from = leave(sample, sample.normal);
    scatter_first(from, dir, s, t, d, rng, face, ray_index);
    follow_reflections(from, dir, energy, rng);
#endif
}
