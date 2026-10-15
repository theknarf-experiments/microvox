import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::render::{
    clustered_forward as clustering,
    mesh_view_bindings as view_bindings,
    mesh_view_bindings::view,
    pbr_lighting as lighting,
    pbr_lighting::LAYER_BASE,
    view_transformations::{frag_coord_to_ndc, position_ndc_to_world},
};

// Shared bindings. Duplicated verbatim in every microvox shader; keep in sync
// with `VoxelViewUniform` and `ChunkMetaGpu` in render.rs.

struct VoxelView {
    clip_from_world: mat4x4<f32>,
    camera_position: vec3<f32>,
    max_mesh_workgroups: u32,
    // Direction the view looks along (used for orthographic views).
    view_forward: vec3<f32>,
    // Resident chunks, i.e. the length of `active_slots`.
    chunk_count: u32,
    // Chunk coordinate of the page table's first entry.
    table_origin: vec3<i32>,
    // Edge length of one voxel in world units.
    voxel_size: f32,
    // Page table extent in chunks.
    table_size: vec3<u32>,
    orthographic: u32,
    // FLAG_* bits.
    flags: u32,
    // Pixels per shadow mask texel along each axis.
    shadow_scale: u32,
    _pad0: u32,
    _pad1: u32,
}

struct ChunkMeta {
    // World position of the chunk's first interior voxel corner.
    origin: vec3<f32>,
    // Offset into `voxels`, in u32 words.
    data_offset: u32,
    // World chunk coordinate.
    coord: vec3<i32>,
    // Offset into `palette`, in entries.
    palette_offset: u32,
    // Bricks with any solid voxel, one bit per brick.
    brick_occupancy: vec2<u32>,
    _pad0: u32,
    _pad1: u32,
    // Visible faces per 8³ brick (bx + 4 * (by + 4 * bz)) and direction:
    // three words per brick holding 16-bit counts for directions
    // (-X,+X), (-Y,+Y), (-Z,+Z).
    brick_faces: array<u32, 192>,
}

// Cumulative mesh-workgroup (64-face slice) offsets per brick, packed as
// two u16 per u32. Keep this small: it is copied to every mesh workgroup.
struct TaskPayload {
    chunk_index: u32,
    slices_before: array<u32, 32>,
    // Per brick, which of the six face directions to emit (one byte each).
    dir_masks: array<u32, 16>,
}

// Bevy's mesh-view bind groups are at 0 and 1; the voxel world is group 2.
@group(2) @binding(0) var<uniform> voxel_view: VoxelView;
// Chunk slots; `chunks[s]` and `voxels[s * PADDED_WORDS..]` describe slot s.
@group(2) @binding(1) var<storage, read> chunks: array<ChunkMeta>;
@group(2) @binding(2) var<storage, read> voxels: array<u32>;
@group(2) @binding(3) var<storage, read> palette: array<vec4<f32>>;
// Bevy's depth pyramid (hierarchical Z, reverse depth, min-filtered) for
// occlusion culling; a 1x1 zero texture when the view has none.
@group(2) @binding(4) var depth_pyramid: texture_2d<f32>;
// Per-brick visibility from the previous frame, two words per slot.
@group(2) @binding(5) var<storage, read_write> brick_visibility: array<u32>;
// Dense chunk page table over `table_origin`/`table_size`: the slot of each
// chunk coordinate, or NO_CHUNK.
@group(2) @binding(6) var<storage, read> page_table: array<u32>;
// Slots of the resident chunks, one per task workgroup.
@group(2) @binding(7) var<storage, read> active_slots: array<u32>;
// Per slot, 16 words per brick holding one bit per voxel (x + 8 * (y + 8 * z)).
@group(2) @binding(8) var<storage, read> brick_bits: array<u32>;
// Coarse table over 4³-chunk groups of the page table: non-zero where any
// chunk of the group is resident.
@group(2) @binding(9) var<storage, read> group_table: array<u32>;

const NO_CHUNK: u32 = 0xffffffffu;
const CHUNK_SIZE: u32 = 32u;
const PADDED_SIZE: u32 = 34u;
const BRICK_SIZE: u32 = 8u;
const FACES_PER_SLICE: u32 = 64u;



// ReSTIR DI over Bevy's clustered point lights. Each pixel keeps a reservoir
// (one light and the running weights of all candidates it stood in for),
// resampled from fresh candidates, from its own reservoir of last frame
// (reprojected) and from last frame's neighbours. One visibility ray to the
// chosen light then shadows it. Only point lights are handled here; the sun
// has its own mask and spot lights are shaded directly.

struct Reservoir {
    // Light index into `clustered_lights`, or NO_LIGHT.
    light: u32,
    weight_sum: f32,
    // Candidates represented, counting reused history.
    m: f32,
    // Unbiased contribution weight of `light` (unshadowed).
    w: f32,
}

struct RestirParams {
    prev_clip_from_world: mat4x4<f32>,
    frame: u32,
    // Size of the reservoir grid and its textures.
    width: u32,
    height: u32,
    // Screen pixels per reservoir along each axis.
    scale: u32,
}

@group(3) @binding(0) var gbuffer: texture_2d<f32>;
@group(3) @binding(1) var depth_texture: texture_depth_2d;
// Last frame's G-buffer and depth, written by this pass.
@group(3) @binding(2) var prev_gbuffer: texture_2d<f32>;
@group(3) @binding(3) var prev_depth: texture_2d<f32>;
@group(3) @binding(4) var<storage, read> reservoirs_in: array<Reservoir>;
@group(3) @binding(5) var<storage, read_write> reservoirs_out: array<Reservoir>;
@group(3) @binding(6) var<uniform> params: RestirParams;
// Last frame's accumulated radiance (count of frames in alpha).
@group(3) @binding(7) var prev_radiance: texture_2d<f32>;

struct Outputs {
    @location(0) radiance: vec4<f32>,
    @location(1) depth: f32,
    @location(2) history: vec4<f32>,
}

const FACE_NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);

const NO_LIGHT: u32 = 0xffffffffu;
// Fresh candidates per pixel per frame.
const CANDIDATES: u32 = 8u;
// Neighbours resampled from last frame.
const NEIGHBOURS: u32 = 3u;
const NEIGHBOUR_RADIUS: f32 = 12.0;
// History never counts for more than this many times the fresh candidates.
const HISTORY_CAP: f32 = 20.0;
// Longest exponential average of the resolved radiance, in frames.
const ACCUMULATION: f32 = 16.0;
// Cap on a reservoir's contribution weight. Moving lights make the target
// of a reused sample drift between frames, and weights computed against a
// stale target can grow without bound; the cap trades a little darkening on
// surfaces lit by many weak lights for firefly-free output.
const MAX_WEIGHT: f32 = 8.0;
// How far a ray start is pushed off its surface along the normal, in voxels.
const SURFACE_OFFSET: f32 = 0.25;
// Nudge past a cell boundary when entering the next traversal level.
const EPS: f32 = 1e-3;

// --- Voxel ray traversal -----------------------------------------------
//
// Rays walk the world in voxel units through four nested grids: groups of
// 4³ chunks (128 voxels), the chunk page table (32), the brick occupancy bits
// of a chunk (8) and the per-brick voxel bit masks (1). Empty groups, chunks
// and bricks are skipped in one step each; inside a brick the voxel tests are
// bit tests on a word that is reloaded only when the ray leaves it.

const GROUP_VOXELS: f32 = 128.0;

fn group_size() -> vec3<u32> {
    return (voxel_view.table_size + vec3<u32>(3u)) / 4u;
}

fn group_occupied(g: vec3<i32>) -> bool {
    let size = group_size();
    if any(g < vec3<i32>(0)) || any(g >= vec3<i32>(size)) {
        return false;
    }
    let q = vec3<u32>(g);
    return group_table[q.x + size.x * (q.y + size.y * q.z)] != 0u;
}

fn chunk_slot(c: vec3<i32>) -> u32 {
    let p = c - voxel_view.table_origin;
    let size = vec3<i32>(voxel_view.table_size);
    if any(p < vec3<i32>(0)) || any(p >= size) {
        return NO_CHUNK;
    }
    let q = vec3<u32>(p);
    return page_table[q.x + voxel_view.table_size.x * (q.y + voxel_view.table_size.y * q.z)];
}

fn brick_occupied(slot: u32, b: vec3<i32>) -> bool {
    let i = u32(b.x) + 4u * (u32(b.y) + 4u * u32(b.z));
    let word = select(chunks[slot].brick_occupancy.x, chunks[slot].brick_occupancy.y, i >= 32u);
    return ((word >> (i & 31u)) & 1u) != 0u;
}

// Distance along the ray to the next boundary of a cell on each axis.
fn boundary_t(cell_min: vec3<f32>, cell_size: f32, origin: vec3<f32>, inv: vec3<f32>, step: vec3<i32>) -> vec3<f32> {
    let next = cell_min + select(vec3<f32>(0.0), vec3<f32>(cell_size), step > vec3<i32>(0));
    return select(vec3<f32>(1e30), (next - origin) * inv, step != vec3<i32>(0));
}

// Steps the cell along the axis whose boundary comes first; returns that t.
fn advance(cell: ptr<function, vec3<i32>>, tmax: vec3<f32>, step: vec3<i32>) -> f32 {
    if tmax.x <= tmax.y && tmax.x <= tmax.z {
        (*cell).x += step.x;
        return tmax.x;
    } else if tmax.y <= tmax.z {
        (*cell).y += step.y;
        return tmax.y;
    }
    (*cell).z += step.z;
    return tmax.z;
}

// Walks the voxels of one brick through its bit mask.
fn traverse_brick(
    slot: u32, chunk_min: vec3<i32>, brick: vec3<i32>,
    origin: vec3<f32>, dir: vec3<f32>, inv: vec3<f32>, step: vec3<i32>,
    t_enter: f32, t_exit: f32,
) -> bool {
    let brick_min = chunk_min + brick * 8;
    let base = slot * 1024u + 16u * (u32(brick.x) + 4u * (u32(brick.y) + 4u * u32(brick.z)));
    let p = origin + dir * (t_enter + EPS) - vec3<f32>(brick_min);
    var v = clamp(vec3<i32>(floor(p)), vec3<i32>(0), vec3<i32>(7));
    var t = t_enter;
    var word_index = 0xffffffffu;
    var word = 0u;
    for (var i = 0u; i < 24u; i++) {
        let bit = u32(v.x) + 8u * (u32(v.y) + 8u * u32(v.z));
        let wi = bit >> 5u;
        if wi != word_index {
            word = brick_bits[base + wi];
            word_index = wi;
        }
        if ((word >> (bit & 31u)) & 1u) != 0u {
            return true;
        }
        let tmax = boundary_t(vec3<f32>(brick_min + v), 1.0, origin, inv, step);
        t = advance(&v, tmax, step);
        if t >= t_exit || any(v < vec3<i32>(0)) || any(v > vec3<i32>(7)) {
            return false;
        }
    }
    return false;
}

// Walks the bricks of one chunk, descending into occupied ones.
fn traverse_chunk(
    slot: u32, chunk: vec3<i32>,
    origin: vec3<f32>, dir: vec3<f32>, inv: vec3<f32>, step: vec3<i32>,
    t_enter: f32, t_exit: f32,
) -> bool {
    let chunk_min = chunk * 32;
    let p = origin + dir * (t_enter + EPS) - vec3<f32>(chunk_min);
    var b = clamp(vec3<i32>(floor(p / 8.0)), vec3<i32>(0), vec3<i32>(3));
    var t = t_enter;
    for (var i = 0u; i < 12u; i++) {
        let tmax = boundary_t(vec3<f32>(chunk_min + b * 8), 8.0, origin, inv, step);
        let t_next = min(min(tmax.x, tmax.y), tmax.z);
        if brick_occupied(slot, b)
            && traverse_brick(slot, chunk_min, b, origin, dir, inv, step, t, min(t_next, t_exit)) {
            return true;
        }
        t = advance(&b, tmax, step);
        if t >= t_exit || any(b < vec3<i32>(0)) || any(b > vec3<i32>(3)) {
            return false;
        }
    }
    return false;
}

// Walks the chunks of one group, descending into resident ones.
fn traverse_group(
    g: vec3<i32>,
    origin: vec3<f32>, dir: vec3<f32>, inv: vec3<f32>, step: vec3<i32>,
    t_enter: f32, t_exit: f32,
) -> bool {
    let gmin = voxel_view.table_origin + g * 4;
    let p = origin + dir * (t_enter + EPS);
    var c = clamp(vec3<i32>(floor(p / 32.0)), gmin, gmin + vec3<i32>(3));
    var t = t_enter;
    for (var i = 0u; i < 12u; i++) {
        let tmax = boundary_t(vec3<f32>(c * 32), 32.0, origin, inv, step);
        let t_next = min(min(tmax.x, tmax.y), tmax.z);
        let slot = chunk_slot(c);
        if slot != NO_CHUNK
            && traverse_chunk(slot, c, origin, dir, inv, step, t, min(t_next, t_exit)) {
            return true;
        }
        t = advance(&c, tmax, step);
        if t >= t_exit || any(c < gmin) || any(c > gmin + vec3<i32>(3)) {
            return false;
        }
    }
    return false;
}

// True when a solid voxel lies on the ray within `max_t` voxels.
fn ray_occluded(origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> bool {
    let inv = select(vec3<f32>(1e30), 1.0 / dir, dir != vec3<f32>(0.0));
    let step = vec3<i32>(sign(dir));
    let table_min = vec3<f32>(voxel_view.table_origin * 32);
    let size = vec3<i32>(group_size());
    var g = vec3<i32>(floor((origin - table_min) / GROUP_VOXELS));
    var t = 0.0;
    for (var i = 0u; i < 64u; i++) {
        let tmax = boundary_t(table_min + vec3<f32>(g) * GROUP_VOXELS, GROUP_VOXELS, origin, inv, step);
        let t_exit = min(min(tmax.x, tmax.y), tmax.z);
        if group_occupied(g)
            && traverse_group(g, origin, dir, inv, step, t, min(t_exit, max_t)) {
            return true;
        }
        t = advance(&g, tmax, step);
        if t >= max_t {
            return false;
        }
        // Past the table and heading away from it: nothing left to hit.
        if any((g < vec3<i32>(0)) & (step <= vec3<i32>(0))) || any((g >= size) & (step >= vec3<i32>(0))) {
            return false;
        }
    }
    return false;
}


fn pcg(state: ptr<function, u32>) -> f32 {
    let s = *state * 747796405u + 2891336453u;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    *state = s;
    return f32((word >> 22u) ^ word) / 4294967296.0;
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Unshadowed contribution of a light at this pixel, the resampling target.
fn target_pdf(light: u32, input: ptr<function, lighting::LightingInput>) -> f32 {
    return luminance(lighting::point_light(light, input, true, true));
}

fn reservoir_update(r: ptr<function, Reservoir>, light: u32, weight: f32, rand: f32) {
    (*r).weight_sum += weight;
    if rand * (*r).weight_sum < weight {
        (*r).light = light;
    }
}

// Whether a previous-frame pixel saw the same surface as the current one.
fn history_matches(px: vec2<i32>, face: f32, depth: f32) -> bool {
    let size = vec2<i32>(i32(params.width), i32(params.height));
    if any(px < vec2<i32>(0)) || any(px >= size) {
        return false;
    }
    let g = textureLoad(prev_gbuffer, px, 0);
    let d = textureLoad(prev_depth, px, 0).r;
    return g.a == face && abs(d - depth) <= 0.05 * max(d, depth);
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> Outputs {
    // One reservoir covers a `scale`² block of pixels; work from the block's
    // centre pixel.
    let rpx = vec2<i32>(in.position.xy);
    let index = u32(rpx.y) * params.width + u32(rpx.x);
    let scale = i32(params.scale);
    let dims = vec2<i32>(textureDimensions(gbuffer));
    let px = min(rpx * scale + scale / 2, dims - vec2<i32>(1));
    let g = textureLoad(gbuffer, px, 0);
    let depth = textureLoad(depth_texture, px, 0);
    var out: Outputs;
    out.radiance = vec4<f32>(0.0);
    out.depth = depth;
    out.history = g;
    if g.a == 0.0 {
        reservoirs_out[index] = Reservoir(NO_LIGHT, 0.0, 0.0, 0.0);
        return out;
    }

    let frag_coord = vec4(vec2<f32>(px) + 0.5, depth, 1.0);
    let P = position_ndc_to_world(frag_coord_to_ndc(frag_coord));
    let N = FACE_NORMALS[u32(round(g.a * 255.0)) - 1u];
    let V = normalize(view.world_position - P);
    let NdotV = max(dot(N, V), 0.0001);
    let base_color = g.rgb;
    let perceptual_roughness = 0.9;
    var input: lighting::LightingInput;
    input.layers[LAYER_BASE].NdotV = NdotV;
    input.layers[LAYER_BASE].N = N;
    input.layers[LAYER_BASE].R = reflect(-V, N);
    input.layers[LAYER_BASE].perceptual_roughness = perceptual_roughness;
    input.layers[LAYER_BASE].roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
    input.P = P;
    input.V = V;
    input.diffuse_color = base_color;
    input.metallic = 0.0;
    input.F0_dielectric = vec3<f32>(0.04);
    input.F0_metallic = base_color;
    input.F_ab = lighting::F_AB(perceptual_roughness, NdotV);

    let view_z = dot(vec4<f32>(
        view.view_from_world[0].z,
        view.view_from_world[1].z,
        view.view_from_world[2].z,
        view.view_from_world[3].z
    ), vec4(P, 1.0));
    let is_orthographic = view.clip_from_view[3].w == 1.0;
    let cluster_index = clustering::view_fragment_cluster_index(frag_coord.xy, view_z, is_orthographic);
    var ranges = clustering::unpack_clusterable_object_index_ranges(cluster_index);
    let first = ranges.first_point_light_index_offset;
    let count = ranges.first_spot_light_index_offset - first;

    var rng = (u32(rpx.x) * 1973u + u32(rpx.y) * 9277u + params.frame * 26699u) | 1u;
    var r = Reservoir(NO_LIGHT, 0.0, 0.0, 0.0);

    // Fresh candidates, drawn uniformly from the cluster's lights.
    if count > 0u {
        for (var k = 0u; k < CANDIDATES; k++) {
            let pick = first + min(u32(pcg(&rng) * f32(count)), count - 1u);
            let light = clustering::get_clusterable_object_id(pick);
            let p = target_pdf(light, &input);
            reservoir_update(&r, light, p * f32(count), pcg(&rng));
        }
        r.m = f32(CANDIDATES);
    }

    // Last frame's reservoir at the reprojected position, and a few of its
    // neighbours, resampled against this pixel's target.
    let prev_clip = params.prev_clip_from_world * vec4(P, 1.0);
    var prev_px = vec2<i32>(-1);
    var prev_valid = false;
    if prev_clip.w > 0.0 {
        let prev_ndc = prev_clip.xyz / prev_clip.w;
        let prev_uv = prev_ndc.xy * vec2(0.5, -0.5) + vec2(0.5);
        prev_px = vec2<i32>(floor(prev_uv * vec2<f32>(f32(params.width), f32(params.height))));
        prev_valid = history_matches(prev_px, g.a, prev_ndc.z);
        // Thin faces rarely land on their own history texel after
        // reprojection; look around it for one that saw the same surface.
        if !prev_valid {
            for (var dy = -1; dy <= 1 && !prev_valid; dy++) {
                for (var dx = -1; dx <= 1 && !prev_valid; dx++) {
                    let candidate = prev_px + vec2<i32>(dx, dy);
                    if (dx != 0 || dy != 0) && history_matches(candidate, g.a, prev_ndc.z) {
                        prev_px = candidate;
                        prev_valid = true;
                    }
                }
            }
        }
        for (var k = 0u; k <= NEIGHBOURS; k++) {
            var q_px = prev_px;
            if k > 0u {
                let angle = pcg(&rng) * 6.2831853;
                let radius = sqrt(pcg(&rng)) * NEIGHBOUR_RADIUS;
                q_px += vec2<i32>(round(vec2(cos(angle), sin(angle)) * radius));
            }
            if !history_matches(q_px, g.a, prev_ndc.z) {
                continue;
            }
            let q = reservoirs_in[u32(q_px.y) * params.width + u32(q_px.x)];
            if q.light == NO_LIGHT || q.m <= 0.0 {
                continue;
            }
            let m = min(q.m, HISTORY_CAP * max(r.m, 1.0));
            let p = target_pdf(q.light, &input);
            reservoir_update(&r, q.light, p * q.w * m, pcg(&rng));
            r.m += m;
        }
    }

    // Resolve the chosen light's weight. Visibility is applied only to this
    // pixel's shading, never folded into the stored weight: reusing occluded
    // picks with zero weight would darken everything they are merged into.
    if r.light != NO_LIGHT {
        let p = target_pdf(r.light, &input);
        r.w = min(select(0.0, r.weight_sum / (r.m * p), p > 0.0 && r.m > 0.0), MAX_WEIGHT);
        if r.w > 0.0 {
            let position_radius = view_bindings::clustered_lights.data[r.light].position_radius;
            let to_light = position_radius.xyz - P;
            let dist = length(to_light);
            let origin = P / voxel_view.voxel_size + N * SURFACE_OFFSET;
            // The ray stops at the light's radius (at least one voxel), so
            // a bulb modelled inside its own lamp still lights the scene.
            let skip = max(1.0, position_radius.w / voxel_view.voxel_size);
            if !ray_occluded(origin, to_light / dist, dist / voxel_view.voxel_size - skip) {
                out.radiance = vec4(lighting::point_light(r.light, &input, true, true) * r.w, 1.0);
            }
        }
    }
    reservoirs_out[index] = r;

    // Exponential average with last frame's radiance where the surface matches.
    if prev_valid {
        let prev = textureLoad(prev_radiance, prev_px, 0);
        let frames = min(prev.a + 1.0, ACCUMULATION);
        out.radiance = vec4(mix(prev.rgb, out.radiance.rgb, 1.0 / frames), frames);
    } else {
        out.radiance.a = 1.0;
    }
    return out;
}
