import super::voxel_object_trace::objects_occluded;
import bevy_pbr::render::{
    clustered_forward as clustering,
    mesh_view_bindings as view_bindings,
    mesh_view_bindings::view,
    pbr_lighting as lighting,
    view_transformations::{
        depth_ndc_to_view_z, frag_coord_to_ndc, ndc_to_frag_coord, position_ndc_to_world,
        position_world_to_ndc,
    },
};
import bevy_render::maths::{PI, quat_rotate};

enable wgpu_mesh_shader;

// Fragment stage of the glass pass, drawn over the lit image: what lies
// behind the pane is filtered through its tint, and a Fresnel reflection of
// the world in front of it is added on top. The pass writes the finished
// colour: what is behind the pane comes from a copy of the lit image taken
// before the pass, sampled where the pane's refraction (IOR 1.5, through
// the glass voxels the refracted ray crosses) shifts it, so a bottle bends
// its background and a window shifts it a little at grazing angles.
//
// Two passes over the glass faces: the reflection pass, `reflect_fragment`,
// rasterized at half resolution into a texture holding the traced radiance
// and the lamp the block cannot see, depth-tested among the panes so a
// pane behind a nearer one drawn before it is not traced; and the colour
// pass, `fragment`, depth-tested and written against a copy of the opaque
// depth, so the nearest pane at a pixel is what survives, whatever order
// the chunks are drawn in (a bottle behind a shopfront pane is seen as
// part of the lit image, untinted by its own glass). The opaque depth
// itself is never written by the glass passes.
//
// The reflection is one ray through the voxel world per 2x2 block of glass
// pixels, shaded from the light cache the way the GI bounce shades its hits
// (the hit voxel's colour times the cached light arriving at its face, plus
// its emission), and the environment map where the ray finds nothing. Lamp
// highlights are a bare GGX lobe per point light in reach, per pixel; the
// brightest one gets a visibility ray (per block) so a lamp behind a wall
// leaves no highlight. Bevy's environment map and point light functions
// (light probe iteration, two cubemap samples, sphere lights, multiscatter)
// cost a few milliseconds over a pane-filled frame, so they are not used
// here. Without GLASS_REFLECTIONS the pane mirrors the sky map alone.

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
    // Pixels one world unit covers at distance one (perspective) or anywhere
    // (orthographic), for picking a brick's LOD level.
    lod_scale: f32,
    // Pixels a voxel must cover to be drawn at level 0; 0 disables LOD.
    lod_pixels: f32,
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
    // Offset into `voxels` of the level-1 mip volume (18³ padded, 2³ voxels
    // per entry), in words; the level-2 volume (10³ padded) follows it.
    lod_offset: u32,
    // First palette value that is glass (256 when none): such voxels are
    // see-through at level 0 and are left out of `brick_bits`, so rays
    // pass them; the mip levels fold them in as solid.
    glass_start: u32,
    // Visible faces per 8³ brick (bx + 4 * (by + 4 * bz)) and direction:
    // three words per brick holding 16-bit counts for directions
    // (-X,+X), (-Y,+Y), (-Z,+Z); 192 words for level 0, then the same for
    // mip levels 1 and 2 (counted over their coarser voxels).
    brick_faces: array<u32, 576>,
    // Glass faces (a glass voxel next to an empty one) per brick and
    // direction at level 0, packed like `brick_faces`, for the glass pass.
    glass_brick_faces: array<u32, 192>,
}

// Cumulative mesh-workgroup (64-face slice) offsets per brick, packed as
// two u16 per u32. Keep this small: it is copied to every mesh workgroup.
struct TaskPayload {
    chunk_index: u32,
    slices_before: array<u32, 32>,
    // Per brick, which of the six face directions to emit (one byte each:
    // the direction bits in the low six, the LOD level in the top two).
    dir_masks: array<u32, 16>,
}

// Bevy's mesh-view bind groups are at 0 and 1; the voxel world is group 2.
@group(2) @binding(0) var<uniform> voxel_view: VoxelView;
// Chunk slots; `chunks[s]` and `voxels[s * SLOT_WORDS..]` describe slot s.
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


const FACE_NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);

// Nudge past a cell boundary when entering the next traversal level.
const EPS: f32 = 1e-3;

// Where the last ray stopped: the solid voxel and the axis it was entered
// along, kept by `advance` and `traverse_brick`.
var<private> hit_cell: vec3<i32>;
var<private> hit_axis: u32;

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
        hit_axis = 0u;
        return tmax.x;
    } else if tmax.y <= tmax.z {
        (*cell).y += step.y;
        hit_axis = 1u;
        return tmax.y;
    }
    (*cell).z += step.z;
    hit_axis = 2u;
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
            hit_cell = brick_min + v;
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


// Palette entry (linear colour, emission strength) of a solid voxel, or zero
// when it is not resident.
fn voxel_palette_entry(cell: vec3<i32>) -> vec4<f32> {
    let slot = chunk_slot(cell >> vec3<u32>(5u));
    if slot == NO_CHUNK {
        return vec4<f32>(0.0);
    }
    let local = vec3<u32>(cell & vec3<i32>(31)) + vec3<u32>(1u);
    let index = local.x + PADDED_SIZE * (local.y + PADDED_SIZE * local.z);
    let word = voxels[chunks[slot].data_offset + (index >> 2u)];
    let value = (word >> (8u * (index & 3u))) & 0xffu;
    if value == 0u {
        return vec4<f32>(0.0);
    }
    return palette[chunks[slot].palette_offset + value - 1u];
}

// Traces a ray and reports the solid voxel it stops in through `hit_cell`
// and the face it entered through `hit_face`.
fn ray_hit(origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> bool {
    let a = abs(dir);
    hit_axis = select(select(2u, 1u, a.y >= a.z), 0u, a.x >= a.y && a.x >= a.z);
    return ray_occluded(origin, dir, max_t);
}

// Face index (-X, +X, -Y, +Y, -Z, +Z) a ray along `dir` entered the voxel
// it stopped in.
fn entered_face(dir: vec3<f32>, axis: u32) -> u32 {
    let positive = select(select(dir.z, dir.y, axis == 1u), dir.x, axis == 0u) > 0.0;
    return axis * 2u + select(1u, 0u, positive);
}

// Emission strength quantized for the G-buffer: level 0 is none, otherwise
// strength 2^(level / 2). Matches the mesh shader.
fn emission_level(strength: f32) -> u32 {
    if strength < 1.0 {
        return 0u;
    }
    return clamp(u32(round(2.0 * log2(strength))), 1u, 31u);
}


// --- Light cache, read only -------------------------------------------------
//
// Copies of the ReSTIR structs (see voxel_restir.wesl and voxel_trace.wesl);
// the atomics are plain words here, as this pass only reads.

struct RestirParams {
    frame: u32,
    width: u32,
    height: u32,
    scale: u32,
    cache_mask: u32,
    voxel_size: f32,
    reference: u32,
    sun_up: u32,
    settled_skip: u32,
    // Capacity of the ray buffers; rays past it are dropped.
    max_rays: u32,
    // Pixels a voxel covers at distance one (perspective) or anywhere
    // (orthographic) in the view cache levels are picked for: a lighting
    // view uses its owner's.
    level_scale: f32,
    // Index of the view's first sample in the sample buffer (a lighting
    // view queues behind its owner's samples), and the samples the resolve
    // pass walks.
    sample_base: u32,
    sample_total: u32,
    // The sun's xz offset per unit of height, sliding a point down to the
    // cloud shadow map's ground, and one while that map holds clouds.
    cloud_sun_x: f32,
    cloud_sun_z: f32,
    clouds: f32,
}

struct LightKey {
    key0: u32,
    key1: u32,
    display_rg: u32,
    display_bn: u32,
}

struct LightCacheEntry {
    frame: u32,
    light: u32,
    weight_sum: f32,
    m: f32,
    w: f32,
    radiance_rg: u32,
    radiance_bn: u32,
    radiance_stats: u32,
    indirect_rg: u32,
    indirect_bn: u32,
    acc_r: u32,
    acc_g: u32,
    acc_b: u32,
    acc_n: u32,
    iacc_r: u32,
    iacc_g: u32,
    iacc_b: u32,
    iacc_n: u32,
    // Sunlight arriving at the cell (white surface, shadowed) as a running
    // average: (r, g) and (b, frames).
    sun_rg: u32,
    sun_bn: u32,
    sacc_r: u32,
    sacc_g: u32,
    sacc_b: u32,
    sacc_n: u32,
    sun_vis: u32,
    sky_vn: u32,
    vacc_miss: u32,
    pooled: u32,
    standin_rg: u32,
    standin_bn: u32,
}

const BINS: u32 = 6144u;

// Ray counters and the per-bin counting sort; only `sky` is read here.
struct RayQueue {
    count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    bin_count: array<u32, BINS>,
    bin_offset: array<u32, BINS>,
    bin_fill: array<u32, BINS>,
    // Sky irradiance on a white surface per face normal, written by the
    // sampling pass each frame.
    sky: array<vec4<f32>, 6>,
}

// The reflection pass binds 0-4 and 8-11, the colour pass 3-7 and 10-11
// (see `glass_reflect_layout` and `glass_inputs_layout` in render.rs).
@group(3) @binding(0) var<storage, read> light_keys: array<LightKey>;
@group(3) @binding(1) var<storage, read> light_cache: array<LightCacheEntry>;
@group(3) @binding(2) var<storage, read> queue: RayQueue;
@group(3) @binding(3) var<uniform> params: RestirParams;
// The opaque depth, which the panes do not write, so at a glass pixel it
// holds what lies behind the pane.
@group(3) @binding(4) var depth_texture: texture_depth_2d;
// The lit image before the glass passes (a copy of the colour target: the
// opaque voxels and the sky, no glass).
@group(3) @binding(5) var behind_texture: texture_2d<f32>;
@group(3) @binding(6) var behind_sampler: sampler;
// What the reflection pass wrote, one texel per 2x2 pixels: the radiance
// along the reflected ray in rgb and, in alpha, REFLECT_CLEAR (no block
// traced here), REFLECT_LIT (every lamp in view) or the clustered id plus
// one of the brightest lamp the block cannot see.
@group(3) @binding(7) var reflection_texture: texture_2d<f32>;
// The cloud shadow map and its repeating sampler (reflection pass).
@group(3) @binding(8) var cloud_shadow: texture_2d<f32>;
@group(3) @binding(9) var cloud_sampler: sampler;
// The clouds over the camera (voxel_clouds.wesl's `panorama`) and its
// sampler, repeating around the azimuth: rgb the cloud in front of the
// sky, a the share of the sky behind it that shows.
@group(3) @binding(10) var cloud_panorama: texture_2d<f32>;
@group(3) @binding(11) var panorama_sampler: sampler;

const PROBES: u32 = 16u;
const MIN_LEVEL: i32 = -1;
const MAX_LEVEL: i32 = 3;
const LEVEL_PIXELS: f32 = 4.0;
const SUBDIVIDE_PIXELS: f32 = 16.0;
const NO_ENTRY: u32 = 0xffffffffu;
// Share of CONFIDENCE_SAMPLES behind a display value above which a pixel
// takes it rather than looking at coarser levels. Matches the lighting pass.
const TRUSTED_DISPLAY: f32 = 0.25;

fn lowbias32(x0: u32) -> u32 {
    var x = x0;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

fn face_key(cell: vec3<i32>, face: u32, level: i32) -> vec2<u32> {
    let v = vec3<u32>(cell);
    let tag = face + 8u * u32(level - MIN_LEVEL);
    let a = lowbias32((v.x * 0x9E3779B1u) ^ lowbias32((v.y * 0x85EBCA77u) ^ lowbias32((v.z * 0xC2B2AE3Du) ^ tag)));
    let b = lowbias32((v.z * 0x27D4EB2Fu) ^ lowbias32((v.x * 0x165667B1u) ^ lowbias32((v.y * 0x9E3779B1u) ^ (tag + 0x5bd1e995u))));
    return vec2<u32>(max(a, 1u), b);
}

// The cache level a surface `distance` world units from the camera is read
// at: the level whose cells cover about LEVEL_PIXELS pixels.
fn cache_level(distance: f32) -> i32 {
    var pixels_per_voxel = params.level_scale;
    if voxel_view.orthographic == 0u {
        pixels_per_voxel = pixels_per_voxel / max(distance, 1e-3);
    }
    if pixels_per_voxel > SUBDIVIDE_PIXELS {
        return MIN_LEVEL;
    }
    let level = ceil(log2(LEVEL_PIXELS / max(pixels_per_voxel, 1e-4)));
    return i32(clamp(level, 0.0, f32(MAX_LEVEL)));
}

fn surface_cell(P: vec3<f32>, N: vec3<f32>, level: i32) -> vec3<i32> {
    return vec3<i32>(floor((P / params.voxel_size - N * 0.5) * exp2(f32(-level))));
}

fn cache_find(key: vec2<u32>) -> u32 {
    for (var i = 0u; i < PROBES; i++) {
        let idx = (key.y + i) & params.cache_mask;
        let k0 = light_keys[idx].key0;
        if k0 == 0u {
            return NO_ENTRY;
        }
        if k0 == key.x && light_keys[idx].key1 == key.y {
            return idx;
        }
    }
    return NO_ENTRY;
}

fn display_valid(w: u32) -> bool {
    return (w >> 16u) != 0u;
}
fn display_sky(w: u32) -> f32 {
    return f32((w >> 24u) & 0xffu) / 255.0;
}
fn display_confidence(w: u32) -> f32 {
    return f32((w >> 17u) & 0x7fu) / 127.0;
}
fn display_b(w: u32) -> f32 {
    return unpack2x16float(w & 0xffffu).x;
}

// Radiance emitted per unit of palette colour at an emission level, zero
// at level 0. Matches the lighting pass.
fn emission_strength(level: u32) -> f32 {
    return select(0.0, exp2(f32(level) / 2.0), level > 0u);
}
// --- Clouds ----------------------------------------------------------------

// The cloud shadow map (voxel_clouds.wesl's `shadow`): R the sun's
// transmittance through the clouds over a ground point, G the cloud cover
// above it, wrapped every CLOUD_SHADOW_EXTENT metres. Applied as the sun
// and the sky are read, never cached. Copies of these helpers live in
// voxel_lighting.wesl, voxel_trace.wesl and voxel_glass.wesl.
const CLOUD_SHADOW_EXTENT: f32 = 8192.0;
// Share of the sky light a fully overcast sky takes away.
const CLOUD_SKY_DIM: f32 = 0.45;

fn cloud_shadow_texel(ground: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(cloud_shadow, cloud_sampler, fract(ground / CLOUD_SHADOW_EXTENT), 0.0);
}

// Sun light left at `P` by the clouds: its point slid down the sun's
// direction to the map's ground.
fn cloud_sun(P: vec3<f32>) -> f32 {
    let ground = P.xz - vec2(params.cloud_sun_x, params.cloud_sun_z) * P.y;
    return mix(1.0, cloud_shadow_texel(ground).r, params.clouds);
}

// Sky light left at `P` by the cloud cover around it.
fn cloud_sky(P: vec3<f32>) -> f32 {
    return 1.0 - CLOUD_SKY_DIM * cloud_shadow_texel(P.xz).g * params.clouds;
}


// Light arriving at a voxel face, shaded for a white surface, from the
// cache: the display value (point and bounced light blended across levels)
// of the first trusted level at or above `level`, that entry's cached sun,
// and the sky table scaled by the entry's sky visibility. Mirrors the
// lighting pass's lookup, without its sliver and stand-in fallbacks: a face
// nobody has sampled gets the unoccluded sky and half the unshadowed sun.
fn cached_incoming(P: vec3<f32>, N: vec3<f32>, face: u32, level: i32) -> vec3<f32> {
    var best = NO_ENTRY;
    var best_confidence = -1.0;
    for (var k = level; k <= MAX_LEVEL && best_confidence < TRUSTED_DISPLAY; k++) {
        let idx = cache_find(face_key(surface_cell(P, N, k), face, k));
        if idx == NO_ENTRY {
            continue;
        }
        let bn = light_keys[idx].display_bn;
        if display_valid(bn) && display_confidence(bn) > best_confidence {
            best = idx;
            best_confidence = display_confidence(bn);
        }
    }
    var sun = vec3<f32>(0.0);
    var sun_frames = 0.0;
    var incoming = vec3<f32>(0.0);
    var sky_visibility = 1.0;
    if best != NO_ENTRY {
        let bn = light_keys[best].display_bn;
        incoming = vec3(unpack2x16float(light_keys[best].display_rg), display_b(bn));
        sky_visibility = display_sky(bn);
        let srg = unpack2x16float(light_cache[best].sun_rg);
        let sbn = unpack2x16float(light_cache[best].sun_bn);
        sun = vec3(srg, sbn.x);
        sun_frames = sbn.y;
    }
    if sun_frames < 1.0 && params.sun_up != 0u && view_bindings::lights.n_directional_lights > 0u {
        // No sun sampled here yet: the unshadowed sun on a white diffuse
        // surface, halved like the lighting pass's stand-in for lamps.
        let light = &view_bindings::lights.directional_lights[0];
        sun = (*light).color.rgb * (max(dot(N, (*light).direction_to_light), 0.0) / PI) * 0.5;
    }
    return incoming + sun * cloud_sun(P) + queue.sky[face].rgb * sky_visibility * cloud_sky(P);
}

// Where a glass pixel's reflection ray goes: at most this many voxels
// (25 m at 0.1 m voxels: the street and the buildings opposite a window,
// which is what a pane shows), then the sky map stands in. Long rays down
// a street are what the reflection pass's time goes on.
const MAX_REFLECT_T: f32 = 256.0;
// How far above its face a ray starts, in voxels, so it does not find the
// pane's own voxel or its neighbours' edges first.
const RAY_OFFSET: f32 = 0.05;
// Lamp highlights below this (after exposure) are too faint to show
// through a wall, so their visibility ray is skipped.
const HIGHLIGHT_MIN: f32 = 0.005;
// How far (voxels) the visibility ray toward a lamp goes: a wall hiding a
// lamp from a pane stands near the pane (the pane's own wall, the room's),
// and a lamp farther off than this is taken to be in view. The ray costs
// as much as the reflection ray, so it is kept short.
const MAX_VISIBILITY_T: f32 = 64.0;

// Light leaving the voxel face the reflection ray stopped in, like the GI
// bounce shades its hits, with the voxel's emission added; the sky map
// when it stopped nowhere. `camera_distance` is how far the pane is from the
// camera (world units), for picking the cache level the hit is read at.
fn reflected_radiance(origin: vec3<f32>, dir: vec3<f32>, camera_distance: f32) -> vec3<f32> {
    if !ray_hit(origin, dir, MAX_REFLECT_T) {
        return sky_radiance(dir);
    }
    let axis = hit_axis;
    let face = entered_face(dir, axis);
    let normal = FACE_NORMALS[face];
    // Where the ray crosses the face it entered through.
    let plane = f32(hit_cell[axis]) + select(1.0, 0.0, dir[axis] > 0.0);
    let t = (plane - origin[axis]) / dir[axis];
    let P = (origin + dir * t) * voxel_view.voxel_size;
    let entry = voxel_palette_entry(hit_cell);
    let level = cache_level(camera_distance + t * voxel_view.voxel_size);
    let incoming = cached_incoming(P, normal, face, level);
    return entry.rgb * (incoming + emission_strength(emission_level(entry.a)));
}


// --- Glass -----------------------------------------------------------------

struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    // Tint in rgb, transmittance in alpha.
    @per_primitive @location(1) @interpolate(flat) color: u32,
    @per_primitive @location(2) @interpolate(flat) face: u32,
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
}

// Alpha of a reflection texel: nothing written (the pass's clear), or a
// block whose brightest lamp is in view; a lamp it cannot see is its
// clustered id plus one (f16 holds ids below REFLECT_MAX_LAMP exactly).
const REFLECT_CLEAR: f32 = 0.0;
const REFLECT_LIT: f32 = -1.0;
const REFLECT_MAX_LAMP: u32 = 2047u;

// Glass is smooth but a voxel pane is not a polished sheet: a little
// roughness keeps lamp highlights from being single bright pixels.
const GLASS_ROUGHNESS: f32 = 0.15;
// Reflectance of glass at normal incidence; Fresnel takes it to one at
// grazing angles.
const GLASS_F0: f32 = 0.04;
// Without traced reflections the environment map holds the sky alone, so a
// pane would reflect sky where the street in front of it should be; part of
// it keeps panes from going milky while the Fresnel falloff still reads.
const SKY_SHARE: f32 = 0.7;
// Share of the reflection kept at grazing incidence. A voxel pane that is
// not axis aligned is a staircase whose one-voxel step sides are seen
// edge-on, where Fresnel reflects nearly everything: left alone they draw
// bright streaks across the pane, so the grazing end is damped.
const GRAZING_SHARE: f32 = 0.25;
// Refractive index of glass.
const GLASS_IOR: f32 = 1.5;
// Most glass voxels the refracted ray walks for the glass's thickness; a
// window pane is one, a bottle a few.
const MAX_GLASS_STEPS: u32 = 16u;
// Largest shift of what is seen through the glass, as a share of the
// viewport height: a bottle an arm's length away would otherwise pull in
// pixels from across the screen.
const MAX_REFRACT_SHIFT: f32 = 0.1;
// How far behind the glass the background is taken to be at most (world
// units): the sky, and anything far away, shifts as if at this distance.
const MAX_BEHIND: f32 = 100.0;
// A sample whose surface is nearer than the pane by more than this many
// voxels belongs to something in front of the glass, not behind it.
const FRONT_TOLERANCE: f32 = 2.0;

// Whether the voxel at `cell` is glass (see-through, the values from the
// chunk's `glass_start` up).
fn voxel_is_glass(cell: vec3<i32>) -> bool {
    let slot = chunk_slot(cell >> vec3<u32>(5u));
    if slot == NO_CHUNK {
        return false;
    }
    let local = vec3<u32>(cell & vec3<i32>(31)) + vec3<u32>(1u);
    let index = local.x + PADDED_SIZE * (local.y + PADDED_SIZE * local.z);
    let word = voxels[chunks[slot].data_offset + (index >> 2u)];
    let value = (word >> (8u * (index & 3u))) & 0xffu;
    return value != 0u && value >= chunks[slot].glass_start;
}

// How far (voxels) a ray from `origin` (on a glass face with normal `N`,
// in voxel units) along `dir` travels through glass before leaving it: the
// contiguous glass voxels it crosses, at least the one behind the face.
fn glass_thickness(origin: vec3<f32>, N: vec3<f32>, dir: vec3<f32>) -> f32 {
    let inv = select(vec3<f32>(1e30), 1.0 / dir, dir != vec3<f32>(0.0));
    let step = vec3<i32>(sign(dir));
    // The voxel behind the face, whatever rounding the reconstructed
    // position carries along the normal.
    var cell = vec3<i32>(floor(origin - N * 0.5));
    var t = 0.0;
    for (var i = 0u; i < MAX_GLASS_STEPS; i++) {
        let tmax = boundary_t(vec3<f32>(cell), 1.0, origin, inv, step);
        t = advance(&cell, tmax, step);
        if !voxel_is_glass(cell) {
            break;
        }
    }
    return t;
}

// Where the lit image is read for what shows through the glass at `pixel`:
// the pane's refraction shifts the ray sideways by the time it leaves the
// glass (bent toward the normal inside, back to its course on the way out,
// as through a slab), so the background is seen displaced by that shift.
// The background's distance comes from the opaque depth under the pixel;
// the shift is clamped, and a sample that lands on something in front of
// the pane, or off screen, falls back to the pixel itself.
fn refracted_pixel(
    pixel: vec2<f32>, pane_depth: f32, world_position: vec3<f32>, N: vec3<f32>, V: vec3<f32>,
) -> vec2<f32> {
    let I = -V;
    let T = refract(I, N, 1.0 / GLASS_IOR);
    let origin = world_position / voxel_view.voxel_size;
    // The refracted ray's length through the glass, and where the straight
    // ray would have left a slab of the same thickness.
    let thickness = glass_thickness(origin, N, T);
    let depth_in = thickness * max(dot(T, -N), 1e-3);
    let shift = (T * thickness - I * (depth_in / max(dot(I, -N), 1e-3))) * voxel_view.voxel_size;
    // The background along the straight ray, from the opaque depth.
    let depth_behind = textureLoad(depth_texture, vec2<i32>(pixel), 0);
    let view_z_pane = depth_ndc_to_view_z(pane_depth);
    let view_z_behind = depth_ndc_to_view_z(max(depth_behind, 1e-7));
    let forward = -view.world_from_view[2].xyz;
    let behind = clamp((view_z_pane - view_z_behind) / max(dot(I, forward), 1e-3), 0.0, MAX_BEHIND);
    let ndc = position_world_to_ndc(world_position + I * behind + shift);
    var sample = ndc_to_frag_coord(ndc.xy) + view.viewport.xy;
    let offset = sample - pixel;
    let max_shift = MAX_REFRACT_SHIFT * view.viewport.w;
    let offset_length = length(offset);
    if offset_length > max_shift {
        sample = pixel + offset * (max_shift / offset_length);
    }
    if any(sample < view.viewport.xy) || any(sample >= view.viewport.xy + view.viewport.zw) {
        return pixel;
    }
    // Something nearer than the pane at the sample: its pixels are not
    // behind the glass.
    let depth_sample = textureLoad(depth_texture, vec2<i32>(sample), 0);
    let view_z_sample = depth_ndc_to_view_z(max(depth_sample, 1e-7));
    if view_z_sample > view_z_pane + FRONT_TOLERANCE * voxel_view.voxel_size {
        return pixel;
    }
    return sample;
}

// The sky in direction `dir`: the environment map with the clouds of the
// panorama in front of it above the horizon, while the clouds are on.
fn sky_radiance(dir: vec3<f32>) -> vec3<f32> {
    let sky = environment_radiance(dir);
    if dir.y <= 0.0 || params.clouds == 0.0 {
        return sky;
    }
    let uv = vec2(atan2(dir.x, -dir.z) / (2.0 * PI) + 0.5, dir.y);
    let cloud = textureSampleLevel(cloud_panorama, panorama_sampler, uv, 0.0);
    return sky * cloud.a + cloud.rgb * environment_intensity();
}

// Without an environment map there is no sky for clouds to stand in.
@if(!ENVIRONMENT_MAP)
fn environment_intensity() -> f32 {
    return 0.0;
}
// The environment map's intensity, which the clouds share so they stay in
// its units.
@if(ENVIRONMENT_MAP)
fn environment_intensity() -> f32 {
    return view_bindings::light_probes.intensity_for_view;
}

@if(!ENVIRONMENT_MAP)
fn environment_radiance(dir: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.0);
}
// The view's environment map in direction `dir`, at the mip glass's
// roughness calls for; zero without one. Follows Bevy's `compute_radiances`
// for the view probe alone (no reflection probes, no irradiance).
@if(ENVIRONMENT_MAP)
fn environment_radiance(dir: vec3<f32>) -> vec3<f32> {
    let probes = &view_bindings::light_probes;
    let index = (*probes).view_cubemap_index;
    if index < 0 {
        return vec3<f32>(0.0);
    }
    // Rotating the direction by the view rotation rotates the cubemap
    // itself; cube maps are left-handed, so z is negated.
    var sample_dir = quat_rotate((*probes).view_rotation, dir);
    sample_dir.z = -sample_dir.z;
    @if(MULTIPLE_LIGHT_PROBES_IN_ARRAY) {
        let level = GLASS_ROUGHNESS
            * f32(textureNumLevels(view_bindings::specular_environment_maps[index]) - 1u);
        return textureSampleLevel(
            view_bindings::specular_environment_maps[index],
            view_bindings::environment_map_sampler,
            sample_dir,
            level).rgb * (*probes).intensity_for_view;
    }
    @if(!MULTIPLE_LIGHT_PROBES_IN_ARRAY) {
        let level = GLASS_ROUGHNESS * f32((*probes).smallest_specular_mip_level_for_view);
        return textureSampleLevel(
            view_bindings::specular_environment_map,
            view_bindings::environment_map_sampler,
            sample_dir,
            level).rgb * (*probes).intensity_for_view;
    }
}

// The specular highlight of point light `light_id` on a dielectric at `P`:
// GGX with Bevy's distance attenuation, without its sphere-light and
// multiscatter refinements.
fn lamp_highlight(light_id: u32, P: vec3<f32>, N: vec3<f32>, V: vec3<f32>, NdotV: f32, roughness: f32) -> vec3<f32> {
    let light = &view_bindings::clustered_lights.data[light_id];
    let to_light = (*light).position_radius.xyz - P;
    let distance_square = max(dot(to_light, to_light), 1e-4);
    let L = to_light * inverseSqrt(distance_square);
    let NdotL = dot(N, L);
    if NdotL <= 0.0 {
        return vec3<f32>(0.0);
    }
    let H = normalize(L + V);
    let NdotH = max(dot(N, H), 0.0);
    let VdotH = max(dot(V, H), 0.0);
    let D = lighting::D_GGX(roughness, NdotH);
    let Vis = lighting::V_SmithGGXCorrelated(roughness, NdotV, NdotL);
    let F = lighting::F_Schlick(GLASS_F0, 1.0, VdotH);
    let attenuation = lighting::getDistanceAttenuation(distance_square, (*light).color_inverse_square_range.w);
    return (*light).color_inverse_square_range.rgb * (D * Vis * F * NdotL * attenuation);
}

// The glass pixel at full resolution a half-resolution fragment stands for
// (its block's first pixel).
fn block_pixel(half_position: vec2<f32>) -> vec2<i32> {
    let size = vec2<i32>(textureDimensions(depth_texture));
    return min(vec2<i32>(half_position) * 2, size - vec2<i32>(1));
}

// Whether a pane rasterized at half resolution at `half_position` (depth
// `z`) is in front of the opaque voxels at any pixel of its 2x2 block: on
// a plane the depth at the block's centre lies between its corners', so
// the pane shows somewhere in the block when its depth reaches the opaque
// depth of the block's farthest corner.
fn block_in_front(half_position: vec2<f32>, z: f32) -> bool {
    let size = vec2<i32>(textureDimensions(depth_texture));
    let base = vec2<i32>(half_position) * 2;
    var farthest = 1e30;
    for (var i = 0; i < 4; i++) {
        let p = min(base + vec2<i32>(i & 1, i >> 1), size - vec2<i32>(1));
        farthest = min(farthest, textureLoad(depth_texture, p, 0));
    }
    return z >= farthest * (1.0 - 1e-4);
}

// The reflection pass, at half resolution: the radiance the pane's block
// mirrors, and which lamp's highlight it must not show.
@if(GLASS_REFLECTIONS)
@fragment
fn reflect_fragment(in: FragmentInput) -> FragmentOutput {
    if !block_in_front(in.position.xy, in.position.z) {
        discard;
    }
    // The block's first pixel as a full-resolution fragment.
    let pixel = vec2<f32>(block_pixel(in.position.xy)) + vec2<f32>(0.5);
    let world_position = position_ndc_to_world(frag_coord_to_ndc(vec4(pixel, in.position.z, 1.0)));
    let N = FACE_NORMALS[in.face & 7u];
    let to_camera = view.world_position - world_position;
    let camera_distance = length(to_camera);
    let V = to_camera / max(camera_distance, 1e-4);
    let NdotV = max(dot(N, V), 0.0001);
    let roughness = lighting::perceptualRoughnessToRoughness(GLASS_ROUGHNESS);
    // Rays start just off the pane, in voxel units.
    let ray_origin = world_position / voxel_view.voxel_size + N * RAY_OFFSET;
    let radiance = reflected_radiance(ray_origin, reflect(-V, N), camera_distance);

    // The brightest lamp highlight at the block, traced for visibility: a
    // pane reflecting a lamp it cannot see is a small, sharp error, and
    // one lobe usually dominates a pixel.
    let view_z = dot(vec4<f32>(
        view.view_from_world[0].z,
        view.view_from_world[1].z,
        view.view_from_world[2].z,
        view.view_from_world[3].z
    ), vec4(world_position, 1.0));
    let is_orthographic = view.clip_from_view[3].w == 1.0;
    let cluster_index = clustering::view_fragment_cluster_index(pixel, view_z, is_orthographic);
    var ranges = clustering::unpack_clusterable_object_index_ranges(cluster_index);
    var brightest_luminance = 0.0;
    var brightest_light = 0u;
    for (var i = ranges.first_point_light_index_offset; i < ranges.first_spot_light_index_offset; i++) {
        let light_id = clustering::get_clusterable_object_id(i);
        let highlight = lamp_highlight(light_id, world_position, N, V, NdotV, roughness);
        let luminance = dot(highlight, vec3<f32>(0.2126, 0.7152, 0.0722));
        if luminance > brightest_luminance {
            brightest_luminance = luminance;
            brightest_light = light_id;
        }
    }
    var hidden = REFLECT_LIT;
    if brightest_luminance * view.exposure > HIGHLIGHT_MIN && brightest_light < REFLECT_MAX_LAMP {
        let position_radius = view_bindings::clustered_lights.data[brightest_light].position_radius;
        let to_light = position_radius.xyz - world_position;
        let distance = length(to_light);
        // Stop short of the bulb's own voxels, like the ReSTIR pass.
        let skip = max(1.0, position_radius.w / voxel_view.voxel_size);
        let max_t = min(distance / voxel_view.voxel_size - skip, MAX_VISIBILITY_T);
        if ray_occluded(ray_origin, to_light / distance, max_t) || objects_occluded(ray_origin, to_light / distance, max_t, voxel_view.voxel_size) {
            hidden = f32(brightest_light + 1u);
        }
    }
    return FragmentOutput(vec4(radiance, hidden));
}

@fragment
fn fragment(in: FragmentInput) -> FragmentOutput {
    let c = unpack4x8unorm(in.color);
    let world_position = position_ndc_to_world(frag_coord_to_ndc(in.position));
    return FragmentOutput(glass_color(in.position, c, FACE_NORMALS[in.face & 7u], world_position, false));
}

// Moving glass shares tint, highlights and traced reflections. Its world-grid
// thickness cannot describe rotated panes, so it currently transmits straight through.
fn glass_color(position: vec4<f32>, c: vec4<f32>, N: vec3<f32>, world_position: vec3<f32>, moving: bool) -> vec4<f32> {
    let tint = c.rgb;
    let transmittance = c.a;
    // The share of light that gets through, coloured by the tint.
    let pass_through = tint * transmittance;

    let to_camera = view.world_position - world_position;
    let camera_distance = length(to_camera);
    let V = to_camera / max(camera_distance, 1e-4);
    let NdotV = max(dot(N, V), 0.0001);
    let roughness = lighting::perceptualRoughnessToRoughness(GLASS_ROUGHNESS);
    let fresnel = lighting::F_Schlick(GLASS_F0, 1.0, NdotV);

    let view_z = dot(vec4<f32>(
        view.view_from_world[0].z,
        view.view_from_world[1].z,
        view.view_from_world[2].z,
        view.view_from_world[3].z
    ), vec4(world_position, 1.0));
    let is_orthographic = view.clip_from_view[3].w == 1.0;
    let cluster_index = clustering::view_fragment_cluster_index(position.xy, view_z, is_orthographic);
    var ranges = clustering::unpack_clusterable_object_index_ranges(cluster_index);

    var reflection = vec3<f32>(0.0);
    // The lamp whose highlight the block cannot see, if any.
    var hidden_light = 0xffffffffu;
    // What the pane mirrors, behind a Schlick Fresnel: the world along the
    // reflected ray as the reflection pass traced it for this pixel's
    // block (the sky alone where it wrote nothing: a pane edge the
    // half-resolution raster missed), or the sky alone.
    @if(GLASS_REFLECTIONS) {
        let texel = textureLoad(reflection_texture, vec2<i32>(position.xy) / 2, 0);
        if moving {
            reflection += reflected_radiance(world_position / voxel_view.voxel_size + N * 0.25, reflect(-V, N), camera_distance) * fresnel;
        } else if texel.a == REFLECT_CLEAR {
            reflection += sky_radiance(reflect(-V, N)) * (SKY_SHARE * fresnel);
        } else {
            reflection += texel.rgb * fresnel;
            if texel.a > 0.0 {
                hidden_light = u32(texel.a) - 1u;
            }
        }
    }
    @if(!GLASS_REFLECTIONS) {
        reflection += sky_radiance(reflect(-V, N)) * (SKY_SHARE * fresnel);
    }
    // Highlights of the point lights in reach.
    for (var i = ranges.first_point_light_index_offset; i < ranges.first_spot_light_index_offset; i++) {
        let light_id = clustering::get_clusterable_object_id(i);
        if light_id != hidden_light {
            reflection += lamp_highlight(light_id, world_position, N, V, NdotV, roughness);
        }
    }
    reflection *= view.exposure * mix(GRAZING_SHARE, 1.0, NdotV);

    // What shows through the pane: the lit image where the refracted ray
    // lands, or straight behind the pixel.
    var sample_pixel = position.xy;
    @if(REFRACTION) {
        if !moving { sample_pixel = refracted_pixel(position.xy, position.z, world_position, N, V); }
    }
    let behind = textureSampleLevel(
        behind_texture, behind_sampler,
        sample_pixel / vec2<f32>(textureDimensions(behind_texture)), 0.0).rgb;
    return vec4(reflection + behind * pass_through, 1.0);
}
