import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_render::maths::quat_rotate;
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



// ReSTIR DI over Bevy's clustered point lights, with its state kept in the
// world rather than on screen. Every voxel face that is sampled owns an
// entry in a hash grid (the light cache): a reservoir (one light and the
// running weights of all candidates it stood in for) and its accumulated
// incoming light, shaded for a white diffuse surface so the pixel's own
// colour is applied when it is read. Each frame one screen sample per face
// resamples fresh candidates (lightly weighted against the face's
// reservoir), traces one visibility ray to the chosen light and folds the
// result into the face's running average; the lighting pass then reads that
// average for every pixel on the face. Looking away and back, or moving the
// camera, leaves a face's lighting where it was.
//
// The cache is hierarchical: level k covers 2^k voxels along each axis of a
// face's plane (and depth); negative levels split a face into 2x2 and 4x4
// lighting cells for voxels that fill many pixels. A sample is folded into
// its own level and into the parent level above it, so coarse entries pool
// the samples of everything beneath them and converge first. Pixels pick
// their level from how many pixels a voxel covers, so distant faces read
// pooled values, and blend towards the parent while an entry has few
// samples. `--reference-lights` in the example shades every
// light instead, to check the estimate against. Only point lights are
// handled here; the sun has its own mask and spot lights are shaded
// directly.
//
// Each sample also traces one cosine-weighted bounce ray (a burst of them
// the first time a cell is sampled). Where it lands on a voxel it reads
// that face's cached light (point, bounced, sun and sky, so bounces chain
// across frames) and colours it with the voxel's palette entry; that goes
// into a second, indirect, average per entry. Rays that miss count towards
// the cell's sky visibility, which scales the analytic sky light in the
// lighting pass: the sky itself is never sampled into the cache, so a
// freshly revealed face is lit by the full sky at once instead of by a
// few lit-or-dark rays.
//
// What a pixel reads is a display value per entry, blended up the levels
// by the samples pooled behind each and staged against the cell's
// stand-in (every light in reach, unshadowed): the stand-in alone, then
// the stand-in shaded by the cached luminance, then the cached colour.
// A moving player therefore sees smooth, unshadowed lamps on new faces
// that gain their shadows over the next second, never the first noisy
// samples.

struct Reservoir {
    // Light index into `clustered_lights`, or NO_LIGHT.
    light: u32,
    weight_sum: f32,
    // Candidates represented, counting reused history.
    m: f32,
    // Unbiased contribution weight of `light` (unshadowed).
    w: f32,
}

// ReSTIR parameters, shared with the lighting and trace shaders.
struct RestirParams {
    frame: u32,
    // Size of the sampling grid: one sample per `scale`² screen pixels.
    width: u32,
    height: u32,
    scale: u32,
    // Light cache entries minus one (the entry count is a power of two).
    cache_mask: u32,
    voxel_size: f32,
    // Non-zero: shade every light in reach instead of resampling.
    reference: u32,
    // Non-zero while the sun is above the horizon.
    sun_up: u32,
    // Non-zero: settled cache cells are sampled only every fourth frame.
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

// The hot half of a light cache entry: the key every probe compares and
// what a pixel on the cell should see, so probes and lookups touch 16
// bytes. `key0` is zero while the entry is free.
struct LightKey {
    key0: atomic<u32>,
    key1: u32,
    // Point and bounced light blended with the parent level by confidence,
    // computed when the entry is merged. (r, g) and (b, valid).
    display_rg: u32,
    display_bn: u32,
}

// The cold half, indexed like the keys: everything the sampling and
// resolve passes update.
struct LightCacheEntry {
    // Frame the entry was last sampled in.
    frame: u32,
    light: u32,
    weight_sum: f32,
    m: f32,
    w: f32,
    // Accumulated point light as packed halves: (r, g) and (b, frames),
    // and the number of frames merged so far (the cell's place in its
    // sample sequence) in `radiance_stats`.
    radiance_rg: u32,
    radiance_bn: u32,
    radiance_stats: u32,
    // Accumulated bounced light, likewise packed.
    indirect_rg: u32,
    indirect_bn: u32,
    // This frame's samples, summed as fixed point (ACC_SCALE per unit) with
    // their count, folded into the averages when the entry is next touched.
    acc_r: atomic<u32>,
    acc_g: atomic<u32>,
    acc_b: atomic<u32>,
    acc_n: atomic<u32>,
    iacc_r: atomic<u32>,
    iacc_g: atomic<u32>,
    iacc_b: atomic<u32>,
    iacc_n: atomic<u32>,
    // Sunlight arriving at the cell (white surface, shadowed), its running
    // average and per-frame sums, and the cell's cached sun visibility
    // tagged by the sun's direction. Point light visibility is never
    // cached: a cell's samples start at different points of its face, so
    // a grazing light is partly visible, and one frozen lit/unlit bit would
    // turn that partial shade into a mosaic of lit and black cells.
    sun_rg: u32,
    sun_bn: u32,
    sacc_r: atomic<u32>,
    sacc_g: atomic<u32>,
    sacc_b: atomic<u32>,
    sacc_n: atomic<u32>,
    sun_vis: u32,
    // Share of the cell's bounce rays that reached the sky (cosine
    // weighted) as a running average (visibility, frames), and this
    // frame's misses in ACC_SCALE units.
    sky_vn: u32,
    vacc_miss: atomic<u32>,
    // Samples folded into the entry so far, counting what the levels below
    // pooled into it: the confidence behind its averages.
    pooled: u32,
    // Every point light in reach of the cell, unshadowed, on a white
    // surface: what the cell shows until its samples are trusted.
    standin_rg: u32,
    standin_bn: u32,
}

// Sun visibility tags: a light index in the low 16 bits, a hash of the
// light's position (the sun: its direction, quantized) in the next 14,
// VIS_VALID and VIS_LIT above. A slot matches a tag when everything but
// VIS_LIT is equal; the tag carries VIS_VALID so a match is never zero.
const VIS_VALID: u32 = 0x40000000u;
const VIS_LIT: u32 = 0x80000000u;
const VIS_TAG_MASK: u32 = 0x7fffffffu;

fn visibility_tag(light: u32, position: vec3<f32>) -> u32 {
    let q = vec3<u32>(vec3<i32>(floor(position * 4.0)));
    let h = lowbias32((q.x * 0x9E3779B1u) ^ (q.y * 0x85EBCA77u) ^ (q.z * 0xC2B2AE3Du)) & 0x3fffu;
    return (light & 0xffffu) | (h << 16u) | VIS_VALID;
}

// Fixed-point scale of the per-frame sums, and the largest sample folded
// in, so a sum of a frame's samples cannot overflow.
const ACC_SCALE: f32 = 4096.0;
const ACC_MAX_SAMPLE: f32 = 4096.0;

// What the sampling pass leaves per sample for the resolve pass.
struct SampleState {
    // Unshadowed point light of the chosen candidate (white surface).
    unshadowed_r: f32,
    unshadowed_g: f32,
    unshadowed_b: f32,
    // Cache entries at the sample's level and its parent, or NO_ENTRY.
    entry: u32,
    parent: u32,
    // Non-zero when any point light was in reach.
    any_lights: u32,
    // Ray indices, NO_RAY for none, or RAY_RESOLVED when `unshadowed` is
    // already final.
    point_ray: u32,
    bounce_ray: u32,
    // Bounce rays queued back to back from `bounce_ray`.
    bounce_count: u32,
    // Sun ray index (NO_RAY, RAY_RESOLVED or a ray), the sun's unshadowed
    // light on a white surface, and the visibility tag to record.
    sun_ray: u32,
    sun_r: f32,
    sun_g: f32,
    sun_b: f32,
    sun_tag: u32,
}

// A ray to trace, in voxel units.
struct Ray {
    origin: vec3<f32>,
    max_t: f32,
    dir: vec3<f32>,
    // Direction bin the ray is sorted into.
    bin: u32,
}

// Where a ray stopped: the solid voxel and (axis | HIT) of the face it
// entered, or 0 for a miss.
struct RayResult {
    cell: vec3<i32>,
    axis_hit: u32,
}

// Ray counters and the per-bin counting sort.
struct RayQueue {
    count: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    bin_count: array<atomic<u32>, BINS>,
    bin_offset: array<u32, BINS>,
    bin_fill: array<atomic<u32>, BINS>,
    // Sky irradiance on a white surface per face normal, written by the
    // sampling pass each frame, for bounce rays that land on a face.
    sky: array<vec4<f32>, 6>,
}

const NO_RAY: u32 = 0xffffffffu;
const RAY_RESOLVED: u32 = 0xfffffffeu;
const HIT: u32 = 0x100u;
// Ray bins: six dominant axes, each split 4x4 by the other two, times a
// bucket of the origin's 16-voxel region, so rays sorted into one bin
// start close together and head the same way.
const DIRECTION_BINS: u32 = 96u;
const ORIGIN_BUCKETS: u32 = 64u;
const BINS: u32 = 6144u;

@group(3) @binding(0) var gbuffer: texture_2d<f32>;
@group(3) @binding(1) var depth_texture: texture_depth_2d;
@group(3) @binding(2) var<storage, read_write> light_cache: array<LightCacheEntry>;
@group(3) @binding(3) var<uniform> params: RestirParams;
@group(3) @binding(7) var<storage, read_write> light_keys: array<LightKey>;
// Hand-off to the trace shader: per-sample state, the rays to trace and
// their bin counts.
@group(3) @binding(4) var<storage, read_write> samples: array<SampleState>;
@group(3) @binding(5) var<storage, read_write> rays: array<Ray>;
@group(3) @binding(6) var<storage, read_write> queue: RayQueue;

const FACE_NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);

const NO_LIGHT: u32 = 0xffffffffu;
// Fresh candidates per face per frame.
const CANDIDATES: u32 = 8u;
// How much a face's reservoir from earlier frames counts against the fresh
// candidates. The cache already averages each face over many frames, so
// reusing the reservoir only adds correlation: with heavy reuse a face locks
// onto one light and shows that light's colour instead of the mix, which on
// a terrace strung with coloured lamps turns every voxel a different colour.
// A little reuse keeps bright picks from being forgotten between frames.
const HISTORY_CAP: f32 = 0.5;
// Longest running average of the resolved light, in frames (the trace
// shader does the averaging), and the frames of bounced light after which
// a cell traces bounce rays only every other frame.
const ACCUMULATION: f32 = 256.0;
const BOUNCE_SETTLED_FRAMES: f32 = 32.0;
// Bounce rays a cell traces the first time it is sampled.
const FRESH_BOUNCE_RAYS: u32 = 8u;
// Frames of point light a cell needs before it counts as settled. A settled
// cell (this many frames averaged, its bounce settled, the sun where the
// cell last saw it) is sampled only every SETTLED_PERIOD frames, in turns
// spread over cells, so a static scene stops retracing what it knows. While
// a point light moves `params.settled_skip` is cleared and every cell
// samples every frame; a turned sun misses the cell's sun tag and makes it
// sample at once.
const SETTLED_FRAMES: u32 = 64u;
// Frames of point light after which a lighting view leaves a cell alone.
const WARM_FRAMES: u32 = 64u;
const SETTLED_PERIOD: u32 = 4u;
// Light cache probing: slots tried after the home slot. Free slots and
// entries unsampled for STALE_FRAMES are taken first; when none is found
// the oldest probed entry is recycled, so a full cache replaces what was
// seen longest ago instead of leaving new faces unlit.
const PROBES: u32 = 16u;
const STALE_FRAMES: u32 = 300u;
const NO_ENTRY: u32 = 0xffffffffu;
// Cache levels: 2^level voxels per entry along each axis, so the finest
// splits a face into 2x2 cells and the coarsest pools 8x8 voxels.
const MIN_LEVEL: i32 = -1;
const MAX_LEVEL: i32 = 3;
// Pixels per voxel edge below which the next coarser level is used, and
// above which a face is split into cells.
const LEVEL_PIXELS: f32 = 4.0;
const SUBDIVIDE_PIXELS: f32 = 16.0;
// Samples an entry needs before it is trusted on its own rather than
// blended towards its parent, and the share of a cell's light that always
// comes from the parent. Match the lighting shader.
const CONFIDENCE: f32 = 8.0;
const PARENT_SHARE: f32 = 0.5;
// Cap on a reservoir's contribution weight, per light in reach. Moving
// lights make the target of a reused sample drift between frames, and
// weights computed against a stale target can grow without bound. Candidates
// are drawn uniformly, so a fair pick's weight is around the light count;
// the cap leaves that room and only cuts off runaway values.
const MAX_WEIGHT_PER_LIGHT: f32 = 8.0;
// How far a ray start is pushed off its surface along the normal, in voxels.
const SURFACE_OFFSET: f32 = 0.25;
// Nudge past a cell boundary when entering the next traversal level.
const EPS: f32 = 1e-3;
// Longest bounce ray, in voxels.
const MAX_BOUNCE_T: f32 = 256.0;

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


fn pcg(state: ptr<function, u32>) -> f32 {
    let s = *state * 747796405u + 2891336453u;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    *state = s;
    return f32((word >> 22u) ^ word) / 4294967296.0;
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// The resampling target: how much a light would contribute here, up to a
// constant. Resampling is unbiased for any target, so this is a cheap
// proxy (output, falloff, cosine) rather than the full shading, which runs
// once for the chosen light.
fn target_pdf(light: u32, input: ptr<function, lighting::LightingInput>) -> f32 {
    let l = &view_bindings::clustered_lights.data[light];
    let to_light = (*l).position_radius.xyz - (*input).P;
    let d2 = dot(to_light, to_light);
    let ndotl = max(dot((*input).layers[LAYER_BASE].N, to_light * inverseSqrt(max(d2, 1e-6))), 0.0);
    let attenuation = lighting::getDistanceAttenuation(d2, (*l).color_inverse_square_range.w);
    return luminance((*l).color_inverse_square_range.rgb) * attenuation * ndotl;
}

// What a cache entry stores of its reservoir's light: the index into
// `clustered_lights` in the low 16 bits and a hash of the light's position
// and colour in the high 16. Bevy only uploads lights some view can see,
// in entity order, so the index of a light changes whenever a light enters
// or leaves the set (a camera turning, the lighting view sweeping round);
// a stored index alone would then name another light, and reusing its
// weight against that light's target turns into bright specks of the
// wrong colour that the cache averages in.
fn light_id(light: u32) -> u32 {
    let l = &view_bindings::clustered_lights.data[light];
    let q = vec3<u32>(vec3<i32>(floor((*l).position_radius.xyz * 4.0)));
    let c = bitcast<vec4<u32>>((*l).color_inverse_square_range);
    let h = lowbias32((q.x * 0x9E3779B1u) ^ lowbias32((q.y * 0x85EBCA77u) ^ lowbias32((q.z * 0xC2B2AE3Du) ^ lowbias32(c.x ^ (c.y * 0x27D4EB2Fu) ^ (c.z * 0x165667B1u) ^ c.w))));
    return (light & 0xffffu) | (h & 0xffff0000u);
}

// The light a stored id names, or NO_LIGHT when the light at that index is
// no longer the one it was.
fn light_from_id(id: u32) -> u32 {
    if id == NO_LIGHT {
        return NO_LIGHT;
    }
    let light = id & 0xffffu;
    if light >= arrayLength(&view_bindings::clustered_lights.data) || light_id(light) != id {
        return NO_LIGHT;
    }
    return light;
}

fn reservoir_update(r: ptr<function, Reservoir>, light: u32, weight: f32, rand: f32) {
    (*r).weight_sum += weight;
    if rand * (*r).weight_sum < weight {
        (*r).light = light;
    }
}

// --- Light cache -----------------------------------------------------------

fn lowbias32(x0: u32) -> u32 {
    var x = x0;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// Two independent hashes of a cache cell (see `surface_cell`) at a level;
// the first is never zero.
fn face_key(cell: vec3<i32>, face: u32, level: i32) -> vec2<u32> {
    let v = vec3<u32>(cell);
    let tag = face + 8u * u32(level - MIN_LEVEL);
    let a = lowbias32((v.x * 0x9E3779B1u) ^ lowbias32((v.y * 0x85EBCA77u) ^ lowbias32((v.z * 0xC2B2AE3Du) ^ tag)));
    let b = lowbias32((v.z * 0x27D4EB2Fu) ^ lowbias32((v.x * 0x165667B1u) ^ lowbias32((v.y * 0x9E3779B1u) ^ (tag + 0x5bd1e995u))));
    return vec2<u32>(max(a, 1u), b);
}

// The cache level for a surface at `view_z`: coarser as voxels shrink on
// screen. Matches the lighting shader.
fn cache_level(view_z: f32, is_orthographic: bool) -> i32 {
    var pixels_per_voxel = params.level_scale;
    if !is_orthographic {
        pixels_per_voxel = pixels_per_voxel / max(abs(view_z), 1e-3);
    }
    if pixels_per_voxel > SUBDIVIDE_PIXELS {
        return MIN_LEVEL;
    }
    let level = ceil(log2(LEVEL_PIXELS / max(pixels_per_voxel, 1e-4)));
    return i32(clamp(level, 0.0, f32(MAX_LEVEL)));
}

// The cache cell of a surface point at a level: the solid voxel behind the
// point (half a voxel in along its face normal), scaled to the level's cell
// size. At level 0 this is the voxel itself.
fn surface_cell(P: vec3<f32>, N: vec3<f32>, level: i32) -> vec3<i32> {
    return vec3<i32>(floor((P / params.voxel_size - N * 0.5) * exp2(f32(-level))));
}

// Takes over a slot for `key` if it still holds `expected`, emptying it.
fn cache_claim(idx: u32, expected: u32, key: vec2<u32>) -> bool {
    // WGSL only has the weak exchange, which may fail spuriously; retry
    // while the slot still holds what we expect.
    var r = atomicCompareExchangeWeak(&light_keys[idx].key0, expected, key.x);
    for (var attempt = 0u; attempt < 4u && !r.exchanged && r.old_value == expected; attempt++) {
        r = atomicCompareExchangeWeak(&light_keys[idx].key0, expected, key.x);
    }
    if r.exchanged {
        light_keys[idx].key1 = key.y;
        light_cache[idx].frame = params.frame;
        light_cache[idx].light = NO_LIGHT;
        light_cache[idx].weight_sum = 0.0;
        light_cache[idx].m = 0.0;
        light_cache[idx].w = 0.0;
        light_cache[idx].radiance_rg = 0u;
        light_cache[idx].radiance_bn = 0u;
        light_cache[idx].radiance_stats = 0u;
        light_cache[idx].indirect_rg = 0u;
        light_cache[idx].indirect_bn = 0u;
        light_cache[idx].sun_rg = 0u;
        light_cache[idx].sun_bn = 0u;
        atomicStore(&light_cache[idx].sacc_r, 0u);
        atomicStore(&light_cache[idx].sacc_g, 0u);
        atomicStore(&light_cache[idx].sacc_b, 0u);
        atomicStore(&light_cache[idx].sacc_n, 0u);
        light_cache[idx].sun_vis = 0u;
        light_cache[idx].sky_vn = 0u;
        atomicStore(&light_cache[idx].vacc_miss, 0u);
        light_cache[idx].pooled = 0u;
        light_cache[idx].standin_rg = 0u;
        light_cache[idx].standin_bn = 0u;
        light_keys[idx].display_rg = 0u;
        light_keys[idx].display_bn = 0u;
        atomicStore(&light_cache[idx].acc_r, 0u);
        atomicStore(&light_cache[idx].acc_g, 0u);
        atomicStore(&light_cache[idx].acc_b, 0u);
        atomicStore(&light_cache[idx].acc_n, 0u);
        atomicStore(&light_cache[idx].iacc_r, 0u);
        atomicStore(&light_cache[idx].iacc_g, 0u);
        atomicStore(&light_cache[idx].iacc_b, 0u);
        atomicStore(&light_cache[idx].iacc_n, 0u);
        return true;
    }
    // Someone else claimed it meanwhile; it may even have been for us. Its
    // `key1` may not be written yet, so the first hash alone decides (two
    // keys sharing a 32-bit hash in one probe window are rare enough).
    return r.old_value == key.x;
}

// One running average step: the mean of a frame's samples moves the
// average by 1 / frames, up to ACCUMULATION frames.
fn average_step(rg: u32, bn: u32, frame_mean: vec3<f32>) -> vec2<u32> {
    let a = unpack2x16float(rg);
    let b = unpack2x16float(bn);
    let frames = min(b.y + 1.0, ACCUMULATION);
    let mean = mix(vec3(a, b.x), frame_mean, 1.0 / frames);
    return vec2(pack2x16float(mean.rg), pack2x16float(vec2(mean.b, frames)));
}

// The same for a single value.
fn average_step1(vn: u32, value: f32) -> u32 {
    let a = unpack2x16float(vn);
    let frames = min(a.y + 1.0, ACCUMULATION);
    return pack2x16float(vec2(mix(a.x, value, 1.0 / frames), frames));
}

// Folds the samples the resolve pass summed into an entry last frame into
// its averages, once per frame: the first sample to touch the entry this
// frame takes the sums.
// The frame's mean also goes into the parent entry's sums, so the parent
// pools its children once per child per frame rather than per sample.
fn cache_merge(idx: u32, parent: u32) -> bool {
    if light_cache[idx].frame == params.frame {
        return false;
    }
    light_cache[idx].frame = params.frame;
    let n = atomicExchange(&light_cache[idx].acc_n, 0u);
    if n > 0u {
        let sum = vec3<f32>(
            f32(atomicExchange(&light_cache[idx].acc_r, 0u)),
            f32(atomicExchange(&light_cache[idx].acc_g, 0u)),
            f32(atomicExchange(&light_cache[idx].acc_b, 0u)),
        ) / (ACC_SCALE * f32(n));
        let packed = average_step(light_cache[idx].radiance_rg, light_cache[idx].radiance_bn, sum);
        light_cache[idx].radiance_rg = packed.x;
        light_cache[idx].radiance_bn = packed.y;
        // Frames sampled so far: the index into the cell's sample sequence.
        light_cache[idx].radiance_stats += 1u;
        light_cache[idx].pooled = min(light_cache[idx].pooled + n, 0xffffu);
        if parent != NO_ENTRY {
            let s = vec3<u32>(min(sum, vec3<f32>(ACC_MAX_SAMPLE)) * ACC_SCALE);
            atomicAdd(&light_cache[parent].acc_r, s.r);
            atomicAdd(&light_cache[parent].acc_g, s.g);
            atomicAdd(&light_cache[parent].acc_b, s.b);
            atomicAdd(&light_cache[parent].acc_n, 1u);
        }
    }
    let k = atomicExchange(&light_cache[idx].sacc_n, 0u);
    if k > 0u {
        let sum = vec3<f32>(
            f32(atomicExchange(&light_cache[idx].sacc_r, 0u)),
            f32(atomicExchange(&light_cache[idx].sacc_g, 0u)),
            f32(atomicExchange(&light_cache[idx].sacc_b, 0u)),
        ) / (ACC_SCALE * f32(k));
        let packed = average_step(light_cache[idx].sun_rg, light_cache[idx].sun_bn, sum);
        light_cache[idx].sun_rg = packed.x;
        light_cache[idx].sun_bn = packed.y;
        if parent != NO_ENTRY {
            let s = vec3<u32>(min(sum, vec3<f32>(ACC_MAX_SAMPLE)) * ACC_SCALE);
            atomicAdd(&light_cache[parent].sacc_r, s.r);
            atomicAdd(&light_cache[parent].sacc_g, s.g);
            atomicAdd(&light_cache[parent].sacc_b, s.b);
            atomicAdd(&light_cache[parent].sacc_n, 1u);
        }
    }
    let m = atomicExchange(&light_cache[idx].iacc_n, 0u);
    if m > 0u {
        let sum = vec3<f32>(
            f32(atomicExchange(&light_cache[idx].iacc_r, 0u)),
            f32(atomicExchange(&light_cache[idx].iacc_g, 0u)),
            f32(atomicExchange(&light_cache[idx].iacc_b, 0u)),
        ) / (ACC_SCALE * f32(m));
        let packed = average_step(light_cache[idx].indirect_rg, light_cache[idx].indirect_bn, sum);
        light_cache[idx].indirect_rg = packed.x;
        light_cache[idx].indirect_bn = packed.y;
        let misses = f32(atomicExchange(&light_cache[idx].vacc_miss, 0u)) / (ACC_SCALE * f32(m));
        light_cache[idx].sky_vn = average_step1(light_cache[idx].sky_vn, misses);
        if parent != NO_ENTRY {
            let s = vec3<u32>(min(sum, vec3<f32>(ACC_MAX_SAMPLE)) * ACC_SCALE);
            atomicAdd(&light_cache[parent].iacc_r, s.r);
            atomicAdd(&light_cache[parent].iacc_g, s.g);
            atomicAdd(&light_cache[parent].iacc_b, s.b);
            atomicAdd(&light_cache[parent].iacc_n, 1u);
            atomicAdd(&light_cache[parent].vacc_miss, u32(misses * ACC_SCALE));
        }
    }
    return true;
}

// The display word's high half: a valid bit, the entry's confidence (7 bits)
// and its sky visibility (8 bits); the low half is the blue channel.
fn pack_display_bn(b: f32, sky: f32, confidence: f32) -> u32 {
    let hi = 1u | (u32(clamp(confidence, 0.0, 1.0) * 127.0 + 0.5) << 1u) | (u32(clamp(sky, 0.0, 1.0) * 255.0 + 0.5) << 8u);
    return (pack2x16float(vec2(b, 0.0)) & 0xffffu) | (hi << 16u);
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

// An entry's point light and the samples pooled behind it, or zero for
// NO_ENTRY; an entry without bounced light yet is not trusted at all.
fn entry_point(idx: u32) -> vec4<f32> {
    if idx == NO_ENTRY {
        return vec4<f32>(0.0);
    }
    let rg = unpack2x16float(light_cache[idx].radiance_rg);
    let bn = unpack2x16float(light_cache[idx].radiance_bn);
    let ibn = unpack2x16float(light_cache[idx].indirect_bn);
    return vec4(vec3(rg, bn.x), select(0.0, f32(light_cache[idx].pooled), ibn.y > 0.0));
}

// The same for its bounced light.
fn entry_indirect(idx: u32) -> vec4<f32> {
    if idx == NO_ENTRY {
        return vec4<f32>(0.0);
    }
    let irg = unpack2x16float(light_cache[idx].indirect_rg);
    let ibn = unpack2x16float(light_cache[idx].indirect_bn);
    return vec4(vec3(irg, ibn.x), select(0.0, f32(light_cache[idx].pooled), ibn.y > 0.0));
}

// An entry's sky visibility and the samples pooled behind it, or
// unoccluded with no samples for NO_ENTRY.
fn entry_sky(idx: u32) -> vec2<f32> {
    if idx == NO_ENTRY {
        return vec2(1.0, 0.0);
    }
    let sky = unpack2x16float(light_cache[idx].sky_vn);
    return vec2(sky.x, select(0.0, f32(light_cache[idx].pooled), sky.y > 0.0));
}

// Entries of a cell and the levels above it, bottom up.
const CHAIN: i32 = 5;
// Pooled samples a level needs before it is trusted on its own in the
// display blend; with fewer, the levels above it fill in.
const CONFIDENCE_SAMPLES: f32 = 128.0;
// Pooled samples behind a cell's blend before its luminance is trusted as
// the shade on the stand-in, and before its colour is trusted outright.
const RATIO_SAMPLES: f32 = 32.0;
const FULL_SAMPLES: f32 = 512.0;
// Point light ratio and sky visibility of a cell nothing around has sampled.
const NEUTRAL_GUESS: f32 = 0.5;

// Blends a quantity up the chain by confidence: each level takes what the
// ones below could not vouch for, the cell itself leaving at least
// PARENT_SHARE to them. Returns the blend and the weight behind it.
fn chain_blend(values: array<vec4<f32>, CHAIN>) -> vec4<f32> {
    var left = 1.0;
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    for (var j = 0; j < CHAIN; j++) {
        var w = left * min(values[j].a / CONFIDENCE_SAMPLES, 1.0);
        if j == 0 {
            w = min(w, 1.0 - PARENT_SHARE);
        }
        sum += w * values[j].rgb;
        total += w;
        left -= w;
    }
    if total > 0.0 {
        return vec4(sum / total, total);
    }
    return vec4<f32>(0.0);
}

// Writes what pixels on the cell at the bottom of `chain` should see.
// Point light goes through three stages as samples pool up: the stand-in
// (every light unshadowed), then the stand-in shaded by the cached
// luminance ratio (the colour and falloff stay analytic, so a few noisy
// samples only darken), then the cached colour itself, never brighter
// than the stand-in.
// A face's entry if it has one, without claiming a slot.
fn cache_find(key: vec2<u32>) -> u32 {
    for (var i = 0u; i < PROBES; i++) {
        let idx = (key.y + i) & params.cache_mask;
        let k0 = atomicLoad(&light_keys[idx].key0);
        if k0 == 0u {
            return NO_ENTRY;
        }
        if k0 == key.x && light_keys[idx].key1 == key.y {
            return idx;
        }
    }
    return NO_ENTRY;
}

// A first guess for a face none of whose levels has been sampled (a thin
// side face, a ledge top): the sky visibility and point light ratio
// (shadowed over unshadowed) of the four faces at right angles to it
// around the same spot, from the coarse levels, weighted by the samples
// behind each. Returns (sky, ratio, weight); weight zero when none of them
// has data either.
fn neighbour_prior(P: vec3<f32>, face: u32) -> vec3<f32> {
    var sky = 0.0;
    var ratio = 0.0;
    var weight = 0.0;
    for (var f = 0u; f < 6u; f++) {
        // Skip this face and the opposite one (the far side of the surface).
        if (f >> 1u) == (face >> 1u) {
            continue;
        }
        let n = FACE_NORMALS[f];
        for (var level = 2; level <= MAX_LEVEL; level++) {
            let idx = cache_find(face_key(surface_cell(P, n, level), f, level));
            if idx == NO_ENTRY {
                continue;
            }
            let s = entry_sky(idx);
            let p = entry_point(idx);
            let w = min(min(s.y, p.a) / CONFIDENCE_SAMPLES, 1.0);
            if w <= 0.0 {
                continue;
            }
            let standin = vec3(unpack2x16float(light_cache[idx].standin_rg), unpack2x16float(light_cache[idx].standin_bn).x);
            let r = select(1.0, clamp(luminance(p.rgb) / luminance(standin), 0.0, 1.0), luminance(standin) > 1e-4);
            sky += w * s.x;
            ratio += w * r;
            weight += w;
            break;
        }
    }
    if weight > 0.0 {
        return vec3(sky / weight, ratio / weight, weight);
    }
    return vec3<f32>(0.0);
}

fn cache_display(chain: array<u32, CHAIN>, P: vec3<f32>, face: u32) {
    let idx = chain[0];
    var points: array<vec4<f32>, CHAIN>;
    var indirects: array<vec4<f32>, CHAIN>;
    var skies: array<vec4<f32>, CHAIN>;
    for (var j = 0; j < CHAIN; j++) {
        points[j] = entry_point(chain[j]);
        indirects[j] = entry_indirect(chain[j]);
        let sky = entry_sky(chain[j]);
        skies[j] = vec4(sky.x, 0.0, 0.0, sky.y);
    }
    let point = chain_blend(points);
    let indirect = chain_blend(indirects);
    let sky = chain_blend(skies);
    let standin = vec3(unpack2x16float(light_cache[idx].standin_rg), unpack2x16float(light_cache[idx].standin_bn).x);
    // Weight behind the blends, in pooled samples: the chain's weights are
    // fractions of CONFIDENCE_SAMPLES.
    let point_samples = point.a * CONFIDENCE_SAMPLES;
    let ratio = clamp(luminance(point.rgb) / max(luminance(standin), 1e-4), 0.0, 1.0);
    // While few samples stand behind the cell's levels, start from what
    // the faces around it know rather than from an unshadowed, unoccluded
    // guess, so the cell does not flash bright and then darken (with one
    // or two samples the chain's own ratio barely counts yet).
    var prior = vec3(1.0, 1.0, 0.0);
    if point_samples < RATIO_SAMPLES || sky.a <= 0.0 {
        prior = neighbour_prior(P, face);
    }
    // With nothing known anywhere around, a neutral guess halves the
    // correction either way, where unshadowed lamps and a clear sky would
    // flash bright on every face that turns out shadowed.
    let prior_ratio = select(NEUTRAL_GUESS, prior.y, prior.z > 0.0);
    let shaded = standin * mix(prior_ratio, ratio, min(point_samples / RATIO_SAMPLES, 1.0));
    let full = min(point_samples / FULL_SAMPLES, 1.0);
    let point_value = mix(shaded, min(point.rgb, standin), full);
    let indirect_value = indirect.rgb * min(indirect.a * CONFIDENCE_SAMPLES / RATIO_SAMPLES, 1.0);
    let value = point_value + indirect_value;
    var sky_value = NEUTRAL_GUESS;
    if sky.a > 0.0 {
        sky_value = sky.x;
    } else if prior.z > 0.0 {
        sky_value = prior.x;
    }
    light_keys[idx].display_rg = pack2x16float(value.rg);
    // The confidence bits carry the samples behind the blend, so a pixel
    // can pass over a cell that barely has any for a better level above.
    light_keys[idx].display_bn = pack_display_bn(value.b, sky_value, point.a);
}

// The cache entry of a face, claiming a free or stale slot (and emptying
// it) when it has none, or recycling the oldest probed entry when the
// cache is full there.
fn cache_acquire(key: vec2<u32>) -> u32 {
    // The face may already have an entry anywhere in its probe window,
    // behind free or stale slots (entries are recycled, never removed), so
    // the whole window is searched before anything is claimed: claiming the
    // first free slot would give the face a second, empty entry, and its
    // pixels would show an unsampled cell next to sampled ones.
    for (var i = 0u; i < PROBES; i++) {
        let idx = (key.y + i) & params.cache_mask;
        let k0 = atomicLoad(&light_keys[idx].key0);
        if k0 == key.x && light_keys[idx].key1 == key.y {
            return idx;
        }
    }
    var oldest = NO_ENTRY;
    var oldest_key = 0u;
    var oldest_age = 1u;
    for (var i = 0u; i < PROBES; i++) {
        let idx = (key.y + i) & params.cache_mask;
        let k0 = atomicLoad(&light_keys[idx].key0);
        if k0 == key.x {
            // Claimed for this face by another sample meanwhile.
            return idx;
        }
        let age = params.frame - light_cache[idx].frame;
        if k0 == 0u || age > STALE_FRAMES {
            if cache_claim(idx, k0, key) {
                return idx;
            }
            continue;
        }
        if age > oldest_age {
            oldest = idx;
            oldest_key = k0;
            oldest_age = age;
        }
    }
    if oldest != NO_ENTRY && cache_claim(oldest, oldest_key, key) {
        return oldest;
    }
    return NO_ENTRY;
}




// --- Sample sequences ------------------------------------------------------
//
// Each cache cell draws its samples from an Owen-scrambled Sobol sequence
// (Burley, "Practical Hash-based Owen Scrambling", JCGT 2020) indexed by
// the cell's own sample count, so a cell's average converges along a fixed,
// well-stratified path instead of a random walk. Neighbouring cells shift
// the sequence by a low-discrepancy (R3) offset of their coordinates, so
// their errors differ as evenly as possible rather than at random, and
// samples of the same cell within one frame are shifted by where in the
// cell they land.

// Sobol point `index` in dimension `dim` (0..3), with the direction
// numbers (Joe and Kuo's) generated on the fly rather than from a table, so
// nothing is copied to private memory per sample.
fn sobol(index: u32, dim: u32) -> u32 {
    var x = 0u;
    var v1 = 0u;
    var v2 = 0u;
    var v3 = 0u;
    for (var i = 0u; i < 32u && (index >> i) != 0u; i++) {
        var v = 0x80000000u >> i;
        if dim == 1u && i > 0u {
            v = v1 ^ (v1 >> 1u);
        } else if dim == 2u {
            if i == 1u {
                v = 0xc0000000u;
            } else if i > 1u {
                v = v2 ^ (v2 >> 2u) ^ v1;
            }
        } else if dim == 3u {
            if i == 1u {
                v = 0xc0000000u;
            } else if i == 2u {
                v = 0x20000000u;
            } else if i > 2u {
                v = v3 ^ (v3 >> 3u) ^ v2;
            }
        }
        if ((index >> i) & 1u) != 0u {
            x ^= v;
        }
        v3 = v2;
        v2 = v1;
        v1 = v;
    }
    return x;
}

fn laine_karras(x0: u32, seed: u32) -> u32 {
    var x = x0 + seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

fn nested_uniform_scramble(x: u32, seed: u32) -> u32 {
    return reverseBits(laine_karras(reverseBits(x), seed));
}

// Sample `index` of dimension `dim` of the sequence for `seed`, in [0, 1).
// The index is used as is (Burley also shuffles it, which decorrelates
// sequences that share a seed; here cells are told apart by their shift),
// so the generator only walks the index's set bits.
fn sobol_owen(index: u32, dim: u32, seed: u32) -> f32 {
    let x = nested_uniform_scramble(sobol(index, dim), lowbias32(seed ^ ((dim + 1u) * 0x9E3779B9u)));
    return f32(x) * 2.3283064e-10;
}

// Low-discrepancy offset for a cell (Roberts' R3 sequence over its
// coordinates), applied as a shift of every dimension.
fn cell_shift(cell: vec3<i32>) -> f32 {
    return fract(dot(vec3<f32>(cell), vec3<f32>(0.8191725134, 0.6710436067, 0.5497004779)));
}

// Longest sun ray, in voxels.
const MAX_SHADOW_T: f32 = 4096.0;

// Irradiance of the view's environment map (the frozen sky) on a white
// diffuse surface with the given normal; black for views without one.
@if(!ENVIRONMENT_MAP)
fn sky_irradiance(n: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.0);
}
@if(ENVIRONMENT_MAP && MULTIPLE_LIGHT_PROBES_IN_ARRAY)
fn sky_irradiance(n: vec3<f32>) -> vec3<f32> {
    let i = view_bindings::light_probes.view_cubemap_index;
    if i < 0 {
        return vec3<f32>(0.0);
    }
    var d = quat_rotate(view_bindings::light_probes.view_rotation, n);
    d.z = -d.z;
    return textureSampleLevel(view_bindings::diffuse_environment_maps[i], view_bindings::environment_map_sampler, d, 0.0).rgb
        * view_bindings::light_probes.intensity_for_view;
}
@if(ENVIRONMENT_MAP && !MULTIPLE_LIGHT_PROBES_IN_ARRAY)
fn sky_irradiance(n: vec3<f32>) -> vec3<f32> {
    if view_bindings::light_probes.view_cubemap_index < 0 {
        return vec3<f32>(0.0);
    }
    var d = quat_rotate(view_bindings::light_probes.view_rotation, n);
    d.z = -d.z;
    return textureSampleLevel(view_bindings::diffuse_environment_map, view_bindings::environment_map_sampler, d, 0.0).rgb
        * view_bindings::light_probes.intensity_for_view;
}

// The direction bin of a ray: its dominant axis and sign, split 4x4 by the
// other two components.
fn ray_bin(dir: vec3<f32>) -> u32 {
    let a = abs(dir);
    var axis = 2u;
    if a.x >= a.y && a.x >= a.z {
        axis = 0u;
    } else if a.y >= a.z {
        axis = 1u;
    }
    let major = select(select(dir.z, dir.y, axis == 1u), dir.x, axis == 0u);
    var uv = vec2<f32>(0.0);
    if axis == 0u {
        uv = dir.yz;
    } else if axis == 1u {
        uv = dir.xz;
    } else {
        uv = dir.xy;
    }
    uv = clamp(uv / max(abs(major), 1e-4) * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(0.999));
    let face = axis * 2u + select(1u, 0u, major >= 0.0);
    return face * 16u + u32(uv.x * 4.0) + 4u * u32(uv.y * 4.0);
}

// Bucket of a ray origin's 16-voxel region.
fn origin_bucket(origin: vec3<f32>) -> u32 {
    let region = vec3<u32>(vec3<i32>(floor(origin / 16.0)));
    return lowbias32((region.x * 0x9E3779B1u) ^ (region.y * 0x85EBCA77u) ^ (region.z * 0xC2B2AE3Du)) % ORIGIN_BUCKETS;
}

// Appends a ray for the trace shader and returns its index.
fn queue_ray(origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> u32 {
    let index = atomicAdd(&queue.count, 1u);
    // Past the buffers: the sample keeps its unshadowed value this frame.
    if index >= params.max_rays {
        return RAY_RESOLVED;
    }
    let bin = ray_bin(dir) * ORIGIN_BUCKETS + origin_bucket(origin);
    atomicAdd(&queue.bin_count[bin], 1u);
    rays[index] = Ray(origin, max_t, dir, bin);
    return index;
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    // One sample covers a `scale`² block of pixels. The pixel it lands on
    // moves around the block from frame to frame, so every face the block
    // shows gets its turn to be sampled.
    let rpx = vec2<i32>(in.position.xy);
    let sample_index = params.sample_base + u32(rpx.y) * params.width + u32(rpx.x);
    // Six fragments a frame refresh the sky table bounce rays read.
    if rpx.y == 0 && rpx.x < 6 {
        queue.sky[rpx.x] = vec4(sky_irradiance(FACE_NORMALS[rpx.x]), 0.0);
    }
    let scale = i32(params.scale);
    let dims = vec2<i32>(textureDimensions(gbuffer));
    let jitter = lowbias32((u32(rpx.x) * 0x9E3779B1u) ^ lowbias32((u32(rpx.y) * 0x85EBCA77u) ^ params.frame));
    let offset = vec2<i32>(i32(jitter % u32(scale)), i32((jitter >> 8u) % u32(scale)));
    let px = min(rpx * scale + offset, dims - vec2<i32>(1));
    let g = textureLoad(gbuffer, px, 0);
    let depth = textureLoad(depth_texture, px, 0);
    if g.a == 0.0 {
        samples[sample_index] = SampleState(0.0, 0.0, 0.0, NO_ENTRY, NO_ENTRY, 0u, NO_RAY, NO_RAY, 0u, NO_RAY, 0.0, 0.0, 0.0, 0u);
        return vec4<f32>(0.0);
    }

    let frag_coord = vec4(vec2<f32>(px) + 0.5, depth, 1.0);
    let P = position_ndc_to_world(frag_coord_to_ndc(frag_coord));
    let face = (u32(round(g.a * 255.0)) & 7u) - 1u;
    let N = FACE_NORMALS[face];
    // The cached value is shared by every pixel of the entry, so shade it as
    // seen along its normal and for a white surface; the pixel's own colour
    // is applied when it is read.
    let V = N;
    let NdotV = 1.0;
    let base_color = vec3<f32>(1.0);
    let perceptual_roughness = 0.9;
    var input: lighting::LightingInput;
    input.layers[LAYER_BASE].NdotV = NdotV;
    input.layers[LAYER_BASE].N = N;
    input.layers[LAYER_BASE].R = N;
    input.layers[LAYER_BASE].perceptual_roughness = perceptual_roughness;
    input.layers[LAYER_BASE].roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
    input.P = P;
    input.V = V;
    input.diffuse_color = base_color;
    input.metallic = 0.0;
    // No specular: the cached value is diffuse incoming light.
    input.F0_dielectric = vec3<f32>(0.0);
    input.F0_metallic = vec3<f32>(0.0);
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
    // Every light in reach, unshadowed: the cell's stand-in while its
    // samples are few, refreshed each sample so moving lights follow.
    var standin = vec3<f32>(0.0);
    for (var i = first; i < first + count; i++) {
        standin += lighting::point_light(clustering::get_clusterable_object_id(i), &input, true, true);
    }

    // The entry for this pixel's level, and its state so far.
    // A lighting view picks the level its owner would when facing the
    // point (its own view depth is shallower towards its edges).
    var level_z = view_z;
    if params.sample_base != 0u {
        level_z = -length(P - view.world_position);
    }
    let level = cache_level(level_z, is_orthographic);
    let cell = surface_cell(P, N, level);
    let key = face_key(cell, face, level);
    let idx = cache_acquire(key);
    // The chain of coarser entries above the cell, up to MAX_LEVEL: each
    // level pools the frame means of the level below, so the top of the
    // chain converges within a few frames of a face being revealed and
    // stands in for the cell until its own samples arrive.
    var chain = array<u32, CHAIN>(idx, NO_ENTRY, NO_ENTRY, NO_ENTRY, NO_ENTRY);
    for (var j = 1; j < CHAIN; j++) {
        if level + j > MAX_LEVEL || chain[j - 1] == NO_ENTRY {
            break;
        }
        chain[j] = cache_acquire(face_key(surface_cell(P, N, level + j), face, level + j));
    }
    let parent = chain[1];
    // A lighting view only fills in a stand-in the cell does not have yet:
    // the camera the cell is shown in keeps it current.
    let lighting_view = params.sample_base != 0u;
    if idx != NO_ENTRY && (!lighting_view || unpack2x16float(light_cache[idx].standin_bn).y == 0.0) {
        light_cache[idx].standin_rg = pack2x16float(standin.rg);
        light_cache[idx].standin_bn = pack2x16float(vec2(standin.b, 1.0));
    }
    // Fold last frame's samples in, once per entry per frame, and refresh
    // what pixels on the cell see.
    for (var j = CHAIN - 1; j >= 0; j--) {
        if chain[j] == NO_ENTRY {
            continue;
        }
        var up = NO_ENTRY;
        if j + 1 < CHAIN {
            up = chain[j + 1];
        }
        // A parent's display is refreshed once per frame, when it merges,
        // so pixels whose own cell has not been sampled yet (just revealed)
        // read the warmest level above them instead of a bare stand-in.
        if cache_merge(chain[j], up) && j > 0 {
            if !lighting_view || unpack2x16float(light_cache[chain[j]].standin_bn).y == 0.0 {
                light_cache[chain[j]].standin_rg = pack2x16float(standin.rg);
                light_cache[chain[j]].standin_bn = pack2x16float(vec2(standin.b, 1.0));
            }
            var above = array<u32, CHAIN>(NO_ENTRY, NO_ENTRY, NO_ENTRY, NO_ENTRY, NO_ENTRY);
            for (var k = 0; j + k < CHAIN; k++) {
                above[k] = chain[j + k];
            }
            cache_display(above, P, face);
        }
    }
    if idx != NO_ENTRY {
        cache_display(chain, P, face);
    }
    // A lighting view only warms cells up: once a cell has settled, the
    // cameras it is shown in carry on, and the view's rays go to the cells
    // that are still cold.
    if lighting_view && idx != NO_ENTRY && light_cache[idx].radiance_stats >= WARM_FRAMES {
        samples[sample_index] = SampleState(0.0, 0.0, 0.0, NO_ENTRY, NO_ENTRY, 0u, NO_RAY, NO_RAY, 0u, NO_RAY, 0.0, 0.0, 0.0, 0u);
        return vec4<f32>(0.0);
    }
    var history = Reservoir(NO_LIGHT, 0.0, 0.0, 0.0);
    if idx != NO_ENTRY {
        history = Reservoir(
            light_from_id(light_cache[idx].light),
            light_cache[idx].weight_sum,
            light_cache[idx].m,
            light_cache[idx].w,
        );
    }
    var state = SampleState(0.0, 0.0, 0.0, idx, parent, u32(count > 0u), NO_RAY, NO_RAY, 0u, NO_RAY, 0.0, 0.0, 0.0, 0u);
    let origin = P / voxel_view.voxel_size + N * SURFACE_OFFSET;

    // Reference: every light in reach, each traced here and now.
    if params.reference != 0u {
        var sum = vec3<f32>(0.0);
        for (var i = first; i < first + count; i++) {
            let light = clustering::get_clusterable_object_id(i);
            let position_radius = view_bindings::clustered_lights.data[light].position_radius;
            let to_light = position_radius.xyz - P;
            let dist = length(to_light);
            let skip = max(1.0, position_radius.w / voxel_view.voxel_size);
            if !ray_occluded(origin, to_light / dist, dist / voxel_view.voxel_size - skip) {
                sum += lighting::point_light(light, &input, true, true);
            }
        }
        state.unshadowed_r = sum.r;
        state.unshadowed_g = sum.g;
        state.unshadowed_b = sum.b;
        state.point_ray = RAY_RESOLVED;
        samples[sample_index] = state;
        return vec4(sum, 1.0);
    }

    // This cell's place in its sample sequence, shifted for the cell and
    // for where in the cell this sample lands.
    var sequence = params.frame;
    if idx != NO_ENTRY {
        sequence = light_cache[idx].radiance_stats;
    }
    let seed = face + 8u * u32(level - MIN_LEVEL);
    let in_cell = fract((P / params.voxel_size - N * 0.5) * exp2(f32(-level)));
    let shift = fract(cell_shift(cell) + dot(in_cell, vec3<f32>(0.7548777, 0.5698403, 0.0)));
    let u_bounce = fract(vec2(sobol_owen(sequence, 0u, seed), sobol_owen(sequence, 1u, seed)) + shift);
    let u_pick = fract(sobol_owen(sequence, 2u, seed) + shift);
    var rng = (u32(cell.x) * 1973u + u32(cell.y) * 9277u + u32(cell.z) * 1531u + face * 7919u + params.frame * 26699u) | 1u;
    var r = Reservoir(NO_LIGHT, 0.0, 0.0, 0.0);

    // Fresh candidates, stratified over the cluster's lights.
    if count > 0u {
        for (var k = 0u; k < CANDIDATES; k++) {
            let u = fract(u_pick + f32(k) / f32(CANDIDATES));
            let pick = first + min(u32(u * f32(count)), count - 1u);
            let light = clustering::get_clusterable_object_id(pick);
            let p = target_pdf(light, &input);
            reservoir_update(&r, light, p * f32(count), pcg(&rng));
        }
        r.m = f32(CANDIDATES);
    }

    // The entry's own history, resampled against today's target.
    if history.light != NO_LIGHT && history.m > 0.0 {
        let m = min(history.m, HISTORY_CAP * f32(CANDIDATES));
        let p = target_pdf(history.light, &input);
        reservoir_update(&r, history.light, p * history.w * m, pcg(&rng));
        r.m += m;
    }

    // Resolve the chosen light's weight and queue its visibility ray. The
    // visibility is applied by the resolve pass, never folded into the
    // stored weight: reusing occluded picks with zero weight would darken
    // everything they are merged into.
    // Rays are decided here but queued only once the cell is known to
    // sample this frame, so a skipped cell leaves nothing to trace.
    var unshadowed = vec3<f32>(0.0);
    var point_dir = vec3<f32>(0.0);
    var point_t = 0.0;
    var point_pending = false;
    if r.light != NO_LIGHT {
        let p = target_pdf(r.light, &input);
        let max_weight = MAX_WEIGHT_PER_LIGHT * f32(max(count, 1u));
        r.w = min(select(0.0, r.weight_sum / (r.m * p), p > 0.0 && r.m > 0.0), max_weight);
        if r.w > 0.0 {
            unshadowed = lighting::point_light(r.light, &input, true, true) * r.w;
            let position_radius = view_bindings::clustered_lights.data[r.light].position_radius;
            let to_light = position_radius.xyz - P;
            let dist = length(to_light);
            // The ray stops at the light's radius (at least one voxel), so
            // a bulb modelled inside its own lamp still lights the scene.
            let skip = max(1.0, position_radius.w / voxel_view.voxel_size);
            // Always traced: the ray starts at this sample's point of the
            // cell, and the cell's average over those points is what gives
            // a partly shadowed face its partial visibility.
            point_dir = to_light / dist;
            point_t = dist / voxel_view.voxel_size - skip;
            point_pending = true;
        }
    }

    // The sun: its unshadowed light on a white surface, with the cell's
    // cached visibility if the sun has not moved since, else a ray.
    var sun_dir = vec3<f32>(0.0);
    var sun_tag = 0u;
    if params.sun_up != 0u && view_bindings::lights.n_directional_lights > 0u {
        let to_sun = view_bindings::lights.directional_lights[0].direction_to_light;
        let sun_light = lighting::directional_light(0u, &input, true);
        state.sun_r = sun_light.r;
        state.sun_g = sun_light.g;
        state.sun_b = sun_light.b;
        if dot(to_sun, N) > 0.0 {
            let tag = visibility_tag(0xffffu, to_sun * 64.0);
            var cached = 0u;
            if idx != NO_ENTRY && (light_cache[idx].sun_vis & VIS_TAG_MASK) == tag {
                cached = light_cache[idx].sun_vis;
            }
            if cached != 0u {
                state.sun_ray = RAY_RESOLVED;
                if (cached & VIS_LIT) == 0u {
                    state.sun_r = 0.0;
                    state.sun_g = 0.0;
                    state.sun_b = 0.0;
                }
            } else {
                sun_dir = to_sun;
                sun_tag = tag;
            }
        } else {
            state.sun_ray = RAY_RESOLVED;
            state.sun_r = 0.0;
            state.sun_g = 0.0;
            state.sun_b = 0.0;
        }
    }

    // A settled cell takes its turn every SETTLED_PERIOD frames and is left
    // alone otherwise: nothing is traced or folded in, its averages, display
    // value and frame stamp (merged above) carry over. A sun tag miss means
    // the sun turned, so the cell samples now whatever its turn.
    var bounce_settled = false;
    var settled = false;
    if idx != NO_ENTRY {
        bounce_settled = unpack2x16float(light_cache[idx].indirect_bn).y >= BOUNCE_SETTLED_FRAMES;
        settled = params.settled_skip != 0u
            && bounce_settled
            && light_cache[idx].radiance_stats >= SETTLED_FRAMES
            && sun_tag == 0u;
    }
    if settled && ((params.frame + key.y) % SETTLED_PERIOD) != 0u {
        samples[sample_index] = SampleState(0.0, 0.0, 0.0, NO_ENTRY, NO_ENTRY, 0u, NO_RAY, NO_RAY, 0u, NO_RAY, 0.0, 0.0, 0.0, 0u);
        return vec4(unshadowed, 1.0);
    }

    if point_pending {
        state.point_ray = queue_ray(origin, point_dir, point_t);
    }
    state.unshadowed_r = unshadowed.r;
    state.unshadowed_g = unshadowed.g;
    state.unshadowed_b = unshadowed.b;
    if idx != NO_ENTRY {
        light_cache[idx].light = select(NO_LIGHT, light_id(r.light), r.light != NO_LIGHT);
        light_cache[idx].weight_sum = r.weight_sum;
        light_cache[idx].m = r.m;
        light_cache[idx].w = r.w;
    }
    if sun_tag != 0u {
        state.sun_ray = queue_ray(origin, sun_dir, MAX_SHADOW_T);
        state.sun_tag = sun_tag;
    }

    // One cosine-weighted bounce ray, resolved from the cache where it
    // lands. Once the cell's bounced light has settled, only every other
    // frame traces one; a settled cell on its turn traces every time, as
    // its turns are already rare.
    if bounce_settled && !settled && ((params.frame + u32(cell.x) + u32(cell.z)) & 1u) == 1u {
        samples[sample_index] = state;
        return vec4(unshadowed, 1.0);
    }
    // A fresh cell traces a burst of bounce rays so its sky visibility and
    // bounced light start from several samples rather than one lit-or-dark
    // ray; after that, one ray a frame. The rays are allocated back to back.
    var burst = 1u;
    if idx != NO_ENTRY && unpack2x16float(light_cache[idx].indirect_bn).y == 0.0 {
        burst = FRESH_BOUNCE_RAYS;
    }
    let ray_first = atomicAdd(&queue.count, burst);
    var queued = 0u;
    // Face normals are axis aligned, so any other axis is a tangent.
    let tangent = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(N.x) > 0.5);
    let bitangent = cross(N, tangent);
    for (var k = 0u; k < burst; k++) {
        if ray_first + k >= params.max_rays {
            break;
        }
        var u = u_bounce;
        if k > 0u {
            u = fract(vec2(sobol_owen(sequence + k, 0u, seed), sobol_owen(sequence + k, 1u, seed)) + shift);
        }
        let rad = sqrt(u.x);
        let phi = 6.2831853 * u.y;
        let bounce_dir = tangent * (rad * cos(phi)) + bitangent * (rad * sin(phi)) + N * sqrt(max(1.0 - u.x, 0.0));
        let bin = ray_bin(bounce_dir) * ORIGIN_BUCKETS + origin_bucket(origin);
        atomicAdd(&queue.bin_count[bin], 1u);
        rays[ray_first + k] = Ray(origin, MAX_BOUNCE_T, bounce_dir, bin);
        queued += 1u;
    }
    if queued > 0u {
        state.bounce_ray = ray_first;
        state.bounce_count = queued;
    }

    samples[sample_index] = state;
    return vec4(unshadowed, 1.0);
}
