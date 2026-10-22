import super::voxel_object_trace::objects_occluded;
// Ray tracing for the light cache, in compute: the ReSTIR sampling pass
// writes the rays it wants traced (point light visibility and one bounce
// per sample), this file sorts them into direction bins, traces them in
// that order so neighbouring threads walk the voxel grid together, and
// resolves each sample into the cache. The voxel world is group 0 and the
// sampling buffers group 1.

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
@group(0) @binding(0) var<uniform> voxel_view: VoxelView;
// Chunk slots; `chunks[s]` and `voxels[s * SLOT_WORDS..]` describe slot s.
@group(0) @binding(1) var<storage, read> chunks: array<ChunkMeta>;
@group(0) @binding(2) var<storage, read> voxels: array<u32>;
@group(0) @binding(3) var<storage, read> palette: array<vec4<f32>>;
// Bevy's depth pyramid (hierarchical Z, reverse depth, min-filtered) for
// occlusion culling; a 1x1 zero texture when the view has none.
@group(0) @binding(4) var depth_pyramid: texture_2d<f32>;
// Per-brick visibility from the previous frame, two words per slot.
@group(0) @binding(5) var<storage, read_write> brick_visibility: array<u32>;
// Dense chunk page table over `table_origin`/`table_size`: the slot of each
// chunk coordinate, or NO_CHUNK.
@group(0) @binding(6) var<storage, read> page_table: array<u32>;
// Slots of the resident chunks, one per task workgroup.
@group(0) @binding(7) var<storage, read> active_slots: array<u32>;
// Per slot, 16 words per brick holding one bit per voxel (x + 8 * (y + 8 * z)).
@group(0) @binding(8) var<storage, read> brick_bits: array<u32>;
// Coarse table over 4³-chunk groups of the page table: non-zero where any
// chunk of the group is resident.
@group(0) @binding(9) var<storage, read> group_table: array<u32>;

const NO_CHUNK: u32 = 0xffffffffu;
const CHUNK_SIZE: u32 = 32u;
const PADDED_SIZE: u32 = 34u;
const BRICK_SIZE: u32 = 8u;
const FACES_PER_SLICE: u32 = 64u;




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

@group(1) @binding(0) var<uniform> params: RestirParams;
@group(1) @binding(1) var<storage, read_write> light_cache: array<LightCacheEntry>;
@group(1) @binding(2) var<storage, read_write> samples: array<SampleState>;
@group(1) @binding(3) var<storage, read_write> rays: array<Ray>;
@group(1) @binding(4) var<storage, read_write> queue: RayQueue;
@group(1) @binding(5) var<storage, read_write> sorted: array<u32>;
@group(1) @binding(6) var<storage, read_write> results: array<RayResult>;
@group(1) @binding(7) var<storage, read_write> light_keys: array<LightKey>;
// The cloud shadow map and its repeating sampler.
@group(1) @binding(8) var cloud_shadow: texture_2d<f32>;
@group(1) @binding(9) var cloud_sampler: sampler;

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
// Longest running average of the resolved light, in frames. A lighting
// change fades in over this many frames; change detectors that shrink the
// window were tried and rejected, since a cell that is lit on some samples
// and shadowed on others (and a parent entry fed by many cells) trips them
// and jumps.
const ACCUMULATION: f32 = 256.0;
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
// blended towards its parent. Matches the lighting shader.
const CONFIDENCE: f32 = 8.0;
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

// The cache cell of a surface point at a level: the solid voxel behind the
// point (half a voxel in along its face normal), scaled to the level's cell
// size. At level 0 this is the voxel itself.
fn surface_cell(P: vec3<f32>, N: vec3<f32>, level: i32) -> vec3<i32> {
    return vec3<i32>(floor((P / params.voxel_size - N * 0.5) * exp2(f32(-level))));
}

// A cache entry's index without claiming one, or NO_ENTRY.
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

// Adds a sample to an entry's per-frame sums; the sampling pass folds the
// frame's mean into the running average next frame. An entry's very first
// sample is also written straight into its average, so a freshly revealed
// face shows something this frame instead of black.
fn cache_add(idx: u32, sample: vec3<f32>) {
    if unpack2x16float(light_cache[idx].radiance_bn).y == 0.0 {
        light_cache[idx].radiance_rg = pack2x16float(sample.rg);
        light_cache[idx].radiance_bn = pack2x16float(vec2(sample.b, 1.0));
        if !display_valid(light_keys[idx].display_bn) {
            light_keys[idx].display_rg = pack2x16float(sample.rg);
            light_keys[idx].display_bn = pack_display_bn(sample.b, 1.0, 0.0);
        }
    }
    let s = vec3<u32>(clamp(sample, vec3<f32>(0.0), vec3<f32>(ACC_MAX_SAMPLE)) * ACC_SCALE);
    atomicAdd(&light_cache[idx].acc_r, s.r);
    atomicAdd(&light_cache[idx].acc_g, s.g);
    atomicAdd(&light_cache[idx].acc_b, s.b);
    atomicAdd(&light_cache[idx].acc_n, 1u);
}

fn cache_add_sun(idx: u32, sample: vec3<f32>) {
    if unpack2x16float(light_cache[idx].sun_bn).y == 0.0 {
        light_cache[idx].sun_rg = pack2x16float(sample.rg);
        light_cache[idx].sun_bn = pack2x16float(vec2(sample.b, 1.0));
    }
    let s = vec3<u32>(clamp(sample, vec3<f32>(0.0), vec3<f32>(ACC_MAX_SAMPLE)) * ACC_SCALE);
    atomicAdd(&light_cache[idx].sacc_r, s.r);
    atomicAdd(&light_cache[idx].sacc_g, s.g);
    atomicAdd(&light_cache[idx].sacc_b, s.b);
    atomicAdd(&light_cache[idx].sacc_n, 1u);
}

// `sample` is the mean of `count` bounce rays, `misses` of which reached
// the sky.
fn cache_add_indirect(idx: u32, sample: vec3<f32>, count: u32, misses: u32) {
    if unpack2x16float(light_cache[idx].indirect_bn).y == 0.0 {
        light_cache[idx].indirect_rg = pack2x16float(sample.rg);
        light_cache[idx].indirect_bn = pack2x16float(vec2(sample.b, 1.0));
        light_cache[idx].sky_vn = pack2x16float(vec2(f32(misses) / f32(max(count, 1u)), 1.0));
    }
    let s = vec3<u32>(clamp(sample, vec3<f32>(0.0), vec3<f32>(ACC_MAX_SAMPLE)) * ACC_SCALE) * count;
    atomicAdd(&light_cache[idx].iacc_r, s.r);
    atomicAdd(&light_cache[idx].iacc_g, s.g);
    atomicAdd(&light_cache[idx].iacc_b, s.b);
    atomicAdd(&light_cache[idx].iacc_n, count);
    atomicAdd(&light_cache[idx].vacc_miss, misses * u32(ACC_SCALE));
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

// Cached light (point plus bounced) arriving at a face, shaded for a white
// surface, from the given level blended towards coarser ones while entries
// have few samples. Mirrors the lighting shader's lookup.
fn cached_incoming(P: vec3<f32>, N: vec3<f32>, face: u32, level: i32) -> vec3<f32> {
    // The display value, when the entry has one, is already the blend the
    // lighting pass uses: one probe.
    let direct = cache_find(face_key(surface_cell(P, N, level), face, level));
    if direct != NO_ENTRY {
        let bn = light_keys[direct].display_bn;
        if display_valid(bn) {
            let srg = unpack2x16float(light_cache[direct].sun_rg);
            let sbn = unpack2x16float(light_cache[direct].sun_bn);
            return vec3(unpack2x16float(light_keys[direct].display_rg), display_b(bn))
                + vec3(srg, sbn.x) * cloud_sun(P)
                + queue.sky[face].rgb * display_sky(bn) * cloud_sky(P);
        }
    }
    var point_sum = vec3<f32>(0.0);
    var point_left = 1.0;
    var indirect_sum = vec3<f32>(0.0);
    var indirect_left = 1.0;
    var sky_sum = 0.0;
    var sky_left = 1.0;
    for (var k = level; k <= MAX_LEVEL && (point_left > 0.001 || indirect_left > 0.001); k++) {
        let idx = cache_find(face_key(surface_cell(P, N, k), face, k));
        if idx == NO_ENTRY {
            continue;
        }
        let rg = unpack2x16float(light_cache[idx].radiance_rg);
        let bn = unpack2x16float(light_cache[idx].radiance_bn);
        let w = point_left * min(bn.y / CONFIDENCE, 1.0);
        point_sum += w * vec3(rg, bn.x);
        point_left -= w;
        let irg = unpack2x16float(light_cache[idx].indirect_rg);
        let ibn = unpack2x16float(light_cache[idx].indirect_bn);
        let iw = indirect_left * min(ibn.y / CONFIDENCE, 1.0);
        indirect_sum += iw * vec3(irg, ibn.x);
        indirect_left -= iw;
        let sv = unpack2x16float(light_cache[idx].sky_vn);
        let sw = sky_left * min(sv.y / CONFIDENCE, 1.0);
        sky_sum += sw * sv.x;
        sky_left -= sw;
    }
    // Sky on the face: unoccluded until any entry has sampled it.
    var result = queue.sky[face].rgb * select(1.0, sky_sum / (1.0 - sky_left), sky_left < 0.999) * cloud_sky(P);
    if point_left < 0.999 {
        result += point_sum / (1.0 - point_left);
    }
    if indirect_left < 0.999 {
        result += indirect_sum / (1.0 - indirect_left);
    }
    return result;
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
fn hit_face(dir: vec3<f32>) -> u32 {
    let positive = select(select(dir.z, dir.y, hit_axis == 1u), dir.x, hit_axis == 0u) > 0.0;
    return hit_axis * 2u + select(1u, 0u, positive);
}


// --- Passes ------------------------------------------------------------------

// Turns the bin counts into offsets: one workgroup, each thread summing a
// run of bins, then a prefix over the runs.
const SCAN_THREADS: u32 = 256u;
var<workgroup> run_sums: array<u32, 256>;

@compute @workgroup_size(256)
fn scan(@builtin(local_invocation_index) t: u32) {
    let per_thread = BINS / SCAN_THREADS;
    let first = t * per_thread;
    var sum = 0u;
    for (var b = first; b < first + per_thread; b++) {
        sum += atomicLoad(&queue.bin_count[b]);
    }
    run_sums[t] = sum;
    workgroupBarrier();
    var offset = 0u;
    for (var i = 0u; i < t; i++) {
        offset += run_sums[i];
    }
    for (var b = first; b < first + per_thread; b++) {
        queue.bin_offset[b] = offset;
        offset += atomicLoad(&queue.bin_count[b]);
    }
}

// Places each ray in its bin's range.
@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= min(atomicLoad(&queue.count), params.max_rays) {
        return;
    }
    let bin = rays[i].bin;
    let slot = queue.bin_offset[bin] + atomicAdd(&queue.bin_fill[bin], 1u);
    sorted[slot] = i;
}

// Traces the rays in bin order.
@compute @workgroup_size(64)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= min(atomicLoad(&queue.count), params.max_rays) {
        return;
    }
    let ray_index = sorted[i];
    let ray = rays[ray_index];
    var result = RayResult(vec3<i32>(0), 0u);
    if ray_hit(ray.origin, ray.dir, ray.max_t) {
        result = RayResult(hit_cell, hit_axis | HIT);
    }
    // Moving bodies occlude light and sky; bounce colour still comes from terrain.
    if objects_occluded(ray.origin, ray.dir, ray.max_t, params.voxel_size) {
        result = RayResult(vec3<i32>(0), HIT | 0x200u);
    }
    results[ray_index] = result;
}

// Face index (-X, +X, -Y, +Y, -Z, +Z) a ray along `dir` entered the voxel
// it stopped in.
fn entered_face(dir: vec3<f32>, axis: u32) -> u32 {
    let positive = select(select(dir.z, dir.y, axis == 1u), dir.x, axis == 0u) > 0.0;
    return axis * 2u + select(1u, 0u, positive);
}

// Light leaving the voxel face a bounce ray stopped in, from the cache,
// coloured by that voxel; nothing if it stopped nowhere (the caller counts
// the miss as sky visibility).
fn bounce_light(ray: Ray, result: RayResult) -> vec3<f32> {
    if (result.axis_hit & HIT) == 0u || (result.axis_hit & 0x200u) != 0u {
        return vec3<f32>(0.0);
    }
    let entry = voxel_palette_entry(result.cell);
    let face = entered_face(ray.dir, result.axis_hit & 0xffu);
    let hit_normal = FACE_NORMALS[face];
    // Centre of the face that was hit, and how far away it is in voxels.
    let hit_point = (vec3<f32>(result.cell) + 0.5 + 0.5 * hit_normal) * params.voxel_size;
    let distance = length(hit_point / params.voxel_size - ray.origin);
    let level = clamp(i32(floor(log2(max(distance, 1.0) / 8.0))), 0, MAX_LEVEL);
    let incoming = cached_incoming(hit_point, hit_normal, face, level);
    // Emission is left out: the scene's point lights already stand for the
    // bulbs, so bouncing their glow as well would count them twice, and a
    // rare ray into a bulb would drop a firefly into the average.
    return entry.rgb * incoming;
}

// Applies the traced visibility to each sample and folds the results into
// the cache.
@compute @workgroup_size(64)
fn resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= params.sample_total {
        return;
    }
    let state = samples[i];
    if state.entry == NO_ENTRY && state.parent == NO_ENTRY {
        return;
    }
    var point = vec3(state.unshadowed_r, state.unshadowed_g, state.unshadowed_b);
    if state.point_ray == NO_RAY {
        point = vec3<f32>(0.0);
    } else if state.point_ray != RAY_RESOLVED && (results[state.point_ray].axis_hit & HIT) != 0u {
        point = vec3<f32>(0.0);
    }
    var bounce = vec3<f32>(0.0);
    var bounces = 0u;
    var misses = 0u;
    if state.bounce_ray != NO_RAY {
        for (var k = 0u; k < state.bounce_count; k++) {
            let ray = state.bounce_ray + k;
            if (results[ray].axis_hit & HIT) == 0u {
                misses += 1u;
            } else {
                bounce += bounce_light(rays[ray], results[ray]);
            }
        }
        bounces = state.bounce_count;
        bounce /= f32(max(bounces, 1u));
    }
    var sun = vec3(state.sun_r, state.sun_g, state.sun_b);
    var sun_sampled = state.sun_ray != NO_RAY;
    var sun_lit = true;
    if sun_sampled && state.sun_ray != RAY_RESOLVED {
        sun_lit = (results[state.sun_ray].axis_hit & HIT) == 0u;
        if !sun_lit {
            sun = vec3<f32>(0.0);
        }
    }
    if state.entry != NO_ENTRY {
        cache_add(state.entry, point);
        if bounces > 0u {
            cache_add_indirect(state.entry, bounce, bounces, misses);
        }
        if sun_sampled {
            cache_add_sun(state.entry, sun);
            if state.sun_tag != 0u && state.sun_ray != RAY_RESOLVED {
                light_cache[state.entry].sun_vis = state.sun_tag | select(0u, VIS_LIT, sun_lit);
            }
        }
    }
    // The parent is fed from the entry's frame mean when it merges.
}
