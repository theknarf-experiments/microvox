import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::render::{
    mesh_view_bindings::view,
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


const FACE_NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);

// Nudge past a cell boundary when entering the next traversal level.
const EPS: f32 = 1e-3;
// Longest primary ray, in voxels.
const MAX_PRIMARY_T: f32 = 4096.0;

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

struct ProbeOutput {
    @location(0) gbuffer: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

// The G-buffer of a lighting view, traced instead of rasterized: one
// primary ray per pixel through the voxel world, writing what the mesh
// passes would (palette colour, face and emission level; depth in the
// view's projection). A lighting view is small, so a few thousand rays
// cost far less than drawing every brick around the player.
@fragment
fn fragment(in: FullscreenVertexOutput) -> ProbeOutput {
    let ndc = frag_coord_to_ndc(vec4(in.position.xy, 1.0, 1.0));
    let near = position_ndc_to_world(ndc);
    let camera = view.world_position;
    let dir = normalize(near - camera);
    let origin = camera / voxel_view.voxel_size;
    var out: ProbeOutput;
    out.gbuffer = vec4<f32>(0.0);
    out.depth = 0.0;
    if !ray_hit(origin, dir, MAX_PRIMARY_T) {
        return out;
    }
    let face = entered_face(dir, hit_axis);
    let axis = hit_axis;
    // Where the ray crosses the face it entered through.
    let plane = f32(hit_cell[axis]) + select(1.0, 0.0, dir[axis] > 0.0);
    let t = (plane - origin[axis]) / dir[axis];
    let world = (origin + dir * t) * voxel_view.voxel_size;
    let entry = voxel_palette_entry(hit_cell);
    let code = face + 1u + 8u * emission_level(entry.a);
    out.gbuffer = vec4(entry.rgb, f32(code) / 255.0);
    let clip = view.clip_from_world * vec4(world, 1.0);
    out.depth = clamp(clip.z / clip.w, 0.0, 1.0);
    return out;
}
