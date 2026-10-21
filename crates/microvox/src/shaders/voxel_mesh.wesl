enable wgpu_mesh_shader;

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
// Words of the level-1 mip volume (18³ bytes); level 2 follows it.
const MIP1_WORDS: u32 = 1458u;

// Outputs are kept small on purpose: Metal caps mesh shader output at 16 KB
// per workgroup and smaller outputs let more workgroups run at once. World
// position is rebuilt from depth in the fragment shader.
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

struct PrimitiveOutput {
    @builtin(triangle_indices) indices: vec3<u32>,
    @builtin(cull_primitive) cull: bool,
    // Palette color as packed RGBA8, and the face direction index (0..6)
    // with the emission level in bits 3 and up.
    @per_primitive @location(1) @interpolate(flat) color: u32,
    @per_primitive @location(2) @interpolate(flat) face: u32,
}

struct MeshOutput {
    @builtin(vertices) vertices: array<VertexOutput, 256>,
    @builtin(primitives) primitives: array<PrimitiveOutput, 128>,
    @builtin(vertex_count) vertex_count: u32,
    @builtin(primitive_count) primitive_count: u32,
}

var<workgroup> mesh_output: MeshOutput;
var<task_payload> payload: TaskPayload;

// First mesh-workgroup slice belonging to `brick`.
fn slice_start(brick: u32) -> u32 {
    return (payload.slices_before[brick >> 1u] >> (16u * (brick & 1u))) & 0xffffu;
}
var<workgroup> face_counts: array<u32, 64>;
// The brick's voxels (8³ at level 0, 4³ or 2³ at the mip levels) plus a
// one-voxel border, loaded once so neighbor tests hit workgroup memory
// instead of the chunk. Stored as up to 100 rows (y, z) of 12 bytes (three
// words) holding up to 10 voxels along x; `cache_size` is the edge actually
// used at the brick's level.
const CACHE_ROW_WORDS: u32 = 3u;
var<workgroup> brick_cache: array<u32, 300>;
var<workgroup> group_sums: array<u32, 8>;

const FACE_NORMALS = array<vec3<i32>, 6>(
    vec3<i32>(-1, 0, 0), vec3<i32>(1, 0, 0),
    vec3<i32>(0, -1, 0), vec3<i32>(0, 1, 0),
    vec3<i32>(0, 0, -1), vec3<i32>(0, 0, 1),
);

// Reads a voxel from the cached brick neighborhood (0..cache_size per
// axis; 1..cache_size - 1 is the brick itself).
fn cached_voxel(p: vec3<i32>, cache_size: u32) -> u32 {
    let row = u32(p.y) + cache_size * u32(p.z);
    let word = brick_cache[CACHE_ROW_WORDS * row + (u32(p.x) >> 2u)];
    return (word >> (8u * (u32(p.x) & 3u))) & 0xffu;
}

// Whether a voxel value is part of the opaque set: non-empty and below the
// chunk's first glass value. Matches `count_faces` in chunk.rs.
fn is_solid(v: u32, glass_start: u32) -> bool {
    return v != 0u && v < glass_start;
}

// Whether voxel `v` shows a face toward its neighbour `n`: an opaque voxel
// toward anything not opaque, or, in the glass pass, a glass voxel toward
// an empty one. Matches `count_faces` in chunk.rs.
fn face_visible(v: u32, n: u32, glass_start: u32) -> bool {
    var visible = is_solid(v, glass_start) && !is_solid(n, glass_start);
    @if(GLASS) {
        visible = v >= glass_start && n == 0u;
    }
    return visible;
}

// Fills `brick_cache` cooperatively, one row of `cache_size` voxels per
// thread pass: four contiguous words cover the row at any byte alignment.
// `cache_origin` is the coordinate of the cache's corner in the level's
// padded volume (edge `padded_size`) that starts at word `volume_offset`.
fn load_brick_cache(volume_offset: u32, padded_size: u32, cache_size: u32, cache_origin: vec3<i32>, t: u32) {
    for (var row = t; row < cache_size * cache_size; row += 64u) {
        let y = cache_origin.y + i32(row % cache_size);
        let z = cache_origin.z + i32(row / cache_size);
        let first = u32(cache_origin.x) + padded_size * (u32(y) + padded_size * u32(z));
        let base = volume_offset + (first >> 2u);
        let shift = 8u * (first & 3u);
        let w0 = voxels[base];
        let w1 = voxels[base + 1u];
        let w2 = voxels[base + 2u];
        let w3 = voxels[base + 3u];
        // Shift the 16 loaded bytes down so the row's first voxel is byte 0.
        var r0 = w0 >> shift;
        var r1 = w1 >> shift;
        var r2 = w2 >> shift;
        if shift != 0u {
            r0 |= w1 << (32u - shift);
            r1 |= w2 << (32u - shift);
            r2 |= w3 << (32u - shift);
        }
        brick_cache[CACHE_ROW_WORDS * row] = r0;
        brick_cache[CACHE_ROW_WORDS * row + 1u] = r1;
        brick_cache[CACHE_ROW_WORDS * row + 2u] = r2;
    }
}

// Exclusive prefix sum of `face_counts` for thread `t`, returning
// (start, total). Three short passes instead of a 64-entry serial loop.
fn exclusive_scan(t: u32) -> vec2<u32> {
    if t < 8u {
        var sum = 0u;
        for (var i = 0u; i < 8u; i++) {
            sum += face_counts[8u * t + i];
        }
        group_sums[t] = sum;
    }
    workgroupBarrier();
    var start = 0u;
    var total = 0u;
    for (var g = 0u; g < 8u; g++) {
        let sum = group_sums[g];
        start += select(0u, sum, g < (t >> 3u));
        total += sum;
    }
    for (var i = t & ~7u; i < t; i++) {
        start += face_counts[i];
    }
    return vec2(start, total);
}

// How far a quad is grown past its voxel edges within its plane, in voxels.
// Neighbouring quads are coplanar but, because runs merge, often meet at
// T-junctions rather than at shared vertices, and the rasterizer is only
// watertight across identical edges. Without the overlap, hairline cracks
// let the background through as isolated pixels that flicker as the view
// moves. The overlap hides inside neighbouring solids at concave edges and
// protrudes a fraction of a voxel at convex ones.
const EDGE_PAD: f32 = 1.0 / 256.0;

// Whether quads may merge along x and grow by EDGE_PAD. The glass pass
// blends, so overlapping quads would tint and reflect twice along every
// seam; its quads stay one voxel each, which share exact edges with their
// neighbours and need no overlap to be watertight.
fn quads_overlap() -> bool {
    var overlap = true;
    @if(GLASS) {
        overlap = false;
    }
    return overlap;
}

// Emission strength quantized for the G-buffer: level 0 is none, otherwise
// strength 2^(level / 2). Matches the lighting shader and the voxelizer.
fn emission_level(strength: f32) -> u32 {
    if strength < 1.0 {
        return 0u;
    }
    return clamp(u32(round(2.0 * log2(strength))), 1u, 31u);
}

// Emits one quad covering `run` voxels along x (only valid for faces whose
// normal is not along x), starting at the voxel at `voxel_min` (in voxels of
// edge `size` from the chunk origin; at a mip level both are the level's).
// The primitive's `face` carries the emission level in its upper bits.
fn emit_face(slot: u32, origin: vec3<f32>, size: f32, voxel_min: vec3<i32>, run: u32, face: u32, color: u32, level: u32) {
    let axis = face >> 1u;
    let positive = (face & 1u) == 1u;
    let a1 = (axis + 1u) % 3u;
    let a2 = (axis + 2u) % 3u;

    // Corner coordinates stay integers until the final scale, so quads that
    // share a corner compute the same position bit for bit.
    var lo = voxel_min;
    var hi = voxel_min + vec3<i32>(i32(run), 1, 1);
    if positive {
        lo[axis] = hi[axis];
    } else {
        hi[axis] = lo[axis];
    }
    var pad = vec3<f32>(select(0.0, EDGE_PAD, quads_overlap()));
    pad[axis] = 0.0;
    let p_lo = origin + (vec3<f32>(lo) - pad) * size;
    let p_hi = origin + (vec3<f32>(hi) + pad) * size;
    var c1 = p_lo;
    c1[a1] = p_hi[a1];
    var c3 = p_lo;
    c3[a2] = p_hi[a2];
    var corners = array<vec3<f32>, 4>(p_lo, c1, p_hi, c3);

    let vi = slot * 4u;
    for (var k = 0u; k < 4u; k++) {
        mesh_output.vertices[vi + k].position = voxel_view.clip_from_world * vec4(corners[k], 1.0);
    }

    // Counter-clockwise seen from outside the voxel.
    var tri0 = vec3<u32>(vi, vi + 1u, vi + 2u);
    var tri1 = vec3<u32>(vi, vi + 2u, vi + 3u);
    if !positive {
        tri0 = vec3<u32>(vi, vi + 2u, vi + 1u);
        tri1 = vec3<u32>(vi, vi + 3u, vi + 2u);
    }
    let pi = slot * 2u;
    mesh_output.primitives[pi].indices = tri0;
    mesh_output.primitives[pi].cull = false;
    let face_code = face | (level << 3u);
    mesh_output.primitives[pi].color = color;
    mesh_output.primitives[pi].face = face_code;
    mesh_output.primitives[pi + 1u].indices = tri1;
    mesh_output.primitives[pi + 1u].cull = false;
    mesh_output.primitives[pi + 1u].color = color;
    mesh_output.primitives[pi + 1u].face = face_code;
}

// One workgroup per 64-face slice of a brick; thread t owns the voxels of
// the brick's row (y = t % edge, z = t / edge) at the brick's LOD level,
// where the edge is 8, 4 or 2 voxels.
@mesh(mesh_output)
@payload(payload)
@workgroup_size(64)
fn mesh(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) t: u32,
) {
    let slice_id = workgroup_id.x;

    // The brick is the last one whose first slice is at or before ours.
    var brick = 0u;
    for (var b = 0u; b < 64u; b++) {
        if slice_start(b) <= slice_id {
            brick = b;
        }
    }
    let slice = slice_id - slice_start(brick);
    let face_begin = slice * FACES_PER_SLICE;
    let face_end = face_begin + FACES_PER_SLICE;

    let chunk_index = payload.chunk_index;
    let brick_byte = (payload.dir_masks[brick >> 2u] >> (8u * (brick & 3u))) & 0xffu;
    let dir_mask = brick_byte & 0x3fu;
    let level = brick_byte >> 6u;
    // The level's volume, voxel edge and brick edge; all uniform across the
    // workgroup.
    var volume_offset = chunks[chunk_index].data_offset;
    if level == 1u {
        volume_offset = chunks[chunk_index].lod_offset;
    } else if level == 2u {
        volume_offset = chunks[chunk_index].lod_offset + MIP1_WORDS;
    }
    let padded_size = (CHUNK_SIZE >> level) + 2u;
    let edge = BRICK_SIZE >> level;
    let cache_size = edge + 2u;
    let palette_offset = chunks[chunk_index].palette_offset;
    // Glass values count as empty at level 0 (the glass pass draws them);
    // the mip levels have them folded in as solid.
    let glass_start = select(256u, chunks[chunk_index].glass_start, level == 0u);
    let origin = chunks[chunk_index].origin;
    let voxel_size = voxel_view.voxel_size * f32(1u << level);
    let brick_origin = vec3<i32>(i32(brick & 3u), i32((brick >> 2u) & 3u), i32(brick >> 4u)) * i32(edge);
    // Brick voxel (0,0,0) sits at padded coordinate brick_origin + 1, so the
    // cache (which starts one voxel earlier) begins at brick_origin.
    load_brick_cache(volume_offset, padded_size, cache_size, brick_origin, t);
    workgroupBarrier();
    let owns_row = t < edge * edge;
    let row = vec3<i32>(0, i32(t % edge), i32(t / edge));

    // Pass 1: count this thread's quads. Consecutive visible faces along x
    // with the same direction and color merge into one quad, except faces
    // whose normal is along x (those are not coplanar). Shadow passes ignore
    // color. Quads never exceed faces, so the per-brick face counts the task
    // shader sliced by remain valid upper bounds.
    var my_count = 0u;
    for (var f = 0u; f < 6u; f++) {
        if (dir_mask & (1u << f)) == 0u || !owns_row {
            continue;
        }
        let mergeable = f >= 2u && quads_overlap();
        var run_color = 0u;
        for (var k = 0; k < i32(edge); k++) {
            let p = row + vec3<i32>(k, 0, 0) + vec3<i32>(1);
            let v = cached_voxel(p, cache_size);
            let visible = face_visible(v, cached_voxel(p + FACE_NORMALS[f], cache_size), glass_start);
            let key = select(0u, v, visible);
            if visible && !(mergeable && key == run_color) {
                my_count += 1u;
            }
            run_color = key;
        }
    }
    face_counts[t] = my_count;
    workgroupBarrier();

    let scan = exclusive_scan(t);
    let my_start = scan.x;
    let total = scan.y;
    let emitted = clamp(total, face_begin, face_end) - face_begin;
    if t == 0u {
        mesh_output.vertex_count = emitted * 4u;
        mesh_output.primitive_count = emitted * 2u;
    }

    // Pass 2: emit the quads that fall into this slice, enumerated exactly
    // as they were counted.
    var g = my_start;
    if !owns_row || g >= face_end || g + my_count <= face_begin {
        return;
    }
    for (var f = 0u; f < 6u; f++) {
        if (dir_mask & (1u << f)) == 0u {
            continue;
        }
        let mergeable = f >= 2u && quads_overlap();
        var run_color = 0u;
        var run_start = 0;
        var run_len = 0u;
        var run_voxel = 0u;
        for (var k = 0; k <= i32(edge); k++) {
            var visible = false;
            var v = 0u;
            var key = 0u;
            if k < i32(edge) {
                let p = row + vec3<i32>(k, 0, 0) + vec3<i32>(1);
                v = cached_voxel(p, cache_size);
                visible = face_visible(v, cached_voxel(p + FACE_NORMALS[f], cache_size), glass_start);
                key = select(0u, v, visible);
            }
            let continues = visible && mergeable && key == run_color && run_len > 0u;
            if continues {
                run_len += 1u;
                continue;
            }
            // Close the previous run, if any.
            if run_len > 0u {
                if g >= face_begin && g < face_end {
                    let voxel_min = brick_origin + row + vec3<i32>(run_start, 0, 0);
                    let entry = palette[palette_offset + run_voxel - 1u];
                    // A glass entry's fourth component is minus its
                    // transmittance; the glass pass carries it in alpha.
                    let color = pack4x8unorm(vec4(entry.rgb, clamp(-entry.a, 0.0, 1.0)));
                    emit_face(g - face_begin, origin, voxel_size, voxel_min, run_len, f, color, emission_level(entry.a));
                }
                g += 1u;
            }
            // Start a new run.
            run_len = select(0u, 1u, visible);
            run_start = k;
            run_voxel = v;
            run_color = key;
        }
    }
}
