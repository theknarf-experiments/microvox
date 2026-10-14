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

// The main pipeline binds Bevy's mesh-view bind groups at 0 and 1, the
// depth-only shadow pipeline has no view bind groups.
@if(SHADOW_PASS) @group(0) @binding(0) var<uniform> voxel_view: VoxelView;
@else @group(2) @binding(0) var<uniform> voxel_view: VoxelView;
// Chunk slots; `chunks[s]` and `voxels[s * PADDED_WORDS..]` describe slot s.
@if(SHADOW_PASS) @group(0) @binding(1) var<storage, read> chunks: array<ChunkMeta>;
@else @group(2) @binding(1) var<storage, read> chunks: array<ChunkMeta>;
@if(SHADOW_PASS) @group(0) @binding(2) var<storage, read> voxels: array<u32>;
@else @group(2) @binding(2) var<storage, read> voxels: array<u32>;
@if(SHADOW_PASS) @group(0) @binding(3) var<storage, read> palette: array<vec4<f32>>;
@else @group(2) @binding(3) var<storage, read> palette: array<vec4<f32>>;
// Bevy's depth pyramid (hierarchical Z, reverse depth, min-filtered) for
// occlusion culling; a 1x1 zero texture when the view has none.
@if(SHADOW_PASS) @group(0) @binding(4) var depth_pyramid: texture_2d<f32>;
@else @group(2) @binding(4) var depth_pyramid: texture_2d<f32>;
// Per-brick visibility from the previous frame, two words per slot.
@if(SHADOW_PASS) @group(0) @binding(5) var<storage, read_write> brick_visibility: array<u32>;
@else @group(2) @binding(5) var<storage, read_write> brick_visibility: array<u32>;
// Dense chunk page table over `table_origin`/`table_size`: the slot of each
// chunk coordinate, or NO_CHUNK.
@if(SHADOW_PASS) @group(0) @binding(6) var<storage, read> page_table: array<u32>;
@else @group(2) @binding(6) var<storage, read> page_table: array<u32>;
// Slots of the resident chunks, one per task workgroup.
@if(SHADOW_PASS) @group(0) @binding(7) var<storage, read> active_slots: array<u32>;
@else @group(2) @binding(7) var<storage, read> active_slots: array<u32>;

const NO_CHUNK: u32 = 0xffffffffu;
const CHUNK_SIZE: u32 = 32u;
const PADDED_SIZE: u32 = 34u;
const BRICK_SIZE: u32 = 8u;
const FACES_PER_SLICE: u32 = 64u;

// Outputs are kept small on purpose: Metal caps mesh shader output at 16 KB
// per workgroup and smaller outputs let more workgroups run at once. World
// position is rebuilt from depth in the fragment shader.
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

struct PrimitiveOutput {
    @builtin(triangle_indices) indices: vec3<u32>,
    @builtin(cull_primitive) cull: bool,
    // Palette color as packed RGBA8 and the face direction index (0..6).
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
// The brick's 8³ voxels plus a one-voxel border, loaded once so neighbor
// tests hit workgroup memory instead of the chunk. Stored as 100 rows
// (y, z) of 12 bytes (three words) holding the 10 voxels along x.
const CACHE_SIZE: u32 = 10u;
const CACHE_ROW_WORDS: u32 = 3u;
var<workgroup> brick_cache: array<u32, 300>;
var<workgroup> group_sums: array<u32, 8>;

const FACE_NORMALS = array<vec3<i32>, 6>(
    vec3<i32>(-1, 0, 0), vec3<i32>(1, 0, 0),
    vec3<i32>(0, -1, 0), vec3<i32>(0, 1, 0),
    vec3<i32>(0, 0, -1), vec3<i32>(0, 0, 1),
);

// Reads a voxel from the padded 34³ chunk grid.
fn voxel_at(data_offset: u32, p: vec3<i32>) -> u32 {
    let i = u32(p.x) + PADDED_SIZE * (u32(p.y) + PADDED_SIZE * u32(p.z));
    let word = voxels[data_offset + (i >> 2u)];
    return (word >> (8u * (i & 3u))) & 0xffu;
}

// Reads a voxel from the cached 10³ brick neighborhood (0..10 per axis;
// 1..9 is the brick itself).
fn cached_voxel(p: vec3<i32>) -> u32 {
    let row = u32(p.y) + CACHE_SIZE * u32(p.z);
    let word = brick_cache[CACHE_ROW_WORDS * row + (u32(p.x) >> 2u)];
    return (word >> (8u * (u32(p.x) & 3u))) & 0xffu;
}

// Fills `brick_cache` cooperatively, one row of 10 voxels per thread pass:
// four contiguous chunk words cover the row at any byte alignment.
// `cache_origin` is the padded-chunk coordinate of the cache's corner.
fn load_brick_cache(data_offset: u32, cache_origin: vec3<i32>, t: u32) {
    for (var row = t; row < CACHE_SIZE * CACHE_SIZE; row += 64u) {
        let y = cache_origin.y + i32(row % CACHE_SIZE);
        let z = cache_origin.z + i32(row / CACHE_SIZE);
        let first = u32(cache_origin.x) + PADDED_SIZE * (u32(y) + PADDED_SIZE * u32(z));
        let base = data_offset + (first >> 2u);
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

// Emits one quad covering `run` voxels along x (only valid for faces whose
// normal is not along x), starting at the voxel whose minimum corner is
// `voxel_min`.
fn emit_face(slot: u32, voxel_min: vec3<f32>, size: f32, run: u32, face: u32, color: u32) {
    let axis = face >> 1u;
    let positive = (face & 1u) == 1u;

    var normal = vec3<f32>(0.0);
    normal[axis] = select(-1.0, 1.0, positive);
    let extent = vec3(size * f32(run), size, size);
    var u = vec3<f32>(0.0);
    u[(axis + 1u) % 3u] = extent[(axis + 1u) % 3u];
    var v = vec3<f32>(0.0);
    v[(axis + 2u) % 3u] = extent[(axis + 2u) % 3u];

    let base = voxel_min + select(vec3<f32>(0.0), normal * size, positive);
    var corners = array<vec3<f32>, 4>(base, base + u, base + u + v, base + v);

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
    mesh_output.primitives[pi].color = color;
    mesh_output.primitives[pi].face = face;
    mesh_output.primitives[pi + 1u].indices = tri1;
    mesh_output.primitives[pi + 1u].cull = false;
    mesh_output.primitives[pi + 1u].color = color;
    mesh_output.primitives[pi + 1u].face = face;
}

// One workgroup per 64-face slice of a brick; thread t owns the 8 voxels
// of the brick's row (y = t & 7, z = t >> 3).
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
    let dir_mask = (payload.dir_masks[brick >> 2u] >> (8u * (brick & 3u))) & 0x3fu;
    let data_offset = chunks[chunk_index].data_offset;
    let palette_offset = chunks[chunk_index].palette_offset;
    let origin = chunks[chunk_index].origin;
    let voxel_size = voxel_view.voxel_size;
    let brick_origin = vec3<i32>(i32(brick & 3u), i32((brick >> 2u) & 3u), i32(brick >> 4u)) * i32(BRICK_SIZE);
    // Brick voxel (0,0,0) sits at padded coordinate brick_origin + 1, so the
    // cache (which starts one voxel earlier) begins at brick_origin.
    load_brick_cache(data_offset, brick_origin, t);
    workgroupBarrier();
    let row = vec3<i32>(0, i32(t & 7u), i32(t >> 3u));

    // Pass 1: count this thread's quads. Consecutive visible faces along x
    // with the same direction and color merge into one quad, except faces
    // whose normal is along x (those are not coplanar). Shadow passes ignore
    // color. Quads never exceed faces, so the per-brick face counts the task
    // shader sliced by remain valid upper bounds.
    var my_count = 0u;
    for (var f = 0u; f < 6u; f++) {
        if (dir_mask & (1u << f)) == 0u {
            continue;
        }
        let mergeable = f >= 2u;
        var run_color = 0u;
        for (var k = 0; k < 8; k++) {
            let p = row + vec3<i32>(k, 0, 0) + vec3<i32>(1);
            let v = cached_voxel(p);
            let visible = v != 0u && cached_voxel(p + FACE_NORMALS[f]) == 0u;
            var key = select(0u, v, visible);
            @if(SHADOW_PASS) {
                key = u32(visible);
            }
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
    if g >= face_end || g + my_count <= face_begin {
        return;
    }
    for (var f = 0u; f < 6u; f++) {
        if (dir_mask & (1u << f)) == 0u {
            continue;
        }
        let mergeable = f >= 2u;
        var run_color = 0u;
        var run_start = 0;
        var run_len = 0u;
        var run_voxel = 0u;
        for (var k = 0; k <= 8; k++) {
            var visible = false;
            var v = 0u;
            var key = 0u;
            if k < 8 {
                let p = row + vec3<i32>(k, 0, 0) + vec3<i32>(1);
                v = cached_voxel(p);
                visible = v != 0u && cached_voxel(p + FACE_NORMALS[f]) == 0u;
                key = select(0u, v, visible);
                @if(SHADOW_PASS) {
                    key = u32(visible);
                }
            }
            let continues = visible && mergeable && key == run_color && run_len > 0u;
            if continues {
                run_len += 1u;
                continue;
            }
            // Close the previous run, if any.
            if run_len > 0u {
                if g >= face_begin && g < face_end {
                    let p0 = row + vec3<i32>(run_start, 0, 0);
                    let voxel_min = origin + vec3<f32>(brick_origin + p0) * voxel_size;
                    let color = pack4x8unorm(palette[palette_offset + run_voxel - 1u]);
                    emit_face(g - face_begin, voxel_min, voxel_size, run_len, f, color);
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
