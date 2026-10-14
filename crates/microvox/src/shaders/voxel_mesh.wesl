enable wgpu_mesh_shader;

// Shared bindings. Duplicated verbatim in every microvox shader; keep in sync
// with `VoxelViewUniform` and `ChunkMetaGpu` in render.rs.

struct VoxelView {
    clip_from_world: mat4x4<f32>,
    camera_position: vec3<f32>,
    max_mesh_workgroups: u32,
    // Direction the view looks along (used for orthographic views).
    view_forward: vec3<f32>,
    chunk_count: u32,
    orthographic: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct ChunkMeta {
    // World position of the chunk's first interior voxel corner.
    origin: vec3<f32>,
    voxel_size: f32,
    // Offset into `voxels`, in u32 words.
    data_offset: u32,
    // Offset into `palette`, in entries.
    palette_offset: u32,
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
// Per-brick visibility from the previous frame, two words per chunk.
@if(SHADOW_PASS) @group(0) @binding(5) var<storage, read_write> brick_visibility: array<u32>;
@else @group(2) @binding(5) var<storage, read_write> brick_visibility: array<u32>;

const CHUNK_SIZE: u32 = 32u;
const PADDED_SIZE: u32 = 34u;
const BRICK_SIZE: u32 = 8u;
const FACES_PER_SLICE: u32 = 64u;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
}

struct PrimitiveOutput {
    @builtin(triangle_indices) indices: vec3<u32>,
    @builtin(cull_primitive) cull: bool,
    @per_primitive @location(1) color: vec4<f32>,
    @per_primitive @location(2) normal: vec3<f32>,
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

fn emit_face(slot: u32, voxel_min: vec3<f32>, size: f32, face: u32, color: vec4<f32>) {
    let axis = face >> 1u;
    let positive = (face & 1u) == 1u;

    var normal = vec3<f32>(0.0);
    normal[axis] = select(-1.0, 1.0, positive);
    var u = vec3<f32>(0.0);
    u[(axis + 1u) % 3u] = size;
    var v = vec3<f32>(0.0);
    v[(axis + 2u) % 3u] = size;

    let base = voxel_min + select(vec3<f32>(0.0), normal * size, positive);
    var corners = array<vec3<f32>, 4>(base, base + u, base + u + v, base + v);

    let vi = slot * 4u;
    for (var k = 0u; k < 4u; k++) {
        mesh_output.vertices[vi + k].position = voxel_view.clip_from_world * vec4(corners[k], 1.0);
        mesh_output.vertices[vi + k].world_position = corners[k];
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
    mesh_output.primitives[pi].normal = normal;
    mesh_output.primitives[pi + 1u].indices = tri1;
    mesh_output.primitives[pi + 1u].cull = false;
    mesh_output.primitives[pi + 1u].color = color;
    mesh_output.primitives[pi + 1u].normal = normal;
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
    let voxel_size = chunks[chunk_index].voxel_size;
    let brick_origin = vec3<i32>(i32(brick & 3u), i32((brick >> 2u) & 3u), i32(brick >> 4u)) * i32(BRICK_SIZE);
    let row = vec3<i32>(0, i32(t & 7u), i32(t >> 3u));

    // Pass 1: count this thread's visible faces.
    var my_count = 0u;
    for (var k = 0; k < 8; k++) {
        let p = brick_origin + row + vec3<i32>(k, 0, 0) + vec3<i32>(1);
        if voxel_at(data_offset, p) == 0u {
            continue;
        }
        for (var f = 0u; f < 6u; f++) {
            if (dir_mask & (1u << f)) == 0u {
                continue;
            }
            my_count += u32(voxel_at(data_offset, p + FACE_NORMALS[f]) == 0u);
        }
    }
    face_counts[t] = my_count;
    workgroupBarrier();

    var my_start = 0u;
    for (var i = 0u; i < t; i++) {
        my_start += face_counts[i];
    }
    var total = my_start;
    for (var i = t; i < 64u; i++) {
        total += face_counts[i];
    }
    let emitted = clamp(total, face_begin, face_end) - face_begin;
    if t == 0u {
        mesh_output.vertex_count = emitted * 4u;
        mesh_output.primitive_count = emitted * 2u;
    }

    // Pass 2: emit the faces that fall into this slice.
    var g = my_start;
    if g >= face_end || g + my_count <= face_begin {
        return;
    }
    for (var k = 0; k < 8; k++) {
        let p = brick_origin + row + vec3<i32>(k, 0, 0) + vec3<i32>(1);
        let v = voxel_at(data_offset, p);
        if v == 0u {
            continue;
        }
        let color = palette[palette_offset + v - 1u];
        let voxel_min = origin + vec3<f32>(p - vec3<i32>(1)) * voxel_size;
        for (var f = 0u; f < 6u; f++) {
            if (dir_mask & (1u << f)) == 0u {
                continue;
            }
            if voxel_at(data_offset, p + FACE_NORMALS[f]) != 0u {
                continue;
            }
            if g >= face_begin && g < face_end {
                emit_face(g - face_begin, voxel_min, voxel_size, f, color);
            }
            g += 1u;
        }
    }
}
