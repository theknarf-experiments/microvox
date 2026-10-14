enable wgpu_mesh_shader;

// Shared bindings. Duplicated verbatim in every microvox shader; keep in sync
// with `VoxelViewUniform` and `ChunkMetaGpu` in render.rs.

struct VoxelView {
    clip_from_world: mat4x4<f32>,
    camera_position: vec3<f32>,
    max_mesh_workgroups: u32,
    chunk_count: u32,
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
    // Visible faces per 8³ brick, indexed bx + 4 * (by + 4 * bz).
    brick_faces: array<u32, 64>,
}

// Cumulative mesh-workgroup (64-face slice) offsets per brick, packed as
// two u16 per u32. Keep this small: it is copied to every mesh workgroup.
struct TaskPayload {
    chunk_index: u32,
    slices_before: array<u32, 32>,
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

const CHUNK_SIZE: u32 = 32u;
const PADDED_SIZE: u32 = 34u;
const BRICK_SIZE: u32 = 8u;
const FACES_PER_SLICE: u32 = 64u;

var<task_payload> payload: TaskPayload;
var<workgroup> slice_counts: array<u32, 64>;
var<workgroup> total_slices: u32;

// True when the axis-aligned box is at least partly inside the view frustum.
// Conservative: a box is culled only if all eight corners are outside the
// same clip plane.
fn box_visible(min_w: vec3<f32>, max_w: vec3<f32>) -> bool {
    var outside = array<u32, 5>(0u, 0u, 0u, 0u, 0u);
    for (var i = 0u; i < 8u; i++) {
        let corner = select(min_w, max_w, vec3<bool>((i & 1u) != 0u, (i & 2u) != 0u, (i & 4u) != 0u));
        let c = voxel_view.clip_from_world * vec4(corner, 1.0);
        outside[0] += u32(c.x < -c.w);
        outside[1] += u32(c.x > c.w);
        outside[2] += u32(c.y < -c.w);
        outside[3] += u32(c.y > c.w);
        // Reverse-Z: the near plane is z == w, points behind the camera have w < 0.
        outside[4] += u32(c.z > c.w);
    }
    for (var p = 0u; p < 5u; p++) {
        if outside[p] == 8u {
            return false;
        }
    }
    return true;
}

// One workgroup per chunk, one thread per 8³ brick.
@task
@payload(payload)
@workgroup_size(64)
fn task(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) brick: u32,
) -> @builtin(mesh_task_size) vec3<u32> {
    let chunk_index = workgroup_id.x;
    let faces = chunks[chunk_index].brick_faces[brick];
    var slices = (faces + FACES_PER_SLICE - 1u) / FACES_PER_SLICE;

    if slices > 0u {
        let origin = chunks[chunk_index].origin;
        let voxel_size = chunks[chunk_index].voxel_size;
        let brick_coord = vec3<f32>(f32(brick & 3u), f32((brick >> 2u) & 3u), f32(brick >> 4u));
        let brick_min = origin + brick_coord * f32(BRICK_SIZE) * voxel_size;
        let brick_max = brick_min + vec3(f32(BRICK_SIZE) * voxel_size);
        if !box_visible(brick_min, brick_max) {
            slices = 0u;
        }
    }

    slice_counts[brick] = slices;
    workgroupBarrier();

    // Exclusive prefix sum over the 64 bricks; cheap enough to do serially.
    if brick == 0u {
        var acc = 0u;
        for (var i = 0u; i < 64u; i++) {
            let count = slice_counts[i];
            slice_counts[i] = acc;
            acc += count;
        }
        total_slices = min(acc, voxel_view.max_mesh_workgroups);
        payload.chunk_index = chunk_index;
    }
    workgroupBarrier();

    if brick < 32u {
        payload.slices_before[brick] = slice_counts[2u * brick] | (slice_counts[2u * brick + 1u] << 16u);
    }

    return vec3<u32>(total_slices, 1u, 1u);
}
