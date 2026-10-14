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

@group(0) @binding(0) var<uniform> view: VoxelView;
@group(0) @binding(1) var<storage, read> chunks: array<ChunkMeta>;
@group(0) @binding(2) var<storage, read> voxels: array<u32>;
@group(0) @binding(3) var<storage, read> palette: array<vec4<f32>>;

const CHUNK_SIZE: u32 = 32u;
const PADDED_SIZE: u32 = 34u;
const BRICK_SIZE: u32 = 8u;
const FACES_PER_SLICE: u32 = 64u;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
}

struct PrimitiveInput {
    @per_primitive @location(1) color: vec4<f32>,
    @per_primitive @location(2) normal: vec3<f32>,
}

const SUN_DIRECTION = vec3<f32>(0.35, 0.85, 0.4);

@fragment
fn fragment(vertex: VertexOutput, primitive: PrimitiveInput) -> @location(0) vec4<f32> {
    let n = primitive.normal;
    let diffuse = max(dot(n, normalize(SUN_DIRECTION)), 0.0);
    // Hemisphere ambient: brighter facing up, darker facing down.
    let ambient = 0.30 + 0.12 * n.y;
    let light = ambient + 0.75 * diffuse;
    return vec4(primitive.color.rgb * light, 1.0);
}
