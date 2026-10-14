import bevy_pbr::render::{
    mesh_types::MESH_FLAGS_SHADOW_RECEIVER_BIT,
    mesh_view_bindings::view,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    pbr_types::{STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT, pbr_input_new},
};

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

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
}

struct PrimitiveInput {
    @per_primitive @location(1) color: vec4<f32>,
    @per_primitive @location(2) normal: vec3<f32>,
}

// Lights each voxel face with Bevy's PBR pipeline as a rough, non-metallic
// surface, so shadows, atmosphere, environment maps, fog and tonemapping
// match `StandardMaterial` exactly.
@fragment
fn fragment(vertex: VertexOutput, primitive: PrimitiveInput) -> @location(0) vec4<f32> {
    var pbr_input = pbr_input_new();
    pbr_input.material.base_color = vec4(primitive.color.rgb, 1.0);
    pbr_input.material.perceptual_roughness = 0.9;
    pbr_input.material.metallic = 0.0;
    pbr_input.material.flags |= STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
    pbr_input.flags = MESH_FLAGS_SHADOW_RECEIVER_BIT;

    pbr_input.frag_coord = vertex.position;
    pbr_input.world_position = vec4(vertex.world_position, 1.0);
    pbr_input.world_normal = primitive.normal;
    pbr_input.N = primitive.normal;
    pbr_input.V = normalize(view.world_position - vertex.world_position);
    pbr_input.is_orthographic = view.clip_from_view[3].w == 1.0;

    let lit = apply_pbr_lighting(pbr_input);
    return main_pass_post_lighting_processing(pbr_input, lit);
}
