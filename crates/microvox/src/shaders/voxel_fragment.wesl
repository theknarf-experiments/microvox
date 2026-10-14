import bevy_pbr::render::{
    mesh_types::MESH_FLAGS_SHADOW_RECEIVER_BIT,
    mesh_view_bindings::view,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    pbr_types::{STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT, pbr_input_new},
    view_transformations::{frag_coord_to_ndc, position_ndc_to_world},
};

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

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

struct PrimitiveInput {
    @per_primitive @location(1) @interpolate(flat) color: u32,
    @per_primitive @location(2) @interpolate(flat) face: u32,
}

const FACE_NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);

// Lights each voxel face with Bevy's PBR pipeline as a rough, non-metallic
// surface, so shadows, atmosphere, environment maps, fog and tonemapping
// match `StandardMaterial` exactly.
@fragment
fn fragment(vertex: VertexOutput, primitive: PrimitiveInput) -> @location(0) vec4<f32> {
    let world_position = position_ndc_to_world(frag_coord_to_ndc(vertex.position));
    let normal = FACE_NORMALS[primitive.face];

    var pbr_input = pbr_input_new();
    pbr_input.material.base_color = vec4(unpack4x8unorm(primitive.color).rgb, 1.0);
    pbr_input.material.perceptual_roughness = 0.9;
    pbr_input.material.metallic = 0.0;
    pbr_input.material.flags |= STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
    pbr_input.flags = MESH_FLAGS_SHADOW_RECEIVER_BIT;

    pbr_input.frag_coord = vertex.position;
    pbr_input.world_position = vec4(world_position, 1.0);
    pbr_input.world_normal = normal;
    pbr_input.N = normal;
    pbr_input.V = normalize(view.world_position - world_position);
    pbr_input.is_orthographic = view.clip_from_view[3].w == 1.0;

    let lit = apply_pbr_lighting(pbr_input);
    return main_pass_post_lighting_processing(pbr_input, lit);
}
