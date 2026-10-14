import bevy_pbr::render::{
    clustered_forward as clustering,
    mesh_view_bindings as view_bindings,
    mesh_view_bindings::view,
    pbr_ambient as ambient,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    pbr_lighting as lighting,
    pbr_lighting::LAYER_BASE,
    pbr_types::{PbrInput, STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT, pbr_input_new},
    view_transformations::{frag_coord_to_ndc, position_ndc_to_world},
};
@if(ENVIRONMENT_MAP) import bevy_pbr::light_probe::environment_map;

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
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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
    // Per brick, occupancy of its 64 2³ cells (cx + 4 * (cy + 4 * cz)).
    cell_occupancy: array<vec2<u32>, 64>,
}

// Cumulative mesh-workgroup (64-face slice) offsets per brick, packed as
// two u16 per u32. Keep this small: it is copied to every mesh workgroup.
struct TaskPayload {
    chunk_index: u32,
    slices_before: array<u32, 32>,
    // Per brick, which of the six face directions to emit (one byte each).
    dir_masks: array<u32, 16>,
}

// Bevy's mesh-view bind groups are at 0 and 1; the voxel world is group 2.
@group(2) @binding(0) var<uniform> voxel_view: VoxelView;
// Chunk slots; `chunks[s]` and `voxels[s * PADDED_WORDS..]` describe slot s.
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

// Longest shadow ray, in voxels.
const MAX_SHADOW_T: f32 = 4096.0;
// How far a ray start is pushed off its surface along the normal, in voxels.
const SURFACE_OFFSET: f32 = 0.25;
// Nudge past a cell boundary when entering the next traversal level.
const EPS: f32 = 1e-3;

// --- Voxel ray traversal -----------------------------------------------
//
// Rays walk the world in voxel units through three nested grids: the chunk
// page table (32 voxels), the brick occupancy bits of a chunk (8 voxels) and
// the voxels themselves. Empty chunks and bricks are skipped in one step.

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

// `local` is a voxel inside the chunk (0..32 per axis).
fn voxel_solid(slot: u32, local: vec3<i32>) -> bool {
    let p = vec3<u32>(local + vec3<i32>(1));
    let i = p.x + PADDED_SIZE * (p.y + PADDED_SIZE * p.z);
    let word = voxels[chunks[slot].data_offset + (i >> 2u)];
    return ((word >> (8u * (i & 3u))) & 0xffu) != 0u;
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
        return tmax.x;
    } else if tmax.y <= tmax.z {
        (*cell).y += step.y;
        return tmax.y;
    }
    (*cell).z += step.z;
    return tmax.z;
}

fn cell_occupied(slot: u32, brick: vec3<i32>, c: vec3<i32>) -> bool {
    let b = u32(brick.x) + 4u * (u32(brick.y) + 4u * u32(brick.z));
    let i = u32(c.x) + 4u * (u32(c.y) + 4u * u32(c.z));
    let words = chunks[slot].cell_occupancy[b];
    let word = select(words.x, words.y, i >= 32u);
    return ((word >> (i & 31u)) & 1u) != 0u;
}

// Walks the up-to-eight voxels of one 2³ cell.
fn traverse_cell(
    slot: u32, chunk_min: vec3<i32>, cell_min: vec3<i32>,
    origin: vec3<f32>, dir: vec3<f32>, inv: vec3<f32>, step: vec3<i32>,
    t_enter: f32, t_exit: f32,
) -> bool {
    let p = origin + dir * (t_enter + EPS) - vec3<f32>(chunk_min);
    var v = clamp(vec3<i32>(floor(p)), cell_min, cell_min + vec3<i32>(1));
    var t = t_enter;
    for (var i = 0u; i < 6u; i++) {
        if voxel_solid(slot, v) {
            return true;
        }
        let tmax = boundary_t(vec3<f32>(chunk_min + v), 1.0, origin, inv, step);
        t = advance(&v, tmax, step);
        if t >= t_exit || any(v < cell_min) || any(v > cell_min + vec3<i32>(1)) {
            return false;
        }
    }
    return false;
}

// Walks the 2³ cells of one brick, descending into occupied ones.
fn traverse_brick(
    slot: u32, chunk_min: vec3<i32>, brick: vec3<i32>,
    origin: vec3<f32>, dir: vec3<f32>, inv: vec3<f32>, step: vec3<i32>,
    t_enter: f32, t_exit: f32,
) -> bool {
    let brick_min = brick * 8;
    let p = origin + dir * (t_enter + EPS) - vec3<f32>(chunk_min);
    var c = clamp(vec3<i32>(floor(p / 2.0)) - brick * 4, vec3<i32>(0), vec3<i32>(3));
    var t = t_enter;
    for (var i = 0u; i < 12u; i++) {
        let cell_min = brick_min + c * 2;
        let tmax = boundary_t(vec3<f32>(chunk_min + cell_min), 2.0, origin, inv, step);
        let t_next = min(min(tmax.x, tmax.y), tmax.z);
        if cell_occupied(slot, brick, c)
            && traverse_cell(slot, chunk_min, cell_min, origin, dir, inv, step, t, min(t_next, t_exit)) {
            return true;
        }
        t = advance(&c, tmax, step);
        if t >= t_exit || any(c < vec3<i32>(0)) || any(c > vec3<i32>(3)) {
            return false;
        }
    }
    return false;
}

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

// True when a solid voxel lies on the ray within `max_t` voxels.
fn ray_occluded(origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> bool {
    let inv = select(vec3<f32>(1e30), 1.0 / dir, dir != vec3<f32>(0.0));
    let step = vec3<i32>(sign(dir));
    var cell = vec3<i32>(floor(origin / 32.0));
    var t = 0.0;
    for (var i = 0u; i < 256u; i++) {
        let tmax = boundary_t(vec3<f32>(cell * 32), 32.0, origin, inv, step);
        let t_exit = min(min(tmax.x, tmax.y), tmax.z);
        let slot = chunk_slot(cell);
        if slot != NO_CHUNK
            && traverse_chunk(slot, cell, origin, dir, inv, step, t, min(t_exit, max_t)) {
            return true;
        }
        t = advance(&cell, tmax, step);
        if t >= max_t {
            return false;
        }
        // Past the page table and heading away from it: nothing left to hit.
        let p = cell - voxel_view.table_origin;
        let size = vec3<i32>(voxel_view.table_size);
        if any((p < vec3<i32>(0)) & (step <= vec3<i32>(0))) || any((p >= size) & (step >= vec3<i32>(0))) {
            return false;
        }
    }
    return false;
}

// --- Lighting -------------------------------------------------------------

// Bevy's PBR lighting without its shadow maps: the sun is shadowed by a ray
// through the voxel world, point and spot lights are unshadowed for now, and
// the environment map and ambient light are Bevy's.
fn voxel_lighting(in: PbrInput) -> vec4<f32> {
    let base_color = in.material.base_color;
    let metallic = in.material.metallic;
    let perceptual_roughness = in.material.perceptual_roughness;
    let roughness = lighting::perceptualRoughnessToRoughness(perceptual_roughness);
    let NdotV = max(dot(in.N, in.V), 0.0001);
    let R = reflect(-in.V, in.N);
    let diffuse_color = base_color.rgb * (1.0 - metallic);
    let F0_dielectric = vec3<f32>(0.04);
    let F0 = mix(F0_dielectric, base_color.rgb, metallic);
    let F_ab = lighting::F_AB(perceptual_roughness, NdotV);

    var lighting_input: lighting::LightingInput;
    lighting_input.layers[LAYER_BASE].NdotV = NdotV;
    lighting_input.layers[LAYER_BASE].N = in.N;
    lighting_input.layers[LAYER_BASE].R = R;
    lighting_input.layers[LAYER_BASE].perceptual_roughness = perceptual_roughness;
    lighting_input.layers[LAYER_BASE].roughness = roughness;
    lighting_input.P = in.world_position.xyz;
    lighting_input.V = in.V;
    lighting_input.diffuse_color = diffuse_color;
    lighting_input.metallic = metallic;
    lighting_input.F0_dielectric = F0_dielectric;
    lighting_input.F0_metallic = base_color.rgb;
    lighting_input.F_ab = F_ab;

    let view_z = dot(vec4<f32>(
        view.view_from_world[0].z,
        view.view_from_world[1].z,
        view.view_from_world[2].z,
        view.view_from_world[3].z
    ), in.world_position);
    let cluster_index = clustering::view_fragment_cluster_index(in.frag_coord.xy, view_z, in.is_orthographic);
    var ranges = clustering::unpack_clusterable_object_index_ranges(cluster_index);

    var direct = vec3<f32>(0.0);
    for (var i = ranges.first_point_light_index_offset; i < ranges.first_spot_light_index_offset; i++) {
        let light_id = clustering::get_clusterable_object_id(i);
        direct += lighting::point_light(light_id, &lighting_input, true, true);
    }
    for (var i = ranges.first_spot_light_index_offset; i < ranges.first_rect_light_index_offset; i++) {
        let light_id = clustering::get_clusterable_object_id(i);
        direct += lighting::spot_light(light_id, &lighting_input, true);
    }
    for (var i = 0u; i < view_bindings::lights.n_directional_lights; i++) {
        var shadow = 1.0;
        @if(SUN_SHADOWS) {
            let ray_origin = in.world_position.xyz / voxel_view.voxel_size + in.world_normal * SURFACE_OFFSET;
            let to_light = view_bindings::lights.directional_lights[i].direction_to_light;
            if dot(to_light, in.world_normal) <= 0.0 || ray_occluded(ray_origin, to_light, MAX_SHADOW_T) {
                shadow = 0.0;
            }
        }
        direct += lighting::directional_light(i, &lighting_input, true) * shadow;
    }

    var indirect = vec3<f32>(0.0);
    @if(ENVIRONMENT_MAP) {
        let env = environment_map::environment_map_light(&lighting_input, &ranges, false);
        indirect += env.diffuse + env.specular;
    }
    indirect += ambient::ambient_light(in.world_position, in.N, in.V, NdotV, diffuse_color, F0, perceptual_roughness, vec3<f32>(1.0));

    return vec4<f32>(view.exposure * (direct + indirect), base_color.a);
}

// Lights each voxel face as a rough, non-metallic surface, so atmosphere,
// environment maps, fog and tonemapping match `StandardMaterial`.
@fragment
fn fragment(vertex: VertexOutput, primitive: PrimitiveInput) -> @location(0) vec4<f32> {
    let world_position = position_ndc_to_world(frag_coord_to_ndc(vertex.position));
    let normal = FACE_NORMALS[primitive.face];

    var pbr_input = pbr_input_new();
    pbr_input.material.base_color = vec4(unpack4x8unorm(primitive.color).rgb, 1.0);
    pbr_input.material.perceptual_roughness = 0.9;
    pbr_input.material.metallic = 0.0;
    pbr_input.material.flags |= STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;

    pbr_input.frag_coord = vertex.position;
    pbr_input.world_position = vec4(world_position, 1.0);
    pbr_input.world_normal = normal;
    pbr_input.N = normal;
    pbr_input.V = normalize(view.world_position - world_position);
    pbr_input.is_orthographic = view.clip_from_view[3].w == 1.0;

    @if(SUN_SHADOWS)
    let lit = voxel_lighting(pbr_input);
    @else
    let lit = apply_pbr_lighting(pbr_input);
    return main_pass_post_lighting_processing(pbr_input, lit);
}
