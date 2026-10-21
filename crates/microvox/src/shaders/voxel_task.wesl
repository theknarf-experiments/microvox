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

var<task_payload> payload: TaskPayload;
var<workgroup> slice_counts: array<u32, 64>;
var<workgroup> slice_group_sums: array<u32, 8>;
var<workgroup> total_slices: u32;
var<workgroup> visible_now: array<u32, 64>;
var<workgroup> dir_masks: array<u32, 64>;

// Which face directions of a brick can face this view. Perspective views
// see a +X face only from x beyond it (conservatively: beyond the brick's
// minimum), orthographic views from the view direction alone.
fn visible_directions(brick_min: vec3<f32>, brick_max: vec3<f32>) -> u32 {
    var mask = 0u;
    if voxel_view.orthographic != 0u {
        let f = voxel_view.view_forward;
        mask |= u32(f.x > 0.0) << 0u;
        mask |= u32(f.x < 0.0) << 1u;
        mask |= u32(f.y > 0.0) << 2u;
        mask |= u32(f.y < 0.0) << 3u;
        mask |= u32(f.z > 0.0) << 4u;
        mask |= u32(f.z < 0.0) << 5u;
    } else {
        let p = voxel_view.camera_position;
        mask |= u32(p.x < brick_max.x) << 0u;
        mask |= u32(p.x > brick_min.x) << 1u;
        mask |= u32(p.y < brick_max.y) << 2u;
        mask |= u32(p.y > brick_min.y) << 3u;
        mask |= u32(p.z < brick_max.z) << 4u;
        mask |= u32(p.z > brick_min.z) << 5u;
    }
    return mask;
}

// LOD level of a brick from its projected size: level 0 while one voxel
// covers `lod_pixels` pixels or more, level 1 (2³ voxels merged) down to half
// that, level 2 (4³) below. The nearest point of the brick along the view
// direction sets the size, so a brick is never coarser than its closest
// voxel calls for.
fn brick_level(brick_min: vec3<f32>, brick_max: vec3<f32>) -> u32 {
    let lod_pixels = voxel_view.lod_pixels;
    if lod_pixels <= 0.0 {
        return 0u;
    }
    let voxel_size = voxel_view.voxel_size;
    var voxel_px = voxel_size * voxel_view.lod_scale;
    if voxel_view.orthographic == 0u {
        let nearest = clamp(voxel_view.camera_position, brick_min, brick_max);
        let depth = dot(nearest - voxel_view.camera_position, voxel_view.view_forward);
        voxel_px /= max(depth, voxel_size);
    }
    if voxel_px >= lod_pixels {
        return 0u;
    }
    if voxel_px >= 0.5 * lod_pixels {
        return 1u;
    }
    return 2u;
}

// Total faces of a brick in the given directions at `level`.
fn masked_faces(chunk_index: u32, brick: u32, level: u32, mask: u32) -> u32 {
    var faces = 0u;
    for (var pair = 0u; pair < 3u; pair++) {
        let word = chunks[chunk_index].brick_faces[192u * level + 3u * brick + pair];
        faces += select(0u, word & 0xffffu, (mask & (1u << (2u * pair))) != 0u);
        faces += select(0u, word >> 16u, (mask & (1u << (2u * pair + 1u))) != 0u);
    }
    return faces;
}

// Total glass faces of a brick in the given directions (level 0 only).
fn masked_glass_faces(chunk_index: u32, brick: u32, mask: u32) -> u32 {
    var faces = 0u;
    for (var pair = 0u; pair < 3u; pair++) {
        let word = chunks[chunk_index].glass_brick_faces[3u * brick + pair];
        faces += select(0u, word & 0xffffu, (mask & (1u << (2u * pair))) != 0u);
        faces += select(0u, word >> 16u, (mask & (1u << (2u * pair + 1u))) != 0u);
    }
    return faces;
}

// True when the box is hidden behind what the depth pyramid already holds.
// Mirrors Bevy's mesh occlusion test: project the box to a screen-space
// rectangle, pick the pyramid mip whose texels cover it with a 2x2 quad,
// and compare the box's nearest depth with the farthest depth in that quad.
fn box_occluded(min_w: vec3<f32>, max_w: vec3<f32>) -> bool {
    var rect = vec4(1.0, 1.0, 0.0, 0.0);
    var nearest = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let corner = select(min_w, max_w, vec3<bool>((i & 1u) != 0u, (i & 2u) != 0u, (i & 4u) != 0u));
        let c = voxel_view.clip_from_world * vec4(corner, 1.0);
        if c.w <= 1e-4 {
            // A corner at or behind the near plane: treat as visible.
            return false;
        }
        let ndc = c.xyz / c.w;
        let uv = ndc.xy * vec2(0.5, -0.5) + vec2(0.5);
        rect = vec4(min(rect.xy, uv), max(rect.zw, uv));
        nearest = max(nearest, ndc.z);
    }
    rect = clamp(rect, vec4(0.0), vec4(1.0));

    let mip0 = vec2<f32>(textureDimensions(depth_pyramid, 0));
    let size_px = (rect.zw - rect.xy) * mip0;
    let mips = i32(textureNumLevels(depth_pyramid));
    let level = clamp(i32(ceil(log2(max(size_px.x, size_px.y)))), 0, mips - 1);
    let dims = textureDimensions(depth_pyramid, level);
    let top_left = min(vec2<u32>(rect.xy * vec2<f32>(dims)), dims - vec2(1u));
    let a = textureLoad(depth_pyramid, top_left, level).x;
    let b = textureLoad(depth_pyramid, min(top_left + vec2(1u, 0u), dims - vec2(1u)), level).x;
    let c2 = textureLoad(depth_pyramid, min(top_left + vec2(0u, 1u), dims - vec2(1u)), level).x;
    let d = textureLoad(depth_pyramid, min(top_left + vec2(1u, 1u), dims - vec2(1u)), level).x;
    let occluder = min(min(a, b), min(c2, d));
    // Reverse Z: larger is closer. Hidden if even our nearest point is
    // farther than everything the pyramid has in this footprint.
    return nearest < occluder;
}

// True when the axis-aligned box is at least partly inside the view frustum.
// Conservative: a box is culled only if all eight corners are outside the
// same clip plane.
fn box_visible(min_w: vec3<f32>, max_w: vec3<f32>) -> bool {
    var outside = array<u32, 6>(0u, 0u, 0u, 0u, 0u, 0u);
    for (var i = 0u; i < 8u; i++) {
        let corner = select(min_w, max_w, vec3<bool>((i & 1u) != 0u, (i & 2u) != 0u, (i & 4u) != 0u));
        let c = voxel_view.clip_from_world * vec4(corner, 1.0);
        outside[0] += u32(c.x < -c.w);
        outside[1] += u32(c.x > c.w);
        outside[2] += u32(c.y < -c.w);
        outside[3] += u32(c.y > c.w);
        // Reverse-Z: the near plane is z == w, points behind the camera have w < 0.
        outside[4] += u32(c.z > c.w);
        // The far plane is z == 0. Perspective cameras are infinite, but
        // orthographic shadow cascades end there, so bricks beyond it would
        // be generated only to be clipped.
        outside[5] += u32(c.z < 0.0);
    }
    for (var p = 0u; p < 6u; p++) {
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
    let chunk_index = active_slots[workgroup_id.x];
    let origin = chunks[chunk_index].origin;
    let voxel_size = voxel_view.voxel_size;
    let brick_coord = vec3<f32>(f32(brick & 3u), f32((brick >> 2u) & 3u), f32(brick >> 4u));
    let brick_min = origin + brick_coord * f32(BRICK_SIZE) * voxel_size;
    let brick_max = brick_min + vec3(f32(BRICK_SIZE) * voxel_size);

    let mask = visible_directions(brick_min, brick_max);
    let level = brick_level(brick_min, brick_max);
    dir_masks[brick] = mask | (level << 6u);
    var faces = masked_faces(chunk_index, brick, level, mask);
    @if(GLASS) {
        // The glass pass draws panes at full detail only; a brick at a mip
        // level has its glass folded into the opaque faces drawn there.
        faces = select(0u, masked_glass_faces(chunk_index, brick, mask), level == 0u);
    }
    var slices = (faces + FACES_PER_SLICE - 1u) / FACES_PER_SLICE;
    let in_view = slices > 0u && box_visible(brick_min, brick_max);

    var draw = in_view;
    // Last frame's visibility of this brick; the glass pass neither reads
    // nor records it.
    var was_visible = false;
    @if(!GLASS) {
        let word = brick_visibility[2u * chunk_index + (brick >> 5u)];
        was_visible = ((word >> (brick & 31u)) & 1u) != 0u;
    }
    @if(OCCLUSION_EARLY) {
        // Only what was visible last frame; the late pass handles the rest.
        draw = in_view && was_visible;
    }
    @if(OCCLUSION_LATE) {
        let visible = in_view && !box_occluded(brick_min, brick_max);
        visible_now[brick] = u32(visible);
        draw = visible && !was_visible;
    }
    @if(OCCLUSION_VISIBLE) {
        // The color pass: everything the early and late passes drew, which
        // the late pass has just recorded.
        draw = in_view && was_visible;
    }
    @if(GLASS) {
        // Glass is drawn after the opaque passes, so the depth pyramid
        // (built from last frame's visible bricks, which are still there)
        // can hide what is behind opaque walls; nothing is recorded.
        draw = in_view && !box_occluded(brick_min, brick_max);
    }
    if !draw {
        slices = 0u;
    }

    slice_counts[brick] = slices;
    workgroupBarrier();

    @if(OCCLUSION_LATE) {
        // Record this frame's visibility for the next frame's early pass.
        if brick < 2u {
            var bits = 0u;
            for (var i = 0u; i < 32u; i++) {
                bits |= visible_now[32u * brick + i] << i;
            }
            brick_visibility[2u * chunk_index + brick] = bits;
        }
    }

    // Exclusive prefix sum over the 64 bricks in three short passes.
    if brick < 8u {
        var sum = 0u;
        for (var i = 0u; i < 8u; i++) {
            sum += slice_counts[8u * brick + i];
        }
        slice_group_sums[brick] = sum;
    }
    workgroupBarrier();
    var start = 0u;
    var total = 0u;
    for (var g = 0u; g < 8u; g++) {
        let sum = slice_group_sums[g];
        start += select(0u, sum, g < (brick >> 3u));
        total += sum;
    }
    for (var i = brick & ~7u; i < brick; i++) {
        start += slice_counts[i];
    }
    workgroupBarrier();
    slice_counts[brick] = start;
    if brick == 0u {
        total_slices = min(total, voxel_view.max_mesh_workgroups);
        payload.chunk_index = chunk_index;
    }
    workgroupBarrier();

    if brick < 32u {
        payload.slices_before[brick] = slice_counts[2u * brick] | (slice_counts[2u * brick + 1u] << 16u);
    }
    if brick < 16u {
        payload.dir_masks[brick] = dir_masks[4u * brick]
            | (dir_masks[4u * brick + 1u] << 8u)
            | (dir_masks[4u * brick + 2u] << 16u)
            | (dir_masks[4u * brick + 3u] << 24u);
    }

    return vec3<u32>(total_slices, 1u, 1u);
}
