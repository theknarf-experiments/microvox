import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::render::{
    clustered_forward as clustering,
    mesh_view_bindings as view_bindings,
    mesh_view_bindings::view,
    pbr_ambient as ambient,
    pbr_functions::main_pass_post_lighting_processing,
    pbr_lighting as lighting,
    pbr_lighting::LAYER_BASE,
    pbr_types::{PbrInput, STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT, pbr_input_new},
    view_transformations::{frag_coord_to_ndc, position_ndc_to_world},
};
@if(ENVIRONMENT_MAP) import bevy_pbr::light_probe::environment_map;


// Inputs from the voxel depth passes and the shadow pass.
@group(3) @binding(0) var gbuffer: texture_2d<f32>;
@group(3) @binding(1) var depth_texture: texture_depth_2d;
@group(3) @binding(2) var shadow_mask: texture_2d<f32>;
// Point light radiance per voxel face, kept by the ReSTIR pass. Layout and
// hashing match `voxel_restir.wesl`.
@group(3) @binding(3) var<storage, read> light_keys: array<LightKey>;
@group(3) @binding(4) var<uniform> params: RestirParams;
// The cloud shadow map and its repeating sampler.
@group(3) @binding(5) var cloud_shadow: texture_2d<f32>;
@group(3) @binding(6) var cloud_sampler: sampler;

struct RestirParams {
    frame: u32,
    width: u32,
    height: u32,
    scale: u32,
    cache_mask: u32,
    voxel_size: f32,
    reference: u32,
    sun_up: u32,
    settled_skip: u32,
    // Capacity of the ray buffers; rays past it are dropped.
    max_rays: u32,
    // Pixels a voxel covers at distance one (perspective) or anywhere
    // (orthographic) in the view cache levels are picked for: a lighting
    // view uses its owner's.
    level_scale: f32,
    // Index of the view's first sample in the sample buffer (a lighting
    // view queues behind its owner's samples), and the samples the resolve
    // pass walks.
    sample_base: u32,
    sample_total: u32,
    // The sun's xz offset per unit of height, sliding a point down to the
    // cloud shadow map's ground, and one while that map holds clouds.
    cloud_sun_x: f32,
    cloud_sun_z: f32,
    clouds: f32,
}

struct LightKey {
    key0: u32,
    key1: u32,
    display_rg: u32,
    display_bn: u32,
}


// The display word's high half: a valid bit, the entry's confidence (7 bits)
// and its sky visibility (8 bits); the low half is the blue channel.
fn pack_display_bn(b: f32, sky: f32, confidence: f32) -> u32 {
    let hi = 1u | (u32(clamp(confidence, 0.0, 1.0) * 127.0 + 0.5) << 1u) | (u32(clamp(sky, 0.0, 1.0) * 255.0 + 0.5) << 8u);
    return (pack2x16float(vec2(b, 0.0)) & 0xffffu) | (hi << 16u);
}
fn display_valid(w: u32) -> bool {
    return (w >> 16u) != 0u;
}
fn display_sky(w: u32) -> f32 {
    return f32((w >> 24u) & 0xffu) / 255.0;
}
// Share of CONFIDENCE_SAMPLES behind a display value above which a pixel
// takes it rather than looking at coarser levels.
const TRUSTED_DISPLAY: f32 = 0.25;
fn display_confidence(w: u32) -> f32 {
    return f32((w >> 17u) & 0x7fu) / 127.0;
}
fn display_b(w: u32) -> f32 {
    return unpack2x16float(w & 0xffffu).x;
}

const PROBES: u32 = 16u;
const MIN_LEVEL: i32 = -1;
const MAX_LEVEL: i32 = 3;
const LEVEL_PIXELS: f32 = 4.0;
const SUBDIVIDE_PIXELS: f32 = 16.0;
// Samples an entry needs before it is trusted on its own rather than
// blended towards its parent.
const CONFIDENCE: f32 = 8.0;
// Share of a pixel's lighting that always comes from the coarser levels,
// so neighbouring voxels share part of their value and flicker less.
const PARENT_SHARE: f32 = 0.5;

fn lowbias32(x0: u32) -> u32 {
    var x = x0;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

fn face_key(cell: vec3<i32>, face: u32, level: i32) -> vec2<u32> {
    let v = vec3<u32>(cell);
    let tag = face + 8u * u32(level - MIN_LEVEL);
    let a = lowbias32((v.x * 0x9E3779B1u) ^ lowbias32((v.y * 0x85EBCA77u) ^ lowbias32((v.z * 0xC2B2AE3Du) ^ tag)));
    let b = lowbias32((v.z * 0x27D4EB2Fu) ^ lowbias32((v.x * 0x165667B1u) ^ lowbias32((v.y * 0x9E3779B1u) ^ (tag + 0x5bd1e995u))));
    return vec2<u32>(max(a, 1u), b);
}

fn cache_level(view_z: f32, is_orthographic: bool) -> i32 {
    var pixels_per_voxel = params.level_scale;
    if !is_orthographic {
        pixels_per_voxel = pixels_per_voxel / max(abs(view_z), 1e-3);
    }
    if pixels_per_voxel > SUBDIVIDE_PIXELS {
        return MIN_LEVEL;
    }
    let level = ceil(log2(LEVEL_PIXELS / max(pixels_per_voxel, 1e-4)));
    return i32(clamp(level, 0.0, f32(MAX_LEVEL)));
}

fn surface_cell(P: vec3<f32>, N: vec3<f32>, level: i32) -> vec3<i32> {
    return vec3<i32>(floor((P / params.voxel_size - N * 0.5) * exp2(f32(-level))));
}

// A cache entry's index, or NO_ENTRY.
const NO_ENTRY: u32 = 0xffffffffu;

fn cache_find(key: vec2<u32>) -> u32 {
    for (var i = 0u; i < PROBES; i++) {
        let idx = (key.y + i) & params.cache_mask;
        let k0 = light_keys[idx].key0;
        if k0 == 0u {
            return NO_ENTRY;
        }
        if k0 == key.x && light_keys[idx].key1 == key.y {
            return idx;
        }
    }
    return NO_ENTRY;
}


const FACE_NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);

// --- Lighting -------------------------------------------------------------

// Bevy's PBR lighting without its shadow maps: the sun is shadowed by the
// traced mask, point lights come resolved and shadowed from the ReSTIR pass,
// spot lights are unshadowed, and the environment map and ambient light are
// Bevy's.
// Radiance emitted per unit of palette colour at an emission level, zero
// at level 0. Matches `emission_level` in the mesh shader.
fn emission_strength(level: u32) -> f32 {
    return select(0.0, exp2(f32(level) / 2.0), level > 0u);
}

fn voxel_lighting(in: PbrInput, sun_shadow: f32, point_radiance: vec3<f32>, emission: vec3<f32>, sky_visibility: f32) -> vec4<f32> {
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

    var direct = point_radiance;
    for (var i = ranges.first_spot_light_index_offset; i < ranges.first_rect_light_index_offset; i++) {
        let light_id = clustering::get_clusterable_object_id(i);
        direct += lighting::spot_light(light_id, &lighting_input, true);
    }
    // Below the horizon the sun contributes nothing; skip its shading.
    if params.sun_up != 0u {
        for (var i = 0u; i < view_bindings::lights.n_directional_lights; i++) {
            direct += lighting::directional_light(i, &lighting_input, true) * sun_shadow;
        }
    }

    var indirect = vec3<f32>(0.0);
    // Sky light is the environment map scaled by the face's cached sky
    // visibility (unoccluded until the cache has sampled it); the cache
    // itself carries point and bounced light.
    @if(ENVIRONMENT_MAP) {
        let env = environment_map::environment_map_light(&lighting_input, &ranges, false);
        indirect += (env.diffuse + env.specular) * sky_visibility;
    }
    indirect += ambient::ambient_light(in.world_position, in.N, in.V, NdotV, diffuse_color, F0, perceptual_roughness, vec3<f32>(1.0));

    return vec4<f32>(view.exposure * (direct + indirect + emission), base_color.a);
}

// --- Clouds ----------------------------------------------------------------

// The cloud shadow map (voxel_clouds.wesl's `shadow`): R the sun's
// transmittance through the clouds over a ground point, G the cloud cover
// above it, wrapped every CLOUD_SHADOW_EXTENT metres. Applied as the sun
// and the sky are read, never cached. Copies of these helpers live in
// voxel_lighting.wesl, voxel_trace.wesl and voxel_glass.wesl.
const CLOUD_SHADOW_EXTENT: f32 = 8192.0;
// Share of the sky light a fully overcast sky takes away.
const CLOUD_SKY_DIM: f32 = 0.45;

fn cloud_shadow_texel(ground: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(cloud_shadow, cloud_sampler, fract(ground / CLOUD_SHADOW_EXTENT), 0.0);
}

// Sun light left at `P` by the clouds: its point slid down the sun's
// direction to the map's ground.
fn cloud_sun(P: vec3<f32>) -> f32 {
    let ground = P.xz - vec2(params.cloud_sun_x, params.cloud_sun_z) * P.y;
    return mix(1.0, cloud_shadow_texel(ground).r, params.clouds);
}

// Sky light left at `P` by the cloud cover around it.
fn cloud_sky(P: vec3<f32>) -> f32 {
    return 1.0 - CLOUD_SKY_DIM * cloud_shadow_texel(P.xz).g * params.clouds;
}

// Upsamples a value from a lower-resolution texture written once per block of
// pixels: bilinear over the four nearest texels, dropping texels whose traced
// pixel lies on another face or at a clearly different depth, so the result
// stays crisp across silhouettes.
fn upsample(tex: texture_2d<f32>, px: vec2<i32>, depth: f32, face: f32) -> vec4<f32> {
    let dims_g = vec2<i32>(textureDimensions(gbuffer));
    let dims_s = vec2<i32>(textureDimensions(tex));
    let scale = max(1, dims_g.x / dims_s.x);
    if scale == 1 {
        return textureLoad(tex, px, 0);
    }
    let f = (vec2<f32>(px) + 0.5) / f32(scale) - 0.5;
    let base = vec2<i32>(floor(f));
    let frac = f - vec2<f32>(base);
    var sum = vec4<f32>(0.0);
    var weight_sum = 0.0;
    var nearest = vec4<f32>(0.0);
    var nearest_weight = -1.0;
    for (var j = 0; j < 2; j++) {
        for (var i = 0; i < 2; i++) {
            let m = clamp(base + vec2<i32>(i, j), vec2<i32>(0), dims_s - vec2<i32>(1));
            let bilinear = select(1.0 - frac.x, frac.x, i == 1) * select(1.0 - frac.y, frac.y, j == 1);
            let traced = min(m * scale + scale / 2, dims_g - vec2<i32>(1));
            let same_face = textureLoad(gbuffer, traced, 0).a == face;
            let d = textureLoad(depth_texture, traced, 0);
            let same_depth = abs(d - depth) <= 0.05 * max(d, depth);
            let w = select(0.0, bilinear, same_face && same_depth);
            let v = textureLoad(tex, m, 0);
            sum += w * v;
            weight_sum += w;
            if bilinear > nearest_weight {
                nearest_weight = bilinear;
                nearest = v;
            }
        }
    }
    return select(nearest, sum / weight_sum, weight_sum > 0.0);
}

// Every point light in reach of a pixel, without visibility, for a white
// surface: a stand-in for faces the light cache has not seen at all (the
// cache carries its own stand-in once a face has an entry).

fn unshadowed_point_lights(in: PbrInput) -> vec3<f32> {
    var input: lighting::LightingInput;
    input.layers[LAYER_BASE].NdotV = 1.0;
    input.layers[LAYER_BASE].N = in.N;
    input.layers[LAYER_BASE].R = in.N;
    input.layers[LAYER_BASE].perceptual_roughness = 0.9;
    input.layers[LAYER_BASE].roughness = lighting::perceptualRoughnessToRoughness(0.9);
    input.P = in.world_position.xyz;
    input.V = in.N;
    input.diffuse_color = vec3<f32>(1.0);
    input.metallic = 0.0;
    input.F0_dielectric = vec3<f32>(0.0);
    input.F0_metallic = vec3<f32>(0.0);
    input.F_ab = lighting::F_AB(0.9, 1.0);
    let view_z = dot(vec4<f32>(
        view.view_from_world[0].z,
        view.view_from_world[1].z,
        view.view_from_world[2].z,
        view.view_from_world[3].z
    ), in.world_position);
    let cluster_index = clustering::view_fragment_cluster_index(in.frag_coord.xy, view_z, in.is_orthographic);
    var ranges = clustering::unpack_clusterable_object_index_ranges(cluster_index);
    var sum = vec3<f32>(0.0);
    let end = ranges.first_spot_light_index_offset;
    for (var i = ranges.first_point_light_index_offset; i < end; i++) {
        let light = clustering::get_clusterable_object_id(i);
        sum += lighting::point_light(light, &input, true, true);
    }
    return sum;
}

// Shared by static faces and continuously transformed voxel objects.
fn cached_voxel_light(pbr_input: PbrInput, face: u32) -> vec4<f32> {
    let normal = FACE_NORMALS[face];
    let view_z = dot(vec4<f32>(
        view.view_from_world[0].z,
        view.view_from_world[1].z,
        view.view_from_world[2].z,
        view.view_from_world[3].z
    ), vec4(pbr_input.world_position.xyz, 1.0));
    let level = cache_level(view_z, pbr_input.is_orthographic);
    // The cell's display value: one probe. A cell not yet displayed (just
    // revealed) falls back to the parent levels, then to unshadowed lights.
    // A cell with only a few samples behind its blend (one the lighting
    // view's jittered rays happened to land on) gives way to the first
    // level above it that has more.
    var found = false;
    var point_radiance = vec3<f32>(0.0);
    var sky_visibility = 1.0;
    var best_confidence = -1.0;
    for (var k = level; k <= MAX_LEVEL && best_confidence < TRUSTED_DISPLAY; k++) {
        let idx = cache_find(face_key(surface_cell(pbr_input.world_position.xyz, normal, k), face, k));
        if idx == NO_ENTRY {
            continue;
        }
        let bn = light_keys[idx].display_bn;
        if display_valid(bn) && display_confidence(bn) > best_confidence {
            point_radiance = vec3(unpack2x16float(light_keys[idx].display_rg), display_b(bn)) * pbr_input.material.base_color.rgb;
            sky_visibility = display_sky(bn);
            best_confidence = display_confidence(bn);
            found = true;
        }
    }
    // No level of this face has been sampled yet: typically a sliver (the
    // side of a ledge, a face seen edge-on) no sample has landed on. Take
    // the light of a face at right angles to it at the same spot, which is
    // far closer than unshadowed lamps and an unoccluded sky.
    for (var f = 0u; f < 6u && !found; f++) {
        if (f >> 1u) == (face >> 1u) {
            continue;
        }
        for (var k = max(level, 0); k <= MAX_LEVEL && !found; k++) {
            let idx = cache_find(face_key(surface_cell(pbr_input.world_position.xyz, FACE_NORMALS[f], k), f, k));
            if idx == NO_ENTRY {
                continue;
            }
            let bn = light_keys[idx].display_bn;
            if display_valid(bn) {
                point_radiance = vec3(unpack2x16float(light_keys[idx].display_rg), display_b(bn)) * pbr_input.material.base_color.rgb;
                sky_visibility = display_sky(bn);
                found = true;
            }
        }
    }
    if !found {
        // Nothing around has been sampled either: every point light in
        // reach, unshadowed and halved, with half the sky, until the
        // sampling pass gets to it (the sampling pass guesses the same
        // for a cell nothing around has sampled), so the correction can
        // go either way rather than always darken.
        point_radiance = unshadowed_point_lights(pbr_input) * pbr_input.material.base_color.rgb * 0.5;
        sky_visibility = 0.5;
    }
    return vec4(point_radiance, sky_visibility);
}

// Lights every pixel the voxel passes wrote as a rough, non-metallic surface,
// so atmosphere, environment maps, fog and tonemapping match
// `StandardMaterial`.
@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let g = textureLoad(gbuffer, px, 0);
    if g.a == 0.0 {
        discard;
    }
    let depth = textureLoad(depth_texture, px, 0);
    let frag_coord = vec4(in.position.xy, depth, 1.0);
    let world_position = position_ndc_to_world(frag_coord_to_ndc(frag_coord));
    let code = u32(round(g.a * 255.0));
    let face = (code & 7u) - 1u;
    let normal = FACE_NORMALS[face];
    let emission = g.rgb * emission_strength(code >> 3u);

    var pbr_input = pbr_input_new();
    pbr_input.material.base_color = vec4(g.rgb, 1.0);
    pbr_input.material.perceptual_roughness = 0.9;
    pbr_input.material.metallic = 0.0;
    pbr_input.material.flags |= STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;

    pbr_input.frag_coord = frag_coord;
    pbr_input.world_position = vec4(world_position, 1.0);
    pbr_input.world_normal = normal;
    pbr_input.N = normal;
    pbr_input.V = normalize(view.world_position - world_position);
    pbr_input.is_orthographic = view.clip_from_view[3].w == 1.0;

    var sun_shadow = 1.0;
    @if(SUN_SHADOWS) {
        if params.sun_up != 0u {
            sun_shadow = upsample(shadow_mask, px, depth, g.a).r;
        }
    }
    // Clouds shade the sun with or without the traced shadows.
    sun_shadow *= cloud_sun(world_position);
    let cached = cached_voxel_light(pbr_input, face);
    let point_radiance = cached.rgb;
    var sky_visibility = cached.a;
    sky_visibility *= cloud_sky(world_position);
    let lit = voxel_lighting(pbr_input, sun_shadow, point_radiance, emission, sky_visibility);
    return main_pass_post_lighting_processing(pbr_input, lit);
}
