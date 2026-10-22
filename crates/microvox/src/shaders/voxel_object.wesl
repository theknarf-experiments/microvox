import bevy_pbr::render::{mesh_view_bindings as view_bindings, mesh_view_bindings::view,
    pbr_types::{pbr_input_new, STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT},
    pbr_functions::main_pass_post_lighting_processing};
import super::voxel_shadow::{voxel_view, ray_occluded};
import super::voxel_lighting::{voxel_lighting, cached_voxel_light, emission_strength, cloud_sun, cloud_sky, params};
import super::voxel_glass::glass_color;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) transmission: f32,
    @location(4) m0: vec4<f32>, @location(5) m1: vec4<f32>,
    @location(6) m2: vec4<f32>, @location(7) m3: vec4<f32>,
}
struct ObjectFragment {
    @builtin(position) position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) color: vec4<f32>,
    @location(3) @interpolate(flat) transmission: f32,
}
@vertex
fn vertex(v: VertexInput) -> ObjectFragment {
    let m = mat4x4(v.m0, v.m1, v.m2, v.m3);
    let p = m * vec4(v.position, 1.0);
    return ObjectFragment(view.clip_from_world * p, p.xyz, normalize((m * vec4(v.normal, 0.0)).xyz), v.color, v.transmission);
}
@fragment
fn gbuffer_fragment(v: ObjectFragment) -> @location(0) vec4<f32> {
    let N = normalize(v.normal);
    var axis = 2u;
    if abs(N.x) >= abs(N.y) && abs(N.x) >= abs(N.z) { axis = 0u; }
    else if abs(N.y) >= abs(N.z) { axis = 1u; }
    let face = axis * 2u + u32(N[axis] > 0.0);
    let level = select(0u, u32(clamp(round(log2(max(v.color.a, 1.0)) * 2.0), 1.0, 31.0)), v.color.a > 0.0);
    return vec4(clamp(v.color.rgb, vec3(0.0), vec3(1.0)), f32(face + 1u + level * 8u) / 255.0);
}
@fragment
fn fragment(v: ObjectFragment) -> @location(0) vec4<f32> {
    let N = normalize(v.normal);
    var input = pbr_input_new();
    // Match terrain's palette quantization and rough diffuse response.
    let color = round(clamp(v.color.rgb, vec3(0.0), vec3(1.0)) * 255.0) / 255.0;
    input.material.base_color = vec4(color, 1.0);
    input.material.perceptual_roughness = 0.9;
    input.material.flags |= STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
    input.frag_coord = v.position;
    input.world_position = vec4(v.world_position, 1.0);
    input.world_normal = N; input.N = N;
    input.V = normalize(view.world_position - v.world_position);
    input.is_orthographic = view.clip_from_view[3].w == 1.0;
    var shadow = 1.0;
    if (voxel_view.flags & 1u) != 0u && params.sun_up != 0u && view_bindings::lights.n_directional_lights > 0u {
        let light = view_bindings::lights.directional_lights[0].direction_to_light;
        shadow = f32(dot(N, light) > 0.0 && !ray_occluded(v.world_position / params.voxel_size + N * 0.25, light, 4096.0));
    }
    // Blend world-face cache samples for continuously rotated normals.
    let weights = abs(N) / max(dot(abs(N), vec3(1.0)), 1e-5);
    var cached = vec4(0.0);
    for (var axis = 0u; axis < 3u; axis++) {
        if weights[axis] > 0.001 {
            cached += cached_voxel_light(input, axis * 2u + u32(N[axis] > 0.0)) * weights[axis];
        }
    }
    let level = select(0u, u32(clamp(round(log2(max(v.color.a, 1.0)) * 2.0), 1.0, 31.0)), v.color.a > 0.0);
    return main_pass_post_lighting_processing(input, voxel_lighting(input, shadow * cloud_sun(v.world_position), cached.rgb, color * emission_strength(level), cached.a * cloud_sky(v.world_position)));
}
@fragment
fn glass_fragment(v: ObjectFragment) -> @location(0) vec4<f32> {
    let glass = glass_color(v.position, vec4(v.color.rgb, v.transmission), normalize(v.normal), v.world_position, true);
    return vec4(glass.rgb + view.exposure * v.color.rgb * v.color.a, 1.0);
}
