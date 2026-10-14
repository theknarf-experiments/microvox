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
@group(2) @binding(0) var gbuffer: texture_2d<f32>;
@group(2) @binding(1) var depth_texture: texture_depth_2d;
@group(2) @binding(2) var shadow_mask: texture_2d<f32>;

const FACE_NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);

// --- Lighting -------------------------------------------------------------

// Bevy's PBR lighting without its shadow maps: the sun is shadowed by the
// traced mask, point and spot lights are unshadowed for now, and the
// environment map and ambient light are Bevy's.
fn voxel_lighting(in: PbrInput, sun_shadow: f32) -> vec4<f32> {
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
        direct += lighting::directional_light(i, &lighting_input, true) * sun_shadow;
    }

    var indirect = vec3<f32>(0.0);
    @if(ENVIRONMENT_MAP) {
        let env = environment_map::environment_map_light(&lighting_input, &ranges, false);
        indirect += env.diffuse + env.specular;
    }
    indirect += ambient::ambient_light(in.world_position, in.N, in.V, NdotV, diffuse_color, F0, perceptual_roughness, vec3<f32>(1.0));

    return vec4<f32>(view.exposure * (direct + indirect), base_color.a);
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
    let normal = FACE_NORMALS[u32(round(g.a * 255.0)) - 1u];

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
        sun_shadow = textureLoad(shadow_mask, px, 0).r;
    }
    let lit = voxel_lighting(pbr_input, sun_shadow);
    return main_pass_post_lighting_processing(pbr_input, lit);
}
