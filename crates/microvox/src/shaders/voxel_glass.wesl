import bevy_pbr::render::{
    clustered_forward as clustering,
    mesh_view_bindings as view_bindings,
    mesh_view_bindings::view,
    pbr_lighting as lighting,
    view_transformations::{frag_coord_to_ndc, position_ndc_to_world},
};
import bevy_render::maths::quat_rotate;

enable wgpu_mesh_shader;
@if(DUAL_SOURCE_BLENDING)
enable dual_source_blending;

// Fragment stage of the glass pass, drawn over the lit image: what lies
// behind the pane is filtered through its tint, and a Fresnel reflection of
// the sky and the point lights is added on top. With dual-source blending
// the pipeline blends `reflection + behind * pass_through` per channel;
// without it the pass-through is averaged into alpha.
//
// The reflection is deliberately lean: panes can cover much of the frame,
// and Bevy's environment map and point light functions (light probe
// iteration, two cubemap samples, sphere lights, multiscatter) cost a few
// milliseconds there. One specular cubemap sample and a bare GGX highlight
// per lamp give the same look at a fraction of the price.

struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    // Tint in rgb, transmittance in alpha.
    @per_primitive @location(1) @interpolate(flat) color: u32,
    @per_primitive @location(2) @interpolate(flat) face: u32,
}

struct FragmentOutput {
    @if(DUAL_SOURCE_BLENDING)
    @location(0) @blend_src(0) reflection: vec4<f32>,
    @if(DUAL_SOURCE_BLENDING)
    @location(0) @blend_src(1) pass_through: vec4<f32>,
    @else
    @location(0) reflection: vec4<f32>,
}

const FACE_NORMALS = array<vec3<f32>, 6>(
    vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
);

// Glass is smooth but a voxel pane is not a polished sheet: a little
// roughness keeps lamp highlights from being single bright pixels.
const GLASS_ROUGHNESS: f32 = 0.15;
// Reflectance of glass at normal incidence; Fresnel takes it to one at
// grazing angles.
const GLASS_F0: f32 = 0.04;
// The environment map holds the sky alone, so a pane would reflect sky
// where the street in front of it should be; part of it keeps panes from
// going milky while the Fresnel falloff still reads.
const SKY_SHARE: f32 = 0.7;
// Share of the reflection kept at grazing incidence. A voxel pane that is
// not axis aligned is a staircase whose one-voxel step sides are seen
// edge-on, where Fresnel reflects nearly everything: left alone they draw
// bright streaks across the pane, so the grazing end is damped.
const GRAZING_SHARE: f32 = 0.25;

// The view's environment map in direction `dir`, at the mip glass's
// roughness calls for; zero without one. Follows Bevy's `compute_radiances`
// for the view probe alone (no reflection probes, no irradiance).
@if(ENVIRONMENT_MAP)
fn sky_radiance(dir: vec3<f32>) -> vec3<f32> {
    let probes = &view_bindings::light_probes;
    let index = (*probes).view_cubemap_index;
    if index < 0 {
        return vec3<f32>(0.0);
    }
    // Rotating the direction by the view rotation rotates the cubemap
    // itself; cube maps are left-handed, so z is negated.
    var sample_dir = quat_rotate((*probes).view_rotation, dir);
    sample_dir.z = -sample_dir.z;
    @if(MULTIPLE_LIGHT_PROBES_IN_ARRAY) {
        let level = GLASS_ROUGHNESS
            * f32(textureNumLevels(view_bindings::specular_environment_maps[index]) - 1u);
        return textureSampleLevel(
            view_bindings::specular_environment_maps[index],
            view_bindings::environment_map_sampler,
            sample_dir,
            level).rgb * (*probes).intensity_for_view;
    }
    @if(!MULTIPLE_LIGHT_PROBES_IN_ARRAY) {
        let level = GLASS_ROUGHNESS * f32((*probes).smallest_specular_mip_level_for_view);
        return textureSampleLevel(
            view_bindings::specular_environment_map,
            view_bindings::environment_map_sampler,
            sample_dir,
            level).rgb * (*probes).intensity_for_view;
    }
}

// The specular highlight of point light `light_id` on a dielectric at `P`:
// GGX with Bevy's distance attenuation, without its sphere-light and
// multiscatter refinements.
fn lamp_highlight(light_id: u32, P: vec3<f32>, N: vec3<f32>, V: vec3<f32>, NdotV: f32, roughness: f32) -> vec3<f32> {
    let light = &view_bindings::clustered_lights.data[light_id];
    let to_light = (*light).position_radius.xyz - P;
    let distance_square = max(dot(to_light, to_light), 1e-4);
    let L = to_light * inverseSqrt(distance_square);
    let NdotL = dot(N, L);
    if NdotL <= 0.0 {
        return vec3<f32>(0.0);
    }
    let H = normalize(L + V);
    let NdotH = max(dot(N, H), 0.0);
    let VdotH = max(dot(V, H), 0.0);
    let D = lighting::D_GGX(roughness, NdotH);
    let Vis = lighting::V_SmithGGXCorrelated(roughness, NdotV, NdotL);
    let F = lighting::F_Schlick(GLASS_F0, 1.0, VdotH);
    let attenuation = lighting::getDistanceAttenuation(distance_square, (*light).color_inverse_square_range.w);
    return (*light).color_inverse_square_range.rgb * (D * Vis * F * NdotL * attenuation);
}

@fragment
fn fragment(in: FragmentInput) -> FragmentOutput {
    let c = unpack4x8unorm(in.color);
    let tint = c.rgb;
    let transmittance = c.a;
    // The share of light that gets through, coloured by the tint.
    let pass_through = tint * transmittance;

    let world_position = position_ndc_to_world(frag_coord_to_ndc(in.position));
    let N = FACE_NORMALS[in.face & 7u];
    let V = normalize(view.world_position - world_position);
    let NdotV = max(dot(N, V), 0.0001);
    let roughness = lighting::perceptualRoughnessToRoughness(GLASS_ROUGHNESS);

    let view_z = dot(vec4<f32>(
        view.view_from_world[0].z,
        view.view_from_world[1].z,
        view.view_from_world[2].z,
        view.view_from_world[3].z
    ), vec4(world_position, 1.0));
    let is_orthographic = view.clip_from_view[3].w == 1.0;
    let cluster_index = clustering::view_fragment_cluster_index(in.position.xy, view_z, is_orthographic);
    var ranges = clustering::unpack_clusterable_object_index_ranges(cluster_index);

    var reflection = vec3<f32>(0.0);
    // The sky, mirrored with a Schlick Fresnel.
    @if(ENVIRONMENT_MAP) {
        reflection += sky_radiance(reflect(-V, N)) * SKY_SHARE
            * lighting::F_Schlick(GLASS_F0, 1.0, NdotV);
    }
    // Highlights of the point lights in reach, unshadowed: a pane
    // reflecting a lamp it cannot see is a small, sharp error.
    for (var i = ranges.first_point_light_index_offset; i < ranges.first_spot_light_index_offset; i++) {
        let light_id = clustering::get_clusterable_object_id(i);
        reflection += lamp_highlight(light_id, world_position, N, V, NdotV, roughness);
    }
    reflection *= view.exposure * mix(GRAZING_SHARE, 1.0, NdotV);

    @if(DUAL_SOURCE_BLENDING)
    return FragmentOutput(vec4(reflection, 0.0), vec4(pass_through, 1.0));
    @if(!DUAL_SOURCE_BLENDING)
    return FragmentOutput(vec4(reflection, (pass_through.r + pass_through.g + pass_through.b) / 3.0));
}
