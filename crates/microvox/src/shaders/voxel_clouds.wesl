// Volumetric clouds, in compute: bakes the tiling noise the cloud density is
// built from (once), and marches the cloud layer for one view at a fraction
// of its resolution. Each texel whose block of pixels shows some sky marches
// its ray through the shell between the layer's base and top, lights each
// sample by the sun (a short cone of optical depth taps, the sun's colour
// at the sample from the atmosphere's transmittance LUT) and the sky (an
// average of the sky-view LUT), fogs the result with the aerial perspective
// in front of it, and stores the radiance and the transmittance. Texels with
// no sky in their block are stored with a negative alpha, which the
// composite (voxel_cloud_composite.wesl) skips.
//
// The atmosphere functions below are copied from bevy_pbr's atmosphere
// (functions.wesl, bruneton_functions.wesl) to read the radii and LUT sizes
// from `params`: importing them would pull in the atmosphere's own group 0.

import bevy_render::maths::{PI, HALF_PI, fast_acos_4};
import bevy_render::view::View;

struct CloudParams {
    // Distance the noise has drifted (wind on xz, rise on y), wrapped.
    offset: vec3<f32>,
    // Share of the sky covered, 0..1.
    coverage: f32,
    // Unit direction towards the sun, world space.
    sun_dir: vec3<f32>,
    // Extinction per metre at full cloud density.
    density: f32,
    // Sun colour times illuminance, above the atmosphere.
    sun_illuminance: vec3<f32>,
    // Altitudes of the layer's base and top above the ground.
    bottom: f32,
    top: f32,
    inner_radius: f32,
    outer_radius: f32,
    frame: u32,
    world_to_atmosphere: mat4x4<f32>,
    ground_albedo: vec3<f32>,
    // Pixels per march texel along each axis.
    scale: u32,
    transmittance_lut_size: vec2<u32>,
    sky_view_lut_size: vec2<u32>,
    aerial_view_lut_size: vec3<u32>,
    aerial_view_lut_max_distance: f32,
    viewport_size: vec2<u32>,
    // Unit wind direction on xz, zero in still air.
    wind_dir: vec2<f32>,
    // The camera the cloud shadow map is centred on, world space.
    camera: vec3<f32>,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> params: CloudParams;
@group(0) @binding(2) var transmittance_lut: texture_2d<f32>;
@group(0) @binding(3) var aerial_view_lut: texture_3d<f32>;
@group(0) @binding(4) var sky_view_lut: texture_2d<f32>;
@group(0) @binding(5) var atmosphere_sampler: sampler;
@group(0) @binding(6) var depth_texture: texture_depth_2d;
@group(0) @binding(7) var shape_noise: texture_3d<f32>;
@group(0) @binding(8) var detail_noise: texture_3d<f32>;
@group(0) @binding(9) var weather_map: texture_2d<f32>;
@group(0) @binding(10) var noise_sampler: sampler;
@group(0) @binding(11) var march_out: texture_storage_2d<rgba16float, write>;

// The bake's own layout: storage views of the noise textures.
@group(0) @binding(20) var shape_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(21) var detail_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(22) var weather_out: texture_storage_2d<rgba8unorm, write>;
// The mip chains' layouts: a level in, the next one out.
@group(0) @binding(25) var mip_3d_in: texture_3d<f32>;
@group(0) @binding(26) var mip_3d_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(27) var mip_2d_in: texture_2d<f32>;
@group(0) @binding(28) var mip_2d_out: texture_storage_2d<rgba8unorm, write>;

// The shadow pass's output (its layout also binds `params` and the noise
// at the march's numbers).
@group(0) @binding(23) var shadow_out: texture_storage_2d<rgba8unorm, write>;
// The panorama the glass reflects, written after the shadow (its layout
// also binds the atmosphere LUTs at the march's numbers).
@group(0) @binding(24) var panorama_out: texture_storage_2d<rgba16float, write>;

const FRAC_2_PI: f32 = 0.15915494309;

// World sizes of one tile of each noise texture, in metres.
const SHAPE_TILE: f32 = 5120.0;
const DETAIL_TILE: f32 = 320.0;
const WEATHER_TILE: f32 = 40960.0;

// The march: at most this many steps, and this many optical depth taps
// towards the sun per sample.
const MAX_STEPS: u32 = 80u;
const SUN_TAPS: i32 = 6;
const LONG_SUN_TAP: f32 = 1500.0;
// The glass reflections' panorama marches cheaper.
const PANORAMA_STEPS: u32 = 24u;
const PANORAMA_SUN_TAPS: i32 = 3;
// Steps grow with distance as this share of it, between MIN_STEP and
// MAX_STEP. Longer steps hit or miss the small eroded parts of a cloud
// depending on where they fall, which (with the jitter) shows as speckle
// and, as the camera moves, as clouds popping in and out; distance-relative
// steps keep the sampling as fine on screen near and far, and fine enough
// to fly through a cloud.
const STEP_SHARE: f32 = 0.016;
const MIN_STEP: f32 = 24.0;
const MAX_STEP: f32 = 300.0;
// The sun's light is worked out at points this many steps apart along the
// ray and interpolated between them: it changes smoothly with the depth
// into a cloud, while the density needs every step, and the sun's taps are
// most of a march's cost.
const LIGHT_STEPS: f32 = 3.0;
// The search through empty stretches steps this share of the distance (at
// least two steps), reading the density averaged over its whole stride so
// a cloud anywhere in it still shows.
const SEARCH_SHARE: f32 = 0.05;
// Full-detail samples taken after the last non-empty one before the march
// goes back to the cheap search.
const EMPTY_SAMPLES: u32 = 8u;
// Clouds thin out to nothing between these distances, and fade into the
// sky Bevy drew between the next two (past the aerial-view LUT's 32 km).
const DENSITY_FADE_START: f32 = 40000.0;
const DENSITY_FADE_END: f32 = 55000.0;
const HORIZON_FADE_START: f32 = 28000.0;
const HORIZON_FADE_END: f32 = 50000.0;
// Detail erosion fades out between these distances, past which it can no
// longer be seen (a hard cut would pop as clouds cross it).
const DETAIL_FADE_START: f32 = 20000.0;
const DETAIL_FADE_END: f32 = 25000.0;
// Single-scattering albedo of cloud droplets.
const ALBEDO: f32 = 0.99;
// The cloud shadow map: SHADOW_SIZE² texels over SHADOW_EXTENT metres,
// wrapped around the camera. Readers (voxel_lighting.wesl,
// voxel_trace.wesl, voxel_glass.wesl) repeat the extent.
const SHADOW_SIZE: u32 = 512u;
const SHADOW_EXTENT: f32 = 8192.0;
// Sun light under the thickest cloud, so shadows stay soft.
const SHADOW_FLOOR: f32 = 0.25;
// Steps through the layer towards the sun, and straight up per column of
// the overhead cover.
const SHADOW_STEPS: u32 = 12u;
const COVER_STEPS: u32 = 6u;
// The overhead cover averages the column above a point and four around it
// this far off, so it follows the clouds of the sky a point sees rather
// than the one cloud straight above it.
const COVER_RADIUS: f32 = 800.0;

// --- Noise -----------------------------------------------------------------

// PCG3D (Jarzynski and Olano 2020).
fn pcg3d(p: vec3<u32>) -> vec3<u32> {
    var v = p * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> vec3(16u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// Three uniform numbers in 0..1 for a lattice cell, wrapped to the period so
// the noise tiles exactly.
fn cell_hash(cell: vec3<i32>, period: vec3<i32>, seed: u32) -> vec3<f32> {
    let wrapped = vec3<u32>(((cell % period) + period) % period);
    return vec3<f32>(pcg3d(wrapped + vec3(seed * 0x9e37u, seed * 0x7f4au, seed * 0x3c6eu)) >> vec3(8u)) / 16777216.0;
}

// Tiling gradient noise, roughly -1..1; `p` in lattice cells.
fn perlin(p: vec3<f32>, period: vec3<i32>, seed: u32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    var corners: array<f32, 8>;
    for (var c = 0; c < 8; c++) {
        let o = vec3(c & 1, (c >> 1) & 1, (c >> 2) & 1);
        let g = cell_hash(i + o, period, seed) * 2.0 - 1.0;
        corners[c] = dot(g, f - vec3<f32>(o));
    }
    let x0 = mix(mix(corners[0], corners[1], u.x), mix(corners[2], corners[3], u.x), u.y);
    let x1 = mix(mix(corners[4], corners[5], u.x), mix(corners[6], corners[7], u.x), u.y);
    return mix(x0, x1, u.z);
}

// Tiling Perlin fbm in 0..1: `p` in tile units, `freq` cells per tile at
// the first octave. Flat noise (2D) uses a z period of one.
fn perlin_fbm(p: vec3<f32>, freq: i32, octaves: i32, flat: bool, seed: u32) -> f32 {
    var sum = 0.0;
    var amplitude = 0.5;
    var total = 0.0;
    var f = freq;
    for (var o = 0; o < octaves; o++) {
        let period = vec3(f, f, select(f, 1, flat));
        let q = p * vec3(f32(f), f32(f), select(f32(f), 0.0, flat));
        sum += amplitude * perlin(q, period, seed + u32(o));
        total += amplitude;
        amplitude *= 0.5;
        f *= 2;
    }
    return saturate(sum / total * 1.4 + 0.5);
}

// Inverted tiling Worley noise: 1 at feature points, falling to 0 a cell
// away. `p` in lattice cells.
fn worley(p: vec3<f32>, period: i32, flat: bool, seed: u32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let periods = vec3(period, period, select(period, 1, flat));
    let z_range = select(1, 0, flat);
    var nearest = 1e9;
    for (var z = -z_range; z <= z_range; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let o = vec3(x, y, z);
                var h = cell_hash(i + o, periods, seed);
                if flat {
                    h.z = 0.0;
                }
                let d = vec3<f32>(o) + h - f;
                nearest = min(nearest, dot(d, d));
            }
        }
    }
    return 1.0 - saturate(sqrt(nearest));
}

// Three octaves of inverted Worley noise, `freq` cells per tile at the
// first; `p` in tile units.
fn worley_fbm(p: vec3<f32>, freq: i32, flat: bool, seed: u32) -> f32 {
    let z = select(1.0, 0.0, flat);
    let s = vec3(1.0, 1.0, z);
    return worley(p * s * f32(freq), freq, flat, seed) * 0.625
        + worley(p * s * f32(freq * 2), freq * 2, flat, seed + 1u) * 0.25
        + worley(p * s * f32(freq * 4), freq * 4, flat, seed + 2u) * 0.125;
}

fn remap(v: f32, lo: f32, hi: f32, new_lo: f32, new_hi: f32) -> f32 {
    return new_lo + (v - lo) / (hi - lo) * (new_hi - new_lo);
}

// One mip level of a noise texture: the average of the 2x2x2 (2x2) texels
// of the level before.
@compute @workgroup_size(4, 4, 4)
fn mip_3d(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= textureDimensions(mip_3d_out)) {
        return;
    }
    var sum = vec4(0.0);
    for (var i = 0u; i < 8u; i++) {
        sum += textureLoad(mip_3d_in, id * 2u + vec3(i & 1u, (i >> 1u) & 1u, i >> 2u), 0);
    }
    textureStore(mip_3d_out, id, sum / 8.0);
}

@compute @workgroup_size(4, 4)
fn mip_2d(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(mip_2d_out)) {
        return;
    }
    var sum = vec4(0.0);
    for (var i = 0u; i < 4u; i++) {
        sum += textureLoad(mip_2d_in, id.xy * 2u + vec2(i & 1u, i >> 1u), 0);
    }
    textureStore(mip_2d_out, id.xy, sum / 4.0);
}

// Base shape: R the Perlin-Worley that rounds out the cloud bodies (Perlin
// fbm lifted onto inverted Worley fbm), GBA Worley fbm at rising
// frequencies that erode it.
@compute @workgroup_size(4, 4, 4)
fn bake_shape(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = (vec3<f32>(id) + 0.5) / 128.0;
    let perlin = perlin_fbm(p, 4, 5, false, 1u);
    let cells = worley_fbm(p, 4, false, 10u);
    // Stretched over its typical range so the coverage threshold carves
    // separate bodies out of it rather than one sheet.
    let perlin_worley = saturate(remap(remap(perlin, 0.0, 1.0, cells, 1.0), 0.55, 0.95, 0.0, 1.0));
    textureStore(shape_out, id, vec4(
        perlin_worley,
        worley_fbm(p, 4, false, 20u),
        worley_fbm(p, 8, false, 30u),
        worley_fbm(p, 16, false, 40u),
    ));
}

// Detail: Worley fbm at rising frequencies, eroding the edges.
@compute @workgroup_size(4, 4, 4)
fn bake_detail(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = (vec3<f32>(id) + 0.5) / 32.0;
    textureStore(detail_out, id, vec4(
        worley_fbm(p, 2, false, 50u),
        worley_fbm(p, 4, false, 60u),
        worley_fbm(p, 8, false, 70u),
        1.0,
    ));
}

// Weather: R where clouds may form (low-frequency Perlin fbm broken up by
// Worley cells), G the cloud type (0 stratus, 0.5 stratocumulus, 1
// cumulus), B a density multiplier in 0.5..1.
@compute @workgroup_size(8, 8)
fn bake_weather(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = vec3((vec2<f32>(id.xy) + 0.5) / 512.0, 0.0);
    let seed = perlin_fbm(p, 8, 5, true, 80u);
    let breakup = worley_fbm(p, 16, true, 90u);
    let coverage = saturate(remap(seed, 0.2, 0.8, 0.0, 1.0)) * mix(0.55, 1.0, breakup);
    let kind = saturate(remap(perlin_fbm(p, 4, 3, true, 100u), 0.25, 0.75, 0.3, 1.0));
    let density = 0.5 + 0.5 * perlin_fbm(p, 16, 3, true, 110u);
    textureStore(weather_out, id.xy, vec4(coverage, kind, density, 1.0));
}

// --- Atmosphere (copied from bevy_pbr, see the header) -----------------------

fn unit_to_sub_uvs(val: vec2<f32>, resolution: vec2<f32>) -> vec2<f32> {
    return (val + 0.5f / resolution) * (resolution / (resolution + 1.0f));
}

fn distance_to_top_atmosphere_boundary(r: f32, mu: f32) -> f32 {
    let positive_discriminant = max(r * r * (mu * mu - 1.0) + params.outer_radius * params.outer_radius, 0.0);
    return max(-r * mu + sqrt(positive_discriminant), 0.0);
}

fn ray_intersects_ground(r: f32, mu: f32) -> bool {
    return mu < 0.0 && r * r * (mu * mu - 1.0) + params.inner_radius * params.inner_radius >= 0.0;
}

fn get_local_r(r: f32, mu: f32, t: f32) -> f32 {
    return sqrt(t * t + 2.0 * r * mu * t + r * r);
}

fn transmittance_lut_r_mu_to_uv(r: f32, mu: f32) -> vec2<f32> {
    let H = sqrt(params.outer_radius * params.outer_radius - params.inner_radius * params.inner_radius);
    let rho = sqrt(max(r * r - params.inner_radius * params.inner_radius, 0.0));
    let d = distance_to_top_atmosphere_boundary(r, mu);
    let d_min = params.outer_radius - r;
    let d_max = rho + H;
    let u = (d - d_min) / (d_max - d_min);
    let v = rho / H;
    return vec2<f32>(u, v);
}

fn sample_transmittance_lut(r: f32, mu: f32) -> vec3<f32> {
    let uv = transmittance_lut_r_mu_to_uv(r, mu);
    return textureSampleLevel(transmittance_lut, atmosphere_sampler, uv, 0.0).rgb;
}

fn sample_transmittance_lut_segment(r: f32, mu: f32, t: f32) -> vec3<f32> {
    let r_t = get_local_r(r, mu, t);
    let mu_t = clamp((r * mu + t) / r_t, -1.0, 1.0);
    if ray_intersects_ground(r, mu) {
        return min(
            sample_transmittance_lut(r_t, -mu_t) / sample_transmittance_lut(r, -mu),
            vec3(1.0)
        );
    } else {
        return min(
            sample_transmittance_lut(r, mu) / sample_transmittance_lut(r_t, mu_t), vec3(1.0)
        );
    }
}

fn sky_view_lut_r_mu_azimuth_to_uv(r: f32, mu: f32, azimuth: f32) -> vec2<f32> {
    let u = (azimuth * FRAC_2_PI) + 0.5;
    let v_horizon = sqrt(r * r - params.inner_radius * params.inner_radius);
    let cos_beta = v_horizon / r;
    let beta = fast_acos_4(cos_beta);
    let horizon_zenith = PI - beta;
    let view_zenith = fast_acos_4(mu);
    let l = view_zenith - horizon_zenith;
    let abs_l = abs(l);
    let v = 0.5 + 0.5 * sign(l) * sqrt(abs_l / HALF_PI);
    return unit_to_sub_uvs(vec2(u, v), vec2<f32>(params.sky_view_lut_size));
}

fn sample_aerial_view_lut(uv: vec2<f32>, t: f32) -> vec3<f32> {
    let t_max = params.aerial_view_lut_max_distance;
    let num_slices = f32(params.aerial_view_lut_size.z);
    let uvw = vec3(uv, saturate(t / t_max - 0.5 / num_slices));
    let sample = textureSampleLevel(aerial_view_lut, atmosphere_sampler, uvw, 0.0);
    let t_slice = t_max / num_slices;
    let fade = saturate(t / t_slice);
    return exp(sample.rgb) * fade;
}

// --- Cloud density ---------------------------------------------------------

// Distances along a ray from radius `r` (zenith cosine `mu`) to a sphere of
// radius `radius`: near and far, either negative when behind; both -1 when
// the ray misses. Written to avoid cancellation at planet scale.
fn sphere_hits(r: f32, mu: f32, radius: f32) -> vec2<f32> {
    let rmu = r * mu;
    let disc = (radius - r) * (radius + r) + rmu * rmu;
    if disc < 0.0 {
        return vec2(-1.0);
    }
    let s = sqrt(disc);
    let product = (r - radius) * (r + radius);
    if rmu <= 0.0 {
        let far = s - rmu;
        return vec2(select(product / far, 0.0, far == 0.0), far);
    }
    let near = -rmu - s;
    return vec2(near, product / near);
}

// Height fraction through the layer of a point at radius `r`.
fn height_fraction(r: f32) -> f32 {
    return (r - params.inner_radius - params.bottom) / (params.top - params.bottom);
}

// Rises over [a, b] and falls over [c, d] of the height fraction.
fn trapezoid(h: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    return smoothstep(a, b, h) * (1.0 - smoothstep(c, d, h));
}

// Vertical profile of a cloud type: stratus thin and low, cumulus the full
// layer.
fn height_gradient(h: f32, kind: f32) -> f32 {
    let stratus = trapezoid(h, 0.0, 0.08, 0.15, 0.3);
    let stratocumulus = trapezoid(h, 0.0, 0.15, 0.35, 0.6);
    let cumulus = trapezoid(h, 0.0, 0.1, 0.6, 0.95);
    return select(
        mix(stratocumulus, cumulus, kind * 2.0 - 1.0),
        mix(stratus, stratocumulus, kind * 2.0),
        kind < 0.5,
    );
}

// Mip level at which a noise texture `size` texels over `tile` metres is
// averaged over `span` metres.
fn noise_lod(span: f32, tile: f32, size: u32) -> f32 {
    return max(log2(span * f32(size) / tile), 0.0);
}

// Extinction at world position `p` (height fraction `h`, ray distance `t`)
// in x, and the eroded but unscaled shape in y (for the ambient's depth
// term), with the shape and weather averaged over `span` metres and the
// detail over `detail_span`: a march step reads the density of the whole
// stretch it stands for, so a long step through a small eroded scrap of
// cloud sees a faint scrap rather than an opaque one (with the jitter,
// those flicker as speckle and pop as the camera moves). Detail erosion is
// skipped for the cheap search steps and the sun's far taps.
fn cloud_density(p: vec3<f32>, h: f32, t: f32, detail: bool, span: f32, detail_span: f32) -> vec2<f32> {
    if h <= 0.0 || h >= 1.0 {
        return vec2(0.0);
    }
    let weather_lod = noise_lod(span, WEATHER_TILE, textureDimensions(weather_map).x);
    let weather = textureSampleLevel(weather_map, noise_sampler, (p.xz - params.offset.xz * 0.3) / WEATHER_TILE, weather_lod);
    // Local coverage: the seed shifted by the global coverage, so 0 clears
    // the sky everywhere (the seed never exceeds one) and 1 closes it.
    let coverage = saturate(weather.r + 2.0 * params.coverage - 1.0);
    if coverage <= 0.0 {
        return vec2(0.0);
    }
    let gradient = height_gradient(h, weather.g);
    if gradient <= 0.0 {
        return vec2(0.0);
    }
    // Tops lean downwind.
    let lean = vec3(params.wind_dir.x, 0.0, params.wind_dir.y) * h * 500.0;
    let shape_lod = noise_lod(span, SHAPE_TILE, textureDimensions(shape_noise).x);
    let shape = textureSampleLevel(shape_noise, noise_sampler, (p - params.offset - lean) / SHAPE_TILE, shape_lod);
    let erosion = shape.g * 0.625 + shape.b * 0.25 + shape.a * 0.125;
    var base = remap(shape.r, -(1.0 - erosion), 1.0, 0.0, 1.0);
    // The shape above the local coverage's threshold, 0..1.
    base = saturate(remap(base * gradient, 1.0 - coverage, 1.0, 0.0, 1.0));
    if base <= 0.0 {
        return vec2(0.0);
    }
    let detail_share = 1.0 - smoothstep(DETAIL_FADE_START, DETAIL_FADE_END, t);
    if detail && detail_share > 0.0 {
        let detail_lod = noise_lod(detail_span, DETAIL_TILE, textureDimensions(detail_noise).x);
        let d = textureSampleLevel(detail_noise, noise_sampler, (p - params.offset * 1.6) / DETAIL_TILE, detail_lod);
        var fbm = d.r * 0.625 + d.g * 0.25 + d.b * 0.125;
        // Wispy at the base, billowy higher up.
        fbm = mix(fbm, 1.0 - fbm, saturate(h * 10.0));
        base = saturate(remap(base, fbm * 0.35 * detail_share, 1.0, 0.0, 1.0));
    }
    let fade = 1.0 - smoothstep(DENSITY_FADE_START, DENSITY_FADE_END, t);
    return vec2(base * weather.b * params.density * fade, base);
}

// --- Lighting --------------------------------------------------------------

fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = 1.0 + g2 - 2.0 * g * cos_theta;
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

// A strong forward lobe (the silver lining) and a weak backward one.
fn cloud_phase(cos_theta: f32, scale: f32) -> f32 {
    return mix(henyey_greenstein(cos_theta, 0.8 * scale), henyey_greenstein(cos_theta, -0.25 * scale), 0.3);
}

// Distance of the k-th tap towards the sun for the optical depth: 16, 48,
// 112, 240 and 496 m close to the sample; the last tap of a march is the
// long one (LONG_SUN_TAP) for the shadow of the cloud's bulk. Each tap
// stands for the stretch back to the previous one.
fn sun_tap(k: i32) -> f32 {
    return 32.0 * f32(1 << u32(k)) - 16.0;
}

var<workgroup> sky_samples: array<vec3<f32>, 16>;

// Fills `sky_samples`: the sky-view LUT seen from radius `r_cam` at eight
// azimuths, overhead (first eight) and just above the horizon. The caller
// waits on a barrier before `sky_ambient` reads them.
fn sample_sky(local: u32, r_cam: f32) {
    if local < 16u {
        let azimuth = (f32(local % 8u) + 0.5) / 8.0 * 2.0 * PI - PI;
        let mu = select(0.5, 0.05, local >= 8u);
        let uv = sky_view_lut_r_mu_azimuth_to_uv(r_cam, mu, azimuth);
        sky_samples[local] = textureSampleLevel(sky_view_lut, atmosphere_sampler, uv, 0.0).rgb;
    }
}

// Sky ambient for the cloud layer: the sky-view LUT averaged over azimuth,
// overhead and just above the horizon. Averaging makes the LUT's azimuth
// frame irrelevant.
struct SkyAmbient {
    top: vec3<f32>,
    horizon: vec3<f32>,
    // Undersides see the ground (lit like the horizon) and the horizon.
    bottom: vec3<f32>,
}

fn sky_ambient() -> SkyAmbient {
    var top = vec3(0.0);
    var horizon = vec3(0.0);
    for (var i = 0u; i < 8u; i++) {
        top += sky_samples[i];
        horizon += sky_samples[i + 8u];
    }
    top /= 8.0;
    horizon /= 8.0;
    return SkyAmbient(top, horizon, (params.ground_albedo * 0.5 + 0.5) * horizon);
}

// What a ray from `origin` (atmosphere space `origin_as`, radius `r_origin`)
// along `dir` (`dir_as`, zenith cosine `mu`) finds in the cloud layer: the
// in-scattered radiance (neither fogged nor exposed), the transmittance and
// the transmittance-weighted distance of the cloud.
struct CloudRay {
    radiance: vec3<f32>,
    transmittance: f32,
    depth: f32,
}

// The sun's light scattered towards the viewer per unit extinction at
// distance `t` along a ray: the sun dimmed by the atmosphere below the
// point (and gone once it sets there, later than for the ground) and by
// the cloud towards it, through `sun_taps` optical depth taps (the last
// one the long tap through the cloud's bulk), with multiple scattering as
// octaves of ever softer, more penetrating single scattering (Wrenninge et
// al.; `phases` holds the octaves' phase functions).
fn sun_light(
    origin: vec3<f32>, origin_as: vec3<f32>, dir: vec3<f32>, dir_as: vec3<f32>, t: f32,
    cos_theta: f32, phases: vec3<f32>, sun_taps: i32, detail: bool,
) -> vec3<f32> {
    let p = origin + t * dir;
    let p_as = origin_as + t * dir_as;
    let r_p = length(p_as);
    let mu_sun = dot(p_as / r_p, params.sun_dir);
    let mu_horizon = -sqrt(max((r_p - params.inner_radius) * (r_p + params.inner_radius), 0.0)) / r_p;
    let horizon_mu_margin = 0.0087; // sin(0.5 degrees)
    let sun_visible = smoothstep(mu_horizon, mu_horizon + horizon_mu_margin, mu_sun);
    if sun_visible <= 0.0 {
        return vec3(0.0);
    }
    let sun = params.sun_illuminance * sample_transmittance_lut(r_p, mu_sun) * sun_visible;
    var tau = 0.0;
    var previous = -16.0;
    for (var k = 0; k < sun_taps; k++) {
        let d = select(sun_tap(k), LONG_SUN_TAP, k == sun_taps - 1);
        let q = p + params.sun_dir * d;
        let h_q = height_fraction(length(p_as + params.sun_dir * d));
        // Each tap averages the stretch it stands for.
        tau += cloud_density(q, h_q, t, detail && k < 2, d - previous, d - previous).x * (d - previous);
        previous = d;
    }
    let powder = mix(1.0 - exp(-2.0 * tau), 1.0, saturate(cos_theta * 0.5 + 0.5));
    let octaves = phases.x * exp(-tau) + 0.5 * phases.y * exp(-0.5 * tau) + 0.25 * phases.z * exp(-0.25 * tau);
    return sun * octaves * powder;
}

// Step length at distance `t` along a ray.
fn step_length(t: f32) -> f32 {
    return clamp(t * STEP_SHARE, MIN_STEP, MAX_STEP);
}

// Marches the layer along a ray (`texel_angle` the angle a march texel
// spans) in at most `max_steps` steps, lighting
// each sample by the sun through `sun_taps` optical depth taps (the last
// one the long tap through the cloud's bulk) and by `ambient`; `detail`
// erodes the samples with the detail noise. `jitter` (0..1) offsets the
// first step.
fn march_ray(
    origin: vec3<f32>, origin_as: vec3<f32>, r_origin: f32, dir: vec3<f32>, dir_as: vec3<f32>, mu: f32,
    jitter: f32, ambient: SkyAmbient, max_steps: u32, sun_taps: i32, detail: bool, texel_angle: f32,
) -> CloudRay {
    let none = CloudRay(vec3(0.0), 1.0, 0.0);
    // The stretch of the ray inside the layer.
    let r_bottom = params.inner_radius + params.bottom;
    let r_top = params.inner_radius + params.top;
    let bottom_hits = sphere_hits(r_origin, mu, r_bottom);
    let top_hits = sphere_hits(r_origin, mu, r_top);
    var t0 = 0.0;
    var t1 = 0.0;
    if r_origin < r_bottom {
        // Below the layer: rays into the ground never reach it.
        if ray_intersects_ground(r_origin, mu) {
            return none;
        }
        t0 = bottom_hits.y;
        t1 = top_hits.y;
    } else if r_origin < r_top {
        t1 = select(top_hits.y, bottom_hits.x, bottom_hits.x > 0.0);
    } else {
        if top_hits.y <= 0.0 {
            return none;
        }
        t0 = max(top_hits.x, 0.0);
        t1 = select(top_hits.y, bottom_hits.x, bottom_hits.x > 0.0);
    }
    t0 = min(t0, 50000.0);
    t1 = min(t1, t0 + 60000.0);

    let cos_theta = dot(dir, params.sun_dir);
    var transmittance = 1.0;
    var radiance = vec3(0.0);
    var weighted_t = 0.0;
    var t = t0 + jitter * step_length(t0);
    var cheap = true;
    var empty = 0u;
    // How far back the last empty sample is, for a search hit.
    var search_stride = 0.0;
    // The multiple scattering octaves' phases (Wrenninge et al.): the
    // same for every sample of the ray.
    let phases = vec3(cloud_phase(cos_theta, 1.0), cloud_phase(cos_theta, 0.5), cloud_phase(cos_theta, 0.25));
    // The sun's light at the two points the samples interpolate between;
    // `light_t1` below zero until the ray first enters a cloud.
    var light_t0 = -1.0;
    var light_t1 = -1.0;
    var light0 = vec3(0.0);
    var light1 = vec3(0.0);
    for (var i = 0u; i < max_steps; i++) {
        if t >= t1 || transmittance < 0.01 {
            break;
        }
        // Stretched when the steps left would not reach the end of the
        // layer, so a ray never stops short of the far clouds.
        let dt = max(step_length(t), (t1 - t) / f32(max_steps - i));
        let p = origin + t * dir;
        let p_as = origin_as + t * dir_as;
        let r_p = length(p_as);
        let h = height_fraction(r_p);
        if cheap {
            // Search with long strides and no detail; on a hit, go back to
            // the last empty sample and march the cloud in full from there.
            let stride = max(2.0 * dt, t * SEARCH_SHARE);
            if cloud_density(p, h, t, false, stride, stride).x > 0.0 {
                cheap = false;
                empty = 0u;
                t = max(t - search_stride, t0);
            } else {
                t += stride;
            }
            search_stride = stride;
            continue;
        }
        // The noise is averaged over a cube of the sample's volume (the
        // step by the texel's width across it), so it stays as sharp as
        // the texels can show; the shape and weather also over as much of
        // the step as is longer than one of their texels, which a step
        // could otherwise jump a whole scrap of cloud with and make it
        // opaque.
        let width = t * texel_angle;
        let footprint = pow(dt * width * width, 1.0 / 3.0);
        let shape_texel = SHAPE_TILE / f32(textureDimensions(shape_noise).x);
        let sample = cloud_density(p, h, t, detail, max(footprint, dt - shape_texel), footprint);
        let sigma_t = sample.x;
        if sigma_t <= 0.0 {
            empty += 1u;
            cheap = empty >= EMPTY_SAMPLES;
            // This sample is the last empty one a search hit goes back to.
            search_stride = 0.0;
            t += dt;
            continue;
        }
        empty = 0u;

        // The sun's light between the two points around the sample, the
        // pair moved on (or started, entering a cloud) as the ray passes.
        if light_t1 < t {
            let spacing = LIGHT_STEPS * dt;
            if light_t1 < 0.0 || t - light_t1 > spacing {
                light_t0 = t;
                light0 = sun_light(origin, origin_as, dir, dir_as, t, cos_theta, phases, sun_taps, detail);
            } else {
                light_t0 = light_t1;
                light0 = light1;
            }
            light_t1 = light_t0 + spacing;
            light1 = sun_light(origin, origin_as, dir, dir_as, light_t1, cos_theta, phases, sun_taps, detail);
        }
        let in_scatter = mix(light0, light1, saturate((t - light_t0) / (light_t1 - light_t0)));
        let sky_light = mix(ambient.bottom, ambient.top, saturate(h)) * (1.0 - 0.5 * saturate(sample.y));
        let source = ALBEDO * sigma_t * (in_scatter + sky_light);

        // Energy-conserving integration over the step (Hillaire 2015).
        let step_transmittance = exp(-sigma_t * dt);
        radiance += transmittance * (source - source * step_transmittance) / sigma_t;
        weighted_t += transmittance * (1.0 - step_transmittance) * t;
        transmittance *= step_transmittance;
        t += dt;
    }
    return CloudRay(radiance, transmittance, weighted_t / max(1.0 - transmittance, 1e-4));
}

@compute @workgroup_size(8, 8)
fn march(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) local: u32) {
    let cam_as = (params.world_to_atmosphere * vec4(view.world_position, 1.0)).xyz;
    let r_cam = max(length(cam_as), params.inner_radius + 1.0);
    // Every thread reaches the barrier before any returns.
    sample_sky(local, r_cam);
    workgroupBarrier();
    let ambient = sky_ambient();

    let texel = id.xy;
    if any(texel >= textureDimensions(march_out)) {
        return;
    }

    // Sky gate: march only texels whose block shows some sky.
    let scale = params.scale;
    let last = vec2<i32>(params.viewport_size) - 1;
    var sky = false;
    for (var y = 0u; y < scale; y++) {
        for (var x = 0u; x < scale; x++) {
            let pixel = min(vec2<i32>(texel * scale + vec2(x, y)), last);
            sky = sky || textureLoad(depth_texture, pixel, 0) == 0.0;
        }
    }
    if !sky {
        textureStore(march_out, texel, vec4(0.0, 0.0, 0.0, -1.0));
        return;
    }

    // The ray through the block's centre.
    let pixel = (vec2<f32>(texel) + 0.5) * f32(scale);
    let uv = min(pixel / vec2<f32>(params.viewport_size), vec2(1.0));
    let ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let near = view.world_from_clip * vec4(ndc, 1.0, 1.0);
    let dir = normalize(near.xyz / near.w - view.world_position);
    let dir_as = normalize((params.world_to_atmosphere * vec4(dir, 0.0)).xyz);
    let up = cam_as / max(length(cam_as), 1.0);
    let mu = dot(dir_as, up);

    // A fresh offset every frame: a fixed one bands into contour lines
    // through the cloud. With the steps fine and the density averaged
    // over them, what it moves from frame to frame is small.
    let jitter = f32(pcg3d(vec3(texel, params.frame)).x >> 8u) / 16777216.0;
    // clip_from_view[1][1] is 1 / tan(fov / 2).
    let texel_angle = 2.0 * f32(scale) / (view.clip_from_view[1][1] * f32(params.viewport_size.y));
    let ray = march_ray(view.world_position, cam_as, r_cam, dir, dir_as, mu, jitter, ambient, MAX_STEPS, SUN_TAPS, true, texel_angle);

    var cloud = vec3(0.0);
    var cloud_transmittance = 1.0;
    if ray.transmittance < 1.0 {
        // Fog the cloud as if it sat at its transmittance-weighted depth.
        let air = sample_transmittance_lut_segment(r_cam, mu, ray.depth);
        let in_front = sample_aerial_view_lut(uv, min(ray.depth, params.aerial_view_lut_max_distance));
        cloud = ray.radiance * air + in_front * (1.0 - ray.transmittance);
        // Far clouds fade into the sky already drawn behind them, so the
        // end of the aerial-view LUT leaves no seam.
        let horizon = smoothstep(HORIZON_FADE_START, HORIZON_FADE_END, ray.depth);
        cloud *= 1.0 - horizon;
        cloud_transmittance = mix(ray.transmittance, 1.0, horizon);
    }
    textureStore(march_out, texel, vec4(cloud * view.exposure, cloud_transmittance));
}

// --- Panorama --------------------------------------------------------------

// The clouds of the upper hemisphere seen from the camera, for the glass
// reflections (voxel_glass.wesl's `sky_radiance`): texel u is the azimuth
// atan2(x, -z) / 2pi + 0.5, v the direction's height dir.y (equal area
// in elevation). rgb holds the cloud's radiance in front of the sky in
// the environment map's units (not exposed), a the share of the sky behind
// it that shows. A cheaper march than the view's: no detail noise, fewer
// steps and sun taps, and the aerial perspective approximated from the
// averaged sky (the aerial-view LUT covers the screen, not every
// direction): the sky's in-scatter along the ray, as far as the cloud is.
@compute @workgroup_size(8, 8)
fn panorama(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) local: u32) {
    let cam_as = (params.world_to_atmosphere * vec4(params.camera, 1.0)).xyz;
    let r_cam = max(length(cam_as), params.inner_radius + 1.0);
    sample_sky(local, r_cam);
    workgroupBarrier();
    let ambient = sky_ambient();

    let size = textureDimensions(panorama_out);
    if any(id.xy >= size) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let azimuth = (uv.x - 0.5) * 2.0 * PI;
    let flat = sqrt(max(1.0 - uv.y * uv.y, 0.0));
    let dir = vec3(sin(azimuth) * flat, uv.y, -cos(azimuth) * flat);
    let dir_as = normalize((params.world_to_atmosphere * vec4(dir, 0.0)).xyz);
    let up = cam_as / max(length(cam_as), 1.0);
    let mu = dot(dir_as, up);

    let jitter = f32(pcg3d(vec3(id.xy, params.frame)).x >> 8u) / 16777216.0;
    let texel_angle = 2.0 * PI / f32(size.x);
    let ray = march_ray(params.camera, cam_as, r_cam, dir, dir_as, mu, jitter, ambient, PANORAMA_STEPS, PANORAMA_SUN_TAPS, false, texel_angle);

    var cloud = vec3(0.0);
    var cloud_transmittance = 1.0;
    if ray.transmittance < 1.0 {
        let air = sample_transmittance_lut_segment(r_cam, mu, ray.depth);
        // The sky's in-scatter towards the ray's height, cut to the share
        // of the whole atmosphere's extinction that lies before the cloud.
        let sky = mix(ambient.horizon, ambient.top, saturate((mu - 0.05) / 0.45));
        let whole = sample_transmittance_lut(r_cam, mu);
        let in_front = sky * saturate((1.0 - air) / max(1.0 - whole, vec3(1e-3)));
        cloud = ray.radiance * air + in_front * (1.0 - ray.transmittance);
        let horizon = smoothstep(HORIZON_FADE_START, HORIZON_FADE_END, ray.depth);
        cloud *= 1.0 - horizon;
        cloud_transmittance = mix(ray.transmittance, 1.0, horizon);
    }
    textureStore(panorama_out, id.xy, vec4(cloud, cloud_transmittance));
}

// --- Shadows ---------------------------------------------------------------

// Optical depth of the layer above ground point `q` (atmosphere space
// `q_as`) along `dir`, which climbs with dir.y > 0, in `steps` midpoint
// samples between the base and the top. The layer is flat this close.
fn layer_depth(q: vec3<f32>, q_as: vec3<f32>, dir: vec3<f32>, steps: u32, detail: bool) -> f32 {
    let r_q = length(q_as);
    let t0 = max(params.inner_radius + params.bottom - r_q, 0.0) / dir.y;
    let t1 = max(params.inner_radius + params.top - r_q, 0.0) / dir.y;
    let dt = (t1 - t0) / f32(steps);
    var tau = 0.0;
    for (var i = 0u; i < steps; i++) {
        let t = t0 + (f32(i) + 0.5) * dt;
        let h = height_fraction(length(q_as + dir * t));
        tau += cloud_density(q + dir * t, h, 0.0, detail, 0.0, 0.0).x * dt;
    }
    return tau;
}

// The cloud shadow map, over the ground (y = 0) around the camera: R the
// sun's transmittance from the ground point through the layer (floored at
// SHADOW_FLOOR, one with the sun down), G the cloud cover overhead, 0..1.
// Texel `id` holds, of the ground points it stands for every
// SHADOW_EXTENT, the one nearest the camera, so a reader finds a point by
// wrapping its position. A reader above the ground first slides its point
// down the sun's direction to y = 0 (with the same clamped elevation
// as here), so the shadow of a cloud lands where the sun puts it.
//
// Each frame refreshes one texel of every 2x2 block, in turn: the clouds
// drift a fraction of a texel in the four frames a texel waits.
@compute @workgroup_size(8, 8)
fn shadow(@builtin(global_invocation_id) id: vec3<u32>) {
    let phase = params.frame % 4u;
    let texel = id.xy * 2u + vec2(phase & 1u, phase >> 1u);
    if any(texel >= vec2(SHADOW_SIZE)) {
        return;
    }
    let texel_size = SHADOW_EXTENT / f32(SHADOW_SIZE);
    let base = (vec2<f32>(texel) + 0.5) * texel_size;
    let ground = base + SHADOW_EXTENT * round((params.camera.xz - base) / SHADOW_EXTENT);
    let q = vec3(ground.x, 0.0, ground.y);
    let q_as = (params.world_to_atmosphere * vec4(q, 1.0)).xyz;

    var sun = 1.0;
    if params.sun_dir.y > 0.0 {
        let dir = normalize(vec3(params.sun_dir.x, max(params.sun_dir.y, 0.1), params.sun_dir.z));
        sun = max(exp(-layer_depth(q, q_as, dir, SHADOW_STEPS, true)), SHADOW_FLOOR);
    }

    // Each column's cover is 1 - exp(-2 tau): a thin veil counts a little,
    // any real cloud fully.
    var cover = 0.0;
    for (var k = 0; k < 5; k++) {
        let angle = f32(k) * HALF_PI + 0.4;
        let offset = select(vec3(cos(angle), 0.0, sin(angle)) * COVER_RADIUS, vec3(0.0), k == 4);
        let tau = layer_depth(q + offset, q_as + offset, vec3(0.0, 1.0, 0.0), COVER_STEPS, false);
        cover += (1.0 - exp(-2.0 * tau)) * 0.2;
    }
    textureStore(shadow_out, texel, vec4(sun, cover, 0.0, 1.0));
}
