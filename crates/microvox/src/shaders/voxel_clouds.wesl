// Volumetric clouds, in compute: bakes the tiling noise the cloud density is
// built from (once), and marches the cloud layer for one view at a fraction
// of its resolution, then blends the march with the previous frames'. Each texel whose block of pixels shows some sky marches
// its ray through the shell between the layer's base and top, lights each
// sample by the sun (a short cone of optical depth taps, the sun's colour
// at the sample from the atmosphere's transmittance LUT) and the sky (an
// average of the sky-view LUT), fogs the result with the aerial perspective
// in front of it, and stores the radiance and the transmittance. Texels with
// no sky in their block are stored with a negative alpha, which the
// composite (voxel_cloud_composite.wesl) skips.
//
// Each march texel starts its steps at a different offset every frame, so a
// single frame is grainy; the resolve reprojects the previous result by the
// cloud's depth and blends a tenth of the new march into it, clipped to the
// new march's neighbourhood so moving clouds and the camera leave no trail.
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
    // 1 when the resolve's history holds the previous frame's clouds.
    history: u32,
    // The previous frame's view, to reproject the history with.
    previous_clip_from_world: mat4x4<f32>,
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
// Distance along the ray to the cloud a march texel shows.
@group(0) @binding(12) var march_depth_out: texture_storage_2d<r32float, write>;

// The resolve's own layout (it also binds `view` and `params`): this
// frame's march and depth, the previous resolve and the output.
@group(0) @binding(13) var current_march: texture_2d<f32>;
@group(0) @binding(14) var current_depth: texture_2d<f32>;
@group(0) @binding(15) var history: texture_2d<f32>;
@group(0) @binding(16) var resolve_out: texture_storage_2d<rgba16float, write>;

// The bake's own layout: storage views of the noise textures.
@group(0) @binding(20) var shape_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(21) var detail_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(22) var weather_out: texture_storage_2d<rgba8unorm, write>;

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

// The march: at most this many steps, longer with distance, and this many
// optical depth taps towards the sun per sample.
const MAX_STEPS: u32 = 64u;
const SUN_TAPS: i32 = 6;
const LONG_SUN_TAP: f32 = 1500.0;
// The glass reflections' panorama marches cheaper.
const PANORAMA_STEPS: u32 = 24u;
const PANORAMA_SUN_TAPS: i32 = 3;
const NEAR_STEP: f32 = 60.0;
const FAR_STEP: f32 = 600.0;
// Close to the ray's origin steps shrink to this share of the distance, but
// no shorter than MIN_STEP, so a cloud the camera flies through is sampled
// finer than its own detail noise.
const CLOSE_STEP_SHARE: f32 = 0.25;
const MIN_STEP: f32 = 15.0;
// Full-detail samples taken after the last non-empty one before the march
// goes back to cheap double steps.
const EMPTY_SAMPLES: u32 = 8u;
// Clouds thin out to nothing between these distances, and fade into the
// sky Bevy drew between the next two (past the aerial-view LUT's 32 km).
const DENSITY_FADE_START: f32 = 40000.0;
const DENSITY_FADE_END: f32 = 55000.0;
const HORIZON_FADE_START: f32 = 28000.0;
const HORIZON_FADE_END: f32 = 50000.0;
// Detail erosion only where it can still be seen.
const DETAIL_DISTANCE: f32 = 25000.0;
// Share of the new march the resolve blends into the history.
const HISTORY_BLEND: f32 = 0.1;
// Depth reprojected for a texel that shows no cloud: only the direction
// matters that far out.
const NO_CLOUD_DEPTH: f32 = 100000.0;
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

// Extinction at world position `p` (height fraction `h`, ray distance `t`)
// in x, and the eroded but unscaled shape in y (for the ambient's depth
// term). Detail erosion is skipped for the cheap search steps and the sun's
// far taps.
fn cloud_density(p: vec3<f32>, h: f32, t: f32, detail: bool) -> vec2<f32> {
    if h <= 0.0 || h >= 1.0 {
        return vec2(0.0);
    }
    let weather = textureSampleLevel(weather_map, noise_sampler, (p.xz - params.offset.xz * 0.3) / WEATHER_TILE, 0.0);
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
    let shape = textureSampleLevel(shape_noise, noise_sampler, (p - params.offset - lean) / SHAPE_TILE, 0.0);
    let erosion = shape.g * 0.625 + shape.b * 0.25 + shape.a * 0.125;
    var base = remap(shape.r, -(1.0 - erosion), 1.0, 0.0, 1.0);
    // The shape above the local coverage's threshold, 0..1.
    base = saturate(remap(base * gradient, 1.0 - coverage, 1.0, 0.0, 1.0));
    if base <= 0.0 {
        return vec2(0.0);
    }
    if detail && t < DETAIL_DISTANCE {
        let d = textureSampleLevel(detail_noise, noise_sampler, (p - params.offset * 1.6) / DETAIL_TILE, 0.0);
        var fbm = d.r * 0.625 + d.g * 0.25 + d.b * 0.125;
        // Wispy at the base, billowy higher up.
        fbm = mix(fbm, 1.0 - fbm, saturate(h * 10.0));
        base = saturate(remap(base, fbm * 0.35, 1.0, 0.0, 1.0));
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

// Step length at distance `t` along a ray.
fn step_length(t: f32) -> f32 {
    return min(mix(NEAR_STEP, FAR_STEP, saturate(t / 30000.0)), max(MIN_STEP, t * CLOSE_STEP_SHARE));
}

// Marches the layer along a ray in at most `max_steps` steps, lighting
// each sample by the sun through `sun_taps` optical depth taps (the last
// one the long tap through the cloud's bulk) and by `ambient`; `detail`
// erodes the samples with the detail noise. `jitter` (0..1) offsets the
// first step.
fn march_ray(
    origin: vec3<f32>, origin_as: vec3<f32>, r_origin: f32, dir: vec3<f32>, dir_as: vec3<f32>, mu: f32,
    jitter: f32, ambient: SkyAmbient, max_steps: u32, sun_taps: i32, detail: bool,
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
    let horizon_mu_margin = 0.0087; // sin(0.5 degrees)
    var transmittance = 1.0;
    var radiance = vec3(0.0);
    var weighted_t = 0.0;
    var t = t0 + jitter * step_length(t0);
    var cheap = true;
    var empty = 0u;
    for (var i = 0u; i < max_steps; i++) {
        if t >= t1 || transmittance < 0.01 {
            break;
        }
        let dt = step_length(t);
        let p = origin + t * dir;
        let p_as = origin_as + t * dir_as;
        let r_p = length(p_as);
        let h = height_fraction(r_p);
        if cheap {
            // Search with double steps and no detail; on a hit, step back
            // and march the cloud in full.
            if cloud_density(p, h, t, false).x > 0.0 {
                cheap = false;
                empty = 0u;
                t = max(t - dt, t0);
            } else {
                t += 2.0 * dt;
            }
            continue;
        }
        let sample = cloud_density(p, h, t, detail);
        let sigma_t = sample.x;
        if sigma_t <= 0.0 {
            empty += 1u;
            cheap = empty >= EMPTY_SAMPLES;
            t += dt;
            continue;
        }
        empty = 0u;

        // The sun at the sample: dimmed by the atmosphere below it and
        // gone once it sets for the sample (later than for the ground).
        let up_p = p_as / r_p;
        let mu_sun = dot(up_p, params.sun_dir);
        let mu_horizon = -sqrt(max((r_p - params.inner_radius) * (r_p + params.inner_radius), 0.0)) / r_p;
        let sun_visible = smoothstep(mu_horizon, mu_horizon + horizon_mu_margin, mu_sun);
        var in_scatter = vec3(0.0);
        if sun_visible > 0.0 {
            let sun = params.sun_illuminance * sample_transmittance_lut(r_p, mu_sun) * sun_visible;
            var tau = 0.0;
            var previous = -16.0;
            for (var k = 0; k < sun_taps; k++) {
                let d = select(sun_tap(k), LONG_SUN_TAP, k == sun_taps - 1);
                let q = p + params.sun_dir * d;
                let h_q = height_fraction(length(p_as + params.sun_dir * d));
                tau += cloud_density(q, h_q, t, detail && k < 2).x * (d - previous);
                previous = d;
            }
            let powder = mix(1.0 - exp(-2.0 * tau), 1.0, saturate(cos_theta * 0.5 + 0.5));
            // Multiple scattering as octaves of ever softer, more
            // penetrating single scattering (Wrenninge et al.).
            var octaves = 0.0;
            var a = 1.0;
            var b = 1.0;
            var c = 1.0;
            for (var o = 0; o < 3; o++) {
                octaves += b * cloud_phase(cos_theta, c) * exp(-a * tau);
                a *= 0.5;
                b *= 0.5;
                c *= 0.5;
            }
            in_scatter = sun * octaves * powder;
        }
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
        textureStore(march_depth_out, texel, vec4(NO_CLOUD_DEPTH));
        return;
    }

    let uv = texel_uv(texel);
    let dir = texel_dir(uv);
    let dir_as = normalize((params.world_to_atmosphere * vec4(dir, 0.0)).xyz);
    let up = cam_as / max(length(cam_as), 1.0);
    let mu = dot(dir_as, up);

    // A white-noise start per texel walked along the golden ratio each
    // frame: no fixed dither pattern, and every few frames of the resolve's
    // history cover the step evenly.
    let seed = f32(pcg3d(vec3(texel, 0u)).x >> 8u) / 16777216.0;
    let jitter = fract(seed + f32(params.frame % 4096u) * 0.618034);
    let ray = march_ray(view.world_position, cam_as, r_cam, dir, dir_as, mu, jitter, ambient, MAX_STEPS, SUN_TAPS, true);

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
    textureStore(march_depth_out, texel, vec4(select(NO_CLOUD_DEPTH, ray.depth, ray.transmittance < 1.0)));
}

// The screen position (0..1) of the centre of a march texel's block.
fn texel_uv(texel: vec2<u32>) -> vec2<f32> {
    let pixel = (vec2<f32>(texel) + 0.5) * f32(params.scale);
    return min(pixel / vec2<f32>(params.viewport_size), vec2(1.0));
}

// The view ray through screen position `uv`, world space.
fn texel_dir(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let near = view.world_from_clip * vec4(ndc, 1.0, 1.0);
    return normalize(near.xyz / near.w - view.world_position);
}

// Blends this frame's march into the previous resolve, reprojected by the
// cloud's depth. The history is clipped to the colour box (mean +- 1.25
// standard deviations) of the new march around the texel, so it can smooth
// the grain but never hold on to a cloud that has moved away; texels the
// sky gate skipped take part in neither.
@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(resolve_out);
    let texel = id.xy;
    if any(texel >= size) {
        return;
    }
    let current = textureLoad(current_march, texel, 0);
    if current.a < 0.0 || params.history == 0u {
        textureStore(resolve_out, texel, current);
        return;
    }

    let last = vec2<i32>(size) - 1;
    var sum = vec4(0.0);
    var sum_sq = vec4(0.0);
    var count = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let n = textureLoad(current_march, clamp(vec2<i32>(texel) + vec2(x, y), vec2(0), last), 0);
            if n.a >= 0.0 {
                sum += n;
                sum_sq += n * n;
                count += 1.0;
            }
        }
    }
    let mean = sum / count;
    let deviation = sqrt(max(sum_sq / count - mean * mean, vec4(0.0)));
    let lo = mean - 1.25 * deviation;
    let hi = mean + 1.25 * deviation;

    // Where the cloud this texel shows was on the previous frame's screen.
    let uv = texel_uv(texel);
    let world = view.world_position + texel_dir(uv) * textureLoad(current_depth, texel, 0).r;
    let clip = params.previous_clip_from_world * vec4(world, 1.0);
    let previous_uv = vec2(clip.x, -clip.y) / clip.w * 0.5 + 0.5;
    if clip.w <= 0.0 || any(previous_uv < vec2(0.0)) || any(previous_uv > vec2(1.0)) {
        textureStore(resolve_out, texel, current);
        return;
    }

    // Bilinear over the history's four nearest texels, skipping unmarched
    // ones, as the composite does.
    let coord = previous_uv * vec2<f32>(params.viewport_size) / f32(params.scale) - 0.5;
    let base = vec2<i32>(floor(coord));
    let f = coord - floor(coord);
    var previous = vec4(0.0);
    var weight = 0.0;
    for (var i = 0; i < 4; i++) {
        let o = vec2(i & 1, i >> 1u);
        let h = textureLoad(history, clamp(base + o, vec2(0), last), 0);
        if h.a < 0.0 {
            continue;
        }
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        previous += h * w;
        weight += w;
    }
    if weight < 1e-3 {
        textureStore(resolve_out, texel, current);
        return;
    }
    previous = clamp(previous / weight, lo, hi);
    textureStore(resolve_out, texel, mix(previous, current, HISTORY_BLEND));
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
    let ray = march_ray(params.camera, cam_as, r_cam, dir, dir_as, mu, jitter, ambient, PANORAMA_STEPS, PANORAMA_SUN_TAPS, false);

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
        tau += cloud_density(q + dir * t, h, 0.0, detail).x * dt;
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
