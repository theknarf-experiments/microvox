// Cloud composite: lays the low-resolution cloud march (voxel_clouds.wesl)
// over the sky pixels of the view's colour target. The blend state makes
// the output `cloud + target * transmittance`, so pixels that are not sky
// return (0, 0, 0, 1) and stay as they are.
//
// The march is upsampled with a bilinear filter of its four nearest texels
// that drops the ones the sky gate left unmarched (negative alpha) and
// renormalises the rest, so cloud colour never reaches past a voxel
// silhouette.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

@group(0) @binding(0) var march: texture_2d<f32>;
@group(0) @binding(1) var depth_texture: texture_depth_2d;

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(in.position.xy);
    if textureLoad(depth_texture, pixel, 0) != 0.0 {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    // Pixels per march texel: the march is ceil(size / scale) texels wide.
    let size = textureDimensions(march);
    let full = textureDimensions(depth_texture);
    let scale = f32((full.x + size.x - 1u) / size.x);
    let coord = in.position.xy / scale - 0.5;
    let base = vec2<i32>(floor(coord));
    let f = coord - floor(coord);
    let last = vec2<i32>(size) - 1;
    var sum = vec4(0.0);
    var weight = 0.0;
    for (var i = 0; i < 4; i++) {
        let o = vec2(i & 1, i >> 1u);
        let texel = textureLoad(march, clamp(base + o, vec2(0), last), 0);
        if texel.a < 0.0 {
            continue;
        }
        let w = max(select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1), 1e-5);
        sum += texel * w;
        weight += w;
    }
    if weight <= 0.0 {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    return sum / weight;
}
