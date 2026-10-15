enable wgpu_mesh_shader;

// Fragment stage of the voxel depth passes: records what the lighting pass
// needs per pixel. The palette colour goes in rgb and the face direction in
// alpha as (face + 1 + 8 * emission level) / 255, so alpha zero means "no
// voxel here", the low three bits of the byte give the face and the rest
// the emission level.

struct PrimitiveInput {
    @per_primitive @location(1) @interpolate(flat) color: u32,
    @per_primitive @location(2) @interpolate(flat) face: u32,
}

@fragment
fn fragment(primitive: PrimitiveInput) -> @location(0) vec4<f32> {
    return vec4(unpack4x8unorm(primitive.color).rgb, f32(primitive.face + 1u) / 255.0);
}
