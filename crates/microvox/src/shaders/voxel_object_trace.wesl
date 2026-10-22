@if(OBJECT_TRACE_COMPUTE) @group(0) @binding(10) var<storage, read> objects: array<u32>;
@if(!OBJECT_TRACE_COMPUTE) @group(2) @binding(10) var<storage, read> objects: array<u32>;

// Rigid object occupancy is in local voxel coordinates. Glass is excluded,
// matching terrain visibility rays. The inverse transform keeps rotations exact.
fn objects_occluded(origin: vec3<f32>, direction: vec3<f32>, max_t: f32, scale: f32) -> bool {
    for (var object = 0u; object < objects[0]; object++) {
        let m = 4u + object * 20u;
        let inverse = mat4x4(
            bitcast<vec4<f32>>(vec4(objects[m], objects[m+1u], objects[m+2u], objects[m+3u])),
            bitcast<vec4<f32>>(vec4(objects[m+4u], objects[m+5u], objects[m+6u], objects[m+7u])),
            bitcast<vec4<f32>>(vec4(objects[m+8u], objects[m+9u], objects[m+10u], objects[m+11u])),
            bitcast<vec4<f32>>(vec4(objects[m+12u], objects[m+13u], objects[m+14u], objects[m+15u])));
        let o = (inverse * vec4(origin * scale, 1.0)).xyz / scale;
        let d = (inverse * vec4(direction, 0.0)).xyz;
        let size = vec3(objects[m+16u], objects[m+17u], objects[m+18u]);
        let inv = select(vec3(1e30), 1.0 / d, d != vec3(0.0));
        let a = -o * inv;
        let b = (vec3<f32>(size) - o) * inv;
        let lo = min(a, b); let hi = max(a, b);
        var t = max(0.0, max(lo.x, max(lo.y, lo.z)));
        let end = min(max_t, min(hi.x, min(hi.y, hi.z)));
        if t >= end { continue; }
        let step = vec3<i32>(sign(d));
        var p = clamp(vec3<i32>(floor(o + d * (t + 0.001))), vec3(0), vec3<i32>(size) - vec3(1));
        let offset = objects[m+19u];
        // A ray can cross at most the sum of the grid's dimensions.
        for (var i = 0u; i <= size.x + size.y + size.z; i++) {
            let q = vec3<u32>(p);
            let bit = q.x + size.x * (q.y + size.y * q.z);
            if (objects[offset + bit / 32u] & (1u << (bit & 31u))) != 0u { return true; }
            let boundary = vec3<f32>(p) + select(vec3(0.0), vec3(1.0), step > vec3(0));
            let next = select(vec3(1e30), (boundary - o) * inv, step != vec3(0));
            var axis = 2u;
            if next.x <= next.y && next.x <= next.z { axis = 0u; }
            else if next.y <= next.z { axis = 1u; }
            t = next[axis];
            p[axis] += step[axis];
            if t >= end || any(p < vec3(0)) || any(p >= vec3<i32>(size)) { break; }
        }
    }
    return false;
}
