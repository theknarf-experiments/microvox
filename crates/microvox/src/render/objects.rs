//! Continuously transformed voxel surfaces, using the terrain's lighting and glass shaders.
use super::*;
use bevy::mesh::VertexBufferLayout;
use bevy::render::render_resource::{
    IndexFormat, VertexAttribute, VertexFormat, VertexState, VertexStepMode,
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct ObjectVertex {
    position: [f32; 3],
    normal: [f32; 3],
    color: [f32; 4],
    transmission: f32,
}

#[derive(Default)]
pub(super) struct ObjectGeometry {
    vertices: Vec<ObjectVertex>,
    opaque: Vec<u32>,
    glass: Vec<u32>,
}

pub(super) fn geometry(model: &VoxModel, scale: f32, glass_enabled: bool) -> ObjectGeometry {
    let mut mesh = ObjectGeometry::default();
    for (p, value) in model.occupied_voxels() {
        let glass = glass_enabled && model.is_glass(value);
        let color = model
            .palette
            .get(value as usize - 1)
            .copied()
            .unwrap_or([0.5, 0.5, 0.5, 0.0]);
        let transmission = model
            .transmittance
            .get(value as usize - 1)
            .copied()
            .unwrap_or(1.0);
        for axis in 0..3 {
            for sign in [-1, 1] {
                let mut neighbor = p;
                neighbor[axis] += sign;
                let other = model.get(neighbor);
                if if glass {
                    other != 0
                } else {
                    other != 0 && !(glass_enabled && model.is_glass(other))
                } {
                    continue;
                }
                let mut a = p.as_vec3();
                a[axis] += f32::from(sign > 0);
                let mut du = Vec3::ZERO;
                du[(axis + 1) % 3] = 1.0;
                let mut dv = Vec3::ZERO;
                dv[(axis + 2) % 3] = 1.0;
                let mut normal = Vec3::ZERO;
                normal[axis] = sign as f32;
                let start = mesh.vertices.len() as u32;
                mesh.vertices
                    .extend([a, a + du, a + du + dv, a + dv].map(|p| ObjectVertex {
                        position: (p * scale).to_array(),
                        normal: normal.to_array(),
                        color,
                        transmission,
                    }));
                let face = if sign > 0 {
                    [0, 1, 2, 0, 2, 3]
                } else {
                    [0, 2, 1, 0, 3, 2]
                };
                let indices = if glass {
                    &mut mesh.glass
                } else {
                    &mut mesh.opaque
                };
                indices.extend(face.map(|i| start + i));
            }
        }
    }
    mesh
}

struct ExtractedGeometry {
    generation: u64,
    revision: u64,
    scale: f32,
    geometry: Arc<ObjectGeometry>,
    size: UVec3,
    occupancy: Vec<u32>,
    glass_enabled: bool,
}

#[derive(Resource, Default)]
pub(super) struct ExtractedObjects {
    geometry: HashMap<AssetId<VoxModel>, ExtractedGeometry>,
    instances: Vec<(AssetId<VoxModel>, Mat4)>,
}

pub(super) fn extract_objects(
    mut extracted: ResMut<ExtractedObjects>,
    objects: Extract<Query<(&VoxelVolume, &GlobalTransform), With<crate::VoxelObject>>>,
    models: Extract<Res<Assets<VoxModel>>>,
    grid: Extract<Res<VoxelWorld>>,
) {
    extracted.instances.clear();
    for (volume, transform) in &objects {
        let Some(model) = models.get(&volume.model) else {
            continue;
        };
        if model.voxel_count == 0 {
            continue;
        }
        let id = volume.model.id();
        if extracted.geometry.get(&id).is_none_or(|g| {
            g.generation != model.generation()
                || g.revision != model.revision()
                || g.scale != grid.voxel_size
                || g.glass_enabled != grid.glass
        }) {
            extracted.geometry.insert(
                id,
                ExtractedGeometry {
                    generation: model.generation(),
                    revision: model.revision(),
                    scale: grid.voxel_size,
                    geometry: Arc::new(geometry(model, grid.voxel_size, grid.glass)),
                    size: model.size,
                    occupancy: occupancy(model, grid.glass),
                    glass_enabled: grid.glass,
                },
            );
        }
        extracted.instances.push((id, transform.to_matrix()));
    }
    let live: bevy::platform::collections::HashSet<_> =
        extracted.instances.iter().map(|(id, _)| *id).collect();
    extracted.geometry.retain(|id, _| live.contains(id));
}

struct GpuGeometry {
    source: Arc<ObjectGeometry>,
    vertices: Buffer,
    opaque: Buffer,
    glass: Buffer,
}

#[derive(Resource, Default)]
pub(super) struct ObjectScene {
    geometry: HashMap<AssetId<VoxModel>, GpuGeometry>,
    instances: Vec<AssetId<VoxModel>>,
    transforms: Option<Buffer>,
    pub has_glass: bool,
    pub occluders: Option<Buffer>,
    pub moving: bool,
    previous: Vec<Mat4>,
}

fn occupancy(model: &VoxModel, glass_enabled: bool) -> Vec<u32> {
    let size = model.size;
    let mut bits = vec![0; (size.x as usize * size.y as usize * size.z as usize).div_ceil(32)];
    for (p, value) in model.occupied_voxels() {
        if glass_enabled && model.is_glass(value) {
            continue;
        }
        let p = p.as_uvec3();
        let i = (p.x + size.x * (p.y + size.y * p.z)) as usize;
        bits[i / 32] |= 1 << (i % 32);
    }
    bits
}

pub(super) fn prepare_objects(
    mut scene: ResMut<ObjectScene>,
    extracted: Res<ExtractedObjects>,
    device: Res<RenderDevice>,
) {
    scene
        .geometry
        .retain(|id, _| extracted.geometry.contains_key(id));
    for (&id, g) in &extracted.geometry {
        if scene
            .geometry
            .get(&id)
            .is_some_and(|old| Arc::ptr_eq(&old.source, &g.geometry))
        {
            continue;
        }
        let buffer = |label, data: &[u8], usage| {
            device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some(label),
                contents: if data.is_empty() { &[0; 4] } else { data },
                usage,
            })
        };
        scene.geometry.insert(
            id,
            GpuGeometry {
                source: g.geometry.clone(),
                vertices: buffer(
                    "voxel object vertices",
                    bytemuck::cast_slice(&g.geometry.vertices),
                    BufferUsages::VERTEX,
                ),
                opaque: buffer(
                    "voxel object opaque indices",
                    bytemuck::cast_slice(&g.geometry.opaque),
                    BufferUsages::INDEX,
                ),
                glass: buffer(
                    "voxel object glass indices",
                    bytemuck::cast_slice(&g.geometry.glass),
                    BufferUsages::INDEX,
                ),
            },
        );
    }
    let transforms: Vec<_> = extracted
        .instances
        .iter()
        .map(|(_, t)| t.to_cols_array_2d())
        .collect();
    scene.moving = scene.previous.len() != extracted.instances.len()
        || scene
            .previous
            .iter()
            .zip(&extracted.instances)
            .any(|(old, (_, new))| !old.abs_diff_eq(*new, 1e-5));
    scene.previous = extracted.instances.iter().map(|(_, t)| *t).collect();
    // Packed inverse rigid transforms and bit grids. Rays remain in voxel
    // units, so rotating bodies use the same traversal distances as terrain.
    let mut occluders = vec![0u32; 4 + extracted.instances.len() * 20];
    occluders[0] = extracted.instances.len() as u32;
    for (i, (id, transform)) in extracted.instances.iter().enumerate() {
        let g = &extracted.geometry[id];
        let meta = 4 + i * 20;
        for (j, f) in transform.inverse().to_cols_array().into_iter().enumerate() {
            occluders[meta + j] = f.to_bits();
        }
        occluders[meta + 16..meta + 19].copy_from_slice(&g.size.to_array());
        occluders[meta + 19] = occluders.len() as u32;
        occluders.extend_from_slice(&g.occupancy);
    }
    scene.occluders = Some(device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("voxel object occluders"),
        contents: bytemuck::cast_slice(&occluders),
        usage: BufferUsages::STORAGE,
    }));
    scene.instances = extracted.instances.iter().map(|(id, _)| *id).collect();
    scene.transforms = (!transforms.is_empty()).then(|| {
        device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("voxel object transforms"),
            contents: bytemuck::cast_slice(&transforms),
            usage: BufferUsages::VERTEX,
        })
    });
    scene.has_glass = scene.geometry.values().any(|g| !g.source.glass.is_empty());
}

pub(super) fn vertex_state(shader: Handle<Shader>, defs: Vec<ShaderDefVal>) -> VertexState {
    VertexState {
        shader,
        shader_defs: defs,
        entry_point: Some("vertex".into()),
        buffers: vec![
            VertexBufferLayout {
                array_stride: 44,
                step_mode: VertexStepMode::Vertex,
                attributes: vec![
                    VertexAttribute {
                        format: VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    },
                    VertexAttribute {
                        format: VertexFormat::Float32x3,
                        offset: 12,
                        shader_location: 1,
                    },
                    VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: 24,
                        shader_location: 2,
                    },
                    VertexAttribute {
                        format: VertexFormat::Float32,
                        offset: 40,
                        shader_location: 3,
                    },
                ],
            },
            VertexBufferLayout {
                array_stride: 64,
                step_mode: VertexStepMode::Instance,
                attributes: (0..4)
                    .map(|i| VertexAttribute {
                        format: VertexFormat::Float32x4,
                        offset: i * 16,
                        shader_location: i as u32 + 4,
                    })
                    .collect(),
            },
        ],
        ..default()
    }
}

pub(super) fn draw<'a>(
    pass: &mut bevy::render::render_phase::TrackedRenderPass<'a>,
    scene: &'a ObjectScene,
    glass: bool,
) {
    let Some(transforms) = &scene.transforms else {
        return;
    };
    for (i, id) in scene.instances.iter().enumerate() {
        let g = &scene.geometry[id];
        let (indices, count) = if glass {
            (&g.glass, g.source.glass.len())
        } else {
            (&g.opaque, g.source.opaque.len())
        };
        if count == 0 {
            continue;
        }
        pass.set_vertex_buffer(0, g.vertices.slice(..));
        pass.set_vertex_buffer(1, transforms.slice(i as u64 * 64..(i as u64 + 1) * 64));
        pass.set_index_buffer(indices.slice(..), IndexFormat::Uint32);
        pass.draw_indexed(0..count as u32, 0, 0..1);
    }
}

pub(super) fn draw_opaque(
    view: ViewQuery<VoxelViewQuery, Without<VoxelLightingView>>,
    mut context: RenderContext,
    cache: Res<PipelineCache>,
    scene: Res<ObjectScene>,
) {
    let (camera, target, depth, mesh_view, voxel_view, pipelines, inputs, resolution) =
        view.into_inner();
    if scene.instances.is_empty() {
        return;
    }
    let Some(pipeline) = cache.get_render_pipeline(pipelines.objects) else {
        return;
    };
    let mut pass = context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("microvox_objects"),
        color_attachments: &[Some(target.get_color_attachment())],
        depth_stencil_attachment: Some(depth.get_attachment(StoreOp::Store)),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_render_pipeline(pipeline);
    pass.set_bind_group(0, &mesh_view.main, &mesh_view.main_offsets);
    pass.set_bind_group(1, &mesh_view.binding_array, &[]);
    pass.set_bind_group(2, &voxel_view.0, &[]);
    pass.set_bind_group(3, &inputs.object_lighting_inputs, &[]);
    if let Some(v) = Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution) {
        pass.set_camera_viewport(&v);
    }
    draw(&mut pass, &scene, false);
}

/// Feed moving surfaces into the same ReSTIR sampling path as terrain. The
/// G-buffer uses the dominant world face for cache keys; final shading keeps
/// the continuously rotated normal and blends the world-face cache entries.
pub(super) fn draw_gbuffer(
    view: ViewQuery<VoxelViewQuery, Without<VoxelLightingView>>,
    mut context: RenderContext,
    cache: Res<PipelineCache>,
    scene: Res<ObjectScene>,
) {
    if scene.instances.is_empty() {
        return;
    }
    let (camera, _, depth, mesh_view, _, pipelines, inputs, resolution) = view.into_inner();
    let Some(pipeline) = cache.get_render_pipeline(pipelines.object_gbuffer) else {
        return;
    };
    let mut pass = context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("microvox_object_gbuffer"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &inputs.gbuffer.default_view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Load,
                store: StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(depth.get_attachment(StoreOp::Store)),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_render_pipeline(pipeline);
    pass.set_bind_group(0, &mesh_view.main, &mesh_view.main_offsets);
    pass.set_bind_group(1, &mesh_view.binding_array, &[]);
    if let Some(v) = Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution) {
        pass.set_camera_viewport(&v);
    }
    draw(&mut pass, &scene, false);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_emission_transmission_and_opaque_faces_behind_glass() {
        let mut model = VoxModel::from_dense_with_glass(
            UVec3::new(2, 1, 1),
            &[1, 2],
            vec![[0.5, 0.25, 0.1, 64.0], [0.1, 0.5, 0.8, 0.0]],
            2,
        );
        model.transmittance[1] = 0.7;
        let mesh = geometry(&model, 0.1, true);
        assert_eq!(occupancy(&model, true), vec![1]);
        let opaque = geometry(&model, 0.1, false);
        assert!(opaque.glass.is_empty());
        assert_eq!(opaque.opaque.len(), 60);
        assert_eq!(occupancy(&model, false), vec![3]);
        assert_eq!(mesh.opaque.len(), 36);
        assert_eq!(mesh.glass.len(), 30);
        assert!(
            mesh.opaque
                .iter()
                .all(|&i| mesh.vertices[i as usize].color[3] == 64.0)
        );
        assert!(
            mesh.glass
                .iter()
                .all(|&i| mesh.vertices[i as usize].transmission == 0.7)
        );
        assert_eq!(size_of::<ObjectVertex>(), 44);
    }
}
