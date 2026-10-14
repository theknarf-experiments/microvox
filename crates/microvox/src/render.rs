//! Render-world plumbing: uploads chunks and draws them with a task/mesh
//! shader pipeline.
//!
//! Every frame, one task workgroup runs per chunk. Its 64 threads each own
//! one 8³ brick: they frustum-cull the brick, turn the precomputed face
//! count into a number of 64-face mesh workgroups, and prefix-sum those so
//! each mesh workgroup can find its brick and face range from the payload.
//! The mesh shader then walks the brick's voxels, counts visible faces, and
//! emits the quads that fall into its range straight to the rasterizer.

use std::sync::Arc;

use bevy::asset::{AssetEvent, embedded_asset, load_embedded_asset};
use bevy::camera::{MainPassResolutionOverride, Viewport};
use bevy::core_pipeline::core_3d::{CORE_3D_DEPTH_FORMAT, main_opaque_pass_3d};
use bevy::core_pipeline::{Core3d, Core3dSystems};
use bevy::ecs::message::MessageReader;
use bevy::light::{DirectionalLight, GlobalAmbientLight};
use bevy::material::descriptor::{MeshPipelineDescriptor, MeshState, TaskState};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::camera::ExtractedCamera;
use bevy::render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
    BufferInitDescriptor, BufferUsages, CachedRenderPipelineId, ColorTargetState, ColorWrites,
    CompareFunction, DepthBiasState, DepthStencilState, FragmentState, PipelineCache,
    RenderPassDescriptor, ShaderStages, StencilState, StoreOp, TextureFormat,
    binding_types::{storage_buffer_read_only_sized, uniform_buffer_sized},
};
use bevy::render::renderer::{RenderContext, RenderDevice};
use bevy::render::view::{ExtractedView, ViewDepthStencilTexture, ViewTarget};
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems};
use bytemuck::{Pod, Zeroable};

use crate::chunk::{
    BRICKS_PER_CHUNK, ChunkData, FACES_PER_MESH_WORKGROUP, PADDED_WORDS, chunk_model,
};
use crate::vox::VoxModel;

/// Places a voxel model in the world.
///
/// The model's voxel `(0, 0, 0)` corner sits at the entity's translation;
/// rotation and scale are ignored for now. Cameras that should see voxel
/// volumes must use `Msaa::Off`.
#[derive(Component, Clone, Debug)]
#[require(Transform, Visibility)]
pub struct VoxelVolume {
    /// The model to render.
    pub model: Handle<VoxModel>,
    /// Edge length of one voxel in world units.
    pub voxel_size: f32,
}

impl VoxelVolume {
    /// A volume with 0.1 m voxels, the "microvoxel" scale.
    pub fn new(model: Handle<VoxModel>) -> Self {
        Self {
            model,
            voxel_size: 0.1,
        }
    }
}

/// Tunes how voxels are lit. Voxels use the scene's first directional light
/// and the global ambient light, scaled like Bevy's PBR shader, plus a
/// hemisphere sky term that stands in for image-based lighting.
#[derive(Resource, Clone, Debug)]
pub struct VoxelLighting {
    /// Multiplier on the sun's color, e.g. to mimic atmospheric transmittance
    /// when the scene uses Bevy's `Atmosphere`.
    pub sun_transmittance: Vec3,
    /// Color of the sky hemisphere light.
    pub sky_color: Color,
    /// Brightness of the sky hemisphere light in cd/m², like
    /// `GlobalAmbientLight::brightness`. Zero disables it.
    pub sky_brightness: f32,
}

impl Default for VoxelLighting {
    fn default() -> Self {
        Self {
            sun_transmittance: Vec3::ONE,
            sky_color: Color::srgb(0.6, 0.75, 1.0),
            sky_brightness: 0.0,
        }
    }
}

/// A model split into chunks, plus the palette its voxels index into.
struct ChunkedModel {
    chunks: Vec<ChunkData>,
    palette: [[f32; 4]; 256],
}

/// Chunked versions of every loaded model, shared with the render world.
#[derive(Resource, Default)]
struct ChunkedModels(HashMap<AssetId<VoxModel>, Arc<ChunkedModel>>);

/// A snapshot of what the renderer currently has to draw.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VolumeStats {
    /// Entities with a [`VoxelVolume`].
    pub volumes: usize,
    /// Volumes whose model has loaded and been chunked.
    pub ready_volumes: usize,
    /// Chunks across all ready volumes.
    pub chunks: usize,
    /// Visible faces across all ready volumes.
    pub faces: u64,
}

impl VolumeStats {
    /// Gathers stats from the main world.
    pub fn collect(world: &mut World) -> Self {
        let mut stats = Self::default();
        let mut volumes = world.query::<&VoxelVolume>();
        let ids: Vec<_> = volumes.iter(world).map(|v| v.model.id()).collect();
        let Some(chunked) = world.get_resource::<ChunkedModels>() else {
            stats.volumes = ids.len();
            return stats;
        };
        for id in ids {
            stats.volumes += 1;
            if let Some(model) = chunked.0.get(&id) {
                stats.ready_volumes += 1;
                stats.chunks += model.chunks.len();
                stats.faces += model
                    .chunks
                    .iter()
                    .map(|c| c.face_count as u64)
                    .sum::<u64>();
            }
        }
        stats
    }
}

pub(crate) struct VoxelRenderPlugin;

impl Plugin for VoxelRenderPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/voxel_task.wesl");
        embedded_asset!(app, "shaders/voxel_mesh.wesl");
        embedded_asset!(app, "shaders/voxel_fragment.wesl");

        app.init_resource::<ChunkedModels>()
            .init_resource::<VoxelLighting>()
            .add_systems(Update, chunk_changed_models);

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<ExtractedVolumes>()
            .init_resource::<ExtractedLighting>()
            .init_resource::<VoxelGpuScene>()
            .add_systems(RenderStartup, init_voxel_pipelines)
            .add_systems(ExtractSchedule, (extract_volumes, extract_lighting))
            .add_systems(
                Render,
                (
                    prepare_voxel_scene.in_set(RenderSystems::PrepareResources),
                    queue_voxel_pipelines.in_set(RenderSystems::Queue),
                    prepare_voxel_view_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                ),
            )
            // Draw before Bevy's opaque pass: the first use of the color and
            // depth attachments clears them, later passes load, and anything
            // that reads depth afterwards (atmosphere, fog) sees the voxels.
            .add_systems(
                Core3d,
                draw_voxel_volumes
                    .before(main_opaque_pass_3d)
                    .in_set(Core3dSystems::MainPass),
            );
    }
}

/// Re-chunks models when they load or change.
fn chunk_changed_models(
    mut events: MessageReader<AssetEvent<VoxModel>>,
    models: Res<Assets<VoxModel>>,
    mut chunked: ResMut<ChunkedModels>,
) {
    for event in events.read() {
        match event {
            AssetEvent::Added { id } | AssetEvent::Modified { id } => {
                let Some(model) = models.get(*id) else {
                    continue;
                };
                let chunks = chunk_model(model);
                let max_faces = chunks.iter().map(|c| c.face_count).max().unwrap_or(0);
                let limit = 1024 * FACES_PER_MESH_WORKGROUP;
                if max_faces > limit {
                    warn!(
                        "voxel model {id:?} has a chunk with {max_faces} faces, above the {limit} \
                         this renderer can dispatch per chunk; some faces will be dropped"
                    );
                }
                let mut palette = [[0.0; 4]; 256];
                for (dst, src) in palette.iter_mut().zip(&model.palette) {
                    *dst = *src;
                }
                chunked
                    .0
                    .insert(*id, Arc::new(ChunkedModel { chunks, palette }));
            }
            AssetEvent::Removed { id } | AssetEvent::Unused { id } => {
                chunked.0.remove(id);
            }
            AssetEvent::LoadedWithDependencies { .. } => {}
        }
    }
}

// --- Extract ---------------------------------------------------------------

struct ExtractedVolume {
    model: Arc<ChunkedModel>,
    translation: Vec3,
    voxel_size: f32,
}

#[derive(Resource, Default)]
struct ExtractedVolumes(Vec<ExtractedVolume>);

fn extract_volumes(
    mut extracted: ResMut<ExtractedVolumes>,
    chunked: Extract<Res<ChunkedModels>>,
    volumes: Extract<Query<(&VoxelVolume, &GlobalTransform, &ViewVisibility)>>,
) {
    extracted.0.clear();
    for (volume, transform, visibility) in &volumes {
        if !visibility.get() {
            continue;
        }
        let Some(model) = chunked.0.get(&volume.model.id()) else {
            continue;
        };
        extracted.0.push(ExtractedVolume {
            model: model.clone(),
            translation: transform.translation(),
            voxel_size: volume.voxel_size,
        });
    }
}

/// Sun and ambient light in the units Bevy's PBR shader uses.
#[derive(Resource, Default, Clone, Copy)]
struct ExtractedLighting {
    /// Unit vector pointing toward the sun.
    sun_direction: Vec3,
    /// Sun color times illuminance (lux) times transmittance.
    sun_radiance: Vec3,
    /// Ambient radiance in cd/m².
    ambient: Vec3,
    /// Sky hemisphere radiance in cd/m².
    sky: Vec3,
}

fn extract_lighting(
    mut extracted: ResMut<ExtractedLighting>,
    lighting: Extract<Res<VoxelLighting>>,
    ambient: Extract<Option<Res<GlobalAmbientLight>>>,
    suns: Extract<Query<(&DirectionalLight, &GlobalTransform)>>,
) {
    let (sun_direction, sun_radiance) = match suns.iter().next() {
        Some((light, transform)) => (
            transform.back().as_vec3(),
            light.color.to_linear().to_vec3() * light.illuminance * lighting.sun_transmittance,
        ),
        None => (Vec3::Y, Vec3::ZERO),
    };
    let ambient = ambient
        .as_ref()
        .map(|a| a.color.to_linear().to_vec3() * a.brightness)
        .unwrap_or(Vec3::ZERO);
    *extracted = ExtractedLighting {
        sun_direction,
        sun_radiance,
        ambient,
        sky: lighting.sky_color.to_linear().to_vec3() * lighting.sky_brightness,
    };
}

// --- GPU data --------------------------------------------------------------

/// Matches `ChunkMeta` in the shaders (288 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ChunkMetaGpu {
    origin: [f32; 3],
    voxel_size: f32,
    data_offset: u32,
    palette_offset: u32,
    _pad: [u32; 2],
    brick_faces: [u32; BRICKS_PER_CHUNK],
}

/// Matches `VoxelView` in the shaders (144 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VoxelViewUniform {
    clip_from_world: [[f32; 4]; 4],
    camera_position: [f32; 3],
    max_mesh_workgroups: u32,
    sun_direction: [f32; 3],
    chunk_count: u32,
    sun_radiance: [f32; 3],
    exposure: f32,
    ambient: [f32; 3],
    _pad0: f32,
    sky: [f32; 3],
    _pad1: f32,
}

/// Identifies the uploaded scene so buffers are only rebuilt on change.
#[derive(PartialEq, Eq, Clone)]
struct SceneKey(Vec<(usize, [u32; 3], u32)>);

#[derive(Resource, Default)]
struct VoxelGpuScene {
    key: Option<SceneKey>,
    chunk_count: u32,
    chunks: Option<Buffer>,
    voxels: Option<Buffer>,
    palette: Option<Buffer>,
}

fn prepare_voxel_scene(
    extracted: Res<ExtractedVolumes>,
    render_device: Res<RenderDevice>,
    mut scene: ResMut<VoxelGpuScene>,
) {
    let key = SceneKey(
        extracted
            .0
            .iter()
            .map(|v| {
                (
                    Arc::as_ptr(&v.model) as usize,
                    v.translation.to_array().map(f32::to_bits),
                    v.voxel_size.to_bits(),
                )
            })
            .collect(),
    );
    if scene.key.as_ref() == Some(&key) {
        return;
    }

    let total_chunks: usize = extracted.0.iter().map(|v| v.model.chunks.len()).sum();
    let mut metas: Vec<ChunkMetaGpu> = Vec::with_capacity(total_chunks);
    let mut words: Vec<u32> = Vec::with_capacity(total_chunks * PADDED_WORDS);
    let mut palette: Vec<[f32; 4]> = Vec::with_capacity(extracted.0.len() * 256);

    for volume in &extracted.0 {
        // Each volume gets its own 256-entry palette slot.
        let palette_offset = palette.len() as u32;
        for chunk in &volume.model.chunks {
            metas.push(ChunkMetaGpu {
                origin: (volume.translation + chunk.local_origin.as_vec3() * volume.voxel_size)
                    .to_array(),
                voxel_size: volume.voxel_size,
                data_offset: words.len() as u32,
                palette_offset,
                _pad: [0; 2],
                brick_faces: chunk.brick_faces,
            });
            words.extend_from_slice(&chunk.words);
        }
        palette.extend_from_slice(&volume.model.palette);
    }

    // Keep bindings valid when there is nothing to draw.
    if metas.is_empty() {
        metas.push(ChunkMetaGpu::zeroed());
    }
    if words.is_empty() {
        words.push(0);
    }
    if palette.is_empty() {
        palette.push([0.0; 4]);
    }

    scene.chunk_count = total_chunks as u32;
    scene.chunks = Some(
        render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("microvox_chunk_meta"),
            contents: bytemuck::cast_slice(&metas),
            usage: BufferUsages::STORAGE,
        }),
    );
    scene.voxels = Some(
        render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("microvox_voxels"),
            contents: bytemuck::cast_slice(&words),
            usage: BufferUsages::STORAGE,
        }),
    );
    scene.palette = Some(
        render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("microvox_palette"),
            contents: bytemuck::cast_slice(&palette),
            usage: BufferUsages::STORAGE,
        }),
    );
    scene.key = Some(key);
}

// --- Pipelines -------------------------------------------------------------

#[derive(Resource)]
struct VoxelPipelines {
    layout: BindGroupLayoutDescriptor,
    task: Handle<Shader>,
    mesh: Handle<Shader>,
    fragment: Handle<Shader>,
    by_format: HashMap<TextureFormat, CachedRenderPipelineId>,
}

fn init_voxel_pipelines(mut commands: Commands, asset_server: Res<AssetServer>) {
    let layout = BindGroupLayoutDescriptor::new(
        "microvox_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::TASK | ShaderStages::MESH | ShaderStages::FRAGMENT,
            (
                uniform_buffer_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    );
    commands.insert_resource(VoxelPipelines {
        layout,
        task: load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_task.wesl"),
        mesh: load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_mesh.wesl"),
        fragment: load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_fragment.wesl"),
        by_format: HashMap::default(),
    });
}

/// Queues one pipeline per render target format in use. Only camera views
/// count: shadow-map views are also `ExtractedView`s but target depth formats.
fn queue_voxel_pipelines(
    views: Query<&ExtractedView, (With<ExtractedCamera>, With<Camera3d>)>,
    mut pipelines: ResMut<VoxelPipelines>,
    pipeline_cache: Res<PipelineCache>,
) {
    for view in &views {
        let format = view.target_format;
        if pipelines.by_format.contains_key(&format) {
            continue;
        }
        let id = pipeline_cache.queue_mesh_pipeline(MeshPipelineDescriptor {
            label: Some("microvox_mesh_pipeline".into()),
            layout: vec![pipelines.layout.clone()],
            immediate_size: 0,
            task: Some(TaskState {
                shader: pipelines.task.clone(),
                entry_point: Some("task".into()),
                ..default()
            }),
            mesh: MeshState {
                shader: pipelines.mesh.clone(),
                entry_point: Some("mesh".into()),
                ..default()
            },
            primitive: default(),
            depth_stencil: Some(DepthStencilState {
                format: CORE_3D_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::GreaterEqual),
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: default(),
            fragment: Some(FragmentState {
                shader: pipelines.fragment.clone(),
                entry_point: Some("fragment".into()),
                targets: vec![Some(ColorTargetState {
                    format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            zero_initialize_workgroup_memory: false,
        });
        pipelines.by_format.insert(format, id);
    }
}

// --- Per-view bind groups --------------------------------------------------

#[derive(Component)]
struct VoxelViewBindGroup(BindGroup);

fn prepare_voxel_view_bind_groups(
    mut commands: Commands,
    views: Query<(Entity, &ExtractedView, &ExtractedCamera), With<Camera3d>>,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    pipelines: Res<VoxelPipelines>,
    scene: Res<VoxelGpuScene>,
    lighting: Res<ExtractedLighting>,
) {
    let (Some(chunks), Some(voxels), Some(palette)) =
        (&scene.chunks, &scene.voxels, &scene.palette)
    else {
        return;
    };
    let max_mesh_workgroups = render_device.limits().max_mesh_workgroup_total_count;
    let layout = pipeline_cache.get_bind_group_layout(&pipelines.layout);

    for (entity, view, camera) in &views {
        let clip_from_world = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        let uniform = VoxelViewUniform {
            clip_from_world: clip_from_world.to_cols_array_2d(),
            camera_position: view.world_from_view.translation().to_array(),
            max_mesh_workgroups,
            sun_direction: lighting.sun_direction.to_array(),
            chunk_count: scene.chunk_count,
            sun_radiance: lighting.sun_radiance.to_array(),
            exposure: camera.exposure,
            ambient: lighting.ambient.to_array(),
            _pad0: 0.0,
            sky: lighting.sky.to_array(),
            _pad1: 0.0,
        };
        let uniform_buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("microvox_view_uniform"),
            contents: bytemuck::bytes_of(&uniform),
            usage: BufferUsages::UNIFORM,
        });
        let bind_group = render_device.create_bind_group(
            "microvox_view_bind_group",
            &layout,
            &BindGroupEntries::sequential((
                uniform_buffer.as_entire_binding(),
                chunks.as_entire_binding(),
                voxels.as_entire_binding(),
                palette.as_entire_binding(),
            )),
        );
        commands
            .entity(entity)
            .insert(VoxelViewBindGroup(bind_group));
    }
}

// --- Draw ------------------------------------------------------------------

type VoxelViewQuery = (
    &'static ExtractedCamera,
    &'static ExtractedView,
    &'static ViewTarget,
    &'static ViewDepthStencilTexture,
    &'static VoxelViewBindGroup,
    Option<&'static MainPassResolutionOverride>,
);

fn draw_voxel_volumes(
    views: Query<VoxelViewQuery>,
    mut render_context: RenderContext,
    pipelines: Res<VoxelPipelines>,
    pipeline_cache: Res<PipelineCache>,
    scene: Res<VoxelGpuScene>,
) {
    if scene.chunk_count == 0 {
        return;
    }
    for (camera, view, target, depth, bind_group, resolution_override) in &views {
        let Some(pipeline) = pipelines
            .by_format
            .get(&view.target_format)
            .and_then(|id| pipeline_cache.get_render_pipeline(*id))
        else {
            continue;
        };

        let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("microvox_pass"),
            color_attachments: &[Some(target.get_color_attachment())],
            depth_stencil_attachment: Some(depth.get_attachment(StoreOp::Store)),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_render_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group.0, &[]);
        if let Some(viewport) =
            Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override)
        {
            pass.set_camera_viewport(&viewport);
        }
        pass.draw_mesh_tasks(scene.chunk_count, 1, 1);
    }
}
