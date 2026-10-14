//! Render-world plumbing: uploads chunks and draws them with task/mesh
//! shader pipelines.
//!
//! Every frame, one task workgroup runs per chunk. Its 64 threads each own
//! one 8³ brick: they frustum-cull the brick, turn the precomputed face
//! count into a number of 64-face mesh workgroups, and prefix-sum those so
//! each mesh workgroup can find its brick and face range from the payload.
//! The mesh shader then walks the brick's voxels, counts visible faces, and
//! emits the quads that fall into its range straight to the rasterizer.
//!
//! Two pipelines share those shaders:
//!
//! - The **main pipeline** draws into the camera's color and depth targets.
//!   It binds Bevy's mesh-view bind groups (groups 0 and 1) in front of the
//!   voxel data (group 2) so the fragment shader can call Bevy's PBR
//!   lighting: shadows, atmosphere transmittance, environment maps, fog and
//!   tonemapping all behave exactly as they do for `StandardMaterial`.
//! - The **shadow pipeline** is depth-only and runs for every shadow view
//!   before Bevy's own shadow pass, so voxels cast shadows onto everything.

use std::sync::Arc;

use bevy::asset::{AssetEvent, embedded_asset, load_embedded_asset};
use bevy::camera::{MainPassResolutionOverride, Viewport};
use bevy::core_pipeline::core_3d::{CORE_3D_DEPTH_FORMAT, main_opaque_pass_3d};
use bevy::core_pipeline::{Core3d, Core3dSystems};
use bevy::ecs::message::MessageReader;
use bevy::material::descriptor::{MeshPipelineDescriptor, MeshState, TaskState};
use bevy::pbr::{
    EARLY_SHADOW_PASS, MeshPipeline, MeshPipelineKey, MeshViewBindGroup, ShadowView,
    TONEMAPPING_LUT_SAMPLER_BINDING_INDEX, TONEMAPPING_LUT_TEXTURE_BINDING_INDEX, ViewKeyCache,
    ViewLightEntities, per_view_shadow_pass, shared_shadow_pass,
};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::camera::ExtractedCamera;
use bevy::render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
    BufferInitDescriptor, BufferUsages, CachedRenderPipelineId, ColorTargetState, ColorWrites,
    CompareFunction, DepthBiasState, DepthStencilState, FragmentState, MultisampleState,
    PipelineCache, RenderPassDescriptor, ShaderStages, StencilState, StoreOp,
    binding_types::{storage_buffer_read_only_sized, uniform_buffer_sized},
};
use bevy::render::renderer::{RenderContext, RenderDevice, ViewQuery};
use bevy::render::view::{ExtractedView, ViewDepthStencilTexture, ViewTarget};
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems};
use bevy::shader::ShaderDefVal;
use bytemuck::{Pod, Zeroable};

use crate::chunk::{
    BRICKS_PER_CHUNK, ChunkData, FACES_PER_MESH_WORKGROUP, PADDED_WORDS, chunk_model,
};
use crate::vox::VoxModel;

/// Places a voxel model in the world.
///
/// The model's voxel `(0, 0, 0)` corner sits at the entity's translation;
/// rotation and scale are ignored for now.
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
            .add_systems(Update, chunk_changed_models);

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<ExtractedVolumes>()
            .init_resource::<VoxelGpuScene>()
            .add_systems(RenderStartup, init_voxel_pipelines)
            .add_systems(ExtractSchedule, extract_volumes)
            .add_systems(
                Render,
                (
                    prepare_voxel_scene.in_set(RenderSystems::PrepareResources),
                    queue_voxel_pipelines.in_set(RenderSystems::Queue),
                    prepare_voxel_view_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                ),
            )
            .add_systems(
                Core3d,
                (
                    // Shadow maps first, before Bevy's own shadow pass, so the
                    // first use of each shadow depth attachment (which clears
                    // it) is ours and Bevy's pass loads what we wrote.
                    draw_voxel_shadows
                        .before(per_view_shadow_pass::<EARLY_SHADOW_PASS>)
                        .before(shared_shadow_pass::<EARLY_SHADOW_PASS>)
                        .before(Core3dSystems::MainPass),
                    // Then the main view, before Bevy's opaque pass for the
                    // same clear-on-first-use reason, and so passes that read
                    // depth afterwards (atmosphere, fog) see the voxels.
                    draw_voxel_volumes
                        .before(main_opaque_pass_3d)
                        .in_set(Core3dSystems::MainPass),
                ),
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

/// Matches `VoxelView` in the shaders (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VoxelViewUniform {
    clip_from_world: [[f32; 4]; 4],
    camera_position: [f32; 3],
    max_mesh_workgroups: u32,
    chunk_count: u32,
    _pad: [u32; 3],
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
    /// Layout of the voxel data bind group (group 2 in the main pipeline,
    /// group 0 in the shadow pipeline).
    layout: BindGroupLayoutDescriptor,
    task: Handle<Shader>,
    mesh: Handle<Shader>,
    fragment: Handle<Shader>,
    /// Main pipelines, specialized on the same key Bevy uses for meshes.
    by_key: HashMap<MeshPipelineKey, CachedRenderPipelineId>,
    /// Depth-only pipeline for shadow views.
    shadow: CachedRenderPipelineId,
}

fn init_voxel_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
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
    let task: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_task.wesl");
    let mesh: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_mesh.wesl");
    let fragment: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_fragment.wesl");

    let shadow_defs: Vec<ShaderDefVal> = vec!["SHADOW_PASS".into()];
    let shadow = pipeline_cache.queue_mesh_pipeline(MeshPipelineDescriptor {
        label: Some("microvox_shadow_pipeline".into()),
        layout: vec![layout.clone()],
        immediate_size: 0,
        task: Some(TaskState {
            shader: task.clone(),
            shader_defs: shadow_defs.clone(),
            entry_point: Some("task".into()),
            ..default()
        }),
        mesh: MeshState {
            shader: mesh.clone(),
            shader_defs: shadow_defs,
            entry_point: Some("mesh".into()),
            ..default()
        },
        primitive: default(),
        depth_stencil: Some(depth_stencil_state()),
        multisample: default(),
        fragment: None,
        zero_initialize_workgroup_memory: false,
    });

    commands.insert_resource(VoxelPipelines {
        layout,
        task,
        mesh,
        fragment,
        by_key: HashMap::default(),
        shadow,
    });
}

fn depth_stencil_state() -> DepthStencilState {
    DepthStencilState {
        format: CORE_3D_DEPTH_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(CompareFunction::GreaterEqual),
        stencil: StencilState::default(),
        bias: DepthBiasState::default(),
    }
}

/// The pipeline a camera view draws voxels with this frame.
#[derive(Component)]
struct VoxelViewPipeline(CachedRenderPipelineId);

/// 3D camera views (excludes shadow-map views, which are also extracted views).
type CameraViewFilter = (With<ExtractedCamera>, With<Camera3d>);
/// Every view voxels are drawn into: cameras and shadow maps.
type VoxelViewFilter = Or<(With<Camera3d>, With<ShadowView>)>;

/// Queues a main pipeline per distinct view key and tags each camera view
/// with the pipeline it should use.
fn queue_voxel_pipelines(
    mut commands: Commands,
    views: Query<(Entity, &ExtractedView), CameraViewFilter>,
    view_key_cache: Res<ViewKeyCache>,
    mesh_pipeline: Res<MeshPipeline>,
    mut pipelines: ResMut<VoxelPipelines>,
    pipeline_cache: Res<PipelineCache>,
) {
    for (entity, view) in &views {
        let Some(&key) = view_key_cache.get(&view.retained_view_entity) else {
            continue;
        };
        let VoxelPipelines {
            layout,
            task,
            mesh,
            fragment,
            by_key,
            ..
        } = &mut *pipelines;
        let id = *by_key.entry(key).or_insert_with(|| {
            let view_layout = mesh_pipeline.get_view_layout(key.into());
            let shader_defs = view_shader_defs(key, &mesh_pipeline);
            pipeline_cache.queue_mesh_pipeline(MeshPipelineDescriptor {
                label: Some("microvox_mesh_pipeline".into()),
                layout: vec![
                    view_layout.main_layout.clone(),
                    view_layout.binding_array_layout.clone(),
                    layout.clone(),
                ],
                immediate_size: 0,
                task: Some(TaskState {
                    shader: task.clone(),
                    shader_defs: shader_defs.clone(),
                    entry_point: Some("task".into()),
                    ..default()
                }),
                mesh: MeshState {
                    shader: mesh.clone(),
                    shader_defs: shader_defs.clone(),
                    entry_point: Some("mesh".into()),
                    ..default()
                },
                primitive: default(),
                depth_stencil: Some(depth_stencil_state()),
                multisample: MultisampleState {
                    count: key.msaa_samples(),
                    ..default()
                },
                fragment: Some(FragmentState {
                    shader: fragment.clone(),
                    shader_defs,
                    entry_point: Some("fragment".into()),
                    targets: vec![Some(ColorTargetState {
                        format: key.target_format(),
                        blend: None,
                        write_mask: ColorWrites::ALL,
                    })],
                    ..default()
                }),
                zero_initialize_workgroup_memory: false,
            })
        });
        commands.entity(entity).insert(VoxelViewPipeline(id));
    }
}

/// The view-dependent shader defs Bevy's `MeshPipeline::specialize` emits,
/// so the mesh-view bindings and PBR functions we import compile the same
/// way they do for `StandardMaterial`. Mesh-specific defs are omitted.
fn view_shader_defs(key: MeshPipelineKey, mesh_pipeline: &MeshPipeline) -> Vec<ShaderDefVal> {
    let mut defs: Vec<ShaderDefVal> = Vec::new();
    let mut flag = |name: &'static str| defs.push(name.into());

    if key.msaa_samples() > 1 {
        flag("MULTISAMPLED");
    }
    if key.contains(MeshPipelineKey::CONTACT_SHADOWS) {
        flag("CONTACT_SHADOWS");
    }
    if key.contains(MeshPipelineKey::OIT_ENABLED) {
        flag("OIT_ENABLED");
    }
    if key.contains(MeshPipelineKey::NORMAL_PREPASS) {
        flag("NORMAL_PREPASS");
    }
    if key.contains(MeshPipelineKey::DEPTH_PREPASS) {
        flag("DEPTH_PREPASS");
    }
    if key.contains(MeshPipelineKey::SCREEN_SPACE_AMBIENT_OCCLUSION) {
        flag("SCREEN_SPACE_AMBIENT_OCCLUSION");
    }
    if key.contains(MeshPipelineKey::MOTION_VECTOR_PREPASS) {
        flag("MOTION_VECTOR_PREPASS");
    }
    if key.contains(MeshPipelineKey::DEFERRED_PREPASS) {
        flag("DEFERRED_PREPASS");
    }
    if key.contains(MeshPipelineKey::NORMAL_PREPASS) && key.msaa_samples() == 1 {
        flag("LOAD_PREPASS_NORMALS");
    }

    let view_projection = key.intersection(MeshPipelineKey::VIEW_PROJECTION_RESERVED_BITS);
    if view_projection == MeshPipelineKey::VIEW_PROJECTION_NONSTANDARD {
        flag("VIEW_PROJECTION_NONSTANDARD");
    } else if view_projection == MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE {
        flag("VIEW_PROJECTION_PERSPECTIVE");
    } else if view_projection == MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC {
        flag("VIEW_PROJECTION_ORTHOGRAPHIC");
    }

    if key.contains(MeshPipelineKey::TONEMAP_IN_SHADER) {
        flag("TONEMAP_IN_SHADER");
        defs.push(ShaderDefVal::UInt(
            "TONEMAPPING_LUT_TEXTURE_BINDING_INDEX".into(),
            TONEMAPPING_LUT_TEXTURE_BINDING_INDEX,
        ));
        defs.push(ShaderDefVal::UInt(
            "TONEMAPPING_LUT_SAMPLER_BINDING_INDEX".into(),
            TONEMAPPING_LUT_SAMPLER_BINDING_INDEX,
        ));
        let method = key.intersection(MeshPipelineKey::TONEMAP_METHOD_RESERVED_BITS);
        let name = if method == MeshPipelineKey::TONEMAP_METHOD_LINEAR {
            Some("TONEMAP_METHOD_LINEAR")
        } else if method == MeshPipelineKey::TONEMAP_METHOD_REINHARD {
            Some("TONEMAP_METHOD_REINHARD")
        } else if method == MeshPipelineKey::TONEMAP_METHOD_REINHARD_LUMINANCE {
            Some("TONEMAP_METHOD_REINHARD_LUMINANCE")
        } else if method == MeshPipelineKey::TONEMAP_METHOD_ACES_FITTED {
            Some("TONEMAP_METHOD_ACES_FITTED")
        } else if method == MeshPipelineKey::TONEMAP_METHOD_AGX {
            Some("TONEMAP_METHOD_AGX")
        } else if method == MeshPipelineKey::TONEMAP_METHOD_SOMEWHAT_BORING_DISPLAY_TRANSFORM {
            Some("TONEMAP_METHOD_SOMEWHAT_BORING_DISPLAY_TRANSFORM")
        } else if method == MeshPipelineKey::TONEMAP_METHOD_BLENDER_FILMIC {
            Some("TONEMAP_METHOD_BLENDER_FILMIC")
        } else if method == MeshPipelineKey::TONEMAP_METHOD_TONY_MC_MAPFACE {
            Some("TONEMAP_METHOD_TONY_MC_MAPFACE")
        } else if method == MeshPipelineKey::TONEMAP_METHOD_PBR_NEUTRAL {
            Some("TONEMAP_METHOD_PBR_NEUTRAL")
        } else {
            None
        };
        if let Some(name) = name {
            defs.push(name.into());
        }
        if key.contains(MeshPipelineKey::DEBAND_DITHER) {
            defs.push("DEBAND_DITHER".into());
        }
    }

    let mut flag = |name: &'static str| defs.push(name.into());
    if key.contains(MeshPipelineKey::ENVIRONMENT_MAP) {
        flag("ENVIRONMENT_MAP");
    }
    if key.contains(MeshPipelineKey::IRRADIANCE_VOLUME) && IRRADIANCE_VOLUMES_ARE_USABLE {
        flag("IRRADIANCE_VOLUME");
    }
    if key.contains(MeshPipelineKey::TEMPORAL_JITTER) {
        flag("TEMPORAL_JITTER");
    }

    let shadow_filter = key.intersection(MeshPipelineKey::SHADOW_FILTER_METHOD_RESERVED_BITS);
    if shadow_filter == MeshPipelineKey::SHADOW_FILTER_METHOD_HARDWARE_2X2 {
        flag("SHADOW_FILTER_METHOD_HARDWARE_2X2");
    } else if shadow_filter == MeshPipelineKey::SHADOW_FILTER_METHOD_GAUSSIAN {
        flag("SHADOW_FILTER_METHOD_GAUSSIAN");
    } else if shadow_filter == MeshPipelineKey::SHADOW_FILTER_METHOD_TEMPORAL {
        flag("SHADOW_FILTER_METHOD_TEMPORAL");
    }

    if key.contains(MeshPipelineKey::VIEW_TRANSMISSION_TEXTURE) {
        flag("VIEW_TRANSMISSION_TEXTURE");
    }
    let blur_quality =
        key.intersection(MeshPipelineKey::SCREEN_SPACE_SPECULAR_TRANSMISSION_RESERVED_BITS);
    let blur_taps = if blur_quality == MeshPipelineKey::SCREEN_SPACE_SPECULAR_TRANSMISSION_LOW {
        4
    } else if blur_quality == MeshPipelineKey::SCREEN_SPACE_SPECULAR_TRANSMISSION_MEDIUM {
        8
    } else if blur_quality == MeshPipelineKey::SCREEN_SPACE_SPECULAR_TRANSMISSION_HIGH {
        16
    } else {
        32
    };
    defs.push(ShaderDefVal::Int(
        "SCREEN_SPACE_SPECULAR_TRANSMISSION_BLUR_TAPS".into(),
        blur_taps,
    ));

    let mut flag = |name: &'static str| defs.push(name.into());
    if key.contains(MeshPipelineKey::DISTANCE_FOG) {
        flag("DISTANCE_FOG");
    }
    if key.contains(MeshPipelineKey::ATMOSPHERE) {
        flag("ATMOSPHERE");
    }
    if mesh_pipeline.binding_arrays_are_usable {
        flag("MULTIPLE_LIGHT_PROBES_IN_ARRAY");
        flag("MULTIPLE_LIGHTMAPS_IN_ARRAY");
    }
    if IRRADIANCE_VOLUMES_ARE_USABLE {
        flag("IRRADIANCE_VOLUMES_ARE_USABLE");
    }
    if mesh_pipeline.clustered_decals_are_usable {
        flag("CLUSTERED_DECALS_ARE_USABLE");
    }
    defs
}

/// Mirrors the private constant of the same name in `bevy_pbr`.
const IRRADIANCE_VOLUMES_ARE_USABLE: bool = cfg!(not(target_arch = "wasm32"));

// --- Per-view bind groups --------------------------------------------------

/// The voxel-data bind group for a camera or shadow view.
#[derive(Component)]
struct VoxelViewBindGroup(BindGroup);

fn prepare_voxel_view_bind_groups(
    mut commands: Commands,
    views: Query<(Entity, &ExtractedView), VoxelViewFilter>,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    pipelines: Res<VoxelPipelines>,
    scene: Res<VoxelGpuScene>,
) {
    let (Some(chunks), Some(voxels), Some(palette)) =
        (&scene.chunks, &scene.voxels, &scene.palette)
    else {
        return;
    };
    let max_mesh_workgroups = render_device.limits().max_mesh_workgroup_total_count;
    let layout = pipeline_cache.get_bind_group_layout(&pipelines.layout);

    for (entity, view) in &views {
        let clip_from_world = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        let uniform = VoxelViewUniform {
            clip_from_world: clip_from_world.to_cols_array_2d(),
            camera_position: view.world_from_view.translation().to_array(),
            max_mesh_workgroups,
            chunk_count: scene.chunk_count,
            _pad: [0; 3],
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
    &'static ViewTarget,
    &'static ViewDepthStencilTexture,
    &'static MeshViewBindGroup,
    &'static VoxelViewBindGroup,
    &'static VoxelViewPipeline,
    Option<&'static MainPassResolutionOverride>,
);

/// Draws the voxels of the current camera view.
fn draw_voxel_volumes(
    view: ViewQuery<VoxelViewQuery>,
    mut render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    scene: Res<VoxelGpuScene>,
) {
    if scene.chunk_count == 0 {
        return;
    }
    let (camera, target, depth, mesh_view, voxel_view, pipeline_id, resolution_override) =
        view.into_inner();
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline_id.0) else {
        return;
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
    pass.set_bind_group(0, &mesh_view.main, &mesh_view.main_offsets);
    pass.set_bind_group(1, &mesh_view.binding_array, &[]);
    pass.set_bind_group(2, &voxel_view.0, &[]);
    if let Some(viewport) =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override)
    {
        pass.set_camera_viewport(&viewport);
    }
    pass.draw_mesh_tasks(scene.chunk_count, 1, 1);
}

/// Draws voxel depth into every shadow view belonging to the current view:
/// the directional-light cascades of a camera, or the view itself when it
/// is a shared (point or spot light) shadow view.
fn draw_voxel_shadows(
    view: ViewQuery<Option<&'static ViewLightEntities>>,
    shadow_views: Query<(&ShadowView, &VoxelViewBindGroup)>,
    mut render_context: RenderContext,
    pipelines: Res<VoxelPipelines>,
    pipeline_cache: Res<PipelineCache>,
    scene: Res<VoxelGpuScene>,
) {
    if scene.chunk_count == 0 {
        return;
    }
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipelines.shadow) else {
        return;
    };

    let view_entity = view.entity();
    let mut targets: Vec<Entity> = vec![view_entity];
    if let Some(lights) = view.into_inner() {
        targets.extend(lights.lights.iter().copied());
    }

    for entity in targets {
        let Ok((shadow_view, bind_group)) = shadow_views.get(entity) else {
            continue;
        };
        let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("microvox_shadow_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(
                shadow_view.depth_attachment.get_attachment(StoreOp::Store),
            ),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_render_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group.0, &[]);
        pass.draw_mesh_tasks(scene.chunk_count, 1, 1);
    }
}
