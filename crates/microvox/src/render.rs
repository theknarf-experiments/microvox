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
//!
//! Camera views draw in two stages, like Bevy's own depth prepass: depth-only
//! passes first, then one color pass with an equal-depth test, so every
//! pixel runs the fragment shader exactly once however many bricks overlap
//! it. Cameras with Bevy's `OcclusionCulling` (which needs `DepthPrepass`)
//! split the depth stage in two, mirroring Bevy's scheme: the *early* pass
//! draws the bricks that were visible last frame, Bevy then builds its depth
//! pyramid from the resulting depth, and the *late* pass tests every other
//! brick's bounds against that pyramid, draws the ones that are not hidden,
//! and records this frame's visibility, which the color pass then draws.
//! Other cameras draw one frustum-culled depth pass and the color pass.

use std::sync::Arc;

use bevy::asset::{AssetEvent, embedded_asset, load_embedded_asset};
use bevy::camera::{MainPassResolutionOverride, Viewport};
use bevy::core_pipeline::core_3d::{CORE_3D_DEPTH_FORMAT, main_opaque_pass_3d};
use bevy::core_pipeline::mip_generation::experimental::depth::{
    ViewDepthPyramid, early_downsample_depth,
};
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
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::occlusion_culling::OcclusionCulling;
use bevy::render::render_resource::{
    BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer,
    BufferDescriptor, BufferInitDescriptor, BufferUsages, CachedRenderPipelineId, ColorTargetState,
    ColorWrites, CompareFunction, DepthBiasState, DepthStencilState, Extent3d, Face, FragmentState,
    MultisampleState, PipelineCache, PrimitiveState, RenderPassDescriptor, ShaderStages,
    StencilState, StoreOp, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureView, TextureViewDescriptor,
    binding_types::{
        storage_buffer_read_only_sized, storage_buffer_sized, texture_2d, uniform_buffer_sized,
    },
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
                    draw_voxel_shadows_early
                        .before(per_view_shadow_pass::<EARLY_SHADOW_PASS>)
                        .before(shared_shadow_pass::<EARLY_SHADOW_PASS>)
                        .before(early_downsample_depth)
                        .before(Core3dSystems::MainPass),
                    // Shadow views with occlusion culling get a late pass
                    // against their own pyramids, built by the same downsample.
                    draw_voxel_shadows_late
                        .after(early_downsample_depth)
                        .before(Core3dSystems::MainPass),
                    // The early (or only) voxel pass runs before Bevy builds
                    // its depth pyramid, so the pyramid contains the voxels,
                    // and before the opaque pass for the clear-on-first-use
                    // reason above. Passes that read depth afterwards
                    // (atmosphere, fog) then see the voxels too.
                    draw_voxel_volumes_early
                        .before(early_downsample_depth)
                        .before(main_opaque_pass_3d),
                    // The late pass tests against the freshly built pyramid.
                    draw_voxel_volumes_late
                        .after(early_downsample_depth)
                        .before(main_opaque_pass_3d),
                    // Shade once per pixel over the depth the passes above left.
                    draw_voxel_volumes_color
                        .after(draw_voxel_volumes_early)
                        .after(draw_voxel_volumes_late)
                        .before(main_opaque_pass_3d),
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

/// Matches `ChunkMeta` in the shaders (800 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ChunkMetaGpu {
    origin: [f32; 3],
    voxel_size: f32,
    data_offset: u32,
    palette_offset: u32,
    _pad: [u32; 2],
    /// Three words per brick: face counts for directions (0,1), (2,3), (4,5)
    /// packed as 16-bit pairs.
    brick_faces: [u32; 3 * BRICKS_PER_CHUNK],
}

/// Matches `VoxelView` in the shaders (112 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VoxelViewUniform {
    clip_from_world: [[f32; 4]; 4],
    camera_position: [f32; 3],
    max_mesh_workgroups: u32,
    view_forward: [f32; 3],
    chunk_count: u32,
    orthographic: u32,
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
                brick_faces: pack_brick_faces(&chunk.brick_faces),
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

fn pack_brick_faces(faces: &[[u16; 6]; BRICKS_PER_CHUNK]) -> [u32; 3 * BRICKS_PER_CHUNK] {
    let mut packed = [0u32; 3 * BRICKS_PER_CHUNK];
    for (b, dirs) in faces.iter().enumerate() {
        for pair in 0..3 {
            packed[3 * b + pair] = dirs[2 * pair] as u32 | ((dirs[2 * pair + 1] as u32) << 16);
        }
    }
    packed
}

// --- Pipelines -------------------------------------------------------------

/// Which bricks a pipeline variant draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Phase {
    /// Everything in the frustum, for views without occlusion culling.
    Single,
    /// Bricks that were visible last frame.
    Early,
    /// Remaining bricks that pass the depth pyramid test; records visibility.
    Late,
    /// Bricks recorded visible this frame (the union of early and late).
    Visible,
}

impl Phase {
    fn shader_def(self) -> Option<&'static str> {
        match self {
            Phase::Single => None,
            Phase::Early => Some("OCCLUSION_EARLY"),
            Phase::Late => Some("OCCLUSION_LATE"),
            Phase::Visible => Some("OCCLUSION_VISIBLE"),
        }
    }
}

/// A camera pipeline variant: which bricks it draws and whether it shades.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CameraPipeline {
    /// Depth only.
    Depth(Phase),
    /// Color with an equal-depth test against the depth passes.
    Color(Phase),
}

#[derive(Resource)]
struct VoxelPipelines {
    /// Layout of the voxel data bind group (group 2 in the main pipeline,
    /// group 0 in the shadow pipeline).
    layout: BindGroupLayoutDescriptor,
    task: Handle<Shader>,
    mesh: Handle<Shader>,
    fragment: Handle<Shader>,
    /// Camera pipelines, specialized on the same key Bevy uses for meshes.
    by_key: HashMap<(MeshPipelineKey, CameraPipeline), CachedRenderPipelineId>,
    /// Depth-only pipelines for shadow views, one per [`Phase`].
    shadow: [CachedRenderPipelineId; 3],
    /// 1×1 zero depth pyramid for views without one: it never occludes.
    dummy_pyramid: TextureView,
    /// Placeholder visibility buffer for views that do not track visibility.
    dummy_visibility: Buffer,
}

fn init_voxel_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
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
                texture_2d(TextureSampleType::Float { filterable: false }),
                storage_buffer_sized(false, None),
            ),
        ),
    );
    let dummy_pyramid = render_device
        .create_texture(&TextureDescriptor {
            label: Some("microvox_dummy_depth_pyramid"),
            size: Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R32Float,
            usage: TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&TextureViewDescriptor::default());
    let dummy_visibility = render_device.create_buffer(&BufferDescriptor {
        label: Some("microvox_dummy_visibility"),
        size: 8,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let task: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_task.wesl");
    let mesh: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_mesh.wesl");
    let fragment: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_fragment.wesl");

    let shadow = [Phase::Single, Phase::Early, Phase::Late].map(|phase| {
        let mut shadow_defs: Vec<ShaderDefVal> = vec!["SHADOW_PASS".into()];
        if let Some(def) = phase.shader_def() {
            shadow_defs.push(def.into());
        }
        pipeline_cache.queue_mesh_pipeline(MeshPipelineDescriptor {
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
        })
    });

    commands.insert_resource(VoxelPipelines {
        layout,
        task,
        mesh,
        fragment,
        by_key: HashMap::default(),
        shadow,
        dummy_pyramid,
        dummy_visibility,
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

/// Depth state for the color pass: shade only the surface the depth passes
/// left in the buffer.
fn equal_depth_state() -> DepthStencilState {
    DepthStencilState {
        depth_write_enabled: Some(false),
        depth_compare: Some(CompareFunction::Equal),
        ..depth_stencil_state()
    }
}

/// The pipelines a camera view draws voxels with this frame.
#[derive(Component)]
struct VoxelViewPipelines {
    /// Depth-only early pass (occlusion culling) or the single frustum pass.
    early: CachedRenderPipelineId,
    /// Depth-only late pass, only for views with occlusion culling.
    late: Option<CachedRenderPipelineId>,
    /// Color pass over the bricks the depth passes drew.
    color: CachedRenderPipelineId,
}

/// 3D camera views (excludes shadow-map views, which are also extracted views).
type CameraViewFilter = (With<ExtractedCamera>, With<Camera3d>);
/// Every view voxels are drawn into: cameras and shadow maps.
type VoxelViewFilter = Or<(With<Camera3d>, With<ShadowView>)>;

/// Queues the main pipelines each camera view needs and tags the view with
/// them.
fn queue_voxel_pipelines(
    mut commands: Commands,
    views: Query<(Entity, &ExtractedView, Has<OcclusionCulling>), CameraViewFilter>,
    view_key_cache: Res<ViewKeyCache>,
    mesh_pipeline: Res<MeshPipeline>,
    mut pipelines: ResMut<VoxelPipelines>,
    pipeline_cache: Res<PipelineCache>,
) {
    for (entity, view, occlusion_culling) in &views {
        let Some(&key) = view_key_cache.get(&view.retained_view_entity) else {
            continue;
        };
        let mut pipeline_for = |variant: CameraPipeline| {
            let VoxelPipelines {
                layout,
                task,
                mesh,
                fragment,
                by_key,
                ..
            } = &mut *pipelines;
            *by_key.entry((key, variant)).or_insert_with(|| {
                let view_layout = mesh_pipeline.get_view_layout(key.into());
                let mut shader_defs = view_shader_defs(key, &mesh_pipeline);
                let (phase, color) = match variant {
                    CameraPipeline::Depth(phase) => (phase, false),
                    CameraPipeline::Color(phase) => (phase, true),
                };
                if let Some(def) = phase.shader_def() {
                    shader_defs.push(def.into());
                }
                let fragment_state = color.then(|| FragmentState {
                    shader: fragment.clone(),
                    shader_defs: shader_defs.clone(),
                    entry_point: Some("fragment".into()),
                    targets: vec![Some(ColorTargetState {
                        format: key.target_format(),
                        blend: None,
                        write_mask: ColorWrites::ALL,
                    })],
                    ..default()
                });
                pipeline_cache.queue_mesh_pipeline(MeshPipelineDescriptor {
                    label: Some(if color {
                        "microvox_color_pipeline".into()
                    } else {
                        "microvox_depth_pipeline".into()
                    }),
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
                    // Faces are wound counter-clockwise seen from outside the
                    // voxel, so back faces can be rejected before rasterization.
                    primitive: PrimitiveState {
                        cull_mode: Some(Face::Back),
                        ..default()
                    },
                    depth_stencil: Some(if color {
                        equal_depth_state()
                    } else {
                        depth_stencil_state()
                    }),
                    multisample: MultisampleState {
                        count: key.msaa_samples(),
                        ..default()
                    },
                    fragment: fragment_state,
                    zero_initialize_workgroup_memory: false,
                })
            })
        };
        let view_pipelines = if occlusion_culling {
            VoxelViewPipelines {
                early: pipeline_for(CameraPipeline::Depth(Phase::Early)),
                late: Some(pipeline_for(CameraPipeline::Depth(Phase::Late))),
                color: pipeline_for(CameraPipeline::Color(Phase::Visible)),
            }
        } else {
            VoxelViewPipelines {
                early: pipeline_for(CameraPipeline::Depth(Phase::Single)),
                late: None,
                color: pipeline_for(CameraPipeline::Color(Phase::Single)),
            }
        };
        commands.entity(entity).insert(view_pipelines);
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

/// Per-brick visibility bits (two words per chunk) carried from one frame's
/// late pass to the next frame's early pass. Kept per view, since visibility
/// depends on the viewpoint.
#[derive(Component)]
struct VoxelVisibility {
    buffer: Buffer,
    chunk_count: u32,
}

type VoxelViewPrepQuery = (
    Entity,
    &'static ExtractedView,
    Has<OcclusionCulling>,
    Option<&'static VoxelVisibility>,
    Option<&'static ViewDepthPyramid>,
);

fn prepare_voxel_view_bind_groups(
    mut commands: Commands,
    views: Query<VoxelViewPrepQuery, VoxelViewFilter>,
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

    for (entity, view, occlusion_culling, visibility, pyramid) in &views {
        // Visibility bits live across frames; recreate them (all hidden, so the
        // late pass redraws everything once) when the chunk set changes.
        let visibility_buffer = if occlusion_culling {
            match visibility {
                Some(v) if v.chunk_count == scene.chunk_count => v.buffer.clone(),
                _ => {
                    let buffer = render_device.create_buffer(&BufferDescriptor {
                        label: Some("microvox_brick_visibility"),
                        size: 8 * scene.chunk_count.max(1) as u64,
                        usage: BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    });
                    commands.entity(entity).insert(VoxelVisibility {
                        buffer: buffer.clone(),
                        chunk_count: scene.chunk_count,
                    });
                    buffer
                }
            }
        } else {
            pipelines.dummy_visibility.clone()
        };
        let pyramid = pyramid.map_or(&pipelines.dummy_pyramid, |p| &p.all_mips);

        let clip_from_world = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        let uniform = VoxelViewUniform {
            clip_from_world: clip_from_world.to_cols_array_2d(),
            camera_position: view.world_from_view.translation().to_array(),
            max_mesh_workgroups,
            view_forward: view.world_from_view.forward().to_array(),
            chunk_count: scene.chunk_count,
            // `clip_from_view[3][3] == 1` is the standard orthographic check.
            orthographic: (view.clip_from_view.w_axis.w == 1.0) as u32,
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
                pyramid,
                visibility_buffer.as_entire_binding(),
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
    &'static VoxelViewPipelines,
    Option<&'static MainPassResolutionOverride>,
);

/// Early depth pass: bricks visible last frame (or everything in the frustum
/// for views without occlusion culling).
fn draw_voxel_volumes_early(
    view: ViewQuery<VoxelViewQuery>,
    render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    scene: Res<VoxelGpuScene>,
) {
    let view = view.into_inner();
    let pipeline = view.5.early;
    draw_voxel_pass(
        view,
        pipeline,
        false,
        "microvox_early_depth_pass",
        render_context,
        &pipeline_cache,
        &scene,
    );
}

/// Late depth pass: bricks that were hidden last frame but pass the depth
/// pyramid test now. Also records this frame's visibility.
fn draw_voxel_volumes_late(
    view: ViewQuery<VoxelViewQuery, With<ViewDepthPyramid>>,
    render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    scene: Res<VoxelGpuScene>,
) {
    let view = view.into_inner();
    let Some(pipeline) = view.5.late else {
        return;
    };
    draw_voxel_pass(
        view,
        pipeline,
        false,
        "microvox_late_depth_pass",
        render_context,
        &pipeline_cache,
        &scene,
    );
}

/// Color pass: shades the bricks the depth passes drew, once per pixel.
fn draw_voxel_volumes_color(
    view: ViewQuery<VoxelViewQuery>,
    render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    scene: Res<VoxelGpuScene>,
) {
    let view = view.into_inner();
    let pipeline = view.5.color;
    draw_voxel_pass(
        view,
        pipeline,
        true,
        "microvox_color_pass",
        render_context,
        &pipeline_cache,
        &scene,
    );
}

fn draw_voxel_pass(
    (camera, target, depth, mesh_view, voxel_view, _, resolution_override): <VoxelViewQuery as bevy::ecs::query::QueryData>::Item<'_, '_>,
    pipeline_id: CachedRenderPipelineId,
    color: bool,
    label: &'static str,
    mut render_context: RenderContext,
    pipeline_cache: &PipelineCache,
    scene: &VoxelGpuScene,
) {
    if scene.chunk_count == 0 {
        return;
    }
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline_id) else {
        return;
    };

    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let color_attachment = color.then(|| target.get_color_attachment());
    let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some(label),
        color_attachments: match &color_attachment {
            Some(attachment) => std::slice::from_ref(attachment),
            None => &[],
        }
        .iter()
        .map(|a| Some(a.clone()))
        .collect::<Vec<_>>()
        .as_slice(),
        depth_stencil_attachment: Some(depth.get_attachment(StoreOp::Store)),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let span = diagnostics.pass_span(&mut pass, label);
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
    span.end(&mut pass);
}

/// Shadow views belonging to the current view: the directional-light
/// cascades of a camera, or the view itself when it is a shared (point or
/// spot light) shadow view.
fn shadow_targets(view_entity: Entity, lights: Option<&ViewLightEntities>) -> Vec<Entity> {
    let mut targets = vec![view_entity];
    if let Some(lights) = lights {
        targets.extend(lights.lights.iter().copied());
    }
    targets
}

type ShadowViewQuery = (
    &'static ShadowView,
    &'static VoxelViewBindGroup,
    Has<OcclusionCulling>,
    Has<ViewDepthPyramid>,
);

/// Early shadow pass: everything in each shadow view's frustum, or only the
/// bricks visible last frame for shadow views with occlusion culling.
fn draw_voxel_shadows_early(
    view: ViewQuery<Option<&'static ViewLightEntities>>,
    shadow_views: Query<ShadowViewQuery>,
    mut render_context: RenderContext,
    pipelines: Res<VoxelPipelines>,
    pipeline_cache: Res<PipelineCache>,
    scene: Res<VoxelGpuScene>,
) {
    let view_entity = view.entity();
    for entity in shadow_targets(view_entity, view.into_inner()) {
        let Ok((shadow_view, bind_group, occlusion_culling, _)) = shadow_views.get(entity) else {
            continue;
        };
        let phase = if occlusion_culling {
            Phase::Early
        } else {
            Phase::Single
        };
        draw_voxel_shadow_pass(
            shadow_view,
            bind_group,
            pipelines.shadow[phase as usize],
            &mut render_context,
            &pipeline_cache,
            &scene,
        );
    }
}

/// Late shadow pass: bricks newly visible to a shadow view with a pyramid.
fn draw_voxel_shadows_late(
    view: ViewQuery<Option<&'static ViewLightEntities>>,
    shadow_views: Query<ShadowViewQuery>,
    mut render_context: RenderContext,
    pipelines: Res<VoxelPipelines>,
    pipeline_cache: Res<PipelineCache>,
    scene: Res<VoxelGpuScene>,
) {
    let view_entity = view.entity();
    for entity in shadow_targets(view_entity, view.into_inner()) {
        let Ok((shadow_view, bind_group, occlusion_culling, has_pyramid)) =
            shadow_views.get(entity)
        else {
            continue;
        };
        if !(occlusion_culling && has_pyramid) {
            continue;
        }
        draw_voxel_shadow_pass(
            shadow_view,
            bind_group,
            pipelines.shadow[Phase::Late as usize],
            &mut render_context,
            &pipeline_cache,
            &scene,
        );
    }
}

fn draw_voxel_shadow_pass(
    shadow_view: &ShadowView,
    bind_group: &VoxelViewBindGroup,
    pipeline_id: CachedRenderPipelineId,
    render_context: &mut RenderContext,
    pipeline_cache: &PipelineCache,
    scene: &VoxelGpuScene,
) {
    if scene.chunk_count == 0 {
        return;
    }
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline_id) else {
        return;
    };
    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("microvox_shadow_pass"),
        color_attachments: &[],
        depth_stencil_attachment: Some(shadow_view.depth_attachment.get_attachment(StoreOp::Store)),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let span = diagnostics.pass_span(&mut pass, "microvox_shadow_pass");
    pass.set_render_pipeline(pipeline);
    pass.set_bind_group(0, &bind_group.0, &[]);
    pass.draw_mesh_tasks(scene.chunk_count, 1, 1);
    span.end(&mut pass);
}
