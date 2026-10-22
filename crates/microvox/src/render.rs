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
//! - Sun shadows are not shadow maps: the fragment shader traces a ray per
//!   pixel through the chunk page table ([`VoxelLighting`]).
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
//!
//! Glass is drawn last, after Bevy's main passes have put the sky behind
//! the lit voxels, by two task/mesh passes over the chunks' glass faces: a
//! half-resolution one tracing each 2x2 block's reflection ray through the
//! voxel world (shaded from the light cache like the GI bounce, the
//! environment map where the ray finds nothing) and the visibility of the
//! brightest lamp highlight, depth tested among the panes; and the colour
//! pass, depth tested and written against a copy of the opaque depth so the
//! nearest pane at a pixel is what shows, writing its finished colour: what
//! is behind it, read from a copy of the lit image taken just before the
//! passes where the pane's refraction shifts it, filtered through its tint,
//! plus the block's reflection behind a Fresnel term and the point lights'
//! highlights. The opaque depth itself is never written by the glass passes.

mod objects;

use std::sync::Arc;

use bevy::asset::{embedded_asset, load_embedded_asset};
use bevy::camera::{MainPassResolutionOverride, Viewport};
use bevy::color::LinearRgba;
use bevy::core_pipeline::core_3d::{
    CORE_3D_DEPTH_FORMAT, main_opaque_pass_3d, main_transparent_pass_3d,
};
use bevy::core_pipeline::mip_generation::experimental::depth::{
    ViewDepthPyramid, early_downsample_depth,
};
use bevy::core_pipeline::prepass::node::early_prepass;
use bevy::core_pipeline::{Core3d, Core3dSystems, FullscreenShader};
use bevy::material::descriptor::{MeshPipelineDescriptor, MeshState, TaskState};
use bevy::pbr::{
    ExtractedDirectionalLight, ExtractedPointLight, MeshPipeline, MeshPipelineKey,
    MeshViewBindGroup, TONEMAPPING_LUT_SAMPLER_BINDING_INDEX,
    TONEMAPPING_LUT_TEXTURE_BINDING_INDEX, ViewKeyCache,
};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::extract_component::ExtractComponentPlugin;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::occlusion_culling::OcclusionCulling;
use bevy::render::render_resource::{
    AddressMode, BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
    Buffer, BufferDescriptor, BufferInitDescriptor, BufferUsages, CachedComputePipelineId,
    CachedRenderPipelineId, ColorTargetState, ColorWrites, CompareFunction, ComputePassDescriptor,
    ComputePipelineDescriptor, DepthBiasState, DepthStencilState, Extent3d, Face, FilterMode,
    FragmentState, LoadOp, MultisampleState, Operations, PipelineCache, PrimitiveState,
    RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor,
    RenderPipelineDescriptor, Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages,
    StencilState, StoreOp, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureView, TextureViewDescriptor,
    binding_types::{
        sampler, storage_buffer_read_only_sized, storage_buffer_sized, texture_2d,
        texture_depth_2d, uniform_buffer_sized,
    },
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy::render::texture::{CachedTexture, TextureCache};
use bevy::render::view::{ExtractedView, ViewDepthStencilTexture, ViewTarget};
use bevy::render::{Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems};
use bevy::shader::ShaderDefVal;
use bevy::transform::TransformSystems;
use bytemuck::{Pod, Zeroable};

use crate::chunk::{
    BRICKS_PER_CHUNK, CHUNK_SIZE, ChunkData, FACES_PER_MESH_WORKGROUP, MIP_LEVELS, PADDED_WORDS,
    SLOT_WORDS, chunk_model_with,
};
use crate::clouds::{CloudPlugin, CloudTextures, draw_voxel_cloud_shadow, draw_voxel_clouds};
use crate::lighting_view::{VoxelLightingView, raise_cluster_capacity, sync_lighting_views};
use crate::vox::VoxModel;

/// Places a voxel model in the world.
///
/// The model's voxel `(0, 0, 0)` corner sits at the entity's translation,
/// snapped to the world voxel grid ([`VoxelWorld`]); rotation and scale are
/// ignored for now.
#[derive(Component, Clone, Debug)]
#[require(Transform, Visibility)]
pub struct VoxelVolume {
    /// The model to render.
    pub model: Handle<VoxModel>,
}

impl VoxelVolume {
    /// A volume showing `model`.
    pub fn new(model: Handle<VoxModel>) -> Self {
        Self { model }
    }
}

/// The world voxel grid every volume is placed on. One global grid is what
/// lets the renderer treat all volumes as a single chunked world: chunks are
/// looked up by coordinate, so rays, edits and streaming share one layout.
#[derive(Resource, ExtractResource, Clone, Copy, Debug)]
#[extract_app(RenderApp)]
pub struct VoxelWorld {
    /// Edge length of one voxel in world units.
    pub voxel_size: f32,
    /// Keep the models' glass entries see-through (opaque faces behind a
    /// pane are drawn and light passes it); off, glass is chunked as
    /// ordinary opaque voxels.
    pub glass: bool,
}

impl Default for VoxelWorld {
    /// 0.1 m voxels, the "microvoxel" scale, with glass see-through.
    fn default() -> Self {
        Self {
            voxel_size: 0.1,
            glass: true,
        }
    }
}

impl VoxelWorld {
    /// World voxel coordinate of a volume's model origin.
    fn voxel_offset(&self, transform: &GlobalTransform) -> IVec3 {
        (transform.translation() / self.voxel_size)
            .round()
            .as_ivec3()
    }
}

/// How voxels are lit beyond what Bevy's lights describe.
#[derive(Resource, ExtractResource, Clone, Copy, Debug)]
#[extract_app(RenderApp)]
pub struct VoxelLighting {
    /// Shadow the sun by tracing rays through the voxel world.
    pub sun_shadows: bool,
    /// Trace one sun ray per `shadow_scale`² pixels and upsample the result
    /// with depth and face awareness. 1 traces every pixel.
    pub shadow_scale: u32,
    /// Sample point lights (ReSTIR) at most once per `restir_scale`² pixels.
    /// The results live per voxel face in the light cache, which every
    /// pixel reads, so this only sets how many faces are refreshed per
    /// frame; `light_samples_per_frame` coarsens it further on large views.
    pub restir_scale: u32,
    /// Point light samples a view takes per frame at most: the sampling
    /// grid is coarsened until it fits, so the cost of lighting does not
    /// grow with resolution. Each sample traces two rays.
    pub light_samples_per_frame: u32,
    /// Voxel faces the light cache can hold at least; rounded up to a power
    /// of two, 128 bytes each (16 of them in a separate key array that every
    /// probe touches), and raised to half the largest view's pixel
    /// count so a full screen of cells fits. Faces not seen for a while are
    /// recycled.
    pub light_cache_entries: u32,
    /// Shade every point light in reach with its own visibility ray instead
    /// of resampling: far slower, the reference ReSTIR is compared against.
    pub reference_point_lights: bool,
    /// Sample light cache cells that have settled (enough frames averaged)
    /// only every fourth frame, so a static scene traces fewer rays. Cells
    /// sample every frame again while a point light moves or changes, or
    /// when the sun has turned since the cell last saw it. Off samples every
    /// cell every frame.
    pub settled_skip: bool,
    /// Distance LOD of the voxel geometry: a brick is drawn at full detail
    /// while one of its voxels covers at least this many pixels, at half
    /// resolution (2³ voxels merged) down to half that, and at quarter
    /// resolution below. Coarse levels are conservative (solid wherever any
    /// child is), so nothing opens up at the seams. 0 draws everything at
    /// full detail.
    pub lod_pixels: f32,
    /// Edge length in pixels of the lighting view each 3D camera gets: a
    /// small camera that follows it and samples the light cache behind and
    /// beside it, one direction per frame, so faces are lit before they
    /// come on screen (see `lighting_view.rs`). It samples every pixel.
    /// 0 disables lighting views.
    pub lighting_view_size: u32,
    /// Frames per lighting view frame: the view renders one frame in this
    /// many, so its cost is spread out.
    pub lighting_view_period: u32,
    /// Draw the glass faces over the lit image (each pane's tint and
    /// reflection). Off leaves see-through glass as open holes, for A/B.
    pub glass_pass: bool,
    /// Mirror the voxel world in the glass: one reflection ray per glass
    /// pixel, shaded from the light cache, and a visibility ray for the
    /// brightest lamp highlight. Off mirrors the sky map alone and leaves
    /// lamp highlights unshadowed, for A/B.
    pub glass_reflections: bool,
    /// Refract what is seen through the glass: the lit image behind a pane
    /// is read where a ray bent through the glass (IOR 1.5) lands, so
    /// bottles bend their background and windows shift it at grazing
    /// angles. Off reads straight behind each pixel, for A/B.
    pub refraction: bool,
    /// Draw a raymarched cloud layer in the sky (shaped and lit as
    /// [`VoxelClouds`](crate::VoxelClouds) says) over the atmosphere, for
    /// cameras with one. Off for A/B.
    pub clouds: bool,
}

impl Default for VoxelLighting {
    fn default() -> Self {
        Self {
            sun_shadows: true,
            shadow_scale: 2,
            restir_scale: 2,
            light_samples_per_frame: 1 << 18,
            light_cache_entries: 1 << 20,
            reference_point_lights: false,
            settled_skip: true,
            lod_pixels: 2.0,
            lighting_view_size: 128,
            lighting_view_period: 2,
            glass_pass: true,
            glass_reflections: true,
            refraction: true,
            clouds: true,
        }
    }
}

/// `VoxelView.flags` bit: trace sun shadow rays.
const VOXEL_FLAG_SUN_SHADOWS: u32 = 1;

/// A model split into world-aligned chunks, plus the palette its voxels index
/// into. Chunk coordinates are relative to the volume's chunk base.
#[derive(Clone)]
struct ChunkedModel {
    chunks: Vec<Arc<ChunkData>>,
    generation: u64,
    revision: u64,
    size: UVec3,
    glass: bool,
    glass_start: u32,
    /// Linear colour per entry; the fourth component is the emission
    /// strength for opaque entries and minus the transmittance for glass
    /// entries (negative, so the opaque passes read no emission from a
    /// glass value that reached a mip level).
    palette: [[f32; 4]; 256],
}

/// Key of a chunked model: the asset and the model origin's position within
/// a chunk (the same model at another chunk-aligned position reuses it).
type ChunkKey = (AssetId<VoxModel>, IVec3);

/// Splits a volume's placement into the chunk key and the world chunk the
/// model's relative chunk `(0, 0, 0)` lands in.
fn chunk_placement(volume: &VoxelVolume, offset: IVec3) -> (ChunkKey, IVec3) {
    let size = IVec3::splat(CHUNK_SIZE as i32);
    (
        (volume.model.id(), offset.rem_euclid(size)),
        offset.div_euclid(size),
    )
}

/// Chunked versions of every placed model, shared with the render world.
#[derive(Resource, Default)]
struct ChunkedModels(HashMap<ChunkKey, Arc<ChunkedModel>>);

/// A snapshot of what the renderer currently has to draw.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VolumeStats {
    /// Entities with a [`VoxelVolume`].
    pub volumes: usize,
    /// Volumes whose model has loaded and been chunked.
    pub ready_volumes: usize,
    /// Chunks across all ready volumes.
    pub chunks: usize,
    /// Visible opaque faces across all ready volumes.
    pub faces: u64,
    /// Glass faces across all ready volumes (drawn by the glass pass).
    pub glass_faces: u64,
}

impl VolumeStats {
    /// Gathers stats from the main world.
    pub fn collect(world: &mut World) -> Self {
        let mut stats = Self::default();
        let voxel_world = world
            .get_resource::<VoxelWorld>()
            .copied()
            .unwrap_or_default();
        let mut volumes =
            world.query_filtered::<(&VoxelVolume, &GlobalTransform), Without<crate::VoxelObject>>();
        let keys: Vec<ChunkKey> = volumes
            .iter(world)
            .map(|(v, t)| chunk_placement(v, voxel_world.voxel_offset(t)).0)
            .collect();
        let Some(chunked) = world.get_resource::<ChunkedModels>() else {
            stats.volumes = keys.len();
            return stats;
        };
        for key in keys {
            stats.volumes += 1;
            if let Some(model) = chunked.0.get(&key) {
                stats.ready_volumes += 1;
                stats.chunks += model.chunks.len();
                stats.faces += model
                    .chunks
                    .iter()
                    .map(|c| c.face_count as u64)
                    .sum::<u64>();
                stats.glass_faces += model
                    .chunks
                    .iter()
                    .map(|c| c.glass_face_count as u64)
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
        embedded_asset!(app, "shaders/voxel_gbuffer.wesl");
        embedded_asset!(app, "shaders/voxel_shadow.wesl");
        embedded_asset!(app, "shaders/voxel_restir.wesl");
        embedded_asset!(app, "shaders/voxel_trace.wesl");
        embedded_asset!(app, "shaders/voxel_lighting.wesl");
        embedded_asset!(app, "shaders/voxel_probe.wesl");
        embedded_asset!(app, "shaders/voxel_glass.wesl");
        embedded_asset!(app, "shaders/voxel_object.wesl");
        embedded_asset!(app, "shaders/voxel_object_trace.wesl");

        app.init_resource::<ChunkedModels>()
            .init_resource::<VoxelWorld>()
            .init_resource::<VoxelLighting>()
            .add_plugins((
                ExtractResourcePlugin::<VoxelWorld>::default(),
                ExtractResourcePlugin::<VoxelLighting>::default(),
                ExtractComponentPlugin::<VoxelLightingView>::default(),
                CloudPlugin,
            ))
            .add_systems(
                PostUpdate,
                chunk_volumes
                    .after(TransformSystems::Propagate)
                    .after(crate::VoxelSystems::Physics)
                    .in_set(crate::VoxelSystems::Prepare),
            )
            .add_systems(Startup, raise_cluster_capacity)
            .add_systems(
                PostUpdate,
                sync_lighting_views.before(TransformSystems::Propagate),
            );

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<ExtractedVolumes>()
            .init_resource::<VoxelGpuScene>()
            .init_resource::<objects::ExtractedObjects>()
            .init_resource::<objects::ObjectScene>()
            .add_systems(RenderStartup, init_voxel_pipelines)
            .add_systems(ExtractSchedule, (extract_volumes, objects::extract_objects))
            .add_systems(
                Render,
                (
                    (
                        prepare_voxel_scene,
                        objects::prepare_objects,
                        prepare_light_cache,
                    )
                        .chain()
                        .in_set(RenderSystems::PrepareResources),
                    queue_voxel_pipelines.in_set(RenderSystems::Queue),
                    (prepare_voxel_view_bind_groups, prepare_voxel_view_inputs)
                        .in_set(RenderSystems::PrepareBindGroups),
                ),
            )
            .add_systems(
                Core3d,
                (
                    // The early (or only) voxel pass runs before Bevy builds
                    // its depth pyramid, so the pyramid contains the voxels.
                    // It must also be ordered against Bevy's own prepass: the
                    // depth attachment is cleared by whichever pass *records*
                    // first, while command buffers are submitted in schedule
                    // order, so two unordered passes sharing it race (and the
                    // clear lands after the voxels on some frames).
                    draw_voxel_gbuffer_early
                        .after(early_prepass)
                        .before(early_downsample_depth)
                        .before(main_opaque_pass_3d),
                    // The late pass tests against the freshly built pyramid.
                    draw_voxel_gbuffer_late
                        .after(early_downsample_depth)
                        .before(main_opaque_pass_3d),
                    // Sun visibility per pixel, then shading, both over the
                    // depth and G-buffer the passes above left.
                    draw_voxel_shadow_mask
                        .after(draw_voxel_gbuffer_early)
                        .after(draw_voxel_gbuffer_late),
                    draw_voxel_restir
                        .after(draw_voxel_gbuffer_early)
                        .after(draw_voxel_gbuffer_late),
                    // The cloud shadow map the trace and lighting passes
                    // read (compute only, no attachments).
                    draw_voxel_cloud_shadow
                        .after(draw_voxel_gbuffer_early)
                        .after(draw_voxel_gbuffer_late)
                        .before(draw_voxel_restir)
                        .before(draw_voxel_lighting),
                    objects::draw_opaque
                        .after(draw_voxel_lighting)
                        .after(main_opaque_pass_3d)
                        .before(main_transparent_pass_3d),
                    objects::draw_gbuffer
                        .after(draw_voxel_gbuffer_early)
                        .after(draw_voxel_gbuffer_late)
                        .before(draw_voxel_shadow_mask)
                        .before(draw_voxel_restir)
                        .before(main_opaque_pass_3d),
                    draw_voxel_lighting
                        .after(draw_voxel_shadow_mask)
                        .after(draw_voxel_restir)
                        .before(main_opaque_pass_3d),
                    // Clouds go over the sky Bevy's sky pass (private, so
                    // not nameable; it runs between the opaque and
                    // transparent passes) draws over every sky pixel, and
                    // before the glass, which copies the lit image to show
                    // through the panes.
                    // In the main pass set, so Bevy's passes after it
                    // (TAA, DLSS, volumetric fog, wireframes) that share
                    // the colour target are ordered after them too.
                    draw_voxel_clouds
                        .after(main_transparent_pass_3d)
                        .in_set(Core3dSystems::MainPass),
                    // Glass goes over the finished opaque image, after the
                    // sky and the clouds have filled in what lies behind
                    // the panes.
                    draw_voxel_glass
                        .after(main_transparent_pass_3d)
                        .after(draw_voxel_clouds)
                        .in_set(Core3dSystems::MainPass),
                ),
            );
    }
}

/// Chunks placed models when they load, change or move to a new position
/// within a chunk, and drops the chunks of removed models.
fn chunk_volumes(
    models: Res<Assets<VoxModel>>,
    voxel_world: Res<VoxelWorld>,
    volumes: Query<(&VoxelVolume, &GlobalTransform), Without<crate::VoxelObject>>,
    mut chunked: ResMut<ChunkedModels>,
) {
    let mut used: bevy::platform::collections::HashSet<ChunkKey> = Default::default();
    for (volume, transform) in &volumes {
        let (key, _) = chunk_placement(volume, voxel_world.voxel_offset(transform));
        if !used.insert(key) {
            continue;
        }
        let Some(model) = models.get(key.0) else {
            continue;
        };
        let updated = update_chunked(chunked.0.get(&key), model, key.1, voxel_world.glass);
        chunked.0.insert(key, updated);
    }
    chunked
        .0
        .retain(|key, _| used.contains(key) && models.contains(key.0));
}

/// Share unchanged chunks with the previous render snapshot, keeping their GPU
/// slots resident while edits replace just the affected chunks and padding.
fn update_chunked(
    old: Option<&Arc<ChunkedModel>>,
    model: &VoxModel,
    offset: IVec3,
    glass: bool,
) -> Arc<ChunkedModel> {
    let mut palette = [[0.0; 4]; 256];
    for (dst, src) in palette.iter_mut().zip(&model.palette) {
        *dst = *src;
    }
    if glass {
        let first = (model.glass_start as usize).saturating_sub(1);
        for (entry, &t) in palette.iter_mut().zip(&model.transmittance).skip(first) {
            entry[3] = -t;
        }
    }
    let old = old.filter(|old| {
        old.generation == model.generation()
            && old.revision <= model.revision()
            && old.palette == palette
            && old.glass == glass
            && old.size == model.size
            && old.glass_start == model.glass_start
    });
    if let Some(old) = old
        && old.revision == model.revision()
    {
        return old.clone();
    }
    let mut chunks = if let Some(old) = old {
        // Four voxels cover the coarsest mip's padding ring.
        let dirty = model.dirty_chunks_since(old.revision, offset, 4);
        let mut chunks: Vec<_> = old
            .chunks
            .iter()
            .filter(|c| !dirty.contains(&c.coord))
            .cloned()
            .collect();
        chunks.extend(
            crate::chunk::chunk_coords(model, offset, glass, dirty)
                .into_iter()
                .map(Arc::new),
        );
        chunks
    } else {
        chunk_model_with(model, offset, glass)
            .into_iter()
            .map(Arc::new)
            .collect()
    };
    chunks.sort_unstable_by_key(|c| (c.coord.z, c.coord.y, c.coord.x));
    let limit = 1024 * FACES_PER_MESH_WORKGROUP;
    if chunks
        .iter()
        .any(|c| c.face_count.max(c.glass_face_count) > limit)
    {
        warn!("voxel chunk exceeds the {limit} face dispatch limit; some faces will be dropped");
    }
    Arc::new(ChunkedModel {
        chunks,
        palette,
        generation: model.generation(),
        revision: model.revision(),
        size: model.size,
        glass,
        glass_start: model.glass_start,
    })
}

// --- Extract ---------------------------------------------------------------

struct ExtractedVolume {
    model: Arc<ChunkedModel>,
    /// World chunk coordinate the model's relative chunk `(0, 0, 0)` lands in.
    chunk_base: IVec3,
}

#[derive(Resource, Default)]
struct ExtractedVolumes(Vec<ExtractedVolume>);

type StaticRenderVolumes<'w, 's> = Query<
    'w,
    's,
    (
        &'static VoxelVolume,
        &'static GlobalTransform,
        &'static ViewVisibility,
    ),
    Without<crate::VoxelObject>,
>;

fn extract_volumes(
    mut extracted: ResMut<ExtractedVolumes>,
    chunked: Extract<Res<ChunkedModels>>,
    voxel_world: Extract<Res<VoxelWorld>>,
    volumes: Extract<StaticRenderVolumes>,
) {
    extracted.0.clear();
    for (volume, transform, visibility) in &volumes {
        if !visibility.get() {
            continue;
        }
        let (key, chunk_base) = chunk_placement(volume, voxel_world.voxel_offset(transform));
        let Some(model) = chunked.0.get(&key) else {
            continue;
        };
        extracted.0.push(ExtractedVolume {
            model: model.clone(),
            chunk_base,
        });
    }
}

// --- GPU data --------------------------------------------------------------

/// Matches `ChunkMeta` in the shaders (3120 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ChunkMetaGpu {
    origin: [f32; 3],
    data_offset: u32,
    coord: [i32; 3],
    palette_offset: u32,
    brick_occupancy: [u32; 2],
    /// Offset of the level-1 mip volume into `voxels`, in words; level 2
    /// follows it.
    lod_offset: u32,
    /// First palette value that is glass (`NO_GLASS` when none).
    glass_start: u32,
    /// Three words per brick: face counts for directions (0,1), (2,3), (4,5)
    /// packed as 16-bit pairs; level 0 first, then each mip level.
    brick_faces: [u32; 3 * BRICKS_PER_CHUNK * (1 + MIP_LEVELS)],
    /// Glass faces per brick at level 0, packed like `brick_faces`.
    glass_brick_faces: [u32; 3 * BRICKS_PER_CHUNK],
}

const _: () = assert!(size_of::<ChunkMetaGpu>() == 3120);

/// Words of voxel occupancy bits per chunk slot (16 per brick).
const BITS_WORDS: usize = 16 * BRICKS_PER_CHUNK;
/// Chunks per edge of one group of the coarse occupancy table.
const GROUP_CHUNKS: u32 = 4;

/// Matches `VoxelView` in the shaders (144 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VoxelViewUniform {
    clip_from_world: [[f32; 4]; 4],
    camera_position: [f32; 3],
    max_mesh_workgroups: u32,
    view_forward: [f32; 3],
    chunk_count: u32,
    table_origin: [i32; 3],
    voxel_size: f32,
    table_size: [u32; 3],
    orthographic: u32,
    flags: u32,
    shadow_scale: u32,
    /// Pixels one world unit covers at distance one (perspective) or
    /// anywhere (orthographic), for picking a brick's LOD level.
    lod_scale: f32,
    /// Pixels a voxel must cover to be drawn at level 0; 0 disables LOD.
    lod_pixels: f32,
}

/// Page table entries without a chunk.
const NO_CHUNK: u32 = u32::MAX;
/// Slots are allocated in blocks of this many chunks.
const SLOT_GRANULARITY: u32 = 256;

/// What a resident slot holds, so a chunk is only re-uploaded when its data
/// changes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SlotKey {
    chunk: usize,
    palette_offset: u32,
}

/// Identifies the placed volumes so the resident set is only rebuilt on
/// change.
#[derive(PartialEq, Eq, Clone)]
struct SceneKey(Vec<(usize, IVec3)>);

/// The chunked world on the GPU: a slab of chunk slots that persists across
/// frames (chunks are uploaded and freed individually), a dense page table
/// mapping chunk coordinates to slots, and the list of occupied slots the
/// mesh pipeline dispatches over.
#[derive(Resource, Default)]
struct VoxelGpuScene {
    key: Option<SceneKey>,
    /// Slots the `chunks` and `voxels` buffers hold.
    capacity: u32,
    /// Occupied slots; the task shader runs one workgroup per entry.
    chunk_count: u32,
    /// Whether any resident chunk has glass faces (the glass pass is
    /// skipped otherwise).
    has_glass: bool,
    chunks: Option<Buffer>,
    voxels: Option<Buffer>,
    /// Per slot, one bit per voxel for ray traversal.
    bits: Option<Buffer>,
    palette: Option<Buffer>,
    page_table: Option<Buffer>,
    /// Coarse table over `GROUP_CHUNKS`³ chunk groups: non-zero where any
    /// chunk of the group is resident.
    group_table: Option<Buffer>,
    active_slots: Option<Buffer>,
    table_origin: IVec3,
    table_size: UVec3,
    resident: HashMap<IVec3, (u32, SlotKey)>,
    free: Vec<u32>,
    /// Bumped whenever slots are assigned or freed; per-view state indexed
    /// by slot (brick visibility) resets when it changes.
    generation: u32,
}

impl VoxelGpuScene {
    fn page_index(&self, coord: IVec3) -> usize {
        let p = (coord - self.table_origin).as_uvec3();
        (p.x + self.table_size.x * (p.y + self.table_size.y * p.z)) as usize
    }
}

fn prepare_voxel_scene(
    extracted: Res<ExtractedVolumes>,
    voxel_world: Res<VoxelWorld>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut scene: ResMut<VoxelGpuScene>,
) {
    let key = SceneKey(
        extracted
            .0
            .iter()
            .map(|v| (Arc::as_ptr(&v.model) as usize, v.chunk_base))
            .collect(),
    );
    if scene.key.as_ref() == Some(&key) {
        return;
    }
    scene.key = Some(key);
    let scene = &mut *scene;

    // The chunks the world should hold, keyed by world chunk coordinate. A
    // later volume wins where volumes overlap.
    let mut desired: HashMap<IVec3, (SlotKey, &ChunkData)> = HashMap::default();
    let mut palette: Vec<[f32; 4]> = Vec::with_capacity(extracted.0.len() * 256);
    for volume in &extracted.0 {
        let palette_offset = palette.len() as u32;
        palette.extend_from_slice(&volume.model.palette);
        for chunk in &volume.model.chunks {
            let slot_key = SlotKey {
                chunk: Arc::as_ptr(chunk) as usize,
                palette_offset,
            };
            desired.insert(volume.chunk_base + chunk.coord, (slot_key, chunk));
        }
    }

    // Free the slots of chunks that are gone or changed, then give slots to
    // the new ones, growing the slab when it runs out.
    let mut changed = false;
    let stale: Vec<IVec3> = scene
        .resident
        .iter()
        .filter(|(coord, (_, key))| desired.get(*coord).is_none_or(|(k, _)| k != key))
        .map(|(coord, _)| *coord)
        .collect();
    for coord in stale {
        let (slot, _) = scene.resident.remove(&coord).unwrap();
        scene.free.push(slot);
        changed = true;
    }
    let mut new_coords: Vec<IVec3> = desired
        .keys()
        .filter(|c| !scene.resident.contains_key(*c))
        .copied()
        .collect();
    new_coords.sort_unstable_by_key(|c| (c.z, c.y, c.x));
    let needed = (scene.resident.len() + new_coords.len()) as u32;
    let mut reupload_all = false;
    if needed > scene.capacity {
        let capacity = needed.div_ceil(SLOT_GRANULARITY) * SLOT_GRANULARITY;
        scene.chunks = Some(render_device.create_buffer(&BufferDescriptor {
            label: Some("microvox_chunk_meta"),
            size: capacity as u64 * size_of::<ChunkMetaGpu>() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        scene.voxels = Some(render_device.create_buffer(&BufferDescriptor {
            label: Some("microvox_voxels"),
            size: capacity as u64 * (SLOT_WORDS * 4) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        scene.bits = Some(render_device.create_buffer(&BufferDescriptor {
            label: Some("microvox_voxel_bits"),
            size: capacity as u64 * (BITS_WORDS * 4) as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        // Pushed high to low so popping hands out ascending slots.
        scene.free.extend((scene.capacity..capacity).rev());
        scene.capacity = capacity;
        reupload_all = true;
        changed = true;
    }
    for coord in &new_coords {
        let slot = scene.free.pop().expect("slab has room for every new chunk");
        scene.resident.insert(*coord, (slot, desired[coord].0));
        changed = true;
    }
    if !changed {
        return;
    }
    scene.generation = scene.generation.wrapping_add(1);

    // Upload the new chunks, or everything after the slab grew. Runs of
    // consecutive slots are written with one copy each: many small copies in
    // one submission are slow to issue and, on Apple GPUs, push the driver
    // into a persistently slower mode.
    let chunk_world = CHUNK_SIZE as f32 * voxel_world.voxel_size;
    let chunks_buffer = scene.chunks.as_ref().unwrap();
    let voxels_buffer = scene.voxels.as_ref().unwrap();
    let bits_buffer = scene.bits.as_ref().unwrap();
    let mut uploads: Vec<(u32, IVec3)> = if reupload_all {
        scene.resident.iter().map(|(c, (s, _))| (*s, *c)).collect()
    } else {
        new_coords
            .iter()
            .map(|c| (scene.resident[c].0, *c))
            .collect()
    };
    uploads.sort_unstable_by_key(|(slot, _)| *slot);
    let mut run_start = 0;
    while run_start < uploads.len() {
        let first_slot = uploads[run_start].0;
        let mut run_end = run_start + 1;
        while run_end < uploads.len()
            && uploads[run_end].0 == first_slot + (run_end - run_start) as u32
        {
            run_end += 1;
        }
        let run = &uploads[run_start..run_end];
        let mut metas: Vec<u8> = Vec::with_capacity(run.len() * size_of::<ChunkMetaGpu>());
        let mut words: Vec<u32> = Vec::with_capacity(run.len() * SLOT_WORDS);
        let mut bits: Vec<u32> = Vec::with_capacity(run.len() * BITS_WORDS);
        for (slot, coord) in run {
            let (_, slot_key) = scene.resident[coord];
            let (_, chunk) = desired[coord];
            let data_offset = slot * SLOT_WORDS as u32;
            let meta = ChunkMetaGpu {
                origin: (coord.as_vec3() * chunk_world).to_array(),
                data_offset,
                coord: coord.to_array(),
                palette_offset: slot_key.palette_offset,
                brick_occupancy: chunk.brick_occupancy,
                lod_offset: data_offset + PADDED_WORDS as u32,
                glass_start: chunk.glass_start,
                brick_faces: pack_brick_faces(chunk),
                glass_brick_faces: pack_faces(&chunk.glass_brick_faces),
            };
            metas.extend_from_slice(bytemuck::bytes_of(&meta));
            words.extend_from_slice(&chunk.words);
            words.extend_from_slice(&chunk.mip_words);
            bits.extend(chunk.voxel_bits.iter().flatten());
        }
        render_queue.write_buffer(
            chunks_buffer,
            first_slot as u64 * size_of::<ChunkMetaGpu>() as u64,
            &metas,
        );
        render_queue.write_buffer(
            voxels_buffer,
            first_slot as u64 * (SLOT_WORDS * 4) as u64,
            bytemuck::cast_slice(&words),
        );
        render_queue.write_buffer(
            bits_buffer,
            first_slot as u64 * (BITS_WORDS * 4) as u64,
            bytemuck::cast_slice(&bits),
        );
        run_start = run_end;
    }

    // Page table over the bounding box of the resident chunks, and the
    // active list in coordinate order for locality.
    let mut min = IVec3::MAX;
    let mut max = IVec3::MIN;
    for coord in scene.resident.keys() {
        min = min.min(*coord);
        max = max.max(*coord);
    }
    if scene.resident.is_empty() {
        min = IVec3::ZERO;
        max = IVec3::ZERO;
    }
    scene.table_origin = min;
    scene.table_size = (max - min + IVec3::ONE).as_uvec3();
    let mut table = vec![NO_CHUNK; scene.table_size.element_product() as usize];
    let group_size = (scene.table_size + UVec3::splat(GROUP_CHUNKS - 1)) / GROUP_CHUNKS;
    let mut groups = vec![0u32; group_size.element_product() as usize];
    let mut active: Vec<(IVec3, u32)> = scene.resident.iter().map(|(c, (s, _))| (*c, *s)).collect();
    active.sort_unstable_by_key(|(c, _)| (c.z, c.y, c.x));
    for (coord, slot) in &active {
        let index = scene.page_index(*coord);
        table[index] = *slot;
        let g = (*coord - scene.table_origin).as_uvec3() / GROUP_CHUNKS;
        groups[(g.x + group_size.x * (g.y + group_size.y * g.z)) as usize] = 1;
    }
    let mut active: Vec<u32> = active.iter().map(|(_, s)| *s).collect();
    scene.chunk_count = active.len() as u32;
    scene.has_glass = desired
        .values()
        .any(|(_, chunk)| chunk.glass_face_count > 0);

    // Keep bindings valid when there is nothing to draw.
    if active.is_empty() {
        active.push(0);
    }
    if palette.is_empty() {
        palette.push([0.0; 4]);
    }
    scene.page_table = Some(
        render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("microvox_page_table"),
            contents: bytemuck::cast_slice(&table),
            usage: BufferUsages::STORAGE,
        }),
    );
    scene.group_table = Some(
        render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("microvox_group_table"),
            contents: bytemuck::cast_slice(&groups),
            usage: BufferUsages::STORAGE,
        }),
    );
    scene.active_slots = Some(
        render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("microvox_active_slots"),
            contents: bytemuck::cast_slice(&active),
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
}

/// Packs the opaque face counts of every level, level 0 first.
fn pack_brick_faces(chunk: &ChunkData) -> [u32; 3 * BRICKS_PER_CHUNK * (1 + MIP_LEVELS)] {
    let mut packed = [0u32; 3 * BRICKS_PER_CHUNK * (1 + MIP_LEVELS)];
    let levels = std::iter::once(&chunk.brick_faces).chain(chunk.mip_faces.iter());
    for (level, faces) in levels.enumerate() {
        packed[3 * BRICKS_PER_CHUNK * level..][..3 * BRICKS_PER_CHUNK]
            .copy_from_slice(&pack_faces(faces));
    }
    packed
}

/// Packs one level's per-brick face counts as the shaders read them: three
/// words per brick, each holding a pair of directions as 16-bit counts.
fn pack_faces(faces: &[[u16; 6]; BRICKS_PER_CHUNK]) -> [u32; 3 * BRICKS_PER_CHUNK] {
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
}

impl Phase {
    fn shader_def(self) -> Option<&'static str> {
        match self {
            Phase::Single => None,
            Phase::Early => Some("OCCLUSION_EARLY"),
            Phase::Late => Some("OCCLUSION_LATE"),
        }
    }
}

/// A camera pipeline variant: which bricks it draws and whether it shades.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CameraPipeline {
    /// Mesh pipeline writing depth and the G-buffer.
    GBuffer(Phase),
    /// Fullscreen pass tracing sun visibility into the shadow mask.
    ShadowMask,
    /// Fullscreen ReSTIR pass resolving point lights.
    Restir,
    /// Fullscreen shading pass; the flag reads the shadow mask.
    Lighting(bool),
    ObjectGBuffer,
    Object {
        glass: bool,
        shadows: bool,
        reflections: bool,
    },
    /// Fullscreen pass tracing a lighting view's depth and G-buffer.
    Probe,
    /// Mesh pipeline tracing the glass faces' reflections at half
    /// resolution into the view's reflection texture.
    GlassReflect,
    /// Mesh pipeline drawing the glass faces over the lit image, tracing
    /// reflections through the voxel world and refracting what shows
    /// through the panes when the flags say so.
    Glass {
        reflections: bool,
        refraction: bool,
    },
}

#[derive(Resource)]
struct VoxelPipelines {
    /// Layout of the voxel world bind group (group 2).
    layout: BindGroupLayoutDescriptor,
    /// G-buffer and depth, read by the shadow pass (group 3).
    shadow_inputs_layout: BindGroupLayoutDescriptor,
    /// G-buffer, depth, shadow mask, the light cache keys, the parameters
    /// and the cloud shadow map, read by the lighting pass (group 2).
    lighting_inputs_layout: BindGroupLayoutDescriptor,
    /// G-buffer, depth, the light cache, parameters and the ray hand-off
    /// buffers, read and written by the ReSTIR sampling pass (group 3).
    restir_inputs_layout: BindGroupLayoutDescriptor,
    /// Parameters, the light cache, the ray buffers and the cloud shadow
    /// map, for the trace compute passes (group 1; the voxel world is
    /// group 0).
    trace_layout: BindGroupLayoutDescriptor,
    /// The light cache, the ray queue (for its sky table), the parameters,
    /// the opaque depth and the cloud shadow map, read by the glass
    /// reflection pass to pick the blocks it traces and shade what the rays
    /// hit (group 3).
    glass_reflect_layout: BindGroupLayoutDescriptor,
    /// The opaque depth, the copy of the lit image with its sampler and the
    /// reflection texture, read by the glass colour pass (group 3).
    glass_inputs_layout: BindGroupLayoutDescriptor,
    task: Handle<Shader>,
    mesh: Handle<Shader>,
    gbuffer: Handle<Shader>,
    shadow: Handle<Shader>,
    restir: Handle<Shader>,
    lighting: Handle<Shader>,
    object: Handle<Shader>,
    _object_trace: Handle<Shader>,
    probe: Handle<Shader>,
    glass: Handle<Shader>,
    /// Compute passes over the queued rays: bin scan, scatter into bins,
    /// trace in bin order, resolve samples into the cache.
    scan: CachedComputePipelineId,
    scatter: CachedComputePipelineId,
    trace: CachedComputePipelineId,
    resolve: CachedComputePipelineId,
    /// Camera pipelines, specialized on the same key Bevy uses for meshes.
    by_key: HashMap<(MeshPipelineKey, CameraPipeline), CachedRenderPipelineId>,
    /// 1×1 zero depth pyramid for views without one: it never occludes.
    dummy_pyramid: TextureView,
    /// Placeholder visibility buffer for views that do not track visibility.
    dummy_visibility: Buffer,
    /// Bilinear sampler the glass pass reads the lit image with, so a
    /// refracted sample lands between pixels smoothly.
    glass_sampler: Sampler,
}

fn init_voxel_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "microvox_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::TASK
                | ShaderStages::MESH
                | ShaderStages::FRAGMENT
                | ShaderStages::COMPUTE,
            (
                uniform_buffer_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                texture_2d(TextureSampleType::Float { filterable: false }),
                storage_buffer_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    );
    let shadow_inputs_layout = BindGroupLayoutDescriptor::new(
        "microvox_shadow_inputs_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_depth_2d(),
            ),
        ),
    );
    let lighting_inputs_layout = BindGroupLayoutDescriptor::new(
        "microvox_lighting_inputs_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_depth_2d(),
                texture_2d(TextureSampleType::Float { filterable: false }),
                storage_buffer_read_only_sized(false, None),
                uniform_buffer_sized(false, None),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );
    let restir_inputs_layout = BindGroupLayoutDescriptor::new(
        "microvox_restir_inputs_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_depth_2d(),
                storage_buffer_sized(false, None),
                uniform_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
            ),
        ),
    );
    let trace_layout = BindGroupLayoutDescriptor::new(
        "microvox_trace_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );
    // Binding numbers match the `@group(3)` declarations of
    // voxel_glass.wesl, shared by its two fragment entry points.
    let glass_reflect_layout = BindGroupLayoutDescriptor::new(
        "microvox_glass_reflect_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, storage_buffer_read_only_sized(false, None)),
                (1, storage_buffer_read_only_sized(false, None)),
                (2, storage_buffer_read_only_sized(false, None)),
                (3, uniform_buffer_sized(false, None)),
                (4, texture_depth_2d()),
                (8, texture_2d(TextureSampleType::Float { filterable: true })),
                (9, sampler(SamplerBindingType::Filtering)),
                (
                    10,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (11, sampler(SamplerBindingType::Filtering)),
            ),
        ),
    );
    let glass_inputs_layout = BindGroupLayoutDescriptor::new(
        "microvox_glass_inputs_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::FRAGMENT,
            (
                (0, storage_buffer_read_only_sized(false, None)),
                (1, storage_buffer_read_only_sized(false, None)),
                (2, storage_buffer_read_only_sized(false, None)),
                (8, texture_2d(TextureSampleType::Float { filterable: true })),
                (9, sampler(SamplerBindingType::Filtering)),
                (3, uniform_buffer_sized(false, None)),
                (4, texture_depth_2d()),
                (5, texture_2d(TextureSampleType::Float { filterable: true })),
                (6, sampler(SamplerBindingType::Filtering)),
                (7, texture_2d(TextureSampleType::Float { filterable: true })),
                (
                    10,
                    texture_2d(TextureSampleType::Float { filterable: true }),
                ),
                (11, sampler(SamplerBindingType::Filtering)),
            ),
        ),
    );
    let glass_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: Some("microvox_glass_sampler"),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });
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
    let gbuffer: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_gbuffer.wesl");
    let shadow: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_shadow.wesl");
    let restir: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_restir.wesl");
    let lighting: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_lighting.wesl");
    let trace_shader: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_trace.wesl");
    let probe: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_probe.wesl");
    let glass: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_glass.wesl");
    let _object_trace: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_object_trace.wesl");
    let object: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_object.wesl");
    let compute = |label: &'static str, entry_point: &'static str| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(label.into()),
            layout: vec![layout.clone(), trace_layout.clone()],
            shader: trace_shader.clone(),
            shader_defs: vec!["OBJECT_TRACE_COMPUTE".into()],
            entry_point: Some(entry_point.into()),
            ..default()
        })
    };
    let scan = compute("microvox_trace_scan", "scan");
    let scatter = compute("microvox_trace_scatter", "scatter");
    let trace = compute("microvox_trace", "trace");
    let resolve = compute("microvox_trace_resolve", "resolve");

    commands.insert_resource(VoxelPipelines {
        layout,
        shadow_inputs_layout,
        lighting_inputs_layout,
        restir_inputs_layout,
        trace_layout,
        glass_reflect_layout,
        glass_inputs_layout,
        task,
        mesh,
        gbuffer,
        shadow,
        restir,
        lighting,
        object,
        _object_trace,
        probe,
        glass,
        scan,
        scatter,
        trace,
        resolve,
        by_key: HashMap::default(),
        dummy_pyramid,
        dummy_visibility,
        glass_sampler,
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

/// The pipelines a camera view draws voxels with this frame.
#[derive(Component)]
struct VoxelViewPipelines {
    /// Depth and G-buffer early pass (occlusion culling) or the single
    /// frustum pass.
    early: CachedRenderPipelineId,
    /// Depth and G-buffer late pass, only for views with occlusion culling.
    late: Option<CachedRenderPipelineId>,
    /// Sun visibility pass, when sun shadows are on.
    shadow: Option<CachedRenderPipelineId>,
    /// ReSTIR point light pass.
    restir: CachedRenderPipelineId,
    /// Shading pass over the pixels the G-buffer passes wrote.
    lighting: CachedRenderPipelineId,
    objects: CachedRenderPipelineId,
    object_gbuffer: CachedRenderPipelineId,
    /// Traced depth and G-buffer, drawn instead of the mesh passes by
    /// lighting views.
    probe: Option<CachedRenderPipelineId>,
    /// Glass faces over the lit image, for camera views of a world with
    /// see-through glass.
    glass: Option<GlassPipelines>,
}

/// The glass passes' pipelines, in the order they run.
#[derive(Clone, Copy)]
struct GlassPipelines {
    /// The half-resolution reflection pass; none without reflections.
    reflect: Option<CachedRenderPipelineId>,
    colour: CachedRenderPipelineId,
    objects: CachedRenderPipelineId,
}

/// Reflection texture format: the radiance along a block's reflected ray
/// and the lamp it cannot see (see voxel_glass.wesl).
const GLASS_REFLECTION_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// G-buffer format: palette colour in rgb, `(face + 1) / 255` in alpha.
const GBUFFER_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
/// Shadow mask format: sun visibility per pixel.
const SHADOW_MASK_FORMAT: TextureFormat = TextureFormat::R8Unorm;
/// ReSTIR pass output: the radiance each sample settled on, kept only as a
/// debugging view of the sampling grid.
const RESTIR_RADIANCE_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// Matches `RestirParams` in the ReSTIR, trace and lighting shaders (64
/// bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RestirParams {
    frame: u32,
    width: u32,
    height: u32,
    scale: u32,
    cache_mask: u32,
    voxel_size: f32,
    reference: u32,
    sun_up: u32,
    settled_skip: u32,
    max_rays: u32,
    /// Pixels a voxel covers at distance one (perspective) or anywhere
    /// (orthographic) in the view cache levels are picked for.
    level_scale: f32,
    /// Index of the view's first sample in the (possibly shared) sample
    /// buffer, and the samples the resolve pass walks.
    sample_base: u32,
    sample_total: u32,
    /// The sun's horizontal offset per unit of height (its direction's xz
    /// over its clamped elevation), which slides a point down to the cloud
    /// shadow map's ground. Scalars: a vec2 here would break the alignment.
    cloud_sun_x: f32,
    cloud_sun_z: f32,
    /// One while the cloud shadow map holds clouds, zero to ignore it.
    clouds: f32,
}

/// Match `LightKey` and `LightCacheEntry` in the shaders: the hot half every
/// probe touches, and the rest.
const LIGHT_KEY_BYTES: u64 = 16;
const LIGHT_CACHE_ENTRY_BYTES: u64 = 120;

/// The world-space light cache: a hash grid of voxel faces with their ReSTIR
/// reservoir and accumulated point light radiance, shared by all views.
#[derive(Resource)]
struct VoxelLightCache {
    /// Keys and display values, 16 bytes per entry.
    keys: Buffer,
    /// Everything else, 100 bytes per entry.
    buffer: Buffer,
    entries: u32,
    /// Scene generation the cache was created for; a new scene starts empty.
    generation: u32,
    /// The lights the cache's contents were gathered under. The cache is
    /// a feedback loop (bounces read cached values), so after a real
    /// lighting change the old light would keep circulating for hundreds of
    /// frames however short the averaging window; starting over is the only
    /// clean cut. Small moves are left to the averages.
    lights: LightSnapshot,
    /// Whether any point light in view moved or changed since last frame.
    /// While lights move, settled cells keep sampling every frame so the
    /// averages follow them; see `VoxelLighting::settled_skip`.
    lights_moving: bool,
}

/// What matters about the lights for the cache's validity.
#[derive(Default, PartialEq)]
struct LightSnapshot {
    /// Point lights by entity: position and colour times intensity.
    points: Vec<(Entity, Vec3, Vec3)>,
    /// Direction of the first directional light.
    sun: Option<Vec3>,
}

impl LightSnapshot {
    /// Distance a point light may move, and the relative change in its
    /// output, before the cache is flushed. Lights that travel are left to
    /// the averages; only a jump counts.
    const MOVE: f32 = 10.0;
    const OUTPUT: f32 = 0.1;
    /// Angle the sun may turn before the cache is flushed, in radians.
    const SUN_ANGLE: f32 = 0.05;

    /// Whether the lights changed enough to invalidate the cache. Only
    /// lights present in both snapshots are compared: Bevy extracts point
    /// lights per view, so lights leave and enter the set whenever the
    /// camera turns, and that is not a lighting change.
    fn differs(&self, other: &Self) -> bool {
        let mut i = 0;
        for (entity, position, output) in &other.points {
            // Both lists are sorted by entity; walk to this entity in ours.
            while i < self.points.len() && self.points[i].0 < *entity {
                i += 1;
            }
            let Some((_, own_position, own_output)) =
                self.points.get(i).filter(|(own, _, _)| own == entity)
            else {
                continue;
            };
            if own_position.distance(*position) > Self::MOVE
                || (*own_output - *output).abs().max_element()
                    > Self::OUTPUT * own_output.max_element().max(1e-3)
            {
                return true;
            }
        }
        match (self.sun, other.sun) {
            (Some(a), Some(b)) => a.angle_between(b) > Self::SUN_ANGLE,
            _ => false,
        }
    }

    /// Whether any point light present in both snapshots moved or changed
    /// its output at all (beyond float noise). The sun is left out: the
    /// cache tags its visibility by direction and notices on its own.
    fn moving(&self, other: &Self) -> bool {
        const EPSILON: f32 = 1e-4;
        let mut i = 0;
        for (entity, position, output) in &other.points {
            while i < self.points.len() && self.points[i].0 < *entity {
                i += 1;
            }
            let Some((_, own_position, own_output)) =
                self.points.get(i).filter(|(own, _, _)| own == entity)
            else {
                continue;
            };
            if own_position.distance_squared(*position) > EPSILON * EPSILON
                || (*own_output - *output).abs().max_element()
                    > EPSILON * own_output.max_element().max(1e-3)
            {
                return true;
            }
        }
        false
    }
}

/// Creates the light cache, and recreates it (empty) when its size or the
/// voxel scene changes or the lights change substantially.
#[allow(clippy::too_many_arguments)]
fn prepare_light_cache(
    mut commands: Commands,
    mut cache: Option<ResMut<VoxelLightCache>>,
    lighting: Res<VoxelLighting>,
    scene: Res<VoxelGpuScene>,
    objects: Res<objects::ObjectScene>,
    point_lights: Query<(Entity, &ExtractedPointLight)>,
    suns: Query<&ExtractedDirectionalLight>,
    cameras: Query<&ExtractedCamera, CameraViewFilter>,
    render_device: Res<RenderDevice>,
) {
    let view_pixels = cameras
        .iter()
        .filter_map(|camera| camera.physical_target_size)
        .map(|size| size.x * size.y)
        .max()
        .unwrap_or(0);
    let entries = lighting
        .light_cache_entries
        .max(1024)
        .max(view_pixels / 2)
        .next_power_of_two();
    let mut points: Vec<(Entity, Vec3, Vec3)> = point_lights
        .iter()
        .map(|(entity, light)| {
            (
                entity,
                light.transform.translation(),
                light.color.to_vec3() * light.intensity,
            )
        })
        .collect();
    points.sort_by_key(|(entity, _, _)| *entity);
    let lights = LightSnapshot {
        points,
        sun: suns.iter().next().map(|sun| sun.transform.back().as_vec3()),
    };
    if let Some(cache) = &mut cache
        && cache.entries == entries
        && cache.generation == scene.generation
        && !cache.lights.differs(&lights)
    {
        cache.lights_moving = cache.lights.moving(&lights) || objects.moving;
        // Keep the snapshot current for the lights now in view.
        if cache.lights != lights {
            cache.lights = lights;
        }
        return;
    }
    if let Some(cache) = &cache
        && cache.entries == entries
        && cache.generation == scene.generation
    {
        debug!("light cache flushed: the lights changed");
    }
    // Fresh buffers are zero-filled, which marks every entry free.
    let keys = render_device.create_buffer(&BufferDescriptor {
        label: Some("microvox_light_cache_keys"),
        size: entries as u64 * LIGHT_KEY_BYTES,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let buffer = render_device.create_buffer(&BufferDescriptor {
        label: Some("microvox_light_cache"),
        size: entries as u64 * LIGHT_CACHE_ENTRY_BYTES,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    commands.insert_resource(VoxelLightCache {
        keys,
        buffer,
        entries,
        generation: scene.generation,
        lights,
        lights_moving: false,
    });
}

/// 3D camera views (excludes shadow-map views, which are also extracted views).
type CameraViewFilter = (With<ExtractedCamera>, With<Camera3d>);

/// Queues the main pipelines each camera view needs and tags the view with
/// them.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn queue_voxel_pipelines(
    mut commands: Commands,
    views: Query<
        (
            Entity,
            &ExtractedView,
            Has<OcclusionCulling>,
            Has<VoxelLightingView>,
        ),
        CameraViewFilter,
    >,
    view_key_cache: Res<ViewKeyCache>,
    mesh_pipeline: Res<MeshPipeline>,
    fullscreen: Res<FullscreenShader>,
    mut pipelines: ResMut<VoxelPipelines>,
    pipeline_cache: Res<PipelineCache>,
    lighting: Res<VoxelLighting>,
    voxel_world: Res<VoxelWorld>,
) {
    for (entity, view, occlusion_culling, lighting_view) in &views {
        let Some(&key) = view_key_cache.get(&view.retained_view_entity) else {
            continue;
        };
        let mut pipeline_for = |variant: CameraPipeline| {
            let VoxelPipelines {
                layout,
                shadow_inputs_layout,
                lighting_inputs_layout,
                restir_inputs_layout,
                glass_reflect_layout,
                glass_inputs_layout,
                task,
                mesh,
                gbuffer,
                shadow,
                restir,
                lighting,
                object,
                probe,
                glass,
                by_key,
                ..
            } = &mut *pipelines;
            *by_key.entry((key, variant)).or_insert_with(|| {
                let view_layout = mesh_pipeline.get_view_layout(key.into());
                let mut shader_defs = view_shader_defs(key, &mesh_pipeline);
                let multisample = MultisampleState {
                    count: key.msaa_samples(),
                    ..default()
                };
                match variant {
                    CameraPipeline::GBuffer(phase) => {
                        if let Some(def) = phase.shader_def() {
                            shader_defs.push(def.into());
                        }
                        pipeline_cache.queue_mesh_pipeline(MeshPipelineDescriptor {
                            label: Some("microvox_gbuffer_pipeline".into()),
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
                            // Faces are wound counter-clockwise seen from
                            // outside the voxel, so back faces can be rejected
                            // before rasterization.
                            primitive: PrimitiveState {
                                cull_mode: Some(Face::Back),
                                ..default()
                            },
                            depth_stencil: Some(depth_stencil_state()),
                            multisample,
                            fragment: Some(FragmentState {
                                shader: gbuffer.clone(),
                                shader_defs,
                                entry_point: Some("fragment".into()),
                                targets: vec![Some(ColorTargetState {
                                    format: GBUFFER_FORMAT,
                                    blend: None,
                                    write_mask: ColorWrites::ALL,
                                })],
                                ..default()
                            }),
                            zero_initialize_workgroup_memory: false,
                        })
                    }
                    CameraPipeline::ShadowMask => {
                        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
                            label: Some("microvox_shadow_mask_pipeline".into()),
                            layout: vec![
                                view_layout.main_layout.clone(),
                                view_layout.binding_array_layout.clone(),
                                layout.clone(),
                                shadow_inputs_layout.clone(),
                            ],
                            vertex: fullscreen.to_vertex_state(),
                            fragment: Some(FragmentState {
                                shader: shadow.clone(),
                                shader_defs,
                                entry_point: Some("fragment".into()),
                                targets: vec![Some(ColorTargetState {
                                    format: SHADOW_MASK_FORMAT,
                                    blend: None,
                                    write_mask: ColorWrites::ALL,
                                })],
                                ..default()
                            }),
                            ..default()
                        })
                    }
                    CameraPipeline::Restir => {
                        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
                            label: Some("microvox_restir_pipeline".into()),
                            layout: vec![
                                view_layout.main_layout.clone(),
                                view_layout.binding_array_layout.clone(),
                                layout.clone(),
                                restir_inputs_layout.clone(),
                            ],
                            vertex: fullscreen.to_vertex_state(),
                            fragment: Some(FragmentState {
                                shader: restir.clone(),
                                shader_defs,
                                entry_point: Some("fragment".into()),
                                targets: vec![Some(ColorTargetState {
                                    format: RESTIR_RADIANCE_FORMAT,
                                    blend: None,
                                    write_mask: ColorWrites::ALL,
                                })],
                                ..default()
                            }),
                            ..default()
                        })
                    }
                    CameraPipeline::Probe => {
                        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
                            label: Some("microvox_probe_pipeline".into()),
                            layout: vec![
                                view_layout.main_layout.clone(),
                                view_layout.binding_array_layout.clone(),
                                layout.clone(),
                            ],
                            vertex: fullscreen.to_vertex_state(),
                            // Every pixel writes its traced depth (zero,
                            // the far end, for rays that hit nothing).
                            depth_stencil: Some(DepthStencilState {
                                depth_compare: Some(CompareFunction::Always),
                                ..depth_stencil_state()
                            }),
                            fragment: Some(FragmentState {
                                shader: probe.clone(),
                                shader_defs,
                                entry_point: Some("fragment".into()),
                                targets: vec![Some(ColorTargetState {
                                    format: GBUFFER_FORMAT,
                                    blend: None,
                                    write_mask: ColorWrites::ALL,
                                })],
                                ..default()
                            }),
                            multisample,
                            ..default()
                        })
                    }
                    CameraPipeline::GlassReflect => {
                        shader_defs.push("GLASS".into());
                        shader_defs.push("GLASS_REFLECTIONS".into());
                        pipeline_cache.queue_mesh_pipeline(MeshPipelineDescriptor {
                            label: Some("microvox_glass_reflect_pipeline".into()),
                            layout: vec![
                                view_layout.main_layout.clone(),
                                view_layout.binding_array_layout.clone(),
                                layout.clone(),
                                glass_reflect_layout.clone(),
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
                            primitive: PrimitiveState {
                                cull_mode: Some(Face::Back),
                                ..default()
                            },
                            // Its own half-resolution depth, so a pane
                            // behind one drawn before it is not traced;
                            // the shader tests the opaque depth itself.
                            depth_stencil: Some(depth_stencil_state()),
                            multisample,
                            fragment: Some(FragmentState {
                                shader: glass.clone(),
                                shader_defs,
                                entry_point: Some("reflect_fragment".into()),
                                targets: vec![Some(ColorTargetState {
                                    format: GLASS_REFLECTION_FORMAT,
                                    blend: None,
                                    write_mask: ColorWrites::ALL,
                                })],
                                ..default()
                            }),
                            zero_initialize_workgroup_memory: false,
                        })
                    }
                    CameraPipeline::Glass {
                        reflections,
                        refraction,
                    } => {
                        shader_defs.push("GLASS".into());
                        if reflections {
                            shader_defs.push("GLASS_REFLECTIONS".into());
                        }
                        if refraction {
                            shader_defs.push("REFRACTION".into());
                        }
                        pipeline_cache.queue_mesh_pipeline(MeshPipelineDescriptor {
                            label: Some("microvox_glass_pipeline".into()),
                            layout: vec![
                                view_layout.main_layout.clone(),
                                view_layout.binding_array_layout.clone(),
                                layout.clone(),
                                glass_inputs_layout.clone(),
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
                            primitive: PrimitiveState {
                                cull_mode: Some(Face::Back),
                                ..default()
                            },
                            // Tested and written against a copy of the
                            // opaque depth, so the nearest pane's colour
                            // is what stays, whatever the draw order.
                            depth_stencil: Some(depth_stencil_state()),
                            multisample,
                            fragment: Some(FragmentState {
                                shader: glass.clone(),
                                shader_defs,
                                entry_point: Some("fragment".into()),
                                // The finished colour, composited in the
                                // shader from the copy of the lit image.
                                targets: vec![Some(ColorTargetState {
                                    format: key.target_format(),
                                    blend: None,
                                    write_mask: ColorWrites::COLOR,
                                })],
                                ..default()
                            }),
                            zero_initialize_workgroup_memory: false,
                        })
                    }
                    CameraPipeline::ObjectGBuffer => {
                        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
                            label: Some("microvox_object_gbuffer".into()),
                            layout: vec![
                                view_layout.main_layout.clone(),
                                view_layout.binding_array_layout.clone(),
                            ],
                            vertex: objects::vertex_state(object.clone(), shader_defs.clone()),
                            fragment: Some(FragmentState {
                                shader: object.clone(),
                                shader_defs,
                                entry_point: Some("gbuffer_fragment".into()),
                                targets: vec![Some(ColorTargetState {
                                    format: GBUFFER_FORMAT,
                                    blend: None,
                                    write_mask: ColorWrites::ALL,
                                })],
                                ..default()
                            }),
                            primitive: PrimitiveState {
                                cull_mode: Some(Face::Back),
                                ..default()
                            },
                            depth_stencil: Some(depth_stencil_state()),
                            multisample,
                            ..default()
                        })
                    }
                    CameraPipeline::Object {
                        glass,
                        shadows,
                        reflections,
                    } => {
                        if shadows {
                            shader_defs.push("SUN_SHADOWS".into());
                        }
                        if reflections {
                            shader_defs.push("GLASS_REFLECTIONS".into());
                        }
                        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
                            label: Some("microvox_object_pipeline".into()),
                            layout: vec![
                                view_layout.main_layout.clone(),
                                view_layout.binding_array_layout.clone(),
                                layout.clone(),
                                if glass {
                                    glass_inputs_layout.clone()
                                } else {
                                    lighting_inputs_layout.clone()
                                },
                            ],
                            vertex: objects::vertex_state(object.clone(), shader_defs.clone()),
                            fragment: Some(FragmentState {
                                shader: object.clone(),
                                shader_defs,
                                entry_point: Some(
                                    if glass { "glass_fragment" } else { "fragment" }.into(),
                                ),
                                targets: vec![Some(ColorTargetState {
                                    format: key.target_format(),
                                    blend: None,
                                    write_mask: ColorWrites::ALL,
                                })],
                                ..default()
                            }),
                            primitive: PrimitiveState {
                                cull_mode: Some(Face::Back),
                                ..default()
                            },
                            depth_stencil: Some(depth_stencil_state()),
                            multisample,
                            ..default()
                        })
                    }
                    CameraPipeline::Lighting(sun_shadows) => {
                        if sun_shadows {
                            shader_defs.push("SUN_SHADOWS".into());
                        }
                        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
                            label: Some("microvox_lighting_pipeline".into()),
                            layout: vec![
                                view_layout.main_layout.clone(),
                                view_layout.binding_array_layout.clone(),
                                layout.clone(),
                                lighting_inputs_layout.clone(),
                            ],
                            vertex: fullscreen.to_vertex_state(),
                            fragment: Some(FragmentState {
                                shader: lighting.clone(),
                                shader_defs,
                                entry_point: Some("fragment".into()),
                                targets: vec![Some(ColorTargetState {
                                    format: key.target_format(),
                                    blend: None,
                                    write_mask: ColorWrites::ALL,
                                })],
                                ..default()
                            }),
                            multisample,
                            ..default()
                        })
                    }
                }
            })
        };
        let (early, late) = if occlusion_culling {
            (
                pipeline_for(CameraPipeline::GBuffer(Phase::Early)),
                Some(pipeline_for(CameraPipeline::GBuffer(Phase::Late))),
            )
        } else {
            (pipeline_for(CameraPipeline::GBuffer(Phase::Single)), None)
        };
        let view_pipelines = VoxelViewPipelines {
            early,
            late,
            shadow: lighting
                .sun_shadows
                .then(|| pipeline_for(CameraPipeline::ShadowMask)),
            restir: pipeline_for(CameraPipeline::Restir),
            lighting: pipeline_for(CameraPipeline::Lighting(lighting.sun_shadows)),
            object_gbuffer: pipeline_for(CameraPipeline::ObjectGBuffer),
            objects: pipeline_for(CameraPipeline::Object {
                glass: false,
                shadows: lighting.sun_shadows,
                reflections: lighting.glass_reflections,
            }),
            probe: lighting_view.then(|| pipeline_for(CameraPipeline::Probe)),
            glass: (voxel_world.glass && lighting.glass_pass && !lighting_view).then(|| {
                GlassPipelines {
                    objects: pipeline_for(CameraPipeline::Object {
                        glass: true,
                        shadows: lighting.sun_shadows,
                        reflections: lighting.glass_reflections,
                    }),
                    reflect: lighting
                        .glass_reflections
                        .then(|| pipeline_for(CameraPipeline::GlassReflect)),
                    colour: pipeline_for(CameraPipeline::Glass {
                        reflections: lighting.glass_reflections,
                        refraction: lighting.refraction,
                    }),
                }
            }),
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

/// The voxel world bind group of a camera view.
#[derive(Component)]
struct VoxelViewBindGroup(BindGroup);

/// Per-brick visibility bits (two words per chunk) carried from one frame's
/// late pass to the next frame's early pass. Kept per view, since visibility
/// depends on the viewpoint.
#[derive(Component)]
struct VoxelVisibility {
    buffer: Buffer,
    generation: u32,
}

type VoxelViewPrepQuery = (
    Entity,
    &'static ExtractedView,
    Has<OcclusionCulling>,
    Option<&'static VoxelVisibility>,
    Option<&'static ViewDepthPyramid>,
);

/// Pixels a world unit covers at distance one (perspective) or anywhere
/// (orthographic) in a view: `clip_from_view[1][1]` is 1 / tan(fov / 2) (or
/// 2 / height for orthographic views), NDC per world unit at distance 1,
/// which half the viewport height turns into pixels.
fn view_pixel_scale(view: &ExtractedView) -> f32 {
    view.clip_from_view.y_axis.y * view.viewport.w as f32 * 0.5
}

/// The pixel scale lighting views pick cache levels and geometry detail
/// with: their owner's (the first other camera view), so they warm the
/// cells the owner will read.
fn main_pixel_scale<'a>(views: impl Iterator<Item = (&'a ExtractedView, bool)>) -> Option<f32> {
    views
        .filter(|(_, lighting_view)| !lighting_view)
        .map(|(view, _)| view_pixel_scale(view))
        .next()
}

#[allow(clippy::too_many_arguments)]
fn prepare_voxel_view_bind_groups(
    mut commands: Commands,
    views: Query<VoxelViewPrepQuery, CameraViewFilter>,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    pipelines: Res<VoxelPipelines>,
    scene: Res<VoxelGpuScene>,
    objects: Res<objects::ObjectScene>,
    voxel_world: Res<VoxelWorld>,
    lighting: Res<VoxelLighting>,
) {
    let (
        Some(chunks),
        Some(voxels),
        Some(bits),
        Some(palette),
        Some(page_table),
        Some(group_table),
        Some(active_slots),
    ) = (
        &scene.chunks,
        &scene.voxels,
        &scene.bits,
        &scene.palette,
        &scene.page_table,
        &scene.group_table,
        &scene.active_slots,
    )
    else {
        return;
    };
    let Some(occluders) = &objects.occluders else {
        return;
    };
    let max_mesh_workgroups = render_device.limits().max_mesh_workgroup_total_count;
    let layout = pipeline_cache.get_bind_group_layout(&pipelines.layout);

    for (entity, view, occlusion_culling, visibility, pyramid) in &views {
        // Visibility bits live across frames; recreate them (all hidden, so the
        // late pass redraws everything once) when slots are reassigned.
        let visibility_buffer = if occlusion_culling {
            match visibility {
                Some(v) if v.generation == scene.generation => v.buffer.clone(),
                _ => {
                    let buffer = render_device.create_buffer(&BufferDescriptor {
                        label: Some("microvox_brick_visibility"),
                        size: 8 * scene.capacity.max(1) as u64,
                        usage: BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    });
                    commands.entity(entity).insert(VoxelVisibility {
                        buffer: buffer.clone(),
                        generation: scene.generation,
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
            table_origin: scene.table_origin.to_array(),
            voxel_size: voxel_world.voxel_size,
            table_size: scene.table_size.to_array(),
            // `clip_from_view[3][3] == 1` is the standard orthographic check.
            orthographic: (view.clip_from_view.w_axis.w == 1.0) as u32,
            flags: if lighting.sun_shadows {
                VOXEL_FLAG_SUN_SHADOWS
            } else {
                0
            },
            shadow_scale: lighting.shadow_scale.max(1),
            lod_scale: view_pixel_scale(view),
            lod_pixels: lighting.lod_pixels.max(0.0),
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
                page_table.as_entire_binding(),
                active_slots.as_entire_binding(),
                bits.as_entire_binding(),
                group_table.as_entire_binding(),
                occluders.as_entire_binding(),
            )),
        );
        commands
            .entity(entity)
            .insert(VoxelViewBindGroup(bind_group));
    }
}

/// Per-view textures the voxel passes exchange: the G-buffer the depth passes
/// write and the sun shadow mask, plus the bind groups that read them.
#[derive(Component)]
struct VoxelViewInputs {
    gbuffer: CachedTexture,
    shadow: CachedTexture,
    /// What the ReSTIR samples settled on this frame, for debugging.
    restir_radiance: CachedTexture,
    shadow_inputs: BindGroup,
    lighting_inputs: BindGroup,
    object_lighting_inputs: BindGroup,
    restir_inputs: BindGroup,
    trace_inputs: BindGroup,
    /// What the glass passes read and write, for a view that draws glass.
    glass: Option<GlassViewInputs>,
    /// Samples the resolve pass folds in (the view's own and, for a view
    /// that traces for a lighting view, that view's), and the most rays
    /// the shared buffers hold.
    sample_count: u32,
    max_rays: u32,
    /// The view's sampling pass only queues rays and samples; the view it
    /// shares trace buffers with traces and resolves them (a lighting view).
    queue_only: bool,
    /// A lighting view queued into this view's buffers this frame and
    /// cleared the queue, so this view appends to it.
    queue_started: bool,
}

/// Matches the trace shader's structs and bin count.
const SAMPLE_STATE_BYTES: u64 = 56;
const RAY_BYTES: u64 = 32;
const RAY_RESULT_BYTES: u64 = 16;
// Point and sun rays plus the average bounce burst; the shaders drop rays
// past the buffers (a fresh cell asks for eight).
const RAYS_PER_SAMPLE: u64 = 6;
const RAY_BINS: u64 = 6144;
const RAY_QUEUE_BYTES: u64 = 16 + RAY_BINS * 4 * 3 + 6 * 16;

/// Buffers handing rays from the ReSTIR sampling pass to the trace compute
/// passes, sized for a view's sampling grid.
#[derive(Component, Clone)]
struct VoxelTraceBuffers {
    /// Samples the buffers hold.
    capacity: u32,
    samples: Buffer,
    rays: Buffer,
    /// Ray counter and per-bin counts, offsets and fill; cleared each frame.
    queue: Buffer,
    sorted: Buffer,
    results: Buffer,
}

impl VoxelTraceBuffers {
    fn new(render_device: &RenderDevice, capacity: u32) -> Self {
        let samples = capacity.max(1) as u64;
        let rays = samples * RAYS_PER_SAMPLE;
        let storage = |label, bytes| {
            render_device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            capacity,
            samples: storage("microvox_trace_samples", samples * SAMPLE_STATE_BYTES),
            rays: storage("microvox_trace_rays", rays * RAY_BYTES),
            queue: storage("microvox_trace_queue", RAY_QUEUE_BYTES),
            sorted: storage("microvox_trace_sorted", rays * 4),
            results: storage("microvox_trace_results", rays * RAY_RESULT_BYTES),
        }
    }
}

/// What a camera view needs to build its per-frame inputs.
type ViewInputsQuery = (
    Entity,
    &'static ExtractedView,
    Option<&'static VoxelLightingView>,
    &'static ExtractedCamera,
    &'static ViewDepthStencilTexture,
    &'static ViewTarget,
    Option<&'static VoxelTraceBuffers>,
);

/// The glass passes' per-view textures and bind group.
struct GlassViewInputs {
    /// The lit image as it stands before the glass passes, copied there
    /// for the panes to read what shows through them.
    behind: CachedTexture,
    /// The colour pass's depth attachment: a copy of the opaque depth
    /// taken with the lit image, which the panes write.
    depth: CachedTexture,
    /// The reflection pass's half-resolution target and depth, and its
    /// inputs (the light cache, the sky table and the opaque depth); none
    /// without reflections.
    reflection: Option<(CachedTexture, CachedTexture, BindGroup)>,
    /// The lit image copy, the opaque depth and the reflection texture,
    /// read by the colour pass.
    bind_group: BindGroup,
}

#[allow(clippy::too_many_arguments)]
fn prepare_voxel_view_inputs(
    mut commands: Commands,
    views: Query<ViewInputsQuery, CameraViewFilter>,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    pipelines: Res<VoxelPipelines>,
    lighting: Res<VoxelLighting>,
    light_cache: Res<VoxelLightCache>,
    voxel_world: Res<VoxelWorld>,
    scene: Res<VoxelGpuScene>,
    objects: Res<objects::ObjectScene>,
    suns: Query<&ExtractedDirectionalLight>,
    cloud_textures: Res<CloudTextures>,
    mut texture_cache: ResMut<TextureCache>,
    mut frame: Local<u32>,
) {
    // One frame count for every view: the cache stamps entries with it to
    // fold each entry's samples once per frame, whichever views sampled it.
    // Frame 0 is what free entries hold, so counting starts at 1.
    *frame = frame.wrapping_add(1).max(1);
    let main_scale = main_pixel_scale(views.iter().map(|v| (v.1, v.2.is_some())));
    let to_sun = suns.iter().next().map(|sun| sun.transform.back().as_vec3());
    let sun_up = to_sun.is_some_and(|to_sun| to_sun.y > 0.0);
    // Matches the elevation clamp of the shadow map's sun rays.
    let cloud_sun = to_sun.map_or(Vec2::ZERO, |to_sun| to_sun.xz() / to_sun.y.max(0.1));
    let clouds = lighting.clouds && cloud_textures.shadow_ready();
    // A lighting view (one, at most, is supported) queues its rays and
    // samples into its owner's buffers, behind the owner's samples, and the
    // owner traces and resolves them all in one go: the trace passes cost
    // mostly per dispatch, not per ray.
    let lighting_views: Vec<_> = views
        .iter()
        .filter_map(|v| Some((v.2?, v.3.physical_target_size?)))
        .collect();
    let lighting_capacity = lighting_views
        .first()
        .map_or(0, |(_, size)| size.x * size.y);
    let lighting_sampling = lighting_views.first().is_some_and(|(v, _)| v.sampling);
    // Owner buffers and where the lighting view's samples start in them.
    let mut shared: Option<(VoxelTraceBuffers, u32)> = None;
    let order = views
        .iter()
        .filter(|v| v.2.is_none())
        .chain(views.iter().filter(|v| v.2.is_some()));
    for (entity, view, lighting_view, camera, depth, target, trace_buffers) in order {
        let Some(size) = camera.physical_target_size else {
            continue;
        };
        let is_lighting_view = lighting_view.is_some();
        if is_lighting_view && shared.is_none() {
            continue;
        }
        let scale = lighting.shadow_scale.max(1);
        // Coarsen the sampling grid until the frame's samples fit the budget.
        // Lighting views are small and sample every pixel.
        let budget = lighting.light_samples_per_frame.max(1) as f32;
        let budget_scale = ((size.x * size.y) as f32 / budget).sqrt().ceil() as u32;
        let restir_scale = if is_lighting_view {
            1
        } else {
            lighting.restir_scale.max(1).max(budget_scale)
        };
        // Cache levels follow the owner's pixel scale in lighting views.
        let level_scale = match (is_lighting_view, main_scale) {
            (true, Some(scale)) => scale,
            _ => view_pixel_scale(view),
        } * voxel_world.voxel_size;
        let restir_size = (size + restir_scale - 1) / restir_scale;
        let own_samples = restir_size.x * restir_size.y;
        // The view's trace buffers (the owner's, for a lighting view) and
        // where its samples start in them.
        let (trace_buffers, sample_base, fresh_buffers) = match (&shared, trace_buffers) {
            (Some((buffers, base)), _) => (buffers.clone(), *base, true),
            (None, Some(buffers)) if buffers.capacity == own_samples + lighting_capacity => {
                (buffers.clone(), 0, false)
            }
            (None, _) => (
                VoxelTraceBuffers::new(&render_device, own_samples + lighting_capacity),
                0,
                true,
            ),
        };
        if !is_lighting_view && lighting_capacity > 0 && shared.is_none() {
            shared = Some((trace_buffers.clone(), own_samples));
        }
        let capacity = trace_buffers.capacity;
        let max_rays = capacity * RAYS_PER_SAMPLE as u32;
        // Samples the resolve pass walks: the owner's plus, on frames the
        // lighting view sampled, the lighting view's behind them.
        let resolve_count = if is_lighting_view {
            0
        } else if lighting_sampling {
            capacity
        } else {
            own_samples
        };
        let params = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("microvox_restir_params"),
            contents: bytemuck::bytes_of(&RestirParams {
                frame: *frame,
                width: restir_size.x,
                height: restir_size.y,
                scale: restir_scale,
                cache_mask: light_cache.entries - 1,
                voxel_size: voxel_world.voxel_size,
                reference: lighting.reference_point_lights as u32,
                sun_up: sun_up as u32,
                settled_skip: (lighting.settled_skip && !light_cache.lights_moving) as u32,
                max_rays,
                level_scale,
                sample_base,
                sample_total: resolve_count,
                cloud_sun_x: cloud_sun.x,
                cloud_sun_z: cloud_sun.y,
                clouds: if clouds { 1.0 } else { 0.0 },
            }),
            usage: BufferUsages::UNIFORM,
        });
        let mut texture = |label, format, size: Extent3d, usage| {
            texture_cache.get(
                &render_device,
                TextureDescriptor {
                    label: Some(label),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format,
                    usage: usage | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };
        let extent = |size: UVec2| Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        };
        let gbuffer = texture(
            "microvox_gbuffer",
            GBUFFER_FORMAT,
            extent(size),
            TextureUsages::RENDER_ATTACHMENT,
        );
        let shadow = texture(
            "microvox_shadow_mask",
            SHADOW_MASK_FORMAT,
            extent((size + scale - 1) / scale),
            TextureUsages::RENDER_ATTACHMENT,
        );
        let restir_radiance = texture(
            "microvox_restir_radiance",
            RESTIR_RADIANCE_FORMAT,
            extent(restir_size),
            TextureUsages::RENDER_ATTACHMENT,
        );
        let depth_view = &depth.attachment.texture.default_view;
        // Object surfaces write the main depth. Their shared lighting code
        // never reads depth, but binding it would still create a GPU usage conflict.
        let object_depth = texture(
            "microvox_object_dummy_depth",
            CORE_3D_DEPTH_FORMAT,
            extent(UVec2::ONE),
            TextureUsages::TEXTURE_BINDING,
        );
        let object_lighting_inputs = render_device.create_bind_group(
            "microvox_object_lighting_inputs",
            &pipeline_cache.get_bind_group_layout(&pipelines.lighting_inputs_layout),
            &BindGroupEntries::sequential((
                &gbuffer.default_view,
                &object_depth.default_view,
                &shadow.default_view,
                light_cache.keys.as_entire_binding(),
                params.as_entire_binding(),
                &cloud_textures.shadow,
                &cloud_textures.shadow_sampler,
            )),
        );
        let restir_inputs = render_device.create_bind_group(
            "microvox_restir_inputs",
            &pipeline_cache.get_bind_group_layout(&pipelines.restir_inputs_layout),
            &BindGroupEntries::sequential((
                &gbuffer.default_view,
                depth_view,
                light_cache.buffer.as_entire_binding(),
                params.as_entire_binding(),
                trace_buffers.samples.as_entire_binding(),
                trace_buffers.rays.as_entire_binding(),
                trace_buffers.queue.as_entire_binding(),
                light_cache.keys.as_entire_binding(),
            )),
        );
        let trace_inputs = render_device.create_bind_group(
            "microvox_trace_inputs",
            &pipeline_cache.get_bind_group_layout(&pipelines.trace_layout),
            &BindGroupEntries::sequential((
                params.as_entire_binding(),
                light_cache.buffer.as_entire_binding(),
                trace_buffers.samples.as_entire_binding(),
                trace_buffers.rays.as_entire_binding(),
                trace_buffers.queue.as_entire_binding(),
                trace_buffers.sorted.as_entire_binding(),
                trace_buffers.results.as_entire_binding(),
                light_cache.keys.as_entire_binding(),
                &cloud_textures.shadow,
                &cloud_textures.shadow_sampler,
            )),
        );
        let shadow_inputs = render_device.create_bind_group(
            "microvox_shadow_inputs",
            &pipeline_cache.get_bind_group_layout(&pipelines.shadow_inputs_layout),
            &BindGroupEntries::sequential((&gbuffer.default_view, depth_view)),
        );
        let lighting_inputs = render_device.create_bind_group(
            "microvox_lighting_inputs",
            &pipeline_cache.get_bind_group_layout(&pipelines.lighting_inputs_layout),
            &BindGroupEntries::sequential((
                &gbuffer.default_view,
                depth_view,
                &shadow.default_view,
                light_cache.keys.as_entire_binding(),
                params.as_entire_binding(),
                &cloud_textures.shadow,
                &cloud_textures.shadow_sampler,
            )),
        );
        // Only for views that draw glass (the same condition as the
        // pipelines, and a scene with glass in it): the lit image copy is
        // as large as the view.
        let draws_glass = (scene.has_glass || objects.has_glass)
            && voxel_world.glass
            && lighting.glass_pass
            && !is_lighting_view;
        let glass = draws_glass.then(|| {
            // Sized and formatted like the colour target it is copied from
            // (whole, so it never needs clearing), and renewed with it on
            // resize.
            let behind = texture(
                "microvox_glass_behind",
                target.main_texture_format(),
                target.main_texture().size(),
                TextureUsages::COPY_DST,
            );
            // Copied whole from the opaque depth each frame, like the lit
            // image, so it is never cleared.
            let glass_depth = texture(
                "microvox_glass_depth",
                CORE_3D_DEPTH_FORMAT,
                extent(size),
                TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT,
            );
            // One texel per 2x2 pixels, cleared by the reflection pass
            // along with its depth.
            let reflection = lighting.glass_reflections.then(|| {
                let half = extent((size + 1) / 2);
                let reflection = texture(
                    "microvox_glass_reflection",
                    GLASS_REFLECTION_FORMAT,
                    half,
                    TextureUsages::RENDER_ATTACHMENT,
                );
                let reflect_depth = texture(
                    "microvox_glass_reflect_depth",
                    CORE_3D_DEPTH_FORMAT,
                    half,
                    TextureUsages::RENDER_ATTACHMENT,
                );
                let bind_group = render_device.create_bind_group(
                    "microvox_glass_reflect_inputs",
                    &pipeline_cache.get_bind_group_layout(&pipelines.glass_reflect_layout),
                    &BindGroupEntries::with_indices((
                        (0, light_cache.keys.as_entire_binding()),
                        (1, light_cache.buffer.as_entire_binding()),
                        (2, trace_buffers.queue.as_entire_binding()),
                        (3, params.as_entire_binding()),
                        (4, depth_view),
                        (8, &cloud_textures.shadow),
                        (9, &cloud_textures.shadow_sampler),
                        (10, &cloud_textures.panorama),
                        (11, &cloud_textures.panorama_sampler),
                    )),
                );
                (reflection, reflect_depth, bind_group)
            });
            // Without reflections the shader never reads the reflection
            // texture; the lit image copy stands in for it.
            let reflection_view = reflection
                .as_ref()
                .map_or(&behind.default_view, |(texture, _, _)| {
                    &texture.default_view
                });
            let bind_group = render_device.create_bind_group(
                "microvox_glass_inputs",
                &pipeline_cache.get_bind_group_layout(&pipelines.glass_inputs_layout),
                &BindGroupEntries::with_indices((
                    (0, light_cache.keys.as_entire_binding()),
                    (1, light_cache.buffer.as_entire_binding()),
                    (2, trace_buffers.queue.as_entire_binding()),
                    (8, &cloud_textures.shadow),
                    (9, &cloud_textures.shadow_sampler),
                    (3, params.as_entire_binding()),
                    (4, depth_view),
                    (5, &behind.default_view),
                    (6, &pipelines.glass_sampler),
                    (7, reflection_view),
                    (10, &cloud_textures.panorama),
                    (11, &cloud_textures.panorama_sampler),
                )),
            );
            GlassViewInputs {
                behind,
                depth: glass_depth,
                reflection,
                bind_group,
            }
        });
        let mut entity_commands = commands.entity(entity);
        entity_commands.insert(VoxelViewInputs {
            gbuffer,
            shadow,
            restir_radiance,
            shadow_inputs,
            lighting_inputs,
            object_lighting_inputs,
            restir_inputs,
            trace_inputs,
            glass,
            sample_count: resolve_count,
            max_rays,
            queue_only: is_lighting_view,
            queue_started: !is_lighting_view && lighting_sampling,
        });
        if fresh_buffers {
            entity_commands.insert(trace_buffers);
        }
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
    &'static VoxelViewInputs,
    Option<&'static MainPassResolutionOverride>,
);

type VoxelViewItem<'w, 's> = <VoxelViewQuery as bevy::ecs::query::QueryData>::Item<'w, 's>;

/// Early depth and G-buffer pass: bricks visible last frame (or everything in
/// the frustum for views without occlusion culling). Clears the G-buffer.
fn draw_voxel_gbuffer_early(
    view: ViewQuery<(VoxelViewQuery, Option<&VoxelLightingView>)>,
    render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    scene: Res<VoxelGpuScene>,
) {
    let (view, lighting_view) = view.into_inner();
    // Lighting views draw only on the frames they sample.
    if lighting_view.is_some_and(|v| !v.sampling) {
        return;
    }
    // Lighting views trace their G-buffer instead of drawing bricks.
    let pipeline = match (lighting_view, view.5.probe) {
        (Some(_), Some(probe)) => probe,
        (Some(_), None) => return,
        (None, _) => view.5.early,
    };
    draw_voxel_gbuffer_pass(
        view,
        pipeline,
        true,
        lighting_view.is_some(),
        "microvox_gbuffer_early_pass",
        render_context,
        &pipeline_cache,
        &scene,
    );
}

/// Late depth and G-buffer pass: bricks that were hidden last frame but pass
/// the depth pyramid test now. Also records this frame's visibility.
fn draw_voxel_gbuffer_late(
    view: ViewQuery<(VoxelViewQuery, Option<&VoxelLightingView>), With<ViewDepthPyramid>>,
    render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    scene: Res<VoxelGpuScene>,
) {
    let (view, lighting_view) = view.into_inner();
    if lighting_view.is_some_and(|v| !v.sampling) {
        return;
    }
    let Some(pipeline) = view.5.late else {
        return;
    };
    draw_voxel_gbuffer_pass(
        view,
        pipeline,
        false,
        false,
        "microvox_gbuffer_late_pass",
        render_context,
        &pipeline_cache,
        &scene,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_voxel_gbuffer_pass(
    (camera, _, depth, mesh_view, voxel_view, _, inputs, resolution_override): VoxelViewItem<
        '_,
        '_,
    >,
    pipeline_id: CachedRenderPipelineId,
    clear: bool,
    traced: bool,
    label: &'static str,
    mut render_context: RenderContext,
    pipeline_cache: &PipelineCache,
    scene: &VoxelGpuScene,
) {
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline_id) else {
        return;
    };
    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &inputs.gbuffer.default_view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: if clear {
                    LoadOp::Clear(LinearRgba::NONE.into())
                } else {
                    LoadOp::Load
                },
                store: StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(depth.get_attachment(StoreOp::Store)),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if scene.chunk_count == 0 {
        return;
    }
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
    if traced {
        pass.draw(0..3, 0..1);
    } else {
        pass.draw_mesh_tasks(scene.chunk_count, 1, 1);
    }
    span.end(&mut pass);
}

/// Sun visibility per pixel, traced through the voxel world.
fn draw_voxel_shadow_mask(
    view: ViewQuery<VoxelViewQuery, Without<VoxelLightingView>>,
    suns: Query<&ExtractedDirectionalLight>,
    mut render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
) {
    let (_, _, _, mesh_view, voxel_view, pipelines, inputs, _) = view.into_inner();
    let Some(pipeline) = pipelines
        .shadow
        .and_then(|id| pipeline_cache.get_render_pipeline(id))
    else {
        return;
    };
    // With the sun below the horizon there is nothing to shadow; the mask
    // is still cleared to lit, which the lighting pass then multiplies with
    // a sun that contributes nothing.
    let sun_up = suns
        .iter()
        .next()
        .is_some_and(|sun| sun.transform.back().y > 0.0);
    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("microvox_shadow_mask_pass"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &inputs.shadow.default_view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(LinearRgba::WHITE.into()),
                store: StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if !sun_up {
        return;
    }
    let span = diagnostics.pass_span(&mut pass, "microvox_shadow_mask_pass");
    pass.set_render_pipeline(pipeline);
    pass.set_bind_group(0, &mesh_view.main, &mesh_view.main_offsets);
    pass.set_bind_group(1, &mesh_view.binding_array, &[]);
    pass.set_bind_group(2, &voxel_view.0, &[]);
    pass.set_bind_group(3, &inputs.shadow_inputs, &[]);
    pass.draw(0..3, 0..1);
    span.end(&mut pass);
}

/// Resolves point lights per pixel with ReSTIR and keeps this frame's depth
/// and G-buffer for next frame's reprojection.
fn draw_voxel_restir(
    view: ViewQuery<(
        VoxelViewQuery,
        &VoxelTraceBuffers,
        Option<&VoxelLightingView>,
    )>,
    mut render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    voxel_pipelines: Res<VoxelPipelines>,
) {
    let ((_, _, _, mesh_view, voxel_view, pipelines, inputs, _), buffers, lighting_view) =
        view.into_inner();
    if lighting_view.is_some_and(|v| !v.sampling) {
        return;
    }
    // The sampling pass appends to the ray queue, so it starts empty: the
    // first view to queue into it this frame clears it (before anything
    // can bail out, as the next view counts on it).
    if !inputs.queue_started {
        render_context
            .command_encoder()
            .clear_buffer(&buffers.queue, 0, None);
    }
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipelines.restir) else {
        return;
    };
    let (Some(scan), Some(scatter), Some(trace), Some(resolve)) = (
        pipeline_cache.get_compute_pipeline(voxel_pipelines.scan),
        pipeline_cache.get_compute_pipeline(voxel_pipelines.scatter),
        pipeline_cache.get_compute_pipeline(voxel_pipelines.trace),
        pipeline_cache.get_compute_pipeline(voxel_pipelines.resolve),
    ) else {
        return;
    };
    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("microvox_restir_pass"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &inputs.restir_radiance.default_view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(LinearRgba::NONE.into()),
                store: StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let span = diagnostics.pass_span(&mut pass, "microvox_restir_pass");
    pass.set_render_pipeline(pipeline);
    pass.set_bind_group(0, &mesh_view.main, &mesh_view.main_offsets);
    pass.set_bind_group(1, &mesh_view.binding_array, &[]);
    pass.set_bind_group(2, &voxel_view.0, &[]);
    pass.set_bind_group(3, &inputs.restir_inputs, &[]);
    pass.draw(0..3, 0..1);
    span.end(&mut pass);
    drop(pass);

    if inputs.queue_only {
        return;
    }
    // Sort the queued rays by direction, trace them in that order and fold
    // the results into the cache.
    let mut compute = render_context
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("microvox_trace_pass"),
            timestamp_writes: None,
        });
    compute.set_bind_group(0, &voxel_view.0, &[]);
    compute.set_bind_group(1, &inputs.trace_inputs, &[]);
    compute.set_pipeline(scan);
    compute.dispatch_workgroups(1, 1, 1);
    compute.set_pipeline(scatter);
    compute.dispatch_workgroups(inputs.max_rays.div_ceil(64), 1, 1);
    // Every workgroup past the queued rays exits at once.
    compute.set_pipeline(trace);
    compute.dispatch_workgroups(inputs.max_rays.div_ceil(64), 1, 1);
    compute.set_pipeline(resolve);
    compute.dispatch_workgroups(inputs.sample_count.div_ceil(64), 1, 1);
}

/// Shades every pixel the G-buffer passes wrote into the view's colour target.
fn draw_voxel_lighting(
    view: ViewQuery<VoxelViewQuery, Without<VoxelLightingView>>,
    mut render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
) {
    let (camera, target, _, mesh_view, voxel_view, pipelines, inputs, resolution_override) =
        view.into_inner();
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipelines.lighting) else {
        return;
    };
    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("microvox_lighting_pass"),
        color_attachments: &[Some(target.get_color_attachment())],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let span = diagnostics.pass_span(&mut pass, "microvox_lighting_pass");
    pass.set_render_pipeline(pipeline);
    pass.set_bind_group(0, &mesh_view.main, &mesh_view.main_offsets);
    pass.set_bind_group(1, &mesh_view.binding_array, &[]);
    pass.set_bind_group(2, &voxel_view.0, &[]);
    pass.set_bind_group(3, &inputs.lighting_inputs, &[]);
    if let Some(viewport) =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override)
    {
        pass.set_camera_viewport(&viewport);
    }
    pass.draw(0..3, 0..1);
    span.end(&mut pass);
}

/// Draws the glass faces over the lit image: each pane filters what is
/// behind it (read from a copy of the image taken here, where its
/// refraction lands) and adds its reflection. The faces are drawn twice:
/// their reflections at half resolution, then their colour, depth tested
/// and written against a copy of the opaque depth, so where panes overlap
/// (a bottle behind a shopfront window) the nearest one is what shows,
/// whatever the draw order. Bricks drawn at a mip level (far away) are
/// left to the opaque passes, which fold glass in as solid there.
fn draw_voxel_glass(
    view: ViewQuery<VoxelViewQuery, Without<VoxelLightingView>>,
    mut render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    scene: Res<VoxelGpuScene>,
    objects: Res<objects::ObjectScene>,
) {
    let (camera, target, depth, mesh_view, voxel_view, pipelines, inputs, resolution_override) =
        view.into_inner();
    let Some(glass) = &inputs.glass else {
        return;
    };
    let Some(glass_pipelines) = pipelines.glass else {
        return;
    };
    let Some(pipeline) = pipeline_cache.get_render_pipeline(glass_pipelines.colour) else {
        return;
    };
    // The reflection pass, once its pipeline is ready; until then the
    // colour pass reads the cleared texture and falls back to the sky.
    let reflect = match (&glass.reflection, glass_pipelines.reflect) {
        (Some((texture, reflect_depth, bind_group)), Some(id)) => pipeline_cache
            .get_render_pipeline(id)
            .map(|pipeline| (texture, reflect_depth, bind_group, pipeline)),
        _ => None,
    };
    let viewport =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override);
    // The panes read the lit image they are drawn over, and write their
    // depth over the opaque depth without touching it, so both are copied
    // first (blits, not render passes; whole textures, so the copies are
    // never lazily cleared).
    let encoder = render_context.command_encoder();
    encoder.copy_texture_to_texture(
        target.main_texture().as_image_copy(),
        glass.behind.texture.as_image_copy(),
        target.main_texture().size(),
    );
    encoder.copy_texture_to_texture(
        depth.attachment.texture.texture.as_image_copy(),
        glass.depth.texture.as_image_copy(),
        glass.depth.texture.size(),
    );
    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    if let Some((texture, reflect_depth, bind_group, reflect_pipeline)) = reflect {
        // Half resolution: the viewport halves with the target. The clear
        // marks the blocks no pane covers; the depth (zero, the far end)
        // keeps a pane behind one drawn before it from tracing.
        let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("microvox_glass_reflect_pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &texture.default_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(LinearRgba::NONE.into()),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &reflect_depth.default_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(0.0),
                    store: StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let span = diagnostics.pass_span(&mut pass, "microvox_glass_reflect_pass");
        pass.set_render_pipeline(reflect_pipeline);
        pass.set_bind_group(0, &mesh_view.main, &mesh_view.main_offsets);
        pass.set_bind_group(1, &mesh_view.binding_array, &[]);
        pass.set_bind_group(2, &voxel_view.0, &[]);
        pass.set_bind_group(3, bind_group, &[]);
        if let Some(viewport) = &viewport {
            pass.set_camera_viewport(&Viewport {
                physical_position: viewport.physical_position / 2,
                physical_size: (viewport.physical_size + 1) / 2,
                depth: viewport.depth.clone(),
            });
        }
        pass.draw_mesh_tasks(scene.chunk_count, 1, 1);
        span.end(&mut pass);
    }
    let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("microvox_glass_pass"),
        color_attachments: &[Some(target.get_color_attachment())],
        // The copy of the opaque depth, tested and written; the opaque
        // depth itself is bound in the shader, for what lies behind each
        // pane. Nothing reads the copy after the pass.
        depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
            view: &glass.depth.default_view,
            depth_ops: Some(Operations {
                load: LoadOp::Load,
                store: StoreOp::Discard,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let span = diagnostics.pass_span(&mut pass, "microvox_glass_pass");
    pass.set_render_pipeline(pipeline);
    pass.set_bind_group(0, &mesh_view.main, &mesh_view.main_offsets);
    pass.set_bind_group(1, &mesh_view.binding_array, &[]);
    pass.set_bind_group(2, &voxel_view.0, &[]);
    pass.set_bind_group(3, &glass.bind_group, &[]);
    if let Some(viewport) = &viewport {
        pass.set_camera_viewport(viewport);
    }
    pass.draw_mesh_tasks(scene.chunk_count, 1, 1);
    if let Some(object_pipeline) = pipeline_cache.get_render_pipeline(glass_pipelines.objects) {
        pass.set_render_pipeline(object_pipeline);
        objects::draw(&mut pass, &objects, true);
    }

    span.end(&mut pass);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "physics")]
    #[test]
    #[ignore = "requires assets/scenes/bistro.vox; run explicitly after scenes:voxelize"]
    fn bistro_carve_updates_render_and_collision_locally() {
        use crate::physics::{
            StructuralSupport, VoxelCollider, VoxelPhysics, VoxelPhysicsPlugin, box3d, to_box3d,
        };
        use bevy::asset::AssetApp;
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/scenes/bistro.vox"
        );
        let model = VoxModel::from_dot_vox(&dot_vox::load(path).unwrap()).unwrap();
        let before = update_chunked(None, &model, IVec3::ZERO, true);
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
            .init_asset::<VoxModel>()
            .insert_resource(VoxelWorld::default())
            .add_plugins(VoxelPhysicsPlugin);
        let handle = app
            .world_mut()
            .resource_mut::<Assets<VoxModel>>()
            .add(model);
        app.world_mut().spawn((
            VoxelVolume::new(handle.clone()),
            VoxelCollider,
            StructuralSupport::after_damage(32_768),
        ));
        app.update();
        let eye = Vec3::new(82.0, 6.715, 88.0);
        let direction = Vec3::NEG_X;
        let hit =
            crate::edit::raycast(app.world_mut(), eye, direction, 30.0).expect("bistro facade");
        let ray_start = hit.position - direction * 0.8;
        let ray_delta = direction * 1.6;
        assert!(
            app.world()
                .non_send::<VoxelPhysics>()
                .world()
                .cast_ray_closest(
                    to_box3d(ray_start),
                    to_box3d(ray_delta),
                    box3d::QueryFilter::default()
                )
                .is_some()
        );
        let started = std::time::Instant::now();
        let (_, removed) = crate::edit::carve_ray(app.world_mut(), eye, direction, 30.0, 1.5);
        assert!(removed > 0);
        app.update();
        let model = app
            .world()
            .resource::<Assets<VoxModel>>()
            .get(&handle)
            .unwrap();
        let after = update_chunked(Some(&before), model, IVec3::ZERO, true);
        let kept = after
            .chunks
            .iter()
            .filter(|c| before.chunks.iter().any(|old| Arc::ptr_eq(c, old)))
            .count();
        let rebuilt = after.chunks.len() - kept;
        assert!(
            rebuilt > 0 && rebuilt < before.chunks.len() / 4,
            "rebuilt {rebuilt} of {} chunks",
            before.chunks.len()
        );
        assert_eq!(
            after.chunks,
            update_chunked(None, model, IVec3::ZERO, true).chunks
        );
        assert!(
            app.world()
                .non_send::<VoxelPhysics>()
                .world()
                .cast_ray_closest(
                    to_box3d(ray_start),
                    to_box3d(ray_delta),
                    box3d::QueryFilter::default()
                )
                .is_none()
        );
        assert!(crate::edit::raycast(app.world_mut(), ray_start, direction, 1.6).is_none());
        eprintln!(
            "Bistro carve at {:?}: removed {removed} voxels, rebuilt {rebuilt} render chunks, preserved {kept}; edit/check {:.2}s",
            hit.position,
            started.elapsed().as_secs_f32()
        );
    }

    #[test]
    fn incremental_edits_match_full_chunks_and_keep_unchanged_gpu_keys() {
        for offset in [IVec3::ZERO, IVec3::new(7, 3, 1)] {
            let mut model =
                VoxModel::from_dense(UVec3::new(96, 8, 8), &vec![1; 96 * 8 * 8], vec![]);
            let before = update_chunked(None, &model, offset, true);
            assert!(Arc::ptr_eq(
                &before,
                &update_chunked(Some(&before), &model, offset, true)
            ));
            model.carve_sphere(Vec3::new(32.0, 4.0, 4.0), 3.0);
            let after = update_chunked(Some(&before), &model, offset, true);
            let full = update_chunked(None, &model, offset, true);
            assert_eq!(after.chunks, full.chunks);
            let far = before.chunks.iter().find(|c| c.coord.x == 2).unwrap();
            let preserved = after.chunks.iter().find(|c| c.coord == far.coord).unwrap();
            assert!(Arc::ptr_eq(far, preserved), "unmodified chunk was rebuilt");
            // Remove an entire block; its old geometry and neighbour padding must disappear.
            model.carve_sphere(Vec3::new(48.0, 4.0, 4.0), 18.0);
            let removed = update_chunked(Some(&after), &model, offset, true);
            assert_eq!(
                removed.chunks,
                update_chunked(None, &model, offset, true).chunks
            );
        }
    }

    #[test]
    fn faces_pack_as_sixteen_bit_direction_pairs() {
        let mut faces = [[0u16; 6]; BRICKS_PER_CHUNK];
        faces[0] = [1, 2, 3, 4, 5, 6];
        faces[63] = [0, 0, 0, 0, 0, 65535];
        let packed = pack_faces(&faces);
        assert_eq!(&packed[..3], &[1 | (2 << 16), 3 | (4 << 16), 5 | (6 << 16)]);
        assert!(packed[3..3 * 63].iter().all(|w| *w == 0));
        assert_eq!(&packed[3 * 63..], &[0, 0, 65535 << 16]);
    }

    #[test]
    fn chunk_meta_matches_the_shader_layout() {
        // Offsets the WESL `ChunkMeta` copies rely on.
        assert_eq!(std::mem::offset_of!(ChunkMetaGpu, glass_start), 44);
        assert_eq!(std::mem::offset_of!(ChunkMetaGpu, brick_faces), 48);
        assert_eq!(
            std::mem::offset_of!(ChunkMetaGpu, glass_brick_faces),
            48 + 576 * 4
        );
        assert_eq!(size_of::<ChunkMetaGpu>(), 3120);
    }
}
