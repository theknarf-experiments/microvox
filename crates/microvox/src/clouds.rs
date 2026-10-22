//! Volumetric clouds: a raymarched cloud layer over Bevy's atmosphere.
//!
//! The layer is a shell between [`VoxelClouds::bottom`] and
//! [`VoxelClouds::top`] above the planet the atmosphere describes. Its
//! density is built from three tiling noise textures baked once on the GPU
//! (Nubis style): a weather map for coverage, cloud type and density over
//! tens of kilometres, a base shape volume and a small detail volume that
//! erodes the edges. Everything drifts with [`VoxelClouds::wind`].
//!
//! Each camera view marches the layer in one compute dispatch at a fraction
//! of its resolution ([`VoxelClouds::scale`]), only where some pixel of a
//! texel's block shows the sky, so views full of voxels cost almost
//! nothing. A sample is lit by the sun through a short cone of optical depth
//! taps, with the sun's colour at the sample read from the atmosphere's
//! transmittance LUT (so undersides glow pink after the ground's sun has set,
//! and nothing is lit at night), plus a sky ambient read from the sky-view
//! LUT. The result is fogged with the atmosphere's aerial perspective and
//! fades into the sky Bevy already drew beyond the aerial-view LUT's range.
//!
//! The first camera view also maps the clouds' shadow over the ground
//! around it each frame, in compute ahead of the voxel lighting: the sun's
//! transmittance through the layer and the cloud cover overhead, which the
//! lighting, trace and glass shaders apply to the sun and the sky as they
//! read them (never to what the light cache keeps, so a drifting shadow
//! leaves no trail in it). The same pass marches a small panorama of the
//! clouds over the camera, which the glass panes mirror where they reflect
//! the sky.
//!
//! One fullscreen pass then composites the march over the sky pixels after
//! Bevy's sky pass, upsampling with a bilinear filter that skips texels the
//! sky gate left unmarched, so cloud colour never bleeds onto voxel edges.
//! Every march texel is written each frame (unmarched ones flagged), so the
//! march texture is never cleared and adds no render pass of its own. Each
//! texel's step offset changes every frame, and a resolve dispatch after
//! the march blends it into the previous frames' result, reprojected by the
//! cloud's depth and clipped to the new march's neighbourhood: one march is
//! grainy, so without the history the clouds boil, which reads as jitter
//! when flying through them.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use bevy::asset::{embedded_asset, load_embedded_asset};
use bevy::camera::{MainPassResolutionOverride, Viewport};
use bevy::core_pipeline::FullscreenShader;
use bevy::pbr::resources::{AtmosphereSampler, AtmosphereTextures, GpuAtmosphere};
use bevy::pbr::{ExtractedDirectionalLight, GpuAtmosphereSettings};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::render_resource::{
    AddressMode, BindGroup, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
    BlendComponent, BlendFactor, BlendOperation, BlendState, BufferInitDescriptor, BufferUsages,
    CachedComputePipelineId, CachedRenderPipelineId, ColorTargetState, ColorWrites, ComputePass,
    ComputePassDescriptor, ComputePipelineDescriptor, Extent3d, FilterMode, FragmentState,
    PipelineCache, RenderPassDescriptor, RenderPipelineDescriptor, Sampler, SamplerBindingType,
    SamplerDescriptor, ShaderStages, ShaderType, StorageTextureAccess, TexelCopyBufferLayout,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor,
    binding_types::{
        sampler, texture_2d, texture_3d, texture_depth_2d, texture_storage_2d, texture_storage_3d,
        uniform_buffer, uniform_buffer_sized,
    },
    encase,
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery};
use bevy::render::texture::{CachedTexture, TextureCache};
use bevy::render::view::{
    ExtractedView, ViewDepthStencilTexture, ViewTarget, ViewUniform, ViewUniformOffset,
    ViewUniforms,
};
use bevy::render::{Render, RenderApp, RenderStartup, RenderSystems};

use crate::lighting_view::VoxelLightingView;
use crate::render::VoxelLighting;

/// The cloud layer's look and motion. Whether clouds are drawn at all is
/// [`VoxelLighting::clouds`].
#[derive(Resource, ExtractResource, Clone, Debug, Reflect)]
#[extract_app(RenderApp)]
#[reflect(Resource)]
pub struct VoxelClouds {
    /// Share of the sky the layer covers, 0 (clear) to 1 (overcast). It
    /// shifts the weather map's coverage seed, so clouds form first where
    /// the seed is high.
    pub coverage: f32,
    /// Extinction per metre at full cloud density; with the densest parts
    /// of a cloud a few hundred metres deep this makes them opaque.
    pub density: f32,
    /// Altitude of the layer's base above the ground, in metres.
    pub bottom: f32,
    /// Altitude of the layer's top above the ground, in metres.
    pub top: f32,
    /// Wind over the ground in metres per second along x and z; the cloud
    /// shapes drift with it and lean downwind with height.
    pub wind: Vec2,
    /// Speed at which the shapes rise through the noise, in metres per
    /// second, so clouds also evolve rather than only drift.
    pub rise: f32,
    /// Distance the noise has moved so far (wind on x and z, rise on y),
    /// accumulated by the app and wrapped to the noise period. Set it (with
    /// a zero wind) to freeze the clouds in a known state.
    pub offset: Vec3,
    /// Pixels per marched texel along each axis: the march runs at
    /// 1/scale² of the view's pixels and is upsampled over the sky.
    pub scale: u32,
}

impl Default for VoxelClouds {
    /// Scattered fair-weather cumulus between 1.5 and 4 km in a light
    /// breeze, marched at a third of the resolution (one ray per 3x3
    /// pixels: at 2560x1440 that kept the clouds within 1 ms on the long
    /// street, where half resolution took up to 1.6 ms).
    fn default() -> Self {
        Self {
            coverage: 0.45,
            density: 0.04,
            bottom: 1500.0,
            top: 4000.0,
            wind: Vec2::new(12.0, 4.0),
            rise: 0.5,
            offset: Vec3::ZERO,
            scale: 3,
        }
    }
}

/// Distance after which the drifting noise repeats, in metres, so wrapping
/// the offset by it is seamless: the weather map moves at 0.3 of the offset
/// and the detail at 1.6, so this is ten weather tiles (40960 m), which
/// makes the weather's three and the detail's 2048 (320 m) whole tiles, as
/// well as 80 of the shape's (5120 m). At this size an f32 offset still
/// resolves 3 cm.
pub const CLOUD_PERIOD: f32 = 409600.0;

/// Moves the noise with the wind. Uses the virtual clock, so a paused or
/// replayed app moves the clouds deterministically.
fn advance_clouds(time: Res<Time>, mut clouds: ResMut<VoxelClouds>) {
    let step = Vec3::new(clouds.wind.x, clouds.rise, clouds.wind.y) * time.delta_secs();
    if step == Vec3::ZERO {
        return;
    }
    let offset = clouds.offset + step;
    clouds.offset = Vec3::new(
        offset.x.rem_euclid(CLOUD_PERIOD),
        offset.y.rem_euclid(CLOUD_PERIOD),
        offset.z.rem_euclid(CLOUD_PERIOD),
    );
}

pub(crate) struct CloudPlugin;

impl Plugin for CloudPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/voxel_clouds.wesl");
        embedded_asset!(app, "shaders/voxel_cloud_composite.wesl");

        app.init_resource::<VoxelClouds>()
            .register_type::<VoxelClouds>()
            .add_plugins(ExtractResourcePlugin::<VoxelClouds>::default())
            .add_systems(Update, advance_clouds);

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_systems(RenderStartup, init_cloud_pipelines)
            .add_systems(
                Render,
                prepare_cloud_inputs.in_set(RenderSystems::PrepareBindGroups),
            );
    }
}

// --- GPU side --------------------------------------------------------------

/// Matches `CloudParams` in voxel_clouds.wesl.
#[derive(ShaderType)]
struct CloudParams {
    offset: Vec3,
    coverage: f32,
    /// Unit direction towards the sun, in world space.
    sun_dir: Vec3,
    density: f32,
    /// The sun's colour times its illuminance, above the atmosphere.
    sun_illuminance: Vec3,
    bottom: f32,
    top: f32,
    inner_radius: f32,
    outer_radius: f32,
    frame: u32,
    world_to_atmosphere: Mat4,
    ground_albedo: Vec3,
    scale: u32,
    transmittance_lut_size: UVec2,
    sky_view_lut_size: UVec2,
    aerial_view_lut_size: UVec3,
    aerial_view_lut_max_distance: f32,
    viewport_size: UVec2,
    /// Unit wind direction on xz (zero in still air), for the downwind lean.
    wind_dir: Vec2,
    /// World position of the view's camera, the shadow map's centre.
    camera: Vec3,
    /// 1 when the resolve's history holds the previous frame's clouds.
    history: u32,
    /// The previous frame's view, to reproject the history with.
    previous_clip_from_world: Mat4,
}

/// Edge lengths of the baked noise textures, in texels.
const SHAPE_SIZE: u32 = 128;
const DETAIL_SIZE: u32 = 32;
const WEATHER_SIZE: u32 = 512;
/// The cloud shadow map's edge in texels; it spans `SHADOW_EXTENT` (in
/// voxel_clouds.wesl and its readers) metres of ground.
const SHADOW_SIZE: u32 = 512;
/// Frames the shadow pass takes to refresh the whole map: one texel of
/// every 2x2 block each frame.
const SHADOW_PHASES: u32 = 4;
/// The panorama's size: azimuth by the height of the direction (dir.y),
/// over the upper hemisphere.
const PANORAMA_SIZE: UVec2 = UVec2::new(256, 64);
/// The march output: cloud radiance (pre-exposed) and transmittance, or a
/// negative alpha where the sky gate skipped the texel. The panorama holds
/// the same, not exposed.
const MARCH_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
/// The distance to the cloud each march texel shows, for the reprojection.
const MARCH_DEPTH_FORMAT: TextureFormat = TextureFormat::R32Float;

/// The noise the cloud density is built from. Baked once by the first
/// cloud pass that runs, then only sampled.
#[derive(Resource)]
pub(crate) struct CloudTextures {
    shape: TextureView,
    detail: TextureView,
    weather: TextureView,
    /// The cloud shadow map (R sun transmittance, G overhead cover), wrapped
    /// around the camera; read with `shadow_sampler`. Starts out cloudless.
    pub(crate) shadow: TextureView,
    /// Repeating bilinear sampler for the shadow map.
    pub(crate) shadow_sampler: Sampler,
    /// The clouds over the camera for the glass reflections (rgb radiance
    /// in front of the sky, not exposed; a the sky's share), refreshed with
    /// the shadow map; read with `panorama_sampler`. Starts out cloudless.
    pub(crate) panorama: TextureView,
    /// Bilinear sampler for the panorama, repeating around the azimuth.
    pub(crate) panorama_sampler: Sampler,
    /// The bake's storage views of the three textures; created with the
    /// first view's inputs, since the layout comes from the pipeline cache.
    bake_bind_group: Option<BindGroup>,
    /// Set once the bake dispatches have been recorded.
    baked: AtomicBool,
    /// Shadow dispatches recorded since the clouds were last switched on:
    /// until the map has been refreshed whole (`SHADOW_PHASES` of them) it
    /// holds no clouds or stale ones, and readers are told to skip it.
    shadow_frames: AtomicU32,
}

impl CloudTextures {
    /// Whether the shadow map holds clouds the readers should apply.
    pub(crate) fn shadow_ready(&self) -> bool {
        self.shadow_frames.load(Ordering::Relaxed) >= SHADOW_PHASES
    }
}

#[derive(Resource)]
pub(crate) struct CloudPipelines {
    /// The march's inputs and output (compute, group 0).
    march_layout: BindGroupLayoutDescriptor,
    /// Storage views of the noise textures, written by the bake.
    bake_layout: BindGroupLayoutDescriptor,
    /// The march texture and the view's depth, read by the composite.
    composite_layout: BindGroupLayoutDescriptor,
    /// The parameters, the noise, the atmosphere LUTs and the storage views
    /// of the shadow map and the panorama.
    shadow_layout: BindGroupLayoutDescriptor,
    /// The march, its depth and the history in, the resolved clouds out.
    resolve_layout: BindGroupLayoutDescriptor,
    march: CachedComputePipelineId,
    resolve: CachedComputePipelineId,
    shadow: CachedComputePipelineId,
    panorama: CachedComputePipelineId,
    bake_shape: CachedComputePipelineId,
    bake_detail: CachedComputePipelineId,
    bake_weather: CachedComputePipelineId,
    composite_shader: Handle<Shader>,
    /// Composite pipelines by colour target format.
    composite: HashMap<TextureFormat, CachedRenderPipelineId>,
    /// Repeating trilinear sampler for the noise.
    noise_sampler: Sampler,
    /// Times the march is dispatched per view, from the
    /// `MICROVOX_CLOUD_REPEAT` environment variable (default 1): a debug
    /// knob that lifts the march's cost above the frame time's noise when
    /// measuring it (each extra dispatch rewrites the same texels).
    march_repeat: u32,
}

fn init_cloud_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    pipeline_cache: Res<PipelineCache>,
) {
    // Binding numbers match the declarations in voxel_clouds.wesl; the
    // bake's storage views live at 20 and up so they never share a number
    // with the march's sampled views of the same textures.
    let march_layout = BindGroupLayoutDescriptor::new(
        "microvox_cloud_march_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (0, uniform_buffer::<ViewUniform>(true)),
                (1, uniform_buffer_sized(false, None)),
                (2, texture_2d(TextureSampleType::Float { filterable: true })),
                (3, texture_3d(TextureSampleType::Float { filterable: true })),
                (4, texture_2d(TextureSampleType::Float { filterable: true })),
                (5, sampler(SamplerBindingType::Filtering)),
                (6, texture_depth_2d()),
                (7, texture_3d(TextureSampleType::Float { filterable: true })),
                (8, texture_3d(TextureSampleType::Float { filterable: true })),
                (9, texture_2d(TextureSampleType::Float { filterable: true })),
                (10, sampler(SamplerBindingType::Filtering)),
                (
                    11,
                    texture_storage_2d(MARCH_FORMAT, StorageTextureAccess::WriteOnly),
                ),
                (
                    12,
                    texture_storage_2d(MARCH_DEPTH_FORMAT, StorageTextureAccess::WriteOnly),
                ),
            ),
        ),
    );
    let resolve_layout = BindGroupLayoutDescriptor::new(
        "microvox_cloud_resolve_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (0, uniform_buffer::<ViewUniform>(true)),
                (1, uniform_buffer_sized(false, None)),
                (
                    13,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
                (
                    14,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
                (
                    15,
                    texture_2d(TextureSampleType::Float { filterable: false }),
                ),
                (
                    16,
                    texture_storage_2d(MARCH_FORMAT, StorageTextureAccess::WriteOnly),
                ),
            ),
        ),
    );
    let bake_layout = BindGroupLayoutDescriptor::new(
        "microvox_cloud_bake_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (
                    20,
                    texture_storage_3d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                ),
                (
                    21,
                    texture_storage_3d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                ),
                (
                    22,
                    texture_storage_2d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                ),
            ),
        ),
    );
    let shadow_layout = BindGroupLayoutDescriptor::new(
        "microvox_cloud_shadow_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (1, uniform_buffer_sized(false, None)),
                (2, texture_2d(TextureSampleType::Float { filterable: true })),
                (4, texture_2d(TextureSampleType::Float { filterable: true })),
                (5, sampler(SamplerBindingType::Filtering)),
                (7, texture_3d(TextureSampleType::Float { filterable: true })),
                (8, texture_3d(TextureSampleType::Float { filterable: true })),
                (9, texture_2d(TextureSampleType::Float { filterable: true })),
                (10, sampler(SamplerBindingType::Filtering)),
                (
                    23,
                    texture_storage_2d(TextureFormat::Rgba8Unorm, StorageTextureAccess::WriteOnly),
                ),
                (
                    24,
                    texture_storage_2d(MARCH_FORMAT, StorageTextureAccess::WriteOnly),
                ),
            ),
        ),
    );
    let composite_layout = BindGroupLayoutDescriptor::new(
        "microvox_cloud_composite_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_depth_2d(),
            ),
        ),
    );
    let shader: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_clouds.wesl");
    let composite_shader: Handle<Shader> =
        load_embedded_asset!(asset_server.as_ref(), "shaders/voxel_cloud_composite.wesl");
    let compute = |label: &'static str, layout: &BindGroupLayoutDescriptor, entry_point| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(label.into()),
            layout: vec![layout.clone()],
            shader: shader.clone(),
            entry_point: Some(entry_point),
            ..default()
        })
    };
    let march = compute("microvox_cloud_march", &march_layout, "march".into());
    let resolve = compute("microvox_cloud_resolve", &resolve_layout, "resolve".into());
    let shadow = compute("microvox_cloud_shadow", &shadow_layout, "shadow".into());
    let panorama = compute("microvox_cloud_panorama", &shadow_layout, "panorama".into());
    let bake_shape = compute(
        "microvox_cloud_bake_shape",
        &bake_layout,
        "bake_shape".into(),
    );
    let bake_detail = compute(
        "microvox_cloud_bake_detail",
        &bake_layout,
        "bake_detail".into(),
    );
    let bake_weather = compute(
        "microvox_cloud_bake_weather",
        &bake_layout,
        "bake_weather".into(),
    );

    let noise_texture = |label, size: u32, dimension| {
        render_device
            .create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: if dimension == TextureDimension::D3 {
                        size
                    } else {
                        1
                    },
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&TextureViewDescriptor::default())
    };
    // Filled with no clouds (full sun, no cover) so frames before the first
    // shadow dispatch, and a renderer without clouds, read clear skies.
    let shadow_texture = render_device.create_texture(&TextureDescriptor {
        label: Some("microvox_cloud_shadow"),
        size: Extent3d {
            width: SHADOW_SIZE,
            height: SHADOW_SIZE,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::STORAGE_BINDING
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    render_queue.write_texture(
        shadow_texture.as_image_copy(),
        &[255, 0, 255, 255].repeat((SHADOW_SIZE * SHADOW_SIZE) as usize),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(SHADOW_SIZE * 4),
            rows_per_image: None,
        },
        shadow_texture.size(),
    );
    let shadow_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: Some("microvox_cloud_shadow_sampler"),
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::Repeat,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });
    // Cleared to no clouds (nothing in front, the whole sky behind) in the
    // same way, for reflections before the first panorama dispatch.
    let panorama_texture = render_device.create_texture(&TextureDescriptor {
        label: Some("microvox_cloud_panorama"),
        size: Extent3d {
            width: PANORAMA_SIZE.x,
            height: PANORAMA_SIZE.y,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: MARCH_FORMAT,
        usage: TextureUsages::STORAGE_BINDING
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_DST,
        view_formats: &[],
    });
    // Half floats (0, 0, 0, 1), little endian.
    let clear_texel = [0u8, 0, 0, 0, 0, 0, 0x00, 0x3c];
    render_queue.write_texture(
        panorama_texture.as_image_copy(),
        &clear_texel.repeat((PANORAMA_SIZE.x * PANORAMA_SIZE.y) as usize),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(PANORAMA_SIZE.x * 8),
            rows_per_image: None,
        },
        panorama_texture.size(),
    );
    let panorama_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: Some("microvox_cloud_panorama_sampler"),
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });
    commands.insert_resource(CloudTextures {
        shadow: shadow_texture.create_view(&TextureViewDescriptor::default()),
        shadow_sampler,
        panorama: panorama_texture.create_view(&TextureViewDescriptor::default()),
        panorama_sampler,
        shadow_frames: AtomicU32::new(0),
        shape: noise_texture("microvox_cloud_shape", SHAPE_SIZE, TextureDimension::D3),
        detail: noise_texture("microvox_cloud_detail", DETAIL_SIZE, TextureDimension::D3),
        weather: noise_texture("microvox_cloud_weather", WEATHER_SIZE, TextureDimension::D2),
        bake_bind_group: None,
        baked: AtomicBool::new(false),
    });
    let noise_sampler = render_device.create_sampler(&SamplerDescriptor {
        label: Some("microvox_cloud_noise_sampler"),
        address_mode_u: AddressMode::Repeat,
        address_mode_v: AddressMode::Repeat,
        address_mode_w: AddressMode::Repeat,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });
    commands.insert_resource(CloudPipelines {
        march_layout,
        bake_layout,
        composite_layout,
        shadow_layout,
        resolve_layout,
        march,
        resolve,
        shadow,
        panorama,
        bake_shape,
        bake_detail,
        bake_weather,
        composite_shader,
        composite: HashMap::default(),
        noise_sampler,
        march_repeat: std::env::var("MICROVOX_CLOUD_REPEAT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1u32)
            .max(1),
    });
}

/// A view's cloud march target and the bind groups of its passes.
#[derive(Component)]
pub(crate) struct CloudViewInputs {
    /// One texel per `scale`² pixels, written whole by the march.
    march: CachedTexture,
    march_bind_group: BindGroup,
    resolve_bind_group: BindGroup,
    /// Set to `frame` once the resolve is recorded, so the next frame
    /// knows its history is current.
    resolved_frame: Arc<AtomicU32>,
    frame: u32,
    composite_bind_group: BindGroup,
    composite: CachedRenderPipelineId,
    /// The shadow pass's inputs, on the one view that maps the shadow.
    shadow_bind_group: Option<BindGroup>,
}

/// The resolved clouds of a view's last two frames, kept across frames: each
/// frame reads one as its history and writes the other.
#[derive(Component, Clone)]
pub(crate) struct CloudHistory {
    textures: [TextureView; 2],
    size: UVec2,
    /// The texture this frame writes.
    next: usize,
    /// The view the history was resolved for.
    clip_from_world: Mat4,
    /// The frame whose resolve last ran.
    resolved_frame: Arc<AtomicU32>,
}

impl CloudHistory {
    fn new(render_device: &RenderDevice, size: UVec2) -> Self {
        // Storage and sampled only: every texel is written by the resolve
        // before it is read, and a history that was never written is not
        // read (`resolved_frame` starts out of date).
        let texture = || {
            render_device
                .create_texture(&TextureDescriptor {
                    label: Some("microvox_cloud_history"),
                    size: Extent3d {
                        width: size.x,
                        height: size.y,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: MARCH_FORMAT,
                    usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&TextureViewDescriptor::default())
        };
        Self {
            textures: [texture(), texture()],
            size,
            next: 0,
            clip_from_world: Mat4::IDENTITY,
            resolved_frame: Arc::new(AtomicU32::new(0)),
        }
    }
}

type CloudViewQuery = (
    Entity,
    &'static ExtractedView,
    &'static ExtractedCamera,
    &'static ViewTarget,
    &'static ViewDepthStencilTexture,
    Option<&'static AtmosphereTextures>,
    Option<&'static GpuAtmosphere>,
    Option<&'static GpuAtmosphereSettings>,
    Option<&'static CloudHistory>,
);

/// Builds the march target, parameters and bind groups of every camera view
/// that draws clouds: perspective views with an atmosphere, while
/// [`VoxelLighting::clouds`] is on. Other views lose their inputs, which
/// turns their cloud passes off.
#[allow(clippy::too_many_arguments)]
fn prepare_cloud_inputs(
    mut commands: Commands,
    views: Query<CloudViewQuery, (With<Camera3d>, Without<VoxelLightingView>)>,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    mut pipelines: ResMut<CloudPipelines>,
    mut textures: ResMut<CloudTextures>,
    lighting: Res<VoxelLighting>,
    clouds: Res<VoxelClouds>,
    view_uniforms: Res<ViewUniforms>,
    atmosphere_sampler: Option<Res<AtmosphereSampler>>,
    fullscreen: Res<FullscreenShader>,
    suns: Query<&ExtractedDirectionalLight>,
    mut texture_cache: ResMut<TextureCache>,
    mut frame: Local<u32>,
) {
    *frame = frame.wrapping_add(1);
    let view_binding = view_uniforms.uniforms.binding();
    // The first view that draws clouds maps their shadow, for every view.
    let mut shadow_mapped = false;
    for (entity, view, camera, target, depth, atmosphere_textures, atmosphere, settings, history) in
        &views
    {
        let orthographic = view.clip_from_view.w_axis.w == 1.0;
        let (
            true,
            false,
            Some(size),
            Some(atmosphere_textures),
            Some(atmosphere),
            Some(settings),
            Some(view_binding),
            Some(atmosphere_sampler),
        ) = (
            lighting.clouds,
            orthographic,
            camera.physical_target_size,
            atmosphere_textures,
            atmosphere,
            settings,
            view_binding.clone(),
            atmosphere_sampler.as_deref(),
        )
        else {
            commands.entity(entity).remove::<CloudViewInputs>();
            continue;
        };
        if textures.bake_bind_group.is_none() {
            textures.bake_bind_group = Some(render_device.create_bind_group(
                "microvox_cloud_bake",
                &pipeline_cache.get_bind_group_layout(&pipelines.bake_layout),
                &BindGroupEntries::with_indices((
                    (20, &textures.shape),
                    (21, &textures.detail),
                    (22, &textures.weather),
                )),
            ));
        }
        let format = target.main_texture_format();
        let composite_layout = pipelines.composite_layout.clone();
        let composite_shader = pipelines.composite_shader.clone();
        let composite = *pipelines.composite.entry(format).or_insert_with(|| {
            pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
                label: Some("microvox_cloud_composite_pipeline".into()),
                layout: vec![composite_layout],
                vertex: fullscreen.to_vertex_state(),
                fragment: Some(FragmentState {
                    shader: composite_shader,
                    entry_point: Some("fragment".into()),
                    // cloud + sky * transmittance: the sky (and the sun
                    // disk) dims behind a cloud; the target's alpha stays.
                    targets: vec![Some(ColorTargetState {
                        format,
                        blend: Some(BlendState {
                            color: BlendComponent {
                                src_factor: BlendFactor::One,
                                dst_factor: BlendFactor::SrcAlpha,
                                operation: BlendOperation::Add,
                            },
                            alpha: BlendComponent {
                                src_factor: BlendFactor::Zero,
                                dst_factor: BlendFactor::One,
                                operation: BlendOperation::Add,
                            },
                        }),
                        write_mask: ColorWrites::ALL,
                    })],
                    ..default()
                }),
                ..default()
            })
        });

        let scale = clouds.scale.max(1);
        let march_size = (size + scale - 1) / scale;
        // Storage only, never a render attachment: the march writes every
        // texel, so wgpu has nothing to clear lazily with a render pass.
        let march = texture_cache.get(
            &render_device,
            TextureDescriptor {
                label: Some("microvox_cloud_march"),
                size: Extent3d {
                    width: march_size.x,
                    height: march_size.y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: MARCH_FORMAT,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let march_depth = texture_cache.get(
            &render_device,
            TextureDescriptor {
                label: Some("microvox_cloud_march_depth"),
                size: Extent3d {
                    width: march_size.x,
                    height: march_size.y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: MARCH_DEPTH_FORMAT,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );
        let mut history = match history {
            Some(history) if history.size == march_size => history.clone(),
            _ => CloudHistory::new(&render_device, march_size),
        };
        // Only last frame's resolve is a history: a gap (clouds switched
        // off, pipelines compiling) would reproject stale clouds.
        let history_current =
            history.resolved_frame.load(Ordering::Relaxed) == frame.wrapping_sub(1);
        let clip_from_world = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        let (sun_dir, sun_illuminance) =
            suns.iter()
                .next()
                .map_or((Vec3::Y, Vec3::ZERO), |sun: &ExtractedDirectionalLight| {
                    let color = sun.color;
                    (
                        sun.transform.back().as_vec3(),
                        Vec3::new(color.red, color.green, color.blue) * sun.illuminance,
                    )
                });
        let params = CloudParams {
            offset: clouds.offset,
            coverage: clouds.coverage.clamp(0.0, 1.0),
            sun_dir,
            density: clouds.density.max(0.0),
            sun_illuminance,
            bottom: clouds.bottom,
            top: clouds.top.max(clouds.bottom + 1.0),
            inner_radius: atmosphere.inner_radius,
            outer_radius: atmosphere.outer_radius,
            frame: *frame,
            world_to_atmosphere: atmosphere.world_to_atmosphere,
            ground_albedo: atmosphere.ground_albedo,
            scale,
            transmittance_lut_size: settings.transmittance_lut_size,
            sky_view_lut_size: settings.sky_view_lut_size,
            aerial_view_lut_size: settings.aerial_view_lut_size,
            aerial_view_lut_max_distance: settings.aerial_view_lut_max_distance,
            viewport_size: size,
            wind_dir: clouds.wind.normalize_or_zero(),
            camera: view.world_from_view.translation(),
            history: history_current as u32,
            previous_clip_from_world: history.clip_from_world,
        };
        let mut bytes = encase::UniformBuffer::new(Vec::<u8>::new());
        bytes
            .write(&params)
            .expect("cloud parameters fit a uniform");
        let params_buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("microvox_cloud_params"),
            contents: bytes.as_ref(),
            usage: BufferUsages::UNIFORM,
        });
        let depth_view = &depth.attachment.texture.default_view;
        let march_bind_group = render_device.create_bind_group(
            "microvox_cloud_march",
            &pipeline_cache.get_bind_group_layout(&pipelines.march_layout),
            &BindGroupEntries::with_indices((
                (0, view_binding.clone()),
                (1, params_buffer.as_entire_binding()),
                (2, &atmosphere_textures.transmittance_lut.default_view),
                (3, &atmosphere_textures.aerial_view_lut.default_view),
                (4, &atmosphere_textures.sky_view_lut.default_view),
                (5, &**atmosphere_sampler),
                (6, depth_view),
                (7, &textures.shape),
                (8, &textures.detail),
                (9, &textures.weather),
                (10, &pipelines.noise_sampler),
                (11, &march.default_view),
                (12, &march_depth.default_view),
            )),
        );
        let resolved = &history.textures[history.next];
        let resolve_bind_group = render_device.create_bind_group(
            "microvox_cloud_resolve",
            &pipeline_cache.get_bind_group_layout(&pipelines.resolve_layout),
            &BindGroupEntries::with_indices((
                (0, view_binding),
                (1, params_buffer.as_entire_binding()),
                (13, &march.default_view),
                (14, &march_depth.default_view),
                (15, &history.textures[1 - history.next]),
                (16, resolved),
            )),
        );
        let composite_bind_group = render_device.create_bind_group(
            "microvox_cloud_composite",
            &pipeline_cache.get_bind_group_layout(&pipelines.composite_layout),
            &BindGroupEntries::sequential((resolved, depth_view)),
        );
        let shadow_bind_group = (!shadow_mapped).then(|| {
            render_device.create_bind_group(
                "microvox_cloud_shadow",
                &pipeline_cache.get_bind_group_layout(&pipelines.shadow_layout),
                &BindGroupEntries::with_indices((
                    (1, params_buffer.as_entire_binding()),
                    (2, &atmosphere_textures.transmittance_lut.default_view),
                    (4, &atmosphere_textures.sky_view_lut.default_view),
                    (5, &**atmosphere_sampler),
                    (7, &textures.shape),
                    (8, &textures.detail),
                    (9, &textures.weather),
                    (10, &pipelines.noise_sampler),
                    (23, &textures.shadow),
                    (24, &textures.panorama),
                )),
            )
        });
        shadow_mapped = true;
        let resolved_frame = history.resolved_frame.clone();
        history.next = 1 - history.next;
        history.clip_from_world = clip_from_world;
        commands.entity(entity).insert((
            CloudViewInputs {
                march,
                march_bind_group,
                resolve_bind_group,
                resolved_frame,
                frame: *frame,
                composite_bind_group,
                composite,
                shadow_bind_group,
            },
            history,
        ));
    }
    // With no view mapping the shadow (the clouds switched off, or the
    // camera lost its atmosphere) the map goes stale: readers skip it until
    // it has been refreshed whole again.
    if !shadow_mapped {
        textures.shadow_frames.store(0, Ordering::Relaxed);
    }
}

/// What the cloud passes read from a camera view.
type CloudDrawQuery = (
    &'static ExtractedCamera,
    &'static ViewTarget,
    &'static ViewUniformOffset,
    &'static CloudViewInputs,
    Option<&'static MainPassResolutionOverride>,
);

/// Records the noise bake into `compute` unless it already ran; false
/// while its pipelines are still compiling (nothing to sample yet).
fn bake_noise(
    compute: &mut ComputePass,
    pipeline_cache: &PipelineCache,
    pipelines: &CloudPipelines,
    textures: &CloudTextures,
) -> bool {
    if textures.baked.load(Ordering::Relaxed) {
        return true;
    }
    let (Some(shape), Some(detail), Some(weather), Some(bind_group)) = (
        pipeline_cache.get_compute_pipeline(pipelines.bake_shape),
        pipeline_cache.get_compute_pipeline(pipelines.bake_detail),
        pipeline_cache.get_compute_pipeline(pipelines.bake_weather),
        &textures.bake_bind_group,
    ) else {
        return false;
    };
    compute.set_bind_group(0, bind_group, &[]);
    compute.set_pipeline(shape);
    compute.dispatch_workgroups(SHAPE_SIZE / 4, SHAPE_SIZE / 4, SHAPE_SIZE / 4);
    compute.set_pipeline(detail);
    compute.dispatch_workgroups(DETAIL_SIZE / 4, DETAIL_SIZE / 4, DETAIL_SIZE / 4);
    compute.set_pipeline(weather);
    compute.dispatch_workgroups(WEATHER_SIZE / 8, WEATHER_SIZE / 8, 1);
    textures.baked.store(true, Ordering::Relaxed);
    true
}

/// Maps the clouds' shadow over the ground around the camera and marches
/// the glass reflections' panorama (baking the noise first, once), on the
/// one view that carries the shadow inputs. Compute only: it touches
/// neither the colour nor the depth target.
pub(crate) fn draw_voxel_cloud_shadow(
    view: ViewQuery<&CloudViewInputs, Without<VoxelLightingView>>,
    mut render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    pipelines: Res<CloudPipelines>,
    textures: Res<CloudTextures>,
) {
    let inputs = view.into_inner();
    let (Some(bind_group), Some(shadow)) = (
        &inputs.shadow_bind_group,
        pipeline_cache.get_compute_pipeline(pipelines.shadow),
    ) else {
        return;
    };
    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let mut compute = render_context
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("microvox_cloud_shadow_pass"),
            timestamp_writes: None,
        });
    let span = diagnostics.pass_span(&mut compute, "microvox_cloud_shadow_pass");
    if bake_noise(&mut compute, &pipeline_cache, &pipelines, &textures) {
        compute.set_pipeline(shadow);
        compute.set_bind_group(0, bind_group, &[]);
        // One texel of each 2x2 block per frame.
        compute.dispatch_workgroups(SHADOW_SIZE / 16, SHADOW_SIZE / 16, 1);
        if !textures.shadow_ready() {
            textures.shadow_frames.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(panorama) = pipeline_cache.get_compute_pipeline(pipelines.panorama) {
            compute.set_pipeline(panorama);
            compute.dispatch_workgroups(PANORAMA_SIZE.x / 8, PANORAMA_SIZE.y / 8, 1);
        }
    }
    span.end(&mut compute);
}

/// Marches the cloud layer at low resolution (baking the noise first, once),
/// blends it into the view's history and composites the result over the
/// sky pixels of the view's colour target.
pub(crate) fn draw_voxel_clouds(
    view: ViewQuery<CloudDrawQuery, Without<VoxelLightingView>>,
    mut render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    pipelines: Res<CloudPipelines>,
    textures: Res<CloudTextures>,
) {
    let (camera, target, view_offset, inputs, resolution_override) = view.into_inner();
    let (Some(march), Some(resolve), Some(composite)) = (
        pipeline_cache.get_compute_pipeline(pipelines.march),
        pipeline_cache.get_compute_pipeline(pipelines.resolve),
        pipeline_cache.get_render_pipeline(inputs.composite),
    ) else {
        return;
    };
    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let size = inputs.march.texture.size();
    let marched = {
        let mut compute =
            render_context
                .command_encoder()
                .begin_compute_pass(&ComputePassDescriptor {
                    label: Some("microvox_cloud_pass"),
                    timestamp_writes: None,
                });
        let span = diagnostics.pass_span(&mut compute, "microvox_cloud_pass");
        // Nothing to march through until the noise exists.
        let baked = bake_noise(&mut compute, &pipeline_cache, &pipelines, &textures);
        if baked {
            compute.set_pipeline(march);
            compute.set_bind_group(0, &inputs.march_bind_group, &[view_offset.offset]);
            for _ in 0..pipelines.march_repeat {
                compute.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
            }
            compute.set_pipeline(resolve);
            compute.set_bind_group(0, &inputs.resolve_bind_group, &[view_offset.offset]);
            compute.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
            inputs.resolved_frame.store(inputs.frame, Ordering::Relaxed);
        }
        span.end(&mut compute);
        baked
    };
    if !marched {
        return;
    }
    let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("microvox_cloud_composite"),
        color_attachments: &[Some(target.get_color_attachment())],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let span = diagnostics.pass_span(&mut pass, "microvox_cloud_composite");
    pass.set_render_pipeline(composite);
    pass.set_bind_group(0, &inputs.composite_bind_group, &[]);
    if let Some(viewport) =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override)
    {
        pass.set_camera_viewport(&viewport);
    }
    pass.draw(0..3, 0..1);
    span.end(&mut pass);
}
