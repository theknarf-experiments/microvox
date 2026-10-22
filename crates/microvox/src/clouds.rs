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
//! One fullscreen pass then composites the march over the sky pixels after
//! Bevy's sky pass, upsampling with a bilinear filter that skips texels the
//! sky gate left unmarched, so cloud colour never bleeds onto voxel edges.
//! Every march texel is written each frame (unmarched ones flagged), so the
//! march texture is never cleared and adds no render pass of its own. The
//! march jitter is fresh every frame with no history, like the rest of the
//! renderer's sampling.

use std::sync::atomic::{AtomicBool, Ordering};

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
    CachedComputePipelineId, CachedRenderPipelineId, ColorTargetState, ColorWrites,
    ComputePassDescriptor, ComputePipelineDescriptor, Extent3d, FilterMode, FragmentState,
    PipelineCache, RenderPassDescriptor, RenderPipelineDescriptor, Sampler, SamplerBindingType,
    SamplerDescriptor, ShaderStages, ShaderType, StorageTextureAccess, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureView,
    TextureViewDescriptor,
    binding_types::{
        sampler, texture_2d, texture_3d, texture_depth_2d, texture_storage_2d, texture_storage_3d,
        uniform_buffer, uniform_buffer_sized,
    },
    encase,
};
use bevy::render::renderer::{RenderContext, RenderDevice, ViewQuery};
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
    /// breeze, marched at half resolution.
    fn default() -> Self {
        Self {
            coverage: 0.45,
            density: 0.04,
            bottom: 1500.0,
            top: 4000.0,
            wind: Vec2::new(12.0, 4.0),
            rise: 0.5,
            offset: Vec3::ZERO,
            scale: 2,
        }
    }
}

/// World size after which every noise texture repeats, in metres: the
/// weather map's tile, a whole multiple of the shape (5120 m) and detail
/// (320 m) tiles, so wrapping the offset by it is seamless.
pub const CLOUD_PERIOD: f32 = 40960.0;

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
}

/// Edge lengths of the baked noise textures, in texels.
const SHAPE_SIZE: u32 = 128;
const DETAIL_SIZE: u32 = 32;
const WEATHER_SIZE: u32 = 512;
/// The march output: cloud radiance (pre-exposed) and transmittance, or a
/// negative alpha where the sky gate skipped the texel.
const MARCH_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// The noise the cloud density is built from. Baked once by the first
/// cloud pass that runs, then only sampled.
#[derive(Resource)]
pub(crate) struct CloudTextures {
    shape: TextureView,
    detail: TextureView,
    weather: TextureView,
    /// The bake's storage views of the three textures; created with the
    /// first view's inputs, since the layout comes from the pipeline cache.
    bake_bind_group: Option<BindGroup>,
    /// Set once the bake dispatches have been recorded.
    baked: AtomicBool,
}

#[derive(Resource)]
pub(crate) struct CloudPipelines {
    /// The march's inputs and output (compute, group 0).
    march_layout: BindGroupLayoutDescriptor,
    /// Storage views of the noise textures, written by the bake.
    bake_layout: BindGroupLayoutDescriptor,
    /// The march texture and the view's depth, read by the composite.
    composite_layout: BindGroupLayoutDescriptor,
    march: CachedComputePipelineId,
    bake_shape: CachedComputePipelineId,
    bake_detail: CachedComputePipelineId,
    bake_weather: CachedComputePipelineId,
    composite_shader: Handle<Shader>,
    /// Composite pipelines by colour target format.
    composite: HashMap<TextureFormat, CachedRenderPipelineId>,
    /// Repeating trilinear sampler for the noise.
    noise_sampler: Sampler,
}

fn init_cloud_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    render_device: Res<RenderDevice>,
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
    commands.insert_resource(CloudTextures {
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
        march,
        bake_shape,
        bake_detail,
        bake_weather,
        composite_shader,
        composite: HashMap::default(),
        noise_sampler,
    });
}

/// A view's cloud march target and the bind groups of its two passes.
#[derive(Component)]
pub(crate) struct CloudViewInputs {
    /// One texel per `scale`² pixels, written whole by the march.
    march: CachedTexture,
    march_bind_group: BindGroup,
    composite_bind_group: BindGroup,
    composite: CachedRenderPipelineId,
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
    for (entity, view, camera, target, depth, atmosphere_textures, atmosphere, settings) in &views {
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
                (0, view_binding),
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
            )),
        );
        let composite_bind_group = render_device.create_bind_group(
            "microvox_cloud_composite",
            &pipeline_cache.get_bind_group_layout(&pipelines.composite_layout),
            &BindGroupEntries::sequential((&march.default_view, depth_view)),
        );
        commands.entity(entity).insert(CloudViewInputs {
            march,
            march_bind_group,
            composite_bind_group,
            composite,
        });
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

/// Marches the cloud layer at low resolution (baking the noise first, once)
/// and composites it over the sky pixels of the view's colour target.
pub(crate) fn draw_voxel_clouds(
    view: ViewQuery<CloudDrawQuery, Without<VoxelLightingView>>,
    mut render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    pipelines: Res<CloudPipelines>,
    textures: Res<CloudTextures>,
) {
    let (camera, target, view_offset, inputs, resolution_override) = view.into_inner();
    let (Some(march), Some(composite)) = (
        pipeline_cache.get_compute_pipeline(pipelines.march),
        pipeline_cache.get_render_pipeline(inputs.composite),
    ) else {
        return;
    };
    let bake = if textures.baked.load(Ordering::Relaxed) {
        None
    } else {
        match (
            pipeline_cache.get_compute_pipeline(pipelines.bake_shape),
            pipeline_cache.get_compute_pipeline(pipelines.bake_detail),
            pipeline_cache.get_compute_pipeline(pipelines.bake_weather),
            &textures.bake_bind_group,
        ) {
            (Some(shape), Some(detail), Some(weather), Some(bind_group)) => {
                Some((shape, detail, weather, bind_group))
            }
            // Nothing to march through until the noise exists.
            _ => return,
        }
    };
    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let size = inputs.march.texture.size();
    {
        let mut compute =
            render_context
                .command_encoder()
                .begin_compute_pass(&ComputePassDescriptor {
                    label: Some("microvox_cloud_pass"),
                    timestamp_writes: None,
                });
        let span = diagnostics.pass_span(&mut compute, "microvox_cloud_pass");
        if let Some((shape, detail, weather, bind_group)) = bake {
            compute.set_bind_group(0, bind_group, &[]);
            compute.set_pipeline(shape);
            compute.dispatch_workgroups(SHAPE_SIZE / 4, SHAPE_SIZE / 4, SHAPE_SIZE / 4);
            compute.set_pipeline(detail);
            compute.dispatch_workgroups(DETAIL_SIZE / 4, DETAIL_SIZE / 4, DETAIL_SIZE / 4);
            compute.set_pipeline(weather);
            compute.dispatch_workgroups(WEATHER_SIZE / 8, WEATHER_SIZE / 8, 1);
            textures.baked.store(true, Ordering::Relaxed);
        }
        compute.set_pipeline(march);
        compute.set_bind_group(0, &inputs.march_bind_group, &[view_offset.offset]);
        compute.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
        span.end(&mut compute);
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
