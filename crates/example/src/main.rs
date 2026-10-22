//! Renders a handful of MagicaVoxel example models with mesh shaders.
//!
//! Run `mise run models:download` first to fetch the models.
//!
//! Windowed (default): right click to capture the mouse, Escape to release.
//! WASD walks, Space jumps, Shift runs, F toggles fly mode (E/Q up/down),
//! and R returns to the spawn. `--fly` starts in fly mode. Hold the left mouse
//! button to use equipment: 1 selects the gun, 2 selects throwable TNT.
//! `--scene destruction` starts the procedural destruction lab; Backspace resets it.
//! F1/F2/F3 toggle rendering features: `F1` shadows, `F2` the
//! atmosphere's environment-map lighting, `F3` bloom. The slider under the
//! overlay sets the time of day, which moves the sun and fades the exposure
//! between day and night. `F9` starts and stops a recording: frames and the
//! camera path go to `recordings/rec-<time>/` (`--record-fps <n>` frames per
//! second, default 10), for `scripts/recording-report.py` to summarise and
//! `scripts/microvox-ctl.py replay` to reproduce headlessly.
//!
//! Headless (`--headless`): no window is opened; the scene renders to an
//! offscreen image. Either mode starts the Bevy Remote Protocol on
//! 127.0.0.1:15702, so `scripts/microvox-ctl.py` can move the camera, take
//! screenshots, and exit the app.
//!
//! `--scene <name>` shows a single `.vox` scene instead of the model row:
//! `sponza` / `bistro` (after `mise run scenes:voxelize`), a MagicaVoxel
//! sample such as `castle`, `room`, `cars`, or any path under `assets/`.
//! `--voxel-size <meters>` sets the voxel size for that scene (default 0.1).
//!
//! `--no-occlusion` disables Bevy's occlusion culling (and the voxel brick
//! culling built on it), `--no-shadows` turns off the ray-traced sun shadows,
//! `--shadow-scale <n>` traces one sun ray per n² pixels (default 2),
//! `--restir-scale <n>` samples point lights once per n² pixels (default 2),
//! `--reference-lights` shades every point light in reach with its own
//! visibility ray instead of resampling (slow; a reference to compare against),
//! `--light-cache-entries <n>` sizes the world-space light cache (default 1M),
//! `--no-settled-skip` samples every light cache cell every frame instead of
//! leaving settled cells (64 frames averaged) to one sample in four while
//! the lights stand still (for A/B comparisons),
//! `--lod-pixels <n>` sets the distance LOD of the voxel geometry: a brick is
//! drawn at full detail while its voxels cover at least n pixels (default
//! 2), at half resolution down to n/2 pixels and at quarter resolution
//! below that; `--no-lod` draws every brick at full detail (for A/B),
//! `--lighting-view-size <n>` sets the edge of the small camera that samples
//! the light cache behind and beside the player so revealed faces arrive
//! lit (default 128), `--no-lighting-views` turns it off (for A/B),
//! `--low-dpi` renders the window at its logical size (a quarter of the
//! pixels on a 2x display, scaled up by the OS),
//! `--point-lights <n>` scatters n moving coloured point lights over the
//! loaded voxels, `--time <hour>` starts the day cycle at that hour (default
//! 15, `--night` is midnight), `--no-scene-lights` leaves out the point
//! lights a scene came with (`scenes/bistro.lights.json`, written by the
//! voxelizer from the glTF's lights),
//! `--no-glass` chunks a scene's glass voxels (windows, bottles; glass
//! materials of the glTF the voxelizer wrote as `_glass`) as ordinary
//! opaque voxels instead of see-through ones, `--no-glass-pass` keeps
//! them see-through but skips the pass that draws the panes' tint and
//! reflection over the lit image, `--no-glass-reflections` keeps the
//! pass but mirrors the sky map instead of tracing the voxel world, and
//! `--no-refraction` reads what shows through a pane straight behind it
//! instead of where the glass bends it (all for A/B),
//! `--no-clouds` leaves the raymarched cloud layer out of the sky (for
//! A/B), `--cloud-coverage <0..1>` sets the share of the sky it covers
//! (default 0.45) and `--cloud-scale <n>` marches it once per n² pixels
//! (default 3),
//! `--no-atmosphere` drops the sky and its environment lighting (and the
//! clouds with it),
//! `--no-sky-light` keeps the sky but drops its environment-map light,
//! `--no-bloom` drops bloom, `--tonemapping aces|agx|tony|filmic|reinhard|none`
//! picks the tonemapping curve (default TonyMcMapface, which rolls bright
//! lamps off instead of clipping them), `--resolution WxH` sets the offscreen size
//! (default 1920x1080) or the window's logical size (default: Bevy's), and
//! `--no-vsync` lets a windowed run exceed the display refresh rate, all for
//! benchmarking. The overlay shows the physical render resolution.
//!
//! Frame time and FPS are measured with Bevy's `FrameTimeDiagnosticsPlugin`.
//! Windowed runs show them in the top-left overlay (with a frame time graph);
//! headless runs can read them from the `microvox/status` remote method.

use std::path::Path;
use std::time::Duration;

mod player;

use bevy::app::ScheduleRunnerPlugin;
use bevy::camera::Exposure;
use bevy::core_pipeline::prepass::DepthPrepass;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::dev_tools::fps_overlay::{FpsOverlayConfig, FpsOverlayPlugin};
use bevy::diagnostic::FrameTimeDiagnosticsPlugin;
use bevy::light::{
    Atmosphere, AtmosphereEnvironmentMapLight, EnvironmentMapLight, GlobalAmbientLight, SunDisk,
    atmosphere::ScatteringMedium, light_consts::lux,
};
use bevy::pbr::AtmosphereSettings;
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::render::occlusion_culling::OcclusionCulling;
use bevy::ui_widgets::{
    Slider, SliderOrientation, SliderRange, SliderThumb, SliderValue, TrackClick, ValueChange,
};
use bevy::window::{ExitCondition, PresentMode, WindowResolution};
use bevy::winit::WinitPlugin;
use microvox::{
    DayCyclePlugin, MicrovoxPlugin, OffscreenPlugin, OffscreenTarget, Recorder, RecordingPlugin,
    RemoteControlPlugin, StaticSkyLight, StaticSkyLightPlugin, SunCycle, SunExposure, TimeOfDay,
    VoxModel, VoxelClouds, VoxelLighting, VoxelLightingView, VoxelVolume, VoxelVolumeLights,
    VoxelWorld, start_recording, stop_recording,
};

use microvox::physics::{VoxelCollider, VoxelPhysics, VoxelPhysicsPlugin, box3d, to_box3d};
use player::{Player, PlayerPlugin};

/// The workspace `assets/` directory, resolved at compile time so the binary
/// finds models no matter where it is launched from.
const ASSET_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets");

/// Rendering options from the command line.
#[derive(Resource, Clone, Copy, Debug)]
struct Options {
    fly: bool,
    occlusion_culling: bool,
    shadows: bool,
    atmosphere: bool,
    sky_light: bool,
    /// Cubemap size of the atmosphere sky light.
    sky_light_size: u32,
    bloom: bool,
    /// Offscreen target size, or the window's logical size when given.
    resolution: Option<(u32, u32)>,
    /// Present without waiting for the display (windowed runs only).
    vsync: bool,
    /// Edge length of one voxel in world units.
    voxel_size: f32,
    /// Pixels per traced sun shadow sample along each axis.
    shadow_scale: u32,
    /// Pixels per resolved point light sample along each axis.
    restir_scale: u32,
    /// Moving point lights to scatter over the loaded voxels.
    point_lights: usize,
    /// Hour of the day cycle to start at.
    time: f32,
    /// Spawn the point lights that come with the scene.
    scene_lights: bool,
    /// Tonemapping curve applied to the HDR frame.
    tonemapping: Tonemapping,
    /// Voxel faces the light cache holds.
    light_cache_entries: u32,
    /// Sample settled light cache cells only every fourth frame.
    settled_skip: bool,
    /// Pixels a voxel must cover to be drawn at full detail; 0 disables LOD.
    lod_pixels: f32,
    /// Edge of the lighting view that warms the light cache off screen;
    /// 0 disables it.
    lighting_view_size: u32,
    /// Render the window at its logical size instead of the display's
    /// physical pixels.
    low_dpi: bool,
    /// Frames per second a recording captures.
    record_fps: f32,
    /// Keep glass voxels see-through.
    glass: bool,
    /// Draw the glass panes over the lit image.
    glass_pass: bool,
    /// Trace the panes' reflections through the voxel world.
    glass_reflections: bool,
    /// Refract what shows through the glass.
    refraction: bool,
    /// Draw the cloud layer.
    clouds: bool,
    /// Share of the sky the clouds cover.
    cloud_coverage: f32,
    /// Pixels per marched cloud texel along each axis.
    cloud_scale: u32,
}

/// What the example shows.
#[derive(Resource, Clone, Debug)]
enum Scene {
    /// The row of MagicaVoxel example models.
    ModelRow,
    DestructionLab,
    /// One `.vox` file (asset path) at the given voxel size.
    Vox {
        path: String,
    },
}

fn parse_args() -> (bool, Scene, Options) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let headless = args.iter().any(|a| a == "--headless");
    let value_of = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let options = Options {
        fly: args.iter().any(|a| a == "--fly"),
        occlusion_culling: !args.iter().any(|a| a == "--no-occlusion"),
        shadows: !args.iter().any(|a| a == "--no-shadows"),
        atmosphere: !args.iter().any(|a| a == "--no-atmosphere"),
        sky_light: !args.iter().any(|a| a == "--no-sky-light"),
        sky_light_size: value_of("--sky-light-size")
            .and_then(|v| v.parse().ok())
            .unwrap_or(128),
        bloom: !args.iter().any(|a| a == "--no-bloom"),
        resolution: value_of("--resolution").and_then(|v| {
            let (w, h) = v.split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?))
        }),
        vsync: !args.iter().any(|a| a == "--no-vsync"),
        voxel_size: 0.1,
        shadow_scale: value_of("--shadow-scale")
            .and_then(|v| v.parse().ok())
            .unwrap_or(2),
        restir_scale: value_of("--restir-scale")
            .and_then(|v| v.parse().ok())
            .unwrap_or(2),
        point_lights: value_of("--point-lights")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
        time: value_of("--time").and_then(|v| v.parse().ok()).unwrap_or(
            if args.iter().any(|a| a == "--night") {
                0.0
            } else {
                15.0
            },
        ),
        scene_lights: !args.iter().any(|a| a == "--no-scene-lights"),
        light_cache_entries: value_of("--light-cache-entries")
            .and_then(|v| v.parse().ok())
            .unwrap_or(1 << 20),
        settled_skip: !args.iter().any(|a| a == "--no-settled-skip"),
        lod_pixels: if args.iter().any(|a| a == "--no-lod") {
            0.0
        } else {
            value_of("--lod-pixels")
                .and_then(|v| v.parse().ok())
                .unwrap_or(2.0)
        },
        lighting_view_size: if args.iter().any(|a| a == "--no-lighting-views") {
            0
        } else {
            value_of("--lighting-view-size")
                .and_then(|v| v.parse().ok())
                .unwrap_or(128)
        },
        low_dpi: args.iter().any(|a| a == "--low-dpi"),
        glass: !args.iter().any(|a| a == "--no-glass"),
        glass_pass: !args.iter().any(|a| a == "--no-glass-pass"),
        glass_reflections: !args.iter().any(|a| a == "--no-glass-reflections"),
        refraction: !args.iter().any(|a| a == "--no-refraction"),
        clouds: !args.iter().any(|a| a == "--no-clouds"),
        cloud_coverage: value_of("--cloud-coverage")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.45),
        cloud_scale: value_of("--cloud-scale")
            .and_then(|v| v.parse().ok())
            .unwrap_or(3),
        record_fps: value_of("--record-fps")
            .and_then(|v| v.parse().ok())
            .unwrap_or(10.0),
        tonemapping: match value_of("--tonemapping").as_deref() {
            Some("tony") | None => Tonemapping::TonyMcMapface,
            Some("aces") => Tonemapping::AcesFitted,
            Some("agx") => Tonemapping::AgX,
            Some("filmic") => Tonemapping::BlenderFilmic,
            Some("reinhard") => Tonemapping::ReinhardLuminance,
            Some("none") => Tonemapping::None,
            Some(other) => panic!(
                "unknown --tonemapping {other}; use aces, agx, tony, filmic, reinhard or none"
            ),
        },
    };
    let value = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let options = Options {
        voxel_size: value("--voxel-size")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.1),
        ..options
    };
    let scene = match value("--scene") {
        None => Scene::ModelRow,
        Some(name) if name == "models" => Scene::ModelRow,
        Some(name) if name == "destruction" || name == "lab" => Scene::DestructionLab,
        Some(name) => {
            let path = if name.contains('/') || name.ends_with(".vox") {
                name
            } else if matches!(name.as_str(), "sponza" | "bistro") {
                format!("scenes/{name}.vox")
            } else {
                format!("scenes/downloads/magicavoxel/vox/{name}.vox")
            };
            Scene::Vox { path }
        }
    };
    (headless, scene, options)
}

fn main() {
    let (headless, scene, options) = parse_args();
    let asset_plugin = AssetPlugin {
        file_path: ASSET_DIR.into(),
        ..default()
    };
    let mut app = App::new();
    // Equipment is available to the headless remote API too.
    if headless {
        app.add_plugins(microvox::physics::equipment::EquipmentPlugin);
    }
    if headless {
        app.add_plugins((
            DefaultPlugins
                .set(asset_plugin)
                .set(microvox::render_plugin())
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .disable::<WinitPlugin>(),
            // Unthrottled, so headless frame times measure the renderer.
            ScheduleRunnerPlugin::run_loop(Duration::ZERO),
            OffscreenPlugin {
                width: options.resolution.map_or(1920, |r| r.0),
                height: options.resolution.map_or(1080, |r| r.1),
            },
        ));
    } else {
        app.add_plugins((
            DefaultPlugins
                .set(asset_plugin)
                .set(microvox::render_plugin())
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        resolution: {
                            let mut resolution = options
                                .resolution
                                .map(WindowResolution::from)
                                .unwrap_or_default();
                            if options.low_dpi {
                                // One rendered pixel per logical pixel: a
                                // quarter of the work on a 2x display, and
                                // the OS scales the result up.
                                resolution = resolution.with_scale_factor_override(1.0);
                            }
                            resolution
                        },
                        present_mode: if options.vsync {
                            PresentMode::AutoVsync
                        } else {
                            PresentMode::AutoNoVsync
                        },
                        ..default()
                    }),
                    ..default()
                }),
            PlayerPlugin,
            FpsOverlayPlugin {
                config: FpsOverlayConfig {
                    text_config: TextFont::from_font_size(20.0),
                    ..default()
                },
            },
        ))
        .add_systems(Startup, (spawn_toggle_text, spawn_time_slider))
        .add_systems(
            Update,
            (
                toggle_recording,
                handle_toggles,
                update_toggle_text,
                sync_time_slider,
            )
                .chain(),
        );
    }
    // The FPS overlay registers FrameTimeDiagnosticsPlugin itself; headless
    // runs need it added explicitly for the status endpoint.
    if !app.is_plugin_added::<FrameTimeDiagnosticsPlugin>() {
        app.add_plugins(FrameTimeDiagnosticsPlugin::default());
    }
    // Bevy's RenderDiagnosticsPlugin would report per-pass GPU timings through
    // microvox/status, but Metal cannot allocate its timestamp sample buffers
    // (the device is lost), so it stays off. Use MTL_HUD_ENABLED=1 for GPU
    // frame time on macOS instead.
    app.add_plugins((
        MicrovoxPlugin,
        VoxelPhysicsPlugin,
        RemoteControlPlugin::default(),
        StaticSkyLightPlugin,
        DayCyclePlugin,
        RecordingPlugin,
    ))
    .insert_resource(Recorder::with_fps(options.record_fps))
    // The atmosphere's environment map provides ambient light instead.
    .insert_resource(GlobalAmbientLight::NONE)
    .insert_resource(TimeOfDay::new(options.time))
    .insert_resource(scene)
    .insert_resource(VoxelWorld {
        voxel_size: options.voxel_size,
        glass: options.glass,
    })
    .insert_resource(VoxelLighting {
        sun_shadows: options.shadows,
        shadow_scale: options.shadow_scale,
        restir_scale: options.restir_scale,
        reference_point_lights: std::env::args().any(|a| a == "--reference-lights"),
        light_cache_entries: options.light_cache_entries,
        settled_skip: options.settled_skip,
        lod_pixels: options.lod_pixels,
        lighting_view_size: options.lighting_view_size,
        glass_pass: options.glass_pass,
        glass_reflections: options.glass_reflections,
        refraction: options.refraction,
        // Clouds are drawn over the atmosphere's sky.
        clouds: options.clouds && options.atmosphere,
        ..default()
    })
    .insert_resource(VoxelClouds {
        coverage: options.cloud_coverage,
        scale: options.cloud_scale,
        ..default()
    })
    .insert_resource(options)
    .add_systems(Startup, (setup, setup_lab).chain())
    .add_systems(Update, (spawn_point_lights, orbit_point_lights))
    .run();
}

/// Models to show with their X position. At 0.1 m per voxel a 20-voxel
/// character is 2 m tall and the 126-voxel monuments are over 12 m wide.
const MODELS: &[(&str, f32)] = &[
    ("models/vox/character/chr_knight.vox", 0.0),
    ("models/vox/character/chr_fox.vox", 3.0),
    ("models/vox/anim/deer.vox", 6.0),
    ("models/vox/scan/teapot.vox", 10.0),
    ("models/vox/procedure/nature.vox", 24.0),
    ("models/vox/monument/monu1.vox", 38.0),
];

#[allow(clippy::too_many_arguments)]
fn setup(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut scattering_mediums: ResMut<Assets<ScatteringMedium>>,
    offscreen: Option<Res<OffscreenTarget>>,
    scene: Res<Scene>,
    options: Res<Options>,
    physics: NonSend<VoxelPhysics>,
) {
    match &*scene {
        Scene::DestructionLab => {}
        Scene::ModelRow => {
            for (path, x) in MODELS {
                commands.spawn((
                    VoxelVolume::new(asset_server.load(*path)),
                    VoxelCollider,
                    Transform::from_xyz(*x, 0.0, 0.0),
                    Name::new(*path),
                ));
            }
        }
        Scene::Vox { path } => {
            let mut volume = commands.spawn((
                VoxelVolume::new(asset_server.load(path.clone())),
                VoxelCollider,
                Transform::from_xyz(0.0, 0.0, 0.0),
                Name::new(path.clone()),
            ));
            // The voxelizer writes a scene's point lights next to the .vox.
            let lights_path = path.replace(".vox", ".lights.json");
            if options.scene_lights && Path::new(ASSET_DIR).join(&lights_path).exists() {
                volume.insert(VoxelVolumeLights::new(asset_server.load(lights_path)));
            }
        }
    }

    // A plain Bevy mesh, so the voxels are drawn into the same depth buffer
    // as the standard PBR pass.
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(120.0, 120.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.35, 0.4, 0.3))),
        Transform::from_xyz(25.0, -0.01, 0.0),
    ));

    // Match the visible ground plane with a thin static Box3D slab.
    physics
        .world()
        .spawn_body(box3d::BodyDef::static_at(to_box3d(Vec3::new(
            25.0, -0.11, 0.0,
        ))))
        .create_box(
            to_box3d(Vec3::new(60.0, 0.1, 60.0)),
            box3d::ShapeDef::default(),
        );

    // Procedural sky: an Earth-like atmosphere lit by an unfiltered sun, which
    // the atmosphere then scatters and attenuates.
    if options.atmosphere {
        commands.spawn(Atmosphere::earth(
            scattering_mediums.add(ScatteringMedium::earth(256, 256)),
        ));
    }
    // Sun shadows are traced per pixel through the voxel world, so the light
    // itself casts no shadow maps. The day cycle places it.
    commands.spawn((
        DirectionalLight {
            illuminance: lux::RAW_SUNLIGHT,
            shadow_maps_enabled: matches!(&*scene, Scene::DestructionLab) && options.shadows,
            ..default()
        },
        SunDisk::EARTH,
        SunCycle {
            // Rises over the Bistro street's far end.
            azimuth: 35f32.to_radians(),
            ..default()
        },
        Transform::default(),
    ));

    let initial_camera = if matches!(&*scene, Scene::DestructionLab) {
        Transform::from_xyz(0.0, 1.72, 7.0).looking_at(Vec3::new(0.0, 1.4, 0.0), Vec3::Y)
    } else if matches!(&*scene, Scene::Vox { path } if path == "scenes/bistro.vox")
        && !options.fly
        && offscreen.is_none()
    {
        let scale = options.voxel_size / 0.1;
        Transform::from_translation(Vec3::new(82.0, 6.4, 88.0) * scale)
            .looking_at(Vec3::new(62.0, 6.4, 70.0) * scale, Vec3::Y)
    } else {
        Transform::from_xyz(-6.0, 7.0, 22.0).looking_at(Vec3::new(20.0, 3.0, 2.0), Vec3::Y)
    };
    let mut camera = commands.spawn((
        Camera3d::default(),
        // The voxel pipeline renders without multisampling.
        Msaa::Off,
        // Raw sunlight is bright; compensate so the scene sits in a sane
        // range, and open up at night so the lamps show.
        Exposure { ev100: 13.0 },
        SunExposure::default(),
        options.tonemapping,
        initial_camera,
    ));
    if options.bloom {
        camera.insert(Bloom::NATURAL);
    }
    if options.atmosphere {
        camera.insert(AtmosphereSettings::default());
        if options.sky_light {
            // Generated once and kept, since the sun does not move.
            camera.insert((
                AtmosphereEnvironmentMapLight {
                    size: UVec2::splat(options.sky_light_size),
                    ..default()
                },
                StaticSkyLight::default(),
            ));
        }
    }
    if options.occlusion_culling {
        // Occlusion culling needs the depth prepass; voxel bricks are culled
        // against the depth pyramid Bevy builds for it.
        camera.insert((DepthPrepass, OcclusionCulling));
    }
    match offscreen {
        Some(target) => {
            camera.insert(target.render_target());
        }
        None => {
            camera.insert(Player::new(&initial_camera, options.fly));
        }
    }
}

/// On-screen line listing the toggleable features and their state.
#[derive(Component)]
struct ToggleText;

fn spawn_toggle_text(mut commands: Commands) {
    commands.spawn((
        Text::new("+"),
        TextFont::from_font_size(20.0),
        UiTransform::from_translation(Val2::percent(-50, -50)),
        Node {
            position_type: PositionType::Absolute,
            top: percent(50),
            left: percent(50),
            ..default()
        },
    ));
    commands.spawn((
        ToggleText,
        Text::new(""),
        TextFont::from_font_size(16.0),
        Node {
            position_type: PositionType::Absolute,
            top: px(70),
            left: px(10),
            ..default()
        },
    ));
}

/// Marks the time-of-day slider and its readout.
#[derive(Component)]
struct TimeSlider;

#[derive(Component)]
struct TimeText;

const TIME_TRACK_WIDTH: f32 = 240.0;
const TIME_THUMB_WIDTH: f32 = 10.0;

/// A slider for the hour of the day: Bevy's headless slider widget for the
/// pointer handling, with a plain track and thumb drawn here.
fn spawn_time_slider(mut commands: Commands, time: Res<TimeOfDay>) {
    let row = commands
        .spawn(Node {
            position_type: PositionType::Absolute,
            top: px(170),
            left: px(10),
            flex_direction: FlexDirection::Row,
            align_items: AlignItems::Center,
            column_gap: px(10),
            ..default()
        })
        .id();
    commands.spawn((
        TimeText,
        Text::new(""),
        TextFont::from_font_size(16.0),
        ChildOf(row),
    ));
    commands
        .spawn((
            TimeSlider,
            Slider {
                track_click: TrackClick::Drag,
                orientation: SliderOrientation::Horizontal,
            },
            SliderValue(time.hour),
            SliderRange::new(0.0, 24.0),
            Node {
                width: px(TIME_TRACK_WIDTH),
                height: px(12),
                ..default()
            },
            BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.3)),
            ChildOf(row),
            children![(
                SliderThumb,
                Node {
                    position_type: PositionType::Absolute,
                    width: px(TIME_THUMB_WIDTH),
                    height: px(20),
                    top: px(-4),
                    left: px(0),
                    ..default()
                },
                BackgroundColor(Color::WHITE),
            )],
        ))
        .observe(
            |change: On<ValueChange<f32>>, mut commands: Commands, mut time: ResMut<TimeOfDay>| {
                time.hour = change.value;
                commands
                    .entity(change.source)
                    .insert(SliderValue(change.value));
            },
        );
}

/// Keeps the slider, its thumb and the readout in step with the time, which
/// the remote protocol can also change.
fn sync_time_slider(
    mut commands: Commands,
    time: Res<TimeOfDay>,
    sliders: Query<(Entity, &SliderValue, &SliderRange, &Children), With<TimeSlider>>,
    mut thumbs: Query<&mut Node, With<SliderThumb>>,
    mut texts: Query<&mut Text, With<TimeText>>,
) {
    for (slider, value, range, children) in &sliders {
        if time.is_changed() && value.0 != time.hour {
            commands.entity(slider).insert(SliderValue(time.hour));
        }
        let position = range.thumb_position(value.0) * (TIME_TRACK_WIDTH - TIME_THUMB_WIDTH);
        for child in children {
            if let Ok(mut node) = thumbs.get_mut(*child) {
                node.left = px(position);
            }
        }
    }
    if time.is_changed() {
        let minutes = (time.hour * 60.0).round() as u32;
        let line = format!("time {:02}:{:02}", minutes / 60 % 24, minutes % 60);
        for mut text in &mut texts {
            **text = line.clone();
        }
    }
}

/// F9 starts and stops recording frames and the camera path.
fn toggle_recording(world: &mut World) {
    if !world
        .resource::<ButtonInput<KeyCode>>()
        .just_pressed(KeyCode::F9)
    {
        return;
    }
    if world.resource::<Recorder>().is_active() {
        stop_recording(world);
    } else if let Err(e) = start_recording(world, None) {
        error!("could not start recording: {e}");
    }
}

/// The cameras a player looks through (not the renderer's lighting views).
type PlayerCameras = (With<Camera3d>, Without<VoxelLightingView>);

/// Number keys flip the expensive parts of the frame on and off.
fn handle_toggles(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut lighting: ResMut<VoxelLighting>,
    scene: Res<Scene>,
    mut sun: Query<&mut DirectionalLight>,
    cameras: Query<(Entity, Has<StaticSkyLight>, Has<Bloom>), PlayerCameras>,
) {
    if keys.just_pressed(KeyCode::F1) {
        lighting.sun_shadows = !lighting.sun_shadows;
        if matches!(&*scene, Scene::DestructionLab) {
            for mut light in &mut sun {
                light.shadow_maps_enabled = lighting.sun_shadows;
            }
        }
    }
    if keys.just_pressed(KeyCode::F2) {
        for (camera, has_sky_light, _) in &cameras {
            if has_sky_light {
                commands.entity(camera).remove::<(
                    StaticSkyLight,
                    AtmosphereEnvironmentMapLight,
                    EnvironmentMapLight,
                )>();
            } else {
                commands.entity(camera).insert((
                    AtmosphereEnvironmentMapLight::default(),
                    StaticSkyLight::default(),
                ));
            }
        }
    }
    if keys.just_pressed(KeyCode::F3) {
        for (camera, _, has_bloom) in &cameras {
            if has_bloom {
                commands.entity(camera).remove::<Bloom>();
            } else {
                commands.entity(camera).insert(Bloom::NATURAL);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_toggle_text(
    lighting: Res<VoxelLighting>,
    equipment: Res<microvox::physics::equipment::EquipmentState>,
    charges: Query<&microvox::physics::equipment::TntCharge>,
    scene: Res<Scene>,
    recorder: Res<Recorder>,
    cameras: Query<(Has<StaticSkyLight>, Has<Bloom>), PlayerCameras>,
    windows: Query<&Window>,
    mut text: Query<&mut Text, With<ToggleText>>,
) {
    let shadows = lighting.sun_shadows;
    let (env_map, bloom) = cameras.iter().next().unwrap_or((false, false));
    let on_off = |v: bool| if v { "on" } else { "off" };
    let size = windows
        .iter()
        .next()
        .map(|w| {
            format!(
                "   {}x{} px, vsync {}",
                w.physical_width(),
                w.physical_height(),
                on_off(w.present_mode != PresentMode::AutoNoVsync)
            )
        })
        .unwrap_or_default();
    let recording = match recorder.dir() {
        Some(dir) => format!("REC {} frames -> {}", recorder.frame_count(), dir.display()),
        None => "off".to_string(),
    };
    let line = format!(
        "[F1] shadows: {}   [F2] sky light: {}   [F3] bloom: {}   [F9] recording: {recording}{size}\nRight click: capture mouse | Esc: release | WASD: move | Space: jump | Shift: run | F: walk/fly | R: respawn\n[1] gun / [2] TNT | Left mouse: use | Equipped: {:?} | Active TNT: {} | Fuse: {} | Removed: {}{}",
        on_off(shadows),
        on_off(env_map),
        on_off(bloom),
        equipment.selected,
        charges.iter().count(),
        charges
            .iter()
            .map(|c| c.remaining)
            .reduce(f32::min)
            .map_or_else(|| "--".to_string(), |s| format!("{s:.1}s")),
        equipment.last_removed,
        if matches!(&*scene, Scene::DestructionLab) {
            "\nBackspace: reset lab | Left: wall | Centre: two-pillar arch | Right: cantilever"
        } else {
            ""
        }
    );
    for mut t in &mut text {
        if **t != line {
            **t = line.clone();
        }
    }
}

/// A point light circling a fixed centre.
#[derive(Component)]
struct OrbitLight {
    center: Vec3,
    radius: f32,
    speed: f32,
    phase: f32,
}

/// Marks that the scene's point lights have been placed.
#[derive(Resource)]
struct PointLightsSpawned;

/// Scatters the requested point lights over the loaded voxel volumes once
/// every model has loaded, so their bounds are known.
fn spawn_point_lights(
    mut commands: Commands,
    options: Res<Options>,
    spawned: Option<Res<PointLightsSpawned>>,
    volumes: Query<(&VoxelVolume, &GlobalTransform)>,
    models: Res<Assets<VoxModel>>,
    voxel_world: Res<VoxelWorld>,
) {
    if spawned.is_some() || options.point_lights == 0 || volumes.is_empty() {
        return;
    }
    let mut min = Vec3::MAX;
    let mut max = Vec3::MIN;
    for (volume, transform) in &volumes {
        let Some(model) = models.get(&volume.model) else {
            return;
        };
        let origin = transform.translation();
        min = min.min(origin);
        max = max.max(origin + model.size.as_vec3() * voxel_world.voxel_size);
    }
    // Deterministic pseudo-random placement so runs are comparable.
    let mut state: u32 = 0x9E37_79B9;
    let mut rand = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1u32 << 24) as f32
    };
    for _ in 0..options.point_lights {
        let center = Vec3::new(
            min.x + rand() * (max.x - min.x),
            min.y + 1.0 + rand() * 5.0,
            min.z + rand() * (max.z - min.z),
        );
        let color = Color::hsl(rand() * 360.0, 0.9, 0.6);
        commands.spawn((
            PointLight {
                color,
                intensity: 1_500_000.0,
                range: 25.0,
                radius: 0.1,
                shadow_maps_enabled: false,
                ..default()
            },
            OrbitLight {
                center,
                radius: 1.0 + rand() * 3.0,
                speed: 0.3 + rand() * 0.7,
                phase: rand() * std::f32::consts::TAU,
            },
            Transform::from_translation(center),
        ));
    }
    commands.insert_resource(PointLightsSpawned);
}

fn orbit_point_lights(time: Res<Time>, mut lights: Query<(&OrbitLight, &mut Transform)>) {
    let t = time.elapsed_secs();
    for (orbit, mut transform) in &mut lights {
        let a = orbit.phase + t * orbit.speed;
        transform.translation = orbit.center
            + Vec3::new(
                a.cos() * orbit.radius,
                (a * 1.7).sin() * 0.5,
                a.sin() * orbit.radius,
            );
    }
}

fn setup_lab(world: &mut World) {
    if matches!(world.resource::<Scene>(), Scene::DestructionLab) {
        microvox::physics::lab::spawn(world);
    }
}
