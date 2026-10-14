//! Renders a handful of MagicaVoxel example models with mesh shaders.
//!
//! Run `mise run models:download` first to fetch the models.
//!
//! Windowed (default): hold the right mouse button to look around, WASD to
//! move, E/Q up and down, Shift to run. Number keys toggle the expensive
//! parts of the frame to see what they cost: `1` shadow maps, `2` the
//! atmosphere's environment-map lighting, `3` bloom.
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
//! culling built on it), `--no-shadows` turns off shadow maps, and
//! `--cascades <n>` sets the number of sun shadow cascades (default 3), and
//! `--no-atmosphere` drops the sky and its environment lighting,
//! `--no-sky-light` keeps the sky but drops its environment-map light,
//! `--no-bloom` drops bloom, `--resolution WxH` sets the offscreen size
//! (default 1920x1080) or the window's logical size (default: Bevy's), and
//! `--no-vsync` lets a windowed run exceed the display refresh rate, all for
//! benchmarking. The overlay shows the physical render resolution.
//!
//! Frame time and FPS are measured with Bevy's `FrameTimeDiagnosticsPlugin`.
//! Windowed runs show them in the top-left overlay (with a frame time graph);
//! headless runs can read them from the `microvox/status` remote method.

use std::time::Duration;

use bevy::app::ScheduleRunnerPlugin;
use bevy::camera::Exposure;
use bevy::camera_controller::free_camera::{FreeCamera, FreeCameraPlugin};
use bevy::core_pipeline::prepass::DepthPrepass;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::dev_tools::fps_overlay::{FpsOverlayConfig, FpsOverlayPlugin};
use bevy::diagnostic::FrameTimeDiagnosticsPlugin;
use bevy::light::{
    Atmosphere, AtmosphereEnvironmentMapLight, CascadeShadowConfigBuilder, EnvironmentMapLight,
    GlobalAmbientLight, SunDisk, atmosphere::ScatteringMedium, light_consts::lux,
};
use bevy::pbr::AtmosphereSettings;
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::render::occlusion_culling::OcclusionCulling;
use bevy::window::{ExitCondition, PresentMode, WindowResolution};
use bevy::winit::WinitPlugin;
use microvox::{
    MicrovoxPlugin, OffscreenPlugin, OffscreenTarget, RemoteControlPlugin, StaticSkyLight,
    StaticSkyLightPlugin, VoxelVolume,
};

/// The workspace `assets/` directory, resolved at compile time so the binary
/// finds models no matter where it is launched from.
const ASSET_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets");

/// Rendering options from the command line.
#[derive(Resource, Clone, Copy, Debug)]
struct Options {
    occlusion_culling: bool,
    shadows: bool,
    cascades: usize,
    atmosphere: bool,
    sky_light: bool,
    /// Cubemap size of the atmosphere sky light.
    sky_light_size: u32,
    bloom: bool,
    /// Offscreen target size, or the window's logical size when given.
    resolution: Option<(u32, u32)>,
    /// Present without waiting for the display (windowed runs only).
    vsync: bool,
}

/// What the example shows.
#[derive(Resource, Clone, Debug)]
enum Scene {
    /// The row of MagicaVoxel example models.
    ModelRow,
    /// One `.vox` file (asset path) at the given voxel size.
    Vox { path: String, voxel_size: f32 },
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
        occlusion_culling: !args.iter().any(|a| a == "--no-occlusion"),
        shadows: !args.iter().any(|a| a == "--no-shadows"),
        cascades: value_of("--cascades")
            .and_then(|v| v.parse().ok())
            .unwrap_or(3),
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
    };
    let value = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let voxel_size = value("--voxel-size")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.1);
    let scene = match value("--scene") {
        None => Scene::ModelRow,
        Some(name) if name == "models" => Scene::ModelRow,
        Some(name) => {
            let path = if name.contains('/') || name.ends_with(".vox") {
                name
            } else if matches!(name.as_str(), "sponza" | "bistro") {
                format!("scenes/{name}.vox")
            } else {
                format!("scenes/downloads/magicavoxel/vox/{name}.vox")
            };
            Scene::Vox { path, voxel_size }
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
                        resolution: options
                            .resolution
                            .map(WindowResolution::from)
                            .unwrap_or_default(),
                        present_mode: if options.vsync {
                            PresentMode::AutoVsync
                        } else {
                            PresentMode::AutoNoVsync
                        },
                        ..default()
                    }),
                    ..default()
                }),
            FreeCameraPlugin,
            FpsOverlayPlugin {
                config: FpsOverlayConfig {
                    text_config: TextFont::from_font_size(20.0),
                    ..default()
                },
            },
        ))
        .add_systems(Startup, spawn_toggle_text)
        .add_systems(Update, (handle_toggles, update_toggle_text).chain());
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
        RemoteControlPlugin::default(),
        StaticSkyLightPlugin,
    ))
    // The atmosphere's environment map provides ambient light instead.
    .insert_resource(GlobalAmbientLight::NONE)
    .insert_resource(scene)
    .insert_resource(options)
    .add_systems(Startup, setup)
    .run();
}

/// Models to show, with their X position and the voxel size to render at.
/// At 0.1 m per voxel a 20-voxel character is 2 m tall and the 126-voxel
/// monuments are over 12 m wide.
const MODELS: &[(&str, f32, f32)] = &[
    ("models/vox/character/chr_knight.vox", 0.0, 0.1),
    ("models/vox/character/chr_fox.vox", 3.0, 0.1),
    ("models/vox/anim/deer.vox", 6.0, 0.1),
    ("models/vox/scan/teapot.vox", 10.0, 0.1),
    ("models/vox/procedure/nature.vox", 24.0, 0.1),
    ("models/vox/monument/monu1.vox", 38.0, 0.1),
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
) {
    match &*scene {
        Scene::ModelRow => {
            for (path, x, voxel_size) in MODELS {
                commands.spawn((
                    VoxelVolume {
                        model: asset_server.load(*path),
                        voxel_size: *voxel_size,
                    },
                    Transform::from_xyz(*x, 0.0, 0.0),
                    Name::new(*path),
                ));
            }
        }
        Scene::Vox { path, voxel_size } => {
            commands.spawn((
                VoxelVolume {
                    model: asset_server.load(path.clone()),
                    voxel_size: *voxel_size,
                },
                Transform::from_xyz(0.0, 0.0, 0.0),
                Name::new(path.clone()),
            ));
        }
    }

    // A plain Bevy mesh, so the voxels are drawn into the same depth buffer
    // as the standard PBR pass.
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(120.0, 120.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.35, 0.4, 0.3))),
        Transform::from_xyz(25.0, -0.01, 0.0),
    ));

    // Procedural sky: an Earth-like atmosphere lit by an unfiltered sun, which
    // the atmosphere then scatters and attenuates.
    if options.atmosphere {
        commands.spawn(Atmosphere::earth(
            scattering_mediums.add(ScatteringMedium::earth(256, 256)),
        ));
    }
    let mut sun = commands.spawn((
        DirectionalLight {
            illuminance: lux::RAW_SUNLIGHT,
            shadow_maps_enabled: options.shadows,
            ..default()
        },
        // Three cascades out to 150 m: enough for these scenes, and every
        // cascade re-renders all voxels in its frustum.
        CascadeShadowConfigBuilder {
            num_cascades: options.cascades,
            maximum_distance: 150.0,
            ..default()
        }
        .build(),
        SunDisk::EARTH,
        Transform::from_xyz(1.0, 0.55, 0.45).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    if options.occlusion_culling {
        // Also occlusion-cull the shadow cascades (meshes and voxel bricks).
        sun.insert(OcclusionCulling);
    }

    let mut camera = commands.spawn((
        Camera3d::default(),
        // The voxel pipeline renders without multisampling.
        Msaa::Off,
        // Raw sunlight is bright; compensate so the scene sits in a sane range.
        Exposure { ev100: 13.0 },
        Tonemapping::AcesFitted,
        Transform::from_xyz(-6.0, 7.0, 22.0).looking_at(Vec3::new(20.0, 3.0, 2.0), Vec3::Y),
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
            camera.insert(FreeCamera {
                walk_speed: 3.0,
                run_speed: 12.0,
                ..default()
            });
        }
    }
}

/// On-screen line listing the toggleable features and their state.
#[derive(Component)]
struct ToggleText;

fn spawn_toggle_text(mut commands: Commands) {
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

/// Number keys flip the expensive parts of the frame on and off.
fn handle_toggles(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut lights: Query<&mut DirectionalLight>,
    cameras: Query<(Entity, Has<StaticSkyLight>, Has<Bloom>), With<Camera3d>>,
) {
    if keys.just_pressed(KeyCode::Digit1) {
        for mut light in &mut lights {
            light.shadow_maps_enabled = !light.shadow_maps_enabled;
        }
    }
    if keys.just_pressed(KeyCode::Digit2) {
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
    if keys.just_pressed(KeyCode::Digit3) {
        for (camera, _, has_bloom) in &cameras {
            if has_bloom {
                commands.entity(camera).remove::<Bloom>();
            } else {
                commands.entity(camera).insert(Bloom::NATURAL);
            }
        }
    }
}

fn update_toggle_text(
    lights: Query<&DirectionalLight>,
    cameras: Query<(Has<StaticSkyLight>, Has<Bloom>), With<Camera3d>>,
    windows: Query<&Window>,
    mut text: Query<&mut Text, With<ToggleText>>,
) {
    let shadows = lights.iter().any(|l| l.shadow_maps_enabled);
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
    let line = format!(
        "[1] shadows: {}   [2] sky light: {}   [3] bloom: {}{size}",
        on_off(shadows),
        on_off(env_map),
        on_off(bloom)
    );
    for mut t in &mut text {
        if **t != line {
            **t = line.clone();
        }
    }
}
