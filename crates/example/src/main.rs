//! Renders a handful of MagicaVoxel example models with mesh shaders.
//!
//! Run `mise run models:download` first to fetch the models.
//!
//! Windowed (default): hold the right mouse button to look around, WASD to
//! move, E/Q up and down, Shift to run.
//!
//! Headless (`--headless`): no window is opened; the scene renders to an
//! offscreen image. Either mode starts the Bevy Remote Protocol on
//! 127.0.0.1:15702, so `scripts/microvox-ctl.py` can move the camera, take
//! screenshots, and exit the app.

use std::time::Duration;

use bevy::app::ScheduleRunnerPlugin;
use bevy::camera_controller::free_camera::{FreeCamera, FreeCameraPlugin};
use bevy::prelude::*;
use bevy::window::ExitCondition;
use bevy::winit::WinitPlugin;
use microvox::{
    MicrovoxPlugin, OffscreenPlugin, OffscreenTarget, RemoteControlPlugin, VoxelVolume,
};

/// The workspace `assets/` directory, resolved at compile time so the binary
/// finds models no matter where it is launched from.
const ASSET_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets");

fn main() {
    let headless = std::env::args().any(|arg| arg == "--headless");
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
            ScheduleRunnerPlugin::run_loop(Duration::from_secs_f64(1.0 / 60.0)),
            OffscreenPlugin::default(),
        ));
    } else {
        app.add_plugins((
            DefaultPlugins
                .set(asset_plugin)
                .set(microvox::render_plugin()),
            FreeCameraPlugin,
        ));
    }
    app.add_plugins((MicrovoxPlugin, RemoteControlPlugin::default()))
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

fn setup(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    offscreen: Option<Res<OffscreenTarget>>,
) {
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

    // A plain Bevy mesh, so the voxels are drawn into the same depth buffer
    // as the standard PBR pass.
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(120.0, 120.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.35, 0.4, 0.3))),
        Transform::from_xyz(25.0, -0.01, 0.0),
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 8_000.0,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -0.9, 0.5, 0.0)),
    ));

    let mut camera = commands.spawn((
        Camera3d::default(),
        // The voxel pipeline renders without multisampling.
        Msaa::Off,
        Transform::from_xyz(-6.0, 7.0, 22.0).looking_at(Vec3::new(20.0, 3.0, 2.0), Vec3::Y),
    ));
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
