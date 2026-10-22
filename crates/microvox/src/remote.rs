//! Bevy Remote Protocol methods for driving a running app from scripts.
//!
//! [`RemoteControlPlugin`] starts Bevy's JSON-RPC server (HTTP on
//! 127.0.0.1:15702 by default) and registers these methods on top of the
//! built-in `world.*` ones:
//!
//! | method                | params                                      | result |
//! |-----------------------|---------------------------------------------|--------|
//! | `microvox/status`     | none                                        | volume and chunk counts, the `hour` of the day cycle, plus `fps`, `frame_time_ms` and per-pass `gpu_ms` when the diagnostics plugins are active |
//! | `microvox/camera`     | `{"position": [x,y,z], "look_at": [x,y,z]}` or `"rotation": [x,y,z,w]` instead of `look_at` | cameras moved |
//! | `microvox/time`       | `{"hour": 0..24}`                           | the hour set (needs `DayCyclePlugin`) |
//! | `microvox/clouds`     | `{"enabled": bool, "coverage": f, "wind": [x,z], "offset": [x,y,z]}`, all optional | the cloud settings after the change |
//! | `microvox/screenshot` | `{"path": "shot.png"}`                      | the path, written a frame later |
//! | `microvox/record`     | `{"action": "start"|"stop", "dir": "..."}`   | the recording directory (needs `RecordingPlugin`; `dir` optional) |
//! | `microvox/exit`       | none                                        | `true` |

use bevy::diagnostic::{DiagnosticPath, DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::prelude::*;
use bevy::remote::{BrpError, BrpResult, RemotePlugin, error_codes, http::RemoteHttpPlugin};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::clouds::VoxelClouds;
use crate::day::TimeOfDay;
use crate::offscreen::request_screenshot;
use crate::recording::{start_recording, stop_recording};
use crate::render::{VolumeStats, VoxelLighting};

/// Adds the remote protocol server with microvox methods.
pub struct RemoteControlPlugin {
    /// TCP port for the HTTP transport.
    pub port: u16,
}

impl Default for RemoteControlPlugin {
    fn default() -> Self {
        Self {
            port: bevy::remote::http::DEFAULT_PORT,
        }
    }
}

impl Plugin for RemoteControlPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            RemotePlugin::default()
                .with_method_main("microvox/status", status)
                .with_method_main("microvox/camera", set_camera)
                .with_method_main("microvox/time", set_time)
                .with_method_main("microvox/clouds", set_clouds)
                .with_method_main("microvox/screenshot", screenshot)
                .with_method_main("microvox/record", record)
                .with_method_main("microvox/exit", exit),
            RemoteHttpPlugin::default().with_port(self.port),
        ));
    }
}

fn invalid_params(message: impl Into<String>) -> BrpError {
    BrpError {
        code: error_codes::INVALID_PARAMS,
        message: message.into(),
        data: None,
    }
}

fn parse<T: for<'de> Deserialize<'de>>(params: Option<Value>) -> Result<T, BrpError> {
    let params = params.ok_or_else(|| invalid_params("missing params"))?;
    serde_json::from_value(params).map_err(|e| invalid_params(e.to_string()))
}

fn status(In(_): In<Option<Value>>, world: &mut World) -> BrpResult {
    let stats = VolumeStats::collect(world);
    let mut status = json!({
        "volumes": stats.volumes,
        "ready_volumes": stats.ready_volumes,
        "chunks": stats.chunks,
        "faces": stats.faces,
        "glass_faces": stats.glass_faces,
    });
    let mut sky_lights = world.query::<&crate::sky::StaticSkyLight>();
    let frozen: Vec<bool> = sky_lights.iter(world).map(|s| s.is_frozen()).collect();
    if !frozen.is_empty() {
        status["sky_light_frozen"] = json!(frozen);
    }
    if let Some(time) = world.get_resource::<TimeOfDay>() {
        status["hour"] = json!(time.hour);
    }
    if let Some(diagnostics) = world.get_resource::<DiagnosticsStore>() {
        let smoothed = |path: &DiagnosticPath| diagnostics.get(path).and_then(|d| d.smoothed());
        if let Some(fps) = smoothed(&FrameTimeDiagnosticsPlugin::FPS) {
            status["fps"] = json!(fps);
        }
        if let Some(frame_time) = smoothed(&FrameTimeDiagnosticsPlugin::FRAME_TIME) {
            status["frame_time_ms"] = json!(frame_time);
        }
        // GPU time per render pass from RenderDiagnosticsPlugin, in ms.
        let mut gpu = serde_json::Map::new();
        for diagnostic in diagnostics.iter() {
            let path = diagnostic.path().as_str();
            if let Some(name) = path
                .strip_prefix("render/")
                .and_then(|p| p.strip_suffix("/elapsed_gpu"))
                && let Some(ms) = diagnostic.smoothed()
            {
                gpu.insert(name.to_owned(), json!(ms));
            }
        }
        if !gpu.is_empty() {
            status["gpu_ms"] = Value::Object(gpu);
        }
    }
    Ok(status)
}

#[derive(Deserialize)]
struct CameraParams {
    position: [f32; 3],
    #[serde(default)]
    look_at: Option<[f32; 3]>,
    /// An exact rotation (x, y, z, w), taking precedence over `look_at`.
    #[serde(default)]
    rotation: Option<[f32; 4]>,
}

fn set_camera(In(params): In<Option<Value>>, world: &mut World) -> BrpResult {
    let params: CameraParams = parse(params)?;
    let position = Vec3::from_array(params.position);
    let mut moved = 0;
    let mut cameras = world
        .query_filtered::<&mut Transform, (With<Camera3d>, Without<crate::VoxelLightingView>)>();
    for mut transform in cameras.iter_mut(world) {
        transform.translation = position;
        if let Some(rotation) = params.rotation {
            transform.rotation = Quat::from_array(rotation).normalize();
        } else if let Some(target) = params.look_at {
            transform.look_at(Vec3::from_array(target), Vec3::Y);
        }
        moved += 1;
    }
    Ok(json!({ "cameras": moved }))
}

#[derive(Deserialize)]
struct TimeParams {
    hour: f32,
}

fn set_time(In(params): In<Option<Value>>, world: &mut World) -> BrpResult {
    let params: TimeParams = parse(params)?;
    if !world.contains_resource::<TimeOfDay>() {
        return Err(invalid_params("no day cycle in this app"));
    }
    let time = TimeOfDay::new(params.hour);
    world.insert_resource(time);
    Ok(json!({ "hour": time.hour }))
}

#[derive(Deserialize, Default)]
struct CloudsParams {
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    coverage: Option<f32>,
    #[serde(default)]
    wind: Option<[f32; 2]>,
    #[serde(default)]
    offset: Option<[f32; 3]>,
}

/// Changes the cloud layer: `enabled` switches it (`VoxelLighting::clouds`),
/// the rest set [`VoxelClouds`] fields. A zero wind and a fixed offset
/// freeze the clouds for reproducible shots.
fn set_clouds(In(params): In<Option<Value>>, world: &mut World) -> BrpResult {
    let params: CloudsParams = match params {
        Some(_) => parse(params)?,
        None => CloudsParams::default(),
    };
    let enabled = {
        let mut lighting = world
            .get_resource_mut::<VoxelLighting>()
            .ok_or_else(|| invalid_params("no voxel renderer in this app"))?;
        if let Some(enabled) = params.enabled {
            lighting.clouds = enabled;
        }
        lighting.clouds
    };
    let mut clouds = world
        .get_resource_mut::<VoxelClouds>()
        .ok_or_else(|| invalid_params("no clouds in this app"))?;
    if let Some(coverage) = params.coverage {
        clouds.coverage = coverage.clamp(0.0, 1.0);
    }
    if let Some([x, z]) = params.wind {
        clouds.wind = Vec2::new(x, z);
    }
    if let Some(offset) = params.offset {
        clouds.offset = Vec3::from_array(offset);
    }
    Ok(json!({
        "enabled": enabled,
        "coverage": clouds.coverage,
        "wind": clouds.wind.to_array(),
        "rise": clouds.rise,
        "offset": clouds.offset.to_array(),
        "scale": clouds.scale,
    }))
}

#[derive(Deserialize)]
struct ScreenshotParams {
    path: String,
}

fn screenshot(In(params): In<Option<Value>>, world: &mut World) -> BrpResult {
    let params: ScreenshotParams = parse(params)?;
    request_screenshot(world, params.path.clone());
    Ok(json!({ "path": params.path }))
}

#[derive(Deserialize)]
struct RecordParams {
    action: String,
    #[serde(default)]
    dir: Option<String>,
}

fn record(In(params): In<Option<Value>>, world: &mut World) -> BrpResult {
    let params: RecordParams = parse(params)?;
    match params.action.as_str() {
        "start" => start_recording(world, params.dir.map(std::path::PathBuf::from))
            .map(|dir| json!({ "dir": dir }))
            .map_err(|e| invalid_params(e.to_string())),
        "stop" => Ok(json!({ "dir": stop_recording(world) })),
        other => Err(invalid_params(format!(
            "unknown action {other:?}; use start or stop"
        ))),
    }
}

fn exit(In(_): In<Option<Value>>, world: &mut World) -> BrpResult {
    world.write_message(AppExit::Success);
    Ok(Value::Bool(true))
}
