//! In-game recording of frames and the camera path, so a play session can
//! be handed over and judged, or replayed headlessly, the way a player saw
//! it.
//!
//! [`RecordingPlugin`] adds the [`Recorder`] resource. While a recording is
//! active, every `1 / fps` seconds the current frame is captured to
//! `<dir>/fNNNN.png` (encoded on a background thread, so the app keeps its
//! frame rate) and the camera pose, time of day, cloud state and frame time
//! go into
//! `<dir>/meta.json`, which `scripts/microvox-ctl.py replay` can drive a
//! headless run along and `scripts/recording-report.py` summarises.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::prelude::*;
use bevy::render::view::screenshot::{Capturing, Screenshot};
use serde::Serialize;

use crate::clouds::VoxelClouds;
use crate::day::TimeOfDay;
use crate::offscreen::request_screenshot_background;
use crate::render::VoxelLighting;

/// Adds the [`Recorder`] resource and the system that captures frames.
pub struct RecordingPlugin;

impl Plugin for RecordingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Recorder>()
            .add_systems(Last, record_frame);
    }
}

/// Recording state. Start and stop with [`start_recording`] and
/// [`stop_recording`].
#[derive(Resource)]
pub struct Recorder {
    /// Frames captured per second of app time.
    pub fps: f32,
    active: Option<Active>,
}

impl Default for Recorder {
    fn default() -> Self {
        Self {
            fps: 10.0,
            active: None,
        }
    }
}

impl Recorder {
    /// A recorder capturing `fps` frames per second once started.
    pub fn with_fps(fps: f32) -> Self {
        Self { fps, active: None }
    }

    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }

    /// Frames captured so far in the active recording.
    pub fn frame_count(&self) -> usize {
        self.active.as_ref().map_or(0, |a| a.frames.len())
    }

    /// Directory of the active recording.
    pub fn dir(&self) -> Option<&Path> {
        self.active.as_ref().map(|a| a.dir.as_path())
    }
}

struct Active {
    dir: PathBuf,
    started: f64,
    next_capture: f64,
    resolution: [u32; 2],
    frames: Vec<FrameMeta>,
}

/// One captured frame.
#[derive(Serialize, Clone, Debug)]
pub struct FrameMeta {
    /// Index into the frame files (`fNNNN.png`).
    pub index: u32,
    /// Seconds since the recording started.
    pub time: f64,
    pub position: [f32; 3],
    /// A point the camera looks at, one metre ahead.
    pub look_at: [f32; 3],
    /// The camera's rotation (x, y, z, w): exact where `look_at`, rounded
    /// to f32 kilometres from the origin, is not.
    pub rotation: [f32; 4],
    pub hour: f32,
    /// The cloud layer as it was, so a replay shows the same clouds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clouds: Option<CloudState>,
    pub frame_time_ms: Option<f64>,
}

/// The cloud settings a frame was captured with.
#[derive(Serialize, Clone, Debug)]
pub struct CloudState {
    pub enabled: bool,
    pub coverage: f32,
    pub wind: [f32; 2],
    pub offset: [f32; 3],
}

#[derive(Serialize)]
struct Meta<'a> {
    fps: f32,
    resolution: [u32; 2],
    frames: &'a [FrameMeta],
}

/// Starts a recording into `dir`, by default `recordings/rec-<unix
/// seconds>` under the working directory; returns the directory. Stops any
/// recording in progress first.
pub fn start_recording(world: &mut World, dir: Option<PathBuf>) -> std::io::Result<PathBuf> {
    if !world.contains_resource::<Recorder>() {
        return Err(std::io::Error::other("no RecordingPlugin in this app"));
    }
    stop_recording(world);
    let dir = dir.unwrap_or_else(|| {
        let seconds = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        PathBuf::from("recordings").join(format!("rec-{seconds}"))
    });
    std::fs::create_dir_all(&dir)?;
    let now = world.resource::<Time>().elapsed_secs_f64();
    let mut recorder = world.resource_mut::<Recorder>();
    recorder.active = Some(Active {
        dir: dir.clone(),
        started: now,
        next_capture: now,
        resolution: [0, 0],
        frames: Vec::new(),
    });
    info!("recording to {}", dir.display());
    Ok(dir)
}

/// Stops the active recording, writing its `meta.json`; returns the
/// directory.
pub fn stop_recording(world: &mut World) -> Option<PathBuf> {
    let fps = world.get_resource::<Recorder>()?.fps;
    let active = world.resource_mut::<Recorder>().active.take()?;
    if let Err(e) = write_meta(&active, fps) {
        error!(
            "could not write {}: {e}",
            active.dir.join("meta.json").display()
        );
    }
    info!(
        "recording stopped: {} frames in {}",
        active.frames.len(),
        active.dir.display()
    );
    Some(active.dir)
}

fn write_meta(active: &Active, fps: f32) -> std::io::Result<()> {
    let meta = Meta {
        fps,
        resolution: active.resolution,
        frames: &active.frames,
    };
    let bytes = serde_json::to_vec_pretty(&meta).map_err(std::io::Error::other)?;
    let partial = active.dir.join(".meta.partial.json");
    std::fs::write(&partial, bytes)?;
    std::fs::rename(partial, active.dir.join("meta.json"))
}

/// Captures a frame when the recording's next capture time has come.
fn record_frame(world: &mut World) {
    let now = world.resource::<Time>().elapsed_secs_f64();
    let fps = match world.resource::<Recorder>().active {
        Some(ref active) if now >= active.next_capture => world.resource::<Recorder>().fps.max(0.1),
        _ => return,
    };
    // Bevy captures one screenshot per target per frame; an explicit
    // screenshot request wins and the recording skips this frame.
    // Screenshots already being captured (read back over the next frames)
    // do not count: waiting for those would capture a frame only every
    // half second or so at high resolutions.
    if world
        .query_filtered::<(), (With<Screenshot>, Without<Capturing>)>()
        .iter(world)
        .next()
        .is_some()
    {
        return;
    }
    let pose = {
        let mut cameras = world.query_filtered::<(&GlobalTransform, &Camera), (With<Camera3d>, Without<crate::VoxelLightingView>)>();
        cameras.iter(world).next().map(|(transform, camera)| {
            (
                transform.translation(),
                transform.forward().as_vec3(),
                transform.rotation(),
                camera.physical_target_size(),
            )
        })
    };
    let Some((position, forward, rotation, size)) = pose else {
        return;
    };
    let hour = world.get_resource::<TimeOfDay>().map_or(0.0, |t| t.hour);
    let clouds = world
        .get_resource::<VoxelClouds>()
        .map(|clouds| CloudState {
            enabled: world
                .get_resource::<VoxelLighting>()
                .is_some_and(|lighting| lighting.clouds),
            coverage: clouds.coverage,
            wind: clouds.wind.to_array(),
            offset: clouds.offset.to_array(),
        });
    let frame_time_ms = world
        .get_resource::<DiagnosticsStore>()
        .and_then(|store| store.get(&FrameTimeDiagnosticsPlugin::FRAME_TIME))
        .and_then(|diagnostic| diagnostic.smoothed());
    let (path, flush) = {
        let mut recorder = world.resource_mut::<Recorder>();
        let active = recorder.active.as_mut().expect("checked above");
        if let Some(size) = size {
            active.resolution = size.to_array();
        }
        let index = active.frames.len() as u32;
        active.frames.push(FrameMeta {
            index,
            time: now - active.started,
            position: position.to_array(),
            look_at: (position + forward).to_array(),
            rotation: rotation.to_array(),
            hour,
            clouds,
            frame_time_ms,
        });
        // Keep the cadence, but never queue a backlog after a stall.
        let interval = 1.0 / fps as f64;
        active.next_capture = (active.next_capture + interval).max(now + interval * 0.5);
        (
            active.dir.join(format!("f{index:04}.png")),
            index % 30 == 29,
        )
    };
    request_screenshot_background(world, path);
    if flush {
        let recorder = world.resource::<Recorder>();
        if let Some(active) = &recorder.active
            && let Err(e) = write_meta(active, recorder.fps)
        {
            error!("could not write recording meta: {e}");
        }
    }
}
