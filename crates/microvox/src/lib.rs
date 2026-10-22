//! Microvox: a mesh-shader based renderer for small-scale voxel worlds.
//!
//! The library owns everything needed to render voxel data with task and
//! mesh shaders on Bevy 0.20: a MagicaVoxel `.vox` asset loader, a chunker
//! that turns dense voxel grids into padded 32³ chunks with per-brick face
//! counts, and the render-world plumbing that uploads chunks and dispatches
//! one task workgroup per chunk.
//!
//! Mesh shaders are an optional wgpu feature, so the app has to request them
//! when it configures Bevy's render plugin. Use [`render_plugin`] for that:
//!
//! ```ignore
//! App::new()
//!     .add_plugins((DefaultPlugins.set(microvox::render_plugin()), MicrovoxPlugin))
//!     .run();
//! ```

mod chunk;
mod clouds;
pub mod day;
pub mod edit;
mod lighting_view;
pub mod lights;
pub mod offscreen;
#[cfg(feature = "physics")]
pub mod physics;
pub mod recording;
#[cfg(feature = "remote")]
pub mod remote;
mod render;
pub mod sky;
mod vox;

use bevy::prelude::*;
use bevy::render::RenderPlugin;
use bevy::render::settings::{RenderCreation, WgpuFeatures, WgpuSettings};

pub use chunk::{BRICK_SIZE, CHUNK_SIZE, ChunkData, chunk_model, chunk_model_at, chunk_model_with};
pub use clouds::{CLOUD_PERIOD, VoxelClouds};
pub use day::{DayCyclePlugin, SunCycle, SunExposure, TimeOfDay};
pub use lighting_view::VoxelLightingView;
pub use lights::{
    VoxLights, VoxLightsLoader, VoxPointLight, VoxelLightAttachment, VoxelVolumeLights,
};
pub use offscreen::{
    OffscreenPlugin, OffscreenTarget, request_screenshot, request_screenshot_background,
};
pub use recording::{Recorder, RecordingPlugin, start_recording, stop_recording};
#[cfg(feature = "remote")]
pub use remote::RemoteControlPlugin;
pub use render::{VolumeStats, VoxelLighting, VoxelVolume, VoxelWorld};
pub use sky::{StaticSkyLight, StaticSkyLightPlugin};
pub use vox::{BLOCK_SIZE, NO_GLASS, VoxLoadError, VoxLoader, VoxModel};

/// Render a volume with continuous rigid transforms and the shared voxel
/// lighting/glass shaders. Physics uses this path for dynamic bodies.
#[derive(Component, Default)]
pub struct VoxelObject;

/// A test platform or protected volume still stops rays but cannot be carved.
#[derive(Component, Default)]
pub struct VoxelIndestructible;

/// Geometry changes and physics synchronization finish before render preparation.
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoxelSystems {
    Physics,
    Prepare,
}

/// Adds Microvox functionality to a Bevy application.
///
/// Must be added after `DefaultPlugins`, and the render plugin must enable
/// mesh shaders (see [`render_plugin`]).
pub struct MicrovoxPlugin;

impl Plugin for MicrovoxPlugin {
    fn build(&self, app: &mut App) {
        app.init_asset::<VoxModel>()
            .init_asset_loader::<VoxLoader>()
            .init_asset::<VoxLights>()
            .init_asset_loader::<VoxLightsLoader>()
            .add_systems(Update, lights::spawn_volume_lights)
            .add_systems(
                PostUpdate,
                lights::attach_volume_lights
                    .after(bevy::transform::TransformSystems::Propagate)
                    .before(VoxelSystems::Physics),
            )
            .add_plugins(render::VoxelRenderPlugin);
    }
}

/// A [`RenderPlugin`] configured with the wgpu features and limits that mesh
/// shaders require. Pass it to `DefaultPlugins.set(...)`.
pub fn render_plugin() -> RenderPlugin {
    let mut settings = WgpuSettings::default();
    settings.features |= WgpuFeatures::EXPERIMENTAL_MESH_SHADER | WgpuFeatures::PASSTHROUGH_SHADERS;
    settings.limits = settings
        .limits
        .using_recommended_minimum_mesh_shader_values();
    RenderPlugin {
        render_creation: RenderCreation::Automatic(Box::new(settings)),
        ..default()
    }
}
