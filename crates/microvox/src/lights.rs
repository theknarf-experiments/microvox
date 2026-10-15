//! Point lights that come with a voxel scene.
//!
//! `.vox` files cannot hold lights, so the voxelizer writes the point lights
//! of a glTF scene (its `KHR_lights_punctual` extension) to a `.lights.json`
//! file next to the `.vox`. [`VoxLights`] loads that file and
//! [`VoxelVolumeLights`] spawns its lights as children of a voxel volume,
//! positioned in the volume's voxel grid so they land on the lamps however
//! the volume is placed or scaled.

use core::fmt;
use std::f32::consts::PI;

use bevy::asset::{AssetLoader, LoadContext, io::Reader};
use bevy::light::PointLight;
use bevy::prelude::*;
use serde::Deserialize;

use crate::render::VoxelWorld;

/// Point lights of a scene, in the coordinates of its voxel grid.
#[derive(Asset, TypePath, Debug, Clone, Deserialize)]
pub struct VoxLights {
    /// Voxel size the scene was voxelized at, in meters.
    pub voxel_size: f32,
    pub lights: Vec<VoxPointLight>,
}

/// One point light, as in glTF: linear colour, intensity in candela and an
/// optional cutoff range in meters.
#[derive(Debug, Clone, Deserialize)]
pub struct VoxPointLight {
    #[serde(default)]
    pub name: String,
    /// Position in voxels from the grid's minimum corner, Y up.
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    #[serde(default)]
    pub range: Option<f32>,
}

/// Loads `.lights.json` files written by the voxelizer.
#[derive(Default, TypePath)]
pub struct VoxLightsLoader;

impl AssetLoader for VoxLightsLoader {
    type Asset = VoxLights;
    type Settings = ();
    type Error = VoxLightsLoadError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &(),
        _load_context: &mut LoadContext<'_>,
    ) -> Result<VoxLights, VoxLightsLoadError> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    fn extensions(&self) -> &[&str] {
        &["lights.json"]
    }
}

#[derive(Debug)]
pub enum VoxLightsLoadError {
    Io(std::io::Error),
    Parse(serde_json::Error),
}

impl fmt::Display for VoxLightsLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "could not read lights file: {e}"),
            Self::Parse(e) => write!(f, "could not parse lights file: {e}"),
        }
    }
}

impl std::error::Error for VoxLightsLoadError {}

impl From<std::io::Error> for VoxLightsLoadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for VoxLightsLoadError {
    fn from(e: serde_json::Error) -> Self {
        Self::Parse(e)
    }
}

/// Spawns the lights of a [`VoxLights`] asset as point lights under this
/// voxel volume once the asset has loaded.
#[derive(Component, Clone)]
pub struct VoxelVolumeLights {
    pub lights: Handle<VoxLights>,
    /// Emitting radius of each light in world units. Visibility rays stop
    /// this far before the light, so a bulb modelled inside its own lamp
    /// housing still lights the street around it.
    pub radius: f32,
    /// Multiplier on the file's intensities.
    pub intensity_scale: f32,
    /// Cutoff range in world units for lights whose file entry has none.
    pub default_range: f32,
    /// Smallest cutoff range in world units. Scene files often carry ranges
    /// tuned for a tight light budget that would clip the falloff visibly.
    pub min_range: f32,
}

impl VoxelVolumeLights {
    pub fn new(lights: Handle<VoxLights>) -> Self {
        Self {
            lights,
            radius: 0.25,
            intensity_scale: 1.0,
            default_range: 20.0,
            min_range: 12.0,
        }
    }
}

/// Marks a volume whose lights have been spawned.
#[derive(Component)]
pub struct VolumeLightsSpawned;

pub(crate) fn spawn_volume_lights(
    mut commands: Commands,
    assets: Res<Assets<VoxLights>>,
    voxel_world: Res<VoxelWorld>,
    volumes: Query<(Entity, &VoxelVolumeLights), Without<VolumeLightsSpawned>>,
) {
    for (entity, volume_lights) in &volumes {
        let Some(lights) = assets.get(&volume_lights.lights) else {
            continue;
        };
        commands
            .entity(entity)
            .insert(VolumeLightsSpawned)
            .with_children(|parent| {
                for light in &lights.lights {
                    let [r, g, b] = light.color;
                    parent.spawn((
                        PointLight {
                            color: Color::linear_rgb(r, g, b),
                            // Candela to lumens over the full sphere.
                            intensity: light.intensity * volume_lights.intensity_scale * 4.0 * PI,
                            range: light.range.map_or(volume_lights.default_range, |r| {
                                r.max(volume_lights.min_range)
                            }),
                            radius: volume_lights.radius,
                            // Point light shadows are traced by the renderer.
                            shadow_maps_enabled: false,
                            ..default()
                        },
                        Transform::from_translation(
                            Vec3::from(light.position) * voxel_world.voxel_size,
                        ),
                        Name::new(light.name.clone()),
                    ));
                }
            });
        info!(
            "spawned {} scene lights for {:?}",
            lights.lights.len(),
            volume_lights.lights.path()
        );
    }
}
