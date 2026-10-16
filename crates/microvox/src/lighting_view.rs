//! Lighting views: low-resolution cameras that sample the light cache
//! around the player, so faces are lit before they come on screen.
//!
//! The light cache is filled by the sampling pass, which only sees what a
//! camera's G-buffer shows. Without help, turning around reveals a screen
//! of faces the cache has never sampled: they show unshadowed lamps and an
//! unoccluded sky for a few frames and then darken as samples arrive, which
//! a moving player sees as lighting pumping bright-then-dark.
//!
//! A lighting view is a small square camera that follows its owner and,
//! one frame in `VoxelLighting::lighting_view_period`, turns to the next of
//! the directions the owner is not looking (behind, then either side) and
//! samples what it sees. It traces its G-buffer (one primary ray per pixel,
//! `voxel_probe.wesl`) instead of drawing bricks, picks cache levels with
//! its owner's pixel scale so it warms the cells the owner will read when
//! it turns, and queues its rays into the owner's trace buffers, which the
//! owner traces and resolves with its own. Its colour is never shaded or
//! shown.

use bevy::camera::{CameraOutputMode, RenderTarget};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::light::EnvironmentMapLight;
use bevy::light::cluster::{ClusterConfig, ClusterFarZMode, ClusterZConfig, GlobalClusterSettings};
use bevy::prelude::*;
use bevy::render::RenderApp;
use bevy::render::camera::TemporalJitter;
use bevy::render::extract_component::ExtractComponent;
use bevy::render::render_resource::{TextureFormat, TextureUsages};
use bevy::render::view::DebandDither;

use crate::render::VoxelLighting;

/// Marks a lighting view and names the camera it follows.
#[derive(Component, ExtractComponent, Clone, Copy, Debug)]
#[extract_app(RenderApp)]
pub struct VoxelLightingView {
    /// The camera this view samples around.
    pub owner: Entity,
    /// Whether the view draws and samples this frame (one frame in
    /// `VoxelLighting::lighting_view_period`). The camera itself stays
    /// active: toggling a Bevy camera re-creates its render state.
    pub sampling: bool,
}

/// Vertical (and horizontal: the target is square) field of view.
const FOV_DEGREES: f32 = 110.0;
/// Yaw offsets from the owner's heading the view turns through, one per
/// frame: behind, then either side. With the owner's own view in front
/// that covers the full circle.
const YAW_OFFSETS_DEGREES: [f32; LIGHTING_VIEW_DIRECTIONS] = [180.0, 90.0, -90.0];
/// Directions a lighting view turns through.
pub(crate) const LIGHTING_VIEW_DIRECTIONS: usize = 3;

/// Far end of a lighting view's light clusters. Bevy's default puts the
/// last cluster slice at the farthest light seen the frame before, which
/// for a view that turns to a new direction every time it samples is the
/// wrong direction's: lights past it would be missing from the view's
/// clusters, and its samples would leave them out of the cache cells (and
/// their stand-ins) it writes.
const CLUSTER_FAR_Z: f32 = 1000.0;

/// Starts Bevy's GPU light clustering with room for the lighting views'
/// wide clusters. Bevy grows the lists when they overflow, but the frames
/// before it does are lit with lights missing, which the light cache would
/// average in.
pub(crate) fn raise_cluster_capacity(settings: Option<ResMut<GlobalClusterSettings>>) {
    let Some(mut settings) = settings else {
        return;
    };
    if let Some(gpu) = settings.gpu_clustering.as_mut() {
        gpu.initial_z_slice_list_capacity = gpu.initial_z_slice_list_capacity.max(8192);
        gpu.initial_index_list_capacity = gpu.initial_index_list_capacity.max(1 << 20);
    }
}

/// Spawns, moves and removes lighting views so every 3D camera that is not
/// one itself has one while `VoxelLighting::lighting_view_size` is non-zero.
#[allow(clippy::type_complexity)]
pub(crate) fn sync_lighting_views(
    mut commands: Commands,
    lighting: Res<VoxelLighting>,
    mut images: ResMut<Assets<Image>>,
    owners: Query<
        (Entity, &Transform, &Camera, Option<&EnvironmentMapLight>),
        (With<Camera3d>, Without<VoxelLightingView>),
    >,
    mut views: Query<(
        Entity,
        &mut VoxelLightingView,
        &mut Transform,
        &mut Camera,
        &mut TemporalJitter,
        Option<&EnvironmentMapLight>,
    )>,
    mut frame: Local<u32>,
) {
    *frame = frame.wrapping_add(1);
    let size = lighting.lighting_view_size;
    // The view samples one frame in `period`, turning to its next
    // direction each time.
    let period = lighting.lighting_view_period.max(1);
    let active = frame.is_multiple_of(period);
    let turn = (*frame / period) as usize;
    let direction = turn % LIGHTING_VIEW_DIRECTIONS;
    let yaw = YAW_OFFSETS_DEGREES[direction].to_radians();
    let mut served = Vec::new();
    // Each turn shifts the view's pixel grid (R2 sequence), so over a few
    // turns its rays land on every cell around the player rather than on
    // the same few under its pixel centres.
    let jitter = {
        let n = turn as f32;
        Vec2::new((n * 0.754_877_7).fract(), (n * 0.569_840_3).fract()) - 0.5
    };
    for (entity, mut view, mut transform, mut camera, mut temporal_jitter, environment) in
        &mut views
    {
        temporal_jitter.offset = jitter;
        let Ok((owner, owner_transform, owner_camera, owner_environment)) = owners.get(view.owner)
        else {
            commands.entity(entity).despawn();
            continue;
        };
        if size == 0 {
            commands.entity(entity).despawn();
            continue;
        }
        served.push(owner);
        camera.is_active = owner_camera.is_active;
        view.sampling = active;
        transform.translation = owner_transform.translation;
        transform.rotation = Quat::from_rotation_y(yaw) * owner_transform.rotation;
        // The sampling pass reads the sky's environment map for bounce
        // rays that land on faces, so the view carries its owner's.
        match (owner_environment, environment) {
            (Some(light), Some(own)) if own.diffuse_map == light.diffuse_map => {}
            (Some(light), _) => {
                commands.entity(entity).insert(light.clone());
            }
            (None, Some(_)) => {
                commands.entity(entity).remove::<EnvironmentMapLight>();
            }
            (None, None) => {}
        }
    }
    if size == 0 {
        return;
    }
    for (owner, owner_transform, owner_camera, environment) in &owners {
        if served.contains(&owner) {
            continue;
        }
        let image = Image::new_target_texture(size, size, TextureFormat::Rgba8UnormSrgb, None);
        let mut view = commands.spawn((
            // The voxel passes read the depth buffer as a texture.
            Camera3d {
                depth_texture_usages: (TextureUsages::RENDER_ATTACHMENT
                    | TextureUsages::TEXTURE_BINDING)
                    .into(),
                ..default()
            },
            Camera {
                order: owner_camera.order - 1,
                is_active: owner_camera.is_active,
                // Nothing reads the view's colour. (Bevy drops the view of a
                // skipped camera that clears, so it does not clear.)
                output_mode: CameraOutputMode::Skip,
                clear_color: ClearColorConfig::None,
                ..default()
            },
            RenderTarget::Image(images.add(image).into()),
            Projection::Perspective(PerspectiveProjection {
                fov: FOV_DEGREES.to_radians(),
                ..default()
            }),
            ClusterConfig::FixedZ {
                total: 4096,
                z_slices: 24,
                z_config: ClusterZConfig {
                    first_slice_depth: 5.0,
                    far_z_mode: ClusterFarZMode::Constant(CLUSTER_FAR_Z),
                },
                dynamic_resizing: true,
            },
            TemporalJitter { offset: jitter },
            Msaa::Off,
            Tonemapping::None,
            DebandDither::Disabled,
            Transform::from_translation(owner_transform.translation)
                .with_rotation(Quat::from_rotation_y(yaw) * owner_transform.rotation),
            VoxelLightingView {
                owner,
                sampling: active,
            },
            Name::new("microvox lighting view"),
        ));
        if let Some(light) = environment {
            view.insert(light.clone());
        }
    }
}
