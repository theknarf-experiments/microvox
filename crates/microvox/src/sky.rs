//! Freezes static sky lighting.
//!
//! Bevy's `AtmosphereEnvironmentMapLight` renders the atmosphere into a
//! cubemap and filters it into diffuse and specular environment maps *every
//! frame*, which costs several milliseconds even though nothing changes while
//! the sun stands still. [`StaticSkyLight`] lets that run for a few frames,
//! then swaps the atmosphere light for the plain `EnvironmentMapLight` it
//! produced, so the filtered maps are simply reused. Whenever a directional
//! light moves or changes, the atmosphere light is put back until the maps
//! have caught up, and then frozen again.
//!
//! One more step is needed because Bevy's extraction never removes the
//! render-world components it inserted while generating (the atmosphere
//! probe and the `RenderEnvironmentMap` filtering driver), so their compute
//! passes would keep running every frame regardless, and on tile-based GPUs
//! every render-to-compute switch is a full flush. A render-world system
//! drops those components once the generator is gone; the atmosphere probe
//! types are private to Bevy, so they are removed by registered name.
//!
//! The warmup is counted in frames where every pipeline the renderer had
//! queued was compiled. The probe and filtering passes skip silently until
//! their compute pipelines are ready, which at startup takes longer than a
//! handful of frames, so counting plain frames would freeze an empty map.

use bevy::light::{
    AtmosphereEnvironmentMapLight, DirectionalLight, EnvironmentMapLight,
    GeneratedEnvironmentMapLight,
};
use bevy::pbr::generate::{
    GeneratorBindGroups, IntermediateTextures, RenderEnvironmentMap,
    extract_generated_environment_map_entities,
};
use bevy::prelude::*;
use bevy::render::render_resource::PipelineCache;
use bevy::render::sync_world::RenderEntity;
use bevy::render::{Extract, ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems};

/// Marks a camera whose atmosphere environment-map light should be computed
/// once and kept, instead of regenerated every frame.
#[derive(Component, Clone)]
pub struct StaticSkyLight {
    /// Frames to let the generation run after a (re)start before freezing,
    /// so the render and filter passes have both completed.
    pub warmup_frames: u32,
    frames_generated: u32,
    /// The atmosphere light removed while frozen, kept for regeneration.
    frozen_light: Option<AtmosphereEnvironmentMapLight>,
    /// Sun state the frozen maps were generated for.
    sun: Vec<SunState>,
}

/// What matters about a directional light for the sky's environment map.
#[derive(Clone, Copy, PartialEq)]
struct SunState {
    direction: Vec3,
    color: Vec3,
    illuminance: f32,
}

impl SunState {
    fn approx_eq(&self, other: &Self) -> bool {
        self.direction.abs_diff_eq(other.direction, 1e-4)
            && self.color.abs_diff_eq(other.color, 1e-4)
            && (self.illuminance - other.illuminance).abs()
                <= 1e-3 * self.illuminance.abs().max(1.0)
    }
}

impl Default for StaticSkyLight {
    fn default() -> Self {
        Self {
            warmup_frames: 4,
            frames_generated: 0,
            frozen_light: None,
            sun: Vec::new(),
        }
    }
}

impl StaticSkyLight {
    /// Whether the sky light is currently frozen.
    pub fn is_frozen(&self) -> bool {
        self.frozen_light.is_some()
    }
}

/// Adds the [`StaticSkyLight`] behavior.
pub struct StaticSkyLightPlugin;

impl Plugin for StaticSkyLightPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PipelinesReadyFrames>().add_systems(
            PostUpdate,
            (refresh_sky_light_on_sun_change, freeze_sky_light).chain(),
        );
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_resource::<PipelinesReadyFrames>()
                .add_systems(
                    ExtractSchedule,
                    (
                        remove_stale_render_environment_maps
                            .after(extract_generated_environment_map_entities),
                        report_pipelines_ready,
                    ),
                )
                .add_systems(Render, count_pipelines_ready.in_set(RenderSystems::Cleanup));
        }
    }
}

/// Consecutive rendered frames in which no queued pipeline was still
/// compiling, so every pass that wanted to run did. Counted in the render
/// world and copied to the main world each frame.
#[derive(Resource, Default, Clone, Copy)]
struct PipelinesReadyFrames(u32);

fn count_pipelines_ready(
    pipeline_cache: Res<PipelineCache>,
    mut ready: ResMut<PipelinesReadyFrames>,
) {
    ready.0 = if pipeline_cache.waiting_pipelines().next().is_none() {
        ready.0.saturating_add(1)
    } else {
        0
    };
}

fn report_pipelines_ready(ready: Res<PipelinesReadyFrames>, mut main_world: ResMut<MainWorld>) {
    main_world.insert_resource(*ready);
}

/// Static-sky cameras and whether they are currently generating.
type SkyCameras = Query<
    'static,
    'static,
    (RenderEntity, Has<GeneratedEnvironmentMapLight>),
    With<StaticSkyLight>,
>;

/// Render-world components Bevy leaves behind after an atmosphere environment
/// map light is removed, by type name (they are not public).
const STALE_ATMOSPHERE_COMPONENTS: [&str; 3] = [
    "bevy_pbr::atmosphere::environment::AtmosphereEnvironmentMap",
    "bevy_pbr::atmosphere::environment::AtmosphereProbeTextures",
    "bevy_pbr::atmosphere::environment::AtmosphereProbeBindGroups",
];

/// Removes the render-world generation leftovers for cameras whose generator
/// is gone; Bevy only ever inserts them.
fn remove_stale_render_environment_maps(
    mut commands: Commands,
    cameras: Extract<SkyCameras>,
    components: &bevy::ecs::component::Components,
) {
    let stale_ids: Vec<_> = components
        .iter_registered()
        .filter(|(_, info)| {
            let name = format!("{}", info.name());
            STALE_ATMOSPHERE_COMPONENTS.contains(&name.as_str())
        })
        .map(|(id, _)| id)
        .collect();
    for (render_entity, generating) in &cameras {
        if generating {
            continue;
        }
        let Ok(mut entity) = commands.get_entity(render_entity) else {
            continue;
        };
        entity.remove::<(
            RenderEnvironmentMap,
            IntermediateTextures,
            GeneratorBindGroups,
        )>();
        for id in &stale_ids {
            entity.remove_by_id(*id);
        }
    }
}

/// Restarts generation when a directional light actually moves or changes.
/// Values are compared rather than relying on change detection, since Bevy's
/// own systems touch light components every frame.
fn refresh_sky_light_on_sun_change(
    mut commands: Commands,
    suns: Query<(&DirectionalLight, &GlobalTransform)>,
    mut cameras: Query<(Entity, &mut StaticSkyLight)>,
) {
    let current: Vec<SunState> = suns
        .iter()
        .map(|(light, transform)| SunState {
            direction: transform.back().as_vec3(),
            color: light.color.to_linear().to_vec3(),
            illuminance: light.illuminance,
        })
        .collect();
    for (entity, mut sky) in &mut cameras {
        let unchanged = sky.sun.len() == current.len()
            && sky.sun.iter().zip(&current).all(|(a, b)| a.approx_eq(b));
        if unchanged {
            continue;
        }
        sky.sun = current.clone();
        if let Some(light) = sky.frozen_light.take() {
            // Bevy only generates for cameras without an EnvironmentMapLight,
            // so drop the frozen result before putting the generator back.
            commands
                .entity(entity)
                .remove::<EnvironmentMapLight>()
                .insert(light);
        }
        sky.frames_generated = 0;
    }
}

/// After the warmup, replaces the per-frame generator with its result.
fn freeze_sky_light(
    mut commands: Commands,
    ready: Res<PipelinesReadyFrames>,
    mut cameras: Query<(
        Entity,
        &mut StaticSkyLight,
        &AtmosphereEnvironmentMapLight,
        Option<&EnvironmentMapLight>,
    )>,
) {
    for (entity, mut sky, atmosphere_light, result) in &mut cameras {
        let Some(result) = result else {
            continue;
        };
        if ready.0 == 0 {
            // A pipeline is still compiling, so the generation passes may
            // have been skipped; start the warmup over.
            sky.frames_generated = 0;
            continue;
        }
        if sky.frames_generated < sky.warmup_frames {
            sky.frames_generated += 1;
            continue;
        }
        // Removing the atmosphere light makes Bevy drop its cubemap, generator
        // and result; re-inserting the result keeps the filtered maps alive.
        sky.frozen_light = Some(atmosphere_light.clone());
        let mut entity_commands = commands.entity(entity);
        entity_commands.remove::<AtmosphereEnvironmentMapLight>();
        entity_commands.insert(result.clone());
    }
}
