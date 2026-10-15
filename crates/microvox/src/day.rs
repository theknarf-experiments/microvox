//! A simple day cycle: a clock that places the sun and sets the exposure.
//!
//! [`TimeOfDay`] holds the hour. Every directional light with a [`SunCycle`]
//! follows it along a circular path whose noon elevation and orientation the
//! component sets, and every camera with a [`SunExposure`] fades its exposure
//! between a day and a night value as the sun crosses the horizon.

use std::f32::consts::TAU;

use bevy::camera::Exposure;
use bevy::light::DirectionalLight;
use bevy::prelude::*;
use bevy::transform::TransformSystems;

/// The current time as hours since midnight, `0.0..24.0`; noon is `12.0`.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct TimeOfDay {
    pub hour: f32,
}

impl TimeOfDay {
    pub fn new(hour: f32) -> Self {
        Self {
            hour: hour.rem_euclid(24.0),
        }
    }
}

impl Default for TimeOfDay {
    fn default() -> Self {
        Self { hour: 12.0 }
    }
}

/// Makes a directional light follow the [`TimeOfDay`]: the sun rises at 6,
/// peaks at noon, sets at 18 and is lowest at midnight.
#[derive(Component, Clone, Copy, Debug)]
pub struct SunCycle {
    /// Elevation of the sun at noon, in radians.
    pub max_elevation: f32,
    /// Rotation of the sun's path about the vertical axis, in radians. At
    /// zero the sun rises towards -X and stands towards +Z at noon.
    pub azimuth: f32,
}

impl Default for SunCycle {
    fn default() -> Self {
        Self {
            max_elevation: 55f32.to_radians(),
            azimuth: 0.0,
        }
    }
}

impl SunCycle {
    /// Elevation of the sun above the horizon at `hour`, in radians.
    pub fn elevation(&self, hour: f32) -> f32 {
        self.max_elevation * Self::hour_angle(hour).cos()
    }

    /// Unit direction from the scene towards the sun at `hour`.
    pub fn direction(&self, hour: f32) -> Vec3 {
        let h = Self::hour_angle(hour);
        let e = self.elevation(hour);
        Quat::from_rotation_y(self.azimuth)
            * Vec3::new(h.sin() * e.cos(), e.sin(), h.cos() * e.cos())
    }

    /// Angle along the sun's path: zero at noon, a full turn per day.
    fn hour_angle(hour: f32) -> f32 {
        (hour / 24.0 - 0.5) * TAU
    }
}

/// Fades a camera's exposure between night and day as the sun rises and
/// sets.
#[derive(Component, Clone, Copy, Debug)]
pub struct SunExposure {
    /// EV100 with the sun well below the horizon.
    pub night_ev100: f32,
    /// EV100 with the sun well above the horizon.
    pub day_ev100: f32,
}

impl Default for SunExposure {
    fn default() -> Self {
        Self {
            night_ev100: 2.5,
            day_ev100: 13.0,
        }
    }
}

impl SunExposure {
    /// Exposure for a sun at `elevation` radians.
    pub fn ev100(&self, elevation: f32) -> f32 {
        // Twilight runs from a few degrees below the horizon to a few above.
        let t = ((elevation + 6f32.to_radians()) / 14f32.to_radians()).clamp(0.0, 1.0);
        let t = t * t * (3.0 - 2.0 * t);
        self.night_ev100 + (self.day_ev100 - self.night_ev100) * t
    }
}

/// Adds the day cycle. The app inserts [`TimeOfDay`] to pick the start.
pub struct DayCyclePlugin;

impl Plugin for DayCyclePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<TimeOfDay>().add_systems(
            PostUpdate,
            (orient_sun, set_sun_exposure).before(TransformSystems::Propagate),
        );
    }
}

fn orient_sun(
    time: Res<TimeOfDay>,
    mut suns: Query<(Ref<SunCycle>, &mut Transform), With<DirectionalLight>>,
) {
    for (cycle, mut transform) in &mut suns {
        if !(time.is_changed() || cycle.is_changed()) {
            continue;
        }
        *transform =
            Transform::from_translation(cycle.direction(time.hour)).looking_at(Vec3::ZERO, Vec3::Y);
    }
}

fn set_sun_exposure(
    time: Res<TimeOfDay>,
    suns: Query<Ref<SunCycle>>,
    mut cameras: Query<(Ref<SunExposure>, &mut Exposure)>,
) {
    let Some(cycle) = suns.iter().next() else {
        return;
    };
    let elevation = cycle.elevation(time.hour);
    for (sun_exposure, mut exposure) in &mut cameras {
        if !(time.is_changed() || cycle.is_changed() || sun_exposure.is_changed()) {
            continue;
        }
        exposure.ev100 = sun_exposure.ev100(elevation);
    }
}
