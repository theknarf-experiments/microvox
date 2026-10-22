//! A feet-origin capsule controller, driven at a fixed timestep by the caller.
use super::{from_box3d, to_box3d};
use bevy::prelude::*;
use box3d::{CollisionPlane, MoverCapsule, QueryFilter};

pub const EYE_HEIGHT: f32 = 1.62;
const RADIUS: f32 = 0.3;
const HEIGHT: f32 = 1.8;
const STEP_HEIGHT: f32 = 0.35;
const GROUND_PROBE: f32 = 0.025;

#[derive(Clone, Debug)]
pub struct CharacterController {
    pub position: Vec3,
    pub velocity: Vec3,
    pub grounded: bool,
    planes: Vec<CollisionPlane>,
}

impl CharacterController {
    pub fn new(feet: Vec3) -> Self {
        Self {
            position: feet,
            velocity: Vec3::ZERO,
            grounded: false,
            planes: Vec::with_capacity(64),
        }
    }

    pub fn eye_position(&self) -> Vec3 {
        self.position + Vec3::Y * EYE_HEIGHT
    }

    /// `direction` is a world-space horizontal wish direction. `jump` is an
    /// edge, not a held button. Call at a fixed rate (the example uses 120 Hz).
    pub fn step(
        &mut self,
        world: &box3d::World,
        direction: Vec3,
        sprint: bool,
        jump: bool,
        dt: f32,
    ) {
        let was_grounded = self.ground(world).is_some() && self.velocity.y <= 0.0;
        self.grounded = was_grounded;
        let wish = Vec3::new(direction.x, 0.0, direction.z).normalize_or_zero();
        let desired = wish * if sprint { 6.0 } else { 3.0 };
        let horizontal = Vec3::new(self.velocity.x, 0.0, self.velocity.z);
        let next = horizontal.move_towards(desired, if was_grounded { 30.0 } else { 8.0 } * dt);
        self.velocity.x = next.x;
        self.velocity.z = next.z;
        let jumping = jump && was_grounded;
        if jumping {
            self.velocity.y = 5.5;
        } else if was_grounded {
            self.velocity.y = 0.0;
        } else {
            self.velocity.y = (self.velocity.y - 20.0 * dt).max(-40.0);
        }

        let start = self.position;
        let translation = self.velocity * dt;
        let mut pos = self.slide(world, start, translation);
        let horizontal_delta = Vec3::new(translation.x, 0.0, translation.z);
        let progress = |p: Vec3| Vec3::new(p.x - start.x, 0.0, p.z - start.z).length_squared();
        if was_grounded && !jumping && progress(pos) < horizontal_delta.length_squared() * 0.9 {
            let up = Vec3::Y * STEP_HEIGHT;
            let raised = start + up * self.cast(world, start, up);
            // Reach over the rounded foot to find support on the tread. A
            // single tick's travel can land on the steep rim of a curb and
            // repeatedly fall back against it at walking speed.
            let across = self.slide(world, raised, horizontal_delta + wish * RADIUS);
            let down = Vec3::Y * -(STEP_HEIGHT + GROUND_PROBE);
            let down_fraction = self.cast(world, across, down);
            let candidate = across + down * down_fraction;
            if progress(candidate) > progress(pos) + 1e-6
                && down_fraction < 1.0
                && candidate.y > start.y + 0.001
                && self.ground_at(world, candidate).is_some()
            {
                pos = candidate;
            }
        }
        // Follow descending stairs, but do not snap a jump back onto the floor.
        if was_grounded && !jumping && self.ground_at(world, pos).is_none() {
            let down = Vec3::Y * -STEP_HEIGHT;
            let candidate = pos + down * self.cast(world, pos, down);
            if self.ground_at(world, candidate).is_some() {
                pos = candidate;
            }
        }
        self.position = pos;
        self.gather(world, pos, 0.0);
        // Solve once at rest too, so clip_vector sees the active pushes.
        let correction = from_box3d(box3d::solve_planes(box3d::Vec3::ZERO, &mut self.planes));
        self.position += correction;
        self.velocity = from_box3d(box3d::clip_vector(to_box3d(self.velocity), &self.planes));
        self.grounded = self.velocity.y <= 0.0 && self.ground(world).is_some();
        if self.grounded {
            self.velocity.y = 0.0;
        }
    }

    /// Check that a proposed spawn has capsule clearance.
    pub fn has_clearance(world: &box3d::World, position: Vec3) -> bool {
        let capsule = capsule(0.0);
        let mut clear = true;
        world.collide_mover(
            to_box3d(position),
            capsule.points(),
            capsule.radius,
            QueryFilter::default(),
            |_, p| {
                if p.plane.offset > 0.01 {
                    clear = false;
                }
                true
            },
        );
        clear
    }

    fn cast(&self, world: &box3d::World, position: Vec3, delta: Vec3) -> f32 {
        let capsule = capsule(0.0);
        world.cast_mover(
            to_box3d(position),
            capsule.points(),
            capsule.radius,
            to_box3d(delta),
            QueryFilter::default(),
        )
    }

    fn gather(&mut self, world: &box3d::World, position: Vec3, extra: f32) {
        self.planes.clear();
        let capsule = capsule(extra);
        world.collide_mover(
            to_box3d(position),
            capsule.points(),
            capsule.radius,
            QueryFilter::default(),
            |_, p| {
                self.planes.push(CollisionPlane::rigid(p.plane));
                self.planes.len() < 128
            },
        );
    }

    fn slide(&mut self, world: &box3d::World, mut pos: Vec3, translation: Vec3) -> Vec3 {
        let count = (translation.length() / 0.15).ceil().max(1.0) as usize;
        for _ in 0..count {
            let target = pos + translation / count as f32;
            for _ in 0..6 {
                self.gather(world, pos, 0.0);
                let delta = from_box3d(box3d::solve_planes(
                    to_box3d(target - pos),
                    &mut self.planes,
                ));
                let motion = delta * self.cast(world, pos, delta);
                pos += motion;
                if motion.length_squared() < 1e-8 {
                    break;
                }
            }
        }
        pos
    }

    fn ground(&self, world: &box3d::World) -> Option<f32> {
        self.ground_at(world, self.position)
    }

    fn ground_at(&self, world: &box3d::World, position: Vec3) -> Option<f32> {
        let probe = capsule(GROUND_PROBE);
        let mut gap = None;
        world.collide_mover(
            to_box3d(position),
            probe.points(),
            probe.radius,
            QueryFilter::default(),
            |_, p| {
                if p.plane.normal.y >= 0.7 && p.point.y <= RADIUS {
                    gap = Some((GROUND_PROBE - p.plane.offset).max(0.0));
                }
                true
            },
        );
        gap
    }
}

fn capsule(extra: f32) -> MoverCapsule {
    MoverCapsule::new(
        to_box3d(Vec3::Y * RADIUS),
        to_box3d(Vec3::Y * (HEIGHT - RADIUS)),
        RADIUS + extra,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use box3d::{BodyDef, ShapeDef};
    const DT: f32 = 1.0 / 120.0;

    fn floor(world: &box3d::World) {
        world
            .spawn_body(BodyDef::static_at(to_box3d(Vec3::new(0.0, -0.5, 0.0))))
            .create_box(to_box3d(Vec3::new(20.0, 0.5, 20.0)), ShapeDef::default());
    }

    #[test]
    fn falls_lands_walks_and_jumps_without_sinking() {
        let world = box3d::World::new(box3d::Vec3::ZERO);
        floor(&world);
        let mut player = CharacterController::new(Vec3::new(0.0, 3.0, 0.0));
        for _ in 0..360 {
            player.step(&world, Vec3::ZERO, false, false, DT);
        }
        assert!(player.grounded, "{player:?}");
        assert!(player.position.y.abs() < 0.03, "{player:?}");
        for _ in 0..120 {
            player.step(&world, Vec3::X, false, false, DT);
        }
        assert!(player.position.x > 2.5, "{player:?}");
        player.step(&world, Vec3::ZERO, false, true, DT);
        for _ in 0..20 {
            player.step(&world, Vec3::ZERO, false, false, DT);
        }
        assert!(player.position.y > 0.5 && !player.grounded, "{player:?}");
        for _ in 0..300 {
            player.step(&world, Vec3::ZERO, false, false, DT);
        }
        assert!(
            player.grounded && player.position.y.abs() < 0.03,
            "{player:?}"
        );
    }

    #[test]
    fn slides_against_walls_and_stops_at_ceilings() {
        let world = box3d::World::new(box3d::Vec3::ZERO);
        floor(&world);
        world
            .spawn_body(BodyDef::static_at(to_box3d(Vec3::new(2.0, 2.0, 0.0))))
            .create_box(to_box3d(Vec3::new(0.1, 2.0, 20.0)), ShapeDef::default());
        world
            .spawn_body(BodyDef::static_at(to_box3d(Vec3::new(0.0, 2.3, 0.0))))
            .create_box(to_box3d(Vec3::new(20.0, 0.1, 20.0)), ShapeDef::default());
        let mut player = CharacterController::new(Vec3::ZERO);
        for _ in 0..240 {
            player.step(&world, Vec3::new(1.0, 0.0, 1.0), true, false, DT);
        }
        assert!(
            player.position.x < 1.65 && player.position.z > 5.0,
            "{player:?}"
        );
        player.step(&world, Vec3::ZERO, false, true, DT);
        for _ in 0..15 {
            player.step(&world, Vec3::ZERO, false, false, DT);
        }
        assert!(player.position.y < 0.45, "{player:?}");
    }

    #[test]
    fn climbs_small_steps_but_not_tall_obstacles() {
        for (height, crosses) in [(0.2, true), (0.8, false)] {
            let world = box3d::World::new(box3d::Vec3::ZERO);
            floor(&world);
            world
                .spawn_body(BodyDef::static_at(to_box3d(Vec3::new(
                    2.0,
                    height / 2.0,
                    0.0,
                ))))
                .create_box(
                    to_box3d(Vec3::new(0.5, height / 2.0, 3.0)),
                    ShapeDef::default(),
                );
            let mut player = CharacterController::new(Vec3::ZERO);
            for _ in 0..240 {
                player.step(&world, Vec3::X, false, false, DT);
            }
            assert_eq!(
                player.position.x > 3.0,
                crosses,
                "height {height}: {player:?}"
            );
        }
    }
}
