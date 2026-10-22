//! Small sandbox equipment API, shared by local input and headless commands.
//! Gun: small hitscan cuts. TNT: a physical thrown charge with a timed fuse.
use super::{PhysicsStep, VoxelDebris, VoxelPhysics, to_box3d};
use crate::{VoxModel, VoxelVolume};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EquipmentItem {
    #[default]
    Gun,
    Tnt,
}

#[derive(Resource, Default)]
pub struct EquipmentState {
    pub selected: EquipmentItem,
    pub cooldown: f32,
    pub shots: u64,
    pub thrown: u64,
    pub explosions: u64,
    pub last_removed: usize,
    pub last_blast: Option<Vec3>,
}

#[derive(Component)]
pub struct TntCharge {
    pub remaining: f32,
}

#[derive(Resource, Default)]
pub(super) struct PendingImpulses(pub(super) Vec<(Vec3, f32, f32)>);

pub struct EquipmentPlugin;
impl Plugin for EquipmentPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<EquipmentState>()
            .add_systems(FixedUpdate, tick_equipment.before(PhysicsStep));
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EquipmentAction {
    pub item: EquipmentItem,
    pub removed: usize,
    pub projectile: Option<Entity>,
}

/// Use the selected item. Cooldowns and TNT edge-triggering are enforced by
/// this function and the input layer respectively. No ammunition limit in the lab.
pub fn use_equipped(world: &mut World, origin: Vec3, direction: Vec3) -> Option<EquipmentAction> {
    if !origin.is_finite() || !direction.is_finite() || direction.length_squared() < 1e-10 {
        return None;
    }
    let state = world.get_resource::<EquipmentState>()?;
    if state.cooldown > 0.0 {
        return None;
    }
    let item = state.selected;
    let direction = direction.normalize();
    let (removed, projectile) = match item {
        EquipmentItem::Gun => {
            let (hit, removed) = crate::edit::carve_ray(world, origin, direction, 60.0, 0.28);
            if let Some(hit) = hit {
                world
                    .resource_mut::<PendingImpulses>()
                    .0
                    .push((hit.position, 0.8, 1.0));
            }
            (removed, None)
        }
        EquipmentItem::Tnt => {
            let scale = world.resource::<crate::VoxelWorld>().voxel_size;
            // The charge stays about 20 x 30 x 20 cm at any scene voxel scale.
            let n = (0.2 / scale).round().max(1.0) as u32;
            let h = (0.3 / scale).round().max(1.0) as u32;
            let size = UVec3::new(n, h, n);
            let mut cells = vec![1; (n * h * n) as usize];
            for z in 0..n {
                for x in 0..n {
                    cells[(x + n * (h / 2 + h * z)) as usize] = 2;
                }
            }
            let model = VoxModel::from_dense(
                size,
                &cells,
                vec![[0.65, 0.025, 0.015, 0.0], [0.95, 0.85, 0.65, 0.0]],
            );
            let handle = world.resource_mut::<Assets<VoxModel>>().add(model);
            let distance = crate::edit::raycast(world, origin, direction, 0.9)
                .map_or(0.7, |h| (h.distance - 0.25).max(0.0));
            let transform = Transform::from_translation(
                origin + direction * distance - Vec3::Y * 0.15 - size.as_vec3() * scale * 0.5,
            );
            let entity = world
                .spawn((
                    Name::new("Thrown TNT"),
                    VoxelVolume::new(handle),
                    VoxelDebris {
                        linear_velocity: direction * 6.0 + Vec3::Y * 2.0,
                        angular_velocity: Vec3::new(4.0, 2.0, 1.0),
                        density: 700.0,
                    },
                    TntCharge { remaining: 2.0 },
                    transform,
                    GlobalTransform::from(transform),
                ))
                .id();
            (0, Some(entity))
        }
    };
    let mut state = world.resource_mut::<EquipmentState>();
    state.cooldown = if item == EquipmentItem::Gun {
        0.15
    } else {
        0.6
    };
    if item == EquipmentItem::Gun {
        state.shots += 1;
    } else {
        state.thrown += 1;
    }
    state.last_removed = removed;
    Some(EquipmentAction {
        item,
        removed,
        projectile,
    })
}

/// Spherical voxel removal plus a radial velocity impulse for surviving and
/// newly detached bodies. The pressure reaches twice the carving radius.
pub fn explode(world: &mut World, center: Vec3, radius: f32) -> usize {
    if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return 0;
    }
    let removed = crate::edit::carve_sphere(world, center, radius);
    world
        .resource_mut::<PendingImpulses>()
        .0
        .push((center, radius * 2.0, 7.0));
    if let Some(mut state) = world.get_resource_mut::<EquipmentState>() {
        state.explosions += 1;
        state.last_blast = Some(center);
        state.last_removed = removed;
    }
    removed
}

fn tick_equipment(world: &mut World) {
    let dt = world.resource::<Time<Fixed>>().delta_secs();
    let mut state = world.resource_mut::<EquipmentState>();
    state.cooldown = (state.cooldown - dt).max(0.0);
    let mut expired = Vec::new();
    for (entity, transform, mut charge) in world
        .query::<(Entity, &Transform, &mut TntCharge)>()
        .iter_mut(world)
    {
        charge.remaining -= dt;
        if charge.remaining <= 0.0 {
            expired.push((entity, *transform));
        }
    }
    for (entity, pose) in expired {
        let center = world
            .non_send::<VoxelPhysics>()
            .objects
            .get(&entity)
            .map_or(pose.translation, |n| pose.transform_point(n.center));
        world.despawn(entity);
        explode(world, center, 2.5);
    }
}

pub(super) fn apply_impulses(mut pending: ResMut<PendingImpulses>, physics: NonSend<VoxelPhysics>) {
    for (origin, radius, speed) in pending.0.drain(..) {
        for native in physics.objects.values() {
            let Some(pose) = native.body.transform() else {
                continue;
            };
            let rotation = super::dynamic::from_rotation(pose.q);
            let center = super::from_box3d(pose.p) + rotation * native.center;
            let delta = center - origin;
            let distance = delta.length();
            if distance >= radius {
                continue;
            }
            let outward = if distance < 0.01 {
                Vec3::Y
            } else {
                delta / distance
            };
            let impulse = outward * (speed * (1.0 - distance / radius) * native.body.mass());
            native
                .body
                .apply_linear_impulse_to_center(to_box3d(impulse), true);
        }
    }
}
