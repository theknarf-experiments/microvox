//! CPU-authoritative voxel raycasts and destruction, shared by interactive
//! tools and the headless remote API. Distances and brush radii are in metres.
use crate::{VoxModel, VoxelVolume, VoxelWorld};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct VoxelHit {
    pub entity: Entity,
    pub voxel: IVec3,
    pub position: Vec3,
    pub distance: f32,
}

/// Raycast full-resolution voxels, including glass. Static volumes snap to
/// the world grid; VoxelObject volumes use their full rigid-body transform.
pub fn raycast(world: &mut World, origin: Vec3, direction: Vec3, range: f32) -> Option<VoxelHit> {
    if !origin.is_finite() || !direction.is_finite() || !range.is_finite() || range <= 0.0 {
        return None;
    }
    let direction = direction.normalize_or_zero();
    if direction == Vec3::ZERO {
        return None;
    }
    let scale = world.resource::<VoxelWorld>().voxel_size;
    let volumes: Vec<_> = world
        .query::<(
            Entity,
            &VoxelVolume,
            &GlobalTransform,
            Has<crate::VoxelObject>,
        )>()
        .iter(world)
        .map(|(e, v, t, object)| (e, v.model.clone(), volume_pose(t, scale, object)))
        .collect();
    let models = world.resource::<Assets<VoxModel>>();
    let mut nearest: Option<VoxelHit> = None;
    for (entity, handle, pose) in volumes {
        let Some(model) = models.get(&handle) else {
            continue;
        };
        if let Some((voxel, distance)) = raycast_model(
            model,
            pose.to_matrix().inverse().transform_point3(origin) / scale,
            pose.to_matrix().inverse().transform_vector3(direction) / scale,
            nearest.map_or(range, |h| h.distance),
        ) {
            nearest = Some(VoxelHit {
                entity,
                voxel,
                position: origin + direction * distance,
                distance,
            });
        }
    }
    nearest
}

/// Carve all intersected volumes. Shared model instances are copied on edit,
/// so carving one placement cannot damage a distant copy of the same asset.
/// Returns the number of non-empty cells removed across the edited volumes.
pub fn carve_sphere(world: &mut World, center: Vec3, radius: f32) -> usize {
    if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return 0;
    }
    let scale = world.resource::<VoxelWorld>().voxel_size;
    let volumes: Vec<_> = world
        .query_filtered::<(
            Entity,
            &VoxelVolume,
            &GlobalTransform,
            Has<crate::VoxelObject>,
        ), Without<crate::VoxelIndestructible>>()
        .iter(world)
        .map(|(e, v, t, object)| (e, v.model.clone(), volume_pose(t, scale, object)))
        .collect();
    let mut uses: HashMap<AssetId<VoxModel>, usize> = HashMap::default();
    for volume in world.query::<&VoxelVolume>().iter(world) {
        *uses.entry(volume.model.id()).or_default() += 1;
    }
    let mut removed = 0;
    for (entity, handle, pose) in volumes {
        let local = pose.to_matrix().inverse().transform_point3(center) / scale;
        let r = radius / scale;
        let mut models = world.resource_mut::<Assets<VoxModel>>();
        let Some(model) = models.get(&handle) else {
            continue;
        };
        // Reject volumes whose bounds don't touch the sphere before cloning.
        let closest = local.clamp(Vec3::ZERO, model.size.as_vec3());
        if closest.distance_squared(local) > r * r {
            continue;
        }
        if uses[&handle.id()] > 1 {
            let mut edited = model.clone();
            let count = edited.carve_sphere(local, r);
            if count == 0 {
                continue;
            }
            let private = models.add(edited);
            world.get_mut::<VoxelVolume>(entity).unwrap().model = private;
            removed += count;
        } else {
            removed += models.get_mut(&handle).unwrap().carve_sphere(local, r);
        }
    }
    removed
}

/// Shoot a spherical removal brush at the first occupied voxel.
pub fn carve_ray(
    world: &mut World,
    origin: Vec3,
    direction: Vec3,
    range: f32,
    radius: f32,
) -> (Option<VoxelHit>, usize) {
    if !radius.is_finite() || radius <= 0.0 {
        return (None, 0);
    }
    let hit = raycast(world, origin, direction, range);
    let removed = hit.map_or(0, |h| carve_sphere(world, h.position, radius));
    (hit, removed)
}

pub(crate) fn volume_pose(transform: &GlobalTransform, scale: f32, object: bool) -> Transform {
    if object {
        transform.compute_transform()
    } else {
        Transform::from_translation((transform.translation() / scale).round() * scale)
    }
}

/// Grid DDA. `direction` is in voxel units per metre, so t stays in metres.
fn raycast_model(
    model: &VoxModel,
    origin: Vec3,
    direction: Vec3,
    range: f32,
) -> Option<(IVec3, f32)> {
    let mut entry: f32 = 0.0;
    let mut exit = range;
    for axis in 0..3 {
        if direction[axis].abs() < 1e-8 {
            if origin[axis] < 0.0 || origin[axis] >= model.size[axis] as f32 {
                return None;
            }
        } else {
            let a = -origin[axis] / direction[axis];
            let b = (model.size[axis] as f32 - origin[axis]) / direction[axis];
            entry = entry.max(a.min(b));
            exit = exit.min(a.max(b));
        }
    }
    if entry >= exit {
        return None;
    }
    // Nudge inside the entry face to choose the cell on the ray's forward side.
    let mut cell = (origin + direction * entry + direction.normalize_or_zero() * 1e-4)
        .floor()
        .as_ivec3();
    let mut step = IVec3::ZERO;
    let mut delta = Vec3::splat(f32::INFINITY);
    let mut next = Vec3::splat(f32::INFINITY);
    for axis in 0..3 {
        if direction[axis].abs() < 1e-8 {
            continue;
        }
        step[axis] = if direction[axis] > 0.0 { 1 } else { -1 };
        delta[axis] = 1.0 / direction[axis].abs();
        let edge = cell[axis] + i32::from(step[axis] > 0);
        next[axis] = (edge as f32 - origin[axis]) / direction[axis];
    }
    let mut distance = entry;
    while distance <= exit
        && cell.cmpge(IVec3::ZERO).all()
        && cell.cmplt(model.size.as_ivec3()).all()
    {
        if model.get(cell) != 0 {
            return Some((cell, distance));
        }
        distance = next.min_element();
        for axis in 0..3 {
            if next[axis] <= distance + 1e-6 {
                cell[axis] += step[axis];
                next[axis] += delta[axis];
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rays_handle_negative_directions_boundaries_misses_and_nearest_volume() {
        let model = VoxModel::from_dense(UVec3::splat(3), &[1; 27], vec![]);
        assert_eq!(
            raycast_model(&model, Vec3::new(4.0, 1.5, 1.5), Vec3::NEG_X, 10.0),
            Some((IVec3::new(2, 1, 1), 1.0))
        );
        assert_eq!(
            raycast_model(&model, Vec3::new(3.0, 1.5, 1.5), Vec3::NEG_X, 10.0),
            Some((IVec3::new(2, 1, 1), 0.0))
        );
        assert!(raycast_model(&model, Vec3::new(4.0, 4.0, 1.5), Vec3::NEG_X, 10.0).is_none());
        assert!(raycast_model(&model, Vec3::new(-2.0, 1.5, 1.5), Vec3::X, 1.0).is_none());
        let mut world = World::new();
        let mut models = Assets::<VoxModel>::default();
        let handle = models.add(model);
        world.insert_resource(models);
        world.insert_resource(VoxelWorld {
            voxel_size: 1.0,
            ..default()
        });
        world.spawn((
            VoxelVolume::new(handle.clone()),
            GlobalTransform::from_xyz(10.0, 0.0, 0.0),
            crate::VoxelIndestructible,
        ));
        let near = world
            .spawn((
                VoxelVolume::new(handle),
                GlobalTransform::from_xyz(2.0, 0.0, 0.0),
            ))
            .id();
        let hit = raycast(&mut world, Vec3::new(0.0, 1.5, 1.5), Vec3::X, 20.0).unwrap();
        assert_eq!(hit.entity, near);
        assert_eq!(hit.distance, 2.0);
        assert!(carve_sphere(&mut world, hit.position + Vec3::X * 0.5, 0.6) > 0);
        let volumes: Vec<_> = world
            .query::<&VoxelVolume>()
            .iter(&world)
            .map(|v| v.model.clone())
            .collect();
        let models = world.resource::<Assets<VoxModel>>();
        assert_eq!(models.get(&volumes[0]).unwrap().voxel_count, 27);
        assert_eq!(models.get(&volumes[1]).unwrap().voxel_count, 26);
    }
}
