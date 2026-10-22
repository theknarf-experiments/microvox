//! Six-neighbour connectivity with explicit foundation anchors. This models
//! disconnection, not a stress/weight solver. Structures are independent volumes.
use super::{VoxelPhysics, dynamic::VoxelDebris, from_box3d};
use crate::{VoxModel, VoxelObject, VoxelVolume, VoxelWorld};
use bevy::platform::collections::HashSet;
use bevy::prelude::*;

/// Voxels in the bottom `anchor_layers` remain attached to the world. A
/// connected component with no anchor becomes an independent Box3D body.
#[derive(Component, Clone, Copy, Debug)]
pub struct StructuralSupport {
    pub anchor_layers: u32,
}
impl Default for StructuralSupport {
    fn default() -> Self {
        Self { anchor_layers: 1 }
    }
}

#[derive(Component)]
struct CheckedStructure(AssetId<VoxModel>, u64, u64);

/// Split islands in a deterministic order; conserved voxels keep their palette.
pub fn connected_components(model: &VoxModel) -> Vec<Vec<IVec3>> {
    let mut remaining: HashSet<_> = model.occupied_voxels().map(|(p, _)| p).collect();
    let mut starts: Vec<_> = remaining.iter().copied().collect();
    starts.sort_unstable_by_key(|p| (p.z, p.y, p.x));
    let mut components = Vec::new();
    for start in starts {
        if !remaining.remove(&start) {
            continue;
        }
        let mut group = vec![start];
        let mut next = 0;
        while next < group.len() {
            let p = group[next];
            next += 1;
            for d in [
                IVec3::X,
                IVec3::NEG_X,
                IVec3::Y,
                IVec3::NEG_Y,
                IVec3::Z,
                IVec3::NEG_Z,
            ] {
                if remaining.remove(&(p + d)) {
                    group.push(p + d);
                }
            }
        }
        components.push(group);
    }
    components
}

pub(super) fn collapse(world: &mut World) {
    let scale = world.resource::<VoxelWorld>().voxel_size;
    let candidates: Vec<_> = world
        .query::<(
            Entity,
            &VoxelVolume,
            &GlobalTransform,
            Option<&StructuralSupport>,
            Option<&VoxelDebris>,
            Option<&CheckedStructure>,
        )>()
        .iter(world)
        .filter(|(_, _, _, s, d, _)| s.is_some() || d.is_some())
        .filter_map(|(e, v, t, s, d, checked)| {
            let model = world.resource::<Assets<VoxModel>>().get(&v.model)?;
            if checked.is_some_and(|c| {
                c.0 == v.model.id() && c.1 == model.generation() && c.2 == model.revision()
            }) {
                return None;
            }
            Some((
                e,
                v.model.clone(),
                crate::edit::volume_pose(t, scale, d.is_some()),
                s.copied(),
                d.cloned(),
            ))
        })
        .collect();
    for (entity, mut handle, pose, support, debris) in candidates {
        // TNT is a single device; damage to its voxel model doesn't create new fuses.
        if world.get::<super::equipment::TntCharge>(entity).is_some() {
            continue;
        }
        let (groups, old_center) = {
            let model = world.resource::<Assets<VoxModel>>().get(&handle).unwrap();
            let groups = connected_components(model);
            let center = model
                .occupied_voxels()
                .map(|(p, _)| p.as_vec3() + Vec3::splat(0.5))
                .sum::<Vec3>()
                / model.voxel_count.max(1) as f32
                * scale;
            (groups, center)
        };
        let should_split = debris.is_none() || groups.len() > 1;
        if should_split {
            let releases = groups
                .iter()
                .any(|g| !support.is_some_and(|s| g.iter().any(|p| p.y < s.anchor_layers as i32)));
            let shared = world
                .query::<&VoxelVolume>()
                .iter(world)
                .filter(|v| v.model.id() == handle.id())
                .count()
                > 1;
            if releases && shared {
                let copy = world
                    .resource::<Assets<VoxModel>>()
                    .get(&handle)
                    .unwrap()
                    .clone();
                handle = world.resource_mut::<Assets<VoxModel>>().add(copy);
                world.get_mut::<VoxelVolume>(entity).unwrap().model = handle.clone();
            }
            let motion = world
                .non_send::<VoxelPhysics>()
                .objects
                .get(&entity)
                .map(|n| {
                    (
                        from_box3d(n.body.linear_velocity()),
                        from_box3d(n.body.angular_velocity()),
                        pose.transform_point(n.center),
                    )
                })
                .unwrap_or_else(|| {
                    debris.as_ref().map_or(
                        (Vec3::ZERO, Vec3::ZERO, pose.transform_point(old_center)),
                        |d| {
                            (
                                d.linear_velocity,
                                d.angular_velocity,
                                pose.transform_point(old_center),
                            )
                        },
                    )
                });
            for group in groups {
                if support.is_some_and(|s| group.iter().any(|p| p.y < s.anchor_layers as i32)) {
                    continue;
                }
                let min = group.iter().copied().reduce(IVec3::min).unwrap();
                let max = group.iter().copied().reduce(IVec3::max).unwrap();
                let size = (max - min + IVec3::ONE).as_uvec3();
                let mut cells = vec![0; (size.x * size.y * size.z) as usize];
                let fragment = {
                    let mut models = world.resource_mut::<Assets<VoxModel>>();
                    let mut model = models.get_mut(&handle).unwrap();
                    for &p in &group {
                        let q = (p - min).as_uvec3();
                        cells[(q.x + size.x * (q.y + size.y * q.z)) as usize] = model.get(p);
                        model.set(p, 0);
                    }
                    let mut fragment = VoxModel::from_dense_with_glass(
                        size,
                        &cells,
                        model.palette.clone(),
                        model.glass_start,
                    );
                    fragment.transmittance = model.transmittance.clone();
                    fragment
                };
                let centroid = group
                    .iter()
                    .map(|p| p.as_vec3() + Vec3::splat(0.5))
                    .sum::<Vec3>()
                    / group.len() as f32
                    * scale;
                let velocity = motion.0 + motion.1.cross(pose.transform_point(centroid) - motion.2);
                let model = world.resource_mut::<Assets<VoxModel>>().add(fragment);
                let transform = Transform {
                    translation: pose.transform_point(min.as_vec3() * scale),
                    rotation: pose.rotation,
                    ..default()
                };
                world.spawn((
                    Name::new("Detached voxel debris"),
                    VoxelVolume::new(model),
                    VoxelObject,
                    VoxelDebris {
                        linear_velocity: velocity,
                        angular_velocity: motion.1,
                        density: debris.as_ref().map_or(500.0, |d| d.density),
                    },
                    transform,
                    GlobalTransform::from(transform),
                ));
            }
        }
        let model = world.resource::<Assets<VoxModel>>().get(&handle).unwrap();
        let checked = CheckedStructure(handle.id(), model.generation(), model.revision());
        let empty = model.voxel_count == 0;
        if empty && debris.is_some() {
            world.despawn(entity);
        } else {
            world.entity_mut(entity).insert(checked);
        }
    }
}
