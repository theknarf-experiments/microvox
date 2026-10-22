//! Six-neighbour connectivity with explicit foundation anchors. This models
//! disconnection, not a stress/weight solver. Structures are independent volumes.
use super::{VoxelPhysics, dynamic::VoxelDebris, from_box3d};
use crate::{VoxModel, VoxelObject, VoxelVolume, VoxelWorld};
use bevy::platform::collections::HashSet;
use bevy::prelude::*;

/// Voxels in the bottom `anchor_layers` remain attached to the world. A
/// connected component with no anchor becomes an independent Box3D body.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct StructuralSupport {
    pub anchor_layers: u32,
    /// `None` checks the whole model, including on load. `Some(limit)` checks
    /// only around edits, keeping larger components static. Useful for terrain
    /// and imported scenes with disconnected decoration already present.
    pub max_detached_voxels: Option<usize>,
}
impl Default for StructuralSupport {
    fn default() -> Self {
        Self {
            anchor_layers: 1,
            max_detached_voxels: None,
        }
    }
}

impl StructuralSupport {
    /// Detach small islands near damage without scanning the entire scene or
    /// dropping all pre-existing disconnected decorations when the asset loads.
    /// The limit also bounds each connectivity search; larger islands stay static.
    pub fn after_damage(max_detached_voxels: usize) -> Self {
        Self {
            max_detached_voxels: Some(max_detached_voxels),
            ..default()
        }
    }
}

#[derive(Component)]
struct CheckedStructure {
    model: AssetId<VoxModel>,
    generation: u64,
    revision: u64,
    support: Option<StructuralSupport>,
}

const NEIGHBOURS: [IVec3; 6] = [
    IVec3::X,
    IVec3::NEG_X,
    IVec3::Y,
    IVec3::NEG_Y,
    IVec3::Z,
    IVec3::NEG_Z,
];

fn islands_near_damage(
    model: &VoxModel,
    revision: u64,
    anchor_layers: u32,
    limit: usize,
) -> Vec<Vec<IVec3>> {
    let mut seeds: HashSet<IVec3> = HashSet::default();
    for brick in model.edited_bricks_since(revision) {
        // Include neighbours across brick/storage boundaries, even when the
        // edited brick is now empty. Removing cells can only split touching islands.
        for z in -1..=8 {
            for y in -1..=8 {
                for x in -1..=8 {
                    let p = brick * 8 + IVec3::new(x, y, z);
                    if model.get(p) != 0 {
                        seeds.insert(p);
                    }
                }
            }
        }
    }
    let mut seeds: Vec<_> = seeds.into_iter().collect();
    seeds.sort_unstable_by_key(|p| (p.z, p.y, p.x));
    let mut processed: HashSet<IVec3> = HashSet::default();
    let mut islands = Vec::new();
    for start in seeds {
        if processed.contains(&start) {
            continue;
        }
        let mut visited: HashSet<IVec3> = HashSet::default();
        visited.insert(start);
        let mut group = vec![start];
        let mut next = 0;
        let mut supported = false;
        'search: while next < group.len() {
            let p = group[next];
            next += 1;
            if p.y < anchor_layers as i32 || group.len() > limit {
                supported = true;
                break;
            }
            for d in NEIGHBOURS {
                let neighbour = p + d;
                if model.get(neighbour) == 0 {
                    continue;
                }
                // A previous bounded search already established this region
                // as static. Reuse that result for other seeds in the same island.
                if processed.contains(&neighbour) {
                    supported = true;
                    break 'search;
                }
                if visited.insert(neighbour) {
                    group.push(neighbour);
                }
            }
        }
        processed.extend(group.iter().copied());
        if !supported {
            islands.push(group);
        }
    }
    islands
}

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
            for d in NEIGHBOURS {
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
                c.model == v.model.id()
                    && c.generation == model.generation()
                    && c.revision == model.revision()
                    && c.support == s.copied()
            }) {
                return None;
            }
            Some((
                e,
                v.model.clone(),
                crate::edit::volume_pose(t, scale, d.is_some()),
                s.copied(),
                d.cloned(),
                checked
                    .filter(|c| c.generation == model.generation())
                    .map(|c| c.revision),
            ))
        })
        .collect();
    for (entity, mut handle, pose, support, debris, revision) in candidates {
        // TNT is a single device; damage to its voxel model doesn't create new fuses.
        if world.get::<super::equipment::TntCharge>(entity).is_some() {
            continue;
        }
        let (groups, old_center) = {
            let model = world.resource::<Assets<VoxModel>>().get(&handle).unwrap();
            let groups = if let Some(limit) = support.and_then(|s| s.max_detached_voxels) {
                revision.map_or_else(Vec::new, |revision| {
                    islands_near_damage(model, revision, support.unwrap().anchor_layers, limit)
                })
            } else {
                connected_components(model)
            };
            let center = if debris.is_some() {
                model
                    .occupied_voxels()
                    .map(|(p, _)| p.as_vec3() + Vec3::splat(0.5))
                    .sum::<Vec3>()
                    / model.voxel_count.max(1) as f32
                    * scale
            } else {
                Vec3::ZERO
            };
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
                let fragment = {
                    let mut models = world.resource_mut::<Assets<VoxModel>>();
                    let mut model = models.get_mut(&handle).unwrap();
                    model.take_fragment(&group, min)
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
                let fragment = world
                    .spawn((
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
                    ))
                    .id();
                crate::lights::transfer_fragment_lights(
                    world, entity, fragment, &group, min, scale,
                );
            }
        }
        let model = world.resource::<Assets<VoxModel>>().get(&handle).unwrap();
        let checked = CheckedStructure {
            model: handle.id(),
            generation: model.generation(),
            revision: model.revision(),
            support,
        };
        let empty = model.voxel_count == 0;
        if empty && debris.is_some() {
            world.despawn(entity);
        } else {
            world.entity_mut(entity).insert(checked);
        }
    }
}
