//! Optional Box3D collision for voxel volumes. Add [`VoxelPhysicsPlugin`] and
//! mark solid volumes with [`VoxelCollider`]. Glass collides just like masonry.
//! The world lives on the main thread; access it with `NonSend<VoxelPhysics>`.

use bevy::asset::AssetEvent;
use bevy::platform::collections::{HashMap, HashSet};
use bevy::prelude::*;
use bevy::transform::TransformSystems;

use crate::{BLOCK_SIZE, VoxModel, VoxelVolume, VoxelWorld};
pub use box3d;
pub mod character;

/// Builds static collision surfaces from the occupied voxels of this volume.
/// Placement follows the renderer: snapped translation, ignoring rotation/scale.
#[derive(Component, Default)]
pub struct VoxelCollider;

pub struct VoxelPhysicsPlugin;

impl Plugin for VoxelPhysicsPlugin {
    fn build(&self, app: &mut App) {
        app.insert_non_send(VoxelPhysics::default())
            .add_systems(
                PostUpdate,
                sync_colliders.after(TransformSystems::Propagate),
            )
            .add_systems(FixedUpdate, step_world);
    }
}

fn step_world(physics: NonSend<VoxelPhysics>, time: Res<Time<Fixed>>) {
    physics.world.step(time.delta_secs(), 4);
}

struct VolumeCollision {
    body: box3d::BodyId,
    // Box3D borrows mesh data until the body is destroyed.
    _mesh: Option<box3d::Mesh>,
    model: AssetId<VoxModel>,
    origin: IVec3,
    voxel_size: f32,
}

/// Owns Box3D and the backing storage for voxel collision meshes.
/// Body/shape IDs created through `world()` remain owned by this world.
pub struct VoxelPhysics {
    // Drop the world before its mesh storage.
    world: box3d::World,
    volumes: HashMap<Entity, VolumeCollision>,
}

impl Default for VoxelPhysics {
    fn default() -> Self {
        Self {
            world: box3d::World::new(box3d::Vec3::new(0.0, -9.81, 0.0)),
            volumes: HashMap::default(),
        }
    }
}

impl VoxelPhysics {
    pub fn world(&self) -> &box3d::World {
        &self.world
    }

    /// True once a volume's collision mesh has been built (including empty models).
    pub fn is_ready(&self, entity: Entity) -> bool {
        self.volumes.contains_key(&entity)
    }
}

fn sync_colliders(
    mut physics: NonSendMut<VoxelPhysics>,
    volumes: Query<(Entity, &VoxelVolume, &GlobalTransform), With<VoxelCollider>>,
    models: Res<Assets<VoxModel>>,
    grid: Res<VoxelWorld>,
    mut events: MessageReader<AssetEvent<VoxModel>>,
) {
    let changed: HashSet<_> = events
        .read()
        .filter_map(|event| match event {
            AssetEvent::Modified { id } | AssetEvent::Removed { id } => Some(*id),
            _ => None,
        })
        .collect();
    physics.volumes.retain(|entity, collision| {
        if volumes.contains(*entity) {
            true
        } else {
            collision.body.destroy();
            false
        }
    });
    for (entity, volume, transform) in &volumes {
        let origin = (transform.translation() / grid.voxel_size)
            .round()
            .as_ivec3();
        if physics.volumes.get(&entity).is_some_and(|old| {
            old.model == volume.model.id()
                && old.origin == origin
                && old.voxel_size == grid.voxel_size
                && !changed.contains(&old.model)
        }) {
            continue;
        }
        if let Some(old) = physics.volumes.remove(&entity) {
            old.body.destroy();
        }
        let Some(model) = models.get(&volume.model) else {
            continue;
        };
        let started = std::time::Instant::now();
        let (vertices, indices) = collision_surface(model, grid.voxel_size);
        let mesh = if indices.is_empty() {
            None
        } else {
            Some(
                box3d::Mesh::from_triangles_with_options(
                    &vertices,
                    &indices,
                    None,
                    box3d::MeshCreateOptions {
                        weld_vertices: true,
                        ..default()
                    },
                )
                .expect("voxel collision mesh is valid"),
            )
        };
        let body = physics.world.spawn_body(box3d::BodyDef::static_at(to_box3d(
            origin.as_vec3() * grid.voxel_size,
        )));
        if let Some(mesh) = &mesh {
            body.create_mesh(
                mesh,
                box3d::Vec3::new(1.0, 1.0, 1.0),
                box3d::ShapeDef::default(),
            );
        }
        info!(
            "voxel collision: {} triangles in {:.2}s",
            indices.len() / 3,
            started.elapsed().as_secs_f32()
        );
        physics.volumes.insert(
            entity,
            VolumeCollision {
                body,
                _mesh: mesh,
                model: volume.model.id(),
                origin,
                voxel_size: grid.voxel_size,
            },
        );
    }
}

pub fn to_box3d(v: Vec3) -> box3d::Vec3 {
    box3d::Vec3::new(v.x, v.y, v.z)
}

pub fn from_box3d(v: box3d::Vec3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// Greedily merge coplanar exposed faces, independently of palette and render
/// LOD. Padding removes hidden faces even across sparse block boundaries.
fn collision_surface(model: &VoxModel, voxel_size: f32) -> (Vec<box3d::Vec3>, Vec<u32>) {
    const N: usize = BLOCK_SIZE as usize;
    const P: usize = N + 2;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut blocks: Vec<_> = model.block_coords().collect();
    blocks.sort_by_key(|p| (p.z, p.y, p.x));
    let mut solid = vec![false; P * P * P];
    let mut mask = [false; N * N];
    for block in blocks {
        let base = block * BLOCK_SIZE as i32;
        for z in 0..P {
            for y in 0..P {
                for x in 0..P {
                    solid[x + P * (y + P * z)] =
                        model.get(base + IVec3::new(x as i32 - 1, y as i32 - 1, z as i32 - 1)) != 0;
                }
            }
        }
        for axis in 0..3 {
            let u = (axis + 1) % 3;
            let v = (axis + 2) % 3;
            for sign in [-1, 1] {
                for slice in 0..N {
                    for j in 0..N {
                        for i in 0..N {
                            let mut p = [0; 3];
                            p[axis] = slice + 1;
                            p[u] = i + 1;
                            p[v] = j + 1;
                            let mut q = p;
                            q[axis] = (p[axis] as i32 + sign) as usize;
                            mask[i + N * j] = solid[p[0] + P * (p[1] + P * p[2])]
                                && !solid[q[0] + P * (q[1] + P * q[2])];
                        }
                    }
                    for j in 0..N {
                        for i in 0..N {
                            if !mask[i + N * j] {
                                continue;
                            }
                            let mut width = 1;
                            while i + width < N && mask[i + width + N * j] {
                                width += 1;
                            }
                            let mut height = 1;
                            while j + height < N
                                && (0..width).all(|k| mask[i + k + N * (j + height)])
                            {
                                height += 1;
                            }
                            for y in j..j + height {
                                for x in i..i + width {
                                    mask[x + N * y] = false;
                                }
                            }
                            let mut p = base.as_vec3();
                            p[axis] += (slice + usize::from(sign > 0)) as f32;
                            p[u] += i as f32;
                            p[v] += j as f32;
                            let mut du = Vec3::ZERO;
                            du[u] = width as f32;
                            let mut dv = Vec3::ZERO;
                            dv[v] = height as f32;
                            let start = vertices.len() as u32;
                            vertices.extend(
                                [p, p + du, p + du + dv, p + dv].map(|p| to_box3d(p * voxel_size)),
                            );
                            let face = if sign > 0 {
                                [0, 1, 2, 0, 2, 3]
                            } else {
                                [0, 2, 1, 0, 3, 2]
                            };
                            indices.extend(face.map(|i| start + i));
                        }
                    }
                }
            }
        }
    }
    (vertices, indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_solid_blocks_and_removes_internal_faces() {
        let model = VoxModel::from_dense(UVec3::new(33, 2, 2), &[1; 33 * 2 * 2], vec![]);
        let (vertices, indices) = collision_surface(&model, 0.1);
        // Two adjacent blocks: five exterior quads per block; no internal wall.
        assert_eq!(indices.len(), 10 * 6);
        for tri in indices.as_chunks::<3>().0 {
            let a = from_box3d(vertices[tri[0] as usize]);
            let b = from_box3d(vertices[tri[1] as usize]);
            let c = from_box3d(vertices[tri[2] as usize]);
            let normal = (b - a).cross(c - a);
            assert!(normal.dot((a + b + c) / 3.0 - Vec3::new(1.65, 0.1, 0.1)) > 0.0);
        }
    }

    #[test]
    fn glass_is_solid_and_empty_models_have_no_surface() {
        let model = VoxModel::from_dense_with_glass(UVec3::ONE, &[2], vec![], 2);
        assert_eq!(collision_surface(&model, 1.0).1.len(), 36);
        let empty = VoxModel::from_dense(UVec3::ONE, &[0], vec![]);
        assert!(collision_surface(&empty, 1.0).1.is_empty());
    }

    #[test]
    fn collider_follows_volume_placement_changes_and_removal() {
        use bevy::asset::AssetApp;
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
            .init_asset::<VoxModel>()
            .insert_resource(VoxelWorld::default())
            .add_plugins(VoxelPhysicsPlugin);
        let model = app
            .world_mut()
            .resource_mut::<Assets<VoxModel>>()
            .add(VoxModel::from_dense(UVec3::ONE, &[1], vec![]));
        let entity = app
            .world_mut()
            .spawn((
                VoxelVolume::new(model.clone()),
                VoxelCollider,
                Transform::from_xyz(1.04, 0.0, 0.0),
            ))
            .id();
        app.update();
        let hit = |app: &App, x| {
            app.world()
                .non_send::<VoxelPhysics>()
                .world()
                .cast_ray_closest(
                    to_box3d(Vec3::new(x, 1.0, 0.05)),
                    to_box3d(Vec3::NEG_Y * 2.0),
                    box3d::QueryFilter::default(),
                )
        };
        assert!(hit(&app, 1.05).is_some());
        app.world_mut()
            .entity_mut(entity)
            .insert(Transform::from_xyz(2.0, 0.0, 0.0));
        app.update();
        assert!(hit(&app, 1.05).is_none());
        assert!(hit(&app, 2.05).is_some());
        // A hot-reloaded model replaces the old native mesh.
        app.world_mut()
            .resource_mut::<Assets<VoxModel>>()
            .insert(model.id(), VoxModel::from_dense(UVec3::ONE, &[0], vec![]))
            .unwrap();
        app.update();
        app.update();
        assert!(hit(&app, 2.05).is_none());
        app.world_mut().entity_mut(entity).remove::<VoxelCollider>();
        app.update();
        assert!(!app.world().non_send::<VoxelPhysics>().is_ready(entity));
    }

    #[test]
    #[ignore = "requires assets/scenes/bistro.vox; run explicitly after scenes:voxelize"]
    fn walks_bistro_street() {
        use character::CharacterController;
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/scenes/bistro.vox"
        );
        let model = VoxModel::from_dot_vox(&dot_vox::load(path).unwrap()).unwrap();
        let started = std::time::Instant::now();
        let (vertices, indices) = collision_surface(&model, 0.1);
        let mesh = box3d::Mesh::from_triangles_with_options(
            &vertices,
            &indices,
            None,
            box3d::MeshCreateOptions {
                weld_vertices: true,
                ..default()
            },
        )
        .unwrap();
        eprintln!(
            "Bistro: {} voxels, {} triangles, collision build {:.2}s",
            model.voxel_count,
            indices.len() / 3,
            started.elapsed().as_secs_f32()
        );
        // Drop world before the borrowed mesh.
        let world = box3d::World::new(box3d::Vec3::ZERO);
        world.spawn_body(box3d::BodyDef::default()).create_mesh(
            &mesh,
            box3d::Vec3::new(1.0, 1.0, 1.0),
            box3d::ShapeDef::default(),
        );
        let eye = Vec3::new(82.0, 6.4, 88.0);
        let hit = world
            .cast_ray_closest(
                to_box3d(eye),
                to_box3d(Vec3::NEG_Y * 100.0),
                box3d::QueryFilter::default(),
            )
            .expect("street beneath spawn");
        let feet = from_box3d(hit.point) + Vec3::Y * 0.01;
        assert!(
            CharacterController::has_clearance(&world, feet),
            "spawn at {feet:?}"
        );
        let mut player = CharacterController::new(feet);
        for _ in 0..120 {
            player.step(&world, Vec3::ZERO, false, false, 1.0 / 120.0);
        }
        assert!(player.grounded, "{player:?}");
        let start = player.position;
        let started = std::time::Instant::now();
        for _ in 0..720 {
            player.step(
                &world,
                Vec3::new(-20.0, 0.0, -18.0),
                false,
                false,
                1.0 / 120.0,
            );
            assert!(
                player.position.y > start.y - 2.0,
                "fell through street: {player:?}"
            );
        }
        eprintln!(
            "Bistro walk: {start:?} -> {:?}, 720 ticks in {:?}",
            player.position,
            started.elapsed()
        );
        assert!(
            player.position.distance(start) > 10.0,
            "blocked on street: {player:?}"
        );
        assert!(player.grounded, "{player:?}");
    }
}
