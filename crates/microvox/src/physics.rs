//! Optional Box3D collision for voxel volumes. Add [`VoxelPhysicsPlugin`] and
//! mark solid volumes with [`VoxelCollider`]. Glass collides just like masonry.
//! The world lives on the main thread; access it with `NonSend<VoxelPhysics>`.

use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::transform::TransformSystems;

use crate::{BLOCK_SIZE, VoxModel, VoxelVolume, VoxelWorld};
pub use box3d;
pub mod character;
pub mod dynamic;
pub mod equipment;
pub mod lab;
pub mod structure;
pub use dynamic::VoxelDebris;
pub use structure::StructuralSupport;

/// Builds static collision surfaces from the occupied voxels of this volume.
/// Placement follows the renderer: snapped translation, ignoring rotation/scale.
#[derive(Component, Default)]
pub struct VoxelCollider;

pub struct VoxelPhysicsPlugin;

impl Plugin for VoxelPhysicsPlugin {
    fn build(&self, app: &mut App) {
        app.insert_non_send(VoxelPhysics::default())
            .init_resource::<equipment::PendingImpulses>()
            .add_systems(
                PostUpdate,
                (
                    structure::collapse,
                    sync_colliders,
                    dynamic::sync_bodies,
                    equipment::apply_impulses,
                    dynamic::prepare_meshes,
                )
                    .chain()
                    .after(TransformSystems::Propagate)
                    .in_set(crate::VoxelSystems::Physics),
            )
            .add_systems(
                FixedUpdate,
                (dynamic::sync_bodies, step_world, dynamic::sync_transforms)
                    .chain()
                    .in_set(PhysicsStep),
            );
    }
}

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicsStep;

fn step_world(physics: NonSend<VoxelPhysics>, time: Res<Time<Fixed>>) {
    physics.world.step(time.delta_secs(), 4);
}

struct BlockCollision {
    shape: box3d::ShapeId,
    // Box3D borrows mesh data until the shape is destroyed.
    _mesh: box3d::Mesh,
}

struct VolumeCollision {
    body: box3d::BodyId,
    blocks: HashMap<IVec3, BlockCollision>,
    model: AssetId<VoxModel>,
    generation: u64,
    revision: u64,
    size: UVec3,
    voxel_size: f32,
    origin: Vec3,
}

/// Owns Box3D and the backing storage for voxel collision meshes.
/// Body/shape IDs created through `world()` remain owned by this world.
pub struct VoxelPhysics {
    // Drop the world before its mesh storage.
    world: box3d::World,
    volumes: HashMap<Entity, VolumeCollision>,
    objects: HashMap<Entity, dynamic::NativeDynamic>,
}

impl Default for VoxelPhysics {
    fn default() -> Self {
        Self {
            world: box3d::World::new(box3d::Vec3::new(0.0, -9.81, 0.0)),
            volumes: HashMap::default(),
            objects: HashMap::default(),
        }
    }
}

impl VoxelPhysics {
    pub fn world(&self) -> &box3d::World {
        &self.world
    }

    /// True once a volume's collision mesh has been built (including empty models).
    pub fn is_ready(&self, entity: Entity) -> bool {
        self.volumes.contains_key(&entity) || self.objects.contains_key(&entity)
    }

    pub fn dynamic_body(&self, entity: Entity) -> Option<box3d::BodyId> {
        self.objects.get(&entity).map(|o| o.body)
    }
    pub fn dynamic_count(&self) -> usize {
        self.objects.len()
    }
}

fn sync_colliders(
    mut physics: NonSendMut<VoxelPhysics>,
    volumes: Query<(Entity, &VoxelVolume, &GlobalTransform), With<VoxelCollider>>,
    models: Res<Assets<VoxModel>>,
    grid: Res<VoxelWorld>,
) {
    let physics = &mut *physics;
    physics.volumes.retain(|entity, collision| {
        if volumes
            .get(*entity)
            .is_ok_and(|(_, volume, _)| models.contains(volume.model.id()))
        {
            true
        } else {
            collision.body.destroy();
            false
        }
    });
    for (entity, volume, transform) in &volumes {
        let Some(model) = models.get(&volume.model) else {
            continue;
        };
        let origin = (transform.translation() / grid.voxel_size).round() * grid.voxel_size;
        let reset = physics.volumes.get(&entity).is_none_or(|old| {
            old.model != volume.model.id()
                || old.generation != model.generation()
                || old.revision > model.revision()
                || old.size != model.size
                || old.voxel_size != grid.voxel_size
        });
        if reset {
            if let Some(old) = physics.volumes.remove(&entity) {
                old.body.destroy();
            }
            let body = physics
                .world
                .spawn_body(box3d::BodyDef::static_at(to_box3d(origin)));
            physics.volumes.insert(
                entity,
                VolumeCollision {
                    body,
                    blocks: HashMap::default(),
                    model: volume.model.id(),
                    generation: model.generation(),
                    revision: 0,
                    size: model.size,
                    voxel_size: grid.voxel_size,
                    origin,
                },
            );
        }
        let collision = physics.volumes.get_mut(&entity).unwrap();
        // Translation changes move the existing body without remeshing.
        if collision.origin != origin {
            collision
                .body
                .set_transform(to_box3d(origin), box3d::Quat::IDENTITY);
            collision.origin = origin;
        }
        if !reset && collision.revision == model.revision() {
            continue;
        }
        let mut coords: Vec<_> = if reset {
            model.block_coords().collect()
        } else {
            model
                .dirty_chunks_since(collision.revision, IVec3::ZERO, 1)
                .into_iter()
                .collect()
        };
        coords.sort_unstable_by_key(|p| (p.z, p.y, p.x));
        let started = std::time::Instant::now();
        let mut triangles = 0;
        let count = coords.len();
        for coord in coords {
            if let Some(old) = collision.blocks.remove(&coord) {
                old.shape.destroy(false);
            }
            let (vertices, indices) = collision_surfaces(model, grid.voxel_size, [coord]);
            if indices.is_empty() {
                continue;
            }
            triangles += indices.len() / 3;
            let mesh = box3d::Mesh::from_triangles_with_options(
                &vertices,
                &indices,
                None,
                box3d::MeshCreateOptions {
                    weld_vertices: true,
                    ..default()
                },
            )
            .expect("voxel collision mesh is valid");
            let shape = collision.body.create_mesh(
                &mesh,
                box3d::Vec3::new(1.0, 1.0, 1.0),
                box3d::ShapeDef::default(),
            );
            collision
                .blocks
                .insert(coord, BlockCollision { shape, _mesh: mesh });
        }
        collision.revision = model.revision();
        if reset {
            info!(
                "voxel collision: {triangles} triangles in {:.2}s",
                started.elapsed().as_secs_f32()
            );
        } else {
            debug!(
                "voxel collision: updated {count} chunks in {:.3}s",
                started.elapsed().as_secs_f32()
            );
        }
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
#[cfg(test)]
fn collision_surface(model: &VoxModel, voxel_size: f32) -> (Vec<box3d::Vec3>, Vec<u32>) {
    let mut blocks: Vec<_> = model.block_coords().collect();
    blocks.sort_unstable_by_key(|p| (p.z, p.y, p.x));
    collision_surfaces(model, voxel_size, blocks)
}

fn collision_surfaces(
    model: &VoxModel,
    voxel_size: f32,
    blocks: impl IntoIterator<Item = IVec3>,
) -> (Vec<box3d::Vec3>, Vec<u32>) {
    const N: usize = BLOCK_SIZE as usize;
    const P: usize = N + 2;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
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
    fn player_walks_through_carved_wall_across_chunk_boundary() {
        use bevy::asset::AssetApp;
        use character::CharacterController;
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
            .init_asset::<VoxModel>()
            .insert_resource(VoxelWorld::default())
            .add_plugins(VoxelPhysicsPlugin);
        let size = UVec3::new(96, 32, 96);
        let mut cells = vec![0; (size.x * size.y * size.z) as usize];
        for z in 0..96 {
            for y in 0..32 {
                for x in 0..96 {
                    if y == 0 || (y < 28 && (z == 31 || z == 32)) {
                        cells[(x + 96 * (y + 32 * z)) as usize] = 1;
                    }
                }
            }
        }
        let handle = app
            .world_mut()
            .resource_mut::<Assets<VoxModel>>()
            .add(VoxModel::from_dense(size, &cells, vec![]));
        let volume = app
            .world_mut()
            .spawn((VoxelVolume::new(handle.clone()), VoxelCollider))
            .id();
        app.update();
        let far_coord = IVec3::new(2, 0, 2);
        let far_shape =
            app.world().non_send::<VoxelPhysics>().volumes[&volume].blocks[&far_coord].shape;
        let mut player = CharacterController::new(Vec3::new(4.8, 0.11, 2.0));
        for _ in 0..120 {
            player.step(
                app.world().non_send::<VoxelPhysics>().world(),
                Vec3::Z,
                false,
                false,
                1.0 / 120.0,
            );
        }
        assert!(
            player.position.z < 2.85,
            "walked through intact wall: {player:?}"
        );
        let ray_origin = Vec3::new(4.8, 1.4, 2.0);
        let (hit, removed) = crate::edit::carve_ray(app.world_mut(), ray_origin, Vec3::Z, 4.0, 1.3);
        assert!(hit.is_some() && removed > 0);
        app.update();
        let physics = app.world().non_send::<VoxelPhysics>();
        assert_eq!(physics.volumes[&volume].blocks[&far_coord].shape, far_shape);
        assert!(
            physics
                .world()
                .cast_ray_closest(
                    to_box3d(ray_origin),
                    to_box3d(Vec3::Z * 4.0),
                    box3d::QueryFilter::default()
                )
                .is_none()
        );
        assert!(crate::edit::raycast(app.world_mut(), ray_origin, Vec3::Z, 4.0).is_none());
        for _ in 0..120 {
            player.step(
                app.world().non_send::<VoxelPhysics>().world(),
                Vec3::Z,
                false,
                false,
                1.0 / 120.0,
            );
        }
        assert!(
            player.position.z > 5.0 && player.grounded,
            "could not walk through opening: {player:?}"
        );
    }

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

#[cfg(test)]
#[path = "physics/tests.rs"]
mod dynamics_tests;
