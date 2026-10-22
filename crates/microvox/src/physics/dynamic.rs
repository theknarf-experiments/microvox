//! Rigid voxel objects: exact greedy cuboid colliders and transformed PBR meshes.
use super::{VoxelPhysics, box3d, from_box3d, to_box3d};
use crate::{VoxModel, VoxelObject, VoxelVolume, VoxelWorld};
use bevy::asset::RenderAssetUsages;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::platform::collections::HashSet;
use bevy::prelude::*;

/// A root entity with unit scale, a VoxelVolume, and Box3D-driven translation
/// and rotation. Velocity fields initialize a new body; Box3D owns motion after that.
#[derive(Component, Clone, Debug)]
#[require(VoxelObject)]
pub struct VoxelDebris {
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub density: f32,
}
impl Default for VoxelDebris {
    fn default() -> Self {
        Self {
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            density: 500.0,
        }
    }
}

pub(super) struct NativeDynamic {
    pub body: box3d::BodyId,
    pub center: Vec3,
    generation: u64,
    revision: u64,
    model: AssetId<VoxModel>,
    voxel_size: f32,
}

#[derive(Component)]
pub(super) struct ObjectMeshState(u64, u64, f32);

/// Maximal disjoint cuboids cover every occupied cell exactly, including holes.
pub(crate) fn cuboids(model: &VoxModel) -> Vec<(IVec3, IVec3)> {
    let mut remaining: HashSet<IVec3> = model.occupied_voxels().map(|(p, _)| p).collect();
    let mut starts: Vec<_> = remaining.iter().copied().collect();
    starts.sort_unstable_by_key(|p| (p.z, p.y, p.x));
    let mut boxes = Vec::new();
    for min in starts {
        if !remaining.contains(&min) {
            continue;
        }
        let mut size = IVec3::ONE;
        while remaining.contains(&(min + IVec3::X * size.x)) {
            size.x += 1;
        }
        while (0..size.x).all(|x| remaining.contains(&(min + IVec3::new(x, size.y, 0)))) {
            size.y += 1;
        }
        while (0..size.y)
            .all(|y| (0..size.x).all(|x| remaining.contains(&(min + IVec3::new(x, y, size.z)))))
        {
            size.z += 1;
        }
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    remaining.remove(&(min + IVec3::new(x, y, z)));
                }
            }
        }
        boxes.push((min, size));
    }
    boxes
}

pub(super) fn sync_bodies(
    mut physics: NonSendMut<VoxelPhysics>,
    objects: Query<(Entity, &VoxelVolume, &Transform, &VoxelDebris), Without<ChildOf>>,
    models: Res<Assets<VoxModel>>,
    grid: Res<VoxelWorld>,
) {
    let physics = &mut *physics;
    physics.objects.retain(|entity, native| {
        if objects.get(*entity).is_ok_and(|(_, volume, _, _)| {
            models.get(&volume.model).is_some_and(|m| m.voxel_count > 0)
        }) {
            true
        } else {
            native.body.destroy();
            false
        }
    });
    for (entity, volume, transform, debris) in &objects {
        let Some(model) = models.get(&volume.model) else {
            continue;
        };
        if model.voxel_count == 0 {
            continue;
        }
        if physics.objects.get(&entity).is_some_and(|old| {
            old.generation == model.generation()
                && old.revision == model.revision()
                && old.model == volume.model.id()
                && old.voxel_size == grid.voxel_size
        }) {
            continue;
        }
        let center = model
            .occupied_voxels()
            .map(|(p, _)| p.as_vec3() + Vec3::splat(0.5))
            .sum::<Vec3>()
            / model.voxel_count as f32
            * grid.voxel_size;
        let (velocity, spin) = if let Some(old) = physics.objects.remove(&entity) {
            let spin = from_box3d(old.body.angular_velocity());
            let velocity = from_box3d(old.body.linear_velocity())
                + spin.cross(transform.rotation * (center - old.center));
            old.body.destroy();
            (velocity, spin)
        } else {
            (debris.linear_velocity, debris.angular_velocity)
        };
        let mut def = box3d::BodyDef::dynamic_at(to_box3d(transform.translation));
        def.rotation = to_rotation(transform.rotation);
        def.angular_damping = 0.15;
        def.linear_damping = 0.03;
        let body = physics.world.spawn_body(def);
        for (min, size) in cuboids(model) {
            let half = size.as_vec3() * grid.voxel_size * 0.5;
            let center = min.as_vec3() * grid.voxel_size + half;
            body.create_transformed_box(
                to_box3d(half),
                box3d::Transform::new(to_box3d(center), box3d::Quat::IDENTITY),
                box3d::ShapeDef {
                    density: debris.density,
                    friction: 0.7,
                    ..default()
                },
            );
        }
        body.set_linear_velocity(to_box3d(velocity));
        body.set_angular_velocity(to_box3d(spin));
        physics.objects.insert(
            entity,
            NativeDynamic {
                body,
                center,
                generation: model.generation(),
                revision: model.revision(),
                model: volume.model.id(),
                voxel_size: grid.voxel_size,
            },
        );
    }
}

pub(super) fn sync_transforms(
    physics: NonSend<VoxelPhysics>,
    mut objects: Query<(Entity, &mut Transform, &mut GlobalTransform), With<VoxelDebris>>,
) {
    for (entity, mut transform, mut global) in &mut objects {
        let Some(native) = physics.objects.get(&entity) else {
            continue;
        };
        let Some(pose) = native.body.transform() else {
            continue;
        };
        transform.translation = from_box3d(pose.p);
        transform.rotation = from_rotation(pose.q);
        *global = GlobalTransform::from(*transform);
    }
}

pub(crate) fn to_rotation(q: Quat) -> box3d::Quat {
    box3d::Quat::new(to_box3d(q.xyz()), q.w)
}
pub(crate) fn from_rotation(q: box3d::Quat) -> Quat {
    Quat::from_xyzw(q.v.x, q.v.y, q.v.z, q.s)
}

type ObjectMeshQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static VoxelVolume,
        Option<&'static ObjectMeshState>,
        Option<&'static Mesh3d>,
        Option<&'static MeshMaterial3d<StandardMaterial>>,
    ),
    With<VoxelObject>,
>;

pub(super) fn prepare_meshes(
    mut commands: Commands,
    models: Res<Assets<VoxModel>>,
    grid: Res<VoxelWorld>,
    meshes: Option<ResMut<Assets<Mesh>>>,
    materials: Option<ResMut<Assets<StandardMaterial>>>,
    objects: ObjectMeshQuery,
) {
    let (Some(mut meshes), Some(mut materials)) = (meshes, materials) else {
        return;
    };
    for (entity, volume, state, mesh, material) in &objects {
        let Some(model) = models.get(&volume.model) else {
            continue;
        };
        if state.is_some_and(|s| {
            s.0 == model.generation() && s.1 == model.revision() && s.2 == grid.voxel_size
        }) {
            continue;
        }
        let generated = object_mesh(model, grid.voxel_size);
        if let Some(mesh) = mesh {
            meshes.insert(mesh.id(), generated).unwrap();
        } else {
            commands
                .entity(entity)
                .insert(Mesh3d(meshes.add(generated)));
        }
        if material.is_none() {
            commands
                .entity(entity)
                .insert(MeshMaterial3d(materials.add(StandardMaterial {
                    base_color: Color::WHITE,
                    perceptual_roughness: 0.9,
                    ..default()
                })));
        }
        commands.entity(entity).insert(ObjectMeshState(
            model.generation(),
            model.revision(),
            grid.voxel_size,
        ));
    }
}

fn object_mesh(model: &VoxModel, scale: f32) -> Mesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut colors = Vec::new();
    let mut indices = Vec::new();
    for (p, value) in model.occupied_voxels() {
        let rgba = model
            .palette
            .get(value as usize - 1)
            .copied()
            .unwrap_or([0.5, 0.5, 0.5, 0.0]);
        for axis in 0..3 {
            for sign in [-1, 1] {
                let mut neighbor = p;
                neighbor[axis] += sign;
                if model.get(neighbor) != 0 {
                    continue;
                }
                let u = (axis + 1) % 3;
                let v = (axis + 2) % 3;
                let mut a = p.as_vec3();
                a[axis] += f32::from(sign > 0);
                let mut du = Vec3::ZERO;
                du[u] = 1.0;
                let mut dv = Vec3::ZERO;
                dv[v] = 1.0;
                let mut normal = Vec3::ZERO;
                normal[axis] = sign as f32;
                let start = positions.len() as u32;
                positions.extend([a, a + du, a + du + dv, a + dv].map(|p| (p * scale).to_array()));
                normals.extend([normal.to_array(); 4]);
                colors.extend([[rgba[0], rgba[1], rgba[2], 1.0]; 4]);
                let face = if sign > 0 {
                    [0, 1, 2, 0, 2, 3]
                } else {
                    [0, 2, 1, 0, 3, 2]
                };
                indices.extend(face.map(|i| start + i));
            }
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
    .with_inserted_indices(Indices::U32(indices))
}
