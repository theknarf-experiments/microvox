//! Deterministic fixtures for comparing precision cuts with timed explosives.
use super::{StructuralSupport, VoxelCollider, VoxelDebris};
use crate::{VoxModel, VoxelObject, VoxelVolume, VoxelWorld};
use bevy::prelude::*;

#[derive(Component)]
pub struct LabEntity;
#[derive(Resource, Default)]
pub struct LabSession {
    pub resets: u64,
}

/// Spawn a tiled floor, wall, two-pillar arch, cantilever and loose blocks.
/// No downloaded assets, window or renderer are needed for this fixture.
pub fn spawn(world: &mut World) {
    if !world.contains_resource::<LabSession>() {
        world.insert_resource(LabSession::default());
    }
    let scale = world.resource::<VoxelWorld>().voxel_size;
    // Dimensions are intentionally in voxels: lab geometry and gun cuts are
    // designed for the example's default 10 cm cells.
    let palette = vec![
        [0.13, 0.19, 0.25, 0.0],
        [0.19, 0.27, 0.34, 0.0],
        [0.65, 0.20, 0.08, 0.0],
        [0.12, 0.42, 0.62, 0.0],
        [0.85, 0.58, 0.12, 0.0],
        [0.60, 0.65, 0.68, 0.0],
    ];
    let floor_size = UVec3::new(160, 1, 160);
    let mut floor = vec![1; 160 * 160];
    for z in 0..160 {
        for x in 0..160 {
            floor[x + 160 * z] = if (x / 10 + z / 10) % 2 == 0 { 1 } else { 2 };
        }
    }
    let floor_handle = world
        .resource_mut::<Assets<VoxModel>>()
        .add(VoxModel::from_dense(floor_size, &floor, palette.clone()));
    let t = Transform::from_xyz(-80.0 * scale, -scale, -80.0 * scale);
    world.spawn((
        Name::new("Lab floor"),
        crate::VoxelIndestructible,
        LabEntity,
        VoxelVolume::new(floor_handle),
        VoxelObject,
        VoxelCollider,
        t,
        GlobalTransform::from(t),
    ));
    // Separate static volumes must occupy distinct world-grid chunks.
    for (name, kind, origin) in [
        ("Cutting wall", 0, Vec3::new(-6.4, 0.0, -0.2)),
        ("Two-pillar arch", 1, Vec3::new(-1.6, 0.0, -0.2)),
        ("Cantilever", 2, Vec3::new(3.2, 0.0, -0.2)),
    ] {
        let size = UVec3::new(32, 28, 4);
        let mut cells = vec![0; (size.x * size.y * size.z) as usize];
        for z in 0..4 {
            for y in 0..28 {
                for x in 0..32 {
                    let occupied = match kind {
                        0 => true,
                        1 => !(4..28).contains(&x) || y >= 24,
                        _ => x < 4 || y >= 24,
                    };
                    if occupied {
                        cells[(x + 32 * (y + 28 * z)) as usize] = if y == 0 {
                            5
                        } else if kind == 0 {
                            3
                        } else if y >= 24 {
                            4
                        } else {
                            6
                        };
                    }
                }
            }
        }
        let handle = world
            .resource_mut::<Assets<VoxModel>>()
            .add(VoxModel::from_dense(size, &cells, palette.clone()));
        let t = Transform::from_translation(origin * (scale / 0.1));
        world.spawn((
            Name::new(name),
            LabEntity,
            VoxelVolume::new(handle),
            VoxelCollider,
            StructuralSupport::default(),
            t,
            GlobalTransform::from(t),
        ));
    }
    let block = world
        .resource_mut::<Assets<VoxModel>>()
        .add(VoxModel::from_dense(UVec3::splat(5), &[3; 125], palette));
    for y in 0..3 {
        let t = Transform::from_xyz(-3.0, 0.05 + y as f32 * 0.52, 3.0);
        world.spawn((
            Name::new("Loose test block"),
            LabEntity,
            VoxelVolume::new(block.clone()),
            VoxelDebris::default(),
            t,
            GlobalTransform::from(t),
        ));
    }
}

pub fn reset(world: &mut World) {
    let entities: Vec<_> = world
        .query_filtered::<Entity, Or<(With<LabEntity>, With<VoxelDebris>)>>()
        .iter(world)
        .collect();
    for entity in entities {
        world.despawn(entity);
    }
    if let Some(mut state) = world.get_resource_mut::<super::equipment::EquipmentState>() {
        *state = default();
    }
    if let Some(mut pending) = world.get_resource_mut::<super::equipment::PendingImpulses>() {
        pending.0.clear();
    }
    world.resource_mut::<LabSession>().resets += 1;
    spawn(world);
}
