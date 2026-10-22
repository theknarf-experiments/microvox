use super::*;
use bevy::asset::AssetApp;
use bevy::time::TimeUpdateStrategy;
use equipment::{EquipmentItem, EquipmentPlugin, EquipmentState, TntCharge, use_equipped};
use std::time::Duration;

fn app() -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
        .init_asset::<VoxModel>()
        .insert_resource(VoxelWorld::default())
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .add_plugins((VoxelPhysicsPlugin, EquipmentPlugin));
    app
}
fn count(world: &mut World) -> usize {
    let handles: Vec<_> = world
        .query::<&VoxelVolume>()
        .iter(world)
        .map(|v| v.model.clone())
        .collect();
    let models = world.resource::<Assets<VoxModel>>();
    handles
        .iter()
        .map(|h| models.get(h).unwrap().voxel_count)
        .sum()
}
fn detached(world: &mut World) -> Vec<Entity> {
    world
        .query::<(Entity, &Name)>()
        .iter(world)
        .filter_map(|(e, n)| (n.as_str() == "Detached voxel debris").then_some(e))
        .collect()
}
fn shoot(app: &mut App, origin: Vec3, direction: Vec3) -> usize {
    app.world_mut().resource_mut::<EquipmentState>().cooldown = 0.0;
    let shot = use_equipped(app.world_mut(), origin, direction).unwrap();
    app.update();
    shot.removed
}

#[test]
fn cuboids_preserve_concave_geometry_and_cell_count() {
    let mut model = VoxModel::from_dense(UVec3::splat(5), &[1; 125], vec![]);
    model.carve_sphere(Vec3::splat(2.5), 1.1);
    let mut covered: bevy::platform::collections::HashSet<IVec3> = Default::default();
    for (min, size) in dynamic::cuboids(&model) {
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    let p = min + IVec3::new(x, y, z);
                    assert_ne!(model.get(p), 0);
                    assert!(covered.insert(p));
                }
            }
        }
    }
    assert_eq!(covered.len(), model.voxel_count);
}

#[test]
fn gun_severs_both_arch_supports_without_losing_surviving_voxels() {
    let mut app = app();
    lab::spawn(app.world_mut());
    app.update();
    let before = count(app.world_mut());
    let mut removed = 0;
    for _ in 0..2 {
        removed += shoot(&mut app, Vec3::new(-1.4, 0.6, 4.0), Vec3::NEG_Z);
    }
    assert!(
        detached(app.world_mut()).is_empty(),
        "one support should still hold the arch"
    );
    for _ in 0..2 {
        removed += shoot(&mut app, Vec3::new(1.4, 0.6, 4.0), Vec3::NEG_Z);
    }
    let fragments = detached(app.world_mut());
    assert_eq!(
        fragments.len(),
        1,
        "both supports should release one connected lintel"
    );
    assert_eq!(count(app.world_mut()) + removed, before);
    let fragment = fragments[0];
    let model_handle = app
        .world()
        .get::<VoxelVolume>(fragment)
        .unwrap()
        .model
        .clone();
    let voxels = app
        .world()
        .resource::<Assets<VoxModel>>()
        .get(&model_handle)
        .unwrap()
        .voxel_count;
    let body = app
        .world()
        .non_send::<VoxelPhysics>()
        .dynamic_body(fragment)
        .unwrap();
    assert!((body.mass() - voxels as f32 * 0.001 * 500.0).abs() < 0.02);
    let start = app.world().get::<Transform>(fragment).unwrap().translation;
    for _ in 0..90 {
        app.update();
    }
    let end = app.world().get::<Transform>(fragment).unwrap().translation;
    assert!(
        end.y < start.y - 0.3,
        "fragment didn't fall: {start:?} -> {end:?}"
    );
    assert!(end.y > -0.1, "fragment fell through the floor: {end:?}");
}

#[test]
fn thrown_tnt_moves_before_fuse_then_explodes_once_and_resets_cleanly() {
    let mut app = app();
    lab::spawn(app.world_mut());
    app.update();
    app.world_mut().resource_mut::<EquipmentState>().selected = EquipmentItem::Tnt;
    let action = use_equipped(
        app.world_mut(),
        Vec3::new(0.0, 1.7, 7.0),
        Vec3::new(0.0, -0.05, -1.0),
    )
    .unwrap();
    let charge = action.projectile.unwrap();
    let start = *app.world().get::<Transform>(charge).unwrap();
    for _ in 0..30 {
        app.update();
    }
    let moved = app.world().get::<Transform>(charge).unwrap();
    assert!(moved.translation.distance(start.translation) > 1.0);
    assert!(moved.rotation.angle_between(start.rotation) > 0.1);
    assert_eq!(app.world().resource::<EquipmentState>().explosions, 0);
    assert!(app.world().get::<TntCharge>(charge).unwrap().remaining > 0.0);
    for _ in 0..110 {
        app.update();
    }
    assert!(app.world().get_entity(charge).is_err());
    assert_eq!(app.world().resource::<EquipmentState>().explosions, 1);
    assert!(
        app.world().resource::<EquipmentState>().last_removed > 0,
        "removed {}",
        app.world().resource::<EquipmentState>().last_removed
    );
    assert!(
        !detached(app.world_mut()).is_empty(),
        "TNT should release the arch: blast {:?}, removed {}",
        app.world().resource::<EquipmentState>().last_blast,
        app.world().resource::<EquipmentState>().last_removed
    );
    lab::reset(app.world_mut());
    app.update();
    assert_eq!(app.world().non_send::<VoxelPhysics>().dynamic_count(), 3);
    assert!(detached(app.world_mut()).is_empty());
    assert_eq!(
        app.world_mut()
            .query::<&TntCharge>()
            .iter(app.world())
            .count(),
        0
    );
    assert_eq!(app.world().resource::<EquipmentState>().explosions, 0);
}

#[test]
fn rigid_object_raycast_and_edit_follow_rotation() {
    let mut app = app();
    let handle = app
        .world_mut()
        .resource_mut::<Assets<VoxModel>>()
        .add(VoxModel::from_dense(UVec3::new(8, 2, 2), &[1; 32], vec![]));
    let pose = Transform::from_xyz(2.0, 3.0, 1.0).with_rotation(Quat::from_rotation_y(0.7));
    app.world_mut().spawn((
        VoxelVolume::new(handle.clone()),
        VoxelDebris::default(),
        pose,
        GlobalTransform::from(pose),
    ));
    app.update();
    let local_start = Vec3::new(0.4, 0.1, 1.0);
    let start = pose.transform_point(local_start);
    let direction = pose.rotation * Vec3::NEG_Z;
    let hit = crate::edit::raycast(app.world_mut(), start, direction, 2.0).unwrap();
    assert!((hit.distance - 0.8).abs() < 0.001);
    let removed = crate::edit::carve_sphere(
        app.world_mut(),
        pose.transform_point(Vec3::new(0.4, 0.1, 0.1)),
        0.16,
    );
    assert!(removed > 0);
    app.update();
    assert!(crate::edit::raycast(app.world_mut(), start, direction, 2.0).is_none());
}

#[test]
fn blast_is_larger_than_a_gunshot_and_protected_floor_survives() {
    let mut app = app();
    lab::spawn(app.world_mut());
    app.update();
    let gun = shoot(&mut app, Vec3::new(-4.4, 1.4, 4.0), Vec3::NEG_Z);
    lab::reset(app.world_mut());
    app.update();
    let before = count(app.world_mut());
    let blast = equipment::explode(app.world_mut(), Vec3::new(-4.4, 0.4, 0.0), 2.0);
    app.update();
    assert!(blast > gun * 10);
    assert_eq!(count(app.world_mut()) + blast, before);
    assert!(
        crate::edit::raycast(app.world_mut(), Vec3::new(-4.4, 0.1, 0.0), Vec3::NEG_Y, 0.5)
            .is_some()
    );
}

#[test]
fn support_connectivity_crosses_chunk_boundaries_and_ignores_diagonals() {
    let mut app = app();
    let mut model = VoxModel::from_dense(UVec3::new(66, 3, 3), &[0; 594], vec![]);
    for x in 0..66 {
        model.set(IVec3::new(x, 1, 1), 1);
    }
    model.set(IVec3::new(0, 0, 1), 1);
    model.set(IVec3::new(64, 2, 2), 1);
    let handle = app
        .world_mut()
        .resource_mut::<Assets<VoxModel>>()
        .add(model);
    app.world_mut().spawn((
        VoxelVolume::new(handle.clone()),
        VoxelCollider,
        StructuralSupport::default(),
    ));
    app.update();
    assert_eq!(
        detached(app.world_mut()).len(),
        1,
        "diagonal contact isn't structural support"
    );
    app.world_mut()
        .resource_mut::<Assets<VoxModel>>()
        .get_mut(&handle)
        .unwrap()
        .set(IVec3::new(32, 1, 1), 0);
    app.update();
    assert_eq!(
        detached(app.world_mut()).len(),
        2,
        "cut across the storage boundary didn't detach the beam"
    );
    assert_eq!(count(app.world_mut()), 67);
}

#[test]
fn cutting_a_moving_piece_splits_it_into_independent_bodies() {
    let mut app = app();
    let handle = app
        .world_mut()
        .resource_mut::<Assets<VoxModel>>()
        .add(VoxModel::from_dense(UVec3::new(5, 1, 1), &[1; 5], vec![]));
    let pose = Transform::from_xyz(0.0, 3.0, 0.0).with_rotation(Quat::from_rotation_y(0.5));
    let original = app
        .world_mut()
        .spawn((
            VoxelVolume::new(handle.clone()),
            VoxelDebris {
                linear_velocity: Vec3::X,
                angular_velocity: Vec3::Y,
                ..default()
            },
            pose,
            GlobalTransform::from(pose),
        ))
        .id();
    app.update();
    app.world_mut()
        .resource_mut::<Assets<VoxModel>>()
        .get_mut(&handle)
        .unwrap()
        .set(IVec3::new(2, 0, 0), 0);
    app.update();
    assert!(app.world().get_entity(original).is_err());
    let fragments = detached(app.world_mut());
    assert_eq!(fragments.len(), 2);
    assert_eq!(app.world().non_send::<VoxelPhysics>().dynamic_count(), 2);
    assert_eq!(count(app.world_mut()), 4);
    for fragment in fragments {
        let body = app
            .world()
            .non_send::<VoxelPhysics>()
            .dynamic_body(fragment)
            .unwrap();
        assert!(from_box3d(body.linear_velocity()).x > 0.8);
        assert!(from_box3d(body.angular_velocity()).y > 0.8);
    }
}

#[test]
fn lab_targets_do_not_compete_for_static_renderer_chunk_slots() {
    let mut app = app();
    lab::spawn(app.world_mut());
    app.update();
    let volumes: Vec<_> = app
        .world_mut()
        .query_filtered::<(Entity, &VoxelVolume, &GlobalTransform), Without<crate::VoxelObject>>()
        .iter(app.world())
        .map(|(e, v, t)| {
            (
                e,
                v.model.clone(),
                (t.translation() / 0.1).round().as_ivec3(),
            )
        })
        .collect();
    let models = app.world().resource::<Assets<VoxModel>>();
    let mut owners: bevy::platform::collections::HashMap<IVec3, Entity> = Default::default();
    for (entity, handle, offset) in volumes {
        for (p, _) in models.get(&handle).unwrap().occupied_voxels() {
            let chunk = (p + offset).div_euclid(IVec3::splat(32));
            if let Some(owner) = owners.insert(chunk, entity) {
                assert_eq!(owner, entity, "different targets share chunk {chunk:?}");
            }
        }
    }
}
