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
        .add_plugins((VoxelPhysicsPlugin, EquipmentPlugin))
        .add_systems(
            PostUpdate,
            crate::lights::attach_volume_lights.before(crate::VoxelSystems::Physics),
        );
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
fn imported_hanging_object_detaches_after_gun_damage_with_shared_model() {
    let mut app = app();
    let mut model = VoxModel::from_dense(UVec3::new(100, 42, 5), &[0; 21_000], vec![]);
    for y in 0..40 {
        model.set(IVec3::new(0, y, 2), 1);
    }
    for x in 0..33 {
        model.set(IVec3::new(x, 39, 2), 1);
    }
    for y in 24..39 {
        model.set(IVec3::new(32, y, 2), 1);
    }
    for x in 31..34 {
        for y in 21..24 {
            for z in 1..4 {
                model.set(IVec3::new(x, y, z), 1);
            }
        }
    }
    // Imported assets may already contain floating/disconnected decoration.
    model.set(IVec3::new(80, 30, 2), 1);
    let original_count = model.voxel_count;
    let handle = app
        .world_mut()
        .resource_mut::<Assets<VoxModel>>()
        .add(model);
    let pose = Transform::from_xyz(5.0, 2.0, -1.0);
    let original = app
        .world_mut()
        .spawn((
            VoxelVolume::new(handle.clone()),
            VoxelCollider,
            StructuralSupport::after_damage(128),
            pose,
        ))
        .id();
    let lamp_light = app
        .world_mut()
        .spawn((
            PointLight {
                intensity: 1234.0,
                ..default()
            },
            Transform::from_xyz(3.25, 2.25, 0.25),
            ChildOf(original),
            crate::lights::VoxelLightAttachment {
                voxel: IVec3::new(32, 22, 2),
            },
        ))
        .id();
    let destroyed_light = app
        .world_mut()
        .spawn((
            PointLight::default(),
            Transform::from_xyz(3.25, 3.25, 0.25),
            ChildOf(original),
            crate::lights::VoxelLightAttachment {
                voxel: IVec3::new(32, 32, 2),
            },
        ))
        .id();
    app.world_mut().spawn((
        VoxelVolume::new(handle.clone()),
        VoxelCollider,
        StructuralSupport::after_damage(128),
        Transform::from_xyz(25.0, 2.0, -1.0),
    ));
    app.update();
    assert!(detached(app.world_mut()).is_empty(), "no collapse on load");
    let removed = shoot(
        &mut app,
        pose.transform_point(Vec3::new(3.25, 3.25, 4.0)),
        Vec3::NEG_Z,
    );
    assert!(removed > 0);
    let fragments = detached(app.world_mut());
    assert_eq!(fragments.len(), 1, "the severed hanging object should fall");
    assert_eq!(count(app.world_mut()) + removed, original_count * 2);
    assert_eq!(
        app.world()
            .resource::<Assets<VoxModel>>()
            .get(&handle)
            .unwrap()
            .voxel_count,
        original_count,
        "the other instance must remain intact"
    );
    let edited_handle = &app.world().get::<VoxelVolume>(original).unwrap().model;
    assert_ne!(edited_handle.id(), handle.id());
    assert_ne!(
        app.world()
            .resource::<Assets<VoxModel>>()
            .get(edited_handle)
            .unwrap()
            .get(IVec3::new(80, 30, 2)),
        0,
        "untouched disconnected decoration should remain static"
    );
    let fragment = fragments[0];
    assert_eq!(
        app.world().get::<ChildOf>(lamp_light).unwrap().parent(),
        fragment
    );
    assert_eq!(
        app.world().get::<PointLight>(lamp_light).unwrap().intensity,
        1234.0
    );
    assert!(
        app.world().get_entity(destroyed_light).is_err(),
        "destroyed bulbs must stop lighting"
    );
    let light_start = app
        .world()
        .get::<GlobalTransform>(lamp_light)
        .unwrap()
        .translation();
    assert!(
        app.world()
            .non_send::<VoxelPhysics>()
            .dynamic_body(fragment)
            .is_some()
    );
    let start = app.world().get::<Transform>(fragment).unwrap().translation;
    for _ in 0..45 {
        app.update();
    }
    assert!(
        app.world()
            .get::<Transform>(fragment)
            .unwrap()
            .translation
            .y
            < start.y - 0.3
    );
    assert!(
        app.world()
            .get::<GlobalTransform>(lamp_light)
            .unwrap()
            .translation()
            .y
            < light_start.y - 0.3
    );
}

#[test]
fn damage_detachment_preserves_foundations_and_components_above_the_limit() {
    let mut app = app();
    let mut model = VoxModel::from_dense(UVec3::new(18, 12, 2), &[0; 432], vec![]);
    for x in 0..11 {
        model.set(IVec3::new(x, 10, 0), 1);
    }
    for x in 14..17 {
        model.set(IVec3::new(x, 10, 0), 1);
    }
    for y in 0..11 {
        model.set(IVec3::new(17, y, 1), 1);
    }
    model.set(IVec3::new(8, 8, 1), 1);
    let handle = app
        .world_mut()
        .resource_mut::<Assets<VoxModel>>()
        .add(model);
    app.world_mut().spawn((
        VoxelVolume::new(handle.clone()),
        VoxelCollider,
        StructuralSupport::after_damage(10),
    ));
    app.update();
    assert!(detached(app.world_mut()).is_empty());
    app.world_mut()
        .resource_mut::<Assets<VoxModel>>()
        .get_mut(&handle)
        .unwrap()
        .set(IVec3::new(8, 8, 1), 0);
    app.update();
    assert_eq!(detached(app.world_mut()).len(), 1);
    let model = app
        .world()
        .resource::<Assets<VoxModel>>()
        .get(&handle)
        .unwrap();
    assert_eq!(model.voxel_count, 22);
    assert_ne!(
        model.get(IVec3::new(0, 10, 0)),
        0,
        "large island stays static"
    );
    assert_ne!(
        model.get(IVec3::new(17, 0, 1)),
        0,
        "foundation stays static"
    );
    assert_eq!(
        model.get(IVec3::new(14, 10, 0)),
        0,
        "small island was released"
    );
}

#[test]
fn damage_detachment_checks_neighbours_of_an_emptied_storage_block() {
    let mut app = app();
    let mut model = VoxModel::from_dense(UVec3::new(65, 2, 1), &[0; 130], vec![]);
    model.set(IVec3::new(31, 0, 0), 1);
    for x in 31..65 {
        model.set(IVec3::new(x, 1, 0), 1);
    }
    let handle = app
        .world_mut()
        .resource_mut::<Assets<VoxModel>>()
        .add(model);
    app.world_mut().spawn((
        VoxelVolume::new(handle.clone()),
        VoxelCollider,
        StructuralSupport::after_damage(64),
    ));
    app.update();
    {
        let mut models = app.world_mut().resource_mut::<Assets<VoxModel>>();
        let mut model = models.get_mut(&handle).unwrap();
        for x in 32..64 {
            model.set(IVec3::new(x, 1, 0), 0);
        }
        assert!(!model.block_coords().any(|p| p == IVec3::X));
    }
    app.update();
    assert_eq!(detached(app.world_mut()).len(), 1);
    assert_eq!(count(app.world_mut()), 3);
}

#[test]
#[ignore = "requires assets/scenes/bistro.vox; run explicitly after scenes:voxelize"]
fn bistro_gun_detaches_street_lamp() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/scenes/bistro.vox"
    );
    let model = VoxModel::from_dot_vox(&dot_vox::load(path).unwrap()).unwrap();
    let before = model.voxel_count;
    let mut app = app();
    app.init_asset::<crate::VoxLights>()
        .add_systems(Update, crate::lights::spawn_volume_lights);
    let lights = serde_json::from_str::<crate::VoxLights>(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/scenes/bistro.lights.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let lights = app
        .world_mut()
        .resource_mut::<Assets<crate::VoxLights>>()
        .add(lights);
    let handle = app
        .world_mut()
        .resource_mut::<Assets<VoxModel>>()
        .add(model);
    app.world_mut().spawn((
        VoxelVolume::new(handle),
        crate::VoxelVolumeLights::new(lights),
        VoxelCollider,
        StructuralSupport::after_damage(32_768),
    ));
    app.update();
    assert_eq!(app.world().non_send::<VoxelPhysics>().dynamic_count(), 0);
    let mut removed = 0;
    for _ in 0..2 {
        removed += shoot(
            &mut app,
            Vec3::new(82.0, 6.5, 88.0),
            Vec3::new(-1.0, 0.0, 0.25),
        );
    }
    assert!(removed > 0);
    assert_eq!(count(app.world_mut()) + removed, before);
    let fragments = detached(app.world_mut());
    assert!(!fragments.is_empty(), "severed lamp remained static");
    let travelling_lights: Vec<_> = app
        .world_mut()
        .query::<(Entity, &ChildOf, &PointLight)>()
        .iter(app.world())
        .filter(|(_, parent, _)| fragments.contains(&parent.parent()))
        .map(|(e, _, light)| (e, light.intensity))
        .collect();
    assert!(
        !travelling_lights.is_empty(),
        "scene light stayed behind when the lamp detached"
    );
    let lamp = fragments
        .into_iter()
        .max_by_key(|&e| {
            let volume = app.world().get::<VoxelVolume>(e).unwrap();
            app.world()
                .resource::<Assets<VoxModel>>()
                .get(&volume.model)
                .unwrap()
                .voxel_count
        })
        .unwrap();
    let center = app
        .world()
        .non_send::<VoxelPhysics>()
        .objects
        .get(&lamp)
        .unwrap()
        .center;
    let start = app
        .world()
        .get::<Transform>(lamp)
        .unwrap()
        .transform_point(center);
    for _ in 0..90 {
        app.update();
    }
    let end = app
        .world()
        .get::<Transform>(lamp)
        .unwrap()
        .transform_point(center);
    assert!(
        end.y < start.y - 0.3,
        "lamp didn't fall: {start:?} -> {end:?}"
    );
    assert!(end.y > 4.0, "lamp fell through the bistro street: {end:?}");
    for (entity, intensity) in travelling_lights {
        assert_eq!(
            app.world().get::<PointLight>(entity).unwrap().intensity,
            intensity
        );
        assert!(
            app.world()
                .get::<GlobalTransform>(entity)
                .unwrap()
                .translation()
                .y
                < 9.0
        );
    }
    eprintln!("Bistro lamp: removed {removed} cells; centre {start:?} -> {end:?}");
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
