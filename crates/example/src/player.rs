//! Windowed first-person input and camera presentation.
use bevy::input::mouse::AccumulatedMouseMotion;
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, CursorOptions, PrimaryWindow};
use microvox::VoxelVolume;
use microvox::physics::character::{CharacterController, EYE_HEIGHT};
use microvox::physics::{VoxelCollider, VoxelPhysics, box3d, from_box3d, to_box3d};

const DT: f32 = 1.0 / 120.0;

pub struct PlayerPlugin;

impl Plugin for PlayerPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(microvox::physics::equipment::EquipmentPlugin)
            .add_systems(Update, (update_player, equipment_input).chain());
    }
}

/// Equipment input follows mouse look so the shot uses the current view.
fn equipment_input(world: &mut World) {
    use microvox::physics::equipment::{EquipmentItem, EquipmentState, use_equipped};
    let captured = world
        .query_filtered::<(&Window, &CursorOptions), With<PrimaryWindow>>()
        .iter(world)
        .any(|(w, c)| w.focused && c.grab_mode != CursorGrabMode::None);
    if !captured {
        return;
    }
    let keys = world.resource::<ButtonInput<KeyCode>>();
    let select = if keys.just_pressed(KeyCode::Digit1) {
        Some(EquipmentItem::Gun)
    } else if keys.just_pressed(KeyCode::Digit2) {
        Some(EquipmentItem::Tnt)
    } else {
        None
    };
    let reset = keys.just_pressed(KeyCode::Backspace);
    if reset && world.contains_resource::<microvox::physics::lab::LabSession>() {
        microvox::physics::lab::reset(world);
        return;
    }
    if let Some(item) = select {
        world.resource_mut::<EquipmentState>().selected = item;
    }
    let selected = world.resource::<EquipmentState>().selected;
    let mouse = world.resource::<ButtonInput<MouseButton>>();
    let use_item = if selected == EquipmentItem::Gun {
        mouse.pressed(MouseButton::Left)
    } else {
        mouse.just_pressed(MouseButton::Left)
    };
    if !use_item {
        return;
    }
    let Some(camera) = world
        .query_filtered::<&Transform, With<Player>>()
        .iter(world)
        .next()
        .copied()
    else {
        return;
    };
    use_equipped(world, camera.translation, *camera.forward());
}

#[derive(Component)]
pub struct Player {
    controller: CharacterController,
    previous: Vec3,
    spawn_eye: Vec3,
    spawn_rotation: Quat,
    accumulator: f32,
    jump_pending: bool,
    initialized: bool,
    fly: bool,
}

impl Player {
    pub fn new(camera: &Transform, fly: bool) -> Self {
        let position = camera.translation - Vec3::Y * EYE_HEIGHT;
        Self {
            controller: CharacterController::new(position),
            previous: position,
            spawn_eye: camera.translation,
            spawn_rotation: camera.rotation,
            accumulator: 0.0,
            jump_pending: false,
            initialized: false,
            fly,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn update_player(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    physics: NonSend<VoxelPhysics>,
    volumes: Query<Entity, (With<VoxelVolume>, With<VoxelCollider>)>,
    mut windows: Query<(&Window, &mut CursorOptions), With<PrimaryWindow>>,
    mut players: Query<(&mut Player, &mut Transform)>,
) {
    let Ok((window, mut cursor)) = windows.single_mut() else {
        return;
    };
    if !window.focused || keys.just_pressed(KeyCode::Escape) {
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
    } else if mouse.just_pressed(MouseButton::Right) {
        cursor.grab_mode = CursorGrabMode::Locked;
        cursor.visible = false;
    }
    let captured = window.focused && cursor.grab_mode != CursorGrabMode::None;
    let ready = !volumes.is_empty() && volumes.iter().all(|e| physics.is_ready(e));
    for (mut player, mut camera) in &mut players {
        if captured {
            let (mut yaw, mut pitch, _) = camera.rotation.to_euler(EulerRot::YXZ);
            yaw -= motion.delta.x * 0.002;
            pitch = (pitch - motion.delta.y * 0.002).clamp(-1.54, 1.54);
            camera.rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
        }
        if window.focused && keys.just_pressed(KeyCode::KeyF) {
            player.fly = !player.fly;
            player.initialized = false;
            player.accumulator = 0.0;
            info!("camera mode: {}", if player.fly { "fly" } else { "walk" });
        }
        if window.focused && keys.just_pressed(KeyCode::KeyR) {
            camera.translation = player.spawn_eye;
            camera.rotation = player.spawn_rotation;
            player.initialized = false;
        }
        let mut direction = Vec3::ZERO;
        if captured {
            let axis = |positive, negative| {
                f32::from(keys.pressed(positive)) - f32::from(keys.pressed(negative))
            };
            direction = Vec3::new(
                axis(KeyCode::KeyD, KeyCode::KeyA),
                0.0,
                axis(KeyCode::KeyS, KeyCode::KeyW),
            );
        }
        let sprint = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
        if player.fly {
            if captured {
                let mut velocity = camera.rotation * direction;
                velocity.y +=
                    f32::from(keys.pressed(KeyCode::KeyE)) - f32::from(keys.pressed(KeyCode::KeyQ));
                camera.translation += velocity.normalize_or_zero()
                    * if sprint { 12.0 } else { 3.0 }
                    * time.delta_secs();
            }
            continue;
        }
        if !ready {
            continue;
        }
        if !player.initialized {
            // Start from an eye-height seed, so the ray hits the street below
            // rather than a rooftop above the player. Search nearby if obstructed.
            let seed = camera.translation;
            let mut spawn = None;
            for offset in [Vec3::ZERO, Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z] {
                let eye = seed + offset;
                if let Some(hit) = physics.world().cast_ray_closest(
                    to_box3d(eye),
                    to_box3d(Vec3::Y * -100.0),
                    box3d::QueryFilter::default(),
                ) {
                    let feet = from_box3d(hit.point) + Vec3::Y * 0.01;
                    if hit.normal.y >= 0.7
                        && CharacterController::has_clearance(physics.world(), feet)
                    {
                        spawn = Some(feet);
                        break;
                    }
                }
            }
            let Some(feet) = spawn else {
                // Stay in fly mode if no safe standing place is available.
                player.fly = true;
                warn!("no standing clearance here; fly to open ground and press F to walk");
                continue;
            };
            player.controller = CharacterController::new(feet);
            player.previous = feet;
            player.accumulator = 0.0;
            player.initialized = true;
        }
        player.jump_pending |= captured && keys.just_pressed(KeyCode::Space);
        if !captured {
            player.jump_pending = false;
        }
        let yaw = camera.rotation.to_euler(EulerRot::YXZ).0;
        let wish = Quat::from_rotation_y(yaw) * direction;
        player.accumulator += time.delta_secs().min(0.1);
        while player.accumulator >= DT {
            player.previous = player.controller.position;
            let jump = std::mem::take(&mut player.jump_pending);
            player
                .controller
                .step(physics.world(), wish, sprint, jump, DT);
            player.accumulator -= DT;
        }
        camera.translation = player
            .previous
            .lerp(player.controller.position, player.accumulator / DT)
            + Vec3::Y * EYE_HEIGHT;
        if player.controller.position.y < -20.0 {
            camera.translation = player.spawn_eye;
            player.initialized = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::asset::AssetApp;
    use bevy::time::TimeUpdateStrategy;
    use microvox::physics::VoxelPhysicsPlugin;
    use microvox::{VoxModel, VoxelWorld};
    use std::time::Duration;

    /// Exercise the windowed input/controller systems with an ECS window only:
    /// no winit, GPU, operating-system window, or physical input is involved.
    #[test]
    fn mouse_capture_walk_jump_release_and_fly() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default(), TransformPlugin))
            .init_asset::<VoxModel>()
            .insert_resource(VoxelWorld::default())
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
                1.0 / 60.0,
            )))
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<AccumulatedMouseMotion>()
            .add_plugins((VoxelPhysicsPlugin, PlayerPlugin));
        let model = app
            .world_mut()
            .resource_mut::<Assets<VoxModel>>()
            .add(VoxModel::from_dense(
                UVec3::new(100, 1, 100),
                &vec![1; 10_000],
                vec![],
            ));
        app.world_mut()
            .spawn((VoxelVolume::new(model), VoxelCollider));
        let window = app
            .world_mut()
            .spawn((Window::default(), PrimaryWindow))
            .id();
        let initial = Transform::from_xyz(5.0, 3.0, 5.0);
        let camera = app
            .world_mut()
            .spawn((Player::new(&initial, false), initial))
            .id();
        app.update();
        app.update();
        assert!(app.world().get::<Player>(camera).unwrap().initialized);
        let start = app.world().get::<Transform>(camera).unwrap().translation;
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyW);
        for _ in 0..60 {
            app.update();
        }
        let walked = app.world().get::<Transform>(camera).unwrap().translation;
        assert!(walked.z < start.z - 2.5, "{start:?} -> {walked:?}");
        assert!((walked.y - (0.1 + EYE_HEIGHT)).abs() < 0.03, "{walked:?}");
        assert_eq!(
            app.world().get::<CursorOptions>(window).unwrap().grab_mode,
            CursorGrabMode::Locked
        );
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .clear();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(KeyCode::KeyW);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Space);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        for _ in 0..12 {
            app.update();
        }
        assert!(app.world().get::<Transform>(camera).unwrap().translation.y > walked.y + 0.5);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        app.update();
        assert!(app.world().get::<CursorOptions>(window).unwrap().visible);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyF);
        app.update();
        assert!(app.world().get::<Player>(camera).unwrap().fly);
        // A click over the UI must not edit the world. Capturing the mouse
        // then holding fire must run the same carve API as headless commands.
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
        *app.world_mut().get_mut::<Transform>(camera).unwrap() =
            Transform::from_xyz(5.0, 3.0, 5.0).looking_at(Vec3::new(5.0, 0.0, 5.0), Vec3::Z);
        let count = |app: &mut App| {
            let handle = app
                .world_mut()
                .query::<&VoxelVolume>()
                .iter(app.world())
                .next()
                .unwrap()
                .model
                .clone();
            app.world()
                .resource::<Assets<VoxModel>>()
                .get(&handle)
                .unwrap()
                .voxel_count
        };
        let before = count(&mut app);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        assert_eq!(count(&mut app), before);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Right);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        assert!(count(&mut app) < before);
    }
}
