# Microvox

A Bevy microvoxel renderer with optional Box3D physics.

## Walk around the bistro

With `assets/scenes/bistro.vox` available (`mise run scenes:download` then
`mise run scenes:voxelize` to generate it):

```sh
cargo run --release -- --scene bistro
```

Right click to capture the mouse; Escape releases it for the time slider.
WASD moves, Space jumps, Shift runs. F switches between walking and flying
(E/Q move up/down while flying). R returns to the initial spawn.
`--fly` starts with the original inspection camera. Walking starts on the
bistro street after its collision mesh loads.

All occupied voxels, including glass, are solid. Collision uses the full voxel
resolution independently of render LOD. The controller is a 1.8 m capsule with
an eye height of 1.62 m, a 0.3 m radius, and a 0.35 m step height. Headless runs
keep the remotely controlled camera used by the rendering scripts.

## Physics in another app

Enable `microvox`'s `physics` feature, add `VoxelPhysicsPlugin`, and attach
`VoxelCollider` to each `VoxelVolume` that should collide. Colliders load with
the assets and rebuild when their model, placement, or voxel size changes;
removing the component or despawning the volume removes collision. Placement
matches rendering: translation snaps to the voxel grid; rotation and scale
are ignored.

`NonSend<VoxelPhysics>` exposes the Box3D world on the main thread. Its rigid
bodies step in `FixedUpdate`; the reusable `physics::character::CharacterController`
accepts a movement direction and jump edge at a fixed timestep. The example
uses 120 Hz with interpolated camera positions. This first integration provides
static voxel collision and a player capsule; dynamic Bevy body synchronization
is future work.

```sh
cargo test -p microvox --features physics --lib
cargo test -p microvox --features physics walks_bistro_street -- --ignored --nocapture
```
