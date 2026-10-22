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

Hold the left mouse button to carve a spherical hole where the crosshair points
(1.5 m radius, 30 m reach, five shots per second). Rendering and collision update
from the same voxel edits, so openings can be walked through. Edits last for the
current session; restarting reloads the original scene.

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

Collision is split into 32³ chunk meshes. Voxel edits replace only affected
meshes and their boundary neighbours; moving a volume repositions its body.

`NonSend<VoxelPhysics>` exposes the Box3D world on the main thread. Its rigid
bodies step in `FixedUpdate`; the reusable `physics::character::CharacterController`
accepts a movement direction and jump edge at a fixed timestep. The example
uses 120 Hz with interpolated camera positions. This first integration provides
static voxel collision and a player capsule; dynamic Bevy body synchronization
is future work.


## Editing voxels

`VoxModel::set` changes a cell and `VoxModel::carve_sphere` removes cells in model
voxel units. `microvox::edit::{raycast, carve_ray, carve_sphere}` use world-space
metres and snapped volume placement. World-space carving copies shared models
when needed so another instance of the same asset stays intact.

The renderer rebuilds affected chunks, including face and mip padding, and keeps
unchanged chunks in their GPU slots. Lighting caches reset on geometry changes
to avoid stale shadows. Physical materials, falling sand/liquids, and detached
rigid-body fragments are subsequent stages.

Headless editing uses the same API as mouse input. Start the app with
`cargo run --release -- --headless --scene bistro`, then in another terminal:

```sh
python3 scripts/microvox-ctl.py wait --timeout 120
python3 scripts/microvox-ctl.py camera 82 6.715 88 --look-at 62 6.715 88
python3 scripts/microvox-ctl.py destruct --radius 1.5
python3 scripts/microvox-ctl.py screenshot /tmp/bistro-carved.png
python3 scripts/microvox-ctl.py exit
```

The `microvox/destruct` remote method also accepts `center` for a direct sphere,
or `origin` and `direction` for an explicit ray. It returns `removed_voxels` and
the ray hit. A miss or repeated empty edit removes zero cells.

## Tests

```sh
cargo test --workspace --all-targets
cargo test -p microvox --features physics walks_bistro_street -- --ignored --nocapture
cargo test --workspace bistro_carve_updates_render_and_collision_locally -- --ignored --nocapture
```
