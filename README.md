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

Select the gun with `1` or throwable TNT with `2`, then use the left mouse
button. The gun fires small hitscan cuts while held; TNT throws once per click,
falls and bounces in Box3D, then explodes after two seconds. F1/F2/F3 toggle
shadows, sky light and bloom. Edits last for the current session.

Imported scenes also detach small disconnected pieces near damage: sever a lamp's
connection to its surroundings and the remaining lamp falls as a Box3D body.
Existing disconnected decoration stays in place until nearby geometry is edited.

## Destruction lab

```sh
cargo run --release -- --scene destruction
```

No scene downloads are needed. The lab contains a cutting wall on the left,
a two-pillar arch in the centre, a cantilever on the right, and loose blocks.
Right click to capture the mouse, then use WASD, Space and Shift as usual.
Backspace resets the targets, debris, TNT and equipment counters while keeping
the camera in place.

The yellow bottom row marks foundation anchors. Try two shots through each arch
pillar near the base: one pillar still supports the lintel; cutting both releases
it. Alternatively throw TNT at the arch from the starting position. The HUD shows
the selected equipment, active charges, remaining fuse and last removed-cell count.
The gun has a 0.28 m cut radius, 60 m reach and 0.15 s cooldown. TNT has a 2.5 m
blast radius, a 2 s fuse and a 0.6 s throw cooldown. Equipment has unlimited ammo
in this sandbox. The tiled test platform is protected from voxel damage.

Detached pieces preserve surviving voxels and palette colours, fall and rotate
as independent Box3D bodies, and can be shot apart again. Mass follows voxel
volume and density; exact compound cuboids preserve holes and concave shapes.

`StructuralSupport` is opt-in and configurable per volume. Its default checks the entire
model for six-face connectivity to the bottom anchor layer, including across
storage-chunk boundaries; the lab uses this for full structural collapse.
`StructuralSupport::after_damage(limit)` checks around edited bricks instead,
without analysing an entire imported scene on every shot. The example applies
this to all imported models with a 32,768-voxel limit per disconnected piece.
Larger pieces stay static, as do pieces touching the bottom anchor layer.
This is a connectivity model; material strength, bending/stress, impact fracture
and support shared between separate volumes are future work.

`VoxelDebris` drives root entities with unit scale from Box3D. `VoxelObject`
surface meshes preserve palette emission and glass transmission while moving
continuously. They share terrain's shading functions, light cache, traced sun
visibility, sky lighting and cloud shadows. Opaque moving voxels also occlude
sun, point-light and sky visibility rays. Static terrain keeps the mesh-shader
pipeline. Secondary colour bounces and reflected geometry still sample terrain;
moving glass transmits straight through instead of refracting through a rotated
voxel thickness.

Scene point lights attach to nearby solid voxels. When those voxels detach,
their lights move and rotate with the fragment; destroying the attachment voxel
extinguishes its light. Custom lights can use `VoxelLightAttachment` explicitly.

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
static voxel collision, a player capsule, and editable dynamic voxel bodies.


## Editing voxels

`VoxModel::set` changes a cell and `VoxModel::carve_sphere` removes cells in model
voxel units. `microvox::edit::{raycast, carve_ray, carve_sphere}` use world-space
metres and snapped volume placement. World-space carving copies shared models
when needed so another instance of the same asset stays intact.

The renderer rebuilds affected chunks, including face and mip padding, and keeps
unchanged chunks in their GPU slots. Lighting caches reset on geometry changes
to avoid stale shadows. Falling sand/liquids are subsequent stages.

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

## Headless equipment checks

Start with `cargo run --release -- --headless --scene destruction`, then in another
terminal:

```sh
python3 scripts/microvox-ctl.py wait
python3 scripts/microvox-ctl.py equipment --item gun --use --origin -1.4 0.6 4 --direction 0 0 -1
python3 scripts/microvox-ctl.py lab reset
python3 scripts/microvox-ctl.py equipment --item tnt --use --origin 0 1.7 7 --direction 0 -0.05 -1
python3 scripts/microvox-ctl.py status
python3 scripts/microvox-ctl.py screenshot /tmp/lab.png
python3 scripts/microvox-ctl.py exit
```

The `microvox/equipment` RPC accepts `item` (`gun`/`tnt`) and `action`
(`status`/`select`/`use`), plus an optional world-space `origin`/`direction` pair;
omitting the pair aims from the camera. Cooldowns apply to remote commands too.
`microvox/lab` accepts `action: reset` or `status`. Status includes dynamic body,
shot, charge and explosion counts, and the last blast position.

## Tests

```sh
cargo test --workspace --all-targets
cargo test -p microvox --features physics walks_bistro_street -- --ignored --nocapture
cargo test --workspace bistro_carve_updates_render_and_collision_locally -- --ignored --nocapture
cargo test --workspace bistro_gun_detaches_street_lamp -- --ignored --nocapture
```
