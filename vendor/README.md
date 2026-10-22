# Vendored crates

## box3d 0.3.1

Safe Rust bindings from [Tebarem/box3d-rs](https://github.com/Tebarem/box3d-rs)
(MIT), using Erin Catto's Box3D engine. The optional `microvox/physics` feature
uses its geometric capsule mover and static triangle meshes.

As in speedrun, local enum casts accommodate macOS bindgen's unsigned C enums:
`MeshEdgeFlags` constants in `collision.rs` and the unknown recording-query value
in `recording.rs` explicitly cast to `i32`. No other upstream code is changed.

## wgpu-core 30.0.1 + `wgpu-core-30.0.1-metal-clear-chunks.patch`

`wgpu-core` is a verbatim copy of the crates.io release with one change,
applied through `[patch.crates-io]` in the workspace `Cargo.toml`. The diff
against the upstream crate is in `wgpu-core-30.0.1-metal-clear-chunks.patch`.

### Why

On Apple GPUs (measured on an M1 Pro, macOS 15.6), once a single Metal command
buffer contains 15 or more render passes, the driver switches the whole process
into a mode where vertex, mesh-shader and standard-mesh geometry throughput is
3-9x lower. The mode persists until the process exits and fragment-bound work is
unaffected, so the penalty is independent of resolution. 14 passes in one
command buffer are fine.

wgpu gives every user render or compute pass its own Metal command buffer, so a
Bevy frame never hits this by itself. The one place wgpu does batch many passes
is lazy zero-initialisation: at submit time, every uninitialised texture
sub-resource (each layer of each mip) is cleared by a separate render pass, all
inside one internal "Pre Pass"/"Transit" command buffer. Bevy trips it with:

- `AtmosphereEnvironmentMapLight` / `GeneratedEnvironmentMapLight`, whose
  downsampling scratch cubemap has 6 x 8 = 48 sub-resources, and
- directional shadows combined with occlusion culling, whose 2048² depth
  pyramids have 12 mips each (three cascades: 36 clears on the first frame).

Either one made this example permanently ~4 ms/frame slower at every
resolution, which showed up as "the sky light costs 4 ms even when frozen".

The same slow mode is also entered by submitting thousands of separate
staging copies (`Queue::write_buffer` calls) in one frame: 256 copies were
fine, ~1,000 borderline and 4,096 triggered it. The renderer therefore writes
chunk uploads as one copy per run of consecutive slots; this patch does not
cover that route.

### What the patch does

`BakedCommands::initialize_texture_memory` now closes the pre-pass command
buffer and opens a new one whenever it would exceed 14 clears, and the final
pre-pass is inserted after the chunks it created instead of at the front.
This adds a handful of extra command buffers in frames that create textures and
changes nothing else.

Measured on the models scene at 960x540 (frame time, before -> after):
real sky light without shadows 8.8 -> 5.5 ms; one shadow cascade 15 -> 8 ms;
three cascades plus sky light and bloom 15 -> 11.5 ms.
