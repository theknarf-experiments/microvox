//! Splits a dense voxel grid into GPU-ready chunks.
//!
//! A chunk covers 32³ voxels and is stored with a one-voxel border on every
//! side (34³ bytes, packed four voxels per `u32`) so the mesh shader can test
//! face visibility without looking outside its own chunk. Each chunk is also
//! divided into 64 bricks of 8³ voxels, and the number of visible faces per
//! brick and face direction is precomputed here. The task shader adds up the
//! directions that face the viewer to decide how many 64-face mesh
//! workgroups each brick needs, so the CPU and GPU visibility rules must
//! agree exactly.
//!
//! For distance LOD each chunk also carries two mip volumes: level 1 holds
//! 16³ voxels of 2³ model voxels each, level 2 holds 8³ voxels of 4³. A mip
//! voxel is solid when any of its children is (so coarse geometry has no
//! holes, only a little extra bulk) and takes the most common palette index
//! of its solid children. Both levels keep a one-voxel padding ring and
//! per-brick face counts of their own, so the task and mesh shaders treat a
//! level exactly like level 0 at a different scale.
//!
//! Glass voxels (palette values from the model's `glass_start` up) stay in
//! the level-0 volume but count as empty for the opaque set: the opaque
//! face counts, the brick occupancy and the per-voxel bits leave them out,
//! so opaque faces behind a pane are generated and rays pass through it.
//! Each chunk also carries the glass faces (a glass voxel next to an empty
//! one) and glass brick occupancy for a separate glass pass. The mip levels
//! fold glass in as solid, so distant panes stay closed.

use bevy::prelude::*;

use crate::vox::{NO_GLASS, VoxModel};

/// Voxels per chunk edge.
pub const CHUNK_SIZE: u32 = 32;
/// Voxels per brick edge.
pub const BRICK_SIZE: u32 = 8;
/// Bricks per chunk edge.
pub const BRICKS_PER_AXIS: u32 = CHUNK_SIZE / BRICK_SIZE;
/// Bricks per chunk.
pub const BRICKS_PER_CHUNK: usize = (BRICKS_PER_AXIS * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize;
/// Chunk edge including the one-voxel border.
pub const PADDED_SIZE: u32 = CHUNK_SIZE + 2;
/// Bytes of voxel data per padded chunk.
pub const PADDED_VOXELS: usize = (PADDED_SIZE * PADDED_SIZE * PADDED_SIZE) as usize;
/// `u32` words of voxel data per padded chunk (four voxels per word).
pub const PADDED_WORDS: usize = PADDED_VOXELS.div_ceil(4);
/// Faces emitted by one mesh workgroup (256 vertices / 4).
pub const FACES_PER_MESH_WORKGROUP: u32 = 64;
/// Mip levels below level 0 (each halves the resolution).
pub const MIP_LEVELS: usize = 2;
/// Voxels per padded edge of a mip level (`level` 1 or 2).
pub const fn mip_padded_size(level: usize) -> u32 {
    (CHUNK_SIZE >> level) + 2
}
/// `u32` words of one mip level's padded volume.
pub const fn mip_words(level: usize) -> usize {
    (mip_padded_size(level).pow(3) as usize).div_ceil(4)
}
/// `u32` words of all mip volumes of a chunk, level 1 followed by level 2.
pub const MIP_WORDS: usize = mip_words(1) + mip_words(2);
/// `u32` words one chunk occupies in the voxel buffer: the padded level-0
/// volume followed by the mip volumes.
pub const SLOT_WORDS: usize = PADDED_WORDS + MIP_WORDS;

/// Face directions in the order the shaders use: -X, +X, -Y, +Y, -Z, +Z.
pub const FACE_DIRECTIONS: [IVec3; 6] = [
    IVec3::NEG_X,
    IVec3::X,
    IVec3::NEG_Y,
    IVec3::Y,
    IVec3::NEG_Z,
    IVec3::Z,
];

/// One 32³ chunk of a model, ready for upload.
#[derive(Debug, Clone)]
pub struct ChunkData {
    /// World chunk coordinate (units of [`CHUNK_SIZE`] voxels), relative to
    /// the offset the model was chunked at.
    pub coord: IVec3,
    /// Position of the chunk's first interior voxel, in model voxel units.
    pub local_origin: IVec3,
    /// Padded voxel data, four voxels per word, `PADDED_WORDS` long.
    pub words: Vec<u32>,
    /// Padded mip volumes (level 1 then level 2), packed like `words`,
    /// `MIP_WORDS` long.
    pub mip_words: Vec<u32>,
    /// Visible faces per 8³ brick (indexed `bx + 4 * (by + 4 * bz)`) and
    /// per face direction (see [`FACE_DIRECTIONS`]).
    pub brick_faces: [[u16; 6]; BRICKS_PER_CHUNK],
    /// `brick_faces` of the mip levels (index 0 is level 1): the same bricks,
    /// counted over the level's coarser voxels.
    pub mip_faces: [[[u16; 6]; BRICKS_PER_CHUNK]; MIP_LEVELS],
    /// Sum of `brick_faces`.
    pub face_count: u32,
    /// Bricks holding at least one solid voxel, one bit per brick (same
    /// indexing as `brick_faces`).
    pub brick_occupancy: [u32; 2],
    /// Per brick, one bit per voxel (bit `x + 8 * (y + 8 * z)`, sixteen
    /// words), for ray traversal.
    pub voxel_bits: [[u32; 16]; BRICKS_PER_CHUNK],
    /// First palette value that is glass in this chunk's volume
    /// (`NO_GLASS` when none is).
    pub glass_start: u32,
    /// Glass faces (a glass voxel next to an empty one) per brick and
    /// direction, at level 0 only.
    pub glass_brick_faces: [[u16; 6]; BRICKS_PER_CHUNK],
    /// Sum of `glass_brick_faces`.
    pub glass_face_count: u32,
    /// Bricks holding at least one glass voxel, one bit per brick.
    pub glass_brick_occupancy: [u32; 2],
}

/// Index of a padded-space voxel inside the chunk's byte array.
#[inline]
pub fn padded_index(p: UVec3) -> usize {
    (p.x + PADDED_SIZE * (p.y + PADDED_SIZE * p.z)) as usize
}

/// Splits `model` into chunks, dropping chunks that would emit no faces.
pub fn chunk_model(model: &VoxModel) -> Vec<ChunkData> {
    chunk_model_at(model, IVec3::ZERO)
}

/// Splits `model` into world-aligned chunks with the model's voxel `(0, 0, 0)`
/// at world voxel `offset`, dropping chunks that would emit no faces.
///
/// Only world chunks overlapping the model's occupied 32³ blocks are visited;
/// a model that is not chunk-aligned straddles up to eight chunks per block.
pub fn chunk_model_at(model: &VoxModel, offset: IVec3) -> Vec<ChunkData> {
    chunk_model_with(model, offset, true)
}

/// [`chunk_model_at`] with the choice of keeping the model's glass entries
/// see-through (`glass`) or treating them as opaque voxels.
pub fn chunk_model_with(model: &VoxModel, offset: IVec3, glass: bool) -> Vec<ChunkData> {
    const _: () = assert!(CHUNK_SIZE == crate::vox::BLOCK_SIZE);
    let glass_start = if glass { model.glass_start } else { NO_GLASS };
    let size = IVec3::splat(CHUNK_SIZE as i32);
    let mut coords: Vec<IVec3> = Vec::new();
    for block in model.block_coords() {
        let lo = (block * size + offset).div_euclid(size);
        let hi = (block * size + offset + size - IVec3::ONE).div_euclid(size);
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    coords.push(IVec3::new(x, y, z));
                }
            }
        }
    }
    coords.sort_unstable_by_key(|c| (c.z, c.y, c.x));
    coords.dedup();
    let mut chunks = Vec::new();
    let mut scratch = Scratch::new();
    for coord in coords {
        if let Some(chunk) = build_chunk(
            model,
            coord,
            coord * size - offset,
            glass_start,
            &mut scratch,
        ) {
            chunks.push(chunk);
        }
    }
    chunks
}

/// Edge of the model region fetched per chunk: the chunk plus a four-voxel
/// margin, enough for the level-2 padding ring (one 4³ mip voxel).
const WIDE_SIZE: u32 = CHUNK_SIZE + 8;
const WIDE_MARGIN: i32 = 4;

#[inline]
fn wide_index(p: UVec3) -> usize {
    (p.x + WIDE_SIZE * (p.y + WIDE_SIZE * p.z)) as usize
}

/// Scratch space reused across chunks.
struct Scratch {
    /// Model voxels around the chunk (`WIDE_SIZE`³, margin included).
    wide: Vec<u8>,
    /// `wide` downsampled by two (20³): entry `q` covers `wide` 2q..2q+2.
    half: Vec<u8>,
    /// Padded level-0 volume (34³).
    bytes: Vec<u8>,
}

impl Scratch {
    fn new() -> Self {
        Self {
            wide: vec![0; (WIDE_SIZE * WIDE_SIZE * WIDE_SIZE) as usize],
            half: vec![0; ((WIDE_SIZE / 2) * (WIDE_SIZE / 2) * (WIDE_SIZE / 2)) as usize],
            bytes: vec![0; PADDED_VOXELS],
        }
    }
}

/// The most common non-zero value among the 2³ children at `base` of a grid
/// with edge `size`, or 0 when all are empty. Ties go to the first child in
/// memory order, so the result is deterministic.
fn mip_value(src: &[u8], size: u32, base: UVec3) -> u8 {
    let mut children = [0u8; 8];
    for (i, child) in children.iter_mut().enumerate() {
        let p = base + UVec3::new(i as u32 & 1, (i as u32 >> 1) & 1, i as u32 >> 2);
        *child = src[(p.x + size * (p.y + size * p.z)) as usize];
    }
    let mut best = 0u8;
    let mut best_count = 0;
    for (i, &v) in children.iter().enumerate() {
        if v == 0 {
            continue;
        }
        let count = children[i..].iter().filter(|&&c| c == v).count();
        if count > best_count {
            best = v;
            best_count = count;
        }
    }
    best
}

/// Counts visible faces per brick and direction in a padded volume whose
/// interior is `size`³ voxels and whose bricks are `size / 4` voxels wide.
/// A voxel `v` is part of the set when `solid(v)`, and emits a face toward
/// every neighbour for which `open(n)` holds. Returns the counts and their
/// sum.
fn count_faces(
    bytes: &[u8],
    size: u32,
    solid: impl Fn(u8) -> bool,
    open: impl Fn(u8) -> bool,
) -> ([[u16; 6]; BRICKS_PER_CHUNK], u32) {
    let padded = size + 2;
    let index = |p: IVec3| (p.x + padded as i32 * (p.y + padded as i32 * p.z)) as usize;
    let brick_size = size / BRICKS_PER_AXIS;
    let mut brick_faces = [[0u16; 6]; BRICKS_PER_CHUNK];
    let mut face_count = 0u32;
    for z in 0..size {
        for y in 0..size {
            for x in 0..size {
                let p = IVec3::new(x as i32, y as i32, z as i32) + IVec3::ONE;
                if !solid(bytes[index(p)]) {
                    continue;
                }
                let b = UVec3::new(x, y, z) / brick_size;
                let brick = &mut brick_faces
                    [(b.x + BRICKS_PER_AXIS * (b.y + BRICKS_PER_AXIS * b.z)) as usize];
                for (dir, n) in FACE_DIRECTIONS.iter().enumerate() {
                    if open(bytes[index(p + *n)]) {
                        brick[dir] += 1;
                        face_count += 1;
                    }
                }
            }
        }
    }
    (brick_faces, face_count)
}

/// Brick occupancy and per-voxel bits of the level-0 voxels for which
/// `solid` holds.
fn brick_masks(
    bytes: &[u8],
    solid: impl Fn(u8) -> bool,
) -> ([u32; 2], [[u32; 16]; BRICKS_PER_CHUNK]) {
    let mut brick_occupancy = [0u32; 2];
    let mut voxel_bits = [[0u32; 16]; BRICKS_PER_CHUNK];
    for z in 0..CHUNK_SIZE {
        for y in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                let p = UVec3::new(x, y, z) + UVec3::ONE;
                if !solid(bytes[padded_index(p)]) {
                    continue;
                }
                let b = UVec3::new(x, y, z) / BRICK_SIZE;
                let brick_index = (b.x + BRICKS_PER_AXIS * (b.y + BRICKS_PER_AXIS * b.z)) as usize;
                brick_occupancy[brick_index / 32] |= 1 << (brick_index % 32);
                let l = UVec3::new(x, y, z) % BRICK_SIZE;
                let bit = (l.x + BRICK_SIZE * (l.y + BRICK_SIZE * l.z)) as usize;
                voxel_bits[brick_index][bit / 32] |= 1 << (bit % 32);
            }
        }
    }
    (brick_occupancy, voxel_bits)
}

/// Packs bytes four to a word, little-endian.
fn pack_words(bytes: &[u8], out: &mut Vec<u32>) {
    for chunk in bytes.chunks(4) {
        let mut word = 0u32;
        for (i, &v) in chunk.iter().enumerate() {
            word |= (v as u32) << (8 * i);
        }
        out.push(word);
    }
}

fn build_chunk(
    model: &VoxModel,
    coord: IVec3,
    local_origin: IVec3,
    glass_start: u32,
    scratch: &mut Scratch,
) -> Option<ChunkData> {
    // Fetch the chunk and its margin from the model once; everything else
    // derives from that array.
    let Scratch { wide, half, bytes } = scratch;
    for z in 0..WIDE_SIZE {
        for y in 0..WIDE_SIZE {
            for x in 0..WIDE_SIZE {
                let p = UVec3::new(x, y, z);
                let model_pos = local_origin + p.as_ivec3() - IVec3::splat(WIDE_MARGIN);
                wide[wide_index(p)] = model.get(model_pos);
            }
        }
    }

    // The padded level-0 grid is the wide array minus three voxels of margin.
    for z in 0..PADDED_SIZE {
        for y in 0..PADDED_SIZE {
            for x in 0..PADDED_SIZE {
                let p = UVec3::new(x, y, z);
                bytes[padded_index(p)] = wide[wide_index(p + UVec3::splat(3))];
            }
        }
    }

    // Count visible faces per brick with the same rules the mesh shaders
    // use: an opaque interior voxel emits a face toward every neighbour that
    // is not opaque (empty or glass), a glass voxel toward every empty one.
    let opaque = |v: u8| v != 0 && (v as u32) < glass_start;
    let glass = |v: u8| v as u32 >= glass_start;
    let (brick_faces, face_count) = count_faces(bytes, CHUNK_SIZE, opaque, |v| !opaque(v));
    let (glass_brick_faces, glass_face_count) = count_faces(bytes, CHUNK_SIZE, glass, |v| v == 0);
    if face_count == 0 && glass_face_count == 0 {
        return None;
    }
    let (brick_occupancy, voxel_bits) = brick_masks(bytes, opaque);
    let (glass_brick_occupancy, _) = brick_masks(bytes, glass);

    // Mip level 1: `half` covers the wide array at half resolution; its
    // padded 18³ volume is `half` minus one entry of margin. Level 2 halves
    // `half` again and is exactly its own padded 10³ volume.
    let half_size = WIDE_SIZE / 2;
    for z in 0..half_size {
        for y in 0..half_size {
            for x in 0..half_size {
                let q = UVec3::new(x, y, z);
                half[(q.x + half_size * (q.y + half_size * q.z)) as usize] =
                    mip_value(wide, WIDE_SIZE, 2 * q);
            }
        }
    }
    let padded1 = mip_padded_size(1);
    let mut mip1 = vec![0u8; (padded1 * padded1 * padded1) as usize];
    for z in 0..padded1 {
        for y in 0..padded1 {
            for x in 0..padded1 {
                let q = UVec3::new(x, y, z) + UVec3::ONE;
                mip1[(x + padded1 * (y + padded1 * z)) as usize] =
                    half[(q.x + half_size * (q.y + half_size * q.z)) as usize];
            }
        }
    }
    let padded2 = mip_padded_size(2);
    let mut mip2 = vec![0u8; (padded2 * padded2 * padded2) as usize];
    for z in 0..padded2 {
        for y in 0..padded2 {
            for x in 0..padded2 {
                mip2[(x + padded2 * (y + padded2 * z)) as usize] =
                    mip_value(half, half_size, 2 * UVec3::new(x, y, z));
            }
        }
    }
    // The mips fold glass in as solid.
    let any = |v: u8| v != 0;
    let (faces1, _) = count_faces(&mip1, CHUNK_SIZE >> 1, any, |v| v == 0);
    let (faces2, _) = count_faces(&mip2, CHUNK_SIZE >> 2, any, |v| v == 0);

    let mut words = Vec::with_capacity(PADDED_WORDS);
    pack_words(bytes, &mut words);
    let mut mip_words = Vec::with_capacity(MIP_WORDS);
    pack_words(&mip1, &mut mip_words);
    pack_words(&mip2, &mut mip_words);
    debug_assert_eq!(words.len(), PADDED_WORDS);
    debug_assert_eq!(mip_words.len(), MIP_WORDS);

    Some(ChunkData {
        coord,
        local_origin,
        words,
        mip_words,
        brick_faces,
        mip_faces: [faces1, faces2],
        face_count,
        brick_occupancy,
        voxel_bits,
        glass_start,
        glass_brick_faces,
        glass_face_count,
        glass_brick_occupancy,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_box(size: UVec3) -> VoxModel {
        let voxels = vec![1u8; (size.x * size.y * size.z) as usize];
        VoxModel::from_dense(size, &voxels, vec![[1.0; 4]; 256])
    }

    #[test]
    fn single_voxel_has_six_faces_in_one_brick() {
        let model = solid_box(UVec3::ONE);
        let chunks = chunk_model(&model);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].face_count, 6);
        assert_eq!(chunks[0].brick_faces[0], [1; 6]);
        assert!(chunks[0].brick_faces[1..].iter().all(|f| *f == [0; 6]));
        // The voxel sits at padded (1, 1, 1) in the low byte of its word.
        let i = padded_index(UVec3::ONE);
        assert_eq!((chunks[0].words[i / 4] >> (8 * (i % 4))) & 0xff, 1);
    }

    #[test]
    fn solid_cube_only_emits_surface_faces() {
        let model = solid_box(UVec3::splat(CHUNK_SIZE));
        let chunks = chunk_model(&model);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].face_count, 6 * CHUNK_SIZE * CHUNK_SIZE);
    }

    #[test]
    fn chunk_border_hides_faces_between_chunks() {
        // A 64-wide bar: the seam between the two chunks must not emit faces.
        let model = solid_box(UVec3::new(2 * CHUNK_SIZE, 1, 1));
        let chunks = chunk_model(&model);
        assert_eq!(chunks.len(), 2);
        let total: u32 = chunks.iter().map(|c| c.face_count).sum();
        // 4 long sides of 64 faces each plus the two end caps.
        assert_eq!(total, 4 * 2 * CHUNK_SIZE + 2);
    }

    #[test]
    fn offset_models_land_in_world_aligned_chunks() {
        // A 32-voxel bar shifted by 8 straddles world chunks 0 and 1.
        let model = solid_box(UVec3::new(CHUNK_SIZE, 1, 1));
        let chunks = chunk_model_at(&model, IVec3::new(8, 0, 0));
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].coord, IVec3::ZERO);
        assert_eq!(chunks[0].local_origin, IVec3::new(-8, 0, 0));
        assert_eq!(chunks[1].coord, IVec3::X);
        assert_eq!(chunks[1].local_origin, IVec3::new(24, 0, 0));
        let total: u32 = chunks.iter().map(|c| c.face_count).sum();
        assert_eq!(total, 4 * CHUNK_SIZE + 2);
        // Only the first brick row of each chunk holds voxels.
        assert_eq!(chunks[0].brick_occupancy, [0b1110, 0]);
        assert_eq!(chunks[1].brick_occupancy, [0b0001, 0]);
        // The bar fills the bottom voxel row (x 0..8 at y = z = 0) of each
        // occupied brick.
        assert_eq!(chunks[1].voxel_bits[0][0], 0xff);
        assert!(chunks[1].voxel_bits[0][1..].iter().all(|w| *w == 0));
        assert_eq!(chunks[1].voxel_bits[1], [0; 16]);
    }

    #[test]
    fn mip_levels_are_conservative_and_padded() {
        // A 2-wide bar at x 0..2, y 1, z 0: level 1 sees one solid 2³ mip
        // voxel at (0, 0, 0) (its y-neighbour rows 0..2 include y = 1),
        // level 2 one at (0, 0, 0).
        let size = UVec3::new(2, 2, 1);
        let voxels = [0, 0, 1, 1];
        let model = VoxModel::from_dense(size, &voxels, vec![[1.0; 4]; 256]);
        let chunks = chunk_model(&model);
        assert_eq!(chunks.len(), 1);
        let c = &chunks[0];
        assert_eq!(c.face_count, 10);
        assert_eq!(c.mip_words.len(), MIP_WORDS);
        // Level 1 voxel (0,0,0) sits at padded (1,1,1) of an 18³ volume.
        let p1 = mip_padded_size(1);
        let i = 1 + p1 * (1 + p1);
        assert_eq!((c.mip_words[(i / 4) as usize] >> (8 * (i % 4))) & 0xff, 1);
        assert_eq!(c.mip_faces[0][0], [1; 6]);
        assert!(c.mip_faces[0][1..].iter().all(|f| *f == [0; 6]));
        let p2 = mip_padded_size(2);
        let j = 1 + p2 * (1 + p2);
        let k = mip_words(1) as u32 * 4 + j;
        assert_eq!((c.mip_words[(k / 4) as usize] >> (8 * (k % 4))) & 0xff, 1);
        assert_eq!(c.mip_faces[1][0], [1; 6]);
    }

    #[test]
    fn mip_seams_between_chunks_hide_faces() {
        // A 64-wide bar: at every level the seam between the two chunks must
        // not emit faces, which needs the mip padding ring.
        let model = solid_box(UVec3::new(2 * CHUNK_SIZE, 1, 1));
        let chunks = chunk_model(&model);
        for level in 0..MIP_LEVELS {
            let total: u32 = chunks
                .iter()
                .flat_map(|c| c.mip_faces[level].iter())
                .map(|f| f.iter().map(|&n| n as u32).sum::<u32>())
                .sum();
            let len = (2 * CHUNK_SIZE) >> (level + 1);
            assert_eq!(total, 4 * len + 2, "level {}", level + 1);
        }
    }

    #[test]
    fn mip_palette_is_the_most_common_child() {
        let size = UVec3::new(2, 2, 2);
        let voxels = [3, 3, 5, 0, 5, 5, 0, 0];
        let model = VoxModel::from_dense(size, &voxels, vec![[1.0; 4]; 256]);
        let chunks = chunk_model(&model);
        let p1 = mip_padded_size(1);
        let i = 1 + p1 * (1 + p1);
        assert_eq!(
            (chunks[0].mip_words[(i / 4) as usize] >> (8 * (i % 4))) & 0xff,
            5
        );
    }

    #[test]
    fn glass_leaves_the_opaque_set() {
        // A 3-wide bar: opaque, glass, opaque along x. The glass voxel is
        // empty to the opaque set (so the two opaque voxels show their inner
        // faces, 12 opaque faces in all) and emits glass faces only toward
        // empty neighbours (its four sides).
        let size = UVec3::new(3, 1, 1);
        let voxels = [1u8, 9, 2];
        let model = VoxModel::from_dense_with_glass(size, &voxels, vec![[1.0; 4]; 256], 9);
        assert_eq!(model.glass_count(), 1);
        let chunks = chunk_model(&model);
        assert_eq!(chunks.len(), 1);
        let c = &chunks[0];
        assert_eq!(c.face_count, 12);
        assert_eq!(c.brick_faces[0], [2; 6]);
        assert_eq!(c.glass_face_count, 4);
        assert_eq!(c.glass_brick_faces[0], [0, 0, 1, 1, 1, 1]);
        assert_eq!(c.glass_start, 9);
        // Only the opaque voxels are in the ray-traversal bits.
        assert_eq!(c.voxel_bits[0][0], 0b101);
        assert_eq!(c.brick_occupancy, [1, 0]);
        assert_eq!(c.glass_brick_occupancy, [1, 0]);
        // The volume keeps the glass value for the glass pass.
        let i = padded_index(UVec3::new(2, 1, 1));
        assert_eq!((c.words[i / 4] >> (8 * (i % 4))) & 0xff, 9);
        // Level 1 folds all three into one solid mip voxel (2 wide at x,
        // the third voxel spills into a second), so the far look is closed.
        assert_eq!(c.mip_faces[0][0], [1, 1, 2, 2, 2, 2]);
    }

    #[test]
    fn glass_only_chunks_are_kept() {
        let model = VoxModel::from_dense_with_glass(UVec3::ONE, &[200], vec![[1.0; 4]; 256], 100);
        let chunks = chunk_model(&model);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].face_count, 0);
        assert_eq!(chunks[0].glass_face_count, 6);
        assert_eq!(chunks[0].brick_occupancy, [0, 0]);
        assert_eq!(chunks[0].glass_brick_occupancy, [1, 0]);
        // Treating glass as opaque restores the old look.
        let opaque = chunk_model_with(&model, IVec3::ZERO, false);
        assert_eq!(opaque[0].face_count, 6);
        assert_eq!(opaque[0].glass_face_count, 0);
        assert_eq!(opaque[0].glass_start, NO_GLASS);
        assert_eq!(opaque[0].glass_brick_occupancy, [0, 0]);
        assert_eq!(opaque[0].voxel_bits[0][0], 1);
    }

    #[test]
    fn empty_chunks_are_dropped() {
        let size = UVec3::new(2 * CHUNK_SIZE, 1, 1);
        let mut voxels = vec![1u8; size.x as usize];
        for v in &mut voxels[CHUNK_SIZE as usize..] {
            *v = 0;
        }
        let model = VoxModel::from_dense(size, &voxels, vec![[1.0; 4]; 256]);
        let chunks = chunk_model(&model);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].local_origin, IVec3::ZERO);
    }
}
