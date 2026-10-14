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

use bevy::prelude::*;

use crate::vox::VoxModel;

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
    /// Position of the chunk's first interior voxel, in model voxel units.
    pub local_origin: IVec3,
    /// Padded voxel data, four voxels per word, `PADDED_WORDS` long.
    pub words: Vec<u32>,
    /// Visible faces per 8³ brick (indexed `bx + 4 * (by + 4 * bz)`) and
    /// per face direction (see [`FACE_DIRECTIONS`]).
    pub brick_faces: [[u16; 6]; BRICKS_PER_CHUNK],
    /// Sum of `brick_faces`.
    pub face_count: u32,
}

/// Index of a padded-space voxel inside the chunk's byte array.
#[inline]
pub fn padded_index(p: UVec3) -> usize {
    (p.x + PADDED_SIZE * (p.y + PADDED_SIZE * p.z)) as usize
}

/// Splits `model` into chunks, dropping chunks that would emit no faces.
///
/// The model's sparse 32³ blocks line up with chunks, so only occupied blocks
/// are visited.
pub fn chunk_model(model: &VoxModel) -> Vec<ChunkData> {
    const _: () = assert!(CHUNK_SIZE == crate::vox::BLOCK_SIZE);
    let mut coords: Vec<IVec3> = model.block_coords().collect();
    coords.sort_unstable_by_key(|c| (c.z, c.y, c.x));
    let mut chunks = Vec::new();
    let mut bytes = vec![0u8; PADDED_VOXELS];
    for coord in coords {
        let local_origin = coord * CHUNK_SIZE as i32;
        if let Some(chunk) = build_chunk(model, local_origin, &mut bytes) {
            chunks.push(chunk);
        }
    }
    chunks
}

fn build_chunk(model: &VoxModel, local_origin: IVec3, bytes: &mut [u8]) -> Option<ChunkData> {
    // Fill the padded grid, border included.
    for z in 0..PADDED_SIZE {
        for y in 0..PADDED_SIZE {
            for x in 0..PADDED_SIZE {
                let p = UVec3::new(x, y, z);
                let model_pos = local_origin + p.as_ivec3() - IVec3::ONE;
                bytes[padded_index(p)] = model.get(model_pos);
            }
        }
    }

    // Count visible faces per brick with the same rule the mesh shader uses:
    // a non-empty interior voxel emits a face toward every empty neighbor.
    let mut brick_faces = [[0u16; 6]; BRICKS_PER_CHUNK];
    let mut face_count = 0u32;
    for z in 0..CHUNK_SIZE {
        for y in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                let p = UVec3::new(x, y, z) + UVec3::ONE;
                if bytes[padded_index(p)] == 0 {
                    continue;
                }
                let b = UVec3::new(x, y, z) / BRICK_SIZE;
                let brick = &mut brick_faces
                    [(b.x + BRICKS_PER_AXIS * (b.y + BRICKS_PER_AXIS * b.z)) as usize];
                for (dir, n) in FACE_DIRECTIONS.iter().enumerate() {
                    let q = (p.as_ivec3() + *n).as_uvec3();
                    if bytes[padded_index(q)] == 0 {
                        brick[dir] += 1;
                        face_count += 1;
                    }
                }
            }
        }
    }
    if face_count == 0 {
        return None;
    }

    let mut words = vec![0u32; PADDED_WORDS];
    for (i, &v) in bytes.iter().enumerate() {
        words[i / 4] |= (v as u32) << (8 * (i % 4));
    }

    Some(ChunkData {
        local_origin,
        words,
        brick_faces,
        face_count,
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
