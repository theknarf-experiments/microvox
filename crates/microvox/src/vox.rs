//! MagicaVoxel `.vox` loading.
//!
//! Files may contain a scene graph (`nTRN` / `nGRP` / `nSHP` chunks) that
//! places many models, which is how MagicaVoxel saves scenes larger than one
//! 256³ model and how the microvox voxelizer writes big scenes. The loader
//! flattens that graph into one sparse Y-up grid of 32³ blocks, so large
//! but mostly empty scenes cost memory only where voxels exist.

use bevy::asset::{AssetLoader, LoadContext, io::Reader};
use bevy::platform::collections::{HashMap, HashSet};
use bevy::prelude::*;
use core::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_MODEL: AtomicU64 = AtomicU64::new(1);

/// Edge length of the sparse storage blocks. Equal to the render chunk size so
/// chunks map 1:1 onto blocks.
pub const BLOCK_SIZE: u32 = 32;
/// `VoxModel::glass_start` of a model without glass: above every value.
pub const NO_GLASS: u32 = 256;
const BLOCK_VOXELS: usize = (BLOCK_SIZE * BLOCK_SIZE * BLOCK_SIZE) as usize;

/// A voxel grid loaded from a MagicaVoxel file, converted to Bevy's Y-up
/// coordinate system with its minimum corner at the origin.
///
/// A value of `0` is empty; any other value `v` refers to `palette[v - 1]`.
/// Glass entries (MagicaVoxel `_glass` materials) are moved to the end of
/// the palette, so every value from `glass_start` up is glass: see-through
/// geometry the renderer draws separately and lets light pass.
#[derive(Asset, TypePath, Debug, Clone)]
pub struct VoxModel {
    /// Grid dimensions in voxels, Y up.
    pub size: UVec3,
    /// Linear RGB palette, 255 usable entries (`voxel value - 1`). The
    /// fourth component is the emission strength: radiance emitted is the
    /// colour times that, zero for ordinary voxels. MagicaVoxel `_emit`
    /// materials give `_emit` x 10^`_flux`. For glass entries the colour is
    /// the tint.
    pub palette: Vec<[f32; 4]>,
    /// Per palette entry, the fraction of light a glass voxel lets through
    /// (`_alpha`, or `_trans`, of a `_glass` material); zero for opaque
    /// entries.
    pub transmittance: Vec<f32>,
    /// First voxel value that is glass; `NO_GLASS` (256) when the model has
    /// no glass entries, since values stop at 255.
    pub glass_start: u32,
    /// Number of non-empty voxels.
    pub voxel_count: usize,
    /// Occupied 32³ blocks keyed by block coordinate (`voxel >> 5`).
    blocks: HashMap<IVec3, Box<[u8; BLOCK_VOXELS]>>,
    block_counts: HashMap<IVec3, usize>,
    generation: u64,
    revision: u64,
    /// Latest edit per 8³ brick; retained so independent consumers can catch up.
    edits: HashMap<IVec3, u64>,
}

impl VoxModel {
    /// Occupied cells without traversing the empty space between sparse blocks.
    pub fn occupied_voxels(&self) -> impl Iterator<Item = (IVec3, u8)> + '_ {
        self.blocks.iter().flat_map(|(&coord, block)| {
            block
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, value)| *value != 0)
                .map(move |(i, value)| {
                    (
                        coord * 32
                            + IVec3::new((i % 32) as i32, (i / 32 % 32) as i32, (i / 1024) as i32),
                        value,
                    )
                })
        })
    }

    /// Version of the voxel contents. No-op edits leave this unchanged.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// Edited 8³ bricks, including bricks whose last voxel was removed.
    #[cfg(feature = "physics")]
    pub(crate) fn edited_bricks_since(&self, revision: u64) -> impl Iterator<Item = IVec3> + '_ {
        self.edits
            .iter()
            .filter(move |(_, changed)| **changed > revision)
            .map(|(&brick, _)| brick)
    }

    /// Move a connected fragment into a cropped sparse model.
    #[cfg(feature = "physics")]
    pub(crate) fn take_fragment(&mut self, cells: &[IVec3], origin: IVec3) -> Self {
        let mut builder = Builder::default();
        for &p in cells {
            builder.set(p - origin, self.get(p));
            self.set(p, 0);
        }
        builder.finish(
            self.palette.clone(),
            self.transmittance.clone(),
            self.glass_start,
        )
    }

    /// Change one cell inside the model's fixed bounds. Empty blocks are freed.
    /// Returns false outside the grid or when the value already matches.
    pub fn set(&mut self, pos: IVec3, value: u8) -> bool {
        if pos.cmplt(IVec3::ZERO).any() || pos.cmpge(self.size.as_ivec3()).any() {
            return false;
        }
        let previous = self.get(pos);
        if previous == value {
            return false;
        }
        let coord = pos >> 5;
        self.blocks
            .entry(coord)
            .or_insert_with(|| Box::new([0; BLOCK_VOXELS]))[block_index(pos)] = value;
        let count = self.block_counts.entry(coord).or_default();
        if previous == 0 {
            *count += 1;
            self.voxel_count += 1;
        }
        if value == 0 {
            *count -= 1;
            self.voxel_count -= 1;
        }
        if *count == 0 {
            self.blocks.remove(&coord);
            self.block_counts.remove(&coord);
        }
        self.revision += 1;
        self.edits
            .insert(pos.div_euclid(IVec3::splat(8)), self.revision);
        true
    }

    /// Remove cells whose centres lie inside a sphere, in model voxel units.
    /// The grid bounds and palette are preserved, including when it becomes empty.
    pub fn carve_sphere(&mut self, center: Vec3, radius: f32) -> usize {
        if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return 0;
        }
        let min = (center - radius).floor().as_ivec3().max(IVec3::ZERO);
        let max = (center + radius)
            .ceil()
            .as_ivec3()
            .min(self.size.as_ivec3());
        let mut removed = 0;
        for z in min.z..max.z {
            for y in min.y..max.y {
                for x in min.x..max.x {
                    let p = IVec3::new(x, y, z);
                    if (p.as_vec3() + Vec3::splat(0.5)).distance_squared(center) <= radius * radius
                        && self.set(p, 0)
                    {
                        removed += 1;
                    }
                }
            }
        }
        removed
    }

    /// Chunks touched by edits and by the consumer's padding, with a placement
    /// offset in voxel units. Includes formerly occupied chunks and neighbours.
    pub(crate) fn dirty_chunks_since(
        &self,
        revision: u64,
        offset: IVec3,
        margin: i32,
    ) -> HashSet<IVec3> {
        let mut result = HashSet::default();
        for (&brick, &changed) in &self.edits {
            if changed <= revision {
                continue;
            }
            let min = (brick * 8 + offset - IVec3::splat(margin)).div_euclid(IVec3::splat(32));
            let max = (brick * 8 + offset + IVec3::splat(7 + margin)).div_euclid(IVec3::splat(32));
            for z in min.z..=max.z {
                for y in min.y..=max.y {
                    for x in min.x..=max.x {
                        result.insert(IVec3::new(x, y, z));
                    }
                }
            }
        }
        result
    }

    /// Voxel value at `pos`, or `0` when outside the grid or in an empty block.
    #[inline]
    pub fn get(&self, pos: IVec3) -> u8 {
        if pos.cmplt(IVec3::ZERO).any() || pos.cmpge(self.size.as_ivec3()).any() {
            return 0;
        }
        match self.blocks.get(&(pos >> 5)) {
            Some(block) => block[block_index(pos)],
            None => 0,
        }
    }

    /// Coordinates of every occupied block, in block units.
    pub fn block_coords(&self) -> impl Iterator<Item = IVec3> + '_ {
        self.blocks.keys().copied()
    }

    /// Whether voxel value `value` is a glass entry.
    #[inline]
    pub fn is_glass(&self, value: u8) -> bool {
        value as u32 >= self.glass_start
    }

    /// Number of glass voxels.
    pub fn glass_count(&self) -> usize {
        if self.glass_start >= NO_GLASS {
            return 0;
        }
        self.blocks
            .values()
            .map(|block| block.iter().filter(|v| self.is_glass(**v)).count())
            .sum()
    }

    /// Builds a model from a dense Y-up grid laid out as
    /// `x + size.x * (y + size.y * z)`, with no glass entries.
    pub fn from_dense(size: UVec3, voxels: &[u8], palette: Vec<[f32; 4]>) -> Self {
        Self::from_dense_with_glass(size, voxels, palette, NO_GLASS)
    }

    /// Like [`from_dense`](Self::from_dense), with every value from
    /// `glass_start` up a glass entry of transmittance 1.
    pub fn from_dense_with_glass(
        size: UVec3,
        voxels: &[u8],
        palette: Vec<[f32; 4]>,
        glass_start: u32,
    ) -> Self {
        let mut builder = Builder::default();
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    let v = voxels[(x + size.x * (y + size.y * z)) as usize];
                    if v != 0 {
                        builder.set(IVec3::new(x as i32, y as i32, z as i32), v);
                    }
                }
            }
        }
        let transmittance = (0..256u32)
            .map(|i| if i + 1 >= glass_start { 1.0 } else { 0.0 })
            .collect();
        let mut model = builder.finish(palette, transmittance, glass_start);
        model.size = size;
        model
    }

    /// Builds a model from parsed `.vox` data.
    ///
    /// With a scene graph, every placed model is stamped into one grid; without
    /// one, the first model is used. MagicaVoxel is Z-up; voxel `(x, y, z)`
    /// maps to Bevy `(x, z, -y)` (plus an offset so the grid starts at zero),
    /// which preserves handedness.
    pub fn from_dot_vox(data: &dot_vox::DotVoxData) -> Result<Self, VoxLoadError> {
        if data.models.is_empty() {
            return Err(VoxLoadError::NoModels);
        }
        let mut placements = Vec::new();
        if data.scenes.is_empty() {
            placements.push(Placement {
                model: 0,
                translation: IVec3::ZERO,
                rotation: IDENTITY,
            });
        } else {
            walk_scene(data, 0, IVec3::ZERO, IDENTITY, &mut placements, 0);
        }

        // Stamp in Z-up world space first to find the bounds.
        let mut world: HashMap<IVec3, u8> = HashMap::default();
        for placement in &placements {
            let Some(model) = data.models.get(placement.model as usize) else {
                continue;
            };
            let size = IVec3::new(
                model.size.x as i32,
                model.size.y as i32,
                model.size.z as i32,
            );
            let pivot = size / 2;
            for v in &model.voxels {
                let local = IVec3::new(v.x as i32, v.y as i32, v.z as i32) - pivot;
                let p = placement.translation + rotate(placement.rotation, local);
                world.insert(p, v.i.min(254) + 1);
            }
        }
        if world.is_empty() {
            return Err(VoxLoadError::Empty);
        }
        let mut min = IVec3::MAX;
        let mut max = IVec3::MIN;
        for p in world.keys() {
            min = min.min(*p);
            max = max.max(*p);
        }

        // Palette entries in file order (entry `i` is voxel value `i + 1`),
        // with the materials' emission and transmittance.
        let mut palette: Vec<[f32; 4]> = data
            .palette
            .iter()
            .map(|c| {
                let linear = Color::srgba_u8(c.r, c.g, c.b, c.a).to_linear();
                [linear.red, linear.green, linear.blue, 0.0]
            })
            .collect();
        palette.resize(256, [0.0; 4]);
        let mut transmittance = vec![0.0f32; 256];
        for material in &data.materials {
            // Material ids are 1-based colour indices; dot_vox's palette and
            // voxel indices are both shifted down by one.
            let index = (material.id as usize).wrapping_sub(1);
            match material.material_type() {
                Some("_emit") => {
                    let strength = material.emission().unwrap_or(0.0)
                        * 10f32.powf(material.radiant_flux().unwrap_or(0.0));
                    if let Some(entry) = palette.get_mut(index) {
                        entry[3] = strength;
                    }
                }
                Some("_glass") => {
                    let t = material
                        .opacity()
                        .or_else(|| material.transparency())
                        .unwrap_or(1.0)
                        .clamp(0.0, 1.0);
                    if let Some(entry) = transmittance.get_mut(index)
                        && t > 0.0
                    {
                        *entry = t;
                    }
                }
                _ => {}
            }
        }

        // Move the glass entries to the end of the palette so a single
        // threshold on the voxel value tells glass from opaque. Only the
        // first 255 entries can be referenced (values 1..=255); the last
        // stays last, out of reach.
        let (opaque, glass): (Vec<usize>, Vec<usize>) =
            (0..255usize).partition(|i| transmittance[*i] == 0.0);
        let glass_start = if glass.is_empty() {
            NO_GLASS
        } else {
            opaque.len() as u32 + 1
        };
        let mut remap = [0u8; 256];
        let mut ordered_palette = Vec::with_capacity(256);
        let mut ordered_transmittance = Vec::with_capacity(256);
        let order = opaque
            .iter()
            .chain(glass.iter())
            .chain(std::iter::once(&255));
        for (new, old) in order.enumerate() {
            remap[*old] = new as u8;
            ordered_palette.push(palette[*old]);
            ordered_transmittance.push(transmittance[*old]);
        }

        let mut builder = Builder::default();
        for (p, v) in &world {
            // Z-up to Y-up: bevy = (x, z, -y), shifted so the grid starts at 0.
            let value = remap[(*v - 1) as usize] + 1;
            builder.set(IVec3::new(p.x - min.x, p.z - min.z, max.y - p.y), value);
        }
        Ok(builder.finish(ordered_palette, ordered_transmittance, glass_start))
    }
}

#[inline]
fn block_index(pos: IVec3) -> usize {
    let local = pos & (BLOCK_SIZE as i32 - 1);
    (local.x + (BLOCK_SIZE as i32) * (local.y + (BLOCK_SIZE as i32) * local.z)) as usize
}

#[derive(Default)]
struct Builder {
    blocks: HashMap<IVec3, Box<[u8; BLOCK_VOXELS]>>,
    max: IVec3,
    count: usize,
}

impl Builder {
    fn set(&mut self, pos: IVec3, value: u8) {
        self.max = self.max.max(pos);
        self.count += 1;
        self.blocks
            .entry(pos >> 5)
            .or_insert_with(|| Box::new([0; BLOCK_VOXELS]))[block_index(pos)] = value;
    }

    fn finish(self, palette: Vec<[f32; 4]>, transmittance: Vec<f32>, glass_start: u32) -> VoxModel {
        let block_counts = self
            .blocks
            .iter()
            .map(|(&p, b)| (p, b.iter().filter(|&&v| v != 0).count()))
            .collect();
        VoxModel {
            size: if self.count == 0 {
                UVec3::ZERO
            } else {
                (self.max + IVec3::ONE).as_uvec3()
            },
            palette,
            transmittance,
            glass_start,
            voxel_count: self.count,
            blocks: self.blocks,
            block_counts,
            generation: NEXT_MODEL.fetch_add(1, Ordering::Relaxed),
            revision: 0,
            edits: HashMap::default(),
        }
    }
}

/// A signed-permutation rotation matrix, columns first.
type Rotation = [[f32; 3]; 3];
const IDENTITY: Rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn rotate(r: Rotation, v: IVec3) -> IVec3 {
    let m = Mat3::from_cols_array_2d(&r);
    (m * v.as_vec3()).round().as_ivec3()
}

fn compose(parent: Rotation, child: Rotation) -> Rotation {
    (Mat3::from_cols_array_2d(&parent) * Mat3::from_cols_array_2d(&child)).to_cols_array_2d()
}

struct Placement {
    model: u32,
    translation: IVec3,
    rotation: Rotation,
}

fn walk_scene(
    data: &dot_vox::DotVoxData,
    node: u32,
    translation: IVec3,
    rotation: Rotation,
    out: &mut Vec<Placement>,
    depth: u32,
) {
    if depth > 64 {
        return;
    }
    match data.scenes.get(node as usize) {
        Some(dot_vox::SceneNode::Transform { frames, child, .. }) => {
            let frame = frames.first();
            let local_t = frame
                .and_then(|f| f.position())
                .map(|p| IVec3::new(p.x, p.y, p.z))
                .unwrap_or(IVec3::ZERO);
            let local_r = frame
                .and_then(|f| f.orientation())
                .map(|r| r.to_cols_array_2d())
                .unwrap_or(IDENTITY);
            let translation = translation + rotate(rotation, local_t);
            let rotation = compose(rotation, local_r);
            walk_scene(data, *child, translation, rotation, out, depth + 1);
        }
        Some(dot_vox::SceneNode::Group { children, .. }) => {
            for child in children {
                walk_scene(data, *child, translation, rotation, out, depth + 1);
            }
        }
        Some(dot_vox::SceneNode::Shape { models, .. }) => {
            for m in models {
                out.push(Placement {
                    model: m.model_id,
                    translation,
                    rotation,
                });
            }
        }
        None => {}
    }
}

/// Errors produced by [`VoxLoader`].
#[derive(Debug)]
pub enum VoxLoadError {
    /// The file could not be read.
    Io(std::io::Error),
    /// The bytes are not a valid `.vox` file.
    Parse(&'static str),
    /// The file contains no models.
    NoModels,
    /// The file contains no voxels.
    Empty,
}

impl fmt::Display for VoxLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "could not read .vox file: {e}"),
            Self::Parse(e) => write!(f, "could not parse .vox file: {e}"),
            Self::NoModels => write!(f, ".vox file contains no models"),
            Self::Empty => write!(f, ".vox file contains no voxels"),
        }
    }
}

impl std::error::Error for VoxLoadError {}

impl From<std::io::Error> for VoxLoadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Bevy asset loader for `.vox` files.
#[derive(Default, TypePath)]
pub struct VoxLoader;

impl AssetLoader for VoxLoader {
    type Asset = VoxModel;
    type Settings = ();
    type Error = VoxLoadError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &(),
        _load_context: &mut LoadContext<'_>,
    ) -> Result<VoxModel, VoxLoadError> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        let data = dot_vox::load_bytes(&bytes).map_err(VoxLoadError::Parse)?;
        VoxModel::from_dot_vox(&data)
    }

    fn extensions(&self) -> &[&str] {
        &["vox"]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_preserve_bounds_counts_and_independent_dirty_readers() {
        let mut model = VoxModel::from_dense(UVec3::new(64, 2, 2), &[0; 256], vec![]);
        assert!(model.set(IVec3::new(31, 1, 1), 1));
        assert!(model.set(IVec3::new(32, 1, 1), 2));
        assert_eq!(model.voxel_count, 2);
        let revision = model.revision();
        assert!(!model.set(IVec3::new(32, 1, 1), 2));
        assert!(!model.set(IVec3::new(-1, 0, 0), 1));
        assert_eq!(model.revision(), revision);
        let dirty = model.dirty_chunks_since(0, IVec3::ZERO, 4);
        assert!(dirty.contains(&IVec3::ZERO) && dirty.contains(&IVec3::X));
        assert_eq!(dirty, model.dirty_chunks_since(0, IVec3::ZERO, 4));
        assert_eq!(model.carve_sphere(Vec3::new(32.0, 1.5, 1.5), 2.0), 2);
        assert_eq!(model.voxel_count, 0);
        assert_eq!(model.block_coords().count(), 0);
        assert_eq!(model.size, UVec3::new(64, 2, 2));
        assert!(
            !model
                .dirty_chunks_since(revision, IVec3::ZERO, 1)
                .is_empty()
        );
        assert_eq!(model.carve_sphere(Vec3::ZERO, f32::NAN), 0);
        assert!(model.set(IVec3::new(63, 1, 1), 1));
        assert_eq!(model.voxel_count, 1);
    }
    use dot_vox::{Dict, DotVoxData, Frame, Model, SceneNode, ShapeModel, Size, Voxel};

    fn data(models: Vec<Model>, scenes: Vec<SceneNode>) -> DotVoxData {
        DotVoxData {
            version: 150,
            index_map: dot_vox::DEFAULT_INDEX_MAP.to_vec(),
            models,
            palette: dot_vox::DEFAULT_PALETTE.to_vec(),
            materials: vec![],
            scenes,
            layers: vec![],
        }
    }

    fn voxel(x: u8, y: u8, z: u8, i: u8) -> Voxel {
        Voxel { x, y, z, i }
    }

    #[test]
    fn converts_z_up_to_y_up() {
        let d = data(
            vec![Model {
                size: Size { x: 2, y: 3, z: 4 },
                voxels: vec![voxel(1, 0, 3, 7), voxel(0, 2, 0, 1)],
            }],
            vec![],
        );
        let model = VoxModel::from_dot_vox(&d).unwrap();
        assert_eq!(model.size, UVec3::new(2, 4, 3));
        assert_eq!(model.voxel_count, 2);
        // vox (1, 0, 3): y = 0 is the far end in Bevy z (size.y - 1 = 2), z = 3 is Bevy y.
        assert_eq!(model.get(IVec3::new(1, 3, 2)), 8);
        assert_eq!(model.get(IVec3::new(0, 0, 0)), 2);
        assert_eq!(model.get(IVec3::new(-1, 0, 0)), 0);
        assert_eq!(model.palette.len(), 256);
        assert_eq!(model.glass_start, NO_GLASS);
        assert_eq!(model.glass_count(), 0);
        assert!(!model.is_glass(255));
    }

    #[test]
    fn glass_materials_move_to_the_end_of_the_palette() {
        // Palette index 2 is glass (voxel value 3 in the file); index 0 is
        // emissive. The glass entry becomes the last value, everything
        // else keeps its order.
        let mut d = data(
            vec![Model {
                size: Size { x: 3, y: 1, z: 1 },
                voxels: vec![voxel(0, 0, 0, 0), voxel(1, 0, 0, 2), voxel(2, 0, 0, 5)],
            }],
            vec![],
        );
        let mut glass = Dict::new();
        glass.insert("_type".into(), "_glass".into());
        glass.insert("_alpha".into(), "0.85".into());
        let mut emit = Dict::new();
        emit.insert("_type".into(), "_emit".into());
        emit.insert("_emit".into(), "0.5".into());
        emit.insert("_flux".into(), "1".into());
        d.materials = vec![
            dot_vox::Material {
                id: 3,
                properties: glass,
            },
            dot_vox::Material {
                id: 1,
                properties: emit,
            },
        ];
        let model = VoxModel::from_dot_vox(&d).unwrap();
        assert_eq!(model.glass_start, 255);
        assert_eq!(model.get(IVec3::new(0, 0, 0)), 1);
        assert_eq!(model.get(IVec3::new(1, 0, 0)), 255);
        // Value 6 (index 5) slides down by one past the removed glass entry.
        assert_eq!(model.get(IVec3::new(2, 0, 0)), 5);
        assert!(model.is_glass(255));
        assert!(!model.is_glass(254));
        assert_eq!(model.glass_count(), 1);
        assert_eq!(model.transmittance[254], 0.85);
        assert_eq!(model.transmittance[0], 0.0);
        assert_eq!(model.palette[0][3], 5.0);
        let c = dot_vox::DEFAULT_PALETTE[2];
        let linear = Color::srgba_u8(c.r, c.g, c.b, c.a).to_linear();
        assert_eq!(model.palette[254][0], linear.red);
    }

    #[test]
    fn scene_graph_places_models_by_center() {
        // Two 2³ cubes, the second translated by 10 along vox x.
        let cube = Model {
            size: Size { x: 2, y: 2, z: 2 },
            voxels: vec![voxel(0, 0, 0, 0), voxel(1, 1, 1, 0)],
        };
        let mut t = Dict::new();
        t.insert("_t".into(), "10 0 0".into());
        let scenes = vec![
            SceneNode::Transform {
                attributes: Dict::new(),
                frames: vec![Frame::new(Dict::new())],
                child: 1,
                layer_id: 0,
            },
            SceneNode::Group {
                attributes: Dict::new(),
                children: vec![2, 4],
            },
            SceneNode::Transform {
                attributes: Dict::new(),
                frames: vec![Frame::new(Dict::new())],
                child: 3,
                layer_id: 0,
            },
            SceneNode::Shape {
                attributes: Dict::new(),
                models: vec![ShapeModel {
                    model_id: 0,
                    attributes: Dict::new(),
                }],
            },
            SceneNode::Transform {
                attributes: Dict::new(),
                frames: vec![Frame::new(t)],
                child: 5,
                layer_id: 0,
            },
            SceneNode::Shape {
                attributes: Dict::new(),
                models: vec![ShapeModel {
                    model_id: 0,
                    attributes: Dict::new(),
                }],
            },
        ];
        let model = VoxModel::from_dot_vox(&data(vec![cube], scenes)).unwrap();
        assert_eq!(model.voxel_count, 4);
        // Bevy x spans 0..12 (two cubes 10 apart), y and z span 2.
        assert_eq!(model.size, UVec3::new(12, 2, 2));
        assert_eq!(model.get(IVec3::new(0, 0, 1)), 1);
        assert_eq!(model.get(IVec3::new(10, 0, 1)), 1);
        assert_eq!(model.get(IVec3::new(11, 1, 0)), 1);
        assert_eq!(model.get(IVec3::new(5, 0, 0)), 0);
    }

    #[test]
    fn dense_round_trip_across_blocks() {
        let size = UVec3::new(40, 3, 33);
        let mut voxels = vec![0u8; (size.x * size.y * size.z) as usize];
        let idx = |x: u32, y: u32, z: u32| (x + size.x * (y + size.y * z)) as usize;
        voxels[idx(39, 2, 32)] = 5;
        voxels[idx(0, 0, 0)] = 9;
        let model = VoxModel::from_dense(size, &voxels, vec![[1.0; 4]; 256]);
        assert_eq!(model.size, size);
        assert_eq!(model.voxel_count, 2);
        assert_eq!(model.get(IVec3::new(39, 2, 32)), 5);
        assert_eq!(model.get(IVec3::new(0, 0, 0)), 9);
        assert_eq!(model.get(IVec3::new(32, 0, 0)), 0);
        assert_eq!(model.block_coords().count(), 2);
    }
}
