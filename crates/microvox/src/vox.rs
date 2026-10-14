//! MagicaVoxel `.vox` loading.

use bevy::asset::{AssetLoader, LoadContext, io::Reader};
use bevy::prelude::*;
use core::fmt;

/// A dense voxel grid loaded from a MagicaVoxel file, converted to Bevy's
/// Y-up coordinate system.
///
/// Voxel `(x, y, z)` lives at index `x + size.x * (y + size.y * z)`. A value
/// of `0` is empty; any other value `v` refers to `palette[v - 1]`.
#[derive(Asset, TypePath, Debug, Clone)]
pub struct VoxModel {
    /// Grid dimensions in voxels, Y up.
    pub size: UVec3,
    /// Dense voxel data, `0` = empty, otherwise palette index plus one.
    pub voxels: Vec<u8>,
    /// Linear RGBA palette, 255 usable entries (`voxels` value minus one).
    pub palette: Vec<[f32; 4]>,
}

impl VoxModel {
    /// Voxel value at `pos`, or `0` when outside the grid.
    #[inline]
    pub fn get(&self, pos: IVec3) -> u8 {
        if pos.cmplt(IVec3::ZERO).any() || pos.cmpge(self.size.as_ivec3()).any() {
            return 0;
        }
        let p = pos.as_uvec3();
        self.voxels[(p.x + self.size.x * (p.y + self.size.y * p.z)) as usize]
    }

    /// Builds a model from parsed `.vox` data, taking the first model in the
    /// file. MagicaVoxel is Z-up; this maps `(x, y, z)` to Bevy's
    /// `(x, z, size.y - 1 - y)`, which preserves handedness.
    pub fn from_dot_vox(data: &dot_vox::DotVoxData) -> Result<Self, VoxLoadError> {
        let model = data.models.first().ok_or(VoxLoadError::NoModels)?;
        let size = UVec3::new(model.size.x, model.size.z, model.size.y);
        let mut voxels = vec![0u8; (size.x * size.y * size.z) as usize];
        for v in &model.voxels {
            let x = v.x as u32;
            let y = v.z as u32;
            let z = model.size.y - 1 - v.y as u32;
            if x >= size.x || y >= size.y || z >= size.z {
                continue;
            }
            // `i` is already zero-based in dot_vox (the file stores it
            // one-based, with 0 meaning empty); we store it one-based again
            // so 0 can mean empty here too.
            voxels[(x + size.x * (y + size.y * z)) as usize] = v.i.min(254) + 1;
        }
        let mut palette: Vec<[f32; 4]> = data
            .palette
            .iter()
            .map(|c| {
                let linear = Color::srgba_u8(c.r, c.g, c.b, c.a).to_linear();
                [linear.red, linear.green, linear.blue, linear.alpha]
            })
            .collect();
        palette.resize(256, [0.0; 4]);
        Ok(Self {
            size,
            voxels,
            palette,
        })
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
}

impl fmt::Display for VoxLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "could not read .vox file: {e}"),
            Self::Parse(e) => write!(f, "could not parse .vox file: {e}"),
            Self::NoModels => write!(f, ".vox file contains no models"),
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
    fn converts_z_up_to_y_up() {
        let data = dot_vox::DotVoxData {
            version: 150,
            index_map: dot_vox::DEFAULT_INDEX_MAP.to_vec(),
            models: vec![dot_vox::Model {
                size: dot_vox::Size { x: 2, y: 3, z: 4 },
                voxels: vec![dot_vox::Voxel {
                    x: 1,
                    y: 0,
                    z: 3,
                    i: 7,
                }],
            }],
            palette: dot_vox::DEFAULT_PALETTE.to_vec(),
            materials: vec![],
            scenes: vec![],
            layers: vec![],
        };
        let model = VoxModel::from_dot_vox(&data).unwrap();
        assert_eq!(model.size, UVec3::new(2, 4, 3));
        // vox y = 0 becomes bevy z = size.y - 1 = 2, vox z = 3 becomes bevy y = 3.
        assert_eq!(model.get(IVec3::new(1, 3, 2)), 8);
        assert_eq!(model.get(IVec3::new(0, 0, 0)), 0);
        assert_eq!(model.get(IVec3::new(-1, 0, 0)), 0);
        assert_eq!(model.palette.len(), 256);
    }
}
