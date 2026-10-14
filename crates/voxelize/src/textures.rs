//! Base-color texture loading: PNG/JPEG through `image`, BC-compressed DDS
//! through `ddsfile` + `texture2ddecoder`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use glam::Vec2;

/// An RGBA8 texture in sRGB.
pub struct Texture {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl Texture {
    /// Nearest-texel sample with repeat wrapping.
    pub fn sample(&self, uv: Vec2) -> [u8; 4] {
        let u = uv.x.rem_euclid(1.0);
        let v = uv.y.rem_euclid(1.0);
        let x = ((u * self.width as f32) as u32).min(self.width - 1);
        let y = ((v * self.height as f32) as u32).min(self.height - 1);
        let i = 4 * (x + y * self.width) as usize;
        [
            self.rgba[i],
            self.rgba[i + 1],
            self.rgba[i + 2],
            self.rgba[i + 3],
        ]
    }
}

/// Maps glTF texture indices to image file paths, honoring the
/// `MSFT_texture_dds` extension when present.
pub fn texture_uris(gltf_path: &Path) -> Result<Vec<Option<String>>> {
    let bytes = std::fs::read(gltf_path)?;
    // Binary glTF: the JSON chunk starts at byte 20; plain glTF is the whole file.
    let json: serde_json::Value = if bytes.starts_with(b"glTF") {
        let len = u32::from_le_bytes(bytes[12..16].try_into()?) as usize;
        serde_json::from_slice(&bytes[20..20 + len])?
    } else {
        serde_json::from_slice(&bytes)?
    };
    let images = json["images"].as_array().cloned().unwrap_or_default();
    let textures = json["textures"].as_array().cloned().unwrap_or_default();
    Ok(textures
        .iter()
        .map(|t| {
            let source = t["extensions"]["MSFT_texture_dds"]["source"]
                .as_u64()
                .or_else(|| t["source"].as_u64())?;
            images.get(source as usize)?["uri"]
                .as_str()
                .map(str::to_owned)
        })
        .collect())
}

/// Lazily loads textures by glTF texture index, each at most once.
pub struct TextureCache {
    base_dir: PathBuf,
    uris: Vec<Option<String>>,
    max_size: u32,
    loaded: Mutex<HashMap<usize, Arc<Texture>>>,
}

impl TextureCache {
    pub fn new(base_dir: &Path, uris: &[Option<String>], max_size: u32) -> Self {
        Self {
            base_dir: base_dir.to_owned(),
            uris: uris.to_vec(),
            max_size,
            loaded: Mutex::new(HashMap::new()),
        }
    }

    pub fn len(&self) -> usize {
        self.loaded.lock().unwrap().len()
    }

    pub fn get(&self, texture_index: usize) -> Result<Option<Arc<Texture>>> {
        if let Some(t) = self.loaded.lock().unwrap().get(&texture_index) {
            return Ok(Some(t.clone()));
        }
        let Some(Some(uri)) = self.uris.get(texture_index) else {
            return Ok(None);
        };
        let path = self.base_dir.join(uri);
        let texture = match load_texture(&path, self.max_size) {
            Ok(t) => Arc::new(t),
            Err(e) => {
                eprintln!("warning: skipping texture {}: {e:#}", path.display());
                return Ok(None);
            }
        };
        self.loaded
            .lock()
            .unwrap()
            .insert(texture_index, texture.clone());
        Ok(Some(texture))
    }
}

fn load_texture(path: &Path, max_size: u32) -> Result<Texture> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.starts_with(b"DDS ") {
        return load_dds(&bytes, max_size);
    }
    let image = image::load_from_memory(&bytes)?;
    let image = if image.width().max(image.height()) > max_size {
        image.resize(max_size, max_size, image::imageops::FilterType::Triangle)
    } else {
        image
    };
    let rgba = image.to_rgba8();
    Ok(Texture {
        width: rgba.width(),
        height: rgba.height(),
        rgba: rgba.into_raw(),
    })
}

/// Decodes the first mip level that fits within `max_size`.
fn load_dds(bytes: &[u8], max_size: u32) -> Result<Texture> {
    use ddsfile::{D3DFormat, Dds, DxgiFormat};

    let dds = Dds::read(bytes)?;
    type Decoder = for<'a> fn(&'a [u8], usize, usize, &'a mut [u32]) -> Result<(), &'a str>;
    let (block_bytes, decoder): (usize, Decoder) =
        match (dds.get_dxgi_format(), dds.get_d3d_format()) {
            (
                Some(DxgiFormat::BC1_UNorm | DxgiFormat::BC1_UNorm_sRGB | DxgiFormat::BC1_Typeless),
                _,
            )
            | (_, Some(D3DFormat::DXT1)) => (8, texture2ddecoder::decode_bc1),
            (
                Some(DxgiFormat::BC3_UNorm | DxgiFormat::BC3_UNorm_sRGB | DxgiFormat::BC3_Typeless),
                _,
            )
            | (_, Some(D3DFormat::DXT5)) => (16, texture2ddecoder::decode_bc3),
            (
                Some(DxgiFormat::BC7_UNorm | DxgiFormat::BC7_UNorm_sRGB | DxgiFormat::BC7_Typeless),
                _,
            ) => (16, texture2ddecoder::decode_bc7),
            (dxgi, d3d) => bail!("unsupported DDS format {dxgi:?} / {d3d:?}"),
        };

    let data = dds.get_data(0)?;
    let mips = dds.get_num_mipmap_levels().max(1);
    let (mut width, mut height) = (dds.get_width(), dds.get_height());
    let mut offset = 0usize;
    for level in 0..mips {
        let size = (width.div_ceil(4) * height.div_ceil(4)) as usize * block_bytes;
        let last = level + 1 == mips;
        if width.max(height) <= max_size || last {
            let mut pixels = vec![0u32; (width * height) as usize];
            decoder(
                &data[offset..offset + size],
                width as usize,
                height as usize,
                &mut pixels,
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            // texture2ddecoder packs colors as little-endian [b, g, r, a].
            let rgba = pixels
                .iter()
                .flat_map(|p| {
                    let [b, g, r, a] = p.to_le_bytes();
                    [r, g, b, a]
                })
                .collect();
            return Ok(Texture {
                width,
                height,
                rgba,
            });
        }
        offset += size;
        width = (width / 2).max(1);
        height = (height / 2).max(1);
    }
    bail!("DDS has no mip levels")
}
