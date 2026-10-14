//! Writes a sparse voxel grid as a multi-model MagicaVoxel file.
//!
//! The grid is cut into 256³ models (the format's per-model limit) that are
//! placed with `nTRN` transform nodes under one group, exactly like
//! MagicaVoxel itself saves large scenes. Coordinates are converted from
//! glTF's Y-up to MagicaVoxel's Z-up.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::Result;
use color_quant::NeuQuant;
use dot_vox::{Color, DotVoxData, Frame, Model, SceneNode, ShapeModel, Size, Voxel};
use glam::IVec3;

use crate::SparseGrid;

const MODEL_SIZE: i32 = 256;
/// MagicaVoxel indices are 1-based with 0 meaning empty, so 255 colors fit.
const MAX_COLORS: usize = 255;

pub struct Stats {
    pub models: usize,
    pub colors: usize,
}

pub fn write(grid: &SparseGrid, path: &Path) -> Result<Stats> {
    // Collect in Z-up: vox (x, y, z) = gltf (x, -z, y).
    let voxels: Vec<(IVec3, u32)> = grid
        .voxels()
        .map(|(p, c)| (IVec3::new(p.x, -p.z - 1, p.y), c))
        .collect();

    // Palette: quantize the distinct colors (weighted by occurrence).
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for (_, c) in &voxels {
        *counts.entry(*c).or_default() += 1;
    }
    let (palette, index_of): (Vec<Color>, HashMap<u32, u8>) = if counts.len() <= MAX_COLORS {
        let mut colors: Vec<u32> = counts.keys().copied().collect();
        colors.sort_unstable();
        let index_of = colors
            .iter()
            .enumerate()
            .map(|(i, c)| (*c, i as u8))
            .collect();
        (colors.iter().map(|c| to_color(*c)).collect(), index_of)
    } else {
        // Feed NeuQuant a sample proportional to each color's frequency,
        // capped so huge scenes stay fast.
        let total: u64 = counts.values().map(|&n| n as u64).sum();
        let budget = 2_000_000u64;
        let mut samples: Vec<u8> = Vec::new();
        for (c, n) in &counts {
            let reps = ((*n as u64 * budget) / total).max(1);
            let bytes = to_rgba(*c);
            for _ in 0..reps {
                samples.extend_from_slice(&bytes);
            }
        }
        let quant = NeuQuant::new(10, MAX_COLORS, &samples);
        let map = quant.color_map_rgba();
        let palette: Vec<Color> = map
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| Color {
                r: c[0],
                g: c[1],
                b: c[2],
                a: 255,
            })
            .collect();
        let index_of = counts
            .keys()
            .map(|c| (*c, quant.index_of(&to_rgba(*c)).min(MAX_COLORS - 1) as u8))
            .collect();
        (palette, index_of)
    };
    let colors = palette.len();
    let mut full_palette = palette;
    full_palette.resize(
        256,
        Color {
            r: 0,
            g: 0,
            b: 0,
            a: 255,
        },
    );

    // Split into 256³ models keyed by their origin.
    let mut models: BTreeMap<(i32, i32, i32), Vec<Voxel>> = BTreeMap::new();
    for (p, c) in &voxels {
        let origin = p.div_euclid(IVec3::splat(MODEL_SIZE)) * MODEL_SIZE;
        let local = *p - origin;
        models
            .entry((origin.x, origin.y, origin.z))
            .or_default()
            .push(Voxel {
                x: local.x as u8,
                y: local.y as u8,
                z: local.z as u8,
                i: index_of[c],
            });
    }

    // Scene graph: root transform -> group -> (transform -> shape) per model.
    let mut scenes = vec![
        SceneNode::Transform {
            attributes: Default::default(),
            frames: vec![Frame::new(Default::default())],
            child: 1,
            layer_id: 0,
        },
        SceneNode::Group {
            attributes: Default::default(),
            children: Vec::new(),
        },
    ];
    let mut out_models = Vec::new();
    for (index, ((ox, oy, oz), voxels)) in models.into_iter().enumerate() {
        let transform_id = scenes.len() as u32;
        // MagicaVoxel positions a model by its center, size / 2.
        let half = MODEL_SIZE / 2;
        let mut frame = dot_vox::Dict::new();
        frame.insert(
            "_t".into(),
            format!("{} {} {}", ox + half, oy + half, oz + half),
        );
        scenes.push(SceneNode::Transform {
            attributes: Default::default(),
            frames: vec![Frame::new(frame)],
            child: transform_id + 1,
            layer_id: 0,
        });
        scenes.push(SceneNode::Shape {
            attributes: Default::default(),
            models: vec![ShapeModel {
                model_id: index as u32,
                attributes: Default::default(),
            }],
        });
        if let SceneNode::Group { children, .. } = &mut scenes[1] {
            children.push(transform_id);
        }
        out_models.push(Model {
            size: Size {
                x: MODEL_SIZE as u32,
                y: MODEL_SIZE as u32,
                z: MODEL_SIZE as u32,
            },
            voxels,
        });
    }

    let data = DotVoxData {
        version: 150,
        index_map: dot_vox::DEFAULT_INDEX_MAP.to_vec(),
        models: out_models,
        palette: full_palette,
        materials: Vec::new(),
        scenes,
        layers: Vec::new(),
    };
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    data.write_vox(&mut file)?;
    Ok(Stats {
        models: data.models.len(),
        colors,
    })
}

fn to_rgba(c: u32) -> [u8; 4] {
    c.to_le_bytes()
}

fn to_color(c: u32) -> Color {
    let [r, g, b, _] = to_rgba(c);
    Color { r, g, b, a: 255 }
}
