//! Writes a sparse voxel grid as a multi-model MagicaVoxel file.
//!
//! The grid is cut into 256³ models (the format's per-model limit) that are
//! placed with `nTRN` transform nodes under one group, exactly like
//! MagicaVoxel itself saves large scenes. Coordinates are converted from
//! glTF's Y-up to MagicaVoxel's Z-up.
//!
//! Emissive and glass voxels (a non-255 alpha byte in the packed colour, see
//! `sample_color`) get their own palette entries: emissive ones are written
//! as `_emit` materials whose `_emit` x 10^`_flux` is the emission strength,
//! glass ones as `_glass` materials whose `_alpha` (and `_trans`) is the
//! transmittance. Glass entries come last in the palette, which is how the
//! microvox loader orders them anyway.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::Result;
use color_quant::NeuQuant;
use dot_vox::{Color, DotVoxData, Frame, Material, Model, SceneNode, ShapeModel, Size, Voxel};
use glam::IVec3;

use crate::{SparseGrid, emission_strength, glass_transmittance};

const MODEL_SIZE: i32 = 256;
/// MagicaVoxel indices are 1-based with 0 meaning empty, so 255 colors fit.
const MAX_COLORS: usize = 255;
/// Palette entries emissive colours may take before being quantized.
const MAX_EMISSIVE_COLORS: usize = 64;
/// Palette entries glass colours may take before being quantized.
const MAX_GLASS_COLORS: usize = 32;

pub struct Stats {
    pub models: usize,
    pub colors: usize,
    pub glass_colors: usize,
}

pub fn write(grid: &SparseGrid, path: &Path) -> Result<Stats> {
    // Collect in Z-up: vox (x, y, z) = gltf (x, -z, y).
    let voxels: Vec<(IVec3, u32)> = grid
        .voxels()
        .map(|(p, c)| (IVec3::new(p.x, -p.z - 1, p.y), c))
        .collect();

    // Palette: the emissive colours first (there are few), then the plain
    // colours quantized into what is left, then the glass colours.
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for (_, c) in &voxels {
        *counts.entry(*c).or_default() += 1;
    }
    let mut emissive: HashMap<u32, u32> = HashMap::new();
    let mut glass: HashMap<u32, u32> = HashMap::new();
    let mut plain: HashMap<u32, u32> = HashMap::new();
    for (c, n) in counts {
        match kind_of(c) {
            Kind::Emissive(_) => emissive.insert(c, n),
            Kind::Glass(_) => glass.insert(c, n),
            Kind::Plain => plain.insert(c, n),
        };
    }
    let mut palette: Vec<Color> = Vec::new();
    let mut tags: Vec<u8> = Vec::new();
    let mut index_of: HashMap<u32, u8> = HashMap::new();
    assign_palette(
        &emissive,
        MAX_EMISSIVE_COLORS,
        &mut palette,
        &mut tags,
        &mut index_of,
    );
    let glass_budget = MAX_GLASS_COLORS.min(glass.len());
    assign_palette(
        &plain,
        MAX_COLORS - palette.len() - glass_budget,
        &mut palette,
        &mut tags,
        &mut index_of,
    );
    assign_palette(&glass, glass_budget, &mut palette, &mut tags, &mut index_of);
    let colors = palette.len();
    let glass_colors = tags
        .iter()
        .filter(|tag| matches!(kind_of_alpha(**tag), Kind::Glass(_)))
        .count();
    let materials: Vec<Material> = tags
        .iter()
        .enumerate()
        .filter_map(|(i, tag)| {
            let mut properties = dot_vox::Dict::new();
            match kind_of_alpha(*tag) {
                Kind::Plain => return None,
                Kind::Emissive(level) => {
                    // MagicaVoxel stores strength as `_emit` (0..1) x 10^`_flux`.
                    let strength = emission_strength(level as u32);
                    let flux = strength.log10().ceil().clamp(0.0, 4.0);
                    let emit = strength / 10f32.powf(flux);
                    properties.insert("_type".into(), "_emit".into());
                    properties.insert("_emit".into(), format!("{emit:.4}"));
                    properties.insert("_flux".into(), format!("{flux}"));
                }
                Kind::Glass(transmittance) => {
                    properties.insert("_type".into(), "_glass".into());
                    properties.insert("_alpha".into(), format!("{transmittance:.2}"));
                    properties.insert("_trans".into(), format!("{transmittance:.2}"));
                }
            }
            Some(Material {
                // Material ids are the 1-based colour indices.
                id: i as u32 + 1,
                properties,
            })
        })
        .collect();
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
        materials,
        scenes,
        layers: Vec::new(),
    };
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    data.write_vox(&mut file)?;
    Ok(Stats {
        models: data.models.len(),
        colors,
        glass_colors,
    })
}

/// Adds palette entries for `counts`' colours, quantizing when they exceed
/// `budget`, and records each entry's tag (the alpha byte: emission level
/// or glass transmittance; the most common one among the colours an entry
/// stands for).
fn assign_palette(
    counts: &HashMap<u32, u32>,
    budget: usize,
    palette: &mut Vec<Color>,
    tags: &mut Vec<u8>,
    index_of: &mut HashMap<u32, u8>,
) {
    if counts.is_empty() || budget == 0 {
        return;
    }
    let base = palette.len();
    if counts.len() <= budget {
        let mut colors: Vec<u32> = counts.keys().copied().collect();
        colors.sort_unstable();
        for (i, c) in colors.iter().enumerate() {
            index_of.insert(*c, (base + i) as u8);
            palette.push(to_color(*c));
            tags.push(tag_of(*c));
        }
        return;
    }
    // Feed NeuQuant a sample proportional to each color's frequency, capped
    // so huge scenes stay fast.
    let total: u64 = counts.values().map(|&n| n as u64).sum();
    let sample_budget = 2_000_000u64;
    let mut samples: Vec<u8> = Vec::new();
    for (c, n) in counts {
        let reps = ((*n as u64 * sample_budget) / total).max(1);
        let bytes = to_rgb_opaque(*c);
        for _ in 0..reps {
            samples.extend_from_slice(&bytes);
        }
    }
    let quant = NeuQuant::new(10, budget, &samples);
    let map = quant.color_map_rgba();
    let entries = map.as_chunks::<4>().0.len().min(budget);
    let mut tag_votes: Vec<HashMap<u8, u32>> = vec![HashMap::new(); entries];
    for (c, n) in counts {
        let q = quant.index_of(&to_rgb_opaque(*c)).min(entries - 1);
        index_of.insert(*c, (base + q) as u8);
        *tag_votes[q].entry(tag_of(*c)).or_default() += n;
    }
    for (q, c) in map.as_chunks::<4>().0.iter().take(entries).enumerate() {
        palette.push(Color {
            r: c[0],
            g: c[1],
            b: c[2],
            a: 255,
        });
        let tag = tag_votes[q]
            .iter()
            .max_by_key(|(tag, n)| (**n, **tag))
            .map_or(255, |(tag, _)| *tag);
        tags.push(tag);
    }
}

/// What a packed colour's alpha byte says about the voxel.
#[derive(Clone, Copy)]
enum Kind {
    Plain,
    /// Emission level (1..=31), packed as `255 - level`.
    Emissive(u8),
    /// Transmittance, packed as `GLASS_ALPHA_MAX * transmittance`.
    Glass(f32),
}

fn kind_of_alpha(alpha: u8) -> Kind {
    if alpha == 255 {
        Kind::Plain
    } else if let Some(t) = glass_transmittance(alpha) {
        Kind::Glass(t)
    } else {
        Kind::Emissive(255 - alpha)
    }
}

fn kind_of(c: u32) -> Kind {
    kind_of_alpha(tag_of(c))
}

/// The alpha byte: emission level or glass transmittance tag.
fn tag_of(c: u32) -> u8 {
    to_rgba(c)[3]
}

fn to_rgba(c: u32) -> [u8; 4] {
    c.to_le_bytes()
}

/// The colour with its emission level stripped, for quantizing.
fn to_rgb_opaque(c: u32) -> [u8; 4] {
    let [r, g, b, _] = to_rgba(c);
    [r, g, b, 255]
}

fn to_color(c: u32) -> Color {
    let [r, g, b, _] = to_rgba(c);
    Color { r, g, b, a: 255 }
}
