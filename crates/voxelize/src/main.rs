//! Voxelizes glTF scenes into MagicaVoxel `.vox` files.
//!
//! Surface voxelization: every triangle is sampled at half-voxel spacing and
//! each sample marks the voxel it falls in with the material's base color at
//! that point. Colors are quantized to a 255-entry palette and the result is
//! written as 256³ models placed with the `.vox` scene graph, which is what
//! MagicaVoxel and the microvox loader both understand.
//!
//! Textures may be PNG/JPEG or BC1/BC3/BC7 DDS files referenced through the
//! `MSFT_texture_dds` extension (as in the Bistro conversions).
//!
//! Emissive materials become emissive palette entries (MagicaVoxel `_emit`
//! materials): the voxel takes the emission's colour, and its strength, the
//! emission's largest component times `--emissive-scale`, is kept on a
//! square-root-of-two scale so one palette entry can serve a range of
//! strengths. Emission below 1 is dropped.
//!
//! Glass materials (the `KHR_materials_transmission` extension, or a
//! material name containing "glass") become glass palette entries
//! (MagicaVoxel `_glass` materials): the voxel keeps the base colour as its
//! tint and carries a transmittance, the extension's transmission factor or
//! a guess from the name (`--glass-transmittance` for clear glass, less for
//! frosted, frozen or dirty glass). The renderer draws such voxels
//! see-through and lets light pass them.
//!
//! Point lights from the `KHR_lights_punctual` extension are written to a
//! `<output>.lights.json` file next to the `.vox`, positioned in voxels of
//! the written grid, since the `.vox` format has no lights.

mod textures;
mod vox_writer;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::Parser;
use glam::{IVec3, Mat4, Vec2, Vec3, Vec3A};
use rayon::prelude::*;

use textures::{Texture, TextureCache};

/// Edge length of the sparse voxel storage blocks.
const BLOCK: i32 = 16;
const BLOCK_VOXELS: usize = (BLOCK * BLOCK * BLOCK) as usize;

#[derive(Parser, Debug)]
#[command(version, about = "Voxelize a glTF scene into a MagicaVoxel .vox file")]
struct Args {
    /// Input .gltf or .glb file.
    #[arg(short, long)]
    input: PathBuf,
    /// Output .vox file.
    #[arg(short, long)]
    output: PathBuf,
    /// Multiplier applied to the scene's coordinates to get meters.
    #[arg(long, default_value_t = 1.0)]
    scale: f32,
    /// Edge length of one voxel in meters. Overridden by --res when given.
    #[arg(long, default_value_t = 0.1)]
    voxel_size: f32,
    /// Number of voxels along the scene's longest axis (alternative to --voxel-size).
    #[arg(long)]
    res: Option<u32>,
    /// Textures are downsampled to at most this many texels per side.
    #[arg(long, default_value_t = 512)]
    max_texture_size: u32,
    /// Samples with texture alpha below this are skipped (foliage cut-outs, glass).
    #[arg(long, default_value_t = 0.5)]
    alpha_cutoff: f32,
    /// Multiplier on the glTF emissive values before they are quantized.
    #[arg(long, default_value_t = 1.0)]
    emissive_scale: f32,
    /// Transmittance of glass materials that give none (the
    /// `KHR_materials_transmission` factor is used when present).
    #[arg(long, default_value_t = 0.85)]
    glass_transmittance: f32,
    /// Treat every material as opaque (no glass entries).
    #[arg(long)]
    no_glass: bool,
}

/// A point light from the glTF's `KHR_lights_punctual` extension.
struct SceneLight {
    name: String,
    /// World position in meters.
    position: Vec3,
    color: [f32; 3],
    /// Candela.
    intensity: f32,
    /// Cutoff in meters, when the file gives one.
    range: Option<f32>,
}

/// A triangle in voxel space with per-vertex texture coordinates.
struct Triangle {
    p: [Vec3A; 3],
    uv: [Vec2; 3],
}

/// Everything needed to color samples of one glTF primitive.
struct Material {
    factor: [f32; 4],
    texture: Option<Arc<Texture>>,
    tex_coord: u32,
    /// Linear emissive factor, already multiplied by `--emissive-scale`.
    emissive: [f32; 3],
    emissive_texture: Option<Arc<Texture>>,
    /// Fraction of light the material lets through, for glass; `None` for
    /// opaque materials.
    transmittance: Option<f32>,
}

/// Emission strengths are stored as `level`, with strength 2^(level / 2);
/// level 0 is not emissive. Matches `emission_level` in the mesh shader.
const MAX_EMISSION_LEVEL: u32 = 31;

fn emission_level(strength: f32) -> u32 {
    if strength < 1.0 {
        0
    } else {
        ((2.0 * strength.log2()).round() as u32).clamp(1, MAX_EMISSION_LEVEL)
    }
}

pub fn emission_strength(level: u32) -> f32 {
    2f32.powf(level as f32 / 2.0)
}

/// Glass is packed in the alpha byte as `GLASS_ALPHA_MAX * transmittance`
/// (1..=100), below every emissive level (`255 - 31`), so one byte tells
/// plain, emissive and glass samples apart.
pub const GLASS_ALPHA_MAX: u8 = 100;

/// Transmittance of a packed glass colour, or `None` for other samples.
pub fn glass_transmittance(alpha: u8) -> Option<f32> {
    (1..=GLASS_ALPHA_MAX)
        .contains(&alpha)
        .then(|| alpha as f32 / GLASS_ALPHA_MAX as f32)
}

/// Sparse voxel grid: 16³ blocks of packed RGBA (0 = empty).
#[derive(Default)]
struct SparseGrid(HashMap<IVec3, Box<[u32; BLOCK_VOXELS]>>);

impl SparseGrid {
    fn set(&mut self, p: IVec3, rgba: u32) {
        let block = p.div_euclid(IVec3::splat(BLOCK));
        let local = p.rem_euclid(IVec3::splat(BLOCK));
        let index = (local.x + BLOCK * (local.y + BLOCK * local.z)) as usize;
        self.0
            .entry(block)
            .or_insert_with(|| Box::new([0; BLOCK_VOXELS]))[index] = rgba;
    }

    fn merge(&mut self, other: SparseGrid) {
        for (key, block) in other.0 {
            match self.0.get_mut(&key) {
                Some(existing) => {
                    for (dst, src) in existing.iter_mut().zip(block.iter()) {
                        if *src != 0 {
                            *dst = *src;
                        }
                    }
                }
                None => {
                    self.0.insert(key, block);
                }
            }
        }
    }

    fn voxels(&self) -> impl Iterator<Item = (IVec3, u32)> + '_ {
        self.0.iter().flat_map(|(key, block)| {
            let origin = *key * BLOCK;
            block
                .iter()
                .enumerate()
                .filter(|(_, c)| **c != 0)
                .map(move |(i, c)| {
                    let i = i as i32;
                    (
                        origin + IVec3::new(i % BLOCK, (i / BLOCK) % BLOCK, i / (BLOCK * BLOCK)),
                        *c,
                    )
                })
        })
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();

    let base_dir = args.input.parent().unwrap_or(Path::new("."));
    let mut gltf = gltf::Gltf::open(&args.input)
        .with_context(|| format!("opening {}", args.input.display()))?;
    let buffers = gltf::import_buffers(&gltf.document, Some(base_dir), gltf.blob.take())
        .context("loading glTF buffers")?;
    let document = gltf.document;
    let texture_uris = textures::texture_uris(&args.input)?;
    println!(
        "loaded {} in {:.1?}: {} nodes, {} meshes, {} materials",
        args.input.display(),
        start.elapsed(),
        document.nodes().count(),
        document.meshes().count(),
        document.materials().count()
    );

    // Flatten the scene into (world matrix, primitive) pairs.
    let mut instances: Vec<(Mat4, gltf::Primitive)> = Vec::new();
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next())
        .context("glTF has no scenes")?;
    let scale = Mat4::from_scale(Vec3::splat(args.scale));
    let mut lights: Vec<SceneLight> = Vec::new();
    let mut visited = HashSet::new();
    for node in scene.nodes() {
        collect_instances(&node, scale, &mut instances);
        collect_lights(&node, scale, &mut lights, &mut visited);
    }
    // Some exporters (Bistro's among them) leave light nodes out of the
    // scene's node list; take those as world-space roots.
    for node in document.nodes() {
        if !visited.contains(&node.index()) && node.children().len() == 0 {
            collect_lights(&node, scale, &mut lights, &mut visited);
        }
    }

    // Scene bounds in meters, to derive the voxel size.
    let get_buffer = |buffer: gltf::Buffer| buffers.get(buffer.index()).map(|d| &d[..]);
    let mut min = Vec3::splat(f32::MAX);
    let mut max = Vec3::splat(f32::MIN);
    for (world, primitive) in &instances {
        let reader = primitive.reader(get_buffer);
        for p in reader.read_positions().into_iter().flatten() {
            let w = world.transform_point3(Vec3::from(p));
            min = min.min(w);
            max = max.max(w);
        }
    }
    if min.x > max.x {
        bail!("scene has no geometry");
    }
    let extent = max - min;
    let voxel_size = match args.res {
        Some(res) => extent.max_element() / res as f32,
        None => args.voxel_size,
    };
    println!(
        "bounds {:.2} .. {:.2} m, extent {:.2} m, voxel size {:.4} m -> {} x {} x {} voxels",
        min,
        max,
        extent,
        voxel_size,
        (extent.x / voxel_size).ceil(),
        (extent.y / voxel_size).ceil(),
        (extent.z / voxel_size).ceil()
    );

    // Load the base-color textures that are actually used.
    let cache = TextureCache::new(base_dir, &texture_uris, args.max_texture_size);
    let materials: Vec<Material> = document
        .materials()
        .map(|m| material_info(&m, &cache, &args))
        .collect::<Result<_>>()?;
    let default_material = Material {
        factor: [1.0; 4],
        texture: None,
        tex_coord: 0,
        emissive: [0.0; 3],
        emissive_texture: None,
        transmittance: None,
    };
    let glass_materials = materials
        .iter()
        .filter(|m| m.transmittance.is_some())
        .count();
    println!(
        "loaded {} textures in {:.1?}; {glass_materials} glass materials",
        cache.len(),
        start.elapsed()
    );

    // Voxelize every primitive in parallel, then merge.
    let origin = min;
    let inv_voxel = 1.0 / voxel_size;
    let grid = instances
        .par_iter()
        .map(|(world, primitive)| {
            let material = primitive
                .material()
                .index()
                .map(|i| &materials[i])
                .unwrap_or(&default_material);
            let mut grid = SparseGrid::default();
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                return grid;
            }
            let reader = primitive.reader(get_buffer);
            let Some(positions) = reader.read_positions() else {
                return grid;
            };
            let positions: Vec<Vec3A> = positions
                .map(|p| Vec3A::from((world.transform_point3(Vec3::from(p)) - origin) * inv_voxel))
                .collect();
            let uvs: Vec<Vec2> = reader
                .read_tex_coords(material.tex_coord)
                .map(|t| t.into_f32().map(Vec2::from).collect())
                .unwrap_or_default();
            let indices: Vec<u32> = match reader.read_indices() {
                Some(i) => i.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };
            let uv = |i: u32| uvs.get(i as usize).copied().unwrap_or(Vec2::ZERO);
            for tri in indices.as_chunks::<3>().0 {
                let triangle = Triangle {
                    p: [
                        positions[tri[0] as usize],
                        positions[tri[1] as usize],
                        positions[tri[2] as usize],
                    ],
                    uv: [uv(tri[0]), uv(tri[1]), uv(tri[2])],
                };
                voxelize_triangle(&triangle, material, args.alpha_cutoff, &mut grid);
            }
            grid
        })
        .reduce(SparseGrid::default, |mut a, b| {
            a.merge(b);
            a
        });
    let voxel_count = grid.voxels().count();
    let glass_count = grid
        .voxels()
        .filter(|(_, c)| glass_transmittance(c.to_le_bytes()[3]).is_some())
        .count();
    println!(
        "voxelized {} primitives into {} voxels ({} glass, {} blocks) in {:.1?}",
        instances.len(),
        voxel_count,
        glass_count,
        grid.0.len(),
        start.elapsed()
    );
    if voxel_count == 0 {
        bail!("no voxels produced");
    }

    let stats = vox_writer::write(&grid, &args.output)
        .with_context(|| format!("writing {}", args.output.display()))?;
    println!(
        "wrote {}: {} models, {} palette colors ({} glass), {:.1?} total",
        args.output.display(),
        stats.models,
        stats.colors,
        stats.glass_colors,
        start.elapsed()
    );

    // Lights go in a sidecar, placed in voxels of the written grid, whose
    // origin the loader puts at the lowest occupied voxel.
    let lights_path = args.output.with_extension("lights.json");
    if lights.is_empty() {
        let _ = std::fs::remove_file(&lights_path);
    } else {
        let grid_min = grid
            .voxels()
            .fold(IVec3::MAX, |acc, (p, _)| acc.min(p))
            .as_vec3();
        let entries: Vec<serde_json::Value> = lights
            .iter()
            .map(|light| {
                let p = (light.position - origin) * inv_voxel - grid_min;
                serde_json::json!({
                    "name": light.name,
                    "position": [p.x, p.y, p.z],
                    "color": light.color,
                    "intensity": light.intensity,
                    "range": light.range,
                })
            })
            .collect();
        let json = serde_json::json!({ "voxel_size": voxel_size, "lights": entries });
        std::fs::write(&lights_path, serde_json::to_string_pretty(&json)?)
            .with_context(|| format!("writing {}", lights_path.display()))?;
        println!(
            "wrote {}: {} point lights",
            lights_path.display(),
            lights.len()
        );
    }
    Ok(())
}

fn collect_instances<'a>(
    node: &gltf::Node<'a>,
    parent: Mat4,
    out: &mut Vec<(Mat4, gltf::Primitive<'a>)>,
) {
    let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
    if let Some(mesh) = node.mesh() {
        for primitive in mesh.primitives() {
            out.push((world, primitive));
        }
    }
    for child in node.children() {
        collect_instances(&child, world, out);
    }
}

/// Collects the point lights under `node` with their world positions.
fn collect_lights(
    node: &gltf::Node<'_>,
    parent: Mat4,
    out: &mut Vec<SceneLight>,
    visited: &mut HashSet<usize>,
) {
    visited.insert(node.index());
    let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
    if let Some(light) = node.light()
        && matches!(light.kind(), gltf::khr_lights_punctual::Kind::Point)
    {
        out.push(SceneLight {
            name: light.name().unwrap_or_default().to_owned(),
            position: world.transform_point3(Vec3::ZERO),
            color: light.color(),
            intensity: light.intensity(),
            range: light.range(),
        });
    }
    for child in node.children() {
        collect_lights(&child, world, out, visited);
    }
}

fn material_info(material: &gltf::Material, cache: &TextureCache, args: &Args) -> Result<Material> {
    // Prefer the metallic-roughness base color; fall back to the
    // specular-glossiness diffuse color (used by the Bistro conversion).
    let (factor, info) = match material.pbr_specular_glossiness() {
        Some(sg)
            if material
                .pbr_metallic_roughness()
                .base_color_texture()
                .is_none() =>
        {
            (sg.diffuse_factor(), sg.diffuse_texture())
        }
        _ => {
            let mr = material.pbr_metallic_roughness();
            (mr.base_color_factor(), mr.base_color_texture())
        }
    };
    let (texture, tex_coord) = match info {
        Some(info) => (cache.get(info.texture().index())?, info.tex_coord()),
        None => (None, 0),
    };
    let emissive = material.emissive_factor().map(|c| c * args.emissive_scale);
    let emissive_texture = match material.emissive_texture() {
        Some(info) => cache.get(info.texture().index())?,
        None => None,
    };
    let transmittance = if args.no_glass {
        None
    } else {
        glass_of(material, args.glass_transmittance)
    };
    Ok(Material {
        factor,
        texture,
        tex_coord,
        emissive,
        emissive_texture,
        transmittance,
    })
}

/// The transmittance of a glass material: the `KHR_materials_transmission`
/// factor when the material has one, otherwise a guess from the name for
/// materials called glass (frosted, frozen and dirty glass let less
/// through). `None` for everything else.
fn glass_of(material: &gltf::Material, clear: f32) -> Option<f32> {
    if let Some(t) = material.transmission() {
        let factor = t.transmission_factor();
        if factor > 0.0 {
            return Some(factor.min(1.0));
        }
    }
    let name = material.name().unwrap_or_default().to_ascii_lowercase();
    if !name.contains("glass") {
        return None;
    }
    let dim = ["frosted", "frozen", "dirty", "foam"]
        .iter()
        .any(|word| name.contains(word));
    Some(if dim { clear * 0.5 } else { clear })
}

/// Samples the triangle at half-voxel spacing and marks the covered voxels.
fn voxelize_triangle(
    tri: &Triangle,
    material: &Material,
    alpha_cutoff: f32,
    grid: &mut SparseGrid,
) {
    let e1 = tri.p[1] - tri.p[0];
    let e2 = tri.p[2] - tri.p[0];
    let e3 = tri.p[2] - tri.p[1];
    let longest = e1.length().max(e2.length()).max(e3.length());
    // Two samples per voxel along each edge, at least one sample per triangle.
    let n = (longest * 2.0).ceil().max(1.0) as u32;
    let inv_n = 1.0 / n as f32;
    for i in 0..=n {
        for j in 0..=(n - i) {
            let u = i as f32 * inv_n;
            let v = j as f32 * inv_n;
            let p = tri.p[0] + e1 * u + e2 * v;
            let uv = tri.uv[0] + (tri.uv[1] - tri.uv[0]) * u + (tri.uv[2] - tri.uv[0]) * v;
            let Some(rgba) = sample_color(material, uv, alpha_cutoff) else {
                continue;
            };
            grid.set(p.floor().as_ivec3(), rgba);
        }
    }
}

/// The sRGB color of a material at `uv`, packed as `0xAABBGGRR` with the
/// alpha byte holding `255 - emission level` (see [`GLASS_ALPHA_MAX`] for
/// glass), or `None` when the sample is cut out by alpha. Emissive samples
/// take the emission's colour; glass keeps its base colour as the tint.
fn sample_color(material: &Material, uv: Vec2, alpha_cutoff: f32) -> Option<u32> {
    // Emission first: its colour replaces the base colour where it is lit.
    let mut emission = material.emissive;
    if let Some(texture) = &material.emissive_texture {
        let [tr, tg, tb, _] = texture.sample(uv);
        emission[0] *= srgb_to_linear(tr);
        emission[1] *= srgb_to_linear(tg);
        emission[2] *= srgb_to_linear(tb);
    }
    let strength = emission[0].max(emission[1]).max(emission[2]);
    let level = emission_level(strength);
    if level > 0 {
        // Still honour alpha cut-outs of the base texture.
        if let Some(texture) = &material.texture {
            let alpha = texture.sample(uv)[3] as f32 / 255.0 * material.factor[3];
            if alpha < alpha_cutoff {
                return None;
            }
        } else if material.factor[3] < alpha_cutoff {
            return None;
        }
        let tint = |c: f32| linear_to_srgb(c / strength);
        return Some(u32::from_le_bytes([
            tint(emission[0]),
            tint(emission[1]),
            tint(emission[2]),
            255 - level as u8,
        ]));
    }
    let [fr, fg, fb, fa] = material.factor;
    let (r, g, b, a) = match &material.texture {
        Some(texture) => {
            let [tr, tg, tb, ta] = texture.sample(uv);
            let alpha = ta as f32 / 255.0 * fa;
            if alpha < alpha_cutoff {
                return None;
            }
            // Factors are linear; apply them in linear space.
            (
                apply_factor(tr, fr),
                apply_factor(tg, fg),
                apply_factor(tb, fb),
                alpha,
            )
        }
        None => {
            if fa < alpha_cutoff {
                return None;
            }
            (
                linear_to_srgb(fr),
                linear_to_srgb(fg),
                linear_to_srgb(fb),
                fa,
            )
        }
    };
    let _ = a;
    let alpha = match material.transmittance {
        Some(t) => ((t * GLASS_ALPHA_MAX as f32).round() as u8).clamp(1, GLASS_ALPHA_MAX),
        None => 255,
    };
    Some(u32::from_le_bytes([r, g, b, alpha]))
}

fn apply_factor(srgb: u8, factor: f32) -> u8 {
    if factor >= 1.0 {
        return srgb;
    }
    linear_to_srgb(srgb_to_linear(srgb) * factor)
}

fn srgb_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round() as u8
}
