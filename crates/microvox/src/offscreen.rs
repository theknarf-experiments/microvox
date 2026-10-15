//! Offscreen rendering and screenshots.
//!
//! [`OffscreenPlugin`] creates an image render target so an app can render
//! without a window (pair it with Bevy's `ScheduleRunnerPlugin` and a
//! `WindowPlugin` with no primary window). [`request_screenshot`] captures
//! whichever target is in use and writes a PNG atomically, so a file that
//! exists is always complete.

use std::path::{Path, PathBuf};

use bevy::camera::RenderTarget;
use bevy::prelude::*;
use bevy::render::render_resource::{TextureFormat, TextureUsages};
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured};

/// Creates an offscreen render target image at startup.
pub struct OffscreenPlugin {
    /// Target width in pixels.
    pub width: u32,
    /// Target height in pixels.
    pub height: u32,
}

impl Default for OffscreenPlugin {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
        }
    }
}

impl Plugin for OffscreenPlugin {
    fn build(&self, app: &mut App) {
        let size = UVec2::new(self.width, self.height);
        app.add_systems(
            PreStartup,
            move |mut commands: Commands, mut images: ResMut<Assets<Image>>| {
                let mut image =
                    Image::new_target_texture(size.x, size.y, TextureFormat::Rgba8UnormSrgb, None);
                image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
                commands.insert_resource(OffscreenTarget {
                    image: images.add(image),
                    size,
                });
            },
        );
    }
}

/// The offscreen image cameras should render to. Present only when
/// [`OffscreenPlugin`] is added.
#[derive(Resource, Clone, Debug)]
pub struct OffscreenTarget {
    /// The render target image.
    pub image: Handle<Image>,
    /// Image size in pixels.
    pub size: UVec2,
}

impl OffscreenTarget {
    /// A camera render target pointing at this image.
    pub fn render_target(&self) -> RenderTarget {
        RenderTarget::Image(self.image.clone().into())
    }
}

/// Captures the next frame of the offscreen target, or the primary window
/// when there is none, and saves it as a PNG at `path`.
///
/// The capture completes a frame or two later; the file is written to a
/// temporary name and renamed, so callers can poll for `path`.
pub fn request_screenshot(world: &mut World, path: impl Into<PathBuf>) {
    let path = path.into();
    let screenshot = match world.get_resource::<OffscreenTarget>() {
        Some(target) => Screenshot::image(target.image.clone()),
        None => Screenshot::primary_window(),
    };
    world.spawn(screenshot).observe(save_png(path));
}

/// Like [`request_screenshot`], but encodes and writes the PNG on a
/// background thread, so capturing every few frames keeps the frame rate.
pub fn request_screenshot_background(world: &mut World, path: impl Into<PathBuf>) {
    let path = path.into();
    let screenshot = match world.get_resource::<OffscreenTarget>() {
        Some(target) => Screenshot::image(target.image.clone()),
        None => Screenshot::primary_window(),
    };
    world
        .spawn(screenshot)
        .observe(move |captured: On<ScreenshotCaptured>| {
            let image = captured.image.clone();
            let path = path.clone();
            std::thread::spawn(move || {
                if let Err(e) = save_png_atomically(&image, &path) {
                    error!("could not save screenshot to {}: {e}", path.display());
                }
            });
        });
}

fn save_png(path: PathBuf) -> impl FnMut(On<ScreenshotCaptured>) {
    move |captured| match save_png_atomically(&captured.image, &path) {
        Ok(()) => info!("screenshot saved to {}", path.display()),
        Err(e) => error!("could not save screenshot to {}: {e}", path.display()),
    }
}

fn save_png_atomically(image: &Image, path: &Path) -> Result<(), String> {
    let dynamic = image
        .clone()
        .try_into_dynamic()
        .map_err(|e| format!("unsupported image format: {e}"))?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("screenshot");
    let partial = path.with_file_name(format!(".{stem}.partial.png"));
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    dynamic
        .to_rgba8()
        .save(&partial)
        .map_err(|e| e.to_string())?;
    std::fs::rename(&partial, path).map_err(|e| e.to_string())
}
