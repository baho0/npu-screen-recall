use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom};
use std::os::fd::AsFd;
use std::process::Command;

use anyhow::{Context, Result, bail};
use image::{Rgb, RgbImage, imageops};
use recall_core::WindowInfo;
use tracing::{debug, info, warn};
use wayland_client::protocol::{wl_buffer, wl_output, wl_registry, wl_shm, wl_shm_pool};
use wayland_client::{Connection as WlConnection, Dispatch, QueueHandle, WEnum};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1, zwlr_screencopy_manager_v1,
};

use crate::watcher::CompositorKind;

/// Pluggable active-window ROI screenshot backend.
pub trait ScreenCapturer: Send + Sync {
    fn name(&self) -> &'static str;
    fn capture_active_window(&self, window: &WindowInfo) -> Result<RgbImage>;
}

pub fn build_capturer(backend: &str, compositor: CompositorKind) -> Result<Box<dyn ScreenCapturer>> {
    match backend.trim().to_lowercase().as_str() {
        "wlr-screencopy" => Ok(Box::new(WlrScreencopyCapturer)),
        "spectacle" | "kwin-dbus" => Ok(Box::new(KdeSpectacleCapturer)),
        "auto" | "" => match compositor {
            CompositorKind::Hyprland | CompositorKind::Sway => {
                info!("Selected wlr-screencopy ROI capture backend");
                Ok(Box::new(WlrScreencopyCapturer))
            }
            CompositorKind::KdePlasma => {
                info!("Selected KDE Plasma active-window capture backend");
                Ok(Box::new(KdeSpectacleCapturer))
            }
        },
        other => bail!("Unknown capture backend '{other}'; expected auto|wlr-screencopy|spectacle|kwin-dbus"),
    }
}

// ---------------------------------------------------------------------------
// KDE Plasma Active-Window ROI Capturer (Spectacle background active-window)
// ---------------------------------------------------------------------------

pub struct KdeSpectacleCapturer;

impl ScreenCapturer for KdeSpectacleCapturer {
    fn name(&self) -> &'static str {
        "kde-spectacle-roi"
    }

    fn capture_active_window(&self, window: &WindowInfo) -> Result<RgbImage> {
        let tmp_path = std::env::temp_dir().join(format!(
            "npu-recall-cap-{}.png",
            std::process::id()
        ));

        let output = Command::new("spectacle")
            .args([
                "--activewindow",
                "--background",
                "--nonotify",
                "--no-shadow",
                "--output",
                tmp_path.to_string_lossy().as_ref(),
            ])
            .output()
            .context("Failed to execute 'spectacle' for KDE active window capture")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let _ = std::fs::remove_file(&tmp_path);
            bail!("spectacle capture failed for '{}': {}", window.app_id, stderr.trim());
        }

        let img = image::open(&tmp_path)
            .with_context(|| format!("Failed to decode captured PNG {}", tmp_path.display()))?
            .to_rgb8();
        let _ = std::fs::remove_file(&tmp_path);

        debug!(
            app_id = %window.app_id,
            width = img.width(),
            height = img.height(),
            "Captured active window ROI via KDE spectacle"
        );
        Ok(img)
    }
}

// ---------------------------------------------------------------------------
// wlroots Native `wlr-screencopy` Zero-Copy SHM ROI Capturer (Hyprland / Sway)
// ---------------------------------------------------------------------------

pub struct WlrScreencopyCapturer;

impl ScreenCapturer for WlrScreencopyCapturer {
    fn name(&self) -> &'static str {
        "wlr-screencopy"
    }

    fn capture_active_window(&self, window: &WindowInfo) -> Result<RgbImage> {
        let conn = WlConnection::connect_to_env()
            .context("Failed to connect to Wayland display for wlr-screencopy")?;
        let display = conn.display();
        let mut queue = conn.new_event_queue();
        let qh = queue.handle();

        let mut state = ScreencopyState::default();
        display.get_registry(&qh, ());
        queue.roundtrip(&mut state)?;

        let manager = state
            .manager
            .as_ref()
            .context("Compositor does not expose zwlr_screencopy_manager_v1")?
            .clone();
        let shm = state
            .shm
            .as_ref()
            .context("Compositor does not expose wl_shm")?
            .clone();
        let output = state
            .outputs
            .first()
            .context("No wl_output found on Wayland display")?
            .clone();

        let frame = if let Some(g) = window.geometry {
            manager.capture_output_region(
                0,
                &output,
                g.x,
                g.y,
                g.width as i32,
                g.height as i32,
                &qh,
                (),
            )
        } else {
            manager.capture_output(0, &output, &qh, ())
        };

        // Wait for buffer requirements from compositor
        while state.buffer_info.is_none() && !state.failed {
            queue.blocking_dispatch(&mut state)?;
        }
        if state.failed {
            frame.destroy();
            bail!("wlr-screencopy frame negotiation failed");
        }

        let info = state.buffer_info.unwrap();
        let total_bytes = (info.stride as usize) * (info.height as usize);
        if total_bytes == 0 {
            frame.destroy();
            bail!("wlr-screencopy negotiated zero-sized buffer");
        }

        // Allocate shared memory buffer file in /tmp (unlinked immediately for zero disk footprint)
        let shm_path = std::env::temp_dir().join(format!(
            "npu-recall-shm-{}-{}",
            std::process::id(),
            info.width
        ));
        let mut shm_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&shm_path)?;
        let _ = std::fs::remove_file(&shm_path);
        shm_file.set_len(total_bytes as u64)?;

        let pool = shm.create_pool(shm_file.as_fd(), total_bytes as i32, &qh, ());
        let buffer = pool.create_buffer(
            0,
            info.width as i32,
            info.height as i32,
            info.stride as i32,
            info.format,
            &qh,
            (),
        );

        frame.copy(&buffer);

        while !state.ready && !state.failed {
            queue.blocking_dispatch(&mut state)?;
        }

        buffer.destroy();
        pool.destroy();
        frame.destroy();

        if state.failed {
            bail!("wlr-screencopy copy failed");
        }

        shm_file.seek(SeekFrom::Start(0))?;
        let mut raw = vec![0u8; total_bytes];
        shm_file.read_exact(&mut raw)?;

        let img = decode_shm_to_rgb(&raw, info.width, info.height, info.stride, info.format, state.y_invert)?;
        debug!(
            app_id = %window.app_id,
            width = img.width(),
            height = img.height(),
            "Captured active window ROI via wlr-screencopy"
        );
        Ok(img)
    }
}

#[derive(Clone, Copy)]
struct ShmBufferInfo {
    format: wl_shm::Format,
    width: u32,
    height: u32,
    stride: u32,
}

#[derive(Default)]
struct ScreencopyState {
    manager: Option<zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1>,
    shm: Option<wl_shm::WlShm>,
    outputs: Vec<wl_output::WlOutput>,
    buffer_info: Option<ShmBufferInfo>,
    ready: bool,
    failed: bool,
    y_invert: bool,
}

impl Dispatch<wl_registry::WlRegistry, ()> for ScreencopyState {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &WlConnection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "zwlr_screencopy_manager_v1" => {
                    let mgr = registry
                        .bind::<zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1, _, _>(
                            name,
                            version.min(3),
                            qh,
                            (),
                        );
                    state.manager = Some(mgr);
                }
                "wl_shm" => {
                    let shm = registry.bind::<wl_shm::WlShm, _, _>(name, version.min(1), qh, ());
                    state.shm = Some(shm);
                }
                "wl_output" => {
                    let out =
                        registry.bind::<wl_output::WlOutput, _, _>(name, version.min(3), qh, ());
                    state.outputs.push(out);
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_shm::WlShm, ()> for ScreencopyState {
    fn event(
        _: &mut Self,
        _: &wl_shm::WlShm,
        _: wl_shm::Event,
        _: &(),
        _: &WlConnection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_shm_pool::WlShmPool, ()> for ScreencopyState {
    fn event(
        _: &mut Self,
        _: &wl_shm_pool::WlShmPool,
        _: wl_shm_pool::Event,
        _: &(),
        _: &WlConnection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_buffer::WlBuffer, ()> for ScreencopyState {
    fn event(
        _: &mut Self,
        _: &wl_buffer::WlBuffer,
        _: wl_buffer::Event,
        _: &(),
        _: &WlConnection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<wl_output::WlOutput, ()> for ScreencopyState {
    fn event(
        _: &mut Self,
        _: &wl_output::WlOutput,
        _: wl_output::Event,
        _: &(),
        _: &WlConnection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1, ()> for ScreencopyState {
    fn event(
        _: &mut Self,
        _: &zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1,
        _: zwlr_screencopy_manager_v1::Event,
        _: &(),
        _: &WlConnection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1, ()> for ScreencopyState {
    fn event(
        state: &mut Self,
        _: &zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1,
        event: zwlr_screencopy_frame_v1::Event,
        _: &(),
        _: &WlConnection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_screencopy_frame_v1::Event::Buffer {
                format,
                width,
                height,
                stride,
            } => {
                if let WEnum::Value(fmt) = format {
                    if state.buffer_info.is_none() {
                        state.buffer_info = Some(ShmBufferInfo {
                            format: fmt,
                            width,
                            height,
                            stride,
                        });
                    }
                }
            }
            zwlr_screencopy_frame_v1::Event::Flags { flags } => {
                if let WEnum::Value(f) = flags {
                    state.y_invert =
                        f.contains(zwlr_screencopy_frame_v1::Flags::YInvert);
                }
            }
            zwlr_screencopy_frame_v1::Event::Ready { .. } => {
                state.ready = true;
            }
            zwlr_screencopy_frame_v1::Event::Failed => {
                state.failed = true;
            }
            _ => {}
        }
    }
}

fn decode_shm_to_rgb(
    raw: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    format: wl_shm::Format,
    y_invert: bool,
) -> Result<RgbImage> {
    let mut img = RgbImage::new(width, height);
    let stride = stride as usize;
    let w = width as usize;
    let h = height as usize;

    for y in 0..h {
        let src_y = if y_invert { h - 1 - y } else { y };
        let row = &raw[src_y * stride..];
        for x in 0..w {
            let px = match format {
                wl_shm::Format::Argb8888 | wl_shm::Format::Xrgb8888 => {
                    // Little-endian BGRA / BGRX in memory
                    let o = x * 4;
                    Rgb([row[o + 2], row[o + 1], row[o]])
                }
                wl_shm::Format::Abgr8888 | wl_shm::Format::Xbgr8888 => {
                    // Little-endian RGBA / RGBX in memory
                    let o = x * 4;
                    Rgb([row[o], row[o + 1], row[o + 2]])
                }
                wl_shm::Format::Bgr888 => {
                    let o = x * 3;
                    Rgb([row[o + 2], row[o + 1], row[o]])
                }
                wl_shm::Format::Rgb888 => {
                    let o = x * 3;
                    Rgb([row[o], row[o + 1], row[o + 2]])
                }
                other => {
                    warn!(?other, "Unsupported wl_shm pixel format; assuming Xrgb8888");
                    let o = x * 4;
                    Rgb([row[o + 2], row[o + 1], row[o]])
                }
            };
            img.put_pixel(x as u32, y as u32, px);
        }
    }
    Ok(img)
}

/// Safely crops `top_px` pixels off the top of a window capture (e.g. browser tab + address bars),
/// preserving the original image if cropping would leave less than 120px of height.
pub fn crop_top_bar(img: RgbImage, top_px: u32) -> RgbImage {
    if top_px == 0 || img.height() <= top_px.saturating_add(120) {
        return img;
    }
    let new_h = img.height() - top_px;
    imageops::crop_imm(&img, 0, top_px, img.width(), new_h).to_image()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_top_bar_trims_browser_chrome_safely() {
        let big = RgbImage::new(1920, 1080);
        let cropped = crop_top_bar(big, 92);
        assert_eq!(cropped.width(), 1920);
        assert_eq!(cropped.height(), 988);

        // Small dialog window should not be over-cropped
        let small = RgbImage::new(400, 180);
        let kept = crop_top_bar(small, 92);
        assert_eq!(kept.height(), 180);
    }
}
