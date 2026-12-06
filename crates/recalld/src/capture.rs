use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom};
use std::os::fd::AsFd;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use image::{Rgb, RgbImage, imageops};
use recall_core::WindowInfo;
use tracing::{debug, info, warn};
use wayland_client::protocol::{wl_buffer, wl_output, wl_registry, wl_shm, wl_shm_pool};
use wayland_client::{Connection as WlConnection, Dispatch, QueueHandle, WEnum};
use wayland_protocols_wlr::screencopy::v1::client::{
    zwlr_screencopy_frame_v1, zwlr_screencopy_manager_v1,
};
use zbus::zvariant::{Fd, OwnedValue, Value};

use crate::watcher::CompositorKind;

/// Pluggable active-window ROI screenshot backend.
pub trait ScreenCapturer: Send + Sync {
    fn name(&self) -> &'static str;
    fn capture_active_window(&self, window: &WindowInfo) -> Result<RgbImage>;
}

pub fn build_capturer(backend: &str, compositor: CompositorKind) -> Result<Box<dyn ScreenCapturer>> {
    match backend.trim().to_lowercase().as_str() {
        "wlr-screencopy" => Ok(Box::new(WlrScreencopyCapturer)),
        "kwin-dbus" => {
            info!("Selected native KDE KWin ScreenShot2 D-Bus capture backend");
            Ok(Box::new(KdeKwinDbusCapturer::new()))
        }
        "spectacle" => {
            info!("Selected KDE Spectacle fallback capture backend");
            Ok(Box::new(KdeSpectacleCapturer))
        }
        "auto" | "" => match compositor {
            CompositorKind::Hyprland | CompositorKind::Sway => {
                info!("Selected wlr-screencopy ROI capture backend");
                Ok(Box::new(WlrScreencopyCapturer))
            }
            CompositorKind::KdePlasma => {
                info!("Selected native KDE KWin ScreenShot2 D-Bus capture backend (with Spectacle fallback)");
                Ok(Box::new(KdeAutoCapturer::new()))
            }
        },
        other => bail!(
            "Unknown capture backend '{other}'; expected auto|wlr-screencopy|kwin-dbus|spectacle"
        ),
    }
}

// ---------------------------------------------------------------------------
// KDE Plasma Native `org.kde.KWin.ScreenShot2` Zero-Disk Pipe Capturer
// ---------------------------------------------------------------------------

const KWIN_BUS_NAME: &str = "org.kde.KWin";
const KWIN_SCREENSHOT2_PATH: &str = "/org/kde/KWin/ScreenShot2";
const KWIN_SCREENSHOT2_IFACE: &str = "org.kde.KWin.ScreenShot2";
const MAX_CAPTURE_BYTES: usize = 128 * 1024 * 1024; // 128 MiB safety cap

/// Native KDE Plasma 6 active-window capturer using `org.kde.KWin.ScreenShot2.CaptureActiveWindow`.
/// Streams raw pixels over an anonymous UNIX pipe directly into memory (~15–25 ms, zero
/// subprocesses, zero temp files, zero PNG encode/decode overhead, zero portal popups).
pub struct KdeKwinDbusCapturer {
    conn: Mutex<Option<zbus::Connection>>,
}

impl KdeKwinDbusCapturer {
    pub fn new() -> Self {
        Self {
            conn: Mutex::new(None),
        }
    }

    fn get_or_connect(
        &self,
        rt: &tokio::runtime::Handle,
        cache_connection: bool,
    ) -> Result<zbus::Connection> {
        if cache_connection
            && let Some(existing) = self.conn.lock().unwrap().clone()
        {
            return Ok(existing);
        }
        let fresh = rt
            .block_on(zbus::Connection::session())
            .context("Failed to connect to D-Bus session bus for KWin ScreenShot2")?;
        if cache_connection {
            *self.conn.lock().unwrap() = Some(fresh.clone());
        }
        Ok(fresh)
    }

    fn reset_connection(&self) {
        *self.conn.lock().unwrap() = None;
    }

    fn capture_with_handle(
        &self,
        rt: &tokio::runtime::Handle,
        cache_connection: bool,
        window: &WindowInfo,
    ) -> Result<RgbImage> {
        let t0 = Instant::now();
        let conn = self.get_or_connect(rt, cache_connection)?;

        let (mut pipe_rx, pipe_tx) =
            std::io::pipe().context("Failed to create UNIX pipe for KWin ScreenShot2")?;

        // Drain the read end concurrently on a dedicated OS thread so KWin can write multi-megabyte
        // raw frames without ever blocking on the 64 KiB Linux pipe buffer.
        let reader_handle = std::thread::spawn(move || -> std::io::Result<Vec<u8>> {
            let mut buf = Vec::with_capacity(4 * 1024 * 1024);
            let mut chunk = [0u8; 65_536];
            loop {
                let n = pipe_rx.read(&mut chunk)?;
                if n == 0 {
                    break;
                }
                if buf.len() + n > MAX_CAPTURE_BYTES {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "KWin ScreenShot2 stream exceeded safety limit",
                    ));
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            Ok(buf)
        });

        let mut options: HashMap<&str, Value<'_>> = HashMap::with_capacity(4);
        options.insert("include-decoration", Value::Bool(false));
        options.insert("include-cursor", Value::Bool(false));
        options.insert("include-shadow", Value::Bool(false));
        options.insert("native-resolution", Value::Bool(true));

        let call_res = rt.block_on(tokio::time::timeout(
            Duration::from_secs(5),
            conn.call_method(
                Some(KWIN_BUS_NAME),
                KWIN_SCREENSHOT2_PATH,
                Some(KWIN_SCREENSHOT2_IFACE),
                "CaptureActiveWindow",
                &(options, Fd::from(&pipe_tx)),
            ),
        ));

        // Close our copy of the write end immediately so the reader thread sees EOF once KWin
        // finishes writing (or immediately if the D-Bus call failed).
        drop(pipe_tx);

        let reply = match call_res {
            Ok(Ok(r)) => r,
            Ok(Err(err)) => {
                let _ = reader_handle.join();
                if matches!(err, zbus::Error::InputOutput(_) | zbus::Error::Failure(_)) {
                    self.reset_connection();
                }
                return Err(err).context("KWin ScreenShot2.CaptureActiveWindow D-Bus call failed");
            }
            Err(_) => {
                let _ = reader_handle.join();
                self.reset_connection();
                bail!("KWin ScreenShot2.CaptureActiveWindow timed out after 5s");
            }
        };

        let raw = reader_handle
            .join()
            .map_err(|_| anyhow::anyhow!("KWin ScreenShot2 pipe reader thread panicked"))?
            .context("Failed reading raw pixel stream from KWin ScreenShot2 pipe")?;

        let meta: HashMap<String, OwnedValue> = reply
            .body()
            .deserialize()
            .context("Failed to deserialize KWin ScreenShot2 metadata dictionary")?;

        // Atomic Alt+Tab race guard: verify KWin captured the exact window we intended.
        if let (Some(expected_id), Some(actual_id)) = (
            window.window_id.as_deref(),
            extract_str(&meta, "windowId"),
        ) && !window_ids_match(expected_id, actual_id)
        {
            bail!(
                "Active window changed before KWin ScreenShot2 capture (expected={expected_id}, actual={actual_id})"
            );
        }

        if let Some(kind) = extract_str(&meta, "type")
            && kind != "raw"
        {
            bail!("Unsupported KWin ScreenShot2 image type '{kind}' (expected 'raw')");
        }

        let width = extract_u32(&meta, "width")
            .context("Missing or invalid 'width' in KWin ScreenShot2 metadata")?;
        let height = extract_u32(&meta, "height")
            .context("Missing or invalid 'height' in KWin ScreenShot2 metadata")?;
        let stride = extract_u32(&meta, "stride")
            .context("Missing or invalid 'stride' in KWin ScreenShot2 metadata")?;
        let format = extract_u32(&meta, "format")
            .context("Missing or invalid 'format' in KWin ScreenShot2 metadata")?;

        let img = decode_qimage_to_rgb(&raw, width, height, stride, format)?;
        debug!(
            app_id = %window.app_id,
            width = img.width(),
            height = img.height(),
            format,
            elapsed_ms = t0.elapsed().as_millis(),
            "Captured active window ROI via native KWin ScreenShot2 D-Bus pipe"
        );
        Ok(img)
    }
}

impl ScreenCapturer for KdeKwinDbusCapturer {
    fn name(&self) -> &'static str {
        "kde-kwin-screenshot2"
    }

    fn capture_active_window(&self, window: &WindowInfo) -> Result<RgbImage> {
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            self.capture_with_handle(&rt, true, window)
        } else {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .context("Failed to create fallback Tokio runtime for KWin ScreenShot2")?;
            self.capture_with_handle(rt.handle(), false, window)
        }
    }
}

/// Primary KDE capturer: uses native `org.kde.KWin.ScreenShot2` D-Bus pipe and automatically falls
/// back to `spectacle` only if KWin denies authorization or lacks the ScreenShot2 interface.
pub struct KdeAutoCapturer {
    dbus: KdeKwinDbusCapturer,
    spectacle: KdeSpectacleCapturer,
    use_fallback: AtomicBool,
}

impl KdeAutoCapturer {
    pub fn new() -> Self {
        Self {
            dbus: KdeKwinDbusCapturer::new(),
            spectacle: KdeSpectacleCapturer,
            use_fallback: AtomicBool::new(false),
        }
    }
}

impl ScreenCapturer for KdeAutoCapturer {
    fn name(&self) -> &'static str {
        if self.use_fallback.load(Ordering::Relaxed) {
            self.spectacle.name()
        } else {
            self.dbus.name()
        }
    }

    fn capture_active_window(&self, window: &WindowInfo) -> Result<RgbImage> {
        if self.use_fallback.load(Ordering::Relaxed) {
            return self.spectacle.capture_active_window(window);
        }

        match self.dbus.capture_active_window(window) {
            Ok(img) => Ok(img),
            Err(err) if is_permanent_dbus_fallback_error(&err) => {
                warn!(
                    error = %err,
                    "KWin ScreenShot2 D-Bus unavailable or denied; falling back to KDE spectacle"
                );
                self.use_fallback.store(true, Ordering::Relaxed);
                self.spectacle.capture_active_window(window)
            }
            Err(err) => Err(err),
        }
    }
}

fn is_permanent_dbus_fallback_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_lowercase();
    msg.contains("accessdenied")
        || msg.contains("not authorized")
        || msg.contains("notauthorized")
        || msg.contains("serviceunknown")
        || msg.contains("unknownmethod")
        || msg.contains("unknownobject")
        || msg.contains("unknowninterface")
        || msg.contains("unsupported kwin screenshot2")
        || msg.contains("unsupported qimage::format")
}

fn window_ids_match(a: &str, b: &str) -> bool {
    let norm = |s: &str| {
        s.trim()
            .trim_start_matches('{')
            .trim_end_matches('}')
            .to_ascii_lowercase()
    };
    let na = norm(a);
    let nb = norm(b);
    !na.is_empty() && !nb.is_empty() && na == nb
}

fn extract_str<'a>(meta: &'a HashMap<String, OwnedValue>, key: &str) -> Option<&'a str> {
    let val = meta.get(key)?;
    match &**val {
        Value::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

fn extract_u32(meta: &HashMap<String, OwnedValue>, key: &str) -> Option<u32> {
    let val = meta.get(key)?;
    match &**val {
        Value::U32(n) => Some(*n),
        Value::I32(n) if *n >= 0 => Some(*n as u32),
        Value::U64(n) => u32::try_from(*n).ok(),
        Value::I64(n) if *n >= 0 => u32::try_from(*n).ok(),
        Value::U16(n) => Some(*n as u32),
        Value::U8(n) => Some(*n as u32),
        _ => None,
    }
}

/// Decodes raw pixels produced by Qt6 `QImage` (`org.kde.KWin.ScreenShot2`) into an `RgbImage`.
///
/// Format numbers follow Qt6 `QImage::Format` (`<QtGui/qimage.h>`):
/// - `4`  = `Format_RGB32` (little-endian `B, G, R, X`)
/// - `5`  = `Format_ARGB32` (little-endian `B, G, R, A`)
/// - `6`  = `Format_ARGB32_Premultiplied` (little-endian `B, G, R, A`)
/// - `13` = `Format_RGB888` (`R, G, B`)
/// - `16` = `Format_RGBX8888` (`R, G, B, X`)
/// - `17` = `Format_RGBA8888` (`R, G, B, A`)
/// - `18` = `Format_RGBA8888_Premultiplied` (`R, G, B, A`)
/// - `19` = `Format_BGR30`, `20` = `Format_A2BGR30_Premultiplied` (10-bit packed LE: R[0..10], G[10..20], B[20..30])
/// - `21` = `Format_RGB30`, `22` = `Format_A2RGB30_Premultiplied` (10-bit packed LE: B[0..10], G[10..20], R[20..30])
/// - `29` = `Format_BGR888` (`B, G, R`)
fn decode_qimage_to_rgb(
    raw: &[u8],
    width: u32,
    height: u32,
    stride: u32,
    format: u32,
) -> Result<RgbImage> {
    if width == 0 || height == 0 {
        bail!("KWin ScreenShot2 returned empty image ({width}x{height})");
    }

    let bpp: usize = match format {
        4..=6 | 16..=22 => 4,
        13 | 29 => 3,
        other => bail!("Unsupported QImage::Format {other} from KWin ScreenShot2"),
    };

    let w = width as usize;
    let h = height as usize;
    let stride = stride as usize;
    let min_row_bytes = w.checked_mul(bpp).context("Row byte size overflow")?;
    if stride < min_row_bytes {
        bail!("Invalid KWin ScreenShot2 stride {stride} < {min_row_bytes}");
    }
    let required = stride.checked_mul(h).context("Image byte size overflow")?;
    if raw.len() < required {
        bail!(
            "Truncated KWin ScreenShot2 pixel buffer: got {} bytes, expected at least {}",
            raw.len(),
            required
        );
    }

    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        let src_row = &raw[y * stride..y * stride + min_row_bytes];
        let dst_row = &mut out[y * w * 3..(y + 1) * w * 3];

        match format {
            // Little-endian 0xAARRGGBB -> memory order B, G, R, A/X
            4..=6 => {
                let (src_px, _) = src_row.as_chunks::<4>();
                let (dst_px, _) = dst_row.as_chunks_mut::<3>();
                for (src, dst) in src_px.iter().zip(dst_px.iter_mut()) {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                }
            }
            // Memory order R, G, B, A/X
            16..=18 => {
                let (src_px, _) = src_row.as_chunks::<4>();
                let (dst_px, _) = dst_row.as_chunks_mut::<3>();
                for (src, dst) in src_px.iter().zip(dst_px.iter_mut()) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                }
            }
            // Memory order R, G, B
            13 => {
                dst_row.copy_from_slice(src_row);
            }
            // Memory order B, G, R
            29 => {
                let (src_px, _) = src_row.as_chunks::<3>();
                let (dst_px, _) = dst_row.as_chunks_mut::<3>();
                for (src, dst) in src_px.iter().zip(dst_px.iter_mut()) {
                    dst[0] = src[2];
                    dst[1] = src[1];
                    dst[2] = src[0];
                }
            }
            // 10-bit packed A2BGR30 (LE u32: bits 0..10 = R, 10..20 = G, 20..30 = B)
            19 | 20 => {
                let (src_px, _) = src_row.as_chunks::<4>();
                let (dst_px, _) = dst_row.as_chunks_mut::<3>();
                for (src, dst) in src_px.iter().zip(dst_px.iter_mut()) {
                    let px = u32::from_le_bytes(*src);
                    dst[0] = ((px & 0x3FF) >> 2) as u8;
                    dst[1] = (((px >> 10) & 0x3FF) >> 2) as u8;
                    dst[2] = (((px >> 20) & 0x3FF) >> 2) as u8;
                }
            }
            // 10-bit packed A2RGB30 (LE u32: bits 0..10 = B, 10..20 = G, 20..30 = R)
            21 | 22 => {
                let (src_px, _) = src_row.as_chunks::<4>();
                let (dst_px, _) = dst_row.as_chunks_mut::<3>();
                for (src, dst) in src_px.iter().zip(dst_px.iter_mut()) {
                    let px = u32::from_le_bytes(*src);
                    dst[0] = (((px >> 20) & 0x3FF) >> 2) as u8;
                    dst[1] = (((px >> 10) & 0x3FF) >> 2) as u8;
                    dst[2] = ((px & 0x3FF) >> 2) as u8;
                }
            }
            _ => unreachable!(),
        }
    }

    RgbImage::from_raw(width, height, out)
        .context("Failed to construct RgbImage from decoded KWin ScreenShot2 buffer")
}

// ---------------------------------------------------------------------------
// KDE Plasma Fallback Active-Window ROI Capturer (Spectacle background)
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
                format: WEnum::Value(fmt),
                width,
                height,
                stride,
            } => {
                if state.buffer_info.is_none() {
                    state.buffer_info = Some(ShmBufferInfo {
                        format: fmt,
                        width,
                        height,
                        stride,
                    });
                }
            }
            zwlr_screencopy_frame_v1::Event::Flags {
                flags: WEnum::Value(f),
            } => {
                state.y_invert = f.contains(zwlr_screencopy_frame_v1::Flags::YInvert);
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

    #[test]
    fn decode_qimage_handles_rgba_argb_rgb_bgr_and_stride_padding() {
        // Format 18 (RGBA8888_Premultiplied) with 4-byte row padding (stride = 12 for width = 2)
        let rgba_padded = [
            10, 20, 30, 255, 40, 50, 60, 255, 0, 0, 0, 0, // row 0 + pad
            70, 80, 90, 255, 100, 110, 120, 255, 0, 0, 0, 0, // row 1 + pad
        ];
        let img = decode_qimage_to_rgb(&rgba_padded, 2, 2, 12, 18).unwrap();
        assert_eq!(*img.get_pixel(0, 0), Rgb([10, 20, 30]));
        assert_eq!(*img.get_pixel(1, 0), Rgb([40, 50, 60]));
        assert_eq!(*img.get_pixel(0, 1), Rgb([70, 80, 90]));
        assert_eq!(*img.get_pixel(1, 1), Rgb([100, 110, 120]));

        // Format 5 (ARGB32 -> little-endian B, G, R, A)
        let argb = [30, 20, 10, 255, 60, 50, 40, 255];
        let img = decode_qimage_to_rgb(&argb, 2, 1, 8, 5).unwrap();
        assert_eq!(*img.get_pixel(0, 0), Rgb([10, 20, 30]));
        assert_eq!(*img.get_pixel(1, 0), Rgb([40, 50, 60]));

        // Format 13 (RGB888) and Format 29 (BGR888)
        let rgb888 = [1, 2, 3, 4, 5, 6];
        let img_rgb = decode_qimage_to_rgb(&rgb888, 2, 1, 6, 13).unwrap();
        assert_eq!(*img_rgb.get_pixel(0, 0), Rgb([1, 2, 3]));
        let img_bgr = decode_qimage_to_rgb(&rgb888, 2, 1, 6, 29).unwrap();
        assert_eq!(*img_bgr.get_pixel(0, 0), Rgb([3, 2, 1]));
    }

    #[test]
    fn decode_qimage_handles_10bit_hdr_formats_and_rejects_truncation() {
        // Format 20 (A2BGR30): R=200<<2, G=100<<2, B=50<<2
        let bgr30_px: u32 = (200 << 2) | ((100 << 2) << 10) | ((50 << 2) << 20) | (3 << 30);
        let img = decode_qimage_to_rgb(&bgr30_px.to_le_bytes(), 1, 1, 4, 20).unwrap();
        assert_eq!(*img.get_pixel(0, 0), Rgb([200, 100, 50]));

        // Format 22 (A2RGB30): B=50<<2, G=100<<2, R=200<<2
        let rgb30_px: u32 = (50 << 2) | ((100 << 2) << 10) | ((200 << 2) << 20) | (3 << 30);
        let img = decode_qimage_to_rgb(&rgb30_px.to_le_bytes(), 1, 1, 4, 22).unwrap();
        assert_eq!(*img.get_pixel(0, 0), Rgb([200, 100, 50]));

        // Truncated buffer and unsupported format must error cleanly
        assert!(decode_qimage_to_rgb(&[0u8; 4], 2, 2, 8, 18).is_err());
        assert!(decode_qimage_to_rgb(&[0u8; 16], 2, 2, 8, 99).is_err());
    }

    #[test]
    fn window_id_matching_and_fallback_classification() {
        assert!(window_ids_match(
            "{313BDA25-5443-4F64-A02D-BFF1F17BB96E}",
            "313bda25-5443-4f64-a02d-bff1f17bb96e"
        ));
        assert!(!window_ids_match(
            "{313bda25-5443-4f64-a02d-bff1f17bb96e}",
            "{99999999-5443-4f64-a02d-bff1f17bb96e}"
        ));

        let denied = anyhow::anyhow!("org.freedesktop.DBus.Error.AccessDenied: not authorized");
        assert!(is_permanent_dbus_fallback_error(&denied));

        let race = anyhow::anyhow!("Active window changed before KWin ScreenShot2 capture");
        assert!(!is_permanent_dbus_fallback_error(&race));
    }

    #[test]
    #[ignore = "Requires live KDE Plasma 6 KWin Wayland session"]
    fn live_kde_kwin_screenshot2_capture_smoke() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let cap = std::sync::Arc::new(KdeKwinDbusCapturer::new());
        let win = WindowInfo {
            app_id: "live-smoke".into(),
            title: "smoke".into(),
            geometry: None,
            window_id: None,
        };

        let (dims1, ms1, non_zero) = rt.block_on(async {
            let cap1 = std::sync::Arc::clone(&cap);
            let win1 = win.clone();
            tokio::task::spawn_blocking(move || {
                let t0 = Instant::now();
                let img = cap1.capture_active_window(&win1).expect("first KWin capture");
                let ms = t0.elapsed().as_millis();
                let nz = img.as_raw().iter().any(|&b| b != 0);
                (img.dimensions(), ms, nz)
            })
            .await
            .unwrap()
        });

        let (dims2, ms2) = rt.block_on(async {
            let cap2 = std::sync::Arc::clone(&cap);
            let win2 = win.clone();
            tokio::task::spawn_blocking(move || {
                let t1 = Instant::now();
                let img = cap2.capture_active_window(&win2).expect("second KWin capture");
                (img.dimensions(), t1.elapsed().as_millis())
            })
            .await
            .unwrap()
        });

        assert!(dims1.0 > 0 && dims1.1 > 0);
        assert_eq!(dims1, dims2);
        assert!(non_zero, "Captured frame should not be all-zero");
        println!(
            "LIVE KWin ScreenShot2 OK: {}x{} (cold={} ms, warm={} ms)",
            dims1.0, dims1.1, ms1, ms2
        );
    }
}
