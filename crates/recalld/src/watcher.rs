use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use recall_core::{WindowGeometry, WindowInfo};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompositorKind {
    KdePlasma,
    Hyprland,
    Sway,
}

impl CompositorKind {
    pub fn detect(configured: &str) -> Result<Self> {
        match configured.trim().to_lowercase().as_str() {
            "kde" | "kwin" | "plasma" => return Ok(Self::KdePlasma),
            "hyprland" => return Ok(Self::Hyprland),
            "sway" => return Ok(Self::Sway),
            "auto" | "" => {}
            other => bail!("Unknown compositor '{other}'; expected auto|kde|hyprland|sway"),
        }

        if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
            return Ok(Self::Hyprland);
        }
        if std::env::var_os("SWAYSOCK").is_some() {
            return Ok(Self::Sway);
        }
        let desktop = std::env::var("XDG_CURRENT_DESKTOP")
            .unwrap_or_default()
            .to_lowercase();
        if desktop.contains("kde") || desktop.contains("plasma") {
            return Ok(Self::KdePlasma);
        }

        bail!(
            "Could not auto-detect supported Wayland compositor (set watcher.compositor to kde, hyprland, or sway)"
        )
    }
}

/// Spawns the compositor-specific, zero-polling active window event watcher.
pub async fn run_watcher(kind: CompositorKind, tx: mpsc::Sender<WindowInfo>) -> Result<()> {
    info!(?kind, "Starting event-driven active window watcher");
    match kind {
        CompositorKind::Hyprland => run_hyprland_watcher(tx).await,
        CompositorKind::Sway => run_sway_watcher(tx).await,
        CompositorKind::KdePlasma => run_kwin_watcher(tx).await,
    }
}

// ---------------------------------------------------------------------------
// Hyprland IPC Watcher (.socket2.sock event stream + .socket.sock j/activewindow)
// ---------------------------------------------------------------------------

async fn run_hyprland_watcher(tx: mpsc::Sender<WindowInfo>) -> Result<()> {
    let sig = std::env::var("HYPRLAND_INSTANCE_SIGNATURE")
        .context("HYPRLAND_INSTANCE_SIGNATURE not set")?;
    let runtime_dir = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into());

    let base = PathBuf::from(&runtime_dir).join("hypr").join(&sig);
    let event_sock = base.join(".socket2.sock");
    let cmd_sock = base.join(".socket.sock");

    // Emit current active window once at startup
    if let Ok(win) = query_hyprland_active_window(&cmd_sock).await {
        let _ = tx.send(win).await;
    }

    let stream = UnixStream::connect(&event_sock)
        .await
        .with_context(|| format!("Failed to connect Hyprland event socket {}", event_sock.display()))?;
    let mut reader = BufReader::new(stream);
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            bail!("Hyprland event socket closed");
        }
        let trimmed = line.trim();
        if trimmed.starts_with("activewindow>>") || trimmed.starts_with("windowtitle>>") {
            match query_hyprland_active_window(&cmd_sock).await {
                Ok(win) => {
                    if tx.send(win).await.is_err() {
                        break;
                    }
                }
                Err(e) => debug!(error = %e, "Failed to query Hyprland active window"),
            }
        }
    }
    Ok(())
}

async fn query_hyprland_active_window(cmd_sock: &PathBuf) -> Result<WindowInfo> {
    let mut stream = UnixStream::connect(cmd_sock).await?;
    stream.write_all(b"j/activewindow").await?;
    let mut buf = String::new();
    stream.read_to_string(&mut buf).await?;

    let v: Value = serde_json::from_str(&buf).context("Invalid JSON from Hyprland activewindow")?;
    let app_id = v["class"]
        .as_str()
        .or_else(|| v["initialClass"].as_str())
        .unwrap_or("")
        .to_string();
    let title = v["title"].as_str().unwrap_or("").to_string();
    let window_id = v["address"].as_str().map(String::from);

    let geometry = match (
        v["at"][0].as_i64(),
        v["at"][1].as_i64(),
        v["size"][0].as_u64(),
        v["size"][1].as_u64(),
    ) {
        (Some(x), Some(y), Some(w), Some(h)) if w > 0 && h > 0 => Some(WindowGeometry {
            x: x as i32,
            y: y as i32,
            width: w as u32,
            height: h as u32,
        }),
        _ => None,
    };

    Ok(WindowInfo {
        app_id,
        title,
        geometry,
        window_id,
    })
}

// ---------------------------------------------------------------------------
// Sway i3-IPC Watcher (native binary socket protocol, zero external deps)
// ---------------------------------------------------------------------------

const I3_IPC_MAGIC: &[u8; 6] = b"i3-ipc";
const I3_SUBSCRIBE: u32 = 2;
const I3_EVENT_WINDOW: u32 = 0x8000_0003;

async fn run_sway_watcher(tx: mpsc::Sender<WindowInfo>) -> Result<()> {
    let sock_path = std::env::var("SWAYSOCK").context("SWAYSOCK environment variable not set")?;
    let mut stream = UnixStream::connect(&sock_path)
        .await
        .with_context(|| format!("Failed to connect Sway IPC socket {sock_path}"))?;

    // Subscribe to window events
    let payload = br#"["window"]"#;
    let mut req = Vec::with_capacity(14 + payload.len());
    req.extend_from_slice(I3_IPC_MAGIC);
    req.extend_from_slice(&(payload.len() as u32).to_ne_bytes());
    req.extend_from_slice(&I3_SUBSCRIBE.to_ne_bytes());
    req.extend_from_slice(payload);
    stream.write_all(&req).await?;

    // Read subscription acknowledgement
    let (_msg_type, _ack) = read_i3_packet(&mut stream).await?;

    loop {
        let (msg_type, body) = read_i3_packet(&mut stream).await?;
        if msg_type != I3_EVENT_WINDOW {
            continue;
        }
        let v: Value = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                debug!(error = %e, "Malformed Sway window event JSON");
                continue;
            }
        };
        let change = v["change"].as_str().unwrap_or("");
        if change != "focus" && change != "title" {
            continue;
        }
        let container = &v["container"];
        let app_id = container["app_id"]
            .as_str()
            .or_else(|| container["window_properties"]["class"].as_str())
            .unwrap_or("")
            .to_string();
        let title = container["name"].as_str().unwrap_or("").to_string();
        let window_id = container["id"].as_i64().map(|id| id.to_string());

        let rect = &container["rect"];
        let geometry = match (
            rect["x"].as_i64(),
            rect["y"].as_i64(),
            rect["width"].as_u64(),
            rect["height"].as_u64(),
        ) {
            (Some(x), Some(y), Some(w), Some(h)) if w > 0 && h > 0 => Some(WindowGeometry {
                x: x as i32,
                y: y as i32,
                width: w as u32,
                height: h as u32,
            }),
            _ => None,
        };

        if tx
            .send(WindowInfo {
                app_id,
                title,
                geometry,
                window_id,
            })
            .await
            .is_err()
        {
            break;
        }
    }

    Ok(())
}

async fn read_i3_packet(stream: &mut UnixStream) -> Result<(u32, Vec<u8>)> {
    let mut header = [0u8; 14];
    stream.read_exact(&mut header).await?;
    if &header[..6] != I3_IPC_MAGIC {
        bail!("Invalid Sway i3-ipc header magic");
    }
    let len = u32::from_ne_bytes(header[6..10].try_into().unwrap()) as usize;
    let msg_type = u32::from_ne_bytes(header[10..14].try_into().unwrap());
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body).await?;
    Ok((msg_type, body))
}

// ---------------------------------------------------------------------------
// KDE Plasma 6 (KWin) Event-Driven Watcher via ephemeral KWin Script + D-Bus
// ---------------------------------------------------------------------------

const KWIN_DBUS_NAME: &str = "io.npu_screen_recall.Daemon";
const KWIN_DBUS_PATH: &str = "/WindowEvents";
const KWIN_SCRIPT_PLUGIN: &str = "npu_screen_recall_watcher";

struct KwinWindowReceiver {
    tx: mpsc::Sender<WindowInfo>,
}

#[derive(serde::Deserialize)]
struct KwinPayload {
    app_id: String,
    title: String,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    window_id: String,
}

#[zbus::interface(name = "io.npu_screen_recall.WindowEvents")]
impl KwinWindowReceiver {
    async fn active_window_changed(&self, payload: String) {
        let parsed: KwinPayload = match serde_json::from_str(&payload) {
            Ok(p) => p,
            Err(e) => {
                warn!(error = %e, payload, "Failed to parse KWin window event JSON");
                return;
            }
        };
        let geometry = if parsed.width > 0 && parsed.height > 0 {
            Some(WindowGeometry {
                x: parsed.x,
                y: parsed.y,
                width: parsed.width,
                height: parsed.height,
            })
        } else {
            None
        };
        debug!(
            app_id = %parsed.app_id,
            title = %parsed.title,
            ?geometry,
            "Received KWin active window event"
        );
        let info = WindowInfo {
            app_id: parsed.app_id,
            title: parsed.title,
            geometry,
            window_id: if parsed.window_id.is_empty() {
                None
            } else {
                Some(parsed.window_id)
            },
        };
        let _ = self.tx.send(info).await;
    }
}

/// KWin 6 JavaScript snippet: connects directly to `workspace.windowActivated` and
/// active window `captionChanged` signals, pushing a single JSON string via `callDBus`
/// (avoids QtDBus/QJSEngine numeric signature mismatches) — zero polling!
const KWIN_SCRIPT_JS: &str = r#"
var currentWin = null;
var captionHandler = null;

function emitWindow(w) {
    if (!w) return;
    var g = w.frameGeometry || { x: 0, y: 0, width: 0, height: 0 };
    var payload = JSON.stringify({
        app_id: String(w.desktopFileName || w.resourceClass || w.resourceName || ""),
        title: String(w.caption || ""),
        x: Math.round(g.x || 0),
        y: Math.round(g.y || 0),
        width: Math.max(0, Math.round(g.width || 0)),
        height: Math.max(0, Math.round(g.height || 0)),
        window_id: String(w.internalId || "")
    });
    callDBus(
        "io.npu_screen_recall.Daemon",
        "/WindowEvents",
        "io.npu_screen_recall.WindowEvents",
        "ActiveWindowChanged",
        payload
    );
}

function attachWindow(w) {
    if (currentWin && captionHandler) {
        try { currentWin.captionChanged.disconnect(captionHandler); } catch (e) {}
    }
    currentWin = w;
    if (!w) return;
    emitWindow(w);
    captionHandler = function() {
        if (workspace.activeWindow === w) {
            emitWindow(w);
        }
    };
    try { w.captionChanged.connect(captionHandler); } catch (e) {}
}

workspace.windowActivated.connect(attachWindow);
if (workspace.activeWindow) {
    attachWindow(workspace.activeWindow);
}
"#;

async fn run_kwin_watcher(tx: mpsc::Sender<WindowInfo>) -> Result<()> {
    let receiver = KwinWindowReceiver { tx };
    let conn = zbus::connection::Builder::session()?
        .name(KWIN_DBUS_NAME)?
        .serve_at(KWIN_DBUS_PATH, receiver)?
        .build()
        .await
        .context("Failed to register D-Bus service for KWin active window events")?;

    let script_path = std::env::temp_dir().join(format!(
        "npu-screen-recall-kwin-{}.js",
        std::process::id()
    ));
    std::fs::write(&script_path, KWIN_SCRIPT_JS)
        .with_context(|| format!("Failed to write ephemeral KWin script to {}", script_path.display()))?;

    let scripting = zbus::Proxy::new(
        &conn,
        "org.kde.KWin",
        "/Scripting",
        "org.kde.kwin.Scripting",
    )
    .await?;

    // Clean up any stale instance with the same plugin name
    let _ = scripting
        .call::<_, _, bool>("unloadScript", &(KWIN_SCRIPT_PLUGIN,))
        .await;

    let script_id: i32 = scripting
        .call(
            "loadScript",
            &(script_path.to_string_lossy().as_ref(), KWIN_SCRIPT_PLUGIN),
        )
        .await
        .context("Failed to load KWin event watcher script via org.kde.kwin.Scripting")?;

    if script_id < 0 {
        let _ = std::fs::remove_file(&script_path);
        bail!("KWin rejected watcher script (returned id {script_id})");
    }

    // Start the loaded script (KWin 6 uses /Scripting/Script{id})
    let script_obj = format!("/Scripting/Script{script_id}");
    if let Ok(script_proxy) = zbus::Proxy::new(
        &conn,
        "org.kde.KWin",
        script_obj.as_str(),
        "org.kde.kwin.Script",
    )
    .await
    {
        let _: Result<(), _> = script_proxy.call("run", &()).await;
    }
    let _: Result<(), _> = scripting.call("start", &()).await;

    info!(script_id, "KDE Plasma (KWin) event-driven window watcher active");

    // Keep the D-Bus service alive until task cancellation, then cleanly unload script
    std::future::pending::<()>().await;

    // Unreachable normally, but kept for clarity on cancellation cleanup:
    warn!("KWin watcher exited unexpectedly");
    Ok(())
}

/// Unloads the ephemeral KWin watcher script on clean daemon shutdown.
pub async fn cleanup_kwin_watcher() {
    if let Ok(conn) = zbus::Connection::session().await {
        if let Ok(scripting) = zbus::Proxy::new(
            &conn,
            "org.kde.KWin",
            "/Scripting",
            "org.kde.kwin.Scripting",
        )
        .await
        {
            let _ = scripting
                .call::<_, _, bool>("unloadScript", &(KWIN_SCRIPT_PLUGIN,))
                .await;
        }
    }
    let script_path = std::env::temp_dir().join(format!(
        "npu-screen-recall-kwin-{}.js",
        std::process::id()
    ));
    let _ = std::fs::remove_file(script_path);
}
