<div align="center">

# npu-screen-recall

**Event-driven Wayland screen memory, hybrid semantic search, and on-demand AMD XDNA 2 NPU RAG — 100% local, zero iGPU wakeups, zero persistent screenshots.**

[![CI](https://github.com/baho0/npu-screen-recall/actions/workflows/ci.yml/badge.svg)](https://github.com/baho0/npu-screen-recall/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/baho0/npu-screen-recall?color=7aa2f7)](https://github.com/baho0/npu-screen-recall/releases)
[![Rust](https://img.shields.io/badge/Rust-2024-orange.svg)](https://www.rust-lang.org/)
[![Wayland](https://img.shields.io/badge/Wayland-KDE%20%7C%20Hyprland%20%7C%20Sway-7dcfff.svg)](https://wayland.freedesktop.org/)
[![AMD XDNA 2](https://img.shields.io/badge/AMD%20XDNA%202-NPU-f7768e.svg)](https://www.amd.com/en/products/processors/consumer/ryzen-ai.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-9ece6a.svg)](LICENSE)

[Features](#key-features) • [Screenshots](#screenshots) • [Architecture](#architecture) • [Quick Start](#quick-start) • [TUI & CLI](#tui--cli-usage) • [Configuration](#configuration) • [Privacy](#privacy--design-principles)

<br>

<img src="assets/demo-tui.gif" alt="npu-screen-recall interactive TUI demo — live FTS5 search, NPU semantic retrieval, and on-demand Ask NPU RAG" width="900">

<sub><i>Real <code>recall</code> TUI session recorded against synthetic sample data on an AMD Ryzen AI XDNA 2 NPU (<code>embed-gemma:300m</code> + <code>qwen3.5:4b</code>).</i></sub>

</div>

---

## Why `npu-screen-recall`?

Most screen-memory tools continuously poll full-desktop screenshots, burn battery waking up your GPU, store gigabytes of raw images on disk, or send data to the cloud.

`npu-screen-recall` takes the opposite approach:

| Property | Design |
| --- | --- |
| **Idle LLM RAM** | **`0 MB`** — FastFlowLM NPU models load on-demand for `recall ask` / `recall embed` / `--semantic` and unload immediately when done |
| **GPU Wakeups** | **`0`** — Never touches Vulkan, OpenGL, ROCm, or VAAPI; runs on AMD XDNA 2 NPU (`/dev/accel/accel0`) + low-power CPU fallback |
| **Capture Strategy** | **Event-driven ROI** — Reacts to compositor focus/title events + 12 s scroll recheck; gated by 64-bit perceptual `dhash` (`~11 ms`) |
| **Disk Footprint** | **Text & vectors only** — Raw bitmaps are discarded in memory right after OCR; batched SQLite `WAL` + `FTS5` + 768-d `f32` vectors |
| **Privacy** | **100% local & offline** — Zero cloud calls, zero telemetry; skips blacklisted IDEs, terminals, password managers, and private windows |

---

## Key Features

- **Event-Driven & Power-Aware Daemon (`recalld`):** Subscribes to compositor focus/title events, `UPower` (AC/battery & percentage), `systemd-logind` / `ScreenSaver` (lock state), and Wayland `ext-idle-notify-v1`. Automatically pauses while locked, idle, or on low battery, and scales debounce timers on battery.
- **Multi-Compositor Wayland Support:** Auto-detects **KDE Plasma 6 (KWin)** via an ephemeral D-Bus script, **Hyprland** via native IPC sockets, and **Sway** via native `i3-ipc`.
- **Smart ROI Cropping & Two-Stage Deduplication:** Captures only the focused window, strips browser tab/address bars (`[capture.app_crop_top_px]`), guards against Alt+Tab races, skips static frames via 64-bit `dhash`, and extracts only newly scrolled lines via 64-bit `SimHash` + line diff (`extract_new_lines`).
- **Developer-Friendly Filtering:** Records lightweight metadata only for blacklisted apps (IDEs, terminals, password managers, VPNs, panels) and private/incognito/streaming titles. Strips embedded source code blocks from browser/document OCR via a heuristic `CodeFilter`.
- **Fast Multilingual OCR:** SIMD (`fast_image_resize`) static-shape preprocessing, OpenCV-free DBNet box extraction with reading-order line clustering, and dynamic ONNX Runtime (`ort`) running PP-OCRv4 det + PP-OCRv5 Latin rec (full diacritic & Turkish `Ç Ğ İ ı Ö Ş Ü` support), targeting AMD `VitisAIExecutionProvider` (`Target::X2`) with low-power CPU fallback.
- **Hybrid Semantic Search & Cross-Lingual NPU RAG:** Computes 768-d normalized embeddings on AMD XDNA 2 (`embed-gemma:300m`) and fuses dense cosine similarity with SQLite `FTS5` (`unicode61 remove_diacritics 2` + Turkish `ı`/`İ` folding) via Reciprocal Rank Fusion (RRF). `recall ask` infers natural-language time windows, routes to relevant window sessions, stitches multi-slide presentations chronologically, and summarizes locally with `qwen3.5:4b`.
- **Interactive TUI + Direct CLI:** Running bare `recall` opens a Tokyo-Night `ratatui` TUI with live FTS5 filtering and non-blocking background NPU workers; every subcommand (`recall ask`, `recall search`, `recall embed`, …) also works directly in the terminal for scripting and quick queries.

---

## Screenshots

### Interactive TUI (`recall`)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/tui-overview.png" alt="recall TUI overview with live FTS5 search and scrollable preview">
      <br><sub><b>Live FTS5 Search & Preview</b> — instant filtering across apps with OCR-only toggle</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/tui-ask-npu.png" alt="recall TUI Ask NPU mode answering over chronologically stitched slides">
      <br><sub><b>Ask NPU Mode</b> — stitches multi-slide sessions on XDNA 2 NPU, unloads to 0 MB idle</sub>
    </td>
  </tr>
</table>

### Direct Terminal CLI (`recall npu-status`, `search --semantic`, `ask`)

<p align="center">
  <img src="assets/cli-showcase.png" alt="recall CLI showing npu-status, hybrid semantic search, and local NPU Q&A" width="880">
</p>

---

## Architecture

```mermaid
flowchart TD
    A["Wayland / KWin / Hyprland / Sway Events<br/>+ UPower / login1 / ext-idle-notify-v1"] --> B["1. Debounce & Power Gate<br/>Pause on lock, idle, low battery; 2x debounce on battery"]
    B --> C["2. App & Title Pre-Filter<br/>Blacklisted IDE / terminal / private title -> metadata only"]
    C --> D["3. Active-Window ROI & Browser Top-Bar Crop<br/>KWin ScreenShot2 D-Bus pipe or wlr-screencopy SHM -> 64-bit dHash gate"]
    D --> E["4. Bounded Channel (Drop-Stale Backpressure)<br/>PP-OCRv4/v5 (ORT VitisAI / CPU) or FastFlowLM NPU VLM"]
    E --> F["5. Clean & Deduplicate<br/>Heuristic CodeFilter -> 64-bit SimHash + scroll line-diff"]
    F --> G[("6. Batched SQLite WAL + FTS5 + 768-d Vectors<br/>RAM BatchWriter (15 s flush) + retention pruning")]
    G --> H["recall TUI & CLI<br/>Live FTS5 · Hybrid RRF Semantic Search · On-Demand XDNA 2 RAG"]
```

### Workspace Crates

| Crate | Responsibility |
| --- | --- |
| [`crates/recall-core`](crates/recall-core) | TOML config & XDG path resolution, SQLite `WAL` + `FTS5` + vector storage (`BatchWriter`, RRF hybrid search, retention), heuristic `CodeFilter`, `dhash` & `SimHash` deduplication |
| [`crates/recall-ocr`](crates/recall-ocr) | SIMD (`fast_image_resize`) preprocessing, OpenCV-free DBNet box extraction & CTC decoder, dynamic `ort` (`VitisAIExecutionProvider` + CPU fallback), zero-dependency FastFlowLM NPU client & RAII lifecycle guard |
| [`crates/recalld`](crates/recalld) | Async Tokio daemon: KDE/Hyprland/Sway watchers, `zbus` & Wayland power/idle monitors, ROI capturers, scroll recheck loop, Alt+Tab race guard, graceful `SIGINT`/`SIGTERM` flush |
| [`crates/recall-cli`](crates/recall-cli) | Interactive `ratatui` TUI (default on bare `recall`), shared hybrid RAG pipeline, and direct CLI subcommands |

### Compositor & Hardware Support

| Component | Status | Notes |
| --- | --- | --- |
| **KDE Plasma 6 (KWin)** | Tested | Ephemeral KWin D-Bus script + native `org.kde.KWin.ScreenShot2` zero-disk pipe (`~16–25 ms`, automatic `spectacle` fallback) |
| **Hyprland** | Supported | Native `.socket2.sock` / `.socket.sock` IPC + `wlr-screencopy` zero-copy SHM |
| **Sway** | Supported | Native `i3-ipc` + `wlr-screencopy` zero-copy SHM |
| **AMD Ryzen AI (XDNA 2)** | Tested | Native FastFlowLM (`flm`) for `embed-gemma:300m`, `qwen3.5:4b`, `gemma3:1b`, VLM OCR |
| **CPU-Only Linux** | Supported | Full daemon, PP-OCRv4/v5 indexing, SQLite FTS5 search, and TUI work without an NPU |

---

## Requirements

- **OS:** Linux on Wayland (tested on Arch Linux with KDE Plasma 6.8 / KWin)
- **Toolchain:** Rust (edition 2024)
- **KDE Fallback Capture Helper (Optional):** `spectacle` (only used as an automatic fallback if `org.kde.KWin.ScreenShot2` is unavailable or restricted)
- **Optional AMD NPU Stack:** AMD Ryzen AI XDNA / XDNA 2 (`/dev/accel/accel0`), matching `xrt` + `xrt-plugin-amdxdna`, and [FastFlowLM (`flm`)](https://www.fastflowlm.com/) for semantic embeddings, `recall ask`, and `--vlm`

---

## Quick Start

### From Source (Recommended)

```bash
# 1. Clone the repository
git clone https://github.com/baho0/npu-screen-recall.git
cd npu-screen-recall

# 2. Download PP-OCRv4 det + PP-OCRv5 Latin rec models and local ONNX Runtime shared library
./scripts/download_models.sh --with-ort

# 3. Run the test suite
cargo test

# 4. Build release binaries and install to ~/.local/bin, ~/.local/share, and systemd --user
./scripts/install_user.sh

# 5. Enable and start the background daemon
systemctl --user enable --now recalld.service

# 6. Verify AMD XDNA 2 NPU, XRT, FastFlowLM models, and OCR readiness
recall npu-status
```

### Arch Linux (`PKGBUILD`)

Build and install locally with `makepkg` using the included [`packaging/aur/npu-screen-recall-git`](packaging/aur/npu-screen-recall-git) recipe:

```bash
cd packaging/aur/npu-screen-recall-git
makepkg -si

# Fetch PP-OCR models + ONNX Runtime into ~/.local/share/npu-screen-recall/models
/usr/share/npu-screen-recall/scripts/download_models.sh --with-ort --user
recall init-config
systemctl --user enable --now recalld.service
```

### Pre-Built Release Archives

Tagged releases (`v0.2.0+`) automatically publish `x86_64-unknown-linux-gnu` tarballs + `SHA256SUMS.txt` on the [GitHub Releases](https://github.com/baho0/npu-screen-recall/releases) page via [`.github/workflows/release.yml`](.github/workflows/release.yml).

> **Optional NPU models (FastFlowLM):**
> ```bash
> flm pull embed-gemma:300m   # 768-d semantic embeddings
> flm pull qwen3.5:4b         # Local on-demand RAG Q&A & VLM OCR
> ```

---

## TUI & CLI Usage

### Interactive Terminal UI (`recall`)

Run bare `recall` (or `recall tui`) to launch the interactive interface:

```bash
recall
```

| Shortcut | Action |
| --- | --- |
| *Type directly* | Live FTS5 full-text filtering in `FTS5 Search` mode |
| `Tab` | Cycle modes: **`FTS5 Search`** → **`NPU Semantic`** → **`Ask NPU`** |
| `Enter` | Execute on-demand AMD XDNA 2 NPU query in `NPU Semantic` or `Ask NPU` mode |
| `Ctrl+A` / `Ctrl+S` | Jump directly to **`Ask NPU`** or **`NPU Semantic`** mode |
| `↑` / `↓` | Navigate captured entries |
| `PgUp` / `PgDn` | Scroll OCR preview or NPU answer pane |
| `Ctrl+O` | Toggle `OCR-only` filter (hide blacklisted metadata-only captures) |
| `Ctrl+F` | Cycle application filter (`all`, `Browser`, `obsidian`, `libreoffice-impress`, …) |
| `Ctrl+L` / `Ctrl+R` | Clear input / reload database stats & recent list |
| `Esc` / `Ctrl+C` | Close NPU answer pane or exit cleanly |

### Direct Terminal CLI (No TUI)

Every subcommand runs directly in your shell without launching the TUI:

```bash
# Diacritic-insensitive full-text search (SQLite FTS5)
recall search "raft consensus"

# Compute 768-d semantic vectors for unembedded OCR captures (on-demand NPU)
recall embed

# Hybrid semantic + FTS5 search (RRF fusion, supports cross-lingual queries)
recall search "leader election split votes" --semantic --since 7d --limit 5

# Filter by app, time window, full text, or JSON output
recall search "architecture" --app obsidian --since 48h --full
recall search "invoice" --since 7d --json

# Ask a natural-language question over stitched screen sessions (on-demand NPU RAG)
recall ask "Summarize the Raft consensus slides from today"
recall ask "How does Raft avoid split votes?" --since 24h --show-context
recall ask "What did I read yesterday?" --model gemma3:1b

# Inspect history, database stats (including vector coverage), and retention cleanup
recall recent --limit 20
recall stats
recall prune --older-than 30d

# Hardware diagnostics & standalone OCR benchmarking
recall npu-status
recall ocr-test screenshot.png --filter-code
recall ocr-test screenshot.png --vlm
```

---

## Configuration

User settings live at `~/.config/npu-screen-recall/config.toml` (generated automatically on first install from [`config.example.toml`](config.example.toml)).

| Section | Key Options |
| --- | --- |
| `[general]` | `db_path`, `retention_days` (`30`), `batch_flush_secs` (`15`), `batch_max_records` (`32`) |
| `[watcher]` | `compositor` (`"auto"` \| `"kde"` \| `"hyprland"` \| `"sway"`), `debounce_ms` (`2500`), `idle_timeout_secs` (`60`), `same_window_recheck_secs` (`12`) |
| `[capture]` | `backend`, `dhash_threshold` (`4`), `crop_top_px` (`0`), `[capture.app_crop_top_px]` (`brave`/`chromium`/`chrome` = `92`, `firefox`/`zen` = `88`) |
| `[power]` | `pause_on_battery` (`false`), `min_battery_percent` (`20`), `battery_debounce_multiplier` (`2.0`) |
| `[filter]` | `blacklist_apps`, `blacklist_title_keywords`, `enable_code_filter` (`true`), `simhash_threshold` (`6`) |
| `[ocr]` | `provider` (`"auto"` \| `"vitisai"` \| `"cpu"` \| `"flm-vlm"`), `cpu_threads` (`2`), static det/rec tensor shapes |
| `[flm]` | `endpoint` (`"http://127.0.0.1:52625"`), `chat_model` (`"qwen3.5:4b"`), `embed_model` (`"embed-gemma:300m"`), `on_demand` (`true`), `power_mode` (`"balanced"`) |

<details>
<summary><b>Example snippet: browser chrome cropping & on-demand NPU config</b></summary>

```toml
[capture.app_crop_top_px]
brave = 92
chromium = 92
google-chrome = 92
firefox = 88
zen = 88

[flm]
endpoint = "http://127.0.0.1:52625"
chat_model = "qwen3.5:4b"
vlm_model = "qwen3.5:4b"
embed_model = "embed-gemma:300m"
on_demand = true
power_mode = "balanced"
```

</details>

Restart the daemon after changing settings:

```bash
systemctl --user restart recalld.service
journalctl --user -u recalld.service -f
```

---

## Privacy & Design Principles

- **100% Local Execution:** Zero external network calls, zero telemetry, zero cloud inference.
- **No Persistent Screenshots:** Captured frames exist only transiently in memory/tmpfs during OCR and are discarded immediately.
- **Zero iGPU Wakeups:** Never initializes Vulkan/OpenGL/ROCm/VAAPI for OCR or language model inference.
- **Sensitive App Protection:** Password managers, terminals, IDEs, VPNs, and private/incognito windows are excluded from OCR by default.

---

## Roadmap

- [x] Event-driven multi-compositor Wayland daemon (`KDE Plasma 6`, `Hyprland`, `Sway`)
- [x] PP-OCRv4/v5 Latin OCR + heuristic `CodeFilter` + `dhash`/`SimHash` deduplication
- [x] On-demand AMD XDNA 2 NPU embeddings (`embed-gemma:300m`), hybrid RRF search, and session-stitched RAG (`qwen3.5:4b`)
- [x] Interactive Tokyo-Night `ratatui` TUI (`recall`) + direct CLI subcommands
- [x] Native KDE Plasma 6 `org.kde.KWin.ScreenShot2` zero-disk D-Bus pipe capture (eliminating `spectacle` subprocesses & temp files)
- [ ] Pluggable OpenAI-compatible local LLM backend (`ollama`, `llama.cpp`) for non-XDNA hardware
- [x] AUR `PKGBUILD` (`packaging/aur/npu-screen-recall-git`) & automated GitHub release binaries (`.github/workflows/release.yml`)

---

## License

Released under the [MIT License](LICENSE).
