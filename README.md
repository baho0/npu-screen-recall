# npu-screen-recall

[![CI](https://github.com/baho0/npu-screen-recall/actions/workflows/ci.yml/badge.svg)](https://github.com/baho0/npu-screen-recall/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-2024-orange.svg)](https://www.rust-lang.org/)
[![Wayland](https://img.shields.io/badge/Wayland-KDE%20%7C%20Hyprland%20%7C%20Sway-blue.svg)](https://wayland.freedesktop.org/)
[![AMD XDNA 2](https://img.shields.io/badge/AMD%20XDNA%202-NPU-red.svg)](https://www.amd.com/en/products/processors/consumer/ryzen-ai.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Lightweight, event-driven Wayland screen recall, OCR indexer, and on-demand AMD XDNA NPU RAG assistant — 100% local, zero iGPU wakeups, developer-friendly.**

`npu-screen-recall` runs quietly in the background (`recalld`), indexing readable text from the active window without polling or waking up your integrated GPU, and lets you search (`recall search`) or ask natural-language questions (`recall ask`) over your screen history using local SQLite FTS5 and AMD XDNA 2 NPU models via FastFlowLM.

---

## Key Features

- **Event-Driven & Power-Aware:** Listens to compositor window focus/title events, `UPower` (battery state & percentage), `systemd-logind` / `ScreenSaver` (lock state), and Wayland `ext-idle-notify-v1` (user idle). Automatically pauses when locked, idle, or on low battery, and scales debounce intervals on battery power.
- **Multi-Compositor Wayland Support:** Auto-detects **KDE Plasma 6 (KWin)** (ephemeral D-Bus KWin script + silent active-window ROI capture), **Hyprland** (native IPC sockets + `wlr-screencopy`), and **Sway** (native `i3-ipc` + `wlr-screencopy`).
- **Active-Window ROI + Two-Stage Deduplication:** Captures only the focused window region, skips unchanged frames via 64-bit perceptual `dhash` (~11 ms), and extracts only newly scrolled lines via 64-bit `SimHash` + line diff (`extract_new_lines`).
- **Developer-Friendly Filtering & Privacy:** Skips OCR entirely for blacklisted apps (IDEs, terminals, password managers, desktop panels) and private/incognito window titles — recording lightweight metadata only. Strips embedded source code blocks from browser/document OCR text via a heuristic `CodeFilter`.
- **Fast Multilingual OCR (Zero iGPU Wakeups):** Uses SIMD (`fast_image_resize`) static-shape preprocessing, OpenCV-free DBNet box extraction, and dynamic ONNX Runtime (`ort`) with PP-OCRv4 detection + PP-OCRv5 Latin recognition (full diacritic/Turkish support) targeting AMD `VitisAIExecutionProvider` (`Target::X2`) with automatic low-power CPU fallback.
- **On-Demand AMD XDNA 2 NPU Semantic Search, RAG & VLM (`0 MB` Idle LLM RAM):** `recall embed` indexes OCR captures into 768-d normalized `f32` vectors using `embed-gemma:300m` on the XDNA 2 NPU, powering cross-lingual hybrid search (`recall search --semantic`, FTS5 + cosine RRF). `recall ask` dynamically spawns a local FastFlowLM (`flm serve`) NPU session (`qwen3.5:4b` + `embed-gemma:300m`), stitches multi-slide sessions chronologically, and unloads NPU memory immediately afterward. Also supports multimodal NPU VLM OCR (`--vlm` or `ocr.provider = "flm-vlm"`).
- **SSD-Friendly Storage:** Buffers records in RAM and commits in batched SQLite `WAL` transactions with an `FTS5` index (`unicode61 remove_diacritics 2` + dotless-`ı` folding) and automatic retention pruning.

---

## Architecture

```text
Wayland / KWin / Hyprland / Sway Events + UPower / login1 / ext-idle-notify-v1
   │
   ▼
[1. Debounce & Power Gate] ──► Pause on lock / idle / low battery; 2x debounce on battery
   │
   ▼
[2. Pre-Filter] ─────────────► Blacklisted IDE / terminal / private title? → Metadata only
   │
   ▼
[3. Active-Window ROI] ──────► wlr-screencopy SHM or KDE Spectacle ROI → 64-bit dHash gate
   │
   ▼
[4. Bounded Channel] ────────► Drop-stale backpressure → PP-OCR (ORT) or FastFlowLM NPU VLM
   │
   ▼
[5. Clean & Dedup] ──────────► Heuristic CodeFilter → 64-bit SimHash + scroll line-diff
   │
   ▼
[6. Batched Storage] ────────► RAM BatchWriter → SQLite WAL + FTS5 + retention pruning
```

### Workspace Layout

| Crate | Responsibility |
| --- | --- |
| `crates/recall-core` | TOML config & XDG asset resolution, SQLite WAL + FTS5 storage (`BatchWriter`, retention), heuristic `CodeFilter`, visual `dhash` & textual `SimHash` deduplication |
| `crates/recall-ocr` | SIMD (`fast_image_resize`) static-shape preprocessing, DBNet box clustering, CTC decoding, dynamic `ort` (`VitisAIExecutionProvider` + CPU fallback), and on-demand FastFlowLM XDNA 2 NPU client (`FlmClient`, `FlmVlmOcrEngine`, stack diagnostics) |
| `crates/recalld` | Async Tokio background daemon: KDE/Hyprland/Sway window watchers, D-Bus & Wayland power/idle monitors, ROI capturers, scroll recheck loop, and graceful `SIGINT`/`SIGTERM` flush |
| `crates/recall-cli` | Interactive `ratatui` TUI (default when running bare `recall`) + CLI (`ask`, `search`, `embed`, `recent`, `stats`, `prune`, `ocr-test`, `npu-status`, `init-config`) |

---

## Requirements

- **OS:** Linux on Wayland (tested on Arch Linux with KDE Plasma 6.8 / KWin; Hyprland and Sway supported)
- **Toolchain:** Rust (edition 2024)
- **Optional Capture Helper (KDE Plasma):** `spectacle`
- **Optional NPU Acceleration:** AMD Ryzen AI (XDNA / XDNA 2) with `/dev/accel/accel0`, matching `xrt` + `xrt-plugin-amdxdna`, and [FastFlowLM (`flm`)](https://www.fastflowlm.com/) for `recall ask` / `--vlm`

---

## Quick Start

```bash
# 1. Download PP-OCRv4 det + PP-OCRv5 Latin rec models and local CPU libonnxruntime.so
./scripts/download_models.sh --with-ort

# 2. Run unit tests
cargo test

# 3. Build release binaries and install to ~/.local/bin, ~/.local/share, and systemd --user
./scripts/install_user.sh

# 4. Enable and start the background daemon
systemctl --user enable --now recalld.service

# 5. Verify hardware, XRT/NPU stack, FastFlowLM models, and OCR readiness
recall npu-status
```

---

## TUI & CLI Usage

### Interactive Terminal UI (`recall`)

Running bare `recall` opens the interactive `ratatui` TUI with live FTS5 search, scrollable OCR preview, and non-blocking on-demand AMD XDNA 2 NPU modes:

```bash
recall
```

- **Type directly** to live-search via FTS5 (`↑`/`↓` navigate, `PgUp`/`PgDn` scroll preview)
- **`Tab`** cycles modes: `FTS5 Search` → `NPU Semantic` (`embed-gemma:300m`) → `Ask NPU` (`qwen3.5:4b`)
- **`Ctrl+A`** jumps directly to `Ask NPU` mode; **`Ctrl+S`** jumps to `NPU Semantic` mode (`Enter` runs on-demand NPU with spinner and unloads memory when done)
- **`Ctrl+O`** toggles `OCR-only` filter; **`Ctrl+F`** cycles application filters; **`Esc`** / **`Ctrl+C`** quits

### Direct Terminal CLI (No TUI)

All subcommands (`recall ask`, `recall search`, `recall embed`, etc.) run directly in the terminal without launching the TUI:

### Full-Text & Hybrid Semantic Search

```bash
# Diacritic-insensitive full-text search (FTS5)
recall search "quarterly report"

# Index OCR captures into 768-d NPU semantic vectors (on-demand embed-gemma:300m)
recall embed

# Hybrid semantic + FTS5 search (cross-lingual: e.g. Turkish query over English slides)
recall search "istatistik dersi" --semantic --since 7d

# Filter by application, time window, and output format
recall search "architecture" --app brave --since 7d --limit 15
recall search "invoice" --since 24h --full
recall search "meeting" --json

# Recent captures, DB stats (including embedding coverage), and manual cleanup
recall recent --limit 20
recall stats
recall prune --older-than 30d
```

### Local AMD XDNA 2 NPU Q&A (`recall ask`)

By default, `flm.on_demand = true` loads the NPU model only while answering and unloads it immediately afterward (**0 MB idle LLM RAM**). If `flm serve` is already running, `recall ask` reuses it automatically.

```bash
# Ask a natural-language question over indexed screen context (on-demand qwen3.5:4b)
recall ask "What were the key takeaways from the document I read today?"

# Filter context by app/time or inspect retrieved OCR context
recall ask "What time was the meeting?" --app brave --since 2d --show-context

# Override model for a single query (e.g. ultra-light gemma3:1b)
recall ask "Summarize my notes from yesterday" --model gemma3:1b --since 2d
```

### Diagnostics & OCR Testing

```bash
# Check /dev/accel/accel0, xrt-smi, FastFlowLM, and ONNX Runtime status
recall npu-status

# Benchmark PP-OCR + heuristic code block filter on a screenshot
recall ocr-test screenshot.png --filter-code

# Test multimodal NPU VLM OCR via FastFlowLM (on-demand)
recall ocr-test screenshot.png --vlm

# Check daemon service status and live logs
systemctl --user status recalld.service
journalctl --user -u recalld.service -f
```

---

## Configuration

User configuration lives at `~/.config/npu-screen-recall/config.toml` (see [`config.example.toml`](config.example.toml)). Key options:

- `[general]` — `db_path`, `retention_days` (`30`), `batch_flush_secs` (`15`), `batch_max_records` (`32`)
- `[watcher]` — `compositor` (`"auto"` | `"kde"` | `"hyprland"` | `"sway"`), `debounce_ms` (`2500`), `idle_timeout_secs` (`60`), `same_window_recheck_secs` (`12`, scroll capture gated by `dhash`)
- `[capture]` — `backend`, `dhash_threshold` (`4`), `crop_top_px` (`0`), `[capture.app_crop_top_px]` (strips browser tab/address bars before `dhash` & OCR: `brave`/`chromium`/`chrome` = `92px`, `firefox`/`zen` = `88px`)
- `[power]` — `pause_on_battery` (`false`), `min_battery_percent` (`20`), `battery_debounce_multiplier` (`2.0`)
- `[filter]` — `blacklist_apps`, `blacklist_title_keywords`, `enable_code_filter` (`true`), `simhash_threshold` (`6`)
- `[ocr]` — `provider` (`"auto"` | `"vitisai"` | `"cpu"` | `"flm-vlm"`), `cpu_threads` (`2`), static tensor shapes
- `[flm]` — `endpoint` (`"http://127.0.0.1:52625"`), `chat_model` (`"qwen3.5:4b"`), `vlm_model` (`"qwen3.5:4b"`), `on_demand` (`true`), `power_mode` (`"balanced"`)

Restart the service after editing the config:

```bash
systemctl --user restart recalld.service
```

---

## Privacy & Design Principles

- **100% Local:** No cloud calls, no telemetry, no external APIs.
- **No Persistent Screenshots:** Window captures are processed transiently and discarded; only filtered, deduplicated text and metadata are stored in SQLite.
- **Zero iGPU Wakeups:** Never touches Vulkan/OpenGL/ROCm/VAAPI for OCR or LLM inference.

---

## License

[MIT](LICENSE)
