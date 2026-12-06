# Changelog

All notable changes to `npu-screen-recall` are documented in this file.

## [0.1.0] - 2026-12-06

### Added
- **Cargo Workspace Architecture:** Modular Rust workspace split into `recall-core`, `recall-ocr`, `recalld`, and `recall-cli`.
- **Event-Driven Wayland Daemon (`recalld`):**
  - Multi-compositor auto-detection supporting **KDE Plasma 6 (KWin)** via ephemeral D-Bus script, **Hyprland** native IPC sockets, and **Sway** native `i3-ipc`.
  - Power, lock, and idle awareness via `zbus` (`UPower`, `systemd-logind`, `ScreenSaver`) and Wayland `ext-idle-notify-v1`.
  - Active-window ROI capture (`wlr-screencopy` zero-copy SHM on wlroots; silent background `spectacle` on KDE), per-app browser top-bar cropping (`app_crop_top_px`), Alt+Tab race guard, and scroll recheck (`same_window_recheck_secs`).
  - 64-bit perceptual `dhash` visual gate, 64-bit `SimHash` + line-level scroll deduplication, and heuristic developer `CodeFilter`.
  - Batched SQLite `WAL` + `FTS5` (`unicode61 remove_diacritics 2` + Turkish `ı`/`İ` folding) storage with automatic retention pruning and graceful `SIGINT`/`SIGTERM` shutdown.
- **OCR & AMD XDNA 2 NPU Acceleration (`recall-ocr`):**
  - SIMD (`fast_image_resize`) static-shape preprocessing, OpenCV-free DBNet box extraction with total-order reading-order clustering, and CTC decoding for PP-OCRv4 det + PP-OCRv5 Latin (Turkish-capable) rec.
  - Dynamic ONNX Runtime (`ort`) loading targeting AMD `VitisAIExecutionProvider` (`Target::X2`) with low-power CPU fallback (zero iGPU wakeups).
  - Zero-dependency FastFlowLM XDNA 2 NPU client (`FlmClient`, `FlmVlmOcrEngine`) with RAII on-demand server lifecycle (`0 MB` idle LLM RAM) and NPU stack diagnostics (`recall npu-status`).
- **Hybrid Semantic Search, RAG & Interactive TUI (`recall-cli`):**
  - Interactive Tokyo-Night `ratatui` TUI launched by default with bare `recall` (live FTS5 search, `OCR-only` & app filters, scrollable preview, non-blocking background `NPU Semantic` and `Ask NPU` modes).
  - Direct terminal subcommands: `recall search` (FTS5 + `--semantic` NPU vector RRF), `recall embed` (on-demand `embed-gemma:300m` 768-d vector backfill), `recall ask` (natural-language time inference, hybrid semantic + cross-lingual NPU session router, full-session slide stitcher), `recall recent`, `recall stats`, `recall prune`, `recall ocr-test`, `recall npu-status`, and `recall init-config`.
- **Tooling & CI:**
  - Model/runtime fetch helper (`scripts/download_models.sh`), user installer (`scripts/install_user.sh`), `systemd --user` unit (`systemd/recalld.service`), and GitHub Actions CI (`.github/workflows/ci.yml`).
