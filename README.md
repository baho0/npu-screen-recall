# npu-screen-recall

Lightweight, event-driven Wayland screen recall & OCR indexer running natively on AMD XDNA NPU — zero iGPU wakeups, developer-friendly code filtering.

## Workspace Crates

- `crates/recall-core`: Configuration, SQLite WAL + FTS5 (`unicode61 remove_diacritics 2`) storage with `BatchWriter`, heuristic `CodeFilter`, visual `dhash`, and textual `SimHash` + scroll line-diff deduplication.
- `crates/recall-ocr`: SIMD (`fast_image_resize`) static-shape preprocessing, DBNet box extractor, CTC decoder, and dynamic ONNX Runtime (`ort`) engine supporting AMD `VitisAIExecutionProvider` + low-power CPU fallback.
- `crates/recalld`: Event-driven background daemon supporting KDE Plasma (KWin D-Bus script + Spectacle ROI), Hyprland IPC + `wlr-screencopy`, and Sway IPC + `wlr-screencopy`, plus UPower / login1 / ScreenSaver / Wayland `ext-idle-notify-v1` power & lock awareness.
- `crates/recall-cli`: `recall` CLI (`search`, `recent`, `stats`, `prune`, `init-config`).

## Quick Start

```bash
# Build & test
cargo test

# Inspect local NPU / ONNX Runtime environment
cargo run --bin recalld -- --check

# Initialize user config (~/.config/npu-screen-recall/config.toml)
cargo run --bin recall -- init-config

# Search indexed history
cargo run --bin recall -- search "sorgu" --app firefox --since 7d
```
