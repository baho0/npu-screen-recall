# npu-screen-recall

Lightweight, event-driven Wayland screen recall & OCR indexer running natively on AMD XDNA NPU — zero iGPU wakeups, developer-friendly code filtering.

## Workspace Crates

- `crates/recall-core`: Configuration, SQLite WAL + FTS5 (`unicode61 remove_diacritics 2`) storage with `BatchWriter`, heuristic `CodeFilter`, visual `dhash`, and textual `SimHash` + scroll line-diff deduplication.
- `crates/recall-ocr`: SIMD (`fast_image_resize`) static-shape preprocessing, DBNet box extractor, CTC decoder, dynamic ONNX Runtime (`ort`) engine (`VitisAIExecutionProvider` + low-power CPU fallback), and on-demand FastFlowLM XDNA 2 NPU client (`gemma3:1b` / `qwen3.5:4b`).
- `crates/recalld`: Event-driven background daemon supporting KDE Plasma (KWin D-Bus script + Spectacle ROI), Hyprland IPC + `wlr-screencopy`, and Sway IPC + `wlr-screencopy`, plus UPower / login1 / ScreenSaver / Wayland `ext-idle-notify-v1` power & lock awareness.
- `crates/recall-cli`: `recall` CLI (`search`, `recent`, `stats`, `prune`, `init-config`).

## Quick Start

```bash
# 1. Download PP-OCRv4 det + Latin (Turkish) rec models & local ONNX Runtime
./scripts/download_models.sh --with-ort

# 2. Build & test
cargo test

# 3. Inspect local NPU / ONNX Runtime environment
cargo run --bin recalld -- --check

# 4. Verify Turkish OCR + heuristic code filter on a screenshot
cargo run --bin recall -- ocr-test screenshot.png --filter-code

# 5. Install release binaries, models, config, and systemd --user service
./scripts/install_user.sh
systemctl --user enable --now recalld.service

# 6. Check AMD XDNA 2 NPU / XRT / FastFlowLM stack status
recall npu-status

# 7. Search indexed history or ask local NPU LLM (on-demand qwen3.5:4b — 0 MB idle RAM)
recall search "sorgu" --app firefox --since 7d
recall ask "Dün okuduğum raporda pil ömrü ne kadardı?"

# Optional: use ultra-light model or multimodal NPU VLM OCR (auto-starts & unloads on demand)
recall ask "Son 3 gündeki notları özetle" --model gemma3:1b --since 3d
recall ocr-test screenshot.png --vlm
```
