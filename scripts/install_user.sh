#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
DATA_DIR="${HOME}/.local/share/npu-screen-recall"
CONFIG_DIR="${HOME}/.config/npu-screen-recall"
SYSTEMD_DIR="${HOME}/.config/systemd/user"

echo "==> Building release binaries (recalld + recall)..."
cargo build --release --manifest-path "${ROOT_DIR}/Cargo.toml"

mkdir -p "${BIN_DIR}" "${DATA_DIR}/models" "${CONFIG_DIR}" "${SYSTEMD_DIR}"

echo "==> Installing binaries to ${BIN_DIR}..."
install -Dm755 "${ROOT_DIR}/target/release/recalld" "${BIN_DIR}/recalld"
install -Dm755 "${ROOT_DIR}/target/release/recall" "${BIN_DIR}/recall"

if [[ -f "${ROOT_DIR}/models/ppocrv4_det.onnx" ]]; then
  echo "==> Syncing OCR models and local runtime to ${DATA_DIR}/models..."
  cp -a "${ROOT_DIR}/models/"*.onnx "${DATA_DIR}/models/" 2>/dev/null || true
  cp -a "${ROOT_DIR}/models/"*.txt "${DATA_DIR}/models/" 2>/dev/null || true
  if [[ -d "${ROOT_DIR}/models/ort" ]]; then
    mkdir -p "${DATA_DIR}/models/ort"
    cp -a "${ROOT_DIR}/models/ort/"* "${DATA_DIR}/models/ort/"
  fi
else
  echo "WARNING: models/ not populated yet; run ./scripts/download_models.sh --with-ort first."
fi

if [[ ! -f "${CONFIG_DIR}/config.toml" ]]; then
  echo "==> Installing starter config to ${CONFIG_DIR}/config.toml..."
  cp "${ROOT_DIR}/config.example.toml" "${CONFIG_DIR}/config.toml"
else
  echo "==> Keeping existing ${CONFIG_DIR}/config.toml"
fi

echo "==> Installing systemd --user unit to ${SYSTEMD_DIR}/recalld.service..."
install -Dm644 "${ROOT_DIR}/systemd/recalld.service" "${SYSTEMD_DIR}/recalld.service"
systemctl --user daemon-reload

echo ""
echo "Installation complete!"
echo "  Check environment : ${BIN_DIR}/recalld --check"
echo "  Enable & start    : systemctl --user enable --now recalld.service"
echo "  View logs         : journalctl --user -u recalld.service -f"
echo "  Search history    : ${BIN_DIR}/recall search \"sorgu\""
