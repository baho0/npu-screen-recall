#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
USER_MODELS_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/npu-screen-recall/models"

WITH_ORT=0
MODELS_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-ort)
      WITH_ORT=1
      shift
      ;;
    --user)
      MODELS_DIR="${USER_MODELS_DIR}"
      shift
      ;;
    --dir)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --dir requires a path argument" >&2
        exit 1
      fi
      MODELS_DIR="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--with-ort] [--user | --dir <path>]"
      echo "  --with-ort   Also download CPU libonnxruntime.so from PyPI"
      echo "  --user       Install models directly to ${USER_MODELS_DIR}"
      echo "  --dir <path> Install models into a custom directory"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "${MODELS_DIR}" ]]; then
  if [[ -w "${ROOT_DIR}" ]]; then
    MODELS_DIR="${ROOT_DIR}/models"
  else
    MODELS_DIR="${USER_MODELS_DIR}"
  fi
fi

ORT_DIR="${MODELS_DIR}/ort"
mkdir -p "${MODELS_DIR}"

if [[ ! -f "${MODELS_DIR}/ppocrv4_det.onnx" ]]; then
  echo "==> Downloading PP-OCRv4 mobile text detection model (4.7 MB)..."
  curl -fL --progress-bar \
    "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx" \
    -o "${MODELS_DIR}/ppocrv4_det.onnx"
fi

if [[ ! -f "${MODELS_DIR}/ppocr_rec_latin.onnx" ]]; then
  echo "==> Downloading PP-OCRv5 Latin (Turkish-capable) text recognition model (7.8 MB)..."
  curl -fL --progress-bar \
    "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/latin/rec.onnx" \
    -o "${MODELS_DIR}/ppocr_rec_latin.onnx"
fi

if [[ ! -f "${MODELS_DIR}/latin_dict.txt" ]]; then
  echo "==> Downloading Latin character dictionary (includes çğışöüÇĞİŞÖÜ)..."
  curl -fL --progress-bar \
    "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/latin/dict.txt" \
    -o "${MODELS_DIR}/latin_dict.txt"
fi

if [[ "${WITH_ORT}" -eq 1 ]]; then
  echo "==> Downloading ONNX Runtime Linux x86_64 wheel from PyPI (CPU EP, zero iGPU wakeup)..."
  mkdir -p "${ORT_DIR}"
  python3 - "${ORT_DIR}" <<'PY'
import json, os, sys, tempfile, urllib.request, zipfile

ort_dir = sys.argv[1]
with urllib.request.urlopen("https://pypi.org/pypi/onnxruntime/json") as resp:
    meta = json.load(resp)

version = meta["info"]["version"]
whl_url = next(
    u["url"]
    for u in meta["urls"]
    if "manylinux" in u["filename"] and "x86_64" in u["filename"] and u["filename"].endswith(".whl")
)
print(f"Fetching onnxruntime {version} from {whl_url}")

with tempfile.NamedTemporaryFile(suffix=".whl", delete=False) as tmp:
    tmp_path = tmp.name

try:
    urllib.request.urlretrieve(whl_url, tmp_path)
    extracted = []
    with zipfile.ZipFile(tmp_path) as zf:
        for name in zf.namelist():
            base = os.path.basename(name)
            if name.startswith("onnxruntime/capi/") and ".so" in base and base.startswith("libonnxruntime"):
                dest = os.path.join(ort_dir, base)
                with zf.open(name) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
                os.chmod(dest, 0o755)
                extracted.append(base)
    # Create unversioned libonnxruntime.so symlink for dynamic loading
    core_libs = [f for f in extracted if f.startswith("libonnxruntime.so.")]
    if core_libs:
        link_path = os.path.join(ort_dir, "libonnxruntime.so")
        if os.path.lexists(link_path):
            os.unlink(link_path)
        os.symlink(core_libs[0], link_path)
    print("Extracted:", extracted)
finally:
    if os.path.exists(tmp_path):
        os.unlink(tmp_path)
PY
fi

echo "==> Done! Models ready in ${MODELS_DIR}"
ls -lh "${MODELS_DIR}"
