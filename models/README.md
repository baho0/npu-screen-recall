# OCR Models & Local ONNX Runtime

Run the download helper from the repository root:

```bash
# Download PP-OCRv4 det + PP-OCRv5 Latin (Turkish-capable) rec ONNX models & dictionary
./scripts/download_models.sh

# Also extract local CPU libonnxruntime.so into models/ort/ (zero iGPU wakeups)
./scripts/download_models.sh --with-ort
```

Files created (all gitignored):
- `models/ppocrv4_det.onnx`
- `models/ppocr_rec_latin.onnx`
- `models/latin_dict.txt`
- `models/ort/libonnxruntime.so` (optional local fallback if `/opt/ryzenai/lib/libonnxruntime.so` or system `onnxruntime-cpu` is absent)
