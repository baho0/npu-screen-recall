pub mod engine;
pub mod flm;
pub mod preprocess;

use std::path::{Path, PathBuf};

use recall_core::config::{Config, OcrConfig};
use serde::{Deserialize, Serialize};

pub use engine::{ExecutionBackend, OcrEngine, OcrResult, OrtOcrEngine};
pub use flm::{EphemeralFlmGuard, FlmClient, FlmVlmOcrEngine, NpuStackDiagnostics, probe_npu_stack};
pub use preprocess::TextBox;

/// Diagnostic snapshot of the local AMD XDNA NPU and ONNX Runtime environment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NpuEnvironmentStatus {
    pub accel_device_present: bool,
    pub accel_device_path: PathBuf,
    pub onnxruntime_dylib_found: Option<PathBuf>,
    pub det_model_exists: bool,
    pub rec_model_exists: bool,
    pub dict_exists: bool,
}

impl NpuEnvironmentStatus {
    pub fn probe(cfg: &OcrConfig) -> Self {
        let accel_path = PathBuf::from("/dev/accel/accel0");
        let onnxruntime_dylib_found = resolve_onnxruntime_dylib(cfg);
        Self {
            accel_device_present: accel_path.exists(),
            accel_device_path: accel_path,
            onnxruntime_dylib_found,
            det_model_exists: Config::resolve_asset_path(&cfg.det_model_path).exists(),
            rec_model_exists: Config::resolve_asset_path(&cfg.rec_model_path).exists(),
            dict_exists: Config::resolve_asset_path(&cfg.dict_path).exists(),
        }
    }

    pub fn models_ready(&self) -> bool {
        self.det_model_exists && self.rec_model_exists && self.dict_exists
    }
}

/// Resolves `libonnxruntime.so` path from config, `ORT_DYLIB_PATH`, system/Ryzen AI dirs,
/// XDG local data dir, or workspace `models/ort/`.
pub fn resolve_onnxruntime_dylib(cfg: &OcrConfig) -> Option<PathBuf> {
    if let Some(p) = &cfg.onnxruntime_dylib {
        if p.exists() {
            return Some(p.clone());
        }
    }
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_path);
        if p.exists() {
            return Some(p);
        }
    }
    const CANDIDATES: &[&str] = &[
        "/opt/ryzenai/lib/libonnxruntime.so",
        "/usr/lib/libonnxruntime.so",
        "/usr/local/lib/libonnxruntime.so",
        "/opt/onnxruntime/lib/libonnxruntime.so",
        "models/ort/libonnxruntime.so",
    ];
    for c in CANDIDATES {
        let p = Path::new(c);
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    let xdg_ort = Config::default_data_dir().join("models/ort/libonnxruntime.so");
    if xdg_ort.exists() {
        return Some(xdg_ort);
    }
    None
}
