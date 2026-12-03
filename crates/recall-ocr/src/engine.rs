use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use image::RgbImage;
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use recall_core::config::{Config, OcrConfig};
use serde::{Deserialize, Serialize};
use tracing::{debug, info, warn};

use crate::preprocess::{
    TextBox, crop_text_box, decode_ctc, extract_text_boxes, preprocess_det, preprocess_rec,
};
use crate::resolve_onnxruntime_dylib;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionBackend {
    VitisAiNpu,
    FastFlowLmNpu,
    CpuFallback,
    Disabled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrResult {
    pub text: String,
    pub boxes: Vec<TextBox>,
    pub backend: ExecutionBackend,
    pub elapsed_ms: u64,
}

/// Pluggable OCR backend abstraction.
/// Allows swapping between ONNX Runtime (`OrtOcrEngine`), a future C++ FFI escape hatch
/// (`libnpu_ocr.so`), or a lightweight mock/disabled engine.
pub trait OcrEngine: Send {
    fn backend(&self) -> ExecutionBackend;
    fn recognize_rgb(&mut self, img: &RgbImage) -> Result<OcrResult>;
}

/// No-op engine used when ONNX models or `libonnxruntime.so` are not yet provisioned,
/// allowing `recalld` to run in metadata-only mode without failing.
pub struct DisabledOcrEngine;

impl OcrEngine for DisabledOcrEngine {
    fn backend(&self) -> ExecutionBackend {
        ExecutionBackend::Disabled
    }

    fn recognize_rgb(&mut self, _img: &RgbImage) -> Result<OcrResult> {
        Ok(OcrResult {
            text: String::new(),
            boxes: Vec::new(),
            backend: ExecutionBackend::Disabled,
            elapsed_ms: 0,
        })
    }
}

/// PP-OCRv4 (det + rec_latin) inference engine backed by dynamic ONNX Runtime (`ort`)
/// with AMD XDNA 2 `VitisAIExecutionProvider` (`Target::X2`) and optional CPU fallback
/// (zero iGPU wakeups).
pub struct OrtOcrEngine {
    _env: Environment,
    det_session: Session,
    rec_session: Session,
    charset: Vec<String>,
    config: OcrConfig,
    backend: ExecutionBackend,
}

impl OrtOcrEngine {
    pub fn from_config(config: &OcrConfig, vaip_cache_dir: &Path) -> Result<Self> {
        let env = get_or_init_ort_env(config)?;

        let det_path = Config::resolve_asset_path(&config.det_model_path);
        let rec_path = Config::resolve_asset_path(&config.rec_model_path);
        let dict_path = Config::resolve_asset_path(&config.dict_path);

        if !det_path.exists() {
            bail!(
                "PP-OCRv4 detection model not found at {}",
                det_path.display()
            );
        }
        if !rec_path.exists() {
            bail!(
                "PP-OCRv4 recognition model not found at {}",
                rec_path.display()
            );
        }
        let charset = load_charset(&dict_path)?;

        let (det_session, det_backend) = build_session(
            &env,
            &det_path,
            config,
            vaip_cache_dir,
            "ppocrv4_det",
        )?;
        let (rec_session, rec_backend) = build_session(
            &env,
            &rec_path,
            config,
            vaip_cache_dir,
            "ppocrv4_rec",
        )?;

        let backend = if det_backend == ExecutionBackend::VitisAiNpu
            && rec_backend == ExecutionBackend::VitisAiNpu
        {
            ExecutionBackend::VitisAiNpu
        } else {
            ExecutionBackend::CpuFallback
        };

        info!(
            ?backend,
            charset_len = charset.len(),
            det_shape = format!("{}x{}", config.det_input_width, config.det_input_height),
            rec_shape = format!("{}x{}", config.rec_input_width, config.rec_input_height),
            "Initialized PP-OCRv4 ONNX Runtime engine"
        );

        Ok(Self {
            _env: env,
            det_session,
            rec_session,
            charset,
            config: config.clone(),
            backend,
        })
    }
}

impl OcrEngine for OrtOcrEngine {
    fn backend(&self) -> ExecutionBackend {
        self.backend
    }

    fn recognize_rgb(&mut self, img: &RgbImage) -> Result<OcrResult> {
        let start = Instant::now();

        let (det_tensor, meta) = preprocess_det(
            img,
            self.config.det_input_width,
            self.config.det_input_height,
        )?;

        let det_input = TensorRef::from_array_view(det_tensor.view())
            .map_err(|e| anyhow!("Failed to create detection input tensor view: {e}"))?;

        let det_outputs = self
            .det_session
            .run(ort::inputs![det_input])
            .map_err(|e| anyhow!("PP-OCRv4 detection inference failed: {e}"))?;

        let (det_shape, det_data) = det_outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Failed to extract detection probability map tensor: {e}"))?;

        let (map_h, map_w) = match det_shape.as_ref() {
            [_, _, h, w] => (*h as usize, *w as usize),
            [_, h, w] => (*h as usize, *w as usize),
            other => bail!("Unexpected detection output shape: {other:?}"),
        };

        let boxes = extract_text_boxes(
            det_data,
            map_w,
            map_h,
            &meta,
            self.config.det_threshold,
            self.config.det_box_threshold,
        );

        let mut lines = Vec::with_capacity(boxes.len());
        let mut kept_boxes = Vec::with_capacity(boxes.len());

        for b in boxes {
            let crop = crop_text_box(img, &b);
            let rec_tensor = preprocess_rec(
                &crop,
                self.config.rec_input_width,
                self.config.rec_input_height,
            )?;

            let rec_input = TensorRef::from_array_view(rec_tensor.view())
                .map_err(|e| anyhow!("Failed to create recognition input tensor view: {e}"))?;
            let rec_outputs = self
                .rec_session
                .run(ort::inputs![rec_input])
                .map_err(|e| anyhow!("PP-OCRv4 recognition inference failed: {e}"))?;

            let (rec_shape, rec_data) = rec_outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("Failed to extract recognition logits tensor: {e}"))?;

            let (seq_len, num_classes) = match rec_shape.as_ref() {
                [_, s, c] => (*s as usize, *c as usize),
                [s, c] => (*s as usize, *c as usize),
                other => bail!("Unexpected recognition output shape: {other:?}"),
            };

            let (decoded, conf) = decode_ctc(rec_data, seq_len, num_classes, &self.charset);
            let trimmed = decoded.trim();
            if !trimmed.is_empty() && conf >= self.config.rec_min_confidence {
                lines.push(trimmed.to_string());
                kept_boxes.push(b);
            }
        }

        let elapsed_ms = start.elapsed().as_millis() as u64;
        debug!(
            boxes = kept_boxes.len(),
            elapsed_ms,
            backend = ?self.backend,
            "Completed OCR frame inference"
        );

        Ok(OcrResult {
            text: lines.join("\n"),
            boxes: kept_boxes,
            backend: self.backend,
            elapsed_ms,
        })
    }
}

fn get_or_init_ort_env(config: &OcrConfig) -> Result<Environment> {
    let init_res = ORT_ENV.get_or_init(|| {
        let Some(dylib) = resolve_onnxruntime_dylib(config) else {
            return Err(
                "libonnxruntime.so not found (set ocr.onnxruntime_dylib or ORT_DYLIB_PATH)"
                    .to_string(),
            );
        };
        info!(path = %dylib.display(), "Loading ONNX Runtime dynamically");
        match ort::init_from(&dylib) {
            Ok(builder) => builder
                .with_name("npu-screen-recall")
                .build()
                .map_err(|e| format!("Failed to build ONNX Runtime environment: {e}")),
            Err(e) => Err(format!(
                "Failed to load ONNX Runtime dynamic library {}: {e}",
                dylib.display()
            )),
        }
    });

    match init_res {
        Ok(env) => Ok(env.clone()),
        Err(msg) => bail!("{msg}"),
    }
}

fn build_session(
    env: &Environment,
    model_path: &Path,
    config: &OcrConfig,
    vaip_cache_dir: &Path,
    cache_key: &str,
) -> Result<(Session, ExecutionBackend)> {
    let want_vitis = matches!(config.provider.as_str(), "vitisai" | "auto");
    let strict_vitis = config.provider == "vitisai";

    if want_vitis {
        if let Err(e) = std::fs::create_dir_all(vaip_cache_dir) {
            warn!(error = %e, "Could not create Vitis AI cache directory");
        }

        let mut vitis = ep::Vitis::default()
            .with_target(ep::vitis::Target::X2)
            .with_cache_in_memory(false)
            .with_cache_dir(vaip_cache_dir.to_string_lossy().as_ref())
            .with_cache_key(cache_key);

        if let Some(cfg_file) = &config.vaip_config_path {
            vitis = vitis.with_config_file(cfg_file.to_string_lossy().as_ref());
        }

        let attempt = (|| -> Result<Session> {
            let session = Session::builder(env)
                .map_err(|e| anyhow!("{e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow!("{e}"))?
                .with_intra_threads(1)
                .map_err(|e| anyhow!("{e}"))?
                .with_execution_providers([vitis.build().error_on_failure()])
                .map_err(|e| anyhow!("{e}"))?
                .commit_from_file(model_path)
                .map_err(|e| anyhow!("{e}"))?;
            Ok(session)
        })();

        match attempt {
            Ok(session) => {
                info!(
                    model = %model_path.display(),
                    "Loaded ONNX session on AMD Vitis AI NPU EP (XDNA 2)"
                );
                return Ok((session, ExecutionBackend::VitisAiNpu));
            }
            Err(err) if strict_vitis => {
                bail!(
                    "Vitis AI EP requested strictly, but failed for {}: {err}",
                    model_path.display()
                );
            }
            Err(err) => {
                warn!(
                    model = %model_path.display(),
                    error = %err,
                    "Vitis AI EP unavailable; falling back to CPU EP (no iGPU wakeup)"
                );
            }
        }
    }

    let session = Session::builder(env)
        .map_err(|e| anyhow!("Failed to create ONNX Session builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("Failed to set optimization level: {e}"))?
        .with_intra_threads(config.cpu_threads.max(1))
        .map_err(|e| anyhow!("Failed to set CPU thread count: {e}"))?
        .with_execution_providers([ep::CPU::default().build()])
        .map_err(|e| anyhow!("Failed to register CPU EP: {e}"))?
        .commit_from_file(model_path)
        .map_err(|e| anyhow!("Failed to load ONNX model {}: {e}", model_path.display()))?;

    Ok((session, ExecutionBackend::CpuFallback))
}

fn load_charset(path: &Path) -> Result<Vec<String>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read PP-OCRv4 dictionary: {}", path.display()))?;
    let mut chars: Vec<String> = raw
        .lines()
        .map(|l| l.trim_end_matches('\r').to_string())
        .collect();
    // PP-OCRv4 appends a space token at the end of the dictionary
    chars.push(" ".to_string());
    Ok(chars)
}
