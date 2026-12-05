use std::io::{Cursor, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use image::{ImageFormat, RgbImage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tracing::{debug, info};

use crate::engine::{ExecutionBackend, OcrEngine, OcrResult};

/// Full AMD XDNA NPU stack diagnostic snapshot (kernel device + XRT + FastFlowLM).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NpuStackDiagnostics {
    pub accel_device_present: bool,
    pub flm_installed: bool,
    pub flm_ready: bool,
    pub flm_platform: Option<String>,
    pub flm_firmware: Option<String>,
    pub flm_models: Vec<String>,
    pub xrt_smi_ok: bool,
    pub xrt_device_name: Option<String>,
    pub xrt_error: Option<String>,
    pub recommended_action: Option<String>,
}

/// Probes `/dev/accel/accel0`, `flm validate --json`, `flm list --filter installed`,
/// and `xrt-smi examine` to produce actionable XDNA 2 diagnostics.
pub fn probe_npu_stack() -> NpuStackDiagnostics {
    let accel_device_present = std::path::Path::new("/dev/accel/accel0").exists();

    let mut flm_installed = false;
    let mut flm_ready = false;
    let mut flm_platform = None;
    let mut flm_firmware = None;
    let mut flm_models = Vec::new();

    if let Ok(out) = Command::new("flm").args(["validate", "--json"]).output() {
        flm_installed = true;
        if let Ok(v) = serde_json::from_slice::<Value>(&out.stdout) {
            flm_ready = v["ready"].as_bool().unwrap_or(false);
            flm_platform = v["npu_platform"].as_str().map(String::from);
            if let Some(dev) = v["devices"].as_array().and_then(|a| a.first()) {
                if let (Some(maj), Some(min), Some(pat), Some(bld)) = (
                    dev["fw_major"].as_u64(),
                    dev["fw_minor"].as_u64(),
                    dev["fw_patch"].as_u64(),
                    dev["fw_build"].as_u64(),
                ) {
                    flm_firmware = Some(format!("{maj}.{min}.{pat}.{bld}"));
                }
            }
        }
    }

    if flm_installed {
        if let Ok(out) = Command::new("flm")
            .args(["list", "--filter", "installed", "--quiet"])
            .output()
        {
            let stdout = String::from_utf8_lossy(&out.stdout);
            for line in stdout.lines() {
                let cleaned = line
                    .trim()
                    .trim_start_matches('-')
                    .trim()
                    .trim_end_matches('✅')
                    .trim();
                if !cleaned.is_empty() && !cleaned.starts_with("Models") {
                    flm_models.push(cleaned.to_string());
                }
            }
        }
    }

    let mut xrt_smi_ok = false;
    let mut xrt_device_name = None;
    let mut xrt_error = None;
    let mut recommended_action = None;

    match Command::new("xrt-smi").arg("examine").output() {
        Ok(out) => {
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            if combined.contains("undefined symbol") && combined.contains("libxrt_driver_xdna") {
                xrt_error = Some(
                    "ABI mismatch between installed `xrt` and `xrt-plugin-amdxdna` (undefined symbol in libxrt_driver_xdna.so.2)".to_string(),
                );
                recommended_action = Some(
                    "Downgrade `xrt` to match `xrt-plugin-amdxdna` (e.g. `sudo pacman -U /var/cache/pacman/pkg/xrt-1:2.21.75-14-x86_64.pkg.tar.zst`) or rebuild `xrt-plugin-amdxdna` against installed `xrt`.".to_string(),
                );
            } else {
                for line in combined.lines() {
                    if line.contains("NPU") && line.contains('|') {
                        let cols: Vec<&str> = line
                            .split('|')
                            .map(|s| s.trim())
                            .filter(|s| !s.is_empty())
                            .collect();
                        if cols.len() >= 2 {
                            xrt_smi_ok = true;
                            xrt_device_name = Some(cols[1].to_string());
                            break;
                        }
                    }
                }
                if !xrt_smi_ok {
                    xrt_error = Some("xrt-smi did not detect an XDNA NPU device".to_string());
                }
            }
        }
        Err(_) => {
            xrt_error = Some("xrt-smi binary not found in PATH".to_string());
        }
    }

    NpuStackDiagnostics {
        accel_device_present,
        flm_installed,
        flm_ready,
        flm_platform,
        flm_firmware,
        flm_models,
        xrt_smi_ok,
        xrt_device_name,
        xrt_error,
        recommended_action,
    }
}

/// RAII guard for a temporary on-demand `flm serve` process.
/// Automatically terminates the server when dropped so NPU/RAM usage returns to 0 MB.
pub struct EphemeralFlmGuard {
    child: Child,
    model: String,
    port: u16,
    load_ms: u64,
}

impl EphemeralFlmGuard {
    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn load_ms(&self) -> u64 {
        self.load_ms
    }

    /// Spawns a temporary `flm serve <model>` on a free localhost port with an 8192-token
    /// context window and waits until `/v1/models` responds HTTP 200.
    pub fn start(model: &str, power_mode: &str, startup_timeout_secs: u64) -> Result<Self> {
        Self::start_with_options(Some(model), None, power_mode, startup_timeout_secs)
    }

    /// Spawns a temporary embedding-only `flm serve -e <embed_model>` on AMD XDNA 2 NPU.
    pub fn start_embedding(
        embed_model: &str,
        power_mode: &str,
        startup_timeout_secs: u64,
    ) -> Result<Self> {
        Self::start_with_options(None, Some(embed_model), power_mode, startup_timeout_secs)
    }

    /// Spawns a temporary `flm serve <chat_model> -e <embed_model>` serving BOTH chat and
    /// embeddings on AMD XDNA 2 NPU within a single on-demand process.
    pub fn start_with_embedding(
        chat_model: &str,
        embed_model: &str,
        power_mode: &str,
        startup_timeout_secs: u64,
    ) -> Result<Self> {
        Self::start_with_options(
            Some(chat_model),
            Some(embed_model),
            power_mode,
            startup_timeout_secs,
        )
    }

    fn start_with_options(
        chat_model: Option<&str>,
        embed_model: Option<&str>,
        power_mode: &str,
        startup_timeout_secs: u64,
    ) -> Result<Self> {
        let port = pick_free_local_port()?;
        let start = Instant::now();

        let mut args: Vec<String> = vec!["serve".to_string()];
        let label = match (chat_model, embed_model) {
            (Some(c), Some(e)) => {
                let cn = c.trim().to_lowercase();
                let en = e.trim().to_lowercase();
                args.push(cn.clone());
                args.push("-e".to_string());
                args.push(en.clone());
                args.push("--ctx-len".to_string());
                args.push("8192".to_string());
                format!("{cn}+{en}")
            }
            (Some(c), None) => {
                let cn = c.trim().to_lowercase();
                args.push(cn.clone());
                args.push("--ctx-len".to_string());
                args.push("8192".to_string());
                cn
            }
            (None, Some(e)) => {
                let en = e.trim().to_lowercase();
                args.push("-e".to_string());
                args.push(en.clone());
                en
            }
            (None, None) => bail!("Either chat_model or embed_model must be provided"),
        };

        args.extend([
            "--pmode".to_string(),
            power_mode.to_string(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
            "--cors".to_string(),
            "0".to_string(),
        ]);

        let mut child = Command::new("flm")
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| {
                format!(
                    "Failed to launch on-demand `flm serve` for {label} (is fastflowlm installed?)"
                )
            })?;

        let probe_client = FlmClient::new(format!("http://127.0.0.1:{port}"), 5);
        let deadline = Duration::from_secs(startup_timeout_secs.max(10));

        loop {
            if let Some(status) = child.try_wait()? {
                bail!(
                    "On-demand `flm serve` ({label}) exited prematurely ({status}). Check `flm list --filter installed` and `recall npu-status`."
                );
            }
            if probe_client.is_healthy() {
                let load_ms = start.elapsed().as_millis() as u64;
                info!(
                    model = %label,
                    port,
                    load_ms,
                    "On-demand FastFlowLM NPU server ready"
                );
                return Ok(Self {
                    child,
                    model: label,
                    port,
                    load_ms,
                });
            }
            if start.elapsed() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                bail!(
                    "Timed out after {}s waiting for on-demand `flm serve` ({label}) on port {port}",
                    deadline.as_secs()
                );
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for EphemeralFlmGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        debug!(model = %self.model, port = self.port, "Stopped on-demand FastFlowLM NPU server");
    }
}

fn pick_free_local_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .context("Failed to bind ephemeral localhost port for on-demand FastFlowLM")?;
    Ok(listener.local_addr()?.port())
}

/// Zero-dependency HTTP/1.1 client for a local FastFlowLM (`flm serve`) OpenAI-compatible
/// server running natively on AMD XDNA 2 NPU (default `http://127.0.0.1:52625`).
#[derive(Debug, Clone)]
pub struct FlmClient {
    endpoint: String,
    timeout: Duration,
}

impl FlmClient {
    pub fn new(endpoint: impl Into<String>, timeout_secs: u64) -> Self {
        Self {
            endpoint: endpoint.into().trim_end_matches('/').to_string(),
            timeout: Duration::from_secs(timeout_secs.max(5)),
        }
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Fast health probe (`GET /v1/models`) to check if a FastFlowLM server is already listening.
    pub fn is_healthy(&self) -> bool {
        let Ok((host_port, base_path)) = parse_http_endpoint(&self.endpoint) else {
            return false;
        };
        let Ok(mut addrs) = host_port.to_socket_addrs() else {
            return false;
        };
        let Some(addr) = addrs.next() else {
            return false;
        };
        let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) else {
            return false;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_millis(400)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(400)));
        let req = format!(
            "GET {base_path}/v1/models HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n\r\n"
        );
        if stream.write_all(req.as_bytes()).is_err() {
            return false;
        }
        let mut buf = [0u8; 64];
        match stream.read(&mut buf) {
            Ok(n) if n > 0 => std::str::from_utf8(&buf[..n])
                .map(|s| s.contains(" 200 "))
                .unwrap_or(false),
            _ => false,
        }
    }

    /// Returns a ready `FlmClient`: reuses an already-running server if healthy,
    /// otherwise starts an ephemeral on-demand `flm serve` when `allow_on_demand` is true.
    pub fn ensure_ready(
        &self,
        model: &str,
        power_mode: &str,
        allow_on_demand: bool,
    ) -> Result<(FlmClient, Option<EphemeralFlmGuard>)> {
        if self.is_healthy() {
            return Ok((self.clone(), None));
        }
        if !allow_on_demand {
            bail!(
                "No FastFlowLM server running at {} (start it with `flm serve {model} --pmode {power_mode}` or enable flm.on_demand)",
                self.endpoint
            );
        }
        let guard = EphemeralFlmGuard::start(model, power_mode, 45)?;
        let ephemeral = FlmClient::new(
            format!("http://127.0.0.1:{}", guard.port()),
            self.timeout.as_secs(),
        );
        Ok((ephemeral, Some(guard)))
    }

    /// Returns a ready `FlmClient` for embedding-only operations (`recall embed`, `recall search --semantic`).
    pub fn ensure_embedding_ready(
        &self,
        embed_model: &str,
        power_mode: &str,
        allow_on_demand: bool,
    ) -> Result<(FlmClient, Option<EphemeralFlmGuard>)> {
        if self.is_healthy() {
            // Probe whether the already-running server has an embedding model loaded
            if self.embed(embed_model, "ping").is_ok() {
                return Ok((self.clone(), None));
            }
        }
        if !allow_on_demand {
            bail!(
                "No FastFlowLM embedding server running at {} (start with `flm serve -e {embed_model}` or enable flm.on_demand)",
                self.endpoint
            );
        }
        let guard = EphemeralFlmGuard::start_embedding(embed_model, power_mode, 45)?;
        let ephemeral = FlmClient::new(
            format!("http://127.0.0.1:{}", guard.port()),
            self.timeout.as_secs(),
        );
        Ok((ephemeral, Some(guard)))
    }

    /// Returns a ready `FlmClient` serving both a chat model and an embedding model in one NPU session.
    pub fn ensure_chat_and_embedding_ready(
        &self,
        chat_model: &str,
        embed_model: &str,
        power_mode: &str,
        allow_on_demand: bool,
    ) -> Result<(FlmClient, Option<EphemeralFlmGuard>)> {
        if self.is_healthy() {
            return Ok((self.clone(), None));
        }
        if !allow_on_demand {
            bail!(
                "No FastFlowLM server running at {} (start with `flm serve {chat_model} -e {embed_model}`)",
                self.endpoint
            );
        }
        let guard =
            EphemeralFlmGuard::start_with_embedding(chat_model, embed_model, power_mode, 60)?;
        let ephemeral = FlmClient::new(
            format!("http://127.0.0.1:{}", guard.port()),
            self.timeout.as_secs(),
        );
        Ok((ephemeral, Some(guard)))
    }

    /// Computes a dense embedding vector via `/v1/embeddings` on AMD XDNA 2 NPU.
    pub fn embed(&self, model: &str, input: &str) -> Result<Vec<f32>> {
        let model_norm = model.trim().to_lowercase();
        let body = json!({
            "model": model_norm,
            "input": input
        });
        let resp = self.post_json("/v1/embeddings", &body)?;
        extract_embedding_vector(&resp)
    }

    /// Computes a retrieval query embedding formatted for EmbeddingGemma.
    pub fn embed_query(&self, model: &str, query: &str) -> Result<Vec<f32>> {
        let formatted = format!("task: search result | query: {}", query.trim());
        self.embed(model, &formatted)
    }

    /// Computes a document embedding formatted for EmbeddingGemma (safe length cap).
    pub fn embed_document(&self, model: &str, title: &str, body: &str) -> Result<Vec<f32>> {
        let clean_title: String = title.trim().chars().take(160).collect();
        let clean_body: String = body
            .lines()
            .map(str::trim)
            .filter(|l| l.chars().filter(|c| c.is_alphanumeric()).count() >= 4)
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(1800)
            .collect();
        let formatted = format!("title: {clean_title} | text: {clean_body}");
        self.embed(model, &formatted)
    }

    /// Sends a text chat completion request to FastFlowLM (`/v1/chat/completions`).
    pub fn chat_completion(
        &self,
        model: &str,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<String> {
        self.chat_completion_with_tokens(model, system_prompt, user_prompt, 1024)
    }

    /// Sends a text chat completion request with an explicit `max_tokens` budget.
    pub fn chat_completion_with_tokens(
        &self,
        model: &str,
        system_prompt: &str,
        user_prompt: &str,
        max_tokens: u32,
    ) -> Result<String> {
        let model_norm = model.trim().to_lowercase();
        let body = json!({
            "model": model_norm,
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "stream": false,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_prompt }
            ]
        });
        let resp = self.post_json("/v1/chat/completions", &body)?;
        extract_chat_content(&resp)
    }

    /// Sends an RGB screenshot ROI to a FastFlowLM Vision-Language Model (e.g. `qwen3.5:4b`)
    /// running natively on AMD XDNA 2 NPU to extract readable prose text.
    pub fn vision_ocr(&self, model: &str, img: &RgbImage) -> Result<String> {
        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .context("Failed to encode ROI image as PNG for FastFlowLM VLM")?;
        let data_url = format!("data:image/png;base64,{}", encode_base64(&png_bytes));

        let body = json!({
            "model": model,
            "temperature": 0.0,
            "stream": false,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a precise OCR engine. Transcribe only the visible human-readable text in the screenshot accurately (preserving Turkish characters çğışöüÇĞİŞÖÜ). Do not add commentary."
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Transcribe all visible readable text from this window screenshot." },
                        { "type": "image_url", "image_url": { "url": data_url } }
                    ]
                }
            ]
        });

        let resp = self.post_json("/v1/chat/completions", &body)?;
        extract_chat_content(&resp)
    }

    fn post_json(&self, path: &str, payload: &Value) -> Result<Value> {
        let (host_port, base_path) = parse_http_endpoint(&self.endpoint)?;
        let full_path = format!("{base_path}{path}");
        let body_str = serde_json::to_string(payload)?;

        let mut stream = TcpStream::connect(&host_port).with_context(|| {
            format!(
                "Cannot connect to FastFlowLM server at {} (start it with: `flm serve qwen3.5:4b --pmode balanced`)",
                self.endpoint
            )
        })?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;

        let req = format!(
            "POST {full_path} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nAccept: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body_str}",
            body_str.len()
        );
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw)?;

        let (status, resp_body) = parse_http_response(&raw)?;
        if !(200..300).contains(&status) {
            let preview = String::from_utf8_lossy(&resp_body);
            bail!("FastFlowLM HTTP {status}: {}", preview.trim());
        }

        serde_json::from_slice(&resp_body)
            .context("Failed to parse JSON response from FastFlowLM server")
    }
}

/// Native AMD XDNA 2 NPU Vision-Language OCR backend backed by FastFlowLM (`flm serve`).
pub struct FlmVlmOcrEngine {
    client: FlmClient,
    model: String,
}

impl FlmVlmOcrEngine {
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>, timeout_secs: u64) -> Self {
        let endpoint_str = endpoint.into();
        let model_str = model.into();
        info!(
            endpoint = %endpoint_str,
            model = %model_str,
            "Initialized FastFlowLM XDNA 2 NPU VLM OCR engine"
        );
        Self {
            client: FlmClient::new(endpoint_str, timeout_secs),
            model: model_str,
        }
    }
}

impl OcrEngine for FlmVlmOcrEngine {
    fn backend(&self) -> ExecutionBackend {
        ExecutionBackend::FastFlowLmNpu
    }

    fn recognize_rgb(&mut self, img: &RgbImage) -> Result<OcrResult> {
        let start = Instant::now();
        let text = self.client.vision_ocr(&self.model, img)?;
        let elapsed_ms = start.elapsed().as_millis() as u64;
        debug!(
            elapsed_ms,
            chars = text.len(),
            model = %self.model,
            "Completed FastFlowLM XDNA 2 NPU VLM OCR"
        );
        Ok(OcrResult {
            text,
            boxes: Vec::new(),
            backend: ExecutionBackend::FastFlowLmNpu,
            elapsed_ms,
        })
    }
}

fn extract_chat_content(resp: &Value) -> Result<String> {
    let content = resp["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| anyhow!("Missing choices[0].message.content in FastFlowLM response"))?;
    Ok(strip_think_tags(content).trim().to_string())
}

fn extract_embedding_vector(resp: &Value) -> Result<Vec<f32>> {
    let arr = resp["data"][0]["embedding"]
        .as_array()
        .ok_or_else(|| anyhow!("Missing data[0].embedding array in FastFlowLM response"))?;
    let mut vec = Vec::with_capacity(arr.len());
    for v in arr {
        let f = v
            .as_f64()
            .ok_or_else(|| anyhow!("Non-numeric value inside embedding vector"))?;
        vec.push(f as f32);
    }
    if vec.is_empty() {
        bail!("Empty embedding vector returned by FastFlowLM");
    }
    Ok(vec)
}

/// Strips optional `<think>...</think>` reasoning blocks emitted by Qwen3/3.5 models.
pub fn strip_think_tags(raw: &str) -> String {
    let mut s = raw.to_string();
    while let Some(start) = s.find("<think>") {
        if let Some(end) = s[start..].find("</think>") {
            s.replace_range(start..(start + end + "</think>".len()), "");
        } else {
            break;
        }
    }
    s
}

fn parse_http_endpoint(endpoint: &str) -> Result<(String, String)> {
    let stripped = endpoint
        .strip_prefix("http://")
        .ok_or_else(|| anyhow!("FastFlowLM endpoint must start with http:// (got '{endpoint}')"))?;
    let (host_port, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, ""),
    };
    let host_port = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    Ok((host_port, path.trim_end_matches('/').to_string()))
}

fn parse_http_response(raw: &[u8]) -> Result<(u16, Vec<u8>)> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| anyhow!("Malformed HTTP response from FastFlowLM"))?;
    let header_str = std::str::from_utf8(&raw[..sep])
        .context("Non-UTF8 HTTP response headers from FastFlowLM")?;
    let mut lines = header_str.lines();
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| anyhow!("Invalid HTTP status line: '{status_line}'"))?;

    let is_chunked = lines.any(|l| {
        let lower = l.to_ascii_lowercase();
        lower.starts_with("transfer-encoding:") && lower.contains("chunked")
    });

    let body_slice = &raw[sep + 4..];
    let body = if is_chunked {
        decode_chunked(body_slice)?
    } else {
        body_slice.to_vec()
    };
    Ok((status, body))
}

fn decode_chunked(mut data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(crlf) = data.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&data[..crlf])?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .with_context(|| format!("Invalid chunk size '{size_str}'"))?;
        data = &data[crlf + 2..];
        if size == 0 {
            break;
        }
        if data.len() < size {
            bail!("Truncated HTTP chunked body");
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size..];
        if data.starts_with(b"\r\n") {
            data = &data[2..];
        }
    }
    Ok(out)
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_base64_and_strips_think_blocks() {
        assert_eq!(encode_base64(b"npu"), "bnB1");
        assert_eq!(encode_base64(b"xdna"), "eGRuYQ==");
        let cleaned = strip_think_tags("<think>internal reasoning</think>\nCevap hazır.");
        assert_eq!(cleaned.trim(), "Cevap hazır.");
    }

    #[test]
    fn parses_chunked_http_response() {
        let raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n7\r\n{\"ok\":1\r\n1\r\n}\r\n0\r\n\r\n";
        let (status, body) = parse_http_response(raw).unwrap();
        assert_eq!(status, 200);
        assert_eq!(body, b"{\"ok\":1}");
    }

    #[test]
    fn extracts_embedding_vector_from_openai_json() {
        let payload = json!({
            "object": "list",
            "data": [{ "object": "embedding", "index": 0, "embedding": [0.25, -0.5, 0.75] }]
        });
        let vec = extract_embedding_vector(&payload).unwrap();
        assert_eq!(vec, vec![0.25, -0.5, 0.75]);
    }
}
