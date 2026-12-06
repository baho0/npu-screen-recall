use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub general: GeneralConfig,
    pub watcher: WatcherConfig,
    pub power: PowerConfig,
    pub capture: CaptureConfig,
    pub filter: FilterConfig,
    pub ocr: OcrConfig,
    pub flm: FlmConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FlmConfig {
    /// Local FastFlowLM server URL (`flm serve <model>`)
    pub endpoint: String,
    /// Model used for `recall ask` RAG summarization on XDNA 2 NPU
    pub chat_model: String,
    /// Multimodal VLM used when `ocr.provider = "flm-vlm"` or `recall ocr-test --vlm`
    pub vlm_model: String,
    /// Multilingual NPU embedding model for hybrid semantic search (`embed-gemma:300m`)
    pub embed_model: String,
    /// Automatically spawn a temporary `flm serve` on demand when no server is running,
    /// then unload it immediately after the response (0 MB idle LLM RAM).
    pub on_demand: bool,
    /// FastFlowLM power mode for on-demand sessions: powersaver | balanced | performance | turbo
    pub power_mode: String,
    /// Request timeout in seconds
    pub timeout_secs: u64,
}

impl Default for FlmConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:52625".to_string(),
            chat_model: "qwen3.5:4b".to_string(),
            vlm_model: "qwen3.5:4b".to_string(),
            embed_model: "embed-gemma:300m".to_string(),
            on_demand: true,
            power_mode: "balanced".to_string(),
            timeout_secs: 120,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GeneralConfig {
    pub db_path: Option<PathBuf>,
    pub retention_days: u32,
    pub batch_flush_secs: u64,
    pub batch_max_records: usize,
}

impl Default for GeneralConfig {
    fn default() -> Self {
        Self {
            db_path: None,
            retention_days: 30,
            batch_flush_secs: 15,
            batch_max_records: 32,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WatcherConfig {
    /// "auto", "kde", "hyprland", "sway"
    pub compositor: String,
    pub debounce_ms: u64,
    pub idle_timeout_secs: u64,
    pub same_window_recheck_secs: u64,
}

impl Default for WatcherConfig {
    fn default() -> Self {
        Self {
            compositor: "auto".to_string(),
            debounce_ms: 2500,
            idle_timeout_secs: 60,
            same_window_recheck_secs: 12,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PowerConfig {
    pub pause_on_battery: bool,
    pub min_battery_percent: u8,
    pub battery_debounce_multiplier: f64,
}

impl Default for PowerConfig {
    fn default() -> Self {
        Self {
            pause_on_battery: false,
            min_battery_percent: 20,
            battery_debounce_multiplier: 2.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CaptureConfig {
    /// "auto", "kwin-dbus", "wlr-screencopy", "spectacle"
    pub backend: String,
    pub dhash_threshold: u32,
    pub queue_capacity: usize,
    /// Optional global top pixels to crop from captured window ROIs (default 0)
    pub crop_top_px: u32,
    /// Per-application top-bar crop in pixels (substring match on app_id) to strip
    /// browser tab/address bars before dhash & OCR.
    pub app_crop_top_px: BTreeMap<String, u32>,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        let mut app_crop_top_px = BTreeMap::new();
        for (app, px) in [
            ("brave", 92),
            ("chromium", 92),
            ("google-chrome", 92),
            ("vivaldi", 92),
            ("firefox", 88),
            ("zen", 88),
        ] {
            app_crop_top_px.insert(app.to_string(), px);
        }
        Self {
            backend: "auto".to_string(),
            dhash_threshold: 4,
            queue_capacity: 2,
            crop_top_px: 0,
            app_crop_top_px,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FilterConfig {
    pub blacklist_apps: Vec<String>,
    pub blacklist_title_keywords: Vec<String>,
    pub enable_code_filter: bool,
    pub code_symbol_density_threshold: f32,
    pub simhash_threshold: u32,
    pub min_text_len: usize,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            blacklist_apps: vec![
                "code",
                "code-oss",
                "codium",
                "cursor",
                "antigravity",
                "zed",
                "neovim",
                "nvim",
                "vim",
                "jetbrains",
                "idea",
                "clion",
                "pycharm",
                "rustrover",
                "alacritty",
                "kitty",
                "wezterm",
                "foot",
                "konsole",
                "ghostty",
                "gnome-terminal",
                "keepassxc",
                "bitwarden",
                "1password",
                "plasmashell",
                "org.freedesktop.impl.portal",
                "org.kde.spectacle",
                "proton.vpn",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            blacklist_title_keywords: vec![
                "private browsing",
                "incognito",
                "gizli pencere",
                "password",
                "parola",
                "şifre",
                "youtube",
                "netflix",
                "twitch",
                "disney+",
                "prime video",
                "spotify",
                "new tab",
                "yeni sekme",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            enable_code_filter: true,
            code_symbol_density_threshold: 0.22,
            simhash_threshold: 6,
            min_text_len: 8,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OcrConfig {
    /// "auto", "vitisai", "cpu"
    pub provider: String,
    pub onnxruntime_dylib: Option<PathBuf>,
    pub vaip_config_path: Option<PathBuf>,
    pub vaip_cache_dir: Option<PathBuf>,
    pub det_model_path: PathBuf,
    pub rec_model_path: PathBuf,
    pub dict_path: PathBuf,
    pub det_input_width: u32,
    pub det_input_height: u32,
    pub rec_input_width: u32,
    pub rec_input_height: u32,
    pub det_threshold: f32,
    pub det_box_threshold: f32,
    pub rec_min_confidence: f32,
    pub cpu_threads: usize,
}

impl Default for OcrConfig {
    fn default() -> Self {
        Self {
            provider: "auto".to_string(),
            onnxruntime_dylib: None,
            vaip_config_path: None,
            vaip_cache_dir: None,
            det_model_path: PathBuf::from("models/ppocrv4_det.onnx"),
            rec_model_path: PathBuf::from("models/ppocr_rec_latin.onnx"),
            dict_path: PathBuf::from("models/latin_dict.txt"),
            det_input_width: 960,
            det_input_height: 640,
            rec_input_width: 960,
            rec_input_height: 48,
            det_threshold: 0.3,
            det_box_threshold: 0.5,
            rec_min_confidence: 0.55,
            cpu_threads: 2,
        }
    }
}

impl Config {
    pub fn default_config_path() -> PathBuf {
        if let Some(dirs) = ProjectDirs::from("io", "npu-screen-recall", "npu-screen-recall") {
            dirs.config_dir().join("config.toml")
        } else {
            PathBuf::from("config.toml")
        }
    }

    pub fn default_data_dir() -> PathBuf {
        if let Some(dirs) = ProjectDirs::from("io", "npu-screen-recall", "npu-screen-recall") {
            dirs.data_local_dir().to_path_buf()
        } else {
            PathBuf::from(".")
        }
    }

    pub fn resolved_db_path(&self) -> PathBuf {
        if let Some(path) = &self.general.db_path {
            return path.clone();
        }
        Self::default_data_dir().join("recall.db")
    }

    /// Resolves a model/dictionary path: prefers an existing explicit/relative path,
    /// then falls back to `~/.local/share/npu-screen-recall/<path>` for systemd service runs.
    pub fn resolve_asset_path(path: &Path) -> PathBuf {
        if path.is_absolute() || path.exists() {
            return path.to_path_buf();
        }
        let xdg_candidate = Self::default_data_dir().join(path);
        if xdg_candidate.exists() {
            return xdg_candidate;
        }
        path.to_path_buf()
    }

    pub fn resolved_vaip_cache_dir(&self) -> PathBuf {
        if let Some(path) = &self.ocr.vaip_cache_dir {
            return path.clone();
        }
        if let Some(dirs) = ProjectDirs::from("io", "npu-screen-recall", "npu-screen-recall") {
            dirs.cache_dir().join("vaip_cache")
        } else {
            PathBuf::from("models/vaip_cache")
        }
    }

    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config file: {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse config TOML: {}", path.display()))?;
        Ok(cfg)
    }

    pub fn load_or_default(explicit_path: Option<&Path>) -> Result<Self> {
        if let Some(path) = explicit_path {
            return Self::load(path);
        }
        let default_path = Self::default_config_path();
        if default_path.exists() {
            Self::load(&default_path)
        } else {
            Ok(Self::default())
        }
    }

    /// Returns true if the application should skip OCR (metadata-only recording).
    pub fn is_app_blacklisted(&self, app_id: &str) -> bool {
        let needle = app_id.trim().to_lowercase();
        if needle.is_empty() {
            return false;
        }
        self.filter.blacklist_apps.iter().any(|entry| {
            let e = entry.trim().to_lowercase();
            !e.is_empty() && (needle == e || needle.contains(&e))
        })
    }

    /// Returns true if the window title contains sensitive/private keywords.
    pub fn is_title_blacklisted(&self, title: &str) -> bool {
        let needle = title.to_lowercase();
        self.filter.blacklist_title_keywords.iter().any(|kw| {
            let k = kw.trim().to_lowercase();
            !k.is_empty() && needle.contains(&k)
        })
    }

    /// Returns the number of top pixels to crop for a given `app_id` (e.g. stripping
    /// browser tab + address bars before dhash and OCR).
    pub fn crop_top_px_for_app(&self, app_id: &str) -> u32 {
        let needle = app_id.trim().to_lowercase();
        if !needle.is_empty() {
            for (pattern, &px) in &self.capture.app_crop_top_px {
                let p = pattern.trim().to_lowercase();
                if !p.is_empty() && needle.contains(&p) {
                    return px;
                }
            }
        }
        self.capture.crop_top_px
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_config() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let example_path = manifest_dir.join("../../config.example.toml");
        let cfg = Config::load(&example_path).expect("config.example.toml should parse");
        assert_eq!(cfg.watcher.debounce_ms, 2500);
        assert_eq!(cfg.general.batch_flush_secs, 15);
        assert!(cfg.is_app_blacklisted("org.kde.konsole"));
        assert!(cfg.is_app_blacklisted("Alacritty"));
        assert!(!cfg.is_app_blacklisted("firefox"));
        assert!(cfg.is_title_blacklisted("Mozilla Firefox (Private Browsing)"));
        assert!(cfg.is_title_blacklisted("Banka Şifre Yenileme"));
        assert_eq!(cfg.crop_top_px_for_app("com.brave.Browser"), 92);
        assert_eq!(cfg.crop_top_px_for_app("firefox"), 88);
        assert_eq!(cfg.crop_top_px_for_app("org.kde.okular"), 0);
    }
}
