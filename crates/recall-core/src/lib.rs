pub mod code_filter;
pub mod config;
pub mod dedup;
pub mod storage;
pub mod vector;

use serde::{Deserialize, Serialize};

/// Active window geometry in logical compositor coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowGeometry {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Snapshot of the currently focused window reported by a Wayland compositor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowInfo {
    pub app_id: String,
    pub title: String,
    pub geometry: Option<WindowGeometry>,
    /// Optional compositor-specific window identifier (e.g. Hyprland address, KWin UUID).
    pub window_id: Option<String>,
}

/// A single indexed screen recall record ready to be persisted to SQLite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureRecord {
    pub timestamp: i64,
    pub app_id: String,
    pub window_title: Option<String>,
    pub ocr_text: Option<String>,
    pub simhash: Option<i64>,
    pub image_path: Option<String>,
    pub embedding: Option<Vec<u8>>,
}

/// Parameters for searching stored screen recall entries.
#[derive(Debug, Clone, Default)]
pub struct SearchQuery {
    pub query: String,
    pub app_id: Option<String>,
    pub since_ts: Option<i64>,
    pub until_ts: Option<i64>,
    pub limit: usize,
    /// When true, restricts results to records that have non-empty OCR text.
    pub ocr_only: bool,
}

/// A search hit returned from SQLite FTS5.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub id: i64,
    pub timestamp: i64,
    pub app_id: String,
    pub window_title: Option<String>,
    pub ocr_text: Option<String>,
    pub snippet: String,
    pub rank: f64,
}

/// Summary of a grouped window session (same app_id + window_title over a time span),
/// e.g. a 34-slide PowerPoint lecture or long scrolled article.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowSession {
    pub app_id: String,
    pub window_title: String,
    pub capture_count: u64,
    pub total_ocr_chars: u64,
    pub first_timestamp: i64,
    pub last_timestamp: i64,
    pub sample_preview: String,
}

/// Summary statistics for the recall database.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DbStats {
    pub total_captures: u64,
    pub captures_with_ocr: u64,
    pub captures_with_embedding: u64,
    pub distinct_apps: u64,
    pub oldest_timestamp: Option<i64>,
    pub newest_timestamp: Option<i64>,
    pub db_size_bytes: u64,
    pub top_apps: Vec<(String, u64)>,
}
