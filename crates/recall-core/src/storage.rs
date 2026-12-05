use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use tracing::{debug, info};

use crate::vector::{cosine_similarity_bytes, l2_normalize, rrf_fuse};
use crate::{CaptureRecord, DbStats, SearchQuery, SearchResult, WindowSession};

const SCHEMA_SQL: &str = r#"
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA temp_store = MEMORY;

CREATE TABLE IF NOT EXISTS captures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp INTEGER NOT NULL,
    app_id TEXT NOT NULL,
    window_title TEXT,
    ocr_text TEXT,
    simhash INTEGER,
    image_path TEXT,
    embedding BLOB
);

CREATE INDEX IF NOT EXISTS idx_captures_ts ON captures(timestamp);
CREATE INDEX IF NOT EXISTS idx_captures_app ON captures(app_id);

CREATE VIRTUAL TABLE IF NOT EXISTS captures_fts USING fts5(
    window_title,
    ocr_text,
    content='captures',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS captures_ai AFTER INSERT ON captures BEGIN
    INSERT INTO captures_fts(rowid, window_title, ocr_text)
    VALUES (
        new.id,
        REPLACE(REPLACE(COALESCE(new.window_title, ''), 'ı', 'i'), 'İ', 'i'),
        REPLACE(REPLACE(COALESCE(new.ocr_text, ''), 'ı', 'i'), 'İ', 'i')
    );
END;

CREATE TRIGGER IF NOT EXISTS captures_ad AFTER DELETE ON captures BEGIN
    INSERT INTO captures_fts(captures_fts, rowid, window_title, ocr_text)
    VALUES (
        'delete',
        old.id,
        REPLACE(REPLACE(COALESCE(old.window_title, ''), 'ı', 'i'), 'İ', 'i'),
        REPLACE(REPLACE(COALESCE(old.ocr_text, ''), 'ı', 'i'), 'İ', 'i')
    );
END;

CREATE TRIGGER IF NOT EXISTS captures_au AFTER UPDATE ON captures BEGIN
    INSERT INTO captures_fts(captures_fts, rowid, window_title, ocr_text)
    VALUES (
        'delete',
        old.id,
        REPLACE(REPLACE(COALESCE(old.window_title, ''), 'ı', 'i'), 'İ', 'i'),
        REPLACE(REPLACE(COALESCE(old.ocr_text, ''), 'ı', 'i'), 'İ', 'i')
    );
    INSERT INTO captures_fts(rowid, window_title, ocr_text)
    VALUES (
        new.id,
        REPLACE(REPLACE(COALESCE(new.window_title, ''), 'ı', 'i'), 'İ', 'i'),
        REPLACE(REPLACE(COALESCE(new.ocr_text, ''), 'ı', 'i'), 'İ', 'i')
    );
END;
"#;

pub struct Storage {
    conn: Connection,
    path: Option<PathBuf>,
}

impl Storage {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("Failed to create DB directory: {}", parent.display())
                })?;
            }
        }
        let conn = Connection::open(path)
            .with_context(|| format!("Failed to open SQLite DB: {}", path.display()))?;
        conn.busy_timeout(Duration::from_secs(5))?;
        let storage = Self {
            conn,
            path: Some(path.to_path_buf()),
        };
        storage.init_schema()?;
        Ok(storage)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let storage = Self { conn, path: None };
        storage.init_schema()?;
        Ok(storage)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn
            .execute_batch(SCHEMA_SQL)
            .context("Failed to initialize SQLite WAL + FTS5 schema")?;
        Ok(())
    }

    pub fn insert_batch(&mut self, records: &[CaptureRecord]) -> Result<usize> {
        if records.is_empty() {
            return Ok(0);
        }
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO captures (timestamp, app_id, window_title, ocr_text, simhash, image_path, embedding)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for rec in records {
                stmt.execute(params![
                    rec.timestamp,
                    rec.app_id,
                    rec.window_title,
                    rec.ocr_text,
                    rec.simhash,
                    rec.image_path,
                    rec.embedding,
                ])?;
            }
        }
        tx.commit()?;
        debug!(count = records.len(), "Committed capture batch to SQLite");
        Ok(records.len())
    }

    pub fn insert_one(&mut self, record: &CaptureRecord) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO captures (timestamp, app_id, window_title, ocr_text, simhash, image_path, embedding)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                record.timestamp,
                record.app_id,
                record.window_title,
                record.ocr_text,
                record.simhash,
                record.image_path,
                record.embedding,
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Returns the most recent `(simhash, ocr_text)` for an application, used for scroll dedup.
    pub fn last_ocr_for_app(&self, app_id: &str) -> Result<Option<(u64, String)>> {
        let row = self
            .conn
            .query_row(
                "SELECT simhash, ocr_text FROM captures
                 WHERE app_id = ?1 AND ocr_text IS NOT NULL AND simhash IS NOT NULL
                 ORDER BY timestamp DESC, id DESC LIMIT 1",
                params![app_id],
                |r| Ok((r.get::<_, i64>(0)? as u64, r.get::<_, String>(1)?)),
            )
            .optional()?;
        Ok(row)
    }

    /// Full-text search using SQLite FTS5 (`unicode61 remove_diacritics 2`) with optional
    /// app_id, timestamp range, and `ocr_only` filters.
    pub fn search(&self, q: &SearchQuery) -> Result<Vec<SearchResult>> {
        let limit = if q.limit == 0 { 20 } else { q.limit } as i64;
        let query_trimmed = q.query.trim();

        if query_trimmed.is_empty() {
            return self.list_recent(q.app_id.as_deref(), q.since_ts, q.until_ts, limit, q.ocr_only);
        }

        let fts_expr = build_fts_query(query_trimmed);
        let mut stmt = self.conn.prepare(
            "SELECT c.id, c.timestamp, c.app_id, c.window_title, c.ocr_text,
                    snippet(captures_fts, -1, '[', ']', '...', 18) AS snip,
                    bm25(captures_fts, 2.0, 1.0) AS rank
             FROM captures_fts
             JOIN captures c ON c.id = captures_fts.rowid
             WHERE captures_fts MATCH ?1
               AND (?2 IS NULL OR LOWER(c.app_id) LIKE '%' || LOWER(?2) || '%')
               AND (?3 IS NULL OR c.timestamp >= ?3)
               AND (?4 IS NULL OR c.timestamp <= ?4)
               AND (?5 = 0 OR (c.ocr_text IS NOT NULL AND LENGTH(TRIM(c.ocr_text)) > 0))
             ORDER BY rank ASC, c.timestamp DESC
             LIMIT ?6",
        )?;

        let ocr_flag: i64 = if q.ocr_only { 1 } else { 0 };
        let rows = stmt.query_map(
            params![fts_expr, q.app_id, q.since_ts, q.until_ts, ocr_flag, limit],
            |r| {
                let title: Option<String> = r.get(3)?;
                let ocr_text: Option<String> = r.get(4)?;
                let raw_snip: String = r.get::<_, Option<String>>(5)?.unwrap_or_default();
                let snippet = if raw_snip.trim().is_empty() {
                    title.clone().unwrap_or_default()
                } else {
                    raw_snip
                };
                Ok(SearchResult {
                    id: r.get(0)?,
                    timestamp: r.get(1)?,
                    app_id: r.get(2)?,
                    window_title: title,
                    ocr_text,
                    snippet,
                    rank: r.get(6)?,
                })
            },
        )?;

        let mut results = Vec::new();
        for row in rows {
            results.push(row?);
        }
        Ok(results)
    }

    fn list_recent(
        &self,
        app_id: Option<&str>,
        since_ts: Option<i64>,
        until_ts: Option<i64>,
        limit: i64,
        ocr_only: bool,
    ) -> Result<Vec<SearchResult>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, timestamp, app_id, window_title, ocr_text
             FROM captures
             WHERE (?1 IS NULL OR LOWER(app_id) LIKE '%' || LOWER(?1) || '%')
               AND (?2 IS NULL OR timestamp >= ?2)
               AND (?3 IS NULL OR timestamp <= ?3)
               AND (?4 = 0 OR (ocr_text IS NOT NULL AND LENGTH(TRIM(ocr_text)) > 0))
             ORDER BY timestamp DESC, id DESC
             LIMIT ?5",
        )?;

        let ocr_flag: i64 = if ocr_only { 1 } else { 0 };
        let rows = stmt.query_map(params![app_id, since_ts, until_ts, ocr_flag, limit], |r| {
            let title: Option<String> = r.get(3)?;
            let ocr_text: Option<String> = r.get(4)?;
            let snippet = ocr_text
                .as_deref()
                .map(|s| truncate_chars(s, 160))
                .filter(|s| !s.is_empty())
                .or_else(|| title.clone())
                .unwrap_or_default();
            Ok(SearchResult {
                id: r.get(0)?,
                timestamp: r.get(1)?,
                app_id: r.get(2)?,
                window_title: title,
                ocr_text,
                snippet,
                rank: 0.0,
            })
        })?;

        let mut results = Vec::new();
        for row in rows {
            results.push(row?);
        }
        Ok(results)
    }

    /// Lists distinct OCR-bearing window sessions grouped by `(app_id, window_title)`,
    /// ordered by total captured OCR volume and recency.
    pub fn list_sessions(
        &self,
        app_id: Option<&str>,
        since_ts: Option<i64>,
        until_ts: Option<i64>,
        limit: usize,
    ) -> Result<Vec<WindowSession>> {
        let lim = limit.max(1) as i64;
        let mut stmt = self.conn.prepare(
            "SELECT app_id,
                    COALESCE(window_title, '') AS title,
                    COUNT(*) AS cnt,
                    SUM(LENGTH(COALESCE(ocr_text, ''))) AS total_chars,
                    MIN(timestamp) AS first_ts,
                    MAX(timestamp) AS last_ts,
                    GROUP_CONCAT(SUBSTR(COALESCE(ocr_text, ''), 1, 450), char(10)) AS preview
             FROM captures
             WHERE ocr_text IS NOT NULL AND LENGTH(TRIM(ocr_text)) > 0
               AND (?1 IS NULL OR LOWER(app_id) LIKE '%' || LOWER(?1) || '%')
               AND (?2 IS NULL OR timestamp >= ?2)
               AND (?3 IS NULL OR timestamp <= ?3)
             GROUP BY app_id, COALESCE(window_title, '')
             ORDER BY total_chars DESC, last_ts DESC
             LIMIT ?4",
        )?;

        let rows = stmt.query_map(params![app_id, since_ts, until_ts, lim], |r| {
            let preview_raw: String = r.get::<_, Option<String>>(6)?.unwrap_or_default();
            Ok(WindowSession {
                app_id: r.get(0)?,
                window_title: r.get(1)?,
                capture_count: r.get::<_, i64>(2)? as u64,
                total_ocr_chars: r.get::<_, i64>(3)? as u64,
                first_timestamp: r.get(4)?,
                last_timestamp: r.get(5)?,
                sample_preview: preview_raw.chars().take(4000).collect(),
            })
        })?;

        let mut sessions = Vec::new();
        for row in rows {
            sessions.push(row?);
        }
        Ok(sessions)
    }

    /// Fetches all chronological OCR-bearing captures belonging to a specific
    /// `(app_id, window_title)` session within an optional time window.
    pub fn fetch_session_records(
        &self,
        app_id: &str,
        window_title: &str,
        since_ts: Option<i64>,
        until_ts: Option<i64>,
        max_rows: usize,
    ) -> Result<Vec<SearchResult>> {
        let lim = max_rows.max(1) as i64;
        let mut stmt = self.conn.prepare(
            "SELECT id, timestamp, app_id, window_title, ocr_text
             FROM captures
             WHERE app_id = ?1
               AND COALESCE(window_title, '') = ?2
               AND ocr_text IS NOT NULL AND LENGTH(TRIM(ocr_text)) > 0
               AND (?3 IS NULL OR timestamp >= ?3)
               AND (?4 IS NULL OR timestamp <= ?4)
             ORDER BY timestamp ASC, id ASC
             LIMIT ?5",
        )?;

        let rows = stmt.query_map(params![app_id, window_title, since_ts, until_ts, lim], |r| {
            let title: Option<String> = r.get(3)?;
            let ocr_text: Option<String> = r.get(4)?;
            let snippet = ocr_text
                .as_deref()
                .map(|s| truncate_chars(s, 160))
                .unwrap_or_default();
            Ok(SearchResult {
                id: r.get(0)?,
                timestamp: r.get(1)?,
                app_id: r.get(2)?,
                window_title: title,
                ocr_text,
                snippet,
                rank: 0.0,
            })
        })?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Returns `(id, app_id, window_title, ocr_text)` for OCR-bearing captures that do not yet
    /// have a stored semantic embedding vector.
    pub fn list_unembedded_ocr_records(
        &self,
        limit: usize,
    ) -> Result<Vec<(i64, String, String, String)>> {
        let lim = limit.max(1) as i64;
        let mut stmt = self.conn.prepare(
            "SELECT id, app_id, COALESCE(window_title, ''), ocr_text
             FROM captures
             WHERE ocr_text IS NOT NULL
               AND LENGTH(TRIM(ocr_text)) > 0
               AND embedding IS NULL
             ORDER BY timestamp DESC, id DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![lim], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Writes normalized `f32` embedding BLOBs in a single SQLite WAL transaction.
    pub fn update_embeddings_batch(&mut self, pairs: &[(i64, Vec<u8>)]) -> Result<usize> {
        if pairs.is_empty() {
            return Ok(0);
        }
        let tx = self.conn.transaction()?;
        {
            let mut stmt =
                tx.prepare_cached("UPDATE captures SET embedding = ?1 WHERE id = ?2")?;
            for (id, blob) in pairs {
                stmt.execute(params![blob, id])?;
            }
        }
        tx.commit()?;
        debug!(count = pairs.len(), "Updated semantic embedding batch in SQLite");
        Ok(pairs.len())
    }

    /// Semantic vector search over stored `captures.embedding` BLOBs using zero-allocation
    /// cosine similarity (dot product of L2-normalized vectors).
    pub fn vector_search(
        &self,
        query_vec: &[f32],
        app_id: Option<&str>,
        since_ts: Option<i64>,
        until_ts: Option<i64>,
        limit: usize,
        min_score: f32,
    ) -> Result<Vec<SearchResult>> {
        if query_vec.is_empty() {
            return Ok(Vec::new());
        }
        let query_norm = l2_normalize(query_vec);
        let lim = limit.max(1);

        let mut stmt = self.conn.prepare(
            "SELECT id, timestamp, app_id, window_title, ocr_text, embedding
             FROM captures
             WHERE embedding IS NOT NULL
               AND (?1 IS NULL OR LOWER(app_id) LIKE '%' || LOWER(?1) || '%')
               AND (?2 IS NULL OR timestamp >= ?2)
               AND (?3 IS NULL OR timestamp <= ?3)",
        )?;

        let mut scored: Vec<(f32, SearchResult)> = Vec::new();
        let rows = stmt.query_map(params![app_id, since_ts, until_ts], |r| {
            let blob: Vec<u8> = r.get(5)?;
            let score = cosine_similarity_bytes(&query_norm, &blob);
            if score < min_score {
                return Ok(None);
            }
            let title: Option<String> = r.get(3)?;
            let ocr_text: Option<String> = r.get(4)?;
            let snippet = ocr_text
                .as_deref()
                .map(|s| truncate_chars(s, 180))
                .filter(|s| !s.is_empty())
                .or_else(|| title.clone())
                .unwrap_or_default();
            Ok(Some((
                score,
                SearchResult {
                    id: r.get(0)?,
                    timestamp: r.get(1)?,
                    app_id: r.get(2)?,
                    window_title: title,
                    ocr_text,
                    snippet,
                    rank: score as f64,
                },
            )))
        })?;

        for row in rows {
            if let Some(hit) = row? {
                scored.push(hit);
            }
        }

        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(lim);
        Ok(scored.into_iter().map(|(_, r)| r).collect())
    }

    /// Hybrid search combining lexical SQLite FTS5 and semantic vector search via
    /// Reciprocal Rank Fusion (RRF, k = 60).
    pub fn hybrid_search(
        &self,
        q: &SearchQuery,
        query_vec: &[f32],
        min_vec_score: f32,
    ) -> Result<Vec<SearchResult>> {
        let final_limit = if q.limit == 0 { 20 } else { q.limit };
        let candidate_limit = (final_limit * 3).max(30);

        let fts_hits = if !q.query.trim().is_empty() {
            let mut fts_q = q.clone();
            fts_q.limit = candidate_limit;
            self.search(&fts_q).unwrap_or_default()
        } else {
            Vec::new()
        };

        let vec_hits = self.vector_search(
            query_vec,
            q.app_id.as_deref(),
            q.since_ts,
            q.until_ts,
            candidate_limit,
            min_vec_score,
        )?;

        let fts_ids: Vec<i64> = fts_hits.iter().map(|h| h.id).collect();
        let vec_ids: Vec<i64> = vec_hits.iter().map(|h| h.id).collect();
        let fused = rrf_fuse(&fts_ids, &vec_ids, 60.0, final_limit);

        let mut by_id: HashMap<i64, SearchResult> = HashMap::new();
        for h in vec_hits {
            by_id.insert(h.id, h);
        }
        // Prefer FTS hit when both exist so highlighted snippet is preserved
        for h in fts_hits {
            by_id.insert(h.id, h);
        }

        let mut results = Vec::with_capacity(fused.len());
        for (id, rrf_score) in fused {
            if let Some(mut hit) = by_id.remove(&id) {
                hit.rank = rrf_score;
                results.push(hit);
            }
        }
        Ok(results)
    }

    /// Deletes records older than `cutoff_unix_ts` and returns the deleted row count.
    pub fn prune_before(&mut self, cutoff_unix_ts: i64) -> Result<usize> {
        let deleted = self
            .conn
            .execute("DELETE FROM captures WHERE timestamp < ?1", params![cutoff_unix_ts])?;
        if deleted > 0 {
            info!(deleted, cutoff_unix_ts, "Pruned expired recall captures");
            let _ = self.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
        }
        Ok(deleted)
    }

    pub fn stats(&self) -> Result<DbStats> {
        let (
            total_captures,
            captures_with_ocr,
            captures_with_embedding,
            distinct_apps,
            oldest_timestamp,
            newest_timestamp,
        ): (i64, i64, i64, i64, Option<i64>, Option<i64>) = self.conn.query_row(
            "SELECT
                COUNT(*),
                SUM(CASE WHEN ocr_text IS NOT NULL AND LENGTH(TRIM(ocr_text)) > 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN embedding IS NOT NULL AND LENGTH(embedding) > 0 THEN 1 ELSE 0 END),
                COUNT(DISTINCT app_id),
                MIN(timestamp),
                MAX(timestamp)
             FROM captures",
            [],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get::<_, Option<i64>>(1)?.unwrap_or(0),
                    r.get::<_, Option<i64>>(2)?.unwrap_or(0),
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                ))
            },
        )?;

        let mut top_stmt = self.conn.prepare(
            "SELECT app_id, COUNT(*) AS cnt
             FROM captures
             GROUP BY app_id
             ORDER BY cnt DESC
             LIMIT 10",
        )?;
        let top_apps = top_stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let db_size_bytes = self
            .path
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);

        Ok(DbStats {
            total_captures: total_captures as u64,
            captures_with_ocr: captures_with_ocr as u64,
            captures_with_embedding: captures_with_embedding as u64,
            distinct_apps: distinct_apps as u64,
            oldest_timestamp,
            newest_timestamp,
            db_size_bytes,
            top_apps,
        })
    }
}

/// Buffers `CaptureRecord`s in RAM and commits them in a single SQLite WAL transaction
/// every `flush_interval` or when `max_records` is reached.
pub struct BatchWriter {
    buffer: Vec<CaptureRecord>,
    max_records: usize,
    flush_interval: Duration,
    last_flush: Instant,
}

impl BatchWriter {
    pub fn new(max_records: usize, flush_interval: Duration) -> Self {
        let cap = max_records.max(1);
        Self {
            buffer: Vec::with_capacity(cap),
            max_records: cap,
            flush_interval,
            last_flush: Instant::now(),
        }
    }

    pub fn push(&mut self, record: CaptureRecord) -> bool {
        self.buffer.push(record);
        self.should_flush()
    }

    pub fn should_flush(&self) -> bool {
        !self.buffer.is_empty()
            && (self.buffer.len() >= self.max_records
                || self.last_flush.elapsed() >= self.flush_interval)
    }

    pub fn pending_len(&self) -> usize {
        self.buffer.len()
    }

    pub fn flush(&mut self, storage: &mut Storage) -> Result<usize> {
        if self.buffer.is_empty() {
            self.last_flush = Instant::now();
            return Ok(0);
        }
        let written = storage.insert_batch(&self.buffer)?;
        self.buffer.clear();
        self.last_flush = Instant::now();
        Ok(written)
    }
}

/// Converts user search text into a safe FTS5 MATCH query.
/// Folds Turkish dotless/dotted `ı`/`İ` -> `i` to complement `unicode61 remove_diacritics 2`.
fn build_fts_query(raw: &str) -> String {
    let normalized = raw.replace('ı', "i").replace('İ', "i");
    // Allow explicit quoted phrases or boolean operators if user typed them;
    // otherwise safely quote each whitespace token with prefix matching.
    if normalized.contains('"') || normalized.contains(" OR ") || normalized.contains(" NEAR") {
        return normalized;
    }
    normalized
        .split_whitespace()
        .map(|tok| {
            let escaped = tok.replace('"', "\"\"");
            format!("\"{escaped}\"*")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let clean: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.chars().count() <= max_chars {
        clean
    } else {
        let mut out: String = clean.chars().take(max_chars).collect();
        out.push_str("...");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dedup::compute_simhash;

    #[test]
    fn wal_fts5_turkish_diacritics_and_batch_writer() {
        let mut storage = Storage::open_in_memory().expect("in-memory sqlite");
        let mut batch = BatchWriter::new(2, Duration::from_secs(60));

        let r1 = CaptureRecord {
            timestamp: 1_700_000_100,
            app_id: "firefox".into(),
            window_title: Some("Güneş Enerjisi Raporu".into()),
            ocr_text: Some("Öğleden sonra yapılan çalışma pil tüketimini ölçtü.".into()),
            simhash: Some(compute_simhash("Öğleden sonra yapılan çalışma pil tüketimini ölçtü.") as i64),
            image_path: None,
            embedding: None,
        };
        let r2 = CaptureRecord {
            timestamp: 1_700_000_200,
            app_id: "obsidian".into(),
            window_title: Some("Mimari Notlar".into()),
            ocr_text: Some("AMD XDNA 2 NPU üzerinde ONNX Runtime Vitis AI EP çalışıyor.".into()),
            simhash: Some(compute_simhash("AMD XDNA 2 NPU üzerinde ONNX Runtime Vitis AI EP çalışıyor.") as i64),
            image_path: None,
            embedding: None,
        };

        assert!(!batch.push(r1));
        assert!(batch.push(r2));
        let written = batch.flush(&mut storage).expect("flush");
        assert_eq!(written, 2);
        assert_eq!(batch.pending_len(), 0);

        // Search without Turkish diacritics should match diacritic text (`remove_diacritics 2`)
        let hits = storage
            .search(&SearchQuery {
                query: "calisma".into(),
                app_id: Some("firefox".into()),
                since_ts: Some(1_700_000_000),
                until_ts: None,
                limit: 10,
                ocr_only: false,
            })
            .expect("fts search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].app_id, "firefox");

        // Title search should also match
        let title_hits = storage
            .search(&SearchQuery {
                query: "gunes".into(),
                ..Default::default()
            })
            .expect("title search");
        assert_eq!(title_hits.len(), 1);

        // Prune older than 1_700_000_150 removes only r1 and updates FTS5 via trigger
        let deleted = storage.prune_before(1_700_000_150).expect("prune");
        assert_eq!(deleted, 1);

        let after_prune = storage
            .search(&SearchQuery {
                query: "calisma".into(),
                ..Default::default()
            })
            .expect("post-prune search");
        assert!(after_prune.is_empty());

        let stats = storage.stats().expect("stats");
        assert_eq!(stats.total_captures, 1);
        assert_eq!(stats.distinct_apps, 1);

        // Metadata-only record (ocr_text = None, e.g. blacklisted IDE/terminal) must be searchable by title
        storage
            .insert_one(&CaptureRecord {
                timestamp: 1_700_000_300,
                app_id: "org.kde.konsole".into(),
                window_title: Some("npu-screen-recall — Konsole".into()),
                ocr_text: None,
                simhash: None,
                image_path: None,
                embedding: None,
            })
            .expect("insert metadata-only");

        let meta_hits = storage
            .search(&SearchQuery {
                query: "konsole".into(),
                ..Default::default()
            })
            .expect("metadata-only title search");
        assert_eq!(meta_hits.len(), 1);
        assert!(meta_hits[0].snippet.contains("Konsole"));

        // ocr_only=true must skip metadata-only rows (e.g. konsole) and return OCR-bearing rows
        let ocr_recent = storage
            .search(&SearchQuery {
                query: String::new(),
                ocr_only: true,
                limit: 5,
                ..Default::default()
            })
            .expect("ocr_only recent");
        assert_eq!(ocr_recent.len(), 1);
        assert_eq!(ocr_recent[0].app_id, "obsidian");

        // Vector embedding backfill + hybrid RRF search
        let unembedded = storage.list_unembedded_ocr_records(10).expect("unembedded");
        assert_eq!(unembedded.len(), 1);
        let id = unembedded[0].0;
        let emb = crate::vector::encode_embedding_f32(&[0.9, 0.1, 0.0, 0.0]);
        assert_eq!(storage.update_embeddings_batch(&[(id, emb)]).unwrap(), 1);
        assert!(storage.list_unembedded_ocr_records(10).unwrap().is_empty());

        let vec_hits = storage
            .vector_search(&[1.0, 0.0, 0.0, 0.0], None, None, None, 5, 0.5)
            .expect("vector search");
        assert_eq!(vec_hits.len(), 1);
        assert_eq!(vec_hits[0].id, id);

        let hybrid = storage
            .hybrid_search(
                &SearchQuery {
                    query: "unrelated_keyword".into(),
                    limit: 5,
                    ocr_only: true,
                    ..Default::default()
                },
                &[1.0, 0.0, 0.0, 0.0],
                0.5,
            )
            .expect("hybrid search");
        assert_eq!(hybrid.len(), 1);
        assert_eq!(hybrid[0].id, id);
        assert_eq!(storage.stats().unwrap().captures_with_embedding, 1);
    }
}
