use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local, NaiveDate, TimeZone, Utc};
use recall_core::config::Config;
use recall_core::storage::Storage;
use recall_core::{SearchQuery, SearchResult, WindowSession};
use recall_ocr::FlmClient;

pub struct AskRequest {
    pub question: String,
    pub query_override: Option<String>,
    pub app: Option<String>,
    pub since: Option<String>,
    pub limit: usize,
    pub model_override: Option<String>,
    pub flm_url_override: Option<String>,
    pub no_on_demand: bool,
}

pub struct AskResponse {
    pub answer: String,
    pub context_summary: String,
    pub retrieved_context: String,
    pub model: String,
    pub cold_load_ms: Option<u64>,
    pub matched_sessions: usize,
    pub matched_captures: usize,
}

/// Executes the full hybrid NPU RAG pipeline (time inference -> FTS5 -> NPU semantic vector
/// search -> cross-lingual session router -> full-session slide stitching -> NPU synthesis).
/// Used identically by both `recall ask` (CLI) and the interactive TUI.
pub fn run_ask_pipeline<F>(
    db_path: &Path,
    cfg: &Config,
    req: &AskRequest,
    mut on_status: F,
) -> Result<AskResponse>
where
    F: FnMut(&str),
{
    let question_text = req.question.trim().to_string();
    if question_text.is_empty() {
        bail!("Please provide a question, e.g. `recall ask \"dün okuduğum rapor neydi?\"`");
    }

    let storage = Storage::open(db_path)?;
    let now = Utc::now().timestamp();
    let (since_ts, until_ts) = if let Some(s) = req.since.as_deref() {
        (Some(parse_time_spec(s, now)?), None)
    } else {
        infer_time_range(&question_text, now)
    };

    let raw_keywords = extract_raw_keywords(&question_text);
    let search_terms = req
        .query_override
        .clone()
        .unwrap_or_else(|| build_turkish_fts_terms(&raw_keywords));

    let allow_hit = |app_id: &str, title: &str| -> bool {
        req.app.is_some() || (!cfg.is_app_blacklisted(app_id) && !cfg.is_title_blacklisted(title))
    };

    // 1) Initial local FTS5 lookup
    let fetch_limit = req.limit.saturating_mul(5).max(15);
    let mut hits: Vec<SearchResult> = if !search_terms.is_empty() {
        storage
            .search(&SearchQuery {
                query: search_terms.clone(),
                app_id: req.app.clone(),
                since_ts,
                until_ts,
                limit: fetch_limit,
                ocr_only: true,
            })?
            .into_iter()
            .filter(|h| allow_hit(&h.app_id, h.window_title.as_deref().unwrap_or("")))
            .collect()
    } else {
        Vec::new()
    };

    // Prepare NPU client ONCE (reused for embeddings, routing, and final answer)
    let db_stats = storage.stats()?;
    let use_embeddings = db_stats.captures_with_embedding > 0;
    let endpoint = req
        .flm_url_override
        .clone()
        .unwrap_or_else(|| cfg.flm.endpoint.clone());
    let model_tag = req
        .model_override
        .clone()
        .unwrap_or_else(|| cfg.flm.chat_model.clone())
        .trim()
        .to_lowercase();
    let embed_model = cfg.flm.embed_model.trim().to_lowercase();
    let base_client = FlmClient::new(endpoint, cfg.flm.timeout_secs);
    let allow_on_demand = cfg.flm.on_demand && !req.no_on_demand;

    if !base_client.is_healthy() && allow_on_demand {
        if use_embeddings {
            on_status(&format!(
                "[npu] Loading {model_tag} + {embed_model} on AMD XDNA 2 NPU (on-demand)..."
            ));
        } else {
            on_status(&format!(
                "[npu] Loading {model_tag} on AMD XDNA 2 NPU (on-demand)..."
            ));
        }
    }

    let (client, guard) = if use_embeddings {
        base_client.ensure_chat_and_embedding_ready(
            &model_tag,
            &embed_model,
            &cfg.flm.power_mode,
            allow_on_demand,
        )?
    } else {
        base_client.ensure_ready(&model_tag, &cfg.flm.power_mode, allow_on_demand)?
    };

    // 1b) Hybrid semantic vector search on AMD XDNA 2 NPU when embeddings exist
    let mut semantic_hits: Vec<SearchResult> = Vec::new();
    if use_embeddings {
        on_status("[recall] Running semantic vector search on NPU...");
        if let Ok(qvec) = client.embed_query(&embed_model, &question_text)
            && let Ok(vhits) = storage.vector_search(
                &qvec,
                req.app.as_deref(),
                since_ts,
                until_ts,
                fetch_limit,
                0.25,
            )
        {
            semantic_hits = vhits
                .into_iter()
                .filter(|h| allow_hit(&h.app_id, h.window_title.as_deref().unwrap_or("")))
                .collect();
            if !semantic_hits.is_empty() {
                on_status(&format!(
                    "[recall] Semantic vector hits: {} (top score: {:.3})",
                    semantic_hits.len(),
                    semantic_hits[0].rank
                ));
                let mut merged = semantic_hits.clone();
                for h in hits {
                    if !merged.iter().any(|e| e.id == h.id) {
                        merged.push(h);
                    }
                }
                hits = merged;
            }
        }
    }

    // 2) Cross-lingual & session-aware NPU routing
    let sessions: Vec<WindowSession> = storage
        .list_sessions(req.app.as_deref(), since_ts, until_ts, 20)?
        .into_iter()
        .filter(|s| allow_hit(&s.app_id, &s.window_title))
        .collect();

    let mut routed_sessions: Vec<WindowSession> = Vec::new();
    let mut expanded_keywords: Vec<String> = raw_keywords.clone();

    if req.query_override.is_none()
        && (hits.is_empty() || (semantic_hits.is_empty() && is_summary_question(&question_text)))
        && !sessions.is_empty()
    {
        on_status("[recall] Routing cross-lingual session query on NPU...");
        if let Ok(plan) = route_question_with_npu(&client, &model_tag, &question_text, &sessions) {
            if !plan.keywords.is_empty() {
                on_status(&format!(
                    "[recall] Expanded keywords: {}",
                    plan.keywords.join(", ")
                ));
                for kw in &plan.keywords {
                    if !expanded_keywords.contains(kw) {
                        expanded_keywords.push(kw.clone());
                    }
                }
                let expanded_fts = build_turkish_fts_terms(&plan.keywords);
                if !expanded_fts.is_empty() {
                    let extra_hits = storage
                        .search(&SearchQuery {
                            query: expanded_fts,
                            app_id: req.app.clone(),
                            since_ts,
                            until_ts,
                            limit: fetch_limit,
                            ocr_only: true,
                        })?
                        .into_iter()
                        .filter(|h| allow_hit(&h.app_id, h.window_title.as_deref().unwrap_or("")));
                    for h in extra_hits {
                        if !hits.iter().any(|e| e.id == h.id) {
                            hits.push(h);
                        }
                    }
                }
            }
            for idx in plan.session_indices {
                if idx >= 1 && idx <= sessions.len() {
                    let s = sessions[idx - 1].clone();
                    if !routed_sessions
                        .iter()
                        .any(|x| x.app_id == s.app_id && x.window_title == s.window_title)
                    {
                        routed_sessions.push(s);
                    }
                }
            }
        }
    }

    let mut target_sessions: Vec<(String, String)> = Vec::new();
    for s in &routed_sessions {
        target_sessions.push((s.app_id.clone(), s.window_title.clone()));
    }
    if target_sessions.is_empty() {
        for h in &hits {
            let key = (
                h.app_id.clone(),
                h.window_title.clone().unwrap_or_default(),
            );
            if !target_sessions.contains(&key) {
                target_sessions.push(key);
            }
            if target_sessions.len() >= req.limit {
                break;
            }
        }
    } else {
        for h in &hits {
            if target_sessions.len() >= req.limit {
                break;
            }
            let key = (
                h.app_id.clone(),
                h.window_title.clone().unwrap_or_default(),
            );
            if !target_sessions.contains(&key) {
                target_sessions.push(key);
                break;
            }
        }
    }

    if target_sessions.is_empty() {
        for s in sessions.iter().take(req.limit) {
            target_sessions.push((s.app_id.clone(), s.window_title.clone()));
        }
    }

    if target_sessions.is_empty() {
        drop(guard);
        return Ok(AskResponse {
            answer: "Bu zaman aralığı için indekslenmiş ekran kaydı bulunamadı.".to_string(),
            context_summary: "0 sessions".to_string(),
            retrieved_context: String::new(),
            model: model_tag,
            cold_load_ms: None,
            matched_sessions: 0,
            matched_captures: 0,
        });
    }

    // 3) Stitch all chronological captures per selected session
    const MAX_TOTAL_CHARS: usize = 12_500;
    let session_count = target_sessions.len().min(req.limit).max(1);
    let per_session_budget = (MAX_TOTAL_CHARS / session_count).clamp(2_500, MAX_TOTAL_CHARS);

    let mut context_block = String::new();
    let mut apps_seen: Vec<String> = Vec::new();
    let mut total_records_used = 0usize;

    for (i, (app_id, title)) in target_sessions.iter().take(req.limit).enumerate() {
        let recs = storage.fetch_session_records(app_id, title, since_ts, until_ts, 80)?;
        if recs.is_empty() {
            continue;
        }
        total_records_used += recs.len();
        if !apps_seen.contains(app_id) {
            apps_seen.push(app_id.clone());
        }
        let first_ts = format_local_ts(recs.first().unwrap().timestamp);
        let last_ts = format_local_ts(recs.last().unwrap().timestamp);
        let stitched = stitch_session_records(&recs, &expanded_keywords, per_session_budget);
        let time_span = if recs.len() > 1 {
            format!("{first_ts} .. {last_ts} ({} captures)", recs.len())
        } else {
            first_ts
        };
        context_block.push_str(&format!(
            "[{idx}] {time_span} | app={app_id} | title={title}\n{stitched}\n\n",
            idx = i + 1
        ));
    }

    let context_summary = format!(
        "{} session(s), {} capture(s) (apps: {}, {} chars)",
        session_count,
        total_records_used,
        apps_seen.join(", "),
        context_block.chars().count()
    );
    on_status(&format!("[recall] Context: {context_summary}"));
    on_status(&format!("[npu] Generating answer with {model_tag}..."));

    let system_prompt = "You are a local screen recall assistant. \
Answer the user's question thoroughly, clearly, and in well-structured bullet points based strictly on the provided screen OCR records (which may contain chronologically stitched slides or pages from a presentation/document). \
Always reply in the exact same language as the user's question (for example, reply in English for English questions and in Turkish for Turkish questions, keeping technical terms in parentheses when translating). \
Never invent facts not present in the records and never repeat these instructions. \
Briefly mention the relevant session date/time range and window title.";
    let user_prompt = format!("Screen Records:\n{context_block}\nUser Question: {question_text}");

    let answer = client.chat_completion_with_tokens(&model_tag, system_prompt, &user_prompt, 1024)?;
    let cold_load_ms = guard.as_ref().map(|g| g.load_ms());
    if let Some(g) = &guard {
        on_status(&format!(
            "[npu] Done (model={}, cold_load={} ms; unloading NPU memory)",
            g.model(),
            g.load_ms()
        ));
    }
    drop(guard);

    Ok(AskResponse {
        answer,
        context_summary,
        retrieved_context: context_block,
        model: model_tag,
        cold_load_ms,
        matched_sessions: session_count,
        matched_captures: total_records_used,
    })
}

/// Runs on-demand hybrid semantic search (`FTS5` + `embed-gemma:300m` cosine RRF).
#[allow(clippy::too_many_arguments)]
pub fn run_semantic_search<F>(
    storage: &Storage,
    cfg: &Config,
    query_str: &str,
    app: Option<String>,
    since_ts: Option<i64>,
    until_ts: Option<i64>,
    limit: usize,
    min_score: f32,
    no_on_demand: bool,
    mut on_status: F,
) -> Result<Vec<SearchResult>>
where
    F: FnMut(&str),
{
    let stats = storage.stats()?;
    if stats.captures_with_embedding == 0 {
        bail!(
            "No semantic embeddings indexed yet ({} OCR captures). Run `recall embed` first.",
            stats.captures_with_ocr
        );
    }
    let embed_model = cfg.flm.embed_model.clone();
    let base_client = FlmClient::new(cfg.flm.endpoint.clone(), cfg.flm.timeout_secs);
    let allow_on_demand = cfg.flm.on_demand && !no_on_demand;
    if !base_client.is_healthy() && allow_on_demand {
        on_status(&format!(
            "[npu] Loading {embed_model} on AMD XDNA 2 NPU (on-demand)..."
        ));
    }
    let (client, guard) =
        base_client.ensure_embedding_ready(&embed_model, &cfg.flm.power_mode, allow_on_demand)?;
    on_status("[npu] Computing query embedding...");
    let qvec = client.embed_query(&embed_model, query_str)?;
    drop(guard);

    storage.hybrid_search(
        &SearchQuery {
            query: query_str.to_string(),
            app_id: app,
            since_ts,
            until_ts,
            limit,
            ocr_only: true,
        },
        &qvec,
        min_score,
    )
}

pub fn format_local_ts(unix_ts: i64) -> String {
    Local
        .timestamp_opt(unix_ts, 0)
        .single()
        .map(|dt| dt.format("%Y-%m-%d %H:%M:%S").to_string())
        .unwrap_or_else(|| unix_ts.to_string())
}

pub fn format_short_ts(unix_ts: i64) -> String {
    Local
        .timestamp_opt(unix_ts, 0)
        .single()
        .map(|dt| dt.format("%m-%d %H:%M").to_string())
        .unwrap_or_else(|| unix_ts.to_string())
}

/// Parses relative durations (`30m`, `6h`, `7d`, `2w`), RFC3339 timestamps, or `YYYY-MM-DD`.
pub fn parse_time_spec(spec: &str, now_ts: i64) -> Result<i64> {
    let s = spec.trim();
    if s.is_empty() {
        bail!("Empty time specification");
    }

    if let Some((num_part, unit)) = split_relative(s) {
        let val: i64 = num_part
            .parse()
            .with_context(|| format!("Invalid duration number in '{s}'"))?;
        let secs = match unit {
            's' => val,
            'm' => val * 60,
            'h' => val * 3600,
            'd' => val * 86_400,
            'w' => val * 7 * 86_400,
            _ => bail!("Unsupported duration unit '{unit}' in '{s}'"),
        };
        return Ok(now_ts - secs);
    }

    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Ok(dt.timestamp());
    }

    if let Ok(date) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        let naive = date.and_hms_opt(0, 0, 0).unwrap();
        let local = Local
            .from_local_datetime(&naive)
            .single()
            .unwrap_or_else(|| Utc.from_utc_datetime(&naive).with_timezone(&Local));
        return Ok(local.timestamp());
    }

    bail!("Unrecognized time spec '{s}' (expected e.g. 30m, 6h, 7d, 2w, or YYYY-MM-DD)")
}

fn split_relative(s: &str) -> Option<(&str, char)> {
    let last = s.chars().last()?;
    if matches!(last, 's' | 'm' | 'h' | 'd' | 'w') && s.len() > 1 {
        let prefix = &s[..s.len() - last.len_utf8()];
        if prefix.chars().all(|c| c.is_ascii_digit()) {
            return Some((prefix, last));
        }
    }
    None
}

#[derive(Debug, Default)]
struct RoutePlan {
    session_indices: Vec<usize>,
    keywords: Vec<String>,
}

fn is_summary_question(question: &str) -> bool {
    let f = fold_turkish_ascii(question);
    const HINTS: &[&str] = &[
        "ozetle", "isledik", "isledim", "anlatiyordu", "konu", "ders", "sunu", "slayt",
        "powerpoint", "dokuman", "rapor", "summarize", "summary", "lecture", "slides", "topics",
    ];
    HINTS.iter().any(|h| f.contains(h))
}

pub fn infer_time_range(question: &str, now_ts: i64) -> (Option<i64>, Option<i64>) {
    let f = fold_turkish_ascii(question);
    let local_now = Local
        .timestamp_opt(now_ts, 0)
        .single()
        .unwrap_or_else(Local::now);
    let today_start = local_now
        .date_naive()
        .and_hms_opt(0, 0, 0)
        .and_then(|n| Local.from_local_datetime(&n).single())
        .map(|dt| dt.timestamp())
        .unwrap_or(now_ts - 86_400);

    if f.contains("bugun") || f.contains("today") {
        return (Some(today_start), None);
    }
    if f.contains("dun") || f.contains("yesterday") {
        return (Some(today_start - 86_400), Some(today_start));
    }
    if f.contains("az once") || f.contains("son 1 saat") || f.contains("last hour") {
        return (Some(now_ts - 2 * 3600), None);
    }
    if f.contains("bu hafta") || f.contains("this week") {
        return (Some(now_ts - 7 * 86_400), None);
    }
    (None, None)
}

fn route_question_with_npu(
    client: &FlmClient,
    model_tag: &str,
    question: &str,
    sessions: &[WindowSession],
) -> Result<RoutePlan> {
    let mut catalog = String::new();
    for (i, s) in sessions.iter().take(15).enumerate() {
        let t1 = format_local_ts(s.first_timestamp);
        let t2 = format_local_ts(s.last_timestamp);
        let short_preview = build_clean_session_preview(&s.sample_preview, 220);
        catalog.push_str(&format!(
            "[{}] {}..{} | app={} | title={} | captures={} | chars={} | preview={}\n",
            i + 1,
            t1,
            t2,
            s.app_id,
            s.window_title,
            s.capture_count,
            s.total_ocr_chars,
            short_preview
        ));
    }

    let sys = "You are a bilingual (Turkish + English) search router for a local screen-recall database. \
Given a user question and a numbered list of recorded screen sessions, pick the session number(s) whose title or preview relates to the question (note: Turkish questions often refer to English slides/PDFs/websites!), and generate English + Turkish search keywords. \
Example: if user asks \"bugun fizik dersinde ne isledik?\" and session [2] has title \"PowerPoint\" with preview \"Kinematics, Velocity, Acceleration\", output ONLY: {\"sessions\":[2],\"keywords\":[\"physics\",\"kinematics\",\"velocity\",\"fizik\"]}. \
Output ONLY valid JSON with keys \"sessions\" (array of 1-based integers) and \"keywords\" (array of 4-6 lowercase English and Turkish root words).";
    let usr = format!("Sessions:\n{catalog}\nUser Question: {question}\nJSON:");

    let raw = client.chat_completion_with_tokens(model_tag, sys, &usr, 160)?;
    Ok(parse_router_json(&raw))
}

fn build_clean_session_preview(raw: &str, max_chars: usize) -> String {
    let mut seen = HashSet::new();
    let mut parts = Vec::new();
    let mut total = 0usize;

    for line in raw.lines() {
        let t = line.trim();
        if t.len() < 8 || is_browser_chrome_line(t) || looks_like_ide_or_terminal_leak(t) {
            continue;
        }
        let letters = t.chars().filter(|c| c.is_alphabetic()).count();
        if letters * 2 < t.chars().count() {
            continue;
        }
        let norm = fold_turkish_ascii(t);
        if seen.insert(norm) {
            let take = max_chars.saturating_sub(total);
            if take < 10 {
                break;
            }
            let piece: String = t.chars().take(take).collect();
            total += piece.chars().count() + 3;
            parts.push(piece);
            if total >= max_chars {
                break;
            }
        }
    }
    parts.join(" ; ")
}

fn parse_router_json(raw: &str) -> RoutePlan {
    let start = match raw.find('{') {
        Some(i) => i,
        None => return RoutePlan::default(),
    };
    let end = match raw.rfind('}') {
        Some(i) if i >= start => i,
        _ => return RoutePlan::default(),
    };
    let slice = &raw[start..=end];
    let Ok(v) = serde_json::from_str::<serde_json::Value>(slice) else {
        return RoutePlan::default();
    };

    let session_indices = v["sessions"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_u64().map(|n| n as usize))
                .collect()
        })
        .unwrap_or_default();

    let keywords = v["keywords"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str())
                .map(|s| s.trim().to_lowercase())
                .filter(|s| s.chars().count() >= 3)
                .collect()
        })
        .unwrap_or_default();

    RoutePlan {
        session_indices,
        keywords,
    }
}

fn stitch_session_records(
    recs: &[SearchResult],
    keywords: &[String],
    budget_chars: usize,
) -> String {
    if recs.len() == 1 {
        let cleaned = clean_ui_noise(recs[0].ocr_text.as_deref().unwrap_or(&recs[0].snippet));
        return slice_relevant_window(&cleaned, keywords, budget_chars);
    }

    let mut seen_lines: HashSet<String> = HashSet::new();
    let mut slide_blocks: Vec<String> = Vec::new();

    for rec in recs {
        let raw = rec.ocr_text.as_deref().unwrap_or("");
        if raw.trim().is_empty() || looks_like_ide_or_terminal_leak(raw) {
            continue;
        }

        let cleaned = clean_ui_noise(raw);
        let mut unique_lines = Vec::new();
        for line in cleaned.lines() {
            let trimmed = line.trim();
            if is_browser_chrome_line(trimmed) {
                continue;
            }
            let norm = fold_turkish_ascii(trimmed)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if norm.len() < 3 {
                continue;
            }
            if seen_lines.insert(norm) {
                unique_lines.push(trimmed);
            }
        }
        if !unique_lines.is_empty() {
            let ts = Local
                .timestamp_opt(rec.timestamp, 0)
                .single()
                .map(|dt| dt.format("%H:%M").to_string())
                .unwrap_or_default();
            slide_blocks.push(format!("({ts}) {}", unique_lines.join("\n")));
        }
    }

    if slide_blocks.is_empty() {
        return String::new();
    }

    let joined = slide_blocks.join("\n---\n");
    if joined.chars().count() <= budget_chars {
        return joined;
    }

    let per_block = (budget_chars / slide_blocks.len().max(1)).max(180);
    let mut out = String::new();
    for block in &slide_blocks {
        let piece: String = block.chars().take(per_block).collect();
        if out.chars().count() + piece.chars().count() + 6 > budget_chars {
            break;
        }
        if !out.is_empty() {
            out.push_str("\n---\n");
        }
        out.push_str(&piece);
    }
    out
}

fn looks_like_ide_or_terminal_leak(raw: &str) -> bool {
    let lower = raw.to_lowercase();
    (lower.contains("edit") && lower.contains("selection") && lower.contains("source control"))
        || (lower.contains("konsole") && lower.contains("split view") && lower.contains("new tab"))
}

fn is_browser_chrome_line(line: &str) -> bool {
    let alnum = line.chars().filter(|c| c.is_alphanumeric()).count();
    if alnum < 4 {
        return true;
    }
    let words = line.split_whitespace().count();
    if words == 1 && alnum <= 6 && !line.chars().all(|c| c.is_alphabetic()) {
        return true;
    }
    let lower = line.to_lowercase();
    if lower.contains("pluginfile.php") && line.len() < 120 {
        return true;
    }
    if lower.contains("100%+") || lower.ends_with("/104") || lower.ends_with("/ 104") {
        return true;
    }
    false
}

fn fold_turkish_ascii(s: &str) -> String {
    s.to_lowercase()
        .replace(['ı', 'İ'], "i")
        .replace('ş', "s")
        .replace('ğ', "g")
        .replace('ü', "u")
        .replace('ö', "o")
        .replace('ç', "c")
}

fn extract_raw_keywords(question: &str) -> Vec<String> {
    const STOPWORDS: &[&str] = &[
        "ne", "nedir", "neydi", "nasil", "nerede", "kim", "kime", "hangi", "hangisi", "hangileri",
        "kac", "kacta", "mi", "mu", "ve", "ile", "bir", "bu", "su", "da", "de", "icin", "dun",
        "bugun", "once", "son", "saat", "sey", "var", "vardi", "yazdi", "yazmis", "baktim",
        "gordum", "okudum", "okumustum", "yaptim", "hakkinda", "olan", "olarak", "bana", "benim",
        "soyle", "bul", "ozetle", "neler", "nelerdi", "neye", "anlatan", "anlatiyor", "dokuman",
        "belge", "sayfa", "ekran", "bunlar", "bunlardan", "onlar", "onlardan", "dosya", "what",
        "where", "when", "who", "how", "the", "was", "were", "about", "from", "with", "that",
        "this", "have", "did", "today", "yesterday", "recent", "screen",
    ];
    let mut out = Vec::new();
    for raw in question.split(|c: char| !c.is_alphanumeric()) {
        if raw.chars().count() < 3 {
            continue;
        }
        let lower = raw.to_lowercase();
        let folded = fold_turkish_ascii(&lower);
        if STOPWORDS.contains(&folded.as_str()) {
            continue;
        }
        if !out.contains(&lower) {
            out.push(lower);
        }
        if out.len() >= 12 {
            break;
        }
    }
    out
}

pub fn clean_ui_noise(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .filter(|line| {
            let alnum = line.chars().filter(|c| c.is_alphanumeric()).count();
            alnum >= 3 || (line.chars().all(|c| c.is_ascii_digit()) && !line.is_empty())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn build_turkish_fts_terms(keywords: &[String]) -> String {
    let mut terms = Vec::new();
    for kw in keywords {
        let norm = kw.replace(['ı', 'İ'], "i");
        let full = format!("\"{}\"*", norm.replace('"', "\"\""));
        if !terms.contains(&full) {
            terms.push(full);
        }
        let chars: Vec<char> = norm.chars().collect();
        if chars.len() >= 6 {
            let stem_len = (chars.len().saturating_sub(3)).max(4);
            let stem: String = chars[..stem_len].iter().collect();
            let stem_term = format!("\"{}\"*", stem.replace('"', "\"\""));
            if !terms.contains(&stem_term) {
                terms.push(stem_term);
            }
        }
    }
    terms.join(" OR ")
}

fn slice_relevant_window(text: &str, keywords: &[String], budget_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= budget_chars {
        return text.to_string();
    }

    let folded_stems: Vec<String> = keywords
        .iter()
        .map(|k| {
            let f = fold_turkish_ascii(k);
            let fc: Vec<char> = f.chars().collect();
            if fc.len() >= 6 {
                fc[..fc.len().saturating_sub(2).max(4)].iter().collect()
            } else {
                f
            }
        })
        .collect();

    let mut best_char_pos: Option<usize> = None;
    let mut best_score = 0usize;
    let mut cursor = 0usize;

    for line in text.lines() {
        let line_chars = line.chars().count();
        let lf = fold_turkish_ascii(line);
        let score = folded_stems
            .iter()
            .filter(|s| !s.is_empty() && lf.contains(s.as_str()))
            .count();
        if score > best_score {
            best_score = score;
            best_char_pos = Some(cursor + line_chars / 2);
        }
        cursor += line_chars + 1;
    }

    if let Some(center) = best_char_pos {
        let half = budget_chars / 2;
        let start = center.saturating_sub(half).min(chars.len() - budget_chars);
        let end = (start + budget_chars).min(chars.len());
        let mut out = String::new();
        if start > 0 {
            out.push_str("...\n");
        }
        out.extend(&chars[start..end]);
        if end < chars.len() {
            out.push_str("\n...");
        }
        out
    } else {
        let head_len = budget_chars * 35 / 100;
        let tail_len = budget_chars - head_len;
        let mut out: String = chars[..head_len].iter().collect();
        out.push_str("\n...\n");
        out.extend(&chars[(chars.len() - tail_len)..]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_relative_and_date_specs() {
        let now = 1_700_000_000;
        assert_eq!(parse_time_spec("7d", now).unwrap(), now - 7 * 86_400);
        assert_eq!(parse_time_spec("12h", now).unwrap(), now - 12 * 3600);
        assert_eq!(parse_time_spec("30m", now).unwrap(), now - 30 * 60);
        assert_eq!(parse_time_spec("2w", now).unwrap(), now - 14 * 86_400);
        assert!(parse_time_spec("2026-12-01", now).is_ok());
        assert!(parse_time_spec("invalid", now).is_err());
    }

    #[test]
    fn turkish_stemming_and_centered_context_window() {
        let kws = extract_raw_keywords("Faturayı hangi uygulamada gördüm?");
        let fts = build_turkish_fts_terms(&kws);
        assert!(fts.contains("\"faturayi\"*"));
        assert!(fts.contains("\"fatur\"*"));

        let mut noisy = "Bookmark1 Bookmark2 Sidebar Item\n".repeat(40);
        noisy.push_str("Asıl önemli bilgi: Fatura tutarı 1450 TL olarak ödendi.\n");
        noisy.push_str(&"Footer link extra noise\n".repeat(20));

        let sliced = slice_relevant_window(&noisy, &kws, 300);
        assert!(sliced.contains("1450 TL"));
    }

    #[test]
    fn infers_turkish_time_and_parses_router_json() {
        let now = 1_764_864_000;
        let (since_today, until_today) =
            infer_time_range("bugün istatistik dersinde ne işledim?", now);
        assert!(since_today.is_some());
        assert!(until_today.is_none());

        let (since_yest, until_yest) = infer_time_range("dün ne okudum?", now);
        assert!(since_yest.is_some() && until_yest.is_some());
        assert_eq!(until_yest.unwrap() - since_yest.unwrap(), 86_400);

        let plan = parse_router_json(
            "```json\n{\"sessions\": [2, 1], \"keywords\": [\"Statistics\", \"probability\"]}\n```",
        );
        assert_eq!(plan.session_indices, vec![2, 1]);
        assert_eq!(plan.keywords, vec!["statistics", "probability"]);
    }
}
