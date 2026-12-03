use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local, NaiveDate, TimeZone, Utc};
use clap::{Parser, Subcommand};
use recall_core::code_filter::CodeFilter;
use recall_core::config::Config;
use recall_core::storage::Storage;
use recall_core::SearchQuery;
use recall_ocr::engine::{OcrEngine, OrtOcrEngine};
use recall_ocr::{FlmClient, FlmVlmOcrEngine, NpuEnvironmentStatus, probe_npu_stack};

#[derive(Debug, Parser)]
#[command(
    name = "recall",
    version,
    about = "Local Wayland + AMD NPU screen recall search CLI"
)]
struct Cli {
    /// Optional path to config.toml
    #[arg(short, long, global = true)]
    config: Option<PathBuf>,

    /// Optional override for SQLite database path
    #[arg(long, global = true)]
    db: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Search indexed screen history using SQLite FTS5
    Search {
        /// Full-text search query (Turkish diacritic-insensitive)
        query: Vec<String>,

        /// Filter by application ID (substring match, e.g. "firefox", "obsidian")
        #[arg(short, long)]
        app: Option<String>,

        /// Include records since relative duration (30m, 6h, 7d, 2w) or YYYY-MM-DD
        #[arg(long)]
        since: Option<String>,

        /// Include records until relative duration or YYYY-MM-DD
        #[arg(long)]
        until: Option<String>,

        /// Maximum number of results
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,

        /// Show full OCR text instead of snippet
        #[arg(long)]
        full: bool,

        /// Output results as JSON
        #[arg(long)]
        json: bool,
    },

    /// List most recent captures
    Recent {
        #[arg(short, long)]
        app: Option<String>,

        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,

        #[arg(long)]
        json: bool,
    },

    /// Show database and indexing statistics
    Stats {
        #[arg(long)]
        json: bool,
    },

    /// Delete captures older than a duration (e.g. 30d)
    Prune {
        /// Retention cutoff (e.g. 30d, 12h, 2w)
        #[arg(long, default_value = "30d")]
        older_than: String,
    },

    /// Write a default config.toml to ~/.config/npu-screen-recall/config.toml
    InitConfig {
        /// Overwrite existing config file
        #[arg(long)]
        force: bool,
    },

    /// Run OCR inference on an image file (PP-OCR or FastFlowLM XDNA 2 NPU VLM)
    OcrTest {
        /// Path to PNG/JPEG/WebP screenshot to recognize
        image: PathBuf,

        /// Use FastFlowLM XDNA 2 NPU VLM instead of PP-OCR ONNX
        #[arg(long)]
        vlm: bool,

        /// Override FastFlowLM model tag for --vlm
        #[arg(long)]
        model: Option<String>,

        /// Disable automatic on-demand `flm serve` launch for --vlm
        #[arg(long)]
        no_on_demand: bool,

        /// Apply heuristic code block filter to recognized text
        #[arg(long)]
        filter_code: bool,

        /// Output JSON diagnostics including bounding boxes and latency
        #[arg(long)]
        json: bool,
    },

    /// Inspect AMD XDNA 2 NPU, XRT, FastFlowLM, and ONNX Runtime readiness
    NpuStatus {
        #[arg(long)]
        json: bool,
    },

    /// Ask a natural-language question over your indexed screen history using FastFlowLM (NPU)
    Ask {
        /// Question to ask about your recent screen activity
        question: Vec<String>,

        /// Optional FTS search override (defaults to keywords extracted from question)
        #[arg(short = 'q', long)]
        query: Option<String>,

        /// Filter context by application ID
        #[arg(short, long)]
        app: Option<String>,

        /// Include context since relative duration (30m, 6h, 7d) or YYYY-MM-DD
        #[arg(long)]
        since: Option<String>,

        /// Maximum number of retrieved screen records to pass to the NPU LLM
        #[arg(short = 'n', long, default_value_t = 8)]
        limit: usize,

        /// FastFlowLM model tag (defaults to flm.chat_model in config)
        #[arg(short, long)]
        model: Option<String>,

        /// FastFlowLM server URL (defaults to http://127.0.0.1:52625)
        #[arg(long)]
        flm_url: Option<String>,

        /// Disable automatic on-demand `flm serve` launch (require already-running server)
        #[arg(long)]
        no_on_demand: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = Config::load_or_default(cli.config.as_deref())?;
    let db_path = cli.db.unwrap_or_else(|| cfg.resolved_db_path());

    match cli.command {
        Commands::InitConfig { force } => {
            let path = cli.config.unwrap_or_else(Config::default_config_path);
            if path.exists() && !force {
                bail!(
                    "Config already exists at {} (use --force to overwrite)",
                    path.display()
                );
            }
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let rendered = toml::to_string_pretty(&Config::default())?;
            std::fs::write(&path, rendered)?;
            println!("Wrote default config to {}", path.display());
            Ok(())
        }
        Commands::Search {
            query,
            app,
            since,
            until,
            limit,
            full,
            json,
        } => {
            let storage = Storage::open(&db_path)?;
            let now = Utc::now().timestamp();
            let since_ts = since.as_deref().map(|s| parse_time_spec(s, now)).transpose()?;
            let until_ts = until.as_deref().map(|s| parse_time_spec(s, now)).transpose()?;

            let results = storage.search(&SearchQuery {
                query: query.join(" "),
                app_id: app,
                since_ts,
                until_ts,
                limit,
            })?;

            if json {
                println!("{}", serde_json::to_string_pretty(&results)?);
                return Ok(());
            }

            if results.is_empty() {
                println!("No matching screen recall entries found.");
                return Ok(());
            }

            for hit in results {
                let ts = format_local_ts(hit.timestamp);
                let title = hit.window_title.as_deref().unwrap_or("-");
                println!("[{ts}] ({}) {}", hit.app_id, title);
                if full {
                    if let Some(body) = &hit.ocr_text {
                        for line in body.lines() {
                            println!("    {line}");
                        }
                    }
                } else if !hit.snippet.is_empty() {
                    println!("    {}", hit.snippet.replace('\n', " "));
                }
            }
            Ok(())
        }
        Commands::Recent { app, limit, json } => {
            let storage = Storage::open(&db_path)?;
            let results = storage.search(&SearchQuery {
                query: String::new(),
                app_id: app,
                since_ts: None,
                until_ts: None,
                limit,
            })?;

            if json {
                println!("{}", serde_json::to_string_pretty(&results)?);
                return Ok(());
            }

            if results.is_empty() {
                println!("Database has no captures yet ({}).", db_path.display());
                return Ok(());
            }

            for hit in results {
                let ts = format_local_ts(hit.timestamp);
                let title = hit.window_title.as_deref().unwrap_or("-");
                println!("[{ts}] ({}) {}", hit.app_id, title);
                if !hit.snippet.is_empty() {
                    println!("    {}", hit.snippet.replace('\n', " "));
                }
            }
            Ok(())
        }
        Commands::Stats { json } => {
            let storage = Storage::open(&db_path)?;
            let stats = storage.stats()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
                return Ok(());
            }
            println!("Database path     : {}", db_path.display());
            println!("Database size     : {:.2} MiB", stats.db_size_bytes as f64 / (1024.0 * 1024.0));
            println!("Total captures    : {}", stats.total_captures);
            println!("With OCR text     : {}", stats.captures_with_ocr);
            println!("Distinct apps     : {}", stats.distinct_apps);
            if let Some(oldest) = stats.oldest_timestamp {
                println!("Oldest record     : {}", format_local_ts(oldest));
            }
            if let Some(newest) = stats.newest_timestamp {
                println!("Newest record     : {}", format_local_ts(newest));
            }
            if !stats.top_apps.is_empty() {
                println!("Top applications  :");
                for (app, count) in stats.top_apps {
                    println!("  - {app:<28} {count}");
                }
            }
            Ok(())
        }
        Commands::Prune { older_than } => {
            let mut storage = Storage::open(&db_path)?;
            let now = Utc::now().timestamp();
            let cutoff = parse_time_spec(&older_than, now)?;
            let deleted = storage.prune_before(cutoff)?;
            println!(
                "Pruned {deleted} capture(s) older than {} ({}).",
                format_local_ts(cutoff),
                older_than
            );
            Ok(())
        }
        Commands::OcrTest {
            image,
            vlm,
            model,
            no_on_demand,
            filter_code,
            json,
        } => {
            let env_status = NpuEnvironmentStatus::probe(&cfg.ocr);
            let mut _ephemeral_guard = None;
            let mut engine: Box<dyn OcrEngine> = if vlm {
                let model_tag = model.unwrap_or_else(|| cfg.flm.vlm_model.clone());
                let base_client = FlmClient::new(cfg.flm.endpoint.clone(), cfg.flm.timeout_secs);
                let allow_on_demand = cfg.flm.on_demand && !no_on_demand;
                if !base_client.is_healthy() && allow_on_demand && !json {
                    eprintln!("[npu] Loading {model_tag} on AMD XDNA 2 NPU (on-demand)...");
                }
                let (ready_client, guard) =
                    base_client.ensure_ready(&model_tag, &cfg.flm.power_mode, allow_on_demand)?;
                let endpoint = ready_client.endpoint().to_string();
                _ephemeral_guard = guard;
                Box::new(FlmVlmOcrEngine::new(
                    endpoint,
                    model_tag,
                    cfg.flm.timeout_secs,
                ))
            } else {
                Box::new(OrtOcrEngine::from_config(
                    &cfg.ocr,
                    &cfg.resolved_vaip_cache_dir(),
                )?)
            };
            let img = image::open(&image)
                .with_context(|| format!("Failed to open image {}", image.display()))?
                .to_rgb8();
            let mut res = engine.recognize_rgb(&img)?;
            if filter_code {
                let cf = CodeFilter::new(cfg.filter.code_symbol_density_threshold);
                res.text = cf.filter_text(&res.text);
            }
            if json {
                let out = serde_json::json!({
                    "env": env_status,
                    "backend": res.backend,
                    "elapsed_ms": res.elapsed_ms,
                    "boxes_count": res.boxes.len(),
                    "text": res.text,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!(
                    "Backend: {:?} | Boxes: {} | Elapsed: {} ms",
                    res.backend,
                    res.boxes.len(),
                    res.elapsed_ms
                );
                println!("--- OCR TEXT ---");
                println!("{}", res.text);
            }
            Ok(())
        }
        Commands::NpuStatus { json } => {
            let stack = probe_npu_stack();
            let ort_env = NpuEnvironmentStatus::probe(&cfg.ocr);
            if json {
                let payload = serde_json::json!({
                    "npu_stack": stack,
                    "ocr_env": ort_env,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
                return Ok(());
            }
            println!("AMD XDNA /dev/accel/accel0 : {}", if stack.accel_device_present { "OK" } else { "MISSING" });
            println!(
                "XRT (xrt-smi examine)      : {}",
                if stack.xrt_smi_ok {
                    format!("OK ({})", stack.xrt_device_name.as_deref().unwrap_or("NPU"))
                } else {
                    format!("ERROR ({})", stack.xrt_error.as_deref().unwrap_or("unknown"))
                }
            );
            println!(
                "FastFlowLM (flm validate)  : {}",
                if stack.flm_ready {
                    format!(
                        "READY (platform={}, fw={})",
                        stack.flm_platform.as_deref().unwrap_or("?"),
                        stack.flm_firmware.as_deref().unwrap_or("?")
                    )
                } else if stack.flm_installed {
                    "INSTALLED (not ready)".to_string()
                } else {
                    "NOT INSTALLED".to_string()
                }
            );
            if !stack.flm_models.is_empty() {
                println!("FastFlowLM NPU Models      : {}", stack.flm_models.join(", "));
            }
            println!(
                "ONNX Runtime library       : {}",
                ort_env
                    .onnxruntime_dylib_found
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "NOT FOUND".to_string())
            );
            println!(
                "PP-OCR models ready        : {}",
                if ort_env.models_ready() { "YES" } else { "NO" }
            );
            if let Some(action) = &stack.recommended_action {
                println!("\nRecommended Fix:\n  {action}");
            }
            Ok(())
        }
        Commands::Ask {
            question,
            query,
            app,
            since,
            limit,
            model,
            flm_url,
            no_on_demand,
        } => {
            let question_text = question.join(" ").trim().to_string();
            if question_text.is_empty() {
                bail!("Please provide a question, e.g. `recall ask \"dün okuduğum rapor neydi?\"`");
            }
            let storage = Storage::open(&db_path)?;
            let now = Utc::now().timestamp();
            let since_ts = since.as_deref().map(|s| parse_time_spec(s, now)).transpose()?;

            let search_terms = query.unwrap_or_else(|| extract_search_keywords(&question_text));
            let mut hits = if !search_terms.is_empty() {
                storage.search(&SearchQuery {
                    query: search_terms.clone(),
                    app_id: app.clone(),
                    since_ts,
                    until_ts: None,
                    limit,
                })?
            } else {
                Vec::new()
            };

            // Fallback to most recent entries if keyword FTS query returned no hits
            if hits.is_empty() {
                hits = storage.search(&SearchQuery {
                    query: String::new(),
                    app_id: app,
                    since_ts,
                    until_ts: None,
                    limit,
                })?;
            }

            if hits.is_empty() {
                println!("No indexed screen recall records found to answer your question.");
                return Ok(());
            }

            let mut context_block = String::new();
            for (i, h) in hits.iter().enumerate() {
                let ts = format_local_ts(h.timestamp);
                let title = h.window_title.as_deref().unwrap_or("-");
                let body = h
                    .ocr_text
                    .as_deref()
                    .unwrap_or(&h.snippet)
                    .chars()
                    .take(600)
                    .collect::<String>();
                context_block.push_str(&format!(
                    "[{idx}] {ts} | app={app} | title={title}\n{body}\n\n",
                    idx = i + 1,
                    app = h.app_id
                ));
            }

            let endpoint = flm_url.unwrap_or_else(|| cfg.flm.endpoint.clone());
            let model_tag = model.unwrap_or_else(|| cfg.flm.chat_model.clone());
            let base_client = FlmClient::new(endpoint, cfg.flm.timeout_secs);
            let allow_on_demand = cfg.flm.on_demand && !no_on_demand;

            if !base_client.is_healthy() && allow_on_demand {
                eprintln!("[npu] Loading {model_tag} on AMD XDNA 2 NPU (on-demand)...");
            }
            let (client, guard) =
                base_client.ensure_ready(&model_tag, &cfg.flm.power_mode, allow_on_demand)?;

            let system_prompt = "You are a private local screen-recall assistant running on AMD XDNA NPU. Answer the user's question concisely in the same language as the question using ONLY the provided screen capture records. Cite timestamps and app names when relevant. If the answer is not in the records, say so clearly.";
            let user_prompt = format!(
                "Screen Recall Context:\n{context_block}\nUser Question: {question_text}"
            );

            let answer = client.chat_completion(&model_tag, system_prompt, &user_prompt)?;
            if let Some(g) = &guard {
                eprintln!(
                    "[npu] Done (model={}, cold_load={} ms; unloading NPU memory)",
                    g.model(),
                    g.load_ms()
                );
            }
            drop(guard);
            println!("{answer}");
            Ok(())
        }
    }
}

fn extract_search_keywords(question: &str) -> String {
    const STOPWORDS: &[&str] = &[
        "ne", "nedir", "neydi", "nasil", "nasıl", "nerede", "kim", "hangi", "kac", "kaç", "mi",
        "mı", "mu", "mü", "ve", "ile", "bir", "bu", "su", "şu", "da", "de", "icin", "için",
        "dün", "bugün", "dun", "bugun", "what", "where", "when", "who", "how", "the", "was",
        "were", "about", "from", "with", "that", "this", "have", "did",
    ];
    let terms: Vec<String> = question
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 3)
        .map(|w| w.to_lowercase())
        .filter(|w| !STOPWORDS.contains(&w.as_str()))
        .take(5)
        .collect();
    if terms.is_empty() {
        String::new()
    } else {
        terms
            .into_iter()
            .map(|t| format!("\"{t}\"*"))
            .collect::<Vec<_>>()
            .join(" OR ")
    }
}

fn format_local_ts(unix_ts: i64) -> String {
    Local
        .timestamp_opt(unix_ts, 0)
        .single()
        .map(|dt| dt.format("%Y-%m-%d %H:%M:%S").to_string())
        .unwrap_or_else(|| unix_ts.to_string())
}

/// Parses relative durations (`30m`, `6h`, `7d`, `2w`), RFC3339 timestamps, or `YYYY-MM-DD`.
fn parse_time_spec(spec: &str, now_ts: i64) -> Result<i64> {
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
}
