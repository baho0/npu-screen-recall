mod rag;
mod tui;

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use chrono::Utc;
use clap::{Parser, Subcommand};
use recall_core::SearchQuery;
use recall_core::code_filter::CodeFilter;
use recall_core::config::Config;
use recall_core::storage::Storage;
use recall_core::vector::encode_embedding_f32;
use recall_ocr::engine::{OcrEngine, OrtOcrEngine};
use recall_ocr::{FlmClient, FlmVlmOcrEngine, NpuEnvironmentStatus, probe_npu_stack};

use crate::rag::{
    AskRequest, format_local_ts, parse_time_spec, run_ask_pipeline, run_semantic_search,
};

#[derive(Debug, Parser)]
#[command(
    name = "recall",
    version,
    about = "Local Wayland + AMD NPU screen recall TUI & CLI (run bare `recall` to open TUI)"
)]
struct Cli {
    /// Optional path to config.toml
    #[arg(short, long, global = true)]
    config: Option<PathBuf>,

    /// Optional override for SQLite database path
    #[arg(long, global = true)]
    db: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Launch interactive terminal UI (default when running bare `recall`)
    Tui,

    /// Search indexed screen history using SQLite FTS5 or hybrid NPU semantic vectors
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

        /// Enable hybrid semantic search (FTS5 + AMD NPU vector cosine RRF)
        #[arg(short = 'S', long)]
        semantic: bool,

        /// Minimum cosine similarity threshold for semantic vector hits
        #[arg(long, default_value_t = 0.25)]
        min_score: f32,

        /// Disable automatic on-demand `flm serve -e` launch for --semantic
        #[arg(long)]
        no_on_demand: bool,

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

        /// Maximum number of retrieved screen sessions to pass to the NPU LLM
        #[arg(short = 'n', long, default_value_t = 3)]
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

        /// Print the retrieved screen context sent to the LLM (to stderr) for debugging
        #[arg(long)]
        show_context: bool,
    },

    /// Compute and store semantic NPU embeddings (`embed-gemma:300m`) for unembedded OCR captures
    Embed {
        /// Maximum number of unembedded records to process in this run (0 = all)
        #[arg(short = 'n', long, default_value_t = 0)]
        limit: usize,

        /// Commit batch size to SQLite WAL
        #[arg(long, default_value_t = 32)]
        batch_size: usize,

        /// Override FastFlowLM embedding model tag (defaults to flm.embed_model)
        #[arg(short, long)]
        model: Option<String>,

        /// FastFlowLM server URL
        #[arg(long)]
        flm_url: Option<String>,

        /// Disable automatic on-demand `flm serve -e` launch
        #[arg(long)]
        no_on_demand: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = Config::load_or_default(cli.config.as_deref())?;
    let db_path = cli.db.unwrap_or_else(|| cfg.resolved_db_path());

    let command = cli.command.unwrap_or(Commands::Tui);

    match command {
        Commands::Tui => tui::run_tui(&db_path, &cfg),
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
            semantic,
            min_score,
            no_on_demand,
            json,
        } => {
            let storage = Storage::open(&db_path)?;
            let now = Utc::now().timestamp();
            let since_ts = since.as_deref().map(|s| parse_time_spec(s, now)).transpose()?;
            let until_ts = until.as_deref().map(|s| parse_time_spec(s, now)).transpose()?;
            let query_str = query.join(" ");

            let results = if semantic && !query_str.trim().is_empty() {
                run_semantic_search(
                    &storage,
                    &cfg,
                    &query_str,
                    app,
                    since_ts,
                    until_ts,
                    limit,
                    min_score,
                    no_on_demand,
                    |msg| {
                        if !json {
                            eprintln!("{msg}");
                        }
                    },
                )?
            } else {
                storage.search(&SearchQuery {
                    query: query_str,
                    app_id: app,
                    since_ts,
                    until_ts,
                    limit,
                    ocr_only: false,
                })?
            };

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
                ocr_only: false,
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
            println!(
                "Database size     : {:.2} MiB",
                stats.db_size_bytes as f64 / (1024.0 * 1024.0)
            );
            println!("Total captures    : {}", stats.total_captures);
            println!("With OCR text     : {}", stats.captures_with_ocr);
            println!(
                "With embeddings   : {} / {}",
                stats.captures_with_embedding, stats.captures_with_ocr
            );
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
            println!(
                "AMD XDNA /dev/accel/accel0 : {}",
                if stack.accel_device_present {
                    "OK"
                } else {
                    "MISSING"
                }
            );
            println!(
                "XRT (xrt-smi examine)      : {}",
                if stack.xrt_smi_ok {
                    format!(
                        "OK ({})",
                        stack.xrt_device_name.as_deref().unwrap_or("NPU")
                    )
                } else {
                    format!(
                        "ERROR ({})",
                        stack.xrt_error.as_deref().unwrap_or("unknown")
                    )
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
                println!(
                    "FastFlowLM NPU Models      : {}",
                    stack.flm_models.join(", ")
                );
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
            show_context,
        } => {
            let req = AskRequest {
                question: question.join(" "),
                query_override: query,
                app,
                since,
                limit,
                model_override: model,
                flm_url_override: flm_url,
                no_on_demand,
            };
            let resp = run_ask_pipeline(&db_path, &cfg, &req, |msg| eprintln!("{msg}"))?;
            if show_context {
                eprintln!(
                    "--- RETRIEVED CONTEXT ---\n{}-------------------------",
                    resp.retrieved_context
                );
            }
            println!("{}", resp.answer);
            Ok(())
        }
        Commands::Embed {
            limit,
            batch_size,
            model,
            flm_url,
            no_on_demand,
        } => {
            let mut storage = Storage::open(&db_path)?;
            let fetch_cap = if limit == 0 { 100_000 } else { limit };
            let pending: Vec<(i64, String, String, String)> = storage
                .list_unembedded_ocr_records(fetch_cap)?
                .into_iter()
                .filter(|(_, app_id, title, _)| {
                    !cfg.is_app_blacklisted(app_id) && !cfg.is_title_blacklisted(title)
                })
                .collect();

            if pending.is_empty() {
                println!("All non-blacklisted OCR captures already have semantic embeddings.");
                return Ok(());
            }

            let embed_model = model
                .unwrap_or_else(|| cfg.flm.embed_model.clone())
                .trim()
                .to_lowercase();
            let endpoint = flm_url.unwrap_or_else(|| cfg.flm.endpoint.clone());
            let base_client = FlmClient::new(endpoint, cfg.flm.timeout_secs);
            let allow_on_demand = cfg.flm.on_demand && !no_on_demand;

            if !base_client.is_healthy() && allow_on_demand {
                eprintln!("[npu] Loading {embed_model} on AMD XDNA 2 NPU (on-demand)...");
            }
            let (client, guard) = base_client.ensure_embedding_ready(
                &embed_model,
                &cfg.flm.power_mode,
                allow_on_demand,
            )?;

            let total = pending.len();
            let bsize = batch_size.max(1);
            let start = std::time::Instant::now();
            let mut embedded_count = 0usize;
            let mut failed_count = 0usize;
            let mut batch: Vec<(i64, Vec<u8>)> = Vec::with_capacity(bsize);

            eprintln!("[embed] Computing {total} NPU embeddings with {embed_model}...");
            for (idx, (id, _app_id, title, ocr_text)) in pending.into_iter().enumerate() {
                match client.embed_document(&embed_model, &title, &ocr_text) {
                    Ok(vec) => {
                        batch.push((id, encode_embedding_f32(&vec)));
                        embedded_count += 1;
                    }
                    Err(e) => {
                        failed_count += 1;
                        eprintln!("[embed] Warning: failed id={id}: {e}");
                    }
                }
                if batch.len() >= bsize {
                    storage.update_embeddings_batch(&batch)?;
                    batch.clear();
                    eprintln!(
                        "[embed] Progress: {}/{} ({:.1}s elapsed)",
                        idx + 1,
                        total,
                        start.elapsed().as_secs_f64()
                    );
                }
            }
            if !batch.is_empty() {
                storage.update_embeddings_batch(&batch)?;
            }

            drop(guard);
            let secs = start.elapsed().as_secs_f64();
            let rate = if secs > 0.0 {
                embedded_count as f64 / secs
            } else {
                0.0
            };
            println!(
                "Embedded {embedded_count}/{total} capture(s) in {secs:.1}s ({rate:.1} docs/s, failed={failed_count}). NPU memory unloaded."
            );
            Ok(())
        }
    }
}
