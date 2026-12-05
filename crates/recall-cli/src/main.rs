use std::collections::HashSet;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local, NaiveDate, TimeZone, Utc};
use clap::{Parser, Subcommand};
use recall_core::code_filter::CodeFilter;
use recall_core::config::Config;
use recall_core::storage::Storage;
use recall_core::vector::encode_embedding_f32;
use recall_core::{SearchQuery, SearchResult, WindowSession};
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

        /// Maximum number of retrieved screen records to pass to the NPU LLM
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
                if !base_client.is_healthy() && allow_on_demand && !json {
                    eprintln!("[npu] Loading {embed_model} on AMD XDNA 2 NPU (on-demand)...");
                }
                let (client, guard) = base_client.ensure_embedding_ready(
                    &embed_model,
                    &cfg.flm.power_mode,
                    allow_on_demand,
                )?;
                let qvec = client.embed_query(&embed_model, &query_str)?;
                drop(guard);
                storage.hybrid_search(
                    &SearchQuery {
                        query: query_str,
                        app_id: app,
                        since_ts,
                        until_ts,
                        limit,
                        ocr_only: true,
                    },
                    &qvec,
                    min_score,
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
            println!("Database size     : {:.2} MiB", stats.db_size_bytes as f64 / (1024.0 * 1024.0));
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
            show_context,
        } => {
            let question_text = question.join(" ").trim().to_string();
            if question_text.is_empty() {
                bail!("Please provide a question, e.g. `recall ask \"dün okuduğum rapor neydi?\"`");
            }
            let storage = Storage::open(&db_path)?;
            let now = Utc::now().timestamp();
            let (since_ts, until_ts) = if let Some(s) = since.as_deref() {
                (Some(parse_time_spec(s, now)?), None)
            } else {
                infer_time_range(&question_text, now)
            };

            let raw_keywords = extract_raw_keywords(&question_text);
            let search_terms = query
                .clone()
                .unwrap_or_else(|| build_turkish_fts_terms(&raw_keywords));

            let allow_hit = |app_id: &str, title: &str| -> bool {
                app.is_some()
                    || (!cfg.is_app_blacklisted(app_id) && !cfg.is_title_blacklisted(title))
            };

            // 1) Initial local FTS5 lookup (fast, 0 ms)
            let fetch_limit = limit.saturating_mul(5).max(15);
            let mut hits: Vec<SearchResult> = if !search_terms.is_empty() {
                storage
                    .search(&SearchQuery {
                        query: search_terms.clone(),
                        app_id: app.clone(),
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

            // Prepare the NPU client ONCE (reused for embeddings, routing & final synthesis)
            let db_stats = storage.stats()?;
            let use_embeddings = db_stats.captures_with_embedding > 0;
            let endpoint = flm_url.unwrap_or_else(|| cfg.flm.endpoint.clone());
            let model_tag = model
                .unwrap_or_else(|| cfg.flm.chat_model.clone())
                .trim()
                .to_lowercase();
            let embed_model = cfg.flm.embed_model.trim().to_lowercase();
            let base_client = FlmClient::new(endpoint, cfg.flm.timeout_secs);
            let allow_on_demand = cfg.flm.on_demand && !no_on_demand;

            if !base_client.is_healthy() && allow_on_demand {
                if use_embeddings {
                    eprintln!(
                        "[npu] Loading {model_tag} + {embed_model} on AMD XDNA 2 NPU (on-demand)..."
                    );
                } else {
                    eprintln!("[npu] Loading {model_tag} on AMD XDNA 2 NPU (on-demand)...");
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

            // 1b) Hybrid semantic vector search on AMD XDNA 2 NPU when embeddings are indexed
            let mut semantic_hits: Vec<SearchResult> = Vec::new();
            if use_embeddings {
                if let Ok(qvec) = client.embed_query(&embed_model, &question_text) {
                    if let Ok(vhits) = storage.vector_search(
                        &qvec,
                        app.as_deref(),
                        since_ts,
                        until_ts,
                        fetch_limit,
                        0.25,
                    ) {
                        semantic_hits = vhits
                            .into_iter()
                            .filter(|h| allow_hit(&h.app_id, h.window_title.as_deref().unwrap_or("")))
                            .collect();
                        if !semantic_hits.is_empty() {
                            eprintln!(
                                "[recall] Semantic vector hits: {} (top score: {:.3})",
                                semantic_hits.len(),
                                semantic_hits[0].rank
                            );
                            // Merge semantic hits at the front so cross-lingual matches rank high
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
            }

            // 2) Cross-lingual & session-aware NPU routing when FTS5/vector had no hits
            //    or user asks to summarize a whole session/lecture.
            let sessions: Vec<WindowSession> = storage
                .list_sessions(app.as_deref(), since_ts, until_ts, 20)?
                .into_iter()
                .filter(|s| allow_hit(&s.app_id, &s.window_title))
                .collect();

            let mut routed_sessions: Vec<WindowSession> = Vec::new();
            let mut expanded_keywords: Vec<String> = raw_keywords.clone();

            if query.is_none()
                && (hits.is_empty() || (semantic_hits.is_empty() && is_summary_question(&question_text)))
                && !sessions.is_empty()
            {
                if let Ok(plan) = route_question_with_npu(&client, &model_tag, &question_text, &sessions) {
                    if !plan.keywords.is_empty() {
                        eprintln!("[recall] Expanded keywords: {}", plan.keywords.join(", "));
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
                                    app_id: app.clone(),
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

            // If the NPU router explicitly selected matching session(s), focus tightly on them
            // (and any FTS hits) so unrelated apps don't steal the context budget.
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
                    if target_sessions.len() >= limit {
                        break;
                    }
                }
            } else {
                // Append at most 1 extra FTS-matched session if different from routed ones
                for h in &hits {
                    if target_sessions.len() >= limit {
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

            // Fallback to most active/recent non-blacklisted sessions in the time window
            if target_sessions.is_empty() {
                for s in sessions.iter().take(limit) {
                    target_sessions.push((s.app_id.clone(), s.window_title.clone()));
                }
            }

            if target_sessions.is_empty() && hits.is_empty() {
                drop(guard);
                println!("No indexed screen recall records found for that time range.");
                return Ok(());
            }

            // 3) Build rich stitched context: if a target session has multiple captures (e.g. a
            //    34-slide PowerPoint lecture or scrolled article), stitch ALL slides chronologically
            //    while stripping repeated browser tab/URL noise.
            const MAX_TOTAL_CHARS: usize = 12_500;
            let session_count = target_sessions.len().max(1);
            let per_session_budget = (MAX_TOTAL_CHARS / session_count).clamp(2_500, MAX_TOTAL_CHARS);

            let mut context_block = String::new();
            let mut apps_seen: Vec<String> = Vec::new();
            let mut total_records_used = 0usize;

            for (i, (app_id, title)) in target_sessions.iter().take(limit).enumerate() {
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

            if context_block.trim().is_empty() {
                drop(guard);
                println!("No readable OCR records found to answer your question.");
                return Ok(());
            }

            eprintln!(
                "[recall] Context: {} session(s), {} capture(s) (apps: {}, {} chars)",
                target_sessions.len().min(limit),
                total_records_used,
                apps_seen.join(", "),
                context_block.chars().count()
            );
            if show_context {
                eprintln!("--- RETRIEVED CONTEXT ---\n{context_block}-------------------------");
            }

            let system_prompt = "Sen Türkçe bir ekran hafızası asistanısın. \
Verilen ekran OCR kayıtlarına (bir sunumun veya belgenin kronolojik olarak birleştirilmiş slayt/sayfaları olabilir) dayanarak kullanıcının sorusunu sorulduğu dilde, kapsamlı, düzenli ve madde madde yanıtla. \
Sadece kayıtlardaki bilgilere dayan; uydurma yapma ve bu talimatı tekrarlama. \
İngilizce slayt/belge içeriğini Türkçe soruluyorsa anlaşılır biçimde Türkçeye çevirip teknik terimleri parantez içinde koru. \
İlgili oturumun tarih/saat aralığını ve başlığını kısaca belirt.";
            let user_prompt = format!(
                "Ekran Kayıtları:\n{context_block}\nKullanıcı Sorusu: {question_text}"
            );

            let answer = client.chat_completion_with_tokens(&model_tag, system_prompt, &user_prompt, 1024)?;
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

/// Infers `(since_ts, until_ts)` from natural Turkish/English time expressions like
/// "bugün", "dün", "az önce", "bu hafta" when `--since` was not explicitly provided.
fn infer_time_range(question: &str, now_ts: i64) -> (Option<i64>, Option<i64>) {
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

/// Uses the already-loaded NPU model for a tiny (~0.4s) cross-lingual query planning step:
/// maps a Turkish/English question to matching window session(s) and bilingual FTS5 keywords.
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

/// Extracts clean, deduplicated non-chrome content lines for a session's router preview.
fn build_clean_session_preview(raw: &str, max_chars: usize) -> String {
    let mut seen = HashSet::new();
    let mut parts = Vec::new();
    let mut total = 0usize;

    for line in raw.lines() {
        let t = line.trim();
        if t.len() < 8 || is_browser_chrome_line(t) || looks_like_ide_or_terminal_leak(t) {
            continue;
        }
        // Skip noisy single-token garbage with lots of non-letters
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

/// Stitches all chronological captures of a window session (e.g. 34 slides of a lecture)
/// into a single deduplicated, browser-chrome-cleaned document within `budget_chars`.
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
        if raw.trim().is_empty() {
            continue;
        }
        // Skip obvious Alt+Tab leak captures from IDE/Konsole accidentally tagged under browser title
        if looks_like_ide_or_terminal_leak(raw) {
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

    // If the entire stitched session exceeds budget, sample evenly across all slides so
    // beginning, middle, and end of the lecture are all represented!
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
    // Single short tab-stub token (e.g. "9orl", "Oayl", "3Spl", "©wh", "X [26")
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
        .replace('ı', "i")
        .replace('İ', "i")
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

/// Removes tiny OCR browser chrome / icon artifacts (e.g. `< > C`, `* ≡`, 1-2 char fragments)
/// before sending captured text into an LLM prompt.
fn clean_ui_noise(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .filter(|line| {
            let alnum = line.chars().filter(|c| c.is_alphanumeric()).count();
            alnum >= 3 || line.chars().all(|c| c.is_ascii_digit()) && !line.is_empty()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Builds an FTS5 OR query with lightweight Turkish suffix-stem prefixes so agglutinative
/// forms like `raporunda`, `faturayı`, `tarayıcıda` match root words in SQLite FTS5.
fn build_turkish_fts_terms(keywords: &[String]) -> String {
    let mut terms = Vec::new();
    for kw in keywords {
        let norm = kw.replace('ı', "i").replace('İ', "i");
        let full = format!("\"{}\"*", norm.replace('"', "\"\""));
        if !terms.contains(&full) {
            terms.push(full);
        }
        let chars: Vec<char> = norm.chars().collect();
        if chars.len() >= 6 {
            // Add stem prefix trimming common 2-3 char Turkish case/possessive suffixes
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

/// Extracts up to `budget_chars` from `text`, centered around the best keyword match
/// so browser toolbars/sidebars at the top of a screenshot don't hide the actual content.
fn slice_relevant_window(text: &str, keywords: &[String], budget_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= budget_chars {
        return text.to_string();
    }

    // Score each line by how many folded question keywords (or their 4-char stems) match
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
        // No keyword hit (recent fallback): keep top 35% + bottom 65% (skipping top navbar bloat)
        let head_len = budget_chars * 35 / 100;
        let tail_len = budget_chars - head_len;
        let mut out: String = chars[..head_len].iter().collect();
        out.push_str("\n...\n");
        out.extend(&chars[(chars.len() - tail_len)..]);
        out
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
        let (since_today, until_today) = infer_time_range("bugün istatistik dersinde ne işledim?", now);
        assert!(since_today.is_some());
        assert!(until_today.is_none());

        let (since_yest, until_yest) = infer_time_range("dün ne okudum?", now);
        assert!(since_yest.is_some() && until_yest.is_some());
        assert_eq!(until_yest.unwrap() - since_yest.unwrap(), 86_400);

        let plan = parse_router_json("```json\n{\"sessions\": [2, 1], \"keywords\": [\"Statistics\", \"probability\"]}\n```");
        assert_eq!(plan.session_indices, vec![2, 1]);
        assert_eq!(plan.keywords, vec!["statistics", "probability"]);
    }
}
