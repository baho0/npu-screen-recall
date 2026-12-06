mod capture;
mod power_idle;
mod watcher;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use chrono::Utc;
use clap::Parser;
use image::RgbImage;
use recall_core::code_filter::CodeFilter;
use recall_core::config::Config;
use recall_core::dedup::{
    compute_dhash_rgb, compute_simhash, extract_new_lines, is_text_duplicate, is_visually_similar,
};
use recall_core::storage::{BatchWriter, Storage};
use recall_core::{CaptureRecord, WindowInfo};
use recall_ocr::engine::{DisabledOcrEngine, OcrEngine, OrtOcrEngine};
use recall_ocr::{FlmVlmOcrEngine, NpuEnvironmentStatus};
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};
use tracing_subscriber::EnvFilter;

use crate::capture::{ScreenCapturer, build_capturer, crop_top_bar};
use crate::power_idle::spawn_power_idle_monitor;
use crate::watcher::{CompositorKind, cleanup_kwin_watcher, run_watcher};

#[derive(Debug, Parser)]
#[command(name = "recalld", about = "Event-driven Wayland screen recall & AMD NPU OCR daemon")]
struct Args {
    /// Path to config.toml (defaults to ~/.config/npu-screen-recall/config.toml)
    #[arg(short, long)]
    config: Option<PathBuf>,

    /// Print hardware/environment diagnostics and exit without starting daemon
    #[arg(long)]
    check: bool,
}

struct OcrJob {
    timestamp: i64,
    window: WindowInfo,
    image: RgbImage,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,recalld=info,recall_ocr=info")),
        )
        .init();

    let args = Args::parse();
    let config = Config::load_or_default(args.config.as_deref())?;
    let db_path = config.resolved_db_path();
    let env_status = NpuEnvironmentStatus::probe(&config.ocr);
    let compositor = CompositorKind::detect(&config.watcher.compositor)?;

    info!(
        ?compositor,
        db_path = %db_path.display(),
        accel0 = env_status.accel_device_present,
        ort_dylib = ?env_status.onnxruntime_dylib_found,
        models_ready = env_status.models_ready(),
        "Starting recalld"
    );

    if args.check {
        println!("{}", serde_json::to_string_pretty(&env_status)?);
        return Ok(());
    }

    // Open SQLite WAL + FTS5 storage and apply startup retention policy
    let mut storage = Storage::open(&db_path)?;
    if config.general.retention_days > 0 {
        let cutoff = Utc::now().timestamp() - (config.general.retention_days as i64 * 86_400);
        let _ = storage.prune_before(cutoff);
    }

    // Initialize OCR engine (FastFlowLM XDNA 2 VLM, Vitis AI NPU -> CPU fallback, or Disabled)
    let ocr_engine: Box<dyn OcrEngine> = if config.ocr.provider.eq_ignore_ascii_case("flm-vlm") {
        Box::new(FlmVlmOcrEngine::new(
            config.flm.endpoint.clone(),
            config.flm.vlm_model.clone(),
            config.flm.timeout_secs,
        ))
    } else {
        match OrtOcrEngine::from_config(&config.ocr, &config.resolved_vaip_cache_dir()) {
            Ok(engine) => Box::new(engine),
            Err(err) => {
                warn!(
                    error = %err,
                    "OCR engine could not initialize (missing libonnxruntime.so or PP-OCRv4 models); running in metadata-only mode"
                );
                Box::new(DisabledOcrEngine)
            }
        }
    };

    let capturer: Arc<dyn ScreenCapturer> = Arc::from(build_capturer(&config.capture.backend, compositor)?);
    info!(
        capture_backend = capturer.name(),
        ocr_backend = ?ocr_engine.backend(),
        "Pipeline backends initialized"
    );

    // Stage 1: Power, lock & Wayland idle monitor + compositor window watcher
    let power_rx = spawn_power_idle_monitor(config.watcher.idle_timeout_secs);
    let (win_tx, mut win_rx) = mpsc::channel::<WindowInfo>(32);

    let watcher_handle = tokio::spawn(async move {
        if let Err(e) = run_watcher(compositor, win_tx).await {
            error!(error = %e, "Active window watcher exited with error");
        }
    });

    // Bounded channels:
    // - ocr_tx -> NPU/CPU blocking worker (capacity = queue_capacity, drop-stale backpressure)
    // - rec_tx -> BatchWriter storage loop
    let queue_cap = config.capture.queue_capacity.max(1);
    let (ocr_tx, mut ocr_rx) = mpsc::channel::<OcrJob>(queue_cap);
    let (rec_tx, mut rec_rx) = mpsc::channel::<CaptureRecord>(64);

    // Stage 4 + 5: Dedicated blocking OCR + CodeFilter + SimHash worker
    let filter_cfg = config.filter.clone();
    let rec_tx_ocr = rec_tx.clone();
    let ocr_worker = tokio::task::spawn_blocking(move || {
        let mut engine = ocr_engine;
        let code_filter = CodeFilter::new(filter_cfg.code_symbol_density_threshold);
        let mut last_app_text: HashMap<String, (u64, String)> = HashMap::new();

        while let Some(job) = ocr_rx.blocking_recv() {
            let res = match engine.recognize_rgb(&job.image) {
                Ok(r) => r,
                Err(e) => {
                    warn!(app_id = %job.window.app_id, error = %e, "OCR inference error");
                    continue;
                }
            };

            let raw_text = res.text.trim();
            if raw_text.is_empty() {
                // Still persist lightweight title metadata if OCR returned nothing
                let _ = rec_tx_ocr.blocking_send(CaptureRecord {
                    timestamp: job.timestamp,
                    app_id: job.window.app_id,
                    window_title: Some(job.window.title),
                    ocr_text: None,
                    simhash: None,
                    image_path: None,
                    embedding: None,
                });
                continue;
            }

            // Stage 5a: Developer-friendly code block filtering
            let cleaned = if filter_cfg.enable_code_filter {
                code_filter.filter_text(raw_text)
            } else {
                raw_text.to_string()
            };

            if cleaned.chars().count() < filter_cfg.min_text_len {
                debug!(app_id = %job.window.app_id, "Filtered OCR text below minimum length");
                continue;
            }

            // Stage 5b: SimHash + incremental line diff for scroll deduplication
            let simhash = compute_simhash(&cleaned);
            let final_text = if let Some((prev_hash, prev_text)) = last_app_text.get(&job.window.app_id) {
                if is_text_duplicate(*prev_hash, simhash, filter_cfg.simhash_threshold) {
                    debug!(app_id = %job.window.app_id, "Skipped near-duplicate OCR text (SimHash)");
                    continue;
                }
                let diff = extract_new_lines(prev_text, &cleaned);
                if diff.chars().count() < filter_cfg.min_text_len {
                    debug!(app_id = %job.window.app_id, "Skipped scroll-overlapping OCR lines");
                    continue;
                }
                diff
            } else {
                cleaned.clone()
            };

            let final_hash = compute_simhash(&final_text);
            last_app_text.insert(job.window.app_id.clone(), (simhash, cleaned));

            let record = CaptureRecord {
                timestamp: job.timestamp,
                app_id: job.window.app_id,
                window_title: Some(job.window.title),
                ocr_text: Some(final_text),
                simhash: Some(final_hash as i64),
                image_path: None,
                embedding: None,
            };

            if rec_tx_ocr.blocking_send(record).is_err() {
                break;
            }
        }
    });

    // Stage 6: Batched SQLite WAL writer (flushes every batch_flush_secs or batch_max_records)
    let flush_secs = config.general.batch_flush_secs.max(5);
    let max_records = config.general.batch_max_records.max(1);
    let retention_days = config.general.retention_days;
    let storage_worker = tokio::spawn(async move {
        let mut batch = BatchWriter::new(max_records, Duration::from_secs(flush_secs));
        let mut flush_tick = tokio::time::interval(Duration::from_secs(flush_secs));
        flush_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        let mut prune_tick = tokio::time::interval(Duration::from_secs(6 * 3600));
        prune_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        loop {
            tokio::select! {
                maybe_rec = rec_rx.recv() => {
                    match maybe_rec {
                        Some(rec) => {
                            if batch.push(rec) {
                                if let Err(e) = batch.flush(&mut storage) {
                                    error!(error = %e, "Failed to flush capture batch");
                                }
                            }
                        }
                        None => break,
                    }
                }
                _ = flush_tick.tick() => {
                    if batch.pending_len() > 0 {
                        if let Err(e) = batch.flush(&mut storage) {
                            error!(error = %e, "Periodic SQLite batch flush failed");
                        }
                    }
                }
                _ = prune_tick.tick() => {
                    if retention_days > 0 {
                        let cutoff = Utc::now().timestamp() - (retention_days as i64 * 86_400);
                        let _ = storage.prune_before(cutoff);
                    }
                }
            }
        }

        // Final flush on shutdown
        if let Err(e) = batch.flush(&mut storage) {
            error!(error = %e, "Final SQLite flush on shutdown failed");
        }
    });

    // Main event loop: debounce window switches -> pre-filter -> ROI capture + dhash -> NPU worker
    // Plus optional scroll re-check while actively reading a non-blacklisted window.
    let mut active_window: Option<WindowInfo> = None;
    let mut pending_window: Option<WindowInfo> = None;
    let debounce_sleep = tokio::time::sleep(Duration::from_secs(3600));
    tokio::pin!(debounce_sleep);
    let mut debounce_armed = false;

    let recheck_secs = config.watcher.same_window_recheck_secs;
    let mut recheck_tick = tokio::time::interval(Duration::from_secs(recheck_secs.max(1)));
    recheck_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let mut last_dhash_by_app: HashMap<String, u64> = HashMap::new();

    info!(
        same_window_recheck_secs = recheck_secs,
        "recalld event loop running (SIGINT/SIGTERM to stop)"
    );

    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                info!("SIGINT received; flushing pending captures...");
                break;
            }
            _ = sigterm.recv() => {
                info!("SIGTERM received; flushing pending captures...");
                break;
            }
            maybe_win = win_rx.recv() => {
                let Some(win) = maybe_win else {
                    warn!("Window event channel closed");
                    break;
                };
                if win.app_id.is_empty() && win.title.is_empty() {
                    continue;
                }
                active_window = Some(win.clone());
                let state = *power_rx.borrow();
                if state.should_pause(&config.power) {
                    debug!(app_id = %win.app_id, ?state, "Paused (locked/idle/low-battery); ignoring window event");
                    continue;
                }
                let delay = state.effective_debounce(&config.watcher, &config.power);
                pending_window = Some(win);
                debounce_sleep.as_mut().reset(tokio::time::Instant::now() + delay);
                debounce_armed = true;
            }
            _ = recheck_tick.tick(), if recheck_secs > 0 && !debounce_armed => {
                let Some(win) = active_window.clone() else { continue };
                let state = *power_rx.borrow();
                if state.should_pause(&config.power) {
                    continue;
                }
                // Never poll blacklisted apps (IDE/terminals/system panels)
                if config.is_app_blacklisted(&win.app_id) || config.is_title_blacklisted(&win.title) {
                    continue;
                }
                let cap = Arc::clone(&capturer);
                let win_clone = win.clone();
                let img_res = tokio::task::spawn_blocking(move || cap.capture_active_window(&win_clone)).await;
                let Ok(Ok(img)) = img_res else { continue };

                // Guard against Alt+Tab occurring while `spectacle` was taking the screenshot
                if !win_rx.is_empty() {
                    debug!(app_id = %win.app_id, "Active window changed during scroll capture; discarding frame");
                    continue;
                }

                let img = crop_top_bar(img, config.crop_top_px_for_app(&win.app_id));
                let curr_dhash = compute_dhash_rgb(&img);
                if let Some(&prev_dhash) = last_dhash_by_app.get(&win.app_id) {
                    if is_visually_similar(prev_dhash, curr_dhash, config.capture.dhash_threshold) {
                        continue;
                    }
                }
                last_dhash_by_app.insert(win.app_id.clone(), curr_dhash);
                info!(
                    app_id = %win.app_id,
                    title = %win.title,
                    width = img.width(),
                    height = img.height(),
                    dhash = format!("{curr_dhash:016x}"),
                    "Captured scrolled/updated active window ROI"
                );
                let job = OcrJob {
                    timestamp: Utc::now().timestamp(),
                    window: win,
                    image: img,
                };
                if let Err(e) = ocr_tx.try_send(job) {
                    debug!(error = %e, "OCR queue full (backpressure); skipping scroll frame");
                }
            }
            _ = &mut debounce_sleep, if debounce_armed => {
                debounce_armed = false;
                let Some(win) = pending_window.take() else { continue };

                let state = *power_rx.borrow();
                if state.should_pause(&config.power) {
                    debug!(app_id = %win.app_id, "System became paused during debounce; skipping");
                    continue;
                }

                let now_ts = Utc::now().timestamp();

                // Stage 2: Pre-filter (IDE/terminal/private titles -> metadata only, zero capture/OCR)
                if config.is_app_blacklisted(&win.app_id) || config.is_title_blacklisted(&win.title) {
                    debug!(app_id = %win.app_id, title = %win.title, "Blacklisted app/title; recording metadata only");
                    let _ = rec_tx.send(CaptureRecord {
                        timestamp: now_ts,
                        app_id: win.app_id,
                        window_title: Some(win.title),
                        ocr_text: None,
                        simhash: None,
                        image_path: None,
                        embedding: None,
                    }).await;
                    continue;
                }

                // Stage 3: Capture active window ROI + perceptual dhash check
                let cap = Arc::clone(&capturer);
                let win_clone = win.clone();
                let img_res = tokio::task::spawn_blocking(move || cap.capture_active_window(&win_clone)).await;

                let img = match img_res {
                    Ok(Ok(img)) => img,
                    Ok(Err(e)) => {
                        warn!(app_id = %win.app_id, error = %e, "ROI capture failed; recording metadata only");
                        let _ = rec_tx.send(CaptureRecord {
                            timestamp: now_ts,
                            app_id: win.app_id,
                            window_title: Some(win.title),
                            ocr_text: None,
                            simhash: None,
                            image_path: None,
                            embedding: None,
                        }).await;
                        continue;
                    }
                    Err(e) => {
                        error!(error = %e, "Capture task panicked");
                        continue;
                    }
                };

                // Guard against Alt+Tab occurring while ROI screenshot was being taken
                if !win_rx.is_empty() {
                    debug!(app_id = %win.app_id, "Active window changed during capture; discarding frame");
                    continue;
                }

                let img = crop_top_bar(img, config.crop_top_px_for_app(&win.app_id));
                let curr_dhash = compute_dhash_rgb(&img);
                info!(
                    app_id = %win.app_id,
                    title = %win.title,
                    width = img.width(),
                    height = img.height(),
                    dhash = format!("{curr_dhash:016x}"),
                    "Captured active window ROI"
                );
                if let Some(&prev_dhash) = last_dhash_by_app.get(&win.app_id) {
                    if is_visually_similar(prev_dhash, curr_dhash, config.capture.dhash_threshold) {
                        debug!(app_id = %win.app_id, "Visually identical frame (dhash); skipping OCR");
                        continue;
                    }
                }
                last_dhash_by_app.insert(win.app_id.clone(), curr_dhash);

                // Stage 4: Backpressure handoff (try_send so daemon never blocks on NPU queue)
                let job = OcrJob {
                    timestamp: now_ts,
                    window: win,
                    image: img,
                };
                if let Err(e) = ocr_tx.try_send(job) {
                    debug!(error = %e, "OCR queue full (backpressure); skipping frame");
                }
            }
        }
    }

    // Graceful teardown
    watcher_handle.abort();
    if compositor == CompositorKind::KdePlasma {
        cleanup_kwin_watcher().await;
    }
    drop(ocr_tx);
    drop(rec_tx);
    let _ = ocr_worker.await;
    let _ = storage_worker.await;
    info!("recalld stopped cleanly");
    Ok(())
}
