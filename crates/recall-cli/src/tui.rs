use std::io::{self, Stdout};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem, ListState, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use recall_core::config::Config;
use recall_core::storage::Storage;
use recall_core::{DbStats, SearchQuery, SearchResult};

use crate::rag::{
    AskRequest, AskResponse, clean_ui_noise, format_local_ts, format_short_ts, run_ask_pipeline,
    run_semantic_search,
};

// Tokyo-Night palette matching project theme
const ACCENT: Color = Color::Rgb(122, 162, 247);
const GREEN: Color = Color::Rgb(158, 206, 106);
const PURPLE: Color = Color::Rgb(187, 154, 247);
const AMBER: Color = Color::Rgb(224, 175, 104);
const RED: Color = Color::Rgb(247, 118, 142);
const MUTED: Color = Color::Rgb(146, 156, 178);
const HIGHLIGHT_BG: Color = Color::Rgb(36, 42, 58);

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputMode {
    FtsSearch,
    Semantic,
    AskNpu,
}

impl InputMode {
    fn next(self) -> Self {
        match self {
            Self::FtsSearch => Self::Semantic,
            Self::Semantic => Self::AskNpu,
            Self::AskNpu => Self::FtsSearch,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::FtsSearch => "FTS5 Search",
            Self::Semantic => "NPU Semantic",
            Self::AskNpu => "Ask NPU",
        }
    }

    fn color(self) -> Color {
        match self {
            Self::FtsSearch => ACCENT,
            Self::Semantic => GREEN,
            Self::AskNpu => PURPLE,
        }
    }

    fn placeholder(self) -> &'static str {
        match self {
            Self::FtsSearch => "Type to search screen history live (FTS5)...",
            Self::Semantic => "Type Turkish/English query and press Enter (NPU vector RRF)...",
            Self::AskNpu => "Ask a question about your screen history and press Enter (NPU RAG)...",
        }
    }
}

enum WorkerEvent {
    Status(String),
    SemanticDone(Result<Vec<SearchResult>, String>),
    AskDone(Result<AskResponse, String>),
}

struct App {
    db_path: PathBuf,
    cfg: Config,
    storage: Storage,
    stats: DbStats,
    mode: InputMode,
    input: String,
    cursor_chars: usize,
    ocr_only: bool,
    app_filters: Vec<Option<String>>,
    app_filter_idx: usize,
    results: Vec<SearchResult>,
    list_state: ListState,
    preview_scroll: u16,
    ask_answer: Option<AskResponse>,
    worker_rx: Option<Receiver<WorkerEvent>>,
    status_line: String,
    status_is_error: bool,
    spinner_idx: usize,
    last_tick: Instant,
}

impl App {
    fn new(db_path: &Path, cfg: &Config) -> Result<Self> {
        let storage = Storage::open(db_path)?;
        let stats = storage.stats()?;

        let mut app_filters = vec![None];
        for (app, _) in &stats.top_apps {
            if !cfg.is_app_blacklisted(app) {
                app_filters.push(Some(app.clone()));
            }
        }

        let mut app = Self {
            db_path: db_path.to_path_buf(),
            cfg: cfg.clone(),
            storage,
            stats,
            mode: InputMode::FtsSearch,
            input: String::new(),
            cursor_chars: 0,
            ocr_only: true,
            app_filters,
            app_filter_idx: 0,
            results: Vec::new(),
            list_state: ListState::default(),
            preview_scroll: 0,
            ask_answer: None,
            worker_rx: None,
            status_line: "Ready — type to search, Tab to switch mode, Ctrl+A for Ask NPU".into(),
            status_is_error: false,
            spinner_idx: 0,
            last_tick: Instant::now(),
        };
        app.refresh_fts();
        Ok(app)
    }

    fn active_app_filter(&self) -> Option<&str> {
        self.app_filters
            .get(self.app_filter_idx)
            .and_then(|opt| opt.as_deref())
    }

    fn is_busy(&self) -> bool {
        self.worker_rx.is_some()
    }

    fn refresh_fts(&mut self) {
        let query = if self.mode == InputMode::FtsSearch {
            self.input.clone()
        } else {
            String::new()
        };
        let app_filter = self.active_app_filter().map(String::from);
        match self.storage.search(&SearchQuery {
            query,
            app_id: app_filter,
            since_ts: None,
            until_ts: None,
            limit: 120,
            ocr_only: self.ocr_only,
        }) {
            Ok(rows) => {
                self.results = rows;
                if self.results.is_empty() {
                    self.list_state.select(None);
                } else {
                    self.list_state.select(Some(0));
                }
                self.preview_scroll = 0;
                self.status_is_error = false;
            }
            Err(e) => {
                self.status_line = format!("Search error: {e}");
                self.status_is_error = true;
            }
        }
    }

    fn trigger_semantic_search(&mut self) {
        if self.is_busy() {
            return;
        }
        let q = self.input.trim().to_string();
        if q.is_empty() {
            self.refresh_fts();
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.worker_rx = Some(rx);
        self.ask_answer = None;
        self.status_is_error = false;
        self.status_line = "Starting on-demand AMD NPU semantic search...".into();

        let db_path = self.db_path.clone();
        let cfg = self.cfg.clone();
        let app_filter = self.active_app_filter().map(String::from);

        std::thread::spawn(move || {
            let res = (|| -> Result<Vec<SearchResult>> {
                let storage = Storage::open(&db_path)?;
                run_semantic_search(
                    &storage,
                    &cfg,
                    &q,
                    app_filter,
                    None,
                    None,
                    30,
                    0.25,
                    false,
                    |msg| {
                        let _ = tx.send(WorkerEvent::Status(msg.to_string()));
                    },
                )
            })();
            let _ = tx.send(WorkerEvent::SemanticDone(res.map_err(|e| format!("{e:#}"))));
        });
    }

    fn trigger_ask_npu(&mut self) {
        if self.is_busy() {
            return;
        }
        let q = self.input.trim().to_string();
        if q.is_empty() {
            self.status_line = "Type a question first, then press Enter.".into();
            self.status_is_error = false;
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.worker_rx = Some(rx);
        self.ask_answer = None;
        self.preview_scroll = 0;
        self.status_is_error = false;
        self.status_line = format!(
            "Loading {} on AMD XDNA 2 NPU (on-demand)...",
            self.cfg.flm.chat_model
        );

        let db_path = self.db_path.clone();
        let cfg = self.cfg.clone();
        let app_filter = self.active_app_filter().map(String::from);

        std::thread::spawn(move || {
            let req = AskRequest {
                question: q,
                query_override: None,
                app: app_filter,
                since: None,
                limit: 3,
                model_override: None,
                flm_url_override: None,
                no_on_demand: false,
            };
            let res = run_ask_pipeline(&db_path, &cfg, &req, |msg| {
                let _ = tx.send(WorkerEvent::Status(msg.to_string()));
            });
            let _ = tx.send(WorkerEvent::AskDone(res.map_err(|e| format!("{e:#}"))));
        });
    }

    fn poll_worker(&mut self) {
        let mut finished = false;
        if let Some(rx) = &self.worker_rx {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    WorkerEvent::Status(msg) => {
                        self.status_line = msg;
                        self.status_is_error = false;
                    }
                    WorkerEvent::SemanticDone(Ok(rows)) => {
                        let count = rows.len();
                        self.results = rows;
                        if count == 0 {
                            self.list_state.select(None);
                        } else {
                            self.list_state.select(Some(0));
                        }
                        self.preview_scroll = 0;
                        self.status_line = format!(
                            "Hybrid NPU semantic search returned {count} hit(s) (NPU memory unloaded)"
                        );
                        self.status_is_error = false;
                        finished = true;
                    }
                    WorkerEvent::SemanticDone(Err(err)) => {
                        self.status_line = err;
                        self.status_is_error = true;
                        finished = true;
                    }
                    WorkerEvent::AskDone(Ok(resp)) => {
                        let load_txt = resp
                            .cold_load_ms
                            .map(|ms| format!(", cold_load={ms} ms"))
                            .unwrap_or_default();
                        self.status_line = format!(
                            "NPU answer ready ({}{} • {} session(s), {} capture(s) • 0 MB idle)",
                            resp.model, load_txt, resp.matched_sessions, resp.matched_captures
                        );
                        self.status_is_error = false;
                        self.ask_answer = Some(resp);
                        self.preview_scroll = 0;
                        finished = true;
                    }
                    WorkerEvent::AskDone(Err(err)) => {
                        self.status_line = err;
                        self.status_is_error = true;
                        finished = true;
                    }
                }
            }
        }
        if finished {
            self.worker_rx = None;
        }
    }

    fn select_next(&mut self) {
        if self.results.is_empty() {
            return;
        }
        let i = match self.list_state.selected() {
            Some(i) if i + 1 < self.results.len() => i + 1,
            Some(i) => i,
            None => 0,
        };
        self.list_state.select(Some(i));
        self.preview_scroll = 0;
        self.ask_answer = None;
    }

    fn select_prev(&mut self) {
        if self.results.is_empty() {
            return;
        }
        let i = match self.list_state.selected() {
            Some(i) => i.saturating_sub(1),
            None => 0,
        };
        self.list_state.select(Some(i));
        self.preview_scroll = 0;
        self.ask_answer = None;
    }

    fn selected_result(&self) -> Option<&SearchResult> {
        self.list_state.selected().and_then(|i| self.results.get(i))
    }

    fn insert_char(&mut self, ch: char) {
        let byte_idx = char_to_byte_idx(&self.input, self.cursor_chars);
        self.input.insert(byte_idx, ch);
        self.cursor_chars += 1;
        if self.mode == InputMode::FtsSearch {
            self.ask_answer = None;
            self.refresh_fts();
        }
    }

    fn backspace(&mut self) {
        if self.cursor_chars == 0 {
            return;
        }
        self.cursor_chars -= 1;
        let byte_idx = char_to_byte_idx(&self.input, self.cursor_chars);
        self.input.remove(byte_idx);
        if self.mode == InputMode::FtsSearch {
            self.ask_answer = None;
            self.refresh_fts();
        }
    }

    fn delete_char(&mut self) {
        let len = self.input.chars().count();
        if self.cursor_chars >= len {
            return;
        }
        let byte_idx = char_to_byte_idx(&self.input, self.cursor_chars);
        self.input.remove(byte_idx);
        if self.mode == InputMode::FtsSearch {
            self.ask_answer = None;
            self.refresh_fts();
        }
    }

    fn clear_input(&mut self) {
        self.input.clear();
        self.cursor_chars = 0;
        self.ask_answer = None;
        if self.mode == InputMode::FtsSearch {
            self.refresh_fts();
        }
    }

    /// Returns `true` when the user wants to quit.
    fn handle_key(&mut self, key: KeyEvent) -> bool {
        if key.kind != KeyEventKind::Press {
            return false;
        }

        // Ctrl shortcuts work in every mode
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('c') | KeyCode::Char('q') => return true,
                KeyCode::Char('l') | KeyCode::Char('u') => {
                    self.clear_input();
                    return false;
                }
                KeyCode::Char('a') => {
                    self.mode = InputMode::AskNpu;
                    self.status_line =
                        "Ask NPU mode — type your question and press Enter (on-demand)".into();
                    self.status_is_error = false;
                    return false;
                }
                KeyCode::Char('s') => {
                    self.mode = InputMode::Semantic;
                    self.status_line =
                        "NPU Semantic mode — type query and press Enter (FTS5 + embed-gemma)".into();
                    self.status_is_error = false;
                    return false;
                }
                KeyCode::Char('o') => {
                    self.ocr_only = !self.ocr_only;
                    self.refresh_fts();
                    self.status_line = format!(
                        "OCR-only filter: {}",
                        if self.ocr_only { "ON" } else { "OFF (all titles)" }
                    );
                    return false;
                }
                KeyCode::Char('f') => {
                    if !self.app_filters.is_empty() {
                        self.app_filter_idx = (self.app_filter_idx + 1) % self.app_filters.len();
                        self.refresh_fts();
                        let label = self.active_app_filter().unwrap_or("All apps");
                        self.status_line = format!("App filter: {label}");
                    }
                    return false;
                }
                KeyCode::Char('r') => {
                    if let Ok(st) = self.storage.stats() {
                        self.stats = st;
                    }
                    self.refresh_fts();
                    self.status_line = "Refreshed database".into();
                    return false;
                }
                KeyCode::Char('d') => {
                    self.preview_scroll = self.preview_scroll.saturating_add(8);
                    return false;
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::Esc => {
                if self.ask_answer.is_some() {
                    self.ask_answer = None;
                    self.preview_scroll = 0;
                    false
                } else {
                    true
                }
            }
            KeyCode::Tab => {
                self.mode = self.mode.next();
                self.status_line = format!("Switched mode → {}", self.mode.label());
                self.status_is_error = false;
                if self.mode == InputMode::FtsSearch {
                    self.refresh_fts();
                }
                false
            }
            KeyCode::Enter => {
                match self.mode {
                    InputMode::FtsSearch => self.refresh_fts(),
                    InputMode::Semantic => self.trigger_semantic_search(),
                    InputMode::AskNpu => self.trigger_ask_npu(),
                }
                false
            }
            KeyCode::Down => {
                self.select_next();
                false
            }
            KeyCode::Up => {
                self.select_prev();
                false
            }
            KeyCode::PageDown => {
                self.preview_scroll = self.preview_scroll.saturating_add(10);
                false
            }
            KeyCode::PageUp => {
                self.preview_scroll = self.preview_scroll.saturating_sub(10);
                false
            }
            KeyCode::Left => {
                self.cursor_chars = self.cursor_chars.saturating_sub(1);
                false
            }
            KeyCode::Right => {
                let len = self.input.chars().count();
                if self.cursor_chars < len {
                    self.cursor_chars += 1;
                }
                false
            }
            KeyCode::Home => {
                self.cursor_chars = 0;
                false
            }
            KeyCode::End => {
                self.cursor_chars = self.input.chars().count();
                false
            }
            KeyCode::Backspace => {
                self.backspace();
                false
            }
            KeyCode::Delete => {
                self.delete_char();
                false
            }
            KeyCode::Char(c) => {
                self.insert_char(c);
                false
            }
            _ => false,
        }
    }
}

struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

pub fn run_tui(db_path: &Path, cfg: &Config) -> Result<()> {
    let mut app = App::new(db_path, cfg)?;

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let _guard = TerminalGuard;

    let backend = CrosstermBackend::new(stdout);
    let mut terminal: Terminal<CrosstermBackend<Stdout>> = Terminal::new(backend)?;
    terminal.clear()?;

    loop {
        app.poll_worker();
        if app.is_busy() && app.last_tick.elapsed() >= Duration::from_millis(90) {
            app.spinner_idx = (app.spinner_idx + 1) % SPINNER.len();
            app.last_tick = Instant::now();
        }

        terminal.draw(|f| draw_ui(f, &mut app))?;

        if event::poll(Duration::from_millis(80))? {
            if let Event::Key(key) = event::read()? {
                if app.handle_key(key) {
                    break;
                }
            }
        }
    }

    Ok(())
}

fn draw_ui(f: &mut Frame, app: &mut App) {
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Header
            Constraint::Length(3), // Search / Ask input bar
            Constraint::Min(8),    // Main split panes
            Constraint::Length(2), // Status + Keybindings
        ])
        .split(f.area());

    draw_header(f, root[0], app);
    draw_input(f, root[1], app);

    let main_chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(42), Constraint::Percentage(58)])
        .split(root[2]);

    draw_results_list(f, main_chunks[0], app);
    draw_preview(f, main_chunks[1], app);
    draw_footer(f, root[3], app);
}

fn draw_header(f: &mut Frame, area: Rect, app: &App) {
    let app_label = app.active_app_filter().unwrap_or("all");
    let ocr_label = if app.ocr_only { "OCR-only" } else { "All" };

    let line = Line::from(vec![
        Span::styled(
            " ● npu-screen-recall ",
            Style::default().fg(GREEN).add_modifier(Modifier::BOLD),
        ),
        Span::styled("│ ", Style::default().fg(MUTED)),
        Span::styled(
            format!("{} captures", app.stats.total_captures),
            Style::default().fg(Color::White),
        ),
        Span::styled(" · ", Style::default().fg(MUTED)),
        Span::styled(
            format!("{} OCR", app.stats.captures_with_ocr),
            Style::default().fg(ACCENT),
        ),
        Span::styled(" · ", Style::default().fg(MUTED)),
        Span::styled(
            format!("{} vec", app.stats.captures_with_embedding),
            Style::default().fg(PURPLE),
        ),
        Span::styled(" │ filter: ", Style::default().fg(MUTED)),
        Span::styled(ocr_label, Style::default().fg(AMBER)),
        Span::styled(" / ", Style::default().fg(MUTED)),
        Span::styled(shorten_app(app_label), Style::default().fg(AMBER)),
    ]);

    f.render_widget(Paragraph::new(line), area);
}

fn draw_input(f: &mut Frame, area: Rect, app: &App) {
    let mode_color = app.mode.color();
    let title = format!(" [{}] ", app.mode.label());

    let display = if app.input.is_empty() {
        Line::from(Span::styled(
            app.mode.placeholder(),
            Style::default().fg(MUTED),
        ))
    } else {
        Line::from(Span::styled(
            app.input.as_str(),
            Style::default().fg(Color::White),
        ))
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(mode_color))
        .title(Span::styled(
            title,
            Style::default().fg(mode_color).add_modifier(Modifier::BOLD),
        ));

    f.render_widget(Paragraph::new(display).block(block), area);

    // Position terminal cursor inside the input box
    let prefix_width: u16 = app
        .input
        .chars()
        .take(app.cursor_chars)
        .count()
        .min(area.width.saturating_sub(3) as usize) as u16;
    f.set_cursor_position((area.x + 1 + prefix_width, area.y + 1));
}

fn draw_results_list(f: &mut Frame, area: Rect, app: &mut App) {
    let title = format!(" Captures ({}) ", app.results.len());
    let items: Vec<ListItem> = app
        .results
        .iter()
        .map(|r| {
            let ts = format_short_ts(r.timestamp);
            let app_short = shorten_app(&r.app_id);
            let title_str = r
                .window_title
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("(no title)");
            let max_t = area.width.saturating_sub(24) as usize;
            let trimmed_title: String = title_str.chars().take(max_t.max(12)).collect();
            let has_ocr = r
                .ocr_text
                .as_deref()
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);

            let line1 = Line::from(vec![
                Span::styled(format!("{ts} "), Style::default().fg(MUTED)),
                Span::styled(
                    format!("[{app_short}] "),
                    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    if has_ocr { "OCR" } else { "META" },
                    Style::default().fg(if has_ocr { GREEN } else { MUTED }),
                ),
            ]);
            let line2 = Line::from(Span::styled(
                format!("  {trimmed_title}"),
                Style::default().fg(Color::White),
            ));
            ListItem::new(vec![line1, line2])
        })
        .collect();

    let list = List::new(items)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::DarkGray))
                .title(Span::styled(title, Style::default().fg(ACCENT))),
        )
        .highlight_style(
            Style::default()
                .bg(HIGHLIGHT_BG)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("▸ ");

    f.render_stateful_widget(list, area, &mut app.list_state);
}

fn draw_preview(f: &mut Frame, area: Rect, app: &App) {
    if app.is_busy() {
        let spin = SPINNER[app.spinner_idx];
        let body = vec![
            Line::from(""),
            Line::from(vec![
                Span::styled(
                    format!("  {spin} "),
                    Style::default().fg(PURPLE).add_modifier(Modifier::BOLD),
                ),
                Span::styled(app.status_line.as_str(), Style::default().fg(Color::White)),
            ]),
            Line::from(""),
            Line::from(Span::styled(
                "  Running on local AMD XDNA 2 NPU — memory will unload automatically when done.",
                Style::default().fg(MUTED),
            )),
        ];
        let p = Paragraph::new(body)
            .wrap(Wrap { trim: false })
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(PURPLE))
                    .title(Span::styled(
                        " AMD XDNA 2 NPU ",
                        Style::default().fg(PURPLE).add_modifier(Modifier::BOLD),
                    )),
            );
        f.render_widget(p, area);
        return;
    }

    if let Some(resp) = &app.ask_answer {
        let mut lines = vec![
            Line::from(vec![
                Span::styled("Model: ", Style::default().fg(MUTED)),
                Span::styled(&resp.model, Style::default().fg(PURPLE).add_modifier(Modifier::BOLD)),
                Span::styled("  │  ", Style::default().fg(MUTED)),
                Span::styled(&resp.context_summary, Style::default().fg(GREEN)),
            ]),
            Line::from(Span::styled(
                "─".repeat(area.width.saturating_sub(2) as usize),
                Style::default().fg(Color::DarkGray),
            )),
            Line::from(""),
        ];
        for l in resp.answer.lines() {
            lines.push(Line::from(Span::styled(
                l.to_string(),
                Style::default().fg(Color::White),
            )));
        }

        let p = Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .scroll((app.preview_scroll, 0))
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(PURPLE))
                    .title(Span::styled(
                        " NPU Answer (Esc to return • PgUp/PgDn scroll) ",
                        Style::default().fg(PURPLE).add_modifier(Modifier::BOLD),
                    )),
            );
        f.render_widget(p, area);
        return;
    }

    let (title, lines) = if let Some(hit) = app.selected_result() {
        let ts = format_local_ts(hit.timestamp);
        let win_title = hit.window_title.as_deref().unwrap_or("-");
        let mut ls = vec![
            Line::from(vec![
                Span::styled("Time : ", Style::default().fg(MUTED)),
                Span::styled(ts, Style::default().fg(AMBER)),
                Span::styled(format!("   (id #{})", hit.id), Style::default().fg(MUTED)),
            ]),
            Line::from(vec![
                Span::styled("App  : ", Style::default().fg(MUTED)),
                Span::styled(&hit.app_id, Style::default().fg(ACCENT)),
            ]),
            Line::from(vec![
                Span::styled("Title: ", Style::default().fg(MUTED)),
                Span::styled(win_title, Style::default().fg(Color::White).add_modifier(Modifier::BOLD)),
            ]),
            Line::from(Span::styled(
                "─".repeat(area.width.saturating_sub(2) as usize),
                Style::default().fg(Color::DarkGray),
            )),
        ];

        if let Some(ocr) = hit.ocr_text.as_deref().filter(|s| !s.trim().is_empty()) {
            let cleaned = clean_ui_noise(ocr);
            for line in cleaned.lines() {
                ls.push(Line::from(Span::styled(
                    line.to_string(),
                    Style::default().fg(Color::White),
                )));
            }
        } else {
            ls.push(Line::from(Span::styled(
                "(Metadata-only capture — OCR skipped by blacklist or empty text)",
                Style::default().fg(MUTED),
            )));
        }
        (" Preview (PgUp/PgDn scroll) ", ls)
    } else {
        (
            " Preview ",
            vec![Line::from(Span::styled(
                "No captures match the current filter.",
                Style::default().fg(MUTED),
            ))],
        )
    };

    let p = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((app.preview_scroll, 0))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::DarkGray))
                .title(Span::styled(title, Style::default().fg(ACCENT))),
        );
    f.render_widget(p, area);
}

fn draw_footer(f: &mut Frame, area: Rect, app: &App) {
    let status_color = if app.status_is_error {
        RED
    } else if app.is_busy() {
        PURPLE
    } else {
        GREEN
    };

    let status = Line::from(vec![
        Span::styled(" ", Style::default()),
        Span::styled(app.status_line.as_str(), Style::default().fg(status_color)),
    ]);

    let hints = Line::from(vec![
        Span::styled(" Tab", Style::default().fg(AMBER).add_modifier(Modifier::BOLD)),
        Span::styled(" Mode  ", Style::default().fg(MUTED)),
        Span::styled("Enter", Style::default().fg(AMBER).add_modifier(Modifier::BOLD)),
        Span::styled(" Run  ", Style::default().fg(MUTED)),
        Span::styled("Ctrl+A", Style::default().fg(PURPLE).add_modifier(Modifier::BOLD)),
        Span::styled(" Ask NPU  ", Style::default().fg(MUTED)),
        Span::styled("Ctrl+S", Style::default().fg(GREEN).add_modifier(Modifier::BOLD)),
        Span::styled(" Semantic  ", Style::default().fg(MUTED)),
        Span::styled("Ctrl+O", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
        Span::styled(" OCR-only  ", Style::default().fg(MUTED)),
        Span::styled("Ctrl+F", Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
        Span::styled(" App  ", Style::default().fg(MUTED)),
        Span::styled("↑/↓", Style::default().fg(AMBER).add_modifier(Modifier::BOLD)),
        Span::styled(" Nav  ", Style::default().fg(MUTED)),
        Span::styled("PgUp/Dn", Style::default().fg(AMBER).add_modifier(Modifier::BOLD)),
        Span::styled(" Scroll  ", Style::default().fg(MUTED)),
        Span::styled("Esc", Style::default().fg(RED).add_modifier(Modifier::BOLD)),
        Span::styled(" Quit", Style::default().fg(MUTED)),
    ]);

    f.render_widget(Paragraph::new(vec![status, hints]), area);
}

fn shorten_app(app_id: &str) -> String {
    let s = app_id.rsplit('.').next().unwrap_or(app_id);
    s.chars().take(14).collect()
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}
