mod app;
mod dialogs;
mod math;
mod page;
mod pdf;
mod phonemes;
mod stretch;
mod text;
mod voice;
mod webgpu_tts;
mod widgets;

use eframe::egui;
use egui::{
    Align, Button, Color32, CornerRadius, Frame, Label, Layout, Margin, Rect, RichText, Stroke,
    Vec2, Visuals,
};
use page::*;
use pdf::{CharBox, PdfBook, PdfDocument};
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use stretch::StretchSource;
use widgets::*;

use voice::Book;

const BG: Color32 = Color32::from_rgb(18, 18, 18);
const SIDEBAR: Color32 = Color32::from_rgb(25, 25, 25);
const PANEL: Color32 = Color32::from_rgb(36, 36, 36);
const MUTED: Color32 = Color32::from_rgb(150, 150, 150);
const TEXT_SOFT: Color32 = Color32::from_gray(220);
const WIDGET_BG: Color32 = Color32::from_rgb(48, 48, 48);
const WIDGET_HOVER: Color32 = Color32::from_rgb(58, 58, 58);
const WIDGET_ACTIVE: Color32 = Color32::from_rgb(72, 72, 72);
const CONTROL_STROKE: Color32 = Color32::from_rgb(64, 64, 64);
const ACCENT: Color32 = Color32::from_rgb(84, 86, 244);
// egui ignores Button::fill() for hover/press, so the accent buttons get
// their state colours from the widget visuals instead.
const ACCENT_HOVER: Color32 = Color32::from_rgb(110, 112, 255);
const ACCENT_PRESS: Color32 = Color32::from_rgb(60, 62, 186);
// Indigo-family tints so the highlight and the accent read as one system.
const SENTENCE_HL: Color32 = Color32::from_rgb(222, 224, 255);
const WORD_HL: Color32 = Color32::from_rgb(172, 174, 254);
// Amber for other matches, cyan for the current one: both read apart from
// the indigo karaoke marker, and cyan picks out the active match at a glance.
const MATCH_HL: Color32 = Color32::from_rgb(226, 176, 74);
const MATCH_ACTIVE_HL: Color32 = Color32::from_rgb(64, 196, 220);

/// Page highlights need their own palette on inverted paper: the light fills
/// wash out against black and leave the (now pale) glyphs hard to read.
fn highlight_colors(dark: bool) -> (Color32, Color32, Color32, Color32) {
    if dark {
        (
            Color32::from_rgba_unmultiplied(74, 80, 168, 120),
            Color32::from_rgba_unmultiplied(112, 120, 232, 165),
            Color32::from_rgba_unmultiplied(190, 130, 40, 150),
            Color32::from_rgba_unmultiplied(40, 168, 200, 190),
        )
    } else {
        (
            Color32::from_rgba_unmultiplied(SENTENCE_HL.r(), SENTENCE_HL.g(), SENTENCE_HL.b(), 150),
            Color32::from_rgba_unmultiplied(WORD_HL.r(), WORD_HL.g(), WORD_HL.b(), 170),
            Color32::from_rgba_unmultiplied(MATCH_HL.r(), MATCH_HL.g(), MATCH_HL.b(), 110),
            Color32::from_rgba_unmultiplied(
                MATCH_ACTIVE_HL.r(),
                MATCH_ACTIVE_HL.g(),
                MATCH_ACTIVE_HL.b(),
                185,
            ),
        )
    }
}
const SPEEDS: [f32; 5] = [0.75, 1.0, 1.25, 1.5, 2.0];

#[derive(Clone, Debug, PartialEq, Eq)]
struct LibraryEntry {
    path: PathBuf,
    category: Option<String>,
}

fn library_path() -> PathBuf {
    voice::data_dir().join("library.txt")
}

fn load_library() -> Vec<LibraryEntry> {
    load_library_from(&library_path())
}

fn load_library_from(path: &Path) -> Vec<LibraryEntry> {
    let text = fs::read_to_string(path).unwrap_or_default();
    if let Ok(serde_json::Value::Array(items)) = serde_json::from_str(&text) {
        return items
            .into_iter()
            .filter_map(|item| {
                Some(LibraryEntry {
                    path: PathBuf::from(item.get("path")?.as_str()?),
                    category: item
                        .get("category")
                        .and_then(|category| category.as_str())
                        .map(str::to_owned),
                })
            })
            .collect();
    }
    // Old library.txt files had one bare path (or category<TAB>path) per line.
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| match line.split_once('\t') {
            Some((category, path)) => LibraryEntry {
                path: PathBuf::from(path),
                category: (!category.is_empty()).then(|| category.to_string()),
            },
            None => LibraryEntry {
                path: PathBuf::from(line),
                category: None,
            },
        })
        .collect()
}

fn save_library(library: &[LibraryEntry]) {
    save_library_to(&library_path(), library);
}

fn save_library_to(path: &Path, library: &[LibraryEntry]) {
    if let Some(parent) = path.parent() {
        if let Err(e) = fs::create_dir_all(parent) {
            eprintln!("Could not create app data directory: {e}");
            return;
        }
    }
    let items: Vec<_> = library
        .iter()
        .map(|entry| {
            serde_json::json!({
                "path": entry.path.to_string_lossy(),
                "category": entry.category,
            })
        })
        .collect();
    let text = serde_json::to_string_pretty(&items).unwrap_or_default();
    if let Err(e) = voice::write_atomic(path, text.as_bytes()) {
        eprintln!("Could not save PDF library: {e}");
    }
}

fn format_time(seconds: f32) -> String {
    let seconds = seconds.max(0.0) as u32;
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{value:.0} {}", UNITS[unit])
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

fn ago(time: std::time::SystemTime) -> String {
    // A file timestamped in the future (clock skew) is not an error worth a row.
    let Ok(elapsed) = std::time::SystemTime::now().duration_since(time) else {
        return "just now".into();
    };
    let secs = elapsed.as_secs();
    if secs < 60 {
        "just now".into()
    } else if secs < 3600 {
        format!("{} min ago", secs / 60)
    } else if secs < 86_400 {
        format!("{} h ago", secs / 3600)
    } else {
        format!("{} d ago", secs / 86_400)
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

/// Case-insensitive match on the visible library label, not the full path.
fn library_matches(entry: &LibraryEntry, filter: &str) -> bool {
    let needle = filter.trim().to_lowercase();
    needle.is_empty()
        || file_name(&entry.path).to_lowercase().contains(&needle)
        || entry
            .category
            .as_deref()
            .is_some_and(|category| category.to_lowercase().contains(&needle))
}

/// Case-insensitive occurrences of `needle` as byte ranges into `text`, so a
/// match indexes the same glyph boxes the page highlights use. Overlaps count.
fn find_matches(text: &str, needle: &str) -> Vec<(usize, usize)> {
    let pattern: Vec<char> = needle.to_lowercase().chars().collect();
    if pattern.is_empty() {
        return Vec::new();
    }
    // Lowercasing can expand a char (İ), so keep each folded char paired with
    // the byte span of the original char it came from.
    let chars: Vec<(usize, char, usize)> = text
        .char_indices()
        .flat_map(|(i, c)| {
            let len = c.len_utf8();
            c.to_lowercase().map(move |folded| (i, folded, len))
        })
        .collect();
    let mut out = Vec::new();
    for start in 0..chars.len().saturating_sub(pattern.len() - 1) {
        if chars[start..start + pattern.len()]
            .iter()
            .zip(&pattern)
            .all(|((_, c, _), p)| *c == *p)
        {
            let (first, _, _) = chars[start];
            let (last, _, len) = chars[start + pattern.len() - 1];
            out.push((first, last + len));
        }
    }
    out
}

fn step_index(index: usize, delta: isize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    ((index as isize + delta).rem_euclid(len as isize)) as usize
}

/// Nearest available rate in the requested direction, clamped at both ends.
fn speed_step(current: f32, direction: isize) -> f32 {
    let index = SPEEDS
        .iter()
        .position(|&rate| (rate - current).abs() < 0.01)
        .unwrap_or(1);
    SPEEDS[(index as isize + direction).clamp(0, SPEEDS.len() as isize - 1) as usize]
}

/// Tabs are the on-disk separator and newlines the record separator.
fn clean_category(name: &str) -> String {
    name.chars()
        .filter(|c| !matches!(c, '\t' | '\n' | '\r'))
        .collect::<String>()
        .trim()
        .to_string()
}

enum PrepareMsg {
    Progress(usize, usize),
    Chunk {
        book: Book,
        done: usize,
        total: usize,
    },
    Warning(String),
    Done(Result<Book, String>),
}

struct ReadAlong {
    path: String,
    limit: Option<usize>,
    status: String,
    receiver: Option<Receiver<PrepareMsg>>,
    book: Option<Book>,
    pdf_document: Option<&'static PdfDocument<'static>>,
    document: Option<PdfBook>,
    textures: HashMap<usize, (egui::TextureHandle, egui::TextureHandle)>,
    texture_width: u32,
    play_chunks: Vec<Arc<Vec<f32>>>,
    /// Book seconds at which each chunk starts.
    chunk_starts: Vec<f32>,
    /// Output seconds at which each queued source starts.
    source_starts: Vec<f32>,
    #[allow(dead_code)]
    device: Option<MixerDeviceSink>,
    player: Option<Player>,
    player_loaded: bool,
    playing: bool,
    last_scrolled: Option<usize>,
    // Karaoke marker slide: (page, box it left, box it wants, progress 0..1).
    // Page space, so scrolling carries the marker along with the page.
    hl_anim: Option<(usize, CharBox, CharBox, f32)>,
    last_width: f32,
    sidebar_open: bool,
    speed: f32,
    library: Vec<LibraryEntry>,
    library_filter: String,
    /// Sentences finished / total while audio is being generated.
    progress: Option<(usize, usize)>,
    help_open: bool,
    search_open: bool,
    search_focus: bool,
    search_query: String,
    /// Byte ranges in the open document's extracted text.
    search_matches: Vec<(usize, usize)>,
    search_index: usize,
    search_scroll: bool,
    /// View-only page settings: zoom relative to fit-width, crisper ink, dark paper.
    zoom: f32,
    contrast: bool,
    dark_page: bool,
    confirm_delete: Option<PathBuf>,
    info: Option<PathBuf>,
    /// Path whose category is being edited, plus the new-category name buffer.
    category_prompt: Option<PathBuf>,
    category_name: String,
    /// Entrance progress of whichever dialog is open: 0 when none is.
    dialog_t: f32,
    timings: HashMap<PathBuf, webgpu_tts::Timing>,
    synth: Option<(PathBuf, webgpu_tts::Timing)>,
    /// Last non-fatal problem from the synthesis thread, shown once it finishes.
    warning: Option<String>,
    /// Set to stop the running synthesis thread at its next chunk boundary.
    cancel: Arc<std::sync::atomic::AtomicBool>,
}

impl ReadAlong {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut visuals = Visuals::dark();
        visuals.window_fill = BG;
        visuals.panel_fill = SIDEBAR;
        visuals.extreme_bg_color = PANEL;
        visuals.widgets.noninteractive.bg_fill = SIDEBAR;
        visuals.widgets.inactive.bg_fill = WIDGET_BG;
        visuals.widgets.hovered.bg_fill = WIDGET_HOVER;
        visuals.widgets.active.bg_fill = WIDGET_ACTIVE;
        // Neutral selection: the accent stays on the play CTA and the karaoke
        // highlight, and this is also the slider's trailing fill color.
        visuals.selection.bg_fill = WIDGET_ACTIVE;
        cc.egui_ctx.set_visuals(visuals);

        let (device, player): (Option<MixerDeviceSink>, Option<Player>) =
            match DeviceSinkBuilder::open_default_sink() {
                Ok(handle) => {
                    let player = Player::connect_new(handle.mixer());
                    (Some(handle), Some(player))
                }
                Err(e) => {
                    eprintln!("Audio output unavailable: {e}");
                    (None, None)
                }
            };
        let mut args = std::env::args().skip(1);
        let path = args.next().unwrap_or_default();
        let limit = args.next().and_then(|s| s.parse().ok());
        let mut app = Self {
            path,
            limit,
            // No greeting line: the empty viewer and the field's hint already
            // say what to do, and a missing model reports itself when a PDF
            // is opened.
            status: String::new(),
            receiver: None,
            book: None,
            pdf_document: None,
            document: None,
            textures: HashMap::new(),
            texture_width: 0,
            play_chunks: Vec::new(),
            chunk_starts: Vec::new(),
            source_starts: Vec::new(),
            device,
            player,
            player_loaded: false,
            playing: false,
            last_scrolled: None,
            hl_anim: None,
            last_width: 0.0,
            sidebar_open: true,
            speed: 1.0,
            library: load_library(),
            library_filter: String::new(),
            progress: None,
            help_open: false,
            search_open: false,
            search_focus: false,
            search_query: String::new(),
            search_matches: Vec::new(),
            search_index: 0,
            search_scroll: false,
            zoom: 1.0,
            contrast: true,
            dark_page: false,
            confirm_delete: None,
            info: None,
            category_prompt: None,
            category_name: String::new(),
            dialog_t: 0.0,
            timings: HashMap::new(),
            synth: None,
            warning: None,
            cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        if !app.path.is_empty() {
            app.load();
        }
        app
    }

    fn load(&mut self) {
        if self.receiver.is_some() {
            self.status = "Still generating audio. Wait before opening another PDF.".into();
            return;
        }
        let path = PathBuf::from(&self.path);
        if !path.is_file() {
            self.status = format!("Not a file: {}", path.display());
            return;
        }
        let path = path.canonicalize().unwrap_or(path);
        self.path = path.to_string_lossy().into_owned();
        if self.player.is_none() {
            self.status = "No audio output device is available.".to_string();
            return;
        }
        self.status = "Opening PDF...".to_string();
        self.warning = None;
        self.progress = None;
        self.book = None;
        self.document = None;
        self.pdf_document = None;
        self.search_matches.clear();
        self.search_index = 0;
        self.search_scroll = false;
        self.textures.clear();
        self.play_chunks.clear();
        self.chunk_starts.clear();
        self.source_starts.clear();
        self.hl_anim = None;
        self.player_loaded = false;
        self.playing = false;
        let pdfium = match pdf::pdfium() {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("{e:#}");
                return;
            }
        };
        let (document, pdf_document) = match pdf::open(pdfium, &path) {
            Ok(d) => d,
            Err(e) => {
                self.status = format!("{e:#}");
                return;
            }
        };
        let mut sentences: Vec<(String, usize)> = text::sentence_spans(&document.text)
            .into_iter()
            .map(|(start, end)| (document.text[start..end].to_string(), start))
            .filter(|(s, _)| text::word_spans(s).len() > 1)
            .collect();
        if let Some(limit) = self.limit {
            sentences.truncate(limit);
        }
        if sentences.is_empty() {
            self.status =
                "No extractable text in this PDF. Scanned/image PDFs are not supported.".into();
            return;
        }
        self.pdf_document = Some(pdf_document);
        self.document = Some(document);
        self.refresh_search();
        if !self.library.iter().any(|entry| entry.path == path) {
            self.library.push(LibraryEntry {
                path: path.clone(),
                category: None,
            });
            save_library(&self.library);
        }
        let (tx, rx) = mpsc::channel();
        self.receiver = Some(rx);
        self.synth = Some((path.clone(), webgpu_tts::timing()));
        self.cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancel = Arc::clone(&self.cancel);
        std::thread::spawn(move || {
            let result = voice::prepare(&path, &sentences, &cancel, |event| match event {
                voice::PrepareEvent::Progress { done, total } => {
                    let _ = tx.send(PrepareMsg::Progress(done, total));
                }
                voice::PrepareEvent::Chunk { book, done, total } => {
                    let _ = tx.send(PrepareMsg::Chunk { book, done, total });
                }
                voice::PrepareEvent::Warning(warning) => {
                    let _ = tx.send(PrepareMsg::Warning(warning));
                }
            });
            let _ = tx.send(PrepareMsg::Done(result.map_err(|e| format!("{e:#}"))));
        });
    }

    fn add_chunk(&mut self, mut chunk: Book, done: usize, total: usize) {
        let samples = Arc::new(std::mem::take(&mut chunk.samples));
        let rate = chunk.sample_rate;
        let start = self.book.as_ref().map_or(0.0, |book| book.duration);
        self.chunk_starts.push(start);
        self.play_chunks.push(Arc::clone(&samples));
        self.source_starts.push(start / self.speed);
        if let Some(player) = &self.player {
            player.append(StretchSource::new(samples, rate, self.speed, 0, true));
        }

        if let Some(book) = self.book.as_mut() {
            book.cached &= chunk.cached;
            book.duration += chunk.duration;
            book.sentences.extend(chunk.sentences);
        } else {
            self.book = Some(chunk);
            if let Some(player) = &self.player {
                player.pause();
            }
            self.player_loaded = true;
            self.playing = false;
        }
        self.status = format!("Ready: {} sentences (generating {done}/{total})", done);
        eprintln!("audio ready: {done}/{total} sentences");
    }

    fn poll(&mut self) {
        let Some((pdf, base)) = self.synth.clone() else {
            return;
        };
        // A panicking synthesis thread never sends Done; the closed channel is
        // the only sign it is gone, and without it the app could never load again.
        let mut disconnected = false;
        let messages: Vec<PrepareMsg> = match &self.receiver {
            Some(rx) => std::iter::from_fn(|| match rx.try_recv() {
                Ok(msg) => Some(msg),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    None
                }
            })
            .collect(),
            None => Vec::new(),
        };
        for msg in messages {
            match msg {
                PrepareMsg::Progress(done, total) => {
                    self.progress = Some((done, total));
                    if let Some(book) = &self.book {
                        self.status = format!(
                            "Ready: {} sentences (generating {done}/{total})",
                            book.sentences.len()
                        );
                    } else {
                        self.status = format!("Synthesizing and aligning: {done}/{total}");
                    }
                }
                PrepareMsg::Chunk { book, done, total } => {
                    self.progress = Some((done, total));
                    self.add_chunk(book, done, total);
                }
                PrepareMsg::Warning(warning) => self.warning = Some(warning),
                PrepareMsg::Done(Ok(book)) => {
                    let sentences = book.sentences.len();
                    let mut note = String::new();
                    if self.limit.is_some() {
                        note.push_str(" (preview)");
                    }
                    if book.cached {
                        note.push_str(" (cached)");
                    }
                    if let Some(warning) = self.warning.take() {
                        note.push_str(&format!(" [{warning}]"));
                    }
                    // Every cached or synthesized chunk already arrived as a
                    // PrepareMsg::Chunk. Only an empty book has no player audio.
                    if self.book.is_none() {
                        self.book = Some(book);
                    }
                    self.status = format!("Ready: {sentences} sentences{note}");
                    self.receiver = None;
                    self.progress = None;
                    self.last_scrolled = None;
                    self.hl_anim = None;
                }
                PrepareMsg::Done(Err(e)) => {
                    self.status = e;
                    self.receiver = None;
                    self.progress = None;
                }
            }
        }
        if disconnected && self.receiver.is_some() {
            self.receiver = None;
            self.progress = None;
            self.status = "Synthesis stopped unexpectedly. Try loading again.".to_string();
        }
        let timing = webgpu_tts::timing().since(base);
        if timing.decode_calls > 0 {
            self.timings.insert(pdf.clone(), timing);
            if self.receiver.is_none() {
                if let Err(e) = voice::save_timing(&pdf, timing) {
                    eprintln!("Could not save synthesis timings: {e:#}");
                }
            }
        }
        if self.receiver.is_none() {
            self.synth = None;
        }
    }

    fn position(&self) -> f32 {
        let Some(player) = &self.player else {
            return 0.0;
        };
        let index = self
            .source_starts
            .len()
            .saturating_sub(player.len())
            .min(self.source_starts.len().saturating_sub(1));
        self.source_starts.get(index).copied().unwrap_or(0.0) + player.get_pos().as_secs_f32()
    }

    fn set_speed(&mut self, speed: f32) {
        if (speed - self.speed).abs() < 0.01 {
            return;
        }
        if self.play_chunks.is_empty() {
            self.status = "Load a PDF first.".to_string();
            return;
        }
        let at = book_time(self.position(), self.speed);
        let was_playing = self.playing;
        self.speed = speed;
        self.start_at(at);
        if !was_playing {
            if let Some(player) = &self.player {
                player.pause();
            }
            self.playing = false;
        }
        self.status = format!("Speed {speed}x");
    }

    fn start_at(&mut self, seconds: f32) {
        let Some(player) = &self.player else { return };
        if self.play_chunks.is_empty() {
            return;
        }
        let rate = self.book.as_ref().map_or(24_000, |book| book.sample_rate);
        let at = seconds.max(0.0);
        let index = self
            .chunk_starts
            .iter()
            .rposition(|start| *start <= at)
            .unwrap_or(0);
        let offset = ((at - self.chunk_starts[index]) * rate as f32) as usize;
        let offset = offset.min(self.play_chunks[index].len().saturating_sub(1));

        player.stop();
        self.source_starts.clear();
        let mut out = seek_position(at, self.speed).as_secs_f32();
        for (i, chunk) in self.play_chunks.iter().enumerate().skip(index) {
            let start = if i == index { offset } else { 0 };
            // shortcut: only the next two sources are primed; later chunk
            // boundaries may gap, upgrade if that is audible.
            player.append(StretchSource::new(
                Arc::clone(chunk),
                rate,
                self.speed,
                start,
                i <= index + 1,
            ));
            self.source_starts.push(out);
            let frames = chunk.len().saturating_sub(start) as f64;
            out += (frames / rate as f64 / self.speed as f64) as f32;
        }
        player.pause();
        self.player_loaded = true;
        player.play();
        self.playing = true;
    }

    fn toggle(&mut self) {
        if self.book.is_none() || self.play_chunks.is_empty() {
            self.status = if self.receiver.is_some() {
                "Audio is still generating...".to_string()
            } else {
                "Load a PDF first.".to_string()
            };
            return;
        }
        let Some(player) = &self.player else { return };
        if self.playing {
            player.pause();
            self.playing = false;
        } else {
            let at = book_time(self.position(), self.speed);
            self.start_at(at);
        }
    }

    fn skip(&mut self, delta: isize) {
        let Some(book) = &self.book else {
            self.status = "Load a PDF first.".to_string();
            return;
        };
        let current = active(book, book_time(self.position(), self.speed)).0 as isize;
        let target = (current + delta).clamp(0, book.sentences.len() as isize - 1) as usize;
        let at = book.sentences[target].start;
        self.start_at(at);
    }

    fn stop(&mut self) {
        if let Some(player) = &self.player {
            player.stop();
        }
        self.playing = false;
        self.player_loaded = false;
        self.source_starts.clear();
    }

    fn close_document(&mut self) {
        // Stop the synthesis thread; its remaining messages are dropped with
        // the receiver, so a new document can be opened right away.
        self.cancel
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.receiver = None;
        self.synth = None;
        self.stop();
        self.book = None;
        self.document = None;
        self.pdf_document = None;
        self.search_open = false;
        self.search_scroll = false;
        self.textures.clear();
        self.play_chunks.clear();
        self.chunk_starts.clear();
        self.last_scrolled = None;
        self.hl_anim = None;
        self.progress = None;
        self.refresh_search();
        self.status = "Document closed.".to_string();
    }

    fn clear_cache(&mut self, pdf: &Path) {
        let name = file_name(pdf);
        // The synthesis thread would rewrite the cache we just deleted.
        if Path::new(&self.path) == pdf && self.receiver.is_some() {
            self.status = "Still generating audio. Wait before clearing the cache.".into();
            return;
        }
        match voice::clear_cache(pdf) {
            Ok(()) => {
                self.timings.remove(pdf);
                self.progress = None;
                if Path::new(&self.path) == pdf {
                    self.stop();
                    self.book = None;
                    self.document = None;
                    self.pdf_document = None;
                    self.textures.clear();
                    self.play_chunks.clear();
                    self.chunk_starts.clear();
                    self.last_scrolled = None;
                    self.hl_anim = None;
                    self.status = format!("Cache cleared for {name}. Reload to regenerate.");
                } else {
                    self.status = format!("Cache cleared for {name}.");
                }
                self.refresh_search();
            }
            Err(e) => self.status = format!("Could not clear cache: {e:#}"),
        }
    }

    fn remove_library_entry(&mut self, pdf: &Path) {
        self.library.retain(|entry| entry.path != pdf);
        save_library(&self.library);
    }

    fn move_library_entry(&mut self, pdf: &Path, category: Option<String>) {
        if let Some(entry) = self.library.iter_mut().find(|entry| entry.path == pdf) {
            entry.category = category;
        }
        save_library(&self.library);
    }

    fn set_zoom(&mut self, zoom: f32) {
        self.zoom = zoom.clamp(0.5, 2.5);
    }

    fn toggle_contrast(&mut self) {
        self.contrast = !self.contrast;
        self.textures.clear();
    }

    fn toggle_dark_page(&mut self) {
        self.dark_page = !self.dark_page;
        self.textures.clear();
    }

    fn refresh_search(&mut self) {
        self.search_matches = self
            .document
            .as_ref()
            .map(|doc| find_matches(&doc.text, &self.search_query))
            .unwrap_or_default();
        self.search_index = 0;
        self.search_scroll = !self.search_matches.is_empty();
    }

    fn move_search(&mut self, delta: isize) {
        self.search_index = step_index(self.search_index, delta, self.search_matches.len());
        self.search_scroll = !self.search_matches.is_empty();
    }

    fn library_row(&mut self, ui: &mut egui::Ui, entry: LibraryEntry) {
        let pdf = &entry.path;
        let current = Path::new(&self.path) == pdf;
        // Flat, full-width rows: only hover, press and the
        // current row get a fill.
        tone(
            ui,
            Color32::TRANSPARENT,
            WIDGET_ACTIVE,
            WIDGET_ACTIVE,
            |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let row = ui.cursor().min;
                    let width = ui.available_width() - 30.0;
                    if current {
                        // One fill behind the whole row: the
                        // buttons on it are transparent at rest.
                        ui.painter().rect_filled(
                            egui::Rect::from_min_size(row, Vec2::new(width + 30.0, 26.0)),
                            CornerRadius::same(8),
                            WIDGET_HOVER,
                        );
                    }
                    let label = if current {
                        RichText::new(file_name(pdf))
                            .color(Color32::WHITE)
                            .size(13.0)
                            .strong()
                    } else {
                        RichText::new(file_name(pdf)).color(TEXT_SOFT).size(13.0)
                    };
                    let open = ui.add_sized(
                        Vec2::new(width, 26.0),
                        Button::new(label)
                            // A grow atom after the label keeps it left-aligned
                            // inside the full-width row.
                            .right_text("")
                            .corner_radius(CornerRadius::same(8))
                            .truncate(),
                    );
                    if open.clicked() {
                        self.path = pdf.to_string_lossy().into_owned();
                        self.load();
                    }
                    open.on_hover_text(pdf.to_string_lossy());
                    let info_pdf = pdf.canonicalize().unwrap_or_else(|_| pdf.clone());
                    let mut categories: Vec<String> = Vec::new();
                    for category in self.library.iter().filter_map(|e| e.category.as_ref()) {
                        if !categories.iter().any(|c| c == category) {
                            categories.push(category.clone());
                        }
                    }
                    let button = ui
                        .push_id(pdf, |ui| {
                            tone(
                                ui,
                                Color32::TRANSPARENT,
                                WIDGET_HOVER,
                                WIDGET_ACTIVE,
                                |ui| {
                                    // The dots plus egui's button padding are
                                    // wider than 26, so drop the padding to
                                    // keep the box square.
                                    ui.spacing_mut().button_padding = Vec2::ZERO;
                                    let button = ui.add_sized(
                                        Vec2::splat(26.0),
                                        Button::new(RichText::new("⋯").size(16.0).color(MUTED))
                                            .corner_radius(CornerRadius::same(13)),
                                    );
                                    egui::Popup::menu(&button).show(|ui| {
                                        if ui.button("Info").clicked() {
                                            self.info = Some(info_pdf.clone());
                                            ui.close();
                                        }
                                        ui.menu_button("Move to", |ui| {
                                            if ui.button("Uncategorized").clicked() {
                                                self.move_library_entry(pdf, None);
                                                ui.close();
                                            }
                                            for category in &categories {
                                                if ui.button(category).clicked() {
                                                    self.move_library_entry(
                                                        pdf,
                                                        Some(category.clone()),
                                                    );
                                                    ui.close();
                                                }
                                            }
                                            ui.separator();
                                            if ui.button("New category…").clicked() {
                                                self.category_prompt = Some(pdf.clone());
                                                self.category_name.clear();
                                                ui.close();
                                            }
                                        });
                                        if ui.button("Remove from library").clicked() {
                                            self.remove_library_entry(pdf);
                                            ui.close();
                                        }
                                        if ui.button("Delete audio…").clicked() {
                                            self.confirm_delete = Some(pdf.clone());
                                            ui.close();
                                        }
                                    });
                                    button
                                },
                            )
                        })
                        .inner;
                    button.on_hover_text("More options");
                });
            },
        );
    }

    fn highlight_boxes(
        &self,
        sentence: usize,
        word: Option<usize>,
    ) -> (Vec<CharBox>, Vec<CharBox>) {
        let (Some(book), Some(document)) = (&self.book, &self.document) else {
            return (Vec::new(), Vec::new());
        };
        let Some(sentence) = book.sentences.get(sentence) else {
            return (Vec::new(), Vec::new());
        };
        let base = sentence.start_byte;
        let all = merge_line_boxes(&document.boxes(base, base + sentence.text.len()));
        let current = word
            .and_then(|i| cluster_range(document, sentence, base, i))
            .map(|(start, end)| merge_line_boxes(&document.boxes(base + start, base + end)))
            .unwrap_or_default();
        // One sentence can span a whole table. Keep its background band to the
        // current word's line segment instead of painting every row and column.
        let all = match union_box(&current) {
            Some(target) => all
                .into_iter()
                .filter(|b| same_segment(*b, target))
                .collect(),
            None => all,
        };
        (all, current)
    }

    fn first_active_box(&self, sentence: usize) -> Option<CharBox> {
        let book = self.book.as_ref()?;
        let document = self.document.as_ref()?;
        let sentence = book.sentences.get(sentence)?;
        document.first_box(
            sentence.start_byte,
            sentence.start_byte + sentence.text.len(),
        )
    }

    fn word_at(
        &self,
        page: usize,
        pos: egui::Pos2,
        layout: &pdf::PageLayout,
        rect: egui::Rect,
    ) -> Option<f32> {
        let book = self.book.as_ref()?;
        let document = self.document.as_ref()?;
        word_at(book, document, page, pos, layout, rect)
    }

    fn page_texture(
        &mut self,
        ctx: &egui::Context,
        page: usize,
        width: u32,
    ) -> Option<(egui::TextureHandle, egui::TextureHandle)> {
        if self.texture_width == width {
            if let Some(textures) = self.textures.get(&page) {
                return Some(textures.clone());
            }
        } else {
            self.textures.clear();
            self.texture_width = width;
        }
        let (mut rgba, w, h) =
            pdf::render_page(*self.pdf_document.as_ref()?, page, width as f32).ok()?;
        let mut ink = ink_mask(&rgba);
        if self.contrast || self.dark_page {
            tune_page(&mut rgba, self.contrast, self.dark_page);
            tune_page(&mut ink, self.contrast, self.dark_page);
        }
        let size = [w as usize, h as usize];
        let page_texture = ctx.load_texture(
            format!("page-{page}"),
            egui::ColorImage::from_rgba_unmultiplied(size, &rgba),
            egui::TextureOptions::LINEAR,
        );
        let ink_texture = ctx.load_texture(
            format!("ink-{page}"),
            egui::ColorImage::from_rgba_unmultiplied(size, &ink),
            egui::TextureOptions::LINEAR,
        );
        let textures = (page_texture, ink_texture);
        self.textures.insert(page, textures.clone());
        Some(textures)
    }
}

/// Collapses neighbouring glyph boxes on the same PDF line into one strip,
/// including the small gaps that are word spaces.
fn main() -> eframe::Result<()> {
    // assets/readalong.svg is the source; this PNG is the raster winit needs.
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/readalong.png"))
        .expect("invalid app icon");
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 860.0])
            // Wayland has no window-icon protocol: Plasma resolves the taskbar
            // and title-bar icon by matching this id against readalong.desktop.
            .with_app_id("readalong")
            .with_icon(icon),
        ..Default::default()
    };
    eframe::run_native(
        "ReadAlong",
        options,
        Box::new(|cc| Ok(Box::new(ReadAlong::new(cc)))),
    )
}

#[cfg(test)]
mod smoke;
