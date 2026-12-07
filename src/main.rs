mod math;
mod pdf;
mod phonemes;
mod text;
mod voice;
mod webgpu_tts;

use eframe::egui;
use egui::{
    Align, Button, Color32, CornerRadius, Frame, Label, Layout, Margin, Rect, RichText, Stroke,
    Vec2, Visuals,
};
use pdf::{CharBox, PdfBook, PdfDocument};
use rodio::{DeviceSinkBuilder, MixerDeviceSink, Player, Source};
use rubberband::{Options, Stretcher};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::num::NonZero;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::time::Duration;

use voice::{Book, TimedSentence};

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

const STRETCH_BLOCK: usize = 8_192;

/// A rodio source that changes tempo without changing pitch. Input chunks are
/// shared with the app, so seeking and speed changes never copy the track.
struct StretchSource {
    samples: Arc<Vec<f32>>,
    rate: u32,
    cursor: usize,
    speed: f32,
    stretcher: Option<Stretcher>,
    out: VecDeque<f32>,
    input_done: bool,
    output_done: bool,
    /// Polls with no output after the final block; ends the stream if stuck.
    stalled: usize,
    delay_left: usize,
}

impl StretchSource {
    fn new(samples: Arc<Vec<f32>>, rate: u32, speed: f32, start: usize, prime: bool) -> Self {
        let mut source = Self {
            samples,
            rate,
            cursor: start,
            speed,
            stretcher: None,
            out: VecDeque::new(),
            input_done: false,
            output_done: false,
            stalled: 0,
            delay_left: 0,
        };
        if (speed - 1.0).abs() >= 0.01 && source.cursor < source.samples.len() {
            let mut stretcher =
                Stretcher::new(rate, 1, Options::PROCESS_REALTIME, 1.0 / speed as f64, 1.0);
            stretcher.set_max_process_size(STRETCH_BLOCK as u32);
            source.delay_left = stretcher.start_delay() as usize;
            source.stretcher = Some(stretcher);
            if prime {
                // Prime enough output that swapping sources does not start with
                // silence while the stretcher builds its first stretch profile.
                let target = (rate as f32 * 0.4) as usize + source.delay_left + STRETCH_BLOCK;
                while source.out.len() < target
                    && !source.output_done
                    && source.cursor < source.samples.len()
                {
                    source.fill();
                }
                source.drop_delay();
            }
        }
        source
    }

    fn fill(&mut self) {
        let Some(stretcher) = self.stretcher.as_mut() else {
            return;
        };
        // Realtime mode also reports "no output yet" as the finished marker, so
        // only the state after the final block counts as the end of the audio.
        match stretcher.available() {
            Some(frames) if frames > 0 => {
                self.stalled = 0;
                let mut buf = vec![0.0f32; (frames as usize).min(STRETCH_BLOCK)];
                let got = stretcher.retrieve(&mut [&mut buf]) as usize;
                self.out.extend(buf[..got].iter().copied());
            }
            None if self.input_done => self.output_done = true,
            _ if self.input_done => {
                self.stalled += 1;
                if self.stalled > 32 {
                    self.output_done = true;
                }
            }
            _ => {
                let want = (stretcher.samples_required() as usize).clamp(1, STRETCH_BLOCK);
                let end = (self.cursor + want).min(self.samples.len());
                let final_block = end == self.samples.len();
                stretcher.process(&[&self.samples[self.cursor..end]], final_block);
                self.cursor = end;
                self.input_done = final_block;
            }
        }
    }

    fn drop_delay(&mut self) {
        let n = self.delay_left.min(self.out.len());
        self.out.drain(..n);
        self.delay_left -= n;
    }
}

impl Iterator for StretchSource {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if self.stretcher.is_none() {
            let sample = self.samples.get(self.cursor).copied();
            if sample.is_some() {
                self.cursor += 1;
            }
            return sample;
        }
        loop {
            if !self.out.is_empty() {
                self.drop_delay();
                if let Some(sample) = self.out.pop_front() {
                    return Some(sample);
                }
            }
            if self.output_done {
                return None;
            }
            self.fill();
        }
    }
}

impl Source for StretchSource {
    fn current_span_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> NonZero<u16> {
        NonZero::new(1).unwrap()
    }

    fn sample_rate(&self) -> NonZero<u32> {
        NonZero::new(self.rate).unwrap()
    }

    fn total_duration(&self) -> Option<Duration> {
        let remaining = self.samples.len().saturating_sub(self.cursor) as f64;
        Some(Duration::from_secs_f64(
            remaining / self.rate as f64 / self.speed as f64,
        ))
    }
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
fn merge_line_boxes(boxes: &[CharBox]) -> Vec<CharBox> {
    let mut lines: Vec<(usize, f32, f32, CharBox)> = Vec::new();
    for &b in boxes {
        let center = (b.ink_bottom + b.ink_top) * 0.5;
        // Glyph height sets how close two boxes must be to be one line, but a
        // font whose box spans the whole line height must not reach the line
        // below: 5pt is wider than one printed line's own glyph spread.
        let tolerance = ((b.ink_top - b.ink_bottom).abs() * 0.6).clamp(1.5, 5.0);
        let gap_limit = (tolerance * 2.0).clamp(4.0, 10.0);
        if let Some((_, line_center, line_tolerance, merged)) = lines
            .iter_mut()
            .filter(|(page, line_center, line_tolerance, merged)| {
                *page == b.page
                    && (center - *line_center).abs() <= line_tolerance.max(tolerance)
                    // A table's columns share a line but are far apart; a strip
                    // must not bridge them and paint the whole row.
                    && (b.left - merged.right).max(merged.left - b.right) <= gap_limit
            })
            .min_by(|a, other| (a.1 - center).abs().total_cmp(&(other.1 - center).abs()))
        {
            merged.left = merged.left.min(b.left);
            merged.right = merged.right.max(b.right);
            merged.ink_bottom = merged.ink_bottom.min(b.ink_bottom);
            merged.ink_top = merged.ink_top.max(b.ink_top);
            *line_center = (*line_center + center) * 0.5;
            *line_tolerance = line_tolerance.max(tolerance);
        } else {
            lines.push((b.page, center, tolerance, b));
        }
    }
    lines.into_iter().map(|(_, _, _, b)| b).collect()
}

/// Highlighted glyphs are redrawn as several small clips. One union would
/// repaint every glyph inside the bounding box, multiplying the ink contrast.
fn ink_clip_boxes(boxes: &[CharBox], page: usize) -> Vec<CharBox> {
    let on_page: Vec<CharBox> = boxes.iter().copied().filter(|b| b.page == page).collect();
    merge_line_boxes(&on_page)
}

/// Same visual line and horizontal segment: a table's columns share a line but
/// must not light up together.
fn same_segment(a: CharBox, b: CharBox) -> bool {
    let center = |c: CharBox| (c.ink_bottom + c.ink_top) * 0.5;
    a.page == b.page
        && (center(a) - center(b)).abs() <= 5.0
        && (a.left - b.right).max(b.left - a.right) <= 6.0
}

/// A printed symbol like ŷ_i is spoken as several words ("y bar sub i"), so the
/// whole symbol lights up while any of its parts is spoken: the parts touch each
/// other in the page, while words in prose are separated by a space.
fn cluster_range(
    document: &PdfBook,
    sentence: &TimedSentence,
    base: usize,
    index: usize,
) -> Option<(usize, usize)> {
    let word = sentence.words.get(index)?;
    let mut cluster = union_box(&document.boxes(base + word.start_byte, base + word.end_byte))?;
    let mut span = (word.start_byte, word.end_byte);
    for step in [-1, 1] {
        let mut at = index;
        while let Some(next_index) = at.checked_add_signed(step) {
            let Some(next) = sentence.words.get(next_index) else {
                break;
            };
            let Some(box_) =
                union_box(&document.boxes(base + next.start_byte, base + next.end_byte))
            else {
                break;
            };
            if !attached(cluster, box_) {
                break;
            }
            cluster = union_box(&[cluster, box_])?;
            if step < 0 {
                span.0 = next.start_byte;
            } else {
                span.1 = next.end_byte;
            }
            at = next_index;
        }
    }
    Some(span)
}

/// Mixes two boxes in page space; the marker slide stays in page space so the
/// page's scroll offset and scale apply to both ends equally.
fn slide(from: CharBox, to: CharBox, t: f32) -> CharBox {
    let mix = |a: f32, b: f32| a + (b - a) * t;
    CharBox {
        page: to.page,
        left: mix(from.left, to.left),
        right: mix(from.right, to.right),
        bottom: mix(from.bottom, to.bottom),
        top: mix(from.top, to.top),
        ink_bottom: mix(from.ink_bottom, to.ink_bottom),
        ink_top: mix(from.ink_top, to.ink_top),
    }
}

fn union_box(boxes: &[CharBox]) -> Option<CharBox> {
    let mut out = *boxes.first()?;
    for b in &boxes[1..] {
        out.left = out.left.min(b.left);
        out.right = out.right.max(b.right);
        out.bottom = out.bottom.min(b.bottom);
        out.top = out.top.max(b.top);
        out.ink_bottom = out.ink_bottom.min(b.ink_bottom);
        out.ink_top = out.ink_top.max(b.ink_top);
    }
    Some(out)
}

/// Two boxes come from one symbol when they touch, or sit above or below each
/// other with less than a space between them. 4pt is the most a bar can sit
/// above a subscript; words in prose are 4pt apart sideways, which is what
/// keeps them out of each other's cluster.
fn attached(a: CharBox, b: CharBox) -> bool {
    a.page == b.page
        && (b.left - a.right).max(a.left - b.right) <= 1.5
        && a.top.min(b.top) - a.bottom.max(b.bottom) > -4.0
}

/// Turns a white PDF page into a transparent layer containing only the ink.
/// Keeping the original ink color lets highlights sit behind the glyphs.
fn ink_mask(rgba: &[u8]) -> Vec<u8> {
    rgba.chunks_exact(4)
        .flat_map(|pixel| {
            let min = pixel[0].min(pixel[1]).min(pixel[2]);
            let alpha = 255 - min;
            if alpha == 0 {
                return [0, 0, 0, 0];
            }
            let background = 255 - alpha as u16;
            let channel = |value: u8| {
                ((value as u16).saturating_sub(background) * 255 / alpha as u16).min(255) as u8
            };
            [
                channel(pixel[0]),
                channel(pixel[1]),
                channel(pixel[2]),
                alpha,
            ]
        })
        .collect()
}

/// Stretch ink away from paper gray, then optionally invert for dark reading.
/// Alpha is untouched, so the mask still clips highlights to the same glyphs.
fn tune_page(rgba: &mut [u8], contrast: bool, dark: bool) {
    for pixel in rgba.chunks_exact_mut(4) {
        let mut rgb = [pixel[0], pixel[1], pixel[2]];
        for value in &mut rgb {
            let mut v = *value as f32 / 255.0;
            if contrast {
                // Scale ink opacity from the paper end: white stays white, and
                // every glyph keeps its antialiased shape while getting darker.
                v = 1.0 - ((1.0 - v) * 1.18).min(1.0);
            }
            *value = (v * 255.0).round() as u8;
        }
        if dark {
            for value in &mut rgb {
                *value = 255 - *value;
            }
        }
        pixel[..3].copy_from_slice(&rgb);
    }
}

fn word_at(
    book: &Book,
    document: &pdf::PdfBook,
    page: usize,
    pos: egui::Pos2,
    layout: &pdf::PageLayout,
    rect: egui::Rect,
) -> Option<f32> {
    let mut best: Option<(f32, f32)> = None;
    for sentence in &book.sentences {
        for (index, word) in sentence.words.iter().enumerate() {
            let start = sentence.start_byte + word.start_byte;
            let end = sentence.start_byte + word.end_byte;
            for b in document
                .boxes(start, end)
                .into_iter()
                .filter(|b| b.page == page)
            {
                let box_rect = pdf::screen_box(layout, b, rect);
                if !box_rect.contains(pos) {
                    continue;
                }
                let area = box_rect.width() * box_rect.height();
                if best.is_none_or(|(smallest, _)| area < smallest) {
                    // A click on any part of a symbol like ŷ_i restarts the symbol.
                    let group = cluster_range(document, sentence, sentence.start_byte, index)
                        .and_then(|(first, _)| {
                            sentence.words.iter().find(|w| w.start_byte == first)
                        })
                        .unwrap_or(word);
                    best = Some((area, sentence.start + group.start));
                }
            }
        }
    }
    best.map(|(_, start)| start)
}

fn book_time(elapsed: f32, speed: f32) -> f32 {
    elapsed * speed
}

fn seek_position(seconds: f32, speed: f32) -> Duration {
    Duration::from_secs_f32(seconds / speed)
}

fn should_stop_playback(generating: bool, at_end: bool, queue_empty: bool) -> bool {
    !generating && (at_end || queue_empty)
}

fn active(book: &Book, at: f32) -> (usize, Option<usize>) {
    let index = book
        .sentences
        .partition_point(|s| s.start <= at)
        .saturating_sub(1);
    let sentence = &book.sentences[index];
    let word = sentence
        .words
        .iter()
        .rposition(|w| at >= sentence.start + w.start)
        .or_else(|| sentence.words.first().map(|_| 0));
    (index, word)
}

fn round_button(label: &str, width: f32, color: Color32) -> Button<'_> {
    Button::new(RichText::new(label).color(color).size(13.0))
        .min_size(Vec2::new(width, 40.0))
        .corner_radius(CornerRadius::same(8))
        .truncate()
}

/// Recolors the buttons `add` adds. egui paints a button's background from
/// `weak_bg_fill`, and `Button::fill()` overrides every state, so press and
/// hover feedback has to come from the widget visuals.
fn tone<T>(
    ui: &mut egui::Ui,
    rest: Color32,
    hover: Color32,
    press: Color32,
    add: impl FnOnce(&mut egui::Ui) -> T,
) -> T {
    ui.scope(|ui| {
        let visuals = ui.visuals_mut();
        for (widget, fill) in [
            (&mut visuals.widgets.inactive, rest),
            (&mut visuals.widgets.hovered, hover),
            (&mut visuals.widgets.active, press),
        ] {
            widget.bg_fill = fill;
            widget.weak_bg_fill = fill;
            widget.bg_stroke = Stroke::NONE;
        }
        add(ui)
    })
    .inner
}

/// Transport buttons that sit next to the accent one: hairline at rest,
/// filled on hover and press.
fn secondary<T>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> T) -> T {
    tone(
        ui,
        Color32::TRANSPARENT,
        WIDGET_HOVER,
        WIDGET_ACTIVE,
        |ui| {
            let visuals = ui.visuals_mut();
            visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, CONTROL_STROKE);
            visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, TEXT_SOFT);
            visuals.widgets.active.bg_stroke = Stroke::new(1.0, TEXT_SOFT);
            add(ui)
        },
    )
}

#[derive(Clone, Copy)]
enum Glyph {
    ChevronLeft,
    ChevronRight,
    Close,
}

/// A dialog's fill and scrim fade in together over 140ms, so the panel does
/// not appear as a hard cut over the page.
fn dialog_frame(ctx: &egui::Context, progress: f32) -> egui::Frame {
    let ease = progress * (2.0 - progress);
    egui::Frame::popup(&ctx.style_of(ctx.theme())).fill(Color32::from_rgba_unmultiplied(
        BG.r(),
        BG.g(),
        BG.b(),
        (255.0 * ease) as u8,
    ))
}

fn dialog_backdrop(progress: f32) -> Color32 {
    Color32::from_black_alpha((100.0 * progress * (2.0 - progress)) as u8)
}

/// A painter-drawn icon on a plain hit area: no button chrome, no icon dependency.
fn glyph_button(ui: &mut egui::Ui, glyph: Glyph, color: Color32) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(26.0), egui::Sense::click());
    let painter = ui.painter_at(rect);
    let down = response.is_pointer_button_down_on();
    if response.hovered() || down {
        // Halo one size bigger than the glyph so the hit area is visible.
        painter.circle_filled(
            rect.center(),
            rect.height() * 0.55,
            if down { WIDGET_BG } else { WIDGET_ACTIVE },
        );
    }
    let stroke = Stroke::new(2.5, if response.hovered() { TEXT_SOFT } else { color });
    let (c, r) = (rect.center(), rect.height() * 0.62);
    match glyph {
        Glyph::ChevronLeft => {
            painter.line_segment(
                [
                    egui::pos2(c.x + r * 0.22, c.y - r * 0.42),
                    egui::pos2(c.x - r * 0.18, c.y),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    egui::pos2(c.x - r * 0.18, c.y),
                    egui::pos2(c.x + r * 0.22, c.y + r * 0.42),
                ],
                stroke,
            );
        }
        Glyph::ChevronRight => {
            painter.line_segment(
                [
                    egui::pos2(c.x - r * 0.22, c.y - r * 0.42),
                    egui::pos2(c.x + r * 0.18, c.y),
                ],
                stroke,
            );
            painter.line_segment(
                [
                    egui::pos2(c.x + r * 0.18, c.y),
                    egui::pos2(c.x - r * 0.22, c.y + r * 0.42),
                ],
                stroke,
            );
        }
        Glyph::Close => {
            let d = r * 0.34;
            painter.line_segment(
                [egui::pos2(c.x - d, c.y - d), egui::pos2(c.x + d, c.y + d)],
                stroke,
            );
            painter.line_segment(
                [egui::pos2(c.x - d, c.y + d), egui::pos2(c.x + d, c.y - d)],
                stroke,
            );
        }
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

impl eframe::App for ReadAlong {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Some(path) = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| PathBuf::from(f.path()))
                .next()
        }) {
            self.path = path.to_string_lossy().into_owned();
            self.load();
        }
        self.poll();

        let width = ctx.viewport_rect().width();
        if width != self.last_width {
            self.last_width = width;
            // A narrow window leaves the page too little room for both. The
            // sidebar is 240 wide, so 700 keeps the page above ~450.
            if width < 700.0 {
                self.sidebar_open = false;
            }
        }
        let modal_open = self.info.is_some()
            || self.confirm_delete.is_some()
            || self.category_prompt.is_some()
            || self.help_open;
        if self.search_open && !modal_open && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.search_open = false;
        }
        // egui hands keys to a focused widget, so global shortcuts only apply
        // when nothing owns focus.
        if !modal_open && ctx.memory(|mem| mem.focused().is_none()) {
            let keys = ctx.input(|i| {
                (
                    i.key_pressed(egui::Key::Space),
                    i.key_pressed(egui::Key::ArrowLeft),
                    i.key_pressed(egui::Key::ArrowRight),
                    i.key_pressed(egui::Key::Minus) && !i.modifiers.ctrl,
                    (i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals))
                        && !i.modifiers.ctrl,
                    i.key_pressed(egui::Key::Questionmark),
                    i.key_pressed(egui::Key::B) && i.modifiers.ctrl,
                    i.key_pressed(egui::Key::F) && i.modifiers.ctrl,
                    i.key_pressed(egui::Key::Minus) && i.modifiers.ctrl,
                    (i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals))
                        && i.modifiers.ctrl,
                    i.key_pressed(egui::Key::D) && i.modifiers.ctrl,
                )
            });
            if keys.0 {
                self.toggle();
            }
            if keys.1 {
                self.skip(-1);
            }
            if keys.2 {
                self.skip(1);
            }
            if keys.3 {
                let rate = speed_step(self.speed, -1);
                self.set_speed(rate);
            }
            if keys.4 {
                let rate = speed_step(self.speed, 1);
                self.set_speed(rate);
            }
            if keys.5 {
                self.help_open = true;
            }
            if keys.6 {
                self.sidebar_open = !self.sidebar_open;
            }
            if keys.7 && self.document.is_some() {
                self.search_open = true;
                self.search_focus = true;
            }
            if keys.8 {
                self.set_zoom(self.zoom - 0.1);
            }
            if keys.9 {
                self.set_zoom(self.zoom + 0.1);
            }
            if keys.10 {
                self.toggle_dark_page();
            }
        }
        if let Some(slide) = &mut self.hl_anim {
            slide.3 = (slide.3 + ctx.input(|i| i.stable_dt) / 0.14).min(1.0);
            if slide.3 < 1.0 {
                ctx.request_repaint();
            }
        }
        if self.info.is_some()
            || self.confirm_delete.is_some()
            || self.category_prompt.is_some()
            || self.help_open
        {
            if self.dialog_t < 1.0 {
                self.dialog_t = (self.dialog_t + ctx.input(|i| i.stable_dt) / 0.14).min(1.0);
                ctx.request_repaint();
            }
        } else {
            self.dialog_t = 0.0;
        }

        if self.playing {
            if let Some(book) = &self.book {
                let at_end = self.position() >= book.duration / self.speed - 0.01;
                let queue_empty = self.player.as_ref().is_some_and(|p| p.empty());
                if should_stop_playback(self.receiver.is_some(), at_end, queue_empty) {
                    self.stop();
                }
            }
        }
        if self.playing || self.receiver.is_some() {
            ctx.request_repaint();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.sidebar_open {
            egui::Panel::left("sidebar")
                .exact_size(240.0)
                // Panel-wide 12px inset so no content hugs the window edge.
                .frame(
                    Frame::new()
                        .fill(SIDEBAR)
                        .inner_margin(Margin::symmetric(12, 0))
                        .stroke(Stroke::NONE),
                )
                .show(ui, |ui| {
                    ui.add_space(18.0);
                    ui.horizontal(|ui| {
                        ui.add_space(2.0);
                        ui.label(
                            RichText::new("ReadAlong")
                                .color(Color32::WHITE)
                                .size(20.0)
                                .strong(),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if glyph_button(ui, Glyph::ChevronLeft, MUTED).clicked() {
                                self.sidebar_open = false;
                            }
                        });
                    });
                    ui.add_space(32.0);
                    ui.label(RichText::new("Library").color(MUTED).size(12.0).strong());
                    ui.add_space(8.0);
                    ui.add(
                        egui::TextEdit::singleline(&mut self.library_filter)
                            .hint_text("Filter by name or category")
                            .desired_width(ui.available_width()),
                    );
                    ui.add_space(8.0);
                    let entries: Vec<LibraryEntry> = self
                        .library
                        .iter()
                        .filter(|entry| library_matches(entry, &self.library_filter))
                        .cloned()
                        .collect();
                    if self.library.is_empty() {
                        ui.label(RichText::new("No PDFs added yet").color(MUTED).size(13.0));
                    } else if entries.is_empty() {
                        ui.label(RichText::new("No matching PDFs").color(MUTED).size(13.0));
                    } else {
                        let mut groups: Vec<(Option<String>, Vec<LibraryEntry>)> = Vec::new();
                        for entry in entries {
                            if let Some((_, entries)) = groups
                                .iter_mut()
                                .find(|(category, _)| *category == entry.category)
                            {
                                entries.push(entry);
                            } else {
                                // Uncategorized always leads; other categories
                                // keep the order in which they first appear.
                                let at = if entry.category.is_none() {
                                    0
                                } else {
                                    groups.len()
                                };
                                groups.insert(at, (entry.category.clone(), vec![entry]));
                            }
                        }
                        for (i, (category, entries)) in groups.into_iter().enumerate() {
                            if i > 0 {
                                ui.add_space(12.0);
                            }
                            let (name, color) = match &category {
                                Some(name) => (name.as_str(), WORD_HL),
                                None => ("Uncategorized", MUTED),
                            };
                            ui.label(
                                RichText::new(format!("{} ({})", name, entries.len()))
                                    .color(color)
                                    .size(11.0)
                                    .strong(),
                            );
                            ui.add_space(4.0);
                            for entry in entries {
                                self.library_row(ui, entry);
                            }
                        }
                    }

                    ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
                        ui.add_space(12.0);
                        // With a document open the transport strip carries
                        // the status, so do not print it twice.
                        if self.document.is_none() {
                            ui.label(RichText::new(&self.status).color(MUTED).size(12.0));
                            ui.add_space(8.0);
                        }
                        ui.horizontal(|ui| {
                            // Leave room for the Load button: an infinite field
                            // squeezes it until its label truncates.
                            let field = ui.add(
                                egui::TextEdit::singleline(&mut self.path)
                                    .hint_text("Paste a PDF path")
                                    .desired_width(ui.available_width() - 56.0),
                            );
                            field.on_hover_text(Path::new(&self.path).display().to_string());
                            if ui
                                .add(
                                    Button::new("Load")
                                        .corner_radius(CornerRadius::same(8))
                                        .truncate(),
                                )
                                .clicked()
                            {
                                self.load();
                            }
                        });
                    });
                });
        }

        egui::CentralPanel::default()
            .frame(Frame::new().fill(PANEL).stroke(Stroke::NONE))
            .show(ui, |ui| {
                let mut position = self.position();
                let book_position = book_time(position, self.speed);
                let (current_sentence, current_word) = self
                    .book
                    .as_ref()
                    .map(|book| active(book, book_position))
                    .unwrap_or((0, None));
                let pages = self
                    .document
                    .as_ref()
                    .map(|d| d.pages.clone())
                    .unwrap_or_default();
                let has_document = self.document.is_some();
                let (sentence_boxes, word_boxes) =
                    self.highlight_boxes(current_sentence, current_word);
                let first_active_box = self.first_active_box(current_sentence);
                let (sentence_fill, word_fill, match_fill, match_active_fill) =
                    highlight_colors(self.dark_page);
                let duration = self
                    .book
                    .as_ref()
                    .map(|b| b.duration / self.speed)
                    .unwrap_or(1.0);
                let status = self.status.clone();

                egui::Panel::top("docbar")
                    .exact_size(64.0)
                    .resizable(false)
                    .show_separator_line(false)
                    .frame(Frame::NONE)
                    .show(ui, |ui| {
                        // The row fills the panel height and centers its
                        // children; manual spacing would push them down.
                        ui.horizontal_centered(|ui| {
                            ui.add_space(8.0);
                            if !self.sidebar_open {
                                if glyph_button(ui, Glyph::ChevronRight, MUTED).clicked() {
                                    self.sidebar_open = true;
                                }
                                ui.add_space(8.0);
                            }
                            let title = if self.book.is_some() {
                                Path::new(&self.path)
                                    .file_name()
                                    .map(|s| s.to_string_lossy().into_owned())
                                    .unwrap_or_else(|| self.path.clone())
                            } else {
                                "No document".to_string()
                            };
                            // Plain strong title: a Frame here stretches to
                            // fill the remaining docbar height.
                            ui.label(
                                RichText::new(title)
                                    .color(Color32::WHITE)
                                    .strong()
                                    .size(13.0),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.add_space(12.0);
                                if self.document.is_some()
                                    && glyph_button(ui, Glyph::Close, MUTED)
                                        .on_hover_text("Close document")
                                        .clicked()
                                {
                                    self.close_document();
                                }
                                ui.add_space(6.0);
                                let help = tone(
                                    ui,
                                    Color32::TRANSPARENT,
                                    WIDGET_HOVER,
                                    WIDGET_ACTIVE,
                                    |ui| {
                                        ui.add(
                                            Button::new(RichText::new("?").color(MUTED).size(13.0))
                                                .min_size(Vec2::splat(26.0))
                                                .corner_radius(CornerRadius::same(13)),
                                        )
                                        .on_hover_text("Keyboard shortcuts (?)")
                                        .clicked()
                                    },
                                );
                                if help {
                                    self.help_open = true;
                                }
                                ui.add_space(6.0);
                                if has_document {
                                    let find = tone(
                                        ui,
                                        Color32::TRANSPARENT,
                                        WIDGET_HOVER,
                                        WIDGET_ACTIVE,
                                        |ui| {
                                            ui.add(
                                                Button::new(
                                                    RichText::new("Find")
                                                        .color(TEXT_SOFT)
                                                        .size(12.0),
                                                )
                                                .corner_radius(CornerRadius::same(8)),
                                            )
                                            .on_hover_text("Find in document (Ctrl+F)")
                                            .clicked()
                                        },
                                    );
                                    if find {
                                        self.search_open = true;
                                        self.search_focus = true;
                                    }
                                }
                                if has_document {
                                    let view_button = |ui: &mut egui::Ui,
                                                       label: &str,
                                                       hover: &str,
                                                       color: Color32|
                                     -> bool {
                                        tone(
                                            ui,
                                            Color32::TRANSPARENT,
                                            WIDGET_HOVER,
                                            WIDGET_ACTIVE,
                                            |ui| {
                                                ui.add(
                                                    Button::new(
                                                        RichText::new(label)
                                                            .color(color)
                                                            .size(12.0),
                                                    )
                                                    .corner_radius(CornerRadius::same(6)),
                                                )
                                                .on_hover_text(hover)
                                                .clicked()
                                            },
                                        )
                                    };
                                    ui.add_space(6.0);
                                    if view_button(ui, "+", "Zoom in", TEXT_SOFT) {
                                        self.set_zoom(self.zoom + 0.1);
                                    }
                                    ui.label(
                                        RichText::new(format!(
                                            "{}%",
                                            (self.zoom * 100.0).round() as i32
                                        ))
                                        .color(MUTED)
                                        .size(12.0),
                                    );
                                    if view_button(ui, "−", "Zoom out", TEXT_SOFT) {
                                        self.set_zoom(self.zoom - 0.1);
                                    }
                                    if view_button(ui, "Fit", "Fit page to window", TEXT_SOFT) {
                                        self.set_zoom(1.0);
                                    }
                                    if view_button(
                                        ui,
                                        "Ink",
                                        "Toggle high-contrast ink",
                                        if self.contrast { ACCENT_HOVER } else { MUTED },
                                    ) {
                                        self.toggle_contrast();
                                    }
                                    if view_button(
                                        ui,
                                        if self.dark_page { "Light" } else { "Dark" },
                                        "Toggle dark page (Ctrl+D)",
                                        if self.dark_page { ACCENT_HOVER } else { MUTED },
                                    ) {
                                        self.toggle_dark_page();
                                    }
                                }
                                ui.add_space(10.0);
                                if let (Some(book), Some(box_)) = (&self.book, first_active_box) {
                                    ui.label(
                                        RichText::new(format!(
                                            "Page {} / {}   ·   Sentence {} / {}",
                                            box_.page + 1,
                                            pages.len(),
                                            current_sentence + 1,
                                            book.sentences.len()
                                        ))
                                        .color(MUTED)
                                        .size(12.0),
                                    );
                                }
                            });
                        });
                        // A hairline under the bar keeps generation progress
                        // visible even when the status text has to truncate.
                        if let Some((done, total)) = self.progress {
                            let rect = ui.max_rect();
                            let fraction = (done as f32 / total.max(1) as f32).clamp(0.0, 1.0);
                            ui.painter().rect_filled(
                                Rect::from_min_max(
                                    egui::pos2(rect.left(), rect.bottom() - 2.0),
                                    egui::pos2(
                                        rect.left() + rect.width() * fraction,
                                        rect.bottom(),
                                    ),
                                ),
                                CornerRadius::ZERO,
                                ACCENT,
                            );
                        }
                    });

                if self.search_open {
                    egui::Panel::top("searchbar")
                        .exact_size(44.0)
                        .resizable(false)
                        .show_separator_line(false)
                        .frame(
                            Frame::new()
                                .fill(BG)
                                .stroke(Stroke::new(1.0, CONTROL_STROKE)),
                        )
                        .show(ui, |ui| {
                            ui.horizontal_centered(|ui| {
                                ui.add_space(8.0);
                                let field = ui.add(
                                    egui::TextEdit::singleline(&mut self.search_query)
                                        .hint_text("Find in document")
                                        .desired_width(220.0),
                                );
                                if self.search_focus {
                                    field.request_focus();
                                    self.search_focus = false;
                                }
                                if field.changed() {
                                    self.refresh_search();
                                }
                                let (enter, shift) = ui.input(|i| {
                                    (i.key_pressed(egui::Key::Enter), i.modifiers.shift)
                                });
                                if enter {
                                    self.move_search(if shift { -1 } else { 1 });
                                }
                                ui.add_space(8.0);
                                let count = if self.search_query.is_empty() {
                                    String::new()
                                } else if self.search_matches.is_empty() {
                                    "No matches".to_string()
                                } else {
                                    format!(
                                        "{} / {}",
                                        self.search_index + 1,
                                        self.search_matches.len()
                                    )
                                };
                                ui.label(RichText::new(count).color(MUTED).size(12.0));
                                ui.add_space(6.0);
                                if glyph_button(ui, Glyph::ChevronLeft, MUTED)
                                    .on_hover_text("Previous match (Shift+Enter)")
                                    .clicked()
                                {
                                    self.move_search(-1);
                                }
                                if glyph_button(ui, Glyph::ChevronRight, MUTED)
                                    .on_hover_text("Next match (Enter)")
                                    .clicked()
                                {
                                    self.move_search(1);
                                }
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if glyph_button(ui, Glyph::Close, MUTED)
                                        .on_hover_text("Close find (Esc)")
                                        .clicked()
                                    {
                                        self.search_open = false;
                                    }
                                });
                            });
                        });
                }

                // An opaque strip below the page. A floating translucent
                // panel let the PDF text ghost through the controls, and egui
                // has no backdrop blur. Absent until a document is open: with
                // nothing to control it was dead weight over the page.
                if has_document {
                    egui::Panel::bottom("transport")
                        .resizable(false)
                        .show_separator_line(false)
                        .frame(
                            Frame::new()
                                .fill(BG)
                                .inner_margin(Margin::symmetric(12, 10))
                                .stroke(Stroke::new(1.0, CONTROL_STROKE)),
                        )
                        .show(ui, |ui| {
                            ui.horizontal_centered(|ui| {
                                // Until synthesis finishes there is nothing to seek.
                                ui.add_enabled_ui(self.book.is_some(), |ui| {
                                    if secondary(ui, |ui| {
                                        ui.add(round_button("Prev", 46.0, TEXT_SOFT)).clicked()
                                    }) {
                                        self.skip(-1);
                                    }
                                    let label = if self.playing { "Pause" } else { "Play" };
                                    if tone(ui, ACCENT, ACCENT_HOVER, ACCENT_PRESS, |ui| {
                                        ui.add(round_button(label, 56.0, Color32::WHITE)).clicked()
                                    }) {
                                        self.toggle();
                                    }
                                    if secondary(ui, |ui| {
                                        ui.add(round_button("Next", 46.0, TEXT_SOFT)).clicked()
                                    }) {
                                        self.skip(1);
                                    }
                                    ui.add_space(10.0);
                                    ui.scope(|ui| {
                                        // The filled part of the rail uses the selection colour,
                                        // the rest `inactive.bg_fill`.
                                        ui.visuals_mut().selection.bg_fill = ACCENT;
                                        ui.visuals_mut().widgets.inactive.bg_fill = WIDGET_BG;
                                        let slider =
                                            egui::Slider::new(&mut position, 0.0..=duration)
                                                .show_value(false)
                                                .trailing_fill(true);
                                        let width =
                                            (ui.available_width() - 430.0).clamp(120.0, 260.0);
                                        if ui.add_sized(Vec2::new(width, 20.0), slider).changed() {
                                            self.start_at(book_time(position, self.speed));
                                        }
                                    });
                                    ui.add_space(4.0);
                                    ui.label(
                                        RichText::new(format!(
                                            "{} / {}",
                                            format_time(position),
                                            format_time(duration)
                                        ))
                                        .color(TEXT_SOFT)
                                        .size(12.0),
                                    );
                                    ui.add_space(4.0);
                                    tone(
                                        ui,
                                        Color32::TRANSPARENT,
                                        WIDGET_HOVER,
                                        WIDGET_ACTIVE,
                                        |ui| {
                                            for &rate in SPEEDS.iter() {
                                                let selected = (rate - self.speed).abs() < 0.01;
                                                let name = if rate == 1.0 {
                                                    "1x".to_string()
                                                } else {
                                                    format!("{rate}x")
                                                };
                                                let text = if selected {
                                                    RichText::new(name)
                                                        .color(Color32::WHITE)
                                                        .size(12.0)
                                                        .strong()
                                                } else {
                                                    RichText::new(name).color(MUTED).size(12.0)
                                                };
                                                let button = Button::new(text)
                                                    .min_size(Vec2::new(34.0, 26.0))
                                                    .corner_radius(CornerRadius::same(6))
                                                    .truncate();
                                                let clicked = if selected {
                                                    tone(
                                                        ui,
                                                        ACCENT,
                                                        ACCENT_HOVER,
                                                        ACCENT_PRESS,
                                                        |ui| ui.add(button).clicked(),
                                                    )
                                                } else {
                                                    ui.add(button).clicked()
                                                };
                                                if clicked {
                                                    self.set_speed(rate);
                                                }
                                            }
                                        },
                                    );
                                });
                                // Feedback belongs next to the control it describes.
                                // Truncate it rather than dropping it on narrow windows.
                                if !status.is_empty() {
                                    ui.add_space(12.0);
                                    ui.add(
                                        Label::new(
                                            RichText::new(status.as_str()).color(MUTED).size(12.0),
                                        )
                                        .truncate(),
                                    );
                                }
                            });
                        });
                }

                let mut seek = None;
                egui::ScrollArea::both().show(ui, |ui| {
                    if !has_document {
                        // Constrain the width: inside a ScrollArea the frame
                        // otherwise stretches its border to the full viewer.
                        let chip_height = 96.0;
                        ui.add_space(((ui.available_size().y - chip_height) * 0.5).max(0.0));
                        ui.vertical_centered(|ui| {
                            ui.allocate_ui(Vec2::new(280.0, 0.0), |ui| {
                                Frame::new()
                                    .fill(Color32::TRANSPARENT)
                                    .stroke(Stroke::new(1.0, CONTROL_STROKE))
                                    .corner_radius(CornerRadius::same(12))
                                    .inner_margin(Margin::symmetric(28, 20))
                                    .show(ui, |ui| {
                                        ui.vertical_centered(|ui| {
                                            ui.label(
                                                RichText::new("Drop a text PDF to begin")
                                                    .color(TEXT_SOFT)
                                                    .size(15.0)
                                                    .strong(),
                                            );
                                            ui.add_space(6.0);
                                            ui.label(
                                                RichText::new("or choose one from the library")
                                                    .color(MUTED)
                                                    .size(12.0),
                                            );
                                        });
                                    });
                            });
                        });
                        // The strip only exists with a document open, so
                        // messages have to surface here instead.
                        if !status.is_empty() {
                            ui.add_space(14.0);
                            ui.vertical_centered(|ui| {
                                ui.label(RichText::new(status.as_str()).color(MUTED).size(12.0));
                            });
                        }
                        return;
                    }
                    let fit_width = (ui.available_width() - 32.0).clamp(320.0, 1200.0);
                    let page_width = (fit_width * self.zoom).clamp(240.0, 1600.0);
                    let left = ((ui.available_width() - page_width) * 0.5).max(16.0);
                    let mut scroll_to = None;
                    let mut search_target: Option<egui::Rect> = None;
                    // One fill per contiguous strip: per-glyph translucent fills
                    // overlap and compound into darker stripes inside a word.
                    // Merging is per match, so it cannot span other matches.
                    let search_boxes: Vec<(usize, Vec<CharBox>)> = self
                        .document
                        .as_ref()
                        .map(|doc| {
                            self.search_matches
                                .iter()
                                .enumerate()
                                .map(|(i, &(start, end))| {
                                    (i, merge_line_boxes(&doc.boxes(start, end)))
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    ui.horizontal_top(|ui| {
                        ui.add_space(left);
                        ui.vertical(|ui| {
                            ui.set_width(page_width);
                            for (page_index, page) in pages.iter().enumerate() {
                                let height = page.display_height(page_width);
                                let response = ui.allocate_response(
                                    Vec2::new(page_width, height),
                                    egui::Sense::click(),
                                );
                                let rect = response.rect;
                                // Compute the target before the clip check: the
                                // next match is usually on an off-screen page.
                                if self.search_scroll && search_target.is_none() {
                                    for (i, boxes) in &search_boxes {
                                        if *i != self.search_index {
                                            continue;
                                        }
                                        if let Some(b) = boxes.iter().find(|b| b.page == page_index)
                                        {
                                            search_target = Some(pdf::screen_box(page, *b, rect));
                                            break;
                                        }
                                    }
                                }
                                if response.clicked() {
                                    seek = response
                                        .hover_pos()
                                        .and_then(|pos| self.word_at(page_index, pos, page, rect));
                                }
                                if let Some(active) =
                                    first_active_box.filter(|b| b.page == page_index)
                                {
                                    scroll_to = Some(pdf::screen_box(page, active, rect));
                                }
                                if !rect.intersects(ui.clip_rect()) {
                                    ui.add_space(12.0);
                                    continue;
                                }
                                let painter = ui.painter_at(rect);
                                let textures =
                                    self.page_texture(ui.ctx(), page_index, page_width as u32);
                                if let Some((page_texture, _)) = &textures {
                                    painter.image(
                                        page_texture.id(),
                                        rect,
                                        egui::Rect::from_min_max(
                                            egui::pos2(0.0, 0.0),
                                            egui::pos2(1.0, 1.0),
                                        ),
                                        Color32::WHITE,
                                    );
                                }
                                let mut highlighted: Vec<CharBox> = Vec::new();
                                for b in sentence_boxes.iter().filter(|b| b.page == page_index) {
                                    let box_rect = pdf::screen_box(page, *b, rect);
                                    painter.rect_filled(
                                        box_rect.expand2(Vec2::new(3.0, 2.0)),
                                        4.0,
                                        sentence_fill,
                                    );
                                    highlighted.push(*b);
                                }
                                let word_target = union_box(
                                    &word_boxes
                                        .iter()
                                        .filter(|b| b.page == page_index)
                                        .copied()
                                        .collect::<Vec<_>>(),
                                );
                                if let Some(target) = word_target {
                                    // The marker slides to each new word; a
                                    // word that arrives mid-slide takes over
                                    // from where the marker currently is.
                                    let shown = match self.hl_anim {
                                        Some((page_of, from, to, progress))
                                            if page_of == page_index =>
                                        {
                                            let shown =
                                                slide(from, to, progress * (2.0 - progress));
                                            if to != target {
                                                self.hl_anim =
                                                    Some((page_index, shown, target, 0.0));
                                            }
                                            shown
                                        }
                                        _ => {
                                            self.hl_anim = Some((page_index, target, target, 1.0));
                                            target
                                        }
                                    };
                                    let box_rect = pdf::screen_box(page, shown, rect);
                                    painter.rect_filled(
                                        box_rect.expand2(Vec2::new(3.0, 2.0)),
                                        3.0,
                                        word_fill,
                                    );
                                    highlighted.push(shown);
                                }
                                for (i, boxes) in &search_boxes {
                                    for b in boxes.iter().filter(|b| b.page == page_index) {
                                        let box_rect = pdf::screen_box(page, *b, rect);
                                        painter.rect_filled(
                                            box_rect.expand2(Vec2::new(2.0, 1.0)),
                                            3.0,
                                            if *i == self.search_index {
                                                match_active_fill
                                            } else {
                                                match_fill
                                            },
                                        );
                                        highlighted.push(*b);
                                    }
                                }
                                if let Some((_, ink_texture)) = &textures {
                                    // Clip to each strip, not one union of every
                                    // match: a union spanning the page would
                                    // repaint (and re-contrast) all its text.
                                    for b in ink_clip_boxes(&highlighted, page_index) {
                                        let clip = pdf::screen_box(page, b, rect);
                                        painter.with_clip_rect(clip).image(
                                            ink_texture.id(),
                                            rect,
                                            egui::Rect::from_min_max(
                                                egui::pos2(0.0, 0.0),
                                                egui::pos2(1.0, 1.0),
                                            ),
                                            Color32::WHITE,
                                        );
                                    }
                                }
                                ui.add_space(12.0);
                            }
                        });
                    });
                    if self.search_scroll {
                        if let Some(rect) = search_target {
                            ui.scroll_to_rect(rect, Some(Align::Center));
                        }
                        self.search_scroll = false;
                    } else if !self.search_open && self.last_scrolled != Some(current_sentence) {
                        if let Some(rect) = scroll_to {
                            ui.scroll_to_rect(rect, Some(Align::Center));
                        }
                        self.last_scrolled = Some(current_sentence);
                    }
                    let step = ui.available_rect_before_wrap().height() * 0.8;
                    if ui.input(|i| i.key_pressed(egui::Key::PageDown)) {
                        ui.scroll_with_delta(Vec2::Y * step);
                    }
                    if ui.input(|i| i.key_pressed(egui::Key::PageUp)) {
                        ui.scroll_with_delta(Vec2::Y * -step);
                    }
                });
                if let Some(at) = seek {
                    self.start_at(at);
                }
            });

        self.delete_dialog(ui.ctx());
        self.info_dialog(ui.ctx());
        self.category_dialog(ui.ctx());
        self.help_dialog(ui.ctx());
    }
}

impl ReadAlong {
    fn delete_dialog(&mut self, ctx: &egui::Context) {
        let Some(pdf) = self.confirm_delete.clone() else {
            return;
        };
        let bytes = voice::cache_info(&pdf).bytes;
        // The cost of undoing it, from the run that actually built this cache.
        let rebuild = self
            .timings
            .get(&pdf)
            .copied()
            .or_else(|| voice::load_timing(&pdf))
            .map(|t| (t.encode_ns + t.decode_ns) as f64 / 1e9)
            .filter(|secs| *secs > 0.5);
        let mut close = false;
        // Stable id: a fresh id each frame restarts the modal, which also
        // breaks closing it by clicking the backdrop.
        let t = self.dialog_t;
        let response = egui::Modal::new(egui::Id::unique("confirm-delete"))
            .frame(dialog_frame(ctx, t))
            .backdrop_color(dialog_backdrop(t))
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.label(RichText::new("Delete cached audio?").strong().size(15.0));
                ui.add_space(8.0);
                ui.label(
                    RichText::new(format!(
                        "{} — {} of cached audio will be removed.{}",
                        file_name(&pdf),
                        human_bytes(bytes),
                        rebuild
                            .map(|secs| format!(
                                " Rebuilding takes about {} s.",
                                secs.round() as i64
                            ))
                            .unwrap_or_default()
                    ))
                    .color(MUTED)
                    .size(12.0),
                );
                ui.add_space(16.0);
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                    let danger = tone(
                        ui,
                        Color32::from_rgb(150, 52, 56),
                        Color32::from_rgb(178, 66, 70),
                        Color32::from_rgb(122, 40, 44),
                        |ui| {
                            ui.add(Button::new(
                                RichText::new("Delete audio").color(Color32::WHITE),
                            ))
                        },
                    );
                    if danger.clicked() {
                        self.clear_cache(&pdf);
                        close = true;
                    }
                });
            });
        if close || response.should_close() {
            self.confirm_delete = None;
        }
    }

    fn help_dialog(&mut self, ctx: &egui::Context) {
        if !self.help_open {
            return;
        }
        let mut close = false;
        let t = self.dialog_t;
        let response = egui::Modal::new(egui::Id::unique("shortcuts"))
            .frame(dialog_frame(ctx, t))
            .backdrop_color(dialog_backdrop(t))
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Keyboard shortcuts").strong().size(15.0));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if glyph_button(ui, Glyph::Close, MUTED).clicked() {
                            close = true;
                        }
                    });
                });
                ui.add_space(10.0);
                egui::Grid::new("shortcut-grid")
                    .num_columns(2)
                    .spacing([18.0, 6.0])
                    .show(ui, |ui| {
                        for (key, action) in [
                            ("Space", "Play / pause"),
                            ("Left / Right", "Previous / next sentence"),
                            ("Page Up / Down", "Scroll the page"),
                            ("- / +", "Slower / faster"),
                            ("Ctrl+B", "Show / hide the library"),
                            ("Ctrl+- / Ctrl+=", "Zoom out / in"),
                            ("Ctrl+D", "Dark page"),
                            ("Ctrl+F", "Find in the document"),
                            ("Enter / Shift+Enter", "Next / previous match"),
                            ("Esc", "Close the find bar"),
                            ("?", "This list"),
                        ] {
                            ui.label(RichText::new(key).monospace().size(12.0));
                            ui.label(RichText::new(action).color(TEXT_SOFT).size(12.0));
                            ui.end_row();
                        }
                    });
                ui.add_space(10.0);
                ui.label(
                    RichText::new("Shortcuts pause while a text field has focus.")
                        .color(MUTED)
                        .size(11.0),
                );
            });
        if close || response.should_close() {
            self.help_open = false;
        }
    }

    fn category_dialog(&mut self, ctx: &egui::Context) {
        let Some(pdf) = self.category_prompt.clone() else {
            return;
        };
        let mut close = false;
        let mut create = false;
        let t = self.dialog_t;
        let response = egui::Modal::new(egui::Id::unique("new-category"))
            .frame(dialog_frame(ctx, t))
            .backdrop_color(dialog_backdrop(t))
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.label(RichText::new("New category").strong().size(15.0));
                ui.add_space(10.0);
                let field = ui.add(
                    egui::TextEdit::singleline(&mut self.category_name)
                        .hint_text("Category name")
                        .desired_width(240.0),
                );
                if field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    create = true;
                }
                ui.add_space(16.0);
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        close = true;
                    }
                    let add = tone(ui, ACCENT, ACCENT_HOVER, ACCENT_PRESS, |ui| {
                        ui.add(Button::new(RichText::new("Create").color(Color32::WHITE)))
                    });
                    if add.clicked() && !clean_category(&self.category_name).is_empty() {
                        create = true;
                    }
                });
            });
        if create {
            let name = clean_category(&self.category_name);
            if !name.is_empty() {
                self.move_library_entry(&pdf, Some(name));
            }
        }
        if close || create || response.should_close() {
            self.category_prompt = None;
            self.category_name.clear();
        }
    }

    fn info_dialog(&mut self, ctx: &egui::Context) {
        let Some(pdf) = self.info.clone() else {
            return;
        };
        let cache = voice::cache_info(&pdf);
        let timing = self
            .timings
            .get(&pdf)
            .copied()
            .or_else(|| voice::load_timing(&pdf));
        let mut close = false;
        let t = self.dialog_t;
        let response = egui::Modal::new(egui::Id::unique("cache-info"))
            .frame(dialog_frame(ctx, t))
            .backdrop_color(dialog_backdrop(t))
            .show(ctx, |ui| {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Audio info").strong().size(15.0));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if glyph_button(ui, Glyph::Close, MUTED).clicked() {
                            close = true;
                        }
                    });
                });
                ui.add_space(10.0);
                egui::Grid::new("cache-info-grid")
                    .num_columns(2)
                    .spacing([14.0, 6.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("Folder").color(MUTED).size(12.0));
                        ui.add(
                            Label::new(
                                RichText::new(cache.dir.display().to_string())
                                    .monospace()
                                    .size(11.0),
                            )
                            .selectable(true),
                        );
                        ui.end_row();
                        ui.label(RichText::new("Cache size").color(MUTED).size(12.0));
                        ui.label(human_bytes(cache.bytes));
                        ui.end_row();
                        ui.label(RichText::new("Added").color(MUTED).size(12.0));
                        ui.label(
                            cache
                                .added
                                .map(ago)
                                .unwrap_or_else(|| "not synthesized yet".into()),
                        );
                        ui.end_row();
                    });
                ui.add_space(12.0);
                ui.separator();
                ui.add_space(8.0);
                if !webgpu_tts::enabled() {
                    ui.label(RichText::new("WebGPU timings only").color(MUTED).size(12.0));
                } else if let Some(t) = timing.filter(|t| t.decode_calls > 0) {
                    let ms = |ns: u64| ns as f64 / 1e6;
                    egui::Grid::new("timing-grid")
                        .num_columns(2)
                        .spacing([14.0, 6.0])
                        .show(ui, |ui| {
                            ui.label(RichText::new("Encode").color(MUTED).size(12.0));
                            ui.label(format!(
                                "last {:.1} ms · avg {:.1} ms per call",
                                ms(t.last_encode_ns),
                                ms(t.encode_ns) / t.encode_calls as f64
                            ));
                            ui.end_row();
                            ui.label(RichText::new("Decode").color(MUTED).size(12.0));
                            ui.label(format!(
                                "last {:.1} ms · avg {:.1} ms per call · {:.1}× realtime",
                                ms(t.last_decode_ns),
                                ms(t.decode_ns) / t.decode_calls as f64,
                                t.audio_seconds / (t.decode_ns as f64 / 1e9)
                            ));
                            ui.end_row();
                            ui.label(RichText::new("Audio").color(MUTED).size(12.0));
                            ui.label(format_time(t.audio_seconds as f32));
                            ui.end_row();
                        });
                    ui.label(
                        RichText::new("A call is one batch of sentences, not one sentence.")
                            .color(MUTED)
                            .size(11.0),
                    );
                } else if cache.bytes == 0 {
                    ui.label(
                        RichText::new("No audio yet. Press Play and ReadAlong builds it.")
                            .color(MUTED)
                            .size(12.0),
                    );
                } else {
                    ui.label(
                        RichText::new("No timings recorded for this audio.")
                            .color(MUTED)
                            .size(12.0),
                    );
                }
            });
        if close || response.should_close() {
            self.info = None;
        }
    }
}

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
mod smoke {
    use super::*;
    use crate::voice::{Book, TimedSentence, TimedWord};
    use pdf::PageLayout;
    use std::path::Path;

    #[test]
    fn tracks_active_word() {
        let book = Book {
            sentences: vec![
                TimedSentence {
                    text: "Hello world".into(),
                    words: vec![
                        TimedWord {
                            start_byte: 0,
                            end_byte: 5,
                            start: 0.0,
                            end: 0.5,
                        },
                        TimedWord {
                            start_byte: 6,
                            end_byte: 11,
                            start: 0.5,
                            end: 1.0,
                        },
                    ],
                    start: 0.0,
                    start_byte: 0,
                },
                TimedSentence {
                    text: "Again".into(),
                    words: vec![TimedWord {
                        start_byte: 0,
                        end_byte: 5,
                        start: 0.0,
                        end: 0.5,
                    }],
                    start: 1.0,
                    start_byte: 12,
                },
            ],
            samples: Vec::new(),
            sample_rate: 24_000,
            duration: 1.5,
            cached: false,
        };
        assert_eq!(active(&book, 0.1), (0, Some(0)));
        assert_eq!(active(&book, 0.7), (0, Some(1)));
        assert_eq!(active(&book, 1.2), (1, Some(0)));
    }

    #[test]
    fn always_highlights_a_word_when_the_sentence_has_words() {
        let book = Book {
            sentences: vec![TimedSentence {
                text: "Hello world".into(),
                words: vec![
                    TimedWord {
                        start_byte: 0,
                        end_byte: 5,
                        start: 0.2,
                        end: 0.6,
                    },
                    TimedWord {
                        start_byte: 6,
                        end_byte: 11,
                        start: 0.8,
                        end: 1.2,
                    },
                ],
                start: 0.0,
                start_byte: 0,
            }],
            samples: Vec::new(),
            sample_rate: 24_000,
            duration: 1.5,
            cached: false,
        };
        assert_eq!(active(&book, 0.1), (0, Some(0)));
        assert_eq!(active(&book, 0.7), (0, Some(0)));
        assert_eq!(active(&book, 0.9), (0, Some(1)));
        assert_eq!(active(&book, 1.4), (0, Some(1)));
    }

    #[test]
    fn maps_word_to_pdf_boxes() {
        let doc = PdfBook {
            pages: vec![PageLayout {
                width: 600.0,
                height: 800.0,
                rotation: 0,
                source_width: 600.0,
                source_height: 800.0,
            }],
            text: "Hello world".into(),
            chars: vec![
                (0, 1, CharBox::glyph(0, 10.0, 20.0, 20.0, 30.0)),
                (1, 2, CharBox::glyph(0, 20.0, 20.0, 30.0, 30.0)),
                (2, 3, CharBox::glyph(0, 30.0, 20.0, 40.0, 30.0)),
                (3, 4, CharBox::glyph(0, 40.0, 20.0, 50.0, 30.0)),
                (4, 5, CharBox::glyph(0, 50.0, 20.0, 60.0, 30.0)),
                (6, 7, CharBox::glyph(0, 70.0, 20.0, 80.0, 30.0)),
            ],
        };
        assert_eq!(doc.boxes(6, 11).len(), 1);
        assert_eq!(doc.boxes(0, 5).len(), 5);
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(600.0, 800.0));
        let screen = pdf::screen_box(&doc.pages[0], doc.boxes(6, 11)[0], rect);
        assert!(screen.min.x > 60.0 && screen.max.x < 110.0);
    }

    #[test]
    fn rotated_pages_keep_their_aspect_and_box_position() {
        let page = PageLayout {
            width: 800.0,
            height: 600.0,
            rotation: 1,
            source_width: 600.0,
            source_height: 800.0,
        };
        assert_eq!(page.display_height(720.0), 540.0);
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(720.0, 540.0));
        let box_ = CharBox::glyph(0, 10.0, 20.0, 20.0, 30.0);
        let screen = pdf::screen_box(&page, box_, rect);
        assert!(screen.max.x < 30.0 && screen.min.x > 0.0);
        assert!(screen.max.y < 30.0 && screen.min.y > 0.0);
    }

    #[test]
    fn clicks_word_to_seek() {
        let doc = PdfBook {
            pages: vec![PageLayout {
                width: 600.0,
                height: 800.0,
                rotation: 0,
                source_width: 600.0,
                source_height: 800.0,
            }],
            text: "Hello world".into(),
            chars: vec![(6, 7, CharBox::glyph(0, 70.0, 20.0, 80.0, 30.0))],
        };
        let book = Book {
            sentences: vec![TimedSentence {
                text: "Hello world".into(),
                words: vec![TimedWord {
                    start_byte: 6,
                    end_byte: 11,
                    start: 0.8,
                    end: 1.2,
                }],
                start: 2.0,
                start_byte: 0,
            }],
            samples: Vec::new(),
            sample_rate: 24_000,
            duration: 3.0,
            cached: false,
        };
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(600.0, 800.0));
        let clicked = word_at(&book, &doc, 0, egui::pos2(75.0, 775.0), &doc.pages[0], rect);
        assert_eq!(clicked, Some(2.8));
    }

    #[test]
    #[ignore = "manual: needs the fixture PDF in the repo"]
    fn highlights_the_whole_symbol() {
        let pdfium = pdf::pdfium().unwrap();
        let (doc, _) = pdf::open(pdfium, Path::new("pg57- mst374-handbook.pdf")).unwrap();
        let at = doc.text.rfind("y bar sub i").unwrap();
        let (start, end) = crate::text::sentence_spans(&doc.text)
            .into_iter()
            .find(|&(a, b)| a <= at && at < b)
            .unwrap();
        let sentence = TimedSentence {
            text: doc.text[start..end].to_string(),
            words: crate::text::word_spans(&doc.text[start..end])
                .iter()
                .map(|w| TimedWord {
                    start_byte: w.start,
                    end_byte: w.end,
                    start: 0.0,
                    end: 0.0,
                })
                .collect(),
            start: 0.0,
            start_byte: start,
        };
        let index = |word: &str| {
            sentence
                .words
                .iter()
                .position(|w| &sentence.text[w.start_byte..w.end_byte] == word)
                .unwrap()
        };
        let (first, last) = cluster_range(&doc, &sentence, start, index("bar")).unwrap();
        assert_eq!(&sentence.text[first..last], "y bar sub i");
        let cluster = union_box(&doc.boxes(start + first, start + last)).unwrap();
        let letter = doc.boxes(start + first, start + first + 1)[0];
        assert!(cluster.top > letter.top, "the rule is not included");
        assert!(
            cluster.right > letter.right,
            "the subscript is not included"
        );
        let (first, last) = cluster_range(&doc, &sentence, start, index("Calculate")).unwrap();
        assert_eq!(&sentence.text[first..last], "Calculate");
    }

    #[test]
    fn speed_conversion_matches_playback_timing() {
        assert_eq!(book_time(4.0, 2.0), 8.0);
        assert_eq!(seek_position(2.0, 2.0), Duration::from_secs(1));
    }

    #[test]
    fn speed_one_passes_the_chunk_through() {
        let samples = Arc::new(vec![0.0, 0.5, -0.5, 1.0]);
        let source = StretchSource::new(samples, 24_000, 1.0, 2, true);
        assert_eq!(source.collect::<Vec<f32>>(), vec![-0.5, 1.0]);
    }

    fn tone(seconds: u32, rate: u32) -> Arc<Vec<f32>> {
        Arc::new(
            (0..seconds * rate)
                .map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / rate as f32).sin() * 0.2)
                .collect(),
        )
    }

    #[test]
    fn realtime_stretch_renders_the_whole_chunk_at_each_speed() {
        let rate = 24_000;
        for speed in [0.75f32, 1.5, 2.0] {
            let out: Vec<f32> = StretchSource::new(tone(4, rate), rate, speed, 0, true).collect();
            let expected = (4 * rate) as f32 / speed;
            assert!(
                (out.len() as f32 - expected).abs() < expected * 0.05,
                "speed {speed}: {} frames, expected {expected}",
                out.len()
            );
            assert!(out.iter().all(|v| v.is_finite()), "speed {speed}");
            // An unprimed source still stretches: only the pre-roll is skipped.
            let unprimed: Vec<f32> =
                StretchSource::new(tone(4, rate), rate, speed, 0, false).collect();
            assert!(
                (unprimed.len() as f32 - expected).abs() < expected * 0.05,
                "unprimed speed {speed}: {} frames, expected {expected}",
                unprimed.len()
            );
        }
    }

    #[test]
    fn keeps_playing_between_chunks() {
        assert!(!should_stop_playback(true, true, true));
        assert!(!should_stop_playback(true, false, true));
        assert!(should_stop_playback(false, true, false));
        assert!(should_stop_playback(false, false, true));
        assert!(!should_stop_playback(false, false, false));
    }

    fn glyph(page: usize, left: f32, bottom: f32, right: f32, top: f32) -> CharBox {
        CharBox::glyph(page, left, bottom, right, top)
    }

    #[test]
    fn merges_glyphs_on_one_line_into_one_strip() {
        let merged = merge_line_boxes(&[
            glyph(0, 0.0, 10.0, 5.0, 18.0),
            glyph(0, 8.0, 10.0, 13.0, 18.0),
        ]);
        assert_eq!(merged.len(), 1);
        assert_eq!((merged[0].left, merged[0].right), (0.0, 13.0));
    }

    #[test]
    fn ink_clips_stay_on_their_own_lines() {
        let clips = ink_clip_boxes(
            &[
                glyph(0, 0.0, 10.0, 8.0, 18.0),
                glyph(0, 80.0, 80.0, 88.0, 88.0),
            ],
            0,
        );
        assert_eq!(clips.len(), 2);
    }

    #[test]
    fn columns_on_one_row_do_not_join_into_one_strip() {
        let merged = merge_line_boxes(&[
            glyph(0, 0.0, 10.0, 8.0, 18.0),
            glyph(0, 80.0, 10.0, 90.0, 18.0),
        ]);
        assert_eq!(merged.len(), 2);
        assert!(!same_segment(merged[0], merged[1]));
    }

    #[test]
    fn word_spaces_still_join_one_strip() {
        let merged = merge_line_boxes(&[
            glyph(0, 0.0, 10.0, 8.0, 18.0),
            glyph(0, 11.0, 10.0, 18.0, 18.0),
        ]);
        assert_eq!(merged.len(), 1);
        assert!(same_segment(merged[0], glyph(0, 12.0, 10.0, 16.0, 18.0)));
    }

    #[test]
    fn the_marker_slide_interpolates_page_space_boxes() {
        let mid = slide(
            glyph(0, 0.0, 10.0, 10.0, 20.0),
            glyph(0, 20.0, 30.0, 30.0, 40.0),
            0.5,
        );
        assert_eq!(
            (mid.left, mid.right, mid.bottom, mid.top),
            (10.0, 20.0, 20.0, 30.0)
        );
    }

    #[test]
    fn a_tall_font_box_does_not_reach_the_next_line() {
        // pg5-7handbook.pdf: the math font reports a box the height of the whole
        // printed line, so the prose line 17pt below stays its own strip.
        let merged = merge_line_boxes(&[
            glyph(0, 0.0, 354.1, 30.0, 378.7),
            glyph(0, 32.0, 366.3, 46.0, 374.2),
            glyph(0, 0.0, 379.9, 28.0, 387.7),
        ]);
        assert_eq!(merged.len(), 2);
        assert_eq!((merged[0].left, merged[0].right), (0.0, 46.0));
        assert_eq!(merged[0].top, 378.7);
    }

    #[test]
    fn keeps_wrapped_lines_separate() {
        let merged = merge_line_boxes(&[
            glyph(0, 0.0, 20.0, 5.0, 28.0),
            glyph(0, 0.0, 38.0, 5.0, 46.0),
        ]);
        assert_eq!(merged.len(), 2);
        assert!(merged[0].bottom < merged[1].bottom);
    }

    #[test]
    fn formats_current_and_total_time() {
        assert_eq!(format_time(2.4), "0:02");
        assert_eq!(format_time(65.0), "1:05");
    }

    #[test]
    fn dark_highlights_use_their_own_palette() {
        let light = highlight_colors(false);
        let dark = highlight_colors(true);
        assert_ne!(light, dark);
        assert_eq!(light.0.a(), 150);
        assert_eq!(dark.0.a(), 120);
    }

    #[test]
    fn page_tuning_keeps_ink_mask_alpha() {
        let mut pixels = [0, 100, 255, 255, 100, 100, 100, 64];
        tune_page(&mut pixels, true, false);
        assert_eq!(pixels[0], 0);
        assert_eq!(pixels[2], 255);
        assert!(pixels[1] < 100);
        assert_eq!(pixels[7], 64);
        let mut neutral = [100, 100, 100, 128];
        tune_page(&mut neutral, false, true);
        assert_eq!(neutral, [155, 155, 155, 128]);
        let mut coloured = [0, 103, 166, 128];
        tune_page(&mut coloured, false, true);
        assert_eq!(coloured, [255, 152, 89, 128]);
    }

    #[test]
    fn library_filter_matches_names_and_categories() {
        let physics = LibraryEntry {
            path: PathBuf::from("/tmp/Handbook.pdf"),
            category: Some("Physics".into()),
        };
        let notes = LibraryEntry {
            path: PathBuf::from("/tmp/notes.pdf"),
            category: None,
        };
        assert!(library_matches(&physics, "  "));
        assert!(library_matches(&physics, "handbook"));
        assert!(library_matches(&physics, "PHYSICS"));
        assert!(!library_matches(&physics, "notes"));
        assert!(!library_matches(&notes, "physics"));
    }

    #[test]
    fn find_matches_returns_case_insensitive_byte_ranges() {
        assert_eq!(find_matches("banana", "ana"), [(1, 4), (3, 6)]);
        assert_eq!(find_matches("Xi xi", "XI"), [(0, 2), (3, 5)]);
        assert_eq!(find_matches("café CAFÉ", "café"), [(0, 5), (6, 11)]);
        assert!(find_matches("abc", "").is_empty());
    }

    #[test]
    fn step_index_wraps_around_the_match_list() {
        assert_eq!(step_index(0, -1, 3), 2);
        assert_eq!(step_index(2, 1, 3), 0);
        assert_eq!(step_index(0, 1, 0), 0);
    }

    #[test]
    fn speed_step_clamps_to_the_available_rates() {
        assert_eq!(speed_step(1.0, 1), 1.25);
        assert_eq!(speed_step(1.0, -1), 0.75);
        assert_eq!(speed_step(0.75, -1), 0.75);
        assert_eq!(speed_step(2.0, 1), 2.0);
    }

    #[test]
    fn ink_mask_keeps_glyph_color_and_drops_paper() {
        let rgba = [
            255, 255, 255, 255, // paper
            0, 0, 0, 255, // black glyph
            255, 0, 0, 255, // red glyph
            128, 128, 128, 255, // antialiased edge
        ];
        let ink = ink_mask(&rgba);
        assert_eq!(&ink[0..4], &[0, 0, 0, 0]);
        assert_eq!(&ink[4..8], &[0, 0, 0, 255]);
        assert_eq!(&ink[8..12], &[255, 0, 0, 255]);
        assert!(ink[15] > 0 && ink[15] < 255);
        assert!(ink[12] < 16, "antialiased black should stay dark");
    }

    #[test]
    fn library_round_trips_paths_and_categories() {
        let dir = std::env::temp_dir().join(format!(
            "readalong-library-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = dir.join("library.txt");
        let entries = [
            LibraryEntry {
                path: PathBuf::from("/tmp/one.pdf"),
                category: None,
            },
            LibraryEntry {
                path: PathBuf::from("/tmp/two.pdf"),
                category: Some("Physics".into()),
            },
        ];
        save_library_to(&path, &entries);
        assert_eq!(load_library_from(&path), entries);
        let with_tab = [LibraryEntry {
            path: PathBuf::from("/tmp/a\tb.pdf"),
            category: None,
        }];
        save_library_to(&path, &with_tab);
        assert_eq!(load_library_from(&path), with_tab);
        // Old library.txt files have one bare path per line.
        fs::write(&path, "/tmp/one.pdf\n/tmp/two.pdf").unwrap();
        assert_eq!(
            load_library_from(&path),
            [
                LibraryEntry {
                    path: PathBuf::from("/tmp/one.pdf"),
                    category: None,
                },
                LibraryEntry {
                    path: PathBuf::from("/tmp/two.pdf"),
                    category: None,
                }
            ]
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "manual: needs the PDFium library"]
    fn pdfium_can_be_initialized_more_than_once() {
        pdf::pdfium().unwrap();
        pdf::pdfium().unwrap();
    }

    #[test]
    #[ignore = "manual: needs downloaded models and READALONG_SMOKE_PDF"]
    fn end_to_end() {
        let Ok(path) = std::env::var("READALONG_SMOKE_PDF") else {
            return;
        };
        let limit = std::env::var("READALONG_SMOKE_LIMIT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5);
        let pdfium = pdf::pdfium().unwrap();
        let (document, doc) = pdf::open(pdfium, Path::new(&path)).unwrap();
        let (rgba, w, h) = pdf::render_page(doc, 0, 720.0).unwrap();
        assert_eq!(rgba.len(), (w * h * 4) as usize);
        let ink = rgba
            .chunks_exact(4)
            .filter(|p| p[0] < 200 || p[1] < 200 || p[2] < 200)
            .count();
        assert!(ink > 100, "rendered page {w}x{h} has no visible content");
        let mut sentences: Vec<(String, usize)> = text::sentence_spans(&document.text)
            .into_iter()
            .map(|(start, end)| (document.text[start..end].to_string(), start))
            .filter(|(s, _)| text::word_spans(s).len() > 1)
            .collect();
        println!("extracted {} chars from {path}", document.text.len());
        sentences.truncate(limit);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let book = voice::prepare(Path::new(&path), &sentences, &cancel, |_| {}).unwrap();
        println!(
            "sample rate: {}, duration: {:.2}s, sentences: {}",
            book.sample_rate,
            book.duration,
            book.sentences.len()
        );
        assert!(
            book.duration > 1.0,
            "prepared audio is {:#?}s",
            book.duration
        );
        assert!(
            book.sentences.iter().map(|s| s.words.len()).sum::<usize>() > 0,
            "no word timings"
        );
        for sentence in &book.sentences {
            println!("{}", sentence.text);
            println!(
                "  {}",
                sentence
                    .words
                    .iter()
                    .map(|w| format!("{:.2}-{:.2}", w.start, w.end))
                    .collect::<Vec<_>>()
                    .join(" | ")
            );
            assert!(!document
                .boxes(
                    sentence.start_byte,
                    sentence.start_byte + sentence.text.len()
                )
                .is_empty());
        }
        assert!(book.duration > 0.0);
        assert!(book
            .sentences
            .iter()
            .all(|s| s.words.iter().all(|w| w.end > w.start)));
    }
}
