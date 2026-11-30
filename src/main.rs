mod pdf;
mod phonemes;
mod text;
mod voice;

use eframe::egui;
use egui::{
    Align, Align2, Button, Color32, CornerRadius, Frame, Layout, Margin, RichText, Stroke, Vec2,
    Visuals,
};
use pdf::{CharBox, PdfBook, Pdfium};
use rodio::{buffer::SamplesBuffer, DeviceSinkBuilder, MixerDeviceSink, Player};
use std::collections::HashMap;
use std::num::NonZero;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use voice::Book;

const BG: Color32 = Color32::from_rgb(18, 18, 18);
const SIDEBAR: Color32 = Color32::from_rgb(25, 25, 25);
const PANEL: Color32 = Color32::from_rgb(36, 36, 36);
const MUTED: Color32 = Color32::from_rgb(150, 150, 150);
const ACCENT: Color32 = Color32::from_rgb(84, 86, 244);
const SENTENCE_HL: Color32 = Color32::from_rgb(224, 227, 255);
const WORD_HL: Color32 = Color32::from_rgb(171, 179, 254);
const SPEEDS: [f32; 5] = [0.75, 1.0, 1.25, 1.5, 2.0];

enum PrepareMsg {
    Progress(usize, usize),
    Done(Result<Book, String>),
}

struct ReadAlong {
    path: String,
    limit: Option<usize>,
    status: String,
    receiver: Option<Receiver<PrepareMsg>>,
    book: Option<Book>,
    pdfium: Option<Pdfium>,
    document: Option<PdfBook>,
    textures: HashMap<usize, egui::TextureHandle>,
    texture_width: u32,
    play_audio: Vec<f32>,
    playback_rate: u32,
    device: Option<MixerDeviceSink>,
    player: Option<Player>,
    player_loaded: bool,
    playing: bool,
    last_scrolled: Option<usize>,
    sidebar_open: bool,
    speed: f32,
}

impl ReadAlong {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut visuals = Visuals::dark();
        visuals.window_fill = BG;
        visuals.panel_fill = SIDEBAR;
        visuals.extreme_bg_color = PANEL;
        visuals.widgets.noninteractive.bg_fill = SIDEBAR;
        visuals.widgets.inactive.bg_fill = Color32::from_rgb(48, 48, 48);
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(58, 58, 58);
        visuals.widgets.active.bg_fill = Color32::from_rgb(58, 58, 58);
        visuals.selection.bg_fill = ACCENT;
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
        let playback_rate = device
            .as_ref()
            .map(|h| h.config().sample_rate().get())
            .unwrap_or(48_000);

        let mut args = std::env::args().skip(1);
        let path = args.next().unwrap_or_default();
        let limit = args.next().and_then(|s| s.parse().ok());
        let mut app = Self {
            path,
            limit,
            status: "Choose a text-based PDF. Run scripts/setup-models.sh once before first use."
                .to_string(),
            receiver: None,
            book: None,
            pdfium: None,
            document: None,
            textures: HashMap::new(),
            texture_width: 0,
            play_audio: Vec::new(),
            playback_rate,
            device,
            player,
            player_loaded: false,
            playing: false,
            last_scrolled: None,
            sidebar_open: true,
            speed: 1.0,
        };
        if !app.path.is_empty() {
            app.load();
        }
        app
    }

    fn load(&mut self) {
        let path = PathBuf::from(&self.path);
        if !path.is_file() {
            self.status = format!("Not a file: {}", path.display());
            return;
        }
        if self.player.is_none() {
            self.status = "No audio output device is available.".to_string();
            return;
        }
        self.status = "Opening PDF...".to_string();
        self.book = None;
        self.document = None;
        self.textures.clear();
        self.play_audio.clear();
        self.player_loaded = false;
        self.playing = false;
        let pdfium = match pdf::pdfium() {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("{e:#}");
                return;
            }
        };
        let document = match pdf::open(&pdfium, &path) {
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
        self.pdfium = Some(pdfium);
        self.document = Some(document);
        let (tx, rx) = mpsc::channel();
        self.receiver = Some(rx);
        std::thread::spawn(move || {
            let result = voice::prepare(&sentences, |done, total| {
                let _ = tx.send(PrepareMsg::Progress(done, total));
            });
            let _ = tx.send(PrepareMsg::Done(result.map_err(|e| format!("{e:#}"))));
        });
    }

    fn poll(&mut self) {
        let messages: Vec<PrepareMsg> = match &self.receiver {
            Some(rx) => std::iter::from_fn(|| rx.try_recv().ok()).collect(),
            None => return,
        };
        for msg in messages {
            match msg {
                PrepareMsg::Progress(done, total) => {
                    self.status = format!("Synthesizing and aligning: {done}/{total}");
                }
                PrepareMsg::Done(Ok(book)) => {
                    let mut note = String::new();
                    if self.limit.is_some() {
                        note.push_str(" (preview)");
                    }
                    if book.cached {
                        note.push_str(" (cached)");
                    }
                    self.status = format!("Ready: {} sentences{}", book.sentences.len(), note);
                    if let Some(handle) = &self.device {
                        self.playback_rate = handle.config().sample_rate().get();
                        self.play_audio = if book.sample_rate == self.playback_rate {
                            book.samples.clone()
                        } else {
                            resample(&book.samples, book.sample_rate, self.playback_rate)
                        };
                    }
                    self.book = Some(book);
                    self.receiver = None;
                    self.last_scrolled = None;
                }
                PrepareMsg::Done(Err(e)) => {
                    self.status = e;
                    self.receiver = None;
                }
            }
        }
    }

    fn position(&self) -> f32 {
        self.player
            .as_ref()
            .map(|p| playback_position(p.get_pos().as_secs_f32(), self.speed))
            .unwrap_or(0.0)
    }

    fn set_speed(&mut self, speed: f32) {
        self.speed = speed;
        if let Some(player) = &self.player {
            player.set_speed(speed);
        }
    }

    fn start_at(&mut self, seconds: f32) {
        let Some(player) = &self.player else { return };
        if self.play_audio.is_empty() {
            return;
        }
        if !self.player_loaded || player.empty() {
            player.append(SamplesBuffer::new(
                NonZero::new(1).unwrap(),
                NonZero::new(self.playback_rate).unwrap(),
                self.play_audio.clone(),
            ));
            player.pause();
            self.player_loaded = true;
        }
        let seconds = seek_position(seconds.max(0.0), self.speed);
        let _ = player.try_seek(seconds);
        player.play();
        self.playing = true;
    }

    fn toggle(&mut self) {
        if self.book.is_none() || self.play_audio.is_empty() {
            self.status = "Load a PDF first.".to_string();
            return;
        }
        let Some(player) = &self.player else { return };
        if self.playing {
            player.pause();
            self.playing = false;
        } else {
            let at = self.position();
            self.start_at(at);
        }
    }

    fn skip(&mut self, delta: isize) {
        let Some(book) = &self.book else { return };
        let current = active(book, self.position()).0 as isize;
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
    }

    fn close_document(&mut self) {
        self.stop();
        self.book = None;
        self.document = None;
        self.textures.clear();
        self.play_audio.clear();
        self.last_scrolled = None;
        self.status = "Document closed.".to_string();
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
        let all = document.boxes(base, base + sentence.text.len());
        let current = word
            .and_then(|i| sentence.words.get(i))
            .map(|w| document.boxes(base + w.start_byte, base + w.end_byte))
            .unwrap_or_default();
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
    ) -> Option<egui::TextureHandle> {
        if self.texture_width == width {
            if let Some(texture) = self.textures.get(&page) {
                return Some(texture.clone());
            }
        } else {
            self.textures.clear();
            self.texture_width = width;
        }
        let path = {
            let document = self.document.as_ref()?;
            document.path.clone()
        };
        let (rgba, w, h) =
            pdf::render_page(self.pdfium.as_ref()?, &path, page, width as f32).ok()?;
        let image = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
        let texture = ctx.load_texture(format!("page-{page}"), image, egui::TextureOptions::LINEAR);
        self.textures.insert(page, texture.clone());
        Some(texture)
    }
}

fn resample(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let len = (samples.len() as u64 * to as u64 / from as u64) as usize;
    (0..len)
        .map(|i| {
            let pos = i as f64 * from as f64 / to as f64;
            let lo = pos as usize;
            let hi = (lo + 1).min(samples.len() - 1);
            let t = (pos - lo as f64) as f32;
            samples[lo] * (1.0 - t) + samples[hi] * t
        })
        .collect()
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
        for word in &sentence.words {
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
                    best = Some((area, sentence.start + word.start));
                }
            }
        }
    }
    best.map(|(_, start)| start)
}

fn playback_position(elapsed: f32, speed: f32) -> f32 {
    elapsed / speed
}

fn seek_position(seconds: f32, speed: f32) -> Duration {
    Duration::from_secs_f32(seconds / speed)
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
        .position(|w| at >= sentence.start + w.start && at < sentence.start + w.end);
    (index, word)
}

fn pill(label: &str, width: f32) -> Button<'_> {
    Button::new(
        RichText::new(label)
            .color(Color32::from_gray(225))
            .size(13.0),
    )
    .min_size(Vec2::new(width, 30.0))
    .corner_radius(CornerRadius::same(15))
    .fill(Color32::from_rgb(48, 48, 48))
    .stroke(Stroke::NONE)
}

fn round_button(label: &str, width: f32, accent: bool) -> Button<'_> {
    Button::new(
        RichText::new(label)
            .color(if accent {
                Color32::WHITE
            } else {
                Color32::from_gray(235)
            })
            .size(13.0),
    )
    .min_size(Vec2::new(width, 40.0))
    .corner_radius(CornerRadius::same(20))
    .fill(if accent {
        ACCENT
    } else {
        Color32::from_rgb(52, 52, 52)
    })
    .stroke(Stroke::NONE)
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

        if self.playing {
            if let Some(book) = &self.book {
                if self.position() >= book.duration - 0.01
                    || self.player.as_ref().is_some_and(|p| p.empty())
                {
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
                .exact_size(280.0)
                .frame(Frame::new().fill(SIDEBAR).stroke(Stroke::NONE))
                .show(ui, |ui| {
                    ui.add_space(18.0);
                    ui.horizontal(|ui| {
                        ui.add_space(14.0);
                        ui.label(
                            RichText::new("ReadAlong")
                                .color(Color32::WHITE)
                                .size(20.0)
                                .strong(),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let close = Button::new(RichText::new("<").color(MUTED))
                                .min_size(Vec2::new(26.0, 26.0))
                                .corner_radius(CornerRadius::same(13))
                                .fill(Color32::from_rgb(48, 48, 48))
                                .stroke(Stroke::NONE);
                            if ui.add(close).clicked() {
                                self.sidebar_open = false;
                            }
                        });
                    });
                    ui.add_space(24.0);
                    ui.add_space(12.0);
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        let add =
                            Button::new(RichText::new("Add PDF").color(Color32::WHITE).strong())
                                .min_size(Vec2::new(256.0, 40.0))
                                .corner_radius(CornerRadius::same(20))
                                .fill(ACCENT)
                                .stroke(Stroke::NONE);
                        if ui.add(add).clicked() {
                            self.status =
                                "Drag a PDF onto the window, or paste a path below.".into();
                        }
                    });
                    ui.add_space(28.0);
                    ui.add_space(12.0);
                    ui.label(RichText::new("LIBRARY").color(MUTED).size(11.0).strong());
                    ui.add_space(8.0);
                    ui.add_space(12.0);
                    if self.book.is_some() {
                        let title = Path::new(&self.path)
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_else(|| self.path.clone());
                        ui.add_space(8.0);
                        ui.label(RichText::new(title).color(Color32::WHITE).size(14.0));
                        ui.add_space(12.0);
                    } else {
                        ui.label(RichText::new("No document open").color(MUTED).size(13.0));
                    }

                    ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
                        ui.add_space(12.0);
                        ui.label(RichText::new(&self.status).color(MUTED).size(12.0));
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.path)
                                    .hint_text("PDF path")
                                    .desired_width(190.0),
                            );
                            if ui
                                .add(
                                    Button::new("Load")
                                        .corner_radius(CornerRadius::same(10))
                                        .stroke(Stroke::NONE),
                                )
                                .clicked()
                            {
                                self.load();
                            }
                        });
                        ui.label(RichText::new("PDF PATH").color(MUTED).size(11.0).strong());
                    });
                });
        }

        egui::CentralPanel::default()
            .frame(Frame::new().fill(PANEL).stroke(Stroke::NONE))
            .show(ui, |ui| {
                egui::Panel::top("docbar")
                    .exact_size(64.0)
                    .resizable(false)
                    .show_separator_line(false)
                    .frame(Frame::NONE)
                    .show(ui, |ui| {
                        ui.add_space(8.0);
                        ui.horizontal_centered(|ui| {
                            ui.add_space(8.0);
                            if !self.sidebar_open {
                                let open = Button::new(RichText::new(">").color(MUTED))
                                    .min_size(Vec2::new(26.0, 26.0))
                                    .corner_radius(CornerRadius::same(13))
                                    .fill(Color32::from_rgb(48, 48, 48))
                                    .stroke(Stroke::NONE);
                                if ui.add(open).clicked() {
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
                            Frame::new()
                                .fill(Color32::from_rgb(48, 48, 48))
                                .corner_radius(CornerRadius::same(18))
                                .inner_margin(Margin::symmetric(12, 7))
                                .show(ui, |ui| {
                                    ui.label(RichText::new(title).color(Color32::WHITE).strong());
                                });
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.add(pill("Close", 64.0)).clicked() {
                                    self.close_document();
                                }
                                if ui.add(pill("Contents", 78.0)).clicked() {
                                    self.status =
                                        "Contents panel is not in this local build.".into();
                                }
                                if ui.add(pill("Search", 68.0)).clicked() {
                                    self.status = "Search is not in this local build.".into();
                                }
                            });
                        });
                        ui.add_space(8.0);
                    });

                let mut position = self.position();
                let (current_sentence, current_word) = self
                    .book
                    .as_ref()
                    .map(|book| active(book, position))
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
                let sentence_fill = Color32::from_rgba_unmultiplied(
                    SENTENCE_HL.r(),
                    SENTENCE_HL.g(),
                    SENTENCE_HL.b(),
                    110,
                );
                let word_fill =
                    Color32::from_rgba_unmultiplied(WORD_HL.r(), WORD_HL.g(), WORD_HL.b(), 170);
                let mut seek = None;
                egui::ScrollArea::vertical().show(ui, |ui| {
                    if !has_document {
                        ui.centered_and_justified(|ui| {
                            ui.label(
                                RichText::new("Load a text-based PDF to begin.")
                                    .color(MUTED)
                                    .size(18.0),
                            );
                        });
                        return;
                    }
                    let page_width = (ui.available_width() - 32.0).clamp(320.0, 720.0);
                    let left = ((ui.available_width() - page_width) * 0.5).max(16.0);
                    let mut scroll_to = None;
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
                                if let Some(texture) =
                                    self.page_texture(ui.ctx(), page_index, page_width as u32)
                                {
                                    painter.image(
                                        texture.id(),
                                        rect,
                                        egui::Rect::from_min_max(
                                            egui::pos2(0.0, 0.0),
                                            egui::pos2(1.0, 1.0),
                                        ),
                                        Color32::WHITE,
                                    );
                                }
                                for b in sentence_boxes.iter().filter(|b| b.page == page_index) {
                                    painter.rect_filled(
                                        pdf::screen_box(page, *b, rect),
                                        1.0,
                                        sentence_fill,
                                    );
                                }
                                for b in word_boxes.iter().filter(|b| b.page == page_index) {
                                    painter.rect_filled(
                                        pdf::screen_box(page, *b, rect),
                                        1.0,
                                        word_fill,
                                    );
                                }
                                ui.add_space(12.0);
                            }
                        });
                    });
                    if self.last_scrolled != Some(current_sentence) {
                        if let Some(rect) = scroll_to {
                            ui.scroll_to_rect(rect, Some(Align::Center));
                        }
                        self.last_scrolled = Some(current_sentence);
                    }
                });
                if let Some(at) = seek {
                    self.start_at(at);
                }

                let ctx = ui.ctx();
                let duration = self.book.as_ref().map(|b| b.duration).unwrap_or(1.0);
                egui::Window::new("playback-controls")
                    .title_bar(false)
                    .resizable(false)
                    .collapsible(false)
                    .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -18.0))
                    .frame(
                        Frame::new()
                            .fill(Color32::from_rgba_unmultiplied(31, 31, 31, 235))
                            .corner_radius(CornerRadius::same(20))
                            .inner_margin(Margin::symmetric(12, 8))
                            .stroke(Stroke::new(1.0, Color32::from_rgb(64, 64, 64))),
                    )
                    .show(ctx, |ui| {
                        ui.horizontal(|ui| {
                            if ui.add(round_button("Prev", 46.0, false)).clicked() {
                                self.skip(-1);
                            }
                            let label = if self.playing { "Pause" } else { "Play" };
                            if ui.add(round_button(label, 56.0, true)).clicked() {
                                self.toggle();
                            }
                            if ui.add(round_button("Next", 46.0, false)).clicked() {
                                self.skip(1);
                            }
                            ui.add_space(6.0);
                            let slider =
                                egui::Slider::new(&mut position, 0.0..=duration).show_value(false);
                            if ui.add_sized(Vec2::new(260.0, 20.0), slider).changed() {
                                self.start_at(position);
                            }
                            ui.label(
                                RichText::new(format!(
                                    "{}:{:02}",
                                    position as u32 / 60,
                                    position as u32 % 60
                                ))
                                .color(Color32::from_gray(220))
                                .size(12.0),
                            );
                            ui.add_space(4.0);
                            for &rate in SPEEDS.iter() {
                                let selected = (rate - self.speed).abs() < 0.01;
                                let label = if rate == 1.0 {
                                    "1x".to_string()
                                } else {
                                    format!("{rate}x")
                                };
                                let button = Button::new(RichText::new(label).size(12.0).color(
                                    if selected {
                                        Color32::WHITE
                                    } else {
                                        Color32::from_gray(215)
                                    },
                                ))
                                .min_size(Vec2::new(44.0, 30.0))
                                .corner_radius(CornerRadius::same(15))
                                .fill(if selected {
                                    ACCENT
                                } else {
                                    Color32::from_rgb(48, 48, 48)
                                })
                                .stroke(Stroke::NONE);
                                if ui.add(button).clicked() {
                                    self.set_speed(rate);
                                }
                            }
                        });
                    });
            });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 860.0]),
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
    fn maps_word_to_pdf_boxes() {
        let doc = PdfBook {
            path: PathBuf::from("test.pdf"),
            pages: vec![PageLayout {
                width: 600.0,
                height: 800.0,
                rotation: 0,
            }],
            text: "Hello world".into(),
            chars: vec![
                (
                    0,
                    1,
                    CharBox {
                        page: 0,
                        left: 10.0,
                        bottom: 20.0,
                        right: 20.0,
                        top: 30.0,
                    },
                ),
                (
                    1,
                    2,
                    CharBox {
                        page: 0,
                        left: 20.0,
                        bottom: 20.0,
                        right: 30.0,
                        top: 30.0,
                    },
                ),
                (
                    2,
                    3,
                    CharBox {
                        page: 0,
                        left: 30.0,
                        bottom: 20.0,
                        right: 40.0,
                        top: 30.0,
                    },
                ),
                (
                    3,
                    4,
                    CharBox {
                        page: 0,
                        left: 40.0,
                        bottom: 20.0,
                        right: 50.0,
                        top: 30.0,
                    },
                ),
                (
                    4,
                    5,
                    CharBox {
                        page: 0,
                        left: 50.0,
                        bottom: 20.0,
                        right: 60.0,
                        top: 30.0,
                    },
                ),
                (
                    6,
                    7,
                    CharBox {
                        page: 0,
                        left: 70.0,
                        bottom: 20.0,
                        right: 80.0,
                        top: 30.0,
                    },
                ),
            ],
        };
        assert_eq!(doc.boxes(6, 11).len(), 1);
        assert_eq!(doc.boxes(0, 5).len(), 5);
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(600.0, 800.0));
        let screen = pdf::screen_box(&doc.pages[0], doc.boxes(6, 11)[0], rect);
        assert!(screen.min.x > 60.0 && screen.max.x < 110.0);
    }

    #[test]
    fn clicks_word_to_seek() {
        let doc = PdfBook {
            path: PathBuf::from("test.pdf"),
            pages: vec![PageLayout {
                width: 600.0,
                height: 800.0,
                rotation: 0,
            }],
            text: "Hello world".into(),
            chars: vec![(
                6,
                7,
                CharBox {
                    page: 0,
                    left: 70.0,
                    bottom: 20.0,
                    right: 80.0,
                    top: 30.0,
                },
            )],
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
    fn speed_conversion_matches_playback_timing() {
        assert_eq!(playback_position(4.0, 2.0), 2.0);
        assert_eq!(seek_position(2.0, 2.0), Duration::from_secs(1));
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
        let document = pdf::open(&pdfium, Path::new(&path)).unwrap();
        let (rgba, w, h) = pdf::render_page(&pdfium, Path::new(&path), 0, 720.0).unwrap();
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
        let book = voice::prepare(&sentences, |_, _| {}).unwrap();
        println!(
            "sample rate: {}, duration: {:.2}s, sentences: {}",
            book.sample_rate,
            book.duration,
            book.sentences.len()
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
