mod text;
mod voice;

use eframe::egui;
use egui::text::{LayoutJob, TextFormat};
use egui::{
    Align, Align2, Button, Color32, CornerRadius, FontId, Frame, Layout, Margin, RichText, Stroke,
    Vec2, Visuals,
};
use rodio::{buffer::SamplesBuffer, DeviceSinkBuilder, MixerDeviceSink, Player};
use std::num::NonZero;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use voice::{Book, TimedWord};

const BG: Color32 = Color32::from_rgb(18, 18, 18);
const SIDEBAR: Color32 = Color32::from_rgb(25, 25, 25);
const PANEL: Color32 = Color32::from_rgb(36, 36, 36);
const PAGE: Color32 = Color32::from_rgb(255, 255, 255);
const INK: Color32 = Color32::from_rgb(36, 36, 36);
const MUTED: Color32 = Color32::from_rgb(150, 150, 150);
const ACCENT: Color32 = Color32::from_rgb(84, 86, 244);
const SENTENCE_HL: Color32 = Color32::from_rgb(246, 227, 200);
const WORD_HL: Color32 = Color32::from_rgb(224, 226, 254);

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
    play_audio: Vec<f32>,
    playback_rate: u32,
    device: Option<MixerDeviceSink>,
    player: Option<Player>,
    player_loaded: bool,
    playing: bool,
    last_scrolled: Option<usize>,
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
                    let player = Player::connect_new(&handle.mixer());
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
            play_audio: Vec::new(),
            playback_rate,
            device,
            player,
            player_loaded: false,
            playing: false,
            last_scrolled: None,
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
        self.status = "Extracting text...".to_string();
        self.book = None;
        self.play_audio.clear();
        self.player_loaded = false;
        self.playing = false;
        let limit = self.limit;
        let (tx, rx) = mpsc::channel();
        self.receiver = Some(rx);
        std::thread::spawn(move || {
            let result = (|| {
                let raw = text::extract_text(&path)?;
                let mut sentences: Vec<String> = text::sentences(&raw)
                    .into_iter()
                    .filter(|s| text::word_spans(s).len() > 1)
                    .collect();
                if let Some(limit) = limit {
                    sentences.truncate(limit);
                }
                if sentences.is_empty() {
                    return Err(anyhow::anyhow!(
                        "No extractable text in this PDF. Scanned/image PDFs are not supported."
                    ));
                }
                voice::prepare(&sentences, |done, total| {
                    let _ = tx.send(PrepareMsg::Progress(done, total));
                })
            })();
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
                    self.status = format!(
                        "Ready: {} sentences{}",
                        book.sentences.len(),
                        if self.limit.is_some() { " (preview)" } else { "" }
                    );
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
            .map(|p| p.get_pos().as_secs_f32())
            .unwrap_or(0.0)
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
        let seconds = seconds.max(0.0);
        let _ = player.try_seek(Duration::from_secs_f32(seconds));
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
        self.play_audio.clear();
        self.last_scrolled = None;
        self.status = "Document closed.".to_string();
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

fn layout_job(
    sentence: &str,
    words: &[TimedWord],
    is_active: bool,
    word: Option<usize>,
    large: bool,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    let font = FontId::proportional(if large { 22.0 } else { 17.0 });
    let sentence_bg = if is_active {
        SENTENCE_HL
    } else {
        Color32::TRANSPARENT
    };
    let mut push = |text: &str, bg: Color32| {
        if !text.is_empty() {
            job.append(
                text,
                0.0,
                TextFormat {
                    font_id: font.clone(),
                    color: INK,
                    background: bg,
                    ..Default::default()
                },
            );
        }
    };
    let mut last = 0;
    for (i, w) in words.iter().enumerate() {
        push(&sentence[last..w.start_byte], sentence_bg);
        let bg = if is_active && Some(i) == word {
            WORD_HL
        } else {
            sentence_bg
        };
        push(&sentence[w.start_byte..w.end_byte], bg);
        last = w.end_byte;
    }
    push(&sentence[last..], sentence_bg);
    job
}

fn pill(label: &str, width: f32) -> Button<'_> {
    Button::new(RichText::new(label).color(Color32::from_gray(225)).size(13.0))
        .min_size(Vec2::new(width, 30.0))
        .corner_radius(CornerRadius::same(15))
        .fill(Color32::from_rgb(48, 48, 48))
        .stroke(Stroke::NONE)
}

fn round_button(label: &str, width: f32, accent: bool) -> Button<'_> {
    Button::new(
        RichText::new(label)
            .color(if accent { Color32::WHITE } else { Color32::from_gray(235) })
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
                });
                ui.add_space(24.0);
                ui.add_space(12.0);
                ui.horizontal(|ui| {
                    ui.add_space(12.0);
                    let add = Button::new(
                        RichText::new("Add PDF").color(Color32::WHITE).strong(),
                    )
                    .min_size(Vec2::new(256.0, 40.0))
                    .corner_radius(CornerRadius::same(20))
                    .fill(ACCENT)
                    .stroke(Stroke::NONE);
                    if ui.add(add).clicked() {
                        self.status = "Drag a PDF onto the window, or paste a path below.".into();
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
                                    self.status = "Contents panel is not in this local build.".into();
                                }
                                if ui.add(pill("Search", 68.0)).clicked() {
                                    self.status = "Search is not in this local build.".into();
                                }
                            });
                        });
                        ui.add_space(8.0);
                    });

                let mut position = self.position();
                egui::ScrollArea::vertical().show(ui, |ui| {
                    let Some(book) = &self.book else {
                        ui.centered_and_justified(|ui| {
                            ui.label(
                                RichText::new("Load a text-based PDF to begin.")
                                    .color(MUTED)
                                    .size(18.0),
                            );
                        });
                        return;
                    };
                    let (current_sentence, current_word) = active(book, position);
                    let page_width = (ui.available_width() - 32.0).clamp(320.0, 720.0);
                    let left = ((ui.available_width() - page_width) * 0.5).max(16.0);
                    let mut scroll_to = None;
                    ui.horizontal_top(|ui| {
                        ui.add_space(left);
                        ui.vertical(|ui| {
                            ui.set_width(page_width);
                            Frame::new()
                                .fill(PAGE)
                                .stroke(Stroke::new(1.0, Color32::from_rgb(220, 220, 220)))
                                .corner_radius(CornerRadius::same(3))
                                .inner_margin(Margin::symmetric(48, 40))
                                .outer_margin(Margin::symmetric(0, 12))
                                .show(ui, |ui| {
                                    for (i, sentence) in book.sentences.iter().enumerate() {
                                        let is_active = i == current_sentence;
                                        let job = layout_job(
                                            &sentence.text,
                                            &sentence.words,
                                            is_active,
                                            if is_active { current_word } else { None },
                                            i < 2 && sentence.words.len() <= 8,
                                        );
                                        let response =
                                            ui.add(egui::Label::new(job).selectable(false));
                                        if is_active {
                                            scroll_to = Some(response.rect);
                                        }
                                        ui.add_space(12.0);
                                    }
                                });
                        });
                    });
                    if self.last_scrolled != Some(current_sentence) {
                        if let Some(rect) = scroll_to {
                            ui.scroll_to_rect(rect, Some(Align::Center));
                        }
                        self.last_scrolled = Some(current_sentence);
                    }
                });

                let ctx = ui.ctx();
                let duration = self.book.as_ref().map(|b| b.duration).unwrap_or(1.0);
                egui::Window::new("playback-controls")
                    .title_bar(false)
                    .resizable(false)
                    .collapsible(false)
                    .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -18.0))
                    .frame(
                        Frame::new()
                            .fill(Color32::from_rgba_premultiplied(31, 31, 31, 235))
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
                            ui.add(round_button("1x", 40.0, false));
                        });
                    });
            });
    }
}

#[cfg(test)]
mod smoke {
    use super::*;
    use std::path::Path;

    #[test]
    fn highlights_current_word() {
        let words = vec![
            TimedWord {
                text: "Hello".into(),
                start_byte: 0,
                end_byte: 5,
                start: 0.0,
                end: 0.5,
            },
            TimedWord {
                text: "world".into(),
                start_byte: 6,
                end_byte: 11,
                start: 0.5,
                end: 1.0,
            },
        ];
        let job = layout_job("Hello world", &words, true, Some(1), false);
        let backgrounds: Vec<_> = job
            .sections
            .iter()
            .map(|s| s.format.background)
            .collect();
        assert!(backgrounds.contains(&SENTENCE_HL));
        assert!(backgrounds.contains(&WORD_HL));
    }

    #[test]
    #[ignore = "manual: needs downloaded models and READALONG_SMOKE_PDF"]
    fn end_to_end() {
        let Ok(pdf) = std::env::var("READALONG_SMOKE_PDF") else {
            return;
        };
        let limit = std::env::var("READALONG_SMOKE_LIMIT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5);
        let raw = text::extract_text(Path::new(&pdf)).unwrap();
        let mut sentences = text::sentences(&raw);
        println!("extracted {} chars from {pdf}", raw.len());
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
                    .map(|w| format!("{:.2}-{:.2} {}", w.start, w.end, w.text))
                    .collect::<Vec<_>>()
                    .join(" | ")
            );
        }
        assert!(book.duration > 0.0);
        assert!(book.sentences.iter().all(|s| s.words.iter().all(|w| w.end > w.start)));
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
