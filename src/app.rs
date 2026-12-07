use super::*;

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
