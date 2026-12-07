use super::*;

impl ReadAlong {
    pub(crate) fn delete_dialog(&mut self, ctx: &egui::Context) {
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

    pub(crate) fn help_dialog(&mut self, ctx: &egui::Context) {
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

    pub(crate) fn category_dialog(&mut self, ctx: &egui::Context) {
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

    pub(crate) fn info_dialog(&mut self, ctx: &egui::Context) {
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
