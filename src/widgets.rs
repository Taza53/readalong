use crate::{BG, CONTROL_STROKE, TEXT_SOFT, WIDGET_ACTIVE, WIDGET_BG, WIDGET_HOVER};
use eframe::egui;
use egui::{Button, Color32, CornerRadius, RichText, Stroke, Vec2};

pub(crate) fn round_button(label: &str, width: f32, color: Color32) -> Button<'_> {
    Button::new(RichText::new(label).color(color).size(13.0))
        .min_size(Vec2::new(width, 40.0))
        .corner_radius(CornerRadius::same(8))
        .truncate()
}

/// Recolors the buttons `add` adds. egui paints a button's background from
/// `weak_bg_fill`, and `Button::fill()` overrides every state, so press and
/// hover feedback has to come from the widget visuals.
pub(crate) fn tone<T>(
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
pub(crate) fn secondary<T>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> T) -> T {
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
pub(crate) enum Glyph {
    ChevronLeft,
    ChevronRight,
    Close,
}

/// A dialog's fill and scrim fade in together over 140ms, so the panel does
/// not appear as a hard cut over the page.
pub(crate) fn dialog_frame(ctx: &egui::Context, progress: f32) -> egui::Frame {
    let ease = progress * (2.0 - progress);
    egui::Frame::popup(&ctx.style_of(ctx.theme())).fill(Color32::from_rgba_unmultiplied(
        BG.r(),
        BG.g(),
        BG.b(),
        (255.0 * ease) as u8,
    ))
}

pub(crate) fn dialog_backdrop(progress: f32) -> Color32 {
    Color32::from_black_alpha((100.0 * progress * (2.0 - progress)) as u8)
}

/// A painter-drawn icon on a plain hit area: no button chrome, no icon dependency.
pub(crate) fn glyph_button(ui: &mut egui::Ui, glyph: Glyph, color: Color32) -> egui::Response {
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
