use crate::pdf::{self, CharBox, PdfBook};
use crate::voice::{Book, TimedSentence};
use eframe::egui;
use std::time::Duration;

pub(crate) fn merge_line_boxes(boxes: &[CharBox]) -> Vec<CharBox> {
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
pub(crate) fn ink_clip_boxes(boxes: &[CharBox], page: usize) -> Vec<CharBox> {
    let on_page: Vec<CharBox> = boxes.iter().copied().filter(|b| b.page == page).collect();
    merge_line_boxes(&on_page)
}

/// Same visual line and horizontal segment: a table's columns share a line but
/// must not light up together.
pub(crate) fn same_segment(a: CharBox, b: CharBox) -> bool {
    let center = |c: CharBox| (c.ink_bottom + c.ink_top) * 0.5;
    a.page == b.page
        && (center(a) - center(b)).abs() <= 5.0
        && (a.left - b.right).max(b.left - a.right) <= 6.0
}

/// A printed symbol like ŷ_i is spoken as several words ("y bar sub i"), so the
/// whole symbol lights up while any of its parts is spoken: the parts touch each
/// other in the page, while words in prose are separated by a space.
pub(crate) fn cluster_range(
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
pub(crate) fn slide(from: CharBox, to: CharBox, t: f32) -> CharBox {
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

pub(crate) fn union_box(boxes: &[CharBox]) -> Option<CharBox> {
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
pub(crate) fn attached(a: CharBox, b: CharBox) -> bool {
    a.page == b.page
        && (b.left - a.right).max(a.left - b.right) <= 1.5
        && a.top.min(b.top) - a.bottom.max(b.bottom) > -4.0
}

/// Turns a white PDF page into a transparent layer containing only the ink.
/// Keeping the original ink color lets highlights sit behind the glyphs.
pub(crate) fn ink_mask(rgba: &[u8]) -> Vec<u8> {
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
pub(crate) fn tune_page(rgba: &mut [u8], contrast: bool, dark: bool) {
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

pub(crate) fn word_at(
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

pub(crate) fn book_time(elapsed: f32, speed: f32) -> f32 {
    elapsed * speed
}

pub(crate) fn seek_position(seconds: f32, speed: f32) -> Duration {
    Duration::from_secs_f32(seconds / speed)
}

pub(crate) fn should_stop_playback(generating: bool, at_end: bool, queue_empty: bool) -> bool {
    !generating && (at_end || queue_empty)
}

pub(crate) fn active(book: &Book, at: f32) -> (usize, Option<usize>) {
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
