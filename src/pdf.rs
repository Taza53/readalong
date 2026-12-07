use anyhow::{Context, Result};
use eframe::egui;
pub use pdfium_render::prelude::{PdfDocument, Pdfium};
use pdfium_render::prelude::{
    PdfPage, PdfPageObjectCommon, PdfPageObjectsCommon, PdfPageRenderRotation, PdfRenderConfig,
    PdfiumError,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::voice::model_dir;

thread_local! {
    // Rendering happens on the UI thread; one document per path avoids parsing
    // the whole PDF again for every page image.
    // shortcut: replaced documents stay leaked, bounded by PDFs opened in a session;
    // upgrade to a slot map if users routinely open hundreds of files.
    static PDFIUM: RefCell<Option<&'static Pdfium>> = const { RefCell::new(None) };
    static DOCS: RefCell<HashMap<PathBuf, (SystemTime, &'static PdfDocument<'static>)>> =
        RefCell::new(HashMap::new());
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct CharBox {
    pub page: usize,
    pub left: f32,
    pub bottom: f32,
    pub right: f32,
    pub top: f32,
    /// The glyph's own ink.  `bottom`/`top` are the font's line box, which the
    /// ligature and superscript heuristics compare; the highlight band takes
    /// the ink so a large font on the same line cannot stretch the band over
    /// the lines above and below.
    pub ink_bottom: f32,
    pub ink_top: f32,
}

impl CharBox {
    /// A box whose ink is the whole box: a drawn rule, or a test glyph.
    pub fn glyph(page: usize, left: f32, bottom: f32, right: f32, top: f32) -> Self {
        CharBox {
            page,
            left,
            bottom,
            right,
            top,
            ink_bottom: bottom,
            ink_top: top,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PageLayout {
    /// Display size, already rotated by PDFium.
    pub width: f32,
    pub height: f32,
    pub rotation: u8,
    /// Page-box size before rotation, for converting text glyph coordinates.
    pub source_width: f32,
    pub source_height: f32,
}

impl PageLayout {
    pub fn display_height(&self, width: f32) -> f32 {
        width * self.height / self.width
    }
}

#[derive(Debug)]
pub struct PdfBook {
    pub pages: Vec<PageLayout>,
    pub text: String,
    pub chars: Vec<(usize, usize, CharBox)>,
}

pub fn pdfium() -> Result<&'static Pdfium> {
    PDFIUM.with(|slot| {
        if let Some(pdfium) = *slot.borrow() {
            return Ok(pdfium);
        }
        let lib = Pdfium::pdfium_platform_library_name_at_path(&model_dir().join("pdfium"));
        let bindings = if lib.is_file() {
            Pdfium::bind_to_library(&lib)
        } else {
            Pdfium::bind_to_system_library()
        };
        let pdfium = match bindings {
            Ok(bindings) => Pdfium::new(bindings),
            // Bindings are global; reuse them instead of treating a second load as an error.
            Err(PdfiumError::PdfiumLibraryBindingsAlreadyInitialized) => Pdfium::default(),
            Err(e) => return Err(e.into()),
        };
        let pdfium: &'static Pdfium = Box::leak(Box::new(pdfium));
        *slot.borrow_mut() = Some(pdfium);
        Ok(pdfium)
    })
}

/// Some PDFs map ligature glyphs to private-use codepoints (this font uses
/// U+E001/U+E002 for "fi"). Without expansion they break words in two, and
/// the reader says "arti cial" instead of "artificial".
fn expand_ligature(c: char) -> &'static str {
    match c {
        '\u{FB00}' => "ff",
        '\u{FB01}' | '\u{F100}' | '\u{E001}' | '\u{E002}' | '\u{E00C}' => "fi",
        '\u{FB02}' | '\u{F101}' | '\u{E00D}' => "fl",
        '\u{FB03}' | '\u{F102}' => "ffi",
        '\u{FB04}' | '\u{F103}' => "ffl",
        '\u{FB05}' | '\u{FB06}' => "st",
        _ => "",
    }
}

/// Expands ligature glyphs, but only text-sized ones: this font reuses the
/// same codepoints (U+E00C/U+E00D) for the tall parentheses around a fraction,
/// and those would otherwise read as the word "fi" inside math.
fn expand_ligatures(tokens: &[(char, CharBox)]) -> Vec<(char, CharBox)> {
    let mut out = Vec::with_capacity(tokens.len());
    for (i, &(c, b)) in tokens.iter().enumerate() {
        let word = expand_ligature(c);
        if word.is_empty() {
            out.push((c, b));
        } else if is_text_sized(tokens, i, b) {
            out.extend(word.chars().map(|o| (o, b)));
        }
    }
    out
}

/// A ligature is text-sized when it is no taller than the glyph beside it;
/// the fraction delimiters are 2.4x their neighbours.
fn is_text_sized(tokens: &[(char, CharBox)], i: usize, b: CharBox) -> bool {
    let near = (0..i)
        .rev()
        .find(|&j| !tokens[j].0.is_whitespace())
        .or_else(|| (i + 1..tokens.len()).find(|&j| !tokens[j].0.is_whitespace()))
        .map(|j| tokens[j].1);
    match near {
        Some(n) => b.top - b.bottom <= (n.top - n.bottom).max(1.0) * 1.3,
        None => true,
    }
}

/// Rules the PDF draws over a letter rather than printing them as a glyph:
/// the bar of `z̄` in pg5-7handbook.pdf is a path object. Only a flat rule that
/// spans one letter counts, so fraction bars and a radical's overline, which
/// span several glyphs, stay out.
fn drawn_bars(page: &PdfPage, tokens: &[(char, CharBox)]) -> Vec<(usize, CharBox)> {
    let mut bars = Vec::new();
    for object in page.objects().iter() {
        if object.as_path_object().is_none() {
            continue;
        }
        let Ok(quad) = object.bounds() else { continue };
        let bar = CharBox::glyph(
            0,
            quad.left().value,
            quad.bottom().value,
            quad.right().value,
            quad.top().value,
        );
        if bar.top - bar.bottom > 1.5 || bar.right - bar.left > 12.0 {
            continue;
        }
        for (i, (c, b)) in tokens.iter().enumerate() {
            let above = bar.bottom - b.top;
            if !c.is_alphabetic()
                || !(0.2..=4.0).contains(&above)
                || bar.left < b.left - 1.5
                || bar.right > b.right + 1.5
                || bar.right - bar.left < (b.right - b.left) * 0.7
                || tokens
                    .get(i + 1)
                    .is_some_and(|(n, _)| crate::math::is_accent(*n))
            {
                continue;
            }
            bars.push((
                i,
                CharBox {
                    page: b.page,
                    ..bar
                },
            ));
        }
    }
    bars
}

pub fn open(pdfium: &'static Pdfium, path: &Path) -> Result<(PdfBook, &'static PdfDocument<'static>)> {
    let modified = fs::metadata(path).and_then(|m| m.modified()).ok();
    let cached = DOCS.with(|docs| {
        docs.borrow()
            .get(path)
            .filter(|(when, _)| Some(*when) == modified)
            .map(|(_, doc)| *doc)
    });
    let doc = match cached {
        Some(doc) => doc,
        None => {
            let doc = pdfium
                .load_pdf_from_file(path, None)
                .with_context(|| format!("Could not open {}", path.display()))?;
            let doc: &'static PdfDocument<'static> = Box::leak(Box::new(doc));
            if let Some(when) = modified {
                DOCS.with(|docs| {
                    docs.borrow_mut().insert(path.to_path_buf(), (when, doc));
                });
            }
            doc
        }
    };
    let mut pages = Vec::new();
    let mut text = String::new();
    let mut chars = Vec::new();
    for (page_index, page) in doc.pages().iter().enumerate() {
        let rotation = match page.rotation()? {
            PdfPageRenderRotation::None => 0,
            PdfPageRenderRotation::Degrees90 => 1,
            PdfPageRenderRotation::Degrees180 => 2,
            PdfPageRenderRotation::Degrees270 => 3,
        };
        // PDFium reports width/height after /Rotate; text glyph boxes are in
        // the unrotated page box, so recover those dimensions for the transform.
        let (source_width, source_height) = if rotation % 2 == 1 {
            (page.height().value, page.width().value)
        } else {
            (page.width().value, page.height().value)
        };
        pages.push(PageLayout {
            width: page.width().value,
            height: page.height().value,
            rotation,
            source_width,
            source_height,
        });
        let page_text = page.text()?;
        let mut tokens: Vec<(char, CharBox)> = Vec::new();
        for ch in page_text.chars().iter() {
            let Some(s) = ch.unicode_string() else {
                continue;
            };
            // Tight bounds are the glyph's ink: the loose box is the font's line
            // box, and on a mixed-size line that inflates the highlight band
            // until it covers the lines above and below.
            // Tight bounds are the glyph's ink; loose bounds are the font's
            // line box, which is what tells a ligature from a parenthesis.
            let bounds = ch.loose_bounds()?;
            let ink = ch.tight_bounds().unwrap_or(bounds);
            // An empty ink box (a space, a dotless glyph) would make a band of
            // zero height, so keep the line box in that case.
            let (ink_bottom, ink_top) = if ink.top().value - ink.bottom().value >= 1.0 {
                (ink.bottom().value, ink.top().value)
            } else {
                (bounds.bottom().value, bounds.top().value)
            };
            let box_ = CharBox {
                page: page_index,
                left: bounds.left().value,
                bottom: bounds.bottom().value,
                right: bounds.right().value,
                top: bounds.top().value,
                ink_bottom,
                ink_top,
            };
            for c in s.chars() {
                if c.is_whitespace() {
                    if !tokens.is_empty() && !tokens.last().is_some_and(|(t, _)| t.is_whitespace())
                    {
                        tokens.push((' ', box_));
                    }
                    continue;
                }
                tokens.push((c, box_));
            }
        }
        // Math glyphs are spoken as words; each output char keeps the box of
        // the glyph it came from, so the word strip stays aligned.
        let mut tokens = expand_ligatures(&tokens);
        // A drawn bar becomes the combining overline the speech already knows.
        let mut bars = drawn_bars(&page, &tokens);
        bars.sort_by_key(|(i, _)| std::cmp::Reverse(*i));
        for (i, bar) in bars {
            tokens.insert(i + 1, ('\u{305}', bar));
        }
        for (out, box_) in crate::math::speak(&tokens) {
            let start = text.len();
            text.push(out);
            chars.push((start, text.len(), box_));
        }
        if !text.is_empty() && !text.ends_with(' ') {
            text.push(' ');
        }
    }
    Ok((
        PdfBook {
            pages,
            text,
            chars,
        },
        doc,
    ))
}

impl PdfBook {
    pub fn boxes(&self, start: usize, end: usize) -> Vec<CharBox> {
        // Glyphs are ordered by byte position, so only the overlapping slice matters.
        let from = self.chars.partition_point(|(_, e, _)| *e <= start);
        let to = self.chars.partition_point(|(s, _, _)| *s < end);
        self.chars[from..to].iter().map(|(_, _, b)| *b).collect()
    }

    pub fn first_box(&self, start: usize, end: usize) -> Option<CharBox> {
        let from = self.chars.partition_point(|(_, e, _)| *e <= start);
        let to = self.chars.partition_point(|(s, _, _)| *s < end);
        self.chars[from..to].first().map(|(_, _, b)| *b)
    }
}

pub fn render_page(
    doc: &'static PdfDocument<'static>,
    page: usize,
    width: f32,
) -> Result<(Vec<u8>, u32, u32)> {
    let page = doc
        .pages()
        .get(page as i32)
        .with_context(|| format!("PDF page {page} is missing"))?;
    let bitmap = page.render_with_config(&PdfRenderConfig::new().set_target_width(width as i32))?;
    Ok((
        bitmap.as_rgba_bytes(),
        bitmap.width() as u32,
        bitmap.height() as u32,
    ))
}

pub fn screen_box(page: &PageLayout, b: CharBox, rect: egui::Rect) -> egui::Rect {
    let corners = [
        (b.left, b.ink_bottom),
        (b.left, b.ink_top),
        (b.right, b.ink_bottom),
        (b.right, b.ink_top),
    ];
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (x, y) in corners {
        let (nx, ny) = match page.rotation {
            1 => (y, page.source_width - x),
            2 => (page.source_width - x, page.source_height - y),
            3 => (page.source_height - y, x),
            _ => (x, y),
        };
        min_x = min_x.min(nx);
        max_x = max_x.max(nx);
        min_y = min_y.min(ny);
        max_y = max_y.max(ny);
    }
    let (w, h) = if page.rotation % 2 == 1 {
        (page.source_height, page.source_width)
    } else {
        (page.source_width, page.source_height)
    };
    let x0 = rect.left() + min_x / w * rect.width();
    let x1 = rect.left() + max_x / w * rect.width();
    let y0 = rect.top() + (1.0 - max_y / h) * rect.height();
    let y1 = rect.top() + (1.0 - min_y / h) * rect.height();
    egui::Rect::from_min_max(egui::pos2(x0, y0), egui::pos2(x1, y1))
}

#[cfg(test)]
mod tests {
    use super::{expand_ligature, expand_ligatures, CharBox};

    fn box_at(bottom: f32, h: f32) -> CharBox {
        CharBox::glyph(0, 0.0, bottom, 1.0, bottom + h)
    }

    fn text(tokens: &[(char, CharBox)]) -> String {
        expand_ligatures(tokens)
            .into_iter()
            .map(|(c, _)| c)
            .collect()
    }

    #[test]
    fn private_use_ligatures_expand_to_letters() {
        assert_eq!(expand_ligature('\u{E001}'), "fi");
        assert_eq!(expand_ligature('\u{E002}'), "fi");
        assert_eq!(expand_ligature('\u{E00C}'), "fi");
        assert_eq!(expand_ligature('\u{E00D}'), "fl");
        assert_eq!(expand_ligature('\u{FB01}'), "fi");
        assert_eq!(expand_ligature('\u{FB03}'), "ffi");
        assert_eq!(expand_ligature('a'), "");
    }

    #[test]
    fn ligatures_only_expand_when_text_sized() {
        // pg5-7handbook.pdf: "first" uses U+E00C at 10.03pt, the same codepoint
        // is the fraction's parenthesis at 26.09pt beside 6.9-10.9pt glyphs.
        let glyph = box_at(0.0, 10.03);
        let space = box_at(0.0, 0.0);
        let word = [
            ('e', glyph),
            (' ', space),
            ('\u{E00C}', glyph),
            ('r', glyph),
        ];
        assert_eq!(text(&word), "e fir");
        let paren = [('=', box_at(0.0, 10.88)), ('\u{E00C}', box_at(0.0, 26.09))];
        assert_eq!(text(&paren), "=");
    }

    #[test]
    #[ignore = "manual: check the fixture PDFs read the way they look"]
    fn fixtures_extract_subscripts_and_ligatures() {
        let pdfium = super::pdfium().unwrap();
        let (math, _) =
            super::open(pdfium, std::path::Path::new("pg57- mst374-handbook.pdf")).unwrap();
        assert!(math.text.contains("x sub i"), "{}", math.text);
        assert!(math.text.contains("y bar sub i"), "{}", math.text);
        // Saying "bar" lights the rule over the letter, not the letter again.
        let at = math.text.find("y bar sub i").unwrap();
        let letter = math.chars.iter().find(|(a, _, _)| *a == at).unwrap().2;
        let rule = math.chars.iter().find(|(a, _, _)| *a == at + 2).unwrap().2;
        assert!(rule.bottom > letter.top, "rule {rule:?} letter {letter:?}");
        assert!(rule.left >= letter.left && rule.right <= letter.right);
        // Words with short x-height letters on the same baseline stay words.
        assert!(math.text.contains("layer"), "{}", math.text);
        assert!(math.text.contains("Deep"), "{}", math.text);
        let (prose, _) = super::open(pdfium, std::path::Path::new("pg5-7handbook.pdf")).unwrap();
        assert!(prose.text.contains("first"), "{}", prose.text);
        assert!(prose.text.contains("definitions"), "{}", prose.text);
        // The bar of z̄ is a drawn rule, not a glyph: four conjugates plus the
        // sentence that names the notation out loud.
        assert_eq!(prose.text.matches("z bar").count(), 5, "{}", prose.text);
        assert!(prose.text.contains("infinity"), "{}", prose.text);
        // Ligature glyphs expand into words, and short x-height letters in a
        // prose word never read as subscripts.
        assert!(prose.text.contains("floor"), "{}", prose.text);
        assert!(!prose.text.contains(" sub "), "{}", prose.text);
        // The whole handbook: subscripts spoken, prose words untouched.
        let (long, _) = super::open(pdfium, std::path::Path::new("mst374-handbook.pdf")).unwrap();
        assert!(long.text.contains("x sub r"), "{}", long.text);
        assert!(long.text.contains("function"), "{}", long.text);
        assert!(long.text.contains("number"), "{}", long.text);
    }

    #[test]
    #[ignore = "manual: benchmark extraction cost on the 1-page PDF"]
    fn bench_math_extraction() {
        let pdfium = super::pdfium().unwrap();
        let path = std::path::Path::new("pg57- mst374-handbook.pdf");
        let n = 50;
        let started = std::time::Instant::now();
        for _ in 0..n {
            let _ = super::open(pdfium, path).unwrap();
        }
        eprintln!(
            "math-aware extraction: {:?}/page ({} iterations)",
            started.elapsed() / n,
            n
        );
    }
}
