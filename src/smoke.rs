use super::*;
use crate::voice::{Book, TimedSentence, TimedWord};
use pdf::PageLayout;
use std::path::Path;
use std::time::Duration;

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
        let unprimed: Vec<f32> = StretchSource::new(tone(4, rate), rate, speed, 0, false).collect();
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
