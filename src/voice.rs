use crate::phonemes::Phonemizer;
use crate::text::{normalized, word_spans, WordSpan};
use anyhow::{anyhow, Context, Result};
use sherpa_onnx::{
    AlignmentInterval, ForcedAligner, ForcedAlignerConfig, GenerationConfig, OfflineTts,
    OfflineTtsConfig, OfflineTtsKokoroModelConfig,
};
use std::path::{Path, PathBuf};

pub struct Book {
    pub sentences: Vec<TimedSentence>,
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub duration: f32,
}

#[derive(Clone, Debug)]
pub struct TimedSentence {
    pub text: String,
    pub words: Vec<TimedWord>,
    pub start: f32,
    pub start_byte: usize,
}

#[derive(Clone, Debug)]
pub struct TimedWord {
    pub start_byte: usize,
    pub end_byte: usize,
    pub start: f32,
    pub end: f32,
}

pub fn model_dir() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share")
        });
    base.join("readalong/models")
}

fn require(dir: &Path, relative: &str) -> Result<PathBuf> {
    let path = dir.join(relative);
    if !path.is_file() {
        return Err(anyhow!(
            "Missing model file {}. Run scripts/setup-models.sh first.",
            path.display()
        ));
    }
    Ok(path)
}

pub fn prepare(
    sentences: &[(String, usize)],
    mut progress: impl FnMut(usize, usize),
) -> Result<Book> {
    let dir = model_dir();
    let kokoro = dir.join("kokoro-multi-lang-v1_1");
    let fa = dir.join("english-mfa-v3.1.0");
    let phonemizer = Phonemizer::load(&kokoro, &fa)?;

    let mut oov = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (text, _) in sentences {
        for (word, _) in phonemizer.spoken_words(text) {
            if seen.insert(word.clone()) && !phonemizer.knows_mfa(&word) {
                oov.push(word);
            }
        }
    }
    let lexicon = fa.join("lexicon-readalong.txt");
    phonemizer.augment_mfa_lexicon(&fa.join("lexicon.txt"), &lexicon, &oov)?;

    let tts_config = OfflineTtsConfig {
        model: sherpa_onnx::OfflineTtsModelConfig {
            kokoro: OfflineTtsKokoroModelConfig {
                model: Some(
                    require(&kokoro, "model.onnx")?
                        .to_string_lossy()
                        .into_owned(),
                ),
                voices: Some(
                    require(&kokoro, "voices.bin")?
                        .to_string_lossy()
                        .into_owned(),
                ),
                tokens: Some(
                    require(&kokoro, "tokens.txt")?
                        .to_string_lossy()
                        .into_owned(),
                ),
                lexicon: Some(
                    require(&kokoro, "lexicon-us-en.txt")?
                        .to_string_lossy()
                        .into_owned(),
                ),
                ..Default::default()
            },
            num_threads: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let tts = OfflineTts::create(&tts_config).context("Could not create Kokoro TTS")?;

    let mut fa_config = ForcedAlignerConfig::default();
    fa_config.model_dir = Some(fa.to_string_lossy().into_owned());
    fa_config.lexicon = Some(lexicon.to_string_lossy().into_owned());
    let aligner = ForcedAligner::create(&fa_config).context("Could not create forced aligner")?;

    let mut book = Book {
        sentences: Vec::new(),
        samples: Vec::new(),
        sample_rate: tts.sample_rate() as u32,
        duration: 0.0,
    };

    for (i, (text, start_byte)) in sentences.iter().enumerate() {
        let generation = GenerationConfig {
            sid: 0,
            phoneme_codepoints: Some(vec![phonemizer.phonemes(text)]),
            ..Default::default()
        };
        let audio = tts
            .generate_with_config(text, &generation, None::<fn(&[f32], f32) -> bool>)
            .with_context(|| format!("Kokoro failed on sentence {i}"))?;
        let rate = audio.sample_rate();
        let duration = audio.samples().len() as f32 / rate as f32;

        let spoken = phonemizer.spoken_words(text);
        let align_text = spoken
            .iter()
            .map(|(word, _)| word.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let stream = aligner.create_stream();
        stream.accept_waveform(rate, audio.samples());
        let intervals = aligner
            .compute(&stream, &align_text)
            .with_context(|| format!("Forced alignment failed on sentence {i}"))?
            .tiers
            .into_iter()
            .find(|tier| tier.name == "words")
            .map(|tier| tier.intervals)
            .unwrap_or_default();

        let words = align_words(&word_spans(text), &spoken, &intervals, duration);
        let start = book.duration;
        book.duration += duration;
        book.sentences.push(TimedSentence {
            text: text.clone(),
            words,
            start,
            start_byte: *start_byte,
        });
        book.samples.extend_from_slice(audio.samples());
        progress(i + 1, sentences.len());
    }

    Ok(book)
}

fn align_words(
    spans: &[WordSpan],
    spoken: &[(String, usize)],
    intervals: &[AlignmentInterval],
    duration: f32,
) -> Vec<TimedWord> {
    let mut words: Vec<TimedWord> = spans
        .iter()
        .map(|s| TimedWord {
            start_byte: s.start,
            end_byte: s.end,
            start: -1.0,
            end: -1.0,
        })
        .collect();
    if words.is_empty() {
        return words;
    }

    let mut times: Vec<Option<(f32, f32)>> = vec![None; words.len()];
    let mut cursor = 0;
    for interval in intervals {
        if interval.text.is_empty() || interval.end <= interval.start {
            continue;
        }
        let label = normalized(&interval.text);
        if label.is_empty() {
            continue;
        }
        let matches = |i: &usize| normalized(&spoken[*i].0) == label;
        let found = (cursor..spoken.len())
            .take(8)
            .find(matches)
            .or_else(|| (0..spoken.len()).find(matches));
        let Some(index) = found else { continue };
        let word_index = spoken[index].1;
        if let Some(time) = times.get_mut(word_index) {
            match time {
                Some((_, end)) => *end = interval.end,
                None => *time = Some((interval.start, interval.end)),
            }
        }
        cursor = index + 1;
    }

    let mut i = 0;
    while i < words.len() {
        if times[i].is_some() {
            i += 1;
            continue;
        }
        let start = i;
        while i < words.len() && times[i].is_none() {
            i += 1;
        }
        let from = start
            .checked_sub(1)
            .and_then(|j| times[j])
            .map(|(_, end)| end)
            .unwrap_or(0.0);
        let to = times
            .get(i)
            .copied()
            .flatten()
            .map(|(start, _)| start)
            .unwrap_or(duration);
        fill(&mut words[start..i], from, to);
    }
    for (word, time) in words.iter_mut().zip(times) {
        if let Some((start, end)) = time {
            word.start = start;
            word.end = end;
        }
    }
    words
}

fn fill(words: &mut [TimedWord], from: f32, to: f32) {
    if words.is_empty() {
        return;
    }
    let step = (to - from).max(0.0) / words.len() as f32;
    for (i, word) in words.iter_mut().enumerate() {
        word.start = from + i as f32 * step;
        word.end = from + (i + 1) as f32 * step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iv(start: f32, end: f32, text: &str) -> AlignmentInterval {
        AlignmentInterval {
            start,
            end,
            text: text.to_string(),
        }
    }

    #[test]
    fn uses_forced_alignment_boundaries() {
        let text = "Hello world again";
        let spoken = [
            ("hello".to_string(), 0),
            ("world".to_string(), 1),
            ("again".to_string(), 2),
        ];
        let words = align_words(
            &word_spans(text),
            &spoken,
            &[
                iv(0.1, 0.4, "Hello"),
                iv(0.5, 0.9, "world"),
                iv(1.0, 1.4, "again"),
            ],
            1.5,
        );
        assert_eq!((words[0].start, words[0].end), (0.1, 0.4));
        assert_eq!((words[1].start, words[1].end), (0.5, 0.9));
        assert_eq!((words[2].start, words[2].end), (1.0, 1.4));
    }

    #[test]
    fn fills_out_of_vocabulary_gaps() {
        let text = "Hello xzy world";
        let spoken = [
            ("hello".to_string(), 0),
            ("xzy".to_string(), 1),
            ("world".to_string(), 2),
        ];
        let words = align_words(
            &word_spans(text),
            &spoken,
            &[iv(0.0, 0.3, "Hello"), iv(0.7, 1.0, "world")],
            1.2,
        );
        assert_eq!((words[1].start, words[1].end), (0.3, 0.7));
        assert_eq!((words[2].start, words[2].end), (0.7, 1.0));
    }

    #[test]
    fn groups_spoken_words_under_one_display_word() {
        let text = "MST374 OK";
        let spoken = [
            ("m".to_string(), 0),
            ("s".to_string(), 0),
            ("t".to_string(), 0),
            ("ok".to_string(), 1),
        ];
        let words = align_words(
            &word_spans(text),
            &spoken,
            &[
                iv(0.1, 0.2, "m"),
                iv(0.2, 0.3, "s"),
                iv(0.3, 0.9, "t"),
                iv(1.0, 1.2, "ok"),
            ],
            1.5,
        );
        assert_eq!((words[0].start, words[0].end), (0.1, 0.9));
        assert_eq!((words[1].start, words[1].end), (1.0, 1.2));
    }
}
