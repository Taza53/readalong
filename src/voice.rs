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
}

#[derive(Clone, Debug)]
pub struct TimedWord {
    pub text: String,
    pub start_byte: usize,
    pub end_byte: usize,
    pub start: f32,
    pub end: f32,
}

pub fn model_dir() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share"));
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

pub fn prepare(sentences: &[String], mut progress: impl FnMut(usize, usize)) -> Result<Book> {
    let dir = model_dir();
    let kokoro = dir.join("kokoro-en-v0_19");
    let fa = dir.join("english-mfa-v3.1.0");

    let tts_config = OfflineTtsConfig {
        model: sherpa_onnx::OfflineTtsModelConfig {
            kokoro: OfflineTtsKokoroModelConfig {
                model: Some(require(&kokoro, "model.onnx")?.to_string_lossy().into_owned()),
                voices: Some(require(&kokoro, "voices.bin")?.to_string_lossy().into_owned()),
                tokens: Some(require(&kokoro, "tokens.txt")?.to_string_lossy().into_owned()),
                lexicon: Some(require(&dir, "lexicon-en-us.txt")?.to_string_lossy().into_owned()),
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
    fa_config.lexicon = Some(require(&fa, "lexicon.txt")?.to_string_lossy().into_owned());
    let aligner = ForcedAligner::create(&fa_config).context("Could not create forced aligner")?;

    let generation = GenerationConfig {
        sid: 0,
        ..Default::default()
    };

    let mut book = Book {
        sentences: Vec::new(),
        samples: Vec::new(),
        sample_rate: tts.sample_rate() as u32,
        duration: 0.0,
    };

    for (i, text) in sentences.iter().enumerate() {
        let audio = tts
            .generate_with_config(text, &generation, None::<fn(&[f32], f32) -> bool>)
            .with_context(|| format!("Kokoro failed on sentence {i}"))?;
        let rate = audio.sample_rate();
        let duration = audio.samples().len() as f32 / rate as f32;

        let stream = aligner.create_stream();
        stream.accept_waveform(rate, audio.samples());
        let intervals = aligner
            .compute(&stream, text)
            .with_context(|| format!("Forced alignment failed on sentence {i}"))?
            .tiers
            .into_iter()
            .find(|tier| tier.name == "words")
            .map(|tier| tier.intervals)
            .unwrap_or_default();

        let words = align_words(&word_spans(text), &intervals, duration);
        let start = book.duration;
        book.duration += duration;
        book.sentences.push(TimedSentence {
            text: text.clone(),
            words,
            start,
        });
        book.samples.extend_from_slice(audio.samples());
        progress(i + 1, sentences.len());
    }

    Ok(book)
}

fn align_words(spans: &[WordSpan], intervals: &[AlignmentInterval], duration: f32) -> Vec<TimedWord> {
    let mut words: Vec<TimedWord> = spans
        .iter()
        .map(|s| TimedWord {
            text: s.text.clone(),
            start_byte: s.start,
            end_byte: s.end,
            start: -1.0,
            end: -1.0,
        })
        .collect();
    if words.is_empty() {
        return words;
    }

    let mut cursor = 0;
    let mut previous_end = 0.0;
    for interval in intervals {
        if interval.text.is_empty() || interval.end <= interval.start {
            continue;
        }
        let label = normalized(&interval.text);
        if label.is_empty() {
            continue;
        }
        let found = (cursor..words.len())
            .take(8)
            .find(|&i| normalized(&words[i].text) == label);
        let Some(index) = found else { continue };
        fill(&mut words[cursor..index], previous_end, interval.start);
        words[index].start = interval.start;
        words[index].end = interval.end;
        previous_end = interval.end;
        cursor = index + 1;
        if cursor == words.len() {
            break;
        }
    }
    fill(&mut words[cursor..], previous_end, duration);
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
        let spans = word_spans(text);
        let words = align_words(
            &spans,
            &[iv(0.1, 0.4, "Hello"), iv(0.5, 0.9, "world"), iv(1.0, 1.4, "again")],
            1.5,
        );
        assert_eq!((words[0].start, words[0].end), (0.1, 0.4));
        assert_eq!((words[1].start, words[1].end), (0.5, 0.9));
        assert_eq!((words[2].start, words[2].end), (1.0, 1.4));
    }

    #[test]
    fn fills_out_of_vocabulary_gaps() {
        let text = "Hello xzy world";
        let spans = word_spans(text);
        let words = align_words(
            &spans,
            &[iv(0.0, 0.3, "Hello"), iv(0.7, 1.0, "world")],
            1.2,
        );
        assert_eq!((words[1].start, words[1].end), (0.3, 0.7));
        assert_eq!((words[2].start, words[2].end), (0.7, 1.0));
    }
}
