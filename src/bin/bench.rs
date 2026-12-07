#![allow(dead_code)]

#[path = "../phonemes.rs"]
mod phonemes;
#[path = "../text.rs"]
mod text;
#[path = "../voice.rs"]
mod voice;
#[path = "../webgpu_tts.rs"]
mod webgpu_tts;

use std::path::Path;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let corpus = std::fs::read_to_string("benches/corpus.txt")?;
    let mut sentences = Vec::new();
    let mut offset = 0usize;
    for line in corpus
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        sentences.push((line.to_string(), offset));
        offset += line.len() + 1;
    }

    let backend = if std::env::var("READALONG_TTS").ok().as_deref() == Some("cpu") {
        "cpu"
    } else {
        "webgpu"
    };
    let started = Instant::now();
    // prepare() keeps no audio: it hands each group over as an event.
    let mut samples: Vec<f32> = Vec::new();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let mut book = voice::prepare(Path::new("bench-corpus"), &sentences, &cancel, |event| {
        if let voice::PrepareEvent::Chunk { book, .. } = event {
            samples.extend_from_slice(&book.samples);
        }
    })?;
    let wall = started.elapsed().as_secs_f64();
    book.samples = samples;
    if book.samples.is_empty() {
        anyhow::bail!("no audio was produced; is benches/corpus.txt empty?");
    }

    let mut nan = 0usize;
    let mut inf = 0usize;
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    for &sample in &book.samples {
        if sample.is_nan() {
            nan += 1;
        } else if sample.is_infinite() {
            inf += 1;
        } else {
            min = min.min(sample);
            max = max.max(sample);
        }
    }
    let rms = (book
        .samples
        .iter()
        .filter(|sample| sample.is_finite())
        .map(|sample| (*sample as f64) * (*sample as f64))
        .sum::<f64>()
        / book.samples.len() as f64)
        .sqrt();

    println!(
        "{backend},{},{:.3},{},{},{nan},{inf},{min:.4},{max:.4},{rms:.4},{wall:.3}",
        book.sentences.len(),
        book.duration,
        book.samples.len(),
        book.sample_rate
    );
    Ok(())
}
