use crate::phonemes::Phonemizer;
use crate::text::{normalized, word_spans, WordSpan};
use anyhow::{anyhow, ensure, Context, Result};
use sherpa_onnx::{
    AlignmentInterval, ForcedAligner, ForcedAlignerConfig, GenerationConfig, OfflineTts,
    OfflineTtsConfig, OfflineTtsKokoroModelConfig,
};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub const CHUNK_SIZE: usize = 150;
const FIRST_CHUNK: usize = 20;

#[derive(Clone)]
pub struct Book {
    pub sentences: Vec<TimedSentence>,
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub duration: f32,
    pub cached: bool,
}

pub enum PrepareEvent {
    Progress {
        done: usize,
        total: usize,
    },
    Chunk {
        book: Book,
        done: usize,
        total: usize,
    },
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

pub fn data_dir() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share")
        });
    base.join("readalong")
}

pub fn model_dir() -> PathBuf {
    data_dir().join("models")
}

fn cache_dir() -> PathBuf {
    data_dir().join("cache")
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

fn json_quote(value: &str) -> String {
    let mut out = String::from("\"");
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn fastapi_enabled() -> bool {
    std::env::var("READALONG_TTS").ok().as_deref() == Some("fastapi")
}

fn fastapi_url() -> String {
    std::env::var("READALONG_FASTAPI_URL").unwrap_or_else(|_| "http://127.0.0.1:8880".to_string())
}

fn synthesize_fastapi(text: &str) -> Result<Vec<f32>> {
    let url = fastapi_url();
    let body = format!(
        "{{\"model\":\"kokoro\",\"voice\":\"af_heart\",\"response_format\":\"pcm\",\"stream\":false,\"normalization_options\":{{\"normalize\":false}},\"input\":{}}}",
        json_quote(text)
    );
    let response = ureq::post(&format!("{url}/v1/audio/speech"))
        .set("Content-Type", "application/json")
        .send_string(&body)
        .with_context(|| {
            format!("Kokoro-FastAPI unreachable at {url}; start scripts/start-fastapi.sh")
        })?;
    let mut bytes = Vec::new();
    response
        .into_reader()
        .read_to_end(&mut bytes)
        .context("Could not read PCM audio from Kokoro-FastAPI")?;
    ensure!(bytes.len() % 2 == 0, "PCM audio has an odd byte count");
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0)
        .collect())
}

fn fastapi_healthy(url: &str) -> bool {
    ureq::get(&format!("{url}/health"))
        .timeout(Duration::from_millis(500))
        .call()
        .is_ok()
}

fn fastapi_script() -> PathBuf {
    std::env::var_os("READALONG_FASTAPI_SCRIPT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/start-fastapi.sh")
        })
}

fn fastapi_port(url: &str) -> Option<String> {
    let authority = url.split("://").nth(1)?.split('/').next()?;
    let (_, port) = authority.rsplit_once(':')?;
    (!port.is_empty() && port.bytes().all(|b| b.is_ascii_digit())).then(|| port.to_string())
}

fn wait_for_fastapi(url: &str, child: &mut Child, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    loop {
        if fastapi_healthy(url) {
            return Ok(());
        }
        if let Some(status) = child.try_wait()? {
            return Err(anyhow!(
                "Kokoro-FastAPI launcher exited before becoming healthy: {status}"
            ));
        }
        if Instant::now() >= deadline {
            return Err(anyhow!(
                "Kokoro-FastAPI did not become healthy within {:?}",
                timeout
            ));
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn ensure_fastapi() -> Result<()> {
    if !fastapi_enabled() {
        return Ok(());
    }
    let url = fastapi_url();
    if fastapi_healthy(&url) {
        return Ok(());
    }

    let pidfile = data_dir().join("fastapi.pid");
    if let Ok(pid) = fs::read_to_string(&pidfile) {
        let pid = pid.trim();
        let cmdline = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
        if is_fastapi_pid(pid, &cmdline) {
            let deadline = Instant::now() + Duration::from_secs(60);
            while Instant::now() < deadline {
                if fastapi_healthy(&url) {
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            return Err(anyhow!(
                "Kokoro-FastAPI launcher is running but {url} is not healthy"
            ));
        }
        let _ = fs::remove_file(&pidfile);
    }

    let script = fastapi_script();
    ensure!(
        script.is_file(),
        "Kokoro-FastAPI launcher not found at {}; set READALONG_FASTAPI_SCRIPT",
        script.display()
    );
    let mut command = Command::new("bash");
    command
        .arg(&script)
        .stdin(Stdio::null())
        .stdout(Stdio::null());
    if let Some(port) = fastapi_port(&url) {
        command.env("PORT", port);
    }
    eprintln!("Starting Kokoro-FastAPI at {url}");
    let mut child = command
        .spawn()
        .context("Could not start Kokoro-FastAPI launcher")?;
    if let Err(e) = wait_for_fastapi(&url, &mut child, Duration::from_secs(60)) {
        let _ = child.kill();
        return Err(e);
    }
    Ok(())
}

pub fn stop_fastapi() {
    if !fastapi_enabled() {
        return;
    }
    let pidfile = data_dir().join("fastapi.pid");
    let Ok(pid) = fs::read_to_string(&pidfile) else {
        return;
    };
    let pid = pid.trim();
    let cmdline = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    if !is_fastapi_pid(pid, &cmdline) {
        let _ = fs::remove_file(&pidfile);
        return;
    }
    let _ = Command::new("kill").arg("-TERM").arg(pid).status();
    let _ = fs::remove_file(&pidfile);
}

fn is_fastapi_pid(pid: &str, cmdline: &[u8]) -> bool {
    if pid.is_empty() || !pid.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let cmdline = String::from_utf8_lossy(cmdline).replace('\0', " ");
    cmdline.contains("start-fastapi.sh") || cmdline.contains("uvicorn api.src.main:app")
}

enum Tts {
    Sherpa(OfflineTts),
    WebGpu(Box<crate::webgpu_tts::Kokoro>),
}

impl Tts {
    fn sample_rate(&self) -> u32 {
        match self {
            Self::Sherpa(tts) => tts.sample_rate() as u32,
            Self::WebGpu(tts) => tts.sample_rate(),
        }
    }

    fn synthesize(&mut self, text: &str, phonemes: Vec<i32>) -> Result<(Vec<f32>, u32)> {
        match self {
            Self::Sherpa(tts) => {
                let generation = GenerationConfig {
                    sid: 0,
                    phoneme_codepoints: Some(vec![phonemes]),
                    ..Default::default()
                };
                let audio = tts
                    .generate_with_config(text, &generation, None::<fn(&[f32], f32) -> bool>)
                    .ok_or_else(|| anyhow!("Kokoro produced no audio"))?;
                Ok((audio.samples().to_vec(), audio.sample_rate() as u32))
            }
            Self::WebGpu(tts) => Ok((tts.synthesize(&phonemes)?, tts.sample_rate())),
        }
    }

    fn synthesize_batch(
        &mut self,
        sentences: &[(String, Vec<i32>)],
        mut emit: impl FnMut(usize, Vec<f32>),
    ) -> Result<()> {
        match self {
            Self::Sherpa(_) => {
                for (i, (text, phonemes)) in sentences.iter().enumerate() {
                    emit(i, self.synthesize(text, phonemes.clone())?.0);
                }
                Ok(())
            }
            Self::WebGpu(tts) => {
                let phonemes: Vec<Vec<i32>> = sentences.iter().map(|(_, p)| p.clone()).collect();
                tts.synthesize_batch(&phonemes, emit)
            }
        }
    }
}

struct Resources {
    phonemizer: Phonemizer,
    tts: Option<Tts>,
    aligner: ForcedAligner,
}

fn create_resources(sentences: &[(String, usize)]) -> Result<Resources> {
    let dir = model_dir();
    let kokoro = dir.join("kokoro-multi-lang-v1_1");
    let fa = dir.join("english-mfa-v3.1.0");
    let mut phonemizer = Phonemizer::load(&kokoro, &fa)?;

    let mut overrides = Vec::new();
    let mut seen = HashSet::new();
    for (text, _) in sentences {
        for (word, _) in phonemizer.spoken_words(text) {
            if seen.insert(word.clone()) && !phonemizer.knows_kokoro(&word) {
                overrides.push(word);
            }
        }
    }
    let lexicon = fa.join("lexicon-readalong.txt");
    phonemizer.augment_mfa_lexicon(&fa.join("lexicon.txt"), &lexicon, &overrides)?;

    let tts_mode = std::env::var("READALONG_TTS").ok();
    let use_webgpu = tts_mode.as_deref() == Some("webgpu");
    let tts = if fastapi_enabled() {
        None
    } else if use_webgpu {
        let started = std::time::Instant::now();
        let tts = crate::webgpu_tts::Kokoro::load(&dir.join("kokoro-v1_0-onnx"))
            .context("Could not create Kokoro WebGPU TTS")?;
        eprintln!("tts create: {:?}", started.elapsed());
        Some(Tts::WebGpu(Box::new(tts)))
    } else {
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
                num_threads: std::thread::available_parallelism()
                    .map_or(1, |n| n.get().min(i32::MAX as usize) as i32),
                provider: Some("cpu".to_string()),
                ..Default::default()
            },
            ..Default::default()
        };
        let tts_create = std::time::Instant::now();
        let tts = OfflineTts::create(&tts_config).context("Could not create Kokoro TTS")?;
        eprintln!("tts create: {:?}", tts_create.elapsed());
        Some(Tts::Sherpa(tts))
    };

    let fa_config = ForcedAlignerConfig {
        model_dir: Some(fa.to_string_lossy().into_owned()),
        lexicon: Some(lexicon.to_string_lossy().into_owned()),
        ..Default::default()
    };
    let aligner = ForcedAligner::create(&fa_config).context("Could not create forced aligner")?;
    Ok(Resources {
        phonemizer,
        tts,
        aligner,
    })
}

fn append_chunk(book: &mut Book, chunk: Book) {
    if book.samples.is_empty() {
        book.sample_rate = chunk.sample_rate;
    }
    book.duration += chunk.duration;
    book.sentences.extend(chunk.sentences);
    book.samples.extend_from_slice(&chunk.samples);
    book.cached &= chunk.cached;
}

#[allow(clippy::too_many_arguments)]
fn synthesize_chunk(
    sentences: &[(String, usize)],
    first_done: usize,
    total: usize,
    base_duration: f32,
    phonemizer: &mut Phonemizer,
    tts: &mut Option<Tts>,
    aligner: &ForcedAligner,
    tts_time: &mut std::time::Duration,
    align_time: &mut std::time::Duration,
    emit: &mut impl FnMut(PrepareEvent),
) -> Result<Book> {
    let sample_rate = tts.as_ref().map_or(24_000, Tts::sample_rate);
    let mut chunk = Book {
        sentences: Vec::new(),
        samples: Vec::new(),
        sample_rate,
        duration: 0.0,
        cached: false,
    };

    // Synthesis runs on its own thread so forced alignment of sentence N overlaps
    // with synthesis of sentence N+1.
    let owned = tts.take();
    let items: Vec<(String, Vec<i32>)> = if owned.is_some() {
        sentences
            .iter()
            .map(|(text, _)| (text.clone(), phonemizer.phonemes(text)))
            .collect()
    } else {
        Vec::new()
    };
    let (samples_tx, samples_rx) = std::sync::mpsc::channel::<Result<(usize, Vec<f32>)>>();
    let batch_started = std::time::Instant::now();
    let worker = owned.map(|mut tts| {
        std::thread::spawn(move || {
            let result = tts.synthesize_batch(&items, |i, samples| {
                let _ = samples_tx.send(Ok((i, samples)));
            });
            if let Err(error) = result {
                let _ = samples_tx.send(Err(error));
            }
            tts
        })
    });

    let mut failure = None;
    for (i, (text, start_byte)) in sentences.iter().enumerate() {
        let sentence_started = std::time::Instant::now();
        let samples = if worker.is_some() {
            match samples_rx.recv() {
                Ok(Ok((_, samples))) => samples,
                Ok(Err(error)) => {
                    failure = Some(
                        error.context(format!("Kokoro failed in chunk starting at {}", first_done)),
                    );
                    break;
                }
                Err(error) => {
                    failure = Some(anyhow!(error).context("Kokoro synthesis thread stopped"));
                    break;
                }
            }
        } else {
            match synthesize_fastapi(text)
                .with_context(|| format!("FastAPI failed on sentence {}", first_done + i))
            {
                Ok(samples) => {
                    *tts_time += sentence_started.elapsed();
                    samples
                }
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            }
        };
        let rate = if worker.is_some() {
            sample_rate
        } else {
            24_000
        };
        let align_started = std::time::Instant::now();
        let duration = samples.len() as f32 / rate as f32;

        let spoken = phonemizer.spoken_words(text);
        let align_text = spoken
            .iter()
            .map(|(word, _)| word.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let stream = aligner.create_stream();
        stream.accept_waveform(rate as i32, &samples);
        let intervals = match aligner.compute(&stream, &align_text) {
            Some(result) => result
                .tiers
                .into_iter()
                .find(|tier| tier.name == "words")
                .map(|tier| tier.intervals)
                .unwrap_or_default(),
            None => {
                let snippet: String = text.chars().take(60).collect();
                eprintln!(
                    "Forced alignment failed on sentence {} ({snippet}); using even word timing",
                    first_done + i
                );
                Vec::new()
            }
        };
        *align_time += align_started.elapsed();

        let words = align_words(&word_spans(text), &spoken, &intervals, duration);
        let start = base_duration + chunk.duration;
        chunk.duration += duration;
        chunk.sentences.push(TimedSentence {
            text: text.clone(),
            words,
            start,
            start_byte: *start_byte,
        });
        chunk.samples.extend_from_slice(&samples);
        emit(PrepareEvent::Progress {
            done: first_done + i + 1,
            total,
        });
    }
    if let Some(worker) = worker {
        *tts_time += batch_started.elapsed();
        *tts = Some(
            worker
                .join()
                .map_err(|_| anyhow!("Kokoro synthesis thread panicked"))?,
        );
    }
    if let Some(error) = failure {
        return Err(error);
    }
    Ok(chunk)
}

pub fn prepare(
    pdf: &Path,
    sentences: &[(String, usize)],
    mut emit: impl FnMut(PrepareEvent),
) -> Result<Book> {
    let started = std::time::Instant::now();
    let total = sentences.len();
    let mut book = Book {
        sentences: Vec::new(),
        samples: Vec::new(),
        sample_rate: 24_000,
        duration: 0.0,
        cached: true,
    };
    if total == 0 {
        return Ok(book);
    }

    let mut resources: Option<Resources> = None;
    let mut tts_time = std::time::Duration::ZERO;
    let mut align_time = std::time::Duration::ZERO;
    let mut saves = Vec::new();
    let mut done = 0;

    let mut offset = 0;
    while offset < total {
        // A short first chunk gets audio on screen quickly; later chunks are large
        // so long documents still get good cache reuse and throughput.
        let size = if offset == 0 { FIRST_CHUNK } else { CHUNK_SIZE }.min(total - offset);
        let chunk_sentences = &sentences[offset..offset + size];
        offset += size;
        if let Some(chunk) = load_cached(pdf, chunk_sentences) {
            done += chunk.sentences.len();
            emit(PrepareEvent::Progress { done, total });
            emit(PrepareEvent::Chunk {
                book: chunk.clone(),
                done,
                total,
            });
            append_chunk(&mut book, chunk);
            continue;
        }

        ensure_fastapi()?;
        if resources.is_none() {
            resources = Some(create_resources(sentences)?);
        }
        let res = resources.as_mut().unwrap();
        let chunk = synthesize_chunk(
            chunk_sentences,
            done,
            total,
            book.duration,
            &mut res.phonemizer,
            &mut res.tts,
            &res.aligner,
            &mut tts_time,
            &mut align_time,
            &mut emit,
        )?;
        done += chunk.sentences.len();
        emit(PrepareEvent::Chunk {
            book: chunk.clone(),
            done,
            total,
        });
        let save_pdf = pdf.to_path_buf();
        let save_sentences = chunk_sentences.to_vec();
        let save_chunk = chunk.clone();
        saves.push(std::thread::spawn(move || {
            if let Err(e) = save_cache(&save_pdf, &save_sentences, &save_chunk) {
                eprintln!("Audio cache was not saved: {e:#}");
            }
        }));
        append_chunk(&mut book, chunk);
    }

    for save in saves {
        let _ = save.join();
    }
    eprintln!(
        "prepared {} sentences in {:?} (tts {:?}, align {:?})",
        total,
        started.elapsed(),
        tts_time,
        align_time
    );
    Ok(book)
}

fn pdf_id(pdf: &Path) -> String {
    pdf.canonicalize()
        .unwrap_or_else(|_| pdf.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

fn hash_str(value: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn cache_dir_for(pdf: &Path) -> PathBuf {
    cache_dir().join(format!("{:016x}", hash_str(&pdf_id(pdf))))
}

fn cache_key(pdf: &Path, sentences: &[(String, usize)]) -> u64 {
    let mut hasher = DefaultHasher::new();
    "readalong-audio-cache-v3-chunked".hash(&mut hasher);
    pdf_id(pdf).hash(&mut hasher);
    // Audio differs per backend, so never reuse one backend's cache for another.
    if fastapi_enabled() {
        "kokoro-fastapi-af_heart".hash(&mut hasher);
    } else if crate::webgpu_tts::enabled() {
        crate::webgpu_tts::identity().hash(&mut hasher);
    } else {
        "kokoro-multi-lang-v1_1".hash(&mut hasher);
    }
    "english-mfa-v3.1.0".hash(&mut hasher);
    for (text, start) in sentences {
        start.hash(&mut hasher);
        text.hash(&mut hasher);
    }
    hasher.finish()
}

fn cache_files(dir: &Path, key: u64) -> (PathBuf, PathBuf) {
    (
        dir.join(format!("{key:016x}.wav")),
        dir.join(format!("{key:016x}.timings")),
    )
}

fn speed_file(dir: &Path, key: u64, speed: f32) -> PathBuf {
    dir.join(format!("{key:016x}-{speed:.2}.wav"))
}

fn load_cached(pdf: &Path, sentences: &[(String, usize)]) -> Option<Book> {
    load_cached_from(&cache_dir_for(pdf), pdf, sentences)
}

fn load_cached_from(dir: &Path, pdf: &Path, sentences: &[(String, usize)]) -> Option<Book> {
    let (wav, timings) = cache_files(dir, cache_key(pdf, sentences));
    let (samples, sample_rate) = read_wav(&wav).ok()?;
    let metadata = fs::read_to_string(timings).ok()?;
    let (sentences, duration) = parse_timings(&metadata, sentences, &samples, sample_rate)?;
    Some(Book {
        sentences,
        samples,
        sample_rate,
        duration,
        cached: true,
    })
}

fn save_cache(pdf: &Path, sentences: &[(String, usize)], book: &Book) -> Result<()> {
    save_cache_in(&cache_dir_for(pdf), pdf, sentences, book)
}

fn save_cache_in(dir: &Path, pdf: &Path, sentences: &[(String, usize)], book: &Book) -> Result<()> {
    fs::create_dir_all(dir)?;
    let (wav, timings) = cache_files(dir, cache_key(pdf, sentences));
    write_wav(&wav, &book.samples, book.sample_rate)?;
    let mut file = File::create(timings)?;
    writeln!(
        file,
        "2 {} {} {}",
        book.sample_rate,
        book.duration,
        book.sentences.len()
    )?;
    for sentence in &book.sentences {
        writeln!(
            file,
            "{} {} {}",
            sentence.start,
            sentence.start_byte,
            sentence.words.len()
        )?;
        for word in &sentence.words {
            writeln!(
                file,
                "{} {} {} {}",
                word.start_byte, word.end_byte, word.start, word.end
            )?;
        }
    }
    Ok(())
}

/// Rubber Band changes tempo without changing pitch. Rodio's speed adapter
/// cannot do that, so speed variants are time-stretched and cached per PDF.
pub fn stretched_audio(
    pdf: &Path,
    sentences: &[(String, usize)],
    samples: &[f32],
    sample_rate: u32,
    speed: f32,
) -> Result<Vec<f32>> {
    stretched_audio_in(
        &cache_dir_for(pdf),
        pdf,
        sentences,
        samples,
        sample_rate,
        speed,
    )
}

fn stretched_audio_in(
    dir: &Path,
    pdf: &Path,
    sentences: &[(String, usize)],
    samples: &[f32],
    sample_rate: u32,
    speed: f32,
) -> Result<Vec<f32>> {
    ensure!(speed.is_finite() && speed > 0.0, "Invalid playback speed");
    if (speed - 1.0).abs() < 0.01 {
        return Ok(samples.to_vec());
    }

    fs::create_dir_all(dir)?;
    let key = cache_key(pdf, sentences);
    let (wav, _) = cache_files(dir, key);
    if !wav.is_file() {
        write_wav(&wav, samples, sample_rate)?;
    }

    let out = speed_file(dir, key, speed);
    if !out.is_file() {
        let output = Command::new("rubberband")
            .arg(format!("-T{speed}"))
            .arg(&wav)
            .arg(&out)
            .output()
            .context("rubberband is required for pitch-preserving speed")?;
        ensure!(
            output.status.success(),
            "rubberband failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let (stretched, rate) = read_wav(&out)?;
    ensure!(
        rate == sample_rate,
        "rubberband changed the sample rate from {sample_rate} to {rate}"
    );
    Ok(stretched)
}

pub fn clear_cache(pdf: &Path) -> Result<()> {
    clear_cache_in(&cache_dir(), pdf)
}

fn clear_cache_in(root: &Path, pdf: &Path) -> Result<()> {
    let dir = root.join(format!("{:016x}", hash_str(&pdf_id(pdf))));
    if dir.is_dir() {
        fs::remove_dir_all(dir)?;
    }
    Ok(())
}

fn write_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let data_size: u32 = (samples.len() * 2).try_into()?;
    let mut file = File::create(path)?;
    file.write_all(b"RIFF")?;
    file.write_all(&(36 + data_size).to_le_bytes())?;
    file.write_all(b"WAVEfmt ")?;
    file.write_all(&16u32.to_le_bytes())?;
    file.write_all(&1u16.to_le_bytes())?;
    file.write_all(&1u16.to_le_bytes())?;
    file.write_all(&sample_rate.to_le_bytes())?;
    file.write_all(&(sample_rate * 2).to_le_bytes())?;
    file.write_all(&2u16.to_le_bytes())?;
    file.write_all(&16u16.to_le_bytes())?;
    file.write_all(b"data")?;
    file.write_all(&data_size.to_le_bytes())?;
    for &sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
        file.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn read_wav(path: &Path) -> Result<(Vec<f32>, u32)> {
    let bytes = fs::read(path)?;
    ensure!(
        bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE",
        "not a WAV file"
    );
    let mut pos = 12;
    let mut sample_rate = None;
    let mut pcm = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into()?) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            break;
        }
        if id == b"fmt " {
            ensure!(size >= 8, "WAV fmt chunk is too short");
            sample_rate = Some(u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into()?));
        } else if id == b"data" {
            pcm = Some(&bytes[pos..pos + size]);
        }
        pos += size + size % 2;
    }
    let sample_rate = sample_rate.context("WAV has no sample rate")?;
    let pcm = pcm.context("WAV has no data chunk")?;
    let samples = pcm
        .chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0)
        .collect();
    Ok((samples, sample_rate))
}

fn parse_timings(
    metadata: &str,
    sentences: &[(String, usize)],
    samples: &[f32],
    sample_rate: u32,
) -> Option<(Vec<TimedSentence>, f32)> {
    let mut lines = metadata.lines();
    let header: Vec<&str> = lines.next()?.split_whitespace().collect();
    if header.first() != Some(&"2") || header.len() != 4 {
        return None;
    }
    if header[1].parse::<u32>().ok()? != sample_rate
        || header[3].parse::<usize>().ok()? != sentences.len()
    {
        return None;
    }
    let duration = header[2].parse::<f32>().ok()?;
    if samples.is_empty() || !duration.is_finite() || duration <= 0.0 {
        return None;
    }

    let mut out = Vec::with_capacity(sentences.len());
    for (text, start_byte) in sentences {
        let fields: Vec<&str> = lines.next()?.split_whitespace().collect();
        if fields.len() != 3 || fields[1].parse::<usize>().ok()? != *start_byte {
            return None;
        }
        let start = fields[0].parse::<f32>().ok()?;
        let word_count = fields[2].parse::<usize>().ok()?;
        let mut words = Vec::with_capacity(word_count);
        for _ in 0..word_count {
            let fields: Vec<&str> = lines.next()?.split_whitespace().collect();
            if fields.len() != 4 {
                return None;
            }
            words.push(TimedWord {
                start_byte: fields[0].parse().ok()?,
                end_byte: fields[1].parse().ok()?,
                start: fields[2].parse().ok()?,
                end: fields[3].parse().ok()?,
            });
        }
        out.push(TimedSentence {
            text: text.clone(),
            words,
            start,
            start_byte: *start_byte,
        });
    }
    Some((out, duration))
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
    fn only_stops_the_readalong_fastapi_launcher() {
        let launcher = b"/bin/bash\0scripts/start-fastapi.sh\0";
        let uvicorn = b"python\0-m\0uvicorn\0api.src.main:app\0";
        assert!(is_fastapi_pid("1234", launcher));
        assert!(is_fastapi_pid("1234", uvicorn));
        assert!(!is_fastapi_pid("1234", b"python\0-m\0http.server\0"));
        assert!(!is_fastapi_pid("12x4", launcher));
        assert!(!is_fastapi_pid("", launcher));
    }

    #[test]
    fn reads_fastapi_port_from_url() {
        assert_eq!(fastapi_port("http://127.0.0.1:8880"), Some("8880".into()));
        assert_eq!(fastapi_port("http://127.0.0.1:9000/"), Some("9000".into()));
        assert_eq!(fastapi_port("http://127.0.0.1"), None);
    }

    #[test]
    fn fills_all_words_when_alignment_fails() {
        let text = "Hello world again";
        let spoken = [
            ("hello".to_string(), 0),
            ("world".to_string(), 1),
            ("again".to_string(), 2),
        ];
        let words = align_words(&word_spans(text), &spoken, &[], 1.5);
        assert_eq!(words.len(), 3);
        assert_eq!((words[0].start, words[0].end), (0.0, 0.5));
        assert_eq!((words[2].start, words[2].end), (1.0, 1.5));
        assert!(words.iter().all(|word| word.end > word.start));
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

    #[test]
    fn round_trips_audio_cache() {
        let pdf = Path::new("book.pdf");
        let sentences = [("Hello world".into(), 0usize), ("Again.".into(), 12)];
        let book = Book {
            sentences: vec![TimedSentence {
                text: "Hello world".into(),
                words: vec![
                    TimedWord {
                        start_byte: 0,
                        end_byte: 5,
                        start: 0.1,
                        end: 0.4,
                    },
                    TimedWord {
                        start_byte: 6,
                        end_byte: 11,
                        start: 0.5,
                        end: 0.9,
                    },
                ],
                start: 0.0,
                start_byte: 0,
            }],
            samples: vec![0.0, 0.5, -0.5, 1.0],
            sample_rate: 24_000,
            duration: 1.2,
            cached: false,
        };
        let dir = std::env::temp_dir().join(format!(
            "readalong-cache-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        save_cache_in(&dir, pdf, &sentences[..1], &book).unwrap();

        let loaded = load_cached_from(&dir, pdf, &sentences[..1]).unwrap();
        assert!(loaded.cached);
        assert_eq!(loaded.sample_rate, 24_000);
        assert_eq!(loaded.samples.len(), book.samples.len());
        assert_eq!(loaded.sentences[0].text, "Hello world");
        assert_eq!(
            (
                loaded.sentences[0].words[0].start,
                loaded.sentences[0].words[1].end
            ),
            (0.1, 0.9)
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn caches_chunks_with_absolute_starts() {
        let pdf = Path::new("book.pdf");
        let first_sentences = [("First.".into(), 0usize)];
        let second_sentences = [("Second.".into(), 7usize)];
        let word = |start_byte: usize, end_byte: usize, start: f32, end: f32| TimedWord {
            start_byte,
            end_byte,
            start,
            end,
        };
        let first = Book {
            sentences: vec![TimedSentence {
                text: "First.".into(),
                words: vec![word(0, 5, 0.0, 0.5)],
                start: 0.0,
                start_byte: 0,
            }],
            samples: vec![0.0],
            sample_rate: 24_000,
            duration: 0.5,
            cached: false,
        };
        let second = Book {
            sentences: vec![TimedSentence {
                text: "Second.".into(),
                words: vec![word(7, 13, 0.5, 1.0)],
                start: 0.5,
                start_byte: 7,
            }],
            samples: vec![0.5],
            sample_rate: 24_000,
            duration: 0.5,
            cached: false,
        };
        let dir = std::env::temp_dir().join(format!(
            "readalong-chunk-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        save_cache_in(&dir, pdf, &first_sentences, &first).unwrap();
        save_cache_in(&dir, pdf, &second_sentences, &second).unwrap();

        let mut combined = Book {
            sentences: Vec::new(),
            samples: Vec::new(),
            sample_rate: 24_000,
            duration: 0.0,
            cached: true,
        };
        append_chunk(
            &mut combined,
            load_cached_from(&dir, pdf, &first_sentences).unwrap(),
        );
        append_chunk(
            &mut combined,
            load_cached_from(&dir, pdf, &second_sentences).unwrap(),
        );
        assert_eq!(combined.sentences.len(), 2);
        assert_eq!(combined.sentences[1].start, 0.5);
        assert_eq!(combined.duration, 1.0);
        assert_eq!(combined.samples.len(), 2);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn clear_cache_removes_one_pdf_directory() {
        let root = std::env::temp_dir().join(format!(
            "readalong-clear-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let first = root.join(format!("{:016x}", hash_str(&pdf_id(Path::new("one.pdf")))));
        let second = root.join(format!("{:016x}", hash_str(&pdf_id(Path::new("two.pdf")))));
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();

        clear_cache_in(&root, Path::new("one.pdf")).unwrap();
        assert!(!first.exists());
        assert!(second.exists());
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn speed_one_returns_source_samples() {
        let samples = vec![0.0, 0.5, -0.5];
        let out = stretched_audio(
            Path::new("book.pdf"),
            &[("Hello".into(), 0)],
            &samples,
            24_000,
            1.0,
        )
        .unwrap();
        assert_eq!(out, samples);
    }

    #[test]
    #[ignore = "manual: needs rubberband"]
    fn rubberband_shortens_audio_at_double_speed() {
        let dir = std::env::temp_dir().join(format!(
            "readalong-stretch-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let rate = 24_000;
        let samples: Vec<f32> = (0..rate)
            .map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / rate as f32).sin() * 0.2)
            .collect();
        let out = stretched_audio_in(
            &dir,
            Path::new("book.pdf"),
            &[("Hello".into(), 0)],
            &samples,
            rate,
            2.0,
        )
        .unwrap();
        assert!(out.len() > 10_000 && out.len() < 14_000, "{}", out.len());
        fs::remove_dir_all(&dir).unwrap();
    }
}
