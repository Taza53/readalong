use crate::phonemes::{Phonemizer, Scheme};
use crate::text::{normalized, word_spans, WordSpan};
use anyhow::{anyhow, ensure, Context, Result};
use rubberband::{Options, Stretcher};
use sherpa_onnx::{
    AlignmentInterval, ForcedAligner, ForcedAlignerConfig, GenerationConfig, OfflineTts,
    OfflineTtsConfig, OfflineTtsKokoroModelConfig,
};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::fs::{self, File};
use std::hash::{Hash, Hasher};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub const CHUNK_SIZE: usize = 150;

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

    fn synthesize_batch(&mut self, sentences: &[(String, Vec<i32>)]) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Sherpa(_) => {
                let mut out = Vec::with_capacity(sentences.len());
                for (text, phonemes) in sentences {
                    out.push(self.synthesize(text, phonemes.clone())?.0);
                }
                Ok(out)
            }
            Self::WebGpu(tts) => {
                let phonemes: Vec<Vec<i32>> = sentences.iter().map(|(_, p)| p.clone()).collect();
                tts.synthesize_batch(&phonemes)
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
    // The phoneme stream must match the model built below: WebGPU and
    // Kokoro-FastAPI run the v1.0 model, the CPU fallback the multi-lang one.
    let scheme = if fastapi_enabled() || crate::webgpu_tts::enabled() {
        Scheme::KokoroV1_0
    } else {
        Scheme::MultiLang
    };
    let mut phonemizer = Phonemizer::load(&dir, &fa, scheme)?;

    let mut overrides = Vec::new();
    let mut seen = HashSet::new();
    for (text, _) in sentences {
        for (word, _) in phonemizer.spoken_words(text) {
            if seen.insert(word.clone())
                && (!phonemizer.knows_kokoro(&word) || Phonemizer::is_letter_word(&word))
            {
                overrides.push(word);
            }
        }
    }
    let lexicon = fa.join("lexicon-readalong.txt");
    phonemizer.augment_mfa_lexicon(&fa.join("lexicon.txt"), &lexicon, &overrides)?;

    let tts = if fastapi_enabled() {
        None
    } else if crate::webgpu_tts::enabled() {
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

/// Groups consecutive sentences into decode calls of roughly `target` tokens,
/// folding a short remainder into the previous call when it still fits.
fn decode_groups(counts: &[usize], target: usize) -> Vec<Vec<usize>> {
    let mut groups = Vec::new();
    let mut current = Vec::new();
    let mut total = 0;
    for (i, &count) in counts.iter().enumerate() {
        current.push(i);
        total += count;
        if total >= target {
            groups.push(std::mem::take(&mut current));
            total = 0;
        }
    }
    if !current.is_empty() {
        let last = groups.len();
        let fits = groups.last().is_some_and(|previous| {
            previous.iter().map(|&i| counts[i]).sum::<usize>() + total <= 200
        });
        if total < target / 2 && fits {
            groups[last - 1].extend(current);
        } else {
            groups.push(current);
        }
    }
    groups
}

#[allow(clippy::too_many_arguments)]
fn synthesize_chunk(
    sentences: &[(String, usize)],
    first_done: usize,
    total: usize,
    base_duration: f32,
    phonemizer: &mut Phonemizer,
    mut tts: Option<&mut Tts>,
    aligner: &ForcedAligner,
    tts_time: &mut std::time::Duration,
    phon_time: &mut std::time::Duration,
    align_time: &mut std::time::Duration,
    tail_time: &mut std::time::Duration,
    emit: &mut impl FnMut(PrepareEvent),
) -> Result<Book> {
    let mut chunk = Book {
        sentences: Vec::new(),
        samples: Vec::new(),
        sample_rate: tts.as_deref().map_or(24_000, Tts::sample_rate),
        duration: 0.0,
        cached: false,
    };

    // Phonemizing is CPU work (espeak-ng calls), so it is timed apart from the
    // model work: it is the part that can overlap with the GPU decoder.
    let phon_started = std::time::Instant::now();
    let items: Vec<(String, Vec<i32>)> = if tts.is_some() {
        sentences
            .iter()
            .map(|(text, _)| (text.clone(), phonemizer.phonemes(text)))
            .collect()
    } else {
        Vec::new()
    };
    *phon_time += phon_started.elapsed();
    let rate = tts.as_deref().map_or(24_000, Tts::sample_rate);

    // WebGPU decode calls producing ~120-150 tokens are ~2x cheaper per audio
    // second than one call per sentence. Group consecutive sentences until they
    // fill that window; CPU and FastAPI keep one call per sentence.
    let target = if matches!(tts.as_deref(), Some(Tts::WebGpu(_))) {
        130
    } else {
        1
    };
    let counts: Vec<usize> = items.iter().map(|(_, phonemes)| phonemes.len()).collect();
    let groups = decode_groups(&counts, target);
    let merged: Vec<(String, Vec<i32>)> = groups
        .iter()
        .map(|group| {
            let text = if group.len() == 1 {
                sentences[group[0]].0.clone()
            } else {
                group
                    .iter()
                    .map(|&i| sentences[i].0.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let mut phonemes = Vec::new();
            for (n, &i) in group.iter().enumerate() {
                if n > 0 {
                    phonemes.push(' ' as i32);
                }
                if let Some((_, stream)) = items.get(i) {
                    phonemes.extend_from_slice(stream);
                }
            }
            (text, phonemes)
        })
        .collect();

    // One batch per chunk keeps the four CPU encoders ahead of the WebGPU
    // decoder. Calling synthesize_batch per group would leave it with a single
    // item, so encoding and decoding would run one at a time.
    let synth_started = std::time::Instant::now();
    let synthesized: Vec<Vec<f32>> = if let Some(tts) = tts.as_deref_mut() {
        tts.synthesize_batch(&merged)
            .with_context(|| format!("Kokoro failed in chunk starting at {}", first_done))?
    } else {
        merged
            .iter()
            .enumerate()
            .map(|(n, (text, _))| {
                synthesize_fastapi(text).with_context(|| {
                    format!("FastAPI failed on sentence {}", first_done + groups[n][0])
                })
            })
            .collect::<Result<Vec<_>>>()?
    };
    *tts_time += synth_started.elapsed();

    for (g, (group, mut samples)) in groups.iter().zip(synthesized).enumerate() {
        let duration = samples.len() as f32 / rate as f32;

        let align_started = std::time::Instant::now();
        let mut spans = Vec::new();
        let mut spoken = Vec::new();
        let mut counts = Vec::new();
        for &i in group {
            let text = &sentences[i].0;
            let offset = spans.len();
            spoken.extend(
                phonemizer
                    .spoken_words(text)
                    .into_iter()
                    .map(|(word, index)| (word, index + offset)),
            );
            let sentence_spans = word_spans(text);
            counts.push(sentence_spans.len());
            spans.extend(sentence_spans);
        }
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
                let snippet: String = merged[g].0.chars().take(60).collect();
                eprintln!(
                    "Forced alignment failed in chunk at {} ({snippet}); using even word timing",
                    first_done + group[0]
                );
                Vec::new()
            }
        };
        *align_time += align_started.elapsed();
        let tail_started = std::time::Instant::now();

        let words = align_words(&spans, &spoken, &intervals, duration);
        let group_start = chunk.duration;
        let mut cursor = 0;
        for (n, &i) in group.iter().enumerate() {
            let (text, start_byte) = &sentences[i];
            let mut sentence_words = words[cursor..cursor + counts[n]].to_vec();
            cursor += counts[n];
            // A merged stream has no silent gap between sentences: start each
            // sentence at its first aligned word and make that word relative.
            let offset = if group.len() > 1 {
                sentence_words
                    .first()
                    .map_or(0.0, |word| word.start.max(0.0))
            } else {
                0.0
            };
            for word in &mut sentence_words {
                word.start -= offset;
                word.end -= offset;
            }
            chunk.sentences.push(TimedSentence {
                text: text.clone(),
                words: sentence_words,
                start: base_duration + group_start + offset,
                start_byte: *start_byte,
            });
            emit(PrepareEvent::Progress {
                done: first_done + i + 1,
                total,
            });
        }
        chunk.duration += duration;
        chunk.samples.append(&mut samples);
        *tail_time += tail_started.elapsed();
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
    let mut phon_time = std::time::Duration::ZERO;
    let mut align_time = std::time::Duration::ZERO;
    let mut tail_time = std::time::Duration::ZERO;
    let mut saves = Vec::new();
    let mut done = 0;

    for chunk_sentences in sentences.chunks(CHUNK_SIZE) {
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
            res.tts.as_mut(),
            &res.aligner,
            &mut tts_time,
            &mut phon_time,
            &mut align_time,
            &mut tail_time,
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

    let save_started = std::time::Instant::now();
    for save in saves {
        let _ = save.join();
    }
    let save_wait = save_started.elapsed();
    eprintln!(
        "prepared {} sentences in {:?} (tts {:?}, phonemize {:?}, align {:?}, book {:?}, cache wait {:?})",
        total,
        started.elapsed(),
        tts_time,
        phon_time,
        align_time,
        tail_time,
        save_wait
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
    // Grouped WebGPU calls move word timings, so old audio cannot be reused.
    if crate::webgpu_tts::enabled() {
        "grouped-v1".hash(&mut hasher);
    }
    pdf_id(pdf).hash(&mut hasher);
    // Audio differs per backend, so never reuse one backend's cache for another.
    if fastapi_enabled() {
        "kokoro-fastapi-af_heart".hash(&mut hasher);
    } else if crate::webgpu_tts::enabled() {
        crate::webgpu_tts::identity().hash(&mut hasher);
    } else {
        // "-ws2": this stream separates words with the space token and spells
        // ɚ as əɹ, so caches from before both changes must not be reused.
        "kokoro-multi-lang-v1_1-ws2".hash(&mut hasher);
    }
    // "-letters": the aligner lexicon now names letters the way the voice does
    // ("why" for y), which moves where every letter name is timed.
    "english-mfa-v3.1.0-letters".hash(&mut hasher);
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

fn remove_speed_variants(dir: &Path, key: u64) {
    let prefix = format!("{key:016x}-");
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if entry.file_name().to_string_lossy().starts_with(&prefix)
            && entry.path().extension().is_some_and(|ext| ext == "wav")
        {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn load_cached(pdf: &Path, sentences: &[(String, usize)]) -> Option<Book> {
    load_cached_from(&cache_dir_for(pdf), pdf, sentences)
}

fn load_cached_from(dir: &Path, pdf: &Path, sentences: &[(String, usize)]) -> Option<Book> {
    let key = cache_key(pdf, sentences);
    let (wav, timings) = cache_files(dir, key);
    let (samples, sample_rate) = read_wav(&wav).ok()?;
    let metadata = fs::read_to_string(timings).ok()?;
    let (sentences, duration) = parse_timings(&metadata, sentences, &samples, sample_rate)?;
    // Older builds saved a WAV per speed; they are no longer used.
    remove_speed_variants(dir, key);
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
    let mut file = BufWriter::new(File::create(timings)?);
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
    file.flush()?;
    Ok(())
}

/// Rubber Band changes tempo without changing pitch. Rodio's speed adapter
/// cannot do that, so non-1x audio is stretched in memory on a worker thread.
pub fn stretched_audio(samples: &[f32], sample_rate: u32, speed: f32) -> Result<Vec<f32>> {
    ensure!(speed.is_finite() && speed > 0.0, "Invalid playback speed");
    if (speed - 1.0).abs() < 0.01 || samples.is_empty() {
        return Ok(samples.to_vec());
    }

    // The default R2/offline preset matches `rubberband -T<speed>`; -T is
    // tempo, so the stretcher takes its inverse as the time ratio.
    let mut stretcher = Stretcher::new(sample_rate, 1, Options::default(), 1.0 / speed as f64, 1.0);
    const BLOCK: usize = 65_536;
    let blocks: Vec<&[f32]> = samples.chunks(BLOCK).collect();
    let last = blocks.len() - 1;
    for (i, block) in blocks.iter().enumerate() {
        stretcher.study(&[*block], i == last);
    }

    let mut out = Vec::with_capacity((samples.len() as f64 / speed as f64) as usize);
    let mut buf = vec![0.0f32; BLOCK];
    for (i, block) in blocks.iter().enumerate() {
        stretcher.process(&[*block], i == last);
        loop {
            match stretcher.available() {
                Some(frames) if frames > 0 => {
                    let take = (frames as usize).min(buf.len());
                    let got = stretcher.retrieve(&mut [&mut buf[..take]]) as usize;
                    out.extend_from_slice(&buf[..got]);
                    if got == 0 {
                        break;
                    }
                }
                _ => break,
            }
        }
    }
    Ok(out)
}

pub fn clear_cache(pdf: &Path) -> Result<()> {
    clear_cache_in(&cache_dir(), pdf)
}

#[derive(Clone, Debug, Default)]
pub struct CacheInfo {
    pub dir: PathBuf,
    pub bytes: u64,
    pub added: Option<std::time::SystemTime>,
}

pub fn cache_info(pdf: &Path) -> CacheInfo {
    cache_info_in(&cache_dir(), pdf)
}

fn cache_info_in(root: &Path, pdf: &Path) -> CacheInfo {
    let dir = root.join(format!("{:016x}", hash_str(&pdf_id(pdf))));
    let mut info = CacheInfo {
        dir,
        ..Default::default()
    };
    let Ok(entries) = fs::read_dir(&info.dir) else {
        return info;
    };
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_file() {
            continue;
        }
        info.bytes += meta.len();
        if entry.path().extension().is_some_and(|ext| ext == "wav") {
            let modified = meta.modified().ok();
            if modified > info.added {
                info.added = modified;
            }
        }
    }
    info
}

pub fn save_timing(pdf: &Path, timing: crate::webgpu_tts::Timing) -> Result<()> {
    save_timing_in(&cache_dir(), pdf, timing)
}

fn save_timing_in(root: &Path, pdf: &Path, timing: crate::webgpu_tts::Timing) -> Result<()> {
    let dir = root.join(format!("{:016x}", hash_str(&pdf_id(pdf))));
    fs::create_dir_all(&dir)?;
    let json = serde_json::json!({
        "encode_ns": timing.encode_ns,
        "decode_ns": timing.decode_ns,
        "last_encode_ns": timing.last_encode_ns,
        "last_decode_ns": timing.last_decode_ns,
        "encode_calls": timing.encode_calls,
        "decode_calls": timing.decode_calls,
        "audio_seconds": timing.audio_seconds,
    });
    fs::write(dir.join("latest.stats"), json.to_string())?;
    Ok(())
}

pub fn load_timing(pdf: &Path) -> Option<crate::webgpu_tts::Timing> {
    load_timing_in(&cache_dir(), pdf)
}

fn load_timing_in(root: &Path, pdf: &Path) -> Option<crate::webgpu_tts::Timing> {
    let dir = root.join(format!("{:016x}", hash_str(&pdf_id(pdf))));
    let text = fs::read_to_string(dir.join("latest.stats")).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    Some(crate::webgpu_tts::Timing {
        encode_ns: value.get("encode_ns")?.as_u64()?,
        decode_ns: value.get("decode_ns")?.as_u64()?,
        last_encode_ns: value.get("last_encode_ns")?.as_u64()?,
        last_decode_ns: value.get("last_decode_ns")?.as_u64()?,
        encode_calls: value.get("encode_calls")?.as_u64()?,
        decode_calls: value.get("decode_calls")?.as_u64()?,
        audio_seconds: value.get("audio_seconds")?.as_f64()?,
    })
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
    let mut file = BufWriter::new(File::create(path)?);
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
    file.flush()?;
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

    fn temp_root(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "readalong-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn decode_groups_pair_short_sentences_and_keep_long_ones_separate() {
        assert_eq!(
            decode_groups(&[60, 60, 60, 60], 130),
            vec![vec![0, 1, 2], vec![3]]
        );
        assert_eq!(decode_groups(&[80, 80, 30], 130), vec![vec![0, 1, 2]]);
        assert_eq!(decode_groups(&[200, 30], 130), vec![vec![0], vec![1]]);
        assert_eq!(
            decode_groups(&[60, 60, 60], 1),
            vec![vec![0], vec![1], vec![2]]
        );
    }

    #[test]
    fn cache_info_sums_files_and_uses_newest_wav() {
        let root = temp_root("cache-info");
        let pdf = Path::new("/tmp/book.pdf");
        let dir = root.join(format!("{:016x}", hash_str(&pdf_id(pdf))));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.wav"), [0u8; 100]).unwrap();
        fs::write(dir.join("a.timings"), [0u8; 20]).unwrap();
        let now = std::time::SystemTime::now();
        let newer = dir.join("b.wav");
        fs::write(&newer, [0u8; 50]).unwrap();
        let old = dir.join("old.wav");
        fs::write(&old, [0u8; 10]).unwrap();
        // Explicit mtimes keep this deterministic even on coarse filesystems.
        fs::File::options()
            .write(true)
            .open(&newer)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(now))
            .unwrap();
        fs::File::options()
            .write(true)
            .open(&old)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(now - Duration::from_secs(120)))
            .unwrap();

        let info = cache_info_in(&root, pdf);
        assert_eq!(info.dir, dir);
        assert_eq!(info.bytes, 180);
        assert!(info
            .added
            .is_some_and(|t| t >= now - Duration::from_secs(1)));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn timing_stats_round_trip() {
        let root = temp_root("timing-stats");
        let pdf = Path::new("/tmp/book.pdf");
        assert!(load_timing_in(&root, pdf).is_none());
        let timing = crate::webgpu_tts::Timing {
            encode_ns: 12,
            decode_ns: 34,
            last_encode_ns: 5,
            last_decode_ns: 6,
            encode_calls: 2,
            decode_calls: 1,
            audio_seconds: 1.5,
        };
        save_timing_in(&root, pdf, timing).unwrap();
        let loaded = load_timing_in(&root, pdf).unwrap();
        assert_eq!(loaded.encode_ns, 12);
        assert_eq!(loaded.decode_ns, 34);
        assert_eq!(loaded.encode_calls, 2);
        assert_eq!(loaded.decode_calls, 1);
        assert_eq!(loaded.audio_seconds, 1.5);
        fs::remove_dir_all(root).unwrap();
    }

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
    fn cached_load_removes_old_speed_variants() {
        let root = temp_root("speed-variants");
        let key = 0x0123;
        let (wav, _) = cache_files(&root, key);
        let variant = root.join(format!("{key:016x}-1.50.wav"));
        fs::write(&wav, [0u8; 16]).unwrap();
        fs::write(&variant, [0u8; 16]).unwrap();
        remove_speed_variants(&root, key);
        assert!(wav.exists());
        assert!(!variant.exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn speed_one_returns_source_samples() {
        let samples = vec![0.0, 0.5, -0.5];
        let out = stretched_audio(&samples, 24_000, 1.0).unwrap();
        assert_eq!(out, samples);
    }

    #[test]
    fn rubberband_shortens_audio_at_double_speed() {
        let rate = 24_000;
        let samples: Vec<f32> = (0..rate)
            .map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / rate as f32).sin() * 0.2)
            .collect();
        let out = stretched_audio(&samples, rate, 2.0).unwrap();
        assert!(out.len() > 10_000 && out.len() < 14_000, "{}", out.len());
    }
}
