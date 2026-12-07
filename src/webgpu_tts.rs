use anyhow::{anyhow, Context, Result};
use ort::{
    ep,
    session::{builder::GraphOptimizationLevel, Session},
    value::TensorRef,
};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

pub const SAMPLE_RATE: u32 = 24_000;
const VOICE: &str = "af_heart";
const FILTER_HZ: f32 = 6_000.0;
/// Phonemes per decoder call. Kokoro accepts 510, but on a 6 GB card 510 OOMs
/// every time and 256 OOMs on long lines; 224 peaks at ~2.7 GB with the UI
/// open and ran clean every time. Chunks are cut at spaces.
const MAX_TOKENS: usize = 224;
const ENC_FEATURES: &str = "/encoder/MatMul_1_output_0";
const ENC_RESHAPE: &str = "/encoder/Reshape_output_0";
const ENC_RESHAPE_1: &str = "/encoder/Reshape_1_output_0";
const ENCODERS: usize = 4;

/// ORT intra-op threads for a session that runs on the CPU.
fn cpu_threads() -> usize {
    std::thread::available_parallelism().map_or(12, |n| n.get())
}

/// Physical cores, so the CPU encoders do not oversubscribe SMT siblings.
fn physical_cores() -> usize {
    let logical = cpu_threads();
    let mut siblings = std::collections::HashSet::new();
    for cpu in 0..logical {
        if let Ok(list) = std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        )) {
            siblings.insert(list.trim().to_owned());
        }
    }
    if siblings.is_empty() {
        logical
    } else {
        siblings.len().min(logical).max(1)
    }
}

/// Benchmark override, unset in normal use: `READALONG_TIMING=1` prints how much
/// of synthesis was the CPU encoder, the WebGPU decoder and the low-pass filter.
fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| value == "1")
}

/// Benchmark-only overrides: `READALONG_ENCODERS` sessions, each with
/// `READALONG_ENC_INTRA` ORT intra-op threads. Unset in normal use.
fn encoder_count() -> usize {
    std::env::var("READALONG_ENCODERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&count| count > 0)
        .unwrap_or(ENCODERS)
}

fn encoder_intra() -> usize {
    std::env::var("READALONG_ENC_INTRA")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&count| count > 0)
        .unwrap_or_else(|| cpu_threads().min(physical_cores()))
}

static ENCODE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DECODE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FILTER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ENCODE_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DECODE_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FILTER_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static AUDIO_SAMPLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_ENCODE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_DECODE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Copy, Default)]
pub struct Timing {
    pub encode_ns: u64,
    pub decode_ns: u64,
    pub last_encode_ns: u64,
    pub last_decode_ns: u64,
    pub encode_calls: u64,
    pub decode_calls: u64,
    pub audio_seconds: f64,
}

/// Process-wide synthesis counters, read by the UI while a book is loading.
pub fn timing() -> Timing {
    use std::sync::atomic::Ordering::Relaxed;
    Timing {
        encode_ns: ENCODE_NS.load(Relaxed),
        decode_ns: DECODE_NS.load(Relaxed),
        last_encode_ns: LAST_ENCODE_NS.load(Relaxed),
        last_decode_ns: LAST_DECODE_NS.load(Relaxed),
        encode_calls: ENCODE_CALLS.load(Relaxed),
        decode_calls: DECODE_CALLS.load(Relaxed),
        audio_seconds: AUDIO_SAMPLES.load(Relaxed) as f64 / SAMPLE_RATE as f64,
    }
}

impl Timing {
    /// Turn process-wide counters into the work done since a book started.
    pub fn since(&self, base: Self) -> Self {
        Self {
            encode_ns: self.encode_ns.saturating_sub(base.encode_ns),
            decode_ns: self.decode_ns.saturating_sub(base.decode_ns),
            last_encode_ns: self.last_encode_ns,
            last_decode_ns: self.last_decode_ns,
            encode_calls: self.encode_calls.saturating_sub(base.encode_calls),
            decode_calls: self.decode_calls.saturating_sub(base.decode_calls),
            audio_seconds: (self.audio_seconds - base.audio_seconds).max(0.0),
        }
    }
}

fn record(
    stage: &std::sync::atomic::AtomicU64,
    calls: &std::sync::atomic::AtomicU64,
    started: Instant,
) {
    stage.fetch_add(
        started.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// WebGPU is the default backend; `READALONG_TTS=cpu` opts out.
pub fn enabled() -> bool {
    matches!(
        std::env::var("READALONG_TTS").ok().as_deref(),
        None | Some("") | Some("webgpu")
    )
}

/// Identifies the audio model, not the execution provider: a GPU session that
/// falls back to CPU still runs the same decoder graph and produces the same audio.
pub fn identity() -> String {
    format!("webgpu-v1_0-a03c5b0c-v10lex-ws-lp6000x2-c{MAX_TOKENS}:{VOICE}")
}

fn load_vocab(path: &Path) -> Result<HashMap<char, i64>> {
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path)?).context("read tokenizer.json")?;
    let vocab = json["model"]["vocab"]
        .as_object()
        .context("tokenizer.json has no model.vocab")?;
    let mut map = HashMap::with_capacity(vocab.len());
    for (token, id) in vocab {
        let mut chars = token.chars();
        if let (Some(ch), None, Some(id)) = (chars.next(), chars.next(), id.as_i64()) {
            map.insert(ch, id);
        }
    }
    Ok(map)
}

/// The phonemizer uses the v1.1 token set, which has phonemes (e.g. '/') that
/// the v1.0 ONNX vocab does not. Drop those rather than failing a whole book.
fn map_tokens(vocab: &HashMap<char, i64>, phonemes: &[i32]) -> Vec<i64> {
    phonemes
        .iter()
        .filter_map(|codepoint| char::from_u32(*codepoint as u32))
        .filter_map(|ch| vocab.get(&ch).copied())
        .collect()
}

fn ort_env() -> Result<&'static ort::environment::Environment> {
    static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let env = ort::init().build()?;
    let _ = ENV.set(env);
    ENV.get()
        .ok_or_else(|| anyhow!("ORT environment was not initialized"))
}

pub(crate) fn create_session(
    env: &ort::environment::Environment,
    model: &Path,
    gpu: bool,
    intra: usize,
) -> Result<Session> {
    let mut builder = Session::builder(env)
        .map_err(|e| anyhow!(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!(e.to_string()))?
        .with_intra_threads(intra)
        .map_err(|e| anyhow!(e.to_string()))?;
    if gpu {
        builder = builder
            .with_execution_providers([ep::WebGPU::default().build()])
            .map_err(|e| anyhow!(e.to_string()))?;
    }
    builder
        .commit_from_file(model)
        .map_err(|e| anyhow!(e.to_string()))
}

/// Adds the boundary zeroes and picks the style row by the unwrapped token count.
pub(crate) fn plan(tokens: &[i64], voice_rows: usize) -> (Vec<i64>, usize) {
    let mut ids = Vec::with_capacity(tokens.len() + 2);
    ids.push(0);
    ids.extend_from_slice(tokens);
    ids.push(0);
    let style_index = tokens.len().min(voice_rows.saturating_sub(1));
    (ids, style_index)
}

pub(crate) fn split_tokens(tokens: &[i64]) -> Vec<&[i64]> {
    const SPACE: i64 = 16;
    let mut chunks = Vec::new();
    let mut rest = tokens;
    while rest.len() > MAX_TOKENS {
        let split = rest[..MAX_TOKENS]
            .iter()
            .rposition(|token| *token == SPACE)
            .map_or(MAX_TOKENS, |index| index + 1);
        chunks.push(&rest[..split]);
        rest = &rest[split..];
    }
    if !rest.is_empty() {
        chunks.push(rest);
    }
    chunks
}

fn low_pass(samples: &mut [f32], cutoff_hz: f32) {
    // Exact one-pole coefficient for this sample rate; the RC form sits ~2x below the
    // stated cutoff at 24 kHz.
    let alpha = 1.0 - (-2.0 * std::f32::consts::PI * cutoff_hz / SAMPLE_RATE as f32).exp();
    for _ in 0..2 {
        let mut prev = 0.0f32;
        for sample in samples.iter_mut() {
            prev += alpha * (*sample - prev);
            *sample = prev;
        }
    }
}

struct TensorData {
    shape: Vec<i64>,
    data: Vec<f32>,
}

struct Encoded {
    /// Token count of the request, for the `READALONG_TIMING=1` call log.
    tokens: usize,
    features: TensorData,
    reshape: TensorData,
    reshape_1: TensorData,
}

struct EncodeRequest {
    seq: usize,
    ids: Vec<i64>,
    style: Vec<f32>,
}

fn encode(encoder: &mut Session, request: &EncodeRequest) -> Result<Encoded> {
    let speed = [1.0f32];
    let mut outputs = encoder.run(ort::inputs![
        "input_ids" => TensorRef::from_array_view(([1usize, request.ids.len()], &request.ids[..]))?,
        "style" => TensorRef::from_array_view(([1usize, 256], &request.style[..]))?,
        "speed" => TensorRef::from_array_view(([1usize], &speed[..]))?,
    ])?;
    let mut take = |name: &str| -> Result<TensorData> {
        let value = outputs
            .remove(name)
            .with_context(|| format!("encoder output {name}"))?;
        let (shape, data) = value.try_extract_tensor::<f32>()?;
        Ok(TensorData {
            shape: shape.to_vec(),
            data: data.to_vec(),
        })
    };
    Ok(Encoded {
        tokens: request.ids.len(),
        features: take(ENC_FEATURES)?,
        reshape: take(ENC_RESHAPE)?,
        reshape_1: take(ENC_RESHAPE_1)?,
    })
}

fn decode(decoder: &mut Session, encoded: &Encoded, style: &[f32]) -> Result<Vec<f32>> {
    let outputs = decoder.run(ort::inputs![
        "style" => TensorRef::from_array_view(([1usize, 256], style))?,
        ENC_FEATURES => TensorRef::from_array_view((&encoded.features.shape[..], &encoded.features.data[..]))?,
        ENC_RESHAPE => TensorRef::from_array_view((&encoded.reshape.shape[..], &encoded.reshape.data[..]))?,
        ENC_RESHAPE_1 => TensorRef::from_array_view((&encoded.reshape_1.shape[..], &encoded.reshape_1.data[..]))?,
    ])?;
    let (_, samples) = outputs[0].try_extract_tensor::<f32>()?;
    anyhow::ensure!(
        samples.iter().all(|sample| sample.is_finite()),
        "model returned non-finite audio"
    );
    Ok(samples.to_vec())
}

/// Returns encoded features in request order, even when workers finish out of order.
fn take_encoded(
    results: &std::sync::mpsc::Receiver<(usize, Result<Encoded>)>,
    pending: &mut BTreeMap<usize, Result<Encoded>>,
    next: &mut usize,
) -> Result<Encoded> {
    loop {
        if let Some(result) = pending.remove(next) {
            *next += 1;
            return result;
        }
        let (seq, result) = results.recv().context("encoder threads stopped")?;
        pending.insert(seq, result);
    }
}

pub struct Kokoro {
    clock: Instant,
    decoder: Session,
    decoder_model: PathBuf,
    gpu: bool,
    vocab: HashMap<char, i64>,
    voice: Vec<f32>,
    requests: Vec<std::sync::mpsc::Sender<EncodeRequest>>,
    encoded: std::sync::mpsc::Receiver<(usize, Result<Encoded>)>,
    next_worker: usize,
}

impl Drop for Kokoro {
    fn drop(&mut self) {
        if !env_flag("READALONG_TIMING") {
            return;
        }
        use std::sync::atomic::Ordering::Relaxed;
        eprintln!(
            "timing: encode {} ms / {} calls, decode {} ms / {} calls, low-pass {} ms, {} s audio ({})",
            ENCODE_NS.load(Relaxed) as f64 / 1e6,
            ENCODE_CALLS.load(Relaxed),
            DECODE_NS.load(Relaxed) as f64 / 1e6,
            DECODE_CALLS.load(Relaxed),
            FILTER_NS.load(Relaxed) as f64 / 1e6,
            AUDIO_SAMPLES.load(Relaxed) as f64 / SAMPLE_RATE as f64,
            if self.gpu { "WebGPU" } else { "CPU" }
        );
    }
}

impl Kokoro {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let encoder_model = model_dir.join("onnx/enc.onnx");
        let decoder_model = model_dir.join("onnx/dec_webgpu.onnx");
        let vocab = load_vocab(&model_dir.join("tokenizer.json"))?;
        let bytes = std::fs::read(model_dir.join(format!("voices/{VOICE}.bin")))?;
        anyhow::ensure!(bytes.len() % (256 * 4) == 0, "bad voice file size");
        let voice: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();

        let started = Instant::now();
        let env = ort_env()?;
        // The encoders run on CPU; only the decoder goes through WebGPU. Several
        // encoder sessions let queries from consecutive sentences run in parallel.
        // Measured on 300 sentences: 4 sessions x 16 threads encodes 59.7 chunks/s
        // versus 55.6 at 32 threads each, and the decoder needs only 1-5 chunks/s,
        // so extra sessions buy nothing while adding ~110 MB and ~10 threads each.
        let logical = cpu_threads();
        let enc_intra = encoder_intra();
        let count = encoder_count();
        let mut encoders = Vec::with_capacity(count);
        for _ in 0..count {
            encoders.push(create_session(env, &encoder_model, false, enc_intra)?);
        }
        let (mut decoder, mut gpu) = match create_session(env, &decoder_model, true, logical) {
            Ok(session) => (session, true),
            Err(error) => {
                eprintln!("webgpu: GPU session failed ({error:#}); using the CPU provider");
                (create_session(env, &decoder_model, false, logical)?, false)
            }
        };
        let warm = encode(
            &mut encoders[0],
            &EncodeRequest {
                seq: 0,
                ids: vec![0, 43, 0],
                style: voice[..256].to_vec(),
            },
        )
        .and_then(|encoded| decode(&mut decoder, &encoded, &voice[..256]));
        if let Err(error) = warm {
            eprintln!("webgpu: GPU warmup failed ({error:#}); using the CPU provider");
            decoder = create_session(env, &decoder_model, false, logical)?;
            gpu = false;
        }

        // Each encoder owns a thread; their results are reordered by sequence
        // number before being handed to the decoder.
        let (results, incoming_results) = std::sync::mpsc::channel();
        let mut requests: Vec<std::sync::mpsc::Sender<EncodeRequest>> =
            Vec::with_capacity(ENCODERS);
        for mut encoder in encoders {
            let (request_tx, incoming) = std::sync::mpsc::channel();
            requests.push(request_tx);
            let results = results.clone();
            std::thread::spawn(move || {
                while let Ok(request) = incoming.recv() {
                    let seq = request.seq;
                    let started = Instant::now();
                    let result = encode(&mut encoder, &request);
                    if result.is_ok() {
                        record(&ENCODE_NS, &ENCODE_CALLS, started);
                        LAST_ENCODE_NS.store(
                            started.elapsed().as_nanos() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                    if results.send((seq, result)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(results);

        eprintln!(
            "webgpu: {} loaded in {:?} ({})",
            decoder_model.display(),
            started.elapsed(),
            if gpu { "WebGPU" } else { "CPU" }
        );
        Ok(Self {
            clock: started,
            decoder,
            decoder_model,
            gpu,
            vocab,
            voice,
            requests,
            encoded: incoming_results,
            next_worker: 0,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    fn request(&mut self, seq: usize, ids: &[i64], style_index: usize) -> Result<()> {
        let style = self.voice[style_index * 256..(style_index + 1) * 256].to_vec();
        let tx = &self.requests[self.next_worker % self.requests.len()];
        self.next_worker += 1;
        tx.send(EncodeRequest {
            seq,
            ids: ids.to_vec(),
            style,
        })
        .context("encoder thread stopped")
    }

    fn decode_encoded(&mut self, encoded: &Encoded, style_index: usize) -> Result<Vec<f32>> {
        let style = &self.voice[style_index * 256..(style_index + 1) * 256];
        let started = Instant::now();
        match decode(&mut self.decoder, encoded, style) {
            Ok(samples) => {
                use std::sync::atomic::Ordering::Relaxed;
                AUDIO_SAMPLES.fetch_add(samples.len() as u64, Relaxed);
                record(&DECODE_NS, &DECODE_CALLS, started);
                LAST_DECODE_NS.store(
                    started.elapsed().as_nanos() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                if env_flag("READALONG_TIMING") {
                    eprintln!(
                        "decode ms={:.3} tokens={} samples={} t={}",
                        started.elapsed().as_secs_f64() * 1e3,
                        encoded.tokens,
                        samples.len(),
                        self.clock.elapsed().as_millis()
                    );
                }
                Ok(samples)
            }
            Err(error) if self.gpu => {
                eprintln!("webgpu: GPU inference failed ({error:#}); using the CPU provider");
                self.decoder =
                    create_session(ort_env()?, &self.decoder_model, false, cpu_threads())?;
                self.gpu = false;
                decode(&mut self.decoder, encoded, style)
            }
            Err(error) => Err(error),
        }
    }

    pub fn synthesize(&mut self, phonemes: &[i32]) -> Result<Vec<f32>> {
        let tokens = map_tokens(&self.vocab, phonemes);
        let mut samples = Vec::new();
        let mut pending = BTreeMap::new();
        let mut next_seq = 0;
        for (issued, chunk) in split_tokens(&tokens).into_iter().enumerate() {
            let (ids, style_index) = plan(chunk, self.voice.len() / 256);
            self.request(issued, &ids, style_index)?;
            let encoded = take_encoded(&self.encoded, &mut pending, &mut next_seq)?;
            samples.extend(self.decode_encoded(&encoded, style_index)?);
        }
        let started = Instant::now();
        low_pass(&mut samples, FILTER_HZ);
        record(&FILTER_NS, &FILTER_CALLS, started);
        Ok(samples)
    }

    /// Synthesizes several sentences, keeping four CPU encodes ahead of the GPU
    /// decoder. Hands each sentence's finished audio to `on_ready` the moment it
    /// is decoded, so playback can start before the rest of the batch is done.
    pub fn synthesize_stream(
        &mut self,
        sentences: &[Vec<i32>],
        mut on_ready: impl FnMut(usize, &[f32]),
    ) -> Result<Vec<Vec<f32>>> {
        let mut items: Vec<(usize, Vec<i64>, usize)> = Vec::new();
        for (index, phonemes) in sentences.iter().enumerate() {
            let tokens = map_tokens(&self.vocab, phonemes);
            for chunk in split_tokens(&tokens) {
                let (ids, style_index) = plan(chunk, self.voice.len() / 256);
                items.push((index, ids, style_index));
            }
        }
        let mut out = vec![Vec::new(); sentences.len()];
        if items.is_empty() {
            return Ok(out);
        }
        // Last decode call per sentence: its audio is complete there.
        let mut last = vec![items.len(); sentences.len()];
        let mut fired = vec![false; sentences.len()];
        for (i, (sentence, _, _)) in items.iter().enumerate() {
            last[*sentence] = i;
        }
        let prefetch = encoder_count().min(items.len());
        let mut pending = BTreeMap::new();
        let mut next_seq = 0;
        for (i, item) in items.iter().take(prefetch).enumerate() {
            self.request(i, &item.1, item.2)?;
        }
        for (i, (sentence, _, style_index)) in items.iter().enumerate() {
            let encoded = take_encoded(&self.encoded, &mut pending, &mut next_seq)?;
            let samples = self.decode_encoded(&encoded, *style_index)?;
            out[*sentence].extend(samples);
            let next = i + prefetch;
            if next < items.len() {
                self.request(next, &items[next].1, items[next].2)?;
            }
            if i == last[*sentence] {
                let started = Instant::now();
                low_pass(&mut out[*sentence], FILTER_HZ);
                record(&FILTER_NS, &FILTER_CALLS, started);
                fired[*sentence] = true;
                on_ready(*sentence, &out[*sentence]);
            }
        }
        // Input that maps to no tokens decodes nothing: still report it, so every
        // sentence reaches the caller.
        for (index, samples) in out.iter().enumerate() {
            if !fired[index] {
                on_ready(index, samples);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        cpu_threads, low_pass, map_tokens, physical_cores, plan, split_tokens, MAX_TOKENS,
        SAMPLE_RATE,
    };

    /// Wall time of the WebGPU decoder for different token counts, three calls of
    /// each size to expose per-shape setup cost. Run with
    /// `READALONG_TIMING=1 cargo test --release --lib -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn decode_cost_by_token_count() {
        let dir = crate::voice::model_dir().join("kokoro-v1_0-onnx");
        let mut kokoro = super::Kokoro::load(&dir).unwrap_or_else(|error| panic!("{error:#}"));
        let sizes = std::env::var("READALONG_SIZES")
            .map(|list| {
                list.split(',')
                    .filter_map(|value| value.trim().parse::<usize>().ok())
                    .collect::<Vec<_>>()
            })
            .unwrap_or(vec![40, 70, 95, 110, 128, 150, 200, MAX_TOKENS]);
        let phoneme = std::env::var("READALONG_CHAR")
            .ok()
            .filter(|value| !value.is_empty())
            .map(|value| value.chars().next().unwrap() as i32)
            .unwrap_or(b'h' as i32);
        for tokens in sizes {
            for _ in 0..3 {
                let phonemes = vec![phoneme; tokens];
                let started = std::time::Instant::now();
                let out = kokoro.synthesize_stream(&[phonemes], |_, _| {}).unwrap();
                eprintln!(
                    "size {} -> {:?} for {} s audio",
                    tokens,
                    started.elapsed(),
                    out[0].len() as f64 / SAMPLE_RATE as f64
                );
            }
        }
    }

    /// What a padded decode call sounds like: real tokens followed by zero padding
    /// up to a longer style row. Prints where the audio ends so the trim rule can
    /// be checked (`READALONG_TIMING=1 cargo test --release --bin readalong
    /// decode_padding -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn decode_padding_leaves_trailing_silence() {
        let dir = crate::voice::model_dir().join("kokoro-v1_0-onnx");
        let mut kokoro = super::Kokoro::load(&dir).unwrap_or_else(|error| panic!("{error:#}"));
        let rows = kokoro.voice.len() / 256;
        let vowel = kokoro.vocab[&'a'];
        let fricative = kokoro.vocab[&'f'];
        for (real, target) in [(20, 20), (43, 43), (43, 90), (43, 130), (43, 170)] {
            let mut ids = vec![0];
            for i in 0..real {
                ids.push(if i % 2 == 0 { vowel } else { fricative });
            }
            if real % 2 == 0 {
                ids.push(vowel);
            }
            ids.push(0);
            ids.resize(target + 2, 0);
            let style = target.min(rows - 1);
            let mut pending = std::collections::BTreeMap::new();
            let mut next = 0;
            kokoro.request(0, &ids, style).unwrap();
            let encoded = super::take_encoded(&kokoro.encoded, &mut pending, &mut next).unwrap();
            let started = std::time::Instant::now();
            let samples = kokoro.decode_encoded(&encoded, style).unwrap();
            let loud = samples.iter().position(|s| s.abs() > 0.02);
            let last = samples.iter().rposition(|s| s.abs() > 0.02).unwrap_or(0);
            eprintln!(
                "real {} style {} -> {:?} for {:.2} s audio, first loud {:.2} s, last loud {:.2} s",
                real,
                style,
                started.elapsed(),
                samples.len() as f64 / SAMPLE_RATE as f64,
                loud.map_or(0.0, |i| i as f64 / SAMPLE_RATE as f64),
                last as f64 / SAMPLE_RATE as f64
            );
        }
    }

    /// What decoding groups of consecutive sentences in one call costs. Reads
    /// one sentence per line from $READALONG_CORPUS and prints ms per audio
    /// second for group sizes 1..4
    /// (`READALONG_TIMING=1 cargo test --release --bin readalong decode_grouping -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn decode_grouping() {
        let dir = crate::voice::model_dir().join("kokoro-v1_0-onnx");
        let mut kokoro = super::Kokoro::load(&dir).unwrap_or_else(|error| panic!("{error:#}"));
        let models = crate::voice::model_dir();
        let mut phonemizer = crate::phonemes::Phonemizer::load(
            &models,
            &models.join("english-mfa-v3.1.0"),
            crate::phonemes::Scheme::KokoroV1_0,
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        let corpus = std::env::var("READALONG_CORPUS").expect("READALONG_CORPUS");
        let text = std::fs::read_to_string(&corpus).expect("corpus");
        let streams: Vec<Vec<i32>> = text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| phonemizer.phonemes(line))
            .collect();
        let space = ' ' as i32;
        for group in [1usize, 2, 3, 4] {
            let mut ms = 0.0;
            let mut samples = 0usize;
            let mut calls = 0usize;
            let mut tokens = Vec::new();
            for chunk in streams.chunks(group) {
                let mut merged = Vec::new();
                for stream in chunk {
                    merged.extend_from_slice(stream);
                    merged.push(space);
                }
                merged.pop();
                tokens.push(merged.len());
                let started = std::time::Instant::now();
                let audio = kokoro.synthesize(&merged).unwrap();
                ms += started.elapsed().as_secs_f64() * 1e3;
                samples += audio.len();
                calls += 1;
            }
            eprintln!(
                "group {group}: {} calls, tokens {:?}..{}, decode {:.1} ms for {:.1} s audio = {:.1} ms/s",
                calls,
                tokens.iter().min().unwrap_or(&0),
                tokens.iter().max().unwrap_or(&0),
                ms,
                samples as f64 / SAMPLE_RATE as f64,
                ms / (samples as f64 / SAMPLE_RATE as f64)
            );
        }
    }

    #[test]
    fn encoder_thread_count_fits_the_machine() {
        let cores = physical_cores();
        assert!(cores >= 1 && cores <= cpu_threads());
    }
    use std::collections::HashMap;

    #[test]
    fn drops_phonemes_outside_the_v1_0_vocab() {
        let vocab = [('a', 43), (' ', 16)]
            .into_iter()
            .collect::<HashMap<_, _>>();
        let phones = ['/', 'a', ' '].map(|ch| ch as i32);
        assert_eq!(map_tokens(&vocab, &phones), [43, 16]);
    }

    #[test]
    fn low_pass_attenuates_the_vocoder_hump() {
        let mut samples: Vec<f32> = (0..SAMPLE_RATE as usize)
            .map(|i| (2.0 * std::f32::consts::PI * 9_600.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let before: f32 = samples.iter().map(|s| s * s).sum();
        low_pass(&mut samples, 4_000.0);
        let after: f32 = samples.iter().map(|s| s * s).sum();
        assert!(
            after / before < 0.15,
            "9.6 kHz tone survived: {after}/{before}"
        );
    }

    #[test]
    fn plan_uses_natural_length_and_unwrapped_style_index() {
        let (ids, style) = plan(&[43, 44], 510);
        assert_eq!(ids, [0, 43, 44, 0]);
        assert_eq!(style, 2);
        let tokens = vec![43; 600];
        let (ids, style) = plan(&tokens, 510);
        assert_eq!(ids.len(), 602);
        assert_eq!(style, 509);
    }

    #[test]
    fn splits_long_input_without_dropping_tokens() {
        let tokens = vec![1; MAX_TOKENS * 2];
        assert_eq!(
            split_tokens(&tokens)
                .iter()
                .map(|chunk| chunk.len())
                .collect::<Vec<_>>(),
            [MAX_TOKENS, MAX_TOKENS]
        );
        let mut tokens = vec![1; MAX_TOKENS + 90];
        tokens[100] = 16;
        assert_eq!(
            split_tokens(&tokens)
                .iter()
                .map(|chunk| chunk.len())
                .collect::<Vec<_>>(),
            [101, MAX_TOKENS - 11]
        );
        assert!(split_tokens(&[]).is_empty());
    }
}
