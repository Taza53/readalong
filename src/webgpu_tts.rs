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
const MAX_TOKENS: usize = 510;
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

/// WebGPU is the default backend; only `READALONG_TTS=fastapi` or `cpu` opt out.
pub fn enabled() -> bool {
    matches!(
        std::env::var("READALONG_TTS").ok().as_deref(),
        None | Some("") | Some("webgpu")
    )
}

/// Identifies the audio this backend produces, for the audio cache key.
pub fn identity() -> String {
    format!("webgpu-v1_0-a03c5b0c-v10lex-ws-lp6000x2:{VOICE}")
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
    decoder: Session,
    decoder_model: PathBuf,
    gpu: bool,
    vocab: HashMap<char, i64>,
    voice: Vec<f32>,
    requests: Vec<std::sync::mpsc::Sender<EncodeRequest>>,
    encoded: std::sync::mpsc::Receiver<(usize, Result<Encoded>)>,
    next_worker: usize,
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
        let enc_intra = logical.min(physical_cores());
        let mut encoders = Vec::with_capacity(ENCODERS);
        for _ in 0..ENCODERS {
            encoders.push(create_session(env, &encoder_model, false, enc_intra)?);
        }
        let mut decoder = match create_session(env, &decoder_model, true, logical) {
            Ok(session) => session,
            Err(error) => {
                eprintln!("webgpu: GPU session failed ({error:#}); using the CPU provider");
                create_session(env, &decoder_model, false, logical)?
            }
        };
        let mut gpu = true;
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
                    let result = encode(&mut encoder, &request);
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
        match decode(&mut self.decoder, encoded, style) {
            Ok(samples) => Ok(samples),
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
        low_pass(&mut samples, FILTER_HZ);
        Ok(samples)
    }

    /// Synthesizes several sentences, keeping four CPU encodes ahead of the GPU
    /// decoder.
    pub fn synthesize_batch(&mut self, sentences: &[Vec<i32>]) -> Result<Vec<Vec<f32>>> {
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
        let prefetch = ENCODERS.min(items.len());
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
        }
        for samples in &mut out {
            low_pass(samples, FILTER_HZ);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        cpu_threads, low_pass, map_tokens, physical_cores, plan, split_tokens, SAMPLE_RATE,
    };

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
        let tokens = vec![1; 1020];
        assert_eq!(
            split_tokens(&tokens)
                .iter()
                .map(|chunk| chunk.len())
                .collect::<Vec<_>>(),
            [510, 510]
        );
        let mut tokens = vec![1; 600];
        tokens[100] = 16;
        assert_eq!(
            split_tokens(&tokens)
                .iter()
                .map(|chunk| chunk.len())
                .collect::<Vec<_>>(),
            [101, 499]
        );
        assert!(split_tokens(&[]).is_empty());
    }
}
