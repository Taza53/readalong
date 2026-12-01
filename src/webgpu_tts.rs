use anyhow::{anyhow, Context, Result};
use ort::{
    ep,
    session::{builder::GraphOptimizationLevel, Session},
    value::TensorRef,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

pub const SAMPLE_RATE: u32 = 24_000;
const VOICE: &str = "af_maple";
const MAX_TOKENS: usize = 510;
const ENC_FEATURES: &str = "/encoder/MatMul_1_output_0";
const ENC_RESHAPE: &str = "/encoder/Reshape_output_0";
const ENC_RESHAPE_1: &str = "/encoder/Reshape_1_output_0";

pub fn enabled() -> bool {
    std::env::var("READALONG_TTS").ok().as_deref() == Some("webgpu")
}

/// Identifies the audio this backend produces, for the audio cache key.
pub fn identity() -> String {
    format!("webgpu-split-v1_0-edb0d8b:dec-fp16-src-cpu-lp4000x2:{VOICE}")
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

const DECODER_CPU_NODES: &str = "/decoder/decoder/decode.3/pool/ConvTranspose,\
/decoder/decoder/generator/m_source/l_sin_gen/Mul_input_cast0,\
/decoder/decoder/generator/m_source/l_sin_gen/Mul,\
/decoder/decoder/generator/m_source/l_sin_gen/Greater_input_cast0,\
/decoder/decoder/generator/m_source/l_sin_gen/Greater,\
/decoder/decoder/generator/m_source/l_sin_gen/Cast,\
/decoder/decoder/generator/m_source/l_sin_gen/Div,\
/decoder/decoder/generator/m_source/l_sin_gen/Div_output_cast0,\
/decoder/decoder/generator/m_source/l_sin_gen/Floor_input_cast0,\
/decoder/decoder/generator/m_source/l_sin_gen/Floor,\
/decoder/decoder/generator/m_source/l_sin_gen/Sub_input_cast0,\
/decoder/decoder/generator/m_source/l_sin_gen/Sub,\
/decoder/decoder/generator/m_source/l_sin_gen/Transpose,\
/decoder/decoder/generator/m_source/l_sin_gen/Resize,\
/decoder/decoder/generator/m_source/l_sin_gen/Transpose_1,\
/decoder/decoder/generator/m_source/l_sin_gen/CumSum,\
/decoder/decoder/generator/m_source/l_sin_gen/Mul_2,\
/decoder/decoder/generator/m_source/l_sin_gen/Mul_3,\
/decoder/decoder/generator/m_source/l_sin_gen/Transpose_2,\
/decoder/decoder/generator/m_source/l_sin_gen/Mul_4,\
/decoder/decoder/generator/m_source/l_sin_gen/Resize_1,\
/decoder/decoder/generator/m_source/l_sin_gen/Transpose_3,\
/decoder/decoder/generator/m_source/l_sin_gen/Sin,\
/decoder/decoder/generator/m_source/l_sin_gen/Mul_5,\
/decoder/decoder/generator/m_source/l_sin_gen/Mul_6,\
/decoder/decoder/generator/m_source/l_linear/MatMul,\
/decoder/decoder/generator/m_source/l_linear/Add,\
/decoder/decoder/generator/m_source/l_tanh/Tanh,\
/decoder/decoder/generator/istft/stft/ConvTranspose";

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
    force_cpu_nodes: &str,
) -> Result<Session> {
    let mut builder = Session::builder(env)
        .map_err(|e| anyhow!(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!(e.to_string()))?
        .with_intra_threads(12)
        .map_err(|e| anyhow!(e.to_string()))?;
    if gpu {
        let mut ep = ep::WebGPU::default();
        if !force_cpu_nodes.is_empty() {
            ep = ep.with_force_cpu_node_names(force_cpu_nodes.into());
        }
        builder = builder
            .with_execution_providers([ep.build()])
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

fn run_sessions(
    encoder: &mut Session,
    decoder: &mut Session,
    tokens: &[i64],
    voice: &[f32],
) -> Result<Vec<f32>> {
    let (ids, style_index) = plan(tokens, voice.len() / 256);
    let style = &voice[style_index * 256..(style_index + 1) * 256];
    let speed = [1.0f32];
    let mut encoded = encoder.run(ort::inputs![
        "input_ids" => TensorRef::from_array_view(([1usize, ids.len()], &ids[..]))?,
        "style" => TensorRef::from_array_view(([1usize, 256], style))?,
        "speed" => TensorRef::from_array_view(([1usize], &speed[..]))?,
    ])?;
    let features = encoded.remove(ENC_FEATURES).context("encoder features")?;
    let reshape = encoded.remove(ENC_RESHAPE).context("encoder reshape")?;
    let reshape_1 = encoded.remove(ENC_RESHAPE_1).context("encoder reshape 1")?;
    let outputs = decoder.run(ort::inputs![
        "style" => TensorRef::from_array_view(([1usize, 256], style))?,
        ENC_FEATURES => features,
        ENC_RESHAPE => reshape,
        ENC_RESHAPE_1 => reshape_1,
    ])?;
    let (_, samples) = outputs[0].try_extract_tensor::<f32>()?;
    anyhow::ensure!(
        samples.iter().all(|sample| sample.is_finite()),
        "model returned non-finite audio"
    );
    let mut samples = samples.to_vec();
    // The split v1.0 decoder emits a ~9.6 kHz vocoder hump (fp16 decoder, GPU or CPU).
    // Cutting at 4 kHz twice tames it; a gentler cut leaves it audible. This is a
    // workaround, not parity with FastAPI/CPU.
    low_pass(&mut samples, 4_000.0);
    Ok(samples)
}

pub struct Kokoro {
    encoder: Session,
    decoder: Session,
    decoder_model: PathBuf,
    gpu: bool,
    vocab: HashMap<char, i64>,
    voice: Vec<f32>,
}

impl Kokoro {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let encoder_model = model_dir.join("onnx/enc.onnx");
        let decoder_model = model_dir.join("onnx/dec_webgpu_fp16.onnx");
        let vocab = load_vocab(&model_dir.join("tokenizer.json"))?;
        let bytes = std::fs::read(model_dir.join(format!("voices/{VOICE}.bin")))?;
        anyhow::ensure!(bytes.len() % (256 * 4) == 0, "bad voice file size");
        let voice: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();

        let started = Instant::now();
        let env = ort_env()?;
        let encoder = create_session(env, &encoder_model, false, "")?;
        let (decoder, gpu) = match create_session(env, &decoder_model, true, DECODER_CPU_NODES) {
            Ok(session) => (session, true),
            Err(error) => {
                eprintln!("webgpu: GPU session failed ({error:#}); using the CPU provider");
                (create_session(env, &decoder_model, false, "")?, false)
            }
        };
        let mut kokoro = Self {
            encoder,
            decoder,
            decoder_model,
            gpu,
            vocab,
            voice,
        };
        if kokoro.gpu {
            let warm = run_sessions(
                &mut kokoro.encoder,
                &mut kokoro.decoder,
                &[43],
                &kokoro.voice,
            );
            if let Err(error) = warm {
                eprintln!("webgpu: GPU warmup failed ({error:#}); using the CPU provider");
                kokoro.decoder = create_session(ort_env()?, &kokoro.decoder_model, false, "")?;
                kokoro.gpu = false;
            }
        }
        eprintln!(
            "webgpu: {} loaded in {:?} ({})",
            kokoro.decoder_model.display(),
            started.elapsed(),
            if kokoro.gpu { "WebGPU" } else { "CPU" }
        );
        Ok(kokoro)
    }

    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    pub fn synthesize(&mut self, phonemes: &[i32]) -> Result<Vec<f32>> {
        let mut tokens = Vec::with_capacity(phonemes.len());
        for codepoint in phonemes {
            let ch = char::from_u32(*codepoint as u32)
                .ok_or_else(|| anyhow!("bad phoneme codepoint {codepoint}"))?;
            let id = self
                .vocab
                .get(&ch)
                .ok_or_else(|| anyhow!("no Kokoro v1.0 token for phoneme {ch:?}"))?;
            tokens.push(*id);
        }

        let mut samples = Vec::new();
        for chunk in split_tokens(&tokens) {
            let result = run_sessions(&mut self.encoder, &mut self.decoder, chunk, &self.voice);
            match result {
                Ok(chunk_samples) => samples.extend(chunk_samples),
                Err(error) if self.gpu => {
                    eprintln!("webgpu: GPU inference failed ({error:#}); using the CPU provider");
                    self.decoder = create_session(ort_env()?, &self.decoder_model, false, "")?;
                    self.gpu = false;
                    samples.extend(run_sessions(
                        &mut self.encoder,
                        &mut self.decoder,
                        chunk,
                        &self.voice,
                    )?);
                }
                Err(error) => return Err(error),
            }
        }
        Ok(samples)
    }
}

#[cfg(test)]
mod tests {
    use super::{low_pass, plan, split_tokens, SAMPLE_RATE};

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
