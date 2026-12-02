# ReadAlong

Local, offline read-along for text-based PDFs. Pages are rendered by PDFium
exactly as imported, with translucent sentence/word overlays at glyph positions.
Kokoro 82M generates the speech through ONNX Runtime's WebGPU backend by
default (Dawn to Vulkan, fp32); Kokoro-FastAPI is available via
`READALONG_TTS=fastapi` and sherpa-onnx CPU via `READALONG_TTS=cpu`. espeak-ng
supplies
pronunciations for words missing from Kokoro's lexicon (including words whose MFA
entry has bad IPA), and MFA provides true word-level forced alignment. No word
is skipped.

The interface mirrors Speechify's observed layout — dark sidebar, rounded
reader panel, white page and a floating bottom transport bar — with its blue
highlight colors. It uses no Speechify API, voice, model or asset. The sidebar
can be collapsed; clicking a word starts reading from there; the transport bar
shows a visible progress bar with current/total time and plays cached audio at
0.75x to 2x speed without pitch shift.

## Setup

```sh
cargo build --release
bash scripts/setup-models.sh   # one-time download, ~550 MB, stored outside git
```

`espeak-ng` and `rubberband` must be installed. Setup also needs
`python3 -m pip install onnx` to generate the WebGPU model (a further 311 MB on
disk). Models, the English lexicons
and the PDFium shared library go to `~/.local/share/readalong/models`
(`$XDG_DATA_HOME` overrides it). Generated audio, word timings and speed
variants are cached in per-PDF directories under `~/.local/share/readalong/cache`
and reused on the next open. Added PDFs are stored in
`~/.local/share/readalong/library.txt`. The default app needs no network at runtime.

## Run

```sh
cargo run --release
cargo run --release -- /path/to/book.pdf          # open on launch
cargo run --release -- /path/to/book.pdf 8        # preview first 8 sentences
```

Type an absolute PDF path or drag a PDF onto the window, then press **Load**.
Opened PDFs stay in the sidebar library across restarts. Click **clear** beside
a library entry to delete only that PDF's audio cache; the PDF itself is kept.
Scanned/image-only PDFs report that no text was found; OCR is not in scope.
Audio is generated and cached in 150-sentence chunks, so playback can start after
the first chunk. If forced alignment fails for a sentence, its words get even
timing across that sentence instead of stalling the document.

## AppImage (self-contained)

```sh
scripts/build-appimage.sh          # → ReadAlong.AppImage, ~390 MB
```

Bundles the binary, the ONNX Runtime WebGPU/Dawn and sherpa-alignment libraries,
the `espeak-ng` and `rubberband` CLIs with their library closures, and the trimmed
model set the app actually loads (encoder/decoder ONNX, tokenizer, voice pack,
lexicons, MFA aligner, pdfium). The unpatched model variants and the sherpa
multi-lang ONNX are never loaded and stay out. Kokoro-FastAPI is not packaged;
the WebGPU backend is the default and needs no service. On first launch the
AppRun script links the bundled read-only models into
`~/.local/share/readalong/models` and copies the MFA dir there, because the
aligner lexicon is written next to it. Requires `scripts/setup-models.sh` to have
run once on this machine (the models are copied from it, not downloaded).

## GPU speech with Kokoro-FastAPI (opt-in)

```sh
READALONG_TTS=fastapi cargo run --release -- /path/to/book.pdf
```

When a sentence needs synthesis, ReadAlong starts `scripts/start-fastapi.sh` if
the service is not already healthy, and stops its launcher on exit.
`READALONG_FASTAPI_URL` overrides `http://127.0.0.1:8880`. Alignment, caching and
speed control are unchanged, but audio is cached separately per backend.

The prebuilt ROCm container is not used: its PyTorch 2.8/ROCm 6.4 runtime crashes
on ROCm 7.2 hosts. `scripts/start-fastapi.sh` runs the source install with
`torch 2.14.1+rocm7.2` from `~/.local/share/readalong/kokoro-fastapi`.

## ONNX speech with WebGPU (default)

```sh
cargo run --release -- /path/to/book.pdf
```

The Kokoro v1.0 encoder runs on CPU (it is slower on WebGPU) and the decoder runs
through ONNX Runtime's WebGPU execution provider (Dawn to Vulkan); the ORT build
is fetched by Cargo and needs no ROCm runtime. Setup grafts two
`ConvTranspose→Conv` subgraphs from `safwan-o/Kokoro-82M-split-ONNX` onto the
unpatched `onnx-community` decoder — the split graph's replacement STFT adds a
9.6 kHz hum, so only the convolutions are borrowed. The voice is `af_heart`, and
a gentle 6 kHz low-pass keeps the vocoder's top end in line with FastAPI. This
path is faster than both FastAPI and the sherpa CPU backend here. The fp16 ONNX
models are deliberately not used: with the
real STFT they produce non-finite audio on WebGPU, and the split fp16 graph
replaces that STFT with a version that adds a 9.6 kHz hum.

If the GPU session cannot be created or produces bad audio, the decoder falls
back to ORT's CPU provider. Phonemization, MFA alignment, PDF rendering,
click-to-seek and speed control are unchanged. Inputs over Kokoro's 510-phoneme
limit are split at spaces instead of being truncated. Audio is cached separately
per backend.

## Tests

```sh
cargo test
READALONG_SMOKE_PDF=/path/to/text.pdf cargo test smoke -- --ignored --nocapture
READALONG_SMOKE_PDF=/path/to/text.pdf READALONG_SMOKE_LIMIT=5 \
  cargo test smoke -- --ignored --nocapture
```

The ignored smoke test checks real PDFium extraction/glyph boxes, Kokoro synthesis
and word-level alignment using the downloaded models. `READALONG_SMOKE_LIMIT`
keeps large books quick. Scanned/image-only PDFs are not supported.
