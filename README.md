# ReadAlong

Local, offline read-along for text-based PDFs. Pages are rendered by PDFium
exactly as imported, with translucent sentence/word overlays at glyph positions.
Kokoro 82M generates the speech through FastAPI by default (quality/speed
baseline); sherpa-onnx CPU is available via `READALONG_TTS=cpu`, and the
experimental WebGPU backend via `READALONG_TTS=webgpu`. espeak-ng supplies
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
bash scripts/setup-models.sh   # one-time download, ~600 MB, stored outside git
```

`espeak-ng` and `rubberband` must be installed. Models, the English lexicons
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
Audio is generated and cached in 50-sentence chunks, so playback can start after
the first chunk. If forced alignment fails for a sentence, its words get even
timing across that sentence instead of stalling the document.

## GPU speech with Kokoro-FastAPI (default)

```sh
cargo run --release -- /path/to/book.pdf
```

When a sentence needs synthesis, ReadAlong starts `scripts/start-fastapi.sh` if
the service is not already healthy, and stops its launcher on exit.
`READALONG_FASTAPI_URL` overrides `http://127.0.0.1:8880`. Alignment, caching and
speed control are unchanged, but audio is cached separately per backend. This is
the default and the quality/speed baseline.

The prebuilt ROCm container is not used: its PyTorch 2.8/ROCm 6.4 runtime crashes
on ROCm 7.2 hosts. `scripts/start-fastapi.sh` runs the source install with
`torch 2.14.1+rocm7.2` from `~/.local/share/readalong/kokoro-fastapi`.

## ONNX speech with WebGPU (experimental)

```sh
READALONG_TTS=webgpu cargo run --release -- /path/to/book.pdf
```

This uses a Kokoro v1.0 fp32 encoder on CPU and a WebGPU-safe fp16 decoder on
ONNX Runtime 1.31's WebGPU execution provider (Dawn to Vulkan). The ORT build is
downloaded by Cargo and needs no ROCm runtime. The split models come from
`safwan-o/Kokoro-82M-split-ONNX` and the voice is `af_maple`, taken from the v1.1
sherpa `voices.bin`. Quality currently trails FastAPI on RDNA.

The decoder's harmonic source generator (`m_source`, including fp16 `CumSum`/`Sin`
phase accumulation) and the wide-stride output `ConvTranspose` stages run on CPU
to avoid RDNA WebGPU vocoder artifacts. The remaining 72 decoder convolutions run
on GPU. Phonemization, MFA alignment, PDF rendering, click-to-seek and speed
control are unchanged. Input lengths stay natural, with no per-shape GPU
compilation; inputs over Kokoro's 510-phoneme limit are split at spaces instead
of being truncated. Audio is cached separately per backend.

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
