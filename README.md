# ReadAlong

Local, offline read-along for text-based PDFs. Pages are rendered by PDFium
exactly as imported, with translucent sentence/word overlays at glyph positions.
Kokoro 82M v1.1 English speech is generated from lexicon phonemes (no espeak-ng) so
OOV words, numbers and acronyms are spelled out instead of skipped; MFA provides
true word-level forced alignment.

The interface mirrors Speechify's observed layout — dark sidebar, rounded
reader panel, white page and a floating bottom transport bar — without using
any Speechify API, voice, model or asset.

## Setup

```sh
cargo build --release
bash scripts/setup-models.sh   # one-time download, ~375 MB, stored outside git
```

Models, the English lexicons and the PDFium shared library go to
`~/.local/share/readalong/models` (`$XDG_DATA_HOME` overrides it). The app needs
no network at runtime.

## Run

```sh
cargo run --release
cargo run --release -- /path/to/book.pdf          # open on launch
cargo run --release -- /path/to/book.pdf 8        # preview first 8 sentences
```

Type an absolute PDF path or drag a PDF onto the window, then press **Load**.
Scanned/image-only PDFs report that no text was found; OCR is not in scope.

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
