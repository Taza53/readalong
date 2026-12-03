#!/usr/bin/env bash
# Measure the wall-time cost of generic OCR on a page, for the math-reading
# decision. PDFium text extraction is ~0 ms by comparison; Tesseract has only
# an English model here and mangles math symbols ("|All2 =o," instead of
# "∥A∥₂ = σ₁"), so the app keeps PDFium extraction plus math normalization.
set -euo pipefail

pdf=${1:-mst374-handbook.pdf}
page=${2:-57}

for dpi in 150 200 300; do
    start=$(date +%s%N)
    out=$(
        pdftoppm -f "$page" -l "$page" -r "$dpi" -png -singlefile "$pdf" \
            | tesseract stdin stdout -l eng 2>/dev/null
    )
    end=$(date +%s%N)
    ms=$(((end - start) / 1000000))
    printf 'dpi=%s wall=%d.%03ds\n' "$dpi" $((ms / 1000)) $((ms % 1000))
    printf '%s\n' "$out" | grep -A3 -i 'Matrix 2-norm' || true
    echo
done
