#!/usr/bin/env bash
# Cross-branch synthesis benchmark that records GPU load, so every number can be
# read as "the discrete GPU was free" or "something else was using it".
#
#   scripts/bench-tts.sh                                  # 4 configs x 2 runs, 160 sentences
#   scripts/bench-tts.sh --runs 3
#   scripts/bench-tts.sh --sentences 40                   # quick plumbing check
#   scripts/bench-tts.sh --configs "multi-gpu|webgpu"
#   scripts/bench-tts.sh --force                          # run with the GPU busy
#
# Each branch is built once into its own binary, then run against one shared text
# corpus so the input is byte-identical between branches. `webgpu` and `fastapi`
# both want the discrete GPU, so runs never overlap.
# Leaves the repo on the branch it started on. Needs a clean tree.
set -euo pipefail

REPO=$(git rev-parse --show-toplevel)
DATA=${XDG_DATA_HOME:-$HOME/.local/share}
WORK=/tmp/opencode/bench-run
RUNS=2
PDF="$REPO/mst374-handbook.pdf"
SENTENCES=160
IDLE_LIMIT=10
FORCE=0
CONFIGS="enc-improvments|webgpu enc-improvments|fastapi ui-improvement|webgpu ui-improvement|fastapi"

while [ $# -gt 0 ]; do
  case "$1" in
    --runs) RUNS=$2; shift 2 ;;
    --pdf) PDF=$2; shift 2 ;;
    --sentences) SENTENCES=$2; shift 2 ;;
    --configs) CONFIGS=$2; shift 2 ;;
    --force) FORCE=1; shift ;;
    *) echo "unknown flag: $1" >&2; exit 2 ;;
  esac
done

ORIG=$(git -C "$REPO" branch --show-current)
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
  echo "working tree is dirty; commit or stash first" >&2
  exit 1
fi
for config in $CONFIGS; do
  git -C "$REPO" rev-parse --verify --quiet "${config%%|*}" >/dev/null || {
    echo "no such branch: ${config%%|*}" >&2
    exit 1
  }
done

restore() {
  git -C "$REPO" checkout "$ORIG" >/dev/null 2>&1
  pid=$(cat "$WORK/data/readalong/fastapi.pid" 2>/dev/null || true)
  [ -n "${pid:-}" ] && kill "$pid" 2>/dev/null || true
}
trap restore EXIT

export SHERPA_ONNX_LIB_DIR=${SHERPA_ONNX_LIB_DIR:-/tmp/opencode/sherpa/lib}
export LD_LIBRARY_PATH="$SHERPA_ONNX_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# One isolated data dir so nothing replays from the real audio cache, while the
# models and the FastAPI service are the shared installed ones.
rm -rf "$WORK"
mkdir -p "$WORK/data/readalong" "$WORK/run/benches"
ln -s "$DATA/readalong/models" "$WORK/data/readalong/models"
[ -d "$DATA/readalong/kokoro-fastapi" ] && ln -s "$DATA/readalong/kokoro-fastapi" "$WORK/data/readalong/kokoro-fastapi" || true

if [ ! -f "$PDF" ]; then
  echo "no corpus source at $PDF (use --pdf)" >&2
  exit 1
fi
pdftotext -raw -f 2 "$PDF" "$WORK/handbook.txt"
set +o pipefail
LC_ALL=C grep -aE '^[ -~]+$' "$WORK/handbook.txt" \
  | awk -v max="$SENTENCES" 'NF >= 6 { print; if (++n == max) exit }' > "$WORK/run/benches/corpus.txt"
set -o pipefail
n=$(wc -l < "$WORK/run/benches/corpus.txt")
echo "corpus: $n sentences from $PDF"
if [ "$n" -lt "$SENTENCES" ]; then
  echo "warning: only $n usable lines found" >&2
fi

# Every DRM card that reports busy %, labelled with its PCI device name.
CARDS=""
CARD_LABELS=""
for dir in /sys/class/drm/card*/device; do
  [ -f "$dir/gpu_busy_percent" ] || continue
  card=$(basename "$(dirname "$dir")")
  pci=$(grep -m1 -o 'PCI_SLOT_NAME=[0-9a-f:.]*' "$dir/uevent" | cut -d= -f2)
  name=$(lspci -s "$pci" 2>/dev/null | sed 's/.*\[//; s/\].*//' | cut -c1-30)
  CARDS="$CARDS $card"
  CARD_LABELS="$CARD_LABELS ${card}(${name:-$card})"
done
CARDS=${CARDS# }
CARD_LABELS=${CARD_LABELS# }
[ -n "$CARDS" ] || echo "warning: no gpu_busy_percent files, busy% columns will be empty"
echo "cards:$CARD_LABELS"

sample() { # sample <file> <seconds>
  local out=$1 dur=$2 line
  local end=$((SECONDS + dur))
  : > "$out"
  while [ $SECONDS -lt $end ]; do
    line=$(date +%s)
    for card in $CARDS; do
      line="$line,$(cat "/sys/class/drm/$card/device/gpu_busy_percent" 2>/dev/null || echo 0)"
    done
    echo "$line" >> "$out"
    sleep 0.1
  done
}

busy_stats() { # busy_stats <file> -> "card0=avg/max card1=avg/max"
  awk -F, -v cards="$CARDS" '
    { n++; for (i = 2; i <= NF; i++) { s[i] += $i; if ($i > m[i]) m[i] = $i } }
    END {
      if (!n) { print "no-samples"; exit }
      split(cards, c, " ")
      out = ""
      for (i = 2; i <= NF; i++) out = out sprintf("%s=%.1f/%d ", c[i - 1], s[i] / n, m[i])
      print out
    }' "$1"
}

secs() { # secs "<N>s" | "<N>ms" -> seconds
  sed -E 's/.* ([0-9.]+)(ms|s)$/\1 \2/' | awk '{ v = $1; if ($2 == "ms") v /= 1000; printf "%.3f", v }'
}

grab() { # grab <pattern> <text> -> last match, empty if none
  printf '%s\n' "$2" | grep -oE "$1" | tail -1 || true
}

RAW="$WORK/raw.txt"
: > "$RAW"
printf '%s\n' \
  "config|run|wall_s|tts_s|align_s|model_s|sentences|audio_s|x_realtime|impl|nan|inf|rms|oom|busy%|ambient%"
for config in $CONFIGS; do
  branch=${config%%|*}
  tts=${config##*|}
  git -C "$REPO" checkout "$branch" >/dev/null 2>&1
  cargo build --release --bin bench --manifest-path "$REPO/Cargo.toml" > "$WORK/build-$branch.log" 2>&1 || {
    cat "$WORK/build-$branch.log"
    exit 1
  }
  cp "$REPO/target/release/bench" "$WORK/bench-$branch"
done
git -C "$REPO" checkout "$ORIG" >/dev/null 2>&1

for config in $CONFIGS; do
  branch=${config%%|*}
  tts=${config##*|}
  bin="$WORK/bench-$branch"
  for run in $(seq 1 "$RUNS"); do
    rm -rf "$WORK/data/readalong/cache"
    # A run only counts if the GPU was free when it started; the previous run's
    # FastAPI server can still be draining VRAM, so wait rather than give up.
    busy=0
    for attempt in 1 2 3 4 5 6; do
      sample "$WORK/ambient.csv" 3
      ambient=$(busy_stats "$WORK/ambient.csv")
      busy=$(printf '%s\n' "$ambient" | tr ' ' '\n' | cut -d/ -f2 | sort -nr | head -1)
      if [ "$FORCE" -eq 1 ] || [ "${busy:-0}" -le "$IDLE_LIMIT" ]; then
        break
      fi
      echo "$config run $run: GPU busy ($ambient), waiting 15s ($attempt/6)" >&2
      sleep 15
    done
    if [ "${busy:-0}" -gt "$IDLE_LIMIT" ] && [ "$FORCE" -eq 0 ]; then
      printf '%s|%s|SKIPPED gpu busy (%s)\n' "$config" "$run" "$ambient" | tee -a "$RAW"
      continue
    fi
    sample "$WORK/busy.csv" 900 &
    pid=$!
    if ! out=$(cd "$WORK/run" && XDG_DATA_HOME="$WORK/data" READALONG_TTS="$tts" "$bin" 2>&1); then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      printf '%s|%s|FAILED\n' "$config" "$run" | tee -a "$RAW"
      printf '%s\n' "$out" >&2
      continue
    fi
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    row=$(printf '%s\n' "$out" | grep -E '^(webgpu|fastapi|cpu),' | tail -1)
    wall=$(printf '%s' "$row" | cut -d, -f11)
    audio=$(printf '%s' "$row" | cut -d, -f3)
    sents=$(printf '%s' "$row" | cut -d, -f2)
    nan=$(printf '%s' "$row" | cut -d, -f6)
    inf=$(printf '%s' "$row" | cut -d, -f7)
    rms=$(printf '%s' "$row" | cut -d, -f10)
    tts_s=$(grab '\(tts [0-9.]+(ms|s)' "$out" | secs)
    align_s=$(grab ', align [0-9.]+(ms|s)' "$out" | secs)
    model_s=$(grab 'tts create: [0-9.]+(ms|s)' "$out" | secs)
    impl=$tts
    printf '%s\n' "$out" | grep -q 'using the CPU provider' && impl="webgpu->cpu" || true
    oom=$(printf '%s\n' "$out" | grep -c 'allocation failed' || true)
    xrt=$(awk -v a="${audio:-0}" -v w="${wall:-0}" 'BEGIN { printf "%.2f", (w > 0) ? a / w : 0 }')
    line=$(printf '%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s|%s' \
      "$config" "$run" "${wall:-?}" "${tts_s:-?}" "${align_s:-?}" "${model_s:-?}" \
      "${sents:-?}" "${audio:-?}" "$xrt" "$impl" "${nan:-?}" "${inf:-?}" "${rms:-?}" "$oom" \
      "$(busy_stats "$WORK/busy.csv")" "$ambient")
    printf '%s\n' "$line"
    printf '%s\n' "$line" >> "$RAW"
  done
done

printf '\nx_realtime = seconds of audio per second of synthesis. busy%% is sampled at 10Hz.\n'
printf 'ambient%% is your own workload before the run: above ~%s%% the GPU was not free.\n' "$IDLE_LIMIT"
printf 'model_s is one-off model/server start-up, already inside wall_s.\n'
printf 'oom = VRAM allocation failures seen during the run; the run finished, but that\n'
printf 'backend may have slipped onto the CPU, so read its wall_s with the GPU columns.\n'
printf 'raw rows: %s\n' "$RAW"
