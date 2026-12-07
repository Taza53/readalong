#!/usr/bin/env bash
# Build ReadAlong.AppImage: binary + WebGPU/ORT libs, the espeak-ng CLI,
# and the trimmed runtime model set. The WebGPU backend needs no service.
#
# Usage: scripts/build-appimage.sh [output.AppImage]
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
build="$root/target/release"
models=${XDG_DATA_HOME:-$HOME/.local/share}/readalong/models
appdir="$root/target/appdir"
out=${1:-$root/ReadAlong.AppImage}

for tool in cargo inkscape mksquashfs curl; do
  command -v "$tool" >/dev/null || { echo "$tool is required" >&2; exit 1; }
done

need() { [[ -f "$1" ]] || { echo "missing $1 — run scripts/setup-models.sh first" >&2; exit 1; }; }
need "$models/kokoro-v1_0-onnx/onnx/enc.onnx"
need "$models/kokoro-v1_0-onnx/onnx/dec_webgpu.onnx"
need "$models/kokoro-v1_0-onnx/tokenizer.json"
need "$models/kokoro-v1_0-onnx/voices/af_heart.bin"
need "$models/kokoro-multi-lang-v1_1/tokens.txt"
need "$models/kokoro-multi-lang-v1_1/lexicon-us-en.txt"
need "$models/english-mfa-v3.1.0/lexicon.txt"
need "$models/lexicon-en-us.txt"
need "$models/pdfium/libpdfium.so"

cargo build --release --bin readalong

rm -rf "$appdir"
mkdir -p "$appdir/usr/bin" "$appdir/usr/lib" "$appdir/usr/share/applications" \
  "$appdir/usr/share/readalong/models/kokoro-v1_0-onnx/onnx" \
  "$appdir/usr/share/readalong/models/kokoro-v1_0-onnx/voices" \
  "$appdir/usr/share/readalong/models/kokoro-multi-lang-v1_1" \
  "$appdir/usr/share/readalong/models/english-mfa-v3.1.0" \
  "$appdir/usr/share/readalong/models/pdfium"

install -m755 "$build/readalong" "$appdir/usr/bin/"
install -m755 "$(command -v espeak-ng)" "$appdir/usr/bin/"

# Core non-system libs. cp -L: libwebgpu_dawn.so is a symlink into ~/.cache.
cp -L "$build/libonnxruntime.so" "$build/libwebgpu_dawn.so" \
  "$build/libsherpa-onnx-c-api.so" "$build/libsherpa-onnx-cxx-api.so" "$appdir/usr/lib/"

# The bundled CLI needs its own library closure.
for tool in espeak-ng; do
  while read -r lib; do cp -L "$lib" "$appdir/usr/lib/"; done < <(ldd "$appdir/usr/bin/$tool" | awk '/=> \// {print $3}')
done
cp -r /usr/share/espeak-ng-data "$appdir/usr/lib/espeak-ng-data"

# Trimmed model set: only what the app loads at runtime. The unpatched
# model.onnx and the sherpa multi-lang ONNX (~1 GB) are never loaded and stay out.
cp "$models/kokoro-v1_0-onnx/onnx/enc.onnx" "$models/kokoro-v1_0-onnx/onnx/dec_webgpu.onnx" \
  "$appdir/usr/share/readalong/models/kokoro-v1_0-onnx/onnx/"
cp "$models/kokoro-v1_0-onnx/tokenizer.json" "$appdir/usr/share/readalong/models/kokoro-v1_0-onnx/"
cp "$models/kokoro-v1_0-onnx/voices/af_heart.bin" "$appdir/usr/share/readalong/models/kokoro-v1_0-onnx/voices/"
cp "$models/kokoro-multi-lang-v1_1/tokens.txt" "$models/kokoro-multi-lang-v1_1/lexicon-us-en.txt" \
  "$appdir/usr/share/readalong/models/kokoro-multi-lang-v1_1/"
# The v1.0 scheme reads this one, and it sits at the models root, not in a subdir.
cp "$models/lexicon-en-us.txt" "$appdir/usr/share/readalong/models/"
cp -r "$models/english-mfa-v3.1.0/." "$appdir/usr/share/readalong/models/english-mfa-v3.1.0/"
cp -r "$models/pdfium/." "$appdir/usr/share/readalong/models/pdfium/"

cat > "$appdir/usr/share/applications/readalong.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=ReadAlong
GenericName=PDF read-along
Comment=Offline read-along for text PDFs
Exec=readalong %f
Icon=readalong
Terminal=false
Categories=Office;Viewer;AudioVideo;
MimeType=application/pdf;
EOF

for size in 16 32 64 128 256; do
  dir="$appdir/usr/share/icons/hicolor/${size}x${size}/apps"
  mkdir -p "$dir"
  inkscape "$root/assets/readalong.svg" --export-type=png --export-filename="$dir/readalong.png" \
    --export-width="$size" --export-height="$size" >/dev/null 2>&1
done
# appimagetool reads the desktop file and icon from the AppDir root as well.
cp "$appdir/usr/share/applications/readalong.desktop" "$appdir/readalong.desktop"
cp "$appdir/usr/share/icons/hicolor/256x256/apps/readalong.png" "$appdir/readalong.png"

cat > "$appdir/AppRun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(readlink -f "$0")")
export LD_LIBRARY_PATH="$here/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$here/usr/bin:$PATH"
export ESPEAK_DATA_PATH="$here/usr/lib/espeak-ng-data"
if [[ "${READALONG_TTS:-}" == "cpu" ]]; then
  echo "This AppImage only ships the WebGPU backend; CPU mode needs the sherpa models from scripts/setup-models.sh." >&2
  exit 1
fi
models="${XDG_DATA_HOME:-$HOME/.local/share}/readalong/models"
mkdir -p "$models"

link() { # link <bundled-path> <relative-target>: models the app only reads
  local t="$models/$2"
  if [[ -L "$t" ]]; then
    ln -sfn "$1" "$t" # refresh: a stale link from an earlier mount would break startup
  elif [[ ! -e "$t" ]]; then
    ln -s "$1" "$t"
  fi # a real directory (e.g. from setup-models.sh) is left alone
}
link "$here/usr/share/readalong/models/kokoro-v1_0-onnx" kokoro-v1_0-onnx
link "$here/usr/share/readalong/models/kokoro-multi-lang-v1_1" kokoro-multi-lang-v1_1
link "$here/usr/share/readalong/models/pdfium" pdfium
link "$here/usr/share/readalong/models/lexicon-en-us.txt" lexicon-en-us.txt
# The aligner lexicon is written next to the MFA model, so it needs a writable copy.
[[ -d "$models/english-mfa-v3.1.0" ]] || cp -r "$here/usr/share/readalong/models/english-mfa-v3.1.0" "$models/"

exec "$here/usr/bin/readalong" "$@"
EOF
chmod +x "$appdir/AppRun"

# appimagetool runtime, fetched once (continuous build; override with APPIMAGETOOL).
imagetool=${APPIMAGETOOL:-$root/target/appimagetool-x86_64.AppImage}
if [[ ! -x "$imagetool" ]]; then
  curl -fL -o "$imagetool" \
    https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage
  chmod +x "$imagetool"
fi
APPIMAGE_EXTRACT_AND_RUN=1 "$imagetool" "$appdir" "$out"

du -h "$out"
echo "built $out"
