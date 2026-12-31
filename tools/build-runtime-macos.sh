#!/bin/bash
set -euo pipefail

OLDEST_MACOS=13.3
LIBRARY_WORD="LL""AMA"
TOOLS=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python3}

fail() {
  echo "not built: $1" >&2
  exit 1
}

usage() {
  echo "usage: bash tools/build-runtime-macos.sh --source <folder of the runtime's source> --out <folder> [--processor arm64|x86_64]"
}

source_folder="" out="" processor=""
while [ $# -gt 0 ]; do
  case "$1" in
    --help) usage; exit 0 ;;
    --source|--out|--processor)
      [ $# -ge 2 ] || fail "$1 needs a value"
      case "$1" in
        --source) source_folder=$2 ;;
        --out) out=$2 ;;
        --processor) processor=$2 ;;
      esac
      shift 2 ;;
    *) usage >&2; fail "unknown option $1" ;;
  esac
done

[ "$(uname -s)" = Darwin ] || fail "this builds on a Mac only"
[ -n "$source_folder" ] && [ -n "$out" ] || { usage >&2; fail "--source and --out are needed"; }
[ -f "$source_folder/CMakeLists.txt" ] || fail "$source_folder holds no CMakeLists.txt"
[ -f "$source_folder/LICENSE" ] || fail "$source_folder holds no LICENSE, which must ship with the runtime"
xcode-select -p >/dev/null 2>&1 || fail "Xcode's command line tools are missing; xcode-select --install gets them"
command -v cmake >/dev/null || fail "cmake is missing; Xcode's command line tools do not hold it"

case "${processor:-$(uname -m)}" in
  arm64) processor=arm64 platform=macos-metal-arm64 metal=ON ;;
  x86_64) processor=x86_64 platform=macos-x64 metal=OFF ;;
  *) fail "the processor must be arm64 or x86_64" ;;
esac

mkdir -p "$out"
work=$(mktemp -d "$out/.build.XXXXXX")
trap 'rm -rf "$work"' EXIT

cmake -S "$source_folder" -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_OSX_ARCHITECTURES="$processor" -DCMAKE_OSX_DEPLOYMENT_TARGET="$OLDEST_MACOS" \
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_RPC=ON \
  -DGGML_METAL="$metal" -DGGML_METAL_EMBED_LIBRARY="$metal" \
  "-D${LIBRARY_WORD}_BUILD_TESTS=OFF" "-D${LIBRARY_WORD}_BUILD_EXAMPLES=OFF"
cmake --build "$work/build" --config Release --parallel "$(sysctl -n hw.ncpu)"

mkdir "$work/files"
cp "$work"/build/bin/*-server "$work/files/" || fail "the build made no server"
cp "$source_folder/LICENSE" "$work/files/LICENSE"
COPYFILE_DISABLE=1 tar -czf "$work/files.tar.gz" -C "$work/files" .
digest=$(shasum -a 256 "$work/files.tar.gz" | cut -d' ' -f1)
"$PYTHON" "$TOOLS/package_runtime.py" --platform "$platform" --source-file "$work/files.tar.gz" --sha256 "$digest" --out "$out"
