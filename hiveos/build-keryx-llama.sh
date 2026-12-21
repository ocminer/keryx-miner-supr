#!/usr/bin/env bash
# Shippable `libkeryx-llama.so` — the miner's in-process llama.cpp engine (Phase 2
# candle-independence: hosts the model for the PoM walk zero-dup + serves OPoI inference).
# Built inside the glibc-2.31 container; links the SAME CUDA line as the package it ships in
# (cublas/cudart resolve from the package's lib/ at runtime).
#
# Usage: build-keryx-llama.sh <modern|legacy|pascal> [JOBS] [noavx]
#   modern: container CUDA 12.9, archs 75;80;86;89;90;100;120 (100 = B200/GB200 datacenter Blackwell, 120 = RTX 50)
#   legacy: /tmp/cuda124 (12.4), archs 61;70;75;80;86;89;90
#   pascal: /tmp/cuda124 (12.4), archs 60;61
# Output: hiveos/dist-<line>/libkeryx-llama.so  (package-line.sh bundles it when present)
#
# "noavx" 3rd arg: baseline-ISA CPU backend (GGML_AVX/AVX2/FMA/F16C/BMI2 OFF, SSE4.2 kept) →
# hiveos/dist-<line>/libkeryx-llama-noavx.so. The default build bakes AVX2-level SIMD into the
# ggml CPU path with NO runtime dispatch — pre-AVX rig CPUs (Celeron/Pentium, pre-Sandy-Bridge
# Xeon) SIGILL on it (v0.7.2 fix); the miner auto-selects the -noavx file on such CPUs.
#
# llama.cpp PINNED to b13263 — the SAME pin as build-llama-server.sh and the byte-identity
# proof in tools/llama_zerodup_spike. Bump all together, then re-verify the spike.
#
# Optional environment (defaults keep the old behaviour):
#   KERYX_LLAMA_SRC   host directory of the llama.cpp checkout (default /tmp/llama-src-<TAG>; cloned
#                     when missing). The patch series is applied there, see the stamp below.
#   BKL_BUILD_DIR     host directory for the CMake build tree (default: inside the container, gone
#                     with it). A given directory is bound to pin, patch series, line and variant by
#                     a stamp and emptied when any of them changed: never a stale object file.
#   KERYX_CMAKE_ROOT  extracted portable CMake >= 3.18 tree (default: downloaded into the container).
#   NVCC_APPEND_FLAGS passed through to nvcc (e.g. "-t 8" compiles the architectures in parallel).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINE="$1"; JOBS="${2:-16}"; VARIANT="${3:-avx}"
TAG=b13263
case "$VARIANT" in
  avx)   OUTNAME=libkeryx-llama.so;       SIMD_FLAGS="" ;;
  noavx) OUTNAME=libkeryx-llama-noavx.so; SIMD_FLAGS="-DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_AVX_VNNI=OFF" ;;
  *) echo "usage: $0 <modern|legacy|pascal> [JOBS] [noavx]"; exit 1 ;;
esac
case "$LINE" in
  modern) ARCHS="75;80;86;89;90;100;120"; CUDAMOUNT=(); KCUDA=/usr/local/cuda ;;
  # LEGACY now also carries Pascal (sm_61, GTX 10-series) so we keep exactly TWO shipped lines.
  # sm_60 (P100) is deliberately NOT included: the v4 walk uses __dp4a, which is sm_61+.
  legacy) ARCHS="61;70;75;80;86;89;90"; CUDAMOUNT=(-v "${KERYX_CUDA124:-/tmp/cuda124}":/opt/cuda:ro); KCUDA=/opt/cuda ;;
  # Kept for one-off Pascal-only engine builds; not part of the release train.
  pascal) ARCHS="60;61";              CUDAMOUNT=(-v "${KERYX_CUDA124:-/tmp/cuda124}":/opt/cuda:ro); KCUDA=/opt/cuda ;;
  *) echo "usage: $0 <modern|legacy|pascal> [JOBS]"; exit 1 ;;
esac
OUT="${BKL_OUT:-$REPO/hiveos/dist-$LINE}"   # BKL_OUT: stage elsewhere (avoids racing a concurrent line build's dist rm -rf)
mkdir -p "$OUT"
SRC="${KERYX_LLAMA_SRC:-/tmp/llama-src-$TAG}"
if [ ! -d "$SRC" ]; then
  git clone --quiet --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$SRC"
fi
# H15 canonical trace: apply tools/keryx-llama/patches/*.patch (q8canon leaves in ggml-cuda) to the
# pristine pinned tree, from a clean checkout whenever the patch set changed (stamp file).
[ "$(git -C "$SRC" describe --tags --exact-match 2>/dev/null || true)" = "$TAG" ] || {
  echo "ERROR: $SRC is not a checkout of llama.cpp tag $TAG (old pin? remove it or set KERYX_LLAMA_SRC)" >&2; exit 1; }
PATCH_DIR="$REPO/tools/keryx-llama/patches"
STAMP="$SRC/.keryx-patches"
WANT=$(cd "$PATCH_DIR" && for f in *.patch; do printf '%s %s\n' "$f" "$(sha256sum "$f" | cut -c1-16)"; done)
if [ "$(cat "$STAMP" 2>/dev/null)" != "$WANT" ]; then
  git -C "$SRC" checkout -- . && git -C "$SRC" clean -fdq -- ggml/src/ggml-cuda
  for f in "$PATCH_DIR"/*.patch; do git -C "$SRC" apply "$f"; done
  printf '%s\n' "$WANT" > "$STAMP"
  echo ">> applied $(ls "$PATCH_DIR"/*.patch | wc -l) llama.cpp patch(es) to $SRC"
fi

EXTRAMOUNT=()
BSTAMP=""
if [ -n "${BKL_BUILD_DIR:-}" ]; then
  # A kept build tree is only valid for the inputs it was made from; the container (root, like the
  # files it wrote there) empties it when the stamp differs.
  BSTAMP="$TAG|$LINE|$VARIANT|$ARCHS|$(printf '%s' "$WANT" | sha256sum | cut -c1-16)"
  mkdir -p "$BKL_BUILD_DIR"
  EXTRAMOUNT+=(-v "$BKL_BUILD_DIR":/tmp/llama-pic-build)
fi
if [ -n "${KERYX_CMAKE_ROOT:-}" ]; then
  [ -x "$KERYX_CMAKE_ROOT/bin/cmake" ] || { echo "ERROR: no bin/cmake in KERYX_CMAKE_ROOT=$KERYX_CMAKE_ROOT" >&2; exit 1; }
  EXTRAMOUNT+=(-v "$KERYX_CMAKE_ROOT":/tmp/cmk:ro)
fi

docker run --rm --network host \
  -v "$SRC":/llama -v "$REPO":/repo:ro -v "$OUT":/out "${CUDAMOUNT[@]}" "${EXTRAMOUNT[@]}" \
  -e KCUDA="$KCUDA" -e ARCHS="$ARCHS" -e JOBS="$JOBS" -e SIMD_FLAGS="$SIMD_FLAGS" -e OUTNAME="$OUTNAME" \
  -e NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}" -e BSTAMP="$BSTAMP" \
  keryx-build:offline bash -euo pipefail -c '
    [ -n "$NVCC_APPEND_FLAGS" ] || unset NVCC_APPEND_FLAGS
    git config --global --add safe.directory /llama
    if [ -n "$BSTAMP" ] && [ "$(cat /tmp/llama-pic-build/.keryx-build-inputs 2>/dev/null)" != "$BSTAMP" ]; then
      find /tmp/llama-pic-build -mindepth 1 -delete
      printf "%s\n" "$BSTAMP" > /tmp/llama-pic-build/.keryx-build-inputs
    fi
    if [ ! -x /tmp/cmk/bin/cmake ]; then
      curl -4 -sL https://github.com/Kitware/CMake/releases/download/v3.28.6/cmake-3.28.6-linux-x86_64.tar.gz \
        | tar xz -C /tmp && mv /tmp/cmake-3.28.6-linux-x86_64 /tmp/cmk
    fi
    export PATH=/tmp/cmk/bin:$KCUDA/bin:$PATH CUDA_HOME=$KCUDA
    B=/tmp/llama-pic-build
    /tmp/cmk/bin/cmake -S /llama -B $B -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" -DBUILD_SHARED_LIBS=OFF \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_FORCE_MMQ=ON -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=$KCUDA/bin/nvcc $SIMD_FLAGS
    /tmp/cmk/bin/cmake --build $B --target llama -j "$JOBS"
    MINCC="${ARCHS%%;*}"
    g++ -O2 -std=c++17 -shared -fPIC -fopenmp -Wno-deprecated-declarations /repo/tools/keryx-llama/keryx_llama.cpp \
      -DKERYX_LLAMA_MIN_CC="${MINCC//[^0-9]/}" \
      -I /llama/include -I /llama/ggml/include -I /llama/src -I /llama/common \
      -I $KCUDA/include \
      -Wl,--start-group $B/src/libllama.a $B/ggml/src/ggml-cuda/libggml-cuda.a \
        $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml.a $B/ggml/src/libggml-base.a \
      -Wl,--end-group \
      -L$KCUDA/lib64 -L$KCUDA/targets/x86_64-linux/lib -lcudart -lcublas -lcublasLt \
      -L$KCUDA/lib64/stubs -L$KCUDA/targets/x86_64-linux/lib/stubs -lcuda \
      -lpthread -ldl -o /out/$OUTNAME
    chmod a+rx /out/$OUTNAME
  '
echo ">> $LINE $OUTNAME: $(ls -la "$OUT/$OUTNAME" | awk '{print $5}') bytes, glibc=$(objdump -T "$OUT/$OUTNAME" 2>/dev/null | grep -oE 'GLIBC_[0-9.]+' | sort -V | tail -1), syms=$(nm -D "$OUT/$OUTNAME" | grep -c keryx_llama)"
if [ "$VARIANT" = noavx ]; then
  VEX=$(objdump -d --disassemble="ggml_vec_dot_q8_0_q8_0" "$OUT/$OUTNAME" 2>/dev/null | grep -cE '\bv[a-z]' || true)
  echo ">> $LINE $OUTNAME VEX-instr count in ggml_vec_dot_q8_0_q8_0 (MUST be 0): $VEX"
  [ "$VEX" = 0 ] || { echo "ERROR: noavx build still contains AVX code"; exit 1; }
fi
