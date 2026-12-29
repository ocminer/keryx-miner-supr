#!/usr/bin/env bash
# Shippable `libkeryx-llama-vk.so` — the miner's in-process llama.cpp engine, AMD/Vulkan flavor
# (zero-dup: hosts the model for the PoM walk + serves OPoI inference on the same resident VRAM).
# Built inside the `llama-vk-toolchain` image (ubuntu-20.04 → glibc ≤ 2.31; cmake + glslc +
# Vulkan-Headers overlaid — the same toolchain that builds the bundled Vulkan llama-server).
#
# Vulkan uses its own pinned native trace backend; CUDA keeps b10015.
# tools/prepare-llama-vulkan.py verifies the Vulkan-only patch series and exports.
#
# The keryx_vk_* exports (tools/keryx-llama/keryx_vk_exports.inc.cpp) are APPENDED to
# ggml-vulkan.cpp before building — every referenced symbol is file-scope static there, so the
# append is pin-robust (no line-anchored patch).
#
# Usage: build-keryx-llama-vk.sh [JOBS] [noavx]
# Output: hiveos/dist-amd/libkeryx-llama-vk.so  (package-amd.sh bundles it when present)
#
# "noavx" 2nd arg: baseline-ISA CPU backend (GGML_AVX/AVX2/FMA/F16C/BMI2 OFF, SSE4.2 kept) →
# hiveos/dist-amd/libkeryx-llama-vk-noavx.so. The default build bakes AVX2-level SIMD into the
# ggml CPU path with NO runtime dispatch — pre-AVX rig CPUs SIGILL on it (v0.7.2 fix); the
# miner auto-selects the -vk-noavx file on such CPUs.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${1:-$(nproc)}"
VARIANT="${2:-avx}"
TAG=d812350-h15
case "$VARIANT" in
  avx)   OUTNAME=libkeryx-llama-vk.so;       SIMD_FLAGS=""; BCACHE=${KERYX_VK_CACHE_ROOT:-${TMPDIR:-/tmp}/kvk-build-cache} ;;
  noavx) OUTNAME=libkeryx-llama-vk-noavx.so; SIMD_FLAGS="-DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF -DGGML_AVX_VNNI=OFF"; BCACHE=${KERYX_VK_CACHE_ROOT:-${TMPDIR:-/tmp}/kvk-build-cache}-noavx ;;
  *) echo "usage: $0 [JOBS] [noavx]"; exit 1 ;;
esac
OUT="$REPO/hiveos/dist-amd"
mkdir -p "$OUT"
SRC=${KERYX_VK_LLAMA_SRC:-${TMPDIR:-/tmp}/llama-src-$TAG-vk}
python3 "$REPO/tools/prepare-llama-vulkan.py" "$SRC"

mkdir -p "$BCACHE" "$BCACHE/gen"
# --network host like build-keryx-llama.sh: the container only needs outbound access (CMake download);
# the default bridge mode fails on hosts whose docker0 bridge is absent.
docker run --rm --network host \
  -v "$SRC":/llama -v "$REPO":/repo:ro -v "$OUT":/out \
  -v "$BCACHE":/tmp/kvk-build -v "$BCACHE/gen":/tmp/kvk-gen \
  -e JOBS="$JOBS" -e KERYX_SPIKE="${KERYX_SPIKE:-0}" -e SIMD_FLAGS="$SIMD_FLAGS" -e OUTNAME="$OUTNAME" \
  llama-vk-toolchain bash -euo pipefail -c '
    B=/tmp/kvk-build
    cmake -S /llama -B $B \
      -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
      -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF $SIMD_FLAGS \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
      -DCMAKE_BUILD_TYPE=Release
    cmake --build $B --target llama -j "$JOBS"

    # Our walk/fetch shaders -> SPIR-V as C initializer lists the wrapper #includes.
    G=/tmp/kvk-gen && mkdir -p $G
    glslc --target-env=vulkan1.2 -O -mfmt=c -o $G/pom_walk_vk.spv.inc  /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -DUSE_DOT=1 -mfmt=c -o $G/pom_walk_dot_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -DPOM_V5=1 -mfmt=c -o $G/pom_walk_v5_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -DPOM_V5=1 -DUSE_DOT=1 -mfmt=c -o $G/pom_walk_v5_dot_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.3 -O -DPOM_V5=1 -DPOM_V5_CM=1 -mfmt=c -o $G/pom_walk_v5_cm_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.3 -O -DPOM_V5=1 -DPOM_V5_CM=1 -DPOM_V5_RESOLVE=1 -mfmt=c -o $G/pom_walk_v5_resolved_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.3 -O -DPOM_V5=1 -DPOM_V5_CM_PIPE=1 -mfmt=c -o $G/pom_walk_v5_cm_pipe_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.3 -O -DPOM_V5=1 -DPOM_V5_CM_TR8=1 -mfmt=c -o $G/pom_walk_v5_cm_tr8_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -DPOM_V5=1 -DPOM_V5_REDUCE=1 -DUSE_DOT=1 -mfmt=c -o $G/pom_walk_v5_reduce_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -DPOM_V5=1 -DPOM_V5_RED1N=1 -DUSE_DOT=1 -mfmt=c -o $G/pom_walk_v5_red1n_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -DPOM_V5=1 -DPOM_V5_REDN=2 -DUSE_DOT=1 -mfmt=c -o $G/pom_walk_v5_red2n_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -mfmt=c -o $G/pom_seed_v5_vk.spv.inc /repo/tools/keryx-llama/pom_seed_v5_vk.comp
    glslc --target-env=vulkan1.2 -O -mfmt=c -o $G/pom_v5_pad_fill_vk.spv.inc /repo/tools/keryx-llama/pom_v5_pad_fill_vk.comp
    glslc --target-env=vulkan1.2 -O -DPOM_CHASE=1 -mfmt=c -o $G/pom_chase_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -DPOM_TP=1 -mfmt=c -o $G/pom_walk_tp_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -DPOM_TP=1 -DUSE_DOT=1 -mfmt=c -o $G/pom_walk_tp_dot_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.3 -O -DPOM_TP_CM=1 -mfmt=c -o $G/pom_walk_tp_cm_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.3 -O -DPOM_TP_CM=1 -DPOM_TP_CM_SINGLE=1 -mfmt=c -o $G/pom_walk_tp_cm_single_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -mfmt=c -o $G/pom_fetch_vk.spv.inc /repo/tools/keryx-llama/pom_fetch_vk.comp

    glslc --target-env=vulkan1.2 -O -DKERYX_DESCRIPTOR_MEMORY=1 -mfmt=c -o $G/pom_walk_descriptor_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -DKERYX_DESCRIPTOR_MEMORY=1 -DPOM_V5=1 -mfmt=c -o $G/pom_walk_v5_descriptor_vk.spv.inc /repo/tools/keryx-llama/pom_walk_vk.comp
    glslc --target-env=vulkan1.2 -O -DKERYX_DESCRIPTOR_MEMORY=1 -mfmt=c -o $G/pom_fetch_descriptor_vk.spv.inc /repo/tools/keryx-llama/pom_fetch_vk.comp
    glslc --target-env=vulkan1.2 -O -DKERYX_DESCRIPTOR_MEMORY=1 -mfmt=c -o $G/pom_v5_pad_descriptor_vk.spv.inc /repo/tools/keryx-llama/pom_v5_pad_fill_vk.comp


    g++ -O2 -std=c++17 -shared -fPIC -fopenmp /repo/tools/keryx-llama/keryx_llama_vk.cpp \
      -I $G -I /llama/include -I /llama/ggml/include -I /llama/src -I /llama/common \
      -Wl,--start-group \
        $B/src/libllama.a \
        $B/ggml/src/ggml-vulkan/libggml-vulkan.a \
        $B/ggml/src/libggml-cpu.a $B/ggml/src/libggml.a $B/ggml/src/libggml-base.a \
      -Wl,--end-group \
      -Wl,-rpath,\$ORIGIN -lvulkan -lpthread -ldl -o /out/$OUTNAME
    chmod a+rx /out/$OUTNAME

    # Byte-identity spike (KERYX_SPIKE=1): links the .so itself (one llama/ggml per process).
    if [ "${KERYX_SPIKE:-0}" = "1" ]; then
      g++ -O2 -std=c++17 /repo/tools/keryx-llama/spike_vk.cpp \
        -I /llama/include -I /llama/ggml/include \
        -L /out -l:libkeryx-llama-vk.so -Wl,-rpath,"\$ORIGIN" \
        -o /out/spike_vk
      chmod a+rx /out/spike_vk
    fi
  '
MAX_GLIBC=$(objdump -T "$OUT/$OUTNAME" 2>/dev/null | grep -oE 'GLIBC_[0-9.]+' | sort -V | tail -1 || true)
[[ -n "$MAX_GLIBC" ]] || { echo "ERROR: could not determine glibc floor for $OUTNAME" >&2; exit 1; }
if [[ "$(printf '%s\n' GLIBC_2.31 "$MAX_GLIBC" | sort -V | tail -1)" != "GLIBC_2.31" ]]; then
  echo "ERROR: $OUTNAME requires $MAX_GLIBC, above the promised HiveOS GLIBC_2.31 ceiling" >&2
  exit 1
fi
echo ">> $OUTNAME: $(ls -la "$OUT/$OUTNAME" | awk '{print $5}') bytes, glibc=$MAX_GLIBC, syms=$(nm -D "$OUT/$OUTNAME" | grep -c keryx_llama)"
if [ "$VARIANT" = noavx ]; then
  # Count VEX/AVX mnemonics in the MNEMONIC column only (objdump field 3 after addr<tab>bytes<tab>).
  # The old `grep '\bv[a-z]'` matched the objdump "file format" header line too → false ERROR on a
  # genuinely AVX-free build. AVX regs are %xmm/%ymm/%zmm (no operand starts with 'v'), so anchoring
  # ^v[a-z] on the mnemonic word is exact.
  VEX=$(objdump -d --disassemble="ggml_vec_dot_q8_0_q8_0" "$OUT/$OUTNAME" 2>/dev/null | awk -F'\t' 'NF>=3{print $3}' | grep -cE '^v[a-z]' || true)
  echo ">> $OUTNAME VEX-instr count in ggml_vec_dot_q8_0_q8_0 (MUST be 0): $VEX"
  [ "$VEX" = 0 ] || { echo "ERROR: noavx build still contains AVX code"; exit 1; }
fi

# Bind the packaged engine to the exact wrapper, Vulkan picker, shaders and build recipe. The AMD
# packagers reject a missing/stale manifest, preventing an old sidecar from silently bypassing new
# selected-worker PCI scoping or disagreeing with the miner's walk ABI.
# shellcheck source=hiveos/amd-inference-route.sh
source "$REPO/hiveos/amd-inference-route.sh"
keryx_write_amd_engine_manifest "$OUT/$OUTNAME" "$VARIANT"
keryx_validate_amd_engine "$OUT/$OUTNAME"
echo ">> $OUTNAME manifest: $OUT/$OUTNAME.manifest"
