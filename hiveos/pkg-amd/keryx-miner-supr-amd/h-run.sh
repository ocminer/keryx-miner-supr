#!/usr/bin/env bash
# Launch keryx-miner-supr (AMD/OpenCL) for HiveOS. Runs in the FOREGROUND and
# tees output to $CUSTOM_LOG_BASENAME.log — h-stats.sh parses that log, and the
# HiveOS agent does NOT capture our stdout otherwise.
# HiveOS can start a miner without HOME. Programs the miner starts and the place where it keeps
# small state files need one; a real HOME is never changed.
export HOME="${HOME:-/root}"

cd "$(dirname "$(realpath "$0")")"

. ./h-manifest.conf

# The HiveOS agent runs h-config.sh (with the flight-sheet CUSTOM_* vars in scope,
# %WAL%/%WORKER_NAME% already substituted) BEFORE us, and writes
# $CUSTOM_CONFIG_FILENAME. Do NOT unconditionally regenerate it here: our process
# may not carry the CUSTOM_* env vars, so re-running h-config.sh would emit an
# empty `-a`/`-s` and the miner aborts ("--mining-address requires a value").
# Read the config the agent already generated; only (re)generate as a fallback.
[[ -f "$CUSTOM_CONFIG_FILENAME" ]] && . "$CUSTOM_CONFIG_FILENAME"   # -> $CLI_ARGS
if [[ -z "$CLI_ARGS" ]]; then . h-config.sh; . "$CUSTOM_CONFIG_FILENAME"; fi

mkdir -p "$(dirname "$CUSTOM_LOG_BASENAME")"
LOG="$CUSTOM_LOG_BASENAME.log"
: > "$LOG"   # fresh log for this run; preflight + miner output both append below

# Dynamic, CUDA-free AMD build: the binary dlopens ./libkeryxopencl.so (shipped
# next to it). libOpenCL.so.1 comes from the AMD/ROCm driver on the HiveOS rig.
# lib/fallback (libgomp.so.1 for images without one) comes last, so a rig's own copy wins.
export LD_LIBRARY_PATH="$(pwd):/opt/rocm/lib:/opt/rocm/lib64:/opt/amdgpu-pro/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:$(pwd)/lib/fallback"

# Raise the AMD OpenCL single-buffer allocation cap so the post-H5 tier blob (Qwen3-8B ~4.8 GB in
# ONE cl_mem) fits. Polaris (RX 580) defaults CL_DEVICE_MAX_MEM_ALLOC_SIZE to ~25% of VRAM / ~4 GB —
# a partial buffer there makes the card hash but never find a share. The binary also sets these, but
# exporting here guarantees they're in the environment before the OpenCL runtime loads. Operator override wins.
: "${GPU_SINGLE_ALLOC_PERCENT:=100}"; : "${GPU_MAX_ALLOC_PERCENT:=100}"; : "${GPU_MAX_HEAP_SIZE:=100}"
export GPU_SINGLE_ALLOC_PERCENT GPU_MAX_ALLOC_PERCENT GPU_MAX_HEAP_SIZE

# --- OpenCL preflight -------------------------------------------------------
# This dynamic AMD build mines via libkeryxopencl.so, which needs libOpenCL.so.1
# (the ICD loader) PLUS a registered AMD OpenCL ICD on the rig. If either is
# missing, or no GPU is visible, the miner creates zero workers and exits with
# "No workers specified" — which on HiveOS looks like a black screen with NO
# error. Emit an actionable diagnostic here (to the log AND the screen) so the
# failure is visible instead of silent.
preflight() { echo "[keryx-amd] $*" | tee -a "$LOG"; }
if ! ldconfig -p 2>/dev/null | grep -q 'libOpenCL\.so' \
   && ! ls /opt/rocm*/lib*/libOpenCL.so.1 /usr/lib/x86_64-linux-gnu/libOpenCL.so.1 >/dev/null 2>&1; then
  preflight "ERROR: libOpenCL.so.1 not found — the AMD OpenCL runtime is missing."
  preflight "       Install it: 'apt-get install -y ocl-icd-libopencl1' plus the AMD GPU OpenCL driver."
  preflight "       Without it the miner creates no GPU workers and will exit."
fi
if command -v clinfo >/dev/null 2>&1; then
  ndev=$(timeout 15 clinfo 2>/dev/null | grep -cE '^[[:space:]]*Device Type:?[[:space:]]+(CL_DEVICE_TYPE_)?GPU')
  preflight "OpenCL preflight: clinfo reports ${ndev:-0} device(s)."
  if [[ "${ndev:-0}" -eq 0 ]]; then
    preflight "WARNING: no OpenCL devices visible — the miner will exit with 'No workers specified'."
    preflight "         Check the AMD GPU driver and the OpenCL ICD registration in /etc/OpenCL/vendors/."
  fi
else
  preflight "note: 'clinfo' not installed — cannot preflight OpenCL device visibility ('apt-get install clinfo')."
fi
# ---------------------------------------------------------------------------

# --- Vulkan GPU-inference preflight ----------------------------------------
# OPoI inference runs on the AMD GPU via the bundled ./llama-server (Vulkan). That
# needs libvulkan.so.1 + a registered AMD Vulkan ICD (RADV/Mesa or AMDVLK) on the
# rig. Without a working GPU route the miner withholds ai:cap and the OPoI gate stops
# mining. CPU inference is deprecated and is attempted only with the explicit
# --enable-cpu-inference emergency flag. Report the GPU path clearly per rig.
if [[ -f ./libkeryx-llama-vk.so || -x ./llama-server ]]; then
  vk_ok=1
  if [[ ! -e ./libvulkan.so.1 ]] \
     && ! ldconfig -p 2>/dev/null | grep -q 'libvulkan\.so\.1' \
     && ! ls /usr/lib/x86_64-linux-gnu/libvulkan.so.1 >/dev/null 2>&1; then
    preflight "Vulkan preflight: libvulkan.so.1 not found — GPU inference is unavailable; mining will stop at the OPoI gate."
    preflight "                  For GPU inference: 'apt-get install -y libvulkan1 mesa-vulkan-drivers'."
    vk_ok=0
  fi
  if command -v vulkaninfo >/dev/null 2>&1; then
    # The system vulkaninfo must run with the system Vulkan loader: with the package folder first in
    # LD_LIBRARY_PATH it loads the bundled, older loader and ends without output on new distributions.
    # A vulkaninfo that times out, fails or prints nothing proves nothing about the card: say so and let
    # the miner's own inference self-test decide.
    vkrc=0
    vkout=$(LD_LIBRARY_PATH= timeout 15 vulkaninfo --summary 2>/dev/null) || vkrc=$?
    amdvk=$(printf '%s\n' "$vkout" | grep -iE 'deviceName.*(AMD|Radeon|RADV|Instinct)' | head -1 | sed 's/^[[:space:]]*//')
    if [[ -n "$amdvk" ]]; then
      preflight "Vulkan preflight: AMD GPU visible to Vulkan ($amdvk)."
    elif [[ "$vkrc" != 0 || -z "$vkout" ]]; then
      preflight "note: 'vulkaninfo' gave no usable answer (exit $vkrc) — can't confirm AMD Vulkan visibility; the miner's own inference self-test decides."
      vk_ok=2
    else
      preflight "WARNING: no AMD GPU visible to Vulkan — GPU inference is unavailable; mining will stop at the OPoI gate."
      vk_ok=0
    fi
  elif [[ "$vk_ok" == 1 ]]; then
    preflight "note: 'vulkaninfo' not installed — can't confirm AMD Vulkan visibility ('apt-get install vulkan-tools')."
  fi
  [[ "$vk_ok" == 1 ]] && preflight "Vulkan GPU inference: AVAILABLE — OPoI inference will run on the AMD GPU (fast)."
else
  preflight "WARNING: no bundled Vulkan llama engine or llama-server — no GPU inference route is available."
  preflight "         Mining requires another GPU route; --enable-cpu-inference is deprecated emergency use only."
fi
# ---------------------------------------------------------------------------

# --hiveos keeps the 4-28 GB models in /hive/miners/custom/models (OUTSIDE this versioned miner
# dir, which HiveOS wipes on every upgrade → forced multi-GB re-download). The binary defaults the
# model dir there and falls back to <exe>/models if /hive is unusable. Skip if the flight-sheet
# extra args already carry --hiveos or an explicit --model-dir (which overrides).
case " $CLI_ARGS " in
  *" --hiveos "*|*" --model-dir "*|*" --model-dir="*) ;;
  *) CLI_ARGS="$CLI_ARGS --hiveos" ;;
esac


# HiveOS consumes line-oriented logs through tee/h-stats; do not emit alternate-screen TUI escape
# sequences into the parser log. Preserve an explicitly supplied flag without duplication.
case " $CLI_ARGS " in
  *" --no-tui "*|*" --force-tui "*) ;;
  *) CLI_ARGS="$CLI_ARGS --no-tui" ;;
esac

echo "[keryx-miner-supr-amd] launching: ./keryx-miner-supr $CLI_ARGS" | tee -a "$LOG"
# tee -a (not exec) so the log keeps the preflight lines + miner output for h-stats.sh.
./keryx-miner-supr $CLI_ARGS 2>&1 | tee -a "$LOG"
# Propagate the MINER's exit code, not tee's — else a crash/OOM is masked as exitcode=0.
exit "${PIPESTATUS[0]}"
