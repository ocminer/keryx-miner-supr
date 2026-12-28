#!/usr/bin/env bash
# mmpOS launcher for keryx-miner-supr (AMD/OpenCL, PoM). Maps the mmpos generic
# flags (--pool/--user/--password/--api-port) onto keryx's CLI and enables the
# built-in /mmpos stats endpoint.
#
# Unlike the NVIDIA package, AMD needs no bundled CUDA runtime: the GPU driver
# provides libOpenCL.so.1 at runtime, and the dlopen'd libkeryxopencl.so ships
# next to this binary. OPoI inference uses the packaged llama.cpp Vulkan GPU route.
cd "$(dirname "$(realpath "$0")")"

# Resolve the bundled libs from THIS package dir first (the Vulkan loader libvulkan.so.1 + the
# ggml/llama .so we ship next to the binary), then the system dirs for the AMD OpenCL ICD loader
# (libOpenCL.so.1). We've already cd'd here, so "$(pwd)" is the package dir.
# lib/fallback (libgomp.so.1 for images without one) comes last, so a rig's own copy wins.
export LD_LIBRARY_PATH="$(pwd):/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:$(pwd)/lib/fallback"

# Raise the AMD OpenCL single-buffer alloc cap so the post-H5 tier blob (Qwen3-8B ~4.8 GB in ONE
# cl_mem) fits — Polaris (RX 580) defaults it to ~25% of VRAM / ~4 GB, and a partial buffer makes the
# card hash but never find a share. The binary sets these too; exporting here is belt-and-suspenders.
: "${GPU_SINGLE_ALLOC_PERCENT:=100}"; : "${GPU_MAX_ALLOC_PERCENT:=100}"; : "${GPU_MAX_HEAP_SIZE:=100}"
export GPU_SINGLE_ALLOC_PERCENT GPU_MAX_ALLOC_PERCENT GPU_MAX_HEAP_SIZE

EXEC="./keryx-miner-supr"
CONF_FILE="mmp-external.conf"

ARGS=("$@")
FINAL_ARGS=()
POOL_VAL=""; USER_VAL=""; PASS_VAL=""; API_PORT=4067

i=0
while [[ $i -lt ${#ARGS[@]} ]]; do
    case "${ARGS[$i]}" in
        --pool)     POOL_VAL="${ARGS[$((i+1))]}"; ((i+=2)) ;;
        --user)     USER_VAL="${ARGS[$((i+1))]}"; ((i+=2)) ;;
        --password) PASS_VAL="${ARGS[$((i+1))]}"; ((i+=2)) ;;
        --algo)     ((i+=2)) ;;                       # keryx is single-algo; ignore
        --coin)     ((i+=2)) ;;                       # mmpOS passes --coin <COIN>; unknown tokens must be discarded (spec)
        --api-port) API_PORT="${ARGS[$((i+1))]}"; ((i+=2)) ;;
        *)          FINAL_ARGS+=("${ARGS[$i]}"); ((i+=1)) ;;
    esac
done

[[ -z "$API_PORT" || "$API_PORT" == "0" ]] && API_PORT=4067

# Pool needs a stratum scheme, else keryx falls back to gRPC to a node.
[[ -n "$POOL_VAL" && "$POOL_VAL" != *://* ]] && POOL_VAL="stratum+tcp://$POOL_VAL"
# keryx mining addresses carry a 'keryx:' prefix (keryx:addr.worker).
[[ -n "$USER_VAL" && "$USER_VAL" != keryx:* ]] && USER_VAL="keryx:$USER_VAL"

# Persist the API port so mmp-stats.sh queries the right endpoint.
if grep -q '^CUSTOM_API_PORT=' "$CONF_FILE" 2>/dev/null; then
    sed -i "s/^CUSTOM_API_PORT=.*/CUSTOM_API_PORT=$API_PORT/" "$CONF_FILE"
else
    echo "CUSTOM_API_PORT=$API_PORT" >> "$CONF_FILE"
fi

CMD=( "$EXEC" )
[[ -n "$USER_VAL" ]] && CMD+=( -a "$USER_VAL" )
[[ -n "$POOL_VAL" ]] && CMD+=( -s "$POOL_VAL" )
# Map the flight-sheet password to the pool (NOT -p, which is keryx's --port number).
[[ -n "$PASS_VAL" && "$PASS_VAL" != "x" ]] && CMD+=( --pool-password "$PASS_VAL" )
CMD+=( --api-bind "127.0.0.1:$API_PORT" )
CMD+=( "${FINAL_ARGS[@]}" )

# mmpOS is line-log driven. Add the dashboard opt-out once, even when an operator already placed
# it in the flight sheet's extra arguments (Clap rejects repeated boolean flags).
HAS_NO_TUI=0
for arg in "${CMD[@]:1}"; do
    [[ "$arg" == "--no-tui" || "$arg" == "--force-tui" ]] && HAS_NO_TUI=1
done
[[ "$HAS_NO_TUI" == "0" ]] && CMD+=( --no-tui )

echo "Running: ${CMD[*]}"
exec "${CMD[@]}"
