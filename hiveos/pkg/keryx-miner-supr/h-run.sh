#!/usr/bin/env bash
# Launch keryx-miner-supr for HiveOS. Runs the miner in the FOREGROUND and tees
# its output to $CUSTOM_LOG_BASENAME.log — h-stats.sh parses that log for
# hashrate/shares, and the HiveOS agent does NOT capture our stdout otherwise.
# HiveOS can start a miner without HOME. Programs the miner starts and the place where it keeps
# small state files need one; a real HOME is never changed.
export HOME="${HOME:-/root}"

cd "$(dirname "$(realpath "$0")")" || exit 1

. ./h-manifest.conf

# The HiveOS agent runs h-config.sh (with the flight-sheet CUSTOM_* vars in scope,
# %WAL%/%WORKER_NAME% already substituted) BEFORE us, and writes
# $CUSTOM_CONFIG_FILENAME. Do NOT unconditionally regenerate it here: our process
# may not carry the CUSTOM_* env vars, so re-running h-config.sh would emit an
# empty `-a`/`-s` and the miner aborts ("--mining-address requires a value").
# Read the config the agent already generated; only (re)generate as a fallback.
[[ -f "$CUSTOM_CONFIG_FILENAME" ]] && . "$CUSTOM_CONFIG_FILENAME"   # -> $CLI_ARGS
if [[ -z "$CLI_ARGS" ]]; then . ./h-config.sh; . "$CUSTOM_CONFIG_FILENAME"; fi

mkdir -p "$(dirname "$CUSTOM_LOG_BASENAME")"

# Single static-cuda binary (kHeavyHash CUDA worker linked in). The full-parity
# PoM build also needs candle's CUDA RUNTIME (libcublas/cublasLt/curand) for the
# OPoI inference GEMMs; HiveOS rigs ship only the driver libcuda, so those libs
# are bundled in ./lib here. libcuda.so.1 comes from the installed NVIDIA driver.
# lib/fallback comes LAST: it holds libgomp.so.1 (needed by the inference engine) for images that
# do not have it; a rig that has its own copy uses its own.
export LD_LIBRARY_PATH="$(pwd):$(pwd)/lib:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:$(pwd)/lib/fallback"

# --hiveos keeps the 6-28 GB models in /hive/miners/custom/models (outside this
# versioned miner dir) so they survive miner upgrades. Skip if the flight sheet's
# extra args already carry --hiveos or an explicit --model-dir (which overrides).
case " $CLI_ARGS " in
  *" --hiveos "*|*" --model-dir "*|*" --model-dir="*) ;;
  *) CLI_ARGS="$CLI_ARGS --hiveos" ;;
esac

# HiveOS consumes line-oriented logs through tee/h-stats; an alternate-screen dashboard would be
# invisible to the agent and would corrupt its parser input. Keep this idempotent so an operator's
# explicit extra arg is not duplicated.
case " $CLI_ARGS " in
  *" --no-tui "*|*" --force-tui "*) ;;
  *) CLI_ARGS="$CLI_ARGS --no-tui" ;;
esac

# Plain words for the usual reasons a rig does not start. These lines go to the screen AND to the
# miner log (they are part of the piped group below). They only inform: the miner is started in
# every case.
preflight() {
  local say="[keryx-miner-supr]" drv major names free_gb dir
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "$say NOTE: nvidia-smi is not installed: no NVIDIA driver? This is the NVIDIA package; a rig with AMD cards needs keryx-miner-supr-amd."
  else
    drv=$(timeout 15 nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
    if [[ -z "$drv" ]]; then
      echo "$say NOTE: nvidia-smi shows no NVIDIA card. This is the NVIDIA package; a rig with AMD cards needs keryx-miner-supr-amd."
    else
      major=${drv%%.*}
      if [[ "$major" =~ ^[0-9]+$ && "${KERYX_DRIVER_FLOOR:-}" =~ ^[0-9]+$ ]] && (( major < KERYX_DRIVER_FLOOR )); then
        echo "$say WARNING: the NVIDIA driver is $drv; this '${KERYX_LINE:-}' package was built for driver $KERYX_DRIVER_FLOOR or newer."
        if [[ "${KERYX_LINE:-}" == modern ]]; then
          echo "$say          If the miner stops or finds no card: update the driver (HiveOS: nvidia-driver-update) or install keryx-miner-supr-legacy (driver 550 or newer; RTX 50 cards need the modern package and a new driver)."
        else
          echo "$say          If the miner stops or finds no card: update the driver (HiveOS: nvidia-driver-update)."
        fi
      fi
      if [[ "${KERYX_LINE:-}" == modern ]]; then
        names=$(timeout 15 nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -E 'GTX 10[0-9]{2}|TITAN X|TITAN V|Tesla [PV][0-9]|Quadro P[0-9]|Quadro GV100|P10[0-9]-' | sort -u | paste -sd, -)
        [[ -n "$names" ]] && echo "$say WARNING: this rig has $names. The 'modern' package runs RTX 20 series and newer only: install keryx-miner-supr-legacy for these cards."
      fi
    fi
  fi
  # The models are large (5 GB for the smallest tier, up to 60 GB for the largest).
  dir=/hive/miners/custom; [[ -d "$dir" ]] || dir=$(pwd)
  free_gb=$(df -BG --output=avail "$dir" 2>/dev/null | tail -1 | tr -dc 0-9)
  if [[ -n "$free_gb" ]] && (( free_gb < 8 )); then
    echo "$say WARNING: only $free_gb GB free under $dir. The model of the smallest tier needs 5 GB, larger tiers 10 to 60 GB; the miner cannot mine without its model."
  fi
  return 0
}

# tee (not exec) so the log file exists for h-stats.sh.
{ preflight; echo "[keryx-miner-supr] launching: ./keryx-miner-supr $CLI_ARGS"; ./keryx-miner-supr $CLI_ARGS; } 2>&1 | tee "$CUSTOM_LOG_BASENAME.log"
# Propagate the MINER's exit code, not tee's — else a miner crash/OOM (non-zero) is masked as
# exitcode=0 and HiveOS can't tell it failed. PIPESTATUS[0] is the first pipe stage (the miner).
exit "${PIPESTATUS[0]}"
