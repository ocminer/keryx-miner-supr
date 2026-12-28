# keryx-miner-supr — HiveOS Setup Guide

**keryx-miner-supr** installs on HiveOS as a **Custom miner**. NVIDIA rigs use the
CUDA build; AMD rigs use the OpenCL build (separate package). Each release ships a
ready-made HiveOS tarball.

## 1. Requirements
- **NVIDIA driver ≥ 570** for RTX 50 (sm_120) / H100 (sm_90). Older GPUs
  (RTX 30/20…) auto-fall-back to the bundled sm_86/sm_75 kernels and work on
  older drivers.
- **Internet + enough disk for the selected model.** keryx is *Optimistic Proof of Inference*:
  **no model = no mining.** On first start the miner auto-downloads the pinned GGUF
  weights of the card's tier and won't submit shares until they are
  ready. This is by design — the gate enforces "no inference, no mining". Before a lineup change
  (H19: mainnet DAA 189,350,000, expected 2026-12-26 around 14:00 UTC) the miner also downloads the
  tier's next model, so the disk needs room for both until the gate. The models live in
  `/hive/miners/custom/models` on the rig's local disk; keep them there.
- A keryx wallet address (`keryx:…`).

## 2. Get the package URL
Use the **HiveOS** asset for the NVIDIA line your oldest card supports: `modern`
for sm_75+ or `legacy` for sm_61+. Do **not** use the `-linux-x86_64` general-Linux
archive or the AMD package on an NVIDIA rig:

```
https://github.com/ocminer/keryx-miner-supr/releases/download/v<version>/keryx-miner-supr-modern-<version>.tar.gz
```

AMD rigs: use `keryx-miner-supr-amd-<version>.tar.gz` instead (same steps,
algorithm field still `keryxhash`).

> The line name is part of the HiveOS miner name, before the final version field
> (for example `keryx-miner-supr-modern-0.13.1.tar.gz`). Don't rename it.

## 3. Create the Flight Sheet
HiveOS → **Flight Sheets** → **Add Flight Sheet**. Pick any coin/wallet (keryx
uses the template below), set **Miner = Custom**, then open **Setup Miner Config**:

| Field | Value |
|---|---|
| **Installation URL** | the tarball URL from step 2 |
| **Miner name** | auto-filled from the URL (`keryx-miner-supr-modern`, `-legacy`, or `-amd`) |
| **Hash algorithm** | `keryxhash` |
| **Wallet and worker template** | `keryx:YOUR_KERYX_ADDRESS.%WORKER_NAME%` |
| **Pool URL** | `stratum+tcp://krx.suprnova.cc:4401` |
| **Pass** | *(optional — sent to the pool; on suprnova use `d=16` for static difficulty 16, otherwise leave blank)* |
| **Extra config arguments** | *optional* — blank = per-card AUTO; e.g. `--very-high` pins a tier |

Keep the `stratum+tcp://` scheme on the Pool URL — without it the miner falls
back to gRPC. For an encrypted TLS connection use `stratum+ssl://krx.suprnova.cc:4405`
instead; the URL is passed to the miner unchanged. Apply the Flight Sheet to your rig(s).

## 4. Extra config arguments — reference

**Model tier** (heavier = more reward; each needs more VRAM + a bigger first-run download):
- `--very-light` (t0) — Kev-4B (≥ 7 GB) · `--light` (t1) — GLiDE-9B (≥ 11 GB) ·
  `--tier t2` — Gemma-4-26B-A4B (≥ 15 GB) · `--high` (t3) — Inkling-2-Mini, Cerno-27B from H19 (≥ 22 GB) ·
  `--very-high` (t4) — Qwen3.8-27B-TURBO, Inkling-2-Mini Q6_K from H19 (≥ 28 GB).
- Larger cards: `--tier t5` (48 GB class, ≥ 44 GB), `--tier t6` (80 GB class, ≥ 76 GB),
  `--tier t7` (96 GB class, ≥ 93 GB), `--tier t8` (141 GB class, ≥ 135 GB). **These numbers changed
  in v0.19.0:** the 80 / 96 / 141 GB classes were t5 / t6 / t7 before. The flag names `--ultra`,
  `--very-ultra`, `--max` and `--very-max` work in the flight sheet from v0.19.0 (up to v0.18.5 the
  HiveOS launcher added `--tier auto` beside them and the miner refused the pair).
  Full table: [README, Model tiers](../README.md#model-tiers).
- **`--tier auto`** — **per-card AUTO** (this is also the default with blank extra args): each GPU
  loads the heaviest model its own VRAM can hold, so a mixed rig gets a different model per card = max reward.
- **`--force-model <csv>`** — force a model per card, in CUDA device order, e.g.
  `--force-model very-high,light,default` → GPU0=tier 4, GPU1=tier 1, GPU2=tier 2. Unlisted cards fall
  back to AUTO. Bypasses the VRAM-fit check (a card too small will OOM). Names: `t0`..`t8` or
  `very-light,light,default,high,very-high,ultra,very-ultra,max,very-max`.
- ℹ️ **Blank extra args = `--tier auto`** (per-card best-fit — the launcher adds it for you). Pass a single
  tier flag (`--light`, `--very-high`, …) to instead pin **every** card to that one tier.
- `--cpu-inference` — **deprecated emergency-only override** that forces OPoI inference onto the
  CPU. It is extremely slow and planned for removal; normal rigs must use the packaged GPU
  inference engine. PoW pauses safely while a GPU inference challenge runs.
- `--cuda-device 0` — which GPU(s). Comma-separated for several: `--cuda-device 0,1`.
  **Omit entirely to use all GPUs.** (For PCI-bus order, the miner respects
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`.)

## 5. Verify
The HiveOS dashboard shows hashrate and accepted/rejected per GPU (reported by
`h-stats.sh`). For detail, open the rig's miner log or:

```
cat /var/log/miner/keryx-miner-supr/keryx-miner-supr.log
```

Expected first-run sequence: model prefetch → GPU inference residency → optimized PoM kernel selection →
`Share accepted`.

## Troubleshooting
- **`GLIBC_2.3x not found`** — wrong asset. Use the
  `keryx-miner-supr-<line>-<version>.tar.gz` HiveOS package (built against glibc <= 2.31),
  not the `-linux-x86_64` one.
- **`OPoI: no models ready — mining suspended`** — the weights are still
  downloading, or the rig has no internet / not enough disk. Mining begins once
  the model files are present.
- **No shares / falls back to gRPC** — make sure the Pool URL keeps the
  `stratum+tcp://` (or `stratum+ssl://`) prefix.
- **Worker on the wrong difficulty** — krx.suprnova.cc offers several stratum
  ports; pick the one for your difficulty per the pool site.

## The rig does not start: what to check first

`miner log` (or the miner screen) shows plain lines from the start script before the miner's own
output. The usual causes:

| What you see | Cause | What to do |
|---|---|---|
| `WARNING: the NVIDIA driver is ...; this 'modern' package was built for driver 575 or newer` | driver older than the package line | update the driver (`nvidia-driver-update`) or install `keryx-miner-supr-legacy` (driver 550 or newer) |
| `WARNING: this rig has ... GTX 10xx / Tesla V100 ...` | the `modern` package runs RTX 20 series and newer only | install `keryx-miner-supr-legacy` |
| `NOTE: nvidia-smi shows no NVIDIA card` | an AMD rig with the NVIDIA package | install `keryx-miner-supr-amd` |
| `WARNING: only N GB free ...` | the model does not fit on the disk | free space; the smallest tier needs 5 GB |
| the miner ends at once with `unexpected argument` | an extra argument of another miner is still in the flight sheet | remove it; the options are listed above |
| nothing at all, "Miner screen is not running" | the miner name of the flight sheet is not the folder of the package | let HiveOS fill the name from the URL (`keryx-miner-supr-modern`, `-legacy` or `-amd`) and install again |

Coming from the official keryx-miner package: use a new flight sheet (other miner name, the pool URL
with `stratum+tcp://` or `stratum+ssl://` in front, wallet field `%WAL%.%WORKER_NAME%`), and leave the
extra arguments empty for the first start. The scripts of this package find their own folder and set
`HOME` when HiveOS starts them without one.
