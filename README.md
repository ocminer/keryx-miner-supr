# keryx-miner-supr

Suprnova fork of the [keryx-labs/keryx-miner](https://github.com/keryx-labs/keryx-miner) GPU miner.

**v0.19.6 AMD speed:** Radeon VII, Radeon Pro VII and Instinct MI50 mine up to 20 % faster (Radeon Pro VII 574 -> 679 kH/s, Instinct MI50 576 -> 690 kH/s on tier 0). NVIDIA and other AMD cards unchanged.

**v0.19.5 AMD fix:** rigs with an integrated GPU or with more than eight AMD cards start mining at once; a card that cannot start no longer holds back the others with `--wait-ready`. NVIDIA unchanged.

**v0.19.4 speed:** GTX 1080 Ti 361 -> 587 kH/s at 250 W (legacy package; the same kernel serves GTX 16, RTX 20 and Tesla V100), CMP 170HX 2.10 -> 2.54 MH/s, A100 80GB 3.83 -> 4.05 MH/s, all on the pool at tier 0 against v0.19.3 on the same card and settings. RTX 30 / 40 / 50 keep their speed and reach their best start-up setting on every start.

**v0.19.3 packaging:** the HiveOS, SMOS and mmpOS packages work under any folder name, set `HOME` when it is missing, include `libgomp.so.1` as a fallback and print plain start-up lines when the NVIDIA driver is older than the package line (modern 575, legacy 550), when GTX 10 / Tesla V100 cards meet the `modern` package or when the disk is nearly full; see [the flight-sheet guide](hiveos/FLIGHT_SHEET.md). The miner itself is that of v0.19.2 (SuprRigs reporting, faster start, NVIDIA +0.4 % to +1 %).

**v0.19.1 faster AMD & NVIDIA mining:** performance update on top of v0.19.0 with full **H19 "First Contact"** hard-fork compatibility (mandatory before mainnet DAA **189,350,000**). Live-pool speedups vs v0.19.0 (`--very-light`): AMD **+9.9% to +31.2%** (RX 9070 XT `1.425 → 1.870 MH/s`, RX 7600 XT `525.5 → 654.4 kH/s`, RX 7900 XTX `1.415 → 1.705 MH/s`, Instinct MI50 `548.2 → 602.6 kH/s`), NVIDIA **+0.6% to +5.4%** (A100 80GB `3.638 → 3.835 MH/s`, RTX 3070 `1.570 → 1.594 MH/s`, RTX 5060 Ti `1.585 → 1.607 MH/s`, RTX 5080 `3.400 → 3.440 MH/s`, RTX 5090 `6.273 → 6.344 MH/s`, RTX 5070 Ti `3.118 → 3.147 MH/s`, RTX 4070 Ti SUPER `2.426 → 2.440 MH/s`), and up to **5.4x** faster share proof construction on x86_64. AMD users must install every file from the package (updated Vulkan libraries are required); NVIDIA CUDA inference engines are unchanged from v0.19.0. [Details](CHANGELOG.md).

**v0.19.0 H19 "First Contact" upgrade:** compatible with keryx-node **v1.7.0**; mandatory before
mainnet DAA **189,350,000** (expected Saturday 2026-12-26 around 14:00 UTC; testnet: **3,000**).
From the gate v0.18.5 and older produce invalid work on every tier. There are nine tiers from the
gate: t0 Kev-4B and t1 GLiDE-9B keep their models, t2 is Gemma-4-26B-A4B in a new quantisation
(IQ3_M), t3 is the new decision model Cerno-27B, t4 Inkling-2-Mini (Q6_K), t5 the new 48 GB class
with Qwen4-35B-A3B, t6 Ling-3.2-air, t7 GLM-5.3-Flash, t8 DeepSeek-V4.1-Flash-1214. **The flags of
the three largest card classes moved:** the 80 GB class is now `--very-ultra` (t6), the 96 GB class
`--max` (t7), the 141 GB class `--very-max` (t8); `--ultra` (t5) is the new 48 GB class. Rigs that
pin one of these flags must change it when they install v0.19.0; rigs on automatic selection need
no change. Until the gate the miner mines the H18 lineup and downloads its tier's H19 model in the
background; at the gate each NVIDIA card changes model in the running process (89 to 237 s without
shares on tiers 2 to 5 in our runs; tiers 0 and 1 mine through). Keep the model directory on a
local disk: the change reads the whole new model file. Tested on cards on tiers 0 to 5 (pool mode
on all six, solo requests on four of them); tiers 6 to 8, AMD cards under H19 rules, Windows and
macOS hardware and the legacy line on Pascal / Volta cards were not run. AMD: t0 and t1 are expected to mine through the gate,
t2 is not qualified.
[H19 lineup, flag changes, switch and validation details](docs/H19.md).

**v0.18.5:** audit openings and qualification work on pools that send the whole previous
opening with an attention phase (NODVEXA). **v0.18.4:** a pool request that arrives while an audit opening is being replayed is answered
at once instead of being refused as busy (the opening is rebuilt afterwards), and the NVIDIA modern
engine runs on B200 / GB200 cards. **v0.18.3:** H18 tier t7 (DeepSeek-V4.1-Flash) answers pool chat requests; before, a t7 card
stopped mining after its first pool probes. A restart no longer downloads retired pre-H18 models. **v0.18.2:** the four fixes of upstream keryx-miner v0.6.3 for every card, H18 tier t2 on AMD
cards, and a fix for audits of t0/t1 answers on AMD. **v0.18.0 H18 upgrade:** compatible with keryx-node **v1.6.9**; mandatory for
mining after mainnet DAA **171,205,000** (expected Saturday 2026-12-05 around
14:00 UTC; testnet: **3,000**). From the gate there are eight tiers with new
models: t0 Kev-4B, t1 GLiDE-9B, t2 Gemma-4-26B-A4B, t3 Inkling-2-Mini, t4
Qwen3.8-27B-TURBO, t5 Ling-3.2-air, t6 GLM-5.3-Flash, t7 DeepSeek-V4.1-Flash.
t0 and t1 are decision models; t2..t7 serve chat. Until the gate the miner
mines the current lineup as v0.16.9 and downloads its tier's H18 model in the
background; at the gate each NVIDIA card swaps model without a restart. Linux
NVIDIA (modern and legacy) supports H18. AMD cards mine H18 tiers t0 (Kev-4B),
t1 (GLiDE-9B) and, from v0.18.2, t2 (Gemma-4-26B-A4B, 24 GB cards), answer
requests and their audits, and change lineup at the gate by restarting
themselves; an AMD card on a higher tier mines t2 from the gate. Use v0.18.2
on AMD: v0.18.1 fails about 1 in 100 audits of a t1 answer.
Windows NVIDIA is built by CI from the same source; H18 was not run on Windows hardware.
[H18 lineup, switch and validation details](docs/H18.md).

**v0.16.0 H16 upgrade:** compatible with keryx-node **v1.6.7**. Normal mining
continues until mainnet DAA **147,000,000**, then the miner automatically switches
to the H16 rules (testnet: **180,000**). Every tier uses 200 MiB less context-pad
memory after activation. Solo mode includes the new awaited-request RPC,
coordination between rigs sharing an address, and reconnect recovery.
[H16 compatibility and validation details](docs/H16.md). Final miner proofs
passed node 1.6.7's unmodified consensus verifier across the H16 boundary and
reorgs. Solo testing accepted 1,016 pre-H16 blocks and recovered after two
forced connection drops.

**v0.16.9 compressed pool traffic:** job headers and proofs can travel
zstd-compressed between miner and pool. On krx.suprnova.cc a job header that
took 25,546 bytes as hex arrived in 1,617; across 44 mainnet headers the
compressed form is 5.6% of the hex form. Proofs are 8–11% smaller than base64.
Pools without the extension are served exactly as before, and the miner falls
back by itself. Mining kernels, consensus and inference are unchanged.
[Details](docs/STRATUM_ZSTD.md).

**v0.16.8 faster AMD mining:** the AMD Vulkan H16 walk resolves tile addresses
through a self-checked bucket table, computes one modulo per step and may use
larger dispatches on Linux. Measured against v0.16.7 at the same power limit:
RX 7900 XTX 1.225 → 1.502 MH/s (**+22.6%**, 350 W), RX 7600 XT 0.442 → 0.506
(**+14.6%**, 155 W), Instinct MI50 0.439 → 0.461 (**+5.0%**, 150 W). NVIDIA
kernels and all consensus/inference behaviour are unchanged.
[Details](CHANGELOG.md).

**v0.16.7 large private prompts:** CUDA and Vulkan now use upstream v0.6.2's
one-time context-overflow retry for traced requests, preserving the original
request length and audit identity. Both pool and solo paths retain upstream's
bounded compressed-prompt decoder. Pools should forward the original opened
bytes and remove any obsolete 64 KiB limit on *inflated text*. Valid dispatches
that cannot be served return error 46 when the pool supplies an id.
[Prompt handling and pool integration](docs/PRIVATE_PROMPTS.md).

**v0.16.6 AMD H16 repair:** each selected AMD GPU must pass its own Vulkan
inference self-test before mining. Only the card serving an inference request
or audit pauses; it resumes afterwards while other cards continue mining. The
same resident model serves inference and mining on each card. Install the
complete AMD package with its matching Vulkan engines, including the pre-AVX
variant for older CPUs.

The RX 5600/5700 compatibility path is **experimental pending physical RDNA1
testing**. Cards missing from Vulkan, or failing their own inference check,
stay paused with a diagnostic. The v0.16.5 integer-dot inference fix is retained.
See [AMD Vulkan operation and compatibility](docs/AMD_VULKAN_INFERENCE.md).
Windows GPU execution and ten-card rigs have not been qualified. Existing
performance tables below retain their original versions and workloads.

**v0.16.4:** pool-forwarded compressed private prompts are inflated before
inference, exactly like the solo path, and `stratum+ssl://` TLS pool connections
are supported (port 4405 on suprnova). Mining and inference engines are unchanged
from v0.16.3.

**v0.16.3 solver tuning:** faster per-card H16 kernels for NVIDIA and AMD.
Matched tier-0 development runs measured **+4.91%** on RTX 5090 at 420 W,
**+78.00%** on RX 7900 XTX, **+55.02%** on RX 7600 XT and **+62.48%** on MI50.
Full-power RTX 5090, RTX 5080 and RTX 3070 retained their previous fastest kernel
and were within 0.1% of v0.16.2. See the [complete measurements and
qualification limits](docs/benchmarks/2026-11-08-h16-platform.md).

## Build coverage

NVIDIA packages include dedicated worker code for Blackwell and datacenter
Ampere, plus the modern PoM walk's CUDA 13.4 fatbin with native sm_75–sm_121
images and compute_75/compute_80 PTX fallbacks. The legacy package uses CUDA
12.4 for older supported cards. Keep each package's runtime and inference
libraries beside its executable; the two build lines have different driver
requirements.

## Performance

The PoW is **Proof-of-Model**, a data-dependent walk over model weights and, from
H15, a context pad. Hashrates are in **MH/s**. Performance depends on the model
tier and hardware.

### v0.19.1 (measured on live pool, `--very-light`, vs v0.19.0)

#### AMD GPUs

| Card | v0.19.0 | v0.19.1 | Gain |
|---|---:|---:|---:|
| RX 9070 XT | 1.425 MH/s | **1.870 MH/s** | **+31.2%** |
| RX 7600 XT | 525.5 kH/s | **654.4 kH/s** | **+24.5%** |
| RX 7900 XTX | 1.415 MH/s | **1.705 MH/s** | **+20.5%** |
| Instinct MI50 | 548.2 kH/s | **602.6 kH/s** | **+9.9%** |

#### NVIDIA GPUs

| Card | v0.19.0 | v0.19.1 | Gain |
|---|---:|---:|---:|
| A100 80GB | 3.638 MH/s | **3.835 MH/s** | **+5.4%** |
| RTX 3070 | 1.570 MH/s | **1.594 MH/s** | **+1.5%** |
| RTX 5060 Ti | 1.585 MH/s | **1.607 MH/s** | **+1.4%** |
| RTX 5080 | 3.400 MH/s | **3.440 MH/s** | **+1.2%** |
| RTX 5090 | 6.273 MH/s | **6.344 MH/s** | **+1.1%** |
| RTX 5070 Ti | 3.118 MH/s | **3.147 MH/s** | **+0.9%** |
| RTX 4070 Ti SUPER | 2.426 MH/s | **2.440 MH/s** | **+0.6%** |

Share proof construction on x86_64 is up to **5.4x** faster than v0.19.0.

### Earlier releases (historical)

The solver included in **v0.16.3** was measured against the frozen **v0.16.2**
build on 2026-11-08. These matched development runs use **H16 tier 0
(Qwen3.5-9B)**; the figures are not a new benchmark of every release package.

| Platform | GPU | Power limit | v0.16.2, MH/s | New solver, MH/s | Gain |
|---|---|---:|---:|---:|---:|
| NVIDIA Blackwell | RTX 5090 | 420 W | 5.2208 | 5.4771 | **+4.91%** |
| NVIDIA Blackwell | RTX 5090 | 600 W | 6.2054 | 6.2035 | Neutral |
| NVIDIA Blackwell | RTX 5080 | 360 W | 3.3953 | 3.3985 | Neutral |
| NVIDIA Ampere | RTX 3070 | 240 W | 1.5696 | 1.5693 | Neutral |
| AMD RDNA 3 | RX 7900 XTX | 272 W | 0.6149 | 1.0945 | **+78.00%** |
| AMD RDNA 3 | RX 7600 XT | 155 W | 0.2874 | 0.4456 | **+55.02%** |
| AMD Vega 20 | Instinct MI50 | 150 W | 0.2721 | 0.4421 | **+62.48%** |

The full-power 5090, 5080 and 3070 retain their previous fastest CUDA kernel;
changes below 0.5% are treated as measurement noise. Kernel selection follows a
correctness check and warmed timing on each card. AMD also tunes the dispatch
batch for its card and model.

Final Linux package validation passed H16 mining, inference, attention, custody,
restart and replay on RTX 5090 and RX 7900 XTX. The live post-H16 NVIDIA pool
check accepted **75 shares with 0 rejects**. This is compatibility validation,
not an additional matched performance comparison. Windows GPU execution was
not tested.

[Full methodology, clocks, measured power, CPU use and qualification limits](docs/benchmarks/2026-11-08-h16-platform.md).
The historical results below retain their original workload and version labels.

The solver improvements included in v0.16.0 were measured on 2026-11-05 with
H15 jobs. These matched A/B/B/A runs compare development build `2139c28`
(CPU/IPFS fix already applied) with `ca3bc3c` (exact fast solver), on the same card
and settings. They are development measurements, not a new H16 network benchmark.

| GPU | Tier | Power limit | Before, MH/s | After, MH/s | Gain |
|---|---:|---:|---:|---:|---:|
| RTX 5090 | 3 | 600 W | 5.1816 | 5.3779 | +3.79% |
| RTX 5090 | 3 | 420 W | 3.7606 | 3.8975 | +3.64% |
| RTX 5080 | 2 | 360 W | 3.3023 | 3.3236 | +0.64% |
| RTX 5070 Ti | 2 | 300 W | 2.7874 | 2.8426 | +1.98% |
| RTX 3070 | 0 | 240 W | 1.2191 | 1.2744 | +4.54% |

Each arm ran for 120 seconds after readiness, excluding its first 40 seconds.
The jobs used a loopback test pool; the rates do not establish real pool acceptance.
Different tiers perform different work. Later matched development measurements
added +5.15% on CMP 170HX at 200 W and +0.70% on RTX 3070 at 240 W relative to
the preceding solver candidate; see [the separate cache measurements and their
qualification limits](docs/benchmarks/2026-11-05-h15-cmp-cache.md).
The older figures below retain their original version and workload labels.

Measured **2026-08-25 on v0.11.13**, one card at a time on an otherwise idle rig (every other miner
stopped and verified stopped), stock clocks unless noted, each row pool-verified with **0 rejects**:

| GPU | Tier (AUTO) | Hashrate | Power | Efficiency |
|---|---|---|---|---|
| RTX 5090 | Kimi-Linear-48B | **5.47 MH/s** | 601 W | 9.1 kH/s/W |
| RTX 5080 | Gemma-4-12B | **3.00 MH/s** | 376 W | 8.0 kH/s/W |
| RTX 5070 Ti | Gemma-4-12B | **2.69 MH/s** | 341 W | 7.9 kH/s/W |
| RTX 4070 Ti SUPER | Gemma-4-12B | **2.15 MH/s** | 284 W | 7.6 kH/s/W |
| CMP 170HX | Kimi-Linear-48B | 1.76 MH/s | 213 W | 8.3 kH/s/W |
| RTX 3070 | Qwen3.5-9B | **1.35 MH/s** | 249 W | 5.4 kH/s/W |

Efficiency sweet spots (2026-10-01 core-clock sweeps, see [BENCHMARKS.md](BENCHMARKS.md); production miner running, caps untouched):

| GPU | Setting | Hashrate | Power | Efficiency | vs stock |
|---|---|---|---|---|---|
| RTX 5090 | stock, full cap (no underclock helps) | 5.27–5.97 MH/s | 572–600 W | 9.2–9.95 kH/s/W | cooling is the lever, not clocks |
| RTX 3070 | core lock 1300 MHz (`nvidia-smi -lgc 0,1300`) | 1.33 MH/s | 154 W | 8.66 kH/s/W | 93 % hashrate, 64 % power, +44 % |
| CMP 170HX | core lock 1000 MHz (`nvidia-smi -lgc 1000,1000`) | 1.91 MH/s | 154 W | 12.42 kH/s/W | 80 % hashrate, 62 % power, +29 % |

The walk is over the model, so **cards on different tiers are not doing the same work** — compare
within a tier. The CMP 170HX row is heat-limited (85 °C, clocked to 1200 MHz); the same card measured
1.95 MH/s before it heat-soaked. The RTX 3070s carry a +250 MHz core offset.

Since v0.11.13 each distinct GPU/model profile **benchmarks itself once** and caches the result in
`~/.keryx/v4tune.json`, so it uses the walk kernel and grind batch that are actually fastest on that
GPU rather than a one-size-fits-all default. Identical cards in one process share that single
measurement in memory. Rigs with more than four installed GPUs tune at most four distinct profiles
at once in a rolling window; small rigs remain serialized for cleaner measurements. It costs a few
seconds on the first grind of a new profile and is free after that (`KERYX_POM_V4_AUTOTUNE=0`
disables it, `=force` ignores disk and re-measures each distinct profile once). Blackwell (`sm_120+`)
stays on the proven classic/tensor-core/chaseless candidate set; experimental sidecar candidates are
skipped unless `KERYX_POM_V4_SIDECAR=1` is explicitly set for validation. This is worth real
hashrate: an RTX 5080 gains ~4% over the previous SM-derived batch, while a 46-SM RTX 3070 keeps the
smaller batch that suits it. The tensor-core walk wins on every card tested, including Ampere
(RTX 3070: 1.35 MH/s vs 0.84 MH/s on the classic walk).

Per-card detail, the full batch sweeps behind those choices, and the historical pre-relaunch numbers:
[BENCHMARKS.md](BENCHMARKS.md) — PRs with your own cards welcome.

### Setting the batch by hand: `--intensity`

If you would rather pin the grind batch than let the card measure itself, `--intensity` works the way
cgminer and sgminer users expect — **batch = 2^intensity nonces** — and takes one value per card,
comma-separated:

```bash
# GPU0 and GPU1 at 2^18 = 262144 nonces, GPU2 at 2^16 = 65536
keryx-miner-supr -a <addr> -s <pool> --intensity 18,18,16
```

Positions follow the cards **this process mines**: with `--cuda-device 2,3` the first value is GPU2.
An empty slot (`--intensity 18,,16`) leaves that card on autotune, and any card you do not list keeps
autotuning. A card you *do* list is not benchmarked at all — you have made the decision.

Higher is not automatically better. On an RTX 5080 the measured optimum is 64512 (intensity ~16);
forcing intensity 17 gives 2.95 MH/s against the autotuned 2.99. One launch also has to finish well
inside a ~100 ms block window, or the batch lands on a stale job.

The batch is **capped to what the card's free VRAM can back** (the walk keeps two offset buffers of
`batch × 256 × 4` bytes). An unattainable intensity is clamped with a warning rather than honoured:

```
PoM[gpu0]: batch 262144 needs 512 MiB of offset buffers, which does not fit this card's free VRAM
           — capped to 37632. A batch this size starves the model and can poison the card's CUDA
           context; lower --intensity (or free VRAM) to use it.
```

That guard is not cosmetic — on an 8 GB card, an oversized batch does not just run slowly, it can
leave the GPU with a poisoned CUDA context that takes inference down with it.

### Mining for inference only: `--only-inference`

For rigs that want OPoI inference rewards and treat PoW as a formality. The walk drops to the
smallest batch with an idle pause between launches, and **stops completely while a request is being
served**, so the card answers at full speed and then goes back to a trickle:

```bash
keryx-miner-supr -a <addr> -s <pool> --only-inference
```

Measured on an RTX 5080 (same card, same model tier):

| mode | hashrate | power | temp |
|---|---|---|---|
| normal | 2.99 MH/s | 400 W | 70 °C |
| `--only-inference` | 32 kH/s | **58 W** | 41 °C |

About 14% of the power, and the card sits cool and idle waiting to serve. Tune the idle share with
`KERYX_ONLY_INFERENCE_DUTY_MS` (default 250 — raise it to mine even less, set 0 to mine flat out
between requests). The no-share wedge supervisor is disabled in this mode, since a rig that is
deliberately barely hashing would otherwise be restarted every 10 minutes for not finding shares.

### Setting environment variables on Windows

Any `KERYX_*` variable goes in the `.bat` file that starts the miner, one `set` line **before** the
miner command (no spaces around the `=`):

```bat
@echo off
set KERYX_POM_V4_AUTOTUNE=force
set KERYX_ONLY_INFERENCE_DUTY_MS=500
keryx-miner-supr.exe -a <addr> -s <pool>
pause
```

In PowerShell (`.ps1`) the same thing is `$env:KERYX_POM_V4_AUTOTUNE = "force"` before the call.
Setting a variable in a `cmd` window with `set` only affects that window, so put it in the start
script rather than typing it once.

## Build

```bash
# NVIDIA development build (modern sm_75+; static CUDA worker + CUDA PoM backend).
# The protected, committed PoM fatbin supplies native sm_75–sm_121 images.
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_PATH=/usr/local/cuda-12.8 CUDA_COMPUTE_CAP=75
cargo build --release --features static-cuda,pom-cuda

# AMD/OpenCL development build. Shippable AMD packages must instead use
# hiveos/build-amd-glibc.sh so the mandatory Vulkan GPU-inference route is included.
cargo build --release -p keryxopencl
cargo build --release --bin keryx-miner-supr --features pom-opencl
```

The miner has one compile-time PoM backend. Do not combine the CUDA and OpenCL worker plugins
beside one post-fork host. Use the vendor-specific packaging flows in [`hiveos/README.md`](hiveos/README.md),
which also require the matching GPU inference engine; CPU inference is a deprecated,
explicit emergency fallback and is not a release route.

Or skip building entirely — the release page ships two prebuilt lines:

- **modern** — sm_75+ (RTX 20-series/Turing and newer, native sm_120 for RTX 50xx, native sm_100 for B200/GB200); driver 575+.
  It carries **no Volta kernels** (its CUDA 13 toolchain cannot target sm_70): a **Tesla V100 /
  Titan V / Quadro GV100 must use the legacy line**, whatever driver is installed.
- **legacy** — sm_61+ : **GTX 10-series (1080 Ti)**, **Tesla V100/Volta**, CMP 100-210, Turing and
  newer; driver 550+. Pascal is covered by this line, so there is no separate `pascal` download.

Windows AMD users should download `keryx-miner-supr-windows-amd.zip`. It includes the OpenCL
mining worker and both variants of the in-process Vulkan inference engine; keep every extracted
file together and install a current AMD graphics driver. CPU inference is not used by default.

**AMD mining and inference on the same card.** The Vulkan engine shares one resident model
between mining, inference and audit replay. Mining pauses while an inference or audit request runs,
then resumes on that card. The H15 context pad is released for inference and rebuilt when mining
resumes. Keep the miner and its bundled Vulkan libraries together when upgrading.

Vulkan mining is selected automatically on MI50/MI60, RDNA2, RDNA3 and RDNA4 cards. Leave
`KERYX_ZERO_DUP` and `KERYX_POM_BACKEND` unset for normal use. `KERYX_ZERO_DUP=off` disables
model sharing and may reserve the inference card. `KERYX_POM_BACKEND=opencl|vulkan` overrides
the mining backend on cards that do not host inference; the OpenCL-only path does not support
H15 context-pad jobs. RDNA1 (RX 5600/5700) remains excluded from Vulkan mining because of a
known buffer-address driver hang. These cards are not qualified for H15 mining by this release.

**AMD and H19.** v0.19.0 was built and host-tested for AMD and was not run on an AMD card under
H19 rules; the AMD engine is the one of v0.18.5. t0 (Kev-4B) and t1 (GLiDE-9B) keep their models
and are expected to mine through the H19 gate (mainnet DAA 189,350,000) without a restart. The t2
model file changes at the gate: the miner restarts itself and loads the new file as at the H18
gate, but traced inference with that file was not run on any AMD card, so **t2 on AMD is not
qualified for H19**. Pin an AMD miner that mines t2 today (24 GB cards) to `--light` (t1) before the gate to stay on
a tier that keeps its model. t3 and above are not served on AMD, as before. See [docs/H19.md](docs/H19.md#amd).

**AMD and H18.** AMD cards mine the H18 tiers t0 (Kev-4B, 8 GB class), t1 (GLiDE-9B, 12 GB
class) and, from v0.18.2, t2 (Gemma-4-26B-A4B, 24 GB cards) and answer their requests and audits. The
H18 models of t3 and above are not served on AMD yet: a card on such a tier (pinned, forced or
automatic) mines t2 from the gate. All cards of an AMD miner load one model: the miner takes t2 only
when every card it runs has at least 23,000 MiB of VRAM and mines t1 otherwise, so a 24 GB card
beside smaller cards needs a miner process of its own to mine t2. The AMD backend keeps one model per process, so at the H18 gate (mainnet DAA
171,205,000) the miner restarts itself and loads the H18 model, which it downloaded in the
background; expect about two minutes without shares. On Linux the restart happens in place. On
Windows the miner exits with code 75 and the bundled `start.bat` starts it again. See
[docs/H18.md](docs/H18.md).

The earlier v4 measurements below are historical and are **not H15 hashrates**: RX 7600 XT
0.58 MH/s, RX 7900 XTX 1.44 MH/s and MI50 0.96 MH/s with shared Vulkan weights.
The v4 kernel controls (`KERYX_VK_WALK_MODE` and `KERYX_VK_WALK_NPG`) do not select the H15
context-pad kernel. H15 mining uses bounded dispatches so inference can take over promptly.

**GTX 1080 Ti / Pascal notes.** Validated on a real 1080 Ti (sm_61, driver 550): the PoM walk is
byte-exact (host↔GPU lockstep + H10 seed tests pass), pool shares are accepted, and solo mining
against keryxd v1.5.7 produced blocks the node accepted. Measured ~0.457 MH/s at ~249 W on the
tier-0 model. An 11 GB 1080 Ti fits tier 0 (`qwen3.5-9b`, 8 GB) with room for the walk; it cannot
hold the larger tiers, so pin it with `--tier very-light` if auto-select picks something too big.
From the H18 gate tier 0 is Kev-4B (8 GB class); neither H18 nor H19 was run on a 1080 Ti.
P100 (sm_60) is NOT supported — the walk needs `__dp4a` (sm_61+).

## Run

```bash
# No tier flag = AUTO: every GPU loads the heaviest model its VRAM can hold.
LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64 \
  ./keryx-miner-supr \
    -a keryx:<your_mining_address>.<worker_name> \
    -s stratum+tcp://krx.suprnova.cc:4401
```

For an encrypted pool connection use `stratum+ssl://` (also accepted: `stratum+tls://`), on
suprnova port 4405: `-s stratum+ssl://krx.suprnova.cc:4405`. The certificate is checked against
the public root certificates built into the miner (no system OpenSSL needed); `--pool-ca-file
<pem>` adds an extra certificate authority for a private pool. `--backup-pool` accepts both
schemes.

**Compressed pool traffic.** The miner asks every pool for zstd-compressed job headers and sends
zstd-compressed proofs to pools that accept them. A pool that offers neither is served exactly as
before (hex job headers, base64 or hex proofs), and the miner falls back by itself if a pool
mishandles either. `--no-notify-zstd` and `--no-proof-zstd` (or `KERYX_NOTIFY_ZSTD=0`,
`KERYX_PROOF_ZSTD=0`) switch the two off. Details: [docs/STRATUM_ZSTD.md](docs/STRATUM_ZSTD.md).

Add `--cuda-device N` to run a single GPU, a tier flag (`--very-high`, …) to pin all cards to one tier, or `--force-model` to set a model per card (see [Model tiers](#model-tiers) below).

### Inference on multi-GPU rigs

On NVIDIA/CUDA, inference pauses and drains only the GPU serving the request. Other cards keep
hashing and receiving new pool or solo templates. The serving card resumes on the current job when
generation finishes. Its walk remains paused during generation/model changes to protect the shared
model buffers. OpenCL/Metal retain their existing backend-wide pause.

Use `--inference-cards 2` to restrict inference to CUDA ordinal 2; the other cards remain PoW-only.
This works on identical-GPU rigs too. On mixed rigs, the allowed card(s) must be able to serve every
advertised model. Ordinals refer to the GPUs visible to this process, so `CUDA_VISIBLE_DEVICES` can
change the numbering. An explicit restriction also bounds failover; startup logs show the allowed set.

For a rig with limited system RAM, use `--low-ram --no-resident-tree`. Low-RAM mode serializes model
staging and inference loads and implies `--wait-ready`, holding mining and capability declaration
until every card is set up. Slow installs and concurrent self-tests defer without withdrawing the
model, demoting its tier, or moving inference to another card. A real load/generation failure still
requires recovery before the model can be advertised.

The Kimi-48B GGUF (tier 4 before H18) is about 28 GiB; the H19 tier-4 file is about 23 GB and the
tier-5 model is 38.2 GB plus a 21.8 GB table file. A host with less RAM may stream it successfully but will have
slower cold starts and reloads because the file cannot stay cached. Avoid `--resident-tree` on such
hosts; it adds a much larger RAM requirement. The 30-second CUDA walk-drain guard is a GPU safety
limit, not a model-loading deadline: an installer that already owns the card now returns busy
immediately and is allowed to finish.

Model-header checks use buffered reads and skip duplicate assigned models, keeping readiness polls
from flooding the disk with tiny reads and delaying pool messages on multi-card rigs.

### Interactive Matrix dashboard

When standard input, output, and error are all attached to a real terminal, the miner opens its
interactive dashboard automatically. The dark green Matrix-style presentation is deliberately
lightweight: only borders, titles, and a small allowlist of static labels animate. Hashrates,
temperatures, balances, endpoints, warnings, and other live values are never altered.

The overview keeps the information a miner needs on one screen:

- connection mode and health, runtime, current job, difficulty, shares, and SOLO blocks;
- the Keryx logo, `powered by krx.suprnova.cc`, per-GPU hashrate, temperature, fan, power, clocks,
  VRAM, efficiency, and accepted/rejected work;
- GPU inference readiness, active work, queue depth, served/failed/delivered counters, latency, and
  total PoW pause time;
- in SOLO mode, the escrow claim worker heartbeat, claim activity, pending/accepted/lost outputs,
  claimable/claimed KRX, persistence health, and service-bond state;
- a bounded, sanitized event stream. Private payout identities, credentials, local paths, request
  identifiers, and transaction identifiers are not shown in the dashboard.

Controls are shown in the footer: `1`/`2`/`3` select Overview, GPUs, or Inference; arrow keys move
between pages and scroll events; `L` expands the event view; `M` toggles motion; `?` opens help;
press `Q` twice deliberately to quit. `Ctrl-C` also exits after restoring the terminal.

Use `--no-tui` for HiveOS, mmpOS, Docker, log collectors, or the original line-oriented output.
The supplied headless launchers add it automatically. The dashboard also stays off when streams are
redirected, `TERM=dumb`, or `KERYX_TUI=off`. Set `KERYX_TUI_MOTION=off` to keep the dashboard but
disable animation, or `NO_COLOR=1` for monochrome rendering.

### Overclocking & power control (built in — no external tool needed)

The miner applies per-GPU clock locks, power limits and fan speed itself via NVML,
straight from the command line. The short aliases match the names other miners use:

| What | Flag (alias) | Example |
|---|---|---|
| Lock core clock (MHz) | `--cuda-lock-core-clocks` (`--gpu-clock`) | `--gpu-clock 2400,2400` |
| Lock memory clock (MHz) | `--cuda-lock-mem-clocks` (`--mem-lock`) | `--mem-lock 9500,9500` |
| Power limit (W) | `--cuda-power-limits` (`--power-limit`) | `--power-limit 450,450` |
| Fan speed (%) | `--cuda-fan-speed` | `--cuda-fan-speed 80,80` |
| GPU monitor line every N s | `--cuda-monitor-interval` | `--cuda-monitor-interval 30` |

All are comma-separated **per GPU** (in `--cuda-device` order); if you pass fewer
values than GPUs, the last value applies to the remaining cards.

```bash
# 2-GPU rig: lock 2400 MHz core / 9500 MHz mem, 450 W and 80% fan on both
sudo LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64 \
  ./keryx-miner-supr \
    -a keryx:<your_mining_address>.<worker_name> \
    -s stratum+tcp://krx.suprnova.cc:4401 \
    --gpu-clock 2400,2400 --mem-lock 9500,9500 --power-limit 450,450 \
    --cuda-fan-speed 80,80
```

Notes:
- **Root is required** for clock/power/fan changes (plain NVIDIA driver rule — the
  same is true for `nvidia-smi -lgc/-pl`). Without root the miner logs the NVML
  error and keeps mining at stock settings.
- Fan control additionally needs the card in manual fan mode:
  `sudo nvidia-smi -i <id> -fcm 1` first (or the X/coolbits route on desktop rigs).
- These are **clock locks** (like `nvidia-smi -lgc/-lmc`), not offset-style OC. The
  locks persist after the miner exits — reset with `nvidia-smi -rgc -rmc` or reboot.
- On HiveOS/mmpOS you can keep using the OS-level OC instead; the flags simply give
  the same control on bare Linux without any external tool.

For **pool** mining, `-s` must be a full URL with the `stratum+tcp://` scheme — without it the miner treats the address as a keryxd node and speaks gRPC instead (see [Solo mining](#solo-mining--straight-to-your-own-keryxd-node-grpc)). Port MUST be embedded in the URL; the standalone `-p` flag is ignored when a scheme is present.

### Solo mining — straight to your own keryxd node (gRPC)

Point `-s` at the node instead of a pool. All three forms are equivalent:

```bash
# node on the same machine (127.0.0.1:22110 are the defaults — both flags optional)
./keryx-miner-supr -a keryx:<your_mining_address>

# node on another box in your LAN — any of these
./keryx-miner-supr -a keryx:<addr> -s grpc://192.168.0.2:22110
./keryx-miner-supr -a keryx:<addr> -s 192.168.0.2:22110
./keryx-miner-supr -a keryx:<addr> -s 192.168.0.2 -p 22110
```

`-s` takes the **host** and `-p` the **port** (`-p` is the port, *not* the pool password — that's
`--pool-password`). A `host:port` value or an explicit `grpc://host:port` URL works too — the miner
normalises all of them to `grpc://host:port` internally.

Whatever form you pass, the miner echoes the address it resolved at startup — check this line first if
a rig can't reach its node:

```
INFO keryx_miner_supr::cli] keryxd address: grpc://192.168.0.2:22110 (solo — mining direct to node)
```

(Pool mining logs `pool address: stratum+tcp://… (stratum)` instead.) A successful connection then
logs the node's version, and each block you find is submitted straight to it:

```
INFO keryx_miner_supr::client::grpc] Keryxd version: 1.3.2
INFO keryx_miner_supr::client::grpc] Registered for new template notifications
INFO keryx_miner_supr::pow] Found a block: 7b9d30fe… (Timestamp: …)
INFO keryx_miner_supr::client::grpc] block submitted successfully!
```

On the node side the same block appears as `Accepted N blocks …<hash>, N-1 via relay and 1 via
submit block`. Note that solo mining pays only whole blocks — expect long dry spells unless you have
significant hashrate.

#### ⚠️ Multiple rigs → one node: the node must listen on the network

**keryxd binds its gRPC port to `127.0.0.1` only by default.** A miner on a *different* machine will
therefore fail with:

```
ERROR keryx_miner_supr] Client closed with error … ConnectError("tcp connect error",
  Os { code: 111, kind: ConnectionRefused, message: "Connection refused" })
```

This is a **node** setting, not a miner bug — no miner flag can work around it. Start keryxd with:

```bash
keryxd --appdir=/path/to/keryx-data --utxoindex --rpclisten=0.0.0.0:22110
```

Then verify it is really listening on all interfaces (`0.0.0.0:22110`, not `127.0.0.1:22110`):

```bash
ss -tln | grep 22110
```

🔒 Only expose port 22110 to your own rig subnet (firewall / LAN-only). It is an unauthenticated RPC —
never open it to the internet.

Checklist when a rig can't reach the node:
1. `ss -tln | grep 22110` on the **node** box → must show `0.0.0.0:22110`, not `127.0.0.1:22110`.
2. From the **rig**: `nc -vz <node-ip> 22110` → must connect (else firewall/routing).
3. Miner log: the `keryxd address:` line must show the node's IP, and `Keryxd version: …` must follow
   shortly after. A repeating `ConnectionRefused` means 1 or 2 is still unmet.

*(The `keryxd address:` line requires v0.7.3+; in 0.7.2.x and earlier it was logged before the logger
was initialised and never printed.)*

### Model tiers

Heavier tiers earn more (higher tier-reward + higher OPoI inference-reward floor), so each card should
run the heaviest model its VRAM can hold. The tiers (lightest → heaviest):

The lineup changes at the **H19 gate** (mainnet DAA 189,350,000, expected Saturday 2026-12-26
around 14:00 UTC). Each job is mined with the lineup of its own DAA:

| Tier | Tier flag      | Model until the gate (H18 lineup) | Model from H19                     | VRAM class | Auto-select floor |
|------|----------------|-----------------------------------|------------------------------------|------------|-------------------|
| t0   | `--very-light` | Kev-4B (Q8_0)                     | Kev-4B (Q8_0), unchanged           | 8 GB       | ≥ 7 GB            |
| t1   | `--light`      | GLiDE-9B (Q8_0)                   | GLiDE-9B (Q8_0), unchanged         | 12 GB      | ≥ 11 GB           |
| t2   | `--tier t2`    | Gemma-4-26B-A4B (IQ4_XS)          | Gemma-4-26B-A4B (IQ3_M)            | 16 GB      | ≥ 15 GB           |
| t3   | `--high`       | Inkling-2-Mini (Q5_K)             | Cerno-27B (Q4_K_M)                 | 24 GB      | ≥ 22 GB           |
| t4   | `--very-high`  | Qwen3.8-27B-TURBO (Q8_0)          | Inkling-2-Mini (Q6_K)              | 32 GB      | ≥ 28 GB           |
| t5   | `--ultra`      | the tier-4 model                  | Qwen4-35B-A3B (Q8_0) + table file  | 48 GB      | ≥ 44 GB           |
| t6   | `--very-ultra` | Ling-3.2-air (IQ4_XS)             | Ling-3.2-air (IQ4_XS), unchanged   | 80 GB      | ≥ 76 GB           |
| t7   | `--max`        | GLM-5.3-Flash (IQ2_XXS)           | GLM-5.3-Flash (IQ2_XXS), unchanged | 96 GB      | ≥ 93 GB           |
| t8   | `--very-max`   | DeepSeek-V4.1-Flash (IQ2_XXS)     | DeepSeek-V4.1-Flash-1214 (IQ2_XXS) + table file | 141 GB | ≥ 135 GB |

**Changed in v0.19.0:** `--ultra` / `t5` is a new 48 GB class. The 80 GB class moved from `--ultra`
to `--very-ultra` (t6), the 96 GB class from `--very-ultra` to `--max` (t7), the 141 GB class from
`--max` to `--very-max` (t8). The new names apply as soon as v0.19.0 is installed, also before the
gate. A rig that keeps an old flag mines the class below its own: `--ultra` on an 80 GB card loads
the tier-4 model after the update and Qwen4-35B-A3B at the gate. Automatic selection is not
affected.

Tiers 0, 1 and, from H19, 3 are decision models: they answer on-chain decision requests (one score
per offered option) instead of generating text. Tiers 2 and 4–8 serve chat. From the gate every
tier holds a context of 65,536 tokens. In the validation runs tier 5 used about 41 GB of VRAM.

Before the gate the miner downloads its tier's H19 model in the background and pre-builds its
possession tree, so both models of the tier are on disk until the gate: plan the disk space for
both (new files: about 12 GB for t2, 16 GB for t3, 23 GB for t4, 38.2 GB plus a 21.8 GB table file
for t5). This needs a writable model directory and network access; a shared, read-only or offline
model directory must have the H19 model placed there before the gate. NVIDIA cards change model in
the running process at the gate; that reads the whole new file, so keep the model directory on a
local disk (from a network folder, on a host with less RAM than the file is large, the change can
take more than an hour instead of two to four minutes). AMD cards on t2 restart the miner at the
gate; see the AMD notes above.
Details: [docs/H19.md](docs/H19.md). The previous lineup change is described in
[docs/H18.md](docs/H18.md).

The tier flags of t0 to t4 are stable, but retired models are no longer mineable. The current models carry
a GGUF-embedded tokenizer, so only `model.gguf` is downloaded. Normal OPoI inference is GPU-only;
the CPU route is a deprecated, explicit emergency fallback and is planned for removal.

You can also pin one with `--tier <auto|t0..t8>`; the tier names (`very-light`, `light`, `default`,
`high`, `very-high`, `ultra`, `very-ultra`, `max`, `very-max`) are accepted as well. Tier 2 has no flag of its
own: use `--tier t2`.

### Model directory (`--model-dir`)

By default the miner looks for models in the `models/` folder **next to the miner binary** and downloads
missing ones there. `--model-dir <DIR>` points both the lookup **and** the downloads somewhere else — e.g. a
directory shared over the network so many rigs reuse ONE model store instead of each downloading 6-28 GB:

```
./keryx-miner-supr -a <wallet> -s stratum+tcp://pool:port --high --model-dir /mnt/share/keryx-models
```

Layout inside the directory is the usual `<DIR>/<Model-Name>/model.gguf` (exactly what the miner's own
downloads create — you can seed it by copying an existing `models/` folder). The directory is created if
missing. A **read-only** share works for pre-staged models — the miner warns at startup that downloads of
missing models would fail. The possession-tree cache (`pom-tree.bin`) is stored per model in the same
directory, so a shared store also skips the one-time index build on every rig after the first.

**HiveOS**: the bundled `h-run.sh` passes `--hiveos`, which defaults the model directory to
`/hive/miners/custom/models` — *outside* the versioned miner folder — so the 6-28 GB models **survive miner
upgrades** instead of being re-downloaded after every update. An explicit `--model-dir` in the flight sheet's
extra arguments overrides it; on a box without the HiveOS layout the flag falls back to the default with a
warning. Existing rigs upgrade seamlessly: on the first run with v0.9.4+ the model is re-downloaded once into
`/hive/miners/custom/models` (or copy it there yourself: `mkdir -p /hive/miners/custom/models && mv
<old-miner-dir>/models/* /hive/miners/custom/models/`) and every later upgrade reuses it.

**Keeping the escrow files across updates (solo miners)**: `escrow.key`, `escrow.cert` and
`escrow_state.json` default to the miner's working directory, which a HiveOS reinstall replaces
wholesale — taking your escrow identity and claim state with it. Point them somewhere persistent with
`--escrow-dir` (alias `--escrow-cert-dir`, or `KERYX_ESCROW_DIR`), exactly like `--model-dir` does for
models:

```bash
--escrow-dir /hive/miners/custom/keryx-escrow
```

The directory is created if it does not exist, and an `--escrow-key-file` / `--escrow-cert-file` /
`--escrow-state-file` given *with a path* still overrides it.

### Automatic per-card selection (default — recommended)

With **no tier flag**, the miner runs in **AUTO** mode. The CUDA build queries each GPU's VRAM
independently and loads the heaviest tier that fits that card. In a mixed NVIDIA rig, for example,
a 5090 can load tier 4 (Qwen3.8-27B-TURBO; Inkling-2-Mini Q6_K from H19) while 8 GB 3070s load tier 0
(Kev-4B) in the same process. The OpenCL
build currently selects one process-wide tier from its primary selected card; split unlike AMD
cards into separately device-scoped processes when they need different tiers. A single tier flag
(`--very-high`, `--tier high`, …) pins every card in the process to that tier.

### Forcing a model per card — `--force-model`

To override AUTO and assign specific models to specific cards, pass a **comma-separated list mapped to CUDA
device order**:

```bash
# GPU0 → very-high, GPU1 → light, GPU2 → default, GPU3 → high
--force-model very-high,light,default,high

# the same assignment by tier number
--force-model t4,t1,t2,t3

# force every card to the light tier (GLiDE-9B)
--force-model light,light,light,light

# pin only GPU0; every other card falls back to AUTO best-fit
--force-model very-high
```

Entries are `t0`..`t8` or the tier names (`very-light`, `light`, `default`, `high`, `very-high`,
`ultra`, `very-ultra`, `max`, `very-max`).
`--force-model`:
- is **positional** — entry *N* applies to CUDA device *N*;
- **auto-fills** any cards beyond the list with normal per-card AUTO best-fit;
- **overrides** `--tier` / `--light` / `--very-high` / AUTO; and
- **bypasses the VRAM-fit and download-availability checks** — it's a power-user knob, so forcing a model
  larger than a card's VRAM will OOM that card.

The miner blocks on model prefetch until every file in the chosen tier is local. Per-share OPoI `tag_fixed` MLP is baked into the binary; the LLM tier only affects optional AI-request task eligibility.

## Tuning knobs (environment variables)

All optional. The miner runs correctly with none of them set.

### Resident Merkle tree — `--resident-tree` (OFF by default)

The **resident tree** holds the full possession Merkle tree in RAM so the per-block proof is built by lookup instead of the optimized default sparse-checkpoint path. On a Threadripper 3970X with an 8,388,608-chunk test tree, the current sparse path measured **1.74–1.76 ms/proof** (down from 4.30–4.33 ms before the level-5 checkpoint/slab work), while the dense path measured **0.515 ms/proof**. The remaining latency reduction is mainly useful for **solo** mining, where releasing a proof sooner can win a chain race; pool proof construction is already overlapped with GPU grinding. The dense tree **costs a lot of RAM**: roughly `2 × N × 32 bytes` (about **12 GiB for the current tier-0 model**, tens of GiB at larger tiers) plus extra startup time.

**It is OFF by default.** You do not need to disable anything — if you don't pass the flag, it does not run. On a low-RAM rig (e.g. 8 GB) just leave it off.

| Control | Result |
|---|---|
| *(nothing)* | **OFF** — frugal on-disk proof build (default) |
| `--resident-tree` | ON — needs the RAM above |
| `--no-resident-tree` | Force OFF — wins even over a stray `KERYX_RESIDENT_TREE=1` env var |

At startup the miner logs which mode is active: `PoM resident tree: ON` or `PoM resident tree: off`.

**Turning it off if a flight sheet turned it on:** older setups enabled this with the environment variable `KERYX_RESIDENT_TREE=1` (still honored for back-compat). If you're stuck "on" and can't find where, just add **`--no-resident-tree`** to the command line — it overrides the env var. On HiveOS/mmpOS you can instead remove the `KERYX_RESIDENT_TREE=1` line from the miner's *Extra config / environment* field.

### Other tuning knobs

| Variable | Default | Effect |
|---|---|---|
| `KERYX_AI_BUSY_WAIT_MS` | 5000 | Pool AI requests: how long (1–30000 ms) to wait for a free card when every card serving the model is running another inference. After that the miner replies busy (error 46) so the pool can give the request to another rig. |
| `KERYX_INFERENCE_GPU` | auto | Pin OPoI inference to a specific CUDA ordinal (see note in *Automatic per-card selection*). |
| `KERYX_ZERO_DUP` | auto | AMD: share the inference model with Vulkan mining by default. `off` disables sharing and may reserve the inference card; `force` explicitly requests sharing. RDNA1 remains excluded. |
| `KERYX_POM_BACKEND` | auto | AMD mining workers: `opencl` or `vulkan`. Auto selects Vulkan on gfx906 and RDNA2/3/4. H15 requires Vulkan; the inference card's sharing policy remains separate. RDNA1 is excluded. |
| `KERYX_H18_STAGE=pre\|post` | auto | Forces the lineup staged at start: `pre` the current lineup, `post` the H18 lineup. Jobs are still mined by their own DAA. See [docs/H18.md](docs/H18.md). |
| `KERYX_H18_ACTIVATION_DAA` | unset | H18 gate override for isolated staging networks only. Never set it on mainnet. |
| `KERYX_H19_STAGE=pre\|post` | auto | Forces the lineup staged at start: `pre` the H18 lineup, `post` the H19 lineup. Jobs are still mined by their own DAA. See [docs/H19.md](docs/H19.md). |
| `KERYX_H19_ACTIVATION_DAA` | unset | H19 gate override for isolated staging networks only. Never set it on mainnet. |
| `KERYX_STALL_RESTART_SECS` | `600` | Seconds without an accepted share after which a mining miner exits with code 75 so that its launcher restarts it (minimum 60). Not active with `--only-inference`. A lineup that is being downloaded or loaded does not count. |
| `KERYX_SETUP_STALL_SECS` | `7200` | How long a lineup may be loading (for example the model change at a gate from a slow disk) before the load itself counts as stuck (minimum 600). New in v0.19.0. |
| `KERYX_NOTIFY_ZSTD=0` | on | Do not ask pools for zstd-compressed job headers (same as `--no-notify-zstd`). |
| `KERYX_PROOF_ZSTD=0` | on | Never submit zstd-compressed proofs (same as `--no-proof-zstd`); base64 or hex is used instead. |
| `KERYX_RESIDENT_TREE=1` | off | Back-compat equivalent of `--resident-tree` (the CLI flag is preferred; `--no-resident-tree` overrides it). |

## Roadmap

1. Replace the current process-wide (safe) AMD mining pause with verified per-card pause/resume once
   the OpenCL worker-to-PCI mapping and miner worker gate share one typed identity.
2. Remove the deprecated explicit CPU-inference emergency path after GPU-only field coverage is complete.
3. Self-host the model weights with the keryx-labs IPFS gateway retained as fallback.
4. Continue architecture-specific PoM tuning only behind byte-exact probes and a measured autotune gate.

## Credit

This fork is derived from [keryx-labs/keryx-miner](https://github.com/keryx-labs/keryx-miner) v0.3.2 (commit `317fcab` "New release v0.3.2: SALT v4 + escrow/channel perf"). Original upstream copyrights and licenses are retained.

Our original contributions in this revision are offered under the
[Keryx Miner Supr Source-Sharing License 1.0](LICENSE). Running the original
miner, including mining for profit, is permitted. Closed-source incorporation
of our covered code or kernels requires separate written permission.
Source-sharing derivatives must provide complete corresponding source, credit
ocminer / Suprnova, and link back to this repository.
[Scope, upstream licenses, earlier grants and the required credit](LICENSING.md).
