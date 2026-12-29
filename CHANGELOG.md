# Keryx Miner Supr v0.19.6 — Radeon VII, Radeon Pro VII and Instinct MI50 mine up to 20 % faster

AMD release on top of v0.19.5. NVIDIA mining and the NVIDIA inference engines are those of v0.19.5.
Full H19 "First Contact" compatibility as before.

## Highlights

- **Radeon VII class is faster.** Measured on our pool with the release packages, tier 0, same card
  and power limit, v0.19.5 against v0.19.6:

  | Card | v0.19.5 | v0.19.6 | Gain |
  |---|---|---|---|
  | Radeon Pro VII 16 GB (190 W) | 574 kH/s | 679 kH/s | +18 % |
  | Instinct MI50 (225 W) | 576 kH/s | 690 kH/s | +20 % |

  Nothing to set: the miner picks the faster path by itself at start.
- **HiveOS start message corrected.** On newer systems (for example Ubuntu 26.04) the AMD launcher
  printed "no AMD GPU visible to Vulkan" although the card worked. Mining was not affected; the
  message is right now.

## Notes

- Which package: `modern` = RTX 20 series and newer (driver 575 or newer), `legacy` = GTX 10 series,
  Tesla V100 and newer (driver 550 or newer), `amd` = AMD cards.
- NVIDIA users and RX 7000 / RX 9000 users on v0.19.5 do not need this update: their speed is the same.

# Keryx Miner Supr v0.19.5 — AMD rigs with an integrated GPU or more than eight cards start mining at once

Fix release for AMD rigs on top of v0.19.4. NVIDIA mining, the kernels and the inference engines are
those of v0.19.4; mining speed is unchanged. Full H19 "First Contact" compatibility as before.

## Highlights

- **Integrated GPUs are left out by themselves.** On a rig whose CPU has its own graphics (APU /
  iGPU), the miner now takes only the discrete cards when `--opencl-device` is not given, and says
  which device it skipped. Before, the integrated GPU could decide the model tier for the whole rig
  or keep the rig waiting. A machine with nothing but an integrated GPU still uses it.
- **`--wait-ready` no longer waits for a card that can never start.** A card without a matching
  Vulkan device was holding back all other cards for 15 to 45 minutes. Now the miner names that card
  once, leaves it out, and starts mining with the cards that are ready. It still waits if no card at
  all is ready.
- **Rigs with more than eight AMD cards:** Mesa older than 24.1 shows only eight cards to Vulkan. The
  miner now says so and tells you to update Mesa to 24.1 or newer (or use AMDVLK) to mine on every
  card.

## Notes

- Which package: `modern` = RTX 20 series and newer (driver 575 or newer), `legacy` = GTX 10 series,
  Tesla V100 and newer (driver 550 or newer), `amd` = AMD cards.
- NVIDIA users on v0.19.4 do not need this update.
- Tested on the pool with the release packages: RX 7900 XTX + RX 9070 XT in one process, RTX 3060 Ti,
  RTX 3070, RTX 5070 Ti, RTX 5080, GTX 1080 Ti. Not tested on hardware: a rig with an integrated GPU,
  a rig with more than eight AMD cards, Windows.

# Keryx Miner Supr v0.19.4 — Faster on GTX 10 series, CMP 170HX and A100

Speed release on top of v0.19.3. Full H19 "First Contact" compatibility as before; the inference
engines are those of v0.19.3.

## Highlights

All figures: tier 0, on the pool, the same card with the same power limit and clocks, v0.19.3
against v0.19.4.

- **GTX 10 series (`legacy` package):** GTX 1080 Ti `361 -> 587 kH/s` at 250 W (+63 %),
  `314 -> 505 kH/s` at 180 W (+61 %), `183 -> 239 kH/s` at 125 W (+31 %). The same kernel serves
  GTX 16, RTX 20 and Tesla V100 cards.
- **CMP 170HX:** `2.10 -> 2.54 MH/s` (+21 %) at the same core clock.
- **A100 80GB:** `3.83 -> 4.05 MH/s` (+5.7 %) at 300 W.
- **RTX 30 / 40 / 50:** the same speed as v0.19.3. Cards in a full x16 slot now reach their best
  start-up setting on every start (RTX 4070 Ti SUPER: 2.52 MH/s).
- **Checked on your card before use:** every new kernel is compared with the established one on
  the live job when the miner starts, and it is used only when it gives the same results and is
  faster. The miner log names the choice.

## Notes

- Which package: `modern` = RTX 20 series and newer (driver 575 or newer), `legacy` = GTX 10 series,
  Tesla V100 and newer (driver 550 or newer), `amd` = AMD cards. AMD mining is unchanged.
- The first start after the update tunes once more (about a minute).
- Tested on the pool: GTX 1080 Ti, RTX 3060 Ti, RTX 3070, RTX 4070 Ti SUPER, RTX 5070 Ti, RTX 5080,
  CMP 170HX, A100 80GB, RX 7900 XTX, RX 9070 XT. Not tested: GTX 16, RTX 20 and Tesla V100 cards,
  H100 / H200, Windows on hardware.

# Keryx Miner Supr v0.19.3 — HiveOS, SMOS and mmpOS packages that say why a rig does not start

Packaging release on top of v0.19.2. The miner, its kernels and its inference engines are built
from the sources of v0.19.2; mining speed is unchanged. Full H19 "First Contact" compatibility as
before.

## Highlights

- **The package works under any folder name.** The HiveOS / SMOS scripts find their own folder
  instead of relying on `/hive/miners/custom/<miner name>`.
- **Plain start-up lines** on the miner screen and in the miner log, before the miner's own output:
  an NVIDIA driver older than the package line was built for (modern: 575, legacy: 550), GTX 10
  series or Tesla V100 cards on the `modern` package (they need `legacy`), no NVIDIA card (AMD rigs
  need the `amd` package), less than 8 GB of free disk space for the models. The lines only
  inform; the miner is started in every case.
- **`HOME` is set** when the mining OS starts the miner without one.
- **`libgomp.so.1` is included** in the Linux packages (`lib/fallback/`) for system images
  that do not have it. It is searched last, so a rig's own copy is used when there is one.
- **Flight-sheet guide:** a table "The rig does not start: what to check first"
  (`hiveos/FLIGHT_SHEET.md`), including the steps when coming from the official keryx-miner package.

## Notes

- Which package: `modern` = RTX 20 series and newer (driver 575 or newer), `legacy` = GTX 10 series,
  Tesla V100 and newer (driver 550 or newer), `amd` = AMD cards.
- Tested: the HiveOS scripts under the usual and under a renamed folder, without `HOME`, with a
  simulated old driver and card list, and with the real miner on an RTX 3060 Ti (pool shares and
  an AI request accepted). Not tested: a real HiveOS image and a driver older than 575.

# Keryx Miner Supr v0.19.2 — Faster startup, NVIDIA speedups, and SuprRigs support

Performance and fleet-management release on top of v0.19.1. Retains full H19
"First Contact" compatibility.

## Highlights

- **SuprRigs fleet management support:**
  - Auto-discovers and reports live rig, share, and per-GPU telemetry to a
    SuprRigs master on the local network (without ever sharing payout addresses).
  - Supports `--suprrigs-host`, `--no-discover`, `--allow-master-control`,
    `--idle`, and `--master-relearn` for fleet visibility and remote
    start/stop/restart/job/tuning control.
- **Faster startup and model loading:**
  - Model verification on NVIDIA GPUs reduced from several seconds to under
    50 ms (`GLiDE-9B`: `4–6 s -> 21–37 ms`, `Inkling-2-Mini`: `6 s -> 45 ms`;
    RTX 5070 Ti warm startup `20 s -> 12 s`).
  - Faster multi-GPU startup and AMD Linux initialization (`RX 7900 XTX`
    `--very-light` startup `62 s -> 20 s`).
- **NVIDIA mining speedups (measured on live pool, vs v0.19.1):**
  - RTX 5070 Ti (`GLiDE-9B`): `3.135 -> 3.165 MH/s` (**+0.95%**)
  - RTX 5090 (`Inkling-2-Mini`): `6.289 -> 6.315 MH/s` (**+0.42%**)
- **Engines:** NVIDIA CUDA inference engines are unchanged from v0.19.0/v0.19.1;
  AMD packages include updated Vulkan libraries and must be installed complete.

---

# Keryx Miner Supr v0.19.1 — Faster AMD & NVIDIA mining

Performance release on top of v0.19.0. Retains full H19 "First Contact"
hard-fork compatibility (mandatory before mainnet DAA **189,350,000**, expected
Saturday 2026-12-26 around 14:00 UTC).

## Mining speedups (measured on live pool, `--very-light`, vs v0.19.0)

- **AMD GPUs** (update the bundled `libkeryx-llama-vk*.so` alongside the miner):
  - RX 9070 XT: `1.425 -> 1.870 MH/s` (**+31.2%**)
  - RX 7600 XT: `525.5 -> 654.4 kH/s` (**+24.5%**)
  - RX 7900 XTX: `1.415 -> 1.705 MH/s` (**+20.5%**)
  - Instinct MI50: `548.2 -> 602.6 kH/s` (**+9.9%**)
- **NVIDIA GPUs:**
  - A100 80GB: `3.638 -> 3.835 MH/s` (**+5.4%**)
  - RTX 3070: `1.570 -> 1.594 MH/s` (**+1.5%**)
  - RTX 5060 Ti: `1.585 -> 1.607 MH/s` (**+1.4%**)
  - RTX 5080: `3.400 -> 3.440 MH/s` (**+1.2%**)
  - RTX 5090: `6.273 -> 6.344 MH/s` (**+1.1%**)
  - RTX 5070 Ti: `3.118 -> 3.147 MH/s` (**+0.9%**)
  - RTX 4070 Ti SUPER: `2.426 -> 2.440 MH/s` (**+0.6%**)
- **Proof submission:** up to **5.4x** faster share proof construction on x86_64.
- **Engines:** NVIDIA CUDA inference engines are unchanged from v0.19.0; AMD
  packages include updated Vulkan libraries and must be installed complete.

---

# Keryx Miner Supr v0.19.0 — H19 "First Contact" hard fork

**Mandatory update before the H19 gate.** Matches
[keryx-node v1.7.0](https://github.com/Keryx-Labs/keryx-node/releases/tag/v1.7.0-PoM)
and upstream keryx-miner branch `first-contact` at
[fbf7ff5b](https://github.com/Keryx-Labs/keryx-miner/commit/fbf7ff5b).
Mainnet gate: DAA **189,350,000**, expected Saturday 2026-12-26 around 14:00
UTC. Testnet gate: DAA **3,000**; the testnet H18 gate is now DAA 1, as
upstream. From the gate v0.18.5 and older produce invalid work on every tier,
and pools may refuse them.

- Nine tiers from the gate, one model per tier:

  | Tier | Flag | Model from H19 | VRAM class |
  |---|---|---|---:|
  | t0 | `--very-light` | Kev-4B (Q8_0), decision model, unchanged | 8 GB |
  | t1 | `--light` | GLiDE-9B (Q8_0), decision model, unchanged | 12 GB |
  | t2 | `--tier t2` | Gemma-4-26B-A4B (IQ3_M), new quantisation | 16 GB |
  | t3 | `--high` | Cerno-27B (Q4_K_M), decision model, new | 24 GB |
  | t4 | `--very-high` | Inkling-2-Mini (Q6_K), new | 32 GB |
  | t5 | `--ultra` | Qwen4-35B-A3B (Q8_0) and a 21.8 GB table file, new | 48 GB |
  | t6 | `--very-ultra` | Ling-3.2-air (IQ4_XS), was t5 | 80 GB |
  | t7 | `--max` | GLM-5.3-Flash (IQ2_XXS), was t6 | 96 GB |
  | t8 | `--very-max` | DeepSeek-V4.1-Flash-1214 (IQ2_XXS) and a table file, new | 141 GB |

  `--tier auto|t0..t8` and per-card `--force-model t0,…` accept t0..t8 and the
  new name `very-max`.
- **The flags of the three largest card classes moved**, and the new names
  apply as soon as v0.19.0 is installed. A 48 GB class is new as t5 /
  `--ultra`. The 80 GB class is now `--very-ultra` (t6), the 96 GB class
  `--max` (t7), the 141 GB class `--very-max` (t8). A rig that keeps its old
  flag mines the class below its own: `--ultra` on an 80 GB card loads the
  tier-4 model after the update and Qwen4-35B-A3B at the gate. Rigs on
  automatic selection need no change. Until the gate the 48 GB class mines
  the tier-4 model and the larger classes their H18 model.
- Every tier holds a context of 65,536 tokens from the gate (32,768 before).
  The context pad changes on tiers 0 to 5, also where the model stays. H19
  pads, mirror of the node: 2106 / 1342 / 1394 / 6686 / 7502 / 4192 / 11488 / 2848 /
  9216 MiB for t0..t8.
- Automatic switch: before the gate the miner mines and serves the H18 lineup
  as v0.18.5 and downloads its tier's H19 model in the background. Every job
  is mined by its own DAA. At the gate each NVIDIA card changes model in the
  running process (old model unloaded, new model read from disk and loaded,
  self-test, new context pad). Measured time without blocks on our test cards:
  89 s on tier 2, 110 s on tier 3, 140 s on tier 4, 237 s on tier 5. Tiers 0
  and 1 keep their model and mine through. A start after the expected gate
  time stages the H19 lineup directly.
- Models on disk: both models of a tier are kept until the gate, so the disk
  needs room for both. The new files are about 12 GB (t2), 16 GB (t3), 23 GB
  (t4) and 38.2 GB plus the 21.8 GB table (t5). Rigs with a shared, read-only
  or offline model directory must have the H19 model placed there.
- **Keep the model directory on a local disk.** The model change at the gate
  reads the whole new file. From a network folder, on a host with less RAM
  than the file is large, it takes far longer: one of our test hosts with
  31 GB of RAM did not finish loading the 23 GB tier-4 model from a network
  folder within an hour.
- Fixed: a miner whose model change at a gate took longer than 10 minutes was
  ended by its own no-share supervisor in the middle of the load (exit code
  75) and started the load again after the restart. A lineup that is being
  downloaded or loaded no longer counts as a stuck miner. New
  `KERYX_SETUP_STALL_SECS` (default 7200) is the time after which a load
  itself counts as stuck; `KERYX_STALL_RESTART_SECS` (default 600) is
  unchanged.
- Decision models: t0, t1 and now t3 answer on-chain decision requests. A
  decision request is always answered; a prompt too long for the context is
  fitted to it. t2 and t4..t8 serve chat.
- H19 request rules as upstream: prompts that arrive split over several
  messages, answers after the chain's draw, compressed answers within the H19
  size limit, windows and prices by token counts and acceptance DAA, strikes
  per tier, one replay per audit opening on NVIDIA cards.
- Pool mode: shares wait in their own send queue, so the reply to a probe or
  request, results, openings and declarations leave before queued shares. H19
  proofs are 300 to 500 kB per share; on a slow uplink a queue of them delayed
  those replies. The last 128 jobs are kept; the record of an answer is
  uploaded after the pool's verdict.
- Solo mode: answers, openings and declarations are sent before queued
  blocks, a full send queue no longer blocks, and a dead stream to the node is
  noticed. A found block without a verdict stops counting as pending after
  30 s. A restored response that lies behind what the node still keeps is
  given up after three failed attempts. Solo mode also logs the holder-reward
  standing of the payout address, read every 15 minutes from the public API
  of Keryx Labs (upstream feature).
- Engine: the in-process llama.cpp engine of the NVIDIA line moved from tag
  b12835 to b13263 with the upstream trace patch series
  (`tools/keryx-llama/patches` 0001–0023) plus this fork's DP4A K-quant patch
  (0024); engine ABI 6. Install the engine library of this release beside the
  miner. Traces kept by v0.18.x are not reused: on a pool, upgrade a rig when
  no audit of its earlier answers is outstanding.
- HiveOS: the flight-sheet flags `--ultra`, `--very-ultra`, `--max` and
  `--very-max` work. Up to v0.18.5 the launcher added `--tier auto` beside
  them and the miner refused the pair.
- New switches: `KERYX_H19_STAGE=pre|post` forces the lineup staged at start.
  `KERYX_H19_ACTIVATION_DAA` is for isolated staging networks only; never set
  it on mainnet.

Platform status:

- Linux NVIDIA, modern line: H19 supported; tiers 0 to 5 were run on cards.
- Linux NVIDIA, legacy line: built from the same source with the new engine;
  not run on a Pascal or Volta card under H19 rules.
- Windows NVIDIA: built and tested by CI from the same source; H19 was not run
  on Windows hardware.
- AMD (Vulkan/OpenCL line): built and host-tested, **not run on an AMD card
  under H19 rules**. The AMD engine is the one of v0.18.5. t0 and t1 keep
  their models and are expected to mine through the gate. **t2 is not
  qualified:** its model file changes at the gate, the miner restarts itself
  to load it, and traced inference with the new file was not run on any AMD
  card. Pin an AMD miner that mines t2 today (24 GB cards) to `--light` (t1)
  before the gate to stay on a tier that keeps its model.
- macOS: no H19 mining, as before for H15, H16 and H18.

Tested on an RTX 3070 (tier 0) and a CMP 170HX (tiers 1 to 5) on test chains
run by keryx-node v1.7.0 with the testnet gate. These are functional checks,
not speed measurements and not mainnet H19 results: pool mode on tiers 0 to 5
(shares, requests, audit openings); solo mode with a request and its audit on
tiers 0, 2, 3 and 5; the gate crossed in the running process on tiers 0, 2, 3,
4 and 5 on a chain with the real proof rules, where the node checked every
block before and after the gate (tier 4: 297 blocks, tier 5: 368 blocks, no
validation failure). Tiers 6 to 8 were not run; no card of that size was
available.

Host tests: 205 library, 174 binary and 1 integration test pass in the NVIDIA
configuration, 201, 174 and 1 in the AMD configuration. No hashrate change is
claimed.
Details: [docs/H19.md](docs/H19.md).

# Keryx Miner Supr v0.18.5 — audit openings on pools that send the whole previous opening

**Needed for mining on NODVEXA; recommended for every rig.**

- **Attention-phase openings and pool qualification:** for an attention phase
  after the first, the miner read the parent partials from the field in which
  the pool repeats the previous phase. NODVEXA sends the whole previous
  opening in that field instead of the partials alone, so every later phase
  failed ("no parent partial") and NODVEXA refused the miner's qualification
  ("invalid qualification opening"). The miner now keeps the partials of each
  phase it built and uses its own previous phase, as upstream keryx-miner does
  and as the node checks it. Only when it has no own previous phase does it
  read the pool's field, in either form. Pools that send the partials alone
  work as before.

Tested on an RTX 5090, tier t3: qualification on NODVEXA passed and shares
were accepted. A host unit test covers every form a pool sends. No engine
change; no hashrate change.

# Keryx Miner Supr v0.18.4 — a request is answered during an audit opening; B200 engine

**Recommended for every pool rig, needed on rigs that are the only server of
their tier.**

- **A live request outranks an audit opening.** An answer is due within
  seconds, an audit opening within minutes. Until now an opening replay held
  its card until it was finished, and a request that arrived meanwhile was
  refused as busy. On a rig that is the only server of its tier the pool had
  nobody else to ask and the answer came after its deadline. The replay now
  gives the card up after its current engine pass while a request for the same
  model is waiting, and is run again from the start afterwards. One opening
  yields at most twice; a request waits up to 20 s for such a replay.
- **No false "Workers stalled or crashed" line.** While a request is answered
  or an opening is replayed on a rig's only card, the hashrate line now says
  that inference is in progress.
- **B200 / GB200 inference engine:** the NVIDIA modern package's `libkeryx-llama.so`
  was built for sm_75, 80, 86, 89, 90 and 120 only. On a B200 (compute capability
  10.0) the inference self-test therefore failed and the miner stayed in
  "no inference = no mining" although the PoM walk plugin already carried sm_100.
  The modern engine builds (`build-keryx-llama.sh`, `build-llama-server.sh`,
  `build-offline.sh`) now include sm_100. Verified on a B200 180 GB with an
  sm_100 engine built from this tree: t7 DeepSeek-V4.1-Flash mines at 8.2 MH/s.

Tested on an RTX 5090 behind an isolating proxy (tier t2, 2,553 prompt
tokens): a second request sent 0.5 s into an opening replay was answered
0.9 s later, and the opening built after it is byte-identical to the opening
of the same answer built without interruption. Host unit tests: 344 passed.
Not tested: the yield on a tier t7 card, Windows and macOS on hardware.

# Keryx Miner Supr v0.18.3 — H18 tier t7 answers pool chat requests

**Needed on tier t7 cards (DeepSeek-V4.1-Flash, 141 GB+ VRAM).** On other cards
the only change is that a restart no longer downloads retired models.

- **t7 chat prompt:** the chat template stored in the DeepSeek-V4.1-Flash model
  file cannot be rendered by the engine, and the fallback it used left the
  model's thinking block open. Short chat prompts, such as a pool's liveness
  probe, then returned no text. After three empty answers the miner withdrew
  the model and stopped mining the tier, and repeated that after each
  self-test. The chat turn of this model is now written out by the miner, with
  thinking closed, as upstream keryx-miner does. Audited requests were not
  affected: they already used that form.
- **Solo mining, t7 audits** (upstream keryx-miner
  [v0.6.4](https://github.com/Keryx-Labs/keryx-miner/releases/tag/v0.6.4-PoM)):
  after the first step of an attention audit on t7 the miner did not recognise
  the compressed attention opening it had sent and did not answer the following
  steps. Pool mining is not affected; there the pool drives the steps.

- **No download of retired models:** a v0.18.2 miner started within 24 hours
  after the gate estimate (until 2026-12-06 14:00 UTC) also fetched its tier's
  pre-H18 model again when it was not on disk, up to 28 GB per tier, although
  nothing mines or serves it any more. A start after the gate now stages the
  H18 model only. The old model files can be deleted.

Tested on a B200 180 GB on a public pool: with v0.18.2 every probe came back
empty; with the fixed engine the probes are answered and the card mines t7 at
about 8 MH/s. An on-chain t7 request was answered in 2 s and both steps of its
audit (six pieces, then the attention step) were accepted by the chain. The new engine libraries are in the NVIDIA packages (modern and
legacy); the AMD and macOS engines are unchanged because they do not serve t7.

t7 needs about 260 GB of disk: `model.gguf` (138.4 GB), `engram.gguf`
(110.6 GB) and index files.

Not tested: t7 on an H200 or on several cards; Windows on t5–t7 hardware; t7
in solo mode.

# Keryx Miner Supr v0.18.2 — upstream v0.6.3 fixes, H18 tier t2 on AMD

**Recommended for every rig before the H18 gate** (mainnet DAA 171,205,000,
expected Saturday 2026-12-05 around 14:00 UTC).

All cards — the four fixes of upstream keryx-miner
[v0.6.3](https://github.com/Keryx-Labs/keryx-miner/releases/tag/v0.6.3-PoM):

- A share proof is built with the model that was walked when the nonce was
  found, also when the proof is built after the card has changed model at the
  gate.
- The mining model never moves back across a gate. A late job below a gate the
  miner has already crossed is skipped instead of unloading and reloading
  models.
- At a gate the old walk is dropped and its VRAM is back before the next model
  loads.
- Pool mining refuses the requests solo mining refuses: untraced requests, and
  traced requests without attention.

AMD cards:

- **Audits of t0/t1 answers:** v0.18.1 failed about 1 in 100 audit draws of a
  GLiDE-9B (t1) answer on AMD. Recurrent-layer records were packed to half
  precision with a shader built-in whose rounding the driver chooses, and
  Mesa RADV truncated very small values. They are now rounded to nearest
  explicitly. AMD rigs on v0.18.1 should update before the gate.
- H18 tier **t2 (Gemma-4-26B-A4B)** is mined and served on **24 GB cards**:
  mining, chat requests and their audit openings. AMD now serves t0, t1 and
  t2; a card on a higher tier mines t2.
- All cards of an AMD miner load one model, so the miner takes t2 only when
  every card it runs has at least 23,000 MiB of VRAM; otherwise it mines t1.
  A 24 GB card beside smaller cards mines t2 when it runs in a miner process
  of its own.
- Traced evaluation for t2 has its own Vulkan kernels: a prompt is read in
  steps of 64 tokens, attention and the weight products are computed for the
  whole step, and the experts of a step are grouped by the expert chosen. The
  longest prompt the protocol carries (64 KB, 13,553 tokens) is answered in
  30 s on an RX 7900 XTX; the chain's window for that request is 47 s.
- The attention cache rows that audits need are read while a request runs.
  Sliding-window layers keep only their window, which saves about 3 GB of VRAM
  at the 32k context of t2.
- A model is declared to the pool only when every card of the miner is set up.
- The AMD engine library changed again (trace ABI 4). Install the complete
  package; answers given with an earlier AMD engine cannot be replayed.

All cards:

- Stored answer traces are loaded when the miner connects, so the first
  request after a start does not wait for them.
- The stall supervisor no longer takes a running request or audit opening for
  a stall.

New for qualification runs: `KERYX_TRACE_SELF_CHECK_EXTRA=<n>` verifies `n`
more audit draws in the start-up self-check (off by default).

Known, outside the miner: keryx-node v1.6.9 refuses residual audit draws on
the expert and dense sites of the last layer of the t2 model, on every
vendor. That is about 3 of 4,095 audits of a t2 answer. Reported upstream.

Tested on real cards, H18 gate simulated on an isolated test setup (no pool
or node has accepted an AMD H18 share yet):

- AMD t2 on an RX 7900 XTX: start-up self-check with 30 extra audit draws;
  the 64 KB chat request answered in 30 s with two audit openings built;
  proofs of 428,641 bytes, as on NVIDIA. The engine variant for CPUs without
  AVX passes the same self-check.
- AMD t1 on an RX 9070 XT: self-check with 10 extra audit draws. With an
  earlier build of this version, after the rounding fix: 150 extra draws each
  for t1 and t0 without a failure (t1 failed 1 of 100 before the fix).
- AMD, RX 7900 XTX and RX 9070 XT (16 GB) in one miner with automatic tier
  selection: the old t3 model before the gate on the 24 GB card, restart in
  place at the gate, GLiDE-9B (t1) on both cards about three minutes later.
- NVIDIA (RTX 5090): t2 self-check with 20 extra audit draws, the 64 KB chat
  request answered in 6 s with two audit openings; t1 self-check with 10
  extra draws, a decision request and its opening; a live crossing from the
  old t2 model to the new one without restart, the new model serving 10 s
  after the gate.
- Unit tests: NVIDIA configuration 182 + 156 + 1, AMD configuration
  178 + 156 + 1.

Not run: AMD cards with 8 GB or 12 GB, RDNA1/RDNA2 and older AMD cards,
Windows AMD hardware.

# Keryx Miner Supr v0.18.1 — H18 on AMD cards (t0 and t1)

v0.18.0 stops AMD cards at the H18 gate. v0.18.1 lets them mine it. NVIDIA
mining, kernels and engine are unchanged from v0.18.0.

- AMD cards mine the H18 tiers **t0 (Kev-4B, 8 GB class)** and **t1
  (GLiDE-9B, 12 GB class and larger)**, answer decision requests (including
  the pool's short liveness requests) and build their audit openings.
- The H18 models of t2 and above are not served on AMD yet. A card on such a
  tier, whether pinned, forced or chosen automatically, mines t1 from the
  gate. A 16 GB or 24 GB AMD card therefore keeps mining.
- Switch at the gate: the AMD backend keeps one model per process, so the
  miner restarts itself at the first job at or after the gate and loads the
  H18 model it downloaded in the background. Expect about two minutes
  without shares. On Linux the restart is in place. On Windows the miner exits
  with code 75 and the bundled `start.bat` now starts it again; HiveOS, mmpOS,
  SMOS and Docker restart it as before.
- A start after the expected gate time loads the H18 lineup directly. A miner
  with the H18 model loaded while jobs are still below the gate waits and
  starts mining at the gate.
- Large model tensors are uploaded to the card in pieces of 256 MiB. Without
  this an RX 9070 XT (Mesa RADV) reset while loading GLiDE-9B.
- The AMD engine library changed (trace ABI 2). Install the complete package.
  Answers given with the v0.18.0 AMD engine cannot be replayed by the new
  one: on a pool, update an AMD rig when no audit of its earlier answers is
  outstanding.

Tested on real cards with the gate simulated on an isolated test setup: t1 on
an RX 7900 XTX and an RX 9070 XT, t0 on an RX 9070 XT, decision request and
audit opening on both tiers, a live gate crossing from the old t3 model to t1,
a start after the gate and a start before it. Not run: 8 GB and 12 GB AMD
cards, RDNA1/RDNA2 and older cards, Windows AMD hardware. Details:
[docs/H18.md](docs/H18.md).

# Keryx Miner Supr v0.18.0 — H18 and node 1.6.9

**Mandatory update for mining after the H18 gate.** Matches
[keryx-node v1.6.9](https://github.com/Keryx-Labs/keryx-node/releases/tag/v1.6.9-PoM)
and upstream keryx-miner [c23afa3](https://github.com/Keryx-Labs/keryx-miner/commit/c23afa3).
Mainnet gate: DAA **171,205,000**, expected Saturday 2026-12-05 around 14:00
UTC. Testnet gate: DAA **3,000**; the testnet H15/H16 gates are now DAA 1, as
upstream. Pools may refuse older versions from the gate.

- Eight tiers from the gate, one model per tier:

  | Tier | Flag | Model from H18 | VRAM class |
  |---|---|---|---:|
  | t0 | `--very-light` | Kev-4B (Q8_0), decision model | 8 GB |
  | t1 | `--light` | GLiDE-9B (Q8_0), decision model | 12 GB |
  | t2 | `--tier t2` | Gemma-4-26B-A4B (IQ4_XS) | 16 GB |
  | t3 | `--high` | Inkling-2-Mini (Q5_K) | 24 GB |
  | t4 | `--very-high` | Qwen3.8-27B-TURBO (Q8_0) | 32 GB |
  | t5 | `--ultra` | Ling-3.2-air (IQ4_XS) | 80 GB |
  | t6 | `--very-ultra` | GLM-5.3-Flash (IQ2_XXS) | 96 GB |
  | t7 | `--max` | DeepSeek-V4.1-Flash (IQ2_XXS) | 141 GB |

  `--tier auto|t0..t7` and per-card `--force-model t0,…` accept t0..t7.
- Automatic switch: before the gate the miner mines and serves the current
  lineup exactly as v0.16.9. It downloads its tier's H18 model in the
  background and pre-builds its possession tree. Every job is mined by its own
  DAA, so at the gate each NVIDIA card swaps to its H18 model without a
  restart (old model unloaded, new model loaded, self-test, new context pad).
  A start after the expected gate time stages the H18 lineup directly.
- Models on disk: the tier's H18 model must be present before the gate. The
  miner downloads it by itself if the model directory is writable and online;
  rigs with a shared or offline model directory must have it placed there.
- Decision models: t0 and t1 answer on-chain decision requests (a question
  with a fixed list of options; the model returns one score per option)
  instead of generating text. Their answers are always traced. t2..t7 serve
  chat.
- H18 context pads per tier, mirror of the node: 2291 / 1431 / 996 / 4017 /
  1933 / 11488 / 2848 / 9216 MiB for t0..t7.
- The possession-tree root and chunk count of all eight H18 models are pinned
  to the node's values, so a damaged or wrong model file is detected before
  mining.
- Engine: the in-process llama.cpp engine moved from tag b10015 to b12835 with
  the upstream trace patch series (`tools/keryx-llama/patches` 0001–0018) plus
  this fork's DP4A K-quant patch (0019); engine ABI 5. Traces made by the
  previous engine cannot be replayed by the new one: on a pool, upgrade a rig
  when no audit of its earlier answers is outstanding.
- Stratum: no new messages. Decision requests arrive as `mining.ai_request`
  with `max_tokens` 0 and a binary prompt and are answered in the trace
  extension body. The capability declaration is sent again at the first job
  and at the gate. The trace tier of a request must match the model's tier at
  the job DAA. zstd job headers and proofs are unchanged from v0.16.9.
- New switches: `KERYX_H18_STAGE=pre|post` forces the lineup staged at start.
  `KERYX_H18_ACTIVATION_DAA` is for isolated staging networks only; never set
  it on mainnet.

Platform status:

- Linux NVIDIA, modern and legacy lines: H18 supported.
- Windows NVIDIA: built and tested by CI from the same source; H18 was not run
  on Windows hardware.
- AMD (Vulkan/OpenCL line): H18 is **not supported in this version**. AMD
  cards mine until the gate and then stop. Decision models are refused on this
  backend.
- macOS: no H18 mining, as before for H15/H16.

Tested on real cards with the gate simulated on an isolated test setup. These
are functional checks, not speed measurements and not on-chain H18 results:
traced self-tests passed for t0 (RTX 3070), t1 and t2 (RTX 5080), t3 and t4
(RTX 5090); live switch at the gate for t1 (RTX 5080); decision request and
audit opening answered by t0 and t1; proof sizes 296–440 KB. The pre-gate
lineup was mined on a public pool with accepted shares. t4 used about 31.4 GB
of VRAM, so nothing else fits on a 32 GB card running it. t5–t7 were not run;
no such hardware was available.

Unit tests in the NVIDIA configuration: 174 library, 156 binary, 1 integration
and 265 verifier-library tests pass.

No hashrate change is claimed. Details: [docs/H18.md](docs/H18.md).

# Keryx Miner Supr v0.16.9 — zstd-compressed pool traffic

- Job headers (pool → miner): the miner asks every pool for zstd-compressed
  `mining.notify` headers by adding `keryx.notify_encoding=zstd` to
  `mining.subscribe`. A pool that supports it sends the header as
  `"zstd:" + base64` instead of hex. Decoded headers are limited to 1 MiB.
- Proofs (miner → pool): when the pool lists `keryx.proof_encoding=zstd`, the
  proof in `mining.submit` goes as `"zstd:" + base64` of one zstd frame; else
  base64 or hex as before.
- Fallbacks: three undecodable headers in a row, or a pool that refuses the
  request, bring plain hex headers back; a refused zstd proof moves that pool
  to base64, then hex. A pool restart does not switch compression off.
- A stale, duplicate or low-difficulty reply no longer makes the miner give up
  a compact proof encoding (this also applies to base64, which earlier
  versions dropped for the rest of the run on any error reply). Five such
  replies in a row without an accepted share still do.
- New switches: `--no-notify-zstd` (`KERYX_NOTIFY_ZSTD=0`) and
  `--no-proof-zstd` (`KERYX_PROOF_ZSTD=0`).

Measured:

| What | Before | v0.16.9 with zstd |
|---|---:|---:|
| 44 mainnet job headers, total | 1,290,582 bytes (hex) | 71,680 bytes (5.6%) |
| One live job header on krx.suprnova.cc | 25,546 bytes (hex) | 1,617 bytes |
| Tier-1 proof, 329,505 bytes raw | 439,344 chars (base64) | 402,285 chars (−8.4%) |
| Proof, 424,545 bytes raw | 566,064 chars (base64) | 501,533 chars (−11.4%) |

Tested on krx.suprnova.cc over the plain and the TLS port with an RTX 5080
(tier 1): compressed headers and proofs, shares accepted, none rejected. The
fallbacks were exercised against a test proxy in front of the same pool.
Windows, macOS and AMD builds carry the same host code; the compressed paths
were run on Linux NVIDIA only.

Mining kernels, H16 consensus, model weights, inference and custody are
unchanged from v0.16.8. Pools without the extensions see one extra subscribe
parameter, which they ignore. Details: [docs/STRATUM_ZSTD.md](docs/STRATUM_ZSTD.md).

# Keryx Miner Supr v0.16.8 — faster AMD H16 mining

- AMD Vulkan walk: each step now finds its 1 KiB tile through a small bucket
  table (one load and a short scan) instead of a binary search over the
  tensor table. At start-up every card cross-checks the new lookup against
  the previous search on its own model and keeps the search if they differ.
- AMD Vulkan walk: one exact modulo per step (context pad or weights) instead
  of computing both.
- Linux AMD: the per-card dispatch tuner also tries 16384 and 32768 nonces per
  launch, still bounded to 20 ms per launch. Windows keeps its previous bound.

Measured against v0.16.7 on the same card, power limit and tier-0 model,
matched before/after/after/before runs of 120 s (MH/s):

| GPU | Power limit | v0.16.7 | v0.16.8 | Change |
|---|---|---:|---:|---:|
| RX 7900 XTX | 350 W | 1.225 | 1.502 | **+22.6%** |
| RX 7600 XT | 155 W | 0.442 | 0.506 | **+14.6%** |
| Instinct MI50 | 150 W | 0.439 | 0.461 | **+5.0%** |

The MI50 runs were shortened to 65-105 s by the test's temperature limit.
Larger tiers gain similarly on the development build (RX 7900 XTX tiers 1-3,
RX 7600 XT tiers 1-2). Results depend on cooling, power limit and driver.

`KERYX_VK_V5_BUCKET=0` restores the table search. The RDNA1 descriptor path,
NVIDIA kernels, H16 consensus, model weights, inference, custody and per-card
pause/proof requirements are unchanged; NVIDIA native engines are identical to
v0.16.7. Existing physical RDNA1, Windows GPU and ten-card qualification gaps
remain; macOS retains its experimental Metal/H15/H16 limitations.

Packages: Linux NVIDIA modern and legacy, Linux AMD, HiveOS, mmpOS, SMOS,
Windows NVIDIA and AMD, macOS arm64, and Docker
`ocminersupr/keryx-miner-supr:0.16.8` (`latest`). Licensing remains
Source-Sharing License 1.0; upstream licenses and previous grants are preserved.

# Keryx Miner Supr v0.16.7 — large private-prompt compatibility

- Port upstream keryx-miner v0.6.2-PoM's traced context-overflow retry to both
  CUDA and Vulkan. Try the full decoded prompt first; only a context overflow
  can trigger one UTF-8-safe head/tail retry within the model's budget. Keep
  the original prompt length, request prefix, serving card and audit trace.
- Match upstream's optional `trace.prompt_len` default and consensus clamping:
  count the original opened bytes before decompression, never inflated text.
- Preserve upstream's 1 MiB DEFLATE byte cap before lossy UTF-8 conversion;
  admit its bounded conversion expansion on private traced requests.
- Reply explicitly to unservable pool dispatches using upstream error 46
  (malformed requests: 20) when an id is supplied, so pools can redispatch.

Pool operators must also remove obsolete 64 KiB decoded-text routing limits
and forward the original opened bytes. v0.16.4 already introduced compressed
pool-prompt decoding; v0.16.7 adds the retry and admission/refusal fixes.
See [the integration contract](docs/PRIVATE_PROMPTS.md).

H16 consensus, model weights, native engines, GPU mining kernels and per-card
pause/proof requirements are unchanged. No new hashrate gain is claimed.
Existing physical RDNA1, Windows GPU and ten-card qualification gaps remain;
macOS retains its experimental Metal/H15/H16 limitations.

Packages: Linux NVIDIA modern and legacy, Linux AMD, HiveOS, mmpOS, SMOS,
Windows NVIDIA and AMD, macOS arm64, and Docker
`ocminersupr/keryx-miner-supr:0.16.7` (`latest`). Licensing remains
Source-Sharing License 1.0; upstream licenses and previous grants are preserved.

# Keryx Miner Supr v0.16.6 — AMD Vulkan H16 and per-card inference

- Fix AMD H16 mining after a successful Vulkan inference self-test. Workers no
  longer fall back to an older mining backend that cannot process H16 jobs.
- Each selected AMD card now proves and serves its own Vulkan inference route.
  Only the serving card pauses for inference or an audit, then resumes mining;
  the other cards keep mining. A failed card cannot qualify through another
  card's successful self-test.
- Add a Vulkan mining compatibility path for RX 5600/5700 (RDNA1). This path
  remains experimental: physical RDNA1 hardware has not yet been tested.
- Match OpenCL and Vulkan cards by physical device identity. A card missing from
  Vulkan remains paused with a diagnostic instead of using a different GPU.
- Serialize AMD model loading to reduce simultaneous host-memory staging.
- Include matching Vulkan inference engines for modern and pre-AVX CPUs in both
  Linux and Windows AMD packages. Install the complete package; replacing only
  the miner executable is insufficient.

H16 consensus rules, activation gates and model weights are unchanged. Existing
NVIDIA and other AMD solver selections are retained; this is a compatibility and
inference repair, not a new hashrate-gain claim.

Development validation passed on RX 7900 XTX, RX 7600 XT and MI50, including
traced H16 inference, audit openings, mining resumption, and both serving
directions on a mixed two-card rig. Physical RX 5700, ten-card rigs and Windows
GPU execution remain unqualified. The macOS package retains its existing
experimental Metal/H15/H16 limitations.

Packages: Linux NVIDIA modern and legacy, Linux AMD, HiveOS, mmpOS, SMOS,
Windows NVIDIA and AMD, macOS arm64, and Docker
`ocminersupr/keryx-miner-supr:0.16.6` (`latest`). Licensing is unchanged from
v0.16.3 (Source-Sharing License 1.0); third-party licenses and previous grants
are preserved.

# keryx-miner-supr 0.16.5 — AMD RX 5700 inference fix

- **Fix: GPU inference on AMD cards without hardware int8 dot products.** On
  RX 5700 / 5600 (RDNA1, Navi10) the Linux AMD Vulkan driver reports int8 dot
  products as supported but not accelerated. The Vulkan engine then dropped its
  int8 path, the traced inference self-test failed ("did not take the q8_1
  mat-vec path"), the model was withdrawn and the whole rig stopped mining. The
  engine now keeps the int8 path on such cards; integer results are exact, so
  the traces are unchanged. Cards with hardware int8 dot behave as before.
- HiveOS AMD: the OpenCL preflight now counts GPUs correctly with ROCm's
  `clinfo`, which previously produced a false "0 device(s)" warning.
- The OpenCL in-order queue fallback ("Out-of-order queue unsupported") is now
  an info line; it was always harmless.
- NVIDIA packages, mining kernels, H16 rules and model weights are unchanged
  from v0.16.4.

Packages: Linux NVIDIA modern and legacy, Linux AMD, HiveOS, mmpOS, SMOS,
Windows NVIDIA and AMD, macOS arm64, and Docker
`ocminersupr/keryx-miner-supr:0.16.5` (`latest`). Licensing is unchanged from
v0.16.3 (Source-Sharing License 1.0); third-party licenses and previous grants
are preserved.

# keryx-miner-supr 0.16.4 — compressed private prompts from pools, stratum+ssl

- **Fix: pool-forwarded compressed private prompts are now inflated like the solo
  path.** Since H14 an opened private prompt may be compressed (marker
  `00 4B 5A 01` followed by raw DEFLATE). A pool that forwards the opened bytes
  sent that stream to the model as text, or the request was refused as invalid
  UTF-8. The stratum path now inflates it before inference (output capped at
  1 MiB) and the solo and pool paths share one decoder. The traced answer keeps
  the prompt length the pool sends, the sealed length the network checks.
- A compressed stream that is cut short is served with the text it yields; a
  stream that cannot be inflated at all is served as its raw bytes. Prompt bytes
  that are not valid UTF-8 are read with replacement characters instead of
  refusing the request. NUL-byte handling and the size limits are unchanged.
- **stratum+ssl:// TLS pool connections**, port 4405 on suprnova
  (`-s stratum+ssl://krx.suprnova.cc:4405`; `stratum+tls://` is accepted too). The
  pool certificate and host name are verified against public root certificates
  built into the miner, so no system OpenSSL is needed on mining OS images.
  `--pool-ca-file <pem>` trusts an extra certificate authority. Backup pools,
  reconnect and failover work over TLS; `stratum+tcp://` is unchanged.
- Mining kernels, inference engines, H16 rules and model weights are unchanged
  from v0.16.3.

Packages: Linux NVIDIA modern and legacy, Linux AMD, HiveOS, mmpOS, SMOS,
Windows NVIDIA and AMD, macOS arm64, and Docker
`ocminersupr/keryx-miner-supr:0.16.4` (`latest`). Licensing is unchanged from
v0.16.3 (Source-Sharing License 1.0); third-party licenses and previous grants
are preserved.

# keryx-miner-supr 0.16.3 — per-card H16 solver tuning

This release adds faster NVIDIA and AMD H16 walk implementations and chooses the
fastest exact implementation on each card. Existing kernels remain available.

- NVIDIA: reuse tile storage and pack Merkle-parent work. Warmed per-card timing
  selects the new CUDA kernel only when it wins by at least 0.5%.
- AMD: cooperative INT8 matrices, shared address resolution, and subgroup dot
  reductions. Per-card/model tuning selects the kernel and a 1,024/4,096/8,192
  nonce batch while keeping the measured dispatch within 20 ms.
- AMD mining, inference and audit replay continue on the same GPU. Both the
  regular and pre-AVX Vulkan engines are included; use the complete package.
- H16 activation, consensus rules and model weights are unchanged.
- Original contributions use the Source-Sharing License 1.0: no closed-source
  incorporation; source-sharing derivatives must provide credits and a backlink.
  Upstream licenses and earlier grants are preserved; see LICENSING.md.

Matched H16 tier-0 development measurements against v0.16.2:

| GPU | Power limit | v0.16.2 MH/s | New solver MH/s | Change |
|---|---:|---:|---:|---:|
| RTX 5090 | 420 W | 5.2208 | 5.4771 | +4.91% |
| RTX 5090 | 600 W | 6.2054 | 6.2035 | Neutral |
| RTX 5080 | 360 W | 3.3953 | 3.3985 | Neutral |
| RTX 3070 | 240 W | 1.5696 | 1.5693 | Neutral |
| RX 7900 XTX | 272 W | 0.6149 | 1.0945 | +78.00% |
| RX 7600 XT | 155 W | 0.2874 | 0.4456 | +55.02% |
| Radeon Instinct MI50 | 150 W | 0.2721 | 0.4421 | +62.48% |

These are matched development measurements of the solver included here, not a
fresh benchmark of every packaged platform. Full-power 5090, 5080 and 3070 kept
the previous two-nonce kernel. See [the benchmark methodology, clocks, measured
power and CPU use](https://github.com/ocminer/keryx-miner-supr/blob/v0.16.3/docs/benchmarks/2026-11-08-h16-platform.md).

Qualification includes CPU/GPU exactness, 400 captured mining proofs checked by
the unmodified node 1.6.7 consensus verifier, and full H16 inference, attention,
custody, restart and mining-resume checks on RTX 5090 and all three AMD models.
Windows GPU execution and higher-tier performance were not measured. macOS
remains an experimental Metal package with its existing H15/H16 limitations.

Packages: Linux NVIDIA modern and legacy, Linux AMD, HiveOS, mmpOS, SMOS,
Windows NVIDIA and AMD, macOS arm64, and Docker
`ocminersupr/keryx-miner-supr:0.16.3` (`latest`). Third-party licenses and previous grants are preserved.

# keryx-miner-supr 0.16.2 — faster PoM walk, NUL-byte prompts, mixed-tier rigs

- **Faster mining on NVIDIA (sm_80 and newer).** A new walk kernel advances two or
  four nonces per warp in lock-step over one contiguous copy of the model and
  picks the faster width per card at startup (checked against the previous kernel
  before it is used). Inference cards keep a single resident model: the inference
  engine now lays the weights out in the walk's order. Measured on our rigs,
  same card and power limit, against 0.16.1:
  RTX 5090 at 450 W +32% (4.31 → 5.70 MH/s, tier 0; tier 4 4.37 → 5.70),
  RTX 3070 at 240 W +20% (1.31 → 1.57 MH/s), RTX 5080 at 360 W +2–3%
  (3.28–3.33 → 3.39–3.41 MH/s; this card was already close to its memory limit).
  `KERYX_POM_V5_LOCKSTEP=0` returns to the previous kernel,
  `KERYX_CANONICAL_WEIGHTS=0` to the previous weight layout.
- **Fix: AI requests whose prompt contains a NUL byte** are now answered. The
  prompt reaches the engine byte for byte with its length; nothing is removed, so
  the answer matches the prompt the network audits. Before, every miner refused
  such a request and the node counted a miss for each of them.
- **Fix: rigs mining different tiers in one process** no longer get every share
  of the main tier rejected (`v5 verify: BadTilePath`). Each card now builds the
  context pad from its own model.

# keryx-miner-supr 0.16.1 — pool `Busy` reply for AI requests

- When the pool sends a `mining.ai_request` and every card that serves the
  requested model is still running another inference, the miner now answers that
  request's id with error **46 `busy`** instead of staying silent. The pool can
  then hand the request to another rig at once. The rig waits
  `KERYX_AI_BUSY_WAIT_MS` (default 5000, allowed 1–30000) for a card to become
  free before it replies busy.
- Every other refusal (model not served, invalid request, failed generation) is
  unchanged and stays silent. An error 46 reply from the pool to a share is
  logged and never closes the connection.
- Mining, H16 handling, GPU kernels and inference engines are unchanged from
  0.16.0.

# keryx-miner-supr 0.16.0 — H16 and node 1.6.7

- Matches the official H16 gates: mainnet DAA **147,000,000**, testnet **180,000**.
  Mining continues with the existing rules below the gate and automatically uses
  the 200 MiB smaller context pad per tier at activation. Jobs below the gate,
  including after a reorganisation, still use the original pad.
- Solo mode supports node 1.6.7's awaited-request RPC and coordinated serving by
  multiple rigs of one address. Unknown requests stay queued; the node decides
  when a request is closed. Queues, in-flight work and response retries survive
  transient node reconnects.
- Node-extended audit deadlines are persisted and recovered after restart.
- `--testnet` selects the complete testnet consensus gate table, including H16.
- Inference uses the selected GPU and fits its context with compute-buffer
  headroom, while requiring enough positions to replay an existing trace.
- Includes the CPU/IPFS activity reduction and qualified exact CUDA solver/cache
  improvements. Same-card development measurements and their limits are in the
  README; these are H15 measurements, not H16 network benchmarks.
- Complete Linux, HiveOS, mmpOS, SMOS, Windows and Docker distributions. The
  macOS package retains its existing Metal H15/H16 limitation.

# keryx-miner-supr 0.15.8 — Tesla V100 / Pascal H15 traces and per-card tier pinning

(0.15.7 was an internal build and was not released.)

- **Tesla V100 / Volta (legacy package): H15 traced self-test fixed.** On Volta every tier failed with
  `trace read failed (-5), N positions traced for M fed`, the card was withdrawn and mined 0 H/s.
  The inference engine now always uses the quantized matrix kernels that record the trace; before,
  Volta handed prompts of 64 tokens or more to cuBLAS, so the prompt was never traced. Turing and
  newer cards already used these kernels, so their inference path is unchanged.
- **Tesla V100 / GTX 10xx (Pascal): Q4_K/Q5_K models pass the H15 self-check.** Cards without integer tensor cores rounded two K-quant scale products differently from the verifier, so models such as Qwen3.5-9B failed with `point 0: Mismatch` on prompts. The engine now rounds them the same way (llama patch 0006). Verified on a Tesla V100: tier 0 and tier 1 pass and mine with 0 rejected shares.
- **Multi-card rigs: no more false `point 0: Mismatch`.** When several cards loaded different models in one process, a card's self-check could read another model's possession index while the other cards were starting up, fail, and withdraw a healthy tier. Each opening now uses the index of its own model.
- **`--force-model` pins one tier per card.** Use `t0`–`t4` (or the old names): `--force-model t0,t1,t2,t3,t4` loads tier 0 on GPU0, tier 1 on GPU1 and so on. With `--cuda-device` the list maps onto the selected cards in that order. A pinned card keeps its tier: a failed self-check is retried on that card instead of moving the tier onto another card.
- `--help` shows the current model for every tier name.
- `KERYX_LLAMA_CTX` is capped at the largest context a trace can cover.
- With the interactive dashboard the miner now writes a plain log file, `keryx-miner.log` (rotated
  at 64 MiB). `--plain-log-file <path>` or `KERYX_PLAIN_LOG_FILE` choose another file, an empty
  path disables it; classic mode (HiveOS, mmpOS, `--no-tui`) writes a file only when asked.
- When the miner stops itself, the reason is printed on the console after the dashboard closes.
- The dashboard no longer highlights healthy `error: false` status text as an alert.
- Stale analysis: a stale, duplicate or low-difficulty share is logged with the age of its job at submit time and the pool's reply time, and every 200 answered shares the miner logs a summary (job age p50/p90/p99 for accepted and stale shares, pool reply time).

# keryx-miner-supr 0.15.6 — AMD H15 mining and verifiable inference

- AMD now supports H15 context-pad mining, traced inference and multi-phase audits through the bundled Vulkan engine.
- Mining and inference share one resident model on the same card. Mining pauses during inference and resumes afterward; a dedicated inference-only card is not required.
- Compact trace records can be uploaded, fetched by a fresh compatible process and replayed for audits. Proof verification remains unchanged.
- Large Vulkan allocations are split into bounded buffers, allowing additional mining cards to load models on drivers with per-allocation limits.
- Windows AMD device selection accepts both architecture identifiers and retail GPU names. Its launcher works from another directory and preserves the exit status.
- HiveOS statistics correctly convert both `Khash/s` and `khash/s`, and retain fractional kilohashes for rates below 1 kH/s.
- Linux AMD packages include AVX and baseline-CPU Vulkan libraries. Keep the executable and its matching libraries together when upgrading.
- Earlier AMD benchmark figures remain explicitly labelled as pre-H15 results. RDNA1 remains excluded from H15 mining; Apple Metal H15 support is unchanged.
- Release packages include the existing project and third-party licenses. NVIDIA retains its established CUDA kernels and H15 proof path.

# keryx-miner-supr 0.15.5 — Windows: H15 self-test fixed

**Every Windows NVIDIA user of 0.15.4 must update.** On Windows no card passed the H15 traced
self-test, so no model became ready: the miner did not mine and printed
`OPoI: no models ready — skipping AiRequest scan` for every block. Linux and the Docker image were
not affected.

- **Windows: the inference engine now gets its trace settings.** The miner turns off CUDA graphs
  and KV-cache rotation for the traced engine via the process environment. On Windows the setting
  only reached the operating-system environment and not the C runtime copy that the engine DLL
  reads, so the traced self-test failed on every card. The miner now sets these variables through
  the C runtime as well, checks at startup that the engine can see them, and the Windows build
  gate tests this.
- **The "no models ready" warning now gives the reason and no longer floods.** It is printed once,
  then at most every 60 s or when the reason changes. The reason is one of: model download in
  progress, no model file staged (with the staging error), self-test pending, self-test FAILED on
  GPU n (with the cause), or this build cannot produce traces (AMD/Vulkan, macOS). The pool mode
  "mining suspended" warning works the same way.

# keryx-miner-supr 0.15.4 — H15 serving fixes

Fixes found by the 0.15.3 test matrix on our rigs.

- **Tier 4 (Kimi-Linear-48B) can be served again.** Its MLA cache now uses a Q8_0 K / f16 V cache, like keryx v0.5.8. 0.15.3 fell back to an f16/f16 cache, which the trace cannot commit. The H15 self-test therefore correctly refused tier 4, and those cards did not mine it.
- **A card is declared to the pool only after its traced self-test passed.** In 0.15.3 the plain warm-up answer already marked the model serveable, about two seconds before the traced check finished.

# keryx-miner-supr 0.15.3 — H15 private inference (traced answers)

**Mandatory for every solo miner that answers private inference requests.** Since the H15 gate
(mainnet DAA 140,115,000, 2026-10-30) keryxd 1.6.6 requires every private answer to carry a
verifiable inference trace, and requesters seal with key schedule 2. 0.15.0–0.15.2 mine H15 blocks
correctly but could not open schedule-2 requests and sent answers without a trace, which the node
rejects (`ResponseWithoutTrace`) — a missed answer costs a service-bond strike. Mining is unchanged.

- **Key schedule 2.** Private requests are opened with schedule 2 (falling back to schedule 1), and
  the answer is sealed with the per-responder key of the schedule that opened it. 66-digit V2
  request secrets are understood everywhere.
- **Traced answers.** Every private answer is generated on the in-process CUDA engine with the
  canonical trace armed: position leaves, sequence leaves (KV cache, attention softmax mass,
  recurrent state) and the token ids of the answer. The `TraceCommitment` (extension `0x81`) is
  attached to the AiResponse **before** it is signed, and the response is only sent once its trace
  is safely on disk.
- **Audits and openings.** The miner follows the node's draw for every traced response (seed
  block, audit, deadline — and the node's own `GetAwaitedOpenings` answer on keryxd ≥ 1.6.6),
  replays the drawn positions on the card that generated the answer, checks every opening with
  the node's verifier code and submits it (trace, attention phases, recurrent and residual
  pieces). Pending traces survive restarts and reconnects (`<escrow state>.traces/`), and the
  chain is rebuilt after a restart so no audit is lost.
- **Engine.** `libkeryx-llama.so` / `keryx-llama.dll` is now engine ABI 4: four new exports for
  traced generation and sequence leaves, and the verifier-exact attention/RoPE kernels of keryx
  v0.5.8. Always ship the engine that comes with this release next to the miner.
- **Serving self-test gates mining.** Before a card mines its tier it must answer a private
  request the way keryxd 1.6.6 requires: a traced generation whose openings (trace, attention,
  recurrent, residual pieces) pass the node's own verifiers for two seeds. A card or build that
  cannot (AMD OpenCL/Vulkan, Apple Metal, CPU, or a failed check) does not mine and says why — mining
  a tier that cannot be served only collects service-bond strikes. `mining.hello` / `mining.telemetry`
  carry `"trace": 1` once the self-test passed on this rig.
- **Pool path (opt-in per request).** A pool can ask for a traced answer with an optional 8th
  `mining.ai_request` parameter `{"trace":{"tier","prompt_len","chain","attention"}}`; the answer then
  carries the hex `TraceCommitment` and the `answer::encode` body for the pool to seal, attach and sign.
  The rig keeps the compact trace on disk for 9 h and builds the unsigned openings when the pool sends
  `mining.ai_opening`. Requests without the parameter are answered exactly as before.
- CUDA graphs and llama.cpp's KV-cache rotation are disabled in-process (as upstream keryx 0.5.8):
  the trace hooks do not run inside a replayed CUDA graph and attention openings need unrotated rows.
- Vendored `inference` / `verifiable-inference` crates are byte-identical to keryx-miner
  v0.5.8-PoM (= keryx-node 1.6.6 consensus code). The AiResponse is resubmitted until the mempool
  accepts it (a response sent before its request's audit arms is refused once).

# keryx-miner-supr 0.15.0 — H15 hard fork

**Mandatory update before the Keryx H15 hard fork** (mainnet DAA 140,115,000, expected around 2026-10-30 15:00 UTC). From that block on, every block needs a PoM v5 proof, a block-task root in its header and — for block candidates — a verifiable trace opening, and pools switch to stratum v4. Miners below 0.15.0 produce invalid blocks after the gate and are refused by pools that enforce the version floor.

The switch is driven by the block DAA in each job, never by wall-clock time: start 0.15.0 now and it keeps mining exactly like 0.14.7 until the gate, then changes over on its own. No restart, pool, wallet or model change is needed.

## What changes at the gate

- **PoM v5 context pad.** The possession walk reads an additional per-tier context pad next to the model weights. It is generated on the GPU and walked with the same fast kernels as before (the chaseless kernel where the card supports it). The pad takes VRAM: while mining, the inference context is shrunk to a small block-task context and restored when the pool sends an inference request. A card with too little VRAM for its tier's pad logs a clear warning and stays idle instead of mining invalid work — move it to a lower tier with `--force-model`.
- **Block task.** For every ~64-block window the miner runs a short canonical inference pass on its own resident model and commits the resulting root into the block header before grinding. Block candidates ship a verifiable opening of that trace; the miner checks every opening with the node's own verifier before submitting, and runs a one-time self-check per card and tier when it starts mining post-gate.
- **Stratum v4.** The pool sends the full block header and the window seed; the miner hashes the header itself and submits a 7-field share. Pre-gate v3 jobs keep working unchanged; post-gate header-less (v3) jobs are skipped with a warning because they cannot carry a block-task root.
- **Engine.** `libkeryx-llama.so` / `keryx-llama.dll` (engine ABI 3) adds the canonical trace. Always ship the engine library that comes with this release next to the miner binary.

## Platform notes

- **NVIDIA (Linux modern/legacy, Windows, Docker):** full H15 support.
- **AMD (OpenCL/Vulkan) and Apple Silicon (Metal):** these backends have no trace engine yet and therefore cannot commit a block-task root. They mine normally until the gate and then idle honestly with a warning instead of burning power on jobs that can never become valid blocks. H15 support for these lines follows in a later release.

## Testnet / staging

`KERYX_TESTNET=1` switches the complete activation table to the Keryx testnet parameters (the same role as upstream's `--testnet`). Individual `KERYX_*_ACTIVATION_DAA` overrides still take precedence. Without either, all gates are the mainnet constants.

## Validation

Validated against a post-gate testnet pool and node: every submitted share accepted, block candidates verified by the node's `verify_block_task` and accepted into the chain; mainnet pre-gate mining verified unchanged against the production pool. Byte-exact unit vectors against the node for the v5 pad walk, the header layouts and the block-task opening are part of the test suite.

## Downloads

| Platform | Package |
|---|---|
| NVIDIA Turing and newer, Linux, driver 575+ | `modern`: standalone, HiveOS, mmpos, SMOS |
| NVIDIA Volta/Pascal, older CMP cards, or driver 550–574 | `legacy`: standalone, HiveOS, mmpos, SMOS |
| AMD, Linux | `amd`: standalone, HiveOS, mmpos |
| NVIDIA, Windows | `keryx-miner-supr-windows-nvidia-pom.zip` |
| AMD, Windows | `keryx-miner-supr-windows-amd.zip` |
| Apple Silicon, macOS | `keryx-miner-supr-macos-arm64-0.15.0.tar.gz` |
| Docker, NVIDIA modern | `ocminersupr/keryx-miner-supr:0.15.0` |

Use the matching SHA256SUMS file to verify downloads.
