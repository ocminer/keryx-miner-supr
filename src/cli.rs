use clap::Parser;
use log::LevelFilter;

use crate::Error;

#[derive(Parser, Debug)]
#[clap(
    name = "keryx-miner",
    version,
    about = "A Keryx high performance GPU miner with OPoI inference\n\nModel tiers (default: AUTO — largest PoM tier that fits this GPU's VRAM and is downloaded = highest tier reward).\nFrom First Contact (H19) — one model per tier:\n  --very-light (t0)  Kev-4B (Q8_0) — 8GB+ VRAM, decision model\n  --light      (t1)  GLiDE-9B (Q8_0) — 12GB+ VRAM, decision model\n  --tier t2          Gemma-4-26B-A4B (IQ3_M) — 16GB+ VRAM\n  --high       (t3)  Cerno-27B (Q4_K_M) — 24GB+ VRAM, decision model\n  --very-high  (t4)  Inkling-2-Mini (Q6_K) — 32GB+ VRAM\n  --ultra      (t5)  Qwen4-35B-A3B (Q8_0) — 48GB+ VRAM\n  --very-ultra (t6)  Ling-3.2-air (IQ4_XS) — 80GB+ VRAM\n  --max        (t7)  GLM-5.3-Flash (IQ2_XXS) — 96GB+ VRAM\n  --very-max   (t8)  DeepSeek-V4.1-Flash-1214 (IQ2_XXS) — 141GB+ VRAM\n  --tier <t>         auto | t0..t8 (pins the tier)\n\nBefore First Contact the H18 lineup applies (t2 Gemma-4-26B-A4B IQ4_XS, t3 Inkling-2-Mini Q5_K, t4 Qwen3.8-27B-TURBO), --ultra mines the --very-high model and the larger classes the tier below their own.",
    term_width = 0
)]
pub struct Opt {
    // ── OPoI / Inference ─────────────────────────────────────────────────────
    #[clap(
        long = "very-light",
        help = "Tier 0 (t0): Kev-4B (Q8_0) — 8GB+ VRAM, decision model",
        help_heading = "OPoI / Inference",
        conflicts_with_all = &["light", "high", "very-high", "ultra", "very-ultra", "max", "very-max", "tier"]
    )]
    pub very_light: bool,

    #[clap(
        long = "light",
        help = "Tier 1 (t1): GLiDE-9B (Q8_0) — 12GB+ VRAM, decision model",
        help_heading = "OPoI / Inference",
        conflicts_with_all = &["very-light", "high", "very-high", "ultra", "very-ultra", "max", "very-max", "tier"]
    )]
    pub light: bool,

    #[clap(
        long = "high",
        help = "Tier 3 (t3): Cerno-27B (Q4_K_M) — 24GB+ VRAM, decision model (before First Contact: Inkling-2-Mini Q5_K)",
        help_heading = "OPoI / Inference",
        conflicts_with_all = &["very-light", "light", "very-high", "ultra", "very-ultra", "max", "very-max", "tier"]
    )]
    pub high: bool,

    #[clap(
        long = "very-high",
        help = "Tier 4 (t4): Inkling-2-Mini (Q6_K) — 32GB+ VRAM (before First Contact: Qwen3.8-27B-TURBO Q8_0)",
        help_heading = "OPoI / Inference",
        conflicts_with_all = &["very-light", "light", "high", "ultra", "very-ultra", "max", "very-max", "tier"]
    )]
    pub very_high: bool,

    #[clap(
        long = "ultra",
        help = "Tier 5 (t5): Qwen4-35B-A3B (Q8_0) — 48GB+ VRAM; the tier-4 model before First Contact",
        help_heading = "OPoI / Inference",
        conflicts_with_all = &["very-light", "light", "high", "very-high", "very-ultra", "max", "very-max", "tier"]
    )]
    pub ultra: bool,

    #[clap(
        long = "very-ultra",
        help = "Tier 6 (t6): Ling-3.2-air (IQ4_XS) — 80GB+ VRAM (tier 5 before First Contact)",
        help_heading = "OPoI / Inference",
        conflicts_with_all = &["very-light", "light", "high", "very-high", "ultra", "max", "very-max", "tier"]
    )]
    pub very_ultra: bool,

    #[clap(
        long = "max",
        help = "Tier 7 (t7): GLM-5.3-Flash (IQ2_XXS) — 96GB+ VRAM (tier 6 before First Contact)",
        help_heading = "OPoI / Inference",
        conflicts_with_all = &["very-light", "light", "high", "very-high", "ultra", "very-ultra", "very-max", "tier"]
    )]
    pub max: bool,

    #[clap(
        long = "very-max",
        help = "Tier 8 (t8): DeepSeek-V4.1-Flash-1214 (IQ2_XXS) — 141GB+ VRAM (before First Contact: tier 7, DeepSeek-V4.1-Flash)",
        help_heading = "OPoI / Inference",
        conflicts_with_all = &["very-light", "light", "high", "very-high", "ultra", "very-ultra", "max", "tier"]
    )]
    pub very_max: bool,

    #[clap(
        long = "tier",
        value_name = "TIER",
        help = "Model tier: auto | t0 (very-light) | t1 (light) | t2 (default) | t3 (high) | t4 (very-high) | t5 (ultra) | t6 (very-ultra) | t7 (max) | t8 (very-max). From First Contact (H19): t0 Kev-4B, t1 GLiDE-9B, t2 Gemma-4-26B-A4B (IQ3_M), t3 Cerno-27B, t4 Inkling-2-Mini (Q6_K), t5 Qwen4-35B-A3B, t6 Ling-3.2-air, t7 GLM-5.3-Flash, t8 DeepSeek-V4.1-Flash-1214. tN names the hardware class by the tier it mines from First Contact; before it the H18 lineup applies (t2 Gemma-4-26B-A4B IQ4_XS, t3 Inkling-2-Mini Q5_K, t4 Qwen3.8-27B-TURBO), t5 mines the t4 model and t6..t8 the tier below their own (Ling-3.2-air, GLM-5.3-Flash, DeepSeek-V4.1-Flash). DEFAULT (no flag) is 'auto' — picks the LARGEST tier that fits the GPU's VRAM (per-process) AND is downloaded = highest tier reward. Pass a name to pin a tier; overrides --very-light/--light/--high/--very-high/--ultra/--very-ultra/--max/--very-max.",
        help_heading = "OPoI / Inference",
        conflicts_with_all = &["very-light", "light", "high", "very-high", "ultra", "very-ultra", "max", "very-max"]
    )]
    pub tier: Option<String>,

    #[clap(
        long = "force-model",
        value_name = "MODELS",
        help = "PER-DEVICE model override, comma-separated, one entry per card: \
                --force-model t0,t1,t2,t3,t4 → GPU0=tier 0, GPU1=tier 1, … GPU4=tier 4. With \
                --cuda-device the entries map onto the listed cards in that order (--cuda-device 3 \
                --force-model t3 → tier 3 on GPU3). FORCES the model regardless of VRAM fit (a card \
                too small OOMs — power-user knob) and bypasses the download-availability check. Fewer \
                entries than cards → the remaining cards use per-card AUTO best-fit. Overrides --tier / \
                --light / etc. Names: t0 | very-light, t1 | light, t2 | default, t3 | high, \
                t4 | very-high, t5 | ultra, t6 | very-ultra, t7 | max, t8 | very-max. From First \
                Contact (H19): t0 = Kev-4B, t1 = GLiDE-9B, t2 = Gemma-4-26B-A4B (IQ3_M), t3 = Cerno-27B, \
                t4 = Inkling-2-Mini (Q6_K), t5 = Qwen4-35B-A3B, t6 = Ling-3.2-air, t7 = GLM-5.3-Flash, \
                t8 = DeepSeek-V4.1-Flash-1214; before it the H18 lineup (t2 = Gemma-4-26B-A4B IQ4_XS, \
                t3 = Inkling-2-Mini Q5_K, t4 = Qwen3.8-27B-TURBO; t5 mines the t4 model, t6..t8 the tier \
                below their own). \
                AMD/OpenCL: PROCESS-WIDE (one resident model per process) — the FIRST entry applies to \
                ALL cards.",
        help_heading = "OPoI / Inference"
    )]
    pub force_model: Option<String>,

    #[clap(
        long = "cpu-inference",
        help = "DEPRECATED emergency override: force OPoI inference onto the CPU. This is extremely slow and is retained only as the final explicit fallback before inference is unavailable; normal mining must use GPU inference. (Implies --enable-cpu-inference.)",
        help_heading = "OPoI / Inference"
    )]
    pub cpu_inference: bool,

    #[clap(
        long = "low-ram",
        visible_alias = "save-ram",
        help = "Serialize GPU model staging and inference loads to reduce peak system RAM. Implies --wait-ready: mining and OPoI declaration begin after every card is set up. Slower startup, lower RAM and disk contention; serving remains on the GPU.",
        help_heading = "OPoI / Inference"
    )]
    pub low_ram: bool,

    #[clap(
        long = "wait-ready",
        help = "Do not mine or declare OPoI capabilities until EVERY card's model + walk table is fully set up. For RAM-constrained rigs (e.g. 4 GB hosts with many cards + --low-ram): without this, the first finished card declares its model, the pool immediately routes OPoI challenges, and they run starved while the remaining cards are still staging — missed deadlines, inference strikes, and stalled bring-up. Safety valve: after KERYX_WAIT_READY_TIMEOUT_SECS (default 2700) mining starts with whichever cards are ready.",
        help_heading = "OPoI / Inference"
    )]
    pub wait_ready: bool,

    #[clap(
        long = "enable-cpu-inference",
        help = "DEPRECATED emergency compatibility flag: after every GPU inference path fails, allow one final CPU attempt (OFF by default). CPU inference is extremely slow and is planned for removal; normal mining must use GPU inference. NVIDIA/Windows: fix GPU loading by shipping keryx-llama.dll + the CUDA runtime DLLs, not by enabling this fallback.",
        help_heading = "OPoI / Inference"
    )]
    pub enable_cpu_inference: bool,

    #[clap(
        long = "no-shared-inference",
        help = "Bind OPoI inference to THIS process's own --cuda-device GPU instead of the globally-biggest card. Use when running one process per GPU (separate wallets/workers): it stops every process piling inference onto one shared card. Auto-on for a single-GPU process.",
        help_heading = "OPoI / Inference"
    )]
    pub no_shared_inference: bool,

    #[clap(
        long = "inference-policy",
        help = "Multi-GPU OPoI routing policy — how the miner ranks free eligible cards when a rig \
                has more than one GPU: speed (default; highest measured tokens/sec first), reward \
                (card serving the highest tier first), memory (most free VRAM first), pow-min \
                (lowest current PoW hashrate first, minimizing mining opportunity cost). \
                Env: KERYX_INFERENCE_POLICY.",
        help_heading = "OPoI / Inference",
        default_value = "speed"
    )]
    pub inference_policy: String,

    #[clap(
        long = "inference-cards",
        help = "Restrict OPoI inference to these CUDA device ordinals (comma-separated, e.g. 0,1); \
                cards not listed stay PoW-only. Empty/unset = every walk card may serve inference. \
                Env: KERYX_INFERENCE_CARDS.",
        help_heading = "OPoI / Inference"
    )]
    pub inference_cards: Option<String>,

    #[clap(
        long = "ipfs-url",
        help = "IPFS Kubo API URL for uploading inference results",
        help_heading = "OPoI / Inference",
        default_value = "http://127.0.0.1:5001"
    )]
    pub ipfs_url: String,

    #[clap(
        long = "escrow-key-file",
        help = "Path to the OPoI escrow private key file (auto-generated if absent)",
        help_heading = "OPoI / Inference",
        default_value = "escrow.key"
    )]
    pub escrow_key_file: String,

    #[clap(
        long = "escrow-cert",
        help = "Escrow delegation cert as 128 hex chars, for setups that cannot drop a file (HiveOS). Wins over --escrow-cert-file",
        help_heading = "OPoI / Inference"
    )]
    pub escrow_cert: Option<String>,

    #[clap(
        long = "escrow-cert-file",
        help = "Path to the escrow delegation cert produced by `keryx-cli delegate-escrow` (required from H6)",
        help_heading = "OPoI / Inference",
        default_value = "escrow.cert"
    )]
    pub escrow_cert_file: String,

    #[clap(
        long = "escrow-state-file",
        help = "Path to the escrow claim state file",
        help_heading = "OPoI / Inference",
        default_value = "escrow_state.json"
    )]
    pub escrow_state_file: String,

    #[clap(
        long = "intensity",
        value_name = "CSV",
        help = "Fixed grind batch per card, cgminer/sgminer style: batch = 2^intensity nonces. \
                Comma-separated, mapped to CUDA device order like --force-model: \
                --intensity 18,18,16 → GPU0 and GPU1 use 2^18 = 262144, GPU2 uses 2^16 = 65536. \
                Range 1-21 (clamped); a listed card is NOT autotuned, unlisted cards keep autotuning. \
                Higher is not automatically better: one launch must still finish well inside a ~100 ms \
                block window, and past a card's plateau a bigger batch only risks landing on a stale job.",
        help_heading = "OPoI / Inference"
    )]
    pub intensity: Option<String>,

    #[clap(
        long = "only-inference",
        visible_alias = "inference-only",
        help = "Serve OPoI inference, barely mine. The walk runs at the smallest batch with a duty-cycle \
                pause between launches (lowest power), and STOPS entirely while a request is being served \
                so the card answers as fast as it can, then goes back to a trickle. For rigs that want \
                inference rewards rather than PoW. Tune the idle duty with KERYX_ONLY_INFERENCE_DUTY_MS \
                (default 250). Also relaxes the no-share wedge supervisor, which would otherwise restart \
                the miner for not finding shares it is not trying to find.",
        help_heading = "OPoI / Inference"
    )]
    pub only_inference: bool,

    #[clap(
        long = "escrow-dir",
        visible_alias = "escrow-cert-dir",
        help = "Directory holding escrow.key, escrow.cert and escrow_state.json — like --models-dir, \
                point it OUTSIDE the miner directory so a miner update (e.g. a HiveOS reinstall, which \
                replaces the whole miner folder) cannot wipe your escrow key and claim state. Created \
                if absent. Also settable as KERYX_ESCROW_DIR. An --escrow-*-file given as a path still wins.",
        help_heading = "OPoI / Inference"
    )]
    pub escrow_dir: Option<String>,

    #[clap(
        long = "recover-escrow",
        help = "Rebuild escrow_state.json by querying the Keryx public API. Exits after recovery.",
        help_heading = "OPoI / Inference"
    )]
    pub recover_escrow: bool,

    #[clap(
        long = "resident-tree",
        help = "Hold the full possession Merkle tree in RAM so the per-block proof is built by \
                lookup instead of the optimized default level-5 sparse-checkpoint path. OFF by \
                default because the dense tree costs ~2x the blob in RAM (~12 GB at tier 0, tens \
                of GB above) — do NOT enable on low-RAM rigs. Worth considering for SOLO (lower \
                proof-release latency can win chain races) and unusually high-share-rate pool rigs; \
                normal pool miners should keep the much smaller sparse tree.",
        help_heading = "Mining"
    )]
    pub resident_tree: bool,

    #[clap(
        long = "no-resident-tree",
        help = "Force the resident tree OFF even if KERYX_RESIDENT_TREE=1 is set in the environment \
                (e.g. left in a flight sheet). This is already the default; use it to guarantee off.",
        help_heading = "Mining"
    )]
    pub no_resident_tree: bool,

    #[clap(
        long = "recover-escrow-api",
        help = "Base URL of the Keryx API to use for escrow recovery",
        help_heading = "OPoI / Inference",
        default_value = "https://keryx-labs.com"
    )]
    pub recover_escrow_api: String,

    // ── Mining ────────────────────────────────────────────────────────────────
    #[clap(short, long, help = "Enable debug logging level")]
    pub debug: bool,

    #[clap(
        long = "plain-log-file",
        help = "Write plain text logs to this file path (also KERYX_PLAIN_LOG_FILE). With the interactive dashboard the default is keryx-miner.log, rotated at 64 MiB; give an empty path to disable it. Classic mode writes no file unless one is given.",
        help_heading = "Monitoring"
    )]
    pub plain_log_file: Option<String>,

    #[clap(
        long = "no-tui",
        help = "Disable the interactive terminal dashboard and retain the classic line-oriented logs. The dashboard is selected automatically only on an interactive terminal; use this flag for HiveOS, mmpOS, log collectors and supervisors.",
        help_heading = "Mining"
    )]
    pub no_tui: bool,

    #[clap(
        long = "no-notify-zstd",
        help = "Do not ask the pool for zstd-compressed job headers (also KERYX_NOTIFY_ZSTD=0). Jobs then arrive as plain hex, as before.",
        help_heading = "Mining"
    )]
    pub no_notify_zstd: bool,

    #[clap(
        long = "no-proof-zstd",
        help = "Never submit zstd-compressed proofs, even if the pool offers them (also KERYX_PROOF_ZSTD=0). Proofs then go as base64 or hex, as before.",
        help_heading = "Mining"
    )]
    pub no_proof_zstd: bool,

    #[clap(
        long = "force-tui",
        help = "Always start the interactive dashboard, even when stdin/stdout/stderr are not a TTY (e.g. under a wrapper, tmux/screen without a full TTY, or a non-'dumb' redirected terminal). Bypasses the automatic interactive-terminal check. If both --force-tui and --no-tui are given, --no-tui wins. A matching (non-legacy) GPU plugin is still required.",
        help_heading = "Mining"
    )]
    pub force_tui: bool,

    #[clap(short = 'a', long = "mining-address", help = "The Keryx address for the miner reward")]
    pub mining_address: Option<String>,

    #[clap(short = 's', long = "keryxd-address", default_value = "127.0.0.1", help = "The IP of the keryxd instance, or a pool URL: stratum+tcp://host:port, or stratum+ssl://host:port (also stratum+tls://) for an encrypted TLS pool connection")]
    pub keryxd_address: String,

    #[clap(
        long = "backup-pool",
        value_name = "URL",
        help = "Backup/failover pool as a full URL (stratum+tcp://host:port or stratum+ssl://host:port). Repeatable — pass it multiple times to define a PRIORITY LIST tried in the order given. If the primary (-s) fails hard (no job for ~90s or the connection drops), the miner fails over to the next pool; in the background it keeps probing higher-priority pools and switches back as soon as one recovers. Uses the same wallet/password as -s. OFF entirely unless at least one is set."
    )]
    pub backup_pool: Vec<String>,

    #[clap(short, long, help = "Keryxd port [default: Mainnet = 22110, Testnet = 22210]")]
    port: Option<u16>,

    #[clap(
        long = "pool-password",
        default_value = "x",
        help = "Stratum pool password (sent in mining.authorize). Most keryx pools ignore it; on suprnova set e.g. 'd=16' for static difficulty 16. Do NOT use -p for this — -p is --port."
    )]
    pub pool_password: String,

    #[clap(long = "pool-ca-file", help = "Extra PEM certificate authority trusted for stratum+ssl:// pools")]
    pub pool_ca_file: Option<String>,

    #[clap(long, help = "Use testnet instead of mainnet [default: false]")]
    pub testnet: bool,

    #[clap(short = 't', long = "threads", help = "Amount of CPU miner threads to launch [default: 0]")]
    pub num_threads: Option<u16>,

    #[clap(
        long = "api-bind",
        help = "Serve a JSON stats HTTP API at host:port (e.g. 127.0.0.1:4067). Endpoints: / or /stats (generic), /mmpos (mmpOS format). For HiveOS/mmpos/dashboards. Disabled if unset.",
        help_heading = "Monitoring"
    )]
    pub api_bind: Option<String>,

    #[clap(
        long = "suprrigs-host",
        value_name = "HOST[:PORT]",
        help = "Report to a SuprRigs fleet master at HOST[:PORT] (default port 8421). Skips local network discovery.",
        help_heading = "Monitoring"
    )]
    pub suprrigs_host: Option<String>,

    #[clap(
        long = "no-discover",
        help = "Do not listen for a SuprRigs master on the local network (default: auto-discover on the LAN).",
        help_heading = "Monitoring"
    )]
    pub no_discover: bool,

    #[clap(
        long = "allow-master-control",
        help = "Allow the paired SuprRigs master to start, stop, restart, switch jobs, or apply card settings on this rig.",
        help_heading = "Monitoring"
    )]
    pub allow_master_control: bool,

    #[clap(
        long = "idle",
        help = "Start in SuprRigs idle mode: do not mine yet; wait to be started from the paired SuprRigs master (requires --allow-master-control).",
        help_heading = "Monitoring"
    )]
    pub idle: bool,

    #[clap(
        long = "master-relearn",
        help = "Forget the previously paired SuprRigs master key so this rig can pair with a new master.",
        help_heading = "Monitoring"
    )]
    pub master_relearn: bool,

    #[clap(
        long = "disable-gpu",
        help = "Disable all GPU workers and mine on CPU only, even if GPUs are present [default: false]",
        long_help = "Skip loading the GPU worker plugins entirely and mine on CPU only, even if GPUs are present in the system. \
If --threads is not given, it defaults to the number of physical CPU cores. Note: KeryxHash on CPU is orders of magnitude slower than on a GPU."
    )]
    pub disable_gpu: bool,

    #[clap(
        long = "delete-autotune",
        help = "Delete the saved autotune cache on startup and re-tune from scratch [default: false]",
        long_help = "Delete the launch-tuning cache (~/.keryx/v4tune.json) before mining and measure every GPU again \
from scratch. The cache is already invalidated automatically whenever the miner version changes, so this is only \
needed to force a re-measurement within the SAME version — e.g. after changing GPUs, risers, power limits or clocks, \
or if a card seems to be stuck on a bad batch size. Costs a few seconds per GPU at startup; the fresh result is saved \
back to the cache."
    )]
    pub delete_autotune: bool,

    #[clap(
        long = "mine-when-not-synced",
        help = "Mine even when keryxd says it is not synced",
        long_help = "Mine even when keryxd says it is not synced, only useful when passing `--allow-submit-block-when-not-synced` to keryxd  [default: false]"
    )]
    pub mine_when_not_synced: bool,

    #[clap(
        long = "model-dir",
        value_name = "DIR",
        help = "Directory to look for AND download the OPoI models (default: 'models' next to the miner binary)",
        long_help = "Directory holding the OPoI model folders (<DIR>/<Model-Name>/model.gguf). The miner LOOKS for \
models here and also SAVES downloads here — point it at a shared/network directory to reuse one model store across \
rigs (e.g. --model-dir /mnt/share/keryx-models). Created if missing. If the directory is not writable (read-only \
share), pre-staged models still load but downloads of missing models will fail. \
Default: the 'models' folder next to the miner binary."
    )]
    pub model_dir: Option<String>,

    #[clap(
        long = "hiveos",
        help = "HiveOS mode: keep models in /hive/miners/custom/models so they survive miner upgrades",
        long_help = "HiveOS mode. Defaults the model directory to /hive/miners/custom/models — OUTSIDE the \
versioned miner directory — so the 6-28 GB models survive miner upgrades (HiveOS extracts each new version \
into a fresh folder, wiping a models/ kept next to the binary). The bundled h-run.sh passes this flag \
automatically. An explicit --model-dir overrides it. If /hive/miners/custom/models cannot be created/used, \
the miner warns and falls back to the default 'models' folder next to the binary (mining continues)."
    )]
    pub hiveos: bool,
}

/// The `--hiveos` default model store — outside the versioned miner dir, survives upgrades.
const HIVEOS_MODEL_DIR: &str = "/hive/miners/custom/models";

/// Validate a model-dir path and return the canonical directory: expand a leading `~/`, create the
/// directory if missing, reject non-directories, canonicalize. Warns (does not fail) when the dir is
/// not writable — pre-staged models still load there; only downloads of missing models would fail.
fn resolve_model_dir(raw: &str) -> Result<std::path::PathBuf, Error> {
    let expanded = if let Some(rest) = raw.strip_prefix("~/") {
        std::env::var("HOME")
            .map(|h| std::path::PathBuf::from(h).join(rest))
            .map_err(|_| Error::from(format!("model dir '{}': cannot expand '~' (HOME not set)", raw)))?
    } else {
        std::path::PathBuf::from(raw)
    };
    if !expanded.exists() {
        std::fs::create_dir_all(&expanded)
            .map_err(|e| Error::from(format!("model dir '{}': cannot create directory: {}", raw, e)))?;
    }
    if !expanded.is_dir() {
        return Err(format!("model dir '{}': exists but is not a directory", raw).into());
    }
    let dir =
        expanded.canonicalize().map_err(|e| Error::from(format!("model dir '{}': cannot resolve path: {}", raw, e)))?;
    let probe = dir.join(".keryx-writetest");
    match std::fs::File::create(&probe) {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
        }
        Err(e) => log::warn!(
            "model dir '{}' is not writable ({}) — pre-staged models will load, but downloads of missing models will FAIL. \
             Fix permissions if the miner needs to download.",
            dir.display(),
            e
        ),
    }
    Ok(dir)
}

/// Where `current` should live once `--escrow-dir` is in play: inside the directory when it is a
/// bare filename, and `None` (i.e. leave it alone) when the user already gave a path — that is what
/// keeps the per-file `--escrow-*-file` flags overriding the directory.
fn escrow_path_in(dir: &str, current: &str) -> Option<String> {
    if current.contains('/') || current.contains('\\') {
        return None;
    }
    Some(std::path::Path::new(dir).join(current).to_string_lossy().into_owned())
}

impl Opt {
    /// Re-homes the escrow files into `--escrow-dir` (or `KERYX_ESCROW_DIR`).
    ///
    /// The three escrow paths default to BARE FILENAMES, so they land in the process's working
    /// directory — which on HiveOS is the miner directory that a reinstall replaces wholesale,
    /// taking the escrow key and the claim state with it. Pointing them at a directory outside the
    /// miner folder is the same trick `--models-dir` already uses for model files.
    ///
    /// Only bare filenames are re-homed: an `--escrow-*-file` given WITH a path is left exactly as
    /// the user wrote it, so the per-file flags keep overriding the directory.
    pub fn resolve_escrow_dir(&mut self) {
        let dir = self
            .escrow_dir
            .clone()
            .or_else(|| std::env::var("KERYX_ESCROW_DIR").ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let Some(dir) = dir else { return };
        if let Err(e) = std::fs::create_dir_all(&dir) {
            log::warn!(
                "--escrow-dir '{}' could not be created ({}) — falling back to the working directory. \
                 Your escrow key and claim state will NOT survive a miner reinstall.",
                dir,
                e
            );
            return;
        }
        let mut moved = Vec::new();
        for (label, f) in [
            ("key", &mut self.escrow_key_file),
            ("cert", &mut self.escrow_cert_file),
            ("state", &mut self.escrow_state_file),
        ] {
            if let Some(p) = escrow_path_in(&dir, f) {
                *f = p;
                moved.push(label);
            }
        }
        if !moved.is_empty() {
            log::info!("escrow {} file(s) live in '{}' (survives a miner update).", moved.join("/"), dir);
        }
    }

    pub fn process(&mut self) -> Result<(), Error> {
        self.resolve_escrow_dir();
        if self.recover_escrow {
            return Ok(());
        }
        if self.mining_address.is_none() {
            return Err("--mining-address is required".into());
        }
        // Model-dir resolution (BEFORE any model staging/prefetch runs). Precedence:
        //   1. explicit --model-dir — hard error on an unusable path (the user asked for it);
        //   2. --hiveos → /hive/miners/custom/models (survives miner upgrades) — falls back to
        //      the default <exe>/models with a WARN if /hive is unusable (packaging default:
        //      mining must not die on a box without the HiveOS layout).
        if let Some(raw) = &self.model_dir {
            let dir = resolve_model_dir(raw)?;
            log::info!("model dir: {} (via --model-dir)", dir.display());
            keryx_miner::slm::set_model_dir(dir);
        } else if self.hiveos {
            match resolve_model_dir(HIVEOS_MODEL_DIR) {
                Ok(dir) => {
                    log::info!("model dir: {} (via --hiveos — models survive miner upgrades)", dir.display());
                    keryx_miner::slm::set_model_dir(dir);
                }
                Err(e) => log::warn!(
                    "--hiveos: {} — falling back to the 'models' folder next to the miner binary \
                     (models will NOT survive miner upgrades).",
                    e
                ),
            }
        }
        if self.keryxd_address.is_empty() {
            self.keryxd_address = "127.0.0.1".to_string();
        }

        if !self.keryxd_address.contains("://") {
            let port_str = self.port().to_string();
            let (keryxd, port) = match self.keryxd_address.contains(':') {
                true => self.keryxd_address.split_once(':').expect("We checked for `:`"),
                false => (self.keryxd_address.as_str(), port_str.as_str()),
            };
            self.keryxd_address = format!("grpc://{}:{}", keryxd, port);
        }
        // Name the mode explicitly: `-s` doubles as pool URL and node address, and "keryxd address:
        // stratum+tcp://…" read as a bug to users. This line is the first thing to check when a
        // solo miner cannot reach its node (see README "Solo mining").
        if crate::client::stratum::is_stratum_url(&self.keryxd_address) {
            log::info!("pool address: {} (stratum)", self.keryxd_address);
            if self.keryxd_address.starts_with("stratum+tcp://") {
                log::warn!("Pool connection is not encrypted; use stratum+ssl:// if the pool offers it.");
            }
        } else {
            log::info!("keryxd address: {} (solo — mining direct to node)", self.keryxd_address);
        }

        if self.num_threads.is_none() {
            self.num_threads = Some(0);
        }

        Ok(())
    }

    fn port(&mut self) -> u16 {
        *self.port.get_or_insert(if self.testnet { 22210 } else { 22110 })
    }

    pub fn log_level(&self) -> LevelFilter {
        if self.debug {
            LevelFilter::Debug
        } else {
            LevelFilter::Info
        }
    }
}

#[cfg(test)]
mod escrow_dir_tests {
    use super::{escrow_path_in, Opt};

    #[test]
    fn bare_filenames_move_into_the_escrow_dir() {
        assert_eq!(escrow_path_in("/persist/keryx", "escrow.key").as_deref(), Some("/persist/keryx/escrow.key"));
        assert_eq!(escrow_path_in("/persist/keryx", "escrow.cert").as_deref(), Some("/persist/keryx/escrow.cert"));
        assert_eq!(
            escrow_path_in("/persist/keryx", "escrow_state.json").as_deref(),
            Some("/persist/keryx/escrow_state.json")
        );
    }

    #[test]
    fn an_explicit_path_is_left_alone() {
        // Absolute and relative paths both mean "the user chose this exact location".
        assert_eq!(escrow_path_in("/persist/keryx", "/etc/keryx/my.key"), None);
        assert_eq!(escrow_path_in("/persist/keryx", "../shared/escrow.key"), None);
        assert_eq!(escrow_path_in("/persist/keryx", "sub/escrow.key"), None);
    }

    #[test]
    fn a_trailing_slash_on_the_dir_does_not_double_up() {
        assert_eq!(escrow_path_in("/persist/keryx/", "escrow.key").as_deref(), Some("/persist/keryx/escrow.key"));
    }

    /// clap validates the whole command definition — including that every id named in a
    /// `conflicts_with*` / `requires*` list actually exists — but ONLY under `debug_assertions`.
    /// A release build skips those asserts, so a wrong id is not an error there: the rule is just
    /// silently never enforced. That is exactly what happened with the tier flags, which referenced
    /// `very_light`/`very_high` while clap derives ids in KEBAB-case from the field name
    /// (`very-light`/`very-high`). `--help` panicked in debug builds, and in the shipped release
    /// builds `--very-light --very-high` was quietly accepted together.
    ///
    /// This test runs the same validation deliberately, so a bad id fails CI instead of reaching a
    /// release as a silently dead constraint.
    #[test]
    fn clap_command_definition_is_valid() {
        use clap::CommandFactory;
        Opt::command().debug_assert();
    }

    /// The tier flags are mutually exclusive; prove the constraint is actually WIRED, not merely
    /// declared. Passing two tier pins must be rejected.
    #[test]
    fn mutually_exclusive_tier_flags_are_rejected() {
        use clap::CommandFactory;
        for (a, b) in [
            ("--very-light", "--very-high"),
            ("--very-light", "--light"),
            ("--light", "--high"),
            ("--high", "--very-high"),
            ("--very-high", "--tier=auto"),
            ("--very-high", "--ultra"),
            ("--ultra", "--very-ultra"),
            ("--very-ultra", "--max"),
            ("--very-light", "--max"),
            ("--light", "--tier=t1"),
            ("--high", "--tier=t3"),
            ("--ultra", "--tier=t5"),
            ("--very-ultra", "--tier=t6"),
            ("--max", "--tier=auto"),
            ("--max", "--very-max"),
            ("--very-max", "--tier=t8"),
            ("--very-light", "--very-max"),
        ] {
            let r = Opt::command().try_get_matches_from(vec!["keryx-miner", a, b]);
            assert!(r.is_err(), "{a} and {b} must conflict, but clap accepted them together");
        }
    }

    #[test]
    fn datacenter_tier_flags() {
        use clap::Parser;
        assert!(Opt::try_parse_from(["keryx-miner", "--ultra"]).unwrap().ultra);
        assert!(Opt::try_parse_from(["keryx-miner", "--very-ultra"]).unwrap().very_ultra);
        assert!(Opt::try_parse_from(["keryx-miner", "--max"]).unwrap().max);
        assert!(Opt::try_parse_from(["keryx-miner", "--ultra", "--very-ultra"]).is_err());
        assert!(Opt::try_parse_from(["keryx-miner", "--very-ultra", "--max"]).is_err());
        assert_eq!(Opt::try_parse_from(["keryx-miner", "--tier", "t7"]).unwrap().tier.as_deref(), Some("t7"));
        assert!(Opt::try_parse_from(["keryx-miner", "--very-max"]).unwrap().very_max);
        assert!(Opt::try_parse_from(["keryx-miner", "--max", "--very-max"]).is_err());
        assert_eq!(Opt::try_parse_from(["keryx-miner", "--tier", "t8"]).unwrap().tier.as_deref(), Some("t8"));
    }

    #[test]
    fn no_tui_flag_is_exposed_and_parsed() {
        use clap::Parser;
        let opt = Opt::try_parse_from(["keryx-miner", "--no-tui"]).expect("--no-tui must be a valid flag");
        assert!(opt.no_tui);
    }

    #[test]
    fn suprrigs_flags_are_exposed_and_parsed() {
        use clap::Parser;
        let opt = Opt::try_parse_from([
            "keryx-miner",
            "--suprrigs-host",
            "192.168.15.111:8421",
            "--no-discover",
            "--allow-master-control",
            "--idle",
            "--master-relearn",
        ])
        .expect("SuprRigs flags must parse cleanly");
        assert_eq!(opt.suprrigs_host.as_deref(), Some("192.168.15.111:8421"));
        assert!(opt.no_discover);
        assert!(opt.allow_master_control);
        assert!(opt.idle);
        assert!(opt.master_relearn);
    }
}
