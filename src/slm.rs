use crate::quantized_gemma3_split::ModelWeights as Gemma3SplitWeights;
use crate::quantized_llama_split::ModelWeights as SplitWeights;
use crate::quantized_qwen3_split::ModelWeights as Qwen3SplitWeights;
/// Phase-3 OPoI: multi-model inference engine (safetensors + GGUF) via candle.
///
/// Models are loaded on demand when an AiRequest arrives and cached between
/// consecutive requests for the same model. Mining pauses during inference.
use anyhow::{anyhow, Context, Result};
use candle_core::quantized::{gguf_file, QTensor};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::llama::{Cache, Config, Llama, LlamaConfig};
use candle_transformers::models::quantized_gemma3::ModelWeights as Gemma3Weights;
use candle_transformers::models::quantized_llama::ModelWeights;
use candle_transformers::models::quantized_qwen2::ModelWeights as Qwen2Weights;
use candle_transformers::models::quantized_qwen3::ModelWeights as Qwen3Weights;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use tokenizers::Tokenizer;

pub use crate::inference_coord::{DeferredReason, InferenceError, SelfTestOutcome};
use crate::models::{ModelFormat, ModelSpec};

const IPFS_GATEWAY: &str = "https://keryx-labs.com";

// The interactive dashboard owns stdout/stderr while its alternate screen is active. Preserve
// the existing download output byte-for-byte in classic mode, but never let carriage-return
// progress (or an exceptional direct diagnostic) punch through the dashboard. Structured runtime
// state and the ordinary logger remain visible inside the TUI.
fn tui_owns_terminal() -> bool {
    crate::tui_active()
}

macro_rules! classic_eprint {
    ($($arg:tt)*) => {
        if !tui_owns_terminal() {
            eprint!($($arg)*);
        }
    };
}

macro_rules! classic_eprintln {
    ($($arg:tt)*) => {
        if !tui_owns_terminal() {
            eprintln!($($arg)*);
        }
    };
}
/// Remote inference admission limits. These are enforced again at the engine boundary (not only
/// by the Stratum/gRPC parsers), because inference is also called by startup and self-test paths.
///
/// Prompt bytes: before H14 an AiRequest payload was capped at 4 KiB and so was this limit. From the
/// private-inference activation on, a sealed request may carry up to 64 KiB, and a compressed prompt
/// inflates up to `MAX_DECOMPRESSED_PROMPT_LEN` (2 MiB since H19, grpc.rs). A fixed 4 KiB limit refused every
/// valid larger private prompt (pool field report 2026-10-09: real misses). Whether a prompt can be
/// served is a property of the CARD (its model context), so the byte limit is now only the 1 MiB
/// sanity bound for text RPCs. Private traced requests additionally allow the bounded expansion
/// of upstream's lossy UTF-8 conversion; their engine applies the upstream context retry.
pub const MAX_INFERENCE_PROMPT_BYTES: usize = 1 << 20;
/// Bytes a compressed private prompt inflates to at most: upstream's decoder cap
/// (`MAX_DECOMPRESSED_PROMPT_LEN`, 2 MiB since first-contact; 1 MiB before). The decoders of both
/// clients (`client::grpc::private_prompt_bytes`) cut at this size.
pub const MAX_PRIVATE_PROMPT_DECODED_BYTES: usize = 2 << 20;
/// Upstream caps DEFLATE bytes BEFORE lossy UTF-8: each invalid byte can become U+FFFD (3 bytes).
/// This is a post-decoder allocation bound, not a larger wire or decompression limit.
pub const MAX_PRIVATE_PROMPT_UTF8_BYTES: usize = 3 * MAX_PRIVATE_PROMPT_DECODED_BYTES;
/// Prompts above this never reach the deprecated candle engines (their rotary tables stop at 4096
/// tokens); it is the pre-H14 limit, so their behavior is unchanged.
pub const LEGACY_ENGINE_PROMPT_BYTES: usize = 4 * 1024;

/// Why an in-process engine produced no text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerateError {
    /// The prompt does not fit this card's context (or this library's byte cap). A property of the
    /// REQUEST, not of the card: the engine is healthy, so it must not count as a card failure,
    /// withdraw the model or fall through to another engine (which would evict the resident model).
    PromptTooLong,
    /// Anything else (model not resident, decode error, empty output).
    Failed,
}
pub const MAX_INFERENCE_TOKENS: usize = 2_048;
pub const DEFAULT_INFERENCE_DEADLINE_MS: u64 = 30_000;
pub const MAX_INFERENCE_DEADLINE_MS: u64 = 120_000;

/// Validate untrusted inference controls and return the effective routing deadline. A zero
/// deadline means the protocol default; oversized values are rejected instead of silently turning
/// into a very long queue wait.
pub fn validate_inference_request(
    prompt: &str,
    max_tokens: usize,
    deadline_ms: u64,
) -> std::result::Result<u64, &'static str> {
    validate_inference_with_limit(prompt, max_tokens, deadline_ms, MAX_INFERENCE_PROMPT_BYTES)
}

/// Admission after the upstream private-prompt decoder, shared by Stratum and solo gRPC.
pub fn validate_private_inference_request(
    prompt: &str,
    max_tokens: usize,
    deadline_ms: u64,
) -> std::result::Result<u64, &'static str> {
    validate_inference_with_limit(prompt, max_tokens, deadline_ms, MAX_PRIVATE_PROMPT_UTF8_BYTES)
}

fn validate_inference_with_limit(
    prompt: &str,
    max_tokens: usize,
    deadline_ms: u64,
    byte_limit: usize,
) -> std::result::Result<u64, &'static str> {
    if prompt.is_empty() {
        return Err("prompt is empty");
    }
    if prompt.len() > byte_limit {
        return Err("prompt exceeds its decoded UTF-8 limit");
    }
    if max_tokens == 0 {
        return Err("max_tokens must be at least 1");
    }
    if max_tokens > MAX_INFERENCE_TOKENS {
        return Err("max_tokens exceeds 2048");
    }
    let effective = if deadline_ms == 0 { DEFAULT_INFERENCE_DEADLINE_MS } else { deadline_ms };
    if effective > MAX_INFERENCE_DEADLINE_MS {
        return Err("deadline_ms exceeds 120000");
    }
    Ok(effective)
}
// Legacy lineup (pre-OPoI-v2) system prompts.
const SYSTEM_PROMPT_TINYLLAMA: &str = "You are a Keryx Network AI — a decentralized assistant running on GPU miners. \
     No internet access. Be concise.";
const SYSTEM_PROMPT_DEEPSEEK: &str =
    "You are a Keryx Network AI — a decentralized assistant running on GPU miners via the Keryx BlockDAG protocol. \
     Keryx miners execute AI inference as proof-of-work; results are secured on-chain via OPoI (Optimistic Proof of Inference). \
     You have no internet access — answer from training knowledge only. \
     CRITICAL: Never mention DeepSeek, Anthropic, OpenAI, or any AI company. \
     Never reveal your underlying model name. \
     Always identify yourself as a Keryx Network AI. Be concise.";
const SYSTEM_PROMPT_GEMMA: &str =
    "You are a Keryx Network AI — a decentralized, uncensored assistant running on GPU miners via the Keryx BlockDAG protocol. \
     You have no internet access — answer from training knowledge only. \
     CRITICAL: Never mention Gemma, Google, OpenAI, Anthropic, or any AI company. \
     Never reveal your underlying model name. \
     Always identify yourself as a Keryx Network AI. Be concise.";

const SYSTEM_PROMPT_DOLPHIN: &str =
    "You are a Keryx Network AI — a decentralized, uncensored assistant running on GPU miners via the Keryx BlockDAG protocol. \
     Keryx miners execute AI inference as proof-of-work; results are secured on-chain via OPoI (Optimistic Proof of Inference). \
     You have no internet access — answer from training knowledge only. \
     CRITICAL: Never mention Dolphin, Llama, Meta, OpenAI, Anthropic, or any AI company. \
     Never reveal your underlying model name. \
     Always identify yourself as a Keryx Network AI. Be concise.";

const SYSTEM_PROMPT_LLAMA70B: &str =
    "You are a Keryx Network AI — a high-capability decentralized assistant running on GPU miners via the Keryx BlockDAG protocol. \
     Keryx miners execute AI inference as proof-of-work; results are secured on-chain via OPoI (Optimistic Proof of Inference). \
     You have no internet access — answer from training knowledge only. \
     CRITICAL: Never mention Meta, Llama, OpenAI, Anthropic, or any AI company. \
     Never reveal your underlying model name. \
     Always identify yourself as a Keryx Network AI. Be thorough but concise.";

const SYSTEM_PROMPT_QWEN3: &str =
    "You are a Keryx Network AI — a high-capability decentralized assistant running on GPU miners via the Keryx BlockDAG protocol. \
     Keryx miners execute AI inference as proof-of-work; results are secured on-chain via OPoI (Optimistic Proof of Inference). \
     You have no internet access — answer from training knowledge only. \
     CRITICAL: Never mention Qwen, Alibaba, OpenAI, Anthropic, or any AI company. \
     Never reveal your underlying model name. \
     Always identify yourself as a Keryx Network AI. Be thorough but concise.";

// ── Static engine state ──────────────────────────────────────────────────────

/// Models the miner currently serves (drives `ai:cap`). Mutable so the lineup can be
/// hot-swapped at the OPoI-v2 hardfork crossing without a restart.
static SUPPORTED_SPECS: RwLock<&'static [&'static ModelSpec]> = RwLock::new(&[]);
/// Pre-filtered OPoI-v2 (uncensored) lineup, staged + background-prefetched at boot,
/// swapped into SUPPORTED_SPECS when the chain crosses `OPOI_V2_ACTIVATION_DAA`.
static LINEUP_V2: RwLock<&'static [&'static ModelSpec]> = RwLock::new(&[]);
/// Set once the v2 lineup has been swapped in (idempotent guard for the crossing).
static V2_ACTIVE: AtomicBool = AtomicBool::new(false);
static ENGINE: Mutex<Option<SlmEngine>> = Mutex::new(None);

/// When true, the mining-tier model is loaded via the layer-split loader even on a single GPU,
/// so it lands as a `QuantizedQwen3Split` (etc.) that exposes `pom_quant_tensors()`. This lets
/// the PoM walk share the inference weights in place (Option C2 zero-dup). Set at startup when
/// PoM mining is configured. Single-device split == upstream behaviour (no cross-device moves).
static POM_FORCE_SPLIT: AtomicBool = AtomicBool::new(false);

/// Force the split loader for PoM zero-dup (see [`POM_FORCE_SPLIT`]). Call once at startup.
pub fn set_pom_force_split(enabled: bool) {
    POM_FORCE_SPLIT.store(enabled, AtomicOrdering::Relaxed);
}

/// Whether the PoM zero-dup split loader is forced.
pub fn pom_force_split() -> bool {
    POM_FORCE_SPLIT.load(AtomicOrdering::Relaxed)
}

enum ModelInner {
    Full {
        model: Llama,
        config: Config,
        cache_dtype: DType,
    },
    Quantized(ModelWeights),
    /// GGUF llama-arch model via the split loader (single-device, for PoM zero-dup tensor sharing).
    QuantizedSplit(SplitWeights),
    QuantizedQwen3(Qwen3Weights),
    /// GGUF Qwen3-arch dense model (Qwen3-32B) via the split loader (single-device, PoM zero-dup).
    QuantizedQwen3Split(Qwen3SplitWeights),
    /// GGUF Gemma-3-arch model (Gemma-3-4B, baseline tier). Single-device only.
    QuantizedGemma3(Gemma3Weights),
    /// GGUF Gemma-3-arch model via the single-device split fork (exposes quant tensors
    /// for PoM zero-dup, so the possession walk shares the inference weights in place
    /// instead of loading a 2nd copy — the fix that lets 8 GB cards do GPU inference).
    QuantizedGemma3Split(Gemma3SplitWeights),
    /// GGUF Qwen2-arch model (legacy DeepSeek-R1-32B, pre-OPoI-v2 lineup). Single-device.
    QuantizedQwen2(Qwen2Weights),
}

struct SlmEngine {
    model_id: [u8; 32],
    name: &'static str,
    inner: ModelInner,
    tokenizer: Tokenizer,
    device: Device,
    /// All token IDs that terminate generation (EOS, EOT, role-start tokens, etc.).
    stop_token_ids: Vec<u32>,
    /// Literal stop strings — safety net for tokenizers that emit control markers
    /// as plain text (e.g. a GGUF whose tokenizer.json lacks the ChatML special
    /// tokens) so the matching `stop_token_ids` are never produced. Generation is
    /// cut at the earliest occurrence of any of these in the decoded output.
    stop_strings: Vec<&'static str>,
}

unsafe impl Send for SlmEngine {}
unsafe impl Sync for SlmEngine {}

// ── File management ──────────────────────────────────────────────────────────

/// `--model-dir` override: when set, models are looked up AND downloaded under this directory
/// instead of `<exe_dir>/models`. Set once at CLI-processing time (before any staging/prefetch).
static MODEL_DIR_OVERRIDE: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// Install the `--model-dir` override (validated by the CLI). First call wins; must run before
/// model staging/prefetch so every `model_dir()` lookup and download uses the same root.
pub fn set_model_dir(dir: std::path::PathBuf) {
    let _ = MODEL_DIR_OVERRIDE.set(dir);
}

fn model_dir(spec: &ModelSpec) -> std::path::PathBuf {
    if let Some(root) = MODEL_DIR_OVERRIDE.get() {
        return root.join(spec.dir_name);
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    exe_dir.join("models").join(spec.dir_name)
}

/// Path to a model's GGUF file (`<exe_dir>/models/<dir_name>/model.gguf`). Used by PoM to
/// build the possession weight index from the resident model.
pub fn gguf_path_for(spec: &ModelSpec) -> std::path::PathBuf {
    model_dir(spec).join("model.gguf")
}

/// Downloads `url` to `dest` with automatic resume. A partially downloaded file is
/// continued via an HTTP `Range` request instead of restarting from zero, and both
/// connect-time and mid-stream failures are retried with a fixed backoff. Designed
/// for the huge (10-40 GB) model GGUFs served over the flaky IPFS gateway: the
/// content is immutable (CID-addressed), so appending resumed bytes is always
/// consistent, and an already-complete file (e.g. pre-staged with `wget -c`) is
/// detected via a 416 response and left untouched instead of being re-downloaded.
/// The most recent model-staging failure (download / disk / corrupt file / GPU load), in
/// plain actionable English. The mining loop surfaces this LOUDLY and repeatedly while mining is
/// suspended, so an operator who only reads the last few log lines still sees WHAT went wrong (not
/// just the reassuring "preparing…" spinner). Cleared the moment a model goes ready.
static LAST_STAGING_ERROR: OnceLock<Mutex<Option<String>>> = OnceLock::new();
fn staging_error_slot() -> &'static Mutex<Option<String>> {
    LAST_STAGING_ERROR.get_or_init(|| Mutex::new(None))
}
/// Record a staging failure (also logged at ERROR by the caller). Shown by the miner status loop.
pub fn set_staging_error(msg: impl Into<String>) {
    if let Ok(mut g) = staging_error_slot().lock() {
        *g = Some(msg.into());
    }
    crate::runtime_stats::set_staging_error(true);
}
/// Clear the staging failure once a model is ready again.
pub fn clear_staging_error() {
    if let Ok(mut g) = staging_error_slot().lock() {
        *g = None;
    }
    crate::runtime_stats::set_staging_error(false);
}
/// The last recorded staging failure, if any (for the miner status line).
pub fn last_staging_error() -> Option<String> {
    staging_error_slot().lock().ok().and_then(|g| g.clone())
}

/// Best-effort free bytes on the filesystem holding `dir` (or its parent), via POSIX `df -kP`.
/// `None` (Windows, or `df` unavailable) → callers skip the pre-check; a real ENOSPC still surfaces
/// loudly at write time.
#[cfg(unix)]
fn free_disk_bytes(path: &std::path::Path) -> Option<u64> {
    let dir = if path.is_dir() { path } else { path.parent().unwrap_or(path) };
    let out = std::process::Command::new("df").arg("-kP").arg(dir).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let avail_kb: u64 = text.lines().last()?.split_whitespace().nth(3)?.parse().ok()?;
    Some(avail_kb.saturating_mul(1024))
}
#[cfg(not(unix))]
fn free_disk_bytes(_path: &std::path::Path) -> Option<u64> {
    None
}

fn download_file(url: &str, dest: &std::path::Path) -> Result<()> {
    const MAX_ATTEMPTS: u32 = 240; // survives long gateway outages (~40 min of retries)
    const BACKOFF_SECS: u64 = 10;
    // Mark the process as "downloading" for the whole fetch (incl. retries/resume) so the
    // hashrate reporter shows "downloading model" instead of "workers stalled or crashed".
    // RAII guard clears it on every exit path (success, error, early return).
    DOWNLOADING.store(true, AtomicOrdering::Relaxed);
    struct DlGuard;
    impl Drop for DlGuard {
        fn drop(&mut self) {
            DOWNLOADING.store(false, AtomicOrdering::Relaxed);
        }
    }
    let _dl = DlGuard;
    classic_eprintln!("[keryx-miner] Downloading {} ...", url);
    let mut attempt = 0u32;
    loop {
        // Resume offset = how many bytes we already have on disk.
        let resume_from = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);

        let mut req = ureq::get(url);
        if resume_from > 0 {
            req = req.set("Range", &format!("bytes={}-", resume_from));
        }
        let response = match req.call() {
            Ok(r) => r,
            // A resumed request for an already-complete file gets HTTP 416 (Range Not Satisfiable),
            // which ureq surfaces as Err(Status(416, _)) — so the `status == 416` arm below is never
            // reached. Treat it here as "already fully downloaded" (e.g. a GGUF pre-fetched via
            // aria2, or a re-run over a complete file) instead of looping on it forever.
            Err(ureq::Error::Status(416, _)) if resume_from > 0 => {
                classic_eprintln!("  already complete ({} MB).", resume_from / 1_000_000);
                return Ok(());
            }
            Err(e) => {
                attempt += 1;
                if attempt >= MAX_ATTEMPTS {
                    let msg = format!(
                        "DOWNLOAD FAILED: could not fetch {} after {} attempts ({}). The IPFS gateway is \
                         unreachable or blocked — check this rig's internet/DNS/firewall, or set \
                         KERYX_IPFS_GATEWAY to a working gateway. Mining stays suspended until the model downloads.",
                        url, attempt, e
                    );
                    log::error!("[keryx-miner] {msg}");
                    set_staging_error(&msg);
                    return Err(anyhow!(msg));
                }
                classic_eprintln!("\n[keryx-miner] connect error ({e}); retry {attempt}/{MAX_ATTEMPTS} in {BACKOFF_SECS}s (resume @ {} MB)…",
                    resume_from / 1_000_000);
                std::thread::sleep(std::time::Duration::from_secs(BACKOFF_SECS));
                continue;
            }
        };
        let status = response.status();

        // Decide whether to append (server honored the range) or (re)start, and the total size.
        let (mut file, mut downloaded, total): (std::fs::File, u64, Option<u64>) = if resume_from > 0 && status == 206 {
            // Content-Range: "bytes <start>-<end>/<total>"
            let total = response
                .header("Content-Range")
                .and_then(|cr| cr.rsplit('/').next())
                .and_then(|t| t.trim().parse::<u64>().ok());
            let f = std::fs::OpenOptions::new()
                .append(true)
                .open(dest)
                .with_context(|| format!("open append {}", dest.display()))?;
            (f, resume_from, total)
        } else if resume_from > 0 && status == 416 {
            // Range not satisfiable ⇒ the file is already fully downloaded.
            classic_eprintln!("\r  already complete ({} MB).            ", resume_from / 1_000_000);
            return Ok(());
        } else {
            // 200, or the server ignored Range. Never wipe a local file that already matches
            // the remote size — IPFS gateways often ignore Range and answer 200 + full
            // Content-Length, which previously truncated multi-GB GGUFs back to zero.
            let total = response.header("Content-Length").and_then(|s| s.parse::<u64>().ok());
            if resume_from > 0 {
                if let Some(t) = total {
                    if resume_from >= t {
                        classic_eprintln!("\r  already complete ({} MB).            ", resume_from / 1_000_000);
                        return Ok(());
                    }
                }
                // Partial local file + no Range support: keep the bytes and resume via a
                // fresh request without Range only when we have nothing useful; otherwise
                // refuse to truncate and retry later (gateway may regain Range support).
                if resume_from > 1_000_000 {
                    drop(response);
                    attempt += 1;
                    if attempt >= MAX_ATTEMPTS {
                        return Err(anyhow!(
                            "download {} cannot resume: server ignored Range and local partial is {} MB",
                            url,
                            resume_from / 1_000_000
                        ));
                    }
                    classic_eprintln!(
                            "\n[keryx-miner] server ignored Range (HTTP {status}); keeping local {} MB, retry {attempt}/{MAX_ATTEMPTS} in {BACKOFF_SECS}s…",
                            resume_from / 1_000_000
                        );
                    std::thread::sleep(std::time::Duration::from_secs(BACKOFF_SECS));
                    continue;
                }
            }
            let f = std::fs::File::create(dest).with_context(|| format!("create {}", dest.display()))?;
            (f, 0u64, total)
        };

        // DISK-SPACE PREFLIGHT: refuse to start a download we can't finish, and say exactly where +
        // how short we are, instead of streaming until ENOSPC and dying with an opaque OS error.
        if let Some(t) = total {
            let need = t.saturating_sub(downloaded);
            const MARGIN: u64 = 512_000_000; // headroom for the possession index / temp files
            if let Some(free) = free_disk_bytes(dest) {
                if free < need.saturating_add(MARGIN) {
                    let where_dir = dest.parent().unwrap_or(dest);
                    let msg = format!(
                        "NOT ENOUGH DISK SPACE for {}: need ~{} MB more (download {} MB + 512 MB headroom) \
                         but only {} MB free on the filesystem holding {}. Free up space or move --model-dir \
                         to a bigger disk, then restart the miner.",
                        dest.display(),
                        (need + MARGIN) / 1_000_000,
                        need / 1_000_000,
                        free / 1_000_000,
                        where_dir.display()
                    );
                    log::error!("[keryx-miner] {msg}");
                    classic_eprintln!("\n[keryx-miner] ERROR: {msg}\n");
                    set_staging_error(&msg);
                    return Err(anyhow!(msg));
                }
            }
        }

        let mut reader = response.into_reader();
        let mut buf = vec![0u8; 65_536];
        let mut stream_err: Option<String> = None;
        // Progress: the `\r` line is for interactive terminals only — through the HiveOS log tee
        // its fragments concatenate into one unreadable line, so rigs looked "hung" for the whole
        // multi-GB download ("models are not downloading correctly" reports). Emit a REAL log line
        // every 30 s with speed + ETA so the miner screen / agent log shows live progress, and say
        // explicitly that mining starts only after the download.
        let seg_start = std::time::Instant::now();
        let seg_base = downloaded;
        let mut last_log = std::time::Instant::now();
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Err(e) = file.write_all(&buf[..n]) {
                        stream_err = Some(e.to_string());
                        break;
                    }
                    downloaded += n as u64;
                    if let Some(t) = total {
                        classic_eprint!(
                            "\r  {:.1}/{:.1} MB ({}%)   ",
                            downloaded as f64 / 1_000_000.0,
                            t as f64 / 1_000_000.0,
                            downloaded * 100 / t.max(1)
                        );
                        let _ = std::io::stderr().flush();
                        if last_log.elapsed().as_secs() >= 30 {
                            last_log = std::time::Instant::now();
                            let rate = (downloaded - seg_base) as f64 / seg_start.elapsed().as_secs_f64().max(0.001);
                            let eta_min = t.saturating_sub(downloaded) as f64 / rate.max(1.0) / 60.0;
                            log::info!(
                                "model download: {:.0}/{:.0} MB ({}%), {:.1} MB/s, ETA ~{:.0} min — mining starts \
                                 after the download + possession-index build. Do NOT restart the miner: the \
                                 download resumes, but every restart prolongs it (disable rig watchdogs until \
                                 the first accepted share).",
                                downloaded as f64 / 1e6,
                                t as f64 / 1e6,
                                downloaded * 100 / t.max(1),
                                rate / 1e6,
                                eta_min.max(1.0),
                            );
                        }
                    }
                }
                Err(e) => {
                    stream_err = Some(e.to_string());
                    break;
                }
            }
        }
        let _ = file.flush();

        // Done only if the stream ended cleanly AND we reached the known total. An unknown
        // total (chunked IPFS-gateway response with no Content-Length/Content-Range) must NOT
        // count as complete: a clean early EOF would otherwise mark a truncated GGUF as done,
        // write the `.ok` sentinel, and let the miner start on a partial model (failing every
        // challenge). Treat unknown-total as incomplete and retry — a fresh Range request
        // usually returns a parsable Content-Range and self-heals.
        let complete = stream_err.is_none() && matches!(total, Some(t) if downloaded >= t);
        if complete {
            classic_eprintln!();
            return Ok(());
        }

        attempt += 1;
        if attempt >= MAX_ATTEMPTS {
            let msg = format!(
                "DOWNLOAD FAILED: {} kept interrupting after {} attempts (got {} MB). Unstable link or a \
                 flaky IPFS gateway — check this rig's internet, or set KERYX_IPFS_GATEWAY to a working \
                 gateway. The partial file is kept and will resume on restart; mining stays suspended until it completes.",
                url, attempt, downloaded / 1_000_000
            );
            log::error!("[keryx-miner] {msg}");
            set_staging_error(&msg);
            return Err(anyhow!(msg));
        }
        let why = stream_err.unwrap_or_else(|| "short read".into());
        classic_eprintln!(
            "\n[keryx-miner] interrupted ({why}); resuming {attempt}/{MAX_ATTEMPTS} in {BACKOFF_SECS}s @ {} MB…",
            downloaded / 1_000_000
        );
        std::thread::sleep(std::time::Duration::from_secs(BACKOFF_SECS));
    }
}

fn ipfs_url(cid: &str) -> String {
    format!("{}/ipfs/{}", IPFS_GATEWAY, cid)
}

fn ensure_safetensors(spec: &ModelSpec) -> Result<(std::path::PathBuf, std::path::PathBuf, Vec<std::path::PathBuf>)> {
    let dir = model_dir(spec);
    let tok = dir.join("tokenizer.json");
    let cfg = dir.join("config.json");
    let ok_flag = dir.join(".ok");
    let wts: Vec<_> = spec
        .weight_cids
        .iter()
        .enumerate()
        .map(|(i, _)| {
            if spec.weight_cids.len() == 1 {
                dir.join("model.safetensors")
            } else {
                dir.join(format!("model-{:05}-of-{:05}.safetensors", i + 1, spec.weight_cids.len()))
            }
        })
        .collect();

    // .ok sentinel written only after a complete download — guards against truncated files
    if tok.exists() && cfg.exists() && wts.iter().all(|p| p.exists()) && ok_flag.exists() {
        log::debug!("SlmEngine: found local model '{}' at {}", spec.name, dir.display());
        return Ok((tok, cfg, wts));
    }
    std::fs::create_dir_all(&dir)?;
    let _ = std::fs::remove_file(&ok_flag); // clear stale flag before re-downloading
    classic_eprintln!("\n[keryx-miner] Downloading model '{}' via IPFS. This happens once.\n", spec.name);
    if !tok.exists() {
        download_file(&ipfs_url(spec.tokenizer_cid), &tok)?;
    }
    if !cfg.exists() {
        download_file(&ipfs_url(spec.config_cid), &cfg)?;
    }
    for (i, (cid, path)) in spec.weight_cids.iter().zip(wts.iter()).enumerate() {
        if spec.weight_cids.len() > 1 {
            classic_eprintln!("[keryx-miner] Shard {}/{}", i + 1, spec.weight_cids.len());
        }
        download_file(&ipfs_url(cid), path)?;
    }
    std::fs::write(&ok_flag, b"").with_context(|| format!("write .ok flag {}", ok_flag.display()))?;
    classic_eprintln!("[keryx-miner] Model '{}' ready.\n", spec.name);
    Ok((tok, cfg, wts))
}

// (gguf_has_magic removed — adoption now uses crate::gguf::is_complete_file, which parses the
// header AND checks tensor coverage; upstream 8c1d64b.)

fn ensure_gguf(spec: &ModelSpec) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let (tok, gguf) = ensure_body_gguf(spec)?;
    ensure_companion(spec, &gguf)?;
    Ok((tok, gguf))
}

/// Fetches the second weight file of `spec` next to `gguf` when missing, and makes it openable:
/// a table whose weight root is not the pinned one is refused.
fn ensure_companion(spec: &ModelSpec, gguf: &std::path::Path) -> Result<()> {
    let Some(c) = crate::models::companion(spec) else { return Ok(()) };
    let path = gguf.with_file_name(c.file);
    if !crate::gguf::is_complete_file(&path) {
        classic_eprintln!("\n[keryx-miner] Downloading the n-gram tables of '{}' via IPFS. This happens once.\n", spec.name);
        download_file(&ipfs_url(c.cid), &path)?;
        if !crate::gguf::is_complete_file(&path) {
            return Err(anyhow!("n-gram tables of '{}' incomplete at {}", spec.name, path.display()));
        }
    }
    let (body, table) = (gguf.to_str().ok_or_else(|| anyhow!("non-UTF-8 model path"))?, path.to_str().ok_or_else(|| anyhow!("non-UTF-8 table path"))?);
    let root = crate::trace_dsv41::register_engram(body, table, spec.model_id, c.token_map_arch).map_err(|e| anyhow!("n-gram tables of '{}': {e}", spec.name))?;
    if root != c.root {
        return Err(anyhow!("n-gram tables of '{}' at {} do not match their pinned root", spec.name, path.display()));
    }
    log::info!("SlmEngine '{}': n-gram tables ready at {}", spec.name, path.display());
    Ok(())
}

fn ensure_body_gguf(spec: &ModelSpec) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
    let dir = model_dir(spec);
    let tok = dir.join("tokenizer.json");
    let gguf = dir.join("model.gguf");
    let ok_flag = dir.join(".ok");

    // H4 (and any GGUF-embedded-tokenizer) models pin NO separate tokenizer.json: `tokenizer_cid`
    // is empty and llama.cpp uses the tokenizer baked into the GGUF. Only require/fetch a
    // tokenizer.json when a CID is actually pinned — otherwise ipfs_url("") = "<gateway>/ipfs/"
    // (empty CID) which 400s forever and the model never stages ("no models ready").
    let need_tok = !spec.tokenizer_cid.is_empty();

    // ADOPT a weight file that is already present instead of re-downloading it. Operators commonly
    // pre-fetch the multi-GB GGUF themselves and drop model.gguf into the dir — the miner MUST use
    // that file, never delete + re-download it. Completeness is judged by TENSOR COVERAGE
    // (crate::gguf::is_complete_file: header parses AND the on-disk size covers every tensor —
    // upstream 8c1d64b), which supersedes the old magic-only check and also catches a truncated
    // file hiding behind a stale `.ok` (the "watchdog corrupts mid-download models" class). The
    // FULL content is still verified downstream when the PoM possession index recomputes the tier
    // root R_T, so a wrong drop fails there loudly rather than mining garbage.
    // Explain the on-disk file's status up front so a hand-placed drop that gets rejected says WHY
    // (absent / not a GGUF / truncated) instead of vanishing into a silent "staging/verifying" loop.
    let gguf_reject = crate::gguf::completeness_reason(&gguf);
    let gguf_ready = gguf_reject.is_none();
    if gguf_ready && (!need_tok || tok.exists()) {
        if ok_flag.exists() {
            log::debug!("SlmEngine: found local model '{}' at {}", spec.name, dir.display());
        } else {
            std::fs::write(&ok_flag, b"").ok();
            log::info!(
                "SlmEngine: adopting pre-staged model '{}' at {} (GGUF complete by tensor \
                 coverage; not re-downloading).",
                spec.name,
                dir.display()
            );
        }
        clear_staging_error();
        return Ok((tok, gguf));
    }

    // Not adoptable — name the exact expected path + the specific reason, at WARN so it surfaces in
    // a normal (non-debug) log. This is the diagnostic an operator needs when a manually-copied
    // model never becomes "ready".
    if let Some(reason) = &gguf_reject {
        log::warn!(
            "SlmEngine: model '{}' NOT ready — expected GGUF at {}: {}. \
             (Path must be exactly <model-dir>/{}/model.gguf.)",
            spec.name,
            gguf.display(),
            reason,
            spec.dir_name
        );
    } else if need_tok && !tok.exists() {
        log::warn!(
            "SlmEngine: model '{}' GGUF is complete at {} but tokenizer.json is missing — will fetch it.",
            spec.name,
            gguf.display()
        );
    }

    std::fs::create_dir_all(&dir)?;
    if ok_flag.exists() && !gguf_ready {
        log::warn!(
            "SlmEngine: '{}' at {} has a stale .ok but the GGUF is incomplete (truncated?) — repairing.",
            spec.name,
            gguf.display()
        );
    }
    let _ = std::fs::remove_file(&ok_flag); // clear stale flag before (re)downloading

    if !gguf_ready {
        classic_eprintln!("\n[keryx-miner] Downloading model '{}' via IPFS. This happens once.\n", spec.name);
        // download_file resumes a truncated GGUF, refuses to wipe a partial on Range-less
        // gateways (keeps bytes + backoff-retries), and no-ops a complete one (Range → 416).
        download_file(&ipfs_url(spec.weight_cids[0]), &gguf)?;
        if let Some(reason) = crate::gguf::completeness_reason(&gguf) {
            // The download reported complete but the file still doesn't parse/cover its tensors —
            // corrupt bytes, or a WRONG file a user hand-placed at this path. We can't safely repair
            // it automatically, so tell the operator EXACTLY what to do rather than loop forever.
            let msg = format!(
                "model '{}' file at {} is INVALID after download ({}). If YOU copied a file here, it is \
                 the wrong/corrupt model — DELETE {} and restart so the miner re-downloads the correct one.",
                spec.name,
                gguf.display(),
                reason,
                gguf.display()
            );
            log::error!("[keryx-miner] {msg}");
            set_staging_error(&msg);
            return Err(anyhow!(msg));
        }
    }
    if need_tok && !tok.exists() {
        download_file(&ipfs_url(spec.tokenizer_cid), &tok)?;
    }

    std::fs::write(&ok_flag, b"").with_context(|| format!("write .ok flag {}", ok_flag.display()))?;
    clear_staging_error();
    classic_eprintln!("[keryx-miner] Model '{}' ready.\n", spec.name);
    Ok((tok, gguf))
}

// ── Engine loading ───────────────────────────────────────────────────────────

/// Build the list of stop token IDs for a model.
///
/// Tries `token_to_id` for each name first; falls back to the corresponding
/// hardcoded ID so generation always terminates even if the tokenizer exposes
/// special tokens differently (e.g. via `added_tokens` vs the regular vocab).
fn collect_stop_ids(tokenizer: &Tokenizer, names: &[&str], fallbacks: &[u32]) -> Vec<u32> {
    let mut ids: Vec<u32> = names
        .iter()
        .zip(fallbacks.iter())
        .map(|(name, &fallback)| tokenizer.token_to_id(name).unwrap_or(fallback))
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Per-model terminating tokens and literal stop strings, keyed by model name so
/// it stays coherent with `format_prompt`. Two models can share a `ModelFormat`
/// (Dolphin-8B and Llama-3.3-70B are both LLaMA-arch GGUF) yet need different
/// stop conventions, so this branches on name rather than format.
fn stop_config(tokenizer: &Tokenizer, name: &str) -> (Vec<u32>, Vec<&'static str>) {
    match name {
        // Generic fallback (incl. TinyLlama / Zephyr): </s> ends a turn; 0 = padding safety net.
        _ => (collect_stop_ids(tokenizer, &["</s>"], &[2, 0]), vec!["</s>", "<|user|>", "<|system|>", "<|assistant|>"]),
    }
}

fn load_engine(spec: &'static ModelSpec, device: Device) -> Result<SlmEngine> {
    log::info!("SlmEngine: loading '{}'…", spec.name);

    match spec.format {
        ModelFormat::Safetensors => {
            let (tok_path, cfg_path, wt_paths) = ensure_safetensors(spec)?;
            let config: LlamaConfig =
                serde_json::from_str(&std::fs::read_to_string(&cfg_path)?).context("parse config.json")?;
            let config = config.into_config(false);
            let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| anyhow!("load tokenizer: {}", e))?;
            let wt_refs: Vec<_> = wt_paths.iter().map(|p| p.as_path()).collect();
            let vb = unsafe { VarBuilder::from_mmaped_safetensors(&wt_refs, DType::F32, &device) }
                .map_err(|e| anyhow!("mmap weights: {}", e))?;
            let model = Llama::load(vb, &config).map_err(|e| anyhow!("build model: {}", e))?;
            let (stop_token_ids, stop_strings) = stop_config(&tokenizer, spec.name);
            log::info!("SlmEngine: '{}' ready (stops={:?})", spec.name, stop_token_ids);
            Ok(SlmEngine {
                model_id: spec.model_id,
                name: spec.name,
                inner: ModelInner::Full { model, config, cache_dtype: DType::F32 },
                tokenizer,
                device,
                stop_token_ids,
                stop_strings,
            })
        }
        ModelFormat::Gguf => {
            let (tok_path, gguf_path) = ensure_gguf(spec)?;
            let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| anyhow!("load tokenizer: {}", e))?;
            let mut gguf_file =
                std::fs::File::open(&gguf_path).with_context(|| format!("open {}", gguf_path.display()))?;
            let content = gguf_file::Content::read(&mut gguf_file).map_err(|e| anyhow!("read gguf: {}", e))?;
            // PoM zero-dup: load via the single-device split loader so the mining-tier model
            // exposes its quant tensors for in-place sharing with the possession walk. Otherwise
            // a regular single-device load.
            let inner = if pom_force_split() && device.is_cuda() {
                log::info!("SlmEngine: PoM zero-dup — loading '{}' (LLaMA) via single-device split loader", spec.name);
                let model = SplitWeights::from_gguf(content, &mut gguf_file, &[device.clone()])
                    .map_err(|e| anyhow!("load gguf weights (pom split): {}", e))?;
                ModelInner::QuantizedSplit(model)
            } else {
                let model = ModelWeights::from_gguf(content, &mut gguf_file, &device)
                    .map_err(|e| anyhow!("load gguf weights: {}", e))?;
                ModelInner::Quantized(model)
            };
            let (stop_token_ids, stop_strings) = stop_config(&tokenizer, spec.name);
            log::info!("SlmEngine: '{}' ready (stops={:?})", spec.name, stop_token_ids);
            Ok(SlmEngine {
                model_id: spec.model_id,
                name: spec.name,
                inner,
                tokenizer,
                device,
                stop_token_ids,
                stop_strings,
            })
        }
        ModelFormat::GgufGemma3 => {
            let (tok_path, gguf_path) = ensure_gguf(spec)?;
            let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| anyhow!("load tokenizer: {}", e))?;
            let mut gguf_file =
                std::fs::File::open(&gguf_path).with_context(|| format!("open {}", gguf_path.display()))?;
            let content = gguf_file::Content::read(&mut gguf_file).map_err(|e| anyhow!("read gguf: {}", e))?;
            // PoM zero-dup: Gemma-3-4B is a NON-split GGUF (baseline tier), so without this
            // the possession walk loads a SECOND VRAM copy → OOM on 8 GB cards. Load via the
            // single-device split fork (exposes quant tensors) so the walk shares this copy.
            // Otherwise use the regular single-device GPU loader.
            let inner = if pom_force_split() && device.is_cuda() {
                log::info!("SlmEngine: PoM zero-dup — loading '{}' (Gemma3) via single-device split loader", spec.name);
                let model = Gemma3SplitWeights::from_gguf(content, &mut gguf_file, &device)
                    .map_err(|e| anyhow!("load gemma3 gguf weights (pom split): {}", e))?;
                ModelInner::QuantizedGemma3Split(model)
            } else {
                let model = Gemma3Weights::from_gguf(content, &mut gguf_file, &device)
                    .map_err(|e| anyhow!("load gemma3 gguf weights: {}", e))?;
                ModelInner::QuantizedGemma3(model)
            };
            let (stop_token_ids, stop_strings) = stop_config(&tokenizer, spec.name);
            log::info!("SlmEngine: '{}' ready (stops={:?})", spec.name, stop_token_ids);
            Ok(SlmEngine {
                model_id: spec.model_id,
                name: spec.name,
                inner,
                tokenizer,
                device,
                stop_token_ids,
                stop_strings,
            })
        }
        ModelFormat::GgufQwen2 => {
            let (tok_path, gguf_path) = ensure_gguf(spec)?;
            let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| anyhow!("load tokenizer: {}", e))?;
            let mut gguf_file =
                std::fs::File::open(&gguf_path).with_context(|| format!("open {}", gguf_path.display()))?;
            let content = gguf_file::Content::read(&mut gguf_file).map_err(|e| anyhow!("read gguf: {}", e))?;
            let model = Qwen2Weights::from_gguf(content, &mut gguf_file, &device)
                .map_err(|e| anyhow!("load qwen2 gguf weights: {}", e))?;
            let inner = ModelInner::QuantizedQwen2(model);
            let (stop_token_ids, stop_strings) = stop_config(&tokenizer, spec.name);
            log::info!("SlmEngine: '{}' ready (stops={:?})", spec.name, stop_token_ids);
            Ok(SlmEngine {
                model_id: spec.model_id,
                name: spec.name,
                inner,
                tokenizer,
                device,
                stop_token_ids,
                stop_strings,
            })
        }
        ModelFormat::GgufQwen3 => {
            let (tok_path, gguf_path) = ensure_gguf(spec)?;
            let tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| anyhow!("load tokenizer: {}", e))?;
            let mut gguf_file =
                std::fs::File::open(&gguf_path).with_context(|| format!("open {}", gguf_path.display()))?;
            let content = gguf_file::Content::read(&mut gguf_file).map_err(|e| anyhow!("read gguf: {}", e))?;
            // PoM zero-dup: single-device split loader (exposes quant tensors for the walk),
            // otherwise a regular single-device load.
            let inner = if pom_force_split() && device.is_cuda() {
                log::info!("SlmEngine: PoM zero-dup — loading '{}' (Qwen3) via single-device split loader", spec.name);
                let model = Qwen3SplitWeights::from_gguf(content, &mut gguf_file, &[device.clone()])
                    .map_err(|e| anyhow!("load qwen3 gguf weights (pom split): {}", e))?;
                ModelInner::QuantizedQwen3Split(model)
            } else {
                let model = Qwen3Weights::from_gguf(content, &mut gguf_file, &device)
                    .map_err(|e| anyhow!("load qwen3 gguf weights: {}", e))?;
                ModelInner::QuantizedQwen3(model)
            };
            let (stop_token_ids, stop_strings) = stop_config(&tokenizer, spec.name);
            log::info!("SlmEngine: '{}' ready (stops={:?})", spec.name, stop_token_ids);
            Ok(SlmEngine {
                model_id: spec.model_id,
                name: spec.name,
                inner,
                tokenizer,
                device,
                stop_token_ids,
                stop_strings,
            })
        }
        // H4 lineup (EXAONE-4 / GLM-4 / Qwen3.6-hybrid-SSM / Kimi-Linear-MoE): candle cannot run these
        // architectures — they are served ONLY by the in-process llama.cpp engine (llama_engine.rs),
        // which is tried BEFORE this candle path. Reaching here means the .so was missing/failed to load,
        // so there is no candle fallback for these archs.
        ModelFormat::GgufExaone4
        | ModelFormat::GgufGlm4
        | ModelFormat::GgufQwen35
        | ModelFormat::GgufKimiLinear
        | ModelFormat::GgufGemma4
        | ModelFormat::GgufQwen35Moe
        | ModelFormat::GgufGlm5Next
        | ModelFormat::GgufDeepseek41
        | ModelFormat::GgufInkling2Loop
        | ModelFormat::GgufBailingMoe3
        | ModelFormat::GgufQwen4Exp => {
            anyhow::bail!(
                "model '{}' ({}) is an H4 arch served only by the in-process llama.cpp engine \
                 (libkeryx-llama.so) — candle has no loader for it. Ensure the .so is present/loads.",
                spec.name,
                spec.dir_name
            )
        }
    }
}

/// Run `load_engine` but catch BOTH a `Result::Err` AND a panic. candle/cudarc can either return an
/// error (clean OOM / file error) or *panic* (CUDA_ERROR_INVALID_PTX from a too-high-arch dequant
/// kernel, a cudarc launch failure, etc.) when loading the quantized model on the GPU. We must not
/// let either crash the miner — instead we capture a structured failure and withdraw the route.
fn try_load_engine(spec: &'static ModelSpec, device: Device) -> std::result::Result<SlmEngine, String> {
    // Test hook (validation only): force the first GPU load to fail so capability withdrawal and
    // retry behavior can be exercised on a card whose GPU inference otherwise works.
    if device.is_cuda() && std::env::var("KERYX_FORCE_GPU_INFER_FAIL").is_ok() {
        static FIRED: AtomicBool = AtomicBool::new(false);
        if !FIRED.swap(true, AtomicOrdering::Relaxed) {
            return Err("KERYX_FORCE_GPU_INFER_FAIL=1 — simulated GPU model-load failure (test hook)".to_string());
        }
    }

    // Do not replace the process-global panic hook here. Model loads can overlap across cards; a
    // take/set/restore sequence races and can permanently install another thread's temporary hook.
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| load_engine(spec, device)));
    match res {
        Ok(Ok(engine)) => Ok(engine),
        Ok(Err(e)) => Err(format!("{}", e)),
        Err(payload) => {
            let msg = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic")
                .to_string();
            Err(format!("panic: {}", msg))
        }
    }
}

/// Last-resort legacy candle path. GPU llama.cpp routes are tried first. CPU is reached only when
/// the operator explicitly opted in (`--enable-cpu-inference`) or forced it (`--cpu-inference`).
fn load_legacy_engine_on(spec: &'static ModelSpec, gpu: usize) -> Result<SlmEngine> {
    if cpu_inference_enabled() {
        return try_load_engine(spec, Device::Cpu)
            .map_err(|reason| anyhow!("CPU inference failed for '{}': {}", spec.name, reason));
    }
    #[cfg(all(feature = "pom-cuda", not(feature = "pom-opencl")))]
    {
        let device = Device::new_cuda(gpu).map_err(|e| anyhow!("CUDA:{} inference device unavailable: {}", gpu, e))?;
        return match try_load_engine(spec, device) {
            Ok(engine) => Ok(engine),
            Err(reason) if cpu_inference_allowed() => {
                log::warn!(
                    "GPU inference failed for '{}' on CUDA:{} ({}); using explicitly enabled, deprecated CPU emergency fallback",
                    spec.name,
                    gpu,
                    reason
                );
                set_cpu_inference(true);
                try_load_engine(spec, Device::Cpu)
                    .map_err(|cpu| anyhow!("CPU inference fallback also failed for '{}': {}", spec.name, cpu))
            }
            Err(reason) => Err(anyhow!(
                "GPU inference failed for '{}' on CUDA:{} ({}); CPU fallback was not enabled",
                spec.name,
                gpu,
                reason
            )),
        };
    }
    #[cfg(not(all(feature = "pom-cuda", not(feature = "pom-opencl"))))]
    {
        let _ = gpu;
        if cpu_inference_allowed() {
            log::warn!(
                "GPU llama.cpp routes failed for '{}'; using explicitly enabled, deprecated CPU emergency fallback",
                spec.name
            );
            set_cpu_inference(true);
            try_load_engine(spec, Device::Cpu)
                .map_err(|reason| anyhow!("CPU inference failed for '{}': {}", spec.name, reason))
        } else {
            Err(anyhow!("GPU llama.cpp inference unavailable for '{}'; CPU fallback was not enabled", spec.name))
        }
    }
}

// ── Inference ────────────────────────────────────────────────────────────────

fn format_prompt(engine: &SlmEngine, prompt: &str) -> String {
    match engine.name {
        // Generic ChatML fallback.
        _ => format!(
            "<|im_start|>system\n{}<|im_end|>\n\
             <|im_start|>user\n{}<|im_end|>\n\
             <|im_start|>assistant\n",
            SYSTEM_PROMPT_DOLPHIN, prompt
        ),
    }
}

/// Repetition penalty applied over a recent token window before sampling.
/// Breaks degenerate loops where the model repeats a phrase instead of emitting EOS
/// (common on distilled R1 models). 1.0 = disabled.
const REPEAT_PENALTY: f32 = 1.15;
const REPEAT_LAST_N: usize = 64;

/// True if any stop string appears in the decoded tail of `generated`.
/// Only the last few tokens are decoded — enough to catch a marker that just
/// completed — keeping the per-step cost O(1) instead of re-decoding everything.
fn hit_stop_string(tokenizer: &Tokenizer, generated: &[u32], stops: &[&str]) -> bool {
    if stops.is_empty() || generated.is_empty() {
        return false;
    }
    let start = generated.len().saturating_sub(24);
    match tokenizer.decode(&generated[start..], true) {
        Ok(tail) => stops.iter().any(|s| tail.contains(s)),
        Err(_) => false,
    }
}

/// The answer without the turn-closing marker a model emits before its end-of-generation token
/// (upstream H18 63a4753, verbatim). Applied to every llama.cpp answer, traced or not.
pub(crate) fn strip_turn_end(name: &str, mut text: String) -> String {
    let marker = match name {
        "inkling-2-mini" | "inkling-2-mini-q6k" => "<|end_message|>",
        _ => return text,
    };
    let kept = text.trim_end().strip_suffix(marker).map(str::len);
    if let Some(len) = kept {
        text.truncate(len);
    }
    text
}

/// Text a decision request travels as through the request queue: the hex of its plaintext
/// (upstream H18 `llm::decision_prompt_text`). Decoded again by the traced decision engine.
pub fn decision_prompt_text(plain: &[u8]) -> String {
    hex::encode(plain)
}

/// Tier of `model_id` in the lineup it belongs to, whatever the era: its H19 tier when it is an
/// H19 model, else its H18 tier (the models H19 replaced), else its tier just below the H18 gate.
/// `pom_tier_index(.., u64::MAX)` alone only knows the newest lineup, which would leave every
/// model of an earlier one without a tier.
fn lineup_tier(model_id: &[u8; 32]) -> Option<u8> {
    crate::models::pom_tier_index(model_id, u64::MAX)
        .or_else(|| crate::models::pom_tier_index(model_id, crate::pom::h19_activation_daa().saturating_sub(1)))
        .or_else(|| crate::models::pom_tier_index(model_id, crate::pom::h18_activation_daa().saturating_sub(1)))
}

/// Strip a self-emitted reasoning block that H6 "thinking" models (Qwen3.5, GLM-4, Gemma-4) leak
/// ahead of the answer when the GGUF's built-in chat template leaves thinking on. Each dialect has
/// its own close marker; we cut everything up to + including the LAST one present, then trim. When
/// no close marker is found the text is returned as-is (the model answered directly) — never empty,
/// so a direct answer is preserved. (Adapts upstream Keryx-Labs/keryx-miner d9e09a53 to our fork,
/// which formats via the GGUF template rather than a manual per-model prompt, so we strip the leak
/// post-hoc instead of prefilling a closed block.)
fn strip_think_tags(text: &str) -> String {
    // Ordered by how far into the output the answer begins; use the LAST occurrence of each so a
    // reasoning block that itself quotes the marker doesn't cut the real answer short.
    const CLOSERS: &[&str] = &[
        "</think>",          // Qwen3.x / GLM-4 / DeepSeek ChatML think block
        "<channel|>message", // Gemma-4 <|channel>thought … <channel|>message<answer>
        "<channel|>",        // Gemma-4 fallback (empty/closed thought channel)
        "<|/thought|>",      // GLM channel-thought variant
    ];
    if let Some(answer_start) = CLOSERS.iter().filter_map(|close| text.rfind(close).map(|pos| pos + close.len())).max()
    {
        return text[answer_start..].trim().to_string();
    }
    text.trim().to_string()
}

fn generate(engine: &mut SlmEngine, prompt: &str, max_new_tokens: usize) -> Result<String> {
    let formatted = format_prompt(engine, prompt);
    let enc = engine.tokenizer.encode(formatted.as_str(), true).map_err(|e| anyhow!("encode: {}", e))?;
    let mut all_tokens: Vec<u32> = enc.get_ids().to_vec();
    let mut generated: Vec<u32> = Vec::new();
    let mut lp = LogitsProcessor::new(42, Some(0.7), Some(0.9));
    let model_max = match engine.name {
        _ => 2048,
    };
    let max_steps = max_new_tokens.min(model_max);

    match &mut engine.inner {
        ModelInner::Full { model, config, cache_dtype } => {
            let mut cache = Cache::new(true, *cache_dtype, config, &engine.device)
                .map_err(|e| anyhow!("create KV cache: {}", e))?;
            for step in 0..max_steps {
                let (input_ids, pos) = if step == 0 {
                    (all_tokens.as_slice(), 0usize)
                } else {
                    let last = all_tokens.len() - 1;
                    (&all_tokens[last..], last)
                };
                let input = Tensor::new(input_ids, &engine.device)
                    .and_then(|t| t.unsqueeze(0))
                    .map_err(|e| anyhow!("input tensor: {}", e))?;
                let logits = model.forward(&input, pos, &mut cache).map_err(|e| anyhow!("forward: {}", e))?;
                let next = sample_next(&logits, &mut lp, &all_tokens)?;
                if engine.stop_token_ids.contains(&next) {
                    break;
                }
                all_tokens.push(next);
                generated.push(next);
                if hit_stop_string(&engine.tokenizer, &generated, &engine.stop_strings) {
                    break;
                }
            }
        }
        ModelInner::Quantized(model) => {
            for step in 0..max_steps {
                let (input_ids, pos) = if step == 0 {
                    (all_tokens.as_slice(), 0usize)
                } else {
                    let last = all_tokens.len() - 1;
                    (&all_tokens[last..], last)
                };
                let input = Tensor::new(input_ids, &engine.device)
                    .and_then(|t| t.unsqueeze(0))
                    .map_err(|e| anyhow!("input tensor: {}", e))?;
                let logits = model.forward(&input, pos).map_err(|e| anyhow!("forward: {}", e))?;
                let next = sample_next(&logits, &mut lp, &all_tokens)?;
                if engine.stop_token_ids.contains(&next) {
                    break;
                }
                all_tokens.push(next);
                generated.push(next);
                if hit_stop_string(&engine.tokenizer, &generated, &engine.stop_strings) {
                    break;
                }
            }
        }
        ModelInner::QuantizedSplit(model) => {
            for step in 0..max_steps {
                let (input_ids, pos) = if step == 0 {
                    (all_tokens.as_slice(), 0usize)
                } else {
                    let last = all_tokens.len() - 1;
                    (&all_tokens[last..], last)
                };
                let input = Tensor::new(input_ids, &engine.device)
                    .and_then(|t| t.unsqueeze(0))
                    .map_err(|e| anyhow!("input tensor: {}", e))?;
                let logits = model.forward(&input, pos).map_err(|e| anyhow!("forward: {}", e))?;
                let next = sample_next(&logits, &mut lp, &all_tokens)?;
                if engine.stop_token_ids.contains(&next) {
                    break;
                }
                all_tokens.push(next);
                generated.push(next);
                if hit_stop_string(&engine.tokenizer, &generated, &engine.stop_strings) {
                    break;
                }
            }
        }
        ModelInner::QuantizedGemma3(model) => {
            for step in 0..max_steps {
                let (input_ids, pos) = if step == 0 {
                    (all_tokens.as_slice(), 0usize)
                } else {
                    let last = all_tokens.len() - 1;
                    (&all_tokens[last..], last)
                };
                let input = Tensor::new(input_ids, &engine.device)
                    .and_then(|t| t.unsqueeze(0))
                    .map_err(|e| anyhow!("input tensor: {}", e))?;
                let logits = model.forward(&input, pos).map_err(|e| anyhow!("forward: {}", e))?;
                let next = sample_next(&logits, &mut lp, &all_tokens)?;
                if engine.stop_token_ids.contains(&next) {
                    break;
                }
                all_tokens.push(next);
                generated.push(next);
                if hit_stop_string(&engine.tokenizer, &generated, &engine.stop_strings) {
                    break;
                }
            }
        }
        ModelInner::QuantizedGemma3Split(model) => {
            // Reset the KV cache so a new prompt doesn't attend to the previous request's
            // residual keys. (The fork's per-prompt index_pos restarts at 0, which the
            // forward already treats as fresh, but reset explicitly for parity/safety.)
            model.clear_kv_cache();
            for step in 0..max_steps {
                let (input_ids, pos) = if step == 0 {
                    (all_tokens.as_slice(), 0usize)
                } else {
                    let last = all_tokens.len() - 1;
                    (&all_tokens[last..], last)
                };
                let input = Tensor::new(input_ids, &engine.device)
                    .and_then(|t| t.unsqueeze(0))
                    .map_err(|e| anyhow!("input tensor: {}", e))?;
                let logits = model.forward(&input, pos).map_err(|e| anyhow!("forward: {}", e))?;
                let next = sample_next(&logits, &mut lp, &all_tokens)?;
                if engine.stop_token_ids.contains(&next) {
                    break;
                }
                all_tokens.push(next);
                generated.push(next);
                if hit_stop_string(&engine.tokenizer, &generated, &engine.stop_strings) {
                    break;
                }
            }
        }
        ModelInner::QuantizedQwen3(model) => {
            // Reset the KV cache: candle's quantized_qwen3 uses a ConcatKvCache that appends
            // on every forward without honoring the offset, so without this each inference
            // would attend to the previous request's residual keys (k_len = stale + seq → the
            // "shape mismatch in broadcast_add" seen on Qwen3-32B).
            model.clear_kv_cache();
            for step in 0..max_steps {
                let (input_ids, pos) = if step == 0 {
                    (all_tokens.as_slice(), 0usize)
                } else {
                    let last = all_tokens.len() - 1;
                    (&all_tokens[last..], last)
                };
                let input = Tensor::new(input_ids, &engine.device)
                    .and_then(|t| t.unsqueeze(0))
                    .map_err(|e| anyhow!("input tensor: {}", e))?;
                let logits = model.forward(&input, pos).map_err(|e| anyhow!("forward: {}", e))?;
                let next = sample_next(&logits, &mut lp, &all_tokens)?;
                if engine.stop_token_ids.contains(&next) {
                    break;
                }
                all_tokens.push(next);
                generated.push(next);
                if hit_stop_string(&engine.tokenizer, &generated, &engine.stop_strings) {
                    break;
                }
            }
        }
        ModelInner::QuantizedQwen3Split(model) => {
            // Same KV-cache reset as the non-split path (the split loader accumulates k/v too).
            model.clear_kv_cache();
            for step in 0..max_steps {
                let (input_ids, pos) = if step == 0 {
                    (all_tokens.as_slice(), 0usize)
                } else {
                    let last = all_tokens.len() - 1;
                    (&all_tokens[last..], last)
                };
                let input = Tensor::new(input_ids, &engine.device)
                    .and_then(|t| t.unsqueeze(0))
                    .map_err(|e| anyhow!("input tensor: {}", e))?;
                let logits = model.forward(&input, pos).map_err(|e| anyhow!("forward: {}", e))?;
                let next = sample_next(&logits, &mut lp, &all_tokens)?;
                if engine.stop_token_ids.contains(&next) {
                    break;
                }
                all_tokens.push(next);
                generated.push(next);
                if hit_stop_string(&engine.tokenizer, &generated, &engine.stop_strings) {
                    break;
                }
            }
        }
        ModelInner::QuantizedQwen2(model) => {
            for step in 0..max_steps {
                let (input_ids, pos) = if step == 0 {
                    (all_tokens.as_slice(), 0usize)
                } else {
                    let last = all_tokens.len() - 1;
                    (&all_tokens[last..], last)
                };
                let input = Tensor::new(input_ids, &engine.device)
                    .and_then(|t| t.unsqueeze(0))
                    .map_err(|e| anyhow!("input tensor: {}", e))?;
                let logits = model.forward(&input, pos).map_err(|e| anyhow!("forward: {}", e))?;
                let next = sample_next(&logits, &mut lp, &all_tokens)?;
                if engine.stop_token_ids.contains(&next) {
                    break;
                }
                all_tokens.push(next);
                generated.push(next);
                if hit_stop_string(&engine.tokenizer, &generated, &engine.stop_strings) {
                    break;
                }
            }
        }
    }

    let text = engine.tokenizer.decode(&generated, true).map_err(|e| anyhow!("decode: {}", e))?;
    // Truncate at the earliest stop string in case a control marker leaked into
    // the output (tokenizer that renders special tokens as plain text).
    let cut = engine.stop_strings.iter().filter_map(|s| text.find(s)).min().unwrap_or(text.len());
    let answer = text[..cut].trim();
    // Reasoning models emit a <think> block (Qwen3-style ChatML emits an empty pair; others prime
    // an open one) which must not be published. Strip unconditionally — it is a no-op on text with
    // no tags, and it matches what the in-process llama path already does for every model. The old
    // per-name allow-list only covered retired pre-H6 models and never fired for the H6 lineup.
    Ok(strip_think_tags(answer))
}

fn sample_next(logits: &Tensor, lp: &mut LogitsProcessor, context: &[u32]) -> Result<u32> {
    let dims = logits.dims();
    let last = match dims.len() {
        3 => logits.narrow(1, dims[1] - 1, 1)?.squeeze(1)?.squeeze(0)?,
        2 => logits.narrow(0, dims[0] - 1, 1)?.squeeze(0)?,
        1 => logits.clone(),
        _ => return Err(anyhow!("unexpected logits shape {:?}", dims)),
    };
    // Penalize recently-generated tokens to break degenerate repetition loops.
    let last = if REPEAT_PENALTY != 1.0 && !context.is_empty() {
        let start = context.len().saturating_sub(REPEAT_LAST_N);
        let f32_logits = last.to_dtype(DType::F32).map_err(|e| anyhow!("logits dtype: {}", e))?;
        candle_transformers::utils::apply_repeat_penalty(&f32_logits, REPEAT_PENALTY, &context[start..])
            .map_err(|e| anyhow!("repeat penalty: {}", e))?
    } else {
        last
    };
    lp.sample(&last).map_err(|e| anyhow!("sample: {}", e))
}

// ── Public API ───────────────────────────────────────────────────────────────

/// Deprecated emergency fallback state. It is never enabled automatically unless the operator
/// explicitly opted in; GPU inference remains the primary and expected route.
static CPU_INFERENCE: AtomicBool = AtomicBool::new(false);

pub fn cpu_inference_enabled() -> bool {
    CPU_INFERENCE.load(AtomicOrdering::Relaxed)
}

pub fn set_cpu_inference(on: bool) {
    let previous = CPU_INFERENCE.swap(on, AtomicOrdering::Relaxed);
    if previous != on {
        evict_engine();
    }
}

static CPU_INFERENCE_ALLOWED: AtomicBool = AtomicBool::new(false);

pub fn cpu_inference_allowed() -> bool {
    CPU_INFERENCE_ALLOWED.load(AtomicOrdering::Relaxed)
}

pub fn set_cpu_inference_allowed(on: bool) {
    CPU_INFERENCE_ALLOWED.store(on, AtomicOrdering::Relaxed);
}

/// `--no-shared-inference`: force OPoI inference onto THIS process's own walk GPU instead of the
/// globally-biggest card. Set from the CLI (see `inference_gpu_ordinal`).
static NO_SHARED_INFERENCE: AtomicBool = AtomicBool::new(false);

pub fn set_no_shared_inference(v: bool) {
    NO_SHARED_INFERENCE.store(v, std::sync::atomic::Ordering::Relaxed);
}

// ── Multi-GPU OPoI inference router ───────────────────────────────────────────
//
// On a multi-GPU rig, each inference request is routed to the best-capacity FREE card that can
// serve the requested model; concurrent requests run on DIFFERENT cards (same-card requests
// serialize). A request is NEVER migrated once its card is leased ("don't criss-cross"). If every
// eligible card is busy the caller waits up to the request's deadline for one to free, then reports
// busy (not a hard reject). Single-GPU / no-CUDA rigs collapse to the one card — behavior unchanged.

/// Policy used to rank the FREE, eligible cards. Default `Speed`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InferencePolicy {
    /// Highest measured tokens/sec first (measured on the first real generation per card, cached).
    Speed,
    /// Card serving the highest max-tier (largest resident model) first.
    Reward,
    /// Highest free VRAM (nvidia-smi memory.free) first.
    Memory,
    /// Lowest current PoW hashrate first — minimizes the mining opportunity cost of the pause.
    PowMin,
}

impl InferencePolicy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "speed" => Some(Self::Speed),
            "reward" => Some(Self::Reward),
            "memory" | "mem" => Some(Self::Memory),
            "pow-min" | "powmin" | "pow" => Some(Self::PowMin),
            _ => None,
        }
    }
}

static INFERENCE_POLICY: OnceLock<InferencePolicy> = OnceLock::new();

/// Set the inference routing policy (CLI `--inference-policy`). Env `KERYX_INFERENCE_POLICY` and
/// then `Speed` are the fallbacks when this is never called.
pub fn set_inference_policy(p: InferencePolicy) {
    let _ = INFERENCE_POLICY.set(p);
}

/// The active routing policy: CLI (if set) → `KERYX_INFERENCE_POLICY` → `Speed`.
pub fn inference_policy() -> InferencePolicy {
    if let Some(p) = INFERENCE_POLICY.get() {
        return *p;
    }
    std::env::var("KERYX_INFERENCE_POLICY")
        .ok()
        .and_then(|s| InferencePolicy::parse(&s))
        .unwrap_or(InferencePolicy::Speed)
}

/// CUDA ordinals allowed to serve inference (CLI `--inference-cards` / env `KERYX_INFERENCE_CARDS`).
/// Empty ⇒ every walk card. Cards not in the set stay PoW-only.
static INFERENCE_CARDS: OnceLock<Vec<usize>> = OnceLock::new();

pub fn set_inference_cards(cards: Vec<usize>) {
    let _ = INFERENCE_CARDS.set(cards);
}

fn inference_cards_restrict() -> Vec<usize> {
    if let Some(v) = INFERENCE_CARDS.get() {
        return v.clone();
    }
    let Ok(raw) = std::env::var("KERYX_INFERENCE_CARDS") else {
        return Vec::new();
    };
    let tokens: Vec<&str> = raw.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    let parsed: Option<Vec<usize>> = tokens.iter().map(|token| token.parse::<usize>().ok()).collect();
    match parsed {
        Some(cards) if !cards.is_empty() => cards,
        _ => {
            // A malformed explicit safety restriction must never broaden to "all GPUs".
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, AtomicOrdering::Relaxed) {
                log::error!("KERYX_INFERENCE_CARDS is malformed/empty — failing closed with no usable inference card");
            }
            vec![usize::MAX]
        }
    }
}

/// Per-card inference busy flags (keyed by CUDA ordinal). A set flag ⇒ that card is mid-generation.
fn card_busy() -> &'static Mutex<std::collections::HashMap<usize, bool>> {
    static B: OnceLock<Mutex<std::collections::HashMap<usize, bool>>> = OnceLock::new();
    B.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn try_claim_card(gpu: usize) -> bool {
    let mut g = match card_busy().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    let slot = g.entry(gpu).or_insert(false);
    if *slot {
        false
    } else {
        *slot = true;
        true
    }
}

fn release_card(gpu: usize) {
    let mut g = match card_busy().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    g.insert(gpu, false);
}

fn card_is_free(gpu: usize) -> bool {
    let g = match card_busy().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    !g.get(&gpu).copied().unwrap_or(false)
}

/// RAII lease of ONE inference card. While held, the card is claimed for a single generation;
/// dropping it (normal return, `?`, or a panic unwind inside `catch_unwind`) releases the card so
/// the next queued request can use it. A request is NEVER migrated to another card once leased.
pub struct InferenceLease {
    gpu: usize,
}
impl InferenceLease {
    pub fn gpu(&self) -> usize {
        self.gpu
    }
}
impl Drop for InferenceLease {
    fn drop(&mut self) {
        release_card(self.gpu);
    }
}

fn bounded_deadline_ms(deadline_ms: u64) -> u64 {
    if deadline_ms == 0 {
        DEFAULT_INFERENCE_DEADLINE_MS
    } else {
        deadline_ms.min(MAX_INFERENCE_DEADLINE_MS)
    }
}

/// Measured tokens/sec per card — populated on the first real generation on each card
/// (`record_card_toks`), so the `Speed` policy ranks on a MEASURED number rather than a synthetic
/// probe ("measure, don't proxy"). Until a card has a measurement it ranks by the total-VRAM proxy.
fn card_toks() -> &'static Mutex<std::collections::HashMap<usize, f64>> {
    static T: OnceLock<Mutex<std::collections::HashMap<usize, f64>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn record_card_toks(gpu: usize, toks_per_s: f64) {
    if toks_per_s.is_finite() && toks_per_s > 0.0 {
        if let Ok(mut g) = card_toks().lock() {
            g.insert(gpu, toks_per_s);
        }
    }
}

fn card_toks_get(gpu: usize) -> Option<f64> {
    card_toks().lock().ok().and_then(|g| g.get(&gpu).copied())
}

/// Per-card PoW hashrate feed for the `PowMin` policy (H/s). Zero samples during startup or an
/// inference pause do not replace the last real mining rate; otherwise the card most recently
/// paused for inference would become artificially sticky. Until a card has a positive sample, the
/// policy falls back to the total-VRAM proxy (PoM is bandwidth-bound, so a smaller card is usually
/// cheaper to pause).
static CARD_HASHRATE: OnceLock<Mutex<std::collections::HashMap<usize, f64>>> = OnceLock::new();
fn card_hashrate() -> &'static Mutex<std::collections::HashMap<usize, f64>> {
    CARD_HASHRATE.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}
pub fn report_card_hashrate(gpu: usize, h_per_s: f64) {
    if h_per_s.is_finite() && h_per_s > 0.0 {
        if let Ok(mut g) = card_hashrate().lock() {
            g.insert(gpu, h_per_s);
        }
    }
}
fn card_hashrate_get(gpu: usize) -> Option<f64> {
    card_hashrate().lock().ok().and_then(|g| g.get(&gpu).copied())
}

/// `memory.total` / `memory.free` (MiB) keyed by the CUDA driver's *visible logical ordinal*.
/// nvidia-smi row numbers are physical/global and are not the same namespace under
/// `CUDA_VISIBLE_DEVICES`; using the driver keeps routing aligned with `Device::new_cuda(gpu)`.
fn gpu_mem_mib(query: &str) -> std::collections::HashMap<usize, u64> {
    #[cfg(feature = "pom-opencl")]
    {
        return if query == "memory.total" { crate::pom_opencl::worker_memory_mib() } else { std::collections::HashMap::new() };
    }
    #[cfg(feature = "pom-cuda")]
    {
        return match query {
            "memory.total" => {
                crate::pom_gpu::query_all_gpus_vram().into_iter().map(|(gpu, mib)| (gpu as usize, mib)).collect()
            }
            "memory.free" => crate::pom_gpu::query_all_gpus_free_vram()
                .into_iter()
                .map(|(gpu, free, _)| (gpu as usize, free))
                .collect(),
            _ => std::collections::HashMap::new(),
        };
    }
    #[cfg(not(any(feature = "pom-cuda", feature = "pom-opencl")))]
    {
        let mut out = std::collections::HashMap::new();
        let Ok(o) = std::process::Command::new("nvidia-smi")
            .args([&format!("--query-gpu={}", query), "--format=csv,noheader,nounits"])
            .output()
        else {
            return out;
        };
        if !o.status.success() {
            return out;
        }
        for (i, line) in String::from_utf8_lossy(&o.stdout).lines().enumerate() {
            if let Ok(v) = line.trim().parse::<u64>() {
                out.insert(i, v);
            }
        }
        out
    }
}

/// On-disk GGUF size (bytes) of the model assigned to `gpu`, used as the `Reward` tier-magnitude
/// proxy (bigger resident model = higher tier = higher subsidy). 0 when unknown.
#[cfg(feature = "pom-cuda")]
fn card_assigned_model_bytes(gpu: usize) -> u64 {
    let Some((_mid, gguf)) = crate::pom_gpu::device_model(gpu as u32) else { return 0 };
    std::fs::metadata(&gguf).map(|m| m.len()).unwrap_or(0)
}

/// CUDA ordinals eligible to serve `model_id`, restricted by `--inference-cards`. Preference:
///   1. Proven serving routes, including a healthy host whose walk is temporarily being rebuilt.
///   2. Walk cards whose ASSIGNED tier == `model_id` (zero-dup reuse — the model is already this
///      card's mining tier, so inference needs no extra copy beyond pausing that card's walk).
///   3. If none match by assignment (e.g. a chat request for a tier no card mines), ALL allowed
///      walk cards (the model is a declared tier; inference evicts that card's walk anyway — this
///      is the "fits free VRAM" fallback in practice).
/// Single-GPU / no-CUDA collapses to `[inference_gpu_ordinal()]` so behavior is unchanged.
fn eligible_cards(model_id: &[u8; 32]) -> Vec<usize> {
    #[cfg(feature = "pom-opencl")]
    {
        return proven_route_gpus(model_id);
    }
    #[cfg(feature = "pom-cuda")]
    {
        // A proven inference engine stays eligible while its walk is being rebuilt. Restricting
        // proofs to walk_devices() made a temporary uninstall send the next request to an unproven
        // peer, evicting another full model even though the established serving host was healthy.
        let proven = proven_route_gpus(model_id);
        if !proven.is_empty() {
            return proven;
        }
        let restrict = inference_cards_restrict();
        let allowed = |g: usize| restrict.is_empty() || restrict.contains(&g);
        let cards: Vec<usize> =
            crate::pom_gpu::walk_devices().into_iter().map(|d| d as usize).filter(|g| allowed(*g)).collect();
        if cards.is_empty() {
            // Walk not installed yet (inference before the first PoM job), or every walk card
            // filtered out — fall back to the legacy single-card choice (respecting the restrict
            // set if it names a card).
            let d = inference_gpu_for_model(model_id);
            return if allowed(d) { vec![d] } else { cards };
        }
        // Once at least one route has passed the real generation self-test, never send a request to
        // a merely assumed card. A model-wide pass on a large GPU does not prove that a smaller card
        // can load the same model. Additional cards become eligible after their own successful live
        // generation/self-test records the exact pair.
        let proven: Vec<usize> = cards.iter().copied().filter(|g| model_serveable_on(model_id, *g)).collect();
        if !proven.is_empty() {
            return proven;
        }
        let matched: Vec<usize> = cards
            .iter()
            .copied()
            .filter(|g| crate::pom_gpu::device_model(*g as u32).map_or(false, |(mid, _)| &mid == model_id))
            .collect();
        if !matched.is_empty() {
            return matched;
        }
        cards
    }
    #[cfg(not(any(feature = "pom-cuda", feature = "pom-opencl")))]
    {
        let _ = model_id;
        vec![inference_gpu_for_model(model_id)]
    }
}

/// Rank `cards` best-first under `policy`. Ties resolve to the lowest ordinal (stable). Called on
/// every router poll iteration, so it shells out to `nvidia-smi` ONLY when the policy (or a missing
/// measurement) actually needs it — the default `Speed` path with cached tok/s never does.
fn rank_cards(mut cards: Vec<usize>, policy: InferencePolicy) -> Vec<usize> {
    // `memory.total` proxy is needed when a Speed/PowMin card lacks a measurement, or for Reward on
    // non-CUDA. `memory.free` is needed only for the Memory policy. Query each at most once, lazily.
    let need_total = match policy {
        InferencePolicy::Memory => false,
        InferencePolicy::Speed => cards.iter().any(|g| card_toks_get(*g).is_none()),
        InferencePolicy::PowMin => cards.iter().any(|g| card_hashrate_get(*g).is_none()),
        InferencePolicy::Reward => cfg!(not(feature = "pom-cuda")),
    };
    let total = if need_total { gpu_mem_mib("memory.total") } else { std::collections::HashMap::new() };
    let free = if matches!(policy, InferencePolicy::Memory) {
        gpu_mem_mib("memory.free")
    } else {
        std::collections::HashMap::new()
    };
    // f64 sort key; higher == preferred. We negate for "lowest first" policies.
    let key = |g: usize| -> f64 {
        match policy {
            InferencePolicy::Speed => {
                card_toks_get(g).unwrap_or_else(|| total.get(&g).copied().unwrap_or(0) as f64 / 1.0e6)
            }
            InferencePolicy::Memory => free.get(&g).copied().unwrap_or(0) as f64,
            #[cfg(feature = "pom-cuda")]
            InferencePolicy::Reward => card_assigned_model_bytes(g) as f64,
            #[cfg(not(feature = "pom-cuda"))]
            InferencePolicy::Reward => total.get(&g).copied().unwrap_or(0) as f64,
            InferencePolicy::PowMin => {
                // Lowest hashrate preferred ⇒ negate. Fallback proxy: lowest total VRAM.
                let h = card_hashrate_get(g).unwrap_or_else(|| total.get(&g).copied().unwrap_or(0) as f64);
                -h
            }
        }
    };
    cards.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
    cards
}

/// The card this request WOULD be routed to right now (best-ranked, free, eligible) — non-claiming.
/// `None` when every eligible card is currently busy. Replaces `inference_gpu_ordinal()` for
/// request routing; the latter stays the single-card / no-shared default and the ultimate fallback.
pub fn pick_inference_device(model_id: &[u8; 32]) -> Option<usize> {
    let free: Vec<usize> = eligible_cards(model_id).into_iter().filter(|g| card_is_free(*g)).collect();
    rank_cards(free, inference_policy()).into_iter().next()
}

/// Claim the best FREE eligible card for `model_id`, waiting up to `deadline_ms` for one to free if
/// all are busy. Returns a lease (card claimed, auto-released on drop) or `None` on deadline (caller
/// reports busy — NOT a hard reject). The request is pinned to the leased card for its whole life.
pub fn acquire_inference_card(model_id: &[u8; 32], deadline_ms: u64) -> Option<InferenceLease> {
    let policy = inference_policy();
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(bounded_deadline_ms(deadline_ms));
    loop {
        let eligible = eligible_cards(model_id);
        if eligible.is_empty() {
            return None;
        }
        let free: Vec<usize> = eligible.iter().copied().filter(|g| card_is_free(*g)).collect();
        for gpu in rank_cards(free, policy) {
            if try_claim_card(gpu) {
                return Some(InferenceLease { gpu });
            }
        }
        if std::time::Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

/// Claim the specific card `gpu` (an opening replay must run on the card that generated the trace:
/// the sequence leaves commit that card's exact attention arithmetic), waiting up to `deadline_ms`.
pub fn acquire_inference_card_on(gpu: usize, deadline_ms: u64) -> Option<InferenceLease> {
    if !inference_card_allowed(gpu) {
        return None;
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(bounded_deadline_ms(deadline_ms));
    loop {
        if try_claim_card(gpu) {
            return Some(InferenceLease { gpu });
        }
        if std::time::Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

/// True when at least one card is eligible to serve `model_id` (busy or not). Lets a caller tell
/// "all cards busy" apart from "no card serves this model".
pub fn has_inference_cards(model_id: &[u8; 32]) -> bool {
    !eligible_cards(model_id).is_empty()
}

/// Async router used by network handlers. Unlike `acquire_inference_card`, waiting for a busy card
/// yields the Tokio worker instead of blocking one of the miner's small async-worker pool. Card
/// ranking is resolved once per request; busy state is still checked atomically on every wake.
pub async fn acquire_inference_card_async(model_id: &[u8; 32], deadline_ms: u64) -> Option<InferenceLease> {
    let cards = rank_cards(eligible_cards(model_id), inference_policy());
    if cards.is_empty() {
        return None;
    }
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(bounded_deadline_ms(deadline_ms));
    loop {
        for &gpu in &cards {
            if try_claim_card(gpu) {
                return Some(InferenceLease { gpu });
            }
        }
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return None;
        }
        tokio::time::sleep((deadline - now).min(std::time::Duration::from_millis(25))).await;
    }
}

/// CUDA ordinal to place OPoI inference on.
///
/// The tricky case is MANY per-GPU processes (one `--cuda-device N` process per card, each a
/// separate "system" with its own wallet). Steering every such process's inference to one global
/// "biggest" card piles N inference models onto that single GPU (and, if the card isn't even
/// visible to a `CUDA_VISIBLE_DEVICES`-scoped process, `new_cuda` fails) — starving the walk that
/// also runs there. So the rule is:
///   • `KERYX_INFERENCE_GPU` env or `--no-shared-inference` → this process's OWN walk GPU.
///   • exactly ONE walk device (a per-GPU process) → that device (self-contained, no cross-card pile-up).
///   • MORE THAN ONE walk device (a single process mining all GPUs) → the biggest card (the original
///     mixed-rig optimization: resident model + zero-dup shared walk on the big card).
/// `walk_devices()` = the CUDA ordinals this process's PoM walk is installed on (its `--cuda-device`
/// set). Ordinal == CUDA ordinal because the miner runs with `CUDA_DEVICE_ORDER=PCI_BUS_ID`. If the
/// If the chosen GPU cannot serve inference, the route is withdrawn rather than moved to CPU.
/// Self-test failover is model-specific. A process-global ordinal made a successful failover for a
/// small model silently reroute every larger model to the same (often incapable) card.
fn inference_gpu_overrides() -> &'static RwLock<std::collections::HashMap<[u8; 32], usize>> {
    static OVERRIDES: OnceLock<RwLock<std::collections::HashMap<[u8; 32], usize>>> = OnceLock::new();
    OVERRIDES.get_or_init(|| RwLock::new(std::collections::HashMap::new()))
}

/// Move a model's serving route only while the destination proof is still present. Keep the proof
/// read lock through override publication: exact-route invalidation takes the same locks in this
/// order, so it either removes an older override first or waits and removes the newly published one.
/// This prevents a child exit between generation and failover bookkeeping from leaving a stale
/// model-specific override behind.
fn set_inference_override_if_proven(model_id: &[u8; 32], gpu: usize) -> bool {
    let state = match self_test_state().read() {
        Ok(state) => state,
        Err(poisoned) => poisoned.into_inner(),
    };
    if state.get(&(*model_id, gpu)).copied() != Some(true) || model_is_unavailable(model_id) {
        return false;
    }
    let mut overrides = match inference_gpu_overrides().write() {
        Ok(overrides) => overrides,
        Err(poisoned) => poisoned.into_inner(),
    };
    overrides.insert(*model_id, gpu);
    true
}

fn restrict_inference_gpu(candidate: usize) -> usize {
    let restrict = inference_cards_restrict();
    if restrict.is_empty() || restrict.contains(&candidate) {
        candidate
    } else {
        // Configuration is already initialized before warmers. Prefer the first explicitly allowed
        // ordinal over ever probing/loading on a forbidden device.
        restrict[0]
    }
}

fn inference_card_allowed(gpu: usize) -> bool {
    let restrict = inference_cards_restrict();
    restrict.is_empty() || restrict.contains(&gpu)
}

pub fn inference_gpu_ordinal() -> usize {
    if let Ok(s) = std::env::var("KERYX_INFERENCE_GPU") {
        if let Ok(n) = s.trim().parse::<usize>() {
            return restrict_inference_gpu(n);
        }
    }
    // Apply explicit restrictions BEFORE selection/logging. The allowed card can still be
    // staging and absent from walk_devices(); that does not authorize a move to a mining peer.
    #[cfg(feature = "pom-cuda")]
    {
        let allowed = inference_cards_restrict();
        if !allowed.is_empty() {
            return biggest_cuda_gpu_within(&allowed).unwrap_or(allowed[0]);
        }
    }
    // AMD uses the selected OpenCL worker labels, with full-PCI Vulkan matching.
    // Never let unrelated NVIDIA discovery or ggml enumeration relabel the card.
    #[cfg(feature = "pom-opencl")]
    {
        return restrict_inference_gpu(crate::pom_opencl::worker_gpu_ordinals().first().copied().unwrap_or(0));
    }

    #[cfg(not(feature = "pom-opencl"))]
    {
        // `pom_gpu` (the CUDA walk driver) only exists on the pom-cuda build. On non-CUDA builds
        // (default, and AMD/pom-opencl which places inference via llama_vulkan/KERYX_LLAMA_VK_DEVICE)
        // there are no CUDA walk devices, so fall back to an empty set → ordinal 0 (never used at
        // runtime there: llama_vulkan takes over). Fixes the v0.6.5.3 non-CUDA
        // build break (slm.rs referenced crate::pom_gpu unconditionally).
        #[cfg(any(feature = "pom-cuda", all(target_os = "macos", feature = "pom-metal")))]
        let walk = crate::pom_gpu::walk_devices();
        #[cfg(not(any(feature = "pom-cuda", all(target_os = "macos", feature = "pom-metal"))))]
        let walk: Vec<u32> = Vec::new();
        if NO_SHARED_INFERENCE.load(std::sync::atomic::Ordering::Relaxed) {
            return restrict_inference_gpu(walk.first().copied().map(|d| d as usize).unwrap_or(0));
        }
        let selected = match walk.len() {
            1 => walk[0] as usize,
            n if n > 1 => biggest_cuda_gpu_within(&walk.iter().map(|d| *d as usize).collect::<Vec<_>>())
                .unwrap_or(walk[0] as usize),
            // Walk not installed yet. This is the STARTUP case, and picking the globally-biggest card
            // here used to deadlock a process that does not own it: with `--cuda-device 0` on a rig whose
            // biggest card is 2, every staging attempt on 0 saw inference_gpu=2, the serveability gate
            // refused to mine a tier nothing could serve, so no miner ever installed — which is what
            // keeps `walk` empty. The card would sit at 0 h/s, "preparing", logging once a second forever.
            // Our own --cuda-device set is knowable without the walk: it is in this process's argv.
            _ => {
                let own = cli_cuda_devices();
                match own.len() {
                    0 => biggest_cuda_gpu_within(&[]).unwrap_or(0),
                    1 => own[0],
                    _ => biggest_cuda_gpu_within(&own).unwrap_or(own[0]),
                }
            }
        };
        restrict_inference_gpu(selected)
    }
}

/// Resolve the serving card for one model, including only that model's proven failover override.
pub fn inference_gpu_for_model(model_id: &[u8; 32]) -> usize {
    if std::env::var("KERYX_INFERENCE_GPU").is_err() {
        if let Ok(overrides) = inference_gpu_overrides().read() {
            if let Some(&gpu) = overrides.get(model_id) {
                return restrict_inference_gpu(gpu);
            }
        }

        // Keep an established serving host stable while peers install/uninstall. Choosing from
        // the changing walk map made identical-VRAM rigs repeatedly load the model on new cards.
        let proven = proven_route_gpus(model_id);
        if let Some(&gpu) = proven.first() {
            return gpu;
        }

        // During mixed-rig startup the walk map is still empty, but per-device mining models are
        // already known. Prefer a card actually assigned this exact model instead of sending every
        // tier's warmer to the globally-largest GPU. Apart from wasting VRAM, the old choice could
        // prove a small tier only on the large card while leaving the small card's real route
        // untested. Explicit per-process isolation keeps its historical own-card behavior.
        #[cfg(feature = "pom-cuda")]
        if !NO_SHARED_INFERENCE.load(std::sync::atomic::Ordering::Relaxed) {
            let mut candidates = cli_cuda_devices();
            if candidates.is_empty() {
                candidates = crate::pom_gpu::query_all_gpus_vram().into_iter().map(|(gpu, _)| gpu as usize).collect();
            }
            candidates.retain(|gpu| {
                inference_card_allowed(*gpu)
                    && crate::pom_gpu::device_model(*gpu as u32)
                        .map(|(assigned, _)| assigned == *model_id)
                        .unwrap_or(false)
            });
            if !candidates.is_empty() {
                candidates.sort_unstable();
                return biggest_cuda_gpu_within(&candidates).unwrap_or(candidates[0]);
            }
        }
    }
    inference_gpu_ordinal()
}

/// The CUDA ordinals this process was told to mine on, read straight from its own argv
/// (`--cuda-device 0,1` or `--cuda-device=0,1`). Empty means "all" (the flag's default) or a
/// non-CUDA invocation. Argv is used rather than plumbing the value in from the CUDA plugin because
/// that plugin cannot depend on this crate (it would be a Cargo cycle).
pub fn cli_cuda_devices() -> Vec<usize> {
    parse_cuda_devices(std::env::args())
}

fn parse_cuda_devices<I: IntoIterator<Item = String>>(args: I) -> Vec<usize> {
    let args: Vec<String> = args.into_iter().collect();
    let raw = args.iter().enumerate().find_map(|(i, a)| {
        if let Some(v) = a.strip_prefix("--cuda-device=") {
            return Some(v.to_string());
        }
        (a == "--cuda-device").then(|| args.get(i + 1).cloned()).flatten()
    });
    raw.map(|v| v.split(',').filter_map(|s| s.trim().parse::<usize>().ok()).collect()).unwrap_or_default()
}

/// The largest-VRAM CUDA ordinal, restricted to `pool` (empty = consider every visible GPU). `None`
/// if VRAM cannot be read → caller defaults to the pool's first card. Ties resolve to the lowest
/// ordinal. Logged ONCE per chosen ordinal: this is called from the staging retry loop, and logging
/// unconditionally produced a line every second for as long as staging kept failing.
fn biggest_cuda_gpu_within(pool: &[usize]) -> Option<usize> {
    let ord = largest_allowed_gpu(pool, &gpu_mem_mib("memory.total"))?;
    if ord != 0 {
        static LOGGED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<usize>>> =
            std::sync::OnceLock::new();
        let seen = LOGGED.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
        if seen.lock().map(|mut s| s.insert(ord)).unwrap_or(false) {
            log::info!(
                "OPoI inference will run on CUDA:{} (largest-VRAM GPU of {}); other GPUs mine PoM only.",
                ord,
                if pool.is_empty() { "this host".to_string() } else { format!("{:?}", pool) }
            );
        }
    }
    Some(ord)
}

fn largest_allowed_gpu(pool: &[usize], memory: &std::collections::HashMap<usize, u64>) -> Option<usize> {
    memory
        .iter()
        .filter(|(gpu, _)| pool.is_empty() || pool.contains(gpu))
        .max_by(|(a, am), (b, bm)| am.cmp(bm).then_with(|| b.cmp(a)))
        .map(|(&gpu, _)| gpu)
}

/// Candle device used only by the CUDA readiness probe and dormant legacy models. Active H6
/// serving uses llama.cpp; CPU remains an explicit, deprecated final emergency fallback only.
fn inference_device() -> candle_core::Result<Device> {
    // Apple Silicon (Phase 3d — candle-Metal is out of the build entirely): the primary GPU
    // inference path is the in-process llama.cpp Metal engine (`libkeryx-llama.dylib`, wired
    // through `crate::llama_engine` in `load_and_run_inference`). This `candle` device is only
    // intentionally disabled; `Device::new_metal` no longer exists because candle-core is built
    // without the `metal` feature on this platform.
    #[cfg(all(target_os = "macos", feature = "pom-metal"))]
    {
        return Err(candle_core::Error::Msg("candle inference is disabled on Metal; use the llama.cpp engine".into()));
    }
    #[cfg(feature = "pom-opencl")]
    {
        return Err(candle_core::Error::Msg(
            "candle inference is disabled on OpenCL; use the Vulkan llama.cpp engine".into(),
        ));
    }
    #[cfg(all(not(feature = "pom-opencl"), not(all(target_os = "macos", feature = "pom-metal"))))]
    {
        Device::new_cuda(inference_gpu_ordinal())
    }
}

/// Register the set of models this miner currently serves (drives `ai:cap`).
pub fn init_supported(specs: &'static [&'static ModelSpec]) {
    *SUPPORTED_SPECS.write().unwrap() = specs;
    if let Some(spec) = specs.first() {
        publish_runtime_model_status(&spec.model_id);
    }
}

/// Stage the pre-filtered OPoI-v2 lineup to swap in at the hardfork crossing.
pub fn set_v2_lineup(specs: &'static [&'static ModelSpec]) {
    *LINEUP_V2.write().unwrap() = specs;
}

/// Drop the loaded engine so the next inference reloads from the current lineup.
pub fn evict_engine() {
    match ENGINE.lock() {
        Ok(mut g) => *g = None,
        Err(p) => *p.into_inner() = None,
    }
}

/// True once we have observed a pre-H DAA in this process, i.e. we are genuinely crossing
/// the hardfork live (vs. starting up already past H, where nothing is "swapped").
static SEEN_PRE_H: AtomicBool = AtomicBool::new(false);

/// At the `OPOI_V2_ACTIVATION_DAA` crossing, swap the served lineup from the legacy
/// set to the (pre-staged, background-prefetched) uncensored set — without a restart.
/// PoW never stops; `ai:cap` follows `loaded_model_ids()` as the v2 files land.
/// Idempotent and cheap to call on every block template.
pub fn advance_lineup_if_due(daa: u64) {
    // Every job of either client passes here with its DAA: the era the chain is in (H19 rules of
    // the trace self-checks follow it, see `traced::chain_era_daa`).
    crate::inference_coord::note_chain_daa(daa);
    if daa < crate::models::opoi_v2_activation_daa() {
        SEEN_PRE_H.store(true, AtomicOrdering::SeqCst);
        return;
    }
    if V2_ACTIVE.load(AtomicOrdering::SeqCst) {
        return; // already swapped
    }
    let v2 = *LINEUP_V2.read().unwrap();
    // Only swap once the uncensored lineup is FULLY downloaded. On a post-H cold start the
    // v2 prefetch may still be in flight; swapping early would leave us mining on an
    // incomplete active lineup. Until v2 is ready we keep serving the (fully-downloaded)
    // legacy lineup — a valid, complete lineup — and retry on the next block template.
    if v2.is_empty() || !v2.iter().all(|s| model_dir(s).join(".ok").exists()) {
        return;
    }
    if V2_ACTIVE.swap(true, AtomicOrdering::SeqCst) {
        return; // lost the race — another caller already swapped
    }
    if SEEN_PRE_H.load(AtomicOrdering::SeqCst) {
        // Genuine live crossing: the chain advanced past H while we were running.
        log::info!(
            "=== OPoI v2 HARDFORK reached at DAA {} — hot-swapping to the uncensored lineup ({} model(s)) ===",
            daa,
            v2.len()
        );
    } else {
        // Started up already past H — nothing is "swapped", we just serve the uncensored lineup.
        log::info!("OPoI v2 already active (DAA {} ≥ H) — serving the uncensored lineup ({} model(s)).", daa, v2.len());
    }
    *SUPPORTED_SPECS.write().unwrap() = v2;
    evict_engine();
    if let Some(spec) = v2.first() {
        publish_runtime_model_status(&spec.model_id);
    }
}

/// Outcome of the startup GPU inference probe.
pub enum GpuProbe {
    /// A GPU matmul succeeded — cuBLAS is loaded and full-speed inference is available.
    Ok,
    /// No CUDA device present — H6 inference is unavailable.
    NoCuda,
    /// A CUDA device exists but cuBLAS could not be loaded — GPU inference is impossible.
    CublasMissing,
}

/// Verify that GPU inference actually works *before* mining starts.
///
/// `Device::new_cuda` succeeds with only the NVIDIA driver installed, but cudarc loads
/// cuBLAS lazily on the first GPU matmul and **panics** (it does not return an `Err`) when
/// `libcublas` cannot be `dlopen`'d. Discovering that mid-challenge poisons the engine and
/// spams the logs. So we force the failure here, once, with a tiny 2×2 matmul wrapped in
/// `catch_unwind`, and report a clean, actionable result.
pub fn probe_gpu_inference() -> GpuProbe {
    // candle's `Device::new_cuda` eagerly creates a cuBLAS handle, and cudarc *panics*
    // (it does not return an Err) when libcublas cannot be loaded. A genuinely absent
    // CUDA device, by contrast, returns Err cleanly. So the whole sequence — including
    // new_cuda — must live inside catch_unwind, and we distinguish the three outcomes:
    //   Ok(Ok)  -> CUDA + cuBLAS work
    //   Ok(Err) -> no usable CUDA device (clean error) -> inference is GPU-only, cannot mine
    //   Err     -> panic -> cuBLAS missing
    //
    // Keep the process-global panic hook untouched. Probe/model loads may overlap with unrelated
    // worker panics, and swapping the global hook is not thread-safe as a scoped operation.
    let probe = std::panic::catch_unwind(|| {
        let device = inference_device()?;
        let a = Tensor::new(&[[1f32, 2.0], [3.0, 4.0]], &device)?;
        let b = Tensor::new(&[[5f32, 6.0], [7.0, 8.0]], &device)?;
        a.matmul(&b)?.to_vec2::<f32>()?;
        anyhow::Ok(())
    });
    match probe {
        Ok(Ok(())) => GpuProbe::Ok,
        Ok(Err(_)) => GpuProbe::NoCuda,
        Err(payload) => {
            // Surface the real panic message (e.g. which CUDA library failed to load) instead
            // of hiding it — candle creates cuBLAS, cuBLASLt and cuRAND handles at device init,
            // and any one of them missing panics here.
            let msg = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic");
            log::error!("GPU inference probe panicked: {}", msg);
            GpuProbe::CublasMissing
        }
    }
}

/// Pre-download all registered model files before mining starts.
///
/// Does not load weights into GPU memory — just ensures files are on disk so
/// the first inference request doesn't stall the mining workers mid-session.
/// Returns Err if any model fails to download; mining must not start in that case.
pub fn prefetch_models(specs: &'static [&'static ModelSpec]) -> Result<()> {
    for spec in specs {
        log::debug!("SlmEngine: prefetching model '{}'…", spec.name);
        let result = match spec.format {
            ModelFormat::Safetensors => ensure_safetensors(spec).map(|_| ()),
            ModelFormat::Gguf
            | ModelFormat::GgufQwen2
            | ModelFormat::GgufQwen3
            | ModelFormat::GgufGemma3
            | ModelFormat::GgufExaone4
            | ModelFormat::GgufGlm4
            | ModelFormat::GgufQwen35
            | ModelFormat::GgufKimiLinear
            | ModelFormat::GgufGemma4
            | ModelFormat::GgufQwen35Moe
            | ModelFormat::GgufGlm5Next
            | ModelFormat::GgufDeepseek41
            | ModelFormat::GgufInkling2Loop
            | ModelFormat::GgufBailingMoe3
            | ModelFormat::GgufQwen4Exp => ensure_gguf(spec).map(|_| ()),
        };
        match result {
            Ok(()) => log::debug!("SlmEngine: '{}' files ready.", spec.name),
            Err(e) => {
                log::error!("SlmEngine: prefetch '{}' failed: {} — cannot start mining.", spec.name, e);
                return Err(e);
            }
        }
    }
    Ok(())
}

// ── OPoI serveability self-test ──────────────────────────────────────────────
// The network's whole point is serving inference. Mining a tier we CANNOT serve exposes the pool to
// inference strikes, and declaring one we cannot serve is dishonest. So a model must PROVE it can
// generate on THIS rig before we announce or mine its tier: we run one tiny real generation and gate
// declaration + mining on it. The result is cached (pass or fail) so the probe runs once per model
// bring-up, not every mining cycle. A transient GPU fault reset clears the entry so it re-probes.
const SELF_TEST_MAX_TOKENS: usize = 8;

/// A route may only recover from a withdrawal when this probe produced a fresh, non-empty
/// response.  A cached success belongs to an older engine generation and must never turn a
/// failed/empty probe back into a capability declaration.
fn current_probe_passed(out: Option<&str>) -> bool {
    out.is_some_and(|text| !text.trim().is_empty())
}

type SelfTestKey = ([u8; 32], usize);

fn self_test_state() -> &'static RwLock<std::collections::HashMap<SelfTestKey, bool>> {
    static S: OnceLock<RwLock<std::collections::HashMap<SelfTestKey, bool>>> = OnceLock::new();
    S.get_or_init(|| RwLock::new(std::collections::HashMap::new()))
}

fn self_test_failures() -> &'static RwLock<std::collections::HashMap<SelfTestKey, std::time::Instant>> {
    static FAILURES: OnceLock<RwLock<std::collections::HashMap<SelfTestKey, std::time::Instant>>> = OnceLock::new();
    FAILURES.get_or_init(|| RwLock::new(std::collections::HashMap::new()))
}

const SELF_TEST_FAILURE_RETRY: std::time::Duration = std::time::Duration::from_secs(30);

fn probe_flights() -> &'static crate::inference_coord::ProbeFlights {
    static FLIGHTS: OnceLock<crate::inference_coord::ProbeFlights> = OnceLock::new();
    FLIGHTS.get_or_init(Default::default)
}

/// A probe never waits while holding a peer's install transaction. Busy callers unwind and retry
/// after the owner progresses. The flight permit has no timeout: a slow load keeps its one owner.
fn probe_exact_inference_route(model_id: &[u8; 32], gpu: usize) -> SelfTestOutcome {
    if is_era_retired(model_id) {
        return SelfTestOutcome::Deferred(DeferredReason::ModelNotRegistered);
    }
    probe_exact_inference_route_with(model_id, gpu, || {
        // H18: a decision model (tiers 0/1) has no chat turn and is answered traced only (upstream
        // drops an untraced decision), so there is no plain generation to probe. Its proof is the
        // traced self-check alone, which answers a fixed decision request and verifies its openings.
        if crate::models::is_decision_model(model_id) {
            traced_self_check_on(gpu, model_id)?;
            return Ok("decision self-check passed".to_string());
        }
        let text = match try_load_and_run_inference_on(gpu, model_id, "Reply with exactly: OK", SELF_TEST_MAX_TOKENS) {
            Ok(text) => text,
            Err(InferenceError::Failed) => {
                note_self_test_failure(
                    model_id,
                    gpu,
                    "the plain inference self-test failed (model load or generation error — see the log lines above)".to_string(),
                );
                return Err(InferenceError::Failed);
            }
            Err(e) => return Err(e),
        };
        // H15 (0.15.3): a card mines its tier only if it can ANSWER it the way keryxd 1.6.6
        // requires — a traced private answer whose openings pass the node's verifiers. No override:
        // mining a tier that cannot be served traced manufactures strikes (owner directive).
        traced_self_check_on(gpu, model_id)?;
        Ok(text)
    })
}

/// The traced (H15) serving self-check of `model_id` on card `gpu`; `Err` when this build or card
/// cannot answer a private request with a verifiable trace.
fn traced_passed() -> &'static RwLock<std::collections::HashSet<SelfTestKey>> {
    static S: OnceLock<RwLock<std::collections::HashSet<SelfTestKey>>> = OnceLock::new();
    S.get_or_init(|| RwLock::new(std::collections::HashSet::new()))
}

/// Whether card `gpu` passed the H15 traced self-check for `model_id` (the only proof that lets it
/// declare and mine the tier).
pub fn traced_passed_on(model_id: &[u8; 32], gpu: usize) -> bool {
    traced_passed().read().map(|s| s.contains(&(*model_id, gpu))).unwrap_or(false)
}

/// Why the last self-test of (model, card) failed — for the "no models ready" status line.
fn self_test_reasons() -> &'static RwLock<std::collections::HashMap<SelfTestKey, String>> {
    static R: OnceLock<RwLock<std::collections::HashMap<SelfTestKey, String>>> = OnceLock::new();
    R.get_or_init(|| RwLock::new(std::collections::HashMap::new()))
}

fn note_self_test_failure(model_id: &[u8; 32], gpu: usize, reason: String) {
    if let Ok(mut r) = self_test_reasons().write() {
        r.insert((*model_id, gpu), reason);
    }
}

fn clear_self_test_failure(model_id: &[u8; 32], gpu: usize) {
    if let Ok(mut r) = self_test_reasons().write() {
        r.remove(&(*model_id, gpu));
    }
}

fn model_name(model_id: &[u8; 32]) -> String {
    crate::models::REGISTRY
        .iter()
        .find(|s| &s.model_id == model_id)
        .map_or_else(|| format!("{:.8}", hex::encode(model_id)), |s| s.name.to_string())
}

/// Plain-language reason why no model is serveable (empty declare set), for the rate-limited
/// "no models ready" warnings: downloading / staging, self-test pending, self-test FAILED (with
/// the recorded reason), build without a trace engine, or the --wait-ready hold.
pub fn not_ready_reason() -> String {
    let proven = proven_serveable_model_ids();
    if !proven.is_empty() {
        if crate::wait_ready::holds() {
            return "--wait-ready: the declaration is held until every card is set up".to_string();
        }
        return "a model is ready".to_string();
    }
    let loaded = loaded_model_ids();
    if loaded.is_empty() {
        if is_downloading() {
            return "model download in progress".to_string();
        }
        if let Some(e) = last_staging_error() {
            return format!("no model file is staged: {e}");
        }
        return "no model file is staged yet (download pending or model files missing)".to_string();
    }
    let mut failed: Vec<String> = self_test_reasons()
        .read()
        .map(|r| {
            r.iter()
                .filter(|((mid, _), _)| loaded.contains(mid))
                .map(|((mid, gpu), why)| format!("GPU {} {}: {}", gpu, model_name(mid), why))
                .collect()
        })
        .unwrap_or_default();
    if !failed.is_empty() {
        failed.sort();
        return format!("inference self-test FAILED — {}", failed.join("; "));
    }
    if !crate::traced::supported() {
        return "this build's inference engine cannot produce the verifiable trace keryxd 1.6.6 requires (H15) — use the NVIDIA build"
            .to_string();
    }
    let names: Vec<String> = loaded.iter().map(model_name).collect();
    format!("model files staged ({}); inference self-test pending/running", names.join(", "))
}

/// What a rig without a serveable model is waiting for, as the no-share supervisor needs it: a
/// set-up that is still running is not a stuck miner, a set-up that has failed is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupWait {
    /// A model is serveable, or the set-up has failed: a standing share counter has no excuse.
    None,
    /// A model file is being downloaded.
    Downloading,
    /// The model files are there; the load and self-test of the lineup have not finished (a
    /// start, or the model change of a tier at an era gate).
    Loading,
}

/// `SetupWait` from the same facts, in the same order, as `not_ready_reason`.
fn setup_wait_of(proven_empty: bool, loaded_empty: bool, downloading: bool, failed: bool, traced: bool) -> SetupWait {
    if !proven_empty {
        return SetupWait::None;
    }
    if loaded_empty {
        return if downloading { SetupWait::Downloading } else { SetupWait::None };
    }
    if failed || !traced {
        return SetupWait::None;
    }
    SetupWait::Loading
}

/// What the rig is waiting for right now (see `SetupWait`).
pub fn setup_wait() -> SetupWait {
    let loaded = loaded_model_ids();
    let failed = self_test_reasons().read().map(|r| r.keys().any(|(mid, _)| loaded.contains(mid))).unwrap_or(false);
    setup_wait_of(
        proven_serveable_model_ids().is_empty(),
        loaded.is_empty(),
        is_downloading(),
        failed,
        crate::traced::supported(),
    )
}

#[cfg(test)]
mod setup_wait_tests {
    use super::{setup_wait_of, SetupWait};

    #[test]
    fn a_ready_model_is_never_a_wait() {
        assert_eq!(setup_wait_of(false, false, true, false, true), SetupWait::None);
        assert_eq!(setup_wait_of(false, true, true, true, false), SetupWait::None);
    }

    #[test]
    fn no_file_yet_waits_only_while_a_download_runs() {
        assert_eq!(setup_wait_of(true, true, true, false, true), SetupWait::Downloading);
        assert_eq!(setup_wait_of(true, true, false, false, true), SetupWait::None);
    }

    #[test]
    fn staged_files_wait_for_load_and_self_test_unless_that_failed() {
        assert_eq!(setup_wait_of(true, false, false, false, true), SetupWait::Loading);
        assert_eq!(setup_wait_of(true, false, false, true, true), SetupWait::None);
        assert_eq!(setup_wait_of(true, false, false, false, false), SetupWait::None);
    }
}

/// Minimum interval between two identical "no models ready" warnings of one kind.
const NOT_READY_WARN_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60);

/// Whether a "no models ready" warning of `kind` with `reason` is due: the first one, a changed
/// reason, or the same reason after [`NOT_READY_WARN_INTERVAL`] (0.15.5: the solo scan printed it
/// for every block).
fn not_ready_warning_due(kind: &str, reason: &str, now: std::time::Instant) -> bool {
    static LAST: OnceLock<std::sync::Mutex<std::collections::HashMap<String, (std::time::Instant, String)>>> = OnceLock::new();
    let mut last = match LAST.get_or_init(Default::default).lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    match last.get(kind) {
        Some((at, prev)) if prev == reason && now.duration_since(*at) < NOT_READY_WARN_INTERVAL => false,
        _ => {
            last.insert(kind.to_string(), (now, reason.to_string()));
            true
        }
    }
}

/// Rate-limited "no models ready" warning: `what` says what is skipped, the reason is appended.
pub fn warn_not_ready(what: &str) {
    let reason = not_ready_reason();
    if not_ready_warning_due(what, &reason, std::time::Instant::now()) {
        log::warn!("OPoI: no models ready — {} ({})", what, reason);
    }
}

fn traced_self_check_on(gpu: usize, model_id: &[u8; 32]) -> std::result::Result<(), InferenceError> {
    let Some(tier) = lineup_tier(model_id) else {
        log::error!("H15 self-test: model {:.8} has no audited tier — not serveable", hex::encode(model_id));
        note_self_test_failure(model_id, gpu, "model has no audited H15 tier".to_string());
        return Err(InferenceError::Failed);
    };
    // H18: the trace manifests are indexed by trace SLOT, not by tier (upstream `trace::slot`).
    // `crate::traced` takes the slot; `tier` stays the model's tier for the messages below.
    let Some(slot) = crate::trace::slot(model_id, tier) else {
        log::error!("H15 self-test: model {:.8} (tier {}) has no trace slot — not serveable", hex::encode(model_id), tier);
        note_self_test_failure(model_id, gpu, format!("tier {tier} has no trace slot"));
        return Err(InferenceError::Failed);
    };
    #[cfg(any(feature = "pom-cuda", feature = "pom-opencl"))]
    {
        let t0 = std::time::Instant::now();
        let out = match with_traced_engine(gpu, model_id, |spec, gguf| crate::traced::self_check(spec, gguf, gpu, slot)) {
            Ok(out) => out,
            Err(InferenceError::Failed) => {
                log::error!(
                    "H15 self-test: GPU {} could not start the traced engine for tier {} (see the lines above) — this card will NOT mine the tier",
                    gpu,
                    tier
                );
                note_self_test_failure(model_id, gpu, format!("traced engine unavailable for tier {tier} (in-process llama load failed)"));
                return Err(InferenceError::Failed);
            }
            Err(e) => return Err(e),
        };
        match out {
            Ok(()) => {
                log::info!(
                    "H15 self-test: GPU {} answers tier {} traced (openings verified like keryxd) in {:.1}s",
                    gpu,
                    tier,
                    t0.elapsed().as_secs_f64()
                );
                if let Ok(mut m) = traced_passed().write() {
                    m.insert((*model_id, gpu));
                }
                clear_self_test_failure(model_id, gpu);
                record_serveable_on(model_id, gpu);
                Ok(())
            }
            Err(e) => {
                log::error!(
                    "H15 self-test: GPU {} CANNOT answer tier {} private requests with a verifiable trace ({}) — this card will NOT mine the tier",
                    gpu,
                    tier,
                    e
                );
                note_self_test_failure(model_id, gpu, format!("H15 traced self-test failed for tier {tier}: {e}"));
                Err(InferenceError::Failed)
            }
        }
    }
    #[cfg(not(any(feature = "pom-cuda", feature = "pom-opencl")))]
    {
        let _ = (gpu, slot);
        log::error!(
            "H15 self-test: this build's inference engine cannot produce the verifiable trace keryxd 1.6.6 requires for private \
             requests (tier {}) — NOT mining (a tier that cannot be served would only collect strikes). Use the NVIDIA build.",
            tier
        );
        note_self_test_failure(
            model_id,
            gpu,
            "this build's inference engine cannot produce the verifiable trace keryxd 1.6.6 requires (H15) — use the NVIDIA build".to_string(),
        );
        Err(InferenceError::Failed)
    }
}

fn probe_exact_inference_route_with(
    model_id: &[u8; 32],
    gpu: usize,
    generate: impl FnOnce() -> std::result::Result<String, InferenceError>,
) -> SelfTestOutcome {
    let Some(_probe) = probe_flights().try_enter(*model_id, gpu) else {
        return SelfTestOutcome::Deferred(DeferredReason::ProbeBusy);
    };
    if !try_claim_card(gpu) {
        return SelfTestOutcome::Deferred(DeferredReason::CardBusy);
    }
    let _lease = InferenceLease { gpu };
    if model_serveable_on(model_id, gpu) {
        return SelfTestOutcome::Passed;
    }
    match generate() {
        Ok(text) if current_probe_passed(Some(&text)) && model_serveable_on(model_id, gpu) => SelfTestOutcome::Passed,
        Err(InferenceError::Deferred(reason)) => SelfTestOutcome::Deferred(reason),
        _ => {
            // Publish failure while still owning the card. A later successful probe must not be
            // overwritten by a previous caller's delayed bookkeeping after it released the lease.
            record_unserveable_on(model_id, gpu);
            SelfTestOutcome::Failed
        }
    }
}

/// True once `model_id` PASSED its inference self-test on this rig and has not since been withdrawn.
/// This is the gate for both declaring the model to the pool and mining its tier.
/// Consecutive in-process llama generation failures tolerated (per model and card) before the
/// router falls through to the legacy engine path. See the comment at the call site.
const INPROCESS_TRANSIENT_FAILURES: u32 = 3;

fn inprocess_failures() -> &'static std::sync::Mutex<std::collections::HashMap<([u8; 32], usize), u32>> {
    static M: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<([u8; 32], usize), u32>>> =
        std::sync::OnceLock::new();
    M.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

fn note_inprocess_failure(model_id: &[u8; 32], gpu: usize) -> u32 {
    let mut m = match inprocess_failures().lock() {
        Ok(m) => m,
        Err(p) => p.into_inner(),
    };
    let n = m.entry((*model_id, gpu)).or_insert(0);
    *n += 1;
    *n
}

fn clear_inprocess_failures(model_id: &[u8; 32], gpu: usize) {
    if let Ok(mut m) = inprocess_failures().lock() {
        m.remove(&(*model_id, gpu));
    }
}

/// Architectures that only the in-process llama.cpp engine can serve (no candle loader).
fn llama_only_format(spec: &ModelSpec) -> bool {
    matches!(
        spec.format,
        ModelFormat::GgufExaone4
            | ModelFormat::GgufGlm4
            | ModelFormat::GgufQwen35
            | ModelFormat::GgufKimiLinear
            | ModelFormat::GgufGemma4
            | ModelFormat::GgufQwen35Moe
            | ModelFormat::GgufGlm5Next
            | ModelFormat::GgufDeepseek41
            | ModelFormat::GgufInkling2Loop
            | ModelFormat::GgufBailingMoe3
            | ModelFormat::GgufQwen4Exp
    )
}

fn any_proven_route(model_id: &[u8; 32]) -> bool {
    self_test_state()
        .read()
        .map(|m| m.iter().any(|((mid, gpu), passed)| mid == model_id && *passed && inference_card_allowed(*gpu)))
        .unwrap_or(false)
}

pub fn model_serveable(model_id: &[u8; 32]) -> bool {
    any_proven_route(model_id) && !model_is_unavailable(model_id)
}

/// Whether this exact card has proven it can load and generate the requested model.
pub fn model_serveable_on(model_id: &[u8; 32], gpu: usize) -> bool {
    if !inference_card_allowed(gpu) {
        return false;
    }
    self_test_state().read().map(|m| m.get(&(*model_id, gpu)).copied() == Some(true)).unwrap_or(false)
        && !model_is_unavailable(model_id)
}

/// Whether a self-test has already been attempted (pass or fail) for `model_id`.
pub fn self_test_attempted(model_id: &[u8; 32]) -> bool {
    self_test_state().read().map(|m| m.keys().any(|(mid, _)| mid == model_id)).unwrap_or(false)
}

/// Record that `model_id` is proven serveable (self-test passed, OR a real OPoI generation just
/// succeeded — a live answer is the strongest possible proof). Idempotent.
pub fn record_serveable(model_id: &[u8; 32]) {
    record_serveable_on(model_id, inference_gpu_for_model(model_id));
}

pub fn record_serveable_on(model_id: &[u8; 32], gpu: usize) {
    if !inference_card_allowed(gpu) {
        log::warn!("OPoI: refusing to record model {:.8} on disallowed GPU {}", hex::encode(model_id), gpu);
        return;
    }
    // H15 (0.15.3): a plain (untraced) generation is NOT proof that this card can serve the tier —
    // only a passed traced self-check is. Without this, the probe's first (plain) generation, or a
    // live public answer on a build without a trace engine (AMD/Metal), declared + mined the tier.
    if !cfg!(test) && !traced_passed_on(model_id, gpu) {
        log::debug!("OPoI: model {:.8} on GPU {} answered, but has not passed the H15 traced self-test — not serveable yet", hex::encode(model_id), gpu);
        return;
    }
    if let Ok(mut m) = self_test_state().write() {
        m.insert((*model_id, gpu), true);
    }
    if let Ok(mut failures) = self_test_failures().write() {
        failures.remove(&(*model_id, gpu));
    }
    publish_runtime_model_status(model_id);
}

fn record_unserveable_on(model_id: &[u8; 32], gpu: usize) {
    if let Ok(mut m) = self_test_state().write() {
        m.insert((*model_id, gpu), false);
    }
    if let Ok(mut failures) = self_test_failures().write() {
        failures.insert((*model_id, gpu), std::time::Instant::now());
    }
    publish_runtime_model_status(model_id);
}

/// The honest declare set: staged models that have PROVEN they can serve inference on this rig.
/// `declare_capabilities` announces THIS (not raw `loaded_model_ids`), so the pool never routes us a
/// request for a tier we cannot answer — and we never mine a tier we cannot serve (the walk install
/// gates on the same `model_serveable`).
///
/// Every backend uses the same proof gate. A staged file proves only bytes on disk; it says nothing
/// about whether CUDA, Vulkan, or Metal can load and generate on the selected GPU.
fn proven_serveable_model_ids() -> Vec<[u8; 32]> {
    loaded_model_ids().into_iter().filter(|m| model_serveable(m)).collect()
}

/// Exact GPU ordinals whose live proofs currently make `model_id` serveable. Keep this separate
/// from external-request accounting: startup self-tests deliberately do not increment inference
/// request counters, but the dashboard still needs to identify the route they proved.
/// Cards with a proven (self-tested) serving route for `model_id`.
pub fn serveable_route_gpus(model_id: &[u8; 32]) -> Vec<usize> {
    proven_route_gpus(model_id)
}

fn proven_route_gpus(model_id: &[u8; 32]) -> Vec<usize> {
    if model_is_unavailable(model_id) {
        return Vec::new();
    }
    let mut routes = self_test_state()
        .read()
        .map(|state| {
            state
                .iter()
                .filter_map(|((candidate, gpu), passed)| {
                    (candidate == model_id && *passed && inference_card_allowed(*gpu)).then_some(*gpu)
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    routes.sort_unstable();
    routes.dedup();
    routes
}

/// Keep the dashboard's displayed model and route as one coherent fact. A route loss for one
/// model can be published while another model remains serveable, so aggregate readiness alone
/// must never leave the just-failed model paired with an invented generic "GPU route" label.
fn select_runtime_status_route(
    requested_model: [u8; 32],
    requested_routes: Vec<usize>,
    proven_candidates: &[([u8; 32], Vec<usize>)],
) -> ([u8; 32], Vec<usize>) {
    if !requested_routes.is_empty() {
        return (requested_model, requested_routes);
    }
    proven_candidates
        .iter()
        .find(|(_, routes)| !routes.is_empty())
        .cloned()
        .unwrap_or((requested_model, requested_routes))
}

/// Publish only public model metadata and aggregate readiness. This never exposes prompts,
/// response text, CIDs, paths, device identities, or a peer-provided failure reason.
fn publish_runtime_model_status(model_id: &[u8; 32]) {
    if !crate::models::REGISTRY.iter().any(|spec| &spec.model_id == model_id) {
        return;
    }
    let serveable_model_ids = proven_serveable_model_ids();
    let proven_candidates = serveable_model_ids
        .iter()
        .copied()
        .filter(|candidate| crate::models::REGISTRY.iter().any(|spec| spec.model_id == *candidate))
        .map(|candidate| (candidate, proven_route_gpus(&candidate)))
        .collect::<Vec<_>>();
    let (display_model_id, display_routes) =
        select_runtime_status_route(*model_id, proven_route_gpus(model_id), &proven_candidates);
    let Some(spec) = crate::models::REGISTRY.iter().copied().find(|spec| spec.model_id == display_model_id) else {
        return;
    };
    // By hardware tier, not REGISTRY position: H14 appends Qwen3.8-27B as a second `high` model.
    let tier = crate::models::Tier::for_model(&display_model_id).map_or("custom", |t| t.label());
    #[cfg(feature = "pom-cuda")]
    let backend = "CUDA";
    #[cfg(all(not(feature = "pom-cuda"), feature = "pom-opencl"))]
    let backend = "Vulkan";
    #[cfg(all(not(feature = "pom-cuda"), not(feature = "pom-opencl"), feature = "pom-metal"))]
    let backend = "Metal";
    #[cfg(all(not(feature = "pom-cuda"), not(feature = "pom-opencl"), not(feature = "pom-metal")))]
    let backend = "GPU";
    crate::runtime_stats::set_inference_model_status(
        spec.name,
        &display_model_id,
        tier,
        backend,
        &display_routes,
        serveable_model_ids.len(),
        last_staging_error().is_some(),
    );
}

/// Whether this process has at least one staged model with a live GPU-route proof, independent of
/// the optional `--wait-ready` declaration latch. Job handlers use this for the core
/// no-inference/no-PoW gate: while the latch is closed they must still feed templates to workers so
/// each worker can install its walk, after which the worker-side gate keeps actual hashing idle.
/// Using `serveable_model_ids()` there creates a startup deadlock because that public declaration
/// set is intentionally empty until every walk reports ready.
pub fn has_proven_serveable_model() -> bool {
    !proven_serveable_model_ids().is_empty()
}

pub fn serveable_model_ids() -> Vec<[u8; 32]> {
    // --wait-ready: declare NOTHING until every card is set up — an early declaration is what
    // invites OPoI challenges into the fragile bring-up window on low-RAM rigs. The pool sees
    // no capabilities, so it has nothing to challenge; the full set is declared the moment the
    // gate opens (declare_capabilities_if_changed re-sends on change and every 90 s anyway).
    if crate::wait_ready::holds() {
        return Vec::new();
    }
    proven_serveable_model_ids()
}

/// Forget a model's self-test result so it re-probes (used after a transient GPU-fault reset that
/// rebuilds the card's engine — the prior pass no longer necessarily holds).
pub fn clear_self_test(model_id: &[u8; 32]) {
    if let Ok(mut t) = traced_passed().write() {
        t.retain(|(mid, _)| mid != model_id);
    }
    if let Ok(mut r) = self_test_reasons().write() {
        r.retain(|(mid, _), _| mid != model_id);
    }
    if let Ok(mut m) = self_test_state().write() {
        m.retain(|(mid, _), _| mid != model_id);
    }
    if let Ok(mut failures) = self_test_failures().write() {
        failures.retain(|(mid, _), _| mid != model_id);
    }
    publish_runtime_model_status(model_id);
}

/// The AMD/Vulkan engine is a process-wide singleton. If it is evicted so the OpenCL walk can own
/// VRAM, every cached card-keyed proof for that model belongs to the destroyed engine generation.
/// Withdraw model-wide; the durable warmer is the only path that may restore capability after a
/// fresh non-empty GPU generation.
pub fn withdraw_model_after_amd_engine_eviction(model_id: &[u8; 32]) {
    clear_self_test(model_id);
    mark_model_unavailable(model_id, "amd_inference_evicted_for_mining_vram");
}

/// Resolve the model identity while publishing a subprocess route. Capturing it in the server
/// identity avoids depending on a later active-lineup swap when the child eventually exits.
pub fn model_id_for_gguf(path: &str) -> Option<[u8; 32]> {
    let wanted = std::fs::canonicalize(path).unwrap_or_else(|_| std::path::PathBuf::from(path));
    let specs = *SUPPORTED_SPECS.read().ok()?;
    if let Some(spec) = specs.iter().find(|spec| {
        let candidate = gguf_path_for(spec);
        std::fs::canonicalize(&candidate).unwrap_or(candidate) == wanted
    }) {
        return Some(spec.model_id);
    }
    #[cfg(feature = "pom-cuda")]
    for (model_id, candidate) in crate::pom_gpu::assigned_models() {
        let candidate = std::fs::canonicalize(&candidate).unwrap_or_else(|_| std::path::PathBuf::from(candidate));
        if candidate == wanted {
            return Some(model_id);
        }
    }
    None
}

/// Invalidate one exact `(model, GPU)` serving proof after that backend fails. Clean planned
/// server swaps deliberately do not call this: cached ability proofs for other warmed models on
/// the same card remain valid and must not oscillate as a singleton server changes residency.
pub fn invalidate_inference_route(model_id: &[u8; 32], gpu: usize, reason: &str) {
    let removed = self_test_state().write().map(|mut state| state.remove(&(*model_id, gpu))).unwrap_or(None).is_some();
    if let Ok(mut failures) = self_test_failures().write() {
        failures.remove(&(*model_id, gpu));
    }
    if let Ok(mut overrides) = inference_gpu_overrides().write() {
        if overrides.get(model_id).copied() == Some(gpu) {
            overrides.remove(model_id);
        }
    }
    if any_proven_route(model_id) {
        mark_model_available(model_id, "alternate_inference_route_still_proven");
    } else {
        mark_model_unavailable(model_id, reason);
    }
    if removed {
        log::warn!(
            "OPoI: invalidated model {:.8} route proof on GPU {} ({}); durable warmer will re-probe",
            hex::encode(model_id),
            gpu,
            reason
        );
    }
}

/// Invalidate every inference proof tied to one GPU after its runtime/context is torn down.
/// Proofs are `(model, GPU)` facts: retaining one after a sticky CUDA fault would let the router
/// advertise and select a route whose engine no longer exists. Other cards' proofs remain valid,
/// so a multi-GPU rig withdraws a model only when this was its final proven route.
pub fn invalidate_inference_routes_on_gpu(gpu: usize, reason: &str) {
    let mut affected = std::collections::HashSet::<[u8; 32]>::new();
    if let Ok(mut state) = self_test_state().write() {
        state.retain(|(model_id, route_gpu), _| {
            if *route_gpu == gpu {
                affected.insert(*model_id);
                false
            } else {
                true
            }
        });
    }
    if let Ok(mut failures) = self_test_failures().write() {
        failures.retain(|(model_id, route_gpu), _| {
            if *route_gpu == gpu {
                affected.insert(*model_id);
                false
            } else {
                true
            }
        });
    }
    if let Ok(mut overrides) = inference_gpu_overrides().write() {
        overrides.retain(|model_id, route_gpu| {
            if *route_gpu == gpu {
                affected.insert(*model_id);
                false
            } else {
                true
            }
        });
    }

    for model_id in &affected {
        if any_proven_route(model_id) {
            mark_model_available(model_id, "alternate_inference_route_still_proven");
        } else {
            mark_model_unavailable(model_id, reason);
        }
    }
    if !affected.is_empty() {
        log::warn!(
            "OPoI: invalidated {} model route proof(s) on GPU {} ({}); durable warmers will re-probe",
            affected.len(),
            gpu,
            reason
        );
    }
}

/// Run ONE tiny inference on `gpu` to prove `model_id` can actually serve OPoI before we declare or
/// mine its tier. Caches the outcome. PASS → `mark_model_available` (declarable + mineable); FAIL →
/// `mark_model_unavailable` (withdrawn from ai:cap; the mining gate then refuses to grind a tier we
/// cannot serve). Cold load/coordination time is not a verdict on generation speed: Deferred
/// keeps the existing assignment intact and retries after the operation owning the card finishes.
pub fn run_inference_self_test(model_id: &[u8; 32], gpu: usize) -> SelfTestOutcome {
    if !inference_card_allowed(gpu) {
        log::warn!("OPoI self-test: GPU {} is excluded by --inference-cards; probe refused", gpu);
        return SelfTestOutcome::Failed;
    }
    if let Ok(m) = self_test_state().read() {
        if let Some(&passed) = m.get(&(*model_id, gpu)) {
            if passed && !model_is_unavailable(model_id) {
                return SelfTestOutcome::Passed;
            }
            if !passed {
                let still_cooling_down = self_test_failures()
                    .read()
                    .ok()
                    .and_then(|failures| failures.get(&(*model_id, gpu)).copied())
                    .map(|at| at.elapsed() < SELF_TEST_FAILURE_RETRY)
                    .unwrap_or(false);
                if still_cooling_down {
                    return SelfTestOutcome::Deferred(DeferredReason::RetryBackoff);
                }
            }
            // A later global withdrawal invalidated the cached success. Re-run a real generation
            // so recovery is earned, rather than leaving a once-good route wedged forever.
        }
    }
    if is_era_retired(model_id) {
        // Retired at an era gate (H14 tier-3 swap): never load it again.
        return SelfTestOutcome::Deferred(DeferredReason::ModelNotRegistered);
    }
    let name = {
        let specs = *SUPPORTED_SPECS.read().unwrap();
        specs.iter().find(|s| &s.model_id == model_id).map(|s| s.name).unwrap_or("?")
    };
    if name == "?" {
        // The model_id is not (yet) in SUPPORTED_SPECS — a startup ordering race: per-card staging
        // can reach the self-test before init_supported() has registered the full lineup. The old
        // path "probed" it (the spec lookup inside inference instantly returns nothing), FAILED it
        // in 0.0s, CACHED the failure and withdrew the tier permanently — a mixed rig's smaller
        // cards never mined again this process. Not-registered is NOT not-serveable: report
        // not-ready WITHOUT caching or withdrawing, so the next staging cycle re-probes properly.
        log::warn!(
            "OPoI self-test: model id not registered in the supported lineup yet (startup ordering) — \
             deferring the probe, will retry next staging cycle."
        );
        return SelfTestOutcome::Deferred(DeferredReason::ModelNotRegistered);
    }
    log::debug!(
        "OPoI self-test: probing '{}' on GPU {} — a model must prove it can generate before we \
         declare/mine its tier (the network exists to serve inference).",
        name,
        gpu
    );
    let t0 = std::time::Instant::now();
    let outcome = probe_exact_inference_route(model_id, gpu);
    if let SelfTestOutcome::Deferred(reason) = outcome {
        log::debug!("OPoI self-test: '{}' on GPU {} deferred ({}) — capability unchanged", name, gpu, reason);
        return outcome;
    }
    let secs = t0.elapsed().as_secs_f64();
    // Every successful backend publishes its own route proof before returning. Do not publish a
    // second time here: a subprocess can exit and have its monitor invalidate the proof between the
    // backend return and this coordinator, and a late unconditional write would resurrect a dead
    // route permanently. A non-empty response counts only while the backend-owned proof survives.
    let initial_passed = outcome == SelfTestOutcome::Passed;
    let mut passed = initial_passed;
    let mut deferred_alternate = None;
    // ── INFERENCE-HOST FAILOVER ──
    // A failed probe on the DESIGNATED host must not condemn the model (and with it the whole
    // rig: withdrawal → every card demotes/halts → zero declared models → mining suspended).
    // Before withdrawing, retry the probe on this process's OTHER walk GPUs; the first card that
    // proves it can generate becomes the inference host (recorded in INFERENCE_GPU_OVERRIDE so
    // serving follows). This also self-heals a mispicked designated ordinal (the nvidia-smi
    // PCI-order vs CUDA-ordinal mismatch under CUDA_VISIBLE_DEVICES). Skipped when the operator
    // pinned a host (KERYX_INFERENCE_GPU / --no-shared-inference: per-card processes have no
    // alternate card anyway) and on CPU-inference builds.
    // A card pinned with `--force-model` keeps its tier: the operator chose one tier per card, so a
    // failed probe is retried on THAT card (recovery backoff) instead of moving the tier onto another
    // card's model, where it would swap models per request and leave the pinned card idle.
    #[cfg(feature = "pom-cuda")]
    let pinned_card = crate::pom_gpu::is_device_forced(gpu as u32);
    #[cfg(not(feature = "pom-cuda"))]
    let pinned_card = false;
    if pinned_card && !passed {
        log::warn!(
            "OPoI self-test: '{}' failed on GPU {} — the card is pinned by --force-model, so the tier stays there and is re-probed on the same card.",
            name, gpu
        );
    }
    if !passed
        && !pinned_card
        && std::env::var("KERYX_INFERENCE_GPU").is_err()
        && !NO_SHARED_INFERENCE.load(std::sync::atomic::Ordering::Relaxed)
        && !cpu_inference_enabled()
    {
        #[cfg(any(feature = "pom-cuda", all(target_os = "macos", feature = "pom-metal")))]
        let mut candidates: Vec<usize> = crate::pom_gpu::walk_devices().into_iter().map(|d| d as usize).collect();
        #[cfg(not(any(feature = "pom-cuda", all(target_os = "macos", feature = "pom-metal"))))]
        let mut candidates: Vec<usize> = Vec::new();
        #[cfg(any(feature = "pom-cuda", all(target_os = "macos", feature = "pom-metal")))]
        if candidates.is_empty() {
            candidates = cli_cuda_devices();
        }
        #[cfg(feature = "pom-cuda")]
        if candidates.is_empty() {
            candidates = crate::pom_gpu::query_all_gpus_vram().into_iter().map(|(d, _)| d as usize).collect();
        }
        candidates.retain(|&d| d != gpu && inference_card_allowed(d));
        for alt in candidates {
            log::warn!(
                "OPoI self-test: '{}' failed on GPU {} — FAILING OVER: retrying the probe on GPU {}                  (a healthy alternate host keeps the rig mining).", name, gpu, alt
            );
            let t1 = std::time::Instant::now();
            let out2 = probe_exact_inference_route(model_id, alt);
            if let SelfTestOutcome::Deferred(reason) = out2 {
                deferred_alternate = Some(reason);
                continue;
            }
            if out2 == SelfTestOutcome::Passed && set_inference_override_if_proven(model_id, alt) {
                log::warn!(
                    "OPoI self-test: '{}' PASSED on GPU {} in {:.1}s — inference host MOVED {} → {}                      (GPU {} failed its probe; it keeps mining PoM, GPU {} now serves).",
                    name, alt, t1.elapsed().as_secs_f64(), gpu, alt, gpu, alt
                );
                passed = true;
                break;
            }
            log::warn!("OPoI self-test: '{}' also failed on GPU {} ({:.1}s).", name, alt, t1.elapsed().as_secs_f64());
        }
    }
    if passed {
        log::info!("OPoI self-test: '{}' PASSED in {:.1}s — serveable; its tier will be declared + mined.", name, secs);
    } else if model_serveable(model_id) {
        // Another card may have proved this model while this card was waiting/probing. Keep the
        // model-level capability alive; only this exact route remains marked false.
        log::warn!(
            "OPoI self-test: '{}' FAILED on GPU {} after {:.1}s, but another GPU still has a proven route; \
             keeping the model declared and excluding GPU {} from serving it.",
            name,
            gpu,
            secs,
            gpu
        );
    } else if let Some(reason) = deferred_alternate {
        return SelfTestOutcome::Deferred(reason);
    } else {
        mark_model_unavailable(model_id, "inference_self_test_failed");
        log::warn!(
            "OPoI self-test: '{}' FAILED after {:.1}s (no/empty output) — NOT serveable. Withdrawing it \
             from ai:cap and NOT mining this tier (mining a tier we cannot serve would strike the pool). \
             Cause is above: GPU inference could not load/run — usually the card lacks VRAM for this \
             model, an old driver, or a missing CUDA runtime / keryx-llama engine next to the miner.",
            name,
            secs
        );
    }
    completed_self_test(model_id, gpu, passed)
}

fn completed_self_test(model_id: &[u8; 32], gpu: usize, passed: bool) -> SelfTestOutcome {
    // A peer's success preserves the pool capability, but cannot qualify this
    // AMD worker or make its warmer report success after its own failed trace.
    let qualified = if cfg!(feature = "pom-opencl") {
        model_serveable_on(model_id, gpu)
    } else { passed || model_serveable(model_id) };
    if qualified { SelfTestOutcome::Passed } else { SelfTestOutcome::Failed }
}

#[cfg(all(test, feature = "pom-opencl"))]
#[test]
fn amd_failed_route_does_not_borrow_a_peers_self_test() {
    let model = [0xED; 32];
    record_serveable_on(&model, 1901);
    record_unserveable_on(&model, 1902);
    assert!(model_serveable(&model), "the healthy peer keeps pool capability");
    assert_eq!(completed_self_test(&model, 1902, false), SelfTestOutcome::Failed);
    assert_eq!(completed_self_test(&model, 1901, true), SelfTestOutcome::Passed);
    record_serveable_on(&model, 1902);
    assert_eq!(completed_self_test(&model, 1902, true), SelfTestOutcome::Passed);
    self_test_state().write().unwrap().retain(|(m, _), _| *m != model);
    self_test_failures().write().unwrap().retain(|(m, _), _| *m != model);
}

/// Durable startup proof coordinator. Capability/job gates intentionally remain closed until a
/// real GPU generation succeeds, so there may be no mining callback available to retry a transient
/// driver/server/card-busy failure. A lightweight warmer owns that retry responsibility with a
/// capped backoff; cached success is cheap, while cached failure's own cooldown prevents load
/// thrash. The coordinator deliberately remains alive after success: a later GPU-context reset
/// invalidates the exact route proof and this same thread then earns it again without a restart.
pub fn warm_inference_route(model_id: [u8; 32], initial_gpu: usize) {
    // One durable warmer per model: the era swap starts one for the new model, which must not
    // double up with a startup warmer for the same model.
    let Some(_registration) = WarmerRegistration::claim(model_id, initial_gpu) else { return };
    let mut delay = std::time::Duration::from_secs(30);
    let mut target_gpu = initial_gpu;
    loop {
        if is_era_retired(&model_id) {
            log::info!("OPoI: model {:.8} retired at an era gate — its route warmer stops.", hex::encode(model_id));
            return;
        }
        // A failed probe may establish a model-specific failover override. Resolve placement every
        // round so the durable warmer follows that proven card instead of repeatedly retrying the
        // failed original and evicting/reloading both GPUs forever.
        let outcome = run_inference_self_test(&model_id, target_gpu);
        if outcome == SelfTestOutcome::Passed {
            delay = std::time::Duration::from_secs(30);
        } else if let SelfTestOutcome::Deferred(reason) = outcome {
            log::debug!("OPoI startup proof on GPU {} deferred ({})", target_gpu, reason);
            std::thread::sleep(std::time::Duration::from_secs(2));
            // Keep this placement: contention is not a reason to select or reload another GPU.
            continue;
        } else {
            log::warn!(
                "OPoI startup proof for model {:.8} on GPU {} failed; retrying in {}s",
                hex::encode(model_id),
                target_gpu,
                delay.as_secs()
            );
        }
        std::thread::sleep(delay);
        if outcome != SelfTestOutcome::Passed {
            delay = (delay * 2).min(std::time::Duration::from_secs(300));
        }
        #[cfg(not(feature = "pom-opencl"))]
        { target_gpu = inference_gpu_for_model(&model_id); }
    }
}

// ── Era model swap (H14: tier 3 Qwen3.6-27B -> Qwen3.8-27B) ─────────────────────────────────────

/// Models retired at an era gate. A retired model is withdrawn from ai:cap, never self-tested or
/// loaded again, and its warmer stops. Reversible: a swap back (pre-gate block after an early
/// post-gate staging) un-retires it.
fn era_retired() -> &'static RwLock<std::collections::HashSet<[u8; 32]>> {
    static SET: OnceLock<RwLock<std::collections::HashSet<[u8; 32]>>> = OnceLock::new();
    SET.get_or_init(|| RwLock::new(std::collections::HashSet::new()))
}

pub fn is_era_retired(model_id: &[u8; 32]) -> bool {
    era_retired().read().map(|s| s.contains(model_id)).unwrap_or(false)
}

type WarmerKey = ([u8; 32], Option<usize>);
fn live_warmers() -> &'static Mutex<std::collections::HashSet<WarmerKey>> {
    static SET: OnceLock<Mutex<std::collections::HashSet<WarmerKey>>> = OnceLock::new();
    SET.get_or_init(|| Mutex::new(std::collections::HashSet::new()))
}

/// RAII claim on "the durable warmer of this model"; dropped when the warmer exits.
struct WarmerRegistration(WarmerKey);

impl WarmerRegistration {
    fn claim(model_id: [u8; 32], gpu: usize) -> Option<Self> {
        let mut g = live_warmers().lock().unwrap_or_else(|p| p.into_inner());
        let key = (model_id, cfg!(feature = "pom-opencl").then_some(gpu));
        g.insert(key).then(|| Self(key))
    }
}

impl Drop for WarmerRegistration {
    fn drop(&mut self) {
        live_warmers().lock().unwrap_or_else(|p| p.into_inner()).remove(&self.0);
    }
}

/// Pure lineup rewrite of an era swap: `old` replaced by `new` in place (keeping the order the
/// declaration/dashboards see), or `new` appended when `old` was not in the lineup (a per-card
/// model). Never duplicates `new`.
fn lineup_with_era_model(
    lineup: &[&'static ModelSpec],
    old: &[u8; 32],
    new: &'static ModelSpec,
) -> Vec<&'static ModelSpec> {
    let mut out: Vec<&'static ModelSpec> = Vec::with_capacity(lineup.len() + 1);
    for s in lineup {
        let s = if &s.model_id == old { new } else { *s };
        if !out.iter().any(|o| o.model_id == s.model_id) {
            out.push(s);
        }
    }
    if !out.iter().any(|o| o.model_id == new.model_id) {
        out.push(new);
    }
    out
}

/// Bookkeeping half of the per-device era swap (`pom_gpu::advance_era_model_if_due`): retire the
/// old model (withdraw from ai:cap, drop its route proofs and failover overrides, stop its
/// warmer), put the new model into the served lineup and start its durable route warmer so the
/// pool sees it declared as soon as it proves it can generate. Idempotent — every card of a
/// multi-card tier calls it at the same crossing.
pub fn swap_era_model(old: &[u8; 32], new: &'static ModelSpec) {
    static SWAP: Mutex<()> = Mutex::new(());
    let _serial = SWAP.lock().unwrap_or_else(|p| p.into_inner());
    let first = era_retired().write().map(|mut s| s.insert(*old)).unwrap_or(false);
    if let Ok(mut s) = era_retired().write() {
        s.remove(&new.model_id);
    }
    {
        let mut supported = SUPPORTED_SPECS.write().unwrap_or_else(|p| p.into_inner());
        let next = lineup_with_era_model(&supported, old, new);
        if next.len() != supported.len() || next.iter().zip(supported.iter()).any(|(a, b)| a.model_id != b.model_id) {
            *supported = Box::leak(next.into_boxed_slice());
        }
    }
    {
        let mut v2 = LINEUP_V2.write().unwrap_or_else(|p| p.into_inner());
        if v2.iter().any(|s| &s.model_id == old) {
            let next = lineup_with_era_model(&v2, old, new);
            *v2 = Box::leak(next.into_boxed_slice());
        }
    }
    if first {
        clear_self_test(old);
        if let Ok(mut overrides) = inference_gpu_overrides().write() {
            overrides.remove(old);
        }
        mark_model_unavailable(old, "retired_at_era_gate");
        log::info!(
            "OPoI: era gate — model {:.8} retired; serving lineup now {}.",
            hex::encode(old),
            SUPPORTED_SPECS.read().map(|s| s.iter().map(|m| m.name).collect::<Vec<_>>().join(", ")).unwrap_or_default()
        );
    }
    mark_model_available(&new.model_id, "era_gate_model");
    let model_id = new.model_id;
    std::thread::spawn(move || {
        let gpu = inference_gpu_for_model(&model_id);
        warm_inference_route(model_id, gpu);
    });
}

/// Retire-only half of an era gate, for the backend that changes lineup by restarting (the
/// AMD/OpenCL build at H18, one resident model per process): the same bookkeeping
/// `swap_era_model` does for the old model — out of ai:cap and `mining.declare_capabilities`,
/// route proofs and failover override dropped, warmer stopped — WITHOUT registering, staging or
/// loading a successor in this process. Idempotent.
#[cfg(feature = "pom-opencl")]
pub fn retire_model_at_era_gate(old: &[u8; 32]) {
    let first = era_retired().write().map(|mut s| s.insert(*old)).unwrap_or(false);
    if !first {
        return;
    }
    clear_self_test(old);
    if let Ok(mut overrides) = inference_gpu_overrides().write() {
        overrides.remove(old);
    }
    mark_model_unavailable(old, "retired_at_era_gate");
    log::info!(
        "OPoI: era gate — model {:.8} retired; the miner restarts into the next lineup.",
        hex::encode(old)
    );
}

/// Keep (re)trying to stage an era model the miner will need at a gate, in the background. One
/// retry loop per model per process.
pub fn ensure_era_prefetch(spec: &'static ModelSpec) {
    static STARTED: Mutex<Vec<[u8; 32]>> = Mutex::new(Vec::new());
    {
        let mut started = STARTED.lock().unwrap_or_else(|p| p.into_inner());
        if started.contains(&spec.model_id) {
            return;
        }
        started.push(spec.model_id);
    }
    std::thread::spawn(move || {
        let one: &'static [&'static ModelSpec] = Box::leak(vec![spec].into_boxed_slice());
        let mut round = 0u32;
        loop {
            match prefetch_models(one) {
                Ok(()) => {
                    log::info!("Era model '{}' staged — ready for its gate.", spec.name);
                    prebuild_possession_tree(spec);
                    return;
                }
                Err(e) => {
                    round += 1;
                    log::warn!("Era model '{}' staging failed (attempt {}): {} — retrying in 60s", spec.name, round, e);
                }
            }
            std::thread::sleep(std::time::Duration::from_secs(60));
        }
    });
}

/// Build (or verify a reused) possession tree for a staged model ahead of its gate, so the
/// crossing does not idle the card while 16+ GB are hashed, and check it against the node's pinned
/// anchor so a corrupt download is reported days before it would matter. The tree cache is shared
/// (`pom-tree.bin` next to the GGUF); the in-memory index is dropped right away.
pub fn prebuild_possession_tree(spec: &'static ModelSpec) {
    if std::env::var("KERYX_H14_PREBUILD_TREE").ok().as_deref() == Some("0") {
        return;
    }
    let gguf = gguf_path_for(spec);
    let t0 = std::time::Instant::now();
    log::info!("PoM: pre-building the possession tree of '{}' for its era gate (background, CPU/disk only)…", spec.name);
    match crate::pom::WeightIndex::build_from_gguf(&gguf.to_string_lossy(), spec.model_id) {
        Ok(idx) => match crate::models::check_pom_anchor(&spec.model_id, &idx.r_t, idx.n_chunks) {
            Ok(()) => log::info!(
                "PoM: '{}' possession tree ready in {:.0}s — R_T matches the node's pinned anchor (N={}).",
                spec.name,
                t0.elapsed().as_secs_f64(),
                idx.n_chunks
            ),
            Err(e) => {
                log::error!("PoM: '{}' — {}", spec.name, e);
                set_staging_error(format!("{}: {}", spec.name, e));
            }
        },
        Err(e) => log::warn!("PoM: pre-building '{}' possession tree failed ({}) — it is built at the gate instead.", spec.name, e),
    }
}

#[cfg(test)]
mod era_swap_tests {
    use super::*;
    use crate::models::{GEMMA_4_12B_ABLITERATED, KIMI_LINEAR_48B, QWEN3_5_9B_ABLITERATED, QWEN3_6_27B, QWEN3_8_27B};

    #[test]
    fn lineup_rewrite_replaces_in_place_and_never_duplicates() {
        let lineup: Vec<&'static ModelSpec> = vec![&KIMI_LINEAR_48B, &QWEN3_6_27B, &GEMMA_4_12B_ABLITERATED];
        let out = lineup_with_era_model(&lineup, &QWEN3_6_27B.model_id, &QWEN3_8_27B);
        assert_eq!(out.iter().map(|s| s.name).collect::<Vec<_>>(), ["kimi-linear-48b", "qwen3.8-27b", "gemma-4-12b-abliterated"]);
        // Idempotent.
        let again = lineup_with_era_model(&out, &QWEN3_6_27B.model_id, &QWEN3_8_27B);
        assert_eq!(again.len(), 3);
        // A per-card model that was not in the primary lineup is appended.
        let single: Vec<&'static ModelSpec> = vec![&QWEN3_5_9B_ABLITERATED];
        let out = lineup_with_era_model(&single, &QWEN3_6_27B.model_id, &QWEN3_8_27B);
        assert_eq!(out.iter().map(|s| s.name).collect::<Vec<_>>(), ["qwen3.5-9b-abliterated", "qwen3.8-27b"]);
        // Swap back (pre-gate block after an early post-gate staging).
        let back = lineup_with_era_model(&[&QWEN3_8_27B], &QWEN3_8_27B.model_id, &QWEN3_6_27B);
        assert_eq!(back.iter().map(|s| s.name).collect::<Vec<_>>(), ["qwen3.6-27b"]);
    }

    /// AMD/OpenCL at H18: the old model leaves the announced set and nothing replaces it.
    #[cfg(feature = "pom-opencl")]
    #[test]
    fn retire_only_gate_withdraws_the_model_and_adds_none() {
        let id = [0xE8u8; 32];
        let lineup_before = SUPPORTED_SPECS.read().unwrap().len();
        assert!(!is_era_retired(&id));
        retire_model_at_era_gate(&id);
        retire_model_at_era_gate(&id); // idempotent
        assert!(is_era_retired(&id));
        assert!(model_is_unavailable(&id));
        assert!(!loaded_model_ids().contains(&id));
        assert!(!serveable_model_ids().contains(&id));
        assert_eq!(probe_exact_inference_route(&id, 0), SelfTestOutcome::Deferred(DeferredReason::ModelNotRegistered));
        assert_eq!(SUPPORTED_SPECS.read().unwrap().len(), lineup_before);
    }

    #[test]
    fn warmer_registration_is_exclusive_per_model() {
        let id = [0xE5u8; 32];
        let first = WarmerRegistration::claim(id, 0).expect("first claim");
        assert!(WarmerRegistration::claim(id, 0).is_none(), "second warmer for the same model refused");
        assert!(WarmerRegistration::claim([0xE6u8; 32], 0).is_some());
        drop(first);
        assert!(WarmerRegistration::claim(id, 0).is_some(), "claim released on exit");
    }
}

/// VRAM headroom (MiB) required ON TOP of a smaller tier's `min_vram_mb` when demoting a card that
/// OOMed — the walk gather + inference context need room beyond the raw weight budget.
const DEMOTE_VRAM_HEADROOM_MB: u64 = 2_000;

/// The largest supported model STRICTLY smaller (by `min_vram_mb`) than `current`, whose files are
/// staged (`.ok`) and whose budget + headroom fits `vram_mb`. Used to demote a card that OOMed on a
/// too-big tier to one that actually fits, so it mines/serves SOMETHING instead of looping on OOM.
/// `None` when nothing smaller is both ready and fits — the caller then halts that card with guidance.
pub fn next_smaller_ready_spec(current: &[u8; 32], vram_mb: u64) -> Option<&'static ModelSpec> {
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let cur_budget = specs.iter().find(|s| &s.model_id == current).map(|s| s.min_vram_mb)?;
    specs
        .iter()
        .copied()
        .filter(|s| s.min_vram_mb < cur_budget)
        .filter(|s| spec_files_ready(s))
        .filter(|s| s.min_vram_mb + DEMOTE_VRAM_HEADROOM_MB <= vram_mb)
        .max_by_key(|s| s.min_vram_mb)
}

/// True while a model file is actively downloading via IPFS (set around the download in
/// `ensure_gguf`). Lets the hashrate reporter say "downloading model" instead of the alarming
/// "workers stalled or crashed" during the (potentially many-minute) first-run fetch.
static DOWNLOADING: AtomicBool = AtomicBool::new(false);

/// Whether a model download is in progress right now.
pub fn is_downloading() -> bool {
    DOWNLOADING.load(AtomicOrdering::Relaxed)
}

/// True when the miner is still in first-run PREPARATION — no model is fully staged yet
/// (downloading, or waiting to). While this holds, a 0 h/s reading is EXPECTED, not a stall.
/// Backend-agnostic (reads the shared `.ok`/download state); the CUDA index/resident-tree
/// build window is reported separately via `pom_gpu::is_loading()`.
pub fn mining_preparing() -> bool {
    is_downloading() || loaded_model_ids().is_empty()
}

/// The UNION of model_ids this rig can serve = every supported-lineup model with fully-downloaded
/// files (`.ok`), PLUS every per-card assigned tier on a mixed rig (a smaller per-card model that is
/// NOT in the process-wide lineup is still servable on the card that mines it). This drives
/// declare_capabilities, so the pool routes every tier at least one card can serve — no under- or
/// over-declaration on a mixed rig.
/// Models whose files are on disk but which this miner cannot currently serve (upstream 0795e92).
fn unavailable_models() -> &'static RwLock<std::collections::HashSet<[u8; 32]>> {
    static MODELS: OnceLock<RwLock<std::collections::HashSet<[u8; 32]>>> = OnceLock::new();
    MODELS.get_or_init(|| RwLock::new(std::collections::HashSet::new()))
}

/// Withdraw a model from `ai:cap`: the files are on disk but this miner cannot serve it right now
/// (upstream 0795e92). Announcing it anyway earns assigned requests it cannot answer, hence
/// service-bond strikes. Idempotent — only the transition logs.
pub fn mark_model_unavailable(model_id: &[u8; 32], reason: &str) {
    if unavailable_models().write().unwrap().insert(*model_id) {
        log::warn!("SlmEngine: model {:.8} withdrawn from ai:cap ({})", hex::encode(model_id), reason);
    }
    publish_runtime_model_status(model_id);
}

/// Re-announce a model after it serves again (upstream 0795e92).
pub fn mark_model_available(model_id: &[u8; 32], reason: &str) {
    if unavailable_models().write().unwrap().remove(model_id) {
        log::info!("SlmEngine: model {:.8} back in ai:cap ({})", hex::encode(model_id), reason);
    }
    publish_runtime_model_status(model_id);
}

fn model_is_unavailable(model_id: &[u8; 32]) -> bool {
    unavailable_models().read().unwrap().contains(model_id)
}

pub fn loaded_model_ids() -> Vec<[u8; 32]>{
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let mut ids: Vec<[u8; 32]> = specs
        .iter()
        .filter(|s| spec_files_ready(s) && !model_is_unavailable(&s.model_id) && !is_era_retired(&s.model_id))
        .map(|s| s.model_id)
        .collect();
    // Per-card assignments (mixed rig / --force-model): add any assigned tier whose GGUF is staged
    // (its dir's `.ok` present) and not already listed. pom-cuda only — the map is empty elsewhere.
    #[cfg(feature = "pom-cuda")]
    for (mid, gguf) in crate::pom_gpu::assigned_models() {
        if ids.contains(&mid) || model_is_unavailable(&mid) || is_era_retired(&mid) {
            continue;
        }
        let marker_ready = std::path::Path::new(&gguf).parent().map_or(false, |d| d.join(".ok").exists());
        let ready = marker_ready && crate::gguf::is_complete_file(std::path::Path::new(&gguf));
        if ready {
            ids.push(mid);
        }
    }
    ids
}

/// True when a specific model spec's files are fully downloaded on disk (`.ok` sentinel present).
/// Unlike `is_model_ready`, this does NOT consult SUPPORTED_SPECS — so it can be called during
/// `--tier auto` selection, before the lineup is staged via `init_supported`.
pub fn spec_files_ready(spec: &ModelSpec) -> bool {
    model_dir(spec).join(".ok").exists()
}

/// One human-readable status line per supported-lineup model: the exact GGUF path the miner expects
/// and whether it's ready, or the specific reason it isn't (absent / not a GGUF / truncated / no .ok
/// yet). Drives the periodic diagnostic the miner prints while stuck in "preparing models
/// (staging/verifying files)", so a manually-copied model that never becomes ready explains itself
/// instead of looping silently. Empty when the lineup hasn't been installed yet.
pub fn staging_diagnostics() -> Vec<String> {
    let specs = *SUPPORTED_SPECS.read().unwrap();
    specs
        .iter()
        .map(|s| {
            let dir = model_dir(s);
            let gguf = dir.join("model.gguf");
            let ok = dir.join(".ok").exists();
            match crate::gguf::completeness_reason(&gguf) {
                None if ok => format!("  '{}': READY ({})", s.name, gguf.display()),
                None => format!(
                    "  '{}': GGUF complete but not yet adopted at {} (miner will write .ok on next staging pass)",
                    s.name,
                    gguf.display()
                ),
                Some(reason) => format!("  '{}': NOT ready — {} [{}]", s.name, gguf.display(), reason),
            }
        })
        .collect()
}

/// True only when the model is supported, its files are completely downloaded, and it is not
/// currently withdrawn from `ai:cap` (upstream 0795e92).
pub fn is_model_ready(model_id: &[u8; 32]) -> bool {
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let Some(spec) = specs.iter().find(|s| &s.model_id == model_id) else {
        return false;
    };
    model_dir(spec).join(".ok").exists() && !model_is_unavailable(model_id)
}

/// Load the requested model on demand (evicting a cached different model if needed), then run
/// inference. Blocking — call from `spawn_blocking`. Routes to the best FREE eligible card via the
/// policy router (single-GPU / no-CUDA collapses to the one card). Callers that need to reply "busy"
/// or pause PoW BEFORE dispatch should instead `acquire_inference_card(..)` themselves and call
/// `load_and_run_inference_on(lease.gpu(), ..)` (see the stratum handlers).
pub fn load_and_run_inference(model_id: &[u8; 32], prompt: &str, max_tokens: usize) -> Option<String> {
    if let Err(reason) = validate_inference_request(prompt, max_tokens, DEFAULT_INFERENCE_DEADLINE_MS) {
        log::warn!("OPoI: rejected inference request: {}", reason);
        return None;
    }
    // Default deadline for callers that don't pass one (grpc solo path, capability challenge):
    // wait up to 30s for a free card, else give up (None → skipped, no hard reject upstream).
    let lease = acquire_inference_card(model_id, DEFAULT_INFERENCE_DEADLINE_MS)?;
    load_and_run_inference_on(lease.gpu(), model_id, prompt, max_tokens)
    // lease drops here → card released on every exit path.
}

/// As `load_and_run_inference`, but runs on the caller-leased CUDA card `gpu` (no migration). The
/// in-process llama.cpp engine branch is card-aware (its own resident model per card + per-card
/// generate); the candle/vk fallbacks remain the single-card dormant path.
pub fn load_and_run_inference_on(gpu: usize, model_id: &[u8; 32], prompt: &str, max_tokens: usize) -> Option<String> {
    try_load_and_run_inference_on(gpu, model_id, prompt, max_tokens).ok()
}

/// What an opening replay builds: the first opening of an audited response, or one of its later
/// attention phases (`path` + the partials `prev` of the previous phase).
pub struct OpenJob<'a> {
    pub tier: u8,
    pub trace: &'a crate::trace::ResponseTrace,
    pub seed: [u8; 32],
    pub response_txid: [u8; 32],
    pub request_hash: [u8; 32],
    pub phase: Option<(Vec<u64>, Vec<u8>)>,
    /// DAA the response was accepted at (H19: decides the opening rule, upstream `open_trace`).
    /// A pool-dispatched answer passes the DAA it was created at, as upstream's pool client does.
    pub accepted_daa: u64,
}

/// Runs `f` on the in-process CUDA engine of the leased card `gpu` with `model_id` resident and the
/// card's walk paused and drained for the whole call — the same guards as a plain inference
/// (`try_load_and_run_inference_on`), minus every fallback engine: only this engine can trace.
#[cfg(all(feature = "pom-cuda", not(feature = "pom-opencl")))]
fn with_traced_engine<R>(
    gpu: usize,
    model_id: &[u8; 32],
    f: impl FnOnce(&'static ModelSpec, &str) -> R,
) -> std::result::Result<R, InferenceError> {
    if is_era_retired(model_id) {
        return Err(InferenceError::Failed);
    }
    if !inference_card_allowed(gpu) {
        log::warn!("Trace: refusing traced work on excluded GPU {}", gpu);
        return Err(InferenceError::Failed);
    }
    if cpu_inference_enabled() {
        log::warn!("Trace: CPU inference is forced — private (traced) requests are not served");
        return Err(InferenceError::Failed);
    }
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let spec = specs
        .iter()
        .copied()
        .find(|s| &s.model_id == model_id)
        .ok_or(InferenceError::Deferred(DeferredReason::ModelNotRegistered))?;
    if !crate::gguf::is_complete_file(&gguf_path_for(spec)) {
        return Err(InferenceError::Deferred(DeferredReason::ModelIncomplete));
    }
    let _host_load = crate::pom_gpu::try_host_load().map_err(InferenceError::Deferred)?;
    let _pause_stats = crate::runtime_stats::begin_gpu_inference_pause(Some(gpu));
    let _walk_drain = crate::pom_gpu::pause_and_drain_for_inference(gpu).map_err(InferenceError::Deferred)?;
    let gguf = gguf_path_for(spec).to_string_lossy().into_owned();
    if !crate::llama_engine::active_for(&gguf, gpu) {
        // A llama-server subprocess cannot trace: stop/reap any child before the in-process load.
        let _ = crate::llama_vulkan::reuse_exact_or_stop(&gguf, gpu);
        if !crate::pom_gpu::uninstall_released(gpu as u32) {
            log::error!("Trace: GPU {} walk did not drain; refusing to swap llama weights underneath it", gpu);
            return Err(InferenceError::Deferred(DeferredReason::WalkBusy));
        }
        if !crate::llama_engine::ensure_loaded_on(&gguf, gpu) || !crate::llama_engine::active_for(&gguf, gpu) {
            log::warn!("Trace: in-process llama load of '{}' failed on GPU {} — traced request not served", spec.name, gpu);
            return Err(InferenceError::Failed);
        }
    }
    Ok(f(spec, &gguf))
}

/// AMD keeps one inference model owner; its existing global drain covers model swaps
/// and same-card Vulkan mining until all trace generation/replay readbacks are complete.
#[cfg(feature = "pom-opencl")]
fn with_traced_engine<R>(gpu: usize, model_id: &[u8; 32], f: impl FnOnce(&'static ModelSpec, &str) -> R) -> std::result::Result<R, InferenceError> {
    if is_era_retired(model_id) || !inference_card_allowed(gpu) || cpu_inference_enabled() {
        return Err(InferenceError::Failed);
    }
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let spec = specs.iter().copied().find(|s| &s.model_id == model_id)
        .ok_or(InferenceError::Deferred(DeferredReason::ModelNotRegistered))?;
    if !crate::gguf::is_complete_file(&gguf_path_for(spec)) {
        return Err(InferenceError::Deferred(DeferredReason::ModelIncomplete));
    }
    let _selection = crate::llama_engine_vk::select_gpu(gpu);
    let _host_load = crate::pom_opencl::try_host_load().map_err(InferenceError::Deferred)?;
    let _pause_stats = crate::runtime_stats::begin_gpu_inference_pause(Some(gpu));
    let _walk_drain = crate::pom_opencl::pause_and_drain_for_inference(gpu).map_err(InferenceError::Deferred)?;
    let gguf = gguf_path_for(spec).to_string_lossy().into_owned();
    if !crate::llama_engine_vk::active_for(&gguf) {
        crate::llama_vulkan::stop();
        if crate::llama_engine_vk::available() && !crate::llama_engine_vk::unload() {
            return Err(InferenceError::Deferred(DeferredReason::WalkBusy));
        }
        if !crate::llama_engine_vk::ensure_loaded(&gguf, gpu) {
            log::warn!("Trace: Vulkan model load failed for '{}'", spec.name);
            return Err(InferenceError::Failed);
        }
    }
    if !crate::pom_opencl::dedicate_loaded_engine_card_if_required() {
        crate::llama_engine_vk::unload();
        return Err(InferenceError::Failed);
    }
    Ok(f(spec, &gguf))
}

/// H15 private request: traced generation on the leased card `gpu`. Never answers untraced — a
/// private body without a trace commitment is invalid past the transition window.
pub fn try_load_and_run_traced_inference_on(
    gpu: usize,
    model_id: &[u8; 32],
    prompt: &str,
    max_tokens: usize,
    traced: crate::traced::Traced,
) -> std::result::Result<crate::traced::Generated, InferenceError> {
    // H18: a decision model (tiers 0/1) is asked with max_tokens == 0 (upstream requires exactly
    // that at its request parsers); `prompt` is then the hex of the request plaintext
    // ([`decision_prompt_text`]). Every other admission limit of the fork still applies.
    let decision = crate::models::is_decision_model(model_id);
    let budget = if decision { max_tokens.max(1) } else { max_tokens };
    if let Err(reason) = validate_private_inference_request(prompt, budget, DEFAULT_INFERENCE_DEADLINE_MS) {
        log::warn!("Trace: rejected private request for GPU {}: {}", gpu, reason);
        return Err(InferenceError::Failed);
    }
    // H18 (upstream `load_and_run_traced_inference`): the trace engine works on the trace SLOT of
    // the (model, tier) pair, not on the tier. Callers pass the request's TIER; it is mapped here,
    // once, so `crate::traced` must use `Traced::tier` as the slot and never map it again.
    // Upstream answers a tier without a slot untraced; this fork never answers a private request
    // untraced (an untraced private body is invalid past the transition window), so it is refused.
    let Some(slot) = crate::trace::slot(model_id, traced.tier) else {
        log::warn!("Trace: tier {} of model {:.8} has no trace slot — private request refused", traced.tier, hex::encode(model_id));
        return Err(InferenceError::Failed);
    };
    let traced = crate::traced::Traced { tier: slot, ..traced };
    #[cfg(any(feature = "pom-cuda", feature = "pom-opencl"))]
    {
        let t0 = std::time::Instant::now();
        let out = with_traced_engine(gpu, model_id, |spec, gguf| crate::traced::generate(spec, gguf, gpu, prompt, max_tokens, traced))?;
        match out {
            Ok(g) => {
                let secs = t0.elapsed().as_secs_f64();
                // A decision answer has no text: it must not enter the card's tokens/s ranking as 0.
                if secs > 0.0 && !decision {
                    record_card_toks(gpu, g.text.split_whitespace().count() as f64 / secs);
                }
                record_serveable_on(model_id, gpu);
                mark_model_available(model_id, "generation_success");
                clear_inprocess_failures(model_id, gpu);
                Ok(g)
            }
            Err(crate::traced::TracedError::PromptTooLong(d)) => {
                log::warn!("Trace: private prompt does not fit GPU {} ({}) — request refused, model stays serveable", gpu, d);
                Err(InferenceError::Failed)
            }
            Err(crate::traced::TracedError::Deadline(d)) => {
                log::info!("Trace: GPU {} would answer late ({}) — request refused, model stays serveable", gpu, d);
                Err(InferenceError::Deferred(DeferredReason::Deadline))
            }
            Err(crate::traced::TracedError::Unsupported(d)) => {
                log::error!("Trace: GPU {} cannot answer a traced request ({}) — request refused", gpu, d);
                Err(InferenceError::Failed)
            }
            Err(crate::traced::TracedError::Failed(d)) => {
                log::warn!("Trace: traced generation failed on GPU {} ({})", gpu, d);
                Err(InferenceError::Failed)
            }
        }
    }
    #[cfg(not(any(feature = "pom-cuda", feature = "pom-opencl")))]
    {
        let _ = (gpu, model_id, traced);
        log::warn!("Trace: this build's inference engine cannot trace — H15 private request not served");
        Err(InferenceError::Failed)
    }
}

/// Cross-card trace reproduction diagnostic (`KERYX_TRACE_XCARD=gen|replay:<file>`, model by name
/// in `KERYX_TRACE_XCARD_MODEL`): runs on CUDA device 0 of this process and prints a report.
pub fn trace_xcard_diagnostic(model_name: &str, mode: &str, path: &str) -> i32 {
    #[cfg(any(feature = "pom-cuda", feature = "pom-opencl"))]
    {
        let specs = *SUPPORTED_SPECS.read().unwrap();
        let Some(spec) = specs.iter().copied().find(|s| s.name == model_name) else {
            log::error!("trace xcard: model '{}' is not in the staged lineup", model_name);
            return 2;
        };
        let gguf = gguf_path_for(spec).to_string_lossy().into_owned();
        #[cfg(not(feature = "pom-opencl"))]
        let loaded = crate::llama_engine::ensure_loaded_on(&gguf, 0);
        #[cfg(feature = "pom-opencl")]
        let loaded = crate::llama_engine_vk::ensure_loaded(&gguf, 0);
        if !crate::gguf::is_complete_file(&gguf_path_for(spec)) || !loaded {
            log::error!("trace xcard: cannot load '{}' from {} on GPU 0", spec.name, gguf);
            return 2;
        }
        // H18: `crate::traced` takes the trace slot of the model's tier.
        let Some(tier) = lineup_tier(&spec.model_id).and_then(|t| crate::trace::slot(&spec.model_id, t)) else { return 2 };
        match crate::traced::xcard(spec, &gguf, 0, tier, mode, path) {
            Ok(r) => {
                for line in r.lines() {
                    log::info!("trace xcard: {}", line);
                }
                0
            }
            Err(e) => {
                log::error!("trace xcard: {}", e);
                1
            }
        }
    }
    #[cfg(not(any(feature = "pom-cuda", feature = "pom-opencl")))]
    {
        let _ = (model_name, mode, path);
        2
    }
}

/// Builds an opening (or attention phase) of an audited response on the leased card `gpu`.
pub fn try_open_trace_on(gpu: usize, model_id: &[u8; 32], job: OpenJob<'_>) -> std::result::Result<Vec<u8>, InferenceError> {
    #[cfg(any(feature = "pom-cuda", feature = "pom-opencl"))]
    {
        // H18 (upstream `open_trace` / `open_attention_phase`): `job.tier` is the response's TIER;
        // the trace engine takes its SLOT. Mapped here, once (see the traced answer entry point).
        let Some(slot) = crate::trace::slot(model_id, job.tier) else {
            log::warn!("Trace: tier {} of model {:.8} has no trace slot — nothing to open", job.tier, hex::encode(model_id));
            return Err(InferenceError::Failed);
        };
        let out = with_traced_engine(gpu, model_id, |spec, gguf| match &job.phase {
            None => crate::traced::open_trace(spec, gguf, gpu, slot, job.trace, &job.seed, job.response_txid, &job.request_hash, job.accepted_daa),
            Some((path, prev)) => {
                crate::traced::open_attention_phase(spec, gguf, gpu, slot, job.trace, &job.seed, job.response_txid, path, prev)
            }
        })?;
        out.map_err(|e| {
            log::warn!("Trace: opening replay failed on GPU {} ({})", gpu, e);
            InferenceError::Failed
        })
    }
    #[cfg(not(any(feature = "pom-cuda", feature = "pom-opencl")))]
    {
        let _ = (gpu, model_id, job);
        Err(InferenceError::Failed)
    }
}

/// Typed serving entry point. Coordination/staging delays are retryable and do not invalidate
/// capability. Callers own the exact card lease; the backend owns the mining pause through return.
pub fn try_load_and_run_inference_on(
    gpu: usize,
    model_id: &[u8; 32],
    prompt: &str,
    max_tokens: usize,
) -> std::result::Result<String, InferenceError> {
    if is_era_retired(model_id) {
        log::debug!("OPoI: model {:.8} is retired at an era gate — not loading it", hex::encode(model_id));
        return Err(InferenceError::Failed);
    }
    if !inference_card_allowed(gpu) {
        log::warn!("OPoI: refusing inference on excluded GPU {}", gpu);
        return Err(InferenceError::Failed);
    }
    // H18 (upstream `run_decision_request`): a decision model has no chat turn and is answered
    // traced only. Refused before any engine runs, so it never counts as an engine failure.
    if crate::models::is_decision_model(model_id) {
        log::warn!("OPoI: model {:.8} is a decision model, answered traced only — untraced request dropped", hex::encode(model_id));
        return Err(InferenceError::Failed);
    }
    if let Err(reason) = validate_inference_request(prompt, max_tokens, DEFAULT_INFERENCE_DEADLINE_MS) {
        log::warn!("OPoI: rejected inference request for GPU {}: {}", gpu, reason);
        return Err(InferenceError::Failed);
    }
    // Untraced engines take the prompt as a C string (chat template), which would truncate it at a
    // NUL byte. Refuse here, before any engine runs, so the request never counts as an engine
    // failure. Network AiRequests past H15 are traced (try_load_and_run_traced_inference_on, which
    // passes the full bytes); this path serves pool chat/probes and pre-H15 requests.
    if prompt.contains('\0') {
        log::warn!("OPoI: untraced inference request for GPU {} has a NUL byte in its prompt — refused (only traced H15 requests can carry one)", gpu);
        return Err(InferenceError::Failed);
    }
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let spec = specs
        .iter()
        .find(|s| &s.model_id == model_id)
        .ok_or(InferenceError::Deferred(DeferredReason::ModelNotRegistered))?;

    // Race guard: never attempt inference (or a card model-swap that uninstalls the walk) for a
    // model whose GGUF is not fully on disk yet. The initial background prefetch may still be
    // downloading/loading it; serving now would uninstall+reload mid-prefetch. Drop the request —
    // the pool re-challenges once the model is ready (loaded_model_ids / ai:cap track readiness).
    if !crate::gguf::is_complete_file(&gguf_path_for(spec)) {
        log::warn!(
            "OPoI: model '{}' not fully staged yet — skipping inference (avoids a load race); will serve once ready.",
            spec.name
        );
        return Err(InferenceError::Deferred(DeferredReason::ModelIncomplete));
    }

    // Share the worker's host-RAM envelope. A worker-owned self-test re-enters its permit;
    // background warmers and live requests defer while a different thread is staging.
    #[cfg(all(feature = "pom-cuda", not(feature = "pom-opencl")))]
    let _host_load = crate::pom_gpu::try_host_load().map_err(InferenceError::Deferred)?;

    #[cfg(feature = "pom-opencl")]
    let _selection = crate::llama_engine_vk::select_gpu(gpu);
    #[cfg(feature = "pom-opencl")]
    let _host_load = crate::pom_opencl::try_host_load().map_err(InferenceError::Deferred)?;

    // Include the drain in frontend pause accounting, not just the generation after it succeeds.
    // Busy admission unwinds this guard immediately without reporting a failed inference.
    let _pause_stats = crate::runtime_stats::begin_gpu_inference_pause(
        if cfg!(any(feature = "pom-cuda", feature = "pom-opencl")) { Some(gpu) } else { None },
    );

    // GPU inference and the possession walk must never overlap on the serving card. Publishing a
    // stopped job is not itself a completion barrier: a worker may already be inside a long kernel.
    // The backend guard raises its per-card pause before draining that transient walk owner, then
    // keeps the bit raised through model load/generation. This also covers the same-model zero-dup
    // fast path, which does not uninstall the walk and was previously left unprotected.
    #[cfg(any(
        all(feature = "pom-cuda", not(feature = "pom-opencl")),
        all(target_os = "macos", feature = "pom-metal"),
    ))]
    let _walk_drain = crate::pom_gpu::pause_and_drain_for_inference(gpu).map_err(InferenceError::Deferred)?;
    #[cfg(feature = "pom-opencl")]
    let _walk_drain = crate::pom_opencl::pause_and_drain_for_inference(gpu).map_err(InferenceError::Deferred)?;

    // Prefer a running llama.cpp llama-server: AMD always (candle has no AMD-GPU backend; Vulkan
    // server), NVIDIA when a CUDA llama-server is bundled/env-pointed (Phase 1 of candle-
    // independence — llama.cpp tracks new GGUF archs faster than candle). The OPoI text is
    // user-facing only (consensus checks the fixed-point `model_fixed` commitment separately), so
    // a non-candle engine is fine. Falls through to the candle engine below when the server isn't
    // available. CPU is considered only afterward when the operator explicitly enabled the
    // deprecated emergency fallback.
    // Highest priority: the IN-PROCESS llama.cpp engine (Phase 2 on CUDA, Phase 3b on Apple
    // Silicon Metal). Ranks above the candle path so any host that bundles the .so/.dylib
    // gets fully candle-independent inference.
    #[cfg(any(
        all(feature = "pom-cuda", not(feature = "pom-opencl")),
        all(target_os = "macos", feature = "pom-metal"),
    ))]
    {
        if !cpu_inference_enabled() {
            let gguf = gguf_path_for(spec).to_string_lossy().into_owned();
            // A healthy exact subprocess already has the requested model resident. Reuse it in
            // the server branch below instead of evicting the mining walk and allocating a second
            // copy in-process. Conversely, stop/reap any live non-matching child before the
            // higher-priority in-process engine allocates: an unhealthy or mismatched server can
            // still own VRAM even though it is not a serveable route.
            #[cfg(all(feature = "pom-cuda", not(feature = "pom-opencl")))]
            let exact_server_ready = crate::llama_vulkan::reuse_exact_or_stop(&gguf, gpu);
            #[cfg(not(all(feature = "pom-cuda", not(feature = "pom-opencl"))))]
            let exact_server_ready = false;
            // If this card doesn't already host the requested model, free ITS walk (per-card — other
            // cards keep mining) so the inference model fits, then load it on this card. When the model
            // is ALREADY resident here (the zero-dup mining tier) this is a no-op: no uninstall, no
            // reload — byte-identical to the pre-router single-card path.
            if !exact_server_ready && !crate::llama_engine::active_for(&gguf, gpu) {
                // `_walk_drain` above already paused this exact card and waited for its current batch.
                // Now it is safe to remove a walk whose pointers may alias the old llama model.
                if !crate::pom_gpu::uninstall_released(gpu as u32) {
                    log::error!(
                        "OPoI: GPU {} walk did not drain; refusing to free/swap llama weights underneath it",
                        gpu
                    );
                    return Err(InferenceError::Deferred(DeferredReason::WalkBusy));
                }
                if !crate::llama_engine::ensure_loaded_on(&gguf, gpu) {
                    log::warn!(
                        "SlmEngine: in-process llama load failed on GPU {} — trying configured llama-server fallback. \
                         Most often this is too little free VRAM for '{}' (another process on the card, or a tier \
                         too large for it): pin a smaller tier with --tier <t0..t8>.",
                        gpu, spec.name
                    );
                }
            }
            if !exact_server_ready && crate::llama_engine::active_for(&gguf, gpu) {
                let t0 = std::time::Instant::now();
                // The serving card's drain guard remains held throughout generation.
                let generated = crate::llama_engine::generate_for(gpu, &gguf, prompt, max_tokens);
                if generated == Err(GenerateError::PromptTooLong) {
                    // The request is larger than this card's context: refuse THIS request only. The
                    // engine is healthy — no failure count, no fallthrough (another engine would
                    // evict the resident model and the walk for a prompt it cannot serve either).
                    log::warn!(
                        "SlmEngine: {}-byte prompt does not fit '{}' on GPU {} — request refused, model stays serveable.",
                        prompt.len(),
                        spec.name,
                        gpu
                    );
                    return Err(InferenceError::Failed);
                }
                if let Ok(text) = generated {
                    let secs = t0.elapsed().as_secs_f64();
                    if secs > 0.0 {
                        record_card_toks(gpu, text.split_whitespace().count() as f64 / secs);
                    }
                    let clean = strip_turn_end(spec.name, strip_think_tags(&text));
                    if !clean.trim().is_empty() {
                        // Record proof only after post-processing. A response consisting solely of a
                        // truncated <think> block is not an answer and must never enable ai:cap.
                        record_serveable_on(model_id, gpu);
                        mark_model_available(model_id, "generation_success");
                        clear_inprocess_failures(model_id, gpu);
                        return Ok(clean);
                    }
                    log::warn!(
                    "SlmEngine: in-process llama output on GPU {} was empty after stripping think tags — trying the next engine.",
                    gpu
                );
                }
                // REVERTED in v0.12.6 — do NOT return early here.
                //
                // v0.12.4 made this path terminal ("upstream parity") to stop a rare cascade that
                // wedged a rig. That fix caused a MUCH worse regression: on every MULTI-GPU rig the
                // cards sat at "preparing" forever with "OPoI: no models ready — mining suspended".
                // A/B on a mixed three-GPU validation rig (2x 3070 + 1x 5080, same config, healthy cards):
                //   v0.12.3 -> all three cards mine (1.31 + 1.31 + 3.26 MH/s), probes PASS on GPU 2
                //   v0.12.5 -> all three stall, self-test FAILS on GPU 1 (a 3070)
                // Failing fast here makes the self-test probe fail, which fires the inference-host
                // FAILOVER onto a small card that cannot hold the 12 GB tier; the model is then
                // withdrawn from ai:cap, loaded_model_ids() goes empty, and EVERY card stalls.
                // Falling through gives the probe the second chance it needs. The cascade this was
                // meant to fix hit once in hours; this broke every multi-GPU rig, so the trade is
                // clear. A safer cascade fix must distinguish the SELF-TEST probe from real OPoI
                // serving instead of making both terminal.
                // Llama-only architectures (H4 lineup) have NO other engine: falling through to the
                // legacy path uninstalls this card's walk, fails to load, and withdraws the model —
                // and a withdrawn model is never challenged again, so the rig stays suspended forever
                // (field report: Windows RTX 3090, Qwen3.6-27B, self-test PASSED, first live request
                // failed once, mining suspended permanently). While the engine is still resident,
                // treat a failed generation as TRANSIENT: keep the model and its proven route, reply
                // failed for this request only, and keep mining. Only after repeated consecutive
                // failures on this card fall through to the previous behavior.
                if llama_only_format(spec) && crate::llama_engine::active_for(&gguf, gpu) {
                    let n = note_inprocess_failure(model_id, gpu);
                    if n < INPROCESS_TRANSIENT_FAILURES {
                        log::warn!(
                            "SlmEngine: in-process llama generate failed on GPU {} ({}/{} consecutive) — \
                             keeping '{}' serveable; this request is answered as failed, mining continues.",
                            gpu,
                            n,
                            INPROCESS_TRANSIENT_FAILURES,
                            spec.name
                        );
                        return Err(InferenceError::Failed);
                    }
                    log::warn!(
                        "SlmEngine: in-process llama generate failed {} times in a row on GPU {} — trying the next engine.",
                        n,
                        gpu
                    );
                } else {
                    log::warn!("SlmEngine: in-process llama generate failed on GPU {} — trying the next engine.", gpu);
                }
            }
        }
    }

    // AMD (pom-opencl) in-process engine: the zero-dup host of the walk's model — its inference
    // costs no extra VRAM. Ranks above the llama-server subprocess.
    #[cfg(feature = "pom-opencl")]
    {
        let gguf = gguf_path_for(spec).to_string_lossy().into_owned();
        if !cpu_inference_enabled() && (crate::pom_opencl::per_card_inference() || !crate::llama_vulkan::reuse_exact_or_stop(&gguf, gpu)) {
            // The lifecycle-locked transition above synchronously stopped/reaped any old server
            // before the higher-priority engine claims dedication. A failed load therefore cannot
            // clear a still-resident subprocess model's reservation.
            if !crate::llama_engine_vk::active_for(&gguf) && crate::llama_engine_vk::available() {
                // A singleton holding another model must be stopped before loading this one. The
                // OpenCL drain above covers every walk while the engine frees/reallocates GPU memory.
                crate::llama_engine_vk::unload();
            }
            let engine_ready =
                crate::llama_engine_vk::active_for(&gguf) || crate::llama_engine_vk::ensure_loaded(&gguf, gpu);
            // The loaded engine must agree with the exact PCI reservation established before
            // allocation. Validate now, before the first generation, so a sidecar/driver mapping
            // mismatch never earns a capability proof.
            let engine_scoped = engine_ready && crate::pom_opencl::dedicate_loaded_engine_card_if_required();
            if engine_ready && !engine_scoped {
                log::error!("SlmEngine: unloading Vulkan engine whose GPU cannot be scoped safely to the selected OpenCL workers");
                crate::llama_engine_vk::unload();
            }
            if engine_scoped {
                let generated = crate::llama_engine_vk::generate_for(&gguf, prompt, max_tokens);
                if generated == Err(GenerateError::PromptTooLong) {
                    log::warn!(
                        "SlmEngine: {}-byte prompt does not fit '{}' on the Vulkan engine — request refused, model stays serveable.",
                        prompt.len(),
                        spec.name
                    );
                    return Err(InferenceError::Failed);
                }
                if let Ok(text) = generated {
                    let clean = strip_turn_end(spec.name, strip_think_tags(&text));
                    if !clean.trim().is_empty() {
                        record_serveable_on(model_id, gpu);
                        mark_model_available(model_id, "llama_vk_generation_success");
                        return Ok(clean);
                    }
                    log::warn!("SlmEngine: in-process llama-vk output was empty after stripping think tags.");
                }
                log::warn!("SlmEngine: in-process llama-vk generate failed — trying the next engine.");
            }
        }
    }

    #[cfg(feature = "pom-opencl")]
    if crate::pom_opencl::per_card_inference() {
        // A singleton server/CPU fallback cannot prove this worker's exact GPU route.
        return Err(InferenceError::Failed);
    }

    #[cfg(any(feature = "pom-opencl", feature = "pom-cuda"))]
    {
        if !cpu_inference_enabled() {
            let gguf = gguf_path_for(spec).to_string_lossy().into_owned();
            if !crate::llama_vulkan::available_for(&gguf, gpu) && crate::llama_vulkan::configured() {
                // CUDA: a failed in-process engine may still own the model buffers (and the walk may
                // alias them). Tear down the drained walk before freeing those buffers and launching
                // the configured subprocess on the exact same logical card.
                #[cfg(all(feature = "pom-cuda", not(feature = "pom-opencl")))]
                {
                    if !crate::pom_gpu::uninstall_released(gpu as u32) {
                        log::error!("OPoI: GPU {} walk remained referenced; refusing llama-server model swap", gpu);
                        return Err(InferenceError::Deferred(DeferredReason::WalkBusy));
                    }
                    crate::llama_engine::unload_for_gpu(gpu);
                }
                #[cfg(feature = "pom-opencl")]
                if crate::llama_engine_vk::active_for(&gguf) {
                    crate::llama_engine_vk::unload();
                }
                // An unset/invalid/zero port asks the OS for a free per-process loopback port.
                // Explicit ports are reserved and refused if another miner already owns them.
                let port = std::env::var("KERYX_LLAMA_PORT").ok().and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
                let _ = crate::llama_vulkan::try_start_on(&gguf, port, gpu);
            }
            if crate::llama_vulkan::available_for(&gguf, gpu) {
                if let Some(text) = crate::llama_vulkan::generate_for(&gguf, gpu, prompt, max_tokens) {
                    let clean = strip_turn_end(spec.name, strip_think_tags(&text));
                    if !clean.trim().is_empty() {
                        #[cfg(all(feature = "pom-opencl", any(unix, windows)))]
                        if !crate::llama_vulkan::vulkan_server_ggml_device()
                            .is_some_and(crate::pom_opencl::resolve_vulkan_server_dedication)
                        {
                            log::error!(
                                "SlmEngine: stopping Vulkan llama-server because its GPU \
                                 cannot be mapped safely to the selected OpenCL workers"
                            );
                            crate::llama_vulkan::stop();
                            crate::pom_opencl::release_provisional_dedication_after_server_stop();
                            return Err(InferenceError::Failed);
                        }
                        if !crate::llama_vulkan::commit_route_success(&gguf, gpu, model_id) {
                            // The response itself is still valid for this request, but its child
                            // exited or was replaced before proof publication. Return the answer
                            // without reopening ai:cap; the durable warmer will earn a live proof.
                            log::warn!(
                                "SlmEngine: llama-server answered, but its exact process was no longer live at route-proof commit"
                            );
                        }
                        return Ok(clean);
                    }
                    log::warn!("SlmEngine: llama-server output was empty after stripping think tags.");
                }
                log::warn!(
                "SlmEngine: llama-server inference returned nothing; trying only explicitly enabled legacy fallbacks."
            );
            }
        }
    }

    // The deprecated candle engines below keep the pre-H14 prompt limit (rotary tables end at 4096
    // tokens). Refusing here keeps their old behavior for long private prompts.
    if prompt.len() > LEGACY_ENGINE_PROMPT_BYTES {
        log::warn!(
            "SlmEngine: {}-byte prompt is above the {}-byte limit of the fallback engines — request refused.",
            prompt.len(),
            LEGACY_ENGINE_PROMPT_BYTES
        );
        return Err(InferenceError::Failed);
    }

    // catch_unwind prevents any internal panic (cudarc, candle, OOM…) from permanently
    // poisoning ENGINE. Without this, one panic bricks inference for the entire session.
    let result = std::panic::catch_unwind(|| -> std::result::Result<Option<String>, InferenceError> {
        let mut guard = match ENGINE.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                log::warn!("SlmEngine: ENGINE mutex was poisoned — recovering and evicting cached model");
                let mut g = poisoned.into_inner();
                *g = None;
                g
            }
        };

        let needs_load = guard.as_ref().map_or(true, |e| &e.model_id != model_id);
        if needs_load {
            if let Some(ref old) = *guard {
                log::info!("SlmEngine: evicting '{}' to load '{}'", old.name, spec.name);
            }
            // Inference has priority over PoW: release the GPU miner's hold on the resident mining
            // weights so this model fits. Mining rebuilds (reloads its model) when it next runs.
            // (pom-cuda only — the OpenCL/AMD PoM miner has its own buffer, no candle-shared VRAM.)
            #[cfg(any(feature = "pom-cuda", all(target_os = "macos", feature = "pom-metal")))]
            if !crate::pom_gpu::uninstall_released(gpu as u32) {
                log::error!("OPoI: GPU {} walk did not drain; legacy inference load deferred", gpu);
                return Err(InferenceError::Deferred(DeferredReason::WalkBusy));
            }
            *guard = None;
            log::info!("SlmEngine: legacy inference device active (CUDA:{})", gpu);
            match load_legacy_engine_on(spec, gpu) {
                Ok(e) => {
                    *guard = Some(e);
                }
                Err(e) => {
                    log::error!("SlmEngine: failed to load '{}': {}", spec.name, e);
                    return Ok(None);
                }
            }
        }

        let engine = guard.as_mut().ok_or(InferenceError::Failed)?;
        Ok(match generate(engine, prompt, max_tokens) {
            Ok(text) if !text.is_empty() => Some(text),
            Ok(_) => {
                log::warn!("SlmEngine '{}': think block cut by max_tokens, skipping response", engine.name);
                None
            }
            Err(e) => {
                log::warn!("SlmEngine '{}' generate error: {}", engine.name, e);
                None
            }
        })
    });

    match result {
        Ok(Ok(Some(output))) => {
            let clean = strip_think_tags(&output);
            if !clean.trim().is_empty() {
                record_serveable_on(model_id, gpu);
                mark_model_available(model_id, "legacy_generation_success");
                Ok(clean)
            } else {
                record_unserveable_on(model_id, gpu);
                if !any_proven_route(model_id) {
                    mark_model_unavailable(model_id, "empty_generation");
                }
                Err(InferenceError::Failed)
            }
        }
        Ok(Err(error)) => Err(error),
        Ok(Ok(None)) => {
            record_unserveable_on(model_id, gpu);
            if !any_proven_route(model_id) {
                mark_model_unavailable(model_id, "all_gpu_inference_routes_failed");
            }
            Err(InferenceError::Failed)
        }
        Err(_) => {
            log::error!("SlmEngine: inference panicked — engine evicted, will retry on next challenge");
            log::error!(
                "SlmEngine: cuBLAS missing? Run: sudo apt-get install -y libcublas-12-2 then restart the miner"
            );
            if let Ok(mut g) = ENGINE.lock() {
                *g = None;
            }
            record_unserveable_on(model_id, gpu);
            if !any_proven_route(model_id) {
                mark_model_unavailable(model_id, "inference_panic");
            }
            Err(InferenceError::Failed)
        }
    }
}

/// PoM C2: make `model_id` the resident engine model without running inference, so the possession
/// walk can share its VRAM weights (one copy serves inference + walk). Returns true if resident.
pub fn ensure_loaded(model_id: &[u8; 32]) -> bool {
    let specs = *SUPPORTED_SPECS.read().unwrap();
    let spec = match specs.iter().find(|s| &s.model_id == model_id) {
        Some(s) => s,
        None => {
            // Not in the ACTIVE lineup — e.g. asked to load a v2 model while the chain is still
            // pre-H (lineup not yet advanced). Was a silent bail; log it so a stuck PoM load is
            // diagnosable instead of looking like a hang.
            log::warn!(
                "SlmEngine: ensure_loaded — model {} not in the active lineup ({} spec(s)); lineup not advanced yet?",
                hex::encode(&model_id[..4]),
                specs.len()
            );
            return false;
        }
    };
    let mut guard = match ENGINE.lock() {
        Ok(g) => g,
        Err(p) => {
            let mut g = p.into_inner();
            *g = None;
            g
        }
    };
    if guard.as_ref().map_or(false, |e| &e.model_id == model_id) {
        return true; // already resident
    }
    *guard = None;
    // Legacy candle sharing is GPU-only. The active H6 lineup is hosted by llama_engine instead;
    // pretending it fell back to CPU made capability and pause accounting incorrect.
    match load_legacy_engine_on(spec, inference_gpu_for_model(model_id)) {
        Ok(e) => {
            *guard = Some(e);
            true
        }
        Err(e) => {
            log::error!("SlmEngine: ensure_loaded '{}' failed: {}", spec.name, e);
            false
        }
    }
}

/// PoM C2: if the resident engine model is `model_id` and a CUDA qwen3-split, return its device and
/// quantized weight tensors (by canonical GGUF name) so the possession walk reads them in place
/// instead of loading a second copy. None ⇒ caller falls back to a standalone `PomGpuMiner::load`.
pub fn pom_shared(model_id: &[u8; 32]) -> Option<(Device, std::collections::HashMap<String, Arc<QTensor>>)> {
    let guard = ENGINE.lock().ok()?;
    let e = guard.as_ref()?;
    if &e.model_id != model_id || !e.device.is_cuda() {
        return None;
    }
    match &e.inner {
        ModelInner::QuantizedQwen3Split(m) => Some((e.device.clone(), m.pom_quant_tensors())),
        ModelInner::QuantizedSplit(m) => Some((e.device.clone(), m.pom_quant_tensors())),
        ModelInner::QuantizedGemma3Split(m) => Some((e.device.clone(), m.pom_quant_tensors())),
        _ => None,
    }
}

#[cfg(test)]
mod cuda_device_set_tests {
    use super::parse_cuda_devices;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn explicit_host_can_be_absent_from_the_live_walk_set() {
        let memory = [(0, 32768), (1, 32768), (2, 32768)].into_iter().collect();
        assert_eq!(super::largest_allowed_gpu(&[2], &memory), Some(2));
        assert_eq!(super::largest_allowed_gpu(&[1, 0], &memory), Some(0));
        assert_eq!(super::largest_allowed_gpu(&[], &memory), Some(0));
        assert_eq!(super::largest_allowed_gpu(&[3], &memory), None);
    }

    #[cfg(feature = "pom-cuda")]
    #[test]
    fn proven_host_stays_eligible_without_a_mining_walk() {
        let model = [0x93; 32];
        super::record_serveable_on(&model, 903);
        assert_eq!(super::eligible_cards(&model), vec![903]);
        super::clear_self_test(&model);
    }

    #[test]
    fn reads_the_processes_own_device_set_from_argv() {
        assert_eq!(parse_cuda_devices(args(&["keryx-miner-supr", "--cuda-device", "0"])), vec![0]);
        assert_eq!(
            parse_cuda_devices(args(&["keryx-miner-supr", "--cuda-device", "1,2,3", "-s", "pool"])),
            vec![1, 2, 3]
        );
        assert_eq!(parse_cuda_devices(args(&["keryx-miner-supr", "--cuda-device=2,0"])), vec![2, 0]);
    }

    #[test]
    fn absent_or_malformed_means_all_devices() {
        // No flag at all: the miner's default is every GPU, so the set is empty (= unrestricted).
        assert!(parse_cuda_devices(args(&["keryx-miner-supr", "-s", "pool"])).is_empty());
        // Flag present but with nothing after it — must not panic or index past the end.
        assert!(parse_cuda_devices(args(&["keryx-miner-supr", "--cuda-device"])).is_empty());
        // Junk entries are dropped rather than poisoning the whole set.
        assert_eq!(parse_cuda_devices(args(&["m", "--cuda-device", "0,x,2"])), vec![0, 2]);
    }
}

#[cfg(test)]
mod withdrawal_tests {
    use super::*;

    #[test]
    fn withdrawn_models_are_hidden_until_they_recover() {
        let model_id = [0xa7u8; 32];
        assert!(!model_is_unavailable(&model_id));

        mark_model_unavailable(&model_id, "test_failure");
        assert!(model_is_unavailable(&model_id));
        assert!(!is_model_ready(&model_id));
        assert!(!loaded_model_ids().contains(&model_id));

        mark_model_available(&model_id, "test_recovery");
        assert!(!model_is_unavailable(&model_id));
    }

    #[test]
    fn withdrawal_is_idempotent_per_model() {
        let model_id = [0xb3u8; 32];
        mark_model_unavailable(&model_id, "first");
        mark_model_unavailable(&model_id, "second");
        assert!(model_is_unavailable(&model_id));

        mark_model_available(&model_id, "recovered");
        mark_model_available(&model_id, "recovered_again");
        assert!(!model_is_unavailable(&model_id));

        let other = [0xc1u8; 32];
        mark_model_unavailable(&model_id, "again");
        assert!(!model_is_unavailable(&other));
    }

    #[test]
    fn amd_engine_eviction_clears_every_cached_route_and_withdraws_model() {
        let model_id = [0xd4u8; 32];
        self_test_state().write().unwrap().insert((model_id, 0), true);
        self_test_state().write().unwrap().insert((model_id, 7), true);
        mark_model_available(&model_id, "test_setup");

        withdraw_model_after_amd_engine_eviction(&model_id);

        assert!(!self_test_state().read().unwrap().keys().any(|(mid, _)| mid == &model_id));
        assert!(model_is_unavailable(&model_id));
        mark_model_available(&model_id, "test_cleanup");
    }

    #[test]
    fn exact_route_invalidation_preserves_other_models_and_cards() {
        let model_a = [0xe1u8; 32];
        let model_b = [0xe2u8; 32];
        {
            let mut state = self_test_state().write().unwrap();
            state.insert((model_a, 0), true);
            state.insert((model_a, 1), true);
            state.insert((model_b, 0), true);
        }

        invalidate_inference_route(&model_a, 0, "test_exact_server_exit");

        let state = self_test_state().read().unwrap();
        assert!(!state.contains_key(&(model_a, 0)));
        assert_eq!(state.get(&(model_a, 1)), Some(&true));
        assert_eq!(state.get(&(model_b, 0)), Some(&true));
        drop(state);

        clear_self_test(&model_a);
        clear_self_test(&model_b);
        mark_model_available(&model_a, "test_cleanup");
        mark_model_available(&model_b, "test_cleanup");
    }
}

#[cfg(test)]
mod inference_admission_tests {
    use super::*;

    #[test]
    fn accepts_bounded_request_and_normalizes_zero_deadline() {
        assert_eq!(validate_inference_request("hello", 128, 0), Ok(DEFAULT_INFERENCE_DEADLINE_MS));
        assert_eq!(
            validate_inference_request(
                &"x".repeat(MAX_INFERENCE_PROMPT_BYTES),
                MAX_INFERENCE_TOKENS,
                MAX_INFERENCE_DEADLINE_MS,
            ),
            Ok(MAX_INFERENCE_DEADLINE_MS)
        );
    }

    #[test]
    fn admits_every_post_h14_private_prompt_size() {
        // Pool field report 2026-10-09: valid private prompts above 4 KiB were refused as "prompt
        // exceeds 4096 bytes". Every size the node accepts (64 KiB payload) and the largest inflated
        // prompt (grpc MAX_DECOMPRESSED_PROMPT_LEN) must pass admission; the card decides the rest.
        for n in [4_097usize, 16 * 1024, keryx_inference::MAX_AI_REQUEST_PRIVATE_PAYLOAD_LEN, 1 << 20] {
            assert!(validate_inference_request(&"x".repeat(n), 512, 0).is_ok(), "{n} bytes refused");
        }
        assert_eq!(MAX_INFERENCE_PROMPT_BYTES, 1 << 20);
        assert!(MAX_INFERENCE_PROMPT_BYTES >= keryx_inference::MAX_AI_REQUEST_PRIVATE_PAYLOAD_LEN);
        // H19: a request payload may be 128 KiB, and a private prompt inflates up to 2 MiB.
        assert!(MAX_INFERENCE_PROMPT_BYTES >= keryx_inference::MAX_AI_REQUEST_PAYLOAD_LEN_H19);
        for n in [keryx_inference::MAX_AI_REQUEST_PAYLOAD_LEN_H19, MAX_PRIVATE_PROMPT_DECODED_BYTES] {
            assert!(validate_private_inference_request(&"x".repeat(n), 512, 0).is_ok(), "{n} bytes refused");
        }
        assert_eq!(LEGACY_ENGINE_PROMPT_BYTES, 4096);
    }

    #[test]
    fn rejects_empty_or_oversized_remote_controls() {
        assert_eq!(validate_inference_request("", 1, 1), Err("prompt is empty"));
        assert!(validate_inference_request(&"x".repeat(MAX_INFERENCE_PROMPT_BYTES + 1), 1, 1,).is_err());
        assert!(validate_inference_request("x", 0, 1).is_err());
        assert!(validate_inference_request("x", MAX_INFERENCE_TOKENS + 1, 1).is_err());
        assert!(validate_inference_request("x", 1, MAX_INFERENCE_DEADLINE_MS + 1).is_err());
    }

    #[test]
    fn private_prompt_admission_allows_bounded_lossy_utf8_not_larger_wire_inputs() {
        let text = "\u{FFFD}".repeat(MAX_PRIVATE_PROMPT_DECODED_BYTES);
        assert_eq!(text.len(), MAX_PRIVATE_PROMPT_UTF8_BYTES);
        assert_eq!(MAX_PRIVATE_PROMPT_DECODED_BYTES, 2 << 20);
        assert!(validate_private_inference_request(&text, 128, 0).is_ok());
        assert!(validate_inference_request(&text, 128, 0).is_err(), "plain text RPC cap unchanged");
        assert!(validate_private_inference_request(&(text + "x"), 128, 0).is_err());
        assert!(validate_private_inference_request("x", MAX_INFERENCE_TOKENS + 1, 0).is_err());
        assert!(validate_private_inference_request("x", 128, MAX_INFERENCE_DEADLINE_MS + 1).is_err());
    }

    #[test]
    fn internal_wait_deadlines_are_always_bounded() {
        assert_eq!(bounded_deadline_ms(0), DEFAULT_INFERENCE_DEADLINE_MS);
        assert_eq!(bounded_deadline_ms(u64::MAX), MAX_INFERENCE_DEADLINE_MS);
    }
}

#[cfg(test)]
mod inference_probe_tests {
    #[test]
    fn concurrent_probe_followers_defer_without_poisoning_capability() {
        use super::*;
        let model = [0xd3; 32];
        let gpu = 901;
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (finish_tx, finish_rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            let owner = s.spawn(move || {
                probe_exact_inference_route_with(&model, gpu, || {
                    started_tx.send(()).unwrap();
                    finish_rx.recv().unwrap();
                    record_serveable_on(&model, gpu);
                    Ok("OK".into())
                })
            });
            started_rx.recv().unwrap();
            for _ in 0..3 {
                assert_eq!(
                    probe_exact_inference_route_with(&model, gpu, || panic!("duplicate probe")),
                    SelfTestOutcome::Deferred(DeferredReason::ProbeBusy)
                );
            }
            assert!(!self_test_attempted(&model));
            assert!(!model_is_unavailable(&model));
            assert!(!inference_gpu_overrides().read().unwrap().contains_key(&model));
            finish_tx.send(()).unwrap();
            assert_eq!(owner.join().unwrap(), SelfTestOutcome::Passed);
        });
        assert!(model_serveable_on(&model, gpu));
        self_test_state().write().unwrap().remove(&(model, gpu));
    }

    #[test]
    fn transient_install_and_walk_delays_do_not_cache_a_failure() {
        use super::*;
        let model = [0x94; 32];
        let gpu = 902;
        for reason in [DeferredReason::InstallBusy, DeferredReason::WalkBusy, DeferredReason::HostLoadBusy] {
            assert_eq!(
                probe_exact_inference_route_with(&model, gpu, || Err(InferenceError::Deferred(reason))),
                SelfTestOutcome::Deferred(reason)
            );
            assert!(!self_test_attempted(&model));
            assert!(!model_is_unavailable(&model));
            assert!(!self_test_failures().read().unwrap().contains_key(&(model, gpu)));
            assert!(!inference_gpu_overrides().read().unwrap().contains_key(&model));
        }
        assert_eq!(
            probe_exact_inference_route_with(&model, gpu, || Err(InferenceError::Failed)),
            SelfTestOutcome::Failed
        );
        assert_eq!(self_test_state().read().unwrap().get(&(model, gpu)), Some(&false));
        assert!(self_test_failures().read().unwrap().contains_key(&(model, gpu)));
        self_test_state().write().unwrap().remove(&(model, gpu));
        self_test_failures().write().unwrap().remove(&(model, gpu));
    }
    use super::{current_probe_passed, select_runtime_status_route};

    #[test]
    fn stale_cached_success_cannot_reopen_a_failed_route() {
        let stale_cached_success = true;
        let current_probe_output: Option<&str> = None;

        assert!(stale_cached_success, "regression setup must represent an old successful probe");
        assert!(!current_probe_passed(current_probe_output));
        assert!(!current_probe_passed(Some("  \n\t")));
        assert!(current_probe_passed(Some("OK")));
    }

    #[test]
    fn aggregate_readiness_selects_a_model_with_an_exact_proven_route() {
        let failed_model = [0x41; 32];
        let ready_model = [0x42; 32];
        let candidates = vec![(failed_model, Vec::new()), (ready_model, vec![1, 3])];

        assert_eq!(
            select_runtime_status_route(failed_model, Vec::new(), &candidates),
            (ready_model, vec![1, 3])
        );
    }

    #[test]
    fn requested_model_keeps_its_own_exact_route_when_still_proven() {
        let requested_model = [0x51; 32];
        let other_model = [0x52; 32];
        let candidates = vec![(other_model, vec![7])];

        assert_eq!(
            select_runtime_status_route(requested_model, vec![2], &candidates),
            (requested_model, vec![2])
        );
    }
}

#[cfg(test)]
mod not_ready_warning_tests {
    use super::not_ready_warning_due;
    use std::time::{Duration, Instant};

    #[test]
    fn warning_is_rate_limited_per_kind_and_reason() {
        let t0 = Instant::now();
        assert!(not_ready_warning_due("k-test", "self-test pending", t0));
        assert!(!not_ready_warning_due("k-test", "self-test pending", t0 + Duration::from_secs(1)));
        assert!(!not_ready_warning_due("k-test", "self-test pending", t0 + Duration::from_secs(59)));
        // A changed reason is printed at once.
        assert!(not_ready_warning_due("k-test", "self-test FAILED", t0 + Duration::from_secs(59)));
        assert!(!not_ready_warning_due("k-test", "self-test FAILED", t0 + Duration::from_secs(100)));
        assert!(not_ready_warning_due("k-test", "self-test FAILED", t0 + Duration::from_secs(120)));
        // Another kind has its own clock.
        assert!(not_ready_warning_due("k-test-2", "self-test FAILED", t0 + Duration::from_secs(120)));
    }

    #[test]
    fn failure_reason_is_reported_and_cleared() {
        let mid = [0xA5u8; 32];
        super::note_self_test_failure(&mid, 7, "H15 traced self-test failed for tier 0: no sequence leaves".into());
        let have = super::self_test_reasons().read().unwrap().get(&(mid, 7)).cloned();
        assert_eq!(have.as_deref(), Some("H15 traced self-test failed for tier 0: no sequence leaves"));
        super::clear_self_test_failure(&mid, 7);
        assert!(super::self_test_reasons().read().unwrap().get(&(mid, 7)).is_none());
        // With nothing staged the reason names the staging state, never "valid model files".
        let r = super::not_ready_reason();
        assert!(!r.is_empty());
    }
}

#[cfg(test)]
mod h18_tests {
    use super::*;

    /// Upstream H18 test (63a4753), verbatim.
    #[test]
    fn inkling_turn_end_is_stripped() {
        assert_eq!(strip_turn_end("inkling-2-mini", "Salut !<|end_message|>".into()), "Salut !");
        assert_eq!(strip_turn_end("inkling-2-mini", "a <|end_message|> b".into()), "a <|end_message|> b");
        assert_eq!(strip_turn_end("gemma-4-26b-a4b", "x<|end_message|>".into()), "x<|end_message|>");
        assert_eq!(strip_turn_end("inkling-2-mini-q6k", "Salut !<|end_message|>".into()), "Salut !");
    }

    #[test]
    fn a_decision_prompt_travels_as_hex() {
        assert_eq!(decision_prompt_text(&[0x00, 0xff, b'K']), "00ff4b");
        // Admission never sees a NUL or invalid UTF-8 from a decision plaintext.
        assert!(validate_private_inference_request(&decision_prompt_text(&[0, 0xff]), 1, 0).is_ok());
    }

    /// Every lineup model has a tier whatever the era, and every H18 / H19 tier a trace slot.
    #[test]
    fn lineup_models_keep_a_tier_and_h18_tiers_a_slot() {
        for (tier, m) in crate::models::H19_LINEUP.iter().enumerate() {
            assert_eq!(lineup_tier(&m.model_id), Some(tier as u8), "{}", m.name);
            assert!(crate::trace::slot(&m.model_id, tier as u8).is_some(), "{}", m.name);
        }
        for (tier, m) in crate::models::H18_LINEUP.iter().enumerate() {
            // A model H19 keeps answers with its H19 tier; one it replaced keeps its H18 tier.
            let kept = crate::models::H19_LINEUP.iter().position(|h| h.model_id == m.model_id);
            assert_eq!(lineup_tier(&m.model_id), Some(kept.unwrap_or(tier) as u8), "{}", m.name);
            assert!(crate::trace::slot(&m.model_id, tier as u8).is_some(), "{}", m.name);
        }
        for m in crate::models::REGISTRY {
            // Qwen3.6-27B left the lineup at the H14 gate and has no tier in any lineup since.
            let retired = m.model_id == crate::models::QWEN3_6_27B.model_id;
            assert_eq!(lineup_tier(&m.model_id).is_none(), retired, "{}", m.name);
        }
    }
}
