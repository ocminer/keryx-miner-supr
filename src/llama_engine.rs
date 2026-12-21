//! In-process llama.cpp engine via a dlopen'd `libkeryx-llama.so` (Phase 2 candle-independence).
//!
//! When the .so sits next to the miner binary (or `KERYX_LLAMA_SO` points at it), it becomes the
//! DEFAULT engine for the primary model on the inference GPU: llama.cpp owns the single resident
//! VRAM copy, the PoM walk gathers straight over its tensor pointers (zero-dup — byte-identity
//! proven by tools/llama_zerodup_spike), and OPoI text generation runs in-process. Absent .so =
//! the legacy candle path remains only for architectures it can actually serve on a GPU.
//!
//! Consensus safety: this module only changes WHO HOSTS the model bytes and WHO GENERATES the
//! user-facing OPoI text. The walk kernel, the host possession index, proofs and `tag_fixed` are
//! untouched; `ensure_installed_inner`'s N-guard cross-checks the gather against the host index.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Arc, Mutex, OnceLock};

// Cross-platform dynamic loader: `libloading` maps to dlopen on unix and LoadLibrary on Windows, so
// the in-process llama.cpp engine works on every platform the miner ships on (previously this module
// used raw libc::dlopen and was stubbed out on Windows — the reason Windows NVIDIA rigs could not
// serve H4/H6 models and fell through to CPU). The library handle is opened ONCE into a process
// global that lives forever; the resolved fn pointers are copied out and stay valid for the run.
use libloading::Library;

type AbiFn = unsafe extern "C" fn() -> c_int;
type LoadFn = unsafe extern "C" fn(*const c_char, c_int, c_int) -> *mut c_void;
type CountFn = unsafe extern "C" fn(*mut c_void) -> usize;
type InfoFn =
    unsafe extern "C" fn(*mut c_void, usize, *mut *const c_char, *mut *mut c_void, *mut usize, *mut c_int) -> bool;
type PromptGuardFn = unsafe extern "C" fn() -> c_int;
type Load2Fn = unsafe extern "C" fn(*const c_char, c_int, *const c_int, c_int, c_int) -> *mut c_void;
type CtxInfoFn = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type NCtxFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type SysPromptFn = unsafe extern "C" fn(*const c_char);

type GenFn = unsafe extern "C" fn(*mut c_void, *const c_char, c_int, *mut c_char, c_int) -> c_int;
type FreeFn = unsafe extern "C" fn(*mut c_void);
// CUDA ordinal owning tensor i's bytes, or -1 (host/unified/unknown). Upstream aa29fd2 — optional
// symbol (absent on older .so builds → the ownership gate below degrades to a no-op).
type TensorDeviceFn = unsafe extern "C" fn(*mut c_void, usize) -> c_int;
type CanonBlobFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> usize;
/// Optional (v0.14.1 engines): reason of the last failed load, "" when none.
type LastErrorFn = unsafe extern "C" fn() -> *const c_char;
// ── H15 block task / canonical trace ABI (libkeryx-llama ABI 3; cherry-picked from upstream v0.5.8) ──
type CtxAcquireFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type TraceConfigureFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type TraceLeafCountFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type TraceReadFn = unsafe extern "C" fn(*mut c_void, *mut u8, usize, *mut u32, usize, *mut u32) -> c_int;
type TraceTokensFn = unsafe extern "C" fn(*mut c_void, *const i32, c_int) -> c_int;
type ReplayFn = unsafe extern "C" fn(*mut c_void, *const i32, c_int, c_int, u32, u32, u32, *mut u8, usize, *mut u8, usize, *mut u32, *mut u32) -> c_int;
type ReplayMultiFn = unsafe extern "C" fn(*mut c_void, *const i32, c_int, c_int, *const u32, *const u32, u32, u32, *mut u8, usize, *mut u32) -> c_int;
// 0.15.3 (ABI 4): traced private answers + sequence leaves — upstream v0.5.8 ABI 9 signatures.
// H18 (ABI 5; upstream ABI 16): full last layer switch (optional), tokenizer, decision-head rows
// and label logits of a traced prompt.
type FullLastFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type TokenizeFn = unsafe extern "C" fn(*mut c_void, *const c_char, c_int, c_int, *mut i32, c_int) -> c_int;
type DecisionRowsFn = unsafe extern "C" fn(*mut c_void, *mut u32, c_int, *mut f32, usize, *mut c_int) -> c_int;
type LastLogitsFn = unsafe extern "C" fn(*mut c_void, *const i32, c_int, *mut f32) -> c_int;
type GenTracedFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *const i32,
    c_int,
    c_int,
    *const c_char,
    c_int,
    *mut c_char,
    c_int,
    *mut i32,
    c_int,
    *mut c_int,
    *mut c_int,
    c_int,
    c_int,
) -> c_int;
/// 0.16.2 `keryx_llama_generate_traced_n`: as [`GenTracedFn`] with explicit byte lengths for the
/// prompt and the rest (both may contain NUL bytes). Optional: older libraries lack it.
type GenTracedNFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    usize,
    *const i32,
    c_int,
    c_int,
    *const c_char,
    usize,
    c_int,
    *mut c_char,
    c_int,
    *mut i32,
    c_int,
    *mut c_int,
    *mut c_int,
    c_int,
    c_int,
) -> c_int;
type SeqConfigureFn = unsafe extern "C" fn(*mut c_void, *const u32, u32, u32, u32, u32, u32) -> c_int;
type SeqRootsFn = unsafe extern "C" fn(*mut c_void, *mut u8, usize, *mut u32) -> c_int;
type SeqReplayFn = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    c_int,
    c_int,
    *const u32,
    *const u64,
    *const u64,
    u32,
    u32,
    *mut u8,
    usize,
    *mut u64,
    *mut u8,
    usize,
    *mut u32,
) -> c_int;
// H19 (upstream first-contact, engine ABI unchanged at upstream 16): one replay for leaf captures,
// sequence spans and leaf ranges. Both symbols are OPTIONAL: an engine without them opens an audit
// piece by piece as before. Signatures verbatim from upstream `llama_engine.rs`.
type ReplayAllFn = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    c_int,
    c_int,
    *const u32,
    *const u32,
    u32,
    u32,
    *mut u8,
    usize,
    *mut u32,
    *const u32,
    *const u64,
    *const u64,
    u32,
    u32,
    *mut u8,
    usize,
    *mut u64,
    *mut u8,
    usize,
    *mut u32,
) -> c_int;

type ReplayAllRangedFn = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    c_int,
    c_int,
    *const u32,
    *const u32,
    u32,
    *const u32,
    *mut u8,
    usize,
    *mut u32,
    *const u32,
    *const u64,
    *const u64,
    u32,
    u32,
    *mut u8,
    usize,
    *mut u64,
    *mut u8,
    usize,
    *mut u32,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    u32,
    *mut u8,
    usize,
    *mut u32,
    usize,
) -> c_int;

/// Context kept for the block task while the PoM v5 context pad is resident (32 task tokens).
const TASK_CONTEXT_TOKENS: c_int = 64;
/// Largest captured leaf the engine hands back.
const CAPTURE_CAP: usize = crate::trace::CAPTURE_CAP;

/// Install a process-lifetime bridge over llama.cpp/ggml's native stderr logger. Older shipped
/// sidecars already export these stable llama API symbols, so the host fix also protects them
/// without requiring an immediate sidecar rebuild.
unsafe fn install_native_log_bridge(lib: &Library) -> bool {
    let get = lib
        .get::<crate::native_llama_log::LogGet>(b"keryx_llama_log_get_v1\0")
        .or_else(|_| lib.get::<crate::native_llama_log::LogGet>(b"llama_log_get\0"))
        .ok()
        .map(|symbol| *symbol);
    let set = lib
        .get::<crate::native_llama_log::LogSet>(b"keryx_llama_log_set_v1\0")
        .or_else(|_| lib.get::<crate::native_llama_log::LogSet>(b"llama_log_set\0"))
        .ok()
        .map(|symbol| *symbol);
    let (Some(get), Some(set)) = (get, set) else {
        return false;
    };
    crate::native_llama_log::install(get, set)
}

// 3 = H15: the trace/replay/context symbols below are REQUIRED (a 2 library cannot mine post-gate).
// 4 = 0.15.3: traced private answers (generate_traced) + sequence leaves (seq_*), verifier-exact
// attention/RoPE kernels (patches 0002-0005). A 3 library cannot answer an H15 private request.
// 5 = H18 (upstream ABI 16, llama.cpp b12835): decision rows / label logits / tokenizer are
// REQUIRED, keryx_llama_set_full_last is optional. A 4 library cannot trace the H18 lineup.
// 6 = H19 (upstream ABI still 16, llama.cpp b13263, patches 0001-0023 + our 0024): the engine of
// the First Contact lineup. Upstream looks the new single-pass replay entry points up softly and
// keeps its number; ours is bumped (engine side, PORT-LLAMA.md) so that a b12835 engine of a
// v0.18.5 package can never load under an H19 miner and answer with H18 trace leaves. The lookups
// of `keryx_llama_replay_all` / `_ranged` stay soft here all the same.
pub(crate) const ABI: c_int = 6;

struct Engine {
    model: *mut c_void,
    count: CountFn,
    info: InfoFn,
    generate: GenFn,
    free: FreeFn,
    /// Optional: absent on older `libkeryx-llama.so` builds (looked up soft, gate no-ops if None).
    tensor_device: Option<TensorDeviceFn>,
    /// Optional (patch 0007): device base + length of the model's canonical weight stream.
    canonical_blob: Option<CanonBlobFn>,
    gguf: String,
    /// Context the model was loaded with (tokens) — bounds the prompt an unguarded library can take.
    n_ctx: c_int,
    /// Largest restored context that fitted with compute-buffer headroom.
    ctx_fit: c_int,
    /// `keryx_llama_prompt_guard() == 1`: the library chunks the prompt by n_batch and refuses (-2)
    /// one that does not fit the context. Older libraries feed the whole prompt as ONE batch and
    /// llama.cpp GGML_ASSERTs `n_tokens <= n_batch` — aborting the whole miner on one request.
    prompt_guard: bool,
    // ── H15 block task / canonical trace ──
    ctx_acquire: CtxAcquireFn,
    trace_configure: TraceConfigureFn,
    trace_leaf_count: TraceLeafCountFn,
    trace_read: TraceReadFn,
    trace_tokens: TraceTokensFn,
    replay: ReplayFn,
    replay_multi: ReplayMultiFn,
    generate_traced: GenTracedFn,
    /// Length-aware traced generation (NUL-safe prompts); `None` on pre-0.16.2 libraries.
    generate_traced_n: Option<GenTracedNFn>,
    seq_configure: SeqConfigureFn,
    seq_roots: SeqRootsFn,
    seq_replay: SeqReplayFn,
    replay_all: Option<ReplayAllFn>,
    replay_all_ranged: Option<ReplayAllRangedFn>,
    /// Sequence leaves per traced response, 0 until armed, and the layout they were armed with.
    seq_leaves: usize,
    seq_layout: [u8; 32],
    trace_last_error: Option<LastErrorFn>,
    // ── H18: decision models and the full-last-layer switch ──
    decision_rows: DecisionRowsFn,
    last_logits: LastLogitsFn,
    tokenize: TokenizeFn,
    /// Optional: `None` when the library lacks `keryx_llama_set_full_last`.
    full_last: Option<FullLastFn>,
    /// Context currently allocated, in tokens (0: none).
    ctx_now: c_int,
    /// The current context is the load-size one.
    ctx_full: bool,
    /// Leaves per traced position, 0 until the trace is armed.
    trace_leaves: usize,
    /// BLAKE3 of the armed trace manifest.
    trace_manifest: [u8; 32],
}
// The wrapper serializes generation internally; tensor info is read-only after load.
unsafe impl Send for Engine {}

/// One per-GPU engine slot. Its own `Mutex` serializes generation ON THAT CARD while letting a
/// DIFFERENT card's slot run concurrently (the whole point of the multi-GPU inference pool): the
/// caller clones the `Arc<EngineSlot>` out of `POOL` (a brief lock), releases `POOL`, then locks
/// only this slot for the duration of the generate. `Engine: Send` ⇒ `Mutex<Option<Engine>>: Sync`
/// ⇒ `Arc<EngineSlot>: Send + Sync`, so a slot can be handed to `spawn_blocking`.
struct EngineSlot {
    inner: Mutex<Option<Engine>>,
}

/// The per-GPU engine pool. `POOL[gpu]` (a slot Arc) hosts at most one llama.cpp model on CUDA
/// ordinal `gpu`. Each GPU is an independent slot so concurrent inference runs on different cards
/// and a model swap / free on one card never touches another card's resident tensors (the zero-dup
/// PoM walk gathers over those — see `ensure_loaded_on`'s safety note). Replaces the former single
/// `Mutex<Option<Engine>>` singleton; the legacy `ensure_loaded/generate/tensors/…` calls are thin
/// shims over this map so existing call sites and the walk sharing keep compiling.
fn pool() -> &'static Mutex<HashMap<usize, Arc<EngineSlot>>> {
    static P: OnceLock<Mutex<HashMap<usize, Arc<EngineSlot>>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Get (or create) the slot for `gpu`. Only the map lock is held here — never a slot's `inner`
/// lock — so this never blocks on an in-flight generation.
fn slot_for(gpu: usize) -> Arc<EngineSlot> {
    let mut g = match pool().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    g.entry(gpu).or_insert_with(|| Arc::new(EngineSlot { inner: Mutex::new(None) })).clone()
}

/// Snapshot of the currently-populated GPU ordinals (a slot may exist but be empty; only ordinals
/// whose slot holds a live engine are returned).
fn loaded_gpus() -> Vec<usize> {
    let slots: Vec<(usize, Arc<EngineSlot>)> = match pool().lock() {
        Ok(g) => g.iter().map(|(k, v)| (*k, v.clone())).collect(),
        Err(_) => return Vec::new(),
    };
    slots.into_iter().filter(|(_, s)| s.inner.lock().map(|g| g.is_some()).unwrap_or(false)).map(|(k, _)| k).collect()
}

/// Actually dlopen the .so, resolve symbols, load the model for (gguf, gpu). Returns the Engine or
/// None (caller falls back). Factored out of `ensure_loaded_on` so the load happens while the
/// target slot's lock is held (per-card serialization) without duplicating the FFI plumbing.
/// `--force-model` is honored VERBATIM: no VRAM pre-check, the load is attempted regardless of
/// what the card reports (set once from main when the flag is present). The env escape
/// KERYX_LLAMA_VRAM_CHECK=0 has the same effect for diagnosis.
static FORCE_LOAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_vram_check_bypass(on: bool) {
    FORCE_LOAD.store(on, std::sync::atomic::Ordering::Relaxed);
}
fn vram_check_bypassed() -> bool {
    FORCE_LOAD.load(std::sync::atomic::Ordering::Relaxed)
}

fn load_engine(gguf: &str, gpu: usize) -> Option<Engine> {
    let lib = engine_lib()?;
    unsafe {
        let (Some(abi), Some(load), Some(count), Some(info), Some(gen), Some(free)) = (
            sym::<AbiFn>(lib, b"keryx_llama_abi\0"),
            sym::<LoadFn>(lib, b"keryx_llama_load\0"),
            sym::<CountFn>(lib, b"keryx_llama_tensor_count\0"),
            sym::<InfoFn>(lib, b"keryx_llama_tensor_info\0"),
            sym::<GenFn>(lib, b"keryx_llama_generate\0"),
            sym::<FreeFn>(lib, b"keryx_llama_free\0"),
        ) else {
            log::warn!("llama engine: shared library is missing required symbols — inference engine unavailable.");
            return None;
        };
        let got = abi();
        if got != ABI {
            log::warn!("llama engine: shared library ABI {} != expected {} — inference engine unavailable.", got, ABI);
            return None;
        }
        // H15: canonical trace + replay + context control are mandatory post-gate (the block task).
        let (Some(ctx_acquire), Some(trace_configure), Some(trace_leaf_count), Some(trace_read), Some(trace_tokens), Some(replay), Some(replay_multi)) = (
            sym::<CtxAcquireFn>(lib, b"keryx_llama_context_acquire\0"),
            sym::<TraceConfigureFn>(lib, b"keryx_llama_trace_configure\0"),
            sym::<TraceLeafCountFn>(lib, b"keryx_llama_trace_leaf_count\0"),
            sym::<TraceReadFn>(lib, b"keryx_llama_trace_read\0"),
            sym::<TraceTokensFn>(lib, b"keryx_llama_trace_tokens\0"),
            sym::<ReplayFn>(lib, b"keryx_llama_replay\0"),
            sym::<ReplayMultiFn>(lib, b"keryx_llama_replay_multi\0"),
        ) else {
            log::warn!("llama engine: shared library is missing the H15 trace/replay/context symbols — inference engine unavailable.");
            return None;
        };
        let (Some(generate_traced), Some(seq_configure), Some(seq_roots), Some(seq_replay)) = (
            sym::<GenTracedFn>(lib, b"keryx_llama_generate_traced\0"),
            sym::<SeqConfigureFn>(lib, b"keryx_llama_seq_configure\0"),
            sym::<SeqRootsFn>(lib, b"keryx_llama_seq_roots\0"),
            sym::<SeqReplayFn>(lib, b"keryx_llama_seq_replay\0"),
        ) else {
            log::warn!("llama engine: shared library is missing the 0.15.3 traced-answer symbols — inference engine unavailable.");
            return None;
        };
        let (Some(decision_rows), Some(last_logits), Some(tokenize)) = (
            sym::<DecisionRowsFn>(lib, b"keryx_llama_decision_rows\0"),
            sym::<LastLogitsFn>(lib, b"keryx_llama_last_logits\0"),
            sym::<TokenizeFn>(lib, b"keryx_llama_tokenize\0"),
        ) else {
            log::warn!("llama engine: shared library is missing the H18 decision/tokenizer symbols — inference engine unavailable.");
            return None;
        };
        let full_last = sym::<FullLastFn>(lib, b"keryx_llama_set_full_last\0");
        let trace_last_error = sym::<LastErrorFn>(lib, b"keryx_llama_last_error\0");
        // Optional (0.16.2): length-aware traced generation; older builds refuse NUL-byte prompts.
        let generate_traced_n = sym::<GenTracedNFn>(lib, b"keryx_llama_generate_traced_n\0");
        // Optional (upstream aa29fd2): older builds lack it — the ownership gate then no-ops.
        let tensor_device = sym::<TensorDeviceFn>(lib, b"keryx_llama_tensor_device\0");
        let canonical_blob = sym::<CanonBlobFn>(lib, b"keryx_llama_canonical_blob\0");
        // --force-model: NO safety check at all — the operator's contract is "load it verbatim,
        // regardless of what the card says". The pre-check below exists to protect AUTO
        // selection from the poisonous failed-load path; a forced rig opts out of that
        // protection knowingly (set from main when --force-model is present).
        // VRAM PRE-CHECK: never ASK llama to load a model that cannot fit this card's free VRAM.
        // A failed multi-GiB load is not harmless: ggml's per-device CUDA pool teardown on the
        // failure path races the next engine load/generate on the same card, and that survivor
        // dies with a sticky illegal memory access at its first sync (reproduced: the lineup's
        // Gemma-4-12B forced onto an 8 GB card fails its 9.3 GiB weight alloc twice, then the
        // Qwen engine that DOES fit aborts in its own self-test — the field "fresh-rig staging
        // crash" / CUBLAS_STATUS_NOT_INITIALIZED restart loop). Skipping up front produces the
        // exact outcome the failed load produced (model unavailable on this card, self-test
        // fails cleanly, tier withdrawn) minus the crash trigger — and is instant instead of an
        // ~9 GiB doomed allocation. The margin covers the minimum (1024-token) context + compute
        // buffers. KERYX_LLAMA_VRAM_CHECK=0 disables (diagnostic only).
        #[cfg(all(feature = "pom-cuda", not(feature = "pom-opencl")))]
        if !vram_check_bypassed() && std::env::var("KERYX_LLAMA_VRAM_CHECK").ok().as_deref() != Some("0") {
            if let Ok(md) = std::fs::metadata(gguf) {
                // Margin guards WEIGHT-level allocation failures only (the reproduced poison
                // class: 9.3 GiB weights forced onto an 8 GB card). Context-size failures are
                // handled by llama's own benign 4096->1024 retry below, so a borderline fit
                // (12B model on a 10 GB card, ~200-400 MB slack) must be ATTEMPTED, not
                // refused — a 1200 MiB margin here broke exactly that working config.
                let need_mib = md.len() / (1024 * 1024) + 128;
                if let Some((_, free_mib, total_mib)) =
                    crate::pom_gpu::query_all_gpus_free_vram().into_iter().find(|(o, _, _)| *o as usize == gpu)
                {
                    if free_mib < need_mib {
                        log::warn!(
                            "llama engine: '{}' needs ~{} MiB on GPU {} but only {} of {} MiB are free — \
                             not attempting the load (a failed multi-GiB load can poison the card for the \
                             next engine load; this model is simply unavailable on this card).",
                            gguf,
                            need_mib,
                            gpu,
                            free_mib,
                            total_mib
                        );
                        return None;
                    }
                }
            }
        }
        let cg = CString::new(gguf).ok()?;
        log::info!("llama engine: loading {} on GPU {} (in-process, zero-dup)…", gguf, gpu);
        // Capped to the largest traceable context (upstream v0.5.8 7adb54c): a larger override would
        // build a context no trace shape accepts.
        let max_ctx = keryx_verifiable_inference::shape::MAX_TRACE_POSITIONS.min(c_int::MAX as u32) as c_int;
        let configured_ctx: Option<c_int> =
            std::env::var("KERYX_LLAMA_CTX").ok().and_then(|s| s.parse::<c_int>().ok()).map(|c| c.clamp(1, max_ctx));
        let mut n_ctx: c_int = configured_ctx.unwrap_or(4096);
        // Context ladder (upstream v0.5.6 d5ccad3, adapted for zero-dup): newer libraries load the
        // weights once and try the model's context cap down to its floor with an 8-bit KV cache +
        // flash attention, keeping a context only if `walk_reserve_mib` VRAM stays free for the PoM
        // walk's own buffers. Mining always wins over context size.
        let load2 = if configured_ctx.is_none() { sym::<Load2Fn>(lib, b"keryx_llama_load2\0") } else { None };
        let n_ctx_fn = sym::<NCtxFn>(lib, b"keryx_llama_n_ctx\0");
        let mut model: *mut c_void = std::ptr::null_mut();
        if let Some(load2) = load2 {
            // H19 (upstream 7cab9bd): the context floor of the model's H19 tier once that gate is
            // scheduled (`models::ctx_window`).
            let (floor, cap) = crate::models::spec_for_gguf(gguf)
                .map(crate::models::ctx_window)
                .map_or((4096, 4096), |(f, c)| (f as c_int, c as c_int));
            let ladder = crate::models::context_ladder(cap, floor);
            let reserve: c_int = std::env::var("KERYX_LLAMA_WALK_RESERVE_MB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(crate::models::DEFAULT_WALK_RESERVE_MIB);
            model = load2(cg.as_ptr(), gpu as c_int, ladder.as_ptr(), ladder.len() as c_int, reserve);
            if !model.is_null() {
                n_ctx = n_ctx_fn.map(|f| f(model)).filter(|&n| n > 0).unwrap_or(*ladder.last().unwrap());
                if n_ctx < floor {
                    log::warn!("llama engine: context {} tokens on GPU {} is below the {}-token floor clients assume", n_ctx, gpu, floor);
                }
            } else {
                // The ladder ends at the floor; one last plain 4096-token try below.
                log::warn!("llama engine: no context between {} and {} tokens fit on GPU {} — trying 4096.", cap, floor, gpu);
                n_ctx = 4096;
            }
        }
        if model.is_null() {
            model = load(cg.as_ptr(), gpu as c_int, n_ctx);
        }
        if model.is_null() && configured_ctx.is_none() && n_ctx > 1024 {
            // Context-alloc retry (upstream Keryx-Labs/keryx-miner 9e6dc8d4, adapted): a card too
            // tight for the default 4096-token context can still host the model with a smaller one.
            // Retry once at 1024 before giving up (skipped when the user pinned KERYX_LLAMA_CTX).
            log::warn!("llama engine: {}-token context did not fit on GPU {} — retrying with 1024 tokens.", n_ctx, gpu);
            model = load(cg.as_ptr(), gpu as c_int, 1024);
            n_ctx = 1024;
        }
        if model.is_null() {
            // v0.14.1 engines explain the refusal (e.g. the compute-capability gate: a Volta card on
            // the modern line, which would otherwise have aborted the miner on the first kernel).
            let why = sym::<LastErrorFn>(lib, b"keryx_llama_last_error\0")
                .map(|f| CStr::from_ptr(f()).to_string_lossy().into_owned())
                .filter(|m| !m.is_empty());
            match why {
                Some(m) => log::error!("llama engine: model load refused on GPU {}: {}", gpu, m),
                None => log::warn!("llama engine: model load failed on GPU {} (VRAM? arch? driver?) — OPoI inference unavailable on this card.", gpu),
            }
            return None;
        }
        if let (Some(set_sys), Ok(sys)) =
            (sym::<SysPromptFn>(lib, b"keryx_llama_set_system_prompt\0"), CString::new(crate::models::SYSTEM_PROMPT_NEXT))
        {
            set_sys(sys.as_ptr());
        }
        let context_info = sym::<CtxInfoFn>(lib, b"keryx_llama_context_info\0")
            .map(|f| CStr::from_ptr(f(model)).to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("n_ctx={}", n_ctx));
        log::info!(
            "llama engine: ✓ active on GPU {} — llama.cpp hosts the model + serves OPoI inference in-process ({}).",
            gpu,
            context_info
        );
        let prompt_guard = sym::<PromptGuardFn>(lib, b"keryx_llama_prompt_guard\0").map_or(false, |f| f() == 1);
        if !prompt_guard {
            log::info!(
                "llama engine: library has no prompt guard — prompts are capped at {} bytes on GPU {} so an \
                 oversized request cannot abort the miner (update libkeryx-llama.so to lift the cap).",
                unguarded_prompt_cap(n_ctx),
                gpu
            );
        }
        Some(Engine {
            model,
            count,
            info,
            generate: gen,
            free,
            tensor_device,
            canonical_blob,
            gguf: gguf.to_string(),
            n_ctx,
            ctx_fit: n_ctx,
            prompt_guard,
            ctx_acquire,
            trace_configure,
            trace_leaf_count,
            trace_read,
            trace_tokens,
            replay,
            replay_multi,
            trace_last_error,
            ctx_now: n_ctx,
            ctx_full: true,
            trace_leaves: 0,
            trace_manifest: [0u8; 32],
            generate_traced,
            generate_traced_n,
            seq_configure,
            seq_roots,
            seq_replay,
            replay_all: sym::<ReplayAllFn>(lib, b"keryx_llama_replay_all\0"),
            replay_all_ranged: sym::<ReplayAllRangedFn>(lib, b"keryx_llama_replay_all_ranged\0"),
            seq_leaves: 0,
            seq_layout: [0u8; 32],
            decision_rows,
            last_logits,
            tokenize,
            full_last,
        })
    }
}


/// The stock `libkeryx-llama.so` bakes in AVX/AVX2/FMA/F16C/BMI2 with no runtime dispatch
/// (ggml's INS_ENB defaults under GGML_NATIVE=OFF) — on a pre-AVX CPU (mining-rig Celeron/
/// Pentium, pre-Sandy-Bridge Xeon) the first ggml CPU op dies with SIGILL before any of the
/// fallback guards below can engage. Gate on the exact feature set the build bakes in.
#[cfg(target_arch = "x86_64")]
fn cpu_has_baked_simd() -> bool {
    is_x86_feature_detected!("avx")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("bmi2")
}
#[cfg(not(target_arch = "x86_64"))]
fn cpu_has_baked_simd() -> bool {
    true
}

/// `KERYX_LLAMA_SO=<path>` wins; else the platform-native shared library next to our own
/// executable (`libkeryx-llama.dylib` on macOS, `libkeryx-llama.so` elsewhere). CPUs without
/// the baked-in SIMD set (and `KERYX_LLAMA_FORCE_NOAVX=1` for testing) get the `-noavx`
/// baseline build instead; absent that file the engine stays off rather than SIGILL.
fn so_path() -> Option<std::path::PathBuf> {
    let simd_ok = cpu_has_baked_simd();
    if let Ok(p) = std::env::var("KERYX_LLAMA_SO") {
        let pb = std::path::PathBuf::from(p);
        if pb.exists() {
            if !simd_ok && !pb.to_string_lossy().contains("noavx") {
                log::warn!(
                    "llama engine: this CPU lacks AVX2/FMA/F16C — if KERYX_LLAMA_SO is an AVX build the process will crash with SIGILL. Honoring the explicit override anyway."
                );
            }
            return Some(pb);
        }
        log::warn!("llama engine: KERYX_LLAMA_SO points at a missing file — ignoring.");
    }
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let want_noavx = !simd_ok || std::env::var("KERYX_LLAMA_FORCE_NOAVX").map_or(false, |v| v == "1");
    if want_noavx {
        #[cfg(target_os = "windows")]
        let p = dir.join("keryx-llama-noavx.dll");
        #[cfg(not(target_os = "windows"))]
        let p = dir.join("libkeryx-llama-noavx.so");
        if p.exists() {
            log::info!(
                "llama engine: CPU lacks the AVX2/FMA/F16C/BMI2 set (or KERYX_LLAMA_FORCE_NOAVX) — \
                 selected the baseline no-AVX/no-BMI2 build: {}",
                p.display()
            );
            return Some(p);
        }
        log::warn!(
            "llama engine: this CPU lacks the AVX2/FMA/F16C/BMI2 set baked into libkeryx-llama.so and no {} exists in {} — NOT loading it (would SIGILL). FIX: copy libkeryx-llama-noavx.so from the release tarball into that exact directory (every release since 0.7.2 ships it next to the binary — partial/binary-only upgrades lose it), or set KERYX_LLAMA_SO=<absolute path to the -noavx .so>. No in-process GPU inference route is available meanwhile.",
            p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default(), dir.display()
        );
        return None;
    }
    // macOS ships a .dylib (Mach-O). Every other unix (Linux/BSD) ships a .so (ELF). Probe the
    // native name first, and on macOS also fall back to .so — some HiveOS-adjacent tooling may
    // repackage the Linux .so alongside the macOS binary during cross-arch testing.
    #[cfg(target_os = "macos")]
    let candidates: [&str; 2] = ["libkeryx-llama.dylib", "libkeryx-llama.so"];
    #[cfg(target_os = "windows")]
    let candidates: [&str; 1] = ["keryx-llama.dll"];
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    let candidates: [&str; 1] = ["libkeryx-llama.so"];
    for name in candidates {
        let p = dir.join(name);
        if p.exists() {
            log::info!(
                "llama engine: CPU has the AVX2/FMA/F16C/BMI2 set — selected the standard build: {}",
                p.display()
            );
            return Some(p);
        }
    }
    None
}

/// Open the llama.cpp shared library ONCE for the process and keep it resident forever. `libloading`
/// picks the right OS primitive (dlopen / LoadLibrary), so this works on Linux, macOS AND Windows.
/// The handle is never dropped (never dlclose/FreeLibrary'd), so fn pointers copied out via `sym`
/// stay valid for the whole run — matching the old leak-the-dlopen-handle behavior.
/// Preload the CUDA runtime libs that ship in the `lib/` folder NEXT TO `libkeryx-llama.so`, by
/// ABSOLUTE PATH into the GLOBAL symbol namespace, BEFORE the engine itself is dlopen'd.
///
/// Why this exists: the prebuilt `libkeryx-llama.so` has a DT_NEEDED on `libcudart.so.12`,
/// `libcublas.so.12`, etc. but carries NO rpath — so the dynamic loader finds those bundled libs
/// only when `LD_LIBRARY_PATH` happens to include the `lib/` dir. A user who runs the binary
/// directly (no wrapper exporting that variable) gets `libcudart.so.12: cannot open shared object
/// file`, the engine load fails, OPoI reports "no models ready", and the miner SUSPENDS ALL MINING
/// — zero shares found, zero accepted. Requiring the user to set an env var is not acceptable.
///
/// dlopen'ing each dep by absolute path with RTLD_GLOBAL publishes its soname into the process's
/// global namespace; the subsequent `Library::new(libkeryx-llama.so)` then satisfies its NEEDED
/// entries from those already-resident libs WITHOUT any filesystem search — no rpath, no env var.
/// Best-effort: a system-wide CUDA install (no bundled `lib/`) resolves the deps the normal way, so
/// a missing folder or file is skipped silently. Handles are leaked (never dlclose'd) so the
/// symbols stay live for the whole run.
#[cfg(target_os = "linux")]
fn preload_bundled_cuda_deps(so: &std::path::Path) {
    use libloading::os::unix::{Library as UnixLibrary, RTLD_GLOBAL, RTLD_NOW};
    let Some(lib_dir) = so.parent().map(|d| d.join("lib")) else {
        return;
    };
    if !lib_dir.is_dir() {
        return; // no bundled libs (e.g. a system-wide CUDA install) — nothing to preload
    }
    // Dependency order matters: load each lib AFTER everything it itself NEEDs, so its own
    // DT_NEEDED entries resolve against the already-global earlier ones. cudart is the leaf;
    // cublas needs cublasLt + cudart; curand needs cudart.
    const DEPS: [&str; 4] = ["libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12", "libcurand.so.10"];
    for name in DEPS {
        let p = lib_dir.join(name);
        if !p.exists() {
            continue;
        }
        // SAFETY: loading a trusted, self-shipped CUDA runtime lib by absolute path; none of its
        // init code runs Rust. RTLD_GLOBAL publishes its soname so the engine's NEEDED resolves here.
        match unsafe { UnixLibrary::open(Some(&p), RTLD_NOW | RTLD_GLOBAL) } {
            Ok(l) => {
                std::mem::forget(l); // keep resident for the whole process (never dlclose)
                log::debug!("llama engine: preloaded bundled {}", p.display());
            }
            Err(e) => {
                // Non-fatal: if this dep was truly required the engine load below surfaces the error.
                log::debug!("llama engine: could not preload {} ({e}) — continuing.", p.display());
            }
        }
    }
}
#[cfg(not(target_os = "linux"))]
fn preload_bundled_cuda_deps(_so: &std::path::Path) {}

fn engine_lib() -> Option<&'static Library> {
    static LIB: OnceLock<Library> = OnceLock::new();
    if let Some(lib) = LIB.get() {
        return Some(lib);
    }
    let so = so_path()?;
    // Make the bundled CUDA runtime (lib/ next to the .so) resolvable WITHOUT LD_LIBRARY_PATH.
    preload_bundled_cuda_deps(&so);
    // Do not cache a failed dlopen. Startup can probe before an automatic CUDA-runtime install has
    // completed; caching `None` made the newly installed dependency unusable until process restart.
    let loaded = match unsafe { Library::new(&so) } {
        Ok(l) => l,
        Err(e) => {
            log::warn!(
                "llama engine: failed to load {}: {} — will retry when inference is requested.",
                so.display(),
                e
            );
            return None;
        }
    };
    // Do this immediately after dlopen and before llama_backend_init/model load. If a foreign
    // sidecar lacks the stable logging API, never invoke it while an alternate screen is active;
    // the silent llama-server GPU fallback remains available instead.
    if !unsafe { install_native_log_bridge(&loaded) } && crate::tui_active() {
        log::warn!(
            "llama engine: sidecar cannot coordinate native logging with the interactive dashboard — \
             skipping the in-process route; use --no-tui for this legacy sidecar."
        );
        return None;
    }
    if LIB.set(loaded).is_ok() {
        log::info!("llama engine: loaded {} (in-process llama.cpp engine).", so.display());
    }
    LIB.get()
}

/// Resolve a nul-terminated symbol name to a fn pointer. `T` must be an `extern "C"` fn-pointer type.
/// The returned pointer is valid for the process lifetime because `lib` is the never-unloaded global
/// from `engine_lib()`.
unsafe fn sym<T: Copy>(lib: &'static Library, name: &[u8]) -> Option<T> {
    lib.get::<T>(name).ok().map(|s| *s)
}

/// Load the .so + the model for `gpu` (idempotent, blocking — a model load takes seconds) WITHOUT
/// evicting any OTHER GPU's engine. Returns whether the engine is active for `gguf` on `gpu`. Safe
/// to call from multiple threads and concurrently for different GPUs.
///
/// Per-GPU slot safety: because each GPU has its OWN slot, this can ONLY ever free-and-reload the
/// engine that lives on `gpu` itself (a same-card model swap — the caller reaches here from
/// `ensure_installed_inner` with THIS card's walk already uninstalled). A different card's resident
/// tensors are unreachable from here, so the former "different GPU must not steal the engine"
/// device-use-after-free hazard (upstream Keryx-Labs/keryx-miner@278098b) is now structurally
/// impossible rather than guarded by an early-return.
pub fn ensure_loaded_on(gguf: &str, gpu: usize) -> bool {
    let slot = slot_for(gpu);
    let mut g = match slot.inner.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if let Some(e) = g.as_ref() {
        if e.gguf == gguf {
            return true; // already resident on this card (gpu matches by construction)
        }
        // Same-card model swap: free this card's old model before loading the new one.
        if let Some(e) = g.take() {
            unsafe { (e.free)(e.model) };
        }
    }
    match load_engine(gguf, gpu) {
        Some(e) => {
            *g = Some(e);
            true
        }
        None => false,
    }
}

/// Legacy shim: load `gguf` on `gpu`. Identical to `ensure_loaded_on` (kept so the walk-sharing
/// call sites in `pom_gpu` and the startup warmers in `main` compile unchanged).
pub fn ensure_loaded(gguf: &str, gpu: usize) -> bool {
    ensure_loaded_on(gguf, gpu)
}

/// Engine active for exactly this (gguf, gpu)?
pub fn active_for(gguf: &str, gpu: usize) -> bool {
    let slot = slot_for(gpu);
    let g = match slot.inner.lock() {
        Ok(g) => g,
        Err(_) => return false,
    };
    g.as_ref().map_or(false, |e| e.gguf == gguf)
}

/// Any GPU currently hosting a llama engine?
pub fn available() -> bool {
    !loaded_gpus().is_empty()
}

/// Is a llama engine resident on this specific card?
pub fn available_on(gpu: usize) -> bool {
    let slot = slot_for(gpu);
    slot.inner.lock().map(|g| g.is_some()).unwrap_or(false)
}

/// Free the resident model and disable the engine (available() -> false). Used when llama's
/// resident layout for this model is NOT byte-compatible with the canonical possession index
/// (e.g. llama repacks Gemma's tied embeddings) — the walk must gather the canonical GGUF bytes,
/// so we free llama's VRAM and let the caller fall back to candle for BOTH walk and inference.
pub fn unload() {
    let slots: Vec<Arc<EngineSlot>> = match pool().lock() {
        Ok(g) => g.values().cloned().collect(),
        Err(p) => p.into_inner().values().cloned().collect(),
    };
    for slot in slots {
        let mut g = match slot.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(e) = g.take() {
            unsafe { (e.free)(e.model) };
        }
    }
}

/// Free the resident model and disable the engine only for the given GPU. Used both for stale-GPU
/// recovery after a transient fault on that specific device and for the per-card inference model
/// swap — a GPU that does NOT host the engine must not be able to free another card's resident
/// model. Per-GPU slots make this scope-exact by construction. (upstream Keryx-Labs/keryx-miner@278098b)
pub fn unload_for_gpu(gpu: usize) {
    let slot = slot_for(gpu);
    let mut g = match slot.inner.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if let Some(e) = g.take() {
        unsafe { (e.free)(e.model) };
    }
}

/// Drops `gpu`'s engine handle WITHOUT calling llama's free.
///
/// Only for a device whose CUDA context is already poisoned (sticky ILLEGAL_ADDRESS). Freeing
/// through llama there runs `llama_context`'s destructor into `cudaFreeHost`/`ggml_backend_buffer_free`
/// on the dead context; ggml treats a CUDA error in teardown as unrecoverable and calls `ggml_abort`,
/// which kills the WHOLE PROCESS — on a 6-card rig that takes down five healthy cards because one
/// card faulted, then HiveOS restarts the miner, and the cycle repeats every few minutes. The engine
/// allocation is unreachable anyway until the context is destroyed, so leaking it is strictly better
/// than aborting. Returns whether a handle was actually abandoned.
pub fn abandon_for_gpu(gpu: usize) -> bool {
    let slot = slot_for(gpu);
    let mut g = match slot.inner.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    // `Engine` has no Drop impl — the free is always explicit — so simply dropping it frees nothing.
    g.take().is_some()
}

/// Resident tensors of the engine on `gpu` in CANONICAL (name-sorted) order:
/// (name, data_ptr, nbytes, is_device). The zero-dup PoM walk on `gpu` gathers over these.
pub fn tensors_for(gpu: usize) -> Option<Vec<(String, u64, usize, bool)>> {
    let slot = slot_for(gpu);
    let g = slot.inner.lock().ok()?;
    let e = g.as_ref()?;
    let n = unsafe { (e.count)(e.model) };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut name: *const c_char = std::ptr::null();
        let mut data: *mut c_void = std::ptr::null_mut();
        let mut nbytes: usize = 0;
        let mut is_dev: c_int = 0;
        let ok = unsafe { (e.info)(e.model, i, &mut name, &mut data, &mut nbytes, &mut is_dev) };
        if !ok || name.is_null() || data.is_null() {
            return None;
        }
        let nm = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
        out.push((nm, data as u64, nbytes, is_dev != 0));
    }
    Some(out)
}

/// Device base and byte length of the canonical weight stream of the engine on `gpu`, when its
/// weights were placed in the PoM walk's canonical layout (KERYX_CANONICAL_WEIGHTS=1, patch 0007).
pub fn canonical_blob_for(gpu: usize) -> Option<(u64, u64)> {
    let slot = slot_for(gpu);
    let g = slot.inner.lock().ok()?;
    let e = g.as_ref()?;
    let f = e.canonical_blob?;
    let mut base: *mut c_void = std::ptr::null_mut();
    let n = unsafe { f(e.model, &mut base) };
    (n > 0 && !base.is_null()).then_some((base as u64, n as u64))
}

/// Legacy shim: tensors of the single/first resident engine (used only where exactly one card
/// hosts a model). Prefer `tensors_for(gpu)`.
pub fn tensors() -> Option<Vec<(String, u64, usize, bool)>> {
    let gpu = loaded_gpus().into_iter().next()?;
    tensors_for(gpu)
}

/// First resident tensor of the engine on `expected_gpu` whose bytes do NOT live on that device,
/// as (name, owning ordinal). `None` = all device tensors are on `expected_gpu` (or the .so lacks
/// `keryx_llama_tensor_device`, or no engine is loaded — the gate then does nothing).
///
/// Upstream aa29fd2: the possession walk on `expected_gpu` gathers straight over these pointers;
/// launching the kernel on a device that does not own them dereferences unmapped memory, which
/// raises a sticky CUDA_ERROR_ILLEGAL_ADDRESS and poisons that card's whole primary context —
/// inference included. Adapted to our per-GPU slot pool (upstream reads the singleton engine).
pub fn foreign_device_tensor(expected_gpu: usize) -> Option<(String, i32)> {
    let slot = slot_for(expected_gpu);
    let g = slot.inner.lock().ok()?;
    let e = g.as_ref()?;
    let tensor_device = e.tensor_device?;
    let n = unsafe { (e.count)(e.model) };
    for i in 0..n {
        let mut name: *const c_char = std::ptr::null();
        let mut data: *mut c_void = std::ptr::null_mut();
        let mut nbytes: usize = 0;
        let mut is_dev: c_int = 0;
        let ok = unsafe { (e.info)(e.model, i, &mut name, &mut data, &mut nbytes, &mut is_dev) };
        if !ok || name.is_null() || data.is_null() || is_dev == 0 {
            continue;
        }
        let owner = unsafe { tensor_device(e.model, i) };
        if owner >= 0 && owner as usize != expected_gpu {
            let nm = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
            return Some((nm, owner));
        }
    }
    None
}

use crate::slm::GenerateError;

/// Generate OPoI text on `gpu`'s engine. Serialized per-card (one generation per card at a time);
/// different cards run concurrently. None on any failure (caller falls back).
pub fn generate_on(gpu: usize, prompt: &str, max_tokens: usize) -> Option<String> {
    let slot = slot_for(gpu);
    let mut g = match slot.inner.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    let e = g.as_mut()?;
    // H15: a post-gate grind may have shrunk this context to the block-task size; inference needs
    // the full one (this also releases the device's PoM v5 pad).
    if let Err(err) = ensure_full_context(e, gpu, 0) {
        log::warn!("llama engine: cannot restore the inference context on GPU {}: {}", gpu, err);
        return None;
    }
    generate_locked(e, prompt, max_tokens).ok()
}

/// Generate only when the exact requested GGUF is still resident on this GPU. The identity check
/// and FFI call share one slot-lock epoch, closing the active_for/available/generate TOCTOU where a
/// concurrent self-test could swap models between those calls.
pub fn generate_for(gpu: usize, gguf: &str, prompt: &str, max_tokens: usize) -> Result<String, GenerateError> {
    let slot = slot_for(gpu);
    let mut g = match slot.inner.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    let e = g.as_mut().ok_or(GenerateError::Failed)?;
    if e.gguf != gguf {
        log::warn!("llama engine: refusing generation on GPU {}: requested model is not resident", gpu);
        return Err(GenerateError::Failed);
    }
    if let Err(err) = ensure_full_context(e, gpu, 0) {
        log::warn!("llama engine: cannot restore the inference context on GPU {}: {}", gpu, err);
        return Err(GenerateError::Failed);
    }
    generate_locked(e, prompt, max_tokens)
}

/// Bytes the chat template may add around the user prompt (BOS, role markers, an implicit system
/// line). Every byte-level BPE / byte-fallback tokenizer emits at most one token per byte of the
/// formatted text, so `prompt + margin <= n_batch` bytes guarantees `tokens <= n_batch`.
const PROMPT_TEMPLATE_MARGIN_BYTES: usize = 512;

/// Largest prompt (bytes) an UNGUARDED library can take without tripping llama.cpp's
/// `GGML_ASSERT(n_tokens_all <= n_batch)` (n_batch = min(n_ctx, 2048) in b10015): that assert
/// aborts the whole process — every card — on a single oversized request.
fn unguarded_prompt_cap(n_ctx: c_int) -> usize {
    crate::llama_engine_prompt_cap(n_ctx)
}

fn generate_locked(e: &Engine, prompt: &str, max_tokens: usize) -> Result<String, GenerateError> {
    if prompt.len() > crate::slm::MAX_INFERENCE_PROMPT_BYTES {
        return Err(GenerateError::PromptTooLong);
    }
    if prompt.is_empty() || max_tokens == 0 || max_tokens > crate::slm::MAX_INFERENCE_TOKENS {
        return Err(GenerateError::Failed);
    }
    if !e.prompt_guard && prompt.len() > unguarded_prompt_cap(e.n_ctx) {
        log::warn!(
            "llama engine: refusing a {}-byte prompt — this libkeryx-llama.so has no prompt guard and a prompt \
             over {} bytes could exceed llama.cpp's batch and abort the miner",
            prompt.len(),
            unguarded_prompt_cap(e.n_ctx)
        );
        return Err(GenerateError::PromptTooLong);
    }
    // Untraced generation goes through llama.cpp's C-string chat template, which would truncate at
    // a NUL byte. Network AiRequests past H15 are always traced (generate_traced: NUL-safe), so an
    // untraced NUL prompt (pool chat/probe, pre-H15) is refused rather than answered truncated.
    let cp = CString::new(prompt).map_err(|_| {
        log::warn!("llama engine: untraced prompt contains a NUL byte — refused (only traced H15 requests can carry one)");
        GenerateError::Failed
    })?;
    let max_tokens = c_int::try_from(max_tokens).map_err(|_| GenerateError::Failed)?;
    let mut buf = vec![0u8; 64 * 1024];
    let n =
        unsafe { (e.generate)(e.model, cp.as_ptr(), max_tokens, buf.as_mut_ptr() as *mut c_char, buf.len() as c_int) };
    if n <= 0 {
        // -1: request rejected by the engine (prompt/limits/tokenize); 0: the model produced no
        // text (first decode failed, end-of-turn as first token, or a stop marker at offset 0).
        log::warn!(
            "llama engine: generate returned {} ({}) — prompt {} bytes, max_tokens {}, context {} tokens",
            n,
            match n {
                -2 => "prompt does not fit the model context — refused",
                -3 => "prompt decode failed",
                n if n < 0 => "request rejected by the engine",
                _ => "no text produced",
            },
            prompt.len(),
            max_tokens,
            e.n_ctx
        );
        return Err(if n == -2 { GenerateError::PromptTooLong } else { GenerateError::Failed });
    }
    buf.truncate(n as usize);
    Ok(utf8_complete_prefix(buf))
}

/// Generation stops at a token budget, and a multi-byte UTF-8 character can be split across the
/// last token boundary. Rejecting the whole answer for that (the old `String::from_utf8(..).ok()`)
/// turned a valid reply into "generate failed". Keep the longest valid prefix instead; any invalid
/// byte inside the text (never expected) is replaced, not fatal.
fn utf8_complete_prefix(buf: Vec<u8>) -> String {
    match String::from_utf8(buf) {
        Ok(s) => s,
        Err(e) => {
            // `error_len() == None` means the input simply ended inside a multi-byte sequence:
            // drop that incomplete tail. Anything else is a genuinely invalid byte: replace it.
            let incomplete_tail = e.utf8_error().error_len().is_none();
            let valid = e.utf8_error().valid_up_to();
            let mut bytes = e.into_bytes();
            if incomplete_tail {
                bytes.truncate(valid);
            }
            String::from_utf8_lossy(&bytes).into_owned()
        }
    }
}

#[cfg(test)]
mod prompt_guard_tests {
    use super::{unguarded_prompt_cap, PROMPT_TEMPLATE_MARGIN_BYTES};
    #[test]
    fn unguarded_cap_stays_inside_llama_batch() {
        // b10015: n_batch = min(n_ctx, 2048); a prompt of `cap` bytes + template stays below it.
        assert_eq!(unguarded_prompt_cap(4096), 2048 - PROMPT_TEMPLATE_MARGIN_BYTES);
        assert_eq!(unguarded_prompt_cap(1024), 1024 - PROMPT_TEMPLATE_MARGIN_BYTES);
        assert_eq!(unguarded_prompt_cap(65536), 2048 - PROMPT_TEMPLATE_MARGIN_BYTES);
        assert_eq!(unguarded_prompt_cap(256), 0);
        assert_eq!(unguarded_prompt_cap(-1), 0);
    }
}

#[cfg(test)]
mod utf8_tests {
    use super::utf8_complete_prefix;
    #[test]
    fn keeps_complete_text() {
        assert_eq!(utf8_complete_prefix("héllo — ok".as_bytes().to_vec()), "héllo — ok");
    }
    #[test]
    fn trims_split_multibyte_tail() {
        let mut b = "answer —".as_bytes().to_vec();
        b.pop(); // cut the 3-byte em dash in the middle
        assert_eq!(utf8_complete_prefix(b), "answer ");
    }
    #[test]
    fn replaces_inner_garbage() {
        let b = vec![b'a', 0xFF, b'b'];
        assert_eq!(utf8_complete_prefix(b), "a\u{FFFD}b");
    }
}

/// Legacy shim: generate on the single/first resident engine. Prefer `generate_on(gpu, …)`.
pub fn generate(prompt: &str, max_tokens: usize) -> Option<String> {
    let gpu = loaded_gpus().into_iter().next()?;
    generate_on(gpu, prompt, max_tokens)
}

// ═══════════════════════════════════════════════════════════════════════════════════════════════
// H15 block task / canonical trace — cherry-picked from upstream v0.5.8 llama_engine.rs onto supr's
// per-GPU engine slots. Only what the block task needs: arm the trace, trace a raw token prompt,
// read its leaves, replay captured leaves for an opening, and swap the context size so a small
// block-task context can sit next to the PoM v5 pad while the full context is restored for pool
// inference. (The self-responder's `generate_traced` and the KERYX_TRACE_DIR debug dump are NOT
// ported — the pool serves inference.)
// ═══════════════════════════════════════════════════════════════════════════════════════════════

fn engine_error(e: &Engine, fallback: &str) -> String {
    e.trace_last_error
        .map(|f| unsafe { CStr::from_ptr(f()) }.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

/// Brings back the load-size context (after a block-task context). Falls back to the model's
/// context floor when the full size no longer fits next to the pad.
fn ensure_full_context(e: &mut Engine, gpu: usize, need: usize) -> Result<(), String> {
    if e.ctx_full && e.ctx_now > 0 && e.ctx_now as usize >= need {
        return Ok(());
    }
    // The PoM v5 pad sits in the space the full KV cache needs — give it back first.
    #[cfg(feature = "pom-cuda")]
    crate::pom_gpu::release_pad(gpu as u32);
    let floor = crate::models::spec_for_gguf(&e.gguf).map_or(e.n_ctx, |m| (crate::models::ctx_window(m).0 as c_int).min(e.n_ctx));
    let minimum = floor.max(need.min(c_int::MAX as usize) as c_int).min(e.n_ctx);
    let start = if minimum > e.ctx_fit { e.n_ctx } else { e.ctx_fit.max(minimum) };
    let mut got = -1;
    let mut fitted = None;
    for n in crate::models::context_ladder(start, minimum) {
        got = unsafe { (e.ctx_acquire)(e.model, n) };
        if got < 0 {
            continue;
        }
        #[cfg(all(feature = "pom-cuda", not(feature = "pom-opencl")))]
        let free = crate::pom_gpu::query_device_free_vram_mib(gpu);
        #[cfg(not(all(feature = "pom-cuda", not(feature = "pom-opencl"))))]
        let free: Option<u64> = None;
        if n == minimum || free.is_none_or(|mib| mib >= 1024) {
            break;
        }
        fitted.get_or_insert(n);
    }
    if got < 0 {
        if let Some(n) = fitted {
            got = unsafe { (e.ctx_acquire)(e.model, n) };
        }
    }
    e.ctx_now = got.max(0);
    e.ctx_full = got >= 0;
    if got < 0 {
        return Err(engine_error(e, "context allocation failed"));
    }
    if got < e.n_ctx && got < e.ctx_fit {
        log::warn!("llama engine: {}-token context too large for GPU {} — using {} tokens", e.n_ctx, gpu, got);
    }
    e.ctx_fit = got;
    if (got as usize) < need {
        return Err(format!("llama engine: {}-token context cannot hold {} positions on GPU {}", got, need, gpu));
    }
    log::info!("llama engine: {}-token context restored on GPU {}", got, gpu);
    Ok(())
}

/// A context covering `n_pos` positions: the block-task one when it is enough, else the full one.
fn ensure_context_for(e: &mut Engine, gpu: usize, n_pos: usize) -> Result<(), String> {
    if e.ctx_now > 0 && e.ctx_now as usize >= n_pos {
        return Ok(());
    }
    if n_pos <= TASK_CONTEXT_TOKENS as usize {
        let got = unsafe { (e.ctx_acquire)(e.model, TASK_CONTEXT_TOKENS) };
        e.ctx_now = got.max(0);
        e.ctx_full = false;
        if got >= 0 && got as usize >= n_pos {
            return Ok(());
        }
    }
    ensure_full_context(e, gpu, n_pos)
}

/// Shrinks the engine context of `gpu` to the block-task size (frees the big KV cache so the PoM
/// v5 pad fits); a no-op when it already is.
pub fn use_task_context(gpu: usize) {
    let slot = slot_for(gpu);
    let Ok(mut g) = slot.inner.lock() else { return };
    let Some(e) = g.as_mut() else { return };
    if !e.ctx_full && e.ctx_now > 0 {
        return;
    }
    let got = unsafe { (e.ctx_acquire)(e.model, TASK_CONTEXT_TOKENS) };
    e.ctx_now = got.max(0);
    e.ctx_full = false;
    if got < 0 {
        log::warn!("llama engine: {}", engine_error(e, "block-task context allocation failed"));
    } else {
        log::info!("llama engine: {}-token mining context on GPU {}", got, gpu);
    }
}

/// Restores the full inference context on `gpu` if a block-task context is active.
pub fn use_full_context(gpu: usize) -> Result<(), String> {
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| "engine slot poisoned".to_string())?;
    let e = g.as_mut().ok_or_else(|| "no engine on this GPU".to_string())?;
    ensure_full_context(e, gpu, 0)
}

/// Arms the canonical trace on the engine hosting `gguf` on `gpu`; returns the leaves per position.
pub fn trace_configure(gguf: &str, gpu: usize, manifest: &[u8]) -> Result<usize, String> {
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| "engine slot poisoned".to_string())?;
    let e = g.as_mut().filter(|e| e.gguf == gguf).ok_or_else(|| "no engine hosts this model".to_string())?;
    // max_pos = 0 sizes the pinned leaf buffer from the CURRENT context: arm with the full one
    // resident, never with the 64-token block-task context a previous grind may have left.
    ensure_full_context(e, gpu, 0)?;
    let rc = unsafe { (e.trace_configure)(e.model, manifest.as_ptr() as *const c_void, manifest.len(), 0) };
    if rc != 0 {
        return Err(engine_error(e, &format!("trace configuration failed ({rc})")));
    }
    let nl = unsafe { (e.trace_leaf_count)(e.model) };
    if nl <= 0 {
        return Err("trace configured without leaves".to_string());
    }
    e.trace_leaves = nl as usize;
    e.trace_manifest = *blake3::hash(manifest).as_bytes();
    Ok(e.trace_leaves)
}

/// Whether the engine hosting `gguf` on `gpu` traces under exactly `manifest`.
pub fn traced_with(gguf: &str, gpu: usize, manifest: &[u8]) -> bool {
    let h = *blake3::hash(manifest).as_bytes();
    slot_for(gpu).inner.lock().map_or(false, |g| g.as_ref().is_some_and(|e| e.gguf == gguf && e.trace_leaves > 0 && e.trace_manifest == h))
}

/// A traced evaluation of raw tokens: the ubatch size and leaves of every position.
pub struct TracedTokens {
    pub ubatch: Vec<u32>,
    pub leaves: Vec<[u8; 32]>,
}

/// Traces `tokens` fed as a prompt with nothing generated (the block task).
pub fn trace_tokens(gguf: &str, gpu: usize, tokens: &[i32]) -> Result<TracedTokens, String> {
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| "engine slot poisoned".to_string())?;
    let e = g.as_mut().filter(|e| e.gguf == gguf && e.trace_leaves > 0).ok_or_else(|| "no traced engine hosts this model".to_string())?;
    ensure_context_for(e, gpu, tokens.len())?;
    let e = &*e;
    let rc = unsafe { (e.trace_tokens)(e.model, tokens.as_ptr(), tokens.len() as c_int) };
    if rc != 0 {
        return Err(engine_error(e, &format!("traced evaluation failed ({rc})")));
    }
    let mut n_pos: u32 = 0;
    let mut leaves = vec![[0u8; 32]; tokens.len() * e.trace_leaves];
    let mut ubatch = vec![0u32; tokens.len()];
    let rc = unsafe { (e.trace_read)(e.model, leaves.as_mut_ptr() as *mut u8, leaves.len() * 32, ubatch.as_mut_ptr(), ubatch.len(), &mut n_pos) };
    if rc != 0 || n_pos as usize != tokens.len() {
        return Err(format!("trace read failed ({rc}), {n_pos} positions traced for {} fed", tokens.len()));
    }
    Ok(TracedTokens { ubatch, leaves })
}

/// Replays a traced token sequence up to `pos` and returns the bytes of leaves `leaf_x` and `leaf_y`.
pub fn replay(gguf: &str, gpu: usize, tokens: &[i32], n_prompt: u32, pos: u32, leaf_x: u32, leaf_y: u32) -> Result<(Vec<u8>, Vec<u8>), String> {
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| "engine slot poisoned".to_string())?;
    let e = g.as_mut().filter(|e| e.gguf == gguf && e.trace_leaves > 0).ok_or_else(|| "no traced engine hosts this model".to_string())?;
    // 0.15.3: always the load-size context, like the traced run (n_batch, hence the ubatch
    // boundaries the trace commits, follow the context size). Upstream v0.5.8.
    ensure_full_context(e, gpu, 0)?;
    let e = &*e;
    let mut x = vec![0u8; CAPTURE_CAP];
    let mut y = vec![0u8; CAPTURE_CAP];
    let (mut x_len, mut y_len): (u32, u32) = (0, 0);
    let rc = unsafe {
        (e.replay)(e.model, tokens.as_ptr(), tokens.len() as c_int, n_prompt as c_int, pos, leaf_x, leaf_y, x.as_mut_ptr(), x.len(), y.as_mut_ptr(), y.len(), &mut x_len, &mut y_len)
    };
    if rc != 0 {
        return Err(engine_error(e, &format!("replay failed ({rc})")));
    }
    x.truncate(x_len as usize);
    y.truncate(y_len as usize);
    Ok((x, y))
}

/// Most captures one replay takes.
/// Mirror of the shim's cap (lives in `trace` so engine-less builds can test the draw against it).
pub use crate::trace::REPLAY_MAX_CAPTURES;
pub use crate::trace::{SeqCapture, SeqLayer};

/// Why a traced generation failed (upstream v0.5.8 `GenError`).
#[derive(Debug)]
pub enum GenError {
    /// No traced engine hosts the model on this GPU.
    Unavailable,
    /// The prompt does not fit the context (detail from the engine).
    PromptTooLong(String),
    /// The chat-template head does not tokenize to the tier's prefix offset.
    PromptHead(String),
    Failed(String),
}

/// The request-bound prefix of a traced prompt: its token ids, the token count of the prompt
/// head they follow, and the rest of the prompt after them.
pub struct PromptPrefix<'a> {
    pub tokens: &'a [i32],
    pub head_tokens: u32,
    pub rest: &'a str,
}

/// A traced generation: the text, every fed token, the prompt length, the traced positions with
/// their ubatch sizes and leaves, and the sequence leaf hashes when armed.
pub struct TracedGeneration {
    pub text: String,
    pub tokens: Vec<i32>,
    pub n_prompt: u32,
    pub n_pos: u32,
    pub ubatch: Vec<u32>,
    pub leaves: Vec<[u8; 32]>,
    pub seq: Option<Vec<[u8; 32]>>,
}

/// Traced generation (upstream v0.5.8): the prompt is padded to `min_prompt` positions and the
/// answer to `answer bytes / answer_bytes_per_position` generated positions (0 = no answer
/// padding). With `prefix`, `prompt` is the template head alone. Requires an armed trace.
pub fn generate_traced(
    gguf: &str,
    gpu: usize,
    prompt: &str,
    prefix: Option<PromptPrefix<'_>>,
    max_tokens: usize,
    min_prompt: u32,
    answer_bytes_per_position: u32,
) -> Result<TracedGeneration, GenError> {
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| GenError::Unavailable)?;
    let e = g.as_mut().filter(|e| e.gguf == gguf && e.trace_leaves > 0).ok_or(GenError::Unavailable)?;
    ensure_full_context(e, gpu, 0).map_err(GenError::Failed)?;
    let e = &*e;
    // The exact prompt bytes (NULs included) through the length-aware entry point when the library
    // has it; a pre-0.16.2 library refuses a NUL-byte prompt (never stripped: see prompt_ffi).
    let args = crate::prompt_ffi::TracedPromptArgs::new(prompt, prefix.as_ref().map_or("", |p| p.rest), e.generate_traced_n.is_some())
        .map_err(GenError::Failed)?;
    let ((prompt_ptr, prompt_len), (rest_ptr, rest_len)) = (args.prompt(), args.rest());
    let (prefix_ptr, n_prefix, head_tokens) = match &prefix {
        Some(p) => (p.tokens.as_ptr(), p.tokens.len() as c_int, p.head_tokens.min(c_int::MAX as u32) as c_int),
        None => (std::ptr::null(), 0, 0),
    };
    let mut buf = vec![0u8; 64 * 1024];
    let n_ctx = if e.ctx_now > 0 { e.ctx_now } else { e.n_ctx };
    let mut tokens = vec![0i32; n_ctx.max(1) as usize];
    let (mut n_prompt, mut n_fed): (c_int, c_int) = (0, 0);
    let (max_tokens, min_prompt, per_position) = (
        max_tokens.min(c_int::MAX as usize) as c_int,
        min_prompt.min(c_int::MAX as u32) as c_int,
        answer_bytes_per_position.min(c_int::MAX as u32) as c_int,
    );
    let n = unsafe {
        match e.generate_traced_n {
            Some(generate_n) => generate_n(
                e.model,
                prompt_ptr,
                prompt_len,
                prefix_ptr,
                n_prefix,
                head_tokens,
                rest_ptr,
                rest_len,
                max_tokens,
                buf.as_mut_ptr() as *mut c_char,
                buf.len() as c_int,
                tokens.as_mut_ptr(),
                tokens.len() as c_int,
                &mut n_prompt,
                &mut n_fed,
                min_prompt,
                per_position,
            ),
            None => (e.generate_traced)(
                e.model,
                prompt_ptr,
                prefix_ptr,
                n_prefix,
                head_tokens,
                rest_ptr,
                max_tokens,
                buf.as_mut_ptr() as *mut c_char,
                buf.len() as c_int,
                tokens.as_mut_ptr(),
                tokens.len() as c_int,
                &mut n_prompt,
                &mut n_fed,
                min_prompt,
                per_position,
            ),
        }
    };
    if n < 0 {
        let detail = engine_error(e, "");
        return Err(match n {
            -2 => GenError::PromptTooLong(detail),
            -8 => GenError::PromptHead(detail),
            _ => GenError::Failed(format!("rc {n}: {detail}")),
        });
    }
    buf.truncate(n as usize);
    // The answer bytes are committed through their token ids (answer::encode); a lossy repair
    // would desynchronise text and ids, so a non-UTF-8 answer is a failed generation.
    let text = String::from_utf8(buf).map_err(|_| GenError::Failed("generated text is not UTF-8".to_string()))?;
    tokens.truncate(n_fed.max(0) as usize);
    let mut n_pos: u32 = 0;
    let mut leaves = vec![[0u8; 32]; tokens.len() * e.trace_leaves];
    let mut ubatch = vec![0u32; tokens.len()];
    let rc = unsafe {
        (e.trace_read)(e.model, leaves.as_mut_ptr() as *mut u8, leaves.len() * 32, ubatch.as_mut_ptr(), ubatch.len(), &mut n_pos)
    };
    if rc != 0 {
        return Err(GenError::Failed(format!("trace read failed ({rc}), {n_pos} positions traced for {} fed", tokens.len())));
    }
    leaves.truncate(n_pos as usize * e.trace_leaves);
    ubatch.truncate(n_pos as usize);
    let seq = if e.seq_leaves > 0 { Some(read_seq_roots(e).map_err(GenError::Failed)?) } else { None };
    Ok(TracedGeneration { text, tokens, n_prompt: n_prompt.max(0) as u32, n_pos, ubatch, leaves, seq })
}

/// Token ids of `text` on the engine hosting `gguf` on `gpu`, special tokens parsed when
/// `special`.
pub fn tokenize(gguf: &str, gpu: usize, text: &str, special: bool) -> Result<Vec<i32>, String> {
    let slot = slot_for(gpu);
    let g = slot.inner.lock().map_err(|_| "engine slot poisoned".to_string())?;
    let e = g.as_ref().filter(|e| e.gguf == gguf).ok_or_else(|| "no engine hosts this model".to_string())?;
    let len = c_int::try_from(text.len()).map_err(|_| "text too long".to_string())?;
    let mut out = vec![0i32; text.len() + 16];
    let n = unsafe { (e.tokenize)(e.model, text.as_ptr() as *const c_char, len, special as c_int, out.as_mut_ptr(), out.len() as c_int) };
    if n < 0 {
        return Err(engine_error(e, &format!("tokenization failed ({n})")));
    }
    out.truncate(n as usize);
    Ok(out)
}

/// A traced decision prompt: its trace and the head rows of its marker positions and last position.
#[derive(Debug, Clone, Default)]
pub struct TracedDecision {
    pub ubatch: Vec<u32>,
    pub leaves: Vec<[u8; 32]>,
    pub seq: Option<Vec<[u8; 32]>>,
    /// Marker positions, then the last position.
    pub positions: Vec<u32>,
    pub rows: Vec<Vec<f32>>,
}

/// Traces `tokens` as the prompt of a decision model and reads its head rows.
pub fn trace_decision(gguf: &str, gpu: usize, tokens: &[i32]) -> Result<TracedDecision, GenError> {
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| GenError::Unavailable)?;
    let e = g.as_mut().filter(|e| e.gguf == gguf && e.trace_leaves > 0).ok_or(GenError::Unavailable)?;
    let (ubatch, leaves, seq) = trace_prompt(e, gpu, tokens)?;
    let mut n: c_int = 0;
    let rc = unsafe { (e.decision_rows)(e.model, std::ptr::null_mut(), 0, std::ptr::null_mut(), 0, &mut n) };
    if rc == -1 || n <= 0 {
        return Err(GenError::Failed(engine_error(e, "no decision rows")));
    }
    let mut positions = vec![0u32; n as usize];
    let mut flat = vec![0f32; n as usize * 1024];
    let width = unsafe { (e.decision_rows)(e.model, positions.as_mut_ptr(), n, flat.as_mut_ptr(), flat.len(), &mut n) };
    if width <= 0 || n as usize != positions.len() || n as usize * width as usize > flat.len() {
        return Err(GenError::Failed(engine_error(e, &format!("decision rows unavailable ({width})"))));
    }
    let rows = flat.chunks_exact(width as usize).take(n as usize).map(<[f32]>::to_vec).collect();
    Ok(TracedDecision { ubatch, leaves, seq, positions, rows })
}

/// A traced label-decision prompt: its trace and the logits of the label tokens at its last position.
#[derive(Debug, Clone, Default)]
pub struct TracedLabels {
    pub ubatch: Vec<u32>,
    pub leaves: Vec<[u8; 32]>,
    pub seq: Option<Vec<[u8; 32]>>,
    pub logits: Vec<f32>,
}

/// Traced evaluation of the prompt `tokens` and the logits of `labels` at its last position.
pub fn trace_labels(gguf: &str, gpu: usize, tokens: &[i32], labels: &[u32]) -> Result<TracedLabels, GenError> {
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| GenError::Unavailable)?;
    let e = g.as_mut().filter(|e| e.gguf == gguf && e.trace_leaves > 0).ok_or(GenError::Unavailable)?;
    let (ubatch, leaves, seq) = trace_prompt(e, gpu, tokens)?;
    let ids: Vec<i32> = labels.iter().map(|&l| l as i32).collect();
    let mut logits = vec![0f32; ids.len()];
    let rc = unsafe { (e.last_logits)(e.model, ids.as_ptr(), ids.len() as c_int, logits.as_mut_ptr()) };
    if rc != 0 {
        return Err(GenError::Failed(engine_error(e, &format!("label logits unavailable ({rc})"))));
    }
    Ok(TracedLabels { ubatch, leaves, seq, logits })
}

/// Traced evaluation of a prompt with nothing generated: its batching, leaves and sequence roots.
#[allow(clippy::type_complexity)]
fn trace_prompt(e: &mut Engine, gpu: usize, tokens: &[i32]) -> Result<(Vec<u32>, Vec<[u8; 32]>, Option<Vec<[u8; 32]>>), GenError> {
    ensure_full_context(e, gpu, 0).map_err(GenError::Failed)?;
    let e = &*e;
    if tokens.len() + 16 > e.n_ctx.max(0) as usize {
        return Err(GenError::PromptTooLong(format!("{} prompt tokens do not fit the {}-token context", tokens.len(), e.n_ctx)));
    }
    let rc = unsafe { (e.trace_tokens)(e.model, tokens.as_ptr(), tokens.len() as c_int) };
    if rc != 0 {
        return Err(GenError::Failed(engine_error(e, &format!("traced evaluation failed ({rc})"))));
    }
    let mut n_pos: u32 = 0;
    let mut leaves = vec![[0u8; 32]; tokens.len() * e.trace_leaves];
    let mut ubatch = vec![0u32; tokens.len()];
    let rc = unsafe { (e.trace_read)(e.model, leaves.as_mut_ptr() as *mut u8, leaves.len() * 32, ubatch.as_mut_ptr(), ubatch.len(), &mut n_pos) };
    if rc != 0 || n_pos as usize != tokens.len() {
        return Err(GenError::Failed(format!("trace read failed ({rc}), {n_pos} positions traced for {} fed", tokens.len())));
    }
    let seq = if e.seq_leaves > 0 { Some(read_seq_roots(e).map_err(GenError::Failed)?) } else { None };
    Ok((ubatch, leaves, seq))
}

fn read_seq_roots(e: &Engine) -> Result<Vec<[u8; 32]>, String> {
    let mut roots = vec![[0u8; 32]; e.seq_leaves];
    let mut n: u32 = 0;
    let rc = unsafe { (e.seq_roots)(e.model, roots.as_mut_ptr() as *mut u8, roots.len() * 32, &mut n) };
    if rc != 0 || n as usize != e.seq_leaves {
        return Err(engine_error(e, &format!("sequence roots unavailable ({rc})")));
    }
    Ok(roots)
}

/// Runs the last layer over every row instead of the output rows only.
pub fn set_full_last(gguf: &str, gpu: usize, on: bool) -> Result<(), String> {
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| "engine slot poisoned".to_string())?;
    let e = g.as_mut().filter(|e| e.gguf == gguf).ok_or_else(|| "no engine hosts this model".to_string())?;
    let f = e.full_last.ok_or_else(|| "engine lacks keryx_llama_set_full_last".to_string())?;
    match unsafe { f(e.model, on as c_int) } {
        0 => Ok(()),
        rc => Err(engine_error(e, &format!("full last layer switch failed ({rc})"))),
    }
}

/// Enables the sequence leaves on the engine hosting `gguf` on `gpu` (`layers` empty: disables
/// them); returns the sequence leaves per response.
pub fn seq_configure(gguf: &str, gpu: usize, layers: &[SeqLayer], n_attn: u32, n_recur: u32, seq_heads: u32, interval: u32) -> Result<usize, String> {
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| "engine slot poisoned".to_string())?;
    let e = g.as_mut().filter(|e| e.gguf == gguf).ok_or_else(|| "no engine hosts this model".to_string())?;
    let mut key = Vec::with_capacity(layers.len() * 20 + 16);
    for v in layers.iter().flatten().chain([n_attn, n_recur, seq_heads, interval].iter()) {
        key.extend_from_slice(&v.to_le_bytes());
    }
    let key = *blake3::hash(&key).as_bytes();
    let n_comp = layers.iter().filter(|l| l[1] == 5).count();
    let n_leaves = if layers.is_empty() { 0 } else { 2 * seq_heads as usize * (n_attn + n_recur) as usize + seq_heads as usize * n_attn as usize + n_comp };
    if e.seq_layout == key && e.seq_leaves == n_leaves {
        return Ok(n_leaves);
    }
    ensure_full_context(e, gpu, 0)?;
    let rc = unsafe { (e.seq_configure)(e.model, layers.as_ptr() as *const u32, layers.len() as u32, n_attn, n_recur, seq_heads, interval) };
    if rc != 0 {
        e.seq_leaves = 0;
        return Err(engine_error(e, &format!("sequence leaf configuration failed ({rc})")));
    }
    e.seq_leaves = n_leaves;
    e.seq_layout = key;
    Ok(n_leaves)
}

/// Replays a traced response to its end and returns bytes `[lo, hi)` of each `(leaf, lo, hi)`
/// span, with the chunk chaining values of its leaf (at most `max_chunks`).
pub fn seq_replay(gguf: &str, gpu: usize, tokens: &[i32], n_prompt: u32, spans: &[(u32, u64, u64)], max_chunks: u32) -> Result<Vec<SeqCapture>, String> {
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| "engine slot poisoned".to_string())?;
    let e = g
        .as_mut()
        .filter(|e| e.gguf == gguf && e.trace_leaves > 0 && e.seq_leaves > 0)
        .ok_or_else(|| "no sequenced engine hosts this model".to_string())?;
    ensure_full_context(e, gpu, tokens.len())?;
    let stream: Vec<u32> = spans.iter().map(|s| s.0).collect();
    let lo: Vec<u64> = spans.iter().map(|s| s.1).collect();
    let hi: Vec<u64> = spans.iter().map(|s| s.2).collect();
    let total: usize = spans.iter().map(|s| (s.2 - s.1) as usize).sum();
    let mut bytes = vec![0u8; total];
    let mut lens = vec![0u64; spans.len()];
    let mut cvs = vec![[0u8; 32]; spans.len() * max_chunks as usize];
    let mut n_cvs = vec![0u32; spans.len()];
    let rc = unsafe {
        (e.seq_replay)(
            e.model,
            tokens.as_ptr(),
            tokens.len() as c_int,
            n_prompt as c_int,
            stream.as_ptr(),
            lo.as_ptr(),
            hi.as_ptr(),
            spans.len() as u32,
            max_chunks,
            bytes.as_mut_ptr(),
            bytes.len(),
            lens.as_mut_ptr(),
            cvs.as_mut_ptr() as *mut u8,
            cvs.len() * 32,
            n_cvs.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return Err(engine_error(e, &format!("sequence replay failed ({rc})")));
    }
    let (mut bo, mut co) = (0usize, 0usize);
    let mut out = Vec::with_capacity(spans.len());
    for k in 0..spans.len() {
        let (len, n) = (lens[k] as usize, n_cvs[k] as usize);
        log::debug!(
            "seq_replay span {k}: leaf {} [{}, {}) len {} n_cvs {} (max {}) nonzero bytes {}",
            spans[k].0,
            spans[k].1,
            spans[k].2,
            len,
            n,
            max_chunks,
            bytes[bo..bo + len].iter().filter(|b| **b != 0).count()
        );
        out.push(SeqCapture { bytes: bytes[bo..bo + len].to_vec(), cvs: cvs[co..co + n].to_vec() });
        bo += len;
        co += n;
    }
    Ok(out)
}

// ── H19: single-pass replay (upstream first-contact `replay_all`, verbatim but for this fork's
// per-GPU slot) ──────────────────────────────────────────────────────────────────────────────────
pub use crate::trace::{LeafRange, RangeRows, REPLAY_ALL_ARM_BYTES, REPLAY_ALL_MAX_CAPTURES, REPLAY_ALL_MAX_RANGES, REPLAY_ALL_RANGE_BYTES};

/// Whether the engine hosting `gguf` on `gpu` replays both kinds of capture in one pass.
pub fn has_replay_all(gguf: &str, gpu: usize) -> bool {
    slot_for(gpu).inner.lock().ok().and_then(|g| g.as_ref().map(|e| e.gguf == gguf && e.replay_all.is_some())).unwrap_or(false)
}

/// Whether the engine hosting `gguf` on `gpu` captures leaf ranges in a single-pass replay.
pub fn has_range_capture(gguf: &str, gpu: usize) -> bool {
    slot_for(gpu).inner.lock().ok().and_then(|g| g.as_ref().map(|e| e.gguf == gguf && e.replay_all_ranged.is_some())).unwrap_or(false)
}

/// One replay for leaf captures `caps` (position, leaf, most bytes, as [`replay_multi`]), sequence
/// spans `spans` (as [`seq_replay`]) and leaf ranges `ranges`.
#[allow(clippy::too_many_arguments)]
pub fn replay_all(
    gguf: &str,
    gpu: usize,
    tokens: &[i32],
    n_prompt: u32,
    caps: &[(u32, u32, usize)],
    spans: &[(u32, u64, u64)],
    max_chunks: u32,
    ranges: &[LeafRange],
) -> Result<(Vec<Vec<u8>>, Vec<SeqCapture>, Vec<RangeRows>), String> {
    let mut sizes: Vec<usize> = caps.iter().map(|c| c.2.max(4).div_ceil(4) * 4).collect();
    if caps.len() > REPLAY_ALL_MAX_CAPTURES || sizes.iter().any(|&s| s > CAPTURE_CAP) {
        return Err("invalid replay request".to_string());
    }
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| "engine slot poisoned".to_string())?;
    let e = g.as_mut().filter(|e| e.gguf == gguf && e.trace_leaves > 0).ok_or_else(|| "no traced engine hosts this model".to_string())?;
    let sized = e.replay_all_ranged;
    let uniform = e.replay_all;
    if ranges.len() > REPLAY_ALL_MAX_RANGES || ranges.iter().map(|r| r.bytes()).sum::<usize>() > REPLAY_ALL_RANGE_BYTES || ranges.iter().any(|r| r.lo >= r.hi || r.hi as usize > tokens.len() || r.stride() > CAPTURE_CAP) {
        return Err("invalid replay request".to_string());
    }
    if !ranges.is_empty() && sized.is_none() {
        return Err("the engine has no range capture".to_string());
    }
    if sized.is_none() {
        uniform.ok_or("the engine has no single-pass replay")?;
        let max = sizes.iter().copied().max().unwrap_or(0);
        sizes.iter_mut().for_each(|s| *s = max);
    }
    if sizes.iter().sum::<usize>() > REPLAY_ALL_ARM_BYTES {
        return Err("invalid replay request".to_string());
    }
    if !spans.is_empty() && e.seq_leaves == 0 {
        return Err("no sequenced engine hosts this model".to_string());
    }
    ensure_full_context(e, gpu, tokens.len())?;
    let e = &*e;
    let pos: Vec<u32> = caps.iter().map(|c| c.0).collect();
    let leaf: Vec<u32> = caps.iter().map(|c| c.1).collect();
    let mut out = vec![0u8; sizes.iter().sum()];
    let mut lens = vec![0u32; caps.len()];
    let size32: Vec<u32> = sizes.iter().map(|&s| s as u32).collect();
    let r_leaf: Vec<u32> = ranges.iter().map(|r| r.leaf).collect();
    let r_lo: Vec<u32> = ranges.iter().map(|r| r.lo).collect();
    let r_hi: Vec<u32> = ranges.iter().map(|r| r.hi).collect();
    let r_size: Vec<u32> = ranges.iter().map(|r| r.stride() as u32).collect();
    let mut r_out = vec![0u8; ranges.iter().map(|r| r.bytes()).sum()];
    let mut r_lens = vec![0u32; ranges.iter().map(|r| (r.hi - r.lo) as usize).sum()];
    let stream: Vec<u32> = spans.iter().map(|s| s.0).collect();
    let lo: Vec<u64> = spans.iter().map(|s| s.1).collect();
    let hi: Vec<u64> = spans.iter().map(|s| s.2).collect();
    let total: usize = spans.iter().map(|s| (s.2 - s.1) as usize).sum();
    let mut bytes = vec![0u8; total];
    let mut span_lens = vec![0u64; spans.len()];
    let mut cvs = vec![[0u8; 32]; spans.len() * max_chunks as usize];
    let mut n_cvs = vec![0u32; spans.len()];
    let rc = unsafe {
        match sized {
            Some(f) => f(
                e.model,
                tokens.as_ptr(),
                tokens.len() as c_int,
                n_prompt as c_int,
                pos.as_ptr(),
                leaf.as_ptr(),
                caps.len() as u32,
                size32.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                lens.as_mut_ptr(),
                stream.as_ptr(),
                lo.as_ptr(),
                hi.as_ptr(),
                spans.len() as u32,
                max_chunks,
                bytes.as_mut_ptr(),
                bytes.len(),
                span_lens.as_mut_ptr(),
                cvs.as_mut_ptr() as *mut u8,
                cvs.len() * 32,
                n_cvs.as_mut_ptr(),
                r_leaf.as_ptr(),
                r_lo.as_ptr(),
                r_hi.as_ptr(),
                r_size.as_ptr(),
                ranges.len() as u32,
                r_out.as_mut_ptr(),
                r_out.len(),
                r_lens.as_mut_ptr(),
                r_lens.len(),
            ),
            None => uniform.ok_or("the engine has no single-pass replay")?(
                e.model,
                tokens.as_ptr(),
                tokens.len() as c_int,
                n_prompt as c_int,
                pos.as_ptr(),
                leaf.as_ptr(),
                caps.len() as u32,
                size32.first().copied().unwrap_or(4),
                out.as_mut_ptr(),
                out.len(),
                lens.as_mut_ptr(),
                stream.as_ptr(),
                lo.as_ptr(),
                hi.as_ptr(),
                spans.len() as u32,
                max_chunks,
                bytes.as_mut_ptr(),
                bytes.len(),
                span_lens.as_mut_ptr(),
                cvs.as_mut_ptr() as *mut u8,
                cvs.len() * 32,
                n_cvs.as_mut_ptr(),
            ),
        }
    };
    if rc != 0 {
        return Err(engine_error(e, &format!("single-pass replay failed ({rc})")));
    }
    let leaves = if caps.is_empty() {
        Vec::new()
    } else {
        let mut at = 0usize;
        sizes
            .iter()
            .zip(&lens)
            .map(|(&n, &l)| {
                let c = &out[at..at + n];
                at += n;
                c[..(l as usize).min(n)].to_vec()
            })
            .collect()
    };
    let (mut bo, mut co) = (0usize, 0usize);
    let mut seq = Vec::with_capacity(spans.len());
    for k in 0..spans.len() {
        let (len, n) = (span_lens[k] as usize, n_cvs[k] as usize);
        seq.push(SeqCapture { bytes: bytes[bo..bo + len].to_vec(), cvs: cvs[co..co + n].to_vec() });
        bo += len;
        co += n;
    }
    let (mut ro, mut lo_row) = (0usize, 0usize);
    let mut rows = Vec::with_capacity(ranges.len());
    for r in ranges {
        let (nb, nr) = (r.bytes(), (r.hi - r.lo) as usize);
        rows.push(RangeRows { range: *r, bytes: r_out[ro..ro + nb].to_vec(), lens: r_lens[lo_row..lo_row + nr].to_vec() });
        ro += nb;
        lo_row += nr;
    }
    Ok((leaves, seq, rows))
}

/// Replays a traced sequence up to the last requested position and returns the bytes of each
/// `(position, leaf)` capture, in order. `slot_bytes` bounds every captured leaf.
pub fn replay_multi(gguf: &str, gpu: usize, tokens: &[i32], n_prompt: u32, caps: &[(u32, u32)], slot_bytes: usize) -> Result<Vec<Vec<u8>>, String> {
    if caps.is_empty() || caps.len() > REPLAY_MAX_CAPTURES || slot_bytes == 0 || slot_bytes > CAPTURE_CAP || slot_bytes % 4 != 0 {
        return Err("invalid replay request".to_string());
    }
    let slot = slot_for(gpu);
    let mut g = slot.inner.lock().map_err(|_| "engine slot poisoned".to_string())?;
    let e = g.as_mut().filter(|e| e.gguf == gguf && e.trace_leaves > 0).ok_or_else(|| "no traced engine hosts this model".to_string())?;
    // 0.15.3: always the load-size context, like the traced run (n_batch, hence the ubatch
    // boundaries the trace commits, follow the context size). Upstream v0.5.8.
    ensure_full_context(e, gpu, tokens.len())?;
    let e = &*e;
    let pos: Vec<u32> = caps.iter().map(|c| c.0).collect();
    let leaf: Vec<u32> = caps.iter().map(|c| c.1).collect();
    let mut out = vec![0u8; caps.len() * slot_bytes];
    let mut lens = vec![0u32; caps.len()];
    let rc = unsafe {
        (e.replay_multi)(e.model, tokens.as_ptr(), tokens.len() as c_int, n_prompt as c_int, pos.as_ptr(), leaf.as_ptr(), caps.len() as u32, slot_bytes as u32, out.as_mut_ptr(), out.len(), lens.as_mut_ptr())
    };
    if rc != 0 {
        return Err(engine_error(e, &format!("replay failed ({rc})")));
    }
    Ok(out.chunks(slot_bytes).zip(&lens).map(|(c, &l)| c[..(l as usize).min(slot_bytes)].to_vec()).collect())
}
