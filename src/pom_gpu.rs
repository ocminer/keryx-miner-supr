//! Proof-of-Model GPU mining — runs the `pom_mine` kernel in candle's CUDA context over the
//! resident weight blob to find a winning nonce. Foundation for the live mining loop (§6/3b).
//!
//! Loads the mining tier's GGUF raw (so we get per-tensor device pointers for the gather, like
//! `pom-q4-probe`) and builds the chunk-prefix gather index on the GPU. NOTE: this is a second
//! VRAM copy of the model (the inference engine holds its own). Fine for small tiers on the
//! testnet; the big tiers will share buffers later.
//!
//! The kernel's seed/pow folds are byte-identical to `pom::pom_block_seed`/`pom::pom_pow_value`,
//! so a nonce found here builds a `PomProof` (host) the node accepts.

use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use log::info;

use candle_core::cuda_backend::cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtrMut, LaunchArgs, LaunchConfig, PushKernelArg,
};
use candle_core::quantized::{gguf_file, QTensor};
use candle_core::{CudaDevice, Device};

/// The walk kernel image, embedded at build time (build.rs). Either a native-SASS FATBIN
/// (native SASS plus compute_75/80 PTX fallbacks — modern; runs on Blackwell with NO driver JIT) or
/// compute_XX PTX text (legacy/pascal). `POM_WALK_IMAGE_KIND` says which.
const WALK_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pom_mine.image"));
const WALK_IMAGE_KIND: &str = env!("POM_WALK_IMAGE_KIND"); // "fatbin" | "ptx"
const WALK_IMAGE_SHA256: &str = env!("POM_WALK_IMAGE_SHA256");
const WALK_SOURCE_SHA256: &str = env!("POM_WALK_SOURCE_SHA256");
const HOST_POLICY_SHA256: &str = env!("POM_HOST_POLICY_SHA256");
const WALK_ABI: &str = env!("POM_WALK_ABI");
/// The arch the walk image targets (build.rs bakes it in) — "sm_75..120-native" for the modern
/// fatbin, or sm_61 for legacy/Pascal. Used to explain arch-mismatch load failures.
const PTX_ARCH: &str = env!("POM_PTX_ARCH");
const CHUNK_BYTES: usize = 32;

/// Build the cudarc module image for `load_module`. cudarc 0.17 can only construct `Ptx` from a PTX
/// string or a FILE path (the raw-bytes variant is crate-private), and `cuModuleLoad`/`LoadData`
/// auto-detect fatbin/cubin/ptx — so for the fatbin we materialize the embedded bytes to a temp file
/// ONCE and load it by path. This is what makes the walk run native sm_120 SASS instead of JIT'd PTX
/// (the Windows compute_75-PTX-JIT was ~5x slower than the native fatbin — "limited on power").
fn walk_image() -> candle_core::Result<candle_core::cuda_backend::cudarc::nvrtc::Ptx> {
    use candle_core::cuda_backend::cudarc::nvrtc::Ptx;
    // Bench/dev override: load an external fatbin from disk instead of the embedded image
    // (kernel-tuning A/Bs without rebuilding the Rust binary). Never set in production.
    if let Some(p) = custom_walk_fatbin() {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            log::warn!(
                "PoM walk: loading developer fatbin {}; its ABI is caller-declared and will be exactness-probed before mining.",
                p.display()
            );
        }
        return Ok(Ptx::from_file(p));
    }
    if WALK_IMAGE_KIND == "fatbin" {
        use sha2::{Digest, Sha256};
        let got = format!("{:x}", Sha256::digest(WALK_IMAGE));
        if got != WALK_IMAGE_SHA256 {
            return Err(candle_core::Error::Msg(format!(
                "embedded PoM walk image hash mismatch: build manifest says {WALK_IMAGE_SHA256}, bytes are {got}"
            )));
        }
        // The content digest, not the byte length, identifies the image. Write to a private unique
        // file first and atomically replace the final path, so another miner can never load a partial
        // fatbin and a same-sized rebuild can never inherit stale SASS.
        let p = std::env::temp_dir().join(format!("keryx-pom-walk-{got}.fatbin"));
        let valid = std::fs::read(&p).map(|b| b == WALK_IMAGE).unwrap_or(false);
        if !valid {
            let mut tmp = tempfile::NamedTempFile::new_in(std::env::temp_dir())
                .map_err(|e| candle_core::Error::Msg(format!("create temporary walk fatbin: {e}")))?;
            tmp.write_all(WALK_IMAGE)
                .and_then(|_| tmp.as_file().sync_all())
                .map_err(|e| candle_core::Error::Msg(format!("write temporary walk fatbin: {e}")))?;
            tmp.persist(&p)
                .map_err(|e| candle_core::Error::Msg(format!("publish walk fatbin {}: {}", p.display(), e.error)))?;
        }
        Ok(Ptx::from_file(p))
    } else {
        let src = std::str::from_utf8(WALK_IMAGE)
            .map_err(|e| candle_core::Error::Msg(format!("walk PTX image is not UTF-8: {e}")))?;
        Ok(Ptx::from_src(src))
    }
}

fn custom_walk_fatbin() -> Option<std::path::PathBuf> {
    std::env::var_os("KERYX_WALK_FATBIN").filter(|p| !p.is_empty()).map(std::path::PathBuf::from)
}

fn sha256_path(path: &std::path::Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).ok()?;
    Some(format!("{:x}", Sha256::digest(bytes)))
}

/// Exact walk implementation identity used by persistent launch tuning. External developer images
/// are keyed by their bytes; the embedded build additionally binds source and host/kernel ABI.
fn walk_image_identity() -> String {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        if let Some(path) = custom_walk_fatbin() {
            return sha256_path(&path)
                .map(|h| format!("external:{h};{WALK_ABI}"))
                .unwrap_or_else(|| format!("external-unreadable:{};{WALK_ABI}", path.display()));
        }
        format!("embedded:{WALK_IMAGE_SHA256};source:{WALK_SOURCE_SHA256};host:{HOST_POLICY_SHA256};{WALK_ABI}")
    })
    .clone()
}

/// The walk kernel bound to its device's stream. Mirrors the `CudaFunc` wrapper the vendored
/// candle-core used to export: stock candle 0.9 keeps that type in a private module
/// (`cuda_backend::device` is not `pub`), so since Phase 3d dropped the vendor we carry
/// (function, stream) ourselves and load the PTX through the re-exported `cudarc` driver API.
struct WalkFunc {
    func: CudaFunction,
    stream: Arc<CudaStream>,
}

impl WalkFunc {
    fn builder(&self) -> LaunchArgs<'_> {
        self.stream.launch_builder(&self.func)
    }
}

/// Keep each function with its owning image so a benchmark image change
/// invalidates both caches under the same lock.
struct WalkModule {
    module: Arc<CudaModule>,
    functions: HashMap<String, CudaFunction>,
}

static WALK_MODULES: OnceLock<Mutex<HashMap<usize, WalkModule>>> = OnceLock::new();

/// Per-device cached v4 tile-offsets buffer (batch*K u32). PLAIN alloc, never zeroed — the chase
/// kernel overwrites every word before the walk reads it. The old per-batch `alloc_zeros` paid a
/// cudaMalloc + full memset + free EVERY batch (measured 6-10% of the whole solve at batch 16K).
/// Grows monotonically; ~16-64 MB/device held for the miner's lifetime (same policy as WALK_MODULES).
static V4_OFFSETS: OnceLock<Mutex<HashMap<usize, Arc<CudaSlice<u32>>>>> = OnceLock::new();

fn v4_offsets_buf(stream: &Arc<CudaStream>, len: usize) -> candle_core::Result<Arc<CudaSlice<u32>>> {
    let m = V4_OFFSETS.get_or_init(|| Mutex::new(HashMap::new()));
    let ord = stream.context().ordinal();
    let mut g = m.lock().unwrap();
    if let Some(s) = g.get(&ord) {
        if s.len() >= len {
            return Ok(s.clone());
        }
    }
    let s = Arc::new(unsafe { stream.alloc::<u32>(len) }.map_err(candle_core::Error::wrap)?);
    g.insert(ord, s.clone());
    Ok(s)
}

/// Second per-device offsets buffer, so the chase for batch N+1 can run into one buffer while the
/// walk of batch N reads the other (cross-BATCH pipelining — see `mine_v4`).
static V4_OFFSETS_B: OnceLock<Mutex<HashMap<usize, Arc<CudaSlice<u32>>>>> = OnceLock::new();

fn v4_offsets_buf_b(stream: &Arc<CudaStream>, len: usize) -> candle_core::Result<Arc<CudaSlice<u32>>> {
    let m = V4_OFFSETS_B.get_or_init(|| Mutex::new(HashMap::new()));
    let ord = stream.context().ordinal();
    let mut g = m.lock().unwrap();
    if let Some(s) = g.get(&ord) {
        if s.len() >= len {
            return Ok(s.clone());
        }
    }
    let s = Arc::new(unsafe { stream.alloc::<u32>(len) }.map_err(candle_core::Error::wrap)?);
    g.insert(ord, s.clone());
    Ok(s)
}

/// Per-device H10 seed array. The dedicated seed kernel writes one u64 per nonce before the walk,
/// keeping Keccak's 25-lane state out of the latency-sensitive walk kernels. Grows monotonically to
/// the largest batch used by the card and is released with the other walk scratch buffers.
static V4_H10_SEEDS: OnceLock<Mutex<HashMap<usize, Arc<CudaSlice<u64>>>>> = OnceLock::new();
static V4_H10_SEEDS_B: OnceLock<Mutex<HashMap<usize, Arc<CudaSlice<u64>>>>> = OnceLock::new();

fn v4_h10_seeds_buf_slot(stream: &Arc<CudaStream>, len: usize, slot: u8) -> candle_core::Result<Arc<CudaSlice<u64>>> {
    let m = if slot == 0 {
        V4_H10_SEEDS.get_or_init(|| Mutex::new(HashMap::new()))
    } else {
        V4_H10_SEEDS_B.get_or_init(|| Mutex::new(HashMap::new()))
    };
    let ord = stream.context().ordinal();
    let mut g = m.lock().unwrap();
    if let Some(s) = g.get(&ord) {
        if s.len() >= len {
            return Ok(s.clone());
        }
    }
    // Drain any in-flight secondary seed stream before replacing a seed allocation.
    if let Some(cs) = V4_CHASE_STREAMS.get().and_then(|cm| cm.lock().ok()?.get(&ord).cloned()) {
        let _ = cs.synchronize();
    }
    if let Some(pm) = V5_SEED_PREFETCH.get() {
        if let Ok(mut pg) = pm.lock() {
            pg.remove(&ord);
        }
    }
    let s = Arc::new(unsafe { stream.alloc::<u64>(len) }.map_err(candle_core::Error::wrap)?);
    g.insert(ord, s.clone());
    Ok(s)
}

fn v4_h10_seeds_buf(stream: &Arc<CudaStream>, len: usize) -> candle_core::Result<Arc<CudaSlice<u64>>> {
    v4_h10_seeds_buf_slot(stream, len, 0)
}

struct V5SeedPrefetch {
    s: [u64; 4],
    timestamp: u64,
    start: u64,
    batch: u64,
    buf: u8,
    event: candle_core::cuda_backend::cudarc::driver::CudaEvent,
}
static V5_SEED_PREFETCH: OnceLock<Mutex<HashMap<usize, V5SeedPrefetch>>> = OnceLock::new();
static V5_WINNER_CLEAN: OnceLock<Mutex<HashMap<usize, bool>>> = OnceLock::new();
static V5_WALK_EMA: OnceLock<Mutex<HashMap<usize, (u64, u64)>>> = OnceLock::new();

fn v5_set_winner_clean(ord: usize, clean: bool) {
    if let Ok(mut g) = V5_WINNER_CLEAN.get_or_init(|| Mutex::new(HashMap::new())).lock() {
        g.insert(ord, clean);
    }
}

fn v5_is_winner_clean(ord: usize) -> bool {
    V5_WINNER_CLEAN
        .get()
        .and_then(|m| m.lock().ok()?.get(&ord).copied())
        .unwrap_or(false)
}

fn v5_wait_walk_event(
    ord: usize,
    batch: u64,
    ev: &candle_core::cuda_backend::cudarc::driver::CudaEvent,
) -> candle_core::Result<()> {
    use candle_core::cuda_backend::cudarc::driver::sys;
    static ADAPTIVE: OnceLock<bool> = OnceLock::new();
    let adaptive = *ADAPTIVE.get_or_init(|| std::env::var("KERYX_POM_V5_ADAPTIVE_SYNC").as_deref() != Ok("0"));
    if !adaptive {
        return ev.synchronize().map_err(candle_core::Error::wrap);
    }
    let t0 = std::time::Instant::now();
    let prev = V5_WALK_EMA.get_or_init(|| Mutex::new(HashMap::new())).lock().ok().and_then(|g| g.get(&ord).copied());
    const TAIL_MARGIN_NS: u64 = 1_500_000; // 1.5 ms tail poll eliminates ~280 us BLOCKING_SYNC wakeup stall at ~3% of 1 CPU core
    let mut slept = false;
    if let Some((ema_ns, last_batch)) = prev {
        if last_batch == batch && ema_ns > TAIL_MARGIN_NS + 1_000_000 {
            let sleep_ns = ema_ns - TAIL_MARGIN_NS;
            std::thread::sleep(std::time::Duration::from_nanos(sleep_ns));
            slept = true;
        }
    }
    let mut polls: u32 = 0;
    loop {
        let rc = unsafe { sys::cuEventQuery(ev.cu_event()) };
        if rc == sys::cudaError_enum::CUDA_SUCCESS {
            break;
        }
        if rc != sys::cudaError_enum::CUDA_ERROR_NOT_READY {
            ev.synchronize().map_err(candle_core::Error::wrap)?;
            break;
        }
        polls = polls.saturating_add(1);
        std::hint::spin_loop();
        // Guard against runaway CPU if kernel takes much longer than expected (e.g. inference pause).
        if polls > 200_000 {
            ev.synchronize().map_err(candle_core::Error::wrap)?;
            break;
        }
    }
    let elapsed_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    if let Ok(mut g) = V5_WALK_EMA.get_or_init(|| Mutex::new(HashMap::new())).lock() {
        let next = if slept && polls == 0 {
            // Overslept (GPU sped up): shrink EMA aggressively so the next launch recovers immediately.
            elapsed_ns.saturating_mul(85) / 100
        } else if let Some((ema_ns, _)) = prev.filter(|&(_, lb)| lb == batch) {
            (ema_ns.saturating_mul(7).saturating_add(elapsed_ns)) / 8
        } else {
            elapsed_ns
        };
        g.insert(ord, (next, batch));
    }
    Ok(())
}

/// Persistent one-word winner slot per device. The old hot path performed a device allocation,
/// upload, readback, and free for every batch even though only the value changes.
static V4_WINNER: OnceLock<Mutex<HashMap<usize, Arc<Mutex<CudaSlice<u64>>>>>> = OnceLock::new();

fn v4_winner_buf(stream: &Arc<CudaStream>) -> candle_core::Result<Arc<Mutex<CudaSlice<u64>>>> {
    let m = V4_WINNER.get_or_init(|| Mutex::new(HashMap::new()));
    let ord = stream.context().ordinal();
    let mut g = m.lock().unwrap();
    if let Some(s) = g.get(&ord) {
        return Ok(s.clone());
    }
    let s = Arc::new(Mutex::new(unsafe { stream.alloc::<u64>(1) }.map_err(candle_core::Error::wrap)?));
    g.insert(ord, s.clone());
    Ok(s)
}

/// What the chase has already resolved into the *spare* buffer, so the next `mine_v4` can skip its
/// chase entirely. Keyed per device; the key identifies the exact work the offsets belong to —
/// seed words + timestamp + nonce range + K. A mismatch (new job, resized batch, nonce jump) simply
/// falls back to chasing inline, so a stale prefetch can never feed the walk wrong offsets.
#[derive(Clone, Copy, PartialEq, Eq)]
struct V4Prefetch {
    s: [u64; 4],
    timestamp: u64,
    start: u64,
    batch: u64,
    k: u32,
    /// WHICH of the two offset buffers the prefetch chase wrote into (0 = A, 1 = B). The buffers
    /// alternate every batch, so this cannot be inferred from "was there a prefetch" — inferring
    /// it made two consecutive hits both read buffer B while the second prefetch had filled A,
    /// i.e. the walk hashed another nonce range's offsets and silently found nothing.
    buf: u8,
}
static V4_PREFETCH: OnceLock<Mutex<HashMap<usize, V4Prefetch>>> = OnceLock::new();

/// Per-device secondary stream for the overlapped chase (sub-batch pipelining in `mine_v4`).
static V4_CHASE_STREAMS: OnceLock<Mutex<HashMap<usize, Arc<CudaStream>>>> = OnceLock::new();

fn v4_chase_stream(stream: &Arc<CudaStream>) -> candle_core::Result<Arc<CudaStream>> {
    let m = V4_CHASE_STREAMS.get_or_init(|| Mutex::new(HashMap::new()));
    let ord = stream.context().ordinal();
    let mut g = m.lock().unwrap();
    if let Some(s) = g.get(&ord) {
        return Ok(s.clone());
    }
    let s = stream.context().new_stream().map_err(candle_core::Error::wrap)?;
    g.insert(ord, s.clone());
    Ok(s)
}

fn walk_load_err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!(
        "PoM walk kernel failed to load ({e}). TWO distinct causes: \
         (1) CUDA_ERROR_INVALID_PTX / 'no kernel image available' = your GPU is OLDER than this \
         build's arch ({PTX_ARCH}) — the PTX/cubin can't run on it. \
         (2) CUDA_ERROR_UNSUPPORTED_PTX_VERSION ('unsupported toolchain') = your NVIDIA DRIVER is \
         too OLD for this build's PTX toolchain — UPDATE THE DRIVER (MODERN needs 575+), it is NOT \
         a GPU-arch problem. \
         Pick the build line for your GPU: LEGACY = sm_61+ (GTX 10-series, Volta/V100, CMP \
         100-210, Turing+) with driver 550+; MODERN = sm_75+ with driver 575+. P100/sm_60 is not \
         supported because the walk requires __dp4a. If you built from source: CUDA 13.x cannot \
         compile for Volta or Pascal — use CUDA 12.4 and set POM_CUDA_ARCH=compute_61 plus \
         CUDA_COMPUTE_CAP=61. The exact CUDA 12.4 requirement matters: 12.5+ emits PTX ISA 8.5 \
         which driver 550 rejects with \
          CUDA_ERROR_UNSUPPORTED_PTX_VERSION."
    ))
}

/// Load the walk kernel, turning a bare driver error (typically CUDA_ERROR_INVALID_PTX when the
/// GPU is OLDER than the PTX target — PTX only JITs forward) into an actionable message naming
/// this build's PTX arch and the right build line for older cards.
/// Bind THIS stream's CUDA context to the calling thread. On a MULTI-GPU rig the mining worker
/// threads rotate, so a raw driver call (kernel launch, memcpy, htod upload) would otherwise run
/// against whatever context happens to be current — often another device's — dereferencing a
/// pointer that belongs to a different GPU and raising a sticky CUDA_ERROR_ILLEGAL_ADDRESS that
/// poisons the context (a silent native crash). Upstream binds at every such entry point; we must
/// too. Single-GPU never mis-binds (one context), which is why this only bit multi-GPU rigs.
fn bind_device_ctx(stream: &Arc<CudaStream>) -> candle_core::Result<()> {
    stream.context().bind_to_thread().map_err(candle_core::Error::wrap)
}

fn load_walk_func(cuda: &CudaDevice, name: &str) -> candle_core::Result<WalkFunc> {
    let stream = cuda.cuda_stream();
    use std::collections::hash_map::Entry;
    let ctx = stream.context();
    let mut cache = WALK_MODULES.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
    let entry = match cache.entry(ctx.ordinal()) {
        Entry::Occupied(slot) => slot.into_mut(),
        Entry::Vacant(slot) => slot.insert(WalkModule {
            module: ctx.load_module(walk_image()?).map_err(walk_load_err)?,
            functions: HashMap::new(),
        }),
    };
    let func = match entry.functions.get(name) {
        Some(func) => func.clone(),
        None => {
            let func = entry.module.load_function(name).map_err(walk_load_err)?;
            entry.functions.insert(name.to_owned(), func.clone());
            func
        }
    };
    Ok(WalkFunc { func, stream })
}

fn words4(b: &[u8; 32]) -> [u64; 4] {
    let mut w = [0u64; 4];
    for (i, wi) in w.iter_mut().enumerate() {
        *wi = u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
    }
    w
}

pub struct PomGpuMiner {
    cuda: CudaDevice,
    stream: Arc<CudaStream>,
    bases_dev: CudaSlice<u64>,
    prefix_dev: CudaSlice<u64>,
    t_count: u32,
    n_total_chunks: u64,
    /// Segment bucket table belongs to this exact prefix layout. Keeping it on the miner prevents
    /// a same-sized replacement model from inheriting stale lower bounds from a device-global LUT.
    v4_ncf_lut: OnceLock<(Arc<CudaSlice<u16>>, u32)>,
    /// One pre-folded 64-bit snippet per complete tile, built lazily by the optional sidecar chase.
    /// This is model-owned (rather than device-global) because its bytes are tied to this exact
    /// gather/prefix layout. The mutex permits releasing the ~model_bytes/128 allocation when the
    /// autotuner keeps one of the established backends.
    v4_snippet_folds: Mutex<Option<Arc<CudaSlice<u64>>>>,
    /// Per-tile device address (or the straddle flag) for the address consumer; same lifetime and
    /// ownership rules as `v4_snippet_folds`.
    v4_tile_addrs: Mutex<Option<Arc<CudaSlice<u64>>>>,
    _tensors: Vec<QTensor>,     // raw-loaded tensors kept alive so the gather pointers stay valid
    _shared: Vec<Arc<QTensor>>, // shared-with-inference tensors kept alive (zero-dup, Option C)
    _uploads: Vec<CudaSlice<u8>>, // our own device copies of llama-engine host-resident tensors
    /// PoM v5 (H15) context pad + the v5 copy of (bases, prefix, t_count) with the pad appended as an
    /// extra gather segment. Lazily built on the first post-gate grind (stable per model/tier/R_T);
    /// the base fields above stay pad-free so pre-gate v4 grinding is untouched. See
    /// [`PomGpuMiner::v5_pad`].
    /// PoM v5 context pad (H15). `None` until the first post-gate grind and after `release_pad`
    /// (an inference needs the VRAM back); keyed by (seed, n_pad, k_pad) so a model/tier/R_T change
    /// on the same miner refills instead of walking a stale pad.
    v5_pad: Mutex<Option<Arc<V5Pad>>>,
    /// Device address of weight tile 0 when every canonical chunk lies back to back in ONE device
    /// range (`load_raw` builds this layout); `None` for gathers over separate tensor allocations.
    /// Computed once from (bases, prefix). Enables the lock-step v5 walk, which addresses tile t at
    /// base + t KiB with no segment lookup on the dependent chain.
    v5_contig_base: OnceLock<Option<u64>>,
    /// Outcome of the one-time cross-check of the lock-step walk against the established fast v5
    /// kernel on this card and blob (winners over several easy-target batches must be identical).
    v5_lockstep_ok: OnceLock<u64>,
    /// Optional zero-copy pinned host-RAM mirror of the first `active_tiles` weight tiles,
    /// enabling PCIe reads in parallel with VRAM bandwidth on PoM v5 lock-step walks.
    v5_host_prefix: Mutex<Option<V5HostPrefix>>,
}

/// Zero-copy pinned host memory mapped into the CUDA device address space (`CU_MEMHOSTALLOC_DEVICEMAP`).
/// Holds the first `cap_tiles` canonical weight tiles (`cap_tiles * 1024` bytes); `active_tiles` is the
/// runtime-tuned cutoff (`0..=cap_tiles`) passed to `pom_mine_v5_inplace*_ldsm_*_host_seeded`.
struct V5HostPrefix {
    host_ptr: *mut std::ffi::c_void,
    dev_ptr: u64,
    _cap_tiles: u32,
    active_tiles: u32,
    stream: Arc<CudaStream>,
}

// SAFETY: `host_ptr` is page-locked CUDA host memory owned exclusively by this struct and only freed in Drop.
unsafe impl Send for V5HostPrefix {}
unsafe impl Sync for V5HostPrefix {}

impl V5HostPrefix {
    fn allocate_and_copy(stream: &Arc<CudaStream>, wbase: u64, tiles: u32) -> Option<(Self, f64)> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        if tiles == 0 {
            return None;
        }
        let bytes = (tiles as usize).checked_mul(crate::pom_v4::POM_V4_TILE_BYTES)?;
        let _ = bind_device_ctx(stream);
        let mut host_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { sys::cuMemHostAlloc(&mut host_ptr, bytes, sys::CU_MEMHOSTALLOC_DEVICEMAP) };
        if rc != sys::CUresult::CUDA_SUCCESS || host_ptr.is_null() {
            return None;
        }
        let mut dev_ptr: sys::CUdeviceptr = 0;
        let rc2 = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, host_ptr, 0) };
        if rc2 != sys::CUresult::CUDA_SUCCESS || dev_ptr == 0 {
            unsafe { let _ = sys::cuMemFreeHost(host_ptr); }
            return None;
        }
        let guard = Self {
            host_ptr,
            dev_ptr: dev_ptr as u64,
            _cap_tiles: tiles,
            active_tiles: tiles,
            stream: Arc::clone(stream),
        };
        let t0 = std::time::Instant::now();
        let rc3 = unsafe { sys::cuMemcpyDtoH_v2(guard.host_ptr, wbase as sys::CUdeviceptr, bytes) };
        if rc3 != sys::CUresult::CUDA_SUCCESS {
            return None; // `guard` drops and frees `host_ptr`
        }
        let secs = t0.elapsed().as_secs_f64().max(1e-6);
        let gbs = (bytes as f64) / secs / 1e9;
        Some((guard, gbs))
    }
}

impl Drop for V5HostPrefix {
    fn drop(&mut self) {
        use candle_core::cuda_backend::cudarc::driver::sys;
        if !self.host_ptr.is_null() {
            let _ = bind_device_ctx(&self.stream);
            unsafe {
                let _ = sys::cuMemFreeHost(self.host_ptr);
            }
            self.host_ptr = std::ptr::null_mut();
        }
    }
}

/// Available host RAM in bytes (Linux `/proc/meminfo` `MemAvailable:`), used to bound pinned host
/// allocations safely on multi-GPU rigs.
fn available_host_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb.saturating_mul(1024));
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// RAII page-locked staging buffer for overlapped `load_raw` HtoD uploads.
struct PinnedStaging {
    ptr: *mut u8,
    len: usize,
}

impl PinnedStaging {
    fn alloc(len: usize) -> Option<Self> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { sys::cuMemHostAlloc(&mut raw, len, 0) };
        if rc == sys::CUresult::CUDA_SUCCESS && !raw.is_null() {
            Some(Self { ptr: raw as *mut u8, len })
        } else {
            None
        }
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedStaging {
    fn drop(&mut self) {
        use candle_core::cuda_backend::cudarc::driver::sys;
        if !self.ptr.is_null() {
            unsafe { let _ = sys::cuMemFreeHost(self.ptr as *mut std::ffi::c_void); }
            self.ptr = std::ptr::null_mut();
        }
    }
}

// Discard the incomplete final tile even when it spans several tensors.
// Keep the original device map intact for jobs that do not use the pad.
fn v5_trim_weights(bases: &mut Vec<u64>, prefix: &mut Vec<u64>, weight_chunks: u64) {
    let keep = prefix.partition_point(|&start| start < weight_chunks);
    bases.truncate(keep);
    prefix.truncate(keep);
    prefix.push(weight_chunks);
}

/// The device-resident PoM v5 context pad plus the gather map that reaches it. `n_pad` tiles are
/// appended AFTER the `n_tiles` weight tiles so a walk offset in [n_tiles, n_tiles+n_pad) is loaded
/// by the UNCHANGED `v4_load_tile` (binary search over the extended `prefix`). `k_pad` = pad steps
/// per walk (`pom_v5::v5_pad_steps`). The pad bytes are filled on the GPU by `pom_v5_pad_fill`.
struct V5Pad {
    /// Pad seed this pad was filled for (`v5_pad_seed(tier, model_id, R_T)`); a different seed rebuilds.
    seed: [u8; 32],
    _pad_buf: CudaSlice<u32>, // kept alive so the appended gather pointer stays valid for the miner's life
    bases_dev: CudaSlice<u64>,
    prefix_dev: CudaSlice<u64>,
    t_count: u32,
    n_pad: u64,
    k_pad: u32,
    /// Barrett reciprocal of `n_pad` (u64::MAX / n_pad) for the chaseless kernel's pad modulo.
    inv_p: u64,
    /// Segment lower-bound LUT over the PADDED prefix (same construction as `v4_ncf_lut`, but it
    /// must cover the pad segment's chunk range too), for the chaseless (ncf) v5 walk.
    lut: Arc<CudaSlice<u16>>,
    lut_sh: u32,
    /// Snippet folds of the weight tiles AND of this pad's tiles (one u64 per tile of the extended
    /// map), built lazily for the classic-class walk. It lives and dies with the pad, so a new pad
    /// seed or a new model never meets an old table.
    folds: Mutex<Option<Arc<CudaSlice<u64>>>>,
    /// Result of the whole-table check against the contiguous tile bytes (lock-step "msf" layouts); None = not run yet.
    folds_checked: Mutex<Option<bool>>,
}

/// Lock-step layouts that passed their cross-check on a card (by CUDA ordinal). `add` records one; the list is returned.
fn v5_lockstep_passed(ord: u32, add: Option<u64>) -> Vec<u64> {
    static PASSED: OnceLock<Mutex<std::collections::HashMap<u32, Vec<u64>>>> = OnceLock::new();
    let mut m = PASSED.get_or_init(|| Mutex::new(std::collections::HashMap::new())).lock().unwrap_or_else(|p| p.into_inner());
    let v = m.entry(ord).or_default();
    if let Some(a) = add {
        if !v.contains(&a) {
            v.push(a);
        }
    }
    v.clone()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum V4Backend {
    Classic,
    TensorCore,
    SidecarTensorCore,
    SidecarLutTensorCore,
    /// Sidecar chase + tensor-core consumer fetching through a per-tile device-address table.
    SidecarAddrTensorCore,
    Chaseless,
}

impl V4Backend {
    fn label(self) -> &'static str {
        match self {
            Self::Classic => "classic",
            Self::TensorCore => "tensor-core",
            Self::SidecarTensorCore => "sidecar-chase+tensor-core",
            Self::SidecarLutTensorCore => "sidecar-chase+LUT-tensor-core",
            Self::SidecarAddrTensorCore => "sidecar-chase+addr-tensor-core",
            Self::Chaseless => "chaseless",
        }
    }

    fn needs_offsets(self) -> bool {
        matches!(
            self,
            Self::TensorCore | Self::SidecarTensorCore | Self::SidecarLutTensorCore | Self::SidecarAddrTensorCore
        )
    }

    fn uses_sidecar(self) -> bool {
        matches!(self, Self::SidecarTensorCore | Self::SidecarLutTensorCore | Self::SidecarAddrTensorCore)
    }

    /// Kernels that resolve segments through the model-owned bucket LUT.
    fn uses_lut(self) -> bool {
        matches!(self, Self::SidecarLutTensorCore | Self::SidecarAddrTensorCore)
    }

    /// Consumer kernel for the chase+tensor-core family.
    fn tc_walk_kernel(self) -> &'static str {
        match self {
            Self::SidecarLutTensorCore => "pom_mine_v4_tc_sidecar_lut_seeded",
            Self::SidecarAddrTensorCore => "pom_mine_v4_tc_sidecar_addr_seeded",
            _ => "pom_mine_v4_tc_seeded",
        }
    }

    /// cp.async pipeline depth the consumer kernel was compiled with (shared-memory sizing).
    fn tc_pipe(self) -> u64 {
        if self == Self::SidecarAddrTensorCore {
            v4_tca_pipe()
        } else {
            v4_tc_pipe()
        }
    }
}

/// Where each canonical tensor's bytes come from for the walk gather.
enum GatherSource {
    /// llama holds this tensor on-device, byte-identical to the GGUF — walk it in place (zero-dup).
    DevicePtr(u64),
    /// llama holds it in a host (CPU) ggml buffer — upload our own device copy of the raw bytes.
    HostPtr(u64),
    /// llama repacked / duplicated / dropped it (e.g. Gemma materialises a separate `output.weight`
    /// from its tied embeddings) — upload this tensor's canonical bytes from the possession index,
    /// so the walked blob is always the canonical one R_T pins regardless of runtime repacking.
    FromIndex,
}

/// Per-tensor plan for gathering the canonical layout from llama's resident tensors.
struct GatherPlan {
    entries: Vec<(usize, GatherSource)>, // (nbytes, source), in canonical name-sorted order
    total_bytes: u64,
    index_bytes: u64, // bytes that must be re-uploaded from the possession index
    zero_dup: usize,
    host_uploads: usize,
    index_uploads: Vec<String>,
}

impl GatherPlan {
    /// Past this share of the blob, walking a raw canonical copy (`load_raw`) costs less VRAM than
    /// keeping llama resident plus the uploads — so fall back to the raw copy instead.
    fn exceeds_upload_budget(&self) -> bool {
        self.index_bytes * 4 > self.total_bytes
    }
}

/// Match llama's resident tensors against the canonical GGUF list. A canonical tensor is walked
/// from llama only on an unambiguous match — unique name AND exact byte size; a duplicated name,
/// a resized copy or a missing tensor falls back to the possession index, so runtime repacking
/// never changes what the walk reads.
fn plan_canonical_gather(canonical: &[(String, usize)], resident: &[(String, u64, usize, bool)]) -> GatherPlan {
    let mut by_name: HashMap<&str, Vec<&(String, u64, usize, bool)>> = HashMap::with_capacity(resident.len());
    for t in resident {
        by_name.entry(t.0.as_str()).or_default().push(t);
    }
    let mut plan = GatherPlan {
        entries: Vec::with_capacity(canonical.len()),
        total_bytes: 0,
        index_bytes: 0,
        zero_dup: 0,
        host_uploads: 0,
        index_uploads: Vec::new(),
    };
    for (name, nbytes) in canonical {
        plan.total_bytes += *nbytes as u64;
        let source = match by_name.get(name.as_str()).map(Vec::as_slice) {
            Some([t]) if t.2 == *nbytes && t.3 => {
                plan.zero_dup += 1;
                GatherSource::DevicePtr(t.1)
            }
            Some([t]) if t.2 == *nbytes => {
                plan.host_uploads += 1;
                GatherSource::HostPtr(t.1)
            }
            _ => {
                plan.index_bytes += *nbytes as u64;
                plan.index_uploads.push(name.clone());
                GatherSource::FromIndex
            }
        };
        plan.entries.push((*nbytes, source));
    }
    plan
}

/// Canonical (name, nbytes) list of a GGUF in name-sorted order — the layout the possession index
/// chunks and R_T commits.
fn canonical_tensor_list(gguf: &str) -> Option<Vec<(String, usize)>> {
    let mut file = std::fs::File::open(gguf).ok()?;
    let meta = crate::gguf::GgufMeta::read(&mut file).ok()?;
    meta.sorted_names()
        .into_iter()
        .map(|name| {
            let nbytes = usize::try_from(meta.tensors[&name].nbytes).ok()?;
            Some((name, nbytes))
        })
        .collect()
}

/// True when a host possession index is available to back `FromIndex` uploads on this device.
fn has_possession_index(device_id: usize) -> bool {
    crate::pom::active_index_for(device_id as u32).is_some() || crate::pom::active_index().is_some()
}

/// None when the llama-resident layout can back the canonical walk (with per-tensor index
/// fallback for repacked tensors), Some(reason) when the raw canonical copy must be walked instead.
fn llama_gather_blocker(gguf: &str, device_id: usize) -> Option<String> {
    let resident = match crate::llama_engine::tensors_for(device_id) {
        Some(ts) => ts,
        None => return Some("llama engine tensors unavailable".into()),
    };
    let canonical = match canonical_tensor_list(gguf) {
        Some(c) => c,
        None => return Some("canonical GGUF tensor list unreadable".into()),
    };
    let plan = plan_canonical_gather(&canonical, &resident);
    if plan.exceeds_upload_budget() {
        return Some(format!(
            "llama-resident layout too foreign ({} of {} bytes would need a canonical upload)",
            plan.index_bytes, plan.total_bytes
        ));
    }
    if plan.index_bytes > 0 && !has_possession_index(device_id) {
        return Some("canonical fallback needs the host possession index".into());
    }
    None
}

/// A `load_llama` failure that a RAW canonical upload can recover from. The llama-resident layout
/// can't back the zero-dup gather (the tier's tensors aren't resident — e.g. the shared inference
/// card swapped models on a mixed rig), so this tier reports ~100% foreign bytes. `load_raw` reads
/// the canonical GGUF bytes directly, independent of what llama holds, so it always produces a
/// correct walk. NOT a GPU fault (OOM / illegal address / poisoned context) — those must NOT
/// re-upload (the fault/OOM paths handle them); only the pure layout mismatch is recoverable here.
fn is_llama_layout_fallback(msg: &str) -> bool {
    msg.contains("llama-resident layout too foreign")
}

impl PomGpuMiner {
    /// Load the mining model's GGUF into candle on a specific CUDA device, build the gather
    /// index, load the kernel.
    pub fn load(gguf_path: &str, device_id: usize) -> candle_core::Result<Self> {
        let device = Device::new_cuda(device_id)?;
        let cuda = match &device {
            Device::Cuda(c) => c.clone(),
            _ => return Err(candle_core::Error::Msg("PoM GPU: not a CUDA device".into())),
        };
        let stream = cuda.cuda_stream();
        bind_device_ctx(&stream)?; // multi-GPU: bind this device's context before raw uploads

        let mut file = std::fs::File::open(gguf_path).map_err(candle_core::Error::wrap)?;
        let content = gguf_file::Content::read(&mut file)?;
        let mut names: Vec<String> = content.tensor_infos.keys().cloned().collect();
        names.sort(); // canonical order — matches pom-rt-builder / the node R_T

        let mut tensors: Vec<QTensor> = Vec::with_capacity(names.len());
        let mut bases: Vec<u64> = Vec::new();
        let mut prefix: Vec<u64> = vec![0];
        for name in &names {
            let qt = content.tensor(&mut file, name, &device)?;
            let chunks = (qt.storage_size_in_bytes() / CHUNK_BYTES) as u64;
            if chunks == 0 {
                tensors.push(qt);
                continue;
            }
            bases.push(qt.device_ptr()? as usize as u64);
            prefix.push(prefix.last().unwrap() + chunks);
            tensors.push(qt);
        }
        let n_total_chunks = *prefix.last().unwrap();
        if n_total_chunks == 0 {
            return Err(candle_core::Error::Msg("PoM GPU: model produced 0 chunks".into()));
        }

        let bases_dev = stream.clone_htod(&bases).map_err(candle_core::Error::wrap)?;
        let prefix_dev = stream.clone_htod(&prefix).map_err(candle_core::Error::wrap)?;
        // Warm the module cache so mine() never compiles on the hot path.
        let _ = load_walk_func(&cuda, "pom_mine_v4_seeded")?;

        Ok(Self {
            cuda,
            stream,
            bases_dev,
            prefix_dev,
            t_count: bases.len() as u32,
            n_total_chunks,
            v4_ncf_lut: OnceLock::new(),
            v5_pad: Mutex::new(None),
            v4_snippet_folds: Mutex::new(None),
            v4_tile_addrs: Mutex::new(None),
            v5_contig_base: OnceLock::new(),
            v5_lockstep_ok: OnceLock::new(),
            v5_host_prefix: Mutex::new(None),
            _tensors: tensors,
            _shared: Vec::new(),
            _uploads: Vec::new(),
        })
    }

    /// Standalone walk source: upload the mining model's RAW GGUF bytes to `device_id` (canonical
    /// name-sorted order) and gather over our own device copies. Unlike `load` (candle QTensor
    /// parse), this only reads the GGUF header for each tensor's offset/size and uploads the
    /// bytes verbatim — so it works for ANY architecture, including the H4 llama-only archs
    /// (Qwen3.5-hybrid-SSM / GLM-4 / EXAONE-4 / Kimi-Linear-MoE) that candle has no loader for.
    /// Used on mining-only GPUs (multi-GPU rigs) and whenever llama's resident layout is not
    /// byte-compatible — the uploaded bytes ARE the canonical on-disk bytes, so no byte-gate is
    /// needed here (the N-guard in `ensure_installed_inner` still cross-checks the host index).
    pub fn load_raw(gguf_path: &str, device_id: usize) -> candle_core::Result<Self> {
        let device = Device::new_cuda(device_id)?;
        let cuda = match &device {
            Device::Cuda(c) => c.clone(),
            _ => return Err(candle_core::Error::Msg("PoM GPU: not a CUDA device".into())),
        };
        let stream = cuda.cuda_stream();
        bind_device_ctx(&stream)?; // multi-GPU: bind this device's context before raw uploads

        let mut file = std::fs::File::open(gguf_path).map_err(candle_core::Error::wrap)?;
        let meta = crate::gguf::GgufMeta::read(&mut file)
            .map_err(|e| candle_core::Error::Msg(format!("PoM GPU: GGUF header parse failed: {e}")))?;
        let names = meta.sorted_names(); // canonical order — matches pom-rt-builder / the node R_T

        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        // ONE device allocation holding the canonical stream: every tensor's whole 32-byte chunks back
        // to back in name order, exactly the bytes the per-tensor uploads used to hold (same VRAM).
        // A contiguous blob lets the lock-step v5 walk address tile t directly (no segment lookup).
        let n_total_chunks: u64 = names.iter().map(|n| meta.tensors[n].nbytes / CHUNK_BYTES as u64).sum();
        if n_total_chunks == 0 {
            return Err(candle_core::Error::Msg("PoM GPU: model produced 0 chunks".into()));
        }
        let blob = unsafe { stream.alloc::<u8>((n_total_chunks * CHUNK_BYTES as u64) as usize) }
            .map_err(candle_core::Error::wrap)?;
        let blob_ptr = blob.device_ptr(&stream).0 as u64;
        let mut bases: Vec<u64> = Vec::with_capacity(names.len());
        let mut prefix: Vec<u64> = Vec::with_capacity(names.len() + 1);
        prefix.push(0);
        // Double-buffered pinned host staging overlaps disk/page-cache reads with async PCIe HtoD DMA
        // and eliminates ~300-600 per-tensor stream.synchronize() stalls on multi-GPU rigs.
        const STAGE_BYTES: usize = 16 * 1024 * 1024;
        let pinned_pair = if !low_ram() {
            match (PinnedStaging::alloc(STAGE_BYTES), PinnedStaging::alloc(STAGE_BYTES)) {
                (Some(a), Some(b)) => Some([a, b]),
                _ => None,
            }
        } else {
            None
        };
        if let Some(mut bufs) = pinned_pair {
            use candle_core::cuda_backend::cudarc::driver::{result, sys};
            let mut inflight: [Option<candle_core::cuda_backend::cudarc::driver::CudaEvent>; 2] = [None, None];
            let mut slot = 0usize;
            for name in &names {
                let t = &meta.tensors[name];
                let chunks = t.nbytes / CHUNK_BYTES as u64;
                if chunks == 0 {
                    continue;
                }
                let tensor_bytes = chunks * CHUNK_BYTES as u64;
                let tensor_dst = blob_ptr + *prefix.last().unwrap() * CHUNK_BYTES as u64;
                let mut copied: u64 = 0;
                while copied < tensor_bytes {
                    let take = ((tensor_bytes - copied) as usize).min(STAGE_BYTES);
                    if let Some(ev) = inflight[slot].take() {
                        ev.synchronize().map_err(candle_core::Error::wrap)?;
                    }
                    let slice = &mut bufs[slot].as_mut_slice()[..take];
                    crate::pom::read_exact_at(&file, slice, meta.tensor_data_offset + t.offset + copied)
                        .map_err(candle_core::Error::wrap)?;
                    unsafe {
                        result::memcpy_htod_async(tensor_dst + copied, slice, stream.cu_stream())
                    }
                    .map_err(candle_core::Error::wrap)?;
                    inflight[slot] = Some(
                        stream
                            .record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                            .map_err(candle_core::Error::wrap)?,
                    );
                    slot ^= 1;
                    copied += take as u64;
                }
                bases.push(tensor_dst);
                prefix.push(prefix.last().unwrap() + chunks);
            }
            stream.synchronize().map_err(candle_core::Error::wrap)?;
        } else {
            let mut host_buf: Vec<u8> = Vec::new();
            for name in &names {
                let t = &meta.tensors[name];
                let chunks = t.nbytes / CHUNK_BYTES as u64;
                if chunks == 0 {
                    continue;
                }
                let len = (chunks * CHUNK_BYTES as u64) as usize;
                host_buf.resize(len, 0);
                crate::pom::read_exact_at(&file, &mut host_buf, meta.tensor_data_offset + t.offset)
                    .map_err(candle_core::Error::wrap)?;
                let at = blob_ptr + *prefix.last().unwrap() * CHUNK_BYTES as u64;
                unsafe {
                    candle_core::cuda_backend::cudarc::driver::result::memcpy_htod_async(at, &host_buf[..len], stream.cu_stream())
                }
                .map_err(candle_core::Error::wrap)?;
                stream.synchronize().map_err(candle_core::Error::wrap)?; // host_buf is reused for the next tensor
                bases.push(at);
                prefix.push(prefix.last().unwrap() + chunks);
            }
        }
        let uploads: Vec<CudaSlice<u8>> = vec![blob];
        info!(
            "PoM raw gather: {} tensors uploaded as one contiguous canonical blob, N={} chunks (candle-free, arch-agnostic)",
            bases.len(),
            n_total_chunks
        );

        let bases_dev = stream.clone_htod(&bases).map_err(candle_core::Error::wrap)?;
        let prefix_dev = stream.clone_htod(&prefix).map_err(candle_core::Error::wrap)?;
        let _ = load_walk_func(&cuda, "pom_mine_v4_seeded")?;

        Ok(Self {
            cuda,
            stream,
            bases_dev,
            prefix_dev,
            t_count: bases.len() as u32,
            n_total_chunks,
            v4_ncf_lut: OnceLock::new(),
            v5_pad: Mutex::new(None),
            v4_snippet_folds: Mutex::new(None),
            v4_tile_addrs: Mutex::new(None),
            v5_contig_base: OnceLock::new(),
            v5_lockstep_ok: OnceLock::new(),
            v5_host_prefix: Mutex::new(None),
            _tensors: Vec::new(),
            _shared: Vec::new(),
            _uploads: uploads,
        })
    }

    /// Zero-dup load (Option C): build the gather over the SAME canonical name-sorted layout as
    /// `R_T`, but for each tensor reuse the inference engine's resident VRAM buffer when it holds
    /// it quantized (`shared`, the big matrices) instead of loading a second copy. Only the
    /// dequantized-in-inference tensors (token_embd, norms) are read raw here — small. `device`
    /// MUST be the same candle device the `shared` tensors live on (pointers are context-bound).
    pub fn load_shared(
        gguf_path: &str,
        device: &Device,
        shared: &std::collections::HashMap<String, Arc<QTensor>>,
    ) -> candle_core::Result<Self> {
        let cuda = match device {
            Device::Cuda(c) => c.clone(),
            _ => return Err(candle_core::Error::Msg("PoM GPU: shared load requires a CUDA device".into())),
        };
        let stream = cuda.cuda_stream();
        bind_device_ctx(&stream)?; // multi-GPU: bind this device's context before raw uploads

        let mut file = std::fs::File::open(gguf_path).map_err(candle_core::Error::wrap)?;
        let content = gguf_file::Content::read(&mut file)?;
        let mut names: Vec<String> = content.tensor_infos.keys().cloned().collect();
        names.sort(); // canonical order — must match pom-rt-builder / the node R_T

        let mut raw: Vec<QTensor> = Vec::new();
        let mut kept_shared: Vec<Arc<QTensor>> = Vec::new();
        let mut bases: Vec<u64> = Vec::new();
        let mut prefix: Vec<u64> = vec![0];
        let mut shared_hits = 0usize;
        for name in &names {
            let (ptr, chunks) = if let Some(qt) = shared.get(name) {
                // Matrix already resident for inference → reuse its buffer (zero dup).
                let c = (qt.storage_size_in_bytes() / CHUNK_BYTES) as u64;
                let p = qt.device_ptr()? as usize as u64;
                kept_shared.push(qt.clone());
                shared_hits += 1;
                (p, c)
            } else {
                // Dequantized-in-inference (token_embd, norms): read the raw quantized bytes.
                let qt = content.tensor(&mut file, name, device)?;
                let c = (qt.storage_size_in_bytes() / CHUNK_BYTES) as u64;
                if c == 0 {
                    raw.push(qt);
                    continue;
                }
                let p = qt.device_ptr()? as usize as u64;
                raw.push(qt);
                (p, c)
            };
            if chunks == 0 {
                continue;
            }
            bases.push(ptr);
            prefix.push(prefix.last().unwrap() + chunks);
        }
        let n_total_chunks = *prefix.last().unwrap();
        if n_total_chunks == 0 {
            return Err(candle_core::Error::Msg("PoM GPU: shared load produced 0 chunks".into()));
        }
        info!(
            "PoM zero-dup gather: {} shared tensors, {} raw-loaded, N={} chunks",
            shared_hits,
            raw.len(),
            n_total_chunks
        );

        let bases_dev = stream.clone_htod(&bases).map_err(candle_core::Error::wrap)?;
        let prefix_dev = stream.clone_htod(&prefix).map_err(candle_core::Error::wrap)?;
        let _ = load_walk_func(&cuda, "pom_mine_v4_seeded")?;

        Ok(Self {
            cuda,
            stream,
            bases_dev,
            prefix_dev,
            t_count: bases.len() as u32,
            n_total_chunks,
            v4_ncf_lut: OnceLock::new(),
            v5_pad: Mutex::new(None),
            v4_snippet_folds: Mutex::new(None),
            v4_tile_addrs: Mutex::new(None),
            v5_contig_base: OnceLock::new(),
            v5_lockstep_ok: OnceLock::new(),
            v5_host_prefix: Mutex::new(None),
            _tensors: raw,
            _shared: kept_shared,
            _uploads: Vec::new(),
        })
    }

    /// Phase-2 canonical gather over the IN-PROCESS llama.cpp engine (candle hosts nothing): walk
    /// the canonical (name-sorted) GGUF tensor list, and for EACH canonical tensor pick its source —
    /// llama's on-device copy (zero-dup, byte-identity proven by tools/llama_zerodup_spike), llama's
    /// host (CPU) copy (small device upload), or, when llama repacked/duplicated/dropped it (e.g.
    /// Gemma materialises a separate `output.weight` from its tied embeddings), the canonical bytes
    /// from the possession index. This keeps the big matrices zero-dup while patching only the
    /// repacked tensors, so a repacking arch fits ONE resident copy (walk + inference) instead of a
    /// full second raw copy. candle's CudaDevice here is pure CUDA plumbing (context/stream/kernel).
    pub fn load_llama(gguf: &str, device_id: usize) -> candle_core::Result<Self> {
        let device = Device::new_cuda(device_id)?;
        let cuda = match &device {
            Device::Cuda(c) => c.clone(),
            _ => return Err(candle_core::Error::Msg("PoM GPU: not a CUDA device".into())),
        };
        let stream = cuda.cuda_stream();
        bind_device_ctx(&stream)?; // multi-GPU: bind this device's context before raw uploads/byte-gate
        let ts = crate::llama_engine::tensors_for(device_id)
            .ok_or_else(|| candle_core::Error::Msg("PoM GPU: llama engine tensors unavailable".into()))?;
        let canonical = canonical_tensor_list(gguf)
            .ok_or_else(|| candle_core::Error::Msg("PoM GPU: canonical GGUF tensor list unreadable".into()))?;
        let plan = plan_canonical_gather(&canonical, &ts);
        if plan.exceeds_upload_budget() {
            return Err(candle_core::Error::Msg(format!(
                "PoM GPU: llama-resident layout too foreign — {} of {} bytes need a canonical upload",
                plan.index_bytes, plan.total_bytes
            )));
        }
        // Possession index backs the FromIndex uploads (repacked tensors) and the byte gate below.
        let idx_owner = crate::pom::active_index_for(device_id as u32);
        let idx_ref =
            idx_owner.as_deref().map(|(index, _)| index).or_else(|| crate::pom::active_index().map(|(i, _)| i));
        if plan.index_bytes > 0 && idx_ref.is_none() {
            return Err(candle_core::Error::Msg("PoM GPU: canonical fallback needs the host possession index".into()));
        }
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        let mut bases: Vec<u64> = Vec::new();
        let mut prefix: Vec<u64> = vec![0];
        let mut uploads: Vec<CudaSlice<u8>> = Vec::new();
        // Canonical layout (patch 0007): the engine placed the weights as the walk's canonical stream in
        // one buffer. Valid only if it spans exactly this model's chunks and every device tensor sits
        // at its canonical offset; then host/index tensors are written into their holes and the whole
        // gather is one contiguous range (the lock-step v5 walk applies).
        // A device tensor the engine placed outside its stream range (a padded tensor whose following
        // bytes would not be safe padding gets its own copy) is copied into the reserved hole below.
        let canon_blob = crate::llama_engine::canonical_blob_for(device_id).filter(|&(_, len)| {
            let ok = len == plan.entries.iter().map(|(nb, _)| (*nb / CHUNK_BYTES) as u64 * CHUNK_BYTES as u64).sum::<u64>();
            if !ok {
                log::warn!("PoM[gpu{}]: engine canonical stream length does not match the gather plan — using the segmented gather", device_id);
            }
            ok
        });
        let canon_at = |chunk: u64| canon_blob.map(|(base, _)| base + chunk * CHUNK_BYTES as u64);
        if let Some((base, len)) = canon_blob {
            info!("PoM[gpu{}]: engine weights in canonical layout ({} MiB at {:#x}) — contiguous zero-dup walk", device_id, len >> 20, base);
        }
        for (nbytes, source) in &plan.entries {
            let chunks = (nbytes / CHUNK_BYTES) as u64;
            if chunks == 0 {
                continue;
            }
            let base = match source {
                GatherSource::DevicePtr(p) => match canon_at(*prefix.last().unwrap()) {
                    Some(at) if at != *p => {
                        let len = (chunks * CHUNK_BYTES as u64) as usize;
                        unsafe {
                            candle_core::cuda_backend::cudarc::driver::result::memcpy_dtod_async(at, *p, len, stream.cu_stream())
                        }
                        .map_err(candle_core::Error::wrap)?;
                        at
                    }
                    _ => *p,
                },
                GatherSource::HostPtr(p) => {
                    // Host-resident in ggml (CPU buffer): the walk needs device memory — upload our
                    // own copy of the raw bytes (identical to the GGUF bytes, same as the pointer).
                    let host: &[u8] = unsafe { std::slice::from_raw_parts(*p as *const u8, *nbytes) };
                    if let Some(at) = canon_at(*prefix.last().unwrap()) {
                        // canonical layout (patch 0007): write it into its reserved hole instead
                        let len = (chunks * CHUNK_BYTES as u64) as usize;
                        unsafe {
                            candle_core::cuda_backend::cudarc::driver::result::memcpy_htod_async(at, &host[..len], stream.cu_stream())
                        }
                        .map_err(candle_core::Error::wrap)?;
                        at
                    } else {
                        let dev = stream.clone_htod(host).map_err(candle_core::Error::wrap)?;
                        let ptr = dev.device_ptr(&stream).0 as u64;
                        uploads.push(dev);
                        ptr
                    }
                }
                GatherSource::FromIndex => {
                    // llama repacked this tensor — upload its canonical bytes from the possession
                    // index in bulk (one pread per overlapped tensor instead of per 32 B chunk).
                    let idx = idx_ref.unwrap();
                    let start = *prefix.last().unwrap();
                    let mut buf = vec![0u8; chunks as usize * CHUNK_BYTES];
                    idx.read_chunks_into(start, &mut buf);
                    if let Some(at) = canon_at(start) {
                        unsafe {
                            candle_core::cuda_backend::cudarc::driver::result::memcpy_htod_async(at, buf.as_slice(), stream.cu_stream())
                        }
                        .map_err(candle_core::Error::wrap)?;
                        stream.synchronize().map_err(candle_core::Error::wrap)?; // `buf` drops at end of arm
                        at
                    } else {
                        let dev = stream.clone_htod(buf.as_slice()).map_err(candle_core::Error::wrap)?;
                        let ptr = dev.device_ptr(&stream).0 as u64;
                        uploads.push(dev);
                        ptr
                    }
                }
            };
            bases.push(base);
            prefix.push(prefix.last().unwrap() + chunks);
        }
        // Drain any async DevicePtr/HostPtr canonical hole copies before validating the gather.
        stream.synchronize().map_err(candle_core::Error::wrap)?;
        let n_total_chunks = *prefix.last().unwrap();
        if n_total_chunks == 0 {
            return Err(candle_core::Error::Msg("PoM GPU: llama engine produced 0 chunks".into()));
        }
        info!(
            "PoM llama canonical gather: {} tensors ({} zero-dup, {} host uploads, {} index uploads{}), N={} chunks",
            bases.len(),
            plan.zero_dup,
            plan.host_uploads,
            plan.index_uploads.len(),
            if plan.index_uploads.is_empty() {
                String::new()
            } else {
                format!(": {}", plan.index_uploads.iter().take(4).cloned().collect::<Vec<_>>().join(", "))
            },
            n_total_chunks
        );
        let bases_dev = stream.clone_htod(&bases).map_err(candle_core::Error::wrap)?;
        let prefix_dev = stream.clone_htod(&prefix).map_err(candle_core::Error::wrap)?;
        let t_count = bases.len() as u32;
        // BYTE GATE (consensus safety): validate the ENTIRE walked byte stream against the host
        // possession index. Fast path: hash every 32 B chunk in VRAM on the GPU (`pom_verify_level12_b3`)
        // and fold the level-12 hashes to `gpu_r_t == idx.r_t` (~30-50 ms, zero disk re-read, zero
        // multi-GiB DtoH transfer). Any mismatch (or older fatbin without the kernel) falls back to
        // the slab-by-slab byte compare to pinpoint the exact bad chunk.
        if let Some(idx) = idx_ref {
            if idx.n_chunks == n_total_chunks {
                let mut gpu_verified = false;
                if n_total_chunks > 4096 {
                    if let Ok(verify_fn) = load_walk_func(&cuda, "pom_verify_level12_b3") {
                        let t_gate = std::time::Instant::now();
                        let n_groups = n_total_chunks.div_ceil(4096);
                        if let Ok(out_dev) = unsafe { stream.alloc::<u32>((n_groups * 8) as usize) } {
                            let mut b = verify_fn.builder();
                            b.arg(&bases_dev)
                                .arg(&prefix_dev)
                                .arg(&t_count)
                                .arg(&n_total_chunks)
                                .arg(&out_dev);
                            let launched = unsafe {
                                b.launch(LaunchConfig {
                                    grid_dim: (n_groups as u32, 1, 1),
                                    block_dim: (512, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                            };
                            if launched.is_ok() {
                                if let Ok(words) = stream.clone_dtoh(&out_dev) {
                                    let level12: Vec<[u8; 32]> = words
                                        .chunks_exact(8)
                                        .map(|w| {
                                            let mut h = [0u8; 32];
                                            for (k, &v) in w.iter().enumerate() {
                                                h[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
                                            }
                                            h
                                        })
                                        .collect();
                                    let height = idx.total_levels.saturating_sub(1);
                                    let gpu_r_t = crate::pom::fold_levels(&level12, height.saturating_sub(12));
                                    if gpu_r_t == idx.r_t {
                                        gpu_verified = true;
                                        info!(
                                            "PoM llama byte gate (GPU BLAKE3): all {} canonical chunks match R_T in {:.0} ms.",
                                            n_total_chunks,
                                            t_gate.elapsed().as_secs_f64() * 1000.0
                                        );
                                    } else {
                                        log::warn!(
                                            "PoM llama GPU BLAKE3 byte gate root mismatch — running byte-by-byte compare to pinpoint bad chunk…"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                if !gpu_verified {
                    use candle_core::cuda_backend::cudarc::driver::result as cures;
                    const GATE_SLAB_CHUNKS: u64 = (8 * 1024 * 1024 / CHUNK_BYTES) as u64;
                    let mut got = vec![0u8; (GATE_SLAB_CHUNKS * CHUNK_BYTES as u64) as usize];
                    let mut want = vec![0u8; got.len()];
                    for j in 0..bases.len() {
                        let mut off = prefix[j];
                        while off < prefix[j + 1] {
                            let chunks = GATE_SLAB_CHUNKS.min(prefix[j + 1] - off);
                            let bytes = (chunks * CHUNK_BYTES as u64) as usize;
                            let dev_addr = bases[j] + (off - prefix[j]) * CHUNK_BYTES as u64;
                            unsafe {
                                cures::memcpy_dtoh_sync(&mut got[..bytes], dev_addr).map_err(candle_core::Error::wrap)?
                            };
                            idx.read_chunks_into(off, &mut want[..bytes]);
                            if got[..bytes] != want[..bytes] {
                                let byte = got[..bytes].iter().zip(&want[..bytes]).position(|(a, b)| a != b).unwrap_or(0);
                                let bad_chunk = off + (byte / CHUNK_BYTES) as u64;
                                return Err(candle_core::Error::Msg(format!(
                                    "PoM llama byte gate FAILED at chunk {bad_chunk} — llama-resident bytes differ from the GGUF; refusing to mine"
                                )));
                            }
                            off += chunks;
                        }
                    }
                    info!(
                        "PoM llama byte gate: all {} canonical chunks match the host index byte-for-byte.",
                        n_total_chunks
                    );
                }
            }
        }
        let _ = load_walk_func(&cuda, "pom_mine_v4_seeded")?;
        Ok(Self {
            cuda,
            stream,
            bases_dev,
            prefix_dev,
            t_count,
            n_total_chunks,
            v4_ncf_lut: OnceLock::new(),
            v5_pad: Mutex::new(None),
            v4_snippet_folds: Mutex::new(None),
            v4_tile_addrs: Mutex::new(None),
            v5_contig_base: OnceLock::new(),
            v5_lockstep_ok: OnceLock::new(),
            v5_host_prefix: Mutex::new(None),
            _tensors: Vec::new(),
            _shared: Vec::new(),
            _uploads: uploads,
        })
    }

    pub fn n_chunks(&self) -> u64 {
        self.n_total_chunks
    }

    /// Which v4 walk kernel this device will actually run: "tensor-core" or "classic".
    /// Resolves the full gate (capability + walk-image contents + the runtime stub probe), so it
    /// is the honest answer — not just what the card could do in principle. Logged at startup so
    /// a silent fallback is visible in the log instead of only in the hashrate.
    pub fn v4_walk_kind(&self) -> &'static str {
        let n_tiles = self.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        if n_tiles == 0 {
            return "classic";
        }
        let pph = [0u8; 32];
        let p = crate::pom::pph_words_for_era(&pph, true);
        let s = crate::pom::pph_words_v4(&pph);
        let k = crate::pom_v4::POM_V4_K as u32;
        if bind_device_ctx(&self.stream).is_err() {
            return "classic";
        }
        self.v4_backend(n_tiles, k, &p, &s, 0).label()
    }

    /// Resolve the actual executable path after applying tune policy, environment overrides,
    /// architecture/image gates, and runtime stub probes. Dispatch and VRAM sizing must use this
    /// same answer; inferring scratch cost from a cached tune alone can under-budget chase offsets.
    fn v4_backend(&self, n_tiles: u64, k: u32, p: &[u64; 4], s: &[u64; 4], timestamp: u64) -> V4Backend {
        let tune = v4_tune_for(self.stream.context().ordinal() as u32);
        let ncf_wanted = tune.map_or_else(|| self.v4_ncf_default(), |t| t.ncf);
        let tc_wanted = tune.map_or(true, |t| t.tc);
        if ncf_wanted && self.v4_ncf_usable(n_tiles, k, p, s, timestamp) {
            V4Backend::Chaseless
        } else if let Some(sidecar) = tune.and_then(V4Tune::sidecar_backend) {
            if self.v4_sidecar_usable(sidecar, n_tiles, k, p, s, timestamp) {
                sidecar
            } else if tc_wanted && self.v4_tc_usable(n_tiles, k, p, s, timestamp) {
                V4Backend::TensorCore
            } else {
                V4Backend::Classic
            }
        } else if tc_wanted && self.v4_tc_usable(n_tiles, k, p, s, timestamp) {
            V4Backend::TensorCore
        } else {
            V4Backend::Classic
        }
    }

    /// Diagnostic: launch the tensor-core walk ONCE with an always-win target, bypassing the
    /// capability/image gate, and report whether it produced a result. `false` means the loaded
    /// image's tensor-core entry point is the empty sub-sm_80 stub (or absent) on this card — the exact
    /// condition that used to mine nothing at a hugely inflated hashrate.
    pub fn v4_tc_kernel_is_real(&self) -> bool {
        let n_tiles = self.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        if n_tiles == 0 || bind_device_ctx(&self.stream).is_err() {
            return false;
        }
        let pph = [0u8; 32];
        let p = crate::pom::pph_words_for_era(&pph, true);
        let s = crate::pom::pph_words_v4(&pph);
        self.v4_tc_probe(n_tiles, crate::pom_v4::POM_V4_K as u32, &p, &s, 0).unwrap_or(false)
    }

    /// v4 (relaunch) grind: one CUDA block of 32 threads per nonce over `[start, start + batch)`.
    /// Byte-exact mirror of `pom_v4::v4_walk` on the GPU. Returns the lowest winning nonce
    /// (`era_pow_fold(fold64(v4_state_root(S_K))) <= target`), or None. Dynamic shared = 2 KB
    /// (one 1 KB tile + fold scratch). The v4 SEED uses the v4 pph salt; the POW fold stays H3.
    /// Build-once the PoM v5 context pad for (`pad_seed`, `n_pad`) and the v5 gather map (the base
    /// bases/prefix with the GPU-filled pad appended as one extra segment). Stable per model/tier/R_T,
    /// so memoized in `self.v5_pad`. `k_pad` = pad-step count (`pom_v5::v5_pad_steps`).
    fn v5_pad(&self, pad_seed: &[u8; 32], n_pad: u64, k_pad: u32) -> candle_core::Result<Arc<V5Pad>> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        let mut slot = self.v5_pad.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(p) = slot.as_ref() {
            if p.seed == *pad_seed && p.n_pad == n_pad && p.k_pad == k_pad {
                return Ok(Arc::clone(p));
            }
            // Model/tier/R_T changed on this miner: drop the stale pad before filling the new one.
            if slot.take().is_some() {
                self.stream.synchronize().map_err(candle_core::Error::wrap)?;
            }
        }
        if n_pad == 0 {
            return Err(candle_core::Error::Msg("PoM v5: zero pad tiles".into()));
        }
        // Device pad buffer: n_pad tiles * POM_V4_TILE_BYTES bytes, as u32 (8 u32 per 32-byte entry).
        // The pad competes with the inference KV cache for VRAM (the caller shrank the engine
        // context first); when it still does not fit, say so in a form the dispatcher recognises.
        let u32_len = (n_pad * crate::pom_v4::POM_V4_TILE_BYTES as u64 / 4) as usize;
        let need_mib = (u32_len as u64 * 4) >> 20;
        let free_mib = free_vram_mib();
        let pad_buf = unsafe { self.stream.alloc::<u32>(u32_len) }.map_err(|e| {
            candle_core::Error::Msg(format!("{PAD_ALLOC_ERR}: needs {need_mib} MiB, {free_mib} MiB free ({e})"))
        })?;
        // Fill on the GPU — byte-exact mirror of pom_v5::pad_entry_into, one thread per 32-byte entry.
        let words = crate::pom_v5::v5_pad_seed_words(pad_seed);
        let first: u64 = 0;
        let count: u64 = n_pad * crate::pom_v5::POM_V5_TILE_ENTRIES;
        let rounds: u32 = crate::pom_v5::POM_V5_P_ROUNDS;
        let fill_cfg = LaunchConfig {
            grid_dim: (((count + 255) / 256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let fill = load_walk_func(&self.cuda, "pom_v5_pad_fill")?;
        {
            let mut b = fill.builder();
            b.arg(&pad_buf)
                .arg(&first)
                .arg(&count)
                .arg(&words[0])
                .arg(&words[1])
                .arg(&words[2])
                .arg(&words[3])
                .arg(&rounds);
            unsafe {
                b.launch(fill_cfg).map_err(candle_core::Error::wrap)?;
            }
        }
        self.stream.synchronize().map_err(candle_core::Error::wrap)?;
        // Append the pad as ONE extra gather segment after the weight tiles. prefix counts CHUNKS.
        // The pad MUST begin exactly at the end of the last FULL weight tile (n_tiles * TILE_CHUNKS)
        // so a pad offset `off` in [n_tiles, n_tiles+n_pad) resolves — via idx = off*TILE_CHUNKS+lane
        // in v4_load_tile — into the pad segment. A model whose chunk count is not a whole number of
        // tiles has a partial trailing tile that the walk never reads (off < n_tiles); drop it from
        // the gather map so the prefix stays monotonic and the pad starts on the tile boundary.
        let pad_ptr = pad_buf.device_ptr(&self.stream).0 as u64;
        let mut bases: Vec<u64> = self.stream.clone_dtoh(&self.bases_dev).map_err(candle_core::Error::wrap)?;
        let mut prefix: Vec<u64> = self.stream.clone_dtoh(&self.prefix_dev).map_err(candle_core::Error::wrap)?;
        let n_tiles = self.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        let weight_chunks = n_tiles * crate::pom_v4::POM_V4_TILE_CHUNKS;
        v5_trim_weights(&mut bases, &mut prefix, weight_chunks);
        bases.push(pad_ptr);
        let total_chunks = weight_chunks + n_pad * crate::pom_v4::POM_V4_TILE_CHUNKS;
        prefix.push(total_chunks);
        let t_count = bases.len() as u32;
        if t_count as u64 > u16::MAX as u64 {
            return Err(candle_core::Error::Msg("PoM v5: more segments than the u16 LUT can index".into()));
        }
        // Chaseless (ncf) segment LUT over the padded layout — identical construction to
        // `v4_ncf_lut`, but spanning `total_chunks` so pad offsets resolve to the pad segment.
        let mut sh = 0u32;
        while (total_chunks >> sh) > 16384 {
            sh += 1;
        }
        let nbuck = (total_chunks >> sh) as usize + 1;
        let mut lut = vec![0u16; nbuck];
        let mut lo = 0usize;
        for (bk, e) in lut.iter_mut().enumerate() {
            let idx = (bk as u64) << sh;
            while lo + 1 < prefix.len() && prefix[lo + 1] <= idx {
                lo += 1;
            }
            *e = lo as u16;
        }
        let lut = Arc::new(self.stream.clone_htod(&lut).map_err(candle_core::Error::wrap)?);
        let bases_dev = self.stream.clone_htod(&bases).map_err(candle_core::Error::wrap)?;
        let prefix_dev = self.stream.clone_htod(&prefix).map_err(candle_core::Error::wrap)?;
        let inv_p = u64::MAX / n_pad;
        let pad = Arc::new(V5Pad { seed: *pad_seed, _pad_buf: pad_buf, bases_dev, prefix_dev, t_count, n_pad, k_pad, inv_p, lut, lut_sh: sh, folds: Mutex::new(None), folds_checked: Mutex::new(None) });
        log::info!("PoM v5: {} MiB context pad filled ({} tiles, {} pad steps)", need_mib, n_pad, k_pad);
        *slot = Some(Arc::clone(&pad));
        Ok(pad)
    }

    /// Drops this miner's context pad (an inference needs the VRAM back); the next v5 grind refills.
    fn drop_v5_pad(&self) -> bool {
        let taken = self.v5_pad.lock().unwrap_or_else(|p| p.into_inner()).take().is_some();
        if taken {
            let _ = self.stream.synchronize();
        }
        taken
    }

    /// Pre-gate v4 grind (no context pad). Thin wrapper over [`Self::mine_v4_impl`].
    pub fn mine_v4(
        &self,
        pre_pow_hash: &[u8; 32],
        timestamp: u64,
        target_le: &[u8; 32],
        start: u64,
        batch: u64,
        h10_era: bool,
        h14_era: bool,
    ) -> candle_core::Result<Option<u64>> {
        self.mine_v4_impl(pre_pow_hash, timestamp, target_le, start, batch, h10_era, h14_era, None)
    }

    /// Base address of weight tile 0 when the gather is one contiguous range (see `v5_contig_base`).
    fn v5_contiguous_base(&self) -> Option<u64> {
        *self.v5_contig_base.get_or_init(|| {
            let bases: Vec<u64> = self.stream.clone_dtoh(&self.bases_dev).ok()?;
            let prefix: Vec<u64> = self.stream.clone_dtoh(&self.prefix_dev).ok()?;
            let b0 = *bases.first()?;
            let contiguous = bases.iter().zip(prefix.iter()).all(|(&b, &p)| b == b0 + p * CHUNK_BYTES as u64);
            // tile t must be 16-byte aligned for cp.async; the canonical stream keeps 32-byte chunks
            (contiguous && b0 % 16 == 0).then_some(b0)
        })
    }

    /// Launch the lock-step v5 walk (`pom_mine_v5_lockstep_seeded`) over `batch` nonces whose seeds
    /// are already in `h10_seeds`. `winner` receives the lowest winning batch index.
    #[allow(clippy::too_many_arguments)]
    fn launch_v5_lockstep(
        &self,
        wbase: u64,
        n_tiles: u64,
        pad: &V5Pad,
        p: &[u64; 4],
        t: &[u64; 4],
        batch: u64,
        h10_seeds: &CudaSlice<u64>,
        winner: &mut CudaSlice<u64>,
        nl: u64,
    ) -> candle_core::Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{sys, DevicePtr};
        // A table layout runs only over a table that was checked entry by entry. Without one (a new pad whose table
        // cannot be built or does not verify) it is replaced by a layout that passed its own cross-check on this card:
        // its twin without the table, else an established layout.
        let folds = if matches!(nl, 82 | 83 | 84 | 85 | 86) { self.v5_lockstep_folds(wbase, n_tiles, pad) } else { None };
        let nl = if matches!(nl, 82 | 83 | 84 | 85 | 86) && folds.is_none() {
            let passed = v5_lockstep_passed(self.stream.context().ordinal() as u32, None);
            match [nl - 32, 35, 34, 21, 22, 20, 18, 4, 2].into_iter().find(|v| passed.contains(v)) {
                Some(v) => {
                    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        log::warn!("PoM v5: no checked fold table for this pad; layout {} runs as layout {}", nl, v);
                    }
                    v
                }
                None => candle_core::bail!("PoM v5 layout {nl} has no checked fold table and no cross-checked layout to replace it"),
            }
        } else {
            nl
        };
        let (kernel, nonces_per_block, block_threads, shared_mem_bytes, max_smem_carveout, uses_host) = match nl {
            2 => ("pom_mine_v5_lockstep2_seeded", 2u64, 32u32, 2u32 * 3 * 1024, false, false),
            4 => ("pom_mine_v5_lockstep_seeded", 4u64, 32u32, 4u32 * 3 * 1024, false, false),
            18 => ("pom_mine_v5_inplace2_seeded", 2u64, 32u32, 2u32 * 2 * 1024, false, false),
            20 => ("pom_mine_v5_inplace4_seeded", 4u64, 32u32, 4u32 * 2 * 1024, false, false),
            21 => ("pom_mine_v5_inplace5_ldsm_seeded", 20u64, 128u32, 40u32 * 1024, true, false),
            22 => ("pom_mine_v5_inplace6_ldsm_seeded", 24u64, 128u32, 48u32 * 1024, true, false),
            34 => ("pom_mine_v5_inplace2_ldsm_w2_seeded", 4u64, 64u32, 8u32 * 1024, true, false),
            35 => ("pom_mine_v5_inplace3_ldsm_w4_seeded", 12u64, 128u32, 24u32 * 1024, true, false),
            // Same layouts as 34 / 35 / 21 / 22 with the scramble's last stage as two products ("ms": 50 / 51 / 53 / 54)
            // and, in addition, the snippet fold from the per-tile table ("msf": 82 / 83 / 85 / 86, one more argument).
            50 => ("pom_mine_v5_inplace2_ldsm_w2_ms_seeded", 4u64, 64u32, 8u32 * 1024, true, false),
            51 => ("pom_mine_v5_inplace3_ldsm_w4_ms_seeded", 12u64, 128u32, 24u32 * 1024, true, false),
            52 => ("pom_mine_v5_inplace4_ldsm_w4_ms_seeded", 16u64, 128u32, 32u32 * 1024, true, false),
            53 => ("pom_mine_v5_inplace5_ldsm_ms_seeded", 20u64, 128u32, 40u32 * 1024, true, false),
            54 => ("pom_mine_v5_inplace6_ldsm_ms_seeded", 24u64, 128u32, 48u32 * 1024, true, false),
            82 => ("pom_mine_v5_inplace2_ldsm_w2_msf_seeded", 4u64, 64u32, 8u32 * 1024, true, false),
            83 => ("pom_mine_v5_inplace3_ldsm_w4_msf_seeded", 12u64, 128u32, 24u32 * 1024, true, false),
            84 => ("pom_mine_v5_inplace4_ldsm_w4_msf_seeded", 16u64, 128u32, 32u32 * 1024, true, false),
            85 => ("pom_mine_v5_inplace5_ldsm_msf_seeded", 20u64, 128u32, 40u32 * 1024, true, false),
            86 => ("pom_mine_v5_inplace6_ldsm_msf_seeded", 24u64, 128u32, 48u32 * 1024, true, false),
            66 => ("pom_mine_v5_inplace2_ldsm_w2_host_seeded", 4u64, 64u32, 8u32 * 1024, true, true),
            67 => ("pom_mine_v5_inplace3_ldsm_w4_host_seeded", 12u64, 128u32, 24u32 * 1024, true, true),
            _ => candle_core::bail!("invalid PoM v5 launch variant {nl}"),
        };
        let (hbase, host_tiles): (u64, u32) = if uses_host {
            let guard = self.v5_host_prefix.lock().unwrap_or_else(|p| p.into_inner());
            match guard.as_ref() {
                Some(hp) => (hp.dev_ptr, hp.active_tiles),
                None => candle_core::bail!("PoM v5 host variant {nl} requires resident host prefix"),
            }
        } else {
            (0, 0)
        };
        let walk = load_walk_func(&self.cuda, kernel)?;
        if max_smem_carveout {
            let _ = walk.func.set_attribute(
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                100,
            );
            if shared_mem_bytes > 48000 {
                let _ = walk.func.set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    shared_mem_bytes as i32,
                );
            }
        }
        let pbase = pad._pad_buf.device_ptr(&self.stream).0 as u64;
        let k = crate::pom_v4::POM_V4_K as u32;
        let inv_n = u64::MAX / n_tiles;
        let cfg = LaunchConfig {
            grid_dim: (((batch + nonces_per_block - 1) / nonces_per_block) as u32, 1, 1),
            block_dim: (block_threads, 1, 1),
            shared_mem_bytes,
        };
        let mut b = walk.builder();
        b.arg(&wbase)
            .arg(&n_tiles)
            .arg(&pbase)
            .arg(&pad.n_pad);
        if uses_host {
            b.arg(&hbase).arg(&host_tiles);
        }
        b.arg(&k)
            .arg(&p[0])
            .arg(&p[1])
            .arg(&p[2])
            .arg(&p[3])
            .arg(&t[0])
            .arg(&t[1])
            .arg(&t[2])
            .arg(&t[3])
            .arg(&batch)
            .arg(&inv_n)
            .arg(&pad.inv_p)
            .arg(&pad.k_pad)
            .arg(h10_seeds)
            .arg(winner);
        // "msf" layouts read the snippet folds of the pad-extended map.
        if let Some(f) = folds.as_ref() {
            b.arg(&**f);
        }
        unsafe { b.launch(cfg) }.map_err(candle_core::Error::wrap)?;
        Ok(())
    }

    /// Wall time of one lock-step batch (after one warm-up launch) with an impossible target.
    #[allow(clippy::too_many_arguments)]
    fn time_v5_lockstep(
        &self,
        wbase: u64,
        n_tiles: u64,
        pad: &V5Pad,
        p: &[u64; 4],
        batch: u64,
        h10_seeds: &CudaSlice<u64>,
        winner: &mut CudaSlice<u64>,
        nl: u64,
    ) -> candle_core::Result<f64> {
        let none = [0u64; 4];
        self.launch_v5_lockstep(wbase, n_tiles, pad, p, &none, batch, h10_seeds, winner, nl)?;
        self.stream.synchronize().map_err(candle_core::Error::wrap)?;
        let t0 = std::time::Instant::now();
        for _ in 0..2 {
            self.launch_v5_lockstep(wbase, n_tiles, pad, p, &none, batch, h10_seeds, winner, nl)?;
        }
        self.stream.synchronize().map_err(candle_core::Error::wrap)?;
        Ok(t0.elapsed().as_secs_f64() / 2.0)
    }

    /// One-time exactness gate for the lock-step walk on this card: for several easy-target batches
    /// the lowest winning index must equal the established fast v5 kernel's. Any mismatch or error
    /// keeps this miner on the established kernel for good.
    #[allow(clippy::too_many_arguments)]
    fn v5_lockstep_selfcheck(
        &self,
        wbase: u64,
        n_tiles: u64,
        pad: &V5Pad,
        p: &[u64; 4],
        s: &[u64; 4],
        timestamp: u64,
        nl: u64,
    ) -> bool {
        let run = || -> candle_core::Result<bool> {
            const N: u64 = 8192;
            let easy = [u64::MAX, u64::MAX, u64::MAX, u64::MAX >> 9];
            let seeds = unsafe { self.stream.alloc::<u64>(N as usize) }.map_err(candle_core::Error::wrap)?;
            let mut w_new = unsafe { self.stream.alloc::<u64>(1) }.map_err(candle_core::Error::wrap)?;
            let mut w_ref = unsafe { self.stream.alloc::<u64>(1) }.map_err(candle_core::Error::wrap)?;
            let seed_fn = load_walk_func(&self.cuda, "pom_seed_h10_batch")?;
            let fast = load_walk_func(&self.cuda, "pom_mine_v5_ncf_fast_seeded")?;
            let k = crate::pom_v4::POM_V4_K as u32;
            let inv_n = u64::MAX / n_tiles;
            let h10: u32 = 1;
            let zero = 0u64;
            for round in 0..6u64 {
                let start = 0x5eed_0000_0000u64 + round * N * 7919;
                {
                    let mut b = seed_fn.builder();
                    b.arg(&s[0]).arg(&s[1]).arg(&s[2]).arg(&s[3]).arg(&timestamp).arg(&start).arg(&N).arg(&seeds);
                    unsafe { b.launch(LaunchConfig { grid_dim: ((N / 128) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }
                        .map_err(candle_core::Error::wrap)?;
                }
                self.stream.memcpy_htod(&[u64::MAX], &mut w_new).map_err(candle_core::Error::wrap)?;
                self.stream.memcpy_htod(&[u64::MAX], &mut w_ref).map_err(candle_core::Error::wrap)?;
                self.launch_v5_lockstep(wbase, n_tiles, pad, p, &easy, N, &seeds, &mut w_new, nl)?;
                let warps = v4_ncf_warps();
                let mut b = fast.builder();
                b.arg(&pad.bases_dev)
                    .arg(&pad.prefix_dev)
                    .arg(&pad.t_count)
                    .arg(&n_tiles)
                    .arg(&k)
                    .arg(&p[0])
                    .arg(&p[1])
                    .arg(&p[2])
                    .arg(&p[3])
                    .arg(&s[0])
                    .arg(&s[1])
                    .arg(&s[2])
                    .arg(&s[3])
                    .arg(&timestamp)
                    .arg(&easy[0])
                    .arg(&easy[1])
                    .arg(&easy[2])
                    .arg(&easy[3])
                    .arg(&zero)
                    .arg(&N)
                    .arg(&*pad.lut)
                    .arg(&pad.lut_sh)
                    .arg(&inv_n)
                    .arg(&seeds)
                    .arg(&h10)
                    .arg(&mut w_ref)
                    .arg(&pad.n_pad)
                    .arg(&pad.inv_p)
                    .arg(&pad.k_pad);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (((N + warps - 1) / warps) as u32, 1, 1),
                        block_dim: ((warps * 32) as u32, 1, 1),
                        shared_mem_bytes: (warps as u32) * 3 * 1024,
                    })
                }
                .map_err(candle_core::Error::wrap)?;
                let a = self.stream.clone_dtoh(&w_new).map_err(candle_core::Error::wrap)?;
                let r = self.stream.clone_dtoh(&w_ref).map_err(candle_core::Error::wrap)?;
                if a != r || r[0] == u64::MAX {
                    log::warn!("PoM v5: lock-step walk cross-check round {round}: {:?} != {:?}", a, r);
                    return Ok(false);
                }
            }
            Ok(true)
        };
        match run() {
            Ok(ok) => ok,
            Err(e) => {
                log::warn!("PoM v5: lock-step walk cross-check failed to run: {e}");
                false
            }
        }
    }

    /// The v4/v5 grind. `v5 = Some(pad)` (H15, `daa >= pom_v5` gate) forces the state-carrying CLASSIC
    /// walk and reads the context pad via the appended gather segment; `None` is the pre-gate path
    /// with the autotuned backend (ncf/tc/classic), byte-identical to before this change.
    fn mine_v4_impl(
        &self,
        pre_pow_hash: &[u8; 32],
        timestamp: u64,
        target_le: &[u8; 32],
        start: u64,
        batch: u64,
        h10_era: bool,
        h14_era: bool,
        v5: Option<&V5Pad>,
    ) -> candle_core::Result<Option<u64>> {
        if batch == 0 {
            return Ok(None);
        }
        if batch > u32::MAX as u64 {
            return Err(candle_core::Error::Msg("PoM GPU: batch exceeds u32 launch domain".into()));
        }
        if start.checked_add(batch - 1).is_none() {
            return Err(candle_core::Error::Msg(
                "PoM GPU: nonce range crosses u64::MAX; split it before launch".into(),
            ));
        }
        let n_tiles = self.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        // H10 one-way seed selector, passed verbatim to every walk/chase kernel (byte-identical
        // dispatch to pom.rs::pom_block_seed_v4_era). 0 = reversible v4 fold; 1 = one-way H10 fold.
        let h10: u32 = if h10_era { 1 } else { 0 };
        if n_tiles == 0 {
            return Err(candle_core::Error::Msg("PoM GPU: blob too small for the v4 walk".into()));
        }
        // POW fold words = H3-salted pph ("v4 pow uses the h3 fold"). SEED words depend on the era:
        // pre-H10 = v4-salted pph (reversible fold); H10 = RAW pph words (the kernel's keccak absorbs
        // them into the cSHAKE256 PowHash sponge). The `h10` flag below tells the kernel which fold.
        let p = crate::pom::pph_words_for_era(pre_pow_hash, true);
        // H14: tagged pph words make the UNCHANGED seed kernel emit pom_block_seed_h14.
        let s = if h14_era {
            crate::pom::pph_words(&crate::pom::seed_h14_pph(pre_pow_hash))
        } else if h10_era {
            crate::pom::pph_words(pre_pow_hash)
        } else {
            crate::pom::pph_words_v4(pre_pow_hash)
        };
        let t = words4(target_le);
        let k = crate::pom_v4::POM_V4_K as u32;
        bind_device_ctx(&self.stream)?; // multi-GPU: bind this device's context before the raw launch
        let winner_slot = v4_winner_buf(&self.stream)?;
        let mut winner =
            winner_slot.lock().map_err(|_| candle_core::Error::Msg("PoM v4 winner slot mutex poisoned".into()))?;
        // A tuning run can write to the same slot. Reset at each actual launch
        // path, including fallback after tuning or an unavailable lock-step path.
        let ord = self.stream.context().ordinal();
        let reset_winner = |slot: &mut CudaSlice<u64>| {
            use candle_core::cuda_backend::cudarc::driver::result;
            let (ptr, _record) = slot.device_ptr_mut(&self.stream);
            unsafe { result::memset_d8_async(ptr, 0xff, std::mem::size_of::<u64>(), self.stream.cu_stream()) }
                .map_err(candle_core::Error::wrap)
        };
        let v5_lockstep_enabled = {
            static ENABLED: OnceLock<bool> = OnceLock::new();
            *ENABLED.get_or_init(|| std::env::var("KERYX_POM_V5_LOCKSTEP").as_deref() != Ok("0"))
        };
        // Check whether a cross-batch async seed prefetch already prepared this exact batch on the
        // secondary stream (only used on the steady-state v5 lockstep path).
        let lockstep_ready = matches!((v5, h10_era), (Some(_), true))
            && v5_lockstep_enabled
            && self.v5_lockstep_ok.get().copied().is_some_and(|nl| nl != 0)
            && self.v5_contiguous_base().is_some();
        let prefetched_seed = if lockstep_ready {
            V5_SEED_PREFETCH.get().and_then(|m| m.lock().ok()?.remove(&ord))
        } else {
            if let Some(old) = V5_SEED_PREFETCH.get().and_then(|m| m.lock().ok()?.remove(&ord)) {
                let _ = self.stream.wait(&old.event);
            }
            None
        };
        let (h10_seeds, seed_slot): (Arc<CudaSlice<u64>>, u8) = match prefetched_seed {
            Some(pf) if pf.s == s && pf.timestamp == timestamp && pf.start == start && pf.batch == batch => {
                self.stream.wait(&pf.event).map_err(candle_core::Error::wrap)?;
                let buf = v4_h10_seeds_buf_slot(&self.stream, batch as usize, pf.buf)?;
                (buf, pf.buf)
            }
            other => {
                if let Some(stale) = other {
                    let _ = self.stream.wait(&stale.event);
                }
                let buf = v4_h10_seeds_buf_slot(&self.stream, if h10_era { batch as usize } else { 1 }, 0)?;
                if h10_era {
                    const SEED_THREADS: u64 = 128;
                    let seed_fn = load_walk_func(&self.cuda, "pom_seed_h10_batch")?;
                    let mut b = seed_fn.builder();
                    b.arg(&s[0]).arg(&s[1]).arg(&s[2]).arg(&s[3]).arg(&timestamp).arg(&start).arg(&batch).arg(&*buf);
                    unsafe {
                        b.launch(LaunchConfig {
                            grid_dim: (((batch + SEED_THREADS - 1) / SEED_THREADS) as u32, 1, 1),
                            block_dim: (SEED_THREADS as u32, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .map_err(candle_core::Error::wrap)?;
                    }
                }
                (buf, 0)
            }
        };

        // H15/H16 lock-step walk over a contiguous blob (mining-only cards' raw upload). One-time
        // cross-check against the established fast kernel; KERYX_POM_V5_LOCKSTEP=0 disables it.
        if let (Some(pad), true) = (v5, h10_era) {
            if v5_lockstep_enabled
                && matches!(self.stream.context().compute_capability(), Ok((major, _)) if major >= 8)
            {
                if let Some(wbase) = self.v5_contiguous_base() {
                    if self.v5_lockstep_ok.get().is_none() {
                        v5_set_winner_clean(ord, false);
                        reset_winner(&mut winner)?;
                    }
                    let nl = *self.v5_lockstep_ok.get_or_init(|| {
                        // Exactness comes before timing. Keep the established layouts in the
                        // same per-card race: a newer layout may be slower on another GPU.
                        let ord = self.stream.context().ordinal();
                        let forced = std::env::var("KERYX_POM_V5_LOCKSTEP_NL").ok().and_then(|v| v.parse::<u64>().ok());
                        let forced_var = std::env::var("KERYX_POM_V5_LOCKSTEP_VARIANT").ok().and_then(|v| v.parse::<u64>().ok());
                        let inplace = std::env::var("KERYX_POM_V5_INPLACE").unwrap_or_default();
                        let u32_tile_ok = n_tiles <= u32::MAX as u64 && pad.n_pad <= u32::MAX as u64;
                        let mut candidates = Vec::new();
                        // 50..54 ("ms") and 82..86 ("msf"): their kernels assume K = 256. KERYX_POM_V5_MS=0 leaves them out,
                        // KERYX_POM_V5_FOLD_TABLE=0 leaves the table layouts out.
                        let ms_ok = crate::pom_v4::POM_V4_K == 256 && std::env::var("KERYX_POM_V5_MS").as_deref() != Ok("0");
                        let msf_ok = ms_ok && std::env::var("KERYX_POM_V5_FOLD_TABLE").as_deref() != Ok("0");
                        for variant in [4u64, 2, 20, 18, 34, 35, 21, 22, 50, 51, 52, 53, 54, 82, 83, 84, 85, 86] {
                            let is_inplace = variant >= 16;
                            if (variant >= 21 && !u32_tile_ok)
                                || (matches!(variant, 50 | 51 | 52 | 53 | 54) && !ms_ok)
                                || (matches!(variant, 82 | 83 | 84 | 85 | 86)
                                    && (!msf_ok || self.v5_lockstep_folds(wbase, n_tiles, pad).is_none()))
                                || forced_var.is_some_and(|fv| fv != variant)
                                || forced.is_some_and(|f| f != (variant & 15))
                                || (is_inplace && inplace == "0")
                                || (!is_inplace && inplace == "force")
                                || !self.v5_lockstep_selfcheck(wbase, n_tiles, pad, &p, &s, timestamp, variant) {
                                continue;
                            }
                            v5_lockstep_passed(ord as u32, Some(variant));
                            candidates.push((variant, 0.0f64));
                        }
                        // Warm up long enough (~0.75 s) for TDP-capped cards to reach working clock
                        // before comparing, and reverse candidate order on alternate rounds.
                        let warm = std::time::Instant::now();
                        if let Some(&(variant, _)) = candidates.first() {
                            while warm.elapsed().as_secs_f64() < 0.75 {
                                if self.time_v5_lockstep(wbase,n_tiles,pad,&p,batch,&h10_seeds,&mut winner,variant).is_err() { break; }
                            }
                        }
                        for round in 0..4 {
                            let count = candidates.len();
                            for i in 0..count {
                                let j = if round & 1 == 0 { i } else { count - 1 - i };
                                let (variant, sum) = &mut candidates[j];
                                *sum += self.time_v5_lockstep(wbase,n_tiles,pad,&p,batch,&h10_seeds,&mut winner,*variant).unwrap_or(f64::INFINITY);
                            }
                        }
                        // Fastest established layout, fastest of the two that have a host-memory twin (34, 35), fastest new one.
                        let (mut best_est, mut best_host, mut best_new) = ((0u64, f64::INFINITY), (0u64, f64::INFINITY), (0u64, f64::INFINITY));
                        for (variant, sum) in candidates {
                            let t = sum / 4.0;
                            let label = match variant {
                                34 => "in-place-ldsm-w2",
                                35 => "in-place-ldsm-w4",
                                21 | 22 => "in-place-ldsm-w4",
                                50 => "in-place-ldsm-w2-ms",
                                51 | 52 | 53 | 54 => "in-place-ldsm-w4-ms",
                                82 => "in-place-ldsm-w2-msf",
                                83 | 84 | 85 | 86 => "in-place-ldsm-w4-msf",
                                v if v & 16 != 0 => "in-place",
                                _ => "double-buffer",
                            };
                            log::info!("PoM v5[gpu{}]: x{} {} tile layout cross-checked, {:.3} ms per batch of {}",ord,variant & 15,label,t*1e3,batch);
                            if t.is_finite() && t > 0.0 {
                                let slot = if matches!(variant, 50..=54 | 82..=86) { &mut best_new } else { &mut best_est };
                                if t < slot.1 { *slot = (variant, t); }
                                if matches!(variant, 34 | 35) && t < best_host.1 { best_host = (variant, t); }
                            }
                        }
                        // On a card that is bound by its memory all layouts tie within the timing noise, and the winner used to
                        // be a matter of luck; only layouts 34 / 35 can add the host-memory channel below. So: a layout with a
                        // host twin is taken when it is within 0.75 % of the fastest established one (and the host channel is not
                        // switched off), and a new layout only when it is at least 1 % faster than the fastest established one.
                        let host_possible = !low_ram()
                            && std::env::var("KERYX_POM_V5_HOST_PREFIX").as_deref() != Ok("0")
                            && u32_tile_ok;
                        let mut best = best_est;
                        if host_possible && best_host.1 <= best_est.1 * 1.0075 { best = best_host; }
                        if best_new.1 < best_est.1 * 0.99 { best = best_new; }
                        // Host-RAM pinned PCIe prefix offload auto-tune: mirrors a small slice of weight
                        // tiles in zero-copy pinned host RAM (`CU_MEMHOSTALLOC_DEVICEMAP`) so PCIe adds
                        // parallel bandwidth above the VRAM ceiling on Gen3/4/5 x8/x16 links. Skipped
                        // automatically on --low-ram, low host RAM, or slow PCIe x1 risers, and adopted
                        // only when verified exact and >= +0.25% faster than pure-VRAM in a warm A/B race.
                        let host_enabled = !low_ram()
                            && std::env::var("KERYX_POM_V5_HOST_PREFIX").as_deref() != Ok("0")
                            && u32_tile_ok
                            && forced_var.map_or(true, |fv| fv == 66 || fv == 67);
                        let host_base_var = match forced_var {
                            Some(66) => Some(66u64),
                            Some(67) => Some(67u64),
                            None if best.0 == 34 => Some(66u64),
                            None if best.0 == 35 => Some(67u64),
                            _ => None,
                        };
                        if host_enabled && best.0 != 0 && best.1.is_finite() && best.1 > 0.0 {
                            if let Some(hvar) = host_base_var {
                                let n_gpus = walk_devices().len().max(1) as u64;
                                let ram_cap_bytes = available_host_ram_bytes()
                                    .map(|avail| (avail / 10) / n_gpus)
                                    .unwrap_or(128 * 1024 * 1024);
                                let cap_bytes = ram_cap_bytes.min(512 * 1024 * 1024);
                                let max_tiles = (cap_bytes / crate::pom_v4::POM_V4_TILE_BYTES as u64)
                                    .min((n_tiles * 8) / 100)
                                    .min(u32::MAX as u64) as u32;
                                let manual_pct = std::env::var("KERYX_POM_V5_HOST_PCT")
                                    .ok()
                                    .and_then(|v| v.trim().parse::<f64>().ok())
                                    .filter(|p| p.is_finite() && *p > 0.0 && *p <= 25.0);
                                let alloc_tiles = if let Some(pct) = manual_pct {
                                    (((n_tiles as f64) * pct / 100.0).round() as u64)
                                        .min((cap_bytes / crate::pom_v4::POM_V4_TILE_BYTES as u64).min(n_tiles))
                                        .min(u32::MAX as u64) as u32
                                } else {
                                    max_tiles
                                };
                                if alloc_tiles >= 4096 {
                                    if let Some((hp, pcie_gbs)) = V5HostPrefix::allocate_and_copy(&self.stream, wbase, alloc_tiles) {
                                        let weight_steps = (crate::pom_v4::POM_V4_K as u32).saturating_sub(pad.k_pad).max(1) as f64;
                                        let weight_bw_gbs = (batch as f64 / best.1) * weight_steps * 1024.0 / 1e9;
                                        let est_frac = (0.85 * pcie_gbs / weight_bw_gbs.max(1.0))
                                            .clamp(0.0, alloc_tiles as f64 / n_tiles as f64);
                                        if manual_pct.is_some() || est_frac >= 0.004 {
                                            let trial_tiles: Vec<u32> = if manual_pct.is_some() {
                                                vec![alloc_tiles]
                                            } else {
                                                let mut v = Vec::with_capacity(4);
                                                for mul in [0.75f64, 0.92, 1.05, 1.18] {
                                                    let t = ((n_tiles as f64 * est_frac * mul).round() as u64)
                                                        .clamp(2048, alloc_tiles as u64) as u32;
                                                    if !v.contains(&t) { v.push(t); }
                                                }
                                                v
                                            };
                                            *self.v5_host_prefix.lock().unwrap_or_else(|p| p.into_inner()) = Some(hp);
                                            let mut keep_host = false;
                                            if self.v5_lockstep_selfcheck(wbase, n_tiles, pad, &p, &s, timestamp, hvar) {
                                                let mut vram_sum = 0.0f64;
                                                let mut host_sums = vec![0.0f64; trial_tiles.len()];
                                                for round in 0..3 {
                                                    if round & 1 == 0 {
                                                        vram_sum += self.time_v5_lockstep(wbase, n_tiles, pad, &p, batch, &h10_seeds, &mut winner, best.0).unwrap_or(f64::INFINITY);
                                                    }
                                                    for (ti, &ht) in trial_tiles.iter().enumerate() {
                                                        if let Some(ref mut g) = *self.v5_host_prefix.lock().unwrap_or_else(|p| p.into_inner()) {
                                                            g.active_tiles = ht;
                                                        }
                                                        host_sums[ti] += self.time_v5_lockstep(wbase, n_tiles, pad, &p, batch, &h10_seeds, &mut winner, hvar).unwrap_or(f64::INFINITY);
                                                    }
                                                    if round & 1 == 1 {
                                                        vram_sum += self.time_v5_lockstep(wbase, n_tiles, pad, &p, batch, &h10_seeds, &mut winner, best.0).unwrap_or(f64::INFINITY);
                                                    }
                                                }
                                                let vram_t = vram_sum / 3.0;
                                                let mut best_host = (0u32, f64::INFINITY);
                                                for (&ht, sum) in trial_tiles.iter().zip(host_sums.iter()) {
                                                    let t = *sum / 3.0;
                                                    if t.is_finite() && t > 0.0 && t < best_host.1 {
                                                        best_host = (ht, t);
                                                    }
                                                }
                                                let threshold = if manual_pct.is_some() || forced_var.is_some() { 1.05 } else { 0.9975 };
                                                if best_host.0 > 0 && best_host.1 < vram_t * threshold {
                                                    if let Some(ref mut g) = *self.v5_host_prefix.lock().unwrap_or_else(|p| p.into_inner()) {
                                                        g.active_tiles = best_host.0;
                                                    }
                                                    log::info!(
                                                        "PoM v5[gpu{}]: PCIe host-RAM prefix active ({} MiB / {:.2}%, PCIe {:.1} GB/s): {:.3} ms vs {:.3} ms VRAM ({:+.2}%)",
                                                        ord,
                                                        best_host.0 / 1024,
                                                        best_host.0 as f64 * 100.0 / n_tiles as f64,
                                                        pcie_gbs,
                                                        best_host.1 * 1e3,
                                                        vram_t * 1e3,
                                                        (vram_t / best_host.1 - 1.0) * 100.0,
                                                    );
                                                    best = (hvar, best_host.1);
                                                    keep_host = true;
                                                } else {
                                                    log::info!(
                                                        "PoM v5[gpu{}]: PCIe host-RAM prefix skipped (PCIe {:.1} GB/s, best {:.3} ms vs {:.3} ms VRAM)",
                                                        ord,
                                                        pcie_gbs,
                                                        best_host.1 * 1e3,
                                                        vram_t * 1e3,
                                                    );
                                                }
                                            }
                                            if !keep_host {
                                                self.v5_host_prefix.lock().unwrap_or_else(|p| p.into_inner()).take();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if best.0 == 0 {
                            log::warn!("PoM v5[gpu{}]: lock-step walk REJECTED by cross-check, staying on the established kernel", ord);
                        } else {
                            let label = match best.0 {
                                34 => "in-place-ldsm-w2",
                                35 => "in-place-ldsm-w4",
                                66 => "in-place-ldsm-w2-host",
                                67 => "in-place-ldsm-w4-host",
                                21 | 22 => "in-place-ldsm-w4",
                                50 => "in-place-ldsm-w2-ms",
                                51 | 52 | 53 | 54 => "in-place-ldsm-w4-ms",
                                82 => "in-place-ldsm-w2-msf",
                                83 | 84 | 85 | 86 => "in-place-ldsm-w4-msf",
                                v if v & 16 != 0 => "in-place",
                                _ => "double-buffer",
                            };
                            log::info!("PoM v5[gpu{}]: lock-step contiguous walk active ({} nonces per warp, {} tile layout)", ord, best.0 & 15, label);
                            if best.1 > 0.0 && best.1 < 0.05 && intensity_batch_for(ord as u32).is_none() {
                                let scaled = ((batch as f64 * 0.05 / best.1) as u64).max(batch).min(1 << 21);
                                let scaled = (scaled + 255) / 256 * 256;
                                if let Ok(mut m) = v5_lockstep_batches().lock() {
                                    m.insert(ord as u32, scaled);
                                }
                            }
                        }
                        v5_set_winner_clean(ord, false);
                        best.0
                    });
                    if nl != 0 {
                        if !v5_is_winner_clean(ord) {
                            reset_winner(&mut winner)?;
                        }
                        // A v4 or fallback hit, or an error after launch, must never
                        // leave this device's cached winner reusable by the next batch.
                        v5_set_winner_clean(ord, false);
                        let launch_res = self.launch_v5_lockstep(wbase, n_tiles, pad, &p, &t, batch, &h10_seeds, &mut *winner, nl);
                        if let Err(e) = launch_res {
                            v5_set_winner_clean(ord, false);
                            return Err(e);
                        }
                        use candle_core::cuda_backend::cudarc::driver::sys;
                        let walk_ev = self.stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)).map_err(candle_core::Error::wrap)?;
                        // Overlap next batch's H10 seed generation on the secondary stream while the walk runs.
                        if let Some(next_start) = start.checked_add(batch) {
                            if next_start.checked_add(batch - 1).is_some() {
                                if let (Ok(cs), Ok(seed_fn)) = (v4_chase_stream(&self.stream), load_walk_func(&self.cuda, "pom_seed_h10_batch")) {
                                    let next_slot = seed_slot ^ 1;
                                    if let Ok(next_buf) = v4_h10_seeds_buf_slot(&self.stream, batch as usize, next_slot) {
                                        const SEED_THREADS: u64 = 128;
                                        let func = seed_fn.func.clone();
                                        let mut b = cs.launch_builder(&func);
                                        b.arg(&s[0]).arg(&s[1]).arg(&s[2]).arg(&s[3]).arg(&timestamp).arg(&next_start).arg(&batch).arg(&*next_buf);
                                        if unsafe {
                                            b.launch(LaunchConfig {
                                                grid_dim: (((batch + SEED_THREADS - 1) / SEED_THREADS) as u32, 1, 1),
                                                block_dim: (SEED_THREADS as u32, 1, 1),
                                                shared_mem_bytes: 0,
                                            })
                                        }.is_ok() {
                                            if let Ok(seed_ev) = cs.record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)) {
                                                if let Ok(mut pm) = V5_SEED_PREFETCH.get_or_init(|| Mutex::new(HashMap::new())).lock() {
                                                    pm.insert(ord, V5SeedPrefetch { s, timestamp, start: next_start, batch, buf: next_slot, event: seed_ev });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if let Err(e) = v5_wait_walk_event(ord, batch, &walk_ev) {
                            v5_set_winner_clean(ord, false);
                            return Err(e);
                        }
                        let mut w = [u64::MAX; 1];
                        if let Err(e) = self.stream.memcpy_dtoh(&*winner, &mut w).map_err(candle_core::Error::wrap) {
                            v5_set_winner_clean(ord, false);
                            return Err(e);
                        }
                        if w[0] != u64::MAX {
                            v5_set_winner_clean(ord, false);
                            return Ok(Some(start + w[0]));
                        }
                        // Only a completed lock-step miss proves the slot is empty.
                        v5_set_winner_clean(ord, true);
                        return Ok(None);
                    }
                }
            }
        }
        v5_set_winner_clean(ord, false);
        reset_winner(&mut winner)?;
        // A card whose autotune measured the classic walk faster takes it even though the
        // tensor-core kernel is available and correct here.
        // PoM v5 (H15) must run a STATE-carrying walk: the sidecar/LUT/chase-snippet backends derive
        // each offset from tile snippets only and cannot honour v5's state-fold. The fastest kernel
        // that carries state is the chaseless (ncf) tensor-core solver, so v5 takes it wherever the
        // card can run it (sm_80+) and the classic full-state walk only where it cannot. Never a
        // slower fallback by choice.
        let backend = if v5.is_some() {
            let b = if self.v4_ncf_usable(n_tiles, k, &p, &s, timestamp) { V4Backend::Chaseless } else { V4Backend::Classic };
            static V5_BACKEND_LOGGED: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
            let ord = self.stream.context().ordinal() as u32;
            if V5_BACKEND_LOGGED.get_or_init(|| Mutex::new(Default::default())).lock().map(|mut g| g.insert(ord)).unwrap_or(false) {
                log::info!("PoM v5[gpu{}]: context-pad walk on the {} kernel", ord, b.label());
            }
            b
        } else {
            self.v4_backend(n_tiles, k, &p, &s, timestamp)
        };
        if backend == V4Backend::Chaseless {
            // Chaseless tensor-core solver: ONE kernel, no chase pass, no offsets buffer. Each
            // warp derives its next tile offset from the snippet of the tile it just fetched (the
            // offset chain never depends on the walk state), so the chase's serial ~7-9% of every
            // batch and its duplicate snippet reads disappear. Measured +7-8% on a 5090 at a 64K
            // batch and +24% at 8K (byte-exact, see pom_mine_v4_ncf). KERYX_POM_V4_NCF=0 falls
            // back to the chase+tc pipeline below.
            // Qualified on Ampere HBM/GDDR and Blackwell consumer cards. Other architectures,
            // pre-H15 jobs and KERYX_POM_V5_FAST=0 retain the established solver.
            let fast_v5 = v5.is_some()
                && std::env::var("KERYX_POM_V5_FAST").as_deref() != Ok("0")
                && matches!(self.stream.context().compute_capability(), Ok((8, 0) | (8, 6) | (8, 9) | (12, 0)));
            let walk = load_walk_func(
                &self.cuda,
                if fast_v5 { "pom_mine_v5_ncf_fast_seeded" } else { "pom_mine_v4_ncf_seeded" },
            )?;
            // v5: gather map + LUT over the padded layout and the real pad params; pre-gate: the
            // base map, base LUT and pad disabled (n_pad = inv_p = k_pad = 0 => byte-exact v4).
            let (wbases, wprefix, wt_count, lut, lut_sh, v5_n_pad, v5_inv_p, v5_k_pad): (&CudaSlice<u64>, &CudaSlice<u64>, u32, Arc<CudaSlice<u16>>, u32, u64, u64, u32) =
                match v5 {
                    Some(pd) => (&pd.bases_dev, &pd.prefix_dev, pd.t_count, pd.lut.clone(), pd.lut_sh, pd.n_pad, pd.inv_p, pd.k_pad),
                    None => {
                        let (lut, lut_sh) = self.v4_ncf_lut()?;
                        (&self.bases_dev, &self.prefix_dev, self.t_count, lut, lut_sh, 0, 0, 0)
                    }
                };
            let inv_n = u64::MAX / n_tiles;
            let warps = v4_ncf_warps();
            let cfg = LaunchConfig {
                grid_dim: (((batch + warps - 1) / warps) as u32, 1, 1),
                block_dim: ((warps * 32) as u32, 1, 1),
                shared_mem_bytes: (warps as u32) * 3 * 1024, // per warp: 1 KB state + 2 tile buffers
            };
            let mut b = walk.builder();
            b.arg(wbases)
                .arg(wprefix)
                .arg(&wt_count)
                .arg(&n_tiles)
                .arg(&k)
                .arg(&p[0])
                .arg(&p[1])
                .arg(&p[2])
                .arg(&p[3])
                .arg(&s[0])
                .arg(&s[1])
                .arg(&s[2])
                .arg(&s[3])
                .arg(&timestamp)
                .arg(&t[0])
                .arg(&t[1])
                .arg(&t[2])
                .arg(&t[3])
                .arg(&start)
                .arg(&batch)
                .arg(&*lut)
                .arg(&lut_sh)
                .arg(&inv_n)
                .arg(&*h10_seeds)
                .arg(&h10)
                .arg(&*winner)
                .arg(&v5_n_pad)
                .arg(&v5_inv_p)
                .arg(&v5_k_pad);
            unsafe {
                b.launch(cfg).map_err(candle_core::Error::wrap)?;
            }
        } else if backend.needs_offsets() {
            // Tensor-core solver: resolve the whole tile-offset chain first (it depends only on
            // tile snippets, never on the walk state), then walk with a depth-3 cp.async tile
            // pipeline + 8x mma.sync.m16n8k32.s8 per step. Byte-exact vs pom_mine_v4/the host;
            // measured +35% on Blackwell. KERYX_POM_V4_TC=0 forces the classic kernel.
            //
            // The offsets buffer is CACHED per device (plain alloc, never zeroed — the chase
            // overwrites every word): the old per-batch alloc_zeros paid a cudaMalloc + a full
            // 16 MB memset + free EVERY batch (~180x/s at batch 16384), measured worth 6-10%.
            // ── CROSS-BATCH CHASE PIPELINING ───────────────────────────────────────────────
            // The chase (offset chain) and the walk are separate kernels. Profiled on a 5090 at a
            // 64K batch: chase 0.81 ms / walk 10.19 ms — the chase is 7.4% of the batch, and it is
            // pure serial overhead when run inline. The previous scheme overlapped chase and walk
            // WITHIN a batch (4 sub-batches), but that shrinks BOTH kernels: at 16K nonces the chase
            // covers only 64 blocks on 170 SMs (occupancy 16.5% vs 25% at full batch), which cost
            // more than the overlap won — measured, sub-batching was slower than not overlapping.
            //
            // Instead, pipeline across BATCHES: both kernels stay full-size, and while the walk of
            // batch N runs on the main stream, the chase for batch N+1 runs on the chase stream into
            // the spare buffer. The next call finds its offsets already resolved and goes straight
            // to the walk. The prefetch is keyed by (seed words, timestamp, nonce range, K), so a new
            // job / resized batch / nonce jump misses the key and falls back to chasing inline —
            // stale offsets can never reach the walk.
            let need = (batch as usize) * (k as usize);
            let tc_warps: u64 = v4_tc_warps();
            let tc_pipe: u64 = backend.tc_pipe();
            let tc_smem: u32 = (tc_warps * 256 * (tc_pipe + 1) * 4) as u32;
            let sidecar_folds = if backend.uses_sidecar() { Some(self.v4_snippet_folds()?) } else { None };
            let sidecar_lut = if backend.uses_lut() { Some(self.v4_ncf_lut()?) } else { None };
            let tile_addrs =
                if backend == V4Backend::SidecarAddrTensorCore { Some(self.v4_tile_addrs()?) } else { None };
            let chase = load_walk_func(
                &self.cuda,
                if backend.uses_sidecar() { "pom_mine_v4_chase_sidecar_seeded" } else { "pom_mine_v4_chase_seeded" },
            )?;
            let walk = load_walk_func(&self.cuda, backend.tc_walk_kernel())?;
            // MEASURED NEGATIVE — default OFF. Cross-batch prefetch is sound (see
            // v4_chase_prefetch_matches_serial) but SLOWER on a 5090: 5.92 vs 5.99 Mh/s. The walk
            // already runs at ~91% of DRAM peak, so the chase's bytes cannot be hidden — running it
            // concurrently only adds memory contention, plus every job change throws away a
            // speculative chase. Kept behind the knob because a future card with bandwidth headroom
            // (or a heavier chase) could flip the sign. `=1` enables it.
            let prefetch_requested = std::env::var("KERYX_POM_V4_CHASE_PREFETCH").ok().as_deref() == Some("1");
            // The speculative chase targets batch N+1 while `h10_seeds` contains batch N. Supporting
            // that needs a second seed buffer and a cross-stream dependency; this feature is a measured
            // loss and default-off, so disable it in H10 rather than ever consume stale seeds.
            let pipelined = backend == V4Backend::TensorCore && prefetch_requested && !h10_era;
            if prefetch_requested && h10_era {
                static WARNED: AtomicBool = AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    log::warn!(
                        "KERYX_POM_V4_CHASE_PREFETCH=1 ignored in the H10 era: the speculative chase \
                         needs next-batch seed buffering and was already measured slower than serial."
                    );
                }
            }
            // Serial chase+TC needs one offsets array. Allocate the second (~64-128 MiB at common
            // batches) only for the measured-negative, explicitly requested cross-batch prefetch.
            let buf_a = v4_offsets_buf(&self.stream, need)?;
            let buf_b = if pipelined { Some(v4_offsets_buf_b(&self.stream, need)?) } else { None };
            let ord = self.stream.context().ordinal();
            // Is there a prefetch for exactly THIS work, and in which buffer?
            let hit: Option<u8> = if pipelined {
                let m = V4_PREFETCH.get_or_init(|| Mutex::new(HashMap::new()));
                let g = m.lock().unwrap();
                g.get(&ord).and_then(|p| {
                    (p.s == s && p.timestamp == timestamp && p.start == start && p.batch == batch && p.k == k)
                        .then_some(p.buf)
                })
            } else {
                None
            };
            let prefetched = hit.is_some();
            // The walk reads the buffer that actually holds this batch's offsets; the other one
            // takes the next prefetch. Roles alternate every batch, so nothing is ever copied.
            let cur_idx: u8 = hit.unwrap_or(0);
            let cur = if cur_idx == 1 {
                buf_b.as_ref().expect("prefetch hit requires buffer B").clone()
            } else {
                buf_a.clone()
            };
            let spare = if pipelined {
                Some(if cur_idx == 1 {
                    buf_a.clone()
                } else {
                    buf_b.as_ref().expect("prefetch requires buffer B").clone()
                })
            } else {
                None
            };
            let spare_idx: u8 = 1 - cur_idx;

            let chase_cfg = |n: u64| LaunchConfig {
                grid_dim: (((n + 255) / 256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let sidecar_inv_n = u64::MAX / n_tiles;
            if !prefetched {
                // No usable prefetch (first batch after a new job, or pipelining off): chase inline
                // on the main stream, exactly as before.
                let view = cur
                    .try_slice(0..need)
                    .ok_or_else(|| candle_core::Error::Msg("PoM v4: offsets slice out of range".into()))?;
                let mut b = chase.builder();
                if let Some(folds) = sidecar_folds.as_ref() {
                    b.arg(&**folds)
                        .arg(&n_tiles)
                        .arg(&sidecar_inv_n)
                        .arg(&k)
                        .arg(&s[0])
                        .arg(&s[1])
                        .arg(&s[2])
                        .arg(&s[3])
                        .arg(&timestamp)
                        .arg(&start)
                        .arg(&batch)
                        .arg(&*h10_seeds)
                        .arg(&h10)
                        .arg(&view);
                } else {
                    b.arg(&self.bases_dev)
                        .arg(&self.prefix_dev)
                        .arg(&self.t_count)
                        .arg(&n_tiles)
                        .arg(&k)
                        .arg(&s[0])
                        .arg(&s[1])
                        .arg(&s[2])
                        .arg(&s[3])
                        .arg(&timestamp)
                        .arg(&start)
                        .arg(&batch)
                        .arg(&*h10_seeds)
                        .arg(&h10)
                        .arg(&view);
                }
                unsafe {
                    b.launch(chase_cfg(batch)).map_err(candle_core::Error::wrap)?;
                }
            }

            // Queue the walk for THIS batch on the main stream.
            {
                let view = cur
                    .try_slice(0..need)
                    .ok_or_else(|| candle_core::Error::Msg("PoM v4: offsets slice out of range".into()))?;
                let walk_cfg = LaunchConfig {
                    grid_dim: (((batch + tc_warps - 1) / tc_warps) as u32, 1, 1),
                    block_dim: ((tc_warps * 32) as u32, 1, 1),
                    shared_mem_bytes: tc_smem,
                };
                let mut b = walk.builder();
                b.arg(&self.bases_dev)
                    .arg(&self.prefix_dev)
                    .arg(&self.t_count)
                    .arg(&k)
                    .arg(&p[0])
                    .arg(&p[1])
                    .arg(&p[2])
                    .arg(&p[3])
                    .arg(&s[0])
                    .arg(&s[1])
                    .arg(&s[2])
                    .arg(&s[3])
                    .arg(&timestamp)
                    .arg(&t[0])
                    .arg(&t[1])
                    .arg(&t[2])
                    .arg(&t[3])
                    .arg(&start)
                    .arg(&batch)
                    .arg(&view);
                if let Some((lut, lut_sh)) = sidecar_lut.as_ref() {
                    b.arg(&**lut).arg(lut_sh);
                }
                if let Some(addrs) = tile_addrs.as_ref() {
                    b.arg(&**addrs);
                }
                b.arg(&*h10_seeds).arg(&h10).arg(&*winner);
                unsafe {
                    b.launch(walk_cfg).map_err(candle_core::Error::wrap)?;
                }
            }

            // …and, concurrently, chase the NEXT nonce range into the spare buffer. This is the
            // whole win: by the time the caller asks for that range the offsets already exist.
            if pipelined {
                let next_start = start.wrapping_add(batch);
                let cs = v4_chase_stream(&self.stream)?;
                let view = spare
                    .as_ref()
                    .expect("pipelined chase requires spare buffer")
                    .try_slice(0..need)
                    .ok_or_else(|| candle_core::Error::Msg("PoM v4: prefetch slice out of range".into()))?;
                let func = chase.func.clone();
                let mut b = cs.launch_builder(&func);
                b.arg(&self.bases_dev)
                    .arg(&self.prefix_dev)
                    .arg(&self.t_count)
                    .arg(&n_tiles)
                    .arg(&k)
                    .arg(&s[0])
                    .arg(&s[1])
                    .arg(&s[2])
                    .arg(&s[3])
                    .arg(&timestamp)
                    .arg(&next_start)
                    .arg(&batch)
                    .arg(&*h10_seeds)
                    .arg(&h10)
                    .arg(&view);
                unsafe {
                    b.launch(chase_cfg(batch)).map_err(candle_core::Error::wrap)?;
                }
                // The next walk runs on the main stream, so it must not start before this chase
                // finishes — record the dependency now, honoured at the top of the next call.
                let ev = cs.record_event(None).map_err(candle_core::Error::wrap)?;
                self.stream.wait(&ev).map_err(candle_core::Error::wrap)?;
                let m = V4_PREFETCH.get_or_init(|| Mutex::new(HashMap::new()));
                m.lock().unwrap().insert(ord, V4Prefetch { s, timestamp, start: next_start, batch, k, buf: spare_idx });
            }
        } else {
            let cfg = LaunchConfig {
                grid_dim: (batch as u32, 1, 1),
                block_dim: (crate::pom_v4::POM_V4_D as u32, 1, 1),
                shared_mem_bytes: 2048,
            };
            // v5 (H15): use the pad-appended gather map + the real pad params. Pre-gate uses the base
            // map with the pad disabled (n_pad = 0, k_pad = 0 => the kernel runs the pure v4 walk,
            // byte-identical to before). `n_tiles` stays the WEIGHT-tile count; the pad is addressed
            // by off in [n_tiles, n_tiles+n_pad) through the extended prefix.
            let (wbases, wprefix, wt_count, v5_n_pad, v5_k_pad): (&CudaSlice<u64>, &CudaSlice<u64>, u32, u64, u32) =
                match v5 {
                    Some(p) => (&p.bases_dev, &p.prefix_dev, p.t_count, p.n_pad, p.k_pad),
                    None => (&self.bases_dev, &self.prefix_dev, self.t_count, 0, 0),
                };
            // Cards without int8 tensor cores (Pascal, Volta, Turing): the classic walk with the
            // next-offset arithmetic made cheap (pom_mine_v4_classic_sf_seeded: snippet fold of a
            // weight tile from the per-tile table, reciprocal modulo, pad schedule without
            // divisions). Same offsets and results; cross-checked against pom_mine_v4_seeded on this
            // very batch and timed against it once per card before it is used.
            // KERYX_POM_V4_CLASSIC_SF=0 keeps the plain classic kernel.
            let inv_n = u64::MAX / n_tiles;
            let inv_p = if v5_n_pad != 0 { u64::MAX / v5_n_pad } else { 0 };
            // Entries in the fold table: all tiles of the map in use (weights, and the pad under v5).
            let n_fold: u64 = n_tiles + v5_n_pad;
            // Bucket table of the segment map in use (pad-extended under v5), for the segment search.
            let sf_lut_pair: Option<(Arc<CudaSlice<u16>>, u32)> = match v5 {
                Some(p) => Some((p.lut.clone(), p.lut_sh)),
                None => self.v4_ncf_lut().ok(),
            };
            let (sf_lut, sf_lut_sh) = match sf_lut_pair.as_ref() {
                Some((l, sh)) => (l.clone(), *sh),
                None => (Arc::new(self.stream.clone_htod(&[0u16]).map_err(candle_core::Error::wrap)?), 0u32),
            };
            let launch_classic = |name: &str,
                                  folds: Option<&CudaSlice<u64>>,
                                  tgt: &[u64; 4],
                                  win: &CudaSlice<u64>|
             -> candle_core::Result<()> {
                let func = load_walk_func(&self.cuda, name)?;
                let mut b = func.builder();
                b.arg(wbases)
                    .arg(wprefix)
                    .arg(&wt_count)
                    .arg(&n_tiles)
                    .arg(&k)
                    .arg(&p[0])
                    .arg(&p[1])
                    .arg(&p[2])
                    .arg(&p[3])
                    .arg(&s[0])
                    .arg(&s[1])
                    .arg(&s[2])
                    .arg(&s[3])
                    .arg(&timestamp)
                    .arg(&tgt[0])
                    .arg(&tgt[1])
                    .arg(&tgt[2])
                    .arg(&tgt[3])
                    .arg(&start)
                    .arg(&batch)
                    .arg(&*h10_seeds)
                    .arg(&h10)
                    .arg(win)
                    .arg(&v5_n_pad)
                    .arg(&v5_k_pad);
                if let Some(f) = folds {
                    b.arg(f).arg(&inv_n).arg(&inv_p).arg(&*sf_lut).arg(&sf_lut_sh).arg(&n_fold);
                }
                unsafe {
                    b.launch(cfg).map_err(candle_core::Error::wrap)?;
                }
                Ok(())
            };
            // The decision belongs to one card, one model layout and one mode (with or without pad).
            static CLASSIC_SF: OnceLock<Mutex<std::collections::HashMap<(u32, u64, u64), bool>>> = OnceLock::new();
            let sf_cache = CLASSIC_SF.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
            let dev = ord as u32;
            let sf_key = (dev, n_tiles, v5_n_pad);
            let mut sf_state = sf_cache.lock().ok().and_then(|m| m.get(&sf_key).copied());
            // The kernel's modulo keeps 32 bits of the remainder: both tile counts must be <= 2^31.
            let sf_allowed = std::env::var("KERYX_POM_V4_CLASSIC_SF").ok().as_deref().map(str::trim) != Some("0")
                && n_tiles <= 1u64 << 31
                && v5_n_pad <= 1u64 << 31;
            let folds = if sf_allowed && sf_lut_pair.is_some() && sf_state != Some(false) {
                match v5 {
                    Some(p) => self.v5_classic_folds(p, n_tiles).ok(),
                    None => self.v4_snippet_folds().ok(),
                }
            } else {
                None
            }
            .filter(|f| f.len() as u64 == n_fold);

            if let (Some(f), None) = (folds.as_ref(), sf_state) {
                if batch >= 4096 {
                    // Six rounds with easy targets (one nonce in 32 .. 256 wins): both kernels must name
                    // the same first winner each time, and the last five rounds are timed in turn.
                    let probe = || -> candle_core::Result<Option<(f64, f64)>> {
                        // Every nonce of this batch: the final value of both walks must be equal.
                        {
                            let fa = unsafe { self.stream.alloc::<u64>(batch as usize) }.map_err(candle_core::Error::wrap)?;
                            let fb = unsafe { self.stream.alloc::<u64>(batch as usize) }.map_err(candle_core::Error::wrap)?;
                            launch_classic("pom_check_v4_seeded", None, &t, &fa)?;
                            launch_classic("pom_check_v4_classic_sf_seeded", Some(&**f), &t, &fb)?;
                            let a = self.stream.clone_dtoh(&fa).map_err(candle_core::Error::wrap)?;
                            let r = self.stream.clone_dtoh(&fb).map_err(candle_core::Error::wrap)?;
                            let differ = a.iter().zip(r.iter()).filter(|(x, y)| x != y).count();
                            if differ != 0 || a.len() != batch as usize {
                                log::warn!("PoM[gpu{}]: classic walk with tile table: {} of {} nonces differ from the plain kernel", dev, differ, batch);
                                return Ok(None);
                            }
                        }
                        let mut wa = self.stream.clone_htod(&[u64::MAX]).map_err(candle_core::Error::wrap)?;
                        let mut wb = self.stream.clone_htod(&[u64::MAX]).map_err(candle_core::Error::wrap)?;
                        let (mut ta, mut tb) = (f64::MAX, f64::MAX);
                        for (round, bits) in [5u32, 6, 7, 8, 6, 7].into_iter().enumerate() {
                            let easy = [u64::MAX, u64::MAX, u64::MAX, u64::MAX >> bits];
                            self.stream.memcpy_htod(&[u64::MAX], &mut wa).map_err(candle_core::Error::wrap)?;
                            self.stream.memcpy_htod(&[u64::MAX], &mut wb).map_err(candle_core::Error::wrap)?;
                            let t0 = std::time::Instant::now();
                            launch_classic("pom_mine_v4_seeded", None, &easy, &wa)?;
                            let a = self.stream.clone_dtoh(&wa).map_err(candle_core::Error::wrap)?;
                            let t1 = std::time::Instant::now();
                            launch_classic("pom_mine_v4_classic_sf_seeded", Some(&**f), &easy, &wb)?;
                            let r = self.stream.clone_dtoh(&wb).map_err(candle_core::Error::wrap)?;
                            let t2 = std::time::Instant::now();
                            if a != r || a[0] == u64::MAX {
                                log::warn!("PoM[gpu{}]: classic walk with tile table: cross-check round {round} differs ({:?} against {:?})", dev, r, a);
                                return Ok(None);
                            }
                            if round >= 1 {
                                ta = ta.min((t1 - t0).as_secs_f64());
                                tb = tb.min((t2 - t1).as_secs_f64());
                            }
                        }
                        Ok(Some((ta, tb)))
                    };
                    let ok = match probe() {
                        Ok(Some((ta, tb))) => {
                            let take = tb < ta * 0.99;
                            log::info!(
                                "PoM[gpu{}]: classic walk with tile table: all {3} nonces of the batch equal to the plain kernel; {:.2} ms against {:.2} ms per batch of {} -> {}",
                                dev,
                                tb * 1e3,
                                ta * 1e3,
                                batch,
                                if take { "used" } else { "not faster here, plain classic kept" }
                            );
                            take
                        }
                        Ok(None) => false,
                        Err(e) => {
                            log::warn!("PoM[gpu{}]: classic walk with tile table: probe did not run ({e}); plain classic kept", dev);
                            false
                        }
                    };
                    if let Ok(mut m) = sf_cache.lock() {
                        m.insert(sf_key, ok);
                    }
                    sf_state = Some(ok);
                    reset_winner(&mut winner)?;
                }
            }
            match (folds.as_ref(), sf_state) {
                (Some(f), Some(true)) => launch_classic("pom_mine_v4_classic_sf_seeded", Some(&**f), &t, &winner)?,
                _ => launch_classic("pom_mine_v4_seeded", None, &t, &winner)?,
            }
        }
        let mut w = [u64::MAX; 1];
        self.stream.memcpy_dtoh(&*winner, &mut w).map_err(candle_core::Error::wrap)?;
        Ok(if w[0] == u64::MAX { None } else { Some(start + w[0]) })
    }

    /// Whether the tensor-core v4 solver can run on this device: needs real int8
    /// mma SASS (sm_80+ — below that the module carries only the stub) and not
    /// force-disabled via `KERYX_POM_V4_TC=0`. Logged once per device.
    fn v4_tc_available(&self) -> bool {
        if std::env::var("KERYX_POM_V4_TC").ok().as_deref().map(str::trim) == Some("0") {
            return false;
        }
        // The DEVICE having sm_80+ is not enough: what matters is whether the WALK IMAGE we
        // actually loaded can supply sm_80+ code for `pom_mine_v4_tc`. The kernel is compiled
        // under `#if __CUDA_ARCH__ >= 800`; below that it is an EMPTY STUB. A PTX image
        // generated at compute_70/75 (the legacy/Pascal packages, POM_WALK_IMAGE=ptx, or a
        // source build without the committed fatbin) therefore carries ONLY that stub — the
        // driver JITs the stub for the Ampere card and the "walk" writes nothing at all:
        // no shares, and a hashrate inflated by however fast an empty kernel returns.
        // That combination (Ampere + legacy package — which is what a rig containing pre-sm_75
        // cards must run) is exactly the silent failure reported from the field.
        let image_kind = env!("POM_WALK_IMAGE_KIND");
        let image_arch = env!("POM_PTX_ARCH");
        let image_can_tc = image_kind == "fatbin"
            || image_arch
                .trim_start_matches("sm_")
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .and_then(|d| d.parse::<u32>().ok())
                .map(|sm| sm >= 80)
                .unwrap_or(false);
        match self.stream.context().compute_capability() {
            Ok((major, _)) => {
                let ok = major >= 8 && image_can_tc;
                static LOGGED: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
                let mut seen = LOGGED.get_or_init(|| Mutex::new(std::collections::HashSet::new())).lock().unwrap();
                if seen.insert(self.stream.context().ordinal() as u32) {
                    if ok {
                        log::info!("PoM v4: tensor-core solver active (sm_{}x, chase + mma.m16n8k32 pipeline).", major);
                    } else if major >= 8 {
                        log::warn!(
                            "PoM v4: sm_{}x supports the tensor-core solver but this build's walk image \
cannot ({} {}) — it carries only the sub-sm_80 stub. Using the classic dp4a kernel (correct, ~25% slower). \
Use the MODERN package (native sm_80-120 walk) on Ampere and newer.",
                            major,
                            image_kind,
                            image_arch
                        );
                    } else {
                        log::info!("PoM v4: sm_{}x has no int8 mma — using the classic dp4a kernel.", major);
                    }
                }
                ok
            }
            Err(_) => false,
        }
    }

    /// Authoritative gate for the tensor-core solver: `v4_tc_available()` (capability + image
    /// kind) AND a one-off runtime PROBE per device.
    ///
    /// The probe exists because "the image contains sm_80+ code" cannot be fully decided at
    /// compile time: the committed fatbin carries native SASS for sm_75;80;86;89;90;120 only, so
    /// a card outside that list (sm_87 Orin, sm_100/103 datacenter Blackwell) silently JITs the
    /// embedded compute_75 PTX — i.e. the EMPTY STUB again — and a stale fatbin may not export
    /// the symbol at all. Both fail the same silent way: no winners, fantasy hashrate.
    ///
    /// The probe runs the real chase+walk for ONE nonce against an all-0xFF (always-win) target:
    /// any real kernel must record that win. A stub writes nothing. On failure the device is
    /// demoted to the classic dp4a kernel for the process lifetime, loudly.
    fn v4_tc_usable(&self, n_tiles: u64, k: u32, p: &[u64; 4], s: &[u64; 4], timestamp: u64) -> bool {
        if !self.v4_tc_available() {
            return false;
        }
        static PROBED: OnceLock<Mutex<std::collections::HashMap<u32, bool>>> = OnceLock::new();
        let cache = PROBED.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
        let ord = self.stream.context().ordinal() as u32;
        if let Some(&ok) = cache.lock().unwrap().get(&ord) {
            return ok;
        }
        let ok = match self.v4_tc_probe(n_tiles, k, p, s, timestamp) {
            Ok(true) => {
                log::info!("PoM v4: tensor-core solver PROBE OK on GPU {} (1-nonce known-win recorded).", ord);
                true
            }
            Ok(false) => {
                log::error!(
                    "PoM v4: tensor-core solver PROBE FAILED on GPU {} — the walk kernel produced NO result \
for an always-win target, i.e. this build's image has no real sm_80+ code for this card (stub). \
Falling back to the classic dp4a kernel so the card mines CORRECTLY. If this is an Ampere or newer \
card, use the MODERN package to get the fast walk.",
                    ord
                );
                false
            }
            Err(e) => {
                log::error!(
                    "PoM v4: tensor-core solver PROBE ERROR on GPU {} ({e}) — falling back to the classic \
dp4a kernel.",
                    ord
                );
                false
            }
        };
        cache.lock().unwrap().insert(ord, ok);
        ok
    }

    /// One-nonce chase+walk with an always-win target. Ok(true) = a real TC kernel ran.
    fn v4_tc_probe(
        &self,
        n_tiles: u64,
        k: u32,
        p: &[u64; 4],
        s: &[u64; 4],
        timestamp: u64,
    ) -> candle_core::Result<bool> {
        let tc_warps = v4_tc_warps();
        let tc_pipe = v4_tc_pipe();
        let chase = load_walk_func(&self.cuda, "pom_mine_v4_chase_seeded")?;
        let walk = load_walk_func(&self.cuda, "pom_mine_v4_tc_seeded")?; // missing symbol -> Err -> classic
        let offsets = v4_offsets_buf(&self.stream, k as usize)?;
        let winner = self.stream.clone_htod(&[u64::MAX]).map_err(candle_core::Error::wrap)?;
        let h10_seeds = v4_h10_seeds_buf(&self.stream, 1)?;
        let (start, batch) = (0u64, 1u64);
        let view = offsets
            .try_slice(0..k as usize)
            .ok_or_else(|| candle_core::Error::Msg("PoM v4 probe: offsets slice".into()))?;
        let h0: u32 = 0; // probes always exercise the pre-H10 (reversible) seed fold
        let mut b = chase.builder();
        b.arg(&self.bases_dev)
            .arg(&self.prefix_dev)
            .arg(&self.t_count)
            .arg(&n_tiles)
            .arg(&k)
            .arg(&s[0])
            .arg(&s[1])
            .arg(&s[2])
            .arg(&s[3])
            .arg(&timestamp)
            .arg(&start)
            .arg(&batch)
            .arg(&*h10_seeds)
            .arg(&h0)
            .arg(&view);
        unsafe {
            b.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                .map_err(candle_core::Error::wrap)?;
        }
        let t_max = [u64::MAX, u64::MAX, u64::MAX, u64::MAX]; // all-0xFF target: any real walk wins
        let mut b = walk.builder();
        b.arg(&self.bases_dev)
            .arg(&self.prefix_dev)
            .arg(&self.t_count)
            .arg(&k)
            .arg(&p[0])
            .arg(&p[1])
            .arg(&p[2])
            .arg(&p[3])
            .arg(&s[0])
            .arg(&s[1])
            .arg(&s[2])
            .arg(&s[3])
            .arg(&timestamp)
            .arg(&t_max[0])
            .arg(&t_max[1])
            .arg(&t_max[2])
            .arg(&t_max[3])
            .arg(&start)
            .arg(&batch)
            .arg(&view)
            .arg(&*h10_seeds)
            .arg(&h0)
            .arg(&winner);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: ((tc_warps * 32) as u32, 1, 1),
                shared_mem_bytes: (tc_warps * 256 * (tc_pipe + 1) * 4) as u32,
            })
            .map_err(candle_core::Error::wrap)?;
        }
        self.stream.synchronize().map_err(candle_core::Error::wrap)?;
        let w = self.stream.clone_dtoh(&winner).map_err(candle_core::Error::wrap)?[0];
        Ok(w != u64::MAX)
    }

    /// Device LUT + shift for the chaseless walk's segment resolve; built once from this miner's
    /// exact prefix table and owned by this miner for the same lifetime as that table.
    fn v4_ncf_lut(&self) -> candle_core::Result<(Arc<CudaSlice<u16>>, u32)> {
        if self.t_count as u64 > u16::MAX as u64 {
            return Err(candle_core::Error::Msg("PoM v4 ncf: more segments than the u16 LUT can index".into()));
        }
        if let Some((lut, sh)) = self.v4_ncf_lut.get() {
            return Ok((lut.clone(), *sh));
        }
        let prefix: Vec<u64> = self.stream.clone_dtoh(&self.prefix_dev).map_err(candle_core::Error::wrap)?;
        let mut sh = 0u32;
        while (self.n_total_chunks >> sh) > 16384 {
            sh += 1;
        }
        let nbuck = (self.n_total_chunks >> sh) as usize + 1;
        let mut lut = vec![0u16; nbuck];
        let mut lo = 0usize;
        for (bk, e) in lut.iter_mut().enumerate() {
            let idx = (bk as u64) << sh;
            while lo + 1 < prefix.len() && prefix[lo + 1] <= idx {
                lo += 1;
            }
            *e = lo as u16;
        }
        let dev = Arc::new(self.stream.clone_htod(&lut).map_err(candle_core::Error::wrap)?);
        // A second caller can race the first build harmlessly; keep the first installed table and
        // let the losing temporary allocation drop. Production currently has one mining thread.
        let _ = self.v4_ncf_lut.set((dev, sh));
        let (lut, sh) = self.v4_ncf_lut.get().expect("NCF LUT set or raced");
        Ok((lut.clone(), *sh))
    }

    /// Lazily construct the sidecar's one-u64-per-tile snippet table from this miner's exact
    /// model-owned gather. The builder deliberately consumes the already verified NCF lower-bound
    /// LUT, keeping its segment resolution identical to both NCF and the canonical prefix table.
    fn v4_snippet_folds(&self) -> candle_core::Result<Arc<CudaSlice<u64>>> {
        let mut slot = self
            .v4_snippet_folds
            .lock()
            .map_err(|_| candle_core::Error::Msg("PoM v4 sidecar folds mutex poisoned".into()))?;
        if let Some(folds) = slot.as_ref() {
            return Ok(folds.clone());
        }
        let n_tiles = self.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        if n_tiles == 0 || n_tiles > u32::MAX as u64 {
            return Err(candle_core::Error::Msg("PoM v4 sidecar requires 1..=u32::MAX complete tiles".into()));
        }
        // Resolve the optional symbol before allocating persistent VRAM. Embedded production
        // fatbins predating the experiment simply return an error here and are skipped by tuning.
        let build = load_walk_func(&self.cuda, "pom_build_v4_snippet_folds_lut")?;
        let (lut, lut_sh) = self.v4_ncf_lut()?;
        let folds = Arc::new(unsafe { self.stream.alloc::<u64>(n_tiles as usize) }.map_err(candle_core::Error::wrap)?);
        const THREADS: u64 = 256;
        let mut b = build.builder();
        b.arg(&self.bases_dev)
            .arg(&self.prefix_dev)
            .arg(&self.t_count)
            .arg(&n_tiles)
            .arg(&*lut)
            .arg(&lut_sh)
            .arg(&*folds);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (((n_tiles + THREADS - 1) / THREADS) as u32, 1, 1),
                block_dim: (THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(candle_core::Error::wrap)?;
        }
        log::info!(
            "PoM[gpu{}]: sidecar snippet folds built lazily: {} tiles, {:.1} MiB fixed VRAM.",
            self.stream.context().ordinal(),
            n_tiles,
            n_tiles as f64 * 8.0 / (1024.0 * 1024.0)
        );
        *slot = Some(folds.clone());
        Ok(folds)
    }

    /// Snippet folds over the pad-extended map: entries [0, n_tiles) are the weight tiles, entries
    /// [n_tiles, n_tiles + n_pad) the pad tiles, each read through the same map and bucket table the
    /// walk uses. Built once per pad (`V5Pad::folds`).
    fn v5_classic_folds(&self, pad: &V5Pad, n_tiles: u64) -> candle_core::Result<Arc<CudaSlice<u64>>> {
        let mut slot =
            pad.folds.lock().map_err(|_| candle_core::Error::Msg("PoM v5 pad folds mutex poisoned".into()))?;
        if let Some(folds) = slot.as_ref() {
            return Ok(folds.clone());
        }
        let total = n_tiles + pad.n_pad;
        if n_tiles == 0 || total > u32::MAX as u64 {
            return Err(candle_core::Error::Msg("PoM v5 pad folds: tile count out of range".into()));
        }
        let build = load_walk_func(&self.cuda, "pom_build_v4_snippet_folds_lut")?;
        let folds = Arc::new(unsafe { self.stream.alloc::<u64>(total as usize) }.map_err(candle_core::Error::wrap)?);
        const THREADS: u64 = 256;
        let mut b = build.builder();
        b.arg(&pad.bases_dev).arg(&pad.prefix_dev).arg(&pad.t_count).arg(&total).arg(&*pad.lut).arg(&pad.lut_sh).arg(&*folds);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (((total + THREADS - 1) / THREADS) as u32, 1, 1),
                block_dim: (THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(candle_core::Error::wrap)?;
        }
        log::info!(
            "PoM[gpu{}]: snippet folds of {} weight and {} pad tiles built, {:.1} MiB.",
            self.stream.context().ordinal(),
            n_tiles,
            pad.n_pad,
            total as f64 * 8.0 / (1024.0 * 1024.0)
        );
        *slot = Some(folds.clone());
        Ok(folds)
    }

    /// Fold table for the lock-step "msf" layouts: built once per pad and then compared, entry by entry, with the
    /// fold of the tile bytes at the contiguous bases the walk reads. `None` when it cannot be built or one entry
    /// differs; the caller then uses the same layout without the table.
    fn v5_lockstep_folds(&self, wbase: u64, n_tiles: u64, pad: &V5Pad) -> Option<Arc<CudaSlice<u64>>> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        let mut checked = pad.folds_checked.lock().ok()?;
        if let Some(ok) = *checked {
            return if ok { pad.folds.lock().ok()?.clone() } else { None };
        }
        let run = || -> candle_core::Result<Option<Arc<CudaSlice<u64>>>> {
            let folds = self.v5_classic_folds(pad, n_tiles)?;
            let total = n_tiles + pad.n_pad;
            if folds.len() as u64 != total {
                return Ok(None);
            }
            let check = load_walk_func(&self.cuda, "pom_check_v5_folds")?;
            let mut bad = self.stream.clone_htod(&[0u32]).map_err(candle_core::Error::wrap)?;
            let pbase = pad._pad_buf.device_ptr(&self.stream).0 as u64;
            const THREADS: u64 = 256;
            let mut b = check.builder();
            b.arg(&wbase).arg(&n_tiles).arg(&pbase).arg(&pad.n_pad).arg(&*folds).arg(&mut bad);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (((total + THREADS - 1) / THREADS) as u32, 1, 1),
                    block_dim: (THREADS as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(candle_core::Error::wrap)?;
            }
            let n = self.stream.clone_dtoh(&bad).map_err(candle_core::Error::wrap)?[0];
            let ord = self.stream.context().ordinal();
            if n != 0 {
                log::warn!("PoM v5[gpu{}]: fold table: {} of {} entries differ from the tile bytes; table layouts stay off", ord, n, total);
                return Ok(None);
            }
            log::info!("PoM v5[gpu{}]: fold table checked: all {} entries equal the fold of their tile", ord, total);
            Ok(Some(folds))
        };
        let got = run().unwrap_or(None);
        *checked = Some(got.is_some());
        got
    }

    fn v4_release_snippet_folds(&self) {
        if let Ok(mut slot) = self.v4_snippet_folds.lock() {
            slot.take();
        }
        self.v4_release_tile_addrs();
    }

    fn v4_release_tile_addrs(&self) {
        if let Ok(mut slot) = self.v4_tile_addrs.lock() {
            slot.take();
        }
    }

    /// Per-tile device address of chunk 0 (or bit 0 set when the tile straddles a segment), built
    /// once on this stream from the same prefix/LUT the other consumers resolve through.
    fn v4_tile_addrs(&self) -> candle_core::Result<Arc<CudaSlice<u64>>> {
        let mut slot = self
            .v4_tile_addrs
            .lock()
            .map_err(|_| candle_core::Error::Msg("PoM v4 tile address mutex poisoned".into()))?;
        if let Some(addrs) = slot.as_ref() {
            return Ok(addrs.clone());
        }
        let n_tiles = self.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        if n_tiles == 0 || n_tiles > u32::MAX as u64 {
            return Err(candle_core::Error::Msg("PoM v4 tile addresses require 1..=u32::MAX complete tiles".into()));
        }
        let build = load_walk_func(&self.cuda, "pom_build_v4_tile_addrs_lut")?;
        let (lut, lut_sh) = self.v4_ncf_lut()?;
        let addrs = Arc::new(unsafe { self.stream.alloc::<u64>(n_tiles as usize) }.map_err(candle_core::Error::wrap)?);
        const THREADS: u64 = 256;
        let mut b = build.builder();
        b.arg(&self.bases_dev)
            .arg(&self.prefix_dev)
            .arg(&self.t_count)
            .arg(&n_tiles)
            .arg(&*lut)
            .arg(&lut_sh)
            .arg(&*addrs);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (((n_tiles + THREADS - 1) / THREADS) as u32, 1, 1),
                block_dim: (THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(candle_core::Error::wrap)?;
        }
        log::info!(
            "PoM[gpu{}]: sidecar tile addresses built: {} tiles, {:.1} MiB fixed VRAM.",
            self.stream.context().ordinal(),
            n_tiles,
            n_tiles as f64 * 8.0 / (1024.0 * 1024.0)
        );
        *slot = Some(addrs.clone());
        Ok(addrs)
    }

    fn v4_unallocated_sidecar_bytes(&self, backend: V4Backend) -> u64 {
        let per_table = (self.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS).saturating_mul(8);
        let mut bytes = 0;
        if backend.uses_sidecar() && self.v4_snippet_folds.lock().map(|slot| slot.is_none()).unwrap_or(true) {
            bytes += per_table;
        }
        if backend == V4Backend::SidecarAddrTensorCore
            && self.v4_tile_addrs.lock().map(|slot| slot.is_none()).unwrap_or(true)
        {
            bytes += per_table;
        }
        bytes
    }

    fn v4_sidecar_available(&self) -> bool {
        let setting = std::env::var("KERYX_POM_V4_SIDECAR").ok();
        let cc_major = self.stream.context().compute_capability().ok().map(|(major, _)| major as u32);
        v4_sidecar_enabled_for_cc(cc_major, setting.as_deref())
            && self.v4_tc_available()
            && self.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS <= u32::MAX as u64
    }

    /// Optional sidecar gate. Missing symbols are expected with the current embedded fatbin, so a
    /// failed probe only removes this candidate; it never changes Classic/TC/NCF availability.
    fn v4_sidecar_usable(
        &self,
        backend: V4Backend,
        n_tiles: u64,
        k: u32,
        p: &[u64; 4],
        s: &[u64; 4],
        timestamp: u64,
    ) -> bool {
        if !backend.uses_sidecar() || !self.v4_sidecar_available() || n_tiles == 0 {
            return false;
        }
        static PROBED: OnceLock<Mutex<HashMap<(u32, String, String, V4Backend), bool>>> = OnceLock::new();
        let ord = self.stream.context().ordinal() as u32;
        let key = (ord, v4_model_identity(ord), walk_image_identity(), backend);
        let cache = PROBED.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(ok) = cache.lock().ok().and_then(|g| g.get(&key).copied()) {
            return ok;
        }
        log::info!("PoM[gpu{}]: autotune probing {} candidate.", ord, backend.label());
        let ok = match self.v4_sidecar_probe(backend, n_tiles, k, p, s, timestamp) {
            Ok(true) => {
                log::info!("PoM[gpu{}]: {} candidate probe OK.", ord, backend.label());
                true
            }
            Ok(false) => {
                log::warn!(
                    "PoM[gpu{}]: {} candidate produced no always-win result; skipping it.",
                    ord,
                    backend.label()
                );
                false
            }
            Err(e) => {
                log::debug!(
                    "PoM[gpu{}]: optional {} candidate unavailable ({e}); keeping established solvers.",
                    ord,
                    backend.label()
                );
                false
            }
        };
        if let Ok(mut g) = cache.lock() {
            g.insert(key, ok);
        }
        ok
    }

    fn v4_sidecar_probe(
        &self,
        backend: V4Backend,
        n_tiles: u64,
        k: u32,
        p: &[u64; 4],
        s: &[u64; 4],
        timestamp: u64,
    ) -> candle_core::Result<bool> {
        let folds = self.v4_snippet_folds()?;
        let chase = load_walk_func(&self.cuda, "pom_mine_v4_chase_sidecar_seeded")?;
        let walk = load_walk_func(&self.cuda, backend.tc_walk_kernel())?;
        let sidecar_lut = if backend.uses_lut() { Some(self.v4_ncf_lut()?) } else { None };
        let tile_addrs = if backend == V4Backend::SidecarAddrTensorCore { Some(self.v4_tile_addrs()?) } else { None };
        let offsets = v4_offsets_buf(&self.stream, k as usize)?;
        let view = offsets
            .try_slice(0..k as usize)
            .ok_or_else(|| candle_core::Error::Msg("PoM v4 sidecar probe: offsets slice".into()))?;
        let winner = self.stream.clone_htod(&[u64::MAX]).map_err(candle_core::Error::wrap)?;
        let h10_seeds = v4_h10_seeds_buf(&self.stream, 1)?;
        let (start, batch, h10) = (0u64, 1u64, 0u32);
        let inv_n = u64::MAX / n_tiles;
        let mut b = chase.builder();
        b.arg(&*folds)
            .arg(&n_tiles)
            .arg(&inv_n)
            .arg(&k)
            .arg(&s[0])
            .arg(&s[1])
            .arg(&s[2])
            .arg(&s[3])
            .arg(&timestamp)
            .arg(&start)
            .arg(&batch)
            .arg(&*h10_seeds)
            .arg(&h10)
            .arg(&view);
        unsafe {
            b.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                .map_err(candle_core::Error::wrap)?;
        }
        let tc_warps = v4_tc_warps();
        let tc_pipe = backend.tc_pipe();
        let target = [u64::MAX; 4];
        let mut b = walk.builder();
        b.arg(&self.bases_dev)
            .arg(&self.prefix_dev)
            .arg(&self.t_count)
            .arg(&k)
            .arg(&p[0])
            .arg(&p[1])
            .arg(&p[2])
            .arg(&p[3])
            .arg(&s[0])
            .arg(&s[1])
            .arg(&s[2])
            .arg(&s[3])
            .arg(&timestamp)
            .arg(&target[0])
            .arg(&target[1])
            .arg(&target[2])
            .arg(&target[3])
            .arg(&start)
            .arg(&batch)
            .arg(&view);
        if let Some((lut, lut_sh)) = sidecar_lut.as_ref() {
            b.arg(&**lut).arg(lut_sh);
        }
        if let Some(addrs) = tile_addrs.as_ref() {
            b.arg(&**addrs);
        }
        b.arg(&*h10_seeds).arg(&h10).arg(&winner);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: ((tc_warps * 32) as u32, 1, 1),
                shared_mem_bytes: (tc_warps * 256 * (tc_pipe + 1) * 4) as u32,
            })
            .map_err(candle_core::Error::wrap)?;
        }
        self.stream.synchronize().map_err(candle_core::Error::wrap)?;
        Ok(self.stream.clone_dtoh(&winner).map_err(candle_core::Error::wrap)?[0] != u64::MAX)
    }

    /// UNTUNED default for the chaseless solver. Fleet-measured 2026-08-29: chaseless wins on every
    /// GDDR card (5090 +8%, 5080 +11%, 5070Ti +9%, 3070 +4-14%) but LOSES on HBM (170HX/sm_80:
    /// -14% — the latency profile favours the decoupled chase pipeline). The autotune measures and
    /// overrides this either way; the default only matters where tuning is skipped (--intensity,
    /// --only-inference, busy tune slot), so HBM-class parts (CC 8.0 A100/170HX, 9.0 H100) default
    /// to the chase+tc pipeline rather than sit on a known regression.
    fn v4_ncf_default(&self) -> bool {
        match self.stream.context().compute_capability() {
            Ok((8, 0)) | Ok((9, 0)) => false,
            Ok(_) => true,
            Err(_) => false,
        }
    }

    /// Whether the chaseless tensor-core solver may run here. Rides the same image/arch gate as the
    /// tc solver (the kernel sits under the same `__CUDA_ARCH__ >= 800` guard), so `KERYX_POM_V4_TC=0`
    /// (the "force classic" escape hatch) disables it too; `KERYX_POM_V4_NCF=0` disables ONLY the
    /// chaseless solver, falling back to chase+tc.
    fn v4_ncf_available(&self) -> bool {
        if std::env::var("KERYX_POM_V4_NCF").ok().as_deref().map(str::trim) == Some("0") {
            return false;
        }
        self.v4_tc_available() && self.t_count as u64 <= u16::MAX as u64
    }

    /// Gate for the chaseless solver: availability AND a one-off 1-nonce always-win probe per
    /// device (same rationale as `v4_tc_usable` — a stub or missing symbol mines nothing loudly
    /// fast, so it must be caught before the first real batch).
    fn v4_ncf_usable(&self, n_tiles: u64, k: u32, p: &[u64; 4], s: &[u64; 4], timestamp: u64) -> bool {
        if !self.v4_ncf_available() {
            return false;
        }
        static PROBED: OnceLock<Mutex<std::collections::HashMap<u32, bool>>> = OnceLock::new();
        let cache = PROBED.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
        let ord = self.stream.context().ordinal() as u32;
        if let Some(&ok) = cache.lock().unwrap().get(&ord) {
            return ok;
        }
        log::info!("PoM[gpu{}]: autotune probing chaseless candidate.", ord);
        let ok = match self.v4_ncf_probe(n_tiles, k, p, s, timestamp) {
            Ok(true) => {
                log::info!("PoM v4: chaseless solver PROBE OK on GPU {} (1-nonce known-win recorded).", ord);
                true
            }
            Ok(false) => {
                log::error!(
                    "PoM v4: chaseless solver PROBE FAILED on GPU {} — no result for an always-win \
target (stub image?). Falling back to the chase+tensor-core path.",
                    ord
                );
                false
            }
            Err(e) => {
                log::error!(
                    "PoM v4: chaseless solver PROBE ERROR on GPU {} ({e}) — falling back to the \
chase+tensor-core path.",
                    ord
                );
                false
            }
        };
        cache.lock().unwrap().insert(ord, ok);
        ok
    }

    /// One-nonce chaseless walk with an always-win target. Ok(true) = a real kernel ran.
    fn v4_ncf_probe(
        &self,
        n_tiles: u64,
        k: u32,
        p: &[u64; 4],
        s: &[u64; 4],
        timestamp: u64,
    ) -> candle_core::Result<bool> {
        let walk = load_walk_func(&self.cuda, "pom_mine_v4_ncf_seeded")?; // missing symbol -> Err -> tc path
        let (lut, lut_sh) = self.v4_ncf_lut()?;
        let inv_n = u64::MAX / n_tiles;
        let warps = v4_ncf_warps();
        let winner = self.stream.clone_htod(&[u64::MAX]).map_err(candle_core::Error::wrap)?;
        let h10_seeds = v4_h10_seeds_buf(&self.stream, 1)?;
        let (start, batch) = (0u64, 1u64);
        let t_max = [u64::MAX, u64::MAX, u64::MAX, u64::MAX];
        let mut b = walk.builder();
        b.arg(&self.bases_dev)
            .arg(&self.prefix_dev)
            .arg(&self.t_count)
            .arg(&n_tiles)
            .arg(&k)
            .arg(&p[0])
            .arg(&p[1])
            .arg(&p[2])
            .arg(&p[3])
            .arg(&s[0])
            .arg(&s[1])
            .arg(&s[2])
            .arg(&s[3])
            .arg(&timestamp)
            .arg(&t_max[0])
            .arg(&t_max[1])
            .arg(&t_max[2])
            .arg(&t_max[3])
            .arg(&start)
            .arg(&batch)
            .arg(&*lut)
            .arg(&lut_sh)
            .arg(&inv_n)
            .arg(&*h10_seeds)
            .arg(&0u32)
            .arg(&winner)
            .arg(&0u64) // n_pad: probe runs the pure v4 walk
            .arg(&0u64) // inv_p
            .arg(&0u32); // k_pad
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: ((warps * 32) as u32, 1, 1),
                shared_mem_bytes: (warps as u32) * 3 * 1024,
            })
            .map_err(candle_core::Error::wrap)?;
        }
        self.stream.synchronize().map_err(candle_core::Error::wrap)?;
        let w = self.stream.clone_dtoh(&winner).map_err(candle_core::Error::wrap)?[0];
        Ok(w != u64::MAX)
    }
}

// Per-GPU PoM miners. Host-side WeightIndex remains shared; only the CUDA-resident worker state
// is duplicated per device. This avoids all workers contending over a single GPU0-bound miner.
/// Prefix of the pad-allocation failure message (the dispatcher turns it into an actionable pause).
const PAD_ALLOC_ERR: &str = "context pad does not fit";

/// Free VRAM (MiB) of the current CUDA context, 0 when unknown.
fn free_vram_mib() -> u64 {
    candle_core::cuda_backend::cudarc::driver::result::mem_get_info().map_or(0, |(free, _)| free as u64 >> 20)
}

/// Runs `log` at most once per 30 s per (device, kind) — for per-batch paths that would otherwise
/// repeat the same warning 40 times a second.
fn log_throttled(device_id: u32, kind: &'static str, log: impl FnOnce()) {
    static LAST: OnceLock<Mutex<HashMap<(u32, &'static str), std::time::Instant>>> = OnceLock::new();
    let mut g = LAST.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|p| p.into_inner());
    let now = std::time::Instant::now();
    if g.get(&(device_id, kind)).is_some_and(|t| now.duration_since(*t).as_secs() < 30) {
        return;
    }
    g.insert((device_id, kind), now);
    drop(g);
    log();
}

/// Frees the PoM v5 context pad of `device_id` so an inference can take the full context back;
/// the next post-gate grind refills it (H15 "VRAM dance", see `mine_v4`).
pub fn release_pad(device_id: u32) {
    let miner = miners().lock().ok().and_then(|g| g.get(&device_id).cloned());
    if let Some(m) = miner {
        if m.drop_v5_pad() {
            log::info!("PoM v5: context pad released on GPU {} (inference needs the VRAM)", device_id);
        }
    }
}

fn miners() -> &'static Mutex<HashMap<u32, Arc<PomGpuMiner>>> {
    static MINERS: OnceLock<Mutex<HashMap<u32, Arc<PomGpuMiner>>>> = OnceLock::new();
    MINERS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn install_generations() -> &'static Mutex<HashMap<u32, u64>> {
    static GENERATIONS: OnceLock<Mutex<HashMap<u32, u64>>> = OnceLock::new();
    GENERATIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn install_generation(device_id: u32) -> u64 {
    install_generations().lock().ok().and_then(|g| g.get(&device_id).copied()).unwrap_or(0)
}

/// CUDA ordinals this process's PoM walk is installed on (its `--cuda-device` set), ascending.
/// Empty until the first PoM-active job installs a miner. Used to place OPoI inference on the
/// process's OWN card(s) instead of a global "biggest" GPU — see `slm::inference_gpu_ordinal`.
pub fn walk_devices() -> Vec<u32> {
    let mut v: Vec<u32> = miners().lock().map(|g| g.keys().copied().collect()).unwrap_or_default();
    v.sort_unstable();
    v
}

// Guards the one-time host index build per canonical GGUF path (so mixed-model multi-GPU rigs
// validate/build distinct models in parallel while cards sharing a model still deduplicate).
// Under `--low-ram`, falls back to one global lock to keep peak host RAM bounded to one model.
fn index_build_lock_for(gguf: &str) -> Arc<Mutex<()>> {
    static GLOBAL_LOCK: OnceLock<Arc<Mutex<()>>> = OnceLock::new();
    if low_ram() {
        return Arc::clone(GLOBAL_LOCK.get_or_init(|| Arc::new(Mutex::new(()))));
    }
    static PER_MODEL: OnceLock<Mutex<HashMap<std::path::PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let key = std::fs::canonicalize(gguf).unwrap_or_else(|_| std::path::PathBuf::from(gguf));
    let map = PER_MODEL.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = map.lock().unwrap_or_else(|p| p.into_inner());
    Arc::clone(g.entry(key).or_insert_with(|| Arc::new(Mutex::new(()))))
}

/// Install the GPU miner for a specific CUDA device.
pub fn install(device_id: u32, m: PomGpuMiner) {
    if let Ok(mut g) = miners().lock() {
        g.insert(device_id, Arc::new(m));
    }
    if let Ok(mut generations) = install_generations().lock() {
        let generation = generations.entry(device_id).or_insert(0);
        *generation = generation.wrapping_add(1).max(1);
    }
    // This card just came online — clear any prior "sat out" latch so a future genuine sit-out
    // re-logs, and it is no longer counted among the halted cards.
    clear_sat_out(device_id);
    clear_server_raw_walk_backoff(device_id);
    set_walk_drain_failed(device_id, false);
    // --wait-ready: this card's walk is resident = the card is set up (idempotent, cheap).
    crate::wait_ready::mark_ready(device_id as u64);
}

/// Cards that exhausted every tier they could fit/serve and are sitting this run out. Tracked ONLY
/// to (a) log each card's sit-out once, not every retry, and (b) decide when the LAST card has
/// fallen so the halt becomes a genuine rig-wide staging error. Never gates a mining card.
fn sat_out_devices() -> &'static Mutex<std::collections::HashSet<u32>> {
    static SAT_OUT: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    SAT_OUT.get_or_init(|| Mutex::new(std::collections::HashSet::new()))
}
fn clear_sat_out(device_id: u32) {
    if let Ok(mut s) = sat_out_devices().lock() {
        s.remove(&device_id);
    }
}
/// Returns true the FIRST time `device_id` is recorded as sat-out (so callers log once per card).
fn record_sat_out(device_id: u32) -> bool {
    sat_out_devices().lock().map(|mut s| s.insert(device_id)).unwrap_or(false)
}

/// Halt THIS card's staging without falsely suspending the whole rig. A per-card condition (this
/// card can't fit/serve any tier) must NOT raise the process-wide staging error while OTHER cards
/// are mining — that error is what the hashrate logger prints as "MODEL STAGING FAILED — mining is
/// suspended", which on a mixed rig hides the fact that the fitting cards ARE mining. So: if any
/// other card currently has a resident walk, sit this card out (log once) and leave the rig-wide
/// error clear. Only when NO other card is mining does this become a genuine rig-wide error the
/// operator must see (single-card rig, or every card exhausted). `install()` clears the latch when
/// a card recovers, and the existing clear-on-install unsets a rig-wide error raised during a
/// startup race where this card halted moments before a bigger card came up.
/// True when any device OTHER than `device_id` is in the installed set. Pure (no globals) so the
/// mixed-rig sit-out decision is unit-testable without CUDA-backed miners.
fn any_other_device(installed: &[u32], device_id: u32) -> bool {
    installed.iter().any(|&d| d != device_id)
}
fn halt_device_staging(device_id: u32, msg: String) {
    let installed: Vec<u32> = miners().lock().map(|g| g.keys().copied().collect()).unwrap_or_default();
    let others_mining = any_other_device(&installed, device_id);
    if others_mining {
        if record_sat_out(device_id) {
            log::warn!(
                "PoM[gpu{}]: sitting this card out — {} Other GPU(s) are mining, so the rig keeps \
                 running; this card idles (0 h/s, not counted) until a fitting/serveable model exists.",
                device_id,
                msg
            );
        }
    } else {
        // No other card is mining — this is a real rig-wide stall the operator must see.
        crate::slm::set_staging_error(msg);
    }
}

/// Removes only `device_id`'s entry from a `device -> miner` map, leaving every other device's
/// entry untouched. Pulled out as a tiny generic helper (over the map's value type) purely so
/// this scoping behavior is unit-testable without a real, CUDA-backed `PomGpuMiner` — production
/// always calls it through `uninstall` against `HashMap<u32, Arc<PomGpuMiner>>`.
fn remove_device_entry<T>(map: &mut HashMap<u32, T>, device_id: u32) -> Option<T> {
    map.remove(&device_id)
}

/// Block until `item` is the only remaining handle, or the deadline passes; returns whether the
/// wait succeeded. Upstream aa29fd2 — drains an in-flight walk that cloned the miner Arc before we
/// let the caller free the tensors that walk reads.
fn wait_for_owner_count_at_most<T>(item: &Arc<T>, max_owners: usize, timeout: std::time::Duration) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    while Arc::strong_count(item) > max_owners {
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    true
}

fn wait_for_sole_owner<T>(item: &Arc<T>, timeout: std::time::Duration) -> bool {
    wait_for_owner_count_at_most(item, 1, timeout)
}

/// Drop the GPU miner for `device_id` only, releasing its hold on that device's mining-model VRAM
/// (shared Arcs + gather) so the inference engine can load another model there. Mining on that
/// device is paused during inference anyway.
///
/// Scoped to a single device on purpose: only the device colocated with inference (CUDA device 0
/// — see the `Device::new_cuda(0)` call in `slm::load_and_run_inference`) ever shares VRAM with
/// the inference engine via `load_shared`'s zero-dup path, or otherwise needs to make room for an
/// inference model swap. Other devices in a multi-GPU rig run fully standalone `PomGpuMiner`s
/// (`PomGpuMiner::load`) that never touch the inference engine's VRAM. A previous version of this
/// function called `g.clear()`, dropping every device's resident miner on every inference model
/// swap — needlessly forcing GPU1+ rigs to fully reload their GGUF from disk and rebuild the
/// gather index (`ensure_installed_inner`'s own doc comment calls this reload "Heavy") even though
/// nothing about them changed.
pub fn uninstall(device_id: u32) {
    let _ = uninstall_released(device_id);
}

fn failed_walk_drains() -> &'static Mutex<std::collections::HashSet<u32>> {
    static FAILED: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    FAILED.get_or_init(|| Mutex::new(std::collections::HashSet::new()))
}

fn set_walk_drain_failed(device_id: u32, failed: bool) {
    if let Ok(mut devices) = failed_walk_drains().lock() {
        if failed {
            devices.insert(device_id);
        } else {
            devices.remove(&device_id);
        }
    }
}

/// Sticky per-card lifecycle status for inference/model-swap coordinators. A true result means the
/// old walk still owns model pointers and those weights MUST NOT be freed or replaced yet.
pub fn walk_drain_failed(device_id: u32) -> bool {
    failed_walk_drains().lock().map(|g| g.contains(&device_id)).unwrap_or(true)
}

/// `uninstall`, reporting whether the miner's VRAM was actually released.
///
/// `false` means a walk thread still holds the handle after the timeout, so the old table is STILL
/// RESIDENT. That matters to the caller: rebuilding on top of it allocates a SECOND full table, and
/// on a card whose model nearly fills it that fails as `CUBLAS_STATUS_NOT_INITIALIZED` — the
/// restart loop reported from the field on 10 GB RTX 3080s.
#[must_use = "a false result means the old walk still owns model memory; do not reload/free it"]
pub fn uninstall_released(device_id: u32) -> bool {
    crate::wait_ready::mark_not_ready(device_id as u64);
    let removed = match miners().lock() {
        Ok(mut g) => remove_device_entry(&mut g, device_id),
        Err(_) => None,
    };
    // BARRIER before the caller frees any VRAM this miner walks over (upstream aa29fd2): a mining
    // thread clones the handle out of the map and launches OUTSIDE the map lock, so removing the
    // entry does not stop an in-flight walk. Its launch synchronizes before it drops its handle, so
    // waiting for the last handle to drop is enough. Freeing under a live walk raises a sticky
    // CUDA_ERROR_ILLEGAL_ADDRESS that poisons the device's context for every user of it, inference
    // included.
    let released = match removed {
        Some(miner) => {
            if wait_for_sole_owner(&miner, std::time::Duration::from_secs(30)) {
                // Upstream v0.6.3: frees are stream-ordered. Drop the walk here and synchronize, so
                // its VRAM is back before the caller loads the next model (an era gate on a card
                // the new model only just fits).
                let stream = Arc::clone(&miner.stream);
                let _ = stream.context().bind_to_thread();
                drop(miner);
                let _ = stream.synchronize();
                true
            } else {
                log::error!(
                    "PoM[gpu{}]: a walk still holds the miner after 30s — its table stays resident, so \
                     this card will NOT be rebuilt until the walk lets go (rebuilding now would need a \
                     second copy of the model and fail with CUBLAS_STATUS_NOT_INITIALIZED).",
                    device_id
                );
                // Keep the handle so the VRAM can be reclaimed the moment the stuck walk drops its
                // own — otherwise the table would be orphaned for the life of the process and the
                // card could never come back without a restart.
                let q = QUARANTINE.get_or_init(|| Mutex::new(HashMap::new()));
                if let Ok(mut g) = q.lock() {
                    g.insert(device_id, miner);
                }
                false
            }
        }
        None => true,
    };
    // The offset buffers belong to the walk that just went away. They were previously kept forever in
    // per-device caches, so every rebuild had to fit a fresh table around them — 102 MiB per card at
    // the current default batch. Only safe to drop once nothing holds the miner any more: a stuck
    // walk may still be reading them.
    if released {
        v4_release_offsets(device_id as usize);
    }
    set_walk_drain_failed(device_id, !released);
    released
}

/// Cards whose previous walk table could not be released. Rebuilding one of these allocates a second
/// full model copy and dies as CUBLAS_STATUS_NOT_INITIALIZED on any card without a spare model's
/// worth of VRAM, so the rebuild is skipped until the stuck walk lets go.
static TABLE_STUCK: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();

/// Miners whose walk would not let go in time. Held here (not dropped) so that when the stuck walk
/// finally returns, the last handle is ours and dropping it actually frees the table.
static QUARANTINE: OnceLock<Mutex<HashMap<u32, Arc<PomGpuMiner>>>> = OnceLock::new();

fn set_table_stuck(device_id: u32, stuck: bool) {
    let m = TABLE_STUCK.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if let Ok(mut g) = m.lock() {
        if stuck {
            g.insert(device_id);
        } else {
            g.remove(&device_id);
        }
    }
}

/// True while this card still holds a walk table nobody released. Re-checked cheaply: once the stuck
/// walk finally drops its handle the table frees itself, so the card is allowed to rebuild again.
fn table_stuck(device_id: u32) -> bool {
    let Some(m) = TABLE_STUCK.get() else { return false };
    let stuck = m.lock().map(|g| g.contains(&device_id)).unwrap_or(false);
    if !stuck {
        return false;
    }
    // Self-heal: if the stuck walk has finally dropped its handle, ours is the only one left — drop
    // it, which frees the table, and let the card rebuild normally on the next pass.
    let freed = {
        let Some(q) = QUARANTINE.get() else { return true };
        let Ok(mut g) = q.lock() else { return true };
        match g.get(&device_id) {
            Some(m) if Arc::strong_count(m) == 1 => {
                g.remove(&device_id);
                true
            }
            Some(_) => false,
            None => true,
        }
    };
    if freed {
        v4_release_offsets(device_id as usize);
        set_table_stuck(device_id, false);
        set_walk_drain_failed(device_id, false);
        log::info!(
            "PoM[gpu{}]: the stuck walk finally released its table — VRAM reclaimed, rebuilding this card.",
            device_id
        );
        return false;
    }
    true
}

/// Drops this device's cached offset buffers and any speculative chase result.
fn v4_release_chase_offsets(ord: usize) {
    if let Some(m) = V4_OFFSETS.get() {
        if let Ok(mut g) = m.lock() {
            g.remove(&ord);
        }
    }
    if let Some(m) = V4_OFFSETS_B.get() {
        if let Ok(mut g) = m.lock() {
            g.remove(&ord);
        }
    }
    if let Some(m) = V4_PREFETCH.get() {
        if let Ok(mut g) = m.lock() {
            g.remove(&ord);
        }
    }
    if let Some(m) = V5_SEED_PREFETCH.get() {
        if let Ok(mut g) = m.lock() {
            g.remove(&ord);
        }
    }
}

/// Drops all batch-sized walk scratch for this device after the walk itself has drained.
fn v4_release_offsets(ord: usize) {
    v4_release_chase_offsets(ord);
    v5_set_winner_clean(ord, false);
    if let Some(m) = V5_WALK_EMA.get() {
        if let Ok(mut g) = m.lock() {
            g.remove(&ord);
        }
    }
    if let Some(m) = V4_H10_SEEDS.get() {
        if let Ok(mut g) = m.lock() {
            g.remove(&ord);
        }
    }
    if let Some(m) = V4_H10_SEEDS_B.get() {
        if let Ok(mut g) = m.lock() {
            g.remove(&ord);
        }
    }
    if let Some(m) = V4_WINNER.get() {
        if let Ok(mut g) = m.lock() {
            g.remove(&ord);
        }
    }
}

/// Whether the GPU miner is currently installed for `device_id`.
pub fn is_installed(device_id: u32) -> bool {
    miners().lock().map(|g| g.contains_key(&device_id)).unwrap_or(false)
}

/// True while the GPU miner is being (re)built — a heavy one-time model load that blocks the
/// mining worker. The PoW stall watchdog treats this like an inference pause, not a crash.
static LOADING: AtomicUsize = AtomicUsize::new(0);

/// Whether a PoM model load/rebuild is in progress (worker intentionally paused, not stalled).
pub fn is_loading() -> bool {
    LOADING.load(Ordering::Relaxed) > 0
}

/// Hard inference gate (ported from upstream Keryx-Labs/keryx-miner d35f85fc, adapted to our
/// per-GPU pool). Raised before an OPoI model swap frees a card's walk, lowered once the swap is
/// done. While raised, `mine()` returns immediately so the worker starts no NEW walk batch — that
/// lets `uninstall()`'s `wait_for_sole_owner` barrier see the last handle drop and free VRAM
/// cleanly, instead of timing out and freeing under a live walk (the CUDA_ERROR_ILLEGAL_ADDRESS
/// "inference while the model is loading" crash on mixed rigs).
static INFERENCE_PAUSED: AtomicUsize = AtomicUsize::new(0);

/// Per-GPU pause bitmask (bit N = CUDA ordinal N is mid model-swap). Per-card rather than global so
/// one card serving OPoI does not stall the whole rig — only the card whose weights are being freed
/// and reloaded has to stand still.
static INFERENCE_PAUSED_MASK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn inference_pause_counts() -> &'static Mutex<HashMap<usize, usize>> {
    static COUNTS: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();
    COUNTS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn set_inference_paused(paused: bool) {
    if paused {
        INFERENCE_PAUSED.fetch_add(1, Ordering::AcqRel);
    } else {
        let _ = INFERENCE_PAUSED.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| Some(n.saturating_sub(1)));
    }
}

pub fn inference_paused() -> bool {
    INFERENCE_PAUSED.load(Ordering::Acquire) != 0
}

/// Mark `gpu` as mid-swap (or clear it). MUST bracket every llama uninstall/reload: while the bit is
/// set the grind loop must neither run a walk on that card nor rebuild one.
pub fn set_inference_paused_on(gpu: usize, paused: bool) {
    if gpu >= 64 {
        set_inference_paused(paused); // absurd ordinal: fall back to the global flag
        return;
    }
    let bit = 1u64 << gpu;
    let mut counts = inference_pause_counts().lock().unwrap_or_else(|p| p.into_inner());
    if paused {
        let count = counts.entry(gpu).or_insert(0);
        *count = count.saturating_add(1);
        if *count == 1 {
            INFERENCE_PAUSED_MASK.fetch_or(bit, Ordering::AcqRel);
        }
    } else {
        if let Some(count) = counts.get_mut(&gpu) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                counts.remove(&gpu);
                INFERENCE_PAUSED_MASK.fetch_and(!bit, Ordering::AcqRel);
            }
        }
    }
}

/// Whether `device_id` must hold off mining right now: its own swap bit, or the global flag.
///
/// THIS IS A CRASH GUARD, not an optimisation. On the inference card the walk gathers ZERO-DUP —
/// its base pointers address the llama engine's resident weights directly. If a walk runs (or is
/// rebuilt) while llama frees/reloads that model, it dereferences freed VRAM:
/// CUDA_ERROR_ILLEGAL_ADDRESS, which is STICKY — the context is poisoned, so llama's next
/// cudaFreeHost fails inside ggml and calls ggml_abort(), taking the process down (field reports of
/// a crash-restart loop 10-20 min in, i.e. on the first or second OPoI probe). The flag existed for
/// exactly this but had NO reader on the CUDA path, so the guard never engaged.
pub fn inference_paused_for(device_id: u32) -> bool {
    if INFERENCE_PAUSED.load(Ordering::Acquire) != 0 {
        return true;
    }
    let g = device_id as usize;
    g < 64 && (INFERENCE_PAUSED_MASK.load(Ordering::Acquire) & (1u64 << g)) != 0
}

/// Devices whose mining model is currently being staged. The owner thread is recorded so the
/// install-time inference self-test can enter the drain gate re-entrantly; a request on any other
/// thread defers until staging has either published the resident miner or unwound. Keeping this
/// state separate from `miners()` closes the empty-map window where inference previously concluded
/// that a card was idle while `ensure_installed` was already allocating/loading on it.
fn installing_devices() -> &'static Mutex<HashMap<u32, std::thread::ThreadId>> {
    static INSTALLING: OnceLock<Mutex<HashMap<u32, std::thread::ThreadId>>> = OnceLock::new();
    INSTALLING.get_or_init(|| Mutex::new(HashMap::new()))
}

struct DeviceInstallGuard {
    device_id: u32,
    owner: std::thread::ThreadId,
}

impl DeviceInstallGuard {
    fn begin(device_id: u32) -> Option<Self> {
        let owner = std::thread::current().id();
        let mut installing = installing_devices().lock().unwrap_or_else(|p| p.into_inner());
        // This check and publication share one mutex with the drain-side observation. Thus either
        // staging wins and inference defers, or inference raises the pause first and staging defers.
        if inference_paused_for(device_id) || installing.contains_key(&device_id) {
            return None;
        }
        installing.insert(device_id, owner);
        Some(Self { device_id, owner })
    }
}

impl Drop for DeviceInstallGuard {
    fn drop(&mut self) {
        let mut installing = installing_devices().lock().unwrap_or_else(|p| p.into_inner());
        if installing.get(&self.device_id) == Some(&self.owner) {
            installing.remove(&self.device_id);
        }
    }
}

/// Hold one CUDA card's walk idle for the full lifetime of an inference generation, without
/// uninstalling its resident table. Setting the per-card bit prevents new clones; waiting until the
/// map handle plus our local handle are the only owners drains a batch that passed the worker's
/// pause check just before we raised the bit. The mining call synchronizes its CUDA stream before it
/// drops that transient owner, so this is also the required GPU completion barrier.
pub struct InferenceDrainGuard(usize);

impl Drop for InferenceDrainGuard {
    fn drop(&mut self) {
        set_inference_paused_on(self.0, false);
    }
}

pub fn pause_and_drain_for_inference(
    gpu: usize,
) -> Result<InferenceDrainGuard, crate::inference_coord::DeferredReason> {
    set_inference_paused_on(gpu, true);
    let guard = InferenceDrainGuard(gpu);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let current = std::thread::current().id();
    let staged_by_other_thread = installing_devices()
        .lock()
        .map(|installing| installing.get(&(gpu as u32)).map(|owner| owner != &current).unwrap_or(false))
        .unwrap_or(true);
    if staged_by_other_thread {
        // An installer may itself need the inference lease we hold. Never wait on it here:
        // release our pause/lease and let the install-time probe complete on its owning thread.
        return Err(crate::inference_coord::DeferredReason::InstallBusy);
    }
    let resident = miners().lock().ok().and_then(|map| map.get(&(gpu as u32)).cloned());
    if let Some(miner) = resident {
        // Baseline owners here are the map entry and this local clone. Any count above two belongs
        // to an in-flight walk/autotune call and must finish before inference may touch the card.
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() || !wait_for_owner_count_at_most(&miner, 2, remaining) {
            log::error!("PoM[gpu{}]: walk did not drain within 30s — refusing to overlap GPU inference", gpu);
            return Err(crate::inference_coord::DeferredReason::WalkBusy); // guard clears the pause
        }
    }
    Ok(guard)
}

/// Transient GPU runtime fault classifier (upstream Keryx-Labs/keryx-miner@278098b): the
/// ILLEGAL_ADDRESS class — a kernel dereferenced garbage (driver hiccup, ECC blip, a stale
/// gather pointer after an inference eviction race). The faulting CUDA context is poisoned but
/// the DEVICE is fine: dropping every resource bound to that context and rebuilding recovers it.
/// Explicitly NOT transient: OOM (retrying the same load just fails again — the existing
/// fallback/eviction logic handles it) and the box-wide poison class (CUDA_ERROR_DEINITIALIZED /
/// Xid-79 "fell off the bus" — no rebuild can help, existing behavior/reboot applies).
///
/// Error-string sources this must match (all funnel through `candle_core::Error` `Display`):
/// cudarc `DriverError` Display/Debug prints the enum name + driver text, e.g.
/// `DriverError(CUDA_ERROR_ILLEGAL_ADDRESS, "an illegal memory access was encountered")` —
/// wrapped unchanged by `candle_core::Error::wrap` in `PomGpuMiner::{mine,load*}`.
fn is_transient_gpu_runtime_fault(err: &str) -> bool {
    let s = err.to_ascii_lowercase();
    s.contains("illegal address")
        || s.contains("illegal memory")
        || s.contains("cuda_error_illegal_address")
        || s.contains("invalid device pointer")
        || s.contains("misaligned address")
}

/// Drop everything the faulted GPU's next cycle would otherwise reuse: its walk miner (gather
/// pointers into now-poisoned context memory) and — only if THIS gpu hosts it — the in-process
/// llama engine (the zero-dup walk gathers over its resident tensors; `unload_for_gpu` is a
/// scoped no-op when the engine lives on another card, so other GPUs keep mining untouched).
/// Order matters: uninstall the walk FIRST so no gather can run over tensors llama then frees.
/// The worker loop rebuilds via `ensure_installed` on its next iteration (`is_installed` = false).
fn reset_stale_gpu_state(device_id: u32) {
    // Bracket the teardown with this card's pause bit for the same reason the model swap does: the
    // walk and the llama engine share VRAM on the inference card, so nothing may touch (or rebuild)
    // the walk while we free them. RAII-cleared, so a panic in here still resumes the card.
    struct PauseGuard(u32);
    impl Drop for PauseGuard {
        fn drop(&mut self) {
            set_inference_paused_on(self.0 as usize, false);
        }
    }
    set_inference_paused_on(device_id as usize, true);
    let _resume = PauseGuard(device_id);
    // A route proof certifies both a model and this exact live GPU context. Tear it down before the
    // engine so capability announcements cannot retain or select stale state during recovery.
    crate::slm::invalidate_inference_routes_on_gpu(device_id as usize, "gpu_runtime_context_reset");
    // Is this device's context still usable, or did the fault poison it? The answer decides whether
    // llama's model may be freed normally or must be abandoned: `llama_free` on a poisoned context
    // aborts the entire process (see `llama_engine::abandon_for_gpu`), which is how a single card's
    // fault turned into a whole-rig restart loop in the field. The probe clones the miner handle
    // only briefly — it must be dropped before `uninstall`, which waits for sole ownership.
    let healthy = {
        let m = miners().lock().ok().and_then(|g| g.get(&device_id).cloned());
        match m {
            Some(m) => m.stream.synchronize().is_ok(),
            None => true,
        }
    };
    let released = uninstall_released(device_id);
    set_table_stuck(device_id, !released);
    if healthy {
        crate::llama_engine::unload_for_gpu(device_id as usize);
    } else {
        let had_engine = crate::llama_engine::abandon_for_gpu(device_id as usize);
        log::error!(
            "PoM[gpu{}]: this device's CUDA context is poisoned (a sticky fault survives a \
             synchronize){} — the card cannot be recovered without restarting the miner. Other GPUs \
             keep mining; restart the process to bring this one back.",
            device_id,
            if had_engine { ", so its llama model was abandoned rather than freed" } else { "" }
        );
    }
}

/// TEST-ONLY fault injection — dev knob, never set this in production. `KERYX_FAULT_INJECT_GPU=
/// <cuda ordinal>` makes the NEXT mine() call on that ordinal report a synthetic transient fault
/// (ILLEGAL_ADDRESS class) exactly ONCE per process (armed at first check, consumed by an
/// AtomicBool swap), so the per-GPU recovery path can be live-validated on a healthy rig: the
/// injected fault must drop that GPU's state and rebuild next cycle while other GPUs keep mining.
fn take_injected_fault(device_id: u32) -> bool {
    static TARGET: OnceLock<Option<u32>> = OnceLock::new();
    static ARMED: AtomicBool = AtomicBool::new(true);
    let target =
        *TARGET.get_or_init(|| std::env::var("KERYX_FAULT_INJECT_GPU").ok().and_then(|s| s.trim().parse::<u32>().ok()));
    matches!(target, Some(t) if t == device_id) && ARMED.swap(false, Ordering::Relaxed)
}

/// Convenience: v4 (relaunch) grind via the installed miner for a specific device. Same transient-
/// fault teardown path as `mine`; block autotune is irrelevant (v4 is one block per nonce).
/// v4 grind-batch sizing from the GPU's SM count (ported from upstream keryx-miner PR #37,
/// GerardMensoif): the throughput plateau is broad from ~8K nonces upward (our 5090 bench: 64K/128K/
/// 256K all within noise), so the batch's real job is to keep ONE launch well inside a template
/// window at ~10 blocks/s — a fixed 64K over-runs the 100ms window on SMALL cards, wasting a whole
/// batch on a stale job. Sizing per-SM keeps launch wall-time roughly card-independent: bigger cards
/// grind more nonces in the same time, small cards fewer, both landing fresh. Env
/// KERYX_POM_V4_BATCH still overrides absolutely.
/// Warps per block and cp.async pipeline depth for the tensor-core walk.
///
/// These are NOT free parameters. They are `#define`s compiled into `pom_mine_v4_tc`, and build.rs
/// publishes the values the loaded kernel was built with. The launch config must match them exactly:
/// the kernel computes its nonce as `blockIdx.x * V4_TC_WARPS + warp` and slices shared memory as
/// `warp * 256 * (V4_TC_PIPE + 1)`. Launching 2 warps/block against a 4-warp kernel does not "use
/// less of the GPU" — it walks only the nonces whose index mod 4 is 0 or 1 while the host still
/// counts the whole batch as hashed, i.e. an inflated hashrate and silently missed shares. Launching
/// 16 overruns the shared-memory slice and faults the device.
///
/// `KERYX_POM_V4_TC_WARPS` / `_TC_PIPE` therefore only apply when a matching custom fatbin is
/// supplied via `KERYX_WALK_FATBIN` (the profiling path, where the kernel is rebuilt with the same
/// `-D` values). Otherwise they are ignored with one warning.
fn v4_tc_compiled(var: &str, compiled: u64) -> u64 {
    let Ok(raw) = std::env::var(var) else { return compiled };
    let Ok(v) = raw.trim().parse::<u64>() else { return compiled };
    if v == compiled {
        return compiled;
    }
    if custom_walk_fatbin().is_some() {
        let valid = if var.ends_with("_PIPE") {
            (1..=8).contains(&v)
        } else {
            // CUDA's architectural block limit is 1024 threads = 32 warps. The image still has
            // to agree exactly; the mandatory custom-image exactness probe below checks that.
            (1..=32).contains(&v)
        };
        if valid {
            return v; // custom kernel image: caller declares it was built with these values
        }
        log::warn!("{}={} is outside the safe custom-kernel ABI range; using compiled value {}", var, v, compiled);
        return compiled;
    }
    static WARNED: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let seen = WARNED.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if seen.lock().map(|mut s| s.insert(var.to_string())).unwrap_or(false) {
        log::warn!(
            "{}={} ignored: the walk kernel in this build is compiled for {}, and launching a \
             different geometry would skip nonces (inflated hashrate, missed shares). Set \
             KERYX_WALK_FATBIN to a kernel built with the same value to use it.",
            var,
            v,
            compiled
        );
    }
    compiled
}

fn v4_tc_warps() -> u64 {
    const COMPILED: u64 = match u64::from_str_radix(env!("POM_V4_TC_WARPS"), 10) {
        Ok(v) => v,
        Err(_) => 4,
    };
    v4_tc_compiled("KERYX_POM_V4_TC_WARPS", COMPILED)
}

fn v4_tc_pipe() -> u64 {
    const COMPILED: u64 = match u64::from_str_radix(env!("POM_V4_TC_PIPE"), 10) {
        Ok(v) => v,
        Err(_) => 3,
    };
    v4_tc_compiled("KERYX_POM_V4_TC_PIPE", COMPILED)
}

fn v4_tca_pipe() -> u64 {
    const COMPILED: u64 = match u64::from_str_radix(env!("POM_V4_TCA_PIPE"), 10) {
        Ok(v) => v,
        Err(_) => 2,
    };
    v4_tc_compiled("KERYX_POM_V4_TCA_PIPE", COMPILED)
}

fn v4_ncf_warps() -> u64 {
    const COMPILED: u64 = match u64::from_str_radix(env!("POM_V4_NCF_WARPS"), 10) {
        Ok(v) => v,
        Err(_) => 4,
    };
    v4_tc_compiled("KERYX_POM_V4_NCF_WARPS", COMPILED)
}

const POM_V4_NONCES_PER_SM: u64 = 384;
const POM_V4_BATCH_MIN: u64 = 8192;
const POM_V4_BATCH_FALLBACK: u64 = 32768;

fn gpu_sm_count(device_id: u32) -> Option<u64> {
    use candle_core::cuda_backend::cudarc::driver::{result, sys};
    result::init().ok()?;
    let dev = result::device::get(device_id as i32).ok()?;
    let n = unsafe {
        result::device::get_attribute(dev, sys::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    }
    .ok()?;
    (n > 0).then_some(n as u64)
}

fn v4_batch_for_sm_count(sm: u64) -> u64 {
    (sm * POM_V4_NONCES_PER_SM).max(POM_V4_BATCH_MIN)
}

/// The v4 grind batch to use on `device_id`, in precedence order:
///
///  1. `--intensity` for this card — a fixed, operator-chosen size (nothing measures over it);
///  2. `--only-inference` — the smallest batch, because that mode wants the card idle for serving;
///  3. the autotune's measured batch, once this card has been benchmarked;
///  4. otherwise the STARTING batch, which is deliberately the high end of the sweep (see
///     `v4_starting_batch`).
///
/// Logged once per device.
pub fn v4_batch_for_device(device_id: u32) -> u64 {
    if let Some(b) = intensity_batch_for(device_id) {
        return log_batch_once(device_id, b, "--intensity");
    }
    if only_inference() {
        return log_batch_once(device_id, POM_V4_BATCH_MIN, "--only-inference (minimum)");
    }
    if let Some(b) = v5_lockstep_batches().lock().ok().and_then(|m| m.get(&device_id).copied()) {
        return log_lockstep_batch_once(device_id, cap_v4_batch(device_id, b));
    }
    let (b, how) = match v4_tune_for(device_id) {
        Some(t) => (t.batch, "autotuned"),
        None => match gpu_sm_count(device_id) {
            Some(sm) if v4_headroom_for_high_start(device_id) => {
                (v4_starting_batch(sm), "starting high, autotune may lower it")
            }
            Some(sm) => (v4_batch_for_sm_count(sm), "SM-derived — too little free VRAM to start high"),
            None => (POM_V4_BATCH_FALLBACK, "fallback"),
        },
    };
    log_batch_once(device_id, cap_v4_batch(device_id, b), how)
}

/// Per-card grind batch for the lock-step v5 walk: sized from its measured launch time to about
/// 50 ms per launch (fewer host round trips between batches), never below the tuned batch.
fn v5_lockstep_batches() -> &'static Mutex<std::collections::HashMap<u32, u64>> {
    static B: OnceLock<Mutex<std::collections::HashMap<u32, u64>>> = OnceLock::new();
    B.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn log_lockstep_batch_once(device_id: u32, batch: u64) -> u64 {
    static LOGGED: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    if let Ok(mut seen) = LOGGED.get_or_init(|| Mutex::new(std::collections::HashSet::new())).lock() {
        if seen.insert(device_id) {
            log::info!("PoM[gpu{}]: v4 grind batch = {} nonces (lock-step walk, ~50 ms per launch).", device_id, batch);
        }
    }
    batch
}

fn log_batch_once(device_id: u32, batch: u64, how: &str) -> u64 {
    static LOGGED: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    // Report the STEADY-STATE batch. The first call happens before the walk is installed, when the
    // VRAM cap cannot be evaluated yet, so logging then printed a number the card never actually ran.
    if !is_installed(device_id) {
        return batch;
    }
    if let Ok(mut seen) = LOGGED.get_or_init(|| Mutex::new(std::collections::HashSet::new())).lock() {
        if seen.insert(device_id) {
            log::info!("PoM[gpu{}]: v4 grind batch = {} nonces ({}).", device_id, batch, how);
        }
    }
    batch
}

/// The batch a card runs BEFORE it has measured itself: the top of the sweep, not the middle.
///
/// Every card benchmarked from ~66 SMs up preferred 768 nonces/SM over 384, by up to ~4%, and only a
/// small 46-SM card preferred less. Starting at the high end therefore means most cards are already
/// at their best before the autotune has said anything, and the tuner's job is to walk a card DOWN
/// if it turns out to want less — losing a little speed on the few small cards for the seconds the
/// measurement takes, rather than leaving every big card slow until it finishes.
fn v4_starting_batch(sm: u64) -> u64 {
    v4_batch_for_sm_count(sm).saturating_mul(2)
}

/// Whether this card has enough VRAM headroom to start at the doubled batch.
///
/// Starting high is a throughput win on cards with room, but it is not free: the offset buffers
/// double (102 MiB instead of 51 MiB at 68 SMs) and each launch runs twice as long. On a card whose
/// model nearly fills it — a 10 GB RTX 3080 runs at ~8.2/10.2 GB — that extra pressure showed up in
/// the field as rebuild failures within minutes of starting. Cards with less than ~1.5 GB free keep
/// the SM-derived batch; the autotune can still raise them later, having actually measured it.
/// Decided ONCE per card MODEL, and from the most-free identical card — never from this device's
/// instantaneous reading alone.
///
/// Two identical cards in one rig sample free VRAM at different instants during staging, and one may
/// be read while its own model/index upload is still in flight. An 8 GB card running the very-light
/// tier settles at ~1745 MiB free — barely 200 MiB above the threshold — so a transient dip flipped
/// the answer and the two disagreed: a pair of RTX 3070s on the same rig, same model, same VRAM,
/// started at 17,664 and 35,328. They do converge once the shared autotune entry lands (both cards
/// hash the same key), so the divergence is transient rather than permanent, but identical hardware
/// making different decisions is a bug in its own right and it costs the slower card real work until
/// the cache catches up.
fn v4_headroom_for_high_start(device_id: u32) -> bool {
    static DECIDED: OnceLock<Mutex<HashMap<String, bool>>> = OnceLock::new();
    let map = DECIDED.get_or_init(|| Mutex::new(HashMap::new()));
    let sm = gpu_sm_count(device_id).unwrap_or(0);
    let name = gpu_name(device_id);
    let key = format!("{}|sm{}|{}", name, sm, v4_model_identity(device_id));
    if let Some(v) = map.lock().ok().and_then(|g| g.get(&key).copied()) {
        return v;
    }
    // Take the MAX free across identical cards: a transient allocation dip on whichever card happens
    // to be sampled first must not hand it a smaller starting batch than its twin.
    let mut best = 0u64;
    for (ord, free, _) in query_all_gpus_free_vram() {
        if gpu_name(ord) == name && gpu_sm_count(ord).unwrap_or(0) == sm {
            best = best.max(free);
        }
    }
    // No reading at all (driver hiccup, or a card we cannot query) → keep the old permissive answer.
    let v = best == 0 || best >= 1536;
    if let Ok(mut g) = map.lock() {
        g.insert(key, v);
    }
    v
}

// ── OPERATOR OVERRIDES: --intensity and --only-inference ───────────────────────────────────────
/// sgminer/cgminer-style intensity per card: batch = 2^intensity nonces.
///
/// Set from `--intensity 18,18,16` (CSV position = CUDA ordinal, same convention as `--force-model`).
/// A card with an intensity is NOT autotuned — the operator has taken the decision.
static V4_INTENSITY: OnceLock<Vec<Option<u32>>> = OnceLock::new();

/// Intensity is a power of two, so the usable window is narrow: below 13 the launch is too small to
/// keep the card busy, and above 21 one launch overruns the ~100 ms block window on any card we have
/// measured (an RTX 5090 does ~5.5 MH/s, so 2^21 nonces is already ~380 ms of work).
pub const INTENSITY_MIN: u32 = 1;
pub const INTENSITY_MAX: u32 = 21;

pub fn set_intensity_map(v: Vec<Option<u32>>) {
    let _ = V4_INTENSITY.set(v);
}

/// The fixed batch for `device_id` if `--intensity` named it, clamped to a launchable size AND to
/// what the card's free VRAM can actually back.
pub fn intensity_batch_for(device_id: u32) -> Option<u64> {
    let i = (*V4_INTENSITY.get()?).get(device_id as usize).copied().flatten()?;
    let want = (1u64 << i.clamp(INTENSITY_MIN, INTENSITY_MAX)).max(64);
    Some(cap_v4_batch(device_id, want))
}

/// Number of offset arrays the selected host policy may allocate. Serial chase+TC needs one; the
/// optional cross-batch prefetch needs a second array while the walk reads the first.
fn offset_buffer_count() -> u64 {
    if std::env::var("KERYX_POM_V4_CHASE_PREFETCH").ok().as_deref() == Some("1") {
        2
    } else {
        1
    }
}

/// VRAM cost of ONE nonce in the batch-sized buffers, for the solver this card will actually run.
///
/// This matters a great deal on small cards. The chase+TC pipeline needs an offsets array —
/// `K(256) × 4 B` = **1 KiB per nonce** — but the chaseless (NCF) and classic walks allocate no
/// offsets at all; they derive the next tile from the tile just fetched. Charging every card the
/// chase price throttled cards that never pay it: a field report on an 8 GB RTX 5060 Ti (Blackwell,
/// so chaseless) had the cap pinned at ~26,368 with only ~257 MiB free, and `--intensity 15`
/// (32,768) was refused as "not enough VRAM" for an offsets buffer that would never be allocated.
///
/// Safety: this may only be relaxed when we KNOW the card runs chaseless, because under-capping is
/// exactly what poisons a CUDA context. The authority is a cached autotune result — `mine_v4`
/// dispatches on `tune.ncf` first, and autotune only ever offers `chaseless` as a candidate when
/// `v4_ncf_usable()` held. A stale tune from a different build cannot mislead us here because the
/// cache is version-stamped and discarded whenever the miner version changes. With no cached tune
/// we assume the chase price, which is the old, conservative behaviour.
fn v4_batch_cost(device_id: u32) -> (u64, u64, Option<V4Backend>) {
    let Some(miner) = miners().lock().ok().and_then(|g| g.get(&device_id).cloned()) else {
        // Before the model/walk is resident there is nothing authoritative to probe. Remain
        // conservative for that one pre-install sizing pass.
        return (v4_backend_bytes_per_nonce(true), 0, None);
    };
    let Some(backend) = installed_v4_backend_for(&miner) else {
        return (v4_backend_bytes_per_nonce(true), 0, None);
    };
    // ONLY chase+TC variants allocate the offsets array. Chaseless derives the next tile from the
    // tile it just fetched, and classic chases inline in registers. Include the backend itself in
    // the cap identity: sidecar+TC and old TC have the same per-nonce price, but dropping the fixed
    // sidecar after tuning raises free VRAM and must not inherit the sidecar-era cached cap.
    (v4_backend_bytes_per_nonce(backend.needs_offsets()), miner.v4_unallocated_sidecar_bytes(backend), Some(backend))
}

fn v4_backend_bytes_per_nonce(needs_offsets: bool) -> u64 {
    const SEED_BYTES: u64 = 8;
    if needs_offsets {
        SEED_BYTES + (crate::pom_v4::POM_V4_K as u64) * 4 * offset_buffer_count()
    } else {
        SEED_BYTES
    }
}

fn batch_cap_from_budget(budget: u64, per_nonce: u64, fixed_bytes: u64) -> u64 {
    budget.saturating_sub(fixed_bytes).checked_div(per_nonce.max(1)).unwrap_or(0).max(1)
}

fn installed_v4_backend_for(miner: &PomGpuMiner) -> Option<V4Backend> {
    bind_device_ctx(&miner.stream).ok()?;
    let n_tiles = miner.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
    if n_tiles == 0 {
        return Some(V4Backend::Classic);
    }
    let pph = [0u8; 32];
    let p = crate::pom::pph_words_for_era(&pph, true);
    let s = crate::pom::pph_words_v4(&pph);
    Some(miner.v4_backend(n_tiles, crate::pom_v4::POM_V4_K as u32, &p, &s, 0))
}

/// Caps `want` so the batch-sized buffers stay inside a tenth of this card's free VRAM.
///
/// This is a HARD safety limit, not a tuning preference. An oversized batch does not merely run
/// slowly: measured on an 8 GB RTX 3070 at `--intensity 18` (batch 262144 → 512 MiB of offsets on a
/// card already holding a ~6.4 GB model), the card ended up with a POISONED CUDA context —
/// `cudaMemGetInfo failed (an illegal memory access was encountered)` — after which llama could not
/// allocate and inference died on that GPU. A knob the operator is invited to turn must not be able
/// to do that, so an unattainable intensity is clamped with a loud warning instead of honoured.
fn cap_batch_to_vram(device_id: u32, want: u64) -> u64 {
    // Keyed by (device, per-nonce cost), NOT by device alone. The first cap on a card is computed
    // before autotune has cached a result, so it necessarily assumes the conservative chase price;
    // once the tune lands and the card is known to run chaseless the price drops ~128x. With a
    // device-only key that first, pessimistic cap would be cached forever and the card would stay
    // throttled for a buffer it never allocates — the exact bug this fix exists to remove.
    static CAP: OnceLock<Mutex<HashMap<(u32, u64, u64, Option<V4Backend>, String, u64), u64>>> = OnceLock::new();
    let cache = CAP.get_or_init(|| Mutex::new(HashMap::new()));
    let (per_nonce, fixed_bytes, backend) = v4_batch_cost(device_id);
    // If a cached sidecar tune is selected but its model-owned table has not been materialized yet,
    // reserve that fixed allocation before deriving a batch. Once built, cudaMemGetInfo already
    // excludes it and this value becomes zero, so it is never double-counted.
    let ckey =
        (device_id, per_nonce, fixed_bytes, backend, v4_model_identity(device_id), install_generation(device_id));
    // The reading is only meaningful once the model and walk are RESIDENT. The grind loop computes a
    // batch before the first `ensure_installed`, when the card still looks almost empty — caching
    // that reading produced a cap ~8x too generous and let an unattainable --intensity through,
    // which is exactly the case this guard exists to stop (2196 illegal-access errors on an 8 GB
    // card in testing). Until the walk is installed, cap from what is free right now and do not
    // remember it.
    let settled = is_installed(device_id);
    let cap = {
        let cached = if settled { cache.lock().ok().and_then(|g| g.get(&ckey).copied()) } else { None };
        match cached {
            Some(c) => c,
            None => {
                let free_mib = query_all_gpus_free_vram()
                    .into_iter()
                    .find(|(o, _, _)| *o == device_id)
                    .map(|(_, free, _)| free)
                    .unwrap_or(0);
                // No reading (driver hiccup, or a card we cannot query) → do not cap.
                let c = if free_mib == 0 {
                    u64::MAX
                } else {
                    // A TENTH of what is free. The measured margin is thin on small cards: an 8 GB
                    // RTX 3070 running the walk sits at ~7.2/8.2 GB, so ~0.9 GB is genuinely free,
                    // and a batch whose offsets ran into that headroom collapsed the card by ~50x
                    // (thrashing, then a poisoned context) rather than degrading gracefully. The
                    // autotuned batch on that card needs ~34 MiB, well inside a tenth.
                    let budget = (free_mib * 1024 * 1024) / 10;
                    // POM_V4_BATCH_MIN is a throughput preference, not a safety exemption. On a
                    // nearly full card the hard cap must be allowed below 8192 rather than forcing
                    // an allocation larger than the measured budget.
                    batch_cap_from_budget(budget, per_nonce, fixed_bytes)
                };
                if settled {
                    if let Ok(mut g) = cache.lock() {
                        g.insert(ckey, c);
                    }
                }
                c
            }
        }
    };
    if want <= cap {
        return want;
    }
    static WARNED: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    let seen = WARNED.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    if seen.lock().map(|mut s| s.insert(device_id)).unwrap_or(false) {
        log::warn!(
            "PoM[gpu{}]: batch {} needs {} MiB of batch/fixed walk buffers, which does not fit this card's free \
             VRAM — capped to {}. A batch this size starves the model and can poison the card's CUDA \
             context; lower --intensity (or free VRAM) to use it.",
            device_id,
            want,
            want.saturating_mul(per_nonce).saturating_add(fixed_bytes) / (1024 * 1024),
            cap
        );
    }
    cap
}

/// Apply the same hard launch-domain and settled-VRAM limits to every batch source, including the
/// legacy environment override. Returning at least one nonce keeps malformed values from turning a
/// worker into a permanent zero-hash retry loop.
pub fn cap_v4_batch(device_id: u32, want: u64) -> u64 {
    cap_batch_to_vram(device_id, clamp_launch_batch(want))
}

fn clamp_launch_batch(want: u64) -> u64 {
    want.clamp(1, u32::MAX as u64)
}

/// `--only-inference`: this rig is here to serve inference, not to hash. Mining runs at the smallest
/// batch with a duty-cycle pause between launches, and stops entirely while a request is being
/// served, so the card is free (and cool, and already clocked up) for the next one.
static ONLY_INFERENCE: AtomicBool = AtomicBool::new(false);

pub fn set_only_inference(on: bool) {
    ONLY_INFERENCE.store(on, Ordering::Relaxed);
}

pub fn only_inference() -> bool {
    ONLY_INFERENCE.load(Ordering::Relaxed)
}

/// How long the walk sleeps between launches in `--only-inference` mode. The card spends most of its
/// time idle, which is the whole point: low power, cool, and instantly available to serve.
pub fn only_inference_duty_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("KERYX_ONLY_INFERENCE_DUTY_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(250)
            .clamp(0, 10_000)
    })
}

/// Marks `gpu` as actively serving an inference request, so the grind loop yields the card to it.
/// RAII: the walk resumes when the returned guard drops, panic included.
///
/// Only used in `--only-inference` mode. On a normal rig the walk keeps running during generation —
/// inference is short and the hashrate matters — but a rig that exists to serve should answer as fast
/// as the card can, and a concurrent walk both steals bandwidth and holds the card at a lower clock.
pub struct ServingGuard(usize);

impl Drop for ServingGuard {
    fn drop(&mut self) {
        set_inference_paused_on(self.0, false);
    }
}

pub fn serving_now(gpu: usize) -> Option<ServingGuard> {
    if !only_inference() {
        return None;
    }
    set_inference_paused_on(gpu, true);
    Some(ServingGuard(gpu))
}

// ── PER-CARD LAUNCH AUTOTUNE ───────────────────────────────────────────────────────────────────
// The v4 launch geometry that is fastest on one architecture is NOT fastest on another: warps-per-
// block trades occupancy against the cp.async pipeline depth, and whether the tensor-core walk beats
// the classic dp4a walk at all depends on the card's int8-mma throughput vs its DRAM bandwidth. The
// defaults here (tc, 4 warps, pipe 3, 384 nonces/SM) were measured on Blackwell; carrying them to
// every card in a mixed fleet leaves throughput on the table. So each card measures itself ONCE and
// remembers the answer.
//
// Cost: ~6-8 s on the first grind of a fresh card, then free — the result is cached on disk keyed by
// (GPU name, SM count, walk-table size, K), so a restart reuses it and a model/tier change re-tunes.
// KERYX_POM_V4_AUTOTUNE=0 disables (pure defaults); =force re-measures and overwrites the cache.
// Explicit KERYX_POM_V4_{TC,TC_WARPS,TC_PIPE,BATCH} always override the tuned value.
///
/// The tunable axes are deliberately limited to the ones that cannot change what the kernel
/// computes: which walk kernel runs, and how many nonces are handed to one launch. Warps-per-block
/// and pipeline depth are compiled into the kernel (see `v4_tc_warps`) and are NOT tuned here — a
/// mismatched launch geometry silently skips nonces, which would look like a large speedup while
/// quietly costing shares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V4Tune {
    /// Chaseless tensor-core walk (pom_mine_v4_ncf) — tried before the chase+tc pipeline.
    pub ncf: bool,
    pub tc: bool,
    /// Pre-folded snippet sidecar feeding the offset chase. Kept independent of `ncf`/`tc` so the
    /// established operator controls retain their exact meanings.
    pub sidecar: bool,
    /// Use the sidecar TC consumer whose full-tile fetch also resolves segments through the LUT.
    pub sidecar_lut: bool,
    /// Use the sidecar TC consumer that fetches through the per-tile device-address table.
    pub sidecar_addr: bool,
    pub batch: u64,
}

impl V4Tune {
    fn sidecar_backend(self) -> Option<V4Backend> {
        if !self.sidecar || self.ncf || !self.tc {
            None
        } else if self.sidecar_addr {
            Some(V4Backend::SidecarAddrTensorCore)
        } else if self.sidecar_lut {
            Some(V4Backend::SidecarLutTensorCore)
        } else {
            Some(V4Backend::SidecarTensorCore)
        }
    }

    fn requested_label(self) -> &'static str {
        if self.ncf {
            V4Backend::Chaseless.label()
        } else if let Some(backend) = self.sidecar_backend() {
            backend.label()
        } else if self.tc {
            V4Backend::TensorCore.label()
        } else {
            V4Backend::Classic.label()
        }
    }
}

static V4_TUNE: OnceLock<Mutex<HashMap<(u32, String), V4Tune>>> = OnceLock::new();

fn v4_tune_map() -> &'static Mutex<HashMap<(u32, String), V4Tune>> {
    V4_TUNE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn v4_model_identity(device_id: u32) -> String {
    device_model(device_id).map(|(id, _)| hex::encode(id)).unwrap_or_else(|| "model-unset".to_string())
}

/// The measured launch geometry for `device_id`, if this card has been tuned.
pub fn v4_tune_for(device_id: u32) -> Option<V4Tune> {
    let key = (device_id, v4_model_identity(device_id));
    v4_tune_map().lock().ok()?.get(&key).copied()
}

fn set_v4_tune(device_id: u32, t: V4Tune) {
    if let Ok(mut g) = v4_tune_map().lock() {
        g.insert((device_id, v4_model_identity(device_id)), t);
    }
}

fn clear_v4_tune(device_id: u32) {
    if let Ok(mut g) = v4_tune_map().lock() {
        g.remove(&(device_id, v4_model_identity(device_id)));
    }
}

fn v4_autotune_mode() -> &'static str {
    static MODE: OnceLock<String> = OnceLock::new();
    MODE.get_or_init(|| std::env::var("KERYX_POM_V4_AUTOTUNE").unwrap_or_default()).as_str()
}

fn gpu_name(device_id: u32) -> String {
    use candle_core::cuda_backend::cudarc::driver::result;
    result::init()
        .ok()
        .and_then(|_| result::device::get(device_id as i32).ok())
        .and_then(|d| result::device::get_name(d).ok())
        .unwrap_or_else(|| format!("cuda{}", device_id))
}

fn v4_tune_cache_path() -> Option<std::path::PathBuf> {
    let home = std::env::var("HOME").ok()?;
    Some(std::path::Path::new(&home).join(".keryx").join("v4tune.json"))
}

/// Cache key: everything that can change the right answer. The walk-table size and K matter because
/// they set how much of the card's memory system the walk actually touches.
fn v4_tune_key(device_id: u32, sm: u64, n_tiles: u64, k: u32, h10_era: bool) -> String {
    // g3 = dedicated dense H10 seed pass. Keep pre-H10/H10 results separate because only H10 pays
    // that pass, and invalidate g2: its inline-Keccak register footprint changed the walk occupancy.
    format!(
        "{}|sm{}|model{}|tiles{}|k{}|h10{}|g4|policy{}|walk{}",
        gpu_name(device_id),
        sm,
        v4_model_identity(device_id),
        n_tiles,
        k,
        u8::from(h10_era),
        v4_tune_policy_identity(),
        walk_image_identity()
    )
}

fn v4_policy_setting_identity(setting: Option<&str>) -> &'static str {
    match setting.map(str::trim) {
        None | Some("") => "auto",
        Some("0") => "off",
        Some(_) => "on",
    }
}

fn v4_tune_policy_identity_from(
    tc_setting: Option<&str>,
    ncf_setting: Option<&str>,
    sidecar_setting: Option<&str>,
) -> String {
    format!(
        "tc{}-ncf{}-sidecar{}",
        v4_policy_setting_identity(tc_setting),
        v4_policy_setting_identity(ncf_setting),
        v4_policy_setting_identity(sidecar_setting)
    )
}

/// Operator-forced experimental kernels must never poison the normal production namespace. This
/// also fixes the older NCF/TC override leak, where starting once with `..._NCF=0` persisted that
/// slower choice after the override was removed.
fn v4_tune_policy_identity() -> String {
    let tc = std::env::var("KERYX_POM_V4_TC").ok();
    let ncf = std::env::var("KERYX_POM_V4_NCF").ok();
    let sidecar = std::env::var("KERYX_POM_V4_SIDECAR").ok();
    v4_tune_policy_identity_from(tc.as_deref(), ncf.as_deref(), sidecar.as_deref())
}

/// Delete the saved autotune cache (`--delete-autotune`). Returns whether a file was actually
/// removed, so the caller can say something truthful rather than claiming a deletion that did not
/// happen. A missing cache is success, not an error — there is nothing to delete.
pub fn delete_v4_tune_cache() -> std::io::Result<bool> {
    let Some(path) = v4_tune_cache_path() else {
        return Ok(false);
    };
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

/// Version stamped into the autotune cache file. The cache stores KERNEL-SPECIFIC launch decisions
/// (which walk kernel, which batch size), so a build whose kernels changed must never inherit them.
///
/// Relying on a human to bump the `g<N>` suffix in `v4_tune_key` is not enough: miss it once on a
/// release that changed kernel behaviour and every upgrading user silently keeps the previous
/// generation's choice. That is a real field failure — an RTX 3060 12GB reported "works on v0.12.1,
/// stuck with no shares from v0.12.2", and a second miner independently fixed exactly that by
/// wiping the autotune folder by hand. Nobody should have to know that.
///
/// Stamped with the exact miner version, so ANY version change invalidates the whole file and the
/// card simply retunes (a few seconds per GPU at startup). The `g<N>` key suffix stays as a second,
/// finer-grained layer for changes made within one version during development.
const V4_TUNE_CACHE_VERSION: &str = env!("CARGO_PKG_VERSION");
const V4_TUNE_BUILD_ID: &str = env!("POM_HOST_POLICY_SHA256");

/// The entries map, but only if the envelope was written by THIS exact build. Split out from the
/// filesystem so the version gate itself is unit-testable without touching `$HOME`.
fn v4_tune_entries_if_current(v: &serde_json::Value) -> Option<&serde_json::Value> {
    if v.get("version").and_then(|s| s.as_str()) == Some(V4_TUNE_CACHE_VERSION)
        && v.get("build").and_then(|s| s.as_str()) == Some(V4_TUNE_BUILD_ID)
    {
        v.get("entries")
    } else {
        None
    }
}

fn v4_tune_load(key: &str) -> Option<V4Tune> {
    let path = v4_tune_cache_path()?;
    let raw = std::fs::read_to_string(&path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&raw).ok()?;

    let entries = match v4_tune_entries_if_current(&v) {
        Some(e) => e,
        None => {
            // Written by a different exact build (or by an older unversioned build). Ignore it and
            // let the next atomic save replace it. Do not unlink here: another miner process may be
            // reading or updating the same cache concurrently.
            let was = v.get("version").and_then(|s| s.as_str()).unwrap_or("an older build (unversioned)");
            log::warn!(
                "PoM: autotune cache {} was written by {} but this miner is {} ({}) — ignoring it and \
                 retuning. Launch decisions are kernel-specific and do not survive a version change.",
                path.display(),
                was,
                V4_TUNE_CACHE_VERSION,
                V4_TUNE_BUILD_ID
            );
            return None;
        }
    };

    let e = entries.get(key)?;
    let tune = V4Tune {
        ncf: e.get("ncf").and_then(|v| v.as_bool()).unwrap_or(false),
        tc: e.get("tc")?.as_bool()?,
        sidecar: e.get("sidecar").and_then(|v| v.as_bool()).unwrap_or(false),
        sidecar_lut: e.get("sidecar_lut").and_then(|v| v.as_bool()).unwrap_or(false),
        sidecar_addr: e.get("sidecar_addr").and_then(|v| v.as_bool()).unwrap_or(false),
        batch: e.get("batch")?.as_u64()?,
    };
    let valid_backend = !(tune.ncf && tune.sidecar)
        && (!tune.sidecar_lut || tune.sidecar)
        && (!tune.sidecar_addr || tune.sidecar)
        && (!tune.sidecar || tune.tc);
    (valid_backend && tune.batch > 0 && tune.batch <= u32::MAX as u64).then_some(tune)
}

struct TuneCacheLock(std::path::PathBuf);

impl TuneCacheLock {
    fn acquire(path: &std::path::Path) -> Option<Self> {
        let lock = path.with_extension("json.lock");
        for _ in 0..200 {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&lock) {
                Ok(mut f) => {
                    let _ = writeln!(f, "{}", std::process::id());
                    return Some(Self(lock));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let stale = std::fs::metadata(&lock)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| t.elapsed().ok())
                        .map_or(false, |age| age > std::time::Duration::from_secs(120));
                    if stale {
                        let _ = std::fs::remove_file(&lock);
                    } else {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                }
                Err(e) => {
                    log::warn!("PoM: cannot lock autotune cache {}: {e}", lock.display());
                    return None;
                }
            }
        }
        log::warn!("PoM: timed out locking autotune cache {}; tune remains process-local", lock.display());
        None
    }
}

impl Drop for TuneCacheLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn v4_tune_save(key: &str, t: V4Tune, mhs: f64) {
    let Some(path) = v4_tune_cache_path() else { return };
    let Some(dir) = path.parent() else { return };
    if let Err(e) = std::fs::create_dir_all(dir) {
        log::warn!("PoM: cannot create autotune cache directory {}: {e}", dir.display());
        return;
    }
    let Some(_lock) = TuneCacheLock::acquire(&path) else { return };
    // Only build on the existing file if it belongs to THIS version; otherwise start from a fresh
    // envelope so entries from an older generation cannot survive as siblings.
    let mut v = std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .filter(|v| v4_tune_entries_if_current(v).is_some())
        .unwrap_or_else(|| {
            serde_json::json!({
                "version": V4_TUNE_CACHE_VERSION,
                "build": V4_TUNE_BUILD_ID,
                "entries": {}
            })
        });

    // Defensive: an entries-less or non-object envelope is replaced rather than silently skipped,
    // which would otherwise make every save a no-op and force a retune on every single start.
    if !v.get("entries").map(|e| e.is_object()).unwrap_or(false) {
        v = serde_json::json!({
            "version": V4_TUNE_CACHE_VERSION,
            "build": V4_TUNE_BUILD_ID,
            "entries": {}
        });
    }
    if let Some(entries) = v.get_mut("entries").and_then(|e| e.as_object_mut()) {
        entries.insert(
            key.to_string(),
            serde_json::json!({
                "ncf": t.ncf, "tc": t.tc,
                "sidecar": t.sidecar, "sidecar_lut": t.sidecar_lut, "sidecar_addr": t.sidecar_addr,
                "batch": t.batch,
                "mhs": (mhs * 1000.0).round() / 1000.0,
            }),
        );
    }
    if let Ok(s) = serde_json::to_string_pretty(&v) {
        match tempfile::NamedTempFile::new_in(dir) {
            Ok(mut tmp) => {
                let written = tmp.write_all(s.as_bytes()).and_then(|_| tmp.as_file().sync_all());
                if let Err(e) = written {
                    log::warn!("PoM: cannot write autotune cache temporary file: {e}");
                } else if let Err(e) = tmp.persist(&path) {
                    log::warn!("PoM: cannot atomically publish autotune cache {}: {}", path.display(), e.error);
                }
            }
            Err(e) => log::warn!("PoM: cannot create autotune cache temporary file: {e}"),
        }
    }
}

/// Measures one candidate geometry: grinds a never-winning target for ~`ms` and returns Mh/s.
/// A zero target can never be met, so every nonce in the batch runs the full walk — this times the
/// real kernel, not an early exit.
fn v4_bench_cfg(
    device_id: u32,
    miner: &PomGpuMiner,
    pph: &[u8; 32],
    ts: u64,
    t: V4Tune,
    ms: u64,
    h10_era: bool,
) -> candle_core::Result<f64> {
    let never = [0u8; 32];
    set_v4_tune(device_id, t);
    miner.mine_v4(pph, ts, &never, 1, t.batch, h10_era, false)?; // warm-up: JIT, buffer alloc, clocks
    let started = std::time::Instant::now();
    let mut n: u64 = 0;
    while started.elapsed() < std::time::Duration::from_millis(ms) {
        miner.mine_v4(pph, ts, &never, 1 + n, t.batch, h10_era, false)?;
        n += t.batch;
    }
    let secs = started.elapsed().as_secs_f64();
    if secs > 0.0 && n > 0 {
        Ok(n as f64 / secs / 1.0e6)
    } else {
        Err(candle_core::Error::Msg("PoM v4 autotune produced no timed work".into()))
    }
}

/// Tunes `device_id` once per process. Staged rather than exhaustive (kind → warps → batch) so the
/// whole thing costs seconds, not minutes: the axes are close to independent in the measurements.
/// The result distinguishes a busy scheduler slot, an already-ready configuration, cache restore,
/// fresh measurement, and an undrainable CUDA failure that needs the normal GPU reset path.
#[derive(Clone, Debug, PartialEq, Eq)]
enum V4AutotuneRun {
    Deferred,
    Ready,
    Restored,
    Measured,
    Failed(String),
}

// Small rigs keep the measured one-at-a-time policy: simultaneous candidate sweeps previously made
// otherwise identical cards choose different batches. Large rigs need isolation from a slow device,
// though, so they use a rolling window of at most four DISTINCT profiles. Identical cards are
// single-flighted separately below and therefore still benchmark only once.
const V4_AUTOTUNE_SMALL_RIG_MAX_DEVICES: usize = 4;
const V4_AUTOTUNE_LARGE_RIG_JOBS: usize = 4;

fn v4_autotune_parallelism(installed_devices: usize) -> usize {
    if installed_devices > V4_AUTOTUNE_SMALL_RIG_MAX_DEVICES {
        V4_AUTOTUNE_LARGE_RIG_JOBS.min(installed_devices)
    } else {
        1
    }
}

#[derive(Default)]
struct V4AutotuneGate {
    active: AtomicUsize,
}

impl V4AutotuneGate {
    fn try_acquire(&self, limit: usize) -> Option<V4AutotunePermit<'_>> {
        let limit = limit.max(1);
        let mut active = self.active.load(Ordering::Acquire);
        loop {
            if active >= limit {
                return None;
            }
            match self.active.compare_exchange_weak(active, active + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(V4AutotunePermit { gate: self }),
                Err(observed) => active = observed,
            }
        }
    }
}

struct V4AutotunePermit<'a> {
    gate: &'a V4AutotuneGate,
}

impl Drop for V4AutotunePermit<'_> {
    fn drop(&mut self) {
        let previous = self.gate.active.fetch_sub(1, Ordering::Release);
        debug_assert!(previous > 0, "autotune permit accounting underflow");
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum V4ProfileState {
    Running,
    Ready(V4Tune),
}

fn v4_profiles() -> &'static Mutex<HashMap<String, V4ProfileState>> {
    static PROFILES: OnceLock<Mutex<HashMap<String, V4ProfileState>>> = OnceLock::new();
    PROFILES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn v4_profile_ready(key: &str) -> Option<V4Tune> {
    let profiles = v4_profiles().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    match profiles.get(key) {
        Some(V4ProfileState::Ready(tune)) => Some(*tune),
        _ => None,
    }
}

fn remember_v4_profile(key: &str, tune: V4Tune) {
    let mut profiles = v4_profiles().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    profiles.insert(key.to_owned(), V4ProfileState::Ready(tune));
}

/// One benchmark owner per persistent tune key. Ten identical 5060s have the same key, so the first
/// card measures it while its peers mine with safe defaults; after the atomic cache publish they all
/// restore that result. The mutex is held only while editing the set, never across CUDA work.
struct V4ProfileClaim {
    key: String,
    published: bool,
}

impl V4ProfileClaim {
    fn try_acquire(key: &str) -> Option<Self> {
        let mut profiles = v4_profiles().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        match profiles.get(key) {
            Some(V4ProfileState::Running | V4ProfileState::Ready(_)) => None,
            None => {
                profiles.insert(key.to_owned(), V4ProfileState::Running);
                Some(Self { key: key.to_owned(), published: false })
            }
        }
    }

    /// Publish before the persistent cache save and before advancing the rolling GPU slot.
    /// Same-profile peers can apply the result even when HOME is unavailable or the cache write
    /// fails.
    fn publish(&mut self, tune: V4Tune) {
        remember_v4_profile(&self.key, tune);
        self.published = true;
    }
}

impl Drop for V4ProfileClaim {
    fn drop(&mut self) {
        if !self.published {
            let mut profiles = v4_profiles().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if profiles.get(&self.key) == Some(&V4ProfileState::Running) {
                profiles.remove(&self.key);
            }
        }
    }
}

fn v4_sidecar_force_enabled(setting: Option<&str>) -> bool {
    matches!(setting.map(str::trim), Some(value) if !value.is_empty() && value != "0")
}

/// The new sidecar candidates have physical exactness/performance evidence on sm_80, but not on
/// Blackwell. A field report from a 10x sm_120 rig shows the fresh candidate sweep can wedge during
/// startup. Keep the proven Blackwell default free of those probes; developers may still force them
/// explicitly when running a sacrificial validation process.
fn v4_sidecar_enabled_for_cc(cc_major: Option<u32>, setting: Option<&str>) -> bool {
    match setting.map(str::trim) {
        Some("0") => false,
        Some("") => matches!(cc_major, Some(0..=11)),
        Some(_) => true,
        // A failed capability query is not authority to probe experimental kernels. Future
        // architectures likewise stay on the established set until explicitly validated.
        None => matches!(cc_major, Some(0..=11)),
    }
}

fn v4_blackwell_reduced_candidates(
    cc_major: Option<u32>,
    sidecar_setting: Option<&str>,
    ncf_setting: Option<&str>,
) -> bool {
    matches!(cc_major, Some(12..))
        && !v4_sidecar_force_enabled(sidecar_setting)
        && ncf_setting.map(str::trim) != Some("0")
}

fn v4_autotune_requires_job_refresh(result: &V4AutotuneRun) -> bool {
    matches!(result, V4AutotuneRun::Restored | V4AutotuneRun::Measured)
}

fn v4_classic_tune(base: u64) -> V4Tune {
    V4Tune { ncf: false, tc: false, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: clamp_launch_batch(base) }
}

/// Last-resort launch state after a candidate errors or fails the winner oracle. Never spread the
/// rejected backend to identical peers: the classic walk is slower, but it has no tensor/sidecar
/// dependency and is the consensus reference itself. This process-local fallback is deliberately
/// not persisted, so a clean restart gets another chance to measure the fast paths.
fn v4_classic_fallback(device_id: u32, base: u64) -> V4Tune {
    let mut fallback = v4_classic_tune(base);
    set_v4_tune(device_id, fallback);
    fallback.batch = cap_v4_batch(device_id, fallback.batch);
    set_v4_tune(device_id, fallback);
    fallback
}

/// Resolve an autotune CUDA error without freeing stream-owned memory early. A missing optional
/// symbol or allocation failure can leave the context healthy: if the stream drains, publish the
/// exact classic reference as this profile's process-local fallback and keep inference resident.
/// Only an undrainable/poisoned context escapes as `Failed`, which the public wrapper sends through
/// the existing per-GPU reset/quarantine transaction.
fn finish_v4_autotune_error(
    device_id: u32,
    miner: &PomGpuMiner,
    base: u64,
    mut profile: V4ProfileClaim,
    permit: V4AutotunePermit<'_>,
    failure: String,
) -> V4AutotuneRun {
    match miner.stream.synchronize() {
        Ok(()) => {
            let fallback = v4_classic_fallback(device_id, base);
            profile.publish(fallback);
            drop(profile);
            drop(permit);
            miner.v4_release_snippet_folds();
            log::warn!(
                "PoM[gpu{}]: {failure}; CUDA stream drained cleanly, so mining continues on the \
                 classic fallback without disturbing inference.",
                device_id
            );
            V4AutotuneRun::Measured
        }
        Err(drain_error) => {
            // Host-only choice for the eventual rebuild. Do not query/free any device allocation
            // while synchronization is unproven.
            set_v4_tune(device_id, v4_classic_tune(base));
            drop(profile);
            drop(permit);
            V4AutotuneRun::Failed(format!("{failure}; CUDA stream did not drain: {drain_error}"))
        }
    }
}

fn largest_batch_near_peak(batches: &[u64], rates: &[Option<f64>]) -> Option<(u64, f64)> {
    let peak = rates.iter().flatten().copied().fold(0.0f64, f64::max);
    (peak > 0.0).then(|| {
        batches
            .iter()
            .copied()
            .zip(rates.iter().copied())
            .filter_map(|(batch, rate)| rate.map(|rate| (batch, rate)))
            .filter(|(_, rate)| *rate >= peak * 0.98)
            .max_by_key(|(batch, _)| *batch)
    })?
}

/// Select the walk implementation while keeping experimental sidecars out of production when
/// their apparent lead is only benchmark noise.  Established kernels have years of fleet exposure;
/// a sidecar therefore has to beat the fastest established candidate by at least two percent.
/// This is deliberately asymmetric: an established kernel may win by any margin, while a material
/// sidecar gain is still selected automatically on architectures that benefit from it.
fn select_v4_walk_kind(cands: &[V4Tune], rates: &[Option<f64>]) -> Option<(V4Tune, f64)> {
    let fastest = cands
        .iter()
        .copied()
        .zip(rates.iter().copied())
        .filter_map(|(t, rate)| rate.map(|rate| (t, rate)))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    if !fastest.0.sidecar {
        return Some(fastest);
    }

    let established = cands
        .iter()
        .copied()
        .zip(rates.iter().copied())
        .filter(|(t, _)| !t.sidecar)
        .filter_map(|(t, rate)| rate.map(|rate| (t, rate)))
        .max_by(|a, b| a.1.total_cmp(&b.1));
    match established {
        Some(stable) if fastest.1 < stable.1 * 1.02 => Some(stable),
        _ => Some(fastest),
    }
}

fn v4_autotune(device_id: u32, miner: &PomGpuMiner, h10_era: bool) -> V4AutotuneRun {
    let mode = v4_autotune_mode();
    if mode == "0" {
        return V4AutotuneRun::Ready;
    }
    // Nothing to measure when the operator has already decided the batch, and nothing worth
    // measuring when the card is deliberately mining at a trickle to stay free for inference.
    if intensity_batch_for(device_id).is_some() || only_inference() {
        return V4AutotuneRun::Ready;
    }
    let n_tiles = miner.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
    if n_tiles == 0 {
        return V4AutotuneRun::Ready;
    }
    let k = crate::pom_v4::POM_V4_K as u32;
    let sm = gpu_sm_count(device_id).unwrap_or(0);
    let base = if sm > 0 { v4_batch_for_sm_count(sm) } else { POM_V4_BATCH_FALLBACK };
    let key = v4_tune_key(device_id, sm, n_tiles, k, h10_era);

    // `force` ignores DISK, not a result measured seconds ago by an identical card in this same
    // process. A 10x rig therefore remeasures once per exact profile, never ten times serially.
    if let Some(t) = v4_profile_ready(&key) {
        set_v4_tune(device_id, t);
        log::info!(
            "PoM[gpu{}]: launch tuning shared from an identical in-process profile — {} walk, batch {}.",
            device_id,
            t.requested_label(),
            t.batch
        );
        if t.sidecar_backend().is_none() {
            miner.v4_release_snippet_folds();
        }
        return V4AutotuneRun::Restored;
    }

    // Claim the exact profile BEFORE touching the disk cache. On a ten-card identical rig, the old
    // ordering made all nine peers parse (and, for a stale cache, warn about) the same file on every
    // batch while the owner was benchmarking or wedged. Only the owner performs cache I/O; peers
    // mine with the architecture-safe defaults and retry the cheap in-memory check later.
    let Some(mut profile) = V4ProfileClaim::try_acquire(&key) else {
        return V4AutotuneRun::Deferred;
    };

    if mode != "force" {
        if let Some(t) = v4_tune_load(&key) {
            set_v4_tune(device_id, t);
            profile.publish(t);
            drop(profile);
            log::info!(
                "PoM[gpu{}]: launch tuning restored from cache — {} walk, batch {} ({}).",
                device_id,
                t.requested_label(),
                t.batch,
                key
            );
            if t.sidecar_backend().is_none() {
                miner.v4_release_snippet_folds();
            }
            return V4AutotuneRun::Restored;
        }
    }

    // The old process-global Mutex wrapped every blocking CUDA synchronization; one wedged/panicked
    // candidate therefore made every other profile return Deferred forever. Use a non-poisoning
    // rolling permit instead. Losers keep mining and retry later; dropping `profile` below makes the
    // exact key claimable again as soon as capacity opens.
    let installed_devices = miners().lock().map(|miners| miners.len()).unwrap_or(1).max(1);
    let parallelism = v4_autotune_parallelism(installed_devices);
    static TUNING: OnceLock<V4AutotuneGate> = OnceLock::new();
    let Some(permit) = TUNING.get_or_init(V4AutotuneGate::default).try_acquire(parallelism) else {
        return V4AutotuneRun::Deferred;
    };
    if parallelism > 1 {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Ordering::Relaxed) {
            log::info!(
                "PoM: large-rig autotune scheduler enabled — at most {} distinct GPU profiles tune \
                 concurrently; identical cards share one measured result.",
                parallelism
            );
        }
    }

    // The pph/timestamp only seed the walk; any fixed pair times the same work.
    let pph = [0u8; 32];
    let ts = 0u64;
    let defaults = V4Tune { ncf: miner.v4_ncf_default(), tc: true, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: base };

    // Candidates are measured INTERLEAVED and reduced by median. A single timed window per candidate
    // is not able to resolve the ~4% differences that matter here: the first pass measured 2.93 for
    // one 5080 and 2.98 for its twin on the same batch, which is enough noise to flip the choice.
    // Interleaving cancels slow drift (clocks ramping, neighbours' load) because every candidate
    // sees the same conditions in every round.
    let bench_all =
        |labels: &[String], cands: &[V4Tune], reps: usize, ms: u64| -> candle_core::Result<Vec<Option<f64>>> {
            debug_assert_eq!(labels.len(), cands.len());
            let mut samples: Vec<Vec<f64>> = vec![Vec::new(); cands.len()];
            for round in 0..reps {
                for (i, c) in cands.iter().enumerate() {
                    if round == 0 {
                        log::info!(
                            "PoM[gpu{}]: autotune starting {} (candidate {}/{}, {} interleaved rounds).",
                            device_id,
                            labels[i],
                            i + 1,
                            cands.len(),
                            reps
                        );
                    }
                    let m = v4_bench_cfg(device_id, miner, &pph, ts, *c, ms, h10_era).map_err(|error| {
                        candle_core::Error::Msg(format!("{} failed during round {}: {error}", labels[i], round + 1))
                    })?;
                    samples[i].push(m);
                }
            }
            Ok(samples
                .into_iter()
                .map(|mut v| {
                    if v.is_empty() {
                        return None;
                    }
                    v.sort_by(f64::total_cmp);
                    Some(v[v.len() / 2])
                })
                .collect())
        };

    // 1) Which walk? Measured rather than assumed (the tc kernel is a large win on Blackwell AND
    // on Ampere — 3070: 1.35 vs 0.84 Mh/s — and the chaseless kernel beat chase+tc on every card
    // measured so far, but each card decides for itself). All kernels are byte-exact mirrors of
    // the host walk, so any answer is correct; only the speed differs.
    let p_words = crate::pom::pph_words_for_era(&pph, true);
    let s_words = if h10_era { crate::pom::pph_words(&pph) } else { crate::pom::pph_words_v4(&pph) };
    let cc = miner.stream.context().compute_capability().ok();
    let cc_major = cc.map(|(major, _)| major as u32);
    let sidecar_setting = std::env::var("KERYX_POM_V4_SIDECAR").ok();
    let ncf_setting = std::env::var("KERYX_POM_V4_NCF").ok();
    let blackwell_reduced =
        v4_blackwell_reduced_candidates(cc_major, sidecar_setting.as_deref(), ncf_setting.as_deref());
    if blackwell_reduced {
        log::info!(
            "PoM[gpu{}]: sm_{} stable autotune policy — measuring the v0.13.0 classic, tensor-core \
             and chaseless set; skipping unvalidated sidecar candidates.",
            device_id,
            cc.map(|(major, minor)| major * 10 + minor).unwrap_or(120)
        );
    }
    let mut kinds: Vec<(&str, V4Tune)> = vec![("classic", V4Tune { ncf: false, tc: false, ..defaults })];
    if miner.v4_tc_available() {
        kinds.push(("tensor-core", V4Tune { ncf: false, tc: true, ..defaults }));
    }
    if !blackwell_reduced && miner.v4_sidecar_usable(V4Backend::SidecarTensorCore, n_tiles, k, &p_words, &s_words, ts) {
        kinds.push((
            "sidecar-chase+tensor-core",
            V4Tune { ncf: false, tc: true, sidecar: true, sidecar_lut: false, ..defaults },
        ));
    }
    if !blackwell_reduced
        && miner.v4_sidecar_usable(V4Backend::SidecarLutTensorCore, n_tiles, k, &p_words, &s_words, ts)
    {
        kinds.push((
            "sidecar-chase+LUT-tensor-core",
            V4Tune { ncf: false, tc: true, sidecar: true, sidecar_lut: true, ..defaults },
        ));
    }
    if !blackwell_reduced
        && miner.v4_sidecar_usable(V4Backend::SidecarAddrTensorCore, n_tiles, k, &p_words, &s_words, ts)
    {
        kinds.push((
            "sidecar-chase+addr-tensor-core",
            V4Tune { ncf: false, tc: true, sidecar: true, sidecar_lut: true, sidecar_addr: true, ..defaults },
        ));
    }
    if miner.v4_ncf_usable(n_tiles, k, &p_words, &s_words, ts) {
        kinds.push(("chaseless", V4Tune { ncf: true, tc: true, ..defaults }));
    }
    let cand_tunes: Vec<V4Tune> = kinds.iter().map(|(_, t)| *t).collect();
    let kind_labels: Vec<String> = kinds.iter().map(|(name, _)| format!("{name} walk")).collect();
    let kind_mhs = match bench_all(&kind_labels, &cand_tunes, 3, 300) {
        Ok(rates) => rates,
        Err(error) => {
            let failure = format!("autotune walk benchmark failed: {error}");
            log::error!(
                "PoM[gpu{}]: autotune walk benchmark aborted on its first CUDA error ({error}); \
                 stopping the sweep and checking whether the stream can drain safely.",
                device_id
            );
            return finish_v4_autotune_error(device_id, miner, base, profile, permit, failure);
        }
    };
    for ((name, _), m) in kinds.iter().zip(&kind_mhs) {
        log::info!(
            "PoM[gpu{}]: autotune {} walk = {}",
            device_id,
            name,
            m.map(|v| format!("{:.3} Mh/s", v)).unwrap_or_else(|| "failed".into())
        );
    }
    let Some((mut best, mut best_mhs)) = select_v4_walk_kind(&cand_tunes, &kind_mhs) else {
        log::warn!("PoM[gpu{}]: autotune could not measure the walk — using the classic fallback.", device_id);
        let fallback = v4_classic_fallback(device_id, base);
        profile.publish(fallback);
        drop(profile);
        drop(permit);
        miner.v4_release_snippet_folds();
        return V4AutotuneRun::Measured;
    };

    if !best.sidecar {
        let sidecar_peak = cand_tunes
            .iter()
            .zip(&kind_mhs)
            .filter(|(t, _)| t.sidecar)
            .filter_map(|(_, rate)| *rate)
            .fold(0.0f64, f64::max);
        if sidecar_peak > best_mhs && sidecar_peak < best_mhs * 1.02 {
            log::info!(
                "PoM[gpu{}]: sidecar's {:.2}% measured lead is below the 2% production gate; \
                 keeping the established {} walk.",
                device_id,
                (sidecar_peak / best_mhs - 1.0) * 100.0,
                best.requested_label(),
            );
        }
    }

    if best.sidecar_backend().is_none() {
        miner.v4_release_snippet_folds();
    } else if best.sidecar_backend() != Some(V4Backend::SidecarAddrTensorCore) {
        miner.v4_release_tile_addrs();
    }

    // Publish the chosen KIND before sizing the batch. The VRAM cap charges chase+TC for its
    // offsets array (1 KiB/nonce) but chaseless for nothing, and it reads that decision from the
    // cached tune. Without this the sweep below is still capped at the chase price on a chaseless
    // card, so the cheaper cost would only take effect on the NEXT run — and since the live batch
    // then comes from the cached (capped) value, it would never grow at all. `best.batch` is
    // provisional here; the final tune (kind + measured batch) is stored at the end.
    set_v4_tune(device_id, best);

    // 2) Batch. A larger batch amortizes the launch and the offset chase over more nonces, but one
    // launch must still finish well inside a block interval (~100 ms at 10 BPS) or the whole batch
    // lands on a stale job. The SM-derived estimate is a good centre, not a maximum: it under-serves
    // big cards (an RTX 5080 measured 3.05 Mh/s at 64K vs 2.90 at its SM-derived 32K), so the sweep
    // looks one step either side. Requires a 2% win to move, so noise cannot flip the choice.
    let batches: Vec<u64> = {
        // Capped the same way the live batch is: a candidate that cannot fit its offset buffers must
        // never be launched, not even once to measure it.
        let mut v: Vec<u64> = [(base / 2).max(POM_V4_BATCH_MIN), base, base * 2]
            .into_iter()
            .map(|b| cap_v4_batch(device_id, b))
            .collect();
        v.dedup();
        v
    };
    let cands: Vec<V4Tune> = batches.iter().map(|&b| V4Tune { batch: b, ..best }).collect();
    let batch_labels: Vec<String> =
        batches.iter().map(|batch| format!("{} batch {batch}", best.requested_label())).collect();
    let batch_mhs = match bench_all(&batch_labels, &cands, 3, 300) {
        Ok(rates) => rates,
        Err(error) => {
            let failure = format!("autotune batch benchmark failed: {error}");
            log::error!(
                "PoM[gpu{}]: autotune batch benchmark aborted on its first CUDA error ({error}); \
                 stopping the sweep and checking whether the stream can drain safely.",
                device_id
            );
            return finish_v4_autotune_error(device_id, miner, base, profile, permit, failure);
        }
    };
    for (i, m) in batch_mhs.iter().enumerate() {
        log::info!(
            "PoM[gpu{}]: autotune batch {} = {}",
            device_id,
            batches[i],
            m.map(|v| format!("{:.3} Mh/s", v)).unwrap_or_else(|| "failed".into())
        );
    }
    // Pick the fastest, then take the LARGEST batch within 2% of it. Two reasons to lean big rather
    // than pick the bare maximum: the benchmark grinds back-to-back, so it cannot see the per-batch
    // host work the live loop does between launches (job checks, share handling) — real mining
    // amortizes that over the batch, so a batch that merely ties here is worth more out there — and
    // the measured fleet curve says bigger is right for everything above ~46 SMs. Erring large also
    // means the tuner only ever walks a card DOWN from the high starting batch when it clearly wants
    // less, instead of creeping up to it.
    if let Some((batch, mhs)) = largest_batch_near_peak(&batches, &batch_mhs) {
        // Deliberately independent of the provisional `best.batch == base`: otherwise the measured
        // base/2 candidate can never win and a VRAM cap below base selects nothing.
        best.batch = batch;
        best_mhs = mhs;
    }

    // 3) The chosen configuration must find the SAME winning nonce as the reference walk. Batch size
    // and kernel choice are not supposed to change results at all, so a mismatch means the candidate
    // is not walking what it claims to — the failure mode that looks like free speed and quietly
    // costs shares. Fall back to the consensus-reference classic walk rather than mine on it.
    match v4_config_agrees_with_reference(device_id, miner, best, h10_era) {
        Ok(true) => {}
        Ok(false) => {
            log::error!(
                "PoM[gpu{}]: autotune result {:?} did NOT reproduce the reference walk's winner — \
                 discarding it and using the classic fallback.",
                device_id,
                best
            );
            let fallback = v4_classic_fallback(device_id, base);
            profile.publish(fallback);
            drop(profile);
            drop(permit);
            miner.v4_release_snippet_folds();
            return V4AutotuneRun::Measured;
        }
        Err(error) => {
            let failure = format!("autotune reference-winner probe failed: {error}");
            log::error!(
                "PoM[gpu{}]: autotune reference-winner probe returned a CUDA error ({error}); \
                 checking whether the stream can drain safely.",
                device_id
            );
            return finish_v4_autotune_error(device_id, miner, base, profile, permit, failure);
        }
    }

    set_v4_tune(device_id, best);
    profile.publish(best);
    drop(profile);
    drop(permit);
    v4_tune_save(&key, best, best_mhs);
    log::info!(
        "PoM[gpu{}]: autotuned {} → {} walk, batch {} = {:.2} Mh/s.",
        device_id,
        gpu_name(device_id),
        best.requested_label(),
        best.batch,
        best_mhs,
    );
    V4AutotuneRun::Measured
}

/// Verifies a candidate configuration against the classic walk at the stock batch: same seed, same
/// nonce range, a target loose enough that a winner exists, and the winner must be identical.
fn v4_config_agrees_with_reference(
    device_id: u32,
    miner: &PomGpuMiner,
    cand: V4Tune,
    h10_era: bool,
) -> candle_core::Result<bool> {
    let saved = v4_tune_for(device_id);
    // Loose target: top byte 0x0f leaves roughly 1-in-16 nonces winning, so a few thousand nonces
    // are certain to contain one, and the LOWEST winner is a strict function of the walk.
    let mut target = [0xffu8; 32];
    target[31] = 0x0f;
    let pph = [0x5au8; 32];
    let ts = 7u64;
    let probe = 4096u64;
    let result = (|| {
        set_v4_tune(device_id, V4Tune { ncf: false, tc: false, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: probe });
        let reference = miner.mine_v4(&pph, ts, &target, 1, probe, h10_era, false)?;
        set_v4_tune(device_id, V4Tune { batch: probe, ..cand });
        let candidate = miner.mine_v4(&pph, ts, &target, 1, probe, h10_era, false)?;
        Ok(reference == candidate)
    })();
    match saved {
        Some(t) => set_v4_tune(device_id, t),
        None => clear_v4_tune(device_id),
    }
    result
}

/// Runs the autotune once per device and seed era. The era belongs in this process-local key because
/// a miner can remain alive across activation and the dense H10 seed pass changes the measured cost.
fn ensure_v4_autotuned(device_id: u32, miner: &PomGpuMiner, h10_era: bool) -> Result<bool, String> {
    static DONE: OnceLock<Mutex<std::collections::HashSet<(u32, bool, String)>>> = OnceLock::new();
    let done = DONE.get_or_init(|| Mutex::new(std::collections::HashSet::new()));
    let era_key = (device_id, h10_era, v4_model_identity(device_id));
    {
        let g = done.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if g.contains(&era_key) {
            return Ok(false);
        }
    }
    // Marked only when tuning actually ran, so a card that found the slot busy retries on a later
    // batch. A tune that ran and failed still counts as done — it must not retry every batch.
    match v4_autotune(device_id, miner, h10_era) {
        V4AutotuneRun::Deferred => Ok(false),
        V4AutotuneRun::Failed(error) => {
            done.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).insert(era_key);
            Err(error)
        }
        result => {
            done.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).insert(era_key);
            Ok(v4_autotune_requires_job_refresh(&result))
        }
    }
}

fn custom_image_is_exact(device_id: u32, miner: &PomGpuMiner, h10_era: bool) -> bool {
    if custom_walk_fatbin().is_none() {
        return true;
    }
    static CHECKED: OnceLock<Mutex<HashMap<(u32, bool, String, String), bool>>> = OnceLock::new();
    let key = (device_id, h10_era, v4_model_identity(device_id), walk_image_identity());
    let cache = CHECKED.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(ok) = cache.lock().ok().and_then(|g| g.get(&key).copied()) {
        return ok;
    }
    let cand = v4_tune_for(device_id).unwrap_or(V4Tune {
        ncf: miner.v4_ncf_default(),
        tc: true,
        sidecar: false,
        sidecar_lut: false,
        sidecar_addr: false,
        batch: v4_batch_for_device(device_id),
    });
    let ok = match v4_config_agrees_with_reference(device_id, miner, cand, h10_era) {
        Ok(ok) => ok,
        Err(error) => {
            log::error!("PoM[gpu{}]: custom walk image reference probe returned a CUDA error: {error}", device_id);
            false
        }
    };
    if let Ok(mut g) = cache.lock() {
        g.insert(key, ok);
    }
    if !ok {
        log::error!(
            "PoM[gpu{}]: custom walk image failed the mandatory reference-winner ABI probe; refusing to mine",
            device_id
        );
    }
    ok
}

pub fn mine_v4(
    device_id: u32,
    pre_pow_hash: &[u8; 32],
    timestamp: u64,
    target_le: &[u8; 32],
    start: u64,
    batch: u64,
    daa: u64,
) -> crate::pom::GrindResult {
    if inference_paused_for(device_id) {
        return Err(crate::pom::GrindError::Paused("CUDA walk paused for GPU inference"));
    }
    // H10 (DAA >= POM_H10_SEED_ACTIVATION_DAA): one-way seed derivation.
    let h10_era = crate::pom::is_h10_seed_era(daa);
    // H14 (DAA >= 121,985,000): seed = pom_block_seed_h14. Derived from the SAME daa so the
    // GPU grind and the host proof rebuild in pow.rs can never disagree on the era.
    let h14_era = crate::pom::is_h14_seed_era(daa);
    // 🔴 HARD SAFETY GUARD: the H10 seed formula is an UNVERIFIED PLACEHOLDER until the node's
    // spec lands and pom::pom_seed_fold_v4_h10 is confirmed byte-for-byte. Mining the H10 era with
    // a wrong seed = 100% rejected blocks + service-bond strikes. So while the spec is unverified,
    // REFUSE to grind any H10-era job: no launch, no phantom hashrate (returns Paused so the
    // worker idles honestly and retries; nothing is counted). Pre-H10 mining is unaffected.
    if h10_era && !crate::pom::H10_SPEC_VERIFIED {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            log::error!(
                "PoM[gpu{}]: block DAA {} is in the H10 one-way-seed era but this build's H10 seed \
                 formula is an UNVERIFIED PLACEHOLDER — NOT mining (would produce rejected blocks). \
                 Update to the release whose seed is verified against the node's golden vectors.",
                device_id,
                daa
            );
        }
        return Err(crate::pom::GrindError::Paused("H10 seed specification is unverified"));
    }
    let miner = {
        let g = miners()
            .lock()
            .map_err(|_| crate::pom::GrindError::Backend("resident CUDA miner mutex poisoned".into()))?;
        g.get(&device_id).cloned().ok_or(crate::pom::GrindError::Paused("CUDA walk not installed"))?
    };
    // Close the pause-check / Arc-clone race. If the pause began before this recheck, do not launch;
    // if it begins just after, the drain observes this transient third owner and waits for us.
    if inference_paused_for(device_id) {
        return Err(crate::pom::GrindError::Paused("CUDA walk paused for GPU inference"));
    }
    // TEST-ONLY fault injection. This knob existed but was never wired into the v4 walk — it was
    // left behind when v4 replaced the v3 grind, so the recovery path it was written to validate
    // (fault → uninstall → rebuild) had no way to be exercised on a healthy rig. That path is
    // exactly what fails in the field, so it needs to be testable.
    if take_injected_fault(device_id) {
        log::warn!(
            "PoM[gpu{}]: TRANSIENT GPU FAULT during the v4 walk (INJECTED by KERYX_FAULT_INJECT_GPU) \
             — rebuilding next cycle.",
            device_id
        );
        // Drop OUR handle before recovering — see the note on the error path below.
        drop(miner);
        reset_stale_gpu_state(device_id);
        return Err(crate::pom::GrindError::Backend("injected CUDA runtime fault".into()));
    }
    // First grind on this card: measure its launch geometry (cached on disk, so this is a one-off).
    match ensure_v4_autotuned(device_id, &miner, h10_era) {
        Ok(true) => {
            // Tuning takes several seconds while Stratum continues publishing templates. Do not
            // grind the job selected before it began: return an honest pause so the worker consumes
            // the newest watch value without committing or counting this range.
            v4_release_chase_offsets(device_id as usize);
            return Err(crate::pom::GrindError::Paused("autotune applied; refresh mining job"));
        }
        Ok(false) => {}
        Err(error) => {
            // A multi-launch candidate may return before its final synchronize. Drop our Arc, then
            // let the established teardown transaction drain the stream before it frees anything;
            // if the context is sticky-poisoned it quarantines the resident table instead. The tune
            // map already holds classic and DONE prevents the same bad candidate in this process.
            drop(miner);
            reset_stale_gpu_state(device_id);
            return Err(crate::pom::GrindError::Backend(error));
        }
    }
    // The worker chooses its range before first-time model installation. Re-check the HARD VRAM cap
    // now that the walk and its real backend are resident: a pre-install cudaMemGetInfo reading can
    // make that first range too large. Never launch or account it; the unchanged cursor retries with
    // a freshly capped range on the next loop.
    if cap_v4_batch(device_id, batch) < batch {
        v4_release_chase_offsets(device_id as usize);
        return Err(crate::pom::GrindError::Paused(
            "installed GPU requires a smaller capped batch; refresh mining job",
        ));
    }
    if !custom_image_is_exact(device_id, &miner, h10_era) {
        return Err(crate::pom::GrindError::Backend("custom walk image failed ABI/exactness validation".into()));
    }
    // PoM v5 (H15, daa >= gate): build/reuse the context pad for this device's resident model and
    // tier, then grind the state-carrying walk with it. The pad seed binds (tier, model_id, R_T) and
    // MUST match the model this device's index was built from, or the walk diverges from the node.
    let v5_pad: Option<Arc<V5Pad>> = if crate::pom::is_pom_v5_era(daa) {
        let idx = crate::pom::active_index_for(device_id)
            .ok_or(crate::pom::GrindError::Paused("PoM v5: resident index not installed yet"))?;
        let model_id = crate::pom::mining_model_id(device_id)
            .ok_or(crate::pom::GrindError::Paused("PoM v5: mining model id not set yet"))?;
        // Same tier source as the host proof rebuild (pow.rs: `current_tier(device, daa)`), so the
        // GPU walk and the host re-check can never pad-seed different tiers. The index was built
        // for a tier too; if the two ever disagree the index is the wrong one for this DAA — idle.
        let tier = current_tier(device_id, daa).unwrap_or(idx.1);
        // H19: a model both lineups hold can sit on another tier past the gate (Ling-3.2-air 5 -> 6,
        // GLM-5.3-Flash 6 -> 7). The possession index is the model's and stays valid; only a tier
        // that the INDEX'S OWN model does not have at this DAA means a wrong index.
        if tier != idx.1 && crate::models::pom_tier_index(&model_id, daa) != Some(tier) {
            log_throttled(device_id, "pad-tier", || {
                log::warn!("PoM v5[gpu{}]: index tier {} != current tier {} at DAA {} — not grinding until the index is rebuilt", device_id, idx.1, tier, daa)
            });
            return Err(crate::pom::GrindError::Paused("PoM v5: index tier does not match the current tier"));
        }
        // VRAM dance: shrink the engine's inference context to the 64-token block-task size so the
        // pad fits in the freed KV-cache space (no-op when already shrunk). An inference restores
        // the full context and releases the pad (`release_pad`); the next grind refills it.
        crate::llama_engine::use_task_context(device_id as usize);
        let n_pad = Some(crate::pom_v5::pom_v5_pad_tiles(tier, daa))
            .filter(|n| *n > 0)
            .ok_or(crate::pom::GrindError::Paused("PoM v5: tier has no context pad"))?;
        let n_tiles = miner.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        let k_pad = crate::pom_v5::v5_pad_steps(n_tiles, n_pad) as u32;
        let pad_seed = crate::pom_v5::v5_pad_seed(tier, &model_id, &idx.0.r_t);
        match miner.v5_pad(&pad_seed, n_pad, k_pad) {
            Ok(p) => Some(p),
            Err(e) => {
                let msg = e.to_string();
                if msg.contains(PAD_ALLOC_ERR) {
                    log_throttled(device_id, "pad-alloc", || {
                        log::warn!(
                            "PoM[gpu{}]: {} — this card has too little VRAM for its tier's context pad; \
                             mine a lower tier (--force-model) or free VRAM on it",
                            device_id, msg
                        )
                    });
                    return Err(crate::pom::GrindError::Paused("PoM v5: context pad does not fit"));
                }
                return Err(crate::pom::GrindError::Backend(format!("PoM v5 pad build: {msg}")));
            }
        }
    } else {
        None
    };
    let outcome = miner.mine_v4_impl(pre_pow_hash, timestamp, target_le, start, batch, h10_era, h14_era, v5_pad.as_deref());
    match outcome {
        Ok(winner) => Ok(crate::pom::GrindCompleted { winner, hashes_done: batch }),
        Err(e) => {
            let msg = e.to_string();
            if is_transient_gpu_runtime_fault(&msg) {
                log::warn!(
                    "PoM[gpu{}]: TRANSIENT GPU FAULT during the v4 walk ({}) — rebuilding next cycle.",
                    device_id,
                    msg
                );
                // RELEASE OUR OWN HANDLE FIRST. Recovery uninstalls the miner and waits for the last
                // handle to drop before the table's VRAM comes back — but this function is holding
                // one, cloned out of the map at the top. Recovering while it is alive made that wait
                // impossible to satisfy: it burned its full 30 s timeout, gave up ("releasing
                // anyway"), and left the old table RESIDENT. The rebuild then had to fit a second
                // copy of the model on the card, which is the CUBLAS_STATUS_NOT_INITIALIZED restart
                // loop reported from the field — worse on cards whose model nearly fills them.
                drop(miner);
                reset_stale_gpu_state(device_id);
            } else {
                static WARNED: AtomicBool = AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    log::error!(
                        "PoM[gpu{}]: v4 walk failed with a NON-transient error ({}). Logged once.",
                        device_id,
                        msg
                    );
                }
            }
            Err(crate::pom::GrindError::Backend(msg))
        }
    }
}

/// Mining-tier identity for rebuilds: (model_id, gguf_path). Set once at startup.
static MINING_TIER: OnceLock<([u8; 32], String)> = OnceLock::new();

/// Record the mining tier so the miner can be rebuilt after an inference swapped the model away.
/// This is the PROCESS-WIDE DEFAULT model (single-model rigs, --light/--very-high/etc.). Per-device
/// overrides (mixed rigs / --force-model) go through `set_device_model`; `device_model()` prefers a
/// per-device entry and falls back to this default, so the single-model path is byte-identical.
pub fn set_mining_tier(model_id: [u8; 32], gguf_path: String) {
    let _ = MINING_TIER.set((model_id, gguf_path));
}

/// Per-CUDA-device mining model (model_id, gguf_path) — populated only for mixed-rig per-card
/// best-fit / `--force-model`. Empty on single-model rigs (they use `MINING_TIER`).
fn device_models() -> &'static Mutex<HashMap<u32, ([u8; 32], String)>> {
    static DEVICE_MODELS: OnceLock<Mutex<HashMap<u32, ([u8; 32], String)>>> = OnceLock::new();
    DEVICE_MODELS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Assign a specific model to one CUDA device (per-card best-fit or `--force-model`).
const SERVER_RAW_WALK_HEADROOM_MIB: u64 = 512;
const SERVER_RAW_WALK_RETRY_SECS: u64 = 300;

fn server_raw_walk_backoffs() -> &'static Mutex<HashMap<u32, ([u8; 32], std::time::Instant)>> {
    static BLOCKED: OnceLock<Mutex<HashMap<u32, ([u8; 32], std::time::Instant)>>> = OnceLock::new();
    BLOCKED.get_or_init(|| Mutex::new(HashMap::new()))
}

fn mark_server_raw_walk_backoff(device_id: u32, model_id: [u8; 32]) {
    if let Ok(mut blocked) = server_raw_walk_backoffs().lock() {
        blocked.insert(device_id, (model_id, std::time::Instant::now()));
    }
}

fn server_raw_walk_backed_off(device_id: u32, model_id: &[u8; 32]) -> bool {
    let Ok(mut blocked) = server_raw_walk_backoffs().lock() else { return false };
    match blocked.get(&device_id) {
        Some((blocked_model, at))
            if blocked_model == model_id
                && at.elapsed() < std::time::Duration::from_secs(SERVER_RAW_WALK_RETRY_SECS) =>
        {
            true
        }
        Some(_) => {
            blocked.remove(&device_id);
            false
        }
        None => false,
    }
}

fn clear_server_raw_walk_backoff(device_id: u32) {
    if let Ok(mut blocked) = server_raw_walk_backoffs().lock() {
        blocked.remove(&device_id);
    }
}

fn raw_walk_required_mib(n_chunks: u64) -> u64 {
    const MIB: u64 = 1024 * 1024;
    n_chunks
        .saturating_mul(CHUNK_BYTES as u64)
        .saturating_add(MIB - 1)
        .checked_div(MIB)
        .unwrap_or(u64::MAX)
        .saturating_add(SERVER_RAW_WALK_HEADROOM_MIB)
}

pub fn set_device_model(device_id: u32, model_id: [u8; 32], gguf_path: String) {
    clear_server_raw_walk_backoff(device_id);
    if let Ok(mut m) = device_models().lock() {
        m.insert(device_id, (model_id, gguf_path));
    }
}

/// Outcome of `advance_era_model_if_due` for one worker iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EraSwap {
    /// The device already holds the model its tier mines at this DAA (the common case — no-op).
    NotDue,
    /// The device was switched to the era-correct model; its walk is uninstalled and the next
    /// `ensure_installed` builds the new one.
    Swapped,
    /// A swap is due but cannot run right now (inference owns the card, or the new model is not
    /// staged yet). The device must NOT grind: its old walk can only produce rejected proofs.
    Deferred,
}

/// Pure era decision: the model `current` must be replaced with at `daa`, if any. A device keeps
/// its hardware tier for life (`Tier::for_model`); only the model that tier mines changes at an
/// era gate (H14: tier 3 Qwen3.6-27B -> Qwen3.8-27B). Symmetric, so a process that staged the
/// post-gate model early (clock ahead of the chain) swaps back for pre-gate blocks.
pub fn era_model_for(current: &[u8; 32], daa: u64) -> Option<&'static crate::models::ModelSpec> {
    era_model_for_tier(crate::models::Tier::for_model(current)?, current, daa)
}

fn era_model_for_tier(tier: crate::models::Tier, current: &[u8; 32], daa: u64) -> Option<&'static crate::models::ModelSpec> {
    let want = tier.pom_spec_at(daa);
    (want.model_id != *current).then_some(want)
}

/// Hardware tier (VRAM class) each device was assigned at startup. H19: the class is no longer
/// readable from the model alone — before the gate the 48 GB class (`Tier::Ultra`) mines the same
/// model as `VeryHigh` (upstream `models::lineup_index`), and at the gate it moves to its own tier.
fn device_tiers() -> &'static Mutex<HashMap<u32, crate::models::Tier>> {
    static T: OnceLock<Mutex<HashMap<u32, crate::models::Tier>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Records the hardware tier of `device_id` (upstream `set_device_tier`).
pub fn set_device_tier(device_id: u32, tier: crate::models::Tier) {
    if let Ok(mut t) = device_tiers().lock() {
        t.insert(device_id, tier);
    }
}

/// The hardware tier recorded for `device_id`, if any.
pub fn device_tier(device_id: u32) -> Option<crate::models::Tier> {
    device_tiers().lock().ok().and_then(|t| t.get(&device_id).copied())
}

/// The hardware tier whose lineup `device_id` follows across era gates: the recorded one while the
/// device still holds one of that class's models, else the class of the model it holds (a card
/// demoted after an OOM follows the smaller model's class from then on).
fn era_tier_of(device_id: u32, current: &[u8; 32]) -> Option<crate::models::Tier> {
    let by_model = crate::models::Tier::for_model(current);
    let recorded = device_tier(device_id).filter(|t| {
        let gates = [
            crate::pom::pom_v3_activation_daa(),
            crate::pom::private_inference_activation_daa(),
            crate::pom::h18_activation_daa(),
            crate::pom::h19_activation_daa(),
        ];
        gates.into_iter().any(|g| t.pom_spec_at(g).model_id == *current)
    });
    recorded.or(by_model)
}

/// Era decision of one device: like [`era_model_for`], by the device's own hardware tier.
pub fn era_model_for_device(device_id: u32, current: &[u8; 32], daa: u64) -> Option<&'static crate::models::ModelSpec> {
    era_model_for_tier(era_tier_of(device_id, current)?, current, daa)
}

/// Highest DAA the mining loop has reported; 0 before the first tick. The mining model never moves
/// back below it (upstream `pom_gpu::era_daa`).
static ERA_DAA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Highest DAA the mining loop has reported; 0 before the first tick.
pub fn era_daa() -> u64 {
    ERA_DAA.load(Ordering::Acquire)
}

/// Hot-swap this device's mining model at an era crossing (H14), in place, without a restart —
/// called by the device's own worker before every install/grind, so the walk is never running
/// while it is replaced. Inert (one map lookup) until a gate actually changes the device's model;
/// pre-H14 it is a no-op for every tier, keeping 0.13.4 behaviour byte-identical.
///
/// Steps (mirroring the existing OOM-demotion model replacement): pin the era model as this
/// device's own model (per-device possession index), uninstall the old walk, free the old model
/// from this card's llama engine, retire the old model from ai:cap/routing, register the new one
/// in the served lineup and start its durable inference warmer. The next `ensure_installed`
/// builds (or reuses the pre-built) possession tree, checks it against the node's pinned anchor,
/// self-tests the new model and walks it zero-dup.
pub fn advance_era_model_if_due(device_id: u32, daa: u64) -> EraSwap {
    // Upstream v0.6.3: the mining model never moves back across an era gate. A late job below a
    // gate this process has already crossed is not worth unloading and reloading a model for;
    // such a job is skipped by its own DAA instead.
    let daa = ERA_DAA.fetch_max(daa, Ordering::AcqRel).max(daa);
    let Some((current, old_gguf)) = device_model(device_id) else { return EraSwap::NotDue };
    let Some(want) = era_model_for_device(device_id, &current, daa) else { return EraSwap::NotDue };
    let new_gguf = crate::slm::gguf_path_for(want).to_string_lossy().into_owned();
    let staged = std::path::Path::new(&new_gguf).parent().map_or(false, |d| d.join(".ok").exists());
    if !staged {
        static LAST_WARN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        if now.saturating_sub(LAST_WARN.swap(now, Ordering::Relaxed)) >= 60 {
            log::error!(
                "PoM[gpu{}]: DAA {} needs model '{}' for this tier (era gate) but it is not downloaded yet ({}). \
                 This card is PAUSED — its current model can only produce rejected proofs past the gate. \
                 The background prefetch keeps retrying.",
                device_id,
                daa,
                want.name,
                new_gguf
            );
        }
        crate::slm::ensure_era_prefetch(want);
        return EraSwap::Deferred;
    }
    // Same mutual exclusion as an install: either the swap wins and inference on this card
    // defers, or an in-flight inference keeps the card and the swap retries next iteration.
    let Some(_install_guard) = DeviceInstallGuard::begin(device_id) else { return EraSwap::Deferred };
    info!(
        "PoM[gpu{}]: era gate crossed at DAA {} — tier model {:.16} → '{}' (hot-swap, no restart).",
        device_id,
        daa,
        hex::encode(current),
        want.name
    );
    // Drain the old walk FIRST. While any walk still holds the old table (or a previous drain left
    // it quarantined) nothing may be freed or replaced: on a zero-dup card that walk reads the
    // llama engine's weights, and freeing them under it is a sticky ILLEGAL_ADDRESS that aborts
    // every card. Stay Deferred (idle) until the table is released; `table_stuck` self-heals.
    if table_stuck(device_id) {
        return EraSwap::Deferred;
    }
    if !uninstall_released(device_id) {
        set_table_stuck(device_id, true);
        log::warn!("PoM[gpu{}]: old walk still draining — the era swap waits until it releases.", device_id);
        return EraSwap::Deferred;
    }
    set_device_model(device_id, want.model_id, new_gguf.clone());
    // The in-process engine on THIS card still hosts the retired model (zero-dup inference copy).
    // Free it now so the new model's load has the VRAM; a different card's engine is untouched.
    if crate::llama_engine::active_for(&old_gguf, device_id as usize) {
        crate::llama_engine::unload_for_gpu(device_id as usize);
    }
    crate::slm::swap_era_model(&current, want);
    EraSwap::Swapped
}

/// Devices whose model was pinned by `--force-model`. A forced device is NEVER auto-demoted on an
/// OOM — `--force-model` means "load exactly this, no VRAM check", so we honor it even if it OOMs.
fn forced_devices() -> &'static Mutex<std::collections::HashSet<u32>> {
    static F: OnceLock<Mutex<std::collections::HashSet<u32>>> = OnceLock::new();
    F.get_or_init(|| Mutex::new(std::collections::HashSet::new()))
}

/// Mark `device_id` as `--force-model`-pinned (set from the CLI). Suppresses OOM auto-demotion.
pub fn set_device_forced(device_id: u32) {
    if let Ok(mut f) = forced_devices().lock() {
        f.insert(device_id);
    }
}

/// Whether this device's model was pinned via `--force-model`.
pub fn is_device_forced(device_id: u32) -> bool {
    forced_devices().lock().map(|f| f.contains(&device_id)).unwrap_or(false)
}

/// The model this device mines: its per-device override if set, else the process-wide default.
/// True when a card other than `device_id` has a resident walk for `model_id` or is building one.
/// Only active mining workers count (installed miners and in-flight installs), not every GPU in
/// the box, so cards excluded from mining never keep a model announced.
fn model_active_on_other_device(device_id: u32, model_id: &[u8; 32]) -> bool {
    let mut devices: Vec<u32> = miners().lock().map(|m| m.keys().copied().collect()).unwrap_or_default();
    if let Ok(installing) = installing_devices().lock() {
        devices.extend(installing.keys().copied());
    }
    devices
        .into_iter()
        .any(|d| d != device_id && device_model(d).map_or(false, |(m, _)| &m == model_id))
}

pub fn device_model(device_id: u32) -> Option<([u8; 32], String)> {
    if let Ok(m) = device_models().lock() {
        if let Some(v) = m.get(&device_id) {
            return Some(v.clone());
        }
    }
    MINING_TIER.get().cloned()
}

/// Every per-card model assignment (model_id, gguf_path) — the distinct tiers a mixed rig serves
/// across its cards. Used to build the declare-capabilities UNION so a smaller per-card tier that
/// is NOT in the process-wide lineup is still declared servable. Empty on a uniform single-model rig.
pub fn assigned_models() -> Vec<([u8; 32], String)> {
    device_models().lock().map(|m| m.values().cloned().collect()).unwrap_or_default()
}

/// True if this device has its OWN model (mixed rig / --force-model) vs using the shared default.
/// Decides whether it builds/uses a per-device possession index or the process-wide shared one.
fn has_device_override(device_id: u32) -> bool {
    device_models().lock().map(|m| m.contains_key(&device_id)).unwrap_or(false)
}

/// Total VRAM (MiB) of every CUDA device in **CUDA device order** (the order `Device::new_cuda(id)`
/// and the miner's worker ids use) — sourced from the CUDA driver, NOT nvidia-smi line order (which
/// can map to the wrong card). Empty vec if no CUDA driver (CPU-only / AMD). Never panics.
/// (upstream Keryx-Labs/keryx-miner@cb7f81c)
/// Free MiB on one selected device, preserving the caller's current CUDA context.
pub fn query_device_free_vram_mib(ordinal: usize) -> Option<u64> {
    use candle_core::cuda_backend::cudarc::driver::{result, sys};
    std::panic::catch_unwind(|| {
        result::init().ok()?;
        let device = result::device::get(i32::try_from(ordinal).ok()?).ok()?;
        struct Restore(Option<sys::CUcontext>);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = unsafe { result::ctx::set_current(self.0.unwrap_or(std::ptr::null_mut())) };
            }
        }
        let _restore = Restore(result::ctx::get_current().ok()?);
        // Inspect only the selected card, retaining its existing primary context.
        unsafe {
            let ctx = result::primary_ctx::retain(device).ok()?;
            let free = result::ctx::set_current(ctx).ok().and_then(|_| result::mem_get_info().ok());
            let _ = result::primary_ctx::release(device);
            free.map(|(bytes, _)| bytes as u64 >> 20)
        }
    }).ok().flatten()
}

/// Per-GPU (ordinal, FREE MiB, TOTAL MiB) via the driver API. FREE is what a tier pick can
/// actually allocate: budgeting against TOTAL (the old behavior) chose tiers that cudaMalloc'd
/// straight into an OOM whenever anything else was resident on the card (another miner, a leaked
/// context, a desktop session) — which then cascaded into self-test failures and, pre-failover,
/// a whole-rig suspend. Uses each device's PRIMARY context (retain → mem_get_info → release), so
/// it neither creates spurious contexts nor disturbs live ones. Ordinals are CUDA ordinals —
/// same space as every other pom_gpu call.
pub fn query_all_gpus_free_vram() -> Vec<(u32, u64, u64)> {
    use candle_core::cuda_backend::cudarc::driver::{result, sys};
    std::panic::catch_unwind(|| {
        if result::init().is_err() {
            return Vec::new();
        }
        struct RestoreContext(Option<sys::CUcontext>);
        impl Drop for RestoreContext {
            fn drop(&mut self) {
                let ctx = self.0.unwrap_or(std::ptr::null_mut());
                let _ = unsafe { result::ctx::set_current(ctx) };
            }
        }
        // `cuCtxSetCurrent` is thread-local. Sampling every device must not leave the caller bound
        // to the last GPU, especially when llama.cpp or a raw driver call follows immediately.
        let _restore = RestoreContext(result::ctx::get_current().ok().flatten());
        let count = result::device::get_count().unwrap_or(0);
        let mut out = Vec::with_capacity(count.max(0) as usize);
        for ordinal in 0..count {
            let Ok(dev) = result::device::get(ordinal) else { continue };
            // SAFETY: `dev` is a valid handle from device::get; retain/set_current/release are
            // the documented primary-ctx sequence and mem_get_info runs under that context.
            let got = unsafe {
                result::primary_ctx::retain(dev).ok().and_then(|ctx| {
                    let r = result::ctx::set_current(ctx).ok().and_then(|_| result::mem_get_info().ok());
                    let _ = result::primary_ctx::release(dev);
                    r
                })
            };
            if let Some((free_b, total_b)) = got {
                out.push((ordinal as u32, (free_b / (1024 * 1024)) as u64, (total_b / (1024 * 1024)) as u64));
            }
        }
        out
    })
    .unwrap_or_default()
}

pub fn query_all_gpus_vram() -> Vec<(u32, u64)> {
    use candle_core::cuda_backend::cudarc::driver::result;
    std::panic::catch_unwind(|| {
        if result::init().is_err() {
            return Vec::new();
        }
        let count = result::device::get_count().unwrap_or(0);
        let mut out = Vec::with_capacity(count.max(0) as usize);
        for ordinal in 0..count {
            let Ok(dev) = result::device::get(ordinal) else { continue };
            // SAFETY: `dev` is a valid handle just returned by `device::get(ordinal)`.
            if let Ok(bytes) = unsafe { result::device::total_mem(dev) } {
                out.push((ordinal as u32, (bytes / (1024 * 1024)) as u64));
            }
        }
        out
    })
    .unwrap_or_default()
}

/// Ensure the GPU miner is installed; if an inference evicted the mining model, reload it
/// (resident again) and rebuild the zero-dup gather. Heavy (model reload) but only when needed —
/// inference has priority, so mining reloads its model when it next gets the GPU. Returns true if
/// the miner is ready to mine.
/// `--low-ram`/`--save-ram`: serialize model bring-up across GPUs so peak SYSTEM RAM ≈ ONE model,
/// not N. Each card's possession-index build + llama GGUF load pulls the multi-GB weights through
/// host RAM; bringing up many cards in parallel spikes system RAM and OOMs low-RAM rigs. When set,
/// a global lock loads one card FULLY (index + walk + self-test) before the next starts. Slower
/// startup, far lower peak RAM. Off by default (parallel bring-up).
static LOW_RAM: AtomicBool = AtomicBool::new(false);
pub fn set_low_ram(on: bool) {
    LOW_RAM.store(on, Ordering::Relaxed);
}
pub fn low_ram() -> bool {
    LOW_RAM.load(Ordering::Relaxed)
}
pub(crate) fn try_host_load(
) -> Result<Option<crate::inference_coord::HostLoadPermit<'static>>, crate::inference_coord::DeferredReason> {
    static GATE: OnceLock<crate::inference_coord::HostLoadGate> = OnceLock::new();
    if !low_ram() {
        return Ok(None);
    }
    GATE.get_or_init(Default::default).try_enter().map(Some).ok_or(crate::inference_coord::DeferredReason::HostLoadBusy)
}

pub fn ensure_installed(device_id: u32, daa: u64) -> bool {
    if is_installed(device_id) {
        return true;
    }
    // Do not rebuild on top of a table that was never released — see `uninstall_released`. This turns
    // a guaranteed-failing allocation loop (CUBLAS_STATUS_NOT_INITIALIZED every few seconds, which
    // the wrapper then treats as a dead miner and restarts) into an idle card that recovers by itself
    // if the walk lets go, while every other GPU in the rig keeps mining.
    if table_stuck(device_id) {
        static WARNED: OnceLock<Mutex<std::collections::HashMap<u32, u64>>> = OnceLock::new();
        let m = WARNED.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
        if let Ok(mut g) = m.lock() {
            let n = g.entry(device_id).or_insert(0);
            if *n % 60 == 0 {
                log::warn!(
                    "PoM[gpu{}]: previous walk table still held by a stuck walk — not rebuilding (a \
                     rebuild would need a second copy of the model). This card is idle; restart the \
                     miner to recover it.",
                    device_id
                );
            }
            *n += 1;
        }
        return false;
    }
    // Queued low-RAM installers must not claim a GPU or block a worker thread. The same permit
    // covers background inference loads, and our own install-time probe can enter it reentrantly.
    let Ok(_load_guard) = try_host_load() else { return false };
    // Flag the heavy load so the stall watchdog stays benign while the worker is blocked here.
    LOADING.fetch_add(1, Ordering::Relaxed);
    struct LoadingGuard;
    impl Drop for LoadingGuard {
        fn drop(&mut self) {
            LOADING.fetch_sub(1, Ordering::Relaxed);
        }
    }
    let _loading = LoadingGuard;
    let ok = ensure_installed_inner(device_id, daa);
    ok
}

/// PoM tier index of the mining model at a given block DAA. Recomputed per block (not frozen at
/// index-build time) so the tier reindexing at the very-light hardfork (H2) is applied at the
/// exact boundary — e.g. Gemma 0→1 — rather than from a stale build-time value.
pub fn current_tier(device_id: u32, daa: u64) -> Option<u8> {
    let (model_id, _) = device_model(device_id)?;
    crate::models::pom_tier_index(&model_id, daa)
}

fn defer_server_raw_walk(device_id: u32, model_id: [u8; 32], inference_gpu: usize, vram_mb: u64, detail: &str) {
    if is_device_forced(device_id) {
        mark_server_raw_walk_backoff(device_id, model_id);
        halt_device_staging(
            device_id,
            format!(
                "GPU {} keeps the healthy inference server for the FORCED model, but its separate canonical walk cannot coexist ({detail}). The inference proof remains valid; mining this forced tier is backed off for {} seconds. Choose a smaller --force-model or a larger/dedicated inference card.",
                device_id, SERVER_RAW_WALK_RETRY_SECS
            ),
        );
        return;
    }

    match crate::slm::next_smaller_ready_spec(&model_id, vram_mb) {
        Some(smaller) => {
            log::warn!(
                "PoM[gpu{}]: healthy inference server retained, but its raw walk cannot coexist ({detail}) — DEMOTING mining to '{}' ({} MB budget); server capability remains proven.",
                device_id,
                smaller.name,
                smaller.min_vram_mb
            );
            let gguf = crate::slm::gguf_path_for(smaller).to_string_lossy().into_owned();
            set_device_model(device_id, smaller.model_id, gguf);
            crate::slm::clear_staging_error();
        }
        None => {
            mark_server_raw_walk_backoff(device_id, model_id);
            halt_device_staging(
                device_id,
                format!(
                    "GPU {} retains a healthy inference route on GPU {}, but the canonical mining walk cannot coexist ({detail}) and no smaller staged tier fits. Mining this card is backed off for {} seconds without withdrawing inference capability.",
                    device_id, inference_gpu, SERVER_RAW_WALK_RETRY_SECS
                ),
            );
        }
    }
}

fn ensure_installed_inner(device_id: u32, daa: u64) -> bool {
    // This device's model: its own (mixed rig / --force-model) or the process-wide default.
    let (model_id, gguf) = match device_model(device_id) {
        Some(x) => x,
        None => return false,
    };
    let per_device = has_device_override(device_id);
    // Single-model rigs share ONE host index (built once); per-card rigs build one index PER device.
    let index_ready = if per_device {
        crate::pom::device_index_matches(device_id, &model_id)
    } else {
        crate::pom::active_index().is_some()
    };
    // Build the possession index (host, heavy) the first time PoM activates — deferred from boot so
    // the pre-PoM legacy phase starts immediately and keeps host/GPU free.
    if !index_ready {
        let model_lock = index_build_lock_for(&gguf);
        let _guard = match model_lock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let still_missing = if per_device {
            !crate::pom::device_index_matches(device_id, &model_id)
        } else {
            crate::pom::active_index().is_none()
        };
        if still_missing {
            // The background prefetch may still be downloading this device's model (slow IPFS
            // link / small HiveOS system disk). Building the index from a missing/partial GGUF
            // hard-fails with ENOENT ("index build failed: no such file or directory") and would
            // spam that on every job. Wait for the `.ok` completion sentinel and retry next job.
            let ready = std::path::Path::new(&gguf).parent().map(|d| d.join(".ok")).map_or(false, |p| p.exists());
            if !ready {
                static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !WARNED.swap(true, Ordering::Relaxed) {
                    info!(
                        "PoM: mining-tier model (gpu{}) not downloaded yet — deferring the possession-index \
                         build until the background prefetch finishes (slow link / small disk).",
                        device_id
                    );
                }
                return false;
            }
            let tier = match crate::models::pom_tier_index(&model_id, daa) {
                Some(t) => t,
                None => return false,
            };
            info!("PoM: building host weight index (gpu{}) — this can take a while…", device_id);
            match crate::pom::WeightIndex::build_from_gguf(&gguf, model_id) {
                Ok(mut idx) => {
                    // The node verifies every proof against its pinned (R_T, N) for the tier. A
                    // mismatch here means a corrupt/wrong GGUF: refuse to mine an H14-introduced
                    // model on it (only rejected proofs would follow); report it for older models.
                    if let Err(e) = crate::models::check_pom_anchor(&model_id, &idx.r_t, idx.n_chunks) {
                        if crate::models::pom_anchor_enforced(&model_id) {
                            log::error!("PoM[gpu{}]: {} — NOT mining this model.", device_id, e);
                            crate::slm::set_staging_error(e);
                            return false;
                        }
                        log::warn!("PoM[gpu{}]: {}", device_id, e);
                    }
                    // Opt-in solo block-race edge (upstream 7a6e7a0): hold the FULL Merkle tree in
                    // RAM so the post-hit proof build is a pure lookup instead of the optimized
                    // sparse-checkpoint path. This removes its remaining proof-release latency.
                    // Costs ~2N*32 B RAM (~12 GiB at current tier-0), hence opt-in; low-RAM rigs keep the
                    // frugal sparse path. Gated by --resident-tree / KERYX_RESIDENT_TREE=1 (resolved in main).
                    if crate::pom::resident_tree_enabled() {
                        let t0 = std::time::Instant::now();
                        info!("PoM[gpu{}]: building RESIDENT tree (RAM) — proof build becomes lookup-time…", device_id);
                        idx.build_dense();
                        info!("PoM[gpu{}]: resident tree ready in {:.1}s", device_id, t0.elapsed().as_secs_f32());
                    }
                    info!("PoM[gpu{}]: host index ready — N={} chunks", device_id, idx.n_chunks);
                    if per_device {
                        crate::pom::set_index_for(device_id, model_id, idx, tier);
                    } else {
                        crate::pom::set_index(idx, tier, model_id);
                    }
                }
                Err(e) => {
                    // The build is retried on every job while the index is missing (e.g. disk too
                    // small for the tree). Rate-limit the log to ~once/5 min so the actionable reason
                    // (like the disk pre-check message) is visible without flooding the log.
                    static LAST_LOG_SECS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    if now.saturating_sub(LAST_LOG_SECS.load(Ordering::Relaxed)) >= 300 {
                        LAST_LOG_SECS.store(now, Ordering::Relaxed);
                        log::error!("PoM: possession-index build failed on gpu{}: {} (retrying each job; this message is rate-limited to ~5 min).", device_id, e);
                    }
                    return false;
                }
            }
        }
    }
    // Host index construction and waits above touch no GPU. Publish Installing only for the
    // actual GPU transaction, with the inference pause check and publication under one lock.
    let Some(_install_guard) = DeviceInstallGuard::begin(device_id) else { return false };
    if is_installed(device_id) {
        return true;
    }

    // One CUDA-resident PoM worker per GPU. This avoids all workers contending for a single
    // GPU0-bound miner object while still sharing the host-side index across the process.
    //
    // Zero-dup on the inference GPU: if the inference engine holds THIS exact model resident on
    // THIS device (split loader + `pom_force_split`), the walk shares its quantized tensors in
    // place (`load_shared`) rather than loading a second full VRAM copy — saving ~one model's
    // worth of VRAM on the serving GPU. Mining-only GPUs (no resident inference model to share)
    // fall back to a standalone copy. The N-guard below validates the gather against the host
    // index on every path, so a mismatch refuses to mine rather than producing bad proofs.
    // Phase 2 (candle-independence): if the in-process llama.cpp engine holds THIS model on THIS
    // device (or can be brought up — .so bundled/env-pointed), the walk gathers over ITS resident
    // tensors and candle hosts nothing. ensure_loaded is idempotent/cheap when already active and
    // self-disables (returns false) when no .so is present — then the candle paths below apply.
    let inference_gpu = crate::slm::inference_gpu_for_model(&model_id);
    let mut use_llama = false;
    let mut exact_server_ready = false;
    if device_id as usize == inference_gpu {
        // A previous in-process failure may have left a healthy exact llama-server fallback on
        // this card. Reuse it and build the independent canonical walk below; allocating a second
        // in-process model beside it can OOM and must not withdraw a route that is demonstrably
        // alive. A mismatched or half-started child is synchronously stopped/reaped under the same
        // lifecycle lock before we attempt the preferred zero-dup engine.
        exact_server_ready = crate::llama_vulkan::reuse_exact_or_stop(&gguf, inference_gpu);
        if exact_server_ready {
            info!(
                "PoM[gpu{}]: exact llama-server inference route is resident — keeping it and staging a canonical raw walk",
                device_id
            );
        } else {
            use_llama = crate::llama_engine::ensure_loaded(&gguf, inference_gpu);
            // Upstream 0795e92: only this GPU can serve the model — no engine here means no
            // inference anywhere, so reflect that in ai:cap instead of announcing a model we
            // cannot answer for. Do not run this mutation for an exact live server route.
            match use_llama {
                true => crate::slm::mark_model_available(&model_id, "llama_engine_loaded"),
                false => crate::slm::mark_model_unavailable(&model_id, "llama_engine_load_failed"),
            }
        }
    }
    // OWNERSHIP GATE (upstream aa29fd2): the walk dereferences llama's tensor pointers on THIS
    // device. If llama placed them on another card, the launch hits unmapped memory and raises a
    // sticky CUDA_ERROR_ILLEGAL_ADDRESS that poisons the primary context for every user of the
    // device, llama included — the card then loops on rebuilds until the process restarts.
    // (Scoped `unload_for_gpu` here, vs upstream's singleton `unload`, to match our per-GPU pool.)
    if use_llama {
        if let Some((name, owner)) = crate::llama_engine::foreign_device_tensor(device_id as usize) {
            log::warn!(
                "PoM[gpu{}]: llama placed '{}' on device {} — walking a raw canonical copy; inference for this model is unavailable.",
                device_id, name, owner
            );
            crate::llama_engine::unload_for_gpu(device_id as usize);
            use_llama = false;
            crate::slm::mark_model_unavailable(&model_id, "llama_wrong_device");
        }
    }
    // BYTE-COMPAT GATE: llama.cpp repacks some architectures on load (e.g. Gemma materialises a
    // separate output.weight from its tied embeddings), so its resident layout can differ from the
    // canonical GGUF the walk MUST gather and R_T pins. The canonical gather reconciles that PER
    // TENSOR (repacked/duplicated/dropped tensors are uploaded from the possession index while the
    // rest stay zero-dup); only a layout too foreign to reconcile within the upload budget (>25% of
    // the blob) falls back to a full raw canonical copy WITHOUT llama (inference then unavailable).
    // This keeps a repacking arch (Gemma) resident as one copy — walk + inference — on a 16 GB card.
    if use_llama {
        if let Some(reason) = llama_gather_blocker(&gguf, device_id as usize) {
            info!(
                "PoM[gpu{}]: {} — walking a raw canonical copy; inference for this model is unavailable.",
                device_id, reason
            );
            crate::llama_engine::unload_for_gpu(device_id as usize);
            use_llama = false;
            // This model's llama layout can't back the walk here — withdraw it from ai:cap.
            crate::slm::mark_model_unavailable(&model_id, "llama_layout_incompatible");
        }
    }
    // SERVEABILITY GATE — the network exists to serve inference, so we NEVER mine a tier we cannot
    // serve (mining it would expose the pool to inference strikes). The serving GPU hosts EVERY model
    // (it swaps on demand), so we prove THIS device's model by a one-time inference self-test THERE,
    // whichever card mines the tier — this covers mixed rigs (e.g. a 3070 mining Qwen while the big
    // card serves GLM). The result is cached per model, so only the first card per model generates; a
    // model that fails is withdrawn from ai:cap and NOT mined on any card. (`inference_gpu` above.)
    let probe = crate::slm::run_inference_self_test(&model_id, inference_gpu);
    if let crate::slm::SelfTestOutcome::Deferred(reason) = probe {
        log::debug!("PoM[gpu{}]: inference proof deferred ({}) — keeping tier and route unchanged", device_id, reason);
        return false;
    }
    if probe == crate::slm::SelfTestOutcome::Failed && !crate::slm::model_serveable(&model_id) {
        // The tier's model could not be SERVED (inference self-test failed) — usually the serving GPU
        // can't fit this tier alongside the model it already hosts (mixed rig), too little VRAM, a bad
        // file, or a GPU fault. We never mine a tier we cannot serve. DEMOTE to the next smaller
        // serveable tier — the SAME fallback the walk-OOM path uses — so a small card that auto-picked
        // an unservable tier (e.g. an 8 GB 3070 → Qwen3.5-9B whose self-test OOMs on the shared serving
        // card) falls back to a model it can both walk AND serve (Gemma-3-4B) instead of idling.
        // --force-model is honored verbatim (no demotion). Withdraw the failed model so it is not
        // re-picked; the demoted model self-tests fresh next cycle.
        crate::slm::mark_model_unavailable(&model_id, "self_test_failed");
        let vram_mb = query_all_gpus_vram().into_iter().find(|(d, _)| *d == device_id).map(|(_, m)| m).unwrap_or(0);
        if is_device_forced(device_id) {
            halt_device_staging(
                device_id,
                format!(
                    "GPU {} could not SERVE the FORCED model (inference self-test failed on GPU {}) — \
                 --force-model is honored without a fallback. Choose a smaller --force-model or a serving \
                 card with more free VRAM. Not demoting (forced).",
                    device_id, inference_gpu
                ),
            );
            static WARNED_FORCED_SERVE: AtomicBool = AtomicBool::new(false);
            if !WARNED_FORCED_SERVE.swap(true, Ordering::Relaxed) {
                log::warn!(
                    "PoM[gpu{}]: FORCED model not serveable (self-test failed on GPU {}) — NOT mining, NOT \
                     demoting (forced). Force a smaller tier or use a bigger serving card.",
                    device_id,
                    inference_gpu
                );
            }
            return false;
        }
        match crate::slm::next_smaller_ready_spec(&model_id, vram_mb) {
            Some(smaller) => {
                log::warn!(
                    "PoM[gpu{}]: tier not serveable (inference self-test failed on GPU {}) — DEMOTING to \
                     '{}' ({} MB budget) and rebuilding next cycle. For a specific tier use --force-model.",
                    device_id,
                    inference_gpu,
                    smaller.name,
                    smaller.min_vram_mb
                );
                let gguf = crate::slm::gguf_path_for(smaller).to_string_lossy().into_owned();
                set_device_model(device_id, smaller.model_id, gguf);
                crate::slm::clear_staging_error();
            }
            None => {
                halt_device_staging(
                    device_id,
                    format!(
                        "GPU {} could not SERVE this model (inference self-test failed on GPU {}) and NO smaller \
                     staged tier is serveable — this card cannot mine any available tier. Use a card with more \
                     VRAM, stage a lighter model, or force a smaller tier (--very-light / --light).",
                        device_id, inference_gpu
                    ),
                );
                static WARNED_HALT_SERVE: AtomicBool = AtomicBool::new(false);
                if !WARNED_HALT_SERVE.swap(true, Ordering::Relaxed) {
                    log::warn!(
                        "PoM[gpu{}]: model not serveable (self-test failed on GPU {}) and no smaller staged \
                         tier fits — mining halted for this device until a fitting/serveable model exists.",
                        device_id,
                        inference_gpu
                    );
                }
            }
        }
        return false;
    }
    if exact_server_ready {
        if server_raw_walk_backed_off(device_id, &model_id) {
            halt_device_staging(
                device_id,
                format!(
                    "GPU {} is in the bounded retry backoff for a canonical walk beside its healthy inference server; inference capability remains available",
                    device_id
                ),
            );
            return false;
        }
        let n_chunks = crate::pom::active_index_for(device_id).map(|entry| entry.0.n_chunks).unwrap_or(0);
        let required_mib = raw_walk_required_mib(n_chunks);
        if let Some((_, free_mib, total_mib)) =
            query_all_gpus_free_vram().into_iter().find(|(ordinal, _, _)| *ordinal == device_id)
        {
            if n_chunks != 0 && free_mib < required_mib {
                defer_server_raw_walk(
                    device_id,
                    model_id,
                    inference_gpu,
                    total_mib,
                    &format!("{} MiB free, at least {} MiB required", free_mib, required_mib),
                );
                return false;
            }
        }
    } else {
        clear_server_raw_walk_backoff(device_id);
    }
    // Non-inference GPUs (and byte-gate failures) walk a standalone raw upload of the canonical
    // GGUF bytes (`load_raw`) — candle-free, so it works for the H4 llama-only archs
    // (Qwen3.5-hybrid-SSM / GLM-4 / EXAONE-4 / Kimi-Linear-MoE) that candle cannot load at all.
    // This is what makes MULTI-GPU H4 mining work: only the single inference GPU can do the
    // llama zero-dup gather; every other card needs its own copy. catch_unwind so a driver-level
    // panic in one card's load doesn't abort the whole miner.
    // KERYX_POM_RAW_WALK=1: keep llama loaded for serving but walk a separate raw canonical copy
    // (one contiguous blob, so the lock-step v5 walk applies). Costs one extra resident model copy.
    let use_llama = use_llama && std::env::var("KERYX_POM_RAW_WALK").as_deref() != Ok("1");
    let m = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if use_llama {
            info!("PoM[gpu{}]: zero-dup — walking the llama.cpp engine's resident weights (candle dormant)", device_id);
            match PomGpuMiner::load_llama(&gguf, device_id as usize) {
                Ok(gm) => Ok(gm),
                Err(e) if is_llama_layout_fallback(&e.to_string()) => {
                    // The llama-resident layout can't back the zero-dup gather HERE — most often on a
                    // MIXED rig where the shared inference card SWAPPED to a smaller tier's model to
                    // self-test another card, so this tier's tensors are no longer resident and the
                    // gather sees ~100% foreign bytes. The pre-check (llama_gather_blocker) can't catch
                    // that: the swap happens between it and this load. A raw canonical upload reads the
                    // GGUF bytes directly, INDEPENDENT of what llama holds, so it always yields a
                    // correct walk (the N-guard below still validates it). Fall back instead of sitting
                    // the card out. llama stays loaded for SERVING — the raw copy is a separate walk
                    // source; the only cost is one extra resident copy, and if THAT OOMs the OOM path
                    // below demotes/sits-out gracefully.
                    log::warn!(
                        "PoM[gpu{}]: {e} — falling back to a raw canonical upload (walk works, inference stays up; costs one extra resident copy).",
                        device_id
                    );
                    PomGpuMiner::load_raw(&gguf, device_id as usize)
                }
                Err(e) => Err(e),
            }
        } else {
            info!("PoM[gpu{}]: raw gather — standalone canonical GGUF upload (mining-only card)", device_id);
            PomGpuMiner::load_raw(&gguf, device_id as usize)
        }
    }))
    .unwrap_or_else(|_| Err(candle_core::Error::Msg(format!("PoM[gpu{}]: loader panicked", device_id))));
    match m {
        Ok(gm) => {
            let n = gm.n_chunks();
            // N-guard: the gather must match THIS device's host index, else blocks would be rejected.
            if let Some(idx) = crate::pom::active_index_for(device_id) {
                if n != idx.0.n_chunks {
                    log::error!(
                        "PoM[gpu{}]: gather N={} != host index N={} — refusing to mine",
                        device_id,
                        n,
                        idx.0.n_chunks
                    );
                    return false;
                }
            }
            // Make the resolved walk kernel VISIBLE at startup: the old failure mode (an Ampere+
            // card silently running the stub from a PTX/legacy image) was invisible except as a
            // hashrate that was ~10x too high with zero accepted shares.
            info!("PoM[gpu{}]: v4 walk kernel = {}", device_id, gm.v4_walk_kind());
            install(device_id, gm);
            crate::slm::clear_staging_error();
            info!("PoM[gpu{}]: GPU miner ready — N={} chunks resident (matches host index)", device_id, n);
            true
        }
        Err(e) => {
            let e_msg = e.to_string();
            // upstream Keryx-Labs/keryx-miner@278098b: a transient runtime fault during the load
            // (stale llama gather pointers, byte-gate readback over a poisoned context, …) drops
            // this GPU's state — including its llama engine if hosted here — so the next cycle
            // rebuilds from scratch instead of retrying over poisoned resources forever.
            if is_transient_gpu_runtime_fault(&e_msg) {
                log::warn!(
                    "PoM[gpu{}]: transient GPU runtime fault while loading miner ({}); dropping stale miner state and forcing a rebuild on the next cycle.",
                    device_id,
                    e_msg
                );
                reset_stale_gpu_state(device_id);
                return false;
            }
            // OUT_OF_MEMORY: this tier is simply too big for THIS card. Do not loop on it forever
            // (the "device miner build failed: OUT_OF_MEMORY" spin). Withdraw it and DEMOTE this card
            // to the largest staged tier that actually fits, so it mines/serves something instead of
            // nothing; if nothing smaller is staged/fits, halt this card with clear guidance.
            // (operator: make sure a model that fits VRAM is loaded.)
            let low = e_msg.to_ascii_lowercase();
            if low.contains("out of memory") || low.contains("out_of_memory") {
                let vram_mb =
                    query_all_gpus_vram().into_iter().find(|(d, _)| *d == device_id).map(|(_, m)| m).unwrap_or(0);
                if exact_server_ready {
                    // This is a coexistence failure, not an inference failure. Preserve the exact
                    // server proof and suppress repeated multi-GiB allocations while the same
                    // forced/no-smaller assignment remains resident.
                    defer_server_raw_walk(
                        device_id,
                        model_id,
                        inference_gpu,
                        vram_mb,
                        "CUDA raw walk allocation returned out of memory",
                    );
                    return false;
                }
                // --force-model: honor the user's explicit choice — no VRAM check, no demotion.
                if is_device_forced(device_id) {
                    static WARNED_FORCED: AtomicBool = AtomicBool::new(false);
                    if !WARNED_FORCED.swap(true, Ordering::Relaxed) {
                        log::error!(
                            "PoM[gpu{}]: FORCED model OOMed on {} MB VRAM (device miner build: out of \
                             memory). --force-model is honored WITHOUT a VRAM check — choose a smaller \
                             --force-model or a card with more VRAM. Not demoting (forced).",
                            device_id,
                            vram_mb
                        );
                    }
                    return false;
                }
                // One card's OOM is a per-card problem while another active card still mines this
                // model: demote only this card. Withdrawing it rig-wide used to stop the healthy
                // cards too (is_model_ready turns false) and flapped every self-test cycle.
                if model_active_on_other_device(device_id, &model_id) {
                    log::warn!(
                        "PoM[gpu{}]: walk OOM on {} MB VRAM; model {:.8} stays in ai:cap — other cards still mine it.",
                        device_id,
                        vram_mb,
                        hex::encode(model_id)
                    );
                } else {
                    crate::slm::mark_model_unavailable(&model_id, "walk_build_oom");
                    crate::slm::clear_self_test(&model_id);
                }
                match crate::slm::next_smaller_ready_spec(&model_id, vram_mb) {
                    Some(smaller) => {
                        log::warn!(
                            "PoM[gpu{}]: model walk OOMed on {} MB VRAM — too big for this card. \
                             DEMOTING to '{}' ({} MB budget) and rebuilding. For a specific tier use \
                             --force-model, or use a card with more VRAM.",
                            device_id,
                            vram_mb,
                            smaller.name,
                            smaller.min_vram_mb
                        );
                        let gguf = crate::slm::gguf_path_for(smaller).to_string_lossy().into_owned();
                        set_device_model(device_id, smaller.model_id, gguf);
                    }
                    None => {
                        halt_device_staging(
                            device_id,
                            format!(
                                "GPU {} ({} MB VRAM) ran OUT OF MEMORY loading the model and no smaller staged tier \
                             fits — this card cannot mine any available tier. Use a card with more VRAM, or \
                             force a lighter tier (--very-light Qwen3.5-9B / --light GLM-4-9B).",
                                device_id, vram_mb
                            ),
                        );
                        static WARNED_HALT: AtomicBool = AtomicBool::new(false);
                        if !WARNED_HALT.swap(true, Ordering::Relaxed) {
                            log::error!(
                                "PoM[gpu{}]: model walk OOMed on {} MB VRAM and NO smaller staged tier \
                                 fits — this card cannot mine any available tier. Download a lighter \
                                 model (t0 Qwen3.5-9B / t1 GLM-4-9B) or use a card with more VRAM. \
                                 Mining is halted for this device until a fitting model is available.",
                                device_id,
                                vram_mb
                            );
                        }
                    }
                }
                return false;
            }
            log::error!("PoM[gpu{}]: device miner build failed: {}", device_id, e);
            halt_device_staging(
                device_id,
                format!(
                    "GPU {} failed to LOAD the model onto the card: {}. Check the GPU/driver (nvidia-smi), VRAM, \
                 and that the model file is valid; mining on this card is suspended until the load succeeds.",
                    device_id, e
                ),
            );
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v5_pad_starts_at_last_full_tile_across_tensor_boundaries() {
        for extra in 0..32_u64 {
            for cut in 0..=extra {
                let mut prefix = vec![0, 1, 31, 64 + cut, 64 + extra];
                prefix.dedup();
                let mut bases: Vec<u64> = (0..prefix.len() as u64 - 1).collect();
                v5_trim_weights(&mut bases, &mut prefix, 64);
                assert_eq!(bases, [0, 1, 2]);
                assert_eq!(prefix, [0, 1, 31, 64]);
            }
        }
        let mut bases = vec![5, 6, 7, 8];
        let mut prefix = vec![0, 33, 34, 35, 36];
        v5_trim_weights(&mut bases, &mut prefix, 32);
        assert_eq!(bases, [5]);
        assert_eq!(prefix, [0, 32]);
    }

    #[test]
    fn serving_gpu_pause_is_scoped_and_install_contention_defers() {
        const SERVING: u32 = 60;
        const PEER: u32 = 61;
        let install = DeviceInstallGuard::begin(SERVING).unwrap();
        std::thread::scope(|s| {
            s.spawn(|| {
                assert!(matches!(
                    pause_and_drain_for_inference(SERVING as usize),
                    Err(crate::inference_coord::DeferredReason::InstallBusy)
                ));
                assert!(!inference_paused_for(SERVING));
                assert!(!inference_paused_for(PEER));
            })
            .join()
            .unwrap();
        });
        // Its own install-time probe may enter reentrantly without waiting on itself.
        let pause = pause_and_drain_for_inference(SERVING as usize).unwrap();
        assert!(inference_paused_for(SERVING));
        assert!(!inference_paused_for(PEER));
        assert!(DeviceInstallGuard::begin(SERVING).is_none());
        let peer = DeviceInstallGuard::begin(PEER).unwrap();
        drop(peer);
        drop(pause);
        drop(install);
        assert!(!inference_paused_for(SERVING));
        assert!(DeviceInstallGuard::begin(SERVING).is_some());
    }

    #[test]
    fn nested_inference_pause_does_not_resume_early() {
        const TEST_GPU: usize = 63;
        set_inference_paused_on(TEST_GPU, true);
        set_inference_paused_on(TEST_GPU, true);
        set_inference_paused_on(TEST_GPU, false);
        assert!(inference_paused_for(TEST_GPU as u32));
        set_inference_paused_on(TEST_GPU, false);
        assert!(!inference_paused_for(TEST_GPU as u32));
    }

    // These exercise `remove_device_entry` directly with a dummy value type, rather than going
    // through `install`/`uninstall`, because `PomGpuMiner` can only be constructed via `load`/
    // `load_shared`, both of which require real CUDA hardware (`Device::new_cuda`) unavailable in
    // CI/unit-test environments. `remove_device_entry` holds the entire scoping logic that
    // `uninstall` delegates to, so this still covers the behavior that matters: only the targeted
    // device's entry is removed, every other device's entry survives untouched.

    #[test]
    fn remove_device_entry_only_clears_target_device() {
        let mut map: HashMap<u32, &str> = HashMap::new();
        map.insert(0, "gpu0-miner");
        map.insert(1, "gpu1-miner");
        map.insert(2, "gpu2-miner");

        remove_device_entry(&mut map, 0);

        assert!(!map.contains_key(&0));
        assert_eq!(map.get(&1), Some(&"gpu1-miner"));
        assert_eq!(map.get(&2), Some(&"gpu2-miner"));
        assert_eq!(map.len(), 2);
    }

    // Mixed-rig sit-out: a card that can't fit/serve any tier must NOT raise the rig-wide staging
    // error while OTHER cards are mining — otherwise the fitting cards' work is hidden behind a
    // false "mining suspended". `any_other_device` is the pure decision behind that.
    #[test]
    fn any_other_device_detects_a_mining_peer() {
        // Other cards mining → this card sits out (no rig-wide error).
        assert!(any_other_device(&[0, 1, 2], 2), "cards 0,1 mining besides card 2");
        assert!(any_other_device(&[0], 2), "card 0 mining besides card 2");
        // This card is the ONLY installed one (or none) → its halt IS the rig-wide condition.
        assert!(!any_other_device(&[2], 2), "only this card installed → rig-wide");
        assert!(!any_other_device(&[], 0), "no card installed → rig-wide");
    }

    // The sat-out latch logs each card's sit-out exactly once, and `install()`/recovery re-arms it.
    #[test]
    fn sat_out_latch_is_once_per_card_and_rearms_on_clear() {
        // Use high device ids unlikely to collide with any other test touching the global set.
        let (a, b) = (900u32, 901u32);
        clear_sat_out(a);
        clear_sat_out(b);
        assert!(record_sat_out(a), "first sit-out of a → log");
        assert!(!record_sat_out(a), "second sit-out of a → already latched, no re-log");
        assert!(record_sat_out(b), "a's latch must not swallow b's first sit-out");
        clear_sat_out(a); // card a recovered (install)
        assert!(record_sat_out(a), "after recovery, a's next sit-out logs again");
        clear_sat_out(a);
        clear_sat_out(b);
    }

    #[test]
    fn autotune_parallelism_is_serial_on_small_rigs_and_four_wide_on_large_rigs() {
        for devices in 0..=4 {
            assert_eq!(v4_autotune_parallelism(devices), 1, "small-rig measurements stay isolated");
        }
        assert_eq!(v4_autotune_parallelism(5), 4);
        assert_eq!(v4_autotune_parallelism(10), 4);
    }

    #[test]
    fn autotune_gate_is_bounded_and_raii_releases_capacity() {
        let gate = V4AutotuneGate::default();
        let mut permits: Vec<_> = (0..4).map(|_| gate.try_acquire(4).expect("one of four slots")).collect();
        assert!(gate.try_acquire(4).is_none(), "a fifth tuner must remain deferred");
        // Model a 10-GPU rig: as each of the first four finishes, one of the remaining six enters.
        // A rolling window avoids hard 4/4/2 cohort barriers, where one slow card would hold back
        // every card in the next cohort.
        for _ in 0..6 {
            drop(permits.pop());
            permits.push(gate.try_acquire(4).expect("dropping a permit must advance the rolling window"));
            assert_eq!(gate.active.load(Ordering::Acquire), 4);
        }
        drop(permits);
        assert_eq!(gate.active.load(Ordering::Acquire), 0);
    }

    #[test]
    fn identical_autotune_profiles_are_singleflight() {
        let key = "unit-test-identical-5060-profile";
        let distinct_key = "unit-test-distinct-profile";
        v4_profiles().lock().unwrap_or_else(|poisoned| poisoned.into_inner()).remove(key);
        v4_profiles().lock().unwrap_or_else(|poisoned| poisoned.into_inner()).remove(distinct_key);
        let mut first = V4ProfileClaim::try_acquire(key).expect("first identical card owns the measurement");
        assert!(V4ProfileClaim::try_acquire(key).is_none(), "a peer must reuse rather than duplicate the sweep");
        let unrelated = V4ProfileClaim::try_acquire(distinct_key).expect("distinct profiles are independent");
        drop(unrelated);
        let shared = V4Tune { ncf: true, tc: true, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: 11_520 };
        first.publish(shared);
        drop(first);
        assert_eq!(v4_profile_ready(key), Some(shared), "peers receive the result without relying on disk cache");
        assert!(V4ProfileClaim::try_acquire(key).is_none(), "a peer consumes the published result");
        v4_profiles().lock().unwrap_or_else(|poisoned| poisoned.into_inner()).remove(key);
        v4_profiles().lock().unwrap_or_else(|poisoned| poisoned.into_inner()).remove(distinct_key);
    }

    #[test]
    fn blackwell_uses_the_stable_candidate_set_unless_explicitly_forced() {
        assert!(!v4_sidecar_enabled_for_cc(Some(12), None));
        assert!(!v4_sidecar_enabled_for_cc(None, None));
        assert!(!v4_sidecar_enabled_for_cc(Some(12), Some("")));
        assert!(v4_sidecar_enabled_for_cc(Some(12), Some("force")));
        assert!(v4_sidecar_enabled_for_cc(Some(12), Some("1")));
        assert!(v4_sidecar_enabled_for_cc(Some(12), Some("true")));
        assert!(v4_sidecar_enabled_for_cc(Some(12), Some("yes")));
        assert!(!v4_sidecar_enabled_for_cc(Some(8), Some("0")));
        assert!(v4_sidecar_enabled_for_cc(Some(8), None));
        assert!(v4_sidecar_enabled_for_cc(Some(8), Some("")));

        assert!(v4_blackwell_reduced_candidates(Some(12), None, None));
        assert!(!v4_blackwell_reduced_candidates(Some(12), Some("force"), None));
        assert!(!v4_blackwell_reduced_candidates(Some(12), None, Some("0")));
        assert!(!v4_blackwell_reduced_candidates(Some(8), None, None));

        let production = v4_tune_policy_identity_from(None, None, None);
        assert_eq!(production, v4_tune_policy_identity_from(None, None, Some("")));
        let forced_sidecar = v4_tune_policy_identity_from(None, None, Some("force"));
        let forced_tc = v4_tune_policy_identity_from(Some("0"), None, None);
        assert_ne!(production, forced_sidecar, "developer sidecar tunes need a separate cache namespace");
        assert_ne!(production, forced_tc, "TC/NCF operator overrides need a separate cache namespace");
    }

    #[test]
    fn cache_restore_and_measurement_both_refresh_the_preselected_job_range() {
        assert!(!v4_autotune_requires_job_refresh(&V4AutotuneRun::Deferred));
        assert!(!v4_autotune_requires_job_refresh(&V4AutotuneRun::Ready));
        assert!(v4_autotune_requires_job_refresh(&V4AutotuneRun::Restored));
        assert!(v4_autotune_requires_job_refresh(&V4AutotuneRun::Measured));
        assert!(!v4_autotune_requires_job_refresh(&V4AutotuneRun::Failed("test".into())));
    }

    /// The autotune cache stores kernel-specific launch decisions, so a file written by any other
    /// miner version must be rejected wholesale. Field evidence that this matters: an RTX 3060 12GB
    /// reported "works on v0.12.1, stuck with no shares from v0.12.2", and another miner fixed the
    /// same symptom by manually wiping the autotune folder. Nobody should need to know that.
    #[test]
    fn autotune_cache_is_rejected_unless_written_by_this_exact_version() {
        let entry = serde_json::json!({ "ncf": true, "tc": true, "batch": 65536u64 });

        // Written by THIS build → usable, and the entry survives the envelope.
        let current = serde_json::json!({
            "version": V4_TUNE_CACHE_VERSION,
            "build": V4_TUNE_BUILD_ID,
            "entries": { "somekey": entry.clone() },
        });
        let entries = v4_tune_entries_if_current(&current).expect("current version must be honoured");
        assert_eq!(entries.get("somekey").unwrap()["batch"], 65536);

        // Written by a DIFFERENT version → rejected, even though the entry is well-formed.
        let stale = serde_json::json!({
            "version": "0.12.1",
            "build": "old-build",
            "entries": { "somekey": entry.clone() },
        });
        assert!(
            v4_tune_entries_if_current(&stale).is_none(),
            "a v0.12.1 cache must be invalid on {V4_TUNE_CACHE_VERSION}"
        );

        // Pre-versioning file: the old flat map with no stamp at all → rejected.
        let legacy = serde_json::json!({ "somekey": entry });
        assert!(v4_tune_entries_if_current(&legacy).is_none(), "an unversioned legacy cache must not be trusted");

        // Truncated/garbage envelopes must not be mistaken for current.
        assert!(v4_tune_entries_if_current(&serde_json::json!({})).is_none());
        assert!(v4_tune_entries_if_current(&serde_json::json!({ "version": 13 })).is_none());
        assert!(v4_tune_entries_if_current(&serde_json::json!({
            "version": V4_TUNE_CACHE_VERSION,
            "build": "different-build",
            "entries": {}
        }))
        .is_none());
    }

    /// A card may only be charged VRAM for buffers its solver actually allocates.
    ///
    /// Chase+TC allocates an offsets array (`K(256) × 4 B` = 1 KiB/nonce); chaseless and classic
    /// allocate none. Charging every card the chase price throttled cards that never pay it:
    /// reported on an 8 GB RTX 5060 Ti (Blackwell → chaseless) whose cap sat at ~26,368 with only
    /// ~257 MiB free, so `--intensity 15` (32,768) was refused as "not enough VRAM" for a buffer
    /// that would never be allocated.
    #[test]
    fn batch_cost_per_nonce_follows_the_actual_solver() {
        let offsets = crate::pom_v4::POM_V4_K as u64 * 4; // 1 KiB of offsets per nonce
        assert_eq!(v4_backend_bytes_per_nonce(true), 8 + offsets, "chase pays seed + offsets");
        assert_eq!(v4_backend_bytes_per_nonce(false), 8, "chaseless/classic pay the seed array only");

        // The reported card: ~257 MiB free, cap = a tenth of that.
        let budget = 257u64 * 1024 * 1024 / 10;
        assert!(budget / (8 + offsets) < 32_768, "at the chase price, intensity 15 is correctly refused on this card");
        assert!(budget / 8 > 1_000_000, "at the chaseless price the same card is not meaningfully limited");
    }

    #[test]
    fn every_batch_source_is_clamped_to_the_cuda_launch_domain() {
        assert_eq!(clamp_launch_batch(0), 1);
        assert_eq!(clamp_launch_batch(65_536), 65_536);
        assert_eq!(clamp_launch_batch(u64::MAX), u32::MAX as u64);
    }

    #[test]
    fn hard_vram_cap_may_fall_below_the_throughput_minimum_and_reserves_fixed_bytes() {
        let per_nonce = 1032;
        assert_eq!(batch_cap_from_budget(per_nonce * 4096, per_nonce, 0), 4096);
        assert_eq!(
            batch_cap_from_budget(per_nonce * 4096, per_nonce, per_nonce * 1024),
            3072,
            "the unallocated fixed sidecar must be removed from the launch budget"
        );
        assert_eq!(
            batch_cap_from_budget(per_nonce / 2, per_nonce, 0),
            1,
            "one nonce is the API's clean minimum; never force POM_V4_BATCH_MIN over budget"
        );
    }

    #[test]
    fn autotune_can_select_the_lower_candidate_and_prefers_larger_near_ties() {
        let batches = [16_384, 32_768, 65_536];
        assert_eq!(
            largest_batch_near_peak(&batches, &[Some(10.0), Some(9.5), Some(8.0)]),
            Some((16_384, 10.0)),
            "the old base-biased selection could never choose this measured lower winner"
        );
        assert_eq!(
            largest_batch_near_peak(&batches, &[Some(10.0), Some(9.9), Some(9.7)]),
            Some((32_768, 9.9)),
            "the largest candidate within two percent of peak should amortize host work"
        );
        assert_eq!(largest_batch_near_peak(&batches, &[None, None, None]), None);
    }

    #[test]
    fn experimental_sidecar_needs_a_material_walk_gain() {
        let established = V4Tune { ncf: true, tc: true, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: 32_768 };
        let sidecar = V4Tune { ncf: false, tc: true, sidecar: true, sidecar_lut: true, sidecar_addr: false, batch: 32_768 };
        assert_eq!(
            select_v4_walk_kind(&[established, sidecar], &[Some(10.0), Some(10.19)]),
            Some((established, 10.0)),
            "a sub-2% sidecar lead is too small to risk replacing the fleet-proven walk"
        );
        assert_eq!(
            select_v4_walk_kind(&[established, sidecar], &[Some(10.0), Some(10.21)]),
            Some((sidecar, 10.21)),
            "a measured gain beyond the 2% production threshold should be selected"
        );
        assert_eq!(select_v4_walk_kind(&[sidecar], &[Some(7.0)]), Some((sidecar, 7.0)));
        assert_eq!(select_v4_walk_kind(&[established], &[None]), None);
    }

    // The llama→raw fallback must fire on a pure layout mismatch, but NEVER on a GPU fault (OOM /
    // illegal address) — re-uploading over a poisoned context or a full card would make it worse.
    #[test]
    fn llama_layout_fallback_matches_only_the_layout_mismatch() {
        assert!(is_llama_layout_fallback(
            "PoM GPU: llama-resident layout too foreign — 9770184896 of 9770197184 bytes need a canonical upload"
        ));
        // GPU faults must fall through to the fault/OOM paths, not the raw re-upload.
        assert!(!is_llama_layout_fallback("DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")"));
        assert!(!is_llama_layout_fallback("an illegal memory access was encountered"));
        assert!(!is_llama_layout_fallback("PoM GPU: canonical GGUF tensor list unreadable"));
    }

    // Upstream aa29fd2: the drain barrier in `uninstall`.
    #[test]
    fn barrier_waits_for_the_last_walk_to_release_the_miner() {
        use std::sync::mpsc;
        use std::time::Duration;

        let miner = Arc::new("gpu0-miner");
        let held = Arc::clone(&miner);
        let (tx, rx) = mpsc::channel();
        let walker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(60));
            drop(held);
            let _ = tx.send(());
        });

        assert!(wait_for_sole_owner(&miner, Duration::from_secs(5)), "must wait, not give up");
        assert_eq!(Arc::strong_count(&miner), 1);
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        walker.join().unwrap();
    }

    #[test]
    fn barrier_gives_up_after_the_deadline_rather_than_hanging() {
        use std::time::Duration;

        let miner = Arc::new("gpu0-miner");
        let _stuck = Arc::clone(&miner);

        assert!(!wait_for_sole_owner(&miner, Duration::from_millis(50)));
    }

    #[test]
    fn remove_device_entry_hands_back_the_removed_miner() {
        let mut map: HashMap<u32, &str> = HashMap::new();
        map.insert(0, "gpu0-miner");

        assert_eq!(remove_device_entry(&mut map, 0), Some("gpu0-miner"));
        assert_eq!(remove_device_entry(&mut map, 0), None);
    }

    #[test]
    fn remove_device_entry_on_missing_device_is_a_no_op() {
        let mut map: HashMap<u32, &str> = HashMap::new();
        map.insert(1, "gpu1-miner");

        remove_device_entry(&mut map, 0);

        assert_eq!(map.len(), 1);
        assert_eq!(map.get(&1), Some(&"gpu1-miner"));
    }

    // upstream Keryx-Labs/keryx-miner@278098b (extended): only the ILLEGAL_ADDRESS class is
    // transient/recoverable. OOM and the box-wide poison class (DEINITIALIZED / Xid-79 bus drop)
    // must NOT match — they keep the pre-existing (non-reset) behavior.
    #[test]
    fn detects_transient_illegal_address_faults() {
        assert!(is_transient_gpu_runtime_fault("CUDA_ERROR_ILLEGAL_ADDRESS"));
        assert!(is_transient_gpu_runtime_fault("an illegal memory access was encountered"));
        // cudarc DriverError Display shape, as wrapped by candle_core::Error::wrap in mine()/load*():
        assert!(is_transient_gpu_runtime_fault(
            "DriverError(CUDA_ERROR_ILLEGAL_ADDRESS, \"an illegal memory access was encountered\")"
        ));
        assert!(is_transient_gpu_runtime_fault("misaligned address"));
        assert!(is_transient_gpu_runtime_fault("invalid device pointer"));
        // The one-shot injection knob's synthetic message must classify transient too:
        assert!(is_transient_gpu_runtime_fault(
            "injected transient fault (KERYX_FAULT_INJECT_GPU): CUDA_ERROR_ILLEGAL_ADDRESS, an illegal memory access was encountered"
        ));
    }

    #[test]
    fn oom_and_bus_drop_are_not_transient() {
        assert!(!is_transient_gpu_runtime_fault("out of memory"));
        assert!(!is_transient_gpu_runtime_fault("CUDA_ERROR_OUT_OF_MEMORY"));
        assert!(!is_transient_gpu_runtime_fault("DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")"));
        // Box-wide poison class (Xid-79 / fell off the bus / driver teardown): reboot-only, never reset.
        assert!(!is_transient_gpu_runtime_fault("CUDA_ERROR_DEINITIALIZED"));
        assert!(!is_transient_gpu_runtime_fault("DriverError(CUDA_ERROR_DEINITIALIZED, \"driver shutting down\")"));
        assert!(!is_transient_gpu_runtime_fault("CUDA_ERROR_LAUNCH_TIMEOUT"));
        assert!(!is_transient_gpu_runtime_fault("CUDA_ERROR_INVALID_PTX"));
        assert!(!is_transient_gpu_runtime_fault("PoM GPU: model produced 0 chunks"));
    }
}

#[cfg(test)]
impl PomGpuMiner {
    /// Test-only walk source: upload arbitrary chunk-aligned segments (no GGUF, no llama) so the
    /// v3 kernel can be checked against the host reference over a synthetic blob.
    pub(crate) fn load_test_segments(device_id: usize, segments: Vec<Vec<u8>>) -> candle_core::Result<Self> {
        let device = Device::new_cuda(device_id)?;
        let cuda = match &device {
            Device::Cuda(c) => c.clone(),
            _ => return Err(candle_core::Error::Msg("PoM GPU: not a CUDA device".into())),
        };
        let stream = cuda.cuda_stream();
        bind_device_ctx(&stream)?;
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        let mut uploads: Vec<CudaSlice<u8>> = Vec::new();
        let mut bases: Vec<u64> = Vec::new();
        let mut prefix: Vec<u64> = vec![0];
        for seg in &segments {
            let chunks = (seg.len() / CHUNK_BYTES) as u64;
            if chunks == 0 {
                continue;
            }
            let dev = stream.clone_htod(seg.as_slice()).map_err(candle_core::Error::wrap)?;
            bases.push(dev.device_ptr(&stream).0 as u64);
            uploads.push(dev);
            prefix.push(prefix.last().unwrap() + chunks);
        }
        let n_total_chunks = *prefix.last().unwrap();
        let bases_dev = stream.clone_htod(&bases).map_err(candle_core::Error::wrap)?;
        let prefix_dev = stream.clone_htod(&prefix).map_err(candle_core::Error::wrap)?;
        let _ = load_walk_func(&cuda, "pom_mine_v4_seeded")?;
        Ok(Self {
            cuda,
            stream,
            bases_dev,
            prefix_dev,
            t_count: bases.len() as u32,
            n_total_chunks,
            v4_ncf_lut: OnceLock::new(),
            v5_pad: Mutex::new(None),
            v4_snippet_folds: Mutex::new(None),
            v4_tile_addrs: Mutex::new(None),
            v5_contig_base: OnceLock::new(),
            v5_lockstep_ok: OnceLock::new(),
            v5_host_prefix: Mutex::new(None),
            _tensors: Vec::new(),
            _shared: Vec::new(),
            _uploads: uploads,
        })
    }
}

/// v4 GPU↔host byte-exact lockstep — needs a CUDA card:
/// `cargo test --release --features pom-cuda -- --ignored v4_gpu`.
/// Proves the `pom_mine_v4` kernel derives the SAME `final_state` (hence pow_value) as the host
/// `pom_v4::build_proof_v4` for a set of nonces, by bracketing the GPU's internal pow against the
/// host pow_value: the GPU must WIN at `target == host_pow` and LOSE at `target == host_pow - 1`.
#[cfg(test)]
mod v4_kernel_tests {
    use super::*;

    const PPH: [u8; 32] = [7u8; 32];
    const TS: u64 = 0x11_2233_4455;

    fn blob(n_tiles: usize) -> Vec<u8> {
        let mut b = vec![0u8; n_tiles * crate::pom_v4::POM_V4_TILE_BYTES];
        let mut h = 0xDEAD_BEEF_u64;
        for x in b.iter_mut() {
            h = crate::pom::mix64(h);
            *x = h as u8;
        }
        b
    }

    fn dec_le(mut v: [u8; 32]) -> [u8; 32] {
        for byte in v.iter_mut() {
            if *byte == 0 {
                *byte = 0xff;
            } else {
                *byte -= 1;
                break;
            }
        }
        v
    }

    fn pow_leq(a: &[u8; 32], b: &[u8; 32]) -> bool {
        for k in (0..32).rev() {
            if a[k] != b[k] {
                return a[k] < b[k];
            }
        }
        true
    }

    /// H10 one-way seed: proves the GPU seed pre-pass is BYTE-IDENTICAL to the host
    /// `pom::pom_seed_fold_v4_h10` and is wired through the walk. The host formula is separately
    /// locked to the node's golden vectors in `pom` tests. Build the proof from the host H10 seed,
    /// then require the GPU to WIN at the exact host target and LOSE one below it.
    #[test]
    #[ignore]
    fn v4_h10_seed_host_gpu_lockstep() {
        let data = blob(2048);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();
        for &nonce in &[7u64, 42, 1000, 65535] {
            // Host reference: the H10-era seed (one-way fold), then the standard v4 proof/pow.
            let seed = crate::pom::pom_block_seed_v4_era(&PPH, TS, nonce, true);
            // Sanity: the H10 seed must actually differ from the reversible one (formula changed).
            assert_ne!(
                seed,
                crate::pom::pom_block_seed_v4_era(&PPH, TS, nonce, false),
                "H10 seed equals the reversible seed — the fold did not change"
            );
            let (_v4, fs) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
            let pow = crate::pom::pom_pow_value(fs, &PPH, true);
            // GPU with h10_era=true must reproduce the SAME final_state → win at pow, lose below it.
            assert_eq!(
                miner.mine_v4(&PPH, TS, &pow, nonce, 1, true, false).unwrap(),
                Some(nonce),
                "H10: GPU seed fold != host at nonce {nonce} (win check)"
            );
            assert_eq!(
                miner.mine_v4(&PPH, TS, &dec_le(pow), nonce, 1, true, false).unwrap(),
                None,
                "H10: GPU found nonce below host pow at {nonce} (lose check)"
            );
        }
        println!("H10 host↔GPU seed lockstep OK (real PowHash formula, golden-verified)");
    }

    /// Batch-level H10 gate. The old chase optimization accidentally broadcast one thread's seed to
    /// 31 different nonces; batch=1 lockstep could not expose it. Pick a later nonce whose host pow is
    /// a new record low (therefore it is the batch's unambiguous lowest winner at that target), then
    /// require classic, chase+TC, and chaseless dispatch choices to return that same nonce.
    #[test]
    #[ignore]
    fn v4_h10_batched_seeds_match_host() {
        const BASE: u64 = 10_000;
        const BATCH: u64 = 128;
        let data = blob(2048);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();

        let mut best_pow = [0xffu8; 32];
        let mut chosen = None;
        for i in 0..BATCH {
            let nonce = BASE + i;
            let seed = crate::pom::pom_block_seed_v4_era(&PPH, TS, nonce, true);
            let (_proof, fin) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
            let pow = crate::pom::pom_pow_value(fin, &PPH, true);
            if pow_leq(&pow, &best_pow) {
                best_pow = pow;
                // Lane 0 was the only correct nonce in each broken 32-thread chase warp, so select
                // a record winner from another lane to make the regression deterministic.
                if i > 0 && i % 32 != 0 {
                    chosen = Some((nonce, pow));
                    break;
                }
            }
        }
        let (expected, target) = chosen.expect("failed to find a non-lane0 record pow in test batch");

        let device_id = 0;
        let variants = [
            ("classic", V4Tune { ncf: false, tc: false, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: BATCH }),
            ("chase+tc", V4Tune { ncf: false, tc: true, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: BATCH }),
            ("chaseless", V4Tune { ncf: true, tc: true, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: BATCH }),
        ];
        for (name, tune) in variants {
            set_v4_tune(device_id, tune);
            let got = miner.mine_v4(&PPH, TS, &target, BASE, BATCH, true, false).unwrap();
            assert_eq!(got, Some(expected), "{name}: batched H10 seeds diverged from host");
        }
        println!("batched H10 host↔GPU seeds OK; expected nonce {expected}");
    }


    /// Batch-level H10 gate. The old chase optimization accidentally broadcast one thread's seed to
    /// 31 different nonces; batch=1 lockstep could not expose it. Pick a later nonce whose host pow is
    /// a new record low (therefore it is the batch's unambiguous lowest winner at that target), then
    /// require classic, chase+TC, and chaseless dispatch choices to return that same nonce.
    #[test]
    #[ignore]
    fn v4_h14_batched_seeds_match_host() {
        // H14 (DAA >= 121,985,000): seed = pom_block_seed_h10 over a pph XORed with
        // SEED_H14_TAG. The host hands the UNCHANGED pom_seed_h10_batch kernel those tagged
        // words, so the kernel must produce exactly pom_block_seed_h14. Proven here on real
        // hardware: if it did not, the GPU would walk different tiles and never find the
        // host-predicted record nonce.
        const BASE: u64 = 10_000;
        const BATCH: u64 = 128;
        let data = blob(2048);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();

        let mut best_pow = [0xffu8; 32];
        let mut chosen = None;
        for i in 0..BATCH {
            let nonce = BASE + i;
            // the ONLY difference from the H10 test: the H14 seed
            let seed = crate::pom::pom_block_seed_h14(&PPH, TS, nonce);
            assert_ne!(seed, crate::pom::pom_block_seed_h10(&PPH, TS, nonce), "H14 seed must differ from H10");
            let (_proof, fin) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
            // pow fold is UNCHANGED by H14: raw/H3-salted pph words
            let pow = crate::pom::pom_pow_value(fin, &PPH, true);
            if pow_leq(&pow, &best_pow) {
                best_pow = pow;
                if i > 0 && i % 32 != 0 {
                    chosen = Some((nonce, pow));
                    break;
                }
            }
        }
        let (expected, target) = chosen.expect("failed to find a non-lane0 record pow in test batch");

        let device_id = 0;
        let variants = [
            ("classic", V4Tune { ncf: false, tc: false, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: BATCH }),
            ("chase+tc", V4Tune { ncf: false, tc: true, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: BATCH }),
            ("chaseless", V4Tune { ncf: true, tc: true, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: BATCH }),
        ];
        for (name, tune) in variants {
            set_v4_tune(device_id, tune);
            // h10_era=true, h14_era=true -> host must pass TAGGED seed words to the kernel
            let got = miner.mine_v4(&PPH, TS, &target, BASE, BATCH, true, true).unwrap();
            assert_eq!(got, Some(expected), "{name}: batched H14 seeds diverged from host");
        }
        println!("batched H14 host<->GPU seeds OK; expected nonce {expected}");
    }

    /// Reports (visibly, with --nocapture) which walk kernel this GPU resolves to, and proves the
    /// resolved kernel is BIT-EXACT vs the host walk. Run per card / per package to verify that an
    /// Ampere+ card really gets the tensor-core walk (modern package) and that a stub-only image
    /// (legacy/PTX) is detected and demoted instead of silently mining nothing.
    #[test]
    #[ignore]
    fn v4_walk_kind_and_exactness() {
        let data = blob(2048);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();
        let raw = miner.v4_tc_kernel_is_real();
        let kind = miner.v4_walk_kind();
        println!(
            "RAW TC-KERNEL PROBE: {}",
            if raw { "REAL (produced a result)" } else { "STUB (no output — would mine nothing)" }
        );
        println!("RESOLVED WALK KERNEL: {kind}   (image {} {})", env!("POM_WALK_IMAGE_KIND"), env!("POM_PTX_ARCH"));
        let nonce = 42u64;
        let seed = crate::pom::pom_block_seed_v4(&PPH, TS, nonce);
        let (v4, fs) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
        let re = crate::pom_v4::verify_proof_v4(seed, &v4, &index.r_t, index.n_chunks).unwrap();
        assert_eq!(re, fs);
        let pow = crate::pom::pom_pow_value(fs, &PPH, true);
        assert_eq!(
            miner.mine_v4(&PPH, TS, &pow, nonce, 1, false, false).unwrap(),
            Some(nonce),
            "[{kind}] GPU did not find the nonce at the host pow target — divergence"
        );
        assert_eq!(
            miner.mine_v4(&PPH, TS, &dec_le(pow), nonce, 1, false, false).unwrap(),
            None,
            "[{kind}] GPU found the nonce below the host pow — divergence"
        );
        println!("BIT-EXACT OK on the {kind} walk");
    }

    /// PoM v5 (H15): the GPU context-pad walk must agree BIT-FOR-BIT with the host `pom_v5` walk.
    /// Tile-aligned blob (whole tiles) so the pad lands exactly on the tile boundary. Forces the
    /// state-carrying classic walk via `mine_v4_impl(.., Some(pad))` and requires the GPU to win at
    /// the host pow target and lose one below — the same oracle as `v4_walk_kind_and_exactness`.
    /// H15 "VRAM dance" on a real GPU with a real engine (env H15_GGUF = a GGUF the engine can host,
    /// KERYX_LLAMA_SO = the ABI-3 engine): shrinking the inference context to the block-task size,
    /// filling the tier-0 pad next to it, then an inference MUST release the pad and restore the
    /// full context, and the next grind MUST refill the pad. Requires a GPU + model, hence #[ignore].
    #[test]
    #[ignore]
    fn v5_pad_vram_dance_live() {
        let gguf = std::env::var("H15_GGUF").expect("H15_GGUF=<model.gguf>");
        let t = std::time::Instant::now();
        assert!(crate::llama_engine::ensure_loaded(&gguf, 0), "engine did not load {gguf}");
        println!("engine loaded in {:.1}s", t.elapsed().as_secs_f32());
        let miner = Arc::new(PomGpuMiner::load_test_segments(0, vec![blob(64)]).unwrap());
        miners().lock().unwrap().insert(0, Arc::clone(&miner));
        let n_pad = crate::pom_v5::POM_V5_PAD_TILES_H14[0];
        let k_pad = crate::pom_v5::v5_pad_steps(64, n_pad) as u32;
        let seed = crate::pom_v5::v5_pad_seed(0, &[7u8; 32], &[9u8; 32]);
        let free0 = free_vram_mib();
        let t = std::time::Instant::now();
        crate::llama_engine::use_task_context(0);
        println!("shrink to task context: {:.2}s, free {} -> {} MiB", t.elapsed().as_secs_f32(), free0, free_vram_mib());
        let t = std::time::Instant::now();
        let pad = miner.v5_pad(&seed, n_pad, k_pad).unwrap();
        println!("pad fill ({} tiles): {:.2}s, free {} MiB", n_pad, t.elapsed().as_secs_f32(), free_vram_mib());
        assert_eq!(pad.n_pad, n_pad);
        drop(pad);
        assert!(miner.v5_pad.lock().unwrap().is_some(), "pad slot empty right after fill");
        // Inference: must release the pad and bring the full context back.
        let t = std::time::Instant::now();
        let out = crate::llama_engine::generate_on(0, "Reply with one word: ping", 8);
        println!("inference incl. context restore: {:.2}s -> {:?}, free {} MiB", t.elapsed().as_secs_f32(), out, free_vram_mib());
        assert!(out.is_some(), "inference failed after the mining context was active");
        assert!(miner.v5_pad.lock().unwrap().is_none(), "inference did not release the pad");
        // Next grind: shrink again and refill (seed unchanged -> a fresh fill, not a stale slot).
        let t = std::time::Instant::now();
        crate::llama_engine::use_task_context(0);
        let pad2 = miner.v5_pad(&seed, n_pad, k_pad).unwrap();
        println!("re-shrink + refill: {:.2}s, free {} MiB", t.elapsed().as_secs_f32(), free_vram_mib());
        assert_eq!(pad2.n_pad, n_pad);
        assert!(miner.v5_pad.lock().unwrap().is_some());
        // A different seed on the same miner must refill, never reuse (D-1).
        let seed2 = crate::pom_v5::v5_pad_seed(0, &[8u8; 32], &[9u8; 32]);
        let pad3 = miner.v5_pad(&seed2, n_pad, k_pad).unwrap();
        assert_eq!(pad3.seed, seed2, "pad slot returned a stale seed");
        // Second inference restores again (idempotent dance).
        let out2 = crate::llama_engine::generate_on(0, "Reply with one word: pong", 8);
        assert!(out2.is_some());
        assert!(miner.v5_pad.lock().unwrap().is_none());
        println!("VRAM DANCE OK");
    }

    #[test]
    #[ignore]
    fn v5_pad_walk_host_gpu_exactness() {
        // Small weight set + large pad => many pad steps (k_pad), so the pad-load, v5_state_fold and
        // v5_is_pad_step routing are exercised across most of the 256-step walk (not just one step).
        const N_TILES: usize = 64;
        const N_PAD: u64 = 200;
        let data = blob(N_TILES);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();
        let n_tiles = index.n_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        let pad_seed = crate::pom_v5::v5_pad_seed(0, &[7u8; 32], &index.r_t);
        let k_pad = crate::pom_v5::v5_pad_steps(n_tiles, N_PAD) as u32;
        let pad = miner.v5_pad(&pad_seed, N_PAD, k_pad).unwrap();
        // v5 takes the chaseless (ncf) kernel whenever the card can run it — the same probe the v4
        // dispatcher uses — else the classic walk. Print it so the fast path is evident, not inferred.
        let kind = miner.v4_walk_kind();
        println!("V5 WALK KERNEL CLASS: {}", if kind.contains("chaseless") { "chaseless (ncf, fast path)" } else { "classic (ncf not usable on this card)" });
        let nonce = 42u64;
        let seed = crate::pom::pom_block_seed_v4(&PPH, TS, nonce);
        let (v5, fs) = crate::pom_v5::build_proof_v5(0, seed, &index, &pad_seed, N_PAD).unwrap();
        let re = crate::pom_v5::verify_proof_v5(seed, &v5, &index.r_t, index.n_chunks, &pad_seed, N_PAD).unwrap();
        assert_eq!(re, fs, "host v5 build/verify disagree");
        let pow = crate::pom::pom_pow_value(fs, &PPH, true);
        assert_eq!(
            miner.mine_v4_impl(&PPH, TS, &pow, nonce, 1, false, false, Some(&*pad)).unwrap(),
            Some(nonce),
            "GPU v5 pad walk did not find the nonce at the host pow target — divergence"
        );
        assert_eq!(
            miner.mine_v4_impl(&PPH, TS, &dec_le(pow), nonce, 1, false, false, Some(&*pad)).unwrap(),
            None,
            "GPU v5 pad walk found the nonce below the host pow — divergence"
        );
        println!("PoM v5 BIT-EXACT OK (GPU pad walk == host; n_tiles={n_tiles} n_pad={N_PAD} k_pad={k_pad})");
    }

    /// H15 and H16 retain the same state transition but use different pad extents. Check
    /// every nonce against the CPU oracle at its exact target and one below, then check
    /// the unique minimum of a batch with a partial final workgroup.
    #[test]
    #[ignore]
    fn v5_h15_h16_fast_walk_exactness() {
        let saved = std::env::var("KERYX_POM_V5_FAST").ok();
        let data = blob(65);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();
        let n_tiles = index.n_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        let pad_seed = crate::pom_v5::v5_pad_seed(0, &[7u8; 32], &index.r_t);
        assert!(matches!(miner.stream.context().compute_capability(), Ok((8, 0) | (8, 6) | (12, 0))), "fast-path qualification requires sm80, sm86 or sm120 hardware");
        // H15 selects the state-carrying solver independently of the pre-H15
        // tuning default, which deliberately remains chase+TC on HBM cards.
        assert!(miner.v4_ncf_usable(n_tiles, crate::pom_v4::POM_V4_K as u32, &[0; 4], &[0; 4], TS));
        let pads = [1, 200, 1023, crate::pom_v5::POM_V5_PAD_TILES_H14[0], crate::pom_v5::POM_V5_PAD_TILES_H16[0]];
        for n_pad in pads {
            let k_pad = crate::pom_v5::v5_pad_steps(n_tiles, n_pad) as u32;
            let pad = miner.v5_pad(&pad_seed, n_pad, k_pad).unwrap();
            const BASE: u64 = 1000;
            const BATCH: u64 = 35; // includes a partial last warp group
            let mut pows = Vec::new();
            for nonce in BASE..BASE + BATCH {
                let seed = crate::pom::pom_block_seed_h14(&PPH, TS, nonce);
                let (proof, fs) = crate::pom_v5::build_proof_v5(0, seed, &index, &pad_seed, n_pad).unwrap();
                assert_eq!(crate::pom_v5::verify_proof_v5(seed, &proof, &index.r_t, index.n_chunks, &pad_seed, n_pad).unwrap(), fs);
                pows.push(crate::pom::pom_pow_value(fs, &PPH, true));
            }
            for fast in ["0", "1"] {
                std::env::set_var("KERYX_POM_V5_FAST", fast);
                for (i, pow) in pows.iter().enumerate() {
                    let nonce = BASE + i as u64;
                    assert_eq!(miner.mine_v4_impl(&PPH, TS, pow, nonce, 1, true, true, Some(&*pad)).unwrap(), Some(nonce), "exact target: fast={fast} pad={n_pad} nonce={nonce}");
                    assert_eq!(miner.mine_v4_impl(&PPH, TS, &dec_le(*pow), nonce, 1, true, true, Some(&*pad)).unwrap(), None, "below target: fast={fast} pad={n_pad} nonce={nonce}");
                }
                // Select a range whose unique best nonce is off lane zero, so a wrong
                // warp broadcast cannot accidentally satisfy this single-winner target.
                let (begin, best) = (0..BATCH as usize - 1).find_map(|begin| {
                    let best = (begin..BATCH as usize).min_by(|&a, &b| le_cmp(&pows[a], &pows[b])).unwrap();
                    ((best - begin) % 32 != 0).then_some((begin, best))
                }).expect("test vector must put the winner off lane zero");
                let expected = Some(BASE + best as u64);
                assert_eq!(miner.mine_v4_impl(&PPH, TS, &pows[best], BASE + begin as u64, BATCH - begin as u64, true, true, Some(&*pad)).unwrap(), expected);
                assert_eq!(miner.mine_v4_impl(&PPH, TS, &dec_le(pows[best]), BASE + begin as u64, BATCH - begin as u64, true, true, Some(&*pad)).unwrap(), None);
                println!("v5 exact: fast={fast} pad={n_pad} k_pad={k_pad} nonces={BATCH} winner={}", expected.unwrap());
            }
        }
        if let Some(v) = saved { std::env::set_var("KERYX_POM_V5_FAST", v); } else { std::env::remove_var("KERYX_POM_V5_FAST"); }
    }

    /// A v4 hit between identical v5 misses must not survive the transition back to v5.
    #[test]
    #[ignore = "requires a CUDA device with v5 lock-step enabled"]
    fn v5_winner_reset_after_v4_hit() {
        let data = blob(65);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();
        let pad_seed = crate::pom_v5::v5_pad_seed(0, &[7; 32], &index.r_t);
        let steps = crate::pom_v5::v5_pad_steps(65, 200) as u32;
        let pad = miner.v5_pad(&pad_seed, 200, steps).unwrap();
        let seed = crate::pom::pom_block_seed_h14(&PPH, TS, 42);
        let (_, fs) = crate::pom_v5::build_proof_v5(0, seed, &index, &pad_seed, 200).unwrap();
        let below = dec_le(crate::pom::pom_pow_value(fs, &PPH, true));
        let miss = || miner.mine_v4_impl(&PPH, TS, &below, 42, 1, true, true, Some(&pad)).unwrap();
        assert_eq!(miss(), None);
        assert!(miner.v5_lockstep_ok.get().is_some_and(|&v| v != 0));
        assert_eq!(miner.mine_v4(&PPH, TS, &[0xff; 32], 99, 1, true, true).unwrap(), Some(99));
        assert_eq!(miss(), None);
    }

    /// Exact target brackets and partial batches for all four in-place layouts.
    #[test]
    #[ignore]
    fn v5_inplace_layouts_match_cpu() {
        let data = blob(65);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data.clone()]).unwrap();
        let n_tiles = index.n_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        let pad_seed = crate::pom_v5::v5_pad_seed(0, &[7u8; 32], &index.r_t);
        assert!(matches!(miner.stream.context().compute_capability(), Ok((8, 0) | (8, 6) | (12, 0))), "fast-path qualification requires sm80, sm86 or sm120 hardware");
        // H15 selects the state-carrying solver independently of the pre-H15
        // tuning default, which deliberately remains chase+TC on HBM cards.
        assert!(miner.v4_ncf_usable(n_tiles, crate::pom_v4::POM_V4_K as u32, &[0; 4], &[0; 4], TS));
        let pads = [1, 200, 1023, crate::pom_v5::POM_V5_PAD_TILES_H14[0], crate::pom_v5::POM_V5_PAD_TILES_H16[0]];
        for n_pad in pads {
            let k_pad = crate::pom_v5::v5_pad_steps(n_tiles, n_pad) as u32;
            const BASE: u64 = 1000;
            const BATCH: u64 = 35; // includes a partial last warp group
            let mut pows = Vec::new();
            for nonce in BASE..BASE + BATCH {
                let seed = crate::pom::pom_block_seed_h14(&PPH, TS, nonce);
                let (proof, fs) = crate::pom_v5::build_proof_v5(0, seed, &index, &pad_seed, n_pad).unwrap();
                assert_eq!(crate::pom_v5::verify_proof_v5(seed, &proof, &index.r_t, index.n_chunks, &pad_seed, n_pad).unwrap(), fs);
                pows.push(crate::pom::pom_pow_value(fs, &PPH, true));
            }
            for fast in [18u64, 20, 21, 22, 34, 35, 50, 51, 52, 53, 54, 82, 83, 84, 85, 86] {
                let miner = PomGpuMiner::load_test_segments(0, vec![data.clone()]).unwrap();
                miner.v5_lockstep_ok.set(fast).unwrap();
                let pad = miner.v5_pad(&pad_seed,n_pad,k_pad).unwrap();
                if fast >= 82 {
                    // The table layouts must run over their checked table here, not as a replacement layout.
                    let wbase = miner.v5_contiguous_base().expect("test blob is contiguous");
                    assert!(miner.v5_lockstep_folds(wbase, n_tiles, &pad).is_some(), "fold table not verified: fast={fast} pad={n_pad}");
                    assert_eq!(*pad.folds_checked.lock().unwrap(), Some(true));
                }
                for (i, pow) in pows.iter().enumerate() {
                    let nonce = BASE + i as u64;
                    assert_eq!(miner.mine_v4_impl(&PPH, TS, pow, nonce, 1, true, true, Some(&*pad)).unwrap(), Some(nonce), "exact target: fast={fast} pad={n_pad} nonce={nonce}");
                    assert_eq!(miner.mine_v4_impl(&PPH, TS, &dec_le(*pow), nonce, 1, true, true, Some(&*pad)).unwrap(), None, "below target: fast={fast} pad={n_pad} nonce={nonce}");
                }
                // Select a range whose unique best nonce is off lane zero, so a wrong
                // warp broadcast cannot accidentally satisfy this single-winner target.
                let (begin, best) = (0..BATCH as usize - 1).find_map(|begin| {
                    let best = (begin..BATCH as usize).min_by(|&a, &b| le_cmp(&pows[a], &pows[b])).unwrap();
                    ((best - begin) % 32 != 0).then_some((begin, best))
                }).expect("test vector must put the winner off lane zero");
                let expected = Some(BASE + best as u64);
                assert_eq!(miner.mine_v4_impl(&PPH, TS, &pows[best], BASE + begin as u64, BATCH - begin as u64, true, true, Some(&*pad)).unwrap(), expected);
                assert_eq!(miner.mine_v4_impl(&PPH, TS, &dec_le(pows[best]), BASE + begin as u64, BATCH - begin as u64, true, true, Some(&*pad)).unwrap(), None);
                println!("v5 exact: fast={fast} pad={n_pad} k_pad={k_pad} nonces={BATCH} winner={}", expected.unwrap());
            }
        }
    }

    /// Exercise one live CUDA context across a finite staged H16 gate and a reorg.
    /// Run in its own process with KERYX_PAD_MARGIN_ACTIVATION_DAA set above H15.
    /// The pad cache must release/rebuild on size changes and reuse an unchanged pad.
    #[test]
    #[ignore]
    fn v5_h16_gate_transition_exactness() {
        let gate = crate::pom::pad_margin_activation_daa();
        assert!(gate > crate::pom::pom_v5_activation_daa() && gate < u64::MAX - 1,
            "set a finite staged KERYX_PAD_MARGIN_ACTIVATION_DAA after H15");
        let data = blob(65);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();
        let n_tiles = index.n_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        let pad_seed = crate::pom_v5::v5_pad_seed(0, &[7u8; 32], &index.r_t);
        let mut old_pad: Option<std::sync::Weak<V5Pad>> = None;
        let mut old_size = 0;
        for daa in [gate - 1, gate, gate + 1, gate - 1, gate] {
            let n_pad = crate::pom_v5::pom_v5_pad_tiles(0, daa);
            let k_pad = crate::pom_v5::v5_pad_steps(n_tiles, n_pad) as u32;
            let pad = miner.v5_pad(&pad_seed, n_pad, k_pad).unwrap();
            if let Some(old) = old_pad.take() {
                if old_size == n_pad {
                    assert!(Arc::ptr_eq(&old.upgrade().unwrap(), &pad), "unchanged pad was rebuilt");
                } else {
                    assert!(old.upgrade().is_none(), "old pad survives the fork/reorg replacement");
                }
            }
            assert_eq!(pad.n_pad, n_pad);
            for nonce in 1000..1003 {
                let seed = crate::pom::pom_block_seed_h14(&PPH, TS, nonce);
                let (proof, fs) = crate::pom_v5::build_proof_v5(0, seed, &index, &pad_seed, n_pad).unwrap();
                assert_eq!(crate::pom_v5::verify_proof_v5(seed, &proof, &index.r_t, index.n_chunks, &pad_seed, n_pad).unwrap(), fs);
                let pow = crate::pom::pom_pow_value(fs, &PPH, true);
                assert_eq!(miner.mine_v4_impl(&PPH, TS, &pow, nonce, 1, true, true, Some(&*pad)).unwrap(), Some(nonce));
                assert_eq!(miner.mine_v4_impl(&PPH, TS, &dec_le(pow), nonce, 1, true, true, Some(&*pad)).unwrap(), None);
            }
            println!("H16 transition exact: daa={daa} tiles={n_pad} pad_steps={k_pad}");
            old_size = n_pad;
            old_pad = Some(Arc::downgrade(&pad));
        }
    }

    /// Little-endian 256-bit compare, matching the kernel's `pom_le_leq` ordering.
    fn le_cmp(a: &[u8; 32], b: &[u8; 32]) -> std::cmp::Ordering {
        for i in (0..32).rev() {
            match a[i].cmp(&b[i]) {
                std::cmp::Ordering::Equal => continue,
                other => return other,
            }
        }
        std::cmp::Ordering::Equal
    }

    /// REGRESSION GUARD for the warp-once seed bug (`aee3089`, shipped in v0.12.2 … v0.12.7).
    ///
    /// "Compute the seed in lane 0 and `__shfl_sync` it across the warp" is only valid where a
    /// whole warp shares one nonce. `pom_mine_v4` is block-per-nonce and `pom_mine_v4_tc` /
    /// `pom_mine_v4_ncf` are warp-per-nonce, so those three were correct — but
    /// `pom_mine_v4_chase` assigns ONE NONCE PER THREAD, so 31 of every 32 chase threads built
    /// their offset chain from lane 0's seed, i.e. from a *different* nonce. The walk then
    /// produced a PoW no verifier can reproduce: wasted work, and any hit that did clear the
    /// target came back from the pool as BadTilePath.
    ///
    /// `v4_walk_kind_and_exactness` cannot catch this, for two independent reasons:
    ///   1. it mines a batch of exactly ONE nonce — that lone chase thread *is* lane 0, so the
    ///      broadcast is trivially correct at batch size 1; and
    ///   2. it only exercises the kernel THIS card resolves to, and every GDDR card resolves to
    ///      `chaseless`, which has no chase phase at all. Only CC 8.0/9.0 defaults to chase+tc.
    ///
    /// So: force EVERY walk kind the card can supply, in BOTH seed eras, and place the single
    /// qualifying nonce at a batch index that is deliberately NOT lane 0 of its warp. Using the
    /// batch's *minimum* PoW as the target leaves exactly one winner, so `atomicMin` cannot mask
    /// a wrong answer by returning an earlier nonce that also happened to clear a loose target.
    ///
    /// Mutates process-wide kernel-selection env vars, so run it single-threaded:
    ///   cargo test --features pom-cuda v4_all_kinds -- --ignored --nocapture --test-threads=1
    #[test]
    #[ignore]
    fn v4_all_kinds_exact_with_winner_off_lane_zero() {
        const BATCH: u64 = 64;
        let data = blob(2048);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();

        let saved = (std::env::var("KERYX_POM_V4_TC").ok(), std::env::var("KERYX_POM_V4_NCF").ok());
        let dev = miner.stream.context().ordinal() as u32;
        let mut checked = 0usize;

        for h10 in [false, true] {
            // Find a base whose unique best nonce sits off lane 0, so a lane-0 broadcast cannot
            // accidentally produce the right answer.
            let mut chosen: Option<(u64, u64, [u8; 32])> = None;
            for base in (1000u64..).step_by(BATCH as usize).take(16) {
                let pows: Vec<[u8; 32]> = (0..BATCH)
                    .map(|i| {
                        let seed = crate::pom::pom_block_seed_v4_era(&PPH, TS, base + i, h10);
                        let (_v4, fs) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
                        crate::pom::pom_pow_value(fs, &PPH, true)
                    })
                    .collect();
                let k = (0..BATCH as usize).min_by(|&a, &b| le_cmp(&pows[a], &pows[b])).unwrap();
                if k % 32 != 0 {
                    chosen = Some((base, base + k as u64, pows[k]));
                    break;
                }
            }
            let (base, want, target) = chosen.expect("no base in the sweep put the best nonce off lane 0");
            assert_ne!((want - base) % 32, 0, "winner must not be lane 0");

            // (label, KERYX_POM_V4_TC, KERYX_POM_V4_NCF)
            for (label, tc, ncf) in [("chaseless", "1", "1"), ("tensor-core", "1", "0"), ("classic", "0", "0")] {
                std::env::set_var("KERYX_POM_V4_TC", tc);
                std::env::set_var("KERYX_POM_V4_NCF", ncf);
                // The env vars alone do NOT pin the kernel. `mine_v4` takes `ncf_wanted` from the
                // cached autotune result, falling back to `v4_ncf_default()` — which is FALSE on
                // CC 8.0/9.0. On an HBM card that makes `v4_walk_kind()` report "chaseless" while
                // `mine_v4` actually dispatches chase+tc, so an unpinned test mislabels which
                // kernel it exercised (observed on a CC 8.0 card). Pin the tune to match.
                set_v4_tune(
                    dev,
                    V4Tune { ncf: ncf == "1", tc: tc == "1", sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: BATCH },
                );
                let kind = miner.v4_walk_kind();
                if kind != label {
                    // This image/card cannot supply that kernel (e.g. tc/ncf on a PTX-only
                    // legacy image); the kinds it *can* supply are still covered.
                    println!("skip {label} (h10={h10}): card resolved to {kind}");
                    continue;
                }
                let got = miner.mine_v4(&PPH, TS, &target, base, BATCH, h10, false).unwrap();
                assert_eq!(
                    got,
                    Some(want),
                    "[{kind}, h10={h10}] winner at batch index {} (lane {}) not found — the walk \
                     disagrees with the host for nonces that are not lane 0 of their warp",
                    want - base,
                    (want - base) % 32
                );
                println!("OK {kind} h10={h10}: winner {want} at lane {}", (want - base) % 32);
                checked += 1;
            }
        }

        for (k, v) in [("KERYX_POM_V4_TC", &saved.0), ("KERYX_POM_V4_NCF", &saved.1)] {
            match v {
                Some(s) => std::env::set_var(k, s),
                None => std::env::remove_var(k),
            }
        }
        set_v4_tune(
            dev,
            V4Tune { ncf: miner.v4_ncf_default(), tc: true, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: BATCH },
        );
        assert!(checked > 0, "no walk kind was exercised");
    }

    /// End-to-end gate for the experimental sidecar fatbin. It independently checks all three
    /// contracts the host wiring relies on:
    ///   * every model-owned snippet fold equals the Rust consensus helper, including tensors whose
    ///     boundaries do not align to tiles;
    ///   * old binary-search chase and sidecar chase emit identical step-major offsets, and both
    ///     equal offsets independently reconstructed on the host;
    ///   * the established TC consumer and both sidecar combinations return the same host-valid
    ///     lowest winner in both seed eras around CUDA block/warp boundary batch sizes.
    ///
    /// Run alone with the candidate image and a non-production card:
    /// `KERYX_WALK_FATBIN=/tmp/keryx-sidecar-compile.mln2qz/pom-all.fatbin \
    ///  cargo test --release --features pom-cuda v4_sidecar -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn v4_sidecar_folds_offsets_and_winners_match_host() {
        if custom_walk_fatbin().is_none() {
            println!("sidecar exactness skipped: KERYX_WALK_FATBIN is not set");
            return;
        }

        const TILES: usize = 2048;
        let data = blob(TILES);
        let index = crate::pom::index_from_ram(data.clone());
        // Awkward canonical segment boundaries exercise the LUT's lower-bound + forward-walk path.
        let total_chunks = data.len() / CHUNK_BYTES;
        let cuts = [0usize, 17, 1021, 32769, total_chunks];
        let segments: Vec<Vec<u8>> =
            cuts.windows(2).map(|w| data[w[0] * CHUNK_BYTES..w[1] * CHUNK_BYTES].to_vec()).collect();
        let miner = PomGpuMiner::load_test_segments(0, segments).unwrap();
        let dev = miner.stream.context().ordinal() as u32;
        let saved = (
            std::env::var("KERYX_POM_V4_TC").ok(),
            std::env::var("KERYX_POM_V4_NCF").ok(),
            std::env::var("KERYX_POM_V4_SIDECAR").ok(),
        );
        std::env::set_var("KERYX_POM_V4_TC", "1");
        std::env::set_var("KERYX_POM_V4_NCF", "0");
        std::env::set_var("KERYX_POM_V4_SIDECAR", "1");

        let p = crate::pom::pph_words_for_era(&PPH, true);
        let s_pre = crate::pom::pph_words_v4(&PPH);
        assert!(
            miner.v4_sidecar_usable(
                V4Backend::SidecarTensorCore,
                TILES as u64,
                crate::pom_v4::POM_V4_K as u32,
                &p,
                &s_pre,
                TS,
            ),
            "candidate image has no working sidecar-chase + established-TC path"
        );
        assert!(
            miner.v4_sidecar_usable(
                V4Backend::SidecarLutTensorCore,
                TILES as u64,
                crate::pom_v4::POM_V4_K as u32,
                &p,
                &s_pre,
                TS,
            ),
            "candidate image has no working sidecar-chase + LUT-TC path"
        );

        let folds = miner.v4_snippet_folds().unwrap();
        let gpu_folds = miner.stream.clone_dtoh(&*folds).unwrap();
        assert_eq!(gpu_folds.len(), TILES);
        for (tile, got) in gpu_folds.iter().copied().enumerate() {
            let begin = tile * crate::pom_v4::POM_V4_TILE_BYTES;
            let snippet: &[u8; crate::pom_v4::POM_V4_SNIPPET_BYTES] =
                data[begin..begin + crate::pom_v4::POM_V4_SNIPPET_BYTES].try_into().unwrap();
            assert_eq!(got, crate::pom_v4::snippet_fold(snippet), "snippet fold {tile}");
        }

        let gpu_offsets = |sidecar: bool, h10: bool, start: u64, batch: u64| -> Vec<u32> {
            let k = crate::pom_v4::POM_V4_K as u32;
            let n_tiles = TILES as u64;
            let inv_n = u64::MAX / n_tiles;
            let need = batch as usize * k as usize;
            let offsets = unsafe { miner.stream.alloc::<u32>(need) }.unwrap();
            let s = if h10 { crate::pom::pph_words(&PPH) } else { s_pre };
            let seed_host: Vec<u64> = if h10 {
                (0..batch).map(|i| crate::pom::pom_block_seed_v4_era(&PPH, TS, start + i, true)).collect()
            } else {
                vec![0]
            };
            let seeds = miner.stream.clone_htod(&seed_host).unwrap();
            let h10_flag = u32::from(h10);
            let name = if sidecar { "pom_mine_v4_chase_sidecar_seeded" } else { "pom_mine_v4_chase_seeded" };
            let chase = load_walk_func(&miner.cuda, name).unwrap();
            let mut b = chase.builder();
            if sidecar {
                b.arg(&*folds)
                    .arg(&n_tiles)
                    .arg(&inv_n)
                    .arg(&k)
                    .arg(&s[0])
                    .arg(&s[1])
                    .arg(&s[2])
                    .arg(&s[3])
                    .arg(&TS)
                    .arg(&start)
                    .arg(&batch)
                    .arg(&seeds)
                    .arg(&h10_flag)
                    .arg(&offsets);
            } else {
                b.arg(&miner.bases_dev)
                    .arg(&miner.prefix_dev)
                    .arg(&miner.t_count)
                    .arg(&n_tiles)
                    .arg(&k)
                    .arg(&s[0])
                    .arg(&s[1])
                    .arg(&s[2])
                    .arg(&s[3])
                    .arg(&TS)
                    .arg(&start)
                    .arg(&batch)
                    .arg(&seeds)
                    .arg(&h10_flag)
                    .arg(&offsets);
            }
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (((batch + 255) / 256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .unwrap();
            }
            miner.stream.synchronize().unwrap();
            miner.stream.clone_dtoh(&offsets).unwrap()
        };

        for h10 in [false, true] {
            for batch in [1u64, 31, 32, 33, 255, 256, 257] {
                let start = 50_000 + batch * 1000 + u64::from(h10);
                let old = gpu_offsets(false, h10, start, batch);
                let new = gpu_offsets(true, h10, start, batch);
                assert_eq!(new, old, "sidecar/old offset mismatch h10={h10} batch={batch}");

                let mut host = vec![0u32; batch as usize * crate::pom_v4::POM_V4_K];
                for i in 0..batch {
                    let seed = crate::pom::pom_block_seed_v4_era(&PPH, TS, start + i, h10);
                    let mut off = crate::pom_v4::v4_first_offset(seed, TILES as u64);
                    for step in 1..=crate::pom_v4::POM_V4_K {
                        host[(step - 1) * batch as usize + i as usize] = off as u32;
                        if step < crate::pom_v4::POM_V4_K {
                            let snippet = index.read_chunk_bytes(off * crate::pom_v4::POM_V4_TILE_CHUNKS);
                            off = crate::pom_v4::v4_next_offset(seed, step as u64, &snippet, TILES as u64);
                        }
                    }
                }
                assert_eq!(new, host, "sidecar/host offset mismatch h10={h10} batch={batch}");

                // A loose target normally finds a winner quickly. If this particular deterministic
                // range has none, the first nonce's exact host pow guarantees one without weakening
                // the lowest-winner assertion.
                let mut target = [0xffu8; 32];
                target[31] = 0x0f;
                let mut expected = None;
                for i in 0..batch {
                    let nonce = start + i;
                    let seed = crate::pom::pom_block_seed_v4_era(&PPH, TS, nonce, h10);
                    let (_proof, fin) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
                    let pow = crate::pom::pom_pow_value(fin, &PPH, true);
                    if pow_leq(&pow, &target) {
                        expected = Some(nonce);
                        break;
                    }
                    if batch == 1 {
                        target = pow;
                        expected = Some(nonce);
                    }
                }
                if expected.is_none() {
                    let seed = crate::pom::pom_block_seed_v4_era(&PPH, TS, start, h10);
                    let (_proof, fin) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
                    target = crate::pom::pom_pow_value(fin, &PPH, true);
                    expected = Some(start);
                }

                for backend in [
                    V4Backend::TensorCore,
                    V4Backend::SidecarTensorCore,
                    V4Backend::SidecarLutTensorCore,
                    V4Backend::SidecarAddrTensorCore,
                ] {
                    set_v4_tune(
                        dev,
                        V4Tune {
                            ncf: false,
                            tc: true,
                            sidecar: backend.uses_sidecar(),
                            sidecar_lut: backend.uses_lut(),
                            sidecar_addr: backend == V4Backend::SidecarAddrTensorCore,
                            batch,
                        },
                    );
                    // A failed probe would silently fall back to another consumer and still pass.
                    assert_eq!(installed_v4_backend_for(&miner), Some(backend), "{} not dispatched", backend.label());
                    assert_eq!(
                        miner.mine_v4(&PPH, TS, &target, start, batch, h10, false).unwrap(),
                        expected,
                        "{} winner mismatch h10={h10} batch={batch}",
                        backend.label()
                    );
                }
            }
        }

        // The address table itself: every tile that straddles a cut carries the fallback flag, every
        // other tile holds exactly bases[seg] + (chunk0 - prefix[seg]) * 32.
        {
            let addrs = miner.stream.clone_dtoh(&*miner.v4_tile_addrs().unwrap()).unwrap();
            let bases = miner.stream.clone_dtoh(&miner.bases_dev).unwrap();
            let prefix = miner.stream.clone_dtoh(&miner.prefix_dev).unwrap();
            let mut flagged = 0usize;
            for (t, &a) in addrs.iter().enumerate() {
                let c0 = (t * crate::pom_v4::POM_V4_TILE_CHUNKS as usize) as u64;
                let seg = prefix.partition_point(|&p| p <= c0) - 1;
                let whole = c0 + crate::pom_v4::POM_V4_TILE_CHUNKS - 1 < prefix[seg + 1];
                if whole {
                    assert_eq!(a, bases[seg] + (c0 - prefix[seg]) * CHUNK_BYTES as u64, "tile {t} address");
                } else {
                    assert_eq!(a, 1, "straddling tile {t} must be flagged");
                    flagged += 1;
                }
            }
            assert_eq!(flagged, 3, "cuts at chunks 17/1021/32769 straddle exactly three tiles");
        }

        miner.v4_release_snippet_folds();
        for (key, value) in
            [("KERYX_POM_V4_TC", saved.0), ("KERYX_POM_V4_NCF", saved.1), ("KERYX_POM_V4_SIDECAR", saved.2)]
        {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    /// Exercise the CROSS-BATCH CHASE PREFETCH hit path: consecutive batches of the same job, so
    /// batch N+1's offsets come from the prefetch buffer rather than an inline chase. A key/buffer
    /// mix-up here would feed the walk another range's offsets — the walk would still "run", just
    /// never find a valid winner (silent zero-share mining), so this asserts the winner IS found in
    /// the batch that contains it, and that prefetch ON and OFF agree exactly.
    #[test]
    #[ignore]
    fn v4_chase_prefetch_matches_serial() {
        let data = blob(2048);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();
        const B: u64 = 64;
        // Force the chase+TC path. On GDDR cards the default is chaseless, which never touches the
        // prefetch machinery and previously let this test pass without exercising its subject.
        set_v4_tune(0, V4Tune { ncf: false, tc: true, sidecar: false, sidecar_lut: false, sidecar_addr: false, batch: B });
        // A nonce in the FOURTH batch, so at least two prefetch hits precede it.
        let nonce = 3 * B + 17;
        let seed = crate::pom::pom_block_seed_v4(&PPH, TS, nonce);
        let (_v4, fs) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
        let pow = crate::pom::pom_pow_value(fs, &PPH, true);
        let sweep = |prefetch: &str| -> Vec<Option<u64>> {
            std::env::set_var("KERYX_POM_V4_CHASE_PREFETCH", prefetch);
            (0..6).map(|i| miner.mine_v4(&PPH, TS, &pow, i * B, B, false, false).unwrap()).collect()
        };
        let on = sweep("1");
        let off = sweep("0");
        std::env::remove_var("KERYX_POM_V4_CHASE_PREFETCH");
        // The property that matters: pipelining must not change what the GPU finds.
        assert_eq!(on, off, "prefetch ON changed the per-batch winners vs OFF");
        // Every winner must be real: inside its own batch, and confirmed by the HOST re-walk. A
        // buffer/key mix-up would hand the walk another range's offsets, and these checks catch it
        // (a wrong-offset "winner" fails the host pow check, and a shifted range fails the bounds).
        let mut confirmed = 0;
        for (i, w) in on.iter().enumerate() {
            let Some(n) = *w else { continue };
            let lo = i as u64 * B;
            assert!((lo..lo + B).contains(&n), "batch {i} returned nonce {n} outside [{lo},{})", lo + B);
            let sd = crate::pom::pom_block_seed_v4(&PPH, TS, n);
            let (_p, f) = crate::pom_v4::build_proof_v4(0, sd, &index).unwrap();
            let host_pow = crate::pom::pom_pow_value(f, &PPH, true);
            // pow values are 256-bit LITTLE-endian: compare from the most significant byte down.
            // (Rust's derived `<=` on [u8;32] would compare the LEAST significant byte first.)
            let le_leq = |a: &[u8; 32], b: &[u8; 32]| -> bool {
                for k in (0..32).rev() {
                    if a[k] != b[k] {
                        return a[k] < b[k];
                    }
                }
                true
            };
            assert!(le_leq(&host_pow, &pow), "batch {i} nonce {n}: GPU claimed a win the host re-walk rejects");
            confirmed += 1;
        }
        assert!(confirmed >= 3, "expected several confirmed winners across 6 batches, got {confirmed}");
        println!("prefetch hit-path OK: {confirmed} winners host-confirmed, ON==OFF {on:?}");
    }

    /// Throughput bench (no pool, synthetic blob): `--ignored v4_bench`. Blob size via
    /// KERYX_BENCH_TILES (default 6 GiB / 1KB tiles), duration via KERYX_BENCH_SECS (default 10).
    /// Impossible target => no winner => every batch runs to completion. Prints Mh/s.
    /// The sibling memo must not change a single byte of any Merkle path: same index, same paths,
    /// cold vs warm cache — and a built proof must still re-verify against R_T.
    #[test]
    #[ignore]
    fn merkle_path_memo_is_byte_identical() {
        let data = blob(2048);
        let index = crate::pom::index_from_ram(data.clone());
        let fresh = crate::pom::index_from_ram(data);
        let n = index.n_chunks.min(4096);
        let mut checked = 0u64;
        for off in (0..n).step_by(7) {
            // `index` warms its memo as we go; `fresh` is asked each offset exactly once, but its
            // memo also warms — so also re-ask `index` a second time (warm) for the same offset.
            let a = fresh.merkle_path(off);
            let b = index.merkle_path(off);
            let c = index.merkle_path(off); // warm hit
            assert_eq!(a, b, "memo changed the path at off {off}");
            assert_eq!(b, c, "warm memo differs from cold at off {off}");
            checked += 1;
        }
        // end-to-end: a proof built with the memo must verify against the pinned root
        let seed = crate::pom::pom_block_seed_v4(&PPH, TS, 42);
        let (v4, fs) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
        let re = crate::pom_v4::verify_proof_v4(seed, &v4, &index.r_t, index.n_chunks).unwrap();
        assert_eq!(re, fs, "proof built with the memo failed re-verification");
        println!("memo byte-identical over {checked} offsets + proof re-verifies");
    }

    /// build_proof_v4 WITH the dense (resident) tree — isolates what --resident-tree buys per share.
    #[test]
    #[ignore]
    fn v4_proof_build_bench_dense() {
        let data = blob(2048);
        let mut index = crate::pom::index_from_ram(data);
        let t = std::time::Instant::now();
        index.build_dense();
        println!("build_dense: {:.1} ms (one-time)", t.elapsed().as_secs_f64() * 1e3);
        let iters = 200u64;
        let t0 = std::time::Instant::now();
        for n in 0..iters {
            let seed = crate::pom::pom_block_seed_v4(&PPH, TS, n);
            let (_p, _fs) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("build_proof_v4 (DENSE): {:.1} us/proof ({} iters)", us, iters);
    }

    /// Break down where build_proof_v4's time actually goes: transition matmul vs tile reads
    /// vs merkle paths.
    #[test]
    #[ignore]
    fn v4_proof_parts_bench() {
        use crate::pom_v4::*;
        let tiles: usize = std::env::var("KERYX_BENCH_TILES").ok().and_then(|s| s.parse().ok()).unwrap_or(2048);
        let data = blob(tiles);
        let index = crate::pom::index_from_ram(data);
        let n_tiles = index.n_chunks / POM_V4_TILE_CHUNKS;
        let seed = crate::pom::pom_block_seed_v4(&PPH, TS, 1);
        // gather one representative tile + path
        let off = v4_first_offset(seed, n_tiles);
        let mut tile = Vec::with_capacity(POM_V4_TILE_BYTES);
        for c in 0..POM_V4_TILE_CHUNKS {
            tile.extend_from_slice(&index.read_chunk_bytes(off * POM_V4_TILE_CHUNKS + c));
        }
        let state = v4_initial_state(seed);
        let mut scratch = vec![0u8; 32 * 32];
        let n = 256u32;
        let t = std::time::Instant::now();
        for step in 1..=n {
            v4_transition_into(&mut scratch, &state, &tile, step);
        }
        println!("  transitions x256      : {:8.1} us", t.elapsed().as_secs_f64() * 1e6);
        let t = std::time::Instant::now();
        for step in 0..n as u64 {
            let o = (off + step) % n_tiles;
            let mut tl = Vec::with_capacity(POM_V4_TILE_BYTES);
            for c in 0..POM_V4_TILE_CHUNKS {
                tl.extend_from_slice(&index.read_chunk_bytes(o * POM_V4_TILE_CHUNKS + c));
            }
            std::hint::black_box(&tl);
        }
        println!("  tile reads x256       : {:8.1} us", t.elapsed().as_secs_f64() * 1e6);
        let t = std::time::Instant::now();
        for step in 0..n as u64 {
            let o = (off + step) % n_tiles;
            std::hint::black_box(index.merkle_path(o * POM_V4_TILE_CHUNKS));
        }
        println!("  merkle_path x256      : {:8.1} us", t.elapsed().as_secs_f64() * 1e6);
    }

    /// Time the CPU proof-build (per-share witness on NVIDIA sync-submit + the whole AMD path).
    #[test]
    #[ignore]
    fn v4_proof_build_bench() {
        let tiles: usize = std::env::var("KERYX_BENCH_TILES").ok().and_then(|s| s.parse().ok()).unwrap_or(2048);
        let data = blob(tiles);
        let index = crate::pom::index_from_ram(data);
        let iters = 200u64;
        let t0 = std::time::Instant::now();
        for n in 0..iters {
            let seed = crate::pom::pom_block_seed_v4(&PPH, TS, n);
            let (_p, _fs) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!("build_proof_v4: {:.1} us/proof ({} iters, {} tiles, N={} chunks)", us, iters, tiles, index.n_chunks);
        println!(
            "  sibling memo: {} entries (~{:.1} MB)",
            index.sibling_memo_len(),
            index.sibling_memo_len() as f64 * 44.0 / 1e6
        );
    }

    #[test]
    #[ignore]
    fn v4_bench() {
        // Default 1 GiB: big enough to be DRAM-bound, small enough that the whole --ignored suite
        // can run in ONE process without the allocations colliding. Raise with KERYX_BENCH_TILES
        // (6*1024*1024 = the 6 GiB tier-0-ish blob used for the headline numbers).
        let n_tiles: usize =
            std::env::var("KERYX_BENCH_TILES").ok().and_then(|s| s.parse().ok()).unwrap_or(1024 * 1024);
        let secs: u64 = std::env::var("KERYX_BENCH_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(10);
        let data = blob(n_tiles);
        println!("bench blob: {} tiles = {:.2} GiB", n_tiles, (n_tiles as f64) / (1024.0 * 1024.0));
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();
        let target = [0u8; 32]; // impossible (pow > 0 always)
        let batch: u64 = std::env::var("KERYX_POM_V4_BATCH").ok().and_then(|s| s.parse().ok()).unwrap_or(1 << 16);
        // warmup
        let _ = miner.mine_v4(&PPH, TS, &target, 0, batch, false, false).unwrap();
        let t0 = std::time::Instant::now();
        let mut nonces = 0u64;
        while t0.elapsed().as_secs() < secs {
            let _ = miner.mine_v4(&PPH, TS, &target, nonces, batch, false, false).unwrap();
            nonces += batch;
        }
        let el = t0.elapsed().as_secs_f64();
        println!("v4_bench: {} nonces in {:.2}s = {:.3} Mh/s (batch {})", nonces, el, nonces as f64 / el / 1e6, batch);
    }

    /// Production-faithful bench: the REAL mining GGUF uploaded with `load_raw` (the multi-segment
    /// layout the miner walks, not one synthetic blob), H10 seeds, and an explicit backend/batch.
    /// KERYX_BENCH_GGUF=<model.gguf> KERYX_BENCH_SECS=20 KERYX_POM_V4_BATCH=56832
    /// KERYX_BENCH_BACKEND=sidecar_lut|sidecar|tc|ncf|classic KERYX_BENCH_H14=0|1
    #[test]
    #[ignore]
    fn v4_bench_real() {
        let gguf = std::env::var("KERYX_BENCH_GGUF").expect("KERYX_BENCH_GGUF");
        let secs: f64 = std::env::var("KERYX_BENCH_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(20.0);
        let batch: u64 = std::env::var("KERYX_POM_V4_BATCH").ok().and_then(|s| s.parse().ok()).unwrap_or(56_832);
        let h14 = std::env::var("KERYX_BENCH_H14").ok().as_deref() == Some("1");
        let backend = std::env::var("KERYX_BENCH_BACKEND").unwrap_or_else(|_| "sidecar_lut".into());
        let (ncf, tc, sidecar, sidecar_lut, sidecar_addr) = match backend.as_str() {
            "ncf" => (true, true, false, false, false),
            "tc" => (false, true, false, false, false),
            "sidecar" => (false, true, true, false, false),
            "sidecar_lut" => (false, true, true, true, false),
            "sidecar_addr" => (false, true, true, true, true),
            "classic" => (false, false, false, false, false),
            other => panic!("unknown KERYX_BENCH_BACKEND {other}"),
        };
        let t_load = std::time::Instant::now();
        let miner = PomGpuMiner::load_raw(&gguf, 0).unwrap();
        let n_tiles = miner.n_total_chunks / crate::pom_v4::POM_V4_TILE_CHUNKS;
        set_v4_tune(0, V4Tune { ncf, tc, sidecar, sidecar_lut, sidecar_addr, batch });
        let target = [0u8; 32];
        let _ = miner.mine_v4(&PPH, TS, &target, 0, batch, true, h14).unwrap();
        let _ = miner.mine_v4(&PPH, TS, &target, batch, batch, true, h14).unwrap();
        println!(
            "v4_bench_real: loaded {} tiles, T={} segments in {:.1}s; running backend {:?}",
            n_tiles,
            miner.t_count,
            t_load.elapsed().as_secs_f64(),
            installed_v4_backend_for(&miner)
        );
        // A/B mode: KERYX_BENCH_IMAGES=a.cubin,b.cubin alternates the walk image every
        // KERYX_BENCH_SECS for KERYX_BENCH_ROUNDS rounds in this one process (same model upload,
        // same card temperature trend), so clock drift cannot masquerade as a kernel difference.
        if let Ok(images) = std::env::var("KERYX_BENCH_IMAGES") {
            let images: Vec<String> = images.split(',').map(|s| s.trim().to_string()).collect();
            let rounds: usize = std::env::var("KERYX_BENCH_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
            let mut totals = vec![(0u64, 0f64); images.len()];
            let mut start = 2 * batch;
            for round in 0..rounds {
                // Rotate the order every round so heat drift within a round is spread evenly.
                for k in 0..images.len() {
                    let ix = (k + round) % images.len();
                    let img = &images[ix];
                    // "be=<backend>" switches the consumer on the embedded image instead.
                    if let Some(be) = img.strip_prefix("be=") {
                        std::env::remove_var("KERYX_WALK_FATBIN");
                        let (ncf, tc, sidecar, sidecar_lut, sidecar_addr) = match be {
                            "sidecar_lut" => (false, true, true, true, false),
                            "sidecar_addr" => (false, true, true, true, true),
                            "tc" => (false, true, false, false, false),
                            "ncf" => (true, true, false, false, false),
                            other => panic!("unknown backend {other}"),
                        };
                        set_v4_tune(0, V4Tune { ncf, tc, sidecar, sidecar_lut, sidecar_addr, batch });
                    }
                    // "path[:warps:pipe]" — a custom image may declare its own TC launch geometry.
                    let mut parts = img.split(':');
                    let first = parts.next().unwrap();
                    if !first.starts_with("be=") {
                        std::env::set_var("KERYX_WALK_FATBIN", first);
                    }
                    match (parts.next(), parts.next()) {
                        (Some(w), Some(p)) => {
                            std::env::set_var("KERYX_POM_V4_TC_WARPS", w);
                            std::env::set_var("KERYX_POM_V4_TC_PIPE", p);
                        }
                        _ => {
                            std::env::remove_var("KERYX_POM_V4_TC_WARPS");
                            std::env::remove_var("KERYX_POM_V4_TC_PIPE");
                        }
                    }
                    WALK_MODULES.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap().clear();
                    let _ = miner.mine_v4(&PPH, TS, &target, start, batch, true, h14).unwrap();
                    start += batch;
                    let t0 = std::time::Instant::now();
                    let mut n = 0u64;
                    while t0.elapsed().as_secs_f64() < secs {
                        let _ = miner.mine_v4(&PPH, TS, &target, start, batch, true, h14).unwrap();
                        start += batch;
                        n += batch;
                    }
                    let el = t0.elapsed().as_secs_f64();
                    totals[ix].0 += n;
                    totals[ix].1 += el;
                    println!("ab round {round} {img}: {:.4} Mh/s", n as f64 / el / 1e6);
                }
            }
            let base = totals[0].0 as f64 / totals[0].1;
            for (ix, img) in images.iter().enumerate() {
                let r = totals[ix].0 as f64 / totals[ix].1;
                println!("ab total {img}: {:.4} Mh/s ({:+.2}% vs first)", r / 1e6, (r / base - 1.0) * 100.0);
            }
            return;
        }
        let mut nonces = 0u64;
        let mut samples = Vec::new();
        let t0 = std::time::Instant::now();
        let mut tw = std::time::Instant::now();
        let mut wn = 0u64;
        while t0.elapsed().as_secs_f64() < secs {
            let _ = miner.mine_v4(&PPH, TS, &target, 2 * batch + nonces, batch, true, h14).unwrap();
            nonces += batch;
            wn += batch;
            if tw.elapsed().as_secs_f64() >= 2.0 {
                samples.push(wn as f64 / tw.elapsed().as_secs_f64() / 1e6);
                tw = std::time::Instant::now();
                wn = 0;
            }
        }
        let el = t0.elapsed().as_secs_f64();
        println!(
            "v4_bench_real: backend={} batch={} h14={} {:.3} Mh/s over {:.1}s; 2s windows {:?}",
            backend,
            batch,
            h14,
            nonces as f64 / el / 1e6,
            el,
            samples.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore]
    fn v4_gpu_matches_host_pow() {
        let data = blob(2048);
        let index = crate::pom::index_from_ram(data.clone());
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).unwrap();
        // Cover BOTH kernels: the tensor-core solver (default on sm_80+; on older cards this
        // pass silently uses the classic kernel too) and the classic dp4a kernel (forced).
        for force_classic in [false, true] {
            if force_classic {
                std::env::set_var("KERYX_POM_V4_TC", "0");
            } else {
                std::env::remove_var("KERYX_POM_V4_TC");
            }
            let tag = if force_classic { "classic" } else { "auto/tc" };
            for &nonce in &[1u64, 7, 42, 1000, 65_535, 1_000_003] {
                let seed = crate::pom::pom_block_seed_v4(&PPH, TS, nonce);
                let (v4, fs) = crate::pom_v4::build_proof_v4(0, seed, &index).unwrap();
                // Host self-consistency: the witness re-verifies to the same final_state.
                let re = crate::pom_v4::verify_proof_v4(seed, &v4, &index.r_t, index.n_chunks).unwrap();
                assert_eq!(re, fs, "host verify_proof_v4 != build_proof_v4 final_state (nonce {nonce})");
                let pow = crate::pom::pom_pow_value(fs, &PPH, true);
                // GPU wins at target == host pow_value ...
                assert_eq!(
                    miner.mine_v4(&PPH, TS, &pow, nonce, 1, false, false).unwrap(),
                    Some(nonce),
                    "[{tag}] GPU did NOT find nonce {nonce} at host pow target — GPU pow > host pow (divergence)"
                );
                // ... and LOSES one below it -> GPU pow == host pow exactly (byte-exact final_state).
                assert_eq!(
                    miner.mine_v4(&PPH, TS, &dec_le(pow), nonce, 1, false, false).unwrap(),
                    None,
                    "[{tag}] GPU found nonce {nonce} below host pow — GPU pow < host pow (divergence)"
                );
            }
        }
        std::env::remove_var("KERYX_POM_V4_TC");
    }
}

#[cfg(test)]
mod intensity_tests {
    use super::*;

    #[test]
    fn intensity_maps_to_a_power_of_two_batch_and_clamps() {
        // The mapping users know from cgminer/sgminer: batch = 2^intensity.
        assert_eq!(1u64 << 18, 262_144);
        assert_eq!(1u64 << 16, 65_536);
        // Out-of-range values clamp instead of producing an unlaunchable or window-busting batch.
        assert_eq!(INTENSITY_MAX.clamp(INTENSITY_MIN, INTENSITY_MAX), INTENSITY_MAX);
        assert_eq!(99u32.clamp(INTENSITY_MIN, INTENSITY_MAX), INTENSITY_MAX);
        assert_eq!(0u32.clamp(INTENSITY_MIN, INTENSITY_MAX), INTENSITY_MIN);
    }

    #[test]
    fn the_starting_batch_is_the_top_of_the_sweep() {
        // A card starts at the high end and the autotune may walk it down — the measured fleet curve
        // says everything above ~46 SMs wants more than 384 nonces/SM.
        for sm in [46u64, 66, 84, 170] {
            assert_eq!(v4_starting_batch(sm), v4_batch_for_sm_count(sm) * 2);
        }
        // The floor still applies to tiny/unknown cards.
        assert!(v4_starting_batch(1) >= POM_V4_BATCH_MIN);
    }
}

#[cfg(test)]
mod era_swap_decision_tests {
    use super::{era_model_for, era_model_for_device, set_device_tier};
    use crate::models::{Tier, GEMMA_4_12B_ABLITERATED, GLM_4_9B_0414, KIMI_LINEAR_48B, QWEN3_5_9B_ABLITERATED, QWEN3_6_27B, QWEN3_8_27B};

    /// The per-card hot-swap decision. At the H14 gate only tier 3 changes, exactly at the gate, in
    /// both directions (an early post-gate staging swaps back for pre-gate blocks). At the H18 gate
    /// every tier changes to its H18 model, again in both directions. Unknown models never swap.
    #[test]
    fn era_model_for_follows_the_lineup_of_the_block() {
        let gate = crate::pom::private_inference_activation_daa();
        let h18 = crate::pom::h18_activation_daa();
        let name = |m: &[u8; 32], daa| era_model_for(m, daa).map(|s| s.name);
        assert_eq!(name(&QWEN3_6_27B.model_id, gate - 1), None);
        assert_eq!(name(&QWEN3_6_27B.model_id, gate), Some("qwen3.8-27b"));
        assert_eq!(name(&QWEN3_6_27B.model_id, h18 - 1), Some("qwen3.8-27b"));
        assert_eq!(name(&QWEN3_8_27B.model_id, gate), None);
        assert_eq!(name(&QWEN3_8_27B.model_id, gate - 1), Some("qwen3.6-27b"));
        for spec in [&QWEN3_5_9B_ABLITERATED, &GLM_4_9B_0414, &GEMMA_4_12B_ABLITERATED, &KIMI_LINEAR_48B] {
            for daa in [0, gate - 1, gate, h18 - 1] {
                assert_eq!(name(&spec.model_id, daa), None, "{} must not swap before H18", spec.name);
            }
        }
        // H18: tier for tier, old model -> lineup model at the gate, and back for a pre-gate block.
        let old = [&QWEN3_5_9B_ABLITERATED, &GLM_4_9B_0414, &GEMMA_4_12B_ABLITERATED, &QWEN3_8_27B, &KIMI_LINEAR_48B];
        for (tier, spec) in old.iter().enumerate() {
            let next = crate::models::H18_LINEUP[tier];
            for daa in [h18, h18 + 1, crate::pom::h19_activation_daa() - 1] {
                assert_eq!(name(&spec.model_id, daa), Some(next.name), "tier {tier} must swap at H18");
                assert_eq!(name(&next.model_id, daa), None, "tier {tier} H18 model stays until H19");
            }
            assert_eq!(name(&next.model_id, h18 - 1), Some(spec.name), "tier {tier} swaps back before the gate");
        }
        assert_eq!(name(&[0u8; 32], gate), None);
        assert_eq!(name(&[0u8; 32], h18), None);
    }

    /// H19: every hardware class moves to its `H19_LINEUP` model at the gate (and back for a
    /// pre-gate block); the models both lineups share stay. The 48 GB class leaves the tier-4
    /// model for its own tier 5, which only the device's recorded hardware tier can tell.
    #[test]
    fn era_model_for_follows_the_h19_lineup() {
        use crate::models::{H18_LINEUP, H19_LINEUP};
        let h19 = crate::pom::h19_activation_daa();
        let name = |m: &[u8; 32], daa| era_model_for(m, daa).map(|s| s.name);
        // hardware class -> (H18 model, H19 model)
        for (class, h18_tier, h19_tier) in [(0usize, 0usize, 0usize), (1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (6, 5, 6), (7, 6, 7), (8, 7, 8)] {
            let (old, new) = (H18_LINEUP[h18_tier], H19_LINEUP[h19_tier]);
            if old.model_id == new.model_id {
                for daa in [h19 - 1, h19, u64::MAX] {
                    assert_eq!(name(&old.model_id, daa), None, "class {class}: {} stays", old.name);
                }
                continue;
            }
            for daa in [h19, h19 + 1, u64::MAX] {
                assert_eq!(name(&old.model_id, daa), Some(new.name), "class {class} must swap at H19");
                assert_eq!(name(&new.model_id, daa), None, "class {class} H19 model stays after the gate");
            }
            assert_eq!(name(&old.model_id, h19 - 1), None);
            assert_eq!(name(&new.model_id, h19 - 1), Some(old.name), "class {class} swaps back before the gate");
        }
        // The 48 GB class: by the model alone it would follow `VeryHigh`; its recorded tier decides.
        let turbo = H18_LINEUP[4].model_id;
        let (ultra_dev, vh_dev, demoted_dev) = (9_101u32, 9_102u32, 9_103u32);
        set_device_tier(ultra_dev, Tier::Ultra);
        set_device_tier(vh_dev, Tier::VeryHigh);
        let dev = |d, m: &[u8; 32], daa| era_model_for_device(d, m, daa).map(|s| s.name);
        assert_eq!(dev(ultra_dev, &turbo, h19 - 1), None);
        assert_eq!(dev(ultra_dev, &turbo, h19), Some("qwen4-35b-a3b"));
        assert_eq!(dev(ultra_dev, &H19_LINEUP[5].model_id, h19), None);
        assert_eq!(dev(ultra_dev, &H19_LINEUP[5].model_id, h19 - 1), Some("qwen3.8-27b-turbo"));
        assert_eq!(dev(vh_dev, &turbo, h19), Some("inkling-2-mini-q6k"));
        assert_eq!(dev(9_199, &turbo, h19), Some("inkling-2-mini-q6k"), "no recorded tier: the model's class");
        // A card demoted to a smaller model follows that model's class, not its recorded one.
        set_device_tier(demoted_dev, Tier::Ultra);
        assert_eq!(dev(demoted_dev, &H18_LINEUP[2].model_id, h19), Some("gemma-4-26b-a4b-iq3m"));
        super::device_tiers().lock().unwrap().retain(|d, _| ![ultra_dev, vh_dev, demoted_dev].contains(d));
    }
}

#[cfg(test)]
mod oom_withdrawal_tests {
    use super::*;

    /// One card's walk OOM must not withdraw a model another active card still mines.
    #[test]
    fn walk_oom_withdrawal_is_scoped_to_inactive_models() {
        let model = [0x5au8; 32];
        let other_model = [0xa5u8; 32];
        let (oom_card, healthy_card) = (9_001u32, 9_002u32);
        set_device_model(oom_card, model, String::new());
        set_device_model(healthy_card, model, String::new());
        // Only the failing card is active: withdrawing is still correct.
        installing_devices().lock().unwrap().insert(oom_card, std::thread::current().id());
        assert!(!model_active_on_other_device(oom_card, &model));
        // A second card building the same model keeps it announced.
        installing_devices().lock().unwrap().insert(healthy_card, std::thread::current().id());
        assert!(model_active_on_other_device(oom_card, &model));
        // ...but not a different model.
        assert!(!model_active_on_other_device(oom_card, &other_model));
        // After the failing card is demoted, the healthy card's own OOM would withdraw it.
        set_device_model(oom_card, other_model, String::new());
        assert!(!model_active_on_other_device(healthy_card, &model));
        installing_devices().lock().unwrap().retain(|d, _| *d != oom_card && *d != healthy_card);
        device_models().lock().unwrap().retain(|d, _| *d != oom_card && *d != healthy_card);
    }

    /// GPU BLAKE3 byte-gate exactness on exact-multiple, odd, and multi-segment chunk layouts,
    /// plus 1-bit flip detection. Run with:
    /// `cargo test --release --features pom-cuda --lib -- --ignored v5_gpu_b3_byte_gate_exact_and_catches_flip`
    #[test]
    #[ignore]
    fn v5_gpu_b3_byte_gate_exact_and_catches_flip() {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        let device = Device::new_cuda(0).expect("CUDA GPU required");
        let cuda = match device {
            Device::Cuda(c) => c,
            _ => unreachable!(),
        };
        let stream = cuda.cuda_stream();
        bind_device_ctx(&stream).unwrap();
        let verify_fn = load_walk_func(&cuda, "pom_verify_level12_b3").expect("pom_verify_level12_b3");

        for &n_chunks in &[5000u64, 8192u64, 8193u64, 12295u64] {
            let mut data = vec![0u8; (n_chunks * 32) as usize];
            let mut st = 0x1234_5678_9abc_def0u64 ^ n_chunks;
            for b in data.chunks_exact_mut(8) {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b.copy_from_slice(&st.to_le_bytes());
            }
            let idx = crate::pom::index_from_ram(data.clone());
            // Split across 3 separate device allocations to exercise multi-tensor prefix traversal.
            let c1 = (n_chunks / 3) as usize;
            let c2 = (n_chunks / 3) as usize;
            let d0 = stream.clone_htod(&data[..c1 * 32]).unwrap();
            let d1 = stream.clone_htod(&data[c1 * 32..(c1 + c2) * 32]).unwrap();
            let d2 = stream.clone_htod(&data[(c1 + c2) * 32..]).unwrap();
            let bases = vec![
                d0.device_ptr(&stream).0 as u64,
                d1.device_ptr(&stream).0 as u64,
                d2.device_ptr(&stream).0 as u64,
            ];
            let prefix = vec![0u64, c1 as u64, (c1 + c2) as u64, n_chunks];
            let bases_dev = stream.clone_htod(&bases).unwrap();
            let prefix_dev = stream.clone_htod(&prefix).unwrap();
            let t_count = 3u32;
            let n_groups = n_chunks.div_ceil(4096);
            let out_dev = unsafe { stream.alloc::<u32>((n_groups * 8) as usize) }.unwrap();
            let mut b = verify_fn.builder();
            b.arg(&bases_dev).arg(&prefix_dev).arg(&t_count).arg(&n_chunks).arg(&out_dev);
            unsafe {
                b.launch(LaunchConfig { grid_dim: (n_groups as u32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 })
            }
            .unwrap();
            let words = stream.clone_dtoh(&out_dev).unwrap();
            let level12: Vec<[u8; 32]> = words
                .chunks_exact(8)
                .map(|w| {
                    let mut h = [0u8; 32];
                    for (k, &v) in w.iter().enumerate() {
                        h[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    h
                })
                .collect();
            let height = idx.total_levels.saturating_sub(1);
            let gpu_r_t = crate::pom::fold_levels(&level12, height.saturating_sub(12));
            assert_eq!(gpu_r_t, idx.r_t, "GPU BLAKE3 byte-gate root mismatch for n_chunks={n_chunks}");

            // Flip 1 bit in the final chunk and verify detection.
            let mut bad_tail = data[(c1 + c2) * 32..].to_vec();
            *bad_tail.last_mut().unwrap() ^= 0x01;
            let d2_bad = stream.clone_htod(&bad_tail).unwrap();
            let bases_bad = vec![bases[0], bases[1], d2_bad.device_ptr(&stream).0 as u64];
            let bases_bad_dev = stream.clone_htod(&bases_bad).unwrap();
            let mut b2 = verify_fn.builder();
            b2.arg(&bases_bad_dev).arg(&prefix_dev).arg(&t_count).arg(&n_chunks).arg(&out_dev);
            unsafe {
                b2.launch(LaunchConfig { grid_dim: (n_groups as u32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 })
            }
            .unwrap();
            let words_bad = stream.clone_dtoh(&out_dev).unwrap();
            let level12_bad: Vec<[u8; 32]> = words_bad
                .chunks_exact(8)
                .map(|w| {
                    let mut h = [0u8; 32];
                    for (k, &v) in w.iter().enumerate() {
                        h[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    h
                })
                .collect();
            let gpu_bad_r_t = crate::pom::fold_levels(&level12_bad, height.saturating_sub(12));
            assert_ne!(gpu_bad_r_t, idx.r_t, "GPU BLAKE3 byte-gate missed 1-bit flip for n_chunks={n_chunks}");
        }
    }

    /// Host-RAM PCIe prefix kernels (`66` = 2x2-host, `67` = 3x4-host) match the established
    /// fast v5 kernel under heavy host-prefix hit rate (50% of tiles in host RAM, exercising
    /// both single-hit and multi-hit-per-warp paths).
    #[test]
    #[ignore]
    fn v5_host_prefix_layouts_match_ref() {
        let n_tiles = 256usize;
        let mut data = vec![0u8; n_tiles * crate::pom_v4::POM_V4_TILE_BYTES];
        let mut st = 0xfeed_face_cafe_babeu64;
        for b in data.chunks_exact_mut(8) {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            b.copy_from_slice(&st.to_le_bytes());
        }
        let miner = PomGpuMiner::load_test_segments(0, vec![data]).expect("CUDA GPU required");
        let wbase = miner.v5_contiguous_base().expect("contiguous test blob");
        let pad_seed = [0x42u8; 32];
        let n_pad = 64u64;
        let k_pad = crate::pom_v5::v5_pad_steps(n_tiles as u64, n_pad) as u32;
        let pad = miner.v5_pad(&pad_seed, n_pad, k_pad).unwrap();
        let (hp, _gbs) = V5HostPrefix::allocate_and_copy(&miner.stream, wbase, (n_tiles / 2) as u32)
            .expect("pinned host prefix");
        *miner.v5_host_prefix.lock().unwrap() = Some(hp);
        let pph = [0x33u8; 32];
        let p = crate::pom::pph_words_for_era(&pph, true);
        let s = crate::pom::pph_words(&pph);
        for variant in [66u64, 67u64] {
            assert!(
                miner.v5_lockstep_selfcheck(wbase, n_tiles as u64, &pad, &p, &s, 1_700_000_000, variant),
                "host-prefix variant {variant} failed 6-round exactness selfcheck"
            );
        }
    }
}
