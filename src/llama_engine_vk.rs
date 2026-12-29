//! In-process llama.cpp engine, AMD/Vulkan flavor (dynamically loaded sidecar) — zero-dup:
//! Each selected AMD GPU owns its model, tracing context and outstanding walks.
//! Inference drains only that card; peers keep mining. The same resident model
//! supplies canonical PoM bytes, verified against the CPU possession index before
//! mining. RDNA1 requires the descriptor-memory sidecar capability: the old BDA
//! gather must never be dispatched there. Production cards with failed inference
//! or byte gates stay paused instead of falling back to mining-only OpenCL v4.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Mutex, OnceLock};

use libloading::Library;

#[path = "llama_engine_vk_trace.rs"]
pub mod tracing;

#[path = "llama_engine_vk_pom_v5.rs"]
mod pom_v5;
pub use pom_v5::mine as pom_mine_v5;

type AbiFn = unsafe extern "C" fn() -> c_int;
type LoadFn = unsafe extern "C" fn(*const c_char, c_int, c_int) -> *mut c_void;
type Load2Fn = unsafe extern "C" fn(*const c_char, c_int, *const c_int, c_int, c_int) -> *mut c_void;
type NCtxFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type SysPromptFn = unsafe extern "C" fn(*const c_char);
type CtxInfoFn = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FreeFn = unsafe extern "C" fn(*mut c_void);
type GenFn = unsafe extern "C" fn(*mut c_void, *const c_char, c_int, *mut c_char, c_int) -> c_int;
type ReadyFn = unsafe extern "C" fn(*mut c_void) -> bool;
type U64Fn = unsafe extern "C" fn(*mut c_void) -> u64;
type FetchFn = unsafe extern "C" fn(*mut c_void, u64, *mut u8) -> bool;
type MineFn = unsafe extern "C" fn(*mut c_void, *const u64, *const u64, *const u64, u64, u64, u32, u32, u32) -> i64;
type PciFn = unsafe extern "C" fn(*mut c_void, *mut u32, *mut u32, *mut u32, *mut u32) -> bool;
type PickFn = unsafe extern "C" fn() -> c_int;
type PickAbiFn = unsafe extern "C" fn() -> c_int;
type DevicePciFn = unsafe extern "C" fn(c_int, *mut u32, *mut u32, *mut u32, *mut u32) -> bool;

unsafe fn install_native_log_bridge(lib: &'static Library) -> bool {
    let get = sym::<crate::native_llama_log::LogGet>(lib, "keryx_llama_log_get_v1")
        .or_else(|| sym::<crate::native_llama_log::LogGet>(lib, "llama_log_get"));
    let set = sym::<crate::native_llama_log::LogSet>(lib, "keryx_llama_log_set_v1")
        .or_else(|| sym::<crate::native_llama_log::LogSet>(lib, "llama_log_set"));
    let (Some(get), Some(set)) = (get, set) else {
        return false;
    };
    crate::native_llama_log::install(get, set)
}

const ABI: c_int = 2;
const VK_ABI: c_int = 6; // 5->6: keryx_llama_pom_mine is the PoM v4 walk (tiles, h10 era flag)

/// Walk dispatches in flight outside the engine mutex (see `pom_mine_v4`): `unload` must not free
/// the model while one is running.
// The pinned ggml backend initializes its instance/device registry without an internal lock.
// Independent mining workers may now create devices alongside the inference loader. Serialize
// setup and enumeration only; established devices still dispatch independently.
static NATIVE_SETUP: Mutex<()> = Mutex::new(());

struct Engine {
    model: *mut c_void,
    free: FreeFn,
    generate: GenFn,
    pom_ready: ReadyFn,
    pom_n_chunks: U64Fn,
    pom_supl_bytes: U64Fn,
    pom_fetch: FetchFn,
    pom_mine: MineFn,
    pom_pci: PciFn,
    walk_dot: Option<ReadyFn>,
    walk_cm: Option<ReadyFn>,
    descriptor_memory: Option<ReadyFn>,
    batch_max: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    gpu: usize,
    gguf: String,
    /// Context the model was loaded with, and whether the library has the prompt guard — see
    /// `llama_engine::unguarded_prompt_cap` (same llama.cpp b10015 batch assert).
    n_ctx: c_int,
    prompt_guard: bool,
    trace: Option<tracing::State>,
    v5: Option<pom_v5::Api>,
}
// The wrapper serializes generation + walk dispatches internally (gen_lock / walk_lock).
unsafe impl Send for Engine {}

/// A model and its outstanding walks belong to one selected OpenCL worker.
/// Slots live for the process, like the native library; unloading one card must
/// never wait for, free, or invalidate another card's model.
#[derive(Default)]
struct EngineSlot {
    engine: Mutex<Option<Engine>>,
    walk_inflight: std::sync::atomic::AtomicUsize,
    evicted: std::sync::atomic::AtomicBool,
    suspect: std::sync::atomic::AtomicBool,
}

thread_local! {
    static CURRENT_GPU: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn slot_for(gpu: usize) -> &'static EngineSlot {
    static SLOTS: OnceLock<Mutex<std::collections::HashMap<usize, &'static EngineSlot>>> = OnceLock::new();
    let mut slots = SLOTS.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
        .lock().unwrap_or_else(|p| p.into_inner());
    *slots.entry(gpu).or_insert_with(|| Box::leak(Box::new(EngineSlot::default())))
}

fn slot() -> &'static EngineSlot { slot_for(current_gpu()) }
fn engine() -> &'static Mutex<Option<Engine>> { &slot().engine }
pub(crate) fn current_gpu() -> usize { CURRENT_GPU.with(|g| g.get()) }

/// Thread-bound, nestable selection for the legacy no-ordinal helper API. Every
/// inference transaction and mining dispatch holds this scope, including replay.
pub(crate) struct GpuSelection(usize, std::marker::PhantomData<std::rc::Rc<()>>);
pub(crate) fn select_gpu(gpu: usize) -> GpuSelection {
    GpuSelection(CURRENT_GPU.with(|g| g.replace(gpu)), std::marker::PhantomData)
}
impl Drop for GpuSelection {
    fn drop(&mut self) { CURRENT_GPU.with(|g| g.set(self.0)); }
}

/// A failed model load must not leave the mining worker selected during Vulkan preflight idle.
/// Success disarms the guard; unload later releases the active in-process ownership explicitly.
struct InprocessDedicationAttempt {
    armed: bool,
}

impl Drop for InprocessDedicationAttempt {
    fn drop(&mut self) {
        if self.armed {
            crate::pom_opencl::release_inprocess_vulkan_dedication();
        }
    }
}

/// Same SIGILL gate as llama_engine::cpu_has_baked_simd — the Vulkan sidecar is built with
/// the same GGML_NATIVE=OFF flags that bake in AVX/AVX2/FMA/F16C/BMI2 with no runtime dispatch.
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

/// `KERYX_LLAMA_VK_SO=<path>` wins; otherwise use the platform-native Vulkan sidecar next to our
/// executable. CPUs without the baked-in SIMD set get the `-noavx` build if present, else no
/// engine (graceful fallback) rather than a SIGILL inside the AVX build.
fn so_path() -> Option<std::path::PathBuf> {
    let simd_ok = cpu_has_baked_simd();
    if let Ok(p) = std::env::var("KERYX_LLAMA_VK_SO") {
        let pb = std::path::PathBuf::from(p);
        if pb.exists() {
            if !simd_ok && !pb.to_string_lossy().contains("noavx") {
                log::warn!(
                    "llama-vk engine: this CPU lacks AVX2/FMA/F16C — if KERYX_LLAMA_VK_SO is an AVX build the process will crash with SIGILL. Honoring the explicit override anyway."
                );
            }
            return Some(pb);
        }
        log::warn!("llama-vk engine: KERYX_LLAMA_VK_SO points at a missing file — ignoring.");
    }
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let want_noavx = !simd_ok || std::env::var("KERYX_LLAMA_FORCE_NOAVX").map_or(false, |v| v == "1");
    if want_noavx {
        #[cfg(target_os = "windows")]
        let p = dir.join("keryx-llama-vk-noavx.dll");
        #[cfg(not(target_os = "windows"))]
        let p = dir.join("libkeryx-llama-vk-noavx.so");
        if p.exists() {
            log::info!("llama-vk engine: using baseline (no-AVX) build {}.", p.display());
            return Some(p);
        }
        log::warn!(
            "llama-vk engine: this CPU lacks the AVX2/FMA/F16C/BMI2 set baked into the standard sidecar and no baseline sidecar exists at {} — NOT loading it (would SIGILL). Remaining GPU routes will be tried.",
            p.display()
        );
        return None;
    }
    #[cfg(target_os = "windows")]
    let p = dir.join("keryx-llama-vk.dll");
    #[cfg(not(target_os = "windows"))]
    let p = dir.join("libkeryx-llama-vk.so");
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

unsafe fn sym<T: Copy>(lib: &'static Library, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    lib.get::<T>(c.as_bytes_with_nul()).ok().map(|symbol| *symbol)
}

/// Open the Vulkan sidecar once and retain it for the process lifetime. `libloading` maps this to
/// dlopen on Unix and LoadLibrary on Windows. Besides keeping every copied FFI pointer valid, the
/// process-lifetime handle protects the downstream callback retained by the native log bridge.
/// Failed loads are deliberately not cached: a sidecar copied into place later can still recover.
fn sidecar_lib(so: &std::path::Path) -> Option<&'static Library> {
    static LIB: OnceLock<Library> = OnceLock::new();
    if let Some(lib) = LIB.get() {
        return Some(lib);
    }
    let loaded = match unsafe { Library::new(so) } {
        Ok(lib) => lib,
        Err(error) => {
            log::warn!(
                "llama-vk engine: failed to load {}: {} — will retry when inference is requested.",
                so.display(),
                error
            );
            return None;
        }
    };
    if LIB.set(loaded).is_ok() {
        log::info!("llama-vk engine: loaded {} (in-process Vulkan engine).", so.display());
    }
    LIB.get()
}

// ── Discrete-GPU selection (issue #18) ──────────────────────────────────────────────────────
// The model must NOT land on an integrated GPU (UMA system RAM → the miner exits/restart-loops).
// A device index is only meaningful WITHIN the Vulkan instance that produced it: ggml enumerates
// + filters devices in its own instance, and any index from a SEPARATE enumeration (a private
// libvulkan instance, or a GGML_VK_VISIBLE_DEVICES value derived from one) can map to a different
// device on an iGPU rig — silently loading onto the iGPU or tripping a GGML_ASSERT. So the
// discrete GPU is chosen INSIDE the engine .so, against ggml's OWN device list (see
// keryx_vk_pick_discrete_device); Rust only asks the .so for the answer.

/// The discrete-GPU `main_gpu` index in GGML's own device list, via the bundled engine .so.
/// Valid for any ggml in this process tree — the in-process engine AND the bundled llama-server
/// subprocess share the same ggml build. With a published worker PCI allowlist, `None` is a
/// fail-closed result (no match or an old, untrusted picker); without one, it retains the legacy
/// meaning of no sidecar/no discrete GPU.
pub fn auto_device_allowlist_active() -> bool {
    std::env::var_os(crate::pom_opencl::LLAMA_VK_AUTO_PCI_ALLOWLIST_ENV).is_some()
}

pub fn pick_discrete_ggml_device() -> Option<i32> {
    let so = so_path()?;
    let _setup = NATIVE_SETUP.lock().ok()?;
    unsafe {
        let lib = sidecar_lib(&so)?;
        if !install_native_log_bridge(lib) && crate::tui_active() {
            return None;
        }
        (|| -> Option<i32> {
            let pick: PickFn = sym(lib, "keryx_vk_pick_discrete_device")?;
            if auto_device_allowlist_active() {
                // A pre-allowlist sidecar still exports the old picker but considers every Vulkan
                // device. Trust it only when the optional capability symbol proves it applies the
                // selected-worker PCI filter; otherwise auto-placement must fail closed.
                let picker_abi: PickAbiFn = sym(lib, "keryx_vk_picker_abi")?;
                if picker_abi() < 1 {
                    return None;
                }
            }
            let d = pick();
            if d >= 0 {
                return Some(d);
            }
            // The strict allowlist pick found nothing. Distinguish two causes:
            //   * PCI IS readable but no Vulkan device matched a mining GPU → a genuine wrong-card
            //     hazard on a multi-GPU/mixed-vendor rig; stay fail-closed (return None below).
            //   * The mining GPUs expose NO verifiable PCI identity anywhere (the AMD OpenCL platform
            //     reported none → the published allowlist is empty, or no Vulkan device answers
            //     VK_EXT_pci_bus_info) → the allowlist is unenforceable either way, so refusing to
            //     mine is strictly worse than v0.13.0's largest-discrete auto-pick. Fall back to it.
            // Both new probes are optional: on a pre-fallback sidecar `sym` returns None, `pci_verifiable`
            // defaults to true, and behaviour is exactly the old strict fail-closed.
            if auto_device_allowlist_active() {
                let allowlist_empty = std::env::var(crate::pom_opencl::LLAMA_VK_AUTO_PCI_ALLOWLIST_ENV)
                    .map(|v| v.trim().is_empty())
                    .unwrap_or(false);
                let pci_verifiable =
                    sym::<PickFn>(lib, "keryx_vk_any_discrete_pci_verifiable").map(|f| f() > 0).unwrap_or(true);
                if allowlist_empty || !pci_verifiable {
                    if let Some(any) = sym::<PickFn>(lib, "keryx_vk_pick_discrete_device_unfiltered") {
                        let fallback = any();
                        if fallback >= 0 {
                            log::warn!(
                                "llama-vk engine: the selected mining GPUs expose no verifiable PCI \
                                 identity ({}), so the OpenCL worker allowlist cannot be enforced — \
                                 falling back to the largest discrete GPU (ggml device {}) for \
                                 inference, restoring pre-0.13.1 behaviour. Pin a specific card with \
                                 KERYX_LLAMA_VK_DEVICE to override.",
                                if allowlist_empty {
                                    "the AMD OpenCL platform reported none"
                                } else {
                                    "no Vulkan device answers VK_EXT_pci_bus_info"
                                },
                                fallback
                            );
                            return Some(fallback);
                        }
                    }
                }
            }
            None
        })()
    }
}

/// Map a ggml `main_gpu` index to its full PCI identity using the same filtered Vulkan device list
/// which interprets that index. This optional sidecar export is required to safely resolve an
/// explicit llama-server card against the selected OpenCL workers.
pub fn ggml_device_pci(device: i32) -> Option<(u32, u32, u32, u32)> {
    if device < 0 {
        return None;
    }
    let so = so_path()?;
    let _setup = NATIVE_SETUP.lock().ok()?;
    unsafe {
        let lib = sidecar_lib(&so)?;
        if !install_native_log_bridge(lib) && crate::tui_active() {
            return None;
        }
        (|| -> Option<(u32, u32, u32, u32)> {
            let picker_abi: PickAbiFn = sym(lib, "keryx_vk_picker_abi")?;
            if picker_abi() < 1 {
                return None;
            }
            let pci: DevicePciFn = sym(lib, "keryx_vk_device_pci")?;
            let (mut domain, mut bus, mut dev, mut function) = (0, 0, 0, 0);
            pci(device, &mut domain, &mut bus, &mut dev, &mut function).then_some((domain, bus, dev, function))
        })()
    }
}

/// Load the .so + the model once (idempotent, blocking — a model load takes seconds). Returns
/// whether the engine is active for `gguf`. Safe to call from multiple threads.
pub fn ggml_device_for_pci(wanted: (u32, u32, u32, u32)) -> Option<i32> {
    // Enumeration only. Never initialize a model on an ordinal guessed from OpenCL.
    (0..64).find(|&device| ggml_device_pci(device) == Some(wanted))
}

/// Whether the bundled `libkeryx-llama-vk` sidecar library is present on disk (independent of
/// whether a model has been loaded on the current GPU yet).
pub fn sidecar_available() -> bool {
    so_path().is_some()
}

/// Number of Vulkan devices exposed by ggml with a readable PCI identity.
pub fn ggml_device_count() -> usize {
    (0..64).filter(|&device| ggml_device_pci(device).is_some()).count()
}

/// Whether ggml Vulkan `device` is a discrete GPU (not an integrated GPU or CPU). Returns `None`
/// when the sidecar is unavailable or predates `keryx_vk_ggml_index_to_discrete_ordinal`.
pub fn ggml_device_is_discrete(device: i32) -> Option<bool> {
    if device < 0 {
        return Some(false);
    }
    let so = so_path()?;
    let _setup = NATIVE_SETUP.lock().ok()?;
    unsafe {
        let lib = sidecar_lib(&so)?;
        if !install_native_log_bridge(lib) && crate::tui_active() {
            return None;
        }
        type DiscreteOrdFn = unsafe extern "C" fn(c_int) -> c_int;
        let to_discrete: DiscreteOrdFn = sym(lib, "keryx_vk_ggml_index_to_discrete_ordinal")?;
        Some(to_discrete(device) >= 0)
    }
}

pub fn ensure_loaded(gguf: &str, gpu: usize) -> bool {
    let _selection = select_gpu(gpu);
    let mut g = match engine().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if let Some(e) = g.as_ref() {
        return e.gguf == gguf;
    }
    // Resolve the exact ggml index and its OpenCL PCI peer before opening/allocating the model.
    // When model + walk cannot coexist, preflight also removes an already-resident OpenCL blob
    // while the caller's inference drain is held. Reserving only after load is too late: Vulkan
    // would otherwise OOM on a selected non-largest (or tie-broken) target which was still mining.
    let explicit_gpu = std::env::var("KERYX_LLAMA_VK_DEVICE")
        .ok()
        .and_then(|s| s.trim().parse::<c_int>().ok())
        .filter(|gpu| *gpu >= 0);
    let main_gpu: c_int = if crate::pom_opencl::per_card_inference() {
        match crate::pom_opencl::vulkan_device_for_worker(gpu) {
            Ok(device) => device,
            Err(reason) => {
                log::error!("Vulkan inference GPU {gpu}: {reason}; this card cannot mine without its own inference route");
                return false;
            }
        }
    } else { match explicit_gpu {
        Some(gpu) => gpu,
        None if auto_device_allowlist_active() => match pick_discrete_ggml_device() {
            Some(gpu) => gpu,
            None => {
                crate::pom_opencl::release_provisional_vulkan_dedication();
                log::warn!(
                    "llama-vk engine: no trusted ggml device matches the selected OpenCL \
                     worker PCI allowlist — automatic GPU inference placement refused. \
                     Rebuild libkeryx-llama-vk.so or set KERYX_LLAMA_VK_DEVICE explicitly."
                );
                return false;
            }
        },
        None => -1,
    }};
    let mut dedication_attempt = InprocessDedicationAttempt { armed: false };
    if main_gpu >= 0 {
        if !crate::pom_opencl::prepare_inprocess_vulkan_device(main_gpu) {
            return false;
        }
        dedication_attempt.armed = true;
    }
    let Some(so) = so_path() else { return false };
    let Ok(_setup) = NATIVE_SETUP.lock() else { return false };
    unsafe {
        let Some(lib) = sidecar_lib(&so) else {
            return false;
        };
        if !install_native_log_bridge(lib) && crate::tui_active() {
            log::warn!(
                "llama-vk engine: sidecar cannot coordinate native logging with the interactive \
                 dashboard — skipping the in-process route; use --no-tui for this legacy sidecar."
            );
            return false;
        }
        let (
            Some(abi),
            Some(vk_abi),
            Some(load),
            Some(free_fn),
            Some(gen),
            Some(ready),
            Some(nch),
            Some(supl),
            Some(fetch),
            Some(mine),
            Some(pci),
        ) = (
            sym::<AbiFn>(lib, "keryx_llama_abi"),
            sym::<AbiFn>(lib, "keryx_llama_vk_abi"),
            sym::<LoadFn>(lib, "keryx_llama_load"),
            sym::<FreeFn>(lib, "keryx_llama_free"),
            sym::<GenFn>(lib, "keryx_llama_generate"),
            sym::<ReadyFn>(lib, "keryx_llama_pom_ready"),
            sym::<U64Fn>(lib, "keryx_llama_pom_n_chunks"),
            sym::<U64Fn>(lib, "keryx_llama_pom_supl_bytes"),
            sym::<FetchFn>(lib, "keryx_llama_pom_fetch"),
            sym::<MineFn>(lib, "keryx_llama_pom_mine"),
            sym::<PciFn>(lib, "keryx_llama_pom_pci"),
        )
        else {
            log::warn!("llama-vk engine: {} is missing symbols — fallbacks stay active.", so.display());
            return false;
        };
        if abi() != ABI || vk_abi() != VK_ABI {
            log::warn!(
                "llama-vk engine: {} ABI {}/{} != expected {}/{} — fallbacks stay active.",
                so.display(),
                abi(),
                vk_abi(),
                ABI,
                VK_ABI
            );
            return false;
        }
        let cg = match CString::new(gguf) {
            Ok(c) => c,
            Err(_) => return false,
        };
        // Device pin (issue #18): the model must NOT land on an integrated GPU (UMA system RAM →
        // the miner exits/restart-loops). The .so resolves `main_gpu < 0` to a discrete GPU
        // against GGML'S OWN device list — the only index space that is reliably valid, since a
        // separate-instance enumeration (or GGML_VK_VISIBLE_DEVICES computed from one) orders
        // devices differently on iGPU rigs and mislocates or asserts. The helper selects the
        // largest selected-worker card by the exact PCI allowlist, matching the max-VRAM planner on
        // heterogeneous/subset rigs. We do NOT set GGML_VK_VISIBLE_DEVICES here; the helper returns
        // a `main_gpu` in ggml's own index space. `KERYX_LLAMA_VK_DEVICE` explicitly overrides the
        // selected-worker constraint and may intentionally name an inference-only card.
        log::info!(
            "llama-vk engine: loading {gguf} (ggml GPU {}) via {} (in-process, zero-dup)…",
            if main_gpu < 0 { "auto-discrete".to_string() } else { main_gpu.to_string() },
            so.display()
        );
        // Capped to the largest traceable context (upstream v0.5.8 7adb54c): a larger override would
        // build a context no trace shape accepts.
        let max_ctx = keryx_verifiable_inference::shape::MAX_TRACE_POSITIONS.min(c_int::MAX as u32) as c_int;
        let configured_ctx: Option<c_int> =
            std::env::var("KERYX_LLAMA_CTX").ok().and_then(|s| s.parse::<c_int>().ok()).map(|c| c.clamp(1, max_ctx));
        let mut n_ctx: c_int = configured_ctx.unwrap_or(4096);
        // Context ladder + walk reserve (upstream d5ccad3, same as the CUDA engine): the library
        // keeps a context only if the reserve stays free for the zero-dup walk it builds next.
        let mut model: *mut c_void = std::ptr::null_mut();
        if configured_ctx.is_none() {
            if let Some(load2) = sym::<Load2Fn>(lib, "keryx_llama_load2") {
                let (floor, cap) = crate::models::spec_for_gguf(gguf)
                    .map_or((4096, 4096), |m| (m.ctx_floor as c_int, m.ctx_cap as c_int));
                let ladder = crate::models::context_ladder(cap, floor);
                let reserve: c_int = std::env::var("KERYX_LLAMA_WALK_RESERVE_MB")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(crate::models::DEFAULT_WALK_RESERVE_MIB);
                model = load2(cg.as_ptr(), main_gpu, ladder.as_ptr(), ladder.len() as c_int, reserve);
                if !model.is_null() {
                    n_ctx =
                        sym::<NCtxFn>(lib, "keryx_llama_n_ctx").map(|f| f(model)).filter(|&n| n > 0).unwrap_or(floor);
                }
            }
        }
        if model.is_null() {
            model = load(cg.as_ptr(), main_gpu, n_ctx);
        }
        if !model.is_null() {
            if let (Some(set_sys), Ok(sys)) = (
                sym::<SysPromptFn>(lib, "keryx_llama_set_system_prompt"),
                CString::new(crate::models::SYSTEM_PROMPT_NEXT),
            ) {
                set_sys(sys.as_ptr());
            }
            if let Some(info) = sym::<CtxInfoFn>(lib, "keryx_llama_context_info") {
                log::info!("llama-vk engine: context {}", CStr::from_ptr(info(model)).to_string_lossy());
            }
        }
        if model.is_null() {
            log::warn!("llama-vk engine: model load failed (VRAM? Vulkan ICD?) — fallbacks stay active.");
            return false;
        }
        let walk = ready(model);
        log::info!(
            "llama-vk engine: ✓ active — llama.cpp hosts the model + serves OPoI inference{}.",
            if walk { " + hosts the zero-dup PoM walk" } else { " (walk unavailable — OpenCL blob stays)" }
        );
        *g = Some(Engine {
            model,
            free: free_fn,
            generate: gen,
            pom_ready: ready,
            pom_n_chunks: nch,
            pom_supl_bytes: supl,
            pom_fetch: fetch,
            pom_mine: mine,
            pom_pci: pci,
            walk_dot: sym::<ReadyFn>(lib, "keryx_llama_pom_walk_dot"),
            walk_cm: sym::<ReadyFn>(lib, "keryx_llama_pom_walk_cm"),
            descriptor_memory: sym::<ReadyFn>(lib, "keryx_llama_pom_descriptor_memory"),
            batch_max: sym::<unsafe extern "C" fn(*mut c_void) -> u32>(lib, "keryx_llama_pom_batch_max"),
            gpu: main_gpu.max(0) as usize, // -1 = auto; the actual device is read via pom_pci
            gguf: gguf.to_string(),
            n_ctx,
            prompt_guard: sym::<AbiFn>(lib, "keryx_llama_prompt_guard").map_or(false, |f| f() == 1),
            trace: tracing::State::load(lib),
            v5: pom_v5::Api::load(lib),
        });
        dedication_attempt.armed = false;
        true
    }
}

pub fn available() -> bool {
    match engine().lock() {
        Ok(g) => g.is_some(),
        Err(_) => false,
    }
}

/// The Vulkan engine is a singleton. Never answer a request with a merely "available" but
/// different resident model.
pub fn active_for(gguf: &str) -> bool {
    match engine().lock() {
        Ok(g) => g.as_ref().map(|e| e.gguf.as_str()) == Some(gguf),
        Err(_) => false,
    }
}

/// Same guard as the CUDA engine: an unguarded library aborts the process (llama.cpp
/// `GGML_ASSERT(n_tokens_all <= n_batch)`) on a prompt longer than its batch.
fn prompt_allowed(e: &Engine, prompt: &str) -> bool {
    let cap = crate::llama_engine_prompt_cap(e.n_ctx);
    if !e.prompt_guard && prompt.len() > cap {
        log::warn!(
            "llama-vk engine: refusing a {}-byte prompt — this library has no prompt guard (cap {} bytes)",
            prompt.len(),
            cap
        );
        return false;
    }
    true
}

/// Generate up to `max_tokens` of OPoI text in-process.
pub fn generate(prompt: &str, max_tokens: usize) -> Option<String> {
    let g = engine().lock().ok()?;
    let e = g.as_ref()?;
    if !prompt_allowed(e, prompt) {
        return None;
    }
    let Ok(cp) = CString::new(prompt) else {
        log::warn!("llama-vk engine: untraced prompt contains a NUL byte — refused (only traced H15 requests can carry one)");
        return None;
    };
    let cap: usize = 65536;
    let mut out = vec![0u8; cap];
    let n = unsafe {
        (e.generate)(e.model, cp.as_ptr(), max_tokens as c_int, out.as_mut_ptr() as *mut c_char, cap as c_int)
    };
    if n < 0 {
        return None;
    }
    out.truncate(n as usize);
    Some(utf8_complete_prefix(out))
}

/// Generation stops at a token budget, and a multi-byte UTF-8 character can be split across the
/// last token boundary (byte-level BPE pieces). Rejecting the whole answer for that (the old
/// `String::from_utf8(..)`) turned a valid reply into "generate failed" — on AMD every pool probe
/// whose answer was cut mid-character withdrew the model. Keep the longest valid prefix instead;
/// any invalid byte inside the text (never expected) is replaced, not fatal. Mirrors the CUDA
/// engine's helper.
fn utf8_complete_prefix(buf: Vec<u8>) -> String {
    match String::from_utf8(buf) {
        Ok(s) => s,
        Err(e) => {
            let incomplete_tail = e.utf8_error().error_len().is_none();
            let valid = e.utf8_error().valid_up_to();
            log::info!(
                "llama-vk engine: answer ended {} at byte {valid} — keeping the valid prefix",
                if incomplete_tail { "inside a multi-byte character" } else { "with an invalid byte" }
            );
            let mut bytes = e.into_bytes();
            if incomplete_tail {
                bytes.truncate(valid);
            }
            String::from_utf8_lossy(&bytes).into_owned()
        }
    }
}

pub fn generate_for(gguf: &str, prompt: &str, max_tokens: usize) -> Result<String, crate::slm::GenerateError> {
    use crate::slm::GenerateError;
    let g = engine().lock().map_err(|_| {
        log::error!("llama-vk engine: engine mutex poisoned — generation refused");
        GenerateError::Failed
    })?;
    let Some(e) = g.as_ref() else {
        log::warn!("llama-vk engine: no engine loaded — generation refused");
        return Err(GenerateError::Failed);
    };
    if e.gguf != gguf {
        log::warn!("llama-vk engine: resident model {} != requested {gguf} — generation refused", e.gguf);
        return Err(GenerateError::Failed);
    }
    if prompt.len() > crate::slm::MAX_INFERENCE_PROMPT_BYTES || !prompt_allowed(e, prompt) {
        return Err(GenerateError::PromptTooLong);
    }
    let cp = CString::new(prompt).map_err(|_| {
        log::warn!(
            "llama-vk engine: untraced prompt contains a NUL byte — refused (the C-string chat template would truncate \
             it; only traced H15 requests can carry one)"
        );
        GenerateError::Failed
    })?;
    let cap: usize = 65536;
    let mut out = vec![0u8; cap];
    let n = unsafe {
        (e.generate)(e.model, cp.as_ptr(), max_tokens as c_int, out.as_mut_ptr() as *mut c_char, cap as c_int)
    };
    if n == -2 {
        log::warn!(
            "llama-vk engine: a {}-byte prompt does not fit the model context ({} tokens) — refused",
            prompt.len(),
            e.n_ctx
        );
        return Err(GenerateError::PromptTooLong);
    }
    if n < 0 {
        log::warn!(
            "llama-vk engine: generate returned {n} for a {}-byte prompt (max_tokens {max_tokens})",
            prompt.len()
        );
        return Err(GenerateError::Failed);
    }
    out.truncate(n as usize);
    Ok(utf8_complete_prefix(out))
}

/// The engine hosts a gather-ready walk (BDA available, table built).
pub fn pom_ready() -> bool {
    match engine().lock() {
        Ok(g) => g.as_ref().map_or(false, |e| unsafe { (e.pom_ready)(e.model) }),
        Err(_) => false,
    }
}

/// PCI location (domain, bus, device, function) of the engine's GPU — the OpenCL driver matches
/// this against CL_DEVICE_TOPOLOGY_AMD to find the cl_device_id whose card must NOT get its own
/// blob (its walk routes here instead).
pub fn pom_pci() -> Option<(u32, u32, u32, u32)> {
    let g = engine().lock().ok()?;
    let e = g.as_ref()?;
    let (mut d, mut b, mut dv, mut f) = (0u32, 0u32, 0u32, 0u32);
    if unsafe { (e.pom_pci)(e.model, &mut d, &mut b, &mut dv, &mut f) } {
        Some((d, b, dv, f))
    } else {
        None
    }
}

/// STARTUP BYTE GATE (consensus safety — mirrors the CUDA driver's): the pool does not
/// deep-verify every share, so a wrong gather would mine garbage silently. Checks the engine's
/// canonical chunk count equals the host possession index's, then reads evenly-spaced chunks
/// through the walk's exact gather path and byte-compares them against the index (GGUF pread).
/// Any mismatch → refuse zero-dup (caller keeps the OpenCL blob).
pub fn pom_uses_descriptor_memory() -> bool {
    engine().lock().unwrap_or_else(|p| p.into_inner()).as_ref()
        .is_some_and(|e| e.descriptor_memory.is_some_and(|f| unsafe { f(e.model) }))
}

pub fn pom_byte_gate(index: &crate::pom::WeightIndex) -> bool {
    let g = match engine().lock() {
        Ok(g) => g,
        Err(_) => return false,
    };
    let Some(e) = g.as_ref() else { return false };
    if !unsafe { (e.pom_ready)(e.model) } {
        return false;
    }
    let n = unsafe { (e.pom_n_chunks)(e.model) };
    if n != index.n_chunks {
        log::warn!(
            "llama-vk engine: byte gate FAILED — engine N={n} != index N={} — keeping the OpenCL blob.",
            index.n_chunks
        );
        return false;
    }
    let samples = 128u64;
    for k in 0..=samples {
        let off = if k == samples { n - 1 } else { k * (n / (samples + 1)) };
        let mut got = [0u8; 32];
        if !unsafe { (e.pom_fetch)(e.model, off, got.as_mut_ptr()) } {
            log::warn!("llama-vk engine: byte gate fetch failed at chunk {off} — keeping the OpenCL blob.");
            // A failed fetch DISPATCH means the device may be hung (RDNA1 field logs: this was a
            // hard GPU hang, not a soft error). Mark it so unload() never calls vkDeviceWaitIdle/
            // free on a possibly-dead device — that blocks forever and wedges the whole rig.
            slot().suspect.store(true, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        if got != index.read_chunk_bytes(off) {
            log::warn!(
                "llama-vk engine: byte gate FAILED at chunk {off} — engine bytes differ from the GGUF; keeping the OpenCL blob."
            );
            return false;
        }
    }
    log::info!(
        "llama-vk engine: byte gate PASSED ({} sampled chunks match the possession index; supplement {} MiB) — zero-dup walk enabled.",
        samples + 1,
        unsafe { (e.pom_supl_bytes)(e.model) } / (1024 * 1024)
    );
    true
}

/// Grind one batch of `batch` nonces from `nonce_base` over the engine-resident weights, in
/// TDR-safe sub-dispatches (ascending, early exit on the first winning sub-batch — identical
/// semantics to `PomMiner::mine`). `p`/`t` are the pph words (era-salted by the caller) and the
/// LE target words. Returns the lowest winning nonce, or None.
/// True once the engine was unloaded to give its VRAM to the possession blob. The llama-server
/// GPU fallback consults this: it would pin to the SAME discrete card (pick_discrete_ggml_device)
/// and re-occupy the VRAM the unload just freed — recreating the small-card squeeze. With the flag
/// set (and no explicit KERYX_LLAMA_VK_DEVICE), no GPU inference route is advertised: mining wins.
pub fn evicted_for_vram() -> bool {
    slot().evicted.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set when a byte-gate FETCH dispatch fails — the engine's device may be hung; skip free/wait-idle.


/// Pre-flight verdict: GPU inference is UNFIT on this rig (no card can hold model + blob) —
/// set before any engine/server load so neither ever starts. Same flag the try_start guard reads.
pub fn mark_gpu_inference_unfit() {
    slot().evicted.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Unload the in-process engine and free all its Vulkan allocations. This is a generic model-swap
/// primitive and deliberately does not mark GPU inference unfit: normal generation failure may
/// still fall back to llama-server. The OpenCL OOM recovery path explicitly calls
/// `mark_gpu_inference_unfit` after a successful unload because only that path has chosen mining
/// VRAM over auto-placed inference. Returns whether an engine was present.
pub fn unload() -> bool {
    let mut g = match engine().lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    if let Some(e) = g.take() {
        if crate::pom_opencl::per_card_inference() {
            crate::slm::invalidate_inference_routes_on_gpu(current_gpu(), "Vulkan model owner unloaded");
            crate::pom_opencl::release_inprocess_vulkan_dedication();
        }
        if slot().suspect.load(std::sync::atomic::Ordering::Relaxed) {
            slot().evicted.store(true, std::sync::atomic::Ordering::Relaxed);
            // The device may be hung (failed gate-fetch dispatch): freeing would vkDeviceWaitIdle
            // on it and block forever. Leak the engine's objects instead — the handle is dropped,
            // the flag stays, and the process keeps running (that card is lost until reboot anyway).
            log::warn!(
                "llama-vk engine: NOT freeing engine VRAM — the device is suspect (failed gate \
                 dispatch); freeing would block on a hung GPU. Objects are leaked deliberately."
            );
            return true;
        }
        // A zero-dup walk dispatch may still be running outside the mutex (it polls the inference
        // pause between sub-dispatches, so this is bounded by one sub-dispatch). Never free under it.
        let wait = std::time::Instant::now();
        while slot().walk_inflight.load(std::sync::atomic::Ordering::Acquire) != 0 {
            if wait.elapsed() > std::time::Duration::from_secs(60) {
                log::error!(
                    "llama-vk engine: a zero-dup walk dispatch did not finish within 60 s — NOT freeing \
                     the engine (objects leaked deliberately rather than freed under a running dispatch)."
                );
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        unsafe { (e.free)(e.model) };
        crate::pom_opencl::release_inprocess_vulkan_dedication();
        log::warn!(
            "llama-vk engine: unloaded — Vulkan model VRAM released; configured GPU inference \
             fallbacks remain eligible."
        );
        true
    } else {
        false
    }
}

/// Which kernel the engine's walk runs: "matrix cores", "packed int8 dot" or "scalar int8 dot".
pub fn pom_walk_kernel() -> &'static str {
    let Ok(g) = engine().lock() else { return "unknown" };
    let Some(e) = g.as_ref() else { return "unknown" };
    if e.walk_cm.map_or(false, |f| unsafe { f(e.model) }) {
        "matrix cores"
    } else if e.walk_dot.map_or(false, |f| unsafe { f(e.model) }) {
        "packed int8 dot"
    } else {
        "scalar int8 dot"
    }
}

/// A resident Vulkan walk on a mining worker that does not own the inference engine.
/// The caller's per-device mutex covers dispatch, drain and destruction. The shared
/// library stays loaded for the process lifetime, just as for the inference engine.
pub struct MiningWalk {
    model: *mut c_void,
    free: FreeFn,
    fetch: FetchFn,
    mine: MineFn,
    v5: Option<pom_v5::Api>,
    cap: u64,
    healthy: bool,
}
unsafe impl Send for MiningWalk {}

#[derive(Debug)]
pub enum MiningLoadError {
    Unavailable(String),
    Failed(String),
}
impl From<&str> for MiningLoadError {
    fn from(message: &str) -> Self {
        Self::Unavailable(message.into())
    }
}
impl std::fmt::Display for MiningLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(message) | Self::Failed(message) => f.write_str(message),
        }
    }
}

impl Drop for MiningWalk {
    fn drop(&mut self) {
        if self.healthy {
            unsafe { (self.free)(self.model) };
        } else {
            // A failed dispatch may mean a hung device. Never enter an unbounded
            // device-idle wait while releasing that handle.
            log::error!("PoM[vk]: retaining failed device resources until process exit");
        }
    }
}

impl MiningWalk {
    pub fn load(
        gguf: &str,
        wanted_pci: (u32, u32, u32, u32),
        index: &crate::pom::WeightIndex,
    ) -> Result<Self, MiningLoadError> {
        let so = so_path().ok_or("Vulkan sidecar unavailable")?;
        let lib = sidecar_lib(&so).ok_or("Vulkan sidecar load failed")?;
        if !unsafe { install_native_log_bridge(lib) } && crate::tui_active() {
            return Err("Vulkan sidecar cannot coordinate dashboard logging".into());
        }
        let gpu = ggml_device_for_pci(wanted_pci)
            .ok_or("no Vulkan device matches this mining worker's full PCI identity")?;
        let _setup = NATIVE_SETUP.lock().map_err(|_| "Vulkan setup mutex poisoned")?;
        unsafe {
            type MiningLoadFn = unsafe extern "C" fn(*const c_char, c_int, *mut c_int) -> *mut c_void;
            let abi = sym::<AbiFn>(lib, "keryx_llama_vk_abi").ok_or("missing Vulkan ABI")?;
            if abi() != VK_ABI {
                return Err("unsupported Vulkan walk ABI".into());
            }
            let load =
                sym::<MiningLoadFn>(lib, "keryx_llama_pom_load").ok_or("sidecar lacks resident Vulkan mining")?;
            let free = sym::<FreeFn>(lib, "keryx_llama_free").ok_or("missing free")?;
            let fetch = sym::<FetchFn>(lib, "keryx_llama_pom_fetch").ok_or("missing fetch")?;
            let mine = sym::<MineFn>(lib, "keryx_llama_pom_mine").ok_or("missing mine")?;
            let ready = sym::<ReadyFn>(lib, "keryx_llama_pom_ready").ok_or("missing ready")?;
            let count = sym::<U64Fn>(lib, "keryx_llama_pom_n_chunks").ok_or("missing chunk count")?;
            let pci = sym::<PciFn>(lib, "keryx_llama_pom_pci").ok_or("missing PCI identity")?;
            let cap = sym::<unsafe extern "C" fn(*mut c_void) -> u32>(lib, "keryx_llama_pom_batch_max")
                .ok_or("missing batch bound")?;
            let path = CString::new(gguf).map_err(|_| "invalid GGUF path")?;
            let mut device_failed = 0;
            let model = load(path.as_ptr(), gpu, &mut device_failed);
            if model.is_null() {
                return Err(if device_failed != 0 {
                    MiningLoadError::Failed("resident Vulkan device failed during setup".into())
                } else {
                    MiningLoadError::Unavailable("resident Vulkan allocation/upload unavailable".into())
                });
            }
            let mut walk = Self { model, free, fetch, mine, v5: pom_v5::Api::load(lib), cap: cap(model) as u64, healthy: true };
            let (mut domain, mut bus, mut device, mut function) = (0, 0, 0, 0);
            if !pci(model, &mut domain, &mut bus, &mut device, &mut function)
                || (domain, bus, device, function) != wanted_pci
            {
                return Err(MiningLoadError::Failed("resident Vulkan PCI identity mismatch".into()));
            }
            if !ready(model) || count(model) != index.n_chunks || index.n_chunks == 0 {
                return Err(MiningLoadError::Failed("resident Vulkan model/chunk count mismatch".into()));
            }
            let mut samples: Vec<u64> = (0..128).map(|k| k * (index.n_chunks / 129)).collect();
            samples.push(index.n_chunks - 1);
            // Standalone Vulkan weights use bounded allocations. Check both
            // sides of every 1-GiB boundary as well as the distributed samples.
            for boundary in ((1u64 << 30) / 32..index.n_chunks).step_by((1usize << 30) / 32) {
                samples.extend([boundary - 1, boundary]);
            }
            samples.sort_unstable(); samples.dedup();
            for &off in &samples {
                let mut got = [0u8; 32];
                if !(walk.fetch)(model, off, got.as_mut_ptr()) {
                    walk.healthy = false;
                    return Err(MiningLoadError::Failed(format!("resident Vulkan byte-gate dispatch failed at {off}")));
                }
                if got != index.read_chunk_bytes(off) {
                    return Err(MiningLoadError::Failed(format!("resident Vulkan byte-gate mismatch at {off}")));
                }
            }
            log::info!(
                "PoM[vk]: resident walk ready on PCI {:04x}:{:02x}:{:02x}.{}; {} byte checks passed, {} MiB weights",
                domain,
                bus,
                device,
                function,
                samples.len(),
                index.n_chunks * 32 / (1024 * 1024)
            );
            Ok(walk)
        }
    }

    pub fn mine_v5(&mut self, p: [u64; 4], s: [u64; 4], time: u64, t: [u64; 4], base: u64, batch: u64, seed: &[u64; 4], tiles: u64, stop: &dyn Fn() -> bool) -> Result<(Option<u64>, u64), String> {
        if !self.healthy { return Err("resident Vulkan device previously failed".into()); }
        let api = self.v5.ok_or("Vulkan sidecar lacks PoM v5 ABI 1")?;
        let result = api.run(self.model, p, s, time, t, base, batch, seed, tiles, stop);
        if result.as_ref().is_err_and(|e| e.contains("dispatch failed")) { self.healthy = false; }
        result
    }

    pub fn mine_v4(
        &mut self,
        p: [u64; 4],
        s: [u64; 4],
        time: u64,
        t: [u64; 4],
        base: u64,
        batch: u64,
        h10: u32,
        stop: &dyn Fn() -> bool,
    ) -> Result<(Option<u64>, u64), String> {
        if !self.healthy {
            return Err("resident Vulkan device previously failed".into());
        }
        let default_sub = if cfg!(target_os = "windows") { 32768 } else { 131072 };
        let sub_max = if self.cap == 0 { default_sub } else { self.cap.min(default_sub) };
        let mut done = 0;
        while done < batch {
            if stop() {
                break;
            }
            let n = (batch - done).min(sub_max) as u32;
            let start = base.wrapping_add(done);
            let result = unsafe {
                (self.mine)(
                    self.model,
                    p.as_ptr(),
                    s.as_ptr(),
                    t.as_ptr(),
                    time,
                    start,
                    n,
                    crate::pom::POM_WALK_STEPS,
                    h10,
                )
            };
            if result == -2 {
                self.healthy = false;
                return Err("resident Vulkan dispatch failed".into());
            }
            if result >= 0 {
                if result as u64 >= n as u64 {
                    self.healthy = false;
                    return Err("resident Vulkan returned an out-of-range winner".into());
                }
                return Ok((Some(start.wrapping_add(result as u64)), done + n as u64));
            }
            if result != -1 {
                self.healthy = false;
                return Err("resident Vulkan returned an unknown status".into());
            }
            done += n as u64;
        }
        Ok((None, done))
    }
}

#[cfg(test)]
mod resident_dispatch_tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    struct Driver {
        replies: std::collections::VecDeque<i64>,
        calls: Vec<(u64, u32)>,
        freed: Arc<AtomicUsize>,
    }
    unsafe extern "C" fn mine(
        raw: *mut c_void,
        _: *const u64,
        _: *const u64,
        _: *const u64,
        _: u64,
        base: u64,
        count: u32,
        _: u32,
        _: u32,
    ) -> i64 {
        let driver = &mut *(raw as *mut Driver);
        driver.calls.push((base, count));
        driver.replies.pop_front().unwrap_or(-1)
    }
    unsafe extern "C" fn free(raw: *mut c_void) {
        let driver = Box::from_raw(raw as *mut Driver);
        driver.freed.fetch_add(1, Ordering::SeqCst);
    }
    unsafe extern "C" fn fetch(_: *mut c_void, _: u64, _: *mut u8) -> bool {
        false
    }
    fn walk(replies: &[i64]) -> (MiningWalk, Arc<AtomicUsize>) {
        let freed = Arc::new(AtomicUsize::new(0));
        let driver =
            Box::new(Driver { replies: replies.iter().copied().collect(), calls: vec![], freed: freed.clone() });
        (MiningWalk { model: Box::into_raw(driver).cast(), free, fetch, mine, v5: None, cap: 4, healthy: true }, freed)
    }
    fn run(
        walk: &mut MiningWalk,
        base: u64,
        count: u64,
        stop: &dyn Fn() -> bool,
    ) -> Result<(Option<u64>, u64), String> {
        walk.mine_v4([0; 4], [0; 4], 0, [0; 4], base, count, 1, stop)
    }

    #[test]
    fn resident_counts_partial_batches_and_wrapping_nonces() {
        let (mut walk, freed) = walk(&[]);
        assert_eq!(run(&mut walk, u64::MAX - 2, 10, &|| false).unwrap(), (None, 10));
        assert_eq!(unsafe { &(*(walk.model as *mut Driver)).calls }, &[(u64::MAX - 2, 4), (1, 4), (5, 2)]);
        drop(walk);
        assert_eq!(freed.load(Ordering::SeqCst), 1);
    }
    #[test]
    fn resident_pause_preserves_only_completed_work() {
        let (mut walk, _) = walk(&[]);
        let polls = std::cell::Cell::new(0);
        let stop = || {
            let n = polls.get();
            polls.set(n + 1);
            n == 1
        };
        assert_eq!(run(&mut walk, 20, 10, &stop).unwrap(), (None, 4));
        assert_eq!(run(&mut walk, 24, 6, &|| true).unwrap(), (None, 0));
        assert_eq!(unsafe { &(*(walk.model as *mut Driver)).calls }, &[(20, 4)]);
    }
    #[test]
    fn resident_stops_at_first_winning_sub_batch() {
        let (mut walk, _) = walk(&[-1, 2, 0]);
        assert_eq!(run(&mut walk, 100, 12, &|| false).unwrap(), (Some(106), 8));
        assert_eq!(unsafe { &(*(walk.model as *mut Driver)).calls }, &[(100, 4), (104, 4)]);
    }
    #[test]
    fn resident_failed_dispatch_never_retries_or_frees_a_pending_device() {
        for result in [-2, -3, 4] {
            let (mut walk, freed) = walk(&[result]);
            let raw = walk.model as *mut Driver;
            assert!(run(&mut walk, 0, 4, &|| false).is_err());
            assert!(run(&mut walk, 0, 4, &|| false).is_err());
            assert_eq!(unsafe { (*raw).calls.len() }, 1);
            drop(walk);
            assert_eq!(freed.load(Ordering::SeqCst), 0);
            // A fake driver has no in-flight GPU resources; reclaim the test allocation.
            unsafe {
                drop(Box::from_raw(raw));
            }
        }
    }
}

struct InflightGuard(usize);
impl Drop for InflightGuard {
    fn drop(&mut self) {
        slot_for(self.0).walk_inflight.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Grind `batch` PoM v4 nonces from `nonce_base` over the engine-resident weights, in TDR-safe
/// sub-dispatches (ascending, early exit on the first winning sub-batch — identical semantics to
/// `PomMiner::mine_v4`). `p`/`s` are the POW/SEED pph words for the era (host-salted exactly like
/// the OpenCL path), `t` the LE target words, `h10` selects the one-way H10/H14 seed. `stop()` is
/// polled between sub-dispatches (the inference pause); the grind then returns the work completed
/// so far. The engine mutex is NOT held across the dispatches, so an OPoI generation never waits
/// for a whole batch: the wrapper serializes walk/generate on the device itself.
/// Ok((lowest winning nonce, hashes_done)).
pub fn pom_mine_v4(
    p: [u64; 4],
    s: [u64; 4],
    time: u64,
    t: [u64; 4],
    nonce_base: u64,
    batch: u64,
    h10: bool,
    stop: &dyn Fn() -> bool,
) -> Result<(Option<u64>, u64), String> {
    let (model, mine, cap) = {
        let g = engine().lock().map_err(|_| "engine mutex poisoned".to_string())?;
        let e = g.as_ref().ok_or_else(|| "no engine loaded".to_string())?;
        if stop() { return Ok((None, 0)); }
        // Counted under the lock: `unload` takes the same lock, then waits for zero.
        slot().walk_inflight.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let cap = e.batch_max.map_or(0, |f| unsafe { f(e.model) }) as u64;
        (e.model, e.pom_mine, cap)
    };
    let _inflight = InflightGuard(current_gpu());
    // Nonces per engine call: the library pipelines up to four two-phase sub-batches per call
    // (chase of the next overlapping the walk of the current), so a call covers 4 x 32768 on
    // Linux (4 x 8192 on Windows, TDR-safe); its reported capacity bounds it. The inference pause
    // is polled between calls. KERYX_VK_SUB_DISPATCH overrides.
    let default_sub: u64 = if cfg!(target_os = "windows") { 32768 } else { 131072 };
    let mut sub_max = std::env::var("KERYX_VK_SUB_DISPATCH")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n >= 8)
        .unwrap_or(default_sub);
    if cap != 0 {
        sub_max = sub_max.min(cap);
    }
    let mut done: u64 = 0;
    while done < batch {
        if done > 0 && stop() {
            break;
        }
        let sub = (batch - done).min(sub_max) as u32;
        let base = nonce_base.wrapping_add(done);
        let r = unsafe {
            (mine)(model, p.as_ptr(), s.as_ptr(), t.as_ptr(), time, base, sub, crate::pom::POM_WALK_STEPS, h10 as u32)
        };
        match r {
            -2 => return Err("walk dispatch failed".to_string()),
            -1 => {}
            off => return Ok((Some(base.wrapping_add(off as u64)), done + sub as u64)),
        }
        done += sub as u64;
    }
    Ok((None, done))
}

/// Called after the OpenCL coordinator raises its inference pause. Taking the
/// engine lock closes the check/claim race for the shared Vulkan walk, which is
/// not in OpenCL's per-device resident-miner map.
pub fn drain_shared_walk() -> Result<(), crate::inference_coord::DeferredReason> {
    let _owner = engine().lock().map_err(|_| crate::inference_coord::DeferredReason::WalkBusy)?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while slot().walk_inflight.load(std::sync::atomic::Ordering::Acquire) != 0 {
        if std::time::Instant::now() >= deadline { return Err(crate::inference_coord::DeferredReason::WalkBusy); }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    Ok(())
}

/// GPU byte-exactness gate for the zero-dup v4 walk (ignored: needs an AMD/Vulkan GPU, the
/// sidecar and a real GGUF). Loads the engine on `KERYX_TEST_GGUF` (copy the model to a private
/// directory first — the possession tree is cached next to it), builds the host possession index
/// from the same file, runs the startup byte gate plus a random-chunk sweep, then checks that the
/// engine's lowest-winning nonce equals the CPU reference argmin for all three seed eras (pre-H10
/// v4 fold, H10 PowHash, H14 tagged PowHash) and that a target below the minimum yields no winner.
/// Run once per kernel variant: KERYX_VK_WALK_DOT=1 (packed int8 dot) and =0 (scalar).
///   KERYX_LLAMA_VK_SO=<libkeryx-llama-vk.so> KERYX_TEST_GGUF=<model.gguf> [KERYX_LLAMA_VK_DEVICE=n]
///   cargo test --release --features pom-opencl --lib vk_zero_dup_v4 -- --ignored --nocapture
#[cfg(all(test, any(unix, windows)))]
mod zero_dup_v4_tests {
    fn check_test_pci((d, b, s, f): (u32, u32, u32, u32)) {
        if let Ok(wanted) = std::env::var("KERYX_TEST_PCI") {
            assert_eq!(format!("{d:04x}:{b:02x}:{s:02x}.{f:x}"), wanted, "test GPU PCI mismatch");
        }
    }
    use crate::pom::{self, WeightIndex};
    use crate::pom_v4::{
        fold64, v4_first_offset, v4_initial_state, v4_next_offset, v4_state_root, v4_transition_into, POM_V4_K,
        POM_V4_TILE_BYTES, POM_V4_TILE_CHUNKS,
    };

    /// CPU re-walk of one seed to its `final_state` (pom_v4 primitives — the consensus mirror).
    fn cpu_v4_final(index: &WeightIndex, seed: u64) -> u64 {
        let n_tiles = index.n_chunks / POM_V4_TILE_CHUNKS;
        let mut state = v4_initial_state(seed);
        let mut next = vec![0u8; state.len()];
        let mut tile = vec![0u8; POM_V4_TILE_BYTES];
        let mut off = v4_first_offset(seed, n_tiles);
        for step in 1..=POM_V4_K as u64 {
            index.read_chunks_into(off * POM_V4_TILE_CHUNKS, &mut tile);
            if step < POM_V4_K as u64 {
                off = v4_next_offset(seed, step, tile[..32].try_into().unwrap(), n_tiles);
            }
            v4_transition_into(&mut next, &state, &tile, step as u32);
            std::mem::swap(&mut state, &mut next);
        }
        fold64(&v4_state_root(&state))
    }

    fn le_le(a: &[u8; 32], b: &[u8; 32]) -> bool {
        for k in (0..4).rev() {
            let wa = u64::from_le_bytes(a[k * 8..k * 8 + 8].try_into().unwrap());
            let wb = u64::from_le_bytes(b[k * 8..k * 8 + 8].try_into().unwrap());
            if wa != wb {
                return wa < wb;
            }
        }
        true
    }

    fn words(b: &[u8; 32]) -> [u64; 4] {
        std::array::from_fn(|i| u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap()))
    }

    #[test]
    #[ignore]
    fn vk_resident_v4_matches_cpu_reference() {
        let path = std::env::var("KERYX_TEST_GGUF").expect("set KERYX_TEST_GGUF");
        let gpu = std::env::var("KERYX_LLAMA_VK_DEVICE").unwrap_or_else(|_| "0".into()).parse().unwrap();
        let pci = super::ggml_device_pci(gpu).expect("selected Vulkan PCI identity");
        check_test_pci(pci);
        let index = WeightIndex::build_from_gguf(&path, [0x5au8; 32]).expect("fixture index");
        let mut walk = super::MiningWalk::load(&path, pci, &index).expect("resident Vulkan walk");
        let mut x = 0x9e3779b97f4a7c15u64;
        for _ in 0..8192 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let off = x % index.n_chunks;
            let mut got = [0u8; 32];
            assert!(unsafe { (walk.fetch)(walk.model, off, got.as_mut_ptr()) });
            assert_eq!(got, index.read_chunk_bytes(off), "resident chunk {off}");
        }
        let pph: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(23).wrapping_add(5));
        let time = 0x0123_4567_89ab_cdef;
        let p = pom::pph_words_for_era(&pph, true);
        let nn: u64 = std::env::var("KERYX_TEST_NONCES").ok().and_then(|s| s.parse().ok()).unwrap_or(1027);
        let never = || false;
        for (h10, h14, label) in [(false, false, "pre-H10"), (true, false, "H10"), (true, true, "H14")] {
            let s = if h14 {
                pom::pph_words(&pom::seed_h14_pph(&pph))
            } else if h10 {
                pom::pph_words(&pph)
            } else {
                pom::pph_words_v4(&pph)
            };
            let value = |nonce| {
                let seed = if h14 {
                    pom::pom_block_seed_h14(&pph, time, nonce)
                } else if h10 {
                    pom::pom_block_seed_h10(&pph, time, nonce)
                } else {
                    pom::pom_block_seed_v4(&pph, time, nonce)
                };
                pom::pom_pow_value(cpu_v4_final(&index, seed), &pph, true)
            };
            let decrement = |mut v: [u8; 32]| {
                for b in &mut v {
                    if *b > 0 {
                        *b -= 1;
                        return v;
                    }
                    *b = 255;
                }
                panic!("zero target")
            };
            let mut best = ([255u8; 32], 0);
            for nonce in 0..nn {
                let v = value(nonce);
                if le_le(&v, &best.0) {
                    best = (v, nonce);
                }
            }
            let (winner, done) = walk.mine_v4(p, s, time, words(&best.0), 0, nn, h10 as u32, &never).unwrap();
            assert_eq!(winner, Some(best.1), "{label} resident argmin");
            assert!(done > best.1 && done <= nn);
            assert_eq!(
                walk.mine_v4(p, s, time, words(&decrement(best.0)), 0, nn, h10 as u32, &never).unwrap(),
                (None, nn)
            );
            // Exact value boundaries for independent nonces, including u64 wraparound:
            // equality must win and one below must lose, detecting either direction of error.
            for nonce in [0, 1, 31, 32, 63, 64, 65535, 65536, u64::MAX - 1, u64::MAX] {
                let v = value(nonce);
                assert_eq!(
                    walk.mine_v4(p, s, time, words(&v), nonce, 1, h10 as u32, &never).unwrap(),
                    (Some(nonce), 1)
                );
                assert_eq!(
                    walk.mine_v4(p, s, time, words(&decrement(v)), nonce, 1, h10 as u32, &never).unwrap(),
                    (None, 1)
                );
            }
            eprintln!("[{label}] resident CPU exactness + boundary checks PASS ({nn} nonces)");
        }
        assert_eq!(walk.mine_v4(p, p, time, [0; 4], 0, 65545, 1, &never).unwrap(), (None, 65545));
        assert_eq!(walk.mine_v4(p, p, time, [0; 4], 0, 65545, 1, &|| true).unwrap(), (None, 0));
    }

    #[test]
    #[ignore]
    fn vk_zero_dup_v4_matches_cpu_reference() {
        let path = std::env::var("KERYX_TEST_GGUF").expect("set KERYX_TEST_GGUF");
        let gpu: usize = std::env::var("KERYX_LLAMA_VK_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        check_test_pci(super::ggml_device_pci(gpu as i32).expect("selected Vulkan PCI identity"));
        assert!(super::ensure_loaded(&path, gpu), "engine load failed");
        assert!(super::pom_ready(), "engine walk not ready");
        eprintln!("engine: walk kernel = {}", super::pom_walk_kernel());

        let gen = |label: &str| {
            let t0 = std::time::Instant::now();
            let r = super::generate_for(&path, "Reply with the single word pong.", 32);
            eprintln!(
                "generate ({label}): {:?} in {:.2}s",
                r.as_ref().map(|s| s.trim().chars().take(40).collect::<String>()),
                t0.elapsed().as_secs_f64()
            );
            assert!(r.is_ok(), "generation failed ({label})");
        };
        gen("before walk");
        let index = WeightIndex::build_from_gguf(&path, [0x5au8; 32]).expect("WeightIndex::build_from_gguf");
        eprintln!("index: N = {} chunks, {} tiles", index.n_chunks, index.n_chunks / POM_V4_TILE_CHUNKS);
        assert!(super::pom_byte_gate(&index), "byte gate failed");

        // Random-chunk sweep through the exact gather path (beyond the gate's evenly spaced samples).
        {
            let g = super::engine().lock().unwrap();
            let e = g.as_ref().unwrap();
            let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
            for _ in 0..8192 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let off = x % index.n_chunks;
                let mut got = [0u8; 32];
                assert!(unsafe { (e.pom_fetch)(e.model, off, got.as_mut_ptr()) }, "fetch dispatch failed");
                assert_eq!(got, index.read_chunk_bytes(off), "chunk {off} differs from the GGUF");
            }
        }
        eprintln!("random sweep: 8192 chunks byte-identical");

        let pph: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(23).wrapping_add(5));
        let time: u64 = 0x0123_4567_89AB_CDEF;
        let nn: u64 = std::env::var("KERYX_TEST_NONCES").ok().and_then(|s| s.parse().ok()).unwrap_or(1024);
        let p = pom::pph_words_for_era(&pph, true);
        let never = || false;
        for (h10, h14, name) in [(false, false, "pre-H10"), (true, false, "H10"), (true, true, "H14")] {
            let t0 = std::time::Instant::now();
            let mut best: Option<([u8; 32], u64)> = None;
            for nonce in 0..nn {
                let seed = if h14 {
                    pom::pom_block_seed_h14(&pph, time, nonce)
                } else if h10 {
                    pom::pom_block_seed_h10(&pph, time, nonce)
                } else {
                    pom::pom_block_seed_v4(&pph, time, nonce)
                };
                let pv = pom::pom_pow_value(cpu_v4_final(&index, seed), &pph, true);
                if best.map_or(true, |(b, _)| le_le(&pv, &b)) {
                    best = Some((pv, nonce));
                }
            }
            let (target, w_cpu) = best.unwrap();
            eprintln!("[{name}] cpu argmin nonce = {w_cpu} ({} nonces in {:.1}s)", nn, t0.elapsed().as_secs_f64());
            let s = if h14 {
                pom::pph_words(&pom::seed_h14_pph(&pph))
            } else if h10 {
                pom::pph_words(&pph)
            } else {
                pom::pph_words_v4(&pph)
            };
            let t = words(&target);
            let t0 = std::time::Instant::now();
            let (w_gpu, done) = super::pom_mine_v4(p, s, time, t, 0, nn, h10, &never).expect("engine grind");
            eprintln!("[{name}] gpu winner = {w_gpu:?} ({done} nonces counted, {:.2}s)", t0.elapsed().as_secs_f64());
            assert_eq!(w_gpu, Some(w_cpu), "[{name}] zero-dup v4 winner mismatch");
            // Below the minimum: no nonce may qualify (false-positive check).
            let mut below = target;
            let mut k = 0;
            while k < 32 {
                if below[k] > 0 {
                    below[k] -= 1;
                    break;
                }
                below[k] = 0xff;
                k += 1;
            }
            assert!(k < 32, "target underflow");
            let (w_none, _) = super::pom_mine_v4(p, s, time, words(&below), 0, nn, h10, &never).expect("engine grind");
            assert_eq!(w_none, None, "[{name}] winner below the minimum pow value");
            // Check the exact 256-bit boundary for individual nonces as well as
            // the batch minimum. Include subgroup, dispatch and u64 boundaries.
            for nonce in [0, 1, 31, 32, 63, 64, 16383, 16384, 65535, 65536, u64::MAX - 1, u64::MAX] {
                let seed = if h14 {
                    pom::pom_block_seed_h14(&pph, time, nonce)
                } else if h10 {
                    pom::pom_block_seed_h10(&pph, time, nonce)
                } else {
                    pom::pom_block_seed_v4(&pph, time, nonce)
                };
                let exact = pom::pom_pow_value(cpu_v4_final(&index, seed), &pph, true);
                assert_eq!(
                    super::pom_mine_v4(p, s, time, words(&exact), nonce, 1, h10, &never).expect("exact grind"),
                    (Some(nonce), 1),
                    "[{name}] exact target at nonce {nonce}"
                );
                let mut less = exact;
                let mut borrow = true;
                for byte in &mut less {
                    if *byte != 0 {
                        *byte -= 1;
                        borrow = false;
                        break;
                    }
                    *byte = 255;
                }
                assert!(!borrow, "target underflow");
                assert_eq!(
                    super::pom_mine_v4(p, s, time, words(&less), nonce, 1, h10, &never).expect("below exact grind"),
                    (None, 1),
                    "[{name}] below exact target at nonce {nonce}"
                );
            }
            eprintln!("[{name}] OK");
            gen("after walk");
        }
        // A longer grind (sub-dispatch loop) followed by generation — the production interleaving.
        let s = pom::pph_words(&pom::seed_h14_pph(&pph));
        let (winner, done) = super::pom_mine_v4(p, s, time, [0u64; 4], 0, (1 << 16) + 9, true, &never).expect("engine grind");
        assert_eq!((winner, done), (None, (1 << 16) + 9));
        eprintln!("full grind: {done} nonces");
        gen("after 64k grind");
    }
}

#[cfg(test)]
mod per_card_slot_tests {
    use super::*;
    use std::sync::atomic::Ordering;
    #[test]
    fn selection_is_nested_thread_local_and_unwind_safe() {
        let _outer = select_gpu(701);
        let result = std::panic::catch_unwind(|| {
            let _inner = select_gpu(702);
            assert_eq!(current_gpu(), 702);
            assert_eq!(std::thread::spawn(|| current_gpu()).join().unwrap(), 0);
            panic!("simulated request failure");
        });
        assert!(result.is_err());
        assert_eq!(current_gpu(), 701);
    }
    #[test]
    fn inflight_guard_remains_bound_to_origin_after_selection_changes() {
        let _selection = select_gpu(703);
        slot().walk_inflight.fetch_add(1, Ordering::SeqCst);
        let walk = InflightGuard(current_gpu());
        let _other = select_gpu(704);
        assert_eq!(slot().walk_inflight.load(Ordering::SeqCst), 0);
        drop(walk);
        assert_eq!(slot_for(703).walk_inflight.load(Ordering::SeqCst), 0);
        assert_eq!(slot_for(704).walk_inflight.load(Ordering::SeqCst), 0);
        slot_for(703).suspect.store(true, Ordering::SeqCst);
        assert!(!slot_for(704).suspect.load(Ordering::SeqCst));
        slot_for(703).suspect.store(false, Ordering::SeqCst);
    }
}
