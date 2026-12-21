//! H15 tracing on the existing Vulkan model owner. The parent engine mutex keeps
//! model lifetime, generation and replay serialized; the caller drains mining.
use super::{engine, sym, select_gpu, Engine};
use crate::trace::{SeqCapture, SeqLayer, REPLAY_MAX_CAPTURES};
use crate::vulkan_trace_seq::{parse_kv_state, seq_capture, seq_leaf_bytes, KvSink, RecurSink, SeqAttn, SeqRecur, SeqSpec};
use std::ffi::{c_char, c_int, c_void, CStr};

type Configure = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type Count = unsafe extern "C" fn(*mut c_void) -> c_int;
type Read = unsafe extern "C" fn(*mut c_void, *mut u8, usize, *mut u32, usize, *mut u32) -> c_int;
type Generate = unsafe extern "C" fn(*mut c_void, *const c_char, *const i32, c_int, c_int, *const c_char, c_int, *mut c_char, c_int, *mut i32, c_int, *mut c_int, *mut c_int, c_int, c_int) -> c_int;
/// 0.16.2 `keryx_llama_generate_traced_n`: explicit prompt/rest byte lengths (NUL-safe).
type GenerateN = unsafe extern "C" fn(*mut c_void, *const c_char, usize, *const i32, c_int, c_int, *const c_char, usize, c_int, *mut c_char, c_int, *mut i32, c_int, *mut c_int, *mut c_int, c_int, c_int) -> c_int;
type Replay = unsafe extern "C" fn(*mut c_void, *const i32, c_int, c_int, *const u32, *const u32, u32, u32, *mut u8, usize, *mut u32) -> c_int;
type SeqConfigure = unsafe extern "C" fn(*mut c_void, u32, u32, *const u32, u32, u32) -> c_int;
type Callback = unsafe extern "C" fn(*mut c_void, Option<unsafe extern "C" fn(*mut c_void, u32) -> c_int>, *mut c_void) -> c_int;
type Recurrent = unsafe extern "C" fn(*mut c_void, *mut u8, usize, *mut u8, usize, *mut u32, *mut u32) -> c_int;
type SeqState = unsafe extern "C" fn(*mut c_void, *mut u8, usize) -> usize;
type Lse = unsafe extern "C" fn(*mut c_void, *mut f32, usize, u32) -> c_int;
type SeqReplay = unsafe extern "C" fn(*mut c_void, *const i32, c_int, c_int) -> c_int;
type Error = unsafe extern "C" fn() -> *const c_char;
type Identity = unsafe extern "C" fn(*mut c_void, *mut c_char, usize, *mut c_char, usize) -> c_int;
/// H18 (trace ABI 2): `keryx_llama_tokenize`, `keryx_llama_trace_tokens`,
/// `keryx_llama_decision_rows` and `keryx_llama_last_logits`, as on the CUDA engine.
type Tokenize = unsafe extern "C" fn(*mut c_void, *const c_char, c_int, c_int, *mut i32, c_int) -> c_int;
type TraceTokens = unsafe extern "C" fn(*mut c_void, *const i32, c_int) -> c_int;
type DecisionRows = unsafe extern "C" fn(*mut c_void, *mut u32, c_int, *mut f32, usize, *mut c_int) -> c_int;
type LastLogits = unsafe extern "C" fn(*mut c_void, *const i32, c_int, *mut f32) -> c_int;
/// Trace ABI 3: cache rows read in slices (`keryx_llama_vk_sequence_windowed`,
/// `keryx_llama_vk_sequence_state_range`).
type Windowed = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type StateRange = unsafe extern "C" fn(*mut c_void, u32, u32, *mut u8, usize) -> usize;
/// Trace ABI of the sidecar this build needs (2 = H18 decision entry points, 3 = cache slices,
/// 4 = traced steps of up to 64 tokens: answers of an older engine cannot be replayed).
const TRACE_ABI: c_int = 4;
const CAPTURE_CAP: usize = 4 << 20;

#[derive(Clone, Copy)]
struct Api {
    configure: Configure, count: Count, read: Read, generate: Generate, replay: Replay,
    /// Length-aware traced generation; `None` on pre-0.16.2 sidecars (NUL prompts refused).
    generate_n: Option<GenerateN>,
    sequence: SeqConfigure, callback: Callback, recurrent: Recurrent,
    state: SeqState, lse: Lse, seq_replay: SeqReplay, error: Error, identity: Identity,
    tokenize: Tokenize, trace_tokens: TraceTokens, decision_rows: DecisionRows, last_logits: LastLogits,
    windowed: Windowed, state_range: StateRange,
}

pub(super) struct State {
    api: Api,
    manifest: Vec<u8>,
    leaves: usize,
    sequence: Option<SeqSpec>,
    /// The engine keeps only the window of sliding-window layers: cache rows are read in slices.
    windowed: bool,
}

impl State {
    pub(super) unsafe fn load(lib: &'static libloading::Library) -> Option<Self> {
        let abi = sym::<super::AbiFn>(lib, "keryx_llama_vk_trace_abi")?;
        if abi() != TRACE_ABI { return None; }
        Some(Self {
            api: Api {
                configure: sym(lib, "keryx_llama_trace_configure")?, count: sym(lib, "keryx_llama_trace_leaf_count")?,
                read: sym(lib, "keryx_llama_trace_read")?, generate: sym(lib, "keryx_llama_generate_traced")?,
                replay: sym(lib, "keryx_llama_replay_multi")?, sequence: sym(lib, "keryx_llama_vk_sequence_configure")?,
                callback: sym(lib, "keryx_llama_vk_batch_callback")?, recurrent: sym(lib, "keryx_llama_vk_recurrent_read")?,
                state: sym(lib, "keryx_llama_vk_sequence_state")?, lse: sym(lib, "keryx_llama_vk_lse_read")?,
                seq_replay: sym(lib, "keryx_llama_vk_replay_sequence")?, error: sym(lib, "keryx_llama_last_error")?,
                identity: sym(lib, "keryx_llama_vk_trace_identity")?,
                generate_n: sym(lib, "keryx_llama_generate_traced_n"),
                tokenize: sym(lib, "keryx_llama_tokenize")?, trace_tokens: sym(lib, "keryx_llama_trace_tokens")?,
                decision_rows: sym(lib, "keryx_llama_decision_rows")?, last_logits: sym(lib, "keryx_llama_last_logits")?,
                windowed: sym(lib, "keryx_llama_vk_sequence_windowed")?, state_range: sym(lib, "keryx_llama_vk_sequence_state_range")?,
            },
            manifest: Vec::new(), leaves: 0, sequence: None, windowed: false,
        })
    }
}

/// Physical Vulkan device and driver of the resident model. Never claim replay
/// compatibility from a different API's ordinal or an unknown (empty) identity.
pub fn gpu_identity(gpu: usize) -> (String, u32, String) {
    let _selection = select_gpu(gpu);
    let unknown = || (String::new(), 0, String::new());
    let Ok(g) = engine().lock() else { return unknown() };
    let Some(e) = g.as_ref() else { return unknown() };
    let Some(s) = e.trace.as_ref() else { return unknown() };
    let (mut name, mut driver) = ([0u8; 512], [0u8; 1024]);
    let rc = unsafe { (s.api.identity)(e.model, name.as_mut_ptr().cast(), name.len(), driver.as_mut_ptr().cast(), driver.len()) };
    if rc != 0 { return unknown(); }
    let text = |b: &[u8]| String::from_utf8_lossy(&b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())]).into_owned();
    (text(&name), 0, text(&driver))
}

fn detail(api: Api, context: &str) -> String {
    let p = unsafe { (api.error)() };
    let d = if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() };
    format!("{context}: {d}")
}

pub fn trace_configure(gguf: &str, gpu: usize, manifest: &[u8]) -> Result<usize, String> {
    let _selection = select_gpu(gpu);
    if crate::trace::TierManifest::parse(manifest).is_none() { return Err("invalid trace manifest".into()); }
    let mut guard = engine().lock().map_err(|_| "Vulkan engine poisoned")?;
    let e = guard.as_mut().filter(|e| e.gguf == gguf).ok_or("no Vulkan engine hosts this model")?;
    let s = e.trace.as_mut().ok_or("Vulkan sidecar lacks trace ABI 3")?;
    // Clear host capability before configuring: a failed native reconfiguration cannot retain it.
    s.leaves = 0;
    s.manifest.clear();
    s.sequence = None;
    s.windowed = false;
    unsafe { (s.api.windowed)(e.model, 0) };
    let rc = unsafe { (s.api.configure)(e.model, manifest.as_ptr().cast(), manifest.len(), 0) };
    if rc != 0 { return Err(detail(s.api, "Vulkan trace configuration failed")); }
    let n = unsafe { (s.api.count)(e.model) };
    if n <= 0 { return Err("Vulkan trace has no leaves".into()); }
    s.leaves = n as usize;
    s.manifest = manifest.to_vec();
    Ok(s.leaves)
}

pub fn traced_with(gguf: &str, gpu: usize, manifest: &[u8]) -> bool {
    let _selection = select_gpu(gpu);
    engine().lock().map_or(false, |g| g.as_ref().is_some_and(|e| e.gguf == gguf && e.trace.as_ref().is_some_and(|s| s.leaves > 0 && s.manifest == manifest)))
}

fn sequence_spec(manifest: &[u8], layers: &[SeqLayer], n_attn: u32, n_recur: u32, heads: u32, interval: u32) -> Result<SeqSpec, String> {
    use keryx_verifiable_inference::manifest::{self, Chain};
    let (entries, _) = manifest::read_file(manifest).ok_or("invalid sequence manifest")?;
    let (mut attn, mut recur) = (Vec::new(), Vec::new());
    for (entry, _) in entries {
        let Chain::Layer(layer) = entry.chain else { continue };
        if let Some(a) = layer.attn {
            if a.softcap != 0 {
                return Err(format!("Vulkan attention layer {} needs additional trace support", layer.layer));
            }
            attn.push(SeqAttn { swa: a.swa_window > 0, mla: a.mla_rank > 0, layer: layer.layer, slot: a.slot, n_head: a.n_head, n_head_kv: a.n_head_kv, head_dim: a.head_dim });
        }
        if let Some(r) = layer.recur {
            if !matches!(r.kind, manifest::RECUR_GDA | manifest::RECUR_KDA) { return Err(format!("unsupported Vulkan recurrent layer {}", layer.layer)); }
            recur.push(SeqRecur { layer: layer.layer, slot: r.slot, kind: if r.kind == manifest::RECUR_GDA { 3 } else { 4 }, n_v_heads: r.n_v_heads, head_dim: r.head_dim });
        }
    }
    attn.sort_by_key(|a| a.slot);
    recur.sort_by_key(|r| r.slot);
    let spec = SeqSpec { n_attn, n_recur, heads, attn, recur, interval };
    spec.check().map_err(|e| e.to_string())?;
    // Bind the independently supplied node layout to the native manifest we actually armed.
    let mut expected: Vec<SeqLayer> = spec.attn.iter().map(|a| [a.layer, if a.mla { 2 } else { 1 }, a.slot, a.n_head_kv, a.head_dim]).chain(spec.recur_rows()).collect();
    let mut actual = layers.to_vec();
    expected.sort_unstable(); actual.sort_unstable();
    if expected != actual { return Err("sequence layout differs from armed manifest".into()); }
    Ok(spec)
}

pub fn seq_configure(gguf: &str, gpu: usize, layers: &[SeqLayer], n_attn: u32, n_recur: u32, heads: u32, interval: u32) -> Result<usize, String> {
    let _selection = select_gpu(gpu);
    let mut guard = engine().lock().map_err(|_| "Vulkan engine poisoned")?;
    let e = guard.as_mut().filter(|e| e.gguf == gguf).ok_or("no Vulkan engine hosts this model")?;
    let s = e.trace.as_mut().filter(|s| s.leaves > 0).ok_or("no configured Vulkan trace")?;
    let spec = if layers.is_empty() { None } else { Some(sequence_spec(&s.manifest, layers, n_attn, n_recur, heads, interval)?) };
    if s.sequence == spec { return Ok(spec.as_ref().map_or(0, SeqSpec::n_leaves)); }
    let (nl, nh) = spec.as_ref().map_or((0, 0), SeqSpec::lse_shape);
    let rows = spec.as_ref().map_or_else(Vec::new, SeqSpec::recur_rows);
    s.sequence = None;
    s.windowed = false;
    let rc = unsafe { (s.api.sequence)(e.model, nl, nh, rows.as_ptr().cast(), rows.len() as u32, interval) };
    if rc != 0 { unsafe { (s.api.windowed)(e.model, 0) }; return Err(detail(s.api, "Vulkan sequence configuration failed")); }
    // A model with sliding-window layers: read the cache rows in slices so those layers keep only
    // their window (a refusal leaves the full cache, as before).
    let want = spec.as_ref().is_some_and(KvSink::wanted);
    s.windowed = unsafe { (s.api.windowed)(e.model, want as c_int) } == 0 && want;
    let n = spec.as_ref().map_or(0, SeqSpec::n_leaves);
    s.sequence = spec;
    Ok(n)
}

/// Callback data lives at a stable address until the native synchronous call returns.
/// Drop removes the native pointer even on every Rust early-return or panic path.
struct Capture {
    model: *mut c_void, api: Api, sink: Option<RecurSink>, error: Option<String>,
    /// Cache rows read in slices (`State::windowed`), with the layout they are parsed by.
    kv: Option<(KvSink, SeqSpec)>,
}
impl Capture {
    fn install(e: &Engine, s: &State, keep: &[u32]) -> Result<Box<Self>, String> {
        let kv = s.sequence.as_ref().filter(|_| s.windowed).map(|spec| (KvSink::new(spec, keep), spec.clone()));
        let mut c = Box::new(Self { model: e.model, api: s.api, sink: s.sequence.as_ref().and_then(|s| RecurSink::new(s, keep)), error: None, kv });
        let rc = unsafe { (s.api.callback)(e.model, Some(after_batch), (&mut *c as *mut Self).cast()) };
        if rc != 0 { return Err("cannot install Vulkan trace capture".into()); }
        Ok(c)
    }
    fn check(&self, n_pos: usize) -> Result<(), String> {
        if let Some(error) = &self.error { return Err(error.clone()); }
        if let Some(s) = &self.sink { s.check_end(n_pos).map_err(|e| e.to_string())?; }
        Ok(())
    }
}
impl Drop for Capture {
    fn drop(&mut self) { unsafe { (self.api.callback)(self.model, None, std::ptr::null_mut()); } }
}
unsafe extern "C" fn after_batch(data: *mut c_void, count: u32) -> c_int {
    if data.is_null() { return -1; }
    let c = &mut *data.cast::<Capture>();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
        if let Some(sink) = c.sink.as_mut() {
            sink.after_batch_with(count as usize, |records, checkpoints| {
                let (mut n, mut checkpoint) = (0, 0);
                let rc = (c.api.recurrent)(c.model, records.as_mut_ptr(), records.len(), checkpoints.as_mut_ptr(), checkpoints.len(), &mut n, &mut checkpoint);
                if rc != 0 { return Err(anyhow::anyhow!("Vulkan recurrent read failed ({rc})")); }
                Ok((n, checkpoint))
            }).map_err(|e| e.to_string())?;
        }
        if let Some((kv, spec)) = c.kv.as_mut() {
            let (api, model) = (c.api, c.model);
            kv.after_batch_with(count as usize, spec, |p0, p1| read_state_range(api, model, p0, p1)).map_err(|e| e.to_string())?;
        }
        Ok(())
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => { c.error = Some(e); -1 },
        Err(_) => { c.error = Some("panic in Vulkan sequence capture".into()); -1 },
    }
}

/// The sequence state of positions `p0..p1` (`keryx_llama_vk_sequence_state_range`).
fn read_state_range(api: Api, model: *mut c_void, p0: usize, p1: usize) -> anyhow::Result<Vec<u8>> {
    let (a, b) = (u32::try_from(p0)?, u32::try_from(p1)?);
    let size = unsafe { (api.state_range)(model, a, b, std::ptr::null_mut(), 0) };
    if size == 0 || size > 8usize << 30 { return Err(anyhow::anyhow!("invalid Vulkan cache slice size {size} for positions {p0}..{p1}")); }
    let mut state = Vec::new();
    state.try_reserve_exact(size).map_err(|e| anyhow::anyhow!("Vulkan cache slice allocation: {e}"))?;
    state.resize(size, 0u8);
    if unsafe { (api.state_range)(model, a, b, state.as_mut_ptr(), state.len()) } != size { return Err(anyhow::anyhow!("Vulkan cache slice readback incomplete")); }
    Ok(state)
}

/// The attention masses of every layer, position and query head, as the backend recorded them.
fn read_masses(e: &Engine, s: &State, spec: &SeqSpec, n_pos: usize) -> Result<Vec<f32>, String> {
    let (layers, heads) = spec.lse_shape();
    let n_lse = (layers as usize).checked_mul(n_pos).and_then(|n| n.checked_mul(heads as usize)).ok_or("Vulkan sequence size overflow")?;
    let mut lse = vec![0.0f32; n_lse];
    let rc = unsafe { (s.api.lse)(e.model, lse.as_mut_ptr(), lse.len(), n_pos as u32) };
    if rc != 0 { return Err(detail(s.api, "Vulkan attention mass read failed")); }
    Ok(lse)
}

/// Reads the last cache slice of a windowed evaluation and returns its masses.
fn finish_windowed(e: &Engine, s: &State, n_pos: usize, capture: &mut Capture) -> Result<Vec<f32>, String> {
    let spec = s.sequence.as_ref().ok_or("sequence capture not armed")?;
    let (api, model) = (capture.api, capture.model);
    let (kv, kv_spec) = capture.kv.as_mut().ok_or("no cache slices")?;
    kv.flush(kv_spec, |p0, p1| read_state_range(api, model, p0, p1)).map_err(|e| e.to_string())?;
    read_masses(e, s, spec, n_pos)
}

fn read_sequence(e: &Engine, s: &State, n_pos: usize) -> Result<Vec<Vec<u8>>, String> {
    let spec = s.sequence.as_ref().ok_or("sequence capture not armed")?;
    let size = unsafe { (s.api.state)(e.model, std::ptr::null_mut(), 0) };
    if size == 0 || size > 8usize << 30 { return Err(format!("invalid Vulkan cache state size {size}")); }
    let mut state = Vec::new();
    state.try_reserve_exact(size).map_err(|e| format!("Vulkan cache readback allocation: {e}"))?;
    state.resize(size, 0u8);
    if unsafe { (s.api.state)(e.model, state.as_mut_ptr(), state.len()) } != size { return Err("Vulkan cache readback incomplete".into()); }
    let cache = parse_kv_state(&state, n_pos, spec).map_err(|e| e.to_string())?;
    let (layers, heads) = spec.lse_shape();
    let n_lse = (layers as usize).checked_mul(n_pos).and_then(|n| n.checked_mul(heads as usize)).ok_or("Vulkan sequence size overflow")?;
    let mut lse = vec![0.0f32; n_lse];
    let rc = unsafe { (s.api.lse)(e.model, lse.as_mut_ptr(), lse.len(), n_pos as u32) };
    if rc != 0 { return Err(detail(s.api, "Vulkan attention mass read failed")); }
    seq_leaf_bytes(spec, &cache, &lse, n_pos).map_err(|e| e.to_string())
}

#[derive(Debug)]
pub enum GenError { Unavailable, PromptTooLong(String), PromptHead(String), Failed(String) }
pub struct PromptPrefix<'a> { pub tokens: &'a [i32], pub head_tokens: u32, pub rest: &'a str }
pub struct TracedGeneration {
    pub text: String, pub tokens: Vec<i32>, pub n_prompt: u32, pub n_pos: u32,
    pub ubatch: Vec<u32>, pub leaves: Vec<[u8; 32]>, pub seq: Option<Vec<[u8; 32]>>,
}

pub fn generate_traced(gguf: &str, gpu: usize, prompt: &str, prefix: Option<PromptPrefix<'_>>, max_tokens: usize, min_prompt: u32, answer_bytes_per_position: u32) -> Result<TracedGeneration, GenError> {
    let _selection = select_gpu(gpu);
    let guard = engine().lock().map_err(|_| GenError::Unavailable)?;
    let e = guard.as_ref().filter(|e| e.gguf == gguf).ok_or(GenError::Unavailable)?;
    let s = e.trace.as_ref().filter(|s| s.leaves > 0).ok_or(GenError::Unavailable)?;
    // Exact prompt bytes (NULs included) via the length-aware entry point; see crate::prompt_ffi.
    let args = crate::prompt_ffi::TracedPromptArgs::new(prompt, prefix.as_ref().map_or("", |p| p.rest), s.api.generate_n.is_some())
        .map_err(GenError::Failed)?;
    let ((cp, cp_len), (rest, rest_len)) = (args.prompt(), args.rest());
    if max_tokens > 2048 || min_prompt > c_int::MAX as u32 || answer_bytes_per_position > c_int::MAX as u32 { return Err(GenError::Failed("invalid traced generation bounds".into())); }
    let (ptr, np, head) = match prefix {
        Some(p) if p.tokens.len() <= c_int::MAX as usize && p.head_tokens <= c_int::MAX as u32 => (p.tokens.as_ptr(), p.tokens.len() as c_int, p.head_tokens as c_int),
        Some(_) => return Err(GenError::Failed("invalid prefix bounds".into())),
        None => (std::ptr::null(), 0, 0),
    };
    let mut capture = Capture::install(e, s, &[]).map_err(GenError::Failed)?;
    let mut buf = vec![0u8; 64 * 1024];
    let mut tokens = vec![0i32; e.n_ctx.max(1) as usize];
    let (mut n_prompt, mut n_fed) = (0, 0);
    let n = unsafe {
        match s.api.generate_n {
            Some(generate_n) => generate_n(e.model, cp, cp_len, ptr, np, head, rest, rest_len, max_tokens as c_int, buf.as_mut_ptr().cast(), buf.len() as c_int, tokens.as_mut_ptr(), tokens.len() as c_int, &mut n_prompt, &mut n_fed, min_prompt as c_int, answer_bytes_per_position as c_int),
            None => (s.api.generate)(e.model, cp, ptr, np, head, rest, max_tokens as c_int, buf.as_mut_ptr().cast(), buf.len() as c_int, tokens.as_mut_ptr(), tokens.len() as c_int, &mut n_prompt, &mut n_fed, min_prompt as c_int, answer_bytes_per_position as c_int),
        }
    };
    if n < 0 {
        let d = capture.error.clone().unwrap_or_else(|| detail(s.api, "Vulkan traced generation failed"));
        return Err(match n { -2 => GenError::PromptTooLong(d), -8 => GenError::PromptHead(d), _ => GenError::Failed(d) });
    }
    if n as usize >= buf.len() || n_prompt <= 0 || n_fed < n_prompt || n_fed as usize > tokens.len() { return Err(GenError::Failed("invalid native trace lengths".into())); }
    buf.truncate(n as usize); tokens.truncate(n_fed as usize);
    let text = String::from_utf8(buf).map_err(|_| GenError::Failed("generated text is not UTF-8".into()))?;
    let (ubatch, leaves, seq) = read_trace(e, s, &mut capture, tokens.len()).map_err(GenError::Failed)?;
    let n_pos = tokens.len() as u32;
    Ok(TracedGeneration { text, tokens, n_prompt: n_prompt as u32, n_pos, ubatch, leaves, seq })
}

/// The batching, leaves and sequence roots of the traced evaluation that just fed `n_tokens`.
#[allow(clippy::type_complexity)]
fn read_trace(e: &Engine, s: &State, capture: &mut Capture, n_tokens: usize) -> Result<(Vec<u32>, Vec<[u8; 32]>, Option<Vec<[u8; 32]>>), String> {
    capture.check(n_tokens)?;
    let mut leaves = vec![[0u8; 32]; n_tokens.checked_mul(s.leaves).ok_or("trace size overflow")?];
    let mut ubatch = vec![0u32; n_tokens];
    let mut n_pos = 0;
    let rc = unsafe { (s.api.read)(e.model, leaves.as_mut_ptr().cast(), leaves.len() * 32, ubatch.as_mut_ptr(), ubatch.len(), &mut n_pos) };
    if rc != 0 || n_pos as usize != n_tokens { return Err(detail(s.api, "Vulkan trace read incomplete")); }
    let seq = if let Some(spec) = s.sequence.as_ref() {
        let mut roots: Vec<[u8; 32]> = if capture.kv.is_some() {
            let lse = finish_windowed(e, s, n_tokens, capture)?;
            capture.kv.as_ref().ok_or("no cache slices")?.0.roots(spec, &lse, n_tokens).map_err(|e| e.to_string())?
        } else {
            read_sequence(e, s, n_tokens)?.iter().map(|b| *blake3::hash(b).as_bytes()).collect()
        };
        if let Some(sink) = &capture.sink { sink.hashes_into(&mut roots); }
        Some(roots)
    } else { None };
    Ok((ubatch, leaves, seq))
}

/// Token ids of `text` on the engine hosting `gguf` on `gpu`, special tokens parsed when `special`.
pub fn tokenize(gguf: &str, gpu: usize, text: &str, special: bool) -> Result<Vec<i32>, String> {
    let _selection = select_gpu(gpu);
    let guard = engine().lock().map_err(|_| "Vulkan engine poisoned")?;
    let e = guard.as_ref().filter(|e| e.gguf == gguf).ok_or("no Vulkan engine hosts this model")?;
    let s = e.trace.as_ref().ok_or("Vulkan sidecar lacks trace ABI 2 (H18)")?;
    let len = c_int::try_from(text.len()).map_err(|_| "text too long".to_string())?;
    let mut out = vec![0i32; text.len() + 16];
    let n = unsafe { (s.api.tokenize)(e.model, text.as_ptr().cast(), len, special as c_int, out.as_mut_ptr(), out.len() as c_int) };
    if n < 0 { return Err(format!("Vulkan tokenization failed ({n})")); }
    out.truncate(n as usize);
    Ok(out)
}

/// A traced decision prompt: its trace and the head rows of its marker positions and last position.
#[derive(Debug, Clone, Default)]
pub struct TracedDecision {
    pub ubatch: Vec<u32>, pub leaves: Vec<[u8; 32]>, pub seq: Option<Vec<[u8; 32]>>,
    /// Marker positions, then the last position.
    pub positions: Vec<u32>, pub rows: Vec<Vec<f32>>,
}

/// A traced label-decision prompt: its trace and the logits of the label tokens at its last position.
#[derive(Debug, Clone, Default)]
pub struct TracedLabels {
    pub ubatch: Vec<u32>, pub leaves: Vec<[u8; 32]>, pub seq: Option<Vec<[u8; 32]>>, pub logits: Vec<f32>,
}

/// Traced evaluation of the prompt `tokens` with nothing generated (caller holds the engine).
#[allow(clippy::type_complexity)]
fn trace_prompt(e: &Engine, s: &State, tokens: &[i32]) -> Result<(Vec<u32>, Vec<[u8; 32]>, Option<Vec<[u8; 32]>>), GenError> {
    if tokens.is_empty() || tokens.len() > c_int::MAX as usize { return Err(GenError::Failed("invalid decision prompt".into())); }
    if tokens.len() + 16 > e.n_ctx.max(0) as usize {
        return Err(GenError::PromptTooLong(format!("{} prompt tokens do not fit the {}-token context", tokens.len(), e.n_ctx)));
    }
    let mut capture = Capture::install(e, s, &[]).map_err(GenError::Failed)?;
    let rc = unsafe { (s.api.trace_tokens)(e.model, tokens.as_ptr(), tokens.len() as c_int) };
    if rc != 0 {
        let d = capture.error.clone().unwrap_or_else(|| detail(s.api, "Vulkan traced evaluation failed"));
        return Err(if rc == -2 { GenError::PromptTooLong(d) } else { GenError::Failed(d) });
    }
    read_trace(e, s, &mut capture, tokens.len()).map_err(GenError::Failed)
}

/// Traces `tokens` as the prompt of a decision model and reads its head rows.
pub fn trace_decision(gguf: &str, gpu: usize, tokens: &[i32]) -> Result<TracedDecision, GenError> {
    let _selection = select_gpu(gpu);
    let guard = engine().lock().map_err(|_| GenError::Unavailable)?;
    let e = guard.as_ref().filter(|e| e.gguf == gguf).ok_or(GenError::Unavailable)?;
    let s = e.trace.as_ref().filter(|s| s.leaves > 0).ok_or(GenError::Unavailable)?;
    let (ubatch, leaves, seq) = trace_prompt(e, s, tokens)?;
    let mut n: c_int = 0;
    let rc = unsafe { (s.api.decision_rows)(e.model, std::ptr::null_mut(), 0, std::ptr::null_mut(), 0, &mut n) };
    if rc == -1 || n <= 0 { return Err(GenError::Failed(detail(s.api, "no Vulkan decision rows"))); }
    let mut positions = vec![0u32; n as usize];
    let mut flat = vec![0f32; n as usize * 1024];
    let width = unsafe { (s.api.decision_rows)(e.model, positions.as_mut_ptr(), n, flat.as_mut_ptr(), flat.len(), &mut n) };
    if width <= 0 || n as usize != positions.len() || n as usize * width as usize > flat.len() {
        return Err(GenError::Failed(format!("Vulkan decision rows unavailable ({width})")));
    }
    let rows = flat.chunks_exact(width as usize).take(n as usize).map(<[f32]>::to_vec).collect();
    Ok(TracedDecision { ubatch, leaves, seq, positions, rows })
}

/// Traced evaluation of the prompt `tokens` and the logits of `labels` at its last position.
pub fn trace_labels(gguf: &str, gpu: usize, tokens: &[i32], labels: &[u32]) -> Result<TracedLabels, GenError> {
    let _selection = select_gpu(gpu);
    let guard = engine().lock().map_err(|_| GenError::Unavailable)?;
    let e = guard.as_ref().filter(|e| e.gguf == gguf).ok_or(GenError::Unavailable)?;
    let s = e.trace.as_ref().filter(|s| s.leaves > 0).ok_or(GenError::Unavailable)?;
    let (ubatch, leaves, seq) = trace_prompt(e, s, tokens)?;
    let ids: Vec<i32> = labels.iter().map(|&l| l as i32).collect();
    let mut logits = vec![0f32; ids.len()];
    let rc = unsafe { (s.api.last_logits)(e.model, ids.as_ptr(), ids.len() as c_int, logits.as_mut_ptr()) };
    if rc != 0 { return Err(GenError::Failed(format!("Vulkan label logits unavailable ({rc})"))); }
    Ok(TracedLabels { ubatch, leaves, seq, logits })
}

// H19 (upstream first-contact "open an audit in a single replay"): the Vulkan trace engine has no
// single-pass replay entry point (`keryx_llama_replay_all*` are CUDA-shim symbols). `traced` asks
// first and then opens piece by piece, as before; these keep the backend interface the same.
pub use crate::trace::{LeafRange, RangeRows};

/// Whether the engine replays leaf captures and sequence spans in one pass: never, on Vulkan.
pub fn has_replay_all(_gguf: &str, _gpu: usize) -> bool {
    false
}

/// Whether the engine captures leaf ranges in a single-pass replay: never, on Vulkan.
pub fn has_range_capture(_gguf: &str, _gpu: usize) -> bool {
    false
}

/// Single-pass replay: not available on the Vulkan engine (see [`has_replay_all`]).
#[allow(clippy::too_many_arguments)]
pub fn replay_all(
    _gguf: &str,
    _gpu: usize,
    _tokens: &[i32],
    _n_prompt: u32,
    _caps: &[(u32, u32, usize)],
    _spans: &[(u32, u64, u64)],
    _max_chunks: u32,
    _ranges: &[LeafRange],
) -> Result<(Vec<Vec<u8>>, Vec<SeqCapture>, Vec<RangeRows>), String> {
    Err("the Vulkan engine has no single-pass replay".to_string())
}

pub fn replay_multi(gguf: &str, gpu: usize, tokens: &[i32], n_prompt: u32, caps: &[(u32, u32)], slot_bytes: usize) -> Result<Vec<Vec<u8>>, String> {
    let _selection = select_gpu(gpu);
    if caps.is_empty() || caps.len() > REPLAY_MAX_CAPTURES || slot_bytes == 0 || slot_bytes > CAPTURE_CAP || slot_bytes % 4 != 0 || n_prompt == 0 || n_prompt as usize > tokens.len() || tokens.len() > c_int::MAX as usize { return Err("invalid Vulkan replay request".into()); }
    let guard = engine().lock().map_err(|_| "Vulkan engine poisoned")?;
    let e = guard.as_ref().filter(|e| e.gguf == gguf).ok_or("no Vulkan engine hosts this model")?;
    let s = e.trace.as_ref().filter(|s| s.leaves > 0).ok_or("no traced Vulkan engine")?;
    if caps.iter().any(|&(p, l)| p as usize >= tokens.len() || l as usize >= s.leaves) { return Err("capture outside Vulkan trace".into()); }
    let pos: Vec<_> = caps.iter().map(|c| c.0).collect();
    let leaf: Vec<_> = caps.iter().map(|c| c.1).collect();
    let mut out = vec![0u8; caps.len() * slot_bytes];
    let mut lens = vec![0u32; caps.len()];
    let rc = unsafe { (s.api.replay)(e.model, tokens.as_ptr(), tokens.len() as c_int, n_prompt as c_int, pos.as_ptr(), leaf.as_ptr(), caps.len() as u32, slot_bytes as u32, out.as_mut_ptr(), out.len(), lens.as_mut_ptr()) };
    if rc != 0 { return Err(detail(s.api, "Vulkan product replay failed")); }
    if lens.iter().any(|&l| l as usize > slot_bytes) { return Err("native Vulkan capture exceeds slot".into()); }
    Ok(out.chunks(slot_bytes).zip(lens).map(|(b, n)| b[..n as usize].to_vec()).collect())
}

pub fn seq_replay(gguf: &str, gpu: usize, tokens: &[i32], n_prompt: u32, spans: &[(u32, u64, u64)], max_chunks: u32) -> Result<Vec<SeqCapture>, String> {
    let _selection = select_gpu(gpu);
    if n_prompt == 0 || n_prompt as usize > tokens.len() || tokens.len() > c_int::MAX as usize || spans.len() > REPLAY_MAX_CAPTURES || spans.iter().any(|s| s.2 < s.1) { return Err("invalid Vulkan sequence replay".into()); }
    let guard = engine().lock().map_err(|_| "Vulkan engine poisoned")?;
    let e = guard.as_ref().filter(|e| e.gguf == gguf).ok_or("no Vulkan engine hosts this model")?;
    let s = e.trace.as_ref().filter(|s| s.leaves > 0).ok_or("no traced Vulkan engine")?;
    let spec = s.sequence.as_ref().ok_or("no Vulkan sequence configured")?;
    let keep: Vec<_> = spans.iter().map(|s| s.0).collect();
    if keep.iter().any(|&l| l as usize >= spec.n_leaves()) { return Err("sequence capture outside trace".into()); }
    let mut capture = Capture::install(e, s, &keep)?;
    let rc = unsafe { (s.api.seq_replay)(e.model, tokens.as_ptr(), tokens.len() as c_int, n_prompt as c_int) };
    if rc != 0 { return Err(capture.error.clone().unwrap_or_else(|| detail(s.api, "Vulkan sequence replay failed"))); }
    capture.check(tokens.len())?;
    // Windowed: only the kept leaves exist whole; else every leaf is rebuilt from the cache state.
    let (all, lse) = if capture.kv.is_some() {
        (Vec::new(), finish_windowed(e, s, tokens.len(), &mut capture)?)
    } else {
        (read_sequence(e, s, tokens.len())?, Vec::new())
    };
    spans.iter().map(|&(leaf, lo, hi)| {
        let owned;
        let bytes: &[u8] = match (capture.sink.as_ref().and_then(|s| s.kept(leaf)), capture.kv.as_ref()) {
            (Some(b), _) => b,
            (None, Some((kv, _))) => { owned = kv.leaf(spec, &lse, tokens.len(), leaf).map_err(|e| e.to_string())?; &owned }
            (None, None) => all.get(leaf as usize).ok_or("sequence leaf outside the trace")?,
        };
        let cap = seq_capture(bytes, lo, hi).map_err(|e| e.to_string())?;
        if cap.cvs.len() > max_chunks as usize { return Err("sequence capture exceeds chunk bound".into()); }
        Ok(cap)
    }).collect()
}
