//! H15 traced private answers and their openings on supr's CUDA llama engine (0.15.3).
//!
//! Port of the answer-path half of upstream keryx-miner v0.5.8 `llm.rs` (`run_inference` with a
//! trace, `arm_trace`, `chain_self_check`, `open_trace`, `open_attention_phase`, `open_pieces`,
//! `open_chain`, `open_attention`, `open_recurrent`, `replay_captures`, `replay_spans`,
//! `format_prompt_parts`), re-homed on supr's per-card engine pool: every function here takes the
//! exact `(gguf, gpu)` the caller leased and drained (see `slm::try_load_and_run_traced_inference_on`
//! and `slm::try_open_trace_on`), so it never moves a model or touches another card.
//!
//! Only the in-process CUDA engine can trace (the canonical leaves and sequence leaves are
//! ggml-cuda kernels added by tools/keryx-llama/patches). Every other backend gets the stub module
//! in lib.rs and refuses private requests: an untraced private answer is invalid past
//! gate + SERVICE_LEDGER_HORIZON_DAA (`ResponseWithoutTrace`) and would only earn a strike.
//!
//! H18 (upstream `llm.rs` after v0.6.2-PoM): every `tier` argument of this module is a TRACE SLOT
//! (`trace::slot(model_id, tier)`), mapped once by the `slm` entry points — never map it again
//! here. Ported from upstream: the decision path (`run_decision`, `render_segments`,
//! `label_codes`, `decision_trace`, `decision_self_check`, `open_decision`), stage-2 openings in
//! parts (`chain_parts`, `verify_chain_parts`), selection / compressed-row / n-gram / compressed
//! attention openings, merged sequence replays, relative and pruned attention partials, and the
//! full last layer of the pre-H18 qwen3.5 / gemma-4 / qwen3.8 tiers.

use crate::models::{ModelSpec, SYSTEM_PROMPT_NEXT};
use crate::trace::{ResponseTrace, TierManifest};

/// The chat template of an audited model split around the request-bound prefix: the head the
/// prefix tokens follow, and the rest after them. `None` for a model without a prefix slot.
/// VERBATIM upstream (H18 head): the head must tokenize to exactly the tier's committed prefix offset.
pub fn format_prompt_parts(name: &str, prompt: &str) -> Option<(String, String)> {
    Some(match name {
        "glm-4-9b-0414" => (
            "[gMASK]<sop><|user|>\nRequest id:".to_string(),
            format!("\n{}\n\n{}\n<|assistant|>\n", SYSTEM_PROMPT_NEXT, prompt),
        ),
        "qwen3.8-27b" | "qwen3.6-27b" | "qwen3.5-9b-abliterated" | "qwen3.8-27b-turbo" => (
            "<|im_start|>system\nRequest id:".to_string(),
            format!(
                "\n{}<|im_end|>\n\
                 <|im_start|>user\n{}<|im_end|>\n\
                 <|im_start|>assistant\n<think>\n\n</think>\n\n",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        "ling-3.2-air" => (
            "<role>SYSTEM</role>Request id:".to_string(),
            format!(
                "\n{}\ndetailed thinking off<|role_end|><role>HUMAN</role>{}<|role_end|><role>ASSISTANT</role>\n<think></think>",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        "glm-5.3-flash" => (
            "[gMASK]<sop><|system|>Reasoning Effort: Low<|system|>Request id:".to_string(),
            format!("\n{}<|user|>{}<|assistant|><think></think>", SYSTEM_PROMPT_NEXT, prompt),
        ),
        "qwen4-35b-a3b" => (
            "<|im_start|>system\nRequest id:".to_string(),
            format!(
                "\n{}<|im_end|>\n\
                 <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
                 <|im_start|>user\n{}<|im_end|>\n\
                 <|im_start|>assistant\n<think></think>",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        "inkling-2-mini" | "inkling-2-mini-q6k" => (
            "<|message_system|><|content_text|>Request id:".to_string(),
            format!(
                "\n{}<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
                 <|message_user|><|content_text|>{}<|end_message|><|message_model|><|content_text|>",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        "gemma-4-12b-abliterated" | "gemma-4-26b-a4b" | "gemma-4-26b-a4b-iq3m" => (
            "<|turn>system\nRequest id:".to_string(),
            format!(
                "\n{}<turn|>\n\
                 <|turn>user\n{}<turn|>\n\
                 <|turn>model\n<|channel>thought\n<channel|>",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        "deepseek-v4.1-flash" | "deepseek-v4.1-flash-1214" => (
            "<｜begin▁of▁sentence｜><｜System｜>Request id:".to_string(),
            format!("\n{}<｜User｜>{}<｜Assistant｜></think>", SYSTEM_PROMPT_NEXT, prompt),
        ),
        "kimi-linear-48b" => (
            "<|im_system|>system<|im_middle|>Request id:".to_string(),
            format!(
                "\n{}<|im_end|>\
                 <|im_user|>user<|im_middle|>{}<|im_end|>\
                 <|im_assistant|>assistant<|im_middle|>",
                SYSTEM_PROMPT_NEXT, prompt
            ),
        ),
        _ => return None,
    })
}

/// Set once a traced self-check (traced generation → TraceCommitment → openings verified by the
/// node's own verifiers) passed on this rig: the `trace` capability announced to pools.
static SELF_TEST_PASSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether this rig proved it can answer an H15 private request (see [`SELF_TEST_PASSED`]).
pub fn self_test_passed() -> bool {
    SELF_TEST_PASSED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Engine ABI of the native trace engine this build expects (llama_engine::ABI).
#[cfg(not(feature = "pom-opencl"))]
pub const ENGINE_ABI: u32 = 6;
// The record header must name the ABI the engine loader actually requires.
#[cfg(all(feature = "pom-cuda", not(feature = "pom-opencl"), any(unix, windows)))]
const _: () = assert!(ENGINE_ABI == crate::llama_engine::ABI as u32);
#[cfg(feature = "pom-opencl")]
pub const ENGINE_ABI: u32 = 0x564b0004;

/// BLAKE3 over the llama.cpp patch series the engine is built with (every file of
/// tools/keryx-llama/patches, in the order the build applies them): two rigs reproduce each
/// other's traces only with the same engine arithmetic, so a replaying rig must match it.
/// H19: the series is the b13263 one: upstream's 0001–0023, then this fork's dp4a k-quant patch,
/// which the engine side renumbers 0024 (it was 0019 on b12835 and collides with upstream's 0019).
/// Keep this list in step with the directory. NOTE FOR THE MERGE with the engine branch: the last
/// entry's file name must follow its rename to `0024-dp4a-kquant-tile-scales.patch`.
#[cfg(not(feature = "pom-opencl"))]
pub fn patch_set_hash() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for p in [
        &include_bytes!("../tools/keryx-llama/patches/0001-borrowed-buffers-and-foreign-device-memory.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0002-bind-weights-already-resident-on-the-device.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0003-glm5-next-layer-range.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0004-canonical-trace-of-the-manifest-products.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0005-canonical-float-weight-products.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0006-sequence-leaves.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0007-canonical-attention-rope-angle-and-attention-lse.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0008-canonical-weight-layout.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0009-decision-head-without-lm-head.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0010-glm5-next-trace-leaves.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0011-iq1_m-mmq.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0012-deepseek41-trace-leaves.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0013-canonical-stream-of-the-model-file.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0014-looped-products-by-occurrence.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0015-split-ffn-trace-leaves.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0016-bailingmoe3-trace-names.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0017-bounded-swiglu-trace-leaves.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0018-mla-cache-without-v-rows.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0019-qwen4exp-trace-leaves.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0020-f32-accumulators-in-the-mma-attention-kernel.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0021-traced-row-lists-on-the-mma-attention-kernel.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0022-deepseek41-last-layer-of-a-batch-without-outputs.patch")[..],
        &include_bytes!("../tools/keryx-llama/patches/0023-sized-and-range-captures.patch")[..],
        // 0024 after the engine branch is merged (see the note above).
        &include_bytes!("../tools/keryx-llama/patches/0019-dp4a-kquant-tile-scales.patch")[..],
    ] {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    *h.finalize().as_bytes()
}

/// Vulkan records bind both the native arithmetic and the host sequence layout.
#[cfg(feature = "pom-opencl")]
pub fn patch_set_hash() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"keryx-vulkan-h18-d81235049384534c167caea52b85a694f6103d14-v2");
    for p in [
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0001-h15-vulkan-trace.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0002-trace-device-identity.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0003-full-swa-trace-state.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0004-grouped-product-traces.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0005-kimi-mla-cache-validation.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0006-kimi-head-input-layout.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0007-canonical-offset-products.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0008-unaccelerated-integer-dot.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0009-decision-head-without-lm-head.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0010-bounded-buffer-writes.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0011-split-ffn-and-iq4-nl-products.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0012-sequence-state-of-a-position-range.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0013-recurrent-records-rounded-to-nearest-half.patch")[..],
        &include_bytes!("../tools/keryx-llama/vulkan-patches/0014-wide-traced-batches.patch")[..],
        &include_bytes!("../tools/keryx-llama/keryx_vk_trace.inc.cpp")[..],
        &include_bytes!("vulkan_trace_seq.rs")[..],
    ] {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    *h.finalize().as_bytes()
}

/// Header of a `KRXREC01` compact trace record (the pool-custody format agreed in the pool exchange):
/// `"KRXREC01" | u32 LE header_len | borsh(RecordHeader) | borsh(ResponseTrace) | blake3(header || body)`.
#[derive(Debug, Clone, PartialEq, borsh::BorshSerialize, borsh::BorshDeserialize)]
pub struct RecordHeader {
    pub engine_abi: u32,
    pub patch_set: [u8; 32],
    pub model_id: [u8; 32],
    pub tier: u8,
    pub request_hash: [u8; 32],
    pub max_tokens: u32,
    /// The card that generated the trace (a replay must run on the same GPU model).
    pub gpu_model: String,
    pub sm_count: u32,
    pub driver_version: String,
}

pub const RECORD_MAGIC: &[u8; 8] = b"KRXREC01";

/// Serializes a `KRXREC01` record.
pub fn encode_record(header: &RecordHeader, trace: &ResponseTrace) -> Vec<u8> {
    let h = borsh::to_vec(header).expect("borsh header");
    let b = borsh::to_vec(trace).expect("borsh trace");
    let mut hasher = blake3::Hasher::new();
    hasher.update(&h);
    hasher.update(&b);
    let mut out = Vec::with_capacity(8 + 4 + h.len() + b.len() + 32);
    out.extend_from_slice(RECORD_MAGIC);
    out.extend_from_slice(&(h.len() as u32).to_le_bytes());
    out.extend_from_slice(&h);
    out.extend_from_slice(&b);
    out.extend_from_slice(hasher.finalize().as_bytes());
    out
}

/// Parses and integrity-checks a `KRXREC01` record.
pub fn decode_record(blob: &[u8]) -> Option<(RecordHeader, ResponseTrace)> {
    use borsh::BorshDeserialize;
    if blob.len() < 8 + 4 + 32 || &blob[..8] != RECORD_MAGIC {
        return None;
    }
    let hl = u32::from_le_bytes(blob[8..12].try_into().ok()?) as usize;
    let (hb, rest) = blob.get(12..)?.split_at_checked(hl)?;
    let (bb, digest) = rest.split_at_checked(rest.len().checked_sub(32)?)?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(hb);
    hasher.update(bb);
    if hasher.finalize().as_bytes() != digest {
        return None;
    }
    Some((RecordHeader::try_from_slice(hb).ok()?, ResponseTrace::try_from_slice(bb).ok()?))
}

/// GPU model name, SM count and driver version of CUDA ordinal `gpu` (empty/0 when unknown).
pub fn gpu_identity(gpu: usize) -> (String, u32, String) {
    #[cfg(all(feature = "pom-cuda", not(feature = "pom-opencl"), not(target_os = "macos")))]
    {
        use candle_core::cuda_backend::cudarc::driver::{result, sys};
        let sm = (|| {
            result::init().ok()?;
            let dev = result::device::get(gpu as i32).ok()?;
            let n = unsafe { result::device::get_attribute(dev, sys::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) }.ok()?;
            Some(n.max(0) as u32)
        })()
        .unwrap_or(0);
        // The name comes from the CUDA driver for this CUDA ordinal (it honours CUDA_VISIBLE_DEVICES;
        // an NVML index lookup reported the wrong card on a UUID-pinned process).
        let name = (|| {
            result::init().ok()?;
            let dev = result::device::get(gpu as i32).ok()?;
            result::device::get_name(dev).ok()
        })()
        .unwrap_or_default();
        let driver = nvml_wrapper::Nvml::init().ok().and_then(|n| n.sys_driver_version().ok()).unwrap_or_default();
        (name, sm, driver)
    }
    #[cfg(feature = "pom-opencl")]
    {
        crate::llama_engine_vk::tracing::gpu_identity(gpu)
    }
    #[cfg(all(not(feature = "pom-opencl"), not(all(feature = "pom-cuda", not(target_os = "macos")))))]
    {
        let _ = gpu;
        (String::new(), 0, String::new())
    }
}

/// What a traced inference commits: tier, plaintext prompt length, request id and stage.
#[derive(Clone, Copy, Debug)]
pub struct Traced {
    pub tier: u8,
    pub prompt_len: u32,
    pub request_hash: [u8; 32],
    /// Stage-2 (chain) trace.
    pub chain: bool,
    /// Sequence leaves and the attention rule's manifest (with `chain`).
    pub attention: bool,
    /// Most prompt tokens to read; the prompt is cut to fit (H19, upstream first-contact).
    pub read_cap: Option<u32>,
}

impl Traced {
    /// Prompt positions the trace must commit: those of the prompt bytes the announced tokens
    /// cover. VERBATIM upstream first-contact.
    pub fn min_prompt_positions(&self) -> u32 {
        use keryx_verifiable_inference::shape::{min_prompt_positions, PROMPT_BYTES_PER_POSITION};
        min_prompt_positions(self.prompt_len.min(self.read_cap.unwrap_or(u32::MAX).saturating_mul(PROMPT_BYTES_PER_POSITION)))
    }
}

/// A generated answer and, when the tier is audited, the trace an opening needs.
pub struct Generated {
    pub text: String,
    /// Plaintext answer of a decision request, in place of `text` (upstream H18).
    pub decision: Option<Vec<u8>>,
    pub trace: Option<ResponseTrace>,
}

/// The private body of a traced answer: the answer plaintext (the `decision` bytes of a decision
/// request, else the text) with its generated token ids (`answer::encode`) for a stage-2 trace,
/// the plaintext alone otherwise. Sealed by the caller. Upstream H18 builds it the same way at
/// its two call sites (`generated.decision.unwrap_or_else(|| text.into_bytes())`).
pub fn answer_body(text: &str, decision: Option<&[u8]>, trace: Option<&ResponseTrace>) -> Vec<u8> {
    let plain = decision.unwrap_or(text.as_bytes());
    match trace.filter(|t| t.record.stage == crate::trace::STAGE_CHAIN) {
        Some(t) => {
            let ids: Vec<u32> = t.tokens[t.record.n_prompt as usize..].iter().map(|&v| v as u32).collect();
            keryx_verifiable_inference::answer::encode(plain, &ids)
        }
        None => plain.to_vec(),
    }
}

/// Bytes the seeded envelope adds to an opening body.
const SEEDED_OVERHEAD: usize = 33;

/// A stage-2 trace opening as sent: whole when it fits the cap, in parts otherwise.
/// VERBATIM upstream H18 `chain_parts`.
#[cfg_attr(not(any(feature = "pom-cuda", feature = "pom-opencl")), allow(dead_code))]
fn chain_parts(body: Vec<u8>) -> Result<Vec<Vec<u8>>, String> {
    use keryx_verifiable_inference::opening::{ChainPart, Opening, MAX_BODY_LEN};
    if body.len() + SEEDED_OVERHEAD <= MAX_BODY_LEN {
        return Ok(vec![body]);
    }
    let o = Opening::decode(&body).ok_or("undecodable stage-2 opening")?;
    let parts = ChainPart::split(&o, MAX_BODY_LEN - SEEDED_OVERHEAD)
        .ok_or_else(|| format!("stage-2 opening of {} B cannot be split under the cap", body.len()))?;
    let sent: Vec<Vec<u8>> = parts.iter().map(ChainPart::encode).collect();
    verify_chain_parts(&body, &sent)?;
    Ok(sent)
}

/// Checks that the bodies sent for a stage-2 trace opening fit the cap and carry exactly its
/// points and prefix point. VERBATIM upstream H18 `verify_chain_parts`.
#[cfg_attr(not(any(feature = "pom-cuda", feature = "pom-opencl")), allow(dead_code))]
fn verify_chain_parts(body: &[u8], sent: &[Vec<u8>]) -> Result<(), String> {
    use keryx_verifiable_inference::opening::{ChainPart, Opening, MAX_BODY_LEN};
    if let Some(b) = sent.iter().find(|b| b.len() + SEEDED_OVERHEAD > MAX_BODY_LEN) {
        return Err(format!("stage-2 piece of {} B over the cap", b.len()));
    }
    if sent == [body.to_vec()] {
        return Ok(());
    }
    use keryx_verifiable_inference::opening::{LinkOpening, Point, HALF_LINK, HALF_PRODUCT, HALF_WHOLE};
    let o = Opening::decode(body).ok_or("undecodable stage-2 opening")?;
    let mut seen = vec![0u8; o.points.len()];
    let mut prefix = 0;
    for b in sent {
        let part = ChainPart::decode(b).ok_or("undecodable stage-2 part")?;
        if part.response_txid != o.response_txid || part.roots != o.roots {
            return Err("stage-2 part of another opening".to_string());
        }
        for p in &part.points {
            let i = p.index as usize;
            let mismatch = || format!("stage-2 part point {i} does not match its opening");
            let (bits, point, link) = match p.half {
                HALF_WHOLE => (0b11, o.points.get(i).cloned(), o.links.get(i).map(|l| l.1.clone())),
                HALF_PRODUCT => (0b01, o.points.get(i).cloned(), Some(LinkOpening::None)),
                HALF_LINK => {
                    (0b10, o.points.get(i).map(|q| Point { rows: Vec::new(), bias: None, ..q.clone() }), o.links.get(i).map(|l| l.1.clone()))
                }
                _ => return Err(mismatch()),
            };
            if i >= seen.len()
                || seen[i] & bits != 0
                || Some(&p.point) != point.as_ref()
                || Some(&p.link) != link.as_ref()
                || p.tok != o.links[i].0
                || p.experts != o.experts[i]
            {
                return Err(mismatch());
            }
            seen[i] |= bits;
        }
        if let Some(pp) = &part.prefix {
            if Some(pp) != o.prefix.as_ref() {
                return Err("stage-2 part prefix does not match its opening".to_string());
            }
            prefix += 1;
        }
    }
    if seen.iter().all(|&s| s == 0b11) && prefix == 1 {
        Ok(())
    } else {
        Err("stage-2 parts miss a point".to_string())
    }
}

/// Cuts `text` to the longest answer the request's token budget allows, on a char boundary.
pub fn truncate_answer(mut text: String, max_tokens: usize) -> String {
    let cap = keryx_verifiable_inference::shape::max_answer_len(max_tokens.min(u32::MAX as usize) as u32).min(usize::MAX as u64)
        as usize;
    if text.len() > cap {
        let mut end = cap;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
    }
    text
}

#[cfg(any(feature = "pom-cuda", feature = "pom-opencl"))]
pub use engine::*;

#[cfg(any(feature = "pom-cuda", feature = "pom-opencl"))]
mod engine {
    use super::*;
    #[cfg(not(feature = "pom-opencl"))]
    use crate::llama_engine::{self, GenError, PromptPrefix};
    #[cfg(feature = "pom-opencl")]
    use crate::llama_engine_vk::tracing::{self as llama_engine, GenError, PromptPrefix};
    use std::collections::{BTreeSet, HashMap};
    use std::sync::{Arc, Mutex, OnceLock};

    /// Whether this build can trace private answers at all (CUDA in-process engine).
    pub fn supported() -> bool {
        true
    }

    /// Self-check verdicts by `(gguf, gpu, stage key)`: `Ok` passed, `Err` failed (sticky).
    fn checks() -> &'static Mutex<HashMap<(String, usize, u8), Result<(), String>>> {
        static C: OnceLock<Mutex<HashMap<(String, usize, u8), Result<(), String>>>> = OnceLock::new();
        C.get_or_init(Default::default)
    }

    /// Possession indices built from the GGUF for models that are not the card's mining model.
    fn built_indices() -> &'static Mutex<HashMap<[u8; 32], Arc<crate::pom::WeightIndex>>> {
        static I: OnceLock<Mutex<HashMap<[u8; 32], Arc<crate::pom::WeightIndex>>>> = OnceLock::new();
        I.get_or_init(Default::default)
    }

    /// The possession index of `spec`: the mining index of `gpu` when it is this model, else one
    /// built from the GGUF once and kept.
    enum IndexRef {
        Device(Arc<(crate::pom::WeightIndex, u8)>),
        Built(Arc<crate::pom::WeightIndex>),
    }
    impl IndexRef {
        fn get(&self) -> &crate::pom::WeightIndex {
            match self {
                IndexRef::Device(a) => &a.0,
                IndexRef::Built(a) => a,
            }
        }
    }

    fn weight_index(spec: &ModelSpec, gguf: &str, gpu: usize) -> Option<IndexRef> {
        // Reuse the card's mining index ONLY when the per-device registry holds it for exactly this
        // model. `mining_model_id`/`active_index_for` fall back to process-wide globals that
        // concurrent installs on OTHER cards rewrite independently; on a mixed rig that handed an
        // opening another model's index (garbage rows → NaN → "point 0: Mismatch" on a healthy card).
        if crate::pom::device_index_matches(gpu as u32, &spec.model_id) {
            if let Some(idx) = crate::pom::active_index_for(gpu as u32) {
                if crate::pom::device_index_matches(gpu as u32, &spec.model_id) {
                    return Some(IndexRef::Device(idx));
                }
            }
        }
        if let Some(i) = built_indices().lock().ok().and_then(|m| m.get(&spec.model_id).cloned()) {
            return Some(IndexRef::Built(i));
        }
        log::info!("Trace '{}': building the possession index from the GGUF for openings (one-off)", spec.name);
        match crate::pom::build_index_preserving_mining_id(gguf, spec.model_id) {
            Ok(index) => {
                let a = Arc::new(index);
                if let Ok(mut m) = built_indices().lock() {
                    m.insert(spec.model_id, Arc::clone(&a));
                }
                Some(IndexRef::Built(a))
            }
            Err(e) => {
                log::warn!("Trace '{}': no possession index for the opening ({})", spec.name, e);
                None
            }
        }
    }

    // ── H19: an audit opened in a single replay (upstream first-contact eb39258 / de7b8e4 / 95ad2fc
    // and the perf(audit) commits) — VERBATIM upstream but for the leased `(gguf, gpu)` pair, the
    // backend alias and this fork's yield points. An engine without `keryx_llama_replay_all`
    // (older library, the Vulkan engine) prefetches nothing and opens piece by piece as before.
    /// Captures and sequence spans of an opening replayed ahead of its pieces, in one pass.
    struct Prefetch {
        caps: crate::trace::Captures,
        spans: Vec<(crate::trace_seq::SpanPlan, Vec<u8>, Vec<[u8; 32]>)>,
        ranges: Vec<crate::trace::RangeRows>,
    }

    impl Prefetch {
        /// The capture `w`, read or cut from a range.
        fn get(&self, w: &(u32, u32)) -> Option<Vec<u8>> {
            self.caps.get(w).cloned().or_else(|| self.ranges.iter().find(|r| r.range.leaf == w.1).and_then(|r| r.row(w.0)).map(<[u8]>::to_vec))
        }
    }

    thread_local! {
        static PREFETCH: std::cell::RefCell<Option<Prefetch>> = const { std::cell::RefCell::new(None) };
    }

    /// Clears the prefetch of the opening being built when dropped.
    struct PrefetchGuard;

    impl Drop for PrefetchGuard {
        fn drop(&mut self) {
            PREFETCH.with(|p| p.borrow_mut().take());
        }
    }

    /// `wanted` from the prefetch, when it holds all of them.
    fn prefetched_caps(wanted: &[(u32, u32)]) -> Option<crate::trace::Captures> {
        PREFETCH.with(|p| {
            let p = p.borrow();
            let p = p.as_ref()?;
            wanted.iter().map(|w| p.get(w).map(|b| (*w, b))).collect()
        })
    }

    /// Spans of `plans` cut from `kept`; `None` when one is not covered.
    fn spans_from(kept: &[(crate::trace_seq::SpanPlan, Vec<u8>, Vec<[u8; 32]>)], plans: &[crate::trace_seq::SpanPlan]) -> Option<Vec<crate::trace::SeqCapture>> {
        plans
            .iter()
            .map(|p| {
                let (root, bytes, cvs) = kept.iter().find(|(r, _, _)| r.leaf == p.leaf && r.total == p.total && r.lo <= p.lo && p.hi <= r.hi)?;
                let bytes = bytes.get((p.lo - root.lo) as usize..(p.hi - root.lo) as usize)?.to_vec();
                Some(crate::trace::SeqCapture { bytes, cvs: cvs.clone() })
            })
            .collect()
    }

    /// Replays at once the captures and spans the pieces of an opening will ask for: the chain points,
    /// the attention root, the recurrent, selection and n-gram points and the decision rows, then in
    /// a second pass those drawn from what the first one read. Nothing is prefetched when the engine
    /// cannot or the replay fails.
    #[allow(clippy::too_many_arguments)]
    fn prefetch_opening(
        gguf: &str,
        gpu: usize,
        m: &crate::trace::TierManifest,
        pctx: &keryx_verifiable_inference::prefix::PrefixCtx,
        trace: &crate::trace::ResponseTrace,
        seed: &[u8; 32],
        decision: Option<&keryx_verifiable_inference::decision::DecisionCtx>,
    ) -> PrefetchGuard {
        use crate::trace::leaf_cap;
        let guard = PrefetchGuard;
        if !llama_engine::has_replay_all(gguf, gpu) {
            return guard;
        }
        let rec = &trace.record;
        let mut caps: Vec<(u32, u32, usize)> = Vec::new();
        let mut anchors: Vec<(u32, u32, usize)> = Vec::new();
        let mut plans: Vec<crate::trace_seq::SpanPlan> = Vec::new();
        if let Some(d) = crate::trace::draw_chain(m, pctx, rec, seed) {
            caps.extend(d.captures(m.n_products as u64).into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
        }
        if trace.seq.is_some() && crate::trace_dsv41::draw_comp_attn(m, rec, seed).is_none() {
            if let Some(d) = crate::trace_seq::draw_attn(m, rec, seed) {
                if let Some((_, leaf)) = d.dsa {
                    caps.push((d.t as u32, leaf, leaf_cap(m, leaf)));
                    caps.extend(d.captures(&[]).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                    plans.extend(d.cover(m, rec.n_pos as u64).unwrap_or_default());
                } else {
                    caps.extend(d.captures(&[]).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                    plans.extend(d.spans(m, rec.n_pos as u64, &[]).unwrap_or_default());
                    anchors.extend(d.leaf_captures(ATTN_LEAF_ANCHORS).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                }
            }
            if m.chain.is_some_and(|c| c.n_recur > 0) {
                if let Some(d) = crate::trace_seq::draw_recur(m, rec, seed) {
                    caps.extend(d.captures().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                    plans.extend(d.spans(m, rec.n_pos as u64).unwrap_or_default());
                }
            }
        }
        if trace.seq.is_some() && m.chain.is_some_and(|c| c.n_sel > 0 && c.n_comp == 0) {
            if let Some(d) = crate::trace_seq::draw_sel(m, rec, seed) {
                caps.extend(d.head_captures().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
            }
        }
        if let (true, Some(ctx)) = (trace.seq.is_some(), m.chain.filter(|c| c.n_engram > 0)) {
            if let Some(d) = crate::trace_dsv41::draw_engram(m, rec, seed) {
                caps.extend(d.captures(m.n_products as u64, &ctx).into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
            }
        }
        if trace.seq.is_some() && m.chain.is_some_and(|c| c.n_comp > 0) {
            let n_pos = rec.n_pos as u64;
            if let Some(d) = crate::trace_dsv41::draw_comp(m, rec, seed) {
                caps.extend(d.captures().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                plans.extend(d.spans(m).unwrap_or_default());
            }
            if let Some(d) = crate::trace_dsv41::draw_comp_sel(m, rec, seed) {
                caps.extend(d.captures().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                plans.extend(d.cover(m, n_pos).unwrap_or_default());
            }
            if let Some(d) = crate::trace_dsv41::draw_comp_attn(m, rec, seed) {
                let d = d.shaped();
                caps.extend(d.captures(&[]).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                plans.extend(d.cover(m, n_pos).unwrap_or_default());
                anchors.extend(d.leaf_captures(COMP_LEAF_ANCHORS).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
            }
        }
        if let Some(dctx) = decision {
            let (leaf, width) = (2 * dctx.head_rank + 1, 4 * m.entry(dctx.head_rank as u64).m as usize);
            caps.extend(crate::trace::decision_positions(&trace.tokens, rec.n_prompt, dctx).into_iter().map(|t| (t, leaf, width)));
        }
        let ranges = if llama_engine::has_range_capture(gguf, gpu) { drawn_ranges(m, trace, seed) } else { Vec::new() };
        caps.sort_unstable();
        caps.dedup_by_key(|c| (c.0, c.1));
        if !anchors.is_empty() {
            let mut with = caps.clone();
            with.extend(anchors);
            with.sort_unstable();
            with.dedup_by_key(|c| (c.0, c.1));
            if replay_chunks(&with).len() <= replay_chunks(&caps).len().max(1) {
                caps = with;
            }
        }
        let (groups, at) = crate::trace_seq::merge_spans(&plans);
        let max_chunks = crate::trace_seq::max_chunks(&plans);
        let started = std::time::Instant::now();
        let mut got = Prefetch { caps: Default::default(), spans: Vec::new(), ranges: Vec::new() };
        let mut passes = 0;
        let chunks: Vec<&[(u32, u32, usize)]> = if caps.is_empty() { vec![&[]] } else { replay_chunks(&caps) };
        for (i, chunk) in chunks.iter().enumerate() {
            let spans_now: &[(u32, u64, u64)] = if i == 0 { &groups } else { &[] };
            let ranges_now: &[crate::trace::LeafRange] = if i == 0 { &ranges } else { &[] };
            if chunk.is_empty() && spans_now.is_empty() && ranges_now.is_empty() {
                continue;
            }
            // Ours: a live request outranks an opening — no single-pass replay is started while one
            // waits; the pieces then yield at their own points.
            if crate::inference_coord::opening_yield_point().is_err() {
                return guard;
            }
            let result = llama_engine::replay_all(gguf, gpu, &trace.tokens, rec.n_prompt, chunk, spans_now, max_chunks, ranges_now);
            let (leaves, seq, rows) = match result {
                Ok(r) => r,
                Err(e) => {
                    log::warn!("Trace: single-pass replay of the opening failed ({e}); the pieces replay on their own");
                    return guard;
                }
            };
            passes += 1;
            got.ranges.extend(rows);
            got.caps.extend(chunk.iter().zip(leaves).map(|(c, b)| ((c.0, c.1), b[..b.len().min(c.2)].to_vec())));
            if !spans_now.is_empty() {
                let Some(split) = crate::trace_seq::split_captures(&plans, &groups, &at, seq) else {
                    log::warn!("Trace: single-pass replay returned spans out of range; the pieces replay on their own");
                    return guard;
                };
                got.spans.extend(plans.iter().zip(split).map(|(p, c)| (*p, c.bytes, c.cvs)));
            }
        }
        let (caps2, plans2) = drawn_from_replay(m, trace, seed, &got.caps);
        let caps2: Vec<(u32, u32, usize)> = caps2.into_iter().filter(|c| got.get(&(c.0, c.1)).is_none()).collect();
        let plans2: Vec<crate::trace_seq::SpanPlan> = plans2.into_iter().filter(|p| spans_from(&got.spans, std::slice::from_ref(p)).is_none()).collect();
        if !caps2.is_empty() || !plans2.is_empty() {
            let (groups, at) = crate::trace_seq::merge_spans(&plans2);
            let max_chunks = crate::trace_seq::max_chunks(&plans2);
            let chunks: Vec<&[(u32, u32, usize)]> = if caps2.is_empty() { vec![&[]] } else { replay_chunks(&caps2) };
            for (i, chunk) in chunks.iter().enumerate() {
                let spans_now: &[(u32, u64, u64)] = if i == 0 { &groups } else { &[] };
                if crate::inference_coord::opening_yield_point().is_err() {
                    break;
                }
                let Ok((leaves, seq, _)) = llama_engine::replay_all(gguf, gpu, &trace.tokens, rec.n_prompt, chunk, spans_now, max_chunks, &[]) else {
                    break;
                };
                passes += 1;
                got.caps.extend(chunk.iter().zip(leaves).map(|(c, b)| ((c.0, c.1), b[..b.len().min(c.2)].to_vec())));
                if !spans_now.is_empty() {
                    let Some(split) = crate::trace_seq::split_captures(&plans2, &groups, &at, seq) else {
                        break;
                    };
                    got.spans.extend(plans2.iter().zip(split).map(|(p, c)| (*p, c.bytes, c.cvs)));
                }
            }
        }
        log::info!(
            "Trace: opening replayed in {passes} pass(es) for {} capture(s), {} span(s) and {} range(s) in {:.0} s",
            got.caps.len(),
            got.spans.len(),
            got.ranges.len(),
            started.elapsed().as_secs_f64()
        );
        PREFETCH.with(|p| *p.borrow_mut() = Some(got));
        guard
    }

    /// Ranges a first replay captures whole: the keys (and values) of a sparse attention layer and the
    /// indexer keys (and gates) of the selection layer, up to their drawn positions. None past the
    /// byte budget.
    fn drawn_ranges(m: &crate::trace::TierManifest, trace: &crate::trace::ResponseTrace, seed: &[u8; 32]) -> Vec<crate::trace::LeafRange> {
        use crate::trace::{LeafRange, REPLAY_ALL_MAX_RANGES, REPLAY_ALL_RANGE_BYTES};
        use crate::trace::leaf_cap;
        let rec = &trace.record;
        let mut out = Vec::new();
        if trace.seq.is_none() {
            return out;
        }
        let mut push = |leaf: u32, lo: u64, hi: u64| {
            if lo < hi && !out.iter().any(|r: &LeafRange| r.leaf == leaf) {
                out.push(LeafRange { leaf, lo: lo as u32, hi: hi as u32, size: leaf_cap(m, leaf) });
            }
        };
        if crate::trace_dsv41::draw_comp_attn(m, rec, seed).is_none() {
            if let Some(d) = crate::trace_seq::draw_attn(m, rec, seed).filter(|d| d.dsa.is_some()) {
                let a = &d.links;
                push(2 * a.k + 1, d.start, d.t + 1);
                if a.mla_rank == 0 && a.v != a.k {
                    push(2 * a.v + 1, d.start, d.t + 1);
                }
            }
        }
        if m.chain.is_some_and(|c| c.n_sel > 0 && c.n_comp == 0) {
            if let Some((d, t)) = crate::trace_seq::draw_sel(m, rec, seed).and_then(|d| d.t.map(|t| (d, t))) {
                push(2 * d.dsa.ik + 1, 0, t + 1);
                if d.dsa.mean.is_none() {
                    push(2 * d.dsa.ig + 1, 0, t + 1);
                }
            }
        }
        if out.len() > REPLAY_ALL_MAX_RANGES || out.iter().map(|r| r.bytes()).sum::<usize>() > REPLAY_ALL_RANGE_BYTES {
            return Vec::new();
        }
        out
    }

    /// Captures and spans drawn from what a first replay read: the attention root over the selected
    /// cells and the selection members.
    fn drawn_from_replay(
        m: &crate::trace::TierManifest,
        trace: &crate::trace::ResponseTrace,
        seed: &[u8; 32],
        read: &crate::trace::Captures,
    ) -> (Vec<(u32, u32, usize)>, Vec<crate::trace_seq::SpanPlan>) {
        use crate::trace::leaf_cap;
        let rec = &trace.record;
        let (mut caps, mut plans) = (Vec::new(), Vec::new());
        if trace.seq.is_none() {
            return (caps, plans);
        }
        if crate::trace_dsv41::draw_comp_attn(m, rec, seed).is_none() {
            if let Some(mut d) = crate::trace_seq::draw_attn(m, rec, seed) {
                if let Some((dsa, leaf)) = d.dsa {
                    if let Some(keep) = read.get(&(d.t as u32, leaf)).and_then(|b| keryx_verifiable_inference::chain::dsa_attended(&dsa, d.t, b)) {
                        d.keep = Some(keep);
                        caps.extend(d.captures(&[]).unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
                        plans.extend(d.spans(m, rec.n_pos as u64, &[]).unwrap_or_default());
                    }
                }
            }
        }
        if m.chain.is_some_and(|c| c.n_sel > 0 && c.n_comp == 0) {
            if let Some(d) = crate::trace_seq::draw_sel(m, rec, seed) {
                let members = d.t.and_then(|t| read.get(&(t as u32, d.sel_leaf))).and_then(|sel| d.member_captures(seed, sel));
                caps.extend(members.unwrap_or_default().into_iter().map(|(t, l)| (t, l, leaf_cap(m, l))));
            }
        }
        caps.sort_unstable();
        caps.dedup_by_key(|c| (c.0, c.1));
        (caps, plans)
    }

    /// `caps` cut into single-pass replays, each within the capture count and bytes one arms.
    fn replay_chunks(caps: &[(u32, u32, usize)]) -> Vec<&[(u32, u32, usize)]> {
        use crate::trace::{REPLAY_ALL_ARM_BYTES, REPLAY_ALL_MAX_CAPTURES};
        let mut out = Vec::new();
        let (mut start, mut bytes) = (0usize, 0usize);
        for (i, c) in caps.iter().enumerate() {
            let b = c.2.max(4).div_ceil(4) * 4;
            if i > start && (i - start >= REPLAY_ALL_MAX_CAPTURES || bytes + b > REPLAY_ALL_ARM_BYTES) {
                out.push(&caps[start..i]);
                start = i;
                bytes = b;
            } else {
                bytes += b;
            }
        }
        if start < caps.len() {
            out.push(&caps[start..]);
        }
        out
    }

    /// Replays a response once for the `wanted` `(position, leaf)` captures, checked against its trace.
    fn replay_captures(
        gguf: &str,
        gpu: usize,
        m: &TierManifest,
        trace: &ResponseTrace,
        wanted: &[(u32, u32)],
    ) -> Result<crate::trace::Captures, String> {
        use crate::trace::{captures_match, leaf_cap, Captures};
        let rec = &trace.record;
        if let Some(caps) = prefetched_caps(wanted).filter(|caps| captures_match(rec, caps)) {
            return Ok(caps);
        }
        let slot = wanted.iter().map(|&(_, l)| leaf_cap(m, l)).max().unwrap_or(0).div_ceil(4) * 4;
        crate::inference_coord::opening_yield_point()?;
        let bytes = llama_engine::replay_multi(gguf, gpu, &trace.tokens, rec.n_prompt, wanted, slot)
            .map_err(|e| format!("{e} for captures {wanted:?}"))?;
        let caps: Captures = wanted.iter().copied().zip(bytes).collect();
        if !captures_match(rec, &caps) {
            let mismatched: Vec<_> = caps.iter().filter_map(|(&(t, leaf), b)| {
                ((t as u64) >= rec.n_pos as u64 || *blake3::hash(b).as_bytes() != rec.leaf(t as u64, leaf)).then_some((t, leaf))
            }).collect();
            return Err(format!("the replay does not reproduce the committed trace at {mismatched:?}"));
        }
        Ok(caps)
    }

    /// Replays `wanted` in as many replays as the capture limit takes. Upstream H18.
    fn replay_captures_all(
        gguf: &str,
        gpu: usize,
        m: &TierManifest,
        trace: &ResponseTrace,
        wanted: &[(u32, u32)],
    ) -> Result<crate::trace::Captures, String> {
        let mut caps = crate::trace::Captures::new();
        for group in wanted.chunks(crate::trace::REPLAY_MAX_CAPTURES) {
            caps.extend(replay_captures(gguf, gpu, m, trace, group)?);
        }
        Ok(caps)
    }

    /// Replays a response for the sequence spans of `plans`, one capture per leaf range.
    fn replay_spans(
        gguf: &str,
        gpu: usize,
        trace: &ResponseTrace,
        plans: &[crate::trace_seq::SpanPlan],
    ) -> Result<Vec<crate::trace::SeqCapture>, String> {
        if let Some(spans) = PREFETCH.with(|p| p.borrow().as_ref().and_then(|p| spans_from(&p.spans, plans))) {
            return Ok(spans);
        }
        let (groups, at) = crate::trace_seq::merge_spans(plans);
        crate::inference_coord::opening_yield_point()?;
        let caps = llama_engine::seq_replay(gguf, gpu, &trace.tokens, trace.record.n_prompt, &groups, crate::trace_seq::max_chunks(plans))?;
        crate::trace_seq::split_captures(plans, &groups, &at, caps).ok_or_else(|| "sequence capture out of range".to_string())
    }

    /// Captures and cache spans of the root attention phase of a response, reused by its later phases.
    struct AttnReplay {
        caps: crate::trace::Captures,
        spans: Vec<(crate::trace_seq::SpanPlan, Vec<u8>, Vec<[u8; 32]>)>,
    }

    /// Root replays kept, by response and draw seed.
    const ATTN_REPLAYS_KEPT: usize = 8;

    fn attn_replays() -> &'static std::sync::Mutex<Vec<(([u8; 32], [u8; 32]), std::sync::Arc<AttnReplay>)>> {
        static REPLAYS: OnceLock<std::sync::Mutex<Vec<(([u8; 32], [u8; 32]), std::sync::Arc<AttnReplay>)>>> = OnceLock::new();
        REPLAYS.get_or_init(Default::default)
    }

    fn attn_replay_get(key: &([u8; 32], [u8; 32])) -> Option<std::sync::Arc<AttnReplay>> {
        attn_replays().lock().ok()?.iter().find(|(k, _)| k == key).map(|(_, r)| r.clone())
    }

    fn attn_replay_put(key: ([u8; 32], [u8; 32]), replay: AttnReplay) {
        if let Ok(mut kept) = attn_replays().lock() {
            kept.retain(|(k, _)| *k != key);
            if kept.len() >= ATTN_REPLAYS_KEPT {
                kept.remove(0);
            }
            kept.push((key, std::sync::Arc::new(replay)));
        }
    }

    fn attn_replay_drop(key: &([u8; 32], [u8; 32])) -> bool {
        attn_replays().lock().map(|mut kept| {
            let n = kept.len();
            kept.retain(|(k, _)| k != key);
            kept.len() != n
        }).unwrap_or(false)
    }

    /// The attention opening of the draw of `seed` at the phase of `path`, `prev` the partials of the
    /// previous phase, checked as the node checks it. A phase after the root reuses the root replay
    /// when it is kept, and replays again if that fails.
    #[allow(clippy::too_many_arguments)]
    fn open_attention(
        gguf: &str,
        gpu: usize,
        m: &crate::trace::TierManifest,
        trace: &crate::trace::ResponseTrace,
        seed: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
        path: &[u64],
        prev: Option<&[u8]>,
    ) -> Result<Vec<u8>, String> {
        match open_attention_with(gguf, gpu, m, trace, seed, response_txid, index, path, prev, true) {
            Err(e) if !path.is_empty() && attn_replay_drop(&(response_txid, *seed)) => {
                log::warn!("Trace: attention phase {path:?} from the kept replay failed ({e}); replaying");
                open_attention_with(gguf, gpu, m, trace, seed, response_txid, index, path, prev, false)
            }
            r => r,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn open_attention_with(
        gguf: &str,
        gpu: usize,
        m: &crate::trace::TierManifest,
        trace: &crate::trace::ResponseTrace,
        seed: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
        path: &[u64],
        prev: Option<&[u8]>,
        reuse: bool,
    ) -> Result<Vec<u8>, String> {
        use crate::trace_seq::{attn_opening, draw_attn, seq_response_ctx};
        use keryx_verifiable_inference::attn_blocks::{encode_partials, partials_root, pick_partials, pick_pruned_partials, PrunedTree};
        use keryx_verifiable_inference::chain::{attn_query, verify_attn_phase};
        let rec = &trace.record;
        let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
        if crate::trace_dsv41::draw_comp_attn(m, rec, seed).is_some() {
            return open_comp_attention(gguf, gpu, m, trace, seed, response_txid, index, path, prev);
        }
        let mut d = draw_attn(m, rec, seed).ok_or("no attention draw")?;
        let key = (response_txid, *seed);
        let kept = (reuse && !path.is_empty()).then(|| attn_replay_get(&key)).flatten();
        if let Some((dsa, leaf)) = d.dsa {
            let w = (d.t as u32, leaf);
            let bytes = match kept.as_deref().and_then(|r| r.caps.get(&w).cloned()) {
                Some(b) => b,
                None => replay_captures(gguf, gpu, m, trace, &[w])?.remove(&w).ok_or("no selection capture")?,
            };
            d.keep = Some(keryx_verifiable_inference::chain::dsa_attended(&dsa, d.t, &bytes).ok_or("selection out of shape")?);
        }
        let wanted = d.captures(path).ok_or("no attention captures")?;
        let plans = d.spans(m, rec.n_pos as u64, path).ok_or("no attention spans")?;
        let from_kept = kept.as_deref().and_then(|r| spans_from(&r.spans, &plans).map(|spans| (r, spans)));
        let (caps, spans) = match from_kept {
            Some((r, spans)) => {
                let missing: Vec<(u32, u32)> = wanted.iter().copied().filter(|w| !r.caps.contains_key(w)).collect();
                let mut caps: crate::trace::Captures = wanted.iter().filter_map(|w| r.caps.get(w).map(|b| (*w, b.clone()))).collect();
                if !missing.is_empty() {
                    caps.extend(replay_captures(gguf, gpu, m, trace, &missing)?);
                }
                log::info!("Trace: attention phase {path:?} from the kept replay ({} capture(s) replayed)", missing.len());
                (caps, spans)
            }
            None => (replay_captures(gguf, gpu, m, trace, &wanted)?, replay_spans(gguf, gpu, trace, &plans)?),
        };
        let full = attn_opening(m, rec, seq, index, &d, &caps, &spans, response_txid, path, prev).map_err(|e| format!("{e} (slot {}, head {}, t {}, path {path:?})", d.slot, d.head, d.t))?;
        let ctx = m.chain.ok_or("no stage-2 context")?;
        let (tier, resp) = (m.tier_ctx(index), seq_response_ctx(rec, seq));
        let parent_root = prev.and_then(|b| partials_root(b, d.dv));
        let verify = |op: &keryx_verifiable_inference::opening::AttnOpening| verify_attn_phase(&tier, &ctx, &resp, seed, path, parent_root.as_ref(), op);
        let rel = matches!(m.entry(ctx.layer_base as u64 + d.layer).chain, keryx_verifiable_inference::manifest::Chain::Layer(ll) if ll.rel.is_some());
        let op = if d.leaf(path) {
            full
        } else if rel {
            let check = |p: &[keryx_verifiable_inference::attn::Partial]| verify(&d.phase_fields(&full, path, encode_partials(p))).is_ok();
            let partials = keryx_verifiable_inference::chain::rel_children_partials(&tier, &ctx, &resp, seed, &full, path, check)
                .map_err(|e| format!("relative partials {e:?}"))?
                .ok_or_else(|| format!("no partials verify at layer {}, position {}, path {path:?}", d.layer, d.t))?;
            d.phase_fields(&full, path, partials)
        } else {
            let (q, scale) = attn_query(&tier, &ctx, &resp, seed, &full).map_err(|e| format!("attention query {e:?}"))?;
            let (keys, values) = d.rows(&full, path).ok_or("no cache rows")?;
            let p0 = d.node(path).ok_or("no node")?.0;
            let check = |p: &[keryx_verifiable_inference::attn::Partial]| verify(&d.phase_fields(&full, path, encode_partials(p))).is_ok();
            let partials = match &d.keep {
                Some(k) => pick_pruned_partials(&q, scale, &keys, &values, p0, &PrunedTree { tree: d.tree, keep: k }, path, check),
                None => pick_partials(&q, scale, &keys, &values, p0, &d.tree, path, check),
            }
            .ok_or_else(|| format!("no partials verify at layer {}, position {}, path {path:?}", d.layer, d.t))?;
            d.phase_fields(&full, path, partials)
        };
        verify(&op).map_err(|e| format!("attention phase {e:?} at layer {}, position {}, path {path:?}", d.layer, d.t))?;
        if path.is_empty() && !d.leaf(path) {
            let spans = plans.iter().zip(spans).map(|(p, c)| (*p, c.bytes, c.cvs)).collect();
            let mut caps = caps;
            if let Some(anchors) = d.leaf_captures(ATTN_LEAF_ANCHORS).and_then(|w| prefetched_caps(&w)).filter(|a| crate::trace::captures_match(rec, a)) {
                caps.extend(anchors);
            }
            attn_replay_put(key, AttnReplay { caps, spans });
        }
        let body = op.encode();
        if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
            return Err(format!("attention opening of {} B over the cap (path {path:?}; {})", body.len(), attn_size_breakdown(&op, body.len())));
        }
        Ok(body)
    }

    /// Bytes each field of an attention opening takes, largest first. VERBATIM upstream H18.
    fn attn_size_breakdown(op: &keryx_verifiable_inference::opening::AttnOpening, total: usize) -> String {
        use keryx_verifiable_inference::opening::AttnOpening;
        let without = |f: &dyn Fn(&mut AttnOpening)| {
            let mut o = op.clone();
            f(&mut o);
            total.saturating_sub(o.encode().len())
        };
        #[rustfmt::skip]
        let mut parts: Vec<(&str, usize)> = vec![
            ("kcache", without(&|o| o.kcache = Default::default())),
            ("vcache", without(&|o| o.vcache = Default::default())),
            ("partials", without(&|o| o.partials.clear())),
            ("parent", without(&|o| { o.parent.clear(); o.parent_path.clear(); })),
            ("sel", without(&|o| o.sel = None)),
            ("rel", without(&|o| o.rel = None)),
            ("q", without(&|o| o.q.clear())),
            ("absorb", without(&|o| o.absorb.clear())),
            ("anchor", without(&|o| { o.anchor_k.clear(); o.anchor_v.clear(); o.anchor_pos_path.clear(); })),
            ("norms", without(&|o| o.norms.clear())),
            ("out", without(&|o| o.out = Default::default())),
            ("lse", without(&|o| o.lse = Default::default())),
            ("entries", without(&|o| { o.layer = Default::default(); o.q_entry = Default::default(); o.o_entry = Default::default(); })),
            ("pos_path", without(&|o| o.pos_path.clear())),
        ];
        parts.sort_by(|a, b| b.1.cmp(&a.1));
        parts.iter().filter(|p| p.1 > 0).map(|(n, b)| format!("{n} {b}")).collect::<Vec<_>>().join(", ")
    }

    /// The compressed attention opening of the draw of `seed` at the phase of `path`, `prev` the
    /// partials of the previous phase, checked as the node checks it.
    #[allow(clippy::too_many_arguments)]
    fn open_comp_attention(
        gguf: &str,
        gpu: usize,
        m: &crate::trace::TierManifest,
        trace: &crate::trace::ResponseTrace,
        seed: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
        path: &[u64],
        prev: Option<&[u8]>,
    ) -> Result<Vec<u8>, String> {
        use crate::trace_dsv41::{comp_attn_opening, comp_attn_step, draw_comp_attn};
        let rec = &trace.record;
        let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
        let mut d = draw_comp_attn(m, rec, seed).ok_or("no attention draw")?;
        let key = (response_txid, *seed);
        let kept = (!path.is_empty()).then(|| attn_replay_get(&key)).flatten();
        if let Some(l) = d.sel_leaf {
            let w = (d.t as u32, l);
            let bytes = match kept.as_deref().and_then(|r| r.caps.get(&w).cloned()) {
                Some(b) => b,
                None => replay_captures(gguf, gpu, m, trace, &[w])?.remove(&w).ok_or("no selection capture")?,
            };
            d = d.with_sel(&bytes).ok_or("selection out of shape")?;
        }
        let wanted = d.captures(path).ok_or("no attention captures")?;
        let plans = d.spans(m, rec.n_pos as u64, path).ok_or("no attention spans")?;
        let from_kept = kept.as_deref().and_then(|r| spans_from(&r.spans, &plans).map(|spans| (r, spans)));
        let mut cover = None;
        let (caps, spans) = match from_kept {
            Some((r, spans)) => {
                let missing: Vec<(u32, u32)> = wanted.iter().copied().filter(|w| !r.caps.contains_key(w)).collect();
                let mut caps: crate::trace::Captures = wanted.iter().filter_map(|w| r.caps.get(w).map(|b| (*w, b.clone()))).collect();
                if !missing.is_empty() {
                    caps.extend(replay_captures(gguf, gpu, m, trace, &missing)?);
                }
                log::info!("Trace: attention phase {path:?} from the kept replay ({} capture(s) replayed)", missing.len());
                (caps, spans)
            }
            None => {
                let caps = replay_captures_all(gguf, gpu, m, trace, &wanted)?;
                // the root reads spans wide enough for every later phase
                let wide = (path.is_empty() && !d.leaf(path)).then(|| d.cover(m, rec.n_pos as u64)).flatten();
                let wide = wide.and_then(|c| replay_spans(gguf, gpu, trace, &c).ok().map(|s| c.into_iter().zip(s).map(|(p, c)| (p, c.bytes, c.cvs)).collect::<Vec<_>>()));
                match wide.as_ref().and_then(|w| spans_from(w, &plans)) {
                    Some(spans) => {
                        cover = wide;
                        (caps, spans)
                    }
                    None => (caps, replay_spans(gguf, gpu, trace, &plans)?),
                }
            }
        };
        let full = comp_attn_opening(m, rec, seq, index, &d, &caps, &spans, response_txid, path, prev)?;
        let ctx = m.chain.ok_or("no stage-2 context")?;
        let parent_root = prev.and_then(|b| keryx_verifiable_inference::attn_blocks::partials_root(b, d.a.head_dim as usize));
        let op = comp_attn_step(&m.tier_ctx(index), &ctx, &crate::trace_seq::seq_response_ctx(rec, seq), seed, &d, &full, &caps, path, parent_root.as_ref())?;
        if let Some(spans) = cover {
            let mut caps = caps;
            if let Some(anchors) = d.leaf_captures(COMP_LEAF_ANCHORS).and_then(|w| prefetched_caps(&w)).filter(|a| crate::trace::captures_match(rec, a)) {
                caps.extend(anchors);
            }
            attn_replay_put(key, AttnReplay { caps, spans });
        }
        let body = op.encode();
        if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
            return Err(format!("compressed attention opening of {} B over the cap", body.len()));
        }
        Ok(body)
    }

    /// Leaf anchors of a compressed attention point captured with its opening, at most.
    const COMP_LEAF_ANCHORS: usize = 64;

    /// Most anchor captures of the leaf phases one opening replays ahead.
    const ATTN_LEAF_ANCHORS: usize = 32_768;

    /// The recurrent opening of the draw of `seed`, checked as the node checks it.
    #[allow(clippy::too_many_arguments)]
    fn open_recurrent(
        gguf: &str,
        gpu: usize,
        m: &TierManifest,
        trace: &ResponseTrace,
        seed: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
    ) -> Result<Vec<u8>, String> {
        use crate::trace_seq::{draw_recur, recur_opening, seq_response_ctx};
        let rec = &trace.record;
        let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
        let d = draw_recur(m, rec, seed).ok_or("no recurrent draw")?;
        let caps = replay_captures(gguf, gpu, m, trace, &d.captures())?;
        let plans = d.spans(m, rec.n_pos as u64).ok_or("no recurrent spans")?;
        let spans = replay_spans(gguf, gpu, trace, &plans)?;
        let op = recur_opening(m, rec, seq, index, &d, &caps, &spans, response_txid)?;
        let ctx = m.chain.ok_or("no stage-2 context")?;
        keryx_verifiable_inference::recur::verify_recur_point(&m.tier_ctx(index), &ctx, &seq_response_ctx(rec, seq), seed, &op)
            .map_err(|e| format!("recurrent point {e:?} at layer {}, segment {}", d.layer, d.segment))?;
        let body = op.encode();
        if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
            return Err(format!("recurrent opening of {} B over the cap", body.len()));
        }
        Ok(body)
    }

    /// Replays a stage-2 response once for every leaf the draw of `seed` opens and builds its trace
    /// and residual openings.
    #[allow(clippy::too_many_arguments)]
    fn open_chain(
        gguf: &str,
        gpu: usize,
        m: &TierManifest,
        pctx: &keryx_verifiable_inference::prefix::PrefixCtx,
        trace: &ResponseTrace,
        seed: &[u8; 32],
        request_hash: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
    ) -> Result<(Vec<u8>, Vec<u8>), String> {
        use crate::trace::{chain_opening, draw_chain};
        use keryx_verifiable_inference::opening::MAX_BODY_LEN;
        let rec = &trace.record;
        let d = draw_chain(m, pctx, rec, seed).ok_or("no stage-2 draw")?;
        let caps = replay_captures(gguf, gpu, m, trace, &d.captures(m.n_products as u64))?;
        let (mut o, mut r) = chain_opening(m, pctx, rec, &trace.tokens, seed, request_hash, response_txid, &d, &caps, index)
            .ok_or_else(|| "no stage-2 opening".to_string())?;
        o.roots = trace.seq.as_ref().map(|seq| (rec.trace_root, seq.root));
        r.roots = o.roots;
        let resid = r.encode();
        let body = o.encode();
        // H18: the trace opening itself may exceed the cap; it is then sent in parts (`chain_parts`).
        if resid.len() + SEEDED_OVERHEAD > MAX_BODY_LEN {
            return Err(format!("residual opening of {} B over the cap", resid.len()));
        }
        let ctx = m.chain.ok_or("no stage-2 context")?;
        crate::trace::verify_chain_opening(&m.tier_ctx(index), &ctx, pctx, rec, seed, request_hash, &body, &resid)
            .map_err(|e| format!("stage-2 opening fails its own check: {e}; draw {:?}", d.points))?;
        Ok((body, resid))
    }

    /// Every opening of a stage-2 response: the trace opening (whole or in parts), the attention
    /// and recurrent ones under the attention rule when the tier has such layers, the selection,
    /// compressed-row and n-gram ones of the tiers that have them, the decision one of a decision
    /// tier, then the residual one. Upstream H18 `open_pieces`.
    #[allow(clippy::too_many_arguments)]
    fn open_pieces(
        gguf: &str,
        gpu: usize,
        m: &TierManifest,
        pctx: &keryx_verifiable_inference::prefix::PrefixCtx,
        trace: &ResponseTrace,
        seed: &[u8; 32],
        request_hash: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
        decision: Option<keryx_verifiable_inference::decision::DecisionCtx>,
    ) -> Result<Vec<Vec<u8>>, String> {
        open_pieces_indexed(gguf, gpu, m, pctx, trace, seed, request_hash, response_txid, index, decision).map(|(bodies, _)| bodies)
    }

    /// The pieces themselves (upstream first-contact `open_pieces_with`).
    #[allow(clippy::too_many_arguments)]
    fn open_pieces_with(
        gguf: &str,
        gpu: usize,
        m: &TierManifest,
        pctx: &keryx_verifiable_inference::prefix::PrefixCtx,
        trace: &ResponseTrace,
        seed: &[u8; 32],
        request_hash: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
        decision: Option<keryx_verifiable_inference::decision::DecisionCtx>,
    ) -> Result<(Vec<Vec<u8>>, Option<usize>), String> {
        let (body, resid) = open_chain(gguf, gpu, m, pctx, trace, seed, request_hash, response_txid, index)?;
        let mut bodies = chain_parts(body)?;
        let mut attn_at = None;
        if trace.seq.is_some() {
            attn_at = Some(bodies.len());
            bodies.push(open_attention(gguf, gpu, m, trace, seed, response_txid, index, &[], None)?);
            if m.chain.is_some_and(|c| c.n_recur > 0) {
                bodies.push(open_recurrent(gguf, gpu, m, trace, seed, response_txid, index)?);
            }
        }
        if trace.seq.is_some() && m.chain.is_some_and(|c| c.n_sel > 0) {
            bodies.extend(open_selection(gguf, gpu, m, trace, seed, response_txid, index)?);
        }
        if trace.seq.is_some() && m.chain.is_some_and(|c| c.n_comp > 0) {
            bodies.push(open_comp(gguf, gpu, m, trace, seed, response_txid, index)?);
        }
        if trace.seq.is_some() && m.chain.is_some_and(|c| c.n_engram > 0) {
            bodies.push(open_engram(gguf, gpu, m, trace, seed, response_txid, index)?);
        }
        if let Some(d) = decision {
            bodies.push(open_decision(gguf, gpu, m, trace, &d, seed, response_txid)?);
        }
        bodies.push(resid);
        Ok((bodies, attn_at))
    }

    /// [`open_pieces`], with the index of the attention piece among the bodies (diagnostics only).
    #[allow(clippy::too_many_arguments)]
    fn open_pieces_indexed(
        gguf: &str,
        gpu: usize,
        m: &TierManifest,
        pctx: &keryx_verifiable_inference::prefix::PrefixCtx,
        trace: &ResponseTrace,
        seed: &[u8; 32],
        request_hash: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
        decision: Option<keryx_verifiable_inference::decision::DecisionCtx>,
    ) -> Result<(Vec<Vec<u8>>, Option<usize>), String> {
        // Upstream first-contact `open_pieces`: replay once ahead for everything the pieces will
        // ask for, and fall back to piece-by-piece replays when an opening built from it fails.
        let prefetch = prefetch_opening(gguf, gpu, m, pctx, trace, seed, decision.as_ref());
        let used = PREFETCH.with(|p| p.borrow().is_some());
        match open_pieces_with(gguf, gpu, m, pctx, trace, seed, request_hash, response_txid, index, decision) {
            // Ours: an opening that yielded the card to a live request is not replayed again here.
            Err(e) if used && e != crate::inference_coord::OPENING_YIELD_ERR => {
                drop(prefetch);
                log::warn!("Trace: opening from the single-pass replay failed ({e}); replaying piece by piece");
                open_pieces_with(gguf, gpu, m, pctx, trace, seed, request_hash, response_txid, index, decision)
            }
            r => r,
        }
    }

    /// The selection opening of the draw of `seed`, checked as the node checks it. Upstream H18.
    fn open_selection(
        gguf: &str,
        gpu: usize,
        m: &TierManifest,
        trace: &ResponseTrace,
        seed: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
    ) -> Result<Vec<Vec<u8>>, String> {
        use crate::trace_seq::{draw_sel, sel_opening, seq_response_ctx};
        let rec = &trace.record;
        let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
        if m.chain.is_some_and(|c| c.n_comp > 0) {
            return open_comp_sel(gguf, gpu, m, trace, seed, response_txid, index).map(|b| vec![b]);
        }
        let d = draw_sel(m, rec, seed).ok_or("no selection draw")?;
        let mut caps = crate::trace::Captures::new();
        if let Some(t) = d.t {
            caps = replay_captures_all(gguf, gpu, m, trace, &d.head_captures())?;
            let sel = caps.get(&(t as u32, d.sel_leaf)).ok_or("no selection capture")?.clone();
            caps.extend(replay_captures_all(gguf, gpu, m, trace, &d.member_captures(seed, &sel).ok_or("selection out of shape")?)?);
        }
        let op = sel_opening(m, rec, seq, index, &d, seed, &caps, response_txid)?;
        let ctx = m.chain.ok_or("no stage-2 context")?;
        let (tier, resp) = (m.tier_ctx(index), seq_response_ctx(rec, seq));
        keryx_verifiable_inference::dsa::verify_sel_point(&tier, &ctx, &resp, seed, &op)
            .map_err(|e| format!("selection point {e:?} at layer {}, position {:?}", d.layer, d.t))?;
        let parts = op
            .split(keryx_verifiable_inference::opening::MAX_BODY_LEN - SEEDED_OVERHEAD)
            .ok_or_else(|| format!("selection opening of {} B cannot be split under the cap", op.encode().len()))?;
        for p in &parts {
            keryx_verifiable_inference::dsa::verify_sel_point(&tier, &ctx, &resp, seed, p)
                .map_err(|e| format!("selection half {e:?} at layer {}", d.layer))?;
        }
        Ok(parts.iter().map(|p| p.encode()).collect())
    }

    /// The n-gram residual opening of the draw of `seed`, checked as the node checks it.
    fn open_engram(
        gguf: &str,
        gpu: usize,
        m: &crate::trace::TierManifest,
        trace: &crate::trace::ResponseTrace,
        seed: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
    ) -> Result<Vec<u8>, String> {
        use crate::trace_dsv41::{draw_engram, engram_opening};
        let rec = &trace.record;
        let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
        let d = draw_engram(m, rec, seed).ok_or("no n-gram draw")?;
        let caps = replay_captures_all(gguf, gpu, m, trace, &d.captures(m.n_products as u64, &m.chain.ok_or("no chain context")?))?;
        let op = engram_opening(m, rec, seq, index, &d, &caps, response_txid)?;
        let ctx = m.chain.ok_or("no stage-2 context")?;
        keryx_verifiable_inference::engram::verify_engram_point(&m.tier_ctx(index), &ctx, &crate::trace_seq::seq_response_ctx(rec, seq), seed, &op)
            .map_err(|e| format!("n-gram point {e:?} at layer {}, position {}", d.layer, d.t))?;
        let body = op.encode();
        if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
            return Err(format!("n-gram opening of {} B over the cap", body.len()));
        }
        Ok(body)
    }

    /// The two-level selection opening of the draw of `seed`, checked as the node checks it. Upstream H18.
    fn open_comp_sel(
        gguf: &str,
        gpu: usize,
        m: &TierManifest,
        trace: &ResponseTrace,
        seed: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
    ) -> Result<Vec<u8>, String> {
        use crate::trace_dsv41::{comp_sel_opening, draw_comp_sel};
        let rec = &trace.record;
        let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
        let d = draw_comp_sel(m, rec, seed).ok_or("no selection draw")?;
        let caps = replay_captures_all(gguf, gpu, m, trace, &d.captures())?;
        let spans = match d.t {
            Some(t) => {
                let sel = caps.get(&(t as u32, d.sel_leaf)).ok_or("no selection capture")?;
                let plans = d.spans(m, rec.n_pos as u64, seed, sel).ok_or("selection out of shape")?;
                if plans.is_empty() {
                    Vec::new()
                } else {
                    replay_spans(gguf, gpu, trace, &plans)?
                }
            }
            None => Vec::new(),
        };
        let op = comp_sel_opening(m, rec, seq, &d, seed, &caps, &spans, response_txid)?;
        let ctx = m.chain.ok_or("no stage-2 context")?;
        keryx_verifiable_inference::dsv41::verify_comp_sel_point(&m.tier_ctx(index), &ctx, &crate::trace_seq::seq_response_ctx(rec, seq), seed, &op)
            .map_err(|e| format!("selection point {e:?} at layer {}, position {:?}", d.layer, d.t))?;
        let body = op.encode();
        if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
            return Err(format!("selection opening of {} B over the cap", body.len()));
        }
        Ok(body)
    }

    /// The compressed row opening of the draw of `seed`, checked as the node checks it. Upstream H18.
    fn open_comp(
        gguf: &str,
        gpu: usize,
        m: &TierManifest,
        trace: &ResponseTrace,
        seed: &[u8; 32],
        response_txid: [u8; 32],
        index: &crate::pom::WeightIndex,
    ) -> Result<Vec<u8>, String> {
        use crate::trace_dsv41::{comp_opening, draw_comp};
        let rec = &trace.record;
        let seq = trace.seq.as_ref().ok_or("no sequence leaves")?;
        let d = draw_comp(m, rec, seed).ok_or("no compressed row draw")?;
        let caps = replay_captures_all(gguf, gpu, m, trace, &d.captures())?;
        let plans = d.spans(m).ok_or("no compressed row span")?;
        let spans = if plans.is_empty() { Vec::new() } else { replay_spans(gguf, gpu, trace, &plans)? };
        let op = comp_opening(m, rec, seq, index, &d, &caps, &spans, response_txid)?;
        let ctx = m.chain.ok_or("no stage-2 context")?;
        keryx_verifiable_inference::dsv41::verify_comp_point(&m.tier_ctx(index), &ctx, &crate::trace_seq::seq_response_ctx(rec, seq), seed, &op)
            .map_err(|e| format!("compressed row point {e:?} at layer {}, block {:?}", d.layer, d.k))?;
        let body = op.encode();
        if body.len() + SEEDED_OVERHEAD > keryx_verifiable_inference::opening::MAX_BODY_LEN {
            return Err(format!("compressed row opening of {} B over the cap", body.len()));
        }
        Ok(body)
    }

    /// Replays the head outputs of a decision response and builds its decision opening.
    fn open_decision(
        gguf: &str,
        gpu: usize,
        m: &crate::trace::TierManifest,
        trace: &crate::trace::ResponseTrace,
        dctx: &keryx_verifiable_inference::decision::DecisionCtx,
        seed: &[u8; 32],
        response_txid: [u8; 32],
    ) -> Result<Vec<u8>, String> {
        let rec = &trace.record;
        let leaf = 2 * dctx.head_rank + 1;
        let width = 4 * m.entry(dctx.head_rank as u64).m as usize;
        let positions = crate::trace::decision_positions(&trace.tokens, rec.n_prompt, dctx);
        let mut ys = Vec::with_capacity(positions.len());
        for group in positions.chunks(crate::trace::REPLAY_MAX_CAPTURES) {
            let caps: Vec<(u32, u32)> = group.iter().map(|&t| (t, leaf)).collect();
            match prefetched_caps(&caps) {
                Some(got) => ys.extend(caps.iter().map(|c| got[c].clone())),
                None => {
                    crate::inference_coord::opening_yield_point()?;
                    ys.extend(llama_engine::replay_multi(gguf, gpu, &trace.tokens, rec.n_prompt, &caps, width)?)
                }
            }
        }
        crate::trace::decision_opening(m, trace, dctx, seed, response_txid, &ys)
    }

    /// Stage-2 manifest of `tier` under the rules of a request accepted at the current DAA
    /// (upstream first-contact `self_check_manifest`): from the H19 gate the output role feeds.
    fn self_check_manifest(tier: u8, attention: bool) -> Option<TierManifest> {
        let mut m = if attention { TierManifest::for_attn(tier)? } else { TierManifest::for_chain(tier)? };
        if let Some(c) = &mut m.chain {
            c.output_role_feed = chain_era_daa() >= crate::pom::h19_activation_daa();
        }
        Some(m)
    }

    /// Highest DAA this process has seen (upstream `pom_gpu::era_daa`): the CUDA mining loop's on
    /// the NVIDIA build; elsewhere the highest DAA a client reported (`inference_coord`).
    fn chain_era_daa() -> u64 {
        #[cfg(all(feature = "pom-cuda", not(feature = "pom-opencl"), not(all(target_os = "macos", feature = "pom-metal"))))]
        let mined = crate::pom_gpu::era_daa();
        #[cfg(not(all(feature = "pom-cuda", not(feature = "pom-opencl"), not(all(target_os = "macos", feature = "pom-metal")))))]
        let mined = 0u64;
        mined.max(crate::inference_coord::chain_daa())
    }

    /// Traces a fixed prompt under the stage-2 manifest, then opens and verifies it under two
    /// seeds as the node would. Upstream H18 `chain_self_check`: every piece is checked as the node
    /// checks it while it is built (`open_chain`, `chain_parts`, `open_attention`, …).
    fn chain_self_check(spec: &ModelSpec, gguf: &str, gpu: usize, tier: u8, attention: bool) -> Result<(), String> {
        use crate::trace::{chain_ctx, prefix_tokens, SeqTrace, TraceRecord};
        let m = self_check_manifest(tier, attention).ok_or("no stage-2 manifest")?;
        let (_, pctx) = chain_ctx(tier).ok_or("no stage-2 context")?;
        m.chain.ok_or("no stage-2 context")?;
        let (head, rest) = format_prompt_parts(spec.name, "Reply with one word.").ok_or("no prefix template")?;
        let request_hash: [u8; 32] = std::array::from_fn(|i| (i * 8 + 3) as u8);
        let tokens = prefix_tokens(&pctx, &request_hash);
        let prefix = PromptPrefix { tokens: &tokens, head_tokens: pctx.offset, rest: &rest };
        // Speed of this card with this model for the answer-window check (`crate::deadline`): two
        // prompt-only runs (the bare prompt, and padded to 2048 positions) give the fixed cost and
        // the prompt speed, a run that generates up to 32 tokens the generation speed.
        if crate::deadline::timing_runs() {
            let timed = |head: &str, rest: &str, max_tokens: usize, min_prompt: u32| {
                let p = PromptPrefix { tokens: &tokens, head_tokens: pctx.offset, rest };
                let started = std::time::Instant::now();
                llama_engine::generate_traced(gguf, gpu, head, Some(p), max_tokens, min_prompt, 0)
                    .map(|g| (g.n_prompt, (g.tokens.len() as u32).saturating_sub(g.n_prompt), started.elapsed().as_secs_f64()))
            };
            let counting = format_prompt_parts(spec.name, "Count from 1 to 40, one number per line.");
            // The first traced run of a process pays one-time set-up: the short run is timed twice
            // and the quicker one counts.
            let first = timed(&head, &rest, 0, 0);
            let short = match (first, timed(&head, &rest, 0, 0)) {
                (Ok(a), Ok(b)) => Ok(if b.2 < a.2 { b } else { a }),
                (_, b) => b,
            };
            // `KERYX_TRACE_TIMING_PAD` (engine work): positions of the long timing run.
            let pad = std::env::var("KERYX_TRACE_TIMING_PAD").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|v| (512..=30_000).contains(v)).unwrap_or(2048);
            let runs = (short, timed(&head, &rest, 0, pad), counting.map(|(h, r)| timed(&h, &r, 32, 0)));
            match runs {
                (Ok((n0, 0, t0)), Ok((n1, 0, t1)), gen) => {
                    let gen = gen.and_then(Result::ok);
                    log::info!("Trace '{}': GPU {} timing runs: {} positions in {:.2} s, {} in {:.2} s, generation {:?}", spec.name, gpu, n0, t0, n1, t1, gen);
                    match crate::deadline::fit(n0, t0, n1, t1, gen) {
                        Some(r) => {
                            crate::deadline::calibrate(gpu, &spec.model_id, r);
                            log::info!(
                                "Trace '{}': GPU {} reads {:.0} prompt positions per second and writes {} ({:.2} s per run before the first position)",
                                spec.name,
                                gpu,
                                1.0 / r.prompt.max(1e-9),
                                r.generated.map_or("an unmeasured number of tokens".to_string(), |g| format!("{:.1} tokens per second", 1.0 / g.max(1e-9))),
                                r.fixed
                            );
                        }
                        None => log::warn!("Trace '{}': timing runs on GPU {} gave no usable speed — it is learned from requests", spec.name, gpu),
                    }
                }
                (a, b, _) => log::warn!(
                    "Trace '{}': timing runs failed on GPU {} ({:?} / {:?}) — speed is learned from requests",
                    spec.name, gpu, a.err(), b.err()
                ),
            }
        }
        let started = std::time::Instant::now();
        let g = llama_engine::generate_traced(gguf, gpu, &head, Some(prefix), 4, 0, 0).map_err(|e| format!("{e:?}"))?;
        crate::deadline::observe(gpu, &spec.model_id, g.n_prompt, (g.tokens.len() as u32).saturating_sub(g.n_prompt), started.elapsed().as_secs_f64());
        let (lo, hi) = (pctx.offset as usize, pctx.offset as usize + tokens.len());
        if g.tokens.get(lo..hi) != Some(tokens.as_slice()) {
            return Err("the fed prompt does not carry the request prefix".to_string());
        }
        let record = TraceRecord::new_chain(&m, g.n_prompt, g.ubatch, g.leaves, &g.tokens).ok_or("incomplete stage-2 trace")?;
        let seq = match (attention, g.seq) {
            (true, Some(leaves)) => Some(SeqTrace::new(leaves).ok_or("empty sequence leaves")?),
            (true, None) => return Err("no sequence leaves".to_string()),
            (false, _) => None,
        };
        let trace = ResponseTrace { record, tokens: g.tokens, seq };
        let index = weight_index(spec, gguf, gpu).ok_or("no possession index")?;
        for seed in [[0x11u8; 32], [0x77u8; 32]] {
            open_pieces(gguf, gpu, &m, &pctx, &trace, &seed, &request_hash, [0u8; 32], index.get(), None)?;
        }
        let extra = extra_self_check_seeds();
        let mut node_refused = 0usize;
        let mut chat_failed: Vec<String> = Vec::new();
        for (i, seed) in extra.iter().enumerate() {
            match open_pieces(gguf, gpu, &m, &pctx, &trace, seed, &request_hash, [0u8; 32], index.get(), None) {
                Ok(_) => {}
                // keryx-node v1.6.9 `chain::verify_loop_feed` accepts only ROLE_PRODUCT down products
                // at the expert and dense sites of a split-FFN layer, so a residual draw on those
                // sites of a TRIMMED last layer (its products are ROLE_OUTPUT) is refused whatever
                // the miner opens. Counted here, never hidden: every other failure still fails.
                Err(e) if e.contains("residual point: Manifest") && split_last_layer_site(m.chain.as_ref(), seed) => {
                    node_refused += 1;
                    log::warn!("Trace '{}': extra seed {i} draws a last-layer split-FFN site the node's verifier refuses ({e})", spec.name);
                }
                Err(e) if std::env::var("KERYX_TRACE_SELF_CHECK_KEEP_GOING").is_ok_and(|v| v.trim() == "1") => {
                    log::warn!("Trace '{}': extra seed {i} FAILS on GPU {}: {e}", spec.name, gpu);
                    chat_failed.push(format!("{i}: {e}"));
                }
                Err(e) => return Err(format!("extra seed {i}: {e}")),
            }
            if (i + 1) % 25 == 0 || i + 1 == extra.len() {
                log::info!(
                    "Trace '{}': {} of {} extra self-check seeds done on GPU {} ({} refused by the node's last-layer rule)",
                    spec.name, i + 1, extra.len(), gpu, node_refused
                );
            }
        }
        if !chat_failed.is_empty() {
            return Err(format!("{} of {} extra seeds failed, first {}", chat_failed.len(), extra.len(), chat_failed[0]));
        }
        Ok(())
    }

    /// Extra audit seeds for the self-check (`KERYX_TRACE_SELF_CHECK_EXTRA=<n>`, at most 5000):
    /// an opening draws only two product points, so qualifying a model on new hardware runs the
    /// same check under many more seeds. Off by default; start-up time grows with `n`.
    fn extra_self_check_seeds() -> Vec<[u8; 32]> {
        let n = std::env::var("KERYX_TRACE_SELF_CHECK_EXTRA").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0).min(5000);
        (0..n).map(|i| *blake3::hash(format!("keryx self-check seed {i}").as_bytes()).as_bytes()).collect()
    }

    /// Whether the residual draw of `seed` lands on the expert or dense site of the trimmed last
    /// layer of a split-FFN model (see the note in `chain_self_check`).
    fn split_last_layer_site(ctx: Option<&keryx_verifiable_inference::chain::ChainCtx>, seed: &[u8; 32]) -> bool {
        use keryx_verifiable_inference::{chain, draw};
        let Some(ctx) = ctx.filter(|c| c.n_moe_out > 0 && c.trim_last && c.n_layers > 0) else { return false };
        let d = draw::point(seed, chain::RESID_POINT);
        let sel = chain::resid_site(d[1], 3 * ctx.n_layers as u64);
        sel / 3 == ctx.n_layers as u64 - 1 && sel % 3 != 0
    }

    /// The fixed decision request of the decision self-check (upstream H18 `decision_self_check`).
    fn self_check_decision_request() -> keryx_verifiable_inference::decision::DecisionRequest {
        use keryx_verifiable_inference::decision::{DecisionOption, DecisionRequest, QuestionType};
        DecisionRequest {
            kind: QuestionType::Choice,
            state: "The kettle is boiling and the tea bags are on the counter.".into(),
            instructions: "What should happen next?".into(),
            options: vec![
                DecisionOption { key: "pour".into(), description: "pour the water over a tea bag".into() },
                DecisionOption { key: "wait".into(), description: "wait an hour".into() },
            ],
        }
    }

    /// Answers a fixed decision request, then opens and verifies it under two seeds as the node
    /// would. Upstream H18 `decision_self_check` (the once-per-engine bookkeeping is `arm_trace`'s).
    fn decision_self_check(
        spec: &ModelSpec,
        gguf: &str,
        gpu: usize,
        tier: u8,
        attention: bool,
        dctx: keryx_verifiable_inference::decision::DecisionCtx,
    ) -> Result<(), String> {
        use crate::trace::chain_ctx;
        use keryx_verifiable_inference::decision::verify_decision_opening;
        use keryx_verifiable_inference::opening::DecisionOpening;
        let plain = self_check_decision_request().encode();
        let request_hash: [u8; 32] = std::array::from_fn(|i| (i * 8 + 3) as u8);
        let t = Traced { tier, prompt_len: plain.len() as u32, request_hash, chain: true, attention, read_cap: None };
        let started = std::time::Instant::now();
        let (answer, trace) = run_decision(spec, gguf, gpu, &crate::slm::decision_prompt_text(&plain), &t, false).map_err(|e| format!("{e:?}"))?;
        // Speed of this card with this model for the answer-window check (`crate::deadline`): the
        // run above and one with a long state give the fixed cost and the prompt speed.
        if crate::deadline::timing_runs() {
            // The self-check's run above may have paid one-time set-up: the short request is
            // timed again.
            let again = std::time::Instant::now();
            let short = match run_decision(spec, gguf, gpu, &crate::slm::decision_prompt_text(&plain), &t, false) {
                Ok((_, tr)) => (tr.record.n_prompt, again.elapsed().as_secs_f64().min(started.elapsed().as_secs_f64())),
                Err(_) => (trace.record.n_prompt, started.elapsed().as_secs_f64()),
            };
            let mut long = self_check_decision_request();
            long.state = "The kettle is boiling and the tea bags are on the counter. ".repeat(40);
            let plain = long.encode();
            let lt = Traced { prompt_len: plain.len() as u32, ..t.clone() };
            let started = std::time::Instant::now();
            match run_decision(spec, gguf, gpu, &crate::slm::decision_prompt_text(&plain), &lt, false) {
                Ok((_, tr)) => match crate::deadline::fit(short.0, short.1, tr.record.n_prompt, started.elapsed().as_secs_f64(), None) {
                    Some(r) => {
                        crate::deadline::calibrate(gpu, &spec.model_id, r);
                        log::info!("Trace '{}': GPU {} reads {:.0} prompt positions per second ({:.2} s per run before the first position)", spec.name, gpu, 1.0 / r.prompt.max(1e-9), r.fixed);
                    }
                    None => log::warn!("Trace '{}': timing runs on GPU {} gave no usable speed — it is learned from requests", spec.name, gpu),
                },
                Err(e) => log::warn!("Trace '{}': timing run failed on GPU {} ({e:?}) — speed is learned from requests", spec.name, gpu),
            }
        }
        let m = self_check_manifest(tier, attention).ok_or("no stage-2 manifest")?;
        let (_, pctx) = chain_ctx(tier).ok_or("no stage-2 context")?;
        let ctx = m.chain.ok_or("no stage-2 context")?;
        let index = weight_index(spec, gguf, gpu).ok_or("no possession index")?;
        let tier_ctx = m.tier_ctx(index.get());
        let answer_root = trace.record.tokens_root.ok_or("no answer commitment")?;
        if keryx_verifiable_inference::decision::DecisionAnswer::commitment(&answer) != answer_root {
            return Err("the answer does not match its commitment".into());
        }
        for seed in [[0x11u8; 32], [0x77u8; 32]] {
            let bodies = open_pieces(gguf, gpu, &m, &pctx, &trace, &seed, &request_hash, [0u8; 32], index.get(), Some(dctx))?;
            let body = bodies.get(bodies.len().wrapping_sub(2)).and_then(|b| DecisionOpening::decode(b)).ok_or("no decision piece")?;
            verify_decision_opening(&tier_ctx, &ctx, &dctx, &trace.record.response_ctx(), &seed, &answer_root, &body)
                .map_err(|e| format!("decision point ({e:?})"))?;
        }
        let extra = extra_self_check_seeds();
        // `KERYX_TRACE_SELF_CHECK_KEEP_GOING=1`: count failing seeds instead of stopping at the
        // first (qualification statistics); the check still fails at the end if any failed.
        let keep_going = std::env::var("KERYX_TRACE_SELF_CHECK_KEEP_GOING").is_ok_and(|v| v.trim() == "1");
        let mut failed: Vec<String> = Vec::new();
        for (i, seed) in extra.iter().enumerate() {
            let one = (|| -> Result<(), String> {
                let bodies = open_pieces(gguf, gpu, &m, &pctx, &trace, seed, &request_hash, [0u8; 32], index.get(), Some(dctx))?;
                let body = bodies.get(bodies.len().wrapping_sub(2)).and_then(|b| DecisionOpening::decode(b)).ok_or("no decision piece")?;
                verify_decision_opening(&tier_ctx, &ctx, &dctx, &trace.record.response_ctx(), seed, &answer_root, &body)
                    .map_err(|e| format!("decision point ({e:?})"))
            })();
            if let Err(e) = one {
                if !keep_going {
                    return Err(format!("extra seed {i}: {e}"));
                }
                log::warn!("Trace '{}': extra seed {i} FAILS on GPU {}: {e}", spec.name, gpu);
                failed.push(format!("{i}: {e}"));
            }
            if (i + 1) % 25 == 0 || i + 1 == extra.len() {
                log::info!("Trace '{}': {} of {} extra self-check seeds done on GPU {} ({} failed)", spec.name, i + 1, extra.len(), gpu, failed.len());
            }
        }
        if !failed.is_empty() {
            return Err(format!("{} of {} extra seeds failed, first {}", failed.len(), extra.len(), failed[0]));
        }
        Ok(())
    }

    /// Runs the last layer of the engine over every row, for the models traced that way
    /// (upstream H18 `arm_trace`: `models::full_last_layer` → `llama_engine::set_full_last`).
    #[cfg(not(feature = "pom-opencl"))]
    fn arm_full_last(spec: &ModelSpec, gguf: &str, gpu: usize) -> Result<(), String> {
        if crate::models::full_last_layer(&spec.model_id) {
            llama_engine::set_full_last(gguf, gpu, true).map_err(|e| format!("full last layer unavailable ({e})"))?;
        }
        Ok(())
    }

    /// The Vulkan trace engine has no full-last-layer switch and needs none: its llama.cpp pin
    /// (d812350-h15) always runs the last layer over every row. For the H18 models whose last
    /// layer the CUDA engine trims to the output rows, the verifier only draws those rows
    /// (`chain::resid_position`, output-only products), and they are the same rows of the full
    /// run. The self-check below still gates every card.
    #[cfg(feature = "pom-opencl")]
    fn arm_full_last(_spec: &ModelSpec, _gguf: &str, _gpu: usize) -> Result<(), String> {
        Ok(())
    }

    /// Arms the canonical trace of `tier` (stage-2 + sequence leaves under the attention rule) on
    /// the engine hosting `spec` on `gpu`, and runs the self-check once per (engine, stage). A
    /// failed self-check is sticky: that card never answers a private request of this tier (an
    /// answer it cannot open would only earn strikes). Upstream exits the process; we keep mining.
    /// `tier` is the trace slot (see the module doc).
    fn arm_trace(spec: &ModelSpec, gguf: &str, gpu: usize, tier: u8, chain: bool, attention: bool) -> Result<(), String> {
        if !chain {
            // Pre-chain (stage-1) tiers are not served by 0.15.3: mainnet and testnet activate the
            // chain rule together with the trace rule, so a live request is always stage-2.
            return Err("stage-1 traces are not supported by this build".to_string());
        }
        let manifest = if attention { TierManifest::raw_attn(tier) } else { TierManifest::raw_chain(tier) }
            .ok_or_else(|| format!("tier {tier} has no trace manifest"))?;
        // Upstream H18: a decision slot is checked by the decision self-check, under its own key
        // (stage | 0x40, with 0x80 for the attention rule as before).
        let decision = crate::trace::decision_ctx(tier);
        let stage_key = if attention { crate::trace::STAGE_CHAIN | 0x80 } else { crate::trace::STAGE_CHAIN };
        let key = (gguf.to_string(), gpu, if decision.is_some() { stage_key | 0x40 } else { stage_key });
        if let Some(Err(e)) = checks().lock().ok().and_then(|c| c.get(&key).cloned()) {
            return Err(format!("self-check failed earlier: {e}"));
        }
        arm_full_last(spec, gguf, gpu)?;
        if !llama_engine::traced_with(gguf, gpu, manifest) {
            llama_engine::trace_configure(gguf, gpu, manifest).map_err(|e| format!("trace unavailable ({e})"))?;
        }
        let seq = match (attention, TierManifest::for_attn(tier)) {
            (true, Some(m)) => {
                let c = m.chain.ok_or("no stage-2 context")?;
                llama_engine::seq_configure(gguf, gpu, &m.seq_layers(), c.n_attn, c.n_recur, c.seq_heads, m.seq_interval())
            }
            (true, None) => return Err(format!("tier {tier} has no attention manifest")),
            (false, _) => llama_engine::seq_configure(gguf, gpu, &[], 0, 0, 0, 0),
        };
        seq.map_err(|e| format!("sequence leaves unavailable ({e})"))?;
        let done = checks().lock().ok().and_then(|c| c.get(&key).cloned());
        if done.is_none() {
            let t0 = std::time::Instant::now();
            let verdict = match decision {
                Some(d) => decision_self_check(spec, gguf, gpu, tier, attention, d),
                None => chain_self_check(spec, gguf, gpu, tier, attention),
            };
            let what = if decision.is_some() { "decision" } else { "stage-2" };
            match &verdict {
                Ok(()) => log::info!(
                    "Trace '{}': {}{} self-check passed on GPU {} ({:.1}s)",
                    spec.name,
                    what,
                    if attention { " + attention" } else { "" },
                    gpu,
                    t0.elapsed().as_secs_f64()
                ),
                Err(e) => log::error!(
                    "Trace '{}': GPU {} FAILS the {} self-check ({}) — this card will not answer private requests of trace slot {}",
                    spec.name,
                    gpu,
                    what,
                    e,
                    tier
                ),
            }
            if let Ok(mut c) = checks().lock() {
                c.insert(key, verdict.clone());
            }
            verdict?;
        }
        Ok(())
    }

    /// Prefix of a `PromptTooLong` detail that is a deadline refusal of `run_decision`.
    const DEADLINE_MARK: &str = "deadline: ";

    /// Why a traced generation produced no answer.
    #[derive(Debug)]
    pub enum TracedError {
        /// The prompt does not fit this card's context: refuse this request only.
        PromptTooLong(String),
        /// This card cannot serve the tier traced (no trace, failed self-check, bad template).
        Unsupported(String),
        /// The generation itself failed.
        Failed(String),
        /// The card would answer after the request's answer window: refuse this request only.
        Deadline(String),
    }

    /// Traced generation on the leased, drained card `gpu` hosting `gguf`. Upstream v0.5.8
    /// `run_inference` with `Some(Traced)`; never answers untraced.
    pub fn generate(spec: &ModelSpec, gguf: &str, gpu: usize, prompt: &str, max_tokens: usize, t: Traced) -> Result<Generated, TracedError> {
        let Traced { tier, prompt_len, request_hash, chain, attention, read_cap } = t;
        let attention = chain && attention;
        arm_trace(spec, gguf, gpu, tier, chain, attention).map_err(TracedError::Unsupported)?;
        // Upstream H18 `run_decision_request`: a decision model answers its request (`prompt` =
        // `slm::decision_prompt_text`, `max_tokens` unused) with the answer plaintext and no text.
        if crate::models::is_decision_model(&spec.model_id) {
            let t = Traced { attention, ..t };
            return match run_decision(spec, gguf, gpu, prompt, &t, true) {
                Ok((answer, trace)) => Ok(Generated { text: String::new(), decision: Some(answer), trace: Some(trace) }),
                Err(GenError::PromptTooLong(d)) if d.starts_with(DEADLINE_MARK) => Err(TracedError::Deadline(d[DEADLINE_MARK.len()..].to_string())),
                Err(GenError::PromptTooLong(d)) => Err(TracedError::PromptTooLong(d)),
                Err(e) => Err(TracedError::Failed(format!("decision: {e:?}"))),
            };
        }
        let m = if attention { TierManifest::for_attn(tier) } else { TierManifest::for_chain(tier) }
            .ok_or_else(|| TracedError::Unsupported(format!("tier {tier} has no manifest")))?;
        // H19 (upstream first-contact 81f908a / 85ecbc5, `run_inference`): a responder reads no
        // more of the prompt than its request announces; a longer prompt is cut to fit.
        let cut_prompt = read_cap.and_then(|cap| cut_to_tokens(gguf, gpu, prompt, cap).map(|cut| (cap, cut)));
        if let Some((cap, cut)) = &cut_prompt {
            log::warn!("Trace '{}': prompt past its announced {} tokens — reading {} of its {} bytes", spec.name, cap, cut.len(), prompt.len());
        }
        let prompt: &str = cut_prompt.as_ref().map_or(prompt, |(_, cut)| cut.as_str());
        let min_prompt = t.min_prompt_positions();
        let per_position = keryx_verifiable_inference::shape::ANSWER_BYTES_PER_POSITION;
        let (_, pctx) = crate::trace::chain_ctx(tier).ok_or_else(|| TracedError::Unsupported("no stage-2 prefix context".into()))?;
        let tokens = crate::trace::prefix_tokens(&pctx, &request_hash);
        // A card that would answer after the window refuses up front (`crate::deadline`): the
        // prompt's positions are its tokens plus the template and prefix, at least the padded
        // minimum of its length.
        if let Ok(body) = llama_engine::tokenize(gguf, gpu, prompt, false) {
            let n_prompt = (body.len() as u32).saturating_add(pctx.offset).saturating_add(tokens.len() as u32).saturating_add(16).max(min_prompt);
            if let Some(why) = crate::deadline::refusal(gpu, &spec.model_id, n_prompt, max_tokens.min(u32::MAX as usize) as u32) {
                return Err(TracedError::Deadline(why));
            }
        }
        let attempt = |prompt: &str| -> Result<Generated, TracedError> {
            let (head, rest) = format_prompt_parts(spec.name, prompt)
                .ok_or_else(|| TracedError::Unsupported(format!("'{}' has no prefix template", spec.name)))?;
            let prefix = PromptPrefix { tokens: &tokens, head_tokens: pctx.offset, rest: &rest };
            let started = std::time::Instant::now();
            let g = match llama_engine::generate_traced(gguf, gpu, &head, Some(prefix), max_tokens, min_prompt, per_position) {
                Ok(g) => {
                    crate::deadline::observe(gpu, &spec.model_id, g.n_prompt, (g.tokens.len() as u32).saturating_sub(g.n_prompt), started.elapsed().as_secs_f64());
                    g
                }
                Err(GenError::PromptTooLong(d)) => return Err(TracedError::PromptTooLong(d)),
                Err(GenError::PromptHead(d)) => return Err(TracedError::Unsupported(format!("prompt head: {d}"))),
                Err(e) => return Err(TracedError::Failed(format!("{e:?}"))),
            };
            let (lo, hi) = (pctx.offset as usize, pctx.offset as usize + tokens.len());
            if g.tokens.get(lo..hi) != Some(tokens.as_slice()) {
                return Err(TracedError::Failed("the fed prompt does not carry the request prefix".to_string()));
            }
            let record = crate::trace::TraceRecord::new_chain(&m, g.n_prompt, g.ubatch, g.leaves, &g.tokens)
                .ok_or_else(|| TracedError::Failed("incomplete stage-2 trace".to_string()))?;
            let seq = if attention {
                Some(g.seq.and_then(crate::trace::SeqTrace::new).ok_or_else(|| TracedError::Failed("no sequence leaves".to_string()))?)
            } else {
                None
            };
            // Upstream H18: the turn-closing marker a model emits before its end-of-generation
            // token is not part of the answer (`strip_turn_end` before `truncate_answer`).
            let text = crate::slm::strip_turn_end(spec.name, g.text);
            if text.trim().is_empty() {
                return Err(TracedError::Failed("empty answer".to_string()));
            }
            Ok(Generated { text: truncate_answer(text, max_tokens), decision: None, trace: Some(ResponseTrace { record, tokens: g.tokens, seq }) })
        };
        let outcome = attempt(prompt);
        if matches!(&outcome, Err(TracedError::PromptTooLong(_))) {
            // Upstream v0.6.2: retry only a context overflow, once, and only when the ORIGINAL
            // opened payload length fits the model budget. The trace still commits that original
            // length and request prefix. Both CUDA and Vulkan use this same per-card path.
            if let Some(cut) = crate::prompt_retry::retry_prompt(prompt, crate::models::ctx_window(spec).0, max_tokens, prompt_len) {
                log::warn!(
                    "Trace '{}': prompt too long — retrying with {} of its {} bytes on GPU {}",
                    spec.name, cut.len(), prompt.len(), gpu
                );
                return attempt(&cut);
            }
        }
        outcome
    }

    // ── H19 (upstream first-contact c611396 / 81f908a / 85ecbc5): a sealed decision request is
    // always answered, and a prompt is read within the tokens its request announces. VERBATIM
    // upstream `text_decision`, `decision_bounds`, `fitted_decision`, `cut_to_tokens`.

    /// The text an engine is fed for `text`: without the NUL bytes a C string cannot carry
    /// (upstream `engine_prompt`).
    fn engine_prompt(text: &str) -> String {
        text.replace('\0', "")
    }

    /// A yes/no question over `text`, the reading of a prompt that is not a decision request.
    fn text_decision(text: &str) -> keryx_verifiable_inference::decision::DecisionRequest {
        use keryx_verifiable_inference::decision::{DecisionOption, DecisionRequest, QuestionType};
        let option = |key: &str| DecisionOption { key: key.into(), description: String::new() };
        DecisionRequest { kind: QuestionType::Noul, state: engine_prompt(text), instructions: String::new(), options: vec![option("false"), option("true")] }
    }

    /// Positions a decision of `t` must and may commit under a context of `ctx` tokens.
    fn decision_bounds(t: &Traced, ctx: u32) -> (usize, usize) {
        let cap = t.read_cap.unwrap_or(u32::MAX);
        let max = ctx.saturating_sub(crate::prompt_retry::CONTEXT_MARGIN_TOKENS).min(cap.saturating_add(crate::prompt_retry::CONTEXT_OVERHEAD_TOKENS as u32));
        (t.min_prompt_positions() as usize, max as usize)
    }

    /// The decision asked by `plain` and its tokens under `render`, between `min` and `max` of them:
    /// the state is cut or padded to fit. A prompt that is not a decision request, or whose question
    /// alone is too long, is read as a [`text_decision`].
    fn fitted_decision<E>(
        plain: &[u8],
        (min, max): (usize, usize),
        render: impl Fn(&keryx_verifiable_inference::decision::DecisionRequest) -> Result<Vec<i32>, E>,
    ) -> Result<(keryx_verifiable_inference::decision::DecisionRequest, Vec<i32>), E> {
        use keryx_verifiable_inference::decision::DecisionRequest;
        let text = || text_decision(&String::from_utf8_lossy(plain));
        let asked = DecisionRequest::decode(plain);
        if asked.is_none() {
            log::warn!("LlmEngine: the prompt is not a decision request — answering it as a yes/no question");
        }
        let mut req = asked.unwrap_or_else(text);
        let mut tokens = render(&req)?;
        if tokens.len() > max {
            let with = |req: &DecisionRequest, state: String| DecisionRequest { state, ..req.clone() };
            if render(&with(&req, String::new()))?.len() > max {
                req = text();
            }
            let (mut lo, mut hi) = (0usize, req.state.len() + 1);
            let mut best = with(&req, String::new());
            tokens = render(&best)?;
            while lo + 1 < hi {
                let mid = lo + (hi - lo) / 2;
                let cut = with(&req, crate::prompt_retry::head_tail_cut(&req.state, mid).unwrap_or_else(|| req.state.clone()));
                let cut_tokens = render(&cut)?;
                if cut_tokens.len() <= max {
                    (lo, best, tokens) = (mid, cut, cut_tokens);
                } else {
                    hi = mid;
                }
            }
            log::warn!("LlmEngine: decision past its {} tokens — reading {} of its {} state bytes", max, best.state.len(), req.state.len());
            req = best;
        }
        if tokens.len() < min {
            let state = req.state.clone();
            let (mut lo, mut hi) = (0usize, min - tokens.len());
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                req.state = format!("{state}{}", "\n.".repeat(mid));
                if render(&req)?.len() >= min {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            req.state = format!("{state}{}", "\n.".repeat(hi));
            tokens = render(&req)?;
        }
        Ok((req, tokens))
    }

    /// `prompt` cut by [`head_tail_cut`] to at most `cap` tokens of the engine's tokenizer; `None`
    /// when it already fits.
    fn cut_to_tokens(gguf: &str, gpu: usize, prompt: &str, cap: u32) -> Option<String> {
        let fits = |s: &str| llama_engine::tokenize(gguf, gpu, s, false).is_ok_and(|t| t.len() <= cap as usize);
        if fits(prompt) {
            return None;
        }
        let (mut lo, mut hi) = (0usize, prompt.len());
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if crate::prompt_retry::head_tail_cut(prompt, mid).is_some_and(|c| fits(&c)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(crate::prompt_retry::head_tail_cut(prompt, lo).unwrap_or_default())
    }

    /// The traced decision of a request: its answer plaintext and the trace committing to it.
    /// Upstream H18 `run_decision` (`t.tier` is the trace slot). The Vulkan engine has the same
    /// entry points since its trace ABI 2.
    /// With `deadline` a prompt the card cannot trace inside the answer window is refused
    /// (`PromptTooLong` carrying [`DEADLINE_MARK`]); the self-check passes `false`.
    fn run_decision(spec: &ModelSpec, gguf: &str, gpu: usize, prompt: &str, t: &Traced, deadline: bool) -> Result<(Vec<u8>, ResponseTrace), GenError> {
        use keryx_verifiable_inference::decision::{cerno_segments, kev_segments, pplx_segments, score, DecisionAnswer};
        use llama_engine::{trace_decision, trace_labels};
        let fail = |s: &str| GenError::Failed(s.to_string());
        let plain = hex::decode(prompt).map_err(|_| fail("decision prompt is not hex"))?;
        let dctx = crate::trace::decision_ctx(t.tier).ok_or_else(|| fail("no decision head"))?;
        let m = if t.attention { TierManifest::for_attn(t.tier) } else { TierManifest::for_chain(t.tier) }
            .ok_or_else(|| fail("no stage-2 manifest"))?;
        let (_, pctx) = crate::trace::chain_ctx(t.tier).ok_or_else(|| fail("no stage-2 context"))?;
        let prefix = crate::trace::prefix_tokens(&pctx, &t.request_hash);
        // H19 (upstream first-contact): the decision is cut or padded to the positions the node
        // accepts for it, under the context the model is loaded with.
        let bounds = decision_bounds(t, crate::models::ctx_window(spec).0);
        let fits = |tokens: &[i32]| (bounds.0..=bounds.1).contains(&tokens.len()) && tokens.last() == Some(&(dctx.pointer_tok as i32));
        let in_time = |tokens: &[i32]| -> Result<(), GenError> {
            match crate::deadline::refusal(gpu, &spec.model_id, tokens.len() as u32, 0).filter(|_| deadline) {
                Some(why) => Err(GenError::PromptTooLong(format!("{DEADLINE_MARK}{why}"))),
                None => Ok(()),
            }
        };
        if !dctx.labels.is_empty() {
            let codes = label_codes(gguf, gpu, dctx.labels)?;
            let segments = if t.tier == crate::trace::CERNO_SLOT { cerno_segments } else { pplx_segments };
            let (req, tokens) = fitted_decision(&plain, bounds, |req| {
                let codes = codes.get(..req.options.len()).ok_or_else(|| fail("more options than label codes"))?;
                render_segments(gguf, gpu, segments(req, codes), &prefix, pctx.offset)
            })?;
            let n = req.options.len();
            if !fits(&tokens) {
                return Err(fail("the rendered prompt does not fit the decision shape"));
            }
            in_time(&tokens)?;
            let started = std::time::Instant::now();
            let d = trace_labels(gguf, gpu, &tokens, &dctx.labels[..n])?;
            crate::deadline::observe(gpu, &spec.model_id, tokens.len() as u32, 0, started.elapsed().as_secs_f64());
            if d.logits.len() != n || d.logits.iter().any(|s| !s.is_finite()) {
                return Err(fail("non-finite decision score"));
            }
            let answer = DecisionAnswer { positions: dctx.labels[..n].to_vec(), scores: d.logits }.encode();
            let trace = decision_trace(&m, t.attention, &answer, tokens, d.ubatch, d.leaves, d.seq)?;
            return Ok((answer, trace));
        }
        let (req, tokens) = fitted_decision(&plain, bounds, |req| render_segments(gguf, gpu, kev_segments(req), &prefix, pctx.offset))?;
        if !fits(&tokens) {
            return Err(fail("the rendered prompt does not fit the decision shape"));
        }
        let n_prompt = tokens.len() as u32;
        in_time(&tokens)?;
        let started = std::time::Instant::now();
        let d = trace_decision(gguf, gpu, &tokens)?;
        crate::deadline::observe(gpu, &spec.model_id, n_prompt, 0, started.elapsed().as_secs_f64());
        let (Some((&pointer, markers)), Some((q_row, o_rows))) = (d.positions.split_last(), d.rows.split_last()) else {
            return Err(fail("no decision rows"));
        };
        if pointer + 1 != n_prompt
            || markers.len() != req.options.len()
            || markers.iter().any(|&p| tokens.get(p as usize) != Some(&(dctx.marker_tok as i32)))
            || q_row.len() != 512
        {
            return Err(fail("decision rows do not match the prompt"));
        }
        let half = q_row.len() / 2;
        let scores: Vec<f32> = o_rows.iter().map(|o| score(&q_row[..half], &o[half..]).0 as f32).collect();
        if scores.iter().any(|s| !s.is_finite()) {
            return Err(fail("non-finite decision score"));
        }
        let answer = DecisionAnswer { positions: markers.to_vec(), scores }.encode();
        let trace = decision_trace(&m, t.attention, &answer, tokens, d.ubatch, d.leaves, d.seq)?;
        Ok((answer, trace))
    }

    /// The tokens of a rendered decision prompt, the request prefix at `offset`. Upstream H18.
    fn render_segments(
        gguf: &str,
        gpu: usize,
        segments: Vec<keryx_verifiable_inference::decision::Segment>,
        prefix: &[i32],
        offset: u32,
    ) -> Result<Vec<i32>, GenError> {
        use keryx_verifiable_inference::decision::Segment;
        use llama_engine::tokenize;
        let fail = |s: &str| GenError::Failed(s.to_string());
        let mut tokens: Vec<i32> = Vec::new();
        for seg in segments {
            match seg {
                Segment::Special(s) => match tokenize(gguf, gpu, s, true).map_err(GenError::Failed)?[..] {
                    [id] => tokens.push(id),
                    _ => return Err(fail("a special token of the template is not one token")),
                },
                Segment::Text(x) => tokens.extend(tokenize(gguf, gpu, &x, false).map_err(GenError::Failed)?),
                Segment::Prefix => {
                    if tokens.len() != offset as usize {
                        return Err(fail("the prefix is not at its offset"));
                    }
                    tokens.extend_from_slice(prefix);
                }
            }
        }
        Ok(tokens)
    }

    /// The single-token label codes of the model hosting `gguf`, checked against the tier's
    /// `labels`. Upstream H18.
    fn label_codes(gguf: &str, gpu: usize, labels: &[u32]) -> Result<Vec<String>, GenError> {
        use llama_engine::tokenize;
        let (mut codes, mut ids) = (Vec::new(), Vec::new());
        for c in keryx_verifiable_inference::decision::label_codes() {
            if ids.len() == labels.len() {
                break;
            }
            if let [id] = tokenize(gguf, gpu, &c, false).map_err(GenError::Failed)?[..] {
                codes.push(c);
                ids.push(id as u32);
            }
        }
        if ids != labels {
            return Err(GenError::Failed("the model's label codes differ from the tier's".into()));
        }
        Ok(codes)
    }

    /// The response trace of a decision prompt, committing to `answer` in place of generated
    /// tokens. Upstream H18.
    #[allow(clippy::too_many_arguments)]
    fn decision_trace(
        m: &TierManifest,
        attention: bool,
        answer: &[u8],
        tokens: Vec<i32>,
        ubatch: Vec<u32>,
        leaves: Vec<[u8; 32]>,
        seq: Option<Vec<[u8; 32]>>,
    ) -> Result<ResponseTrace, GenError> {
        let fail = |s: &str| GenError::Failed(s.to_string());
        let n_prompt = tokens.len() as u32;
        let mut record =
            crate::trace::TraceRecord::new_chain(m, n_prompt, ubatch, leaves, &tokens).ok_or_else(|| fail("incomplete decision trace"))?;
        record.tokens_root = Some(keryx_verifiable_inference::decision::DecisionAnswer::commitment(answer));
        let seq = match (attention, seq) {
            (true, Some(leaves)) => Some(crate::trace::SeqTrace::new(leaves).ok_or_else(|| fail("empty sequence leaves"))?),
            (true, None) => return Err(fail("no sequence leaves")),
            (false, _) => None,
        };
        Ok(ResponseTrace { record, tokens, seq })
    }

    /// The opening of an audited response (bundle of its pieces), built on the card `gpu` that
    /// hosts `gguf`. Upstream H18 `open_trace` (stage-2 branch); `tier` is the trace slot.
    #[allow(clippy::too_many_arguments)]
    pub fn open_trace(
        spec: &ModelSpec,
        gguf: &str,
        gpu: usize,
        tier: u8,
        trace: &ResponseTrace,
        seed: &[u8; 32],
        response_txid: [u8; 32],
        request_hash: &[u8; 32],
        accepted_daa: u64,
    ) -> Result<Vec<u8>, String> {
        if trace.record.stage != crate::trace::STAGE_CHAIN {
            return Err("a stage-1 trace cannot be opened by this build".to_string());
        }
        let attention = trace.seq.is_some();
        arm_trace(spec, gguf, gpu, tier, true, attention)?;
        let index = weight_index(spec, gguf, gpu).ok_or("no possession index")?;
        let mut m = if attention { TierManifest::for_attn(tier) } else { TierManifest::for_chain(tier) }.ok_or("no stage-2 manifest")?;
        // H19 (upstream first-contact `open_trace`, consensus rule): a response accepted from the
        // H19 gate is opened with the output role feeding.
        if let Some(c) = &mut m.chain {
            c.output_role_feed = accepted_daa >= crate::pom::h19_activation_daa();
        }
        let (_, pctx) = crate::trace::chain_ctx(tier).ok_or("no stage-2 context")?;
        let bodies =
            open_pieces(gguf, gpu, &m, &pctx, trace, seed, request_hash, response_txid, index.get(), crate::trace::decision_ctx(tier))?;
        Ok(crate::trace_seq::bundle(&bodies))
    }

    /// The attention phase of `path` of an audited response, `prev` the partials of its previous
    /// phase. Upstream v0.5.8 `open_attention_phase`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_attention_phase(
        spec: &ModelSpec,
        gguf: &str,
        gpu: usize,
        tier: u8,
        trace: &ResponseTrace,
        seed: &[u8; 32],
        response_txid: [u8; 32],
        path: &[u64],
        prev: &[u8],
    ) -> Result<Vec<u8>, String> {
        if trace.seq.is_none() {
            return Err("no sequence leaves".to_string());
        }
        arm_trace(spec, gguf, gpu, tier, true, true)?;
        let index = weight_index(spec, gguf, gpu).ok_or("no possession index")?;
        let m = TierManifest::for_attn(tier).ok_or("no attention manifest")?;
        open_attention(gguf, gpu, &m, trace, seed, response_txid, index.get(), path, Some(prev))
    }

    /// The H15 serving self-check of `tier` on the engine hosting `spec` on `gpu` (0.15.3 mining
    /// gate: a card that cannot answer a private request traced does not mine its tier).
    pub fn self_check(spec: &ModelSpec, gguf: &str, gpu: usize, tier: u8) -> Result<(), String> {
        arm_trace(spec, gguf, gpu, tier, true, true)?;
        super::SELF_TEST_PASSED.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Cross-card reproduction diagnostic (0.15.3, the pool's "option 3" question): `gen` traces a
    /// fixed request on `gpu` and writes the trace to `path`; `replay` traces the same request here,
    /// compares roots/tokens with the file's, then builds and verifies the openings of the FILE's
    /// trace on this card for three seeds (what a different rig would have to do for an audit).
    /// `tier` is the trace slot. A decision model is asked the fixed self-check decision request.
    pub fn xcard(spec: &ModelSpec, gguf: &str, gpu: usize, tier: u8, mode: &str, path: &str) -> Result<String, String> {
        use crate::trace::chain_ctx;
        use borsh::BorshDeserialize;
        let t0 = std::time::Instant::now();
        arm_trace(spec, gguf, gpu, tier, true, true)?;
        let mut report = format!("model {} tier {} gpu {} — armed + self-check {:.1}s\n", spec.name, tier, gpu, t0.elapsed().as_secs_f64());
        let decision = crate::trace::decision_ctx(tier);
        let (prompt, prompt_len) = if decision.is_some() {
            let plain = self_check_decision_request().encode();
            (crate::slm::decision_prompt_text(&plain), plain.len() as u32)
        } else {
            let p = "Explain in two sentences why the sky is blue, then name one consequence for photography.";
            (p.to_string(), p.len() as u32)
        };
        let prompt = prompt.as_str();
        let request_hash: [u8; 32] = std::array::from_fn(|i| (i * 8 + 3) as u8);
        let t = Traced { tier, prompt_len, request_hash, chain: true, attention: true, read_cap: None };
        let t1 = std::time::Instant::now();
        let g = generate(spec, gguf, gpu, prompt, 96, t).map_err(|e| format!("traced generation: {e:?}"))?;
        let gen_secs = t1.elapsed().as_secs_f64();
        // The file keeps the answer as a string: the text, or the hex of a decision answer.
        let answer_text = g.decision.as_deref().map(hex::encode).unwrap_or(g.text);
        let mine = g.trace.ok_or("no trace")?;
        report += &format!(
            "generated: {} prompt + {} generated positions in {:.2}s, root {}, seq root {}\n",
            mine.record.n_prompt,
            mine.record.n_pos - mine.record.n_prompt,
            gen_secs,
            hex::encode(mine.record.trace_root),
            mine.seq.as_ref().map(|q| hex::encode(q.root)).unwrap_or_default()
        );
        let target = match mode {
            "gen" => {
                let bytes = borsh::to_vec(&(answer_text.clone(), &mine)).map_err(|e| e.to_string())?;
                std::fs::write(path, &bytes).map_err(|e| format!("write {path}: {e}"))?;
                report += &format!("wrote {} ({} B compact record)\n", path, bytes.len());
                mine
            }
            "replay" => {
                let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
                let (text, theirs): (String, ResponseTrace) = BorshDeserialize::try_from_slice(&bytes).map_err(|e| e.to_string())?;
                report += &format!(
                    "file trace: root {} | same tokens {} | same text {} | same position leaves {} | same seq leaves {} | same trace root {}\n",
                    hex::encode(theirs.record.trace_root),
                    theirs.tokens == mine.tokens,
                    text == answer_text,
                    {
                        let n = theirs.record.n_pos.min(mine.record.n_pos) as u64;
                        match (0..n).find(|&t| theirs.record.leaves_at(t) != mine.record.leaves_at(t)) {
                            None if theirs.record.n_pos == mine.record.n_pos => "yes".to_string(),
                            None => "prefix only (lengths differ)".to_string(),
                            Some(t) => format!("NO (first difference at position {t})"),
                        }
                    },
                    theirs.seq.as_ref().map(|q| &q.leaves) == mine.seq.as_ref().map(|q| &q.leaves),
                    theirs.record.trace_root == mine.record.trace_root
                );
                theirs
            }
            other => return Err(format!("unknown mode {other}")),
        };
        let index = weight_index(spec, gguf, gpu).ok_or("no possession index")?;
        let m = TierManifest::for_attn(tier).ok_or("no attention manifest")?;
        let (_, pctx) = chain_ctx(tier).ok_or("no stage-2 context")?;
        m.chain.ok_or("no stage-2 context")?;
        let mut ok = 0;
        for k in 0..3u8 {
            let seed = *blake3::hash(&[k, 0x5e, 0xed]).as_bytes();
            let t2 = std::time::Instant::now();
            // H18: every piece is verified as the node verifies it while `open_pieces` builds it
            // (the trace opening may come in parts, so there is no single body to re-verify here).
            match open_pieces_indexed(gguf, gpu, &m, &pctx, &target, &seed, &request_hash, [k; 32], index.get(), decision) {
                Ok((bodies, attn_at)) => {
                    let sizes: Vec<usize> = bodies.iter().map(Vec::len).collect();
                    report += &format!(
                        "seed {k}: opening built in {:.2}s ({:.1}x generation), pieces {:?} B, node verify OK\n",
                        t2.elapsed().as_secs_f64(),
                        t2.elapsed().as_secs_f64() / gen_secs.max(0.001),
                        sizes,
                    );
                    // A non-leaf attention opening only commits the next phase.
                    // Exercise continuation as well before calling replay verified.
                    if let Some(first) = attn_at.and_then(|i| bodies.get(i)) {
                        use keryx_verifiable_inference::attn_blocks::{child_weights, decode_partials};
                        use keryx_verifiable_inference::opening::{AttnOpening, CompAttnOpening};
                        // Partials of a phase body and the values per partial, for either attention kind.
                        let partials = |b: &[u8]| -> Result<(Vec<u8>, usize), String> {
                            match crate::trace_dsv41::draw_comp_attn(&m, &target.record, &seed) {
                                Some(d) => CompAttnOpening::decode(b).map(|op| (op.partials, d.a.head_dim as usize)),
                                None => crate::trace_seq::draw_attn(&m, &target.record, &seed)
                                    .and_then(|d| AttnOpening::decode(b).map(|op| (op.partials, d.dv))),
                            }
                            .ok_or_else(|| "malformed attention diagnostic".to_string())
                        };
                        let (mut prev, dv) = partials(first)?;
                        let mut path: Vec<u64> = Vec::new();
                        let mut phases = 1;
                        // Each later phase is checked as the node checks it inside `open_attention`.
                        while !prev.is_empty() {
                            phases += 1;
                            if phases > 32 {
                                return Err("attention diagnostic exceeds phase bound".into());
                            }
                            let weights = decode_partials(&prev, dv).and_then(|p| child_weights(&p)).ok_or("attention diagnostic has no draw weights")?;
                            let child = weights.iter().enumerate().max_by_key(|(_, w)| **w).filter(|(_, w)| **w > 0)
                                .ok_or("attention diagnostic has no child")?.0 as u64;
                            path.push(child);
                            let body = open_attention(gguf, gpu, &m, &target, &seed, [k; 32], index.get(), &path, Some(&prev))
                                .map_err(|e| format!("diagnostic attention phase {phases}: {e}"))?;
                            prev = partials(&body)?.0;
                        }
                        report += &format!("seed {k}: attention complete after {phases} phase(s)\n");
                    }
                    ok += 1;
                }
                Err(e) => report += &format!("seed {k}: opening FAILED after {:.2}s: {e}\n", t2.elapsed().as_secs_f64()),
            }
        }
        report += &format!("RESULT {}/3 openings verified\n", ok);
        Ok(report)
    }

    /// Engines whose trace self-check failed, so `ai:cap` and the private-request scan can skip
    /// models this rig cannot answer traced.
    pub fn self_check_failed(gguf: &str, gpu: usize) -> bool {
        checks().lock().map_or(false, |c| c.iter().any(|((g, d, _), v)| g == gguf && *d == gpu && v.is_err()))
    }

    #[allow(dead_code)]
    fn _unused(_: BTreeSet<u8>) {}

    /// 0.16.2: a network prompt with NUL bytes is answered traced over its FULL bytes, satisfies
    /// the node's shape bound and opens as the node would verify it.
    #[cfg(all(test, feature = "pom-cuda", not(feature = "pom-opencl")))]
    mod nul_prompt_gpu_tests {
        use super::*;

        /// Traces `prompt` through the network path ([`generate`]) on GPU 0, checks the node's shape
        /// bound and verifies openings under two seeds; returns the committed prompt tokens.
        fn traced_round_trip(spec: &'static ModelSpec, gguf: &str, tier: u8, prompt: &str) -> Vec<i32> {
            use crate::trace::chain_ctx;
            let rh: [u8; 32] = std::array::from_fn(|i| (i * 5 + 1) as u8);
            let t = Traced { tier, prompt_len: prompt.len() as u32, request_hash: rh, chain: true, attention: true, read_cap: None };
            let g = generate(spec, gguf, 0, prompt, 16, t).unwrap_or_else(|e| panic!("traced answer to {prompt:?}: {e:?}"));
            let trace = g.trace.expect("trace");
            eprintln!("{prompt:?}: answer {:?}, n_prompt {}, n_pos {}", g.text, trace.record.n_prompt, trace.record.n_pos);
            let min = keryx_verifiable_inference::shape::min_prompt_positions(prompt.len() as u32);
            assert!(trace.record.n_prompt >= min, "shape: n_prompt {} < {}", trace.record.n_prompt, min);
            let m = TierManifest::for_attn(tier).expect("attention manifest");
            let (_, pctx) = chain_ctx(tier).expect("stage-2 context");
            let index = weight_index(spec, gguf, 0).expect("possession index");
            for seed in [[0x11u8; 32], [0x77u8; 32]] {
                // Every piece is verified as the node verifies it while it is built.
                open_pieces(gguf, 0, &m, &pctx, &trace, &seed, &rh, [0u8; 32], index.get(), None).expect("opening verifies");
            }
            trace.tokens[..trace.record.n_prompt as usize].to_vec()
        }

        /// Loads the tier model on GPU 0 under the miner's trace environment.
        fn setup() -> (&'static ModelSpec, String, u8) {
            // As main() does before any ggml init: the trace/sequence hooks do not run inside a
            // replayed CUDA graph, and attention openings expect unrotated KV rows. Without this the
            // arming self-check fails ("leaf N: 0 chunk values captured for M chunks").
            crate::native_env::export_trace_env();
            let gguf = std::env::var("KERYX_TEST_MODEL_GPU0").expect("set KERYX_TEST_MODEL_GPU0");
            let spec = crate::models::spec_for_gguf(&gguf).expect("registry model");
            // As upstream's GPU tests: the model's tier in the latest era, then its trace slot.
            let tier = crate::models::pom_tier_index(&spec.model_id, u64::MAX).expect("tiered model");
            let tier = crate::trace::slot(&spec.model_id, tier).expect("trace slot");
            assert!(llama_engine::ensure_loaded_on(&gguf, 0), "model loads on GPU 0");
            (spec, gguf, tier)
        }

        /// The decision self-check of a decision model, without then with the attention rule
        /// (upstream H18 `decision_self_check_on_gpu`; one rule per process: KERYX_TEST_ATTN=1 for
        /// the attention rule).
        #[test]
        #[ignore = "requires one CUDA GPU, libkeryx-llama, and KERYX_TEST_MODEL_GPU0 (a decision-tier GGUF)"]
        fn decision_self_check_on_gpu() {
            let (spec, gguf, tier) = setup();
            let dctx = crate::trace::decision_ctx(tier).expect("decision model");
            let only = std::env::var("KERYX_TEST_ATTN").ok().map(|v| v == "1");
            for attention in [false, true].into_iter().filter(|a| only.is_none_or(|o| o == *a)) {
                let raw = if attention { TierManifest::raw_attn(tier) } else { TierManifest::raw_chain(tier) }.unwrap();
                llama_engine::trace_configure(&gguf, 0, raw).unwrap();
                match (attention, TierManifest::for_attn(tier)) {
                    (true, Some(m)) => {
                        let c = m.chain.unwrap();
                        llama_engine::seq_configure(&gguf, 0, &m.seq_layers(), c.n_attn, c.n_recur, c.seq_heads, m.seq_interval()).unwrap();
                    }
                    _ => {
                        llama_engine::seq_configure(&gguf, 0, &[], 0, 0, 0, 0).unwrap();
                    }
                }
                let t0 = std::time::Instant::now();
                decision_self_check(spec, &gguf, 0, tier, attention, dctx).unwrap_or_else(|e| panic!("attention {attention}: {e}"));
                eprintln!("decision self-check passed (attention {attention}) in {:.2?}", t0.elapsed());
            }
            llama_engine::unload_for_gpu(0);
        }

        #[test]
        #[ignore = "requires one CUDA GPU, a libkeryx-llama with keryx_llama_generate_traced_n, and KERYX_TEST_MODEL_GPU0 (a tier GGUF)"]
        fn nul_prompt_gets_a_traced_answer_that_opens() {
            let (spec, gguf, tier) = setup();
            let prompt = "Reply with one word.\0What colour is the sky on a clear day?\0";
            let with_nul = traced_round_trip(spec, &gguf, tier, prompt);
            // The NUL bytes reached the tokenizer: the committed prompt differs from the stripped one.
            let stripped = traced_round_trip(spec, &gguf, tier, &prompt.replace('\0', ""));
            assert_ne!(with_nul, stripped, "the NUL bytes must reach the tokenizer");
            llama_engine::unload_for_gpu(0);
        }

        /// Control: the same path with a NUL-free prompt.
        #[test]
        #[ignore = "requires one CUDA GPU, libkeryx-llama, and KERYX_TEST_MODEL_GPU0 (a tier GGUF)"]
        fn plain_prompt_gets_a_traced_answer_that_opens() {
            let (spec, gguf, tier) = setup();
            traced_round_trip(spec, &gguf, tier, "Reply with one word. What colour is the sky on a clear day?");
            llama_engine::unload_for_gpu(0);
        }
    }

    /// Host tests of upstream first-contact llm.rs (no engine needed).
    #[cfg(test)]
    mod decision_tests {
        use super::*;

        #[test]
        fn any_text_reads_as_a_decision() {
            use keryx_verifiable_inference::decision::DecisionRequest;
            for text in ["", "Reply with exactly: OK", "a\0b", "KXDQ", "\u{fffd}\n\n"] {
                let req = text_decision(text);
                assert_eq!(req.state, text.replace('\0', ""));
                assert_eq!(DecisionRequest::decode(&req.encode()), Some(req));
            }
        }

        #[test]
        fn a_decision_is_fitted_to_its_bounds() {
            use keryx_verifiable_inference::decision::{DecisionOption, DecisionRequest, QuestionType};
            // one token per byte, spaces free
            let render = |r: &DecisionRequest| -> Result<Vec<i32>, ()> {
                let text = r.options.iter().fold(format!("{}{}", r.state, r.instructions), |t, o| t + &o.key + &o.description);
                Ok(text.bytes().filter(|b| *b != b' ').map(i32::from).collect())
            };
            let ask = |state: String, description: String| DecisionRequest {
                kind: QuestionType::Choice,
                state,
                instructions: "Which one?".into(),
                options: vec![DecisionOption { key: "a".into(), description }, DecisionOption { key: "b".into(), description: String::new() }],
            };
            let short = ask("x".repeat(50), String::new());
            assert_eq!(fitted_decision(&short.encode(), (1, 100), render).unwrap().0, short);
            let long = ask("x".repeat(5_000), String::new());
            let (cut, tokens) = fitted_decision(&long.encode(), (1, 100), render).unwrap();
            assert_eq!((cut.kind, &cut.instructions, &cut.options), (long.kind, &long.instructions, &long.options));
            assert!((98..=100).contains(&tokens.len()), "{}", tokens.len());
            let wide = ask("x".into(), "y".repeat(5_000));
            let (text, tokens) = fitted_decision(&wide.encode(), (1, 100), render).unwrap();
            assert_eq!((text.kind, text.options.len()), (QuestionType::Noul, 2));
            assert!(tokens.len() <= 100);
            for plain in [vec![b' '; 5_000], ask(" ".repeat(5_000), String::new()).encode()] {
                let tokens = fitted_decision(&plain, (90, 100), render).unwrap().1;
                assert!((90..=91).contains(&tokens.len()), "{}", tokens.len());
            }
        }

        #[test]
        fn decision_bounds_mirror_the_node() {
            let t = |prompt_len, read_cap| Traced { tier: 0, prompt_len, request_hash: [0; 32], chain: true, attention: true, read_cap };
            assert_eq!(decision_bounds(&t(1_600, None), 65_536), (100, 65_520));
            assert_eq!(decision_bounds(&t(130_000, Some(100)), 65_536), (100, 612));
            assert_eq!(decision_bounds(&t(1_600, Some(65_536)), 65_536), (100, 65_520));
            assert_eq!(decision_bounds(&t(u32::MAX, Some(u32::MAX)), 65_536).1, 65_520);
        }
    }
}

/// Stub for builds without the CUDA in-process engine: private answers are refused.
#[cfg(not(any(feature = "pom-cuda", feature = "pom-opencl")))]
mod engine_stub {
    pub fn supported() -> bool {
        false
    }
}
#[cfg(not(any(feature = "pom-cuda", feature = "pom-opencl")))]
pub use engine_stub::*;

#[cfg(test)]
mod size_tests {
    use crate::trace::{leaf_cap, TierManifest};

    /// Witness size of a traced answer, per tier (attention manifests): what the miner keeps
    /// (hashes, tokens) versus what an opening-without-replay would need (every leaf's bytes at every
    /// position, plus the full sequence leaves). Printed for the pool's custody decision.
    #[test]
    #[ignore = "report, run with --ignored --nocapture"]
    fn trace_witness_sizes_per_tier() {
        let n_gen = 2048u64;
        // H18: the manifests are indexed by trace slot (the H14 tiers, then the traced H18 tiers).
        for tier in 0..crate::trace::SLOTS as u8 {
            let Some(m) = TierManifest::for_attn(tier) else { continue };
            let c = m.chain.unwrap();
            let n_leaves = m.n_leaves() as u64;
            // Product leaves: exact caps (X = q8 input, Y = f32 output). Residual/expert leaves past
            // them are hidden-state vectors: 4 * n_embd bytes (n_embd = the most common input width).
            let np = m.n_products as u64;
            let prod: u64 = (0..(2 * np) as u32).map(|l| leaf_cap(&m, l) as u64).sum();
            let mut ks: std::collections::BTreeMap<u64, u32> = Default::default();
            for (e, _) in m.entries.iter().take(np as usize) {
                *ks.entry(e.k).or_default() += 1;
            }
            let n_embd = ks.into_iter().max_by_key(|(_, c)| *c).map_or(0, |(k, _)| k);
            let per_pos = prod + n_leaves.saturating_sub(2 * np) * 4 * n_embd;
            for n_prompt in [64u64, 1024] {
                let n_pos = n_prompt + n_gen;
                let mut seq_bytes = 0u64;
                let mut n_seq = 0u64;
                for [_, kind, _, heads, hd] in m.seq_layers() {
                    let (heads, hd) = (heads as u64, hd as u64);
                    if kind == 5 {
                        // H18 compressed rows (DeepSeek-V4.1): not part of this estimate.
                        continue;
                    }
                    if kind == 1 || kind == 2 {
                        let row = hd / 32 * 34;
                        let kv = if kind == 2 { 1 } else { 2 };
                        seq_bytes += heads * kv * n_pos * row + heads * n_pos * 4 * 8; // + lse (q heads per kv head, upper bound 8)
                        n_seq += heads * 3;
                    } else {
                        let rl = keryx_verifiable_inference::seq::record_len(if kind == 4 { keryx_verifiable_inference::manifest::RECUR_KDA } else { 0 }, hd as usize) as u64;
                        seq_bytes += heads * (n_pos * rl + keryx_verifiable_inference::seq::checkpoint_len(hd, n_pos, m.seq_interval() as u64));
                        n_seq += heads * 2;
                    }
                }
                let compact = n_pos * n_leaves * 32 + n_pos * 4 + n_pos * 4 + n_seq * 32;
                let full = n_pos * per_pos + seq_bytes;
                eprintln!(
                    "slot {tier}: n_embd {n_embd} products {np} layers {} attn {} recur {} | n_prompt {n_prompt} + {n_gen} generated | leaves/pos {n_leaves} | \
                     leaf bytes/pos {:.2} MB | compact store {:.1} MB | full witness {:.1} GB (positions {:.1} GB + sequence {:.2} GB)",
                    c.n_layers,
                    c.n_attn,
                    c.n_recur,
                    per_pos as f64 / 1e6,
                    compact as f64 / 1e6,
                    full as f64 / 1e9,
                    (n_pos * per_pos) as f64 / 1e9,
                    seq_bytes as f64 / 1e9
                );
            }
        }
    }
}

#[cfg(test)]
mod record_tests {
    use super::*;

    #[test]
    fn krxrec01_round_trips_and_detects_corruption() {
        let leaves = vec![[7u8; 32]; 2 * 5];
        // A minimal hand-built trace in the borsh layout of `ResponseTrace` (no GPU needed).
        let header = RecordHeader {
            engine_abi: ENGINE_ABI,
            patch_set: patch_set_hash(),
            model_id: [1; 32],
            tier: 0,
            request_hash: [2; 32],
            max_tokens: 64,
            gpu_model: "NVIDIA GeForce RTX 5080".into(),
            sm_count: 84,
            driver_version: "615.71.09".into(),
        };
        let raw = {
            // TraceRecord{stage, n_prompt, n_pos, ubatch, n_leaves, leaves, pos_roots, trace_root, tokens_root}
            let mut v = Vec::new();
            v.push(2u8);
            v.extend_from_slice(&1u32.to_le_bytes());
            v.extend_from_slice(&2u32.to_le_bytes());
            v.extend_from_slice(&2u32.to_le_bytes());
            v.extend_from_slice(&1u32.to_le_bytes());
            v.extend_from_slice(&1u32.to_le_bytes());
            v.extend_from_slice(&5u64.to_le_bytes());
            v.extend_from_slice(&(leaves.len() as u32).to_le_bytes());
            for l in &leaves {
                v.extend_from_slice(l);
            }
            v.extend_from_slice(&2u32.to_le_bytes());
            v.extend_from_slice(&[3u8; 64]);
            v.extend_from_slice(&[4u8; 32]);
            v.push(0);
            // tokens, seq None
            v.extend_from_slice(&2u32.to_le_bytes());
            v.extend_from_slice(&5i32.to_le_bytes());
            v.extend_from_slice(&6i32.to_le_bytes());
            v.push(0);
            v
        };
        use borsh::BorshDeserialize;
        let trace = ResponseTrace::try_from_slice(&raw).expect("hand-built trace parses");
        let blob = encode_record(&header, &trace);
        assert_eq!(&blob[..8], b"KRXREC01");
        let (h2, t2) = decode_record(&blob).expect("round trip");
        assert_eq!(h2, header);
        assert_eq!(borsh::to_vec(&t2).unwrap(), raw);
        let mut bad = blob.clone();
        bad[20] ^= 1;
        assert!(decode_record(&bad).is_none(), "a flipped byte fails the blake3 check");
        assert_ne!(patch_set_hash(), [0u8; 32]);
    }
}

/// Upstream H18 `llm.rs` tests of the stage-2 opening sent in parts.
#[cfg(test)]
mod chain_parts_tests {
    use super::{chain_parts, verify_chain_parts, SEEDED_OVERHEAD};

    fn stage2_opening(x: &[usize], streams: usize) -> keryx_verifiable_inference::opening::Opening {
        use keryx_verifiable_inference::opening::{EntryOpening, HcSource, LeafBytes, LinkOpening, Opening, Point, PrefixPoint};
        Opening {
            response_txid: [5; 32],
            points: x.iter().enumerate().map(|(i, &n)| Point { x: vec![i as u8; n], ..Default::default() }).collect(),
            prefix: Some(PrefixPoint { x: vec![9; 4608], ..Default::default() }),
            links: (0..x.len())
                .map(|i| {
                    (
                        i as u32,
                        LinkOpening::HcIn {
                            layer: EntryOpening::default(),
                            src: HcSource::Streams(LeafBytes { bytes: vec![1; streams], leaf_path: vec![] }),
                        },
                    )
                })
                .collect(),
            experts: vec![None; x.len()],
            resid: None,
            roots: Some(([6; 32], [7; 32])),
        }
    }

    #[test]
    fn a_point_over_the_cap_alone_is_sent_in_two_halves() {
        use keryx_verifiable_inference::opening::{ChainPart, ChunkRange, HALF_LINK, HALF_PRODUCT, MAX_BODY_LEN};
        let mut o = stage2_opening(&[23_040, 4_608], 81_920);
        o.points[0].rows = vec![ChunkRange { first_chunk: 0, chunks: vec![7; 21_760], proof: vec![[1; 32]; 33] }];
        let big = o.encode();
        let parts = chain_parts(big.clone()).unwrap();
        assert!(parts.iter().all(|b| b.len() + SEEDED_OVERHEAD <= MAX_BODY_LEN));
        let halves: Vec<u8> =
            parts.iter().flat_map(|b| ChainPart::decode(b).unwrap().points).filter(|q| q.index == 0).map(|q| q.half).collect();
        assert!(halves.contains(&HALF_PRODUCT) && halves.contains(&HALF_LINK));
        verify_chain_parts(&big, &parts).unwrap();
        let without_link: Vec<Vec<u8>> =
            parts.iter().filter(|b| !ChainPart::decode(b).unwrap().points.iter().any(|q| q.half == HALF_LINK)).cloned().collect();
        assert!(verify_chain_parts(&big, &without_link).is_err());
    }

    #[test]
    fn a_stage2_opening_over_the_cap_is_sent_in_parts() {
        use keryx_verifiable_inference::opening::MAX_BODY_LEN;
        let small = stage2_opening(&[2_000, 2_000], 16_384).encode();
        assert_eq!(chain_parts(small.clone()).unwrap(), vec![small]);

        let big = stage2_opening(&[18_432, 4_608], 65_536).encode();
        assert!(big.len() + SEEDED_OVERHEAD > MAX_BODY_LEN);
        let parts = chain_parts(big.clone()).unwrap();
        assert!(parts.len() >= 2);
        assert!(parts.iter().all(|b| b.len() + SEEDED_OVERHEAD <= MAX_BODY_LEN));
        verify_chain_parts(&big, &parts).unwrap();
        assert!(verify_chain_parts(&big, &parts[..1]).is_err());
        let mut forged = parts.clone();
        let last = forged[1].len() - 1;
        forged[1][last] ^= 1;
        assert!(verify_chain_parts(&big, &forged).is_err());
    }
}
