/// Registry of supported inference models.
///
/// model_id = sha2-256(primary_weight_file) = CIDv0_bytes[2..34].
/// Verifiable: decode the weight CID from base58btc, skip the 2-byte multihash prefix.
///
/// Current H6/H10 lineup (five tiers):
///   --very-light  Qwen3.5-9B-abliterated         — 7 GB auto-select floor
///   --light       GLM-4-9B-0414                  — 11 GB
///   (default)     Gemma-4-12B-abliterated        — 15 GB
///   --high        Qwen3.6-27B                    — 22 GB  (Qwen3.8-27B from the H14 gate)
///   --very-high   Kimi-Linear-48B                — 28 GB
///
/// H14 (private inference, `crate::pom::private_inference_activation_daa()`): the node's
/// `POM_TIERS_H14` swaps ONLY tier 3 to Qwen3.8-27B (new model_id, root and chunk count). A
/// tier-3 proof walked over Qwen3.6-27B past the gate fails the node's anchor check, so every
/// tier lookup below is era-aware.
///
/// H18 (`crate::pom::h18_activation_daa()`): the node's `POM_TIERS_H18` replaces the whole lineup
/// with eight tiers (`H18_LINEUP`): the five hardware tiers get new models and the datacenter
/// tiers `--ultra`, `--very-ultra` and `--max` are added.
///
/// H19 "First Contact" (`crate::pom::h19_activation_daa()`): the node's `POM_TIERS_H19` has nine
/// tiers (`H19_LINEUP`). A 48 GB hardware class (`--ultra`) is inserted as tier 5, so the classes
/// above it move up one tier each (`--very-ultra` 6, `--max` 7, new `--very-max` 8); before the
/// gate `--ultra` mines the tier-4 model and the larger classes the tier below their own
/// (`lineup_index`). Every tier holds a 64k context (`CONTEXT_FLOORS_H19`).
///
/// All GGUF weights + tokenizers are pinned on the Keryx IPFS gateway; each
/// model_id = base58-decode(weight CID)[2..34].

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    /// Full-precision safetensors (one or more shards).
    Safetensors,
    /// GGUF quantized — LLaMA/LLaMA3 architecture.
    Gguf,
    /// GGUF quantized — Qwen2 architecture (legacy DeepSeek-R1-32B, pre-OPoI-v2 lineup).
    GgufQwen2,
    /// GGUF quantized — Qwen3 architecture (Qwen3-32B).
    GgufQwen3,
    /// GGUF quantized — Gemma 3 architecture (Gemma-3-4B, baseline tier).
    GgufGemma3,
    // ── H4 lineup formats (llama.cpp-served; candle cannot run these archs) ──
    /// GGUF quantized — EXAONE 4 architecture (H4 tier 0). llama-served.
    GgufExaone4,
    /// GGUF quantized — GLM 4 architecture (H4 tier 2). llama-served.
    GgufGlm4,
    /// GGUF quantized — Qwen3.5 hybrid-SSM architecture (H4 tier 3, Qwen3.6-27B). llama-served.
    GgufQwen35,
    /// GGUF quantized — Kimi-Linear MoE architecture (H4 tier 4). llama-served.
    GgufKimiLinear,
    /// GGUF quantized — Gemma 4 architecture. llama-served.
    GgufGemma4,
    /// GGUF quantized — Qwen3.5 MoE architecture. llama-served.
    GgufQwen35Moe,
    /// GGUF quantized — GLM-5 next architecture. llama-served.
    GgufGlm5Next,
    /// GGUF quantized — DeepSeek V4.1 architecture, Engram tables in a separate file. llama-served.
    GgufDeepseek41,
    /// GGUF quantized — Inkling 2 looped block-residual architecture. llama-served.
    GgufInkling2Loop,
    /// GGUF quantized — Bailing MoE 3 hybrid KDA + MLA architecture. llama-served.
    GgufBailingMoe3,
    /// GGUF quantized — Qwen 4 hybrid architecture with gated hyper-connections, n-gram table in a
    /// separate file. llama-served.
    GgufQwen4Exp,
}

#[derive(Clone)]
pub struct ModelSpec {
    pub name: &'static str,
    /// 32-byte on-chain identifier embedded in AiRequest payloads.
    pub model_id: [u8; 32],
    pub format: ModelFormat,
    pub tokenizer_cid: &'static str,
    /// Unused for GGUF (architecture embedded in file).
    pub config_cid: &'static str,
    /// Safetensors: one entry per shard. GGUF: single entry.
    pub weight_cids: &'static [&'static str],
    /// Local directory name under `<exe_dir>/models/`.
    pub dir_name: &'static str,
    /// Minimum VRAM (MB) required to actually serve this model: weights +
    /// KV cache + CUDA workspace. Used by the OPoI capability gate so `ai:cap`
    /// never announces a model the miner cannot load. 0 = never gated.
    pub min_vram_mb: u64,
    /// Smallest context window (tokens) the engine should hold for this model — the budget clients
    /// assume (upstream v0.5.6 d5ccad3). The ladder never goes below it.
    pub ctx_floor: u32,
    /// Largest context window worth allocating when the VRAM allows it.
    pub ctx_cap: u32,
}

pub const GLM_4_9B_0414: ModelSpec = ModelSpec {
    name: "glm-4-9b-0414",
    model_id: [
        0xfa, 0x2f, 0x13, 0xbe, 0x08, 0x50, 0xe2, 0x6c, 0x5c, 0xe8, 0x6c, 0x7a, 0xc7, 0x9d, 0xa8, 0x5e, 0x30, 0x0c,
        0x1d, 0xa8, 0xb3, 0x29, 0x0f, 0x9a, 0x18, 0xd4, 0x71, 0x05, 0xf1, 0xf2, 0x14, 0x0a,
    ],
    format: ModelFormat::GgufGlm4,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmfBGGZumBR4XGFLLPjYozvhRSt3kXjrgsV3jXciCdAeM7"],
    dir_name: "GLM-4-9B-0414",
    min_vram_mb: 12_000,
    ctx_floor: 32768,
    ctx_cap: 32768,
};

pub const QWEN3_6_27B: ModelSpec = ModelSpec {
    name: "qwen3.6-27b",
    model_id: [
        0xb8, 0xbd, 0xc0, 0x1f, 0xa4, 0x07, 0xea, 0xb9, 0x43, 0xe4, 0xfe, 0xfc, 0x80, 0x74, 0x83, 0xb3, 0x9f, 0x81,
        0x42, 0x78, 0x52, 0x56, 0x04, 0x9e, 0x1f, 0x55, 0x96, 0x98, 0xa5, 0x28, 0x47, 0x46,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmamoYQGGAkBaqiWuNmwxeC9AQnt9F7sLyX57VoqbJWeUV"],
    dir_name: "Qwen3.6-27B",
    min_vram_mb: 24_000,
    ctx_floor: 32768,
    ctx_cap: 65536,
};

/// H14 tier-3 model (--high), replaces Qwen3.6-27B at the private-inference gate —
/// Huihui-Qwen3.8-27B-abliterated Q4_K (arch qwen35 hybrid-SSM, same llama.cpp arch as 3.6).
/// `model_id` MUST equal the node's `QWEN3_8_27B_MODEL_ID` = CIDv0[2..34] of the pinned GGUF
/// (IPFS QmW7LDz7ZTfw9vpAR9jMhFHWriLhxh728Kihp7oTSLgvyg, 16 810 714 400 bytes).
pub const QWEN3_8_27B: ModelSpec = ModelSpec {
    name: "qwen3.8-27b",
    model_id: [
        0x73, 0x74, 0x0b, 0x44, 0x3b, 0xdc, 0x00, 0xaf, 0xda, 0x5f, 0xa3, 0x4e, 0xb9, 0x99, 0x9d, 0x3f, 0xea, 0x77,
        0xdc, 0xc3, 0xf6, 0xde, 0x23, 0x8f, 0xab, 0x70, 0x13, 0x94, 0xcd, 0xc9, 0x6f, 0xb3,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmW7LDz7ZTfw9vpAR9jMhFHWriLhxh728Kihp7oTSLgvyg"],
    dir_name: "Qwen3.8-27B",
    // ~16.8 GB Q4_K weights + KV/workspace → 24 GB card (3090/4090/5090), same as Qwen3.6-27B.
    min_vram_mb: 24_000,
    ctx_floor: 32768,
    ctx_cap: 65536,
};

pub const KIMI_LINEAR_48B: ModelSpec = ModelSpec {
    name: "kimi-linear-48b",
    model_id: [
        0x3d, 0xc0, 0x93, 0x58, 0xad, 0x75, 0xc6, 0xef, 0x0c, 0x9c, 0x86, 0xee, 0x4f, 0x47, 0xc4, 0xd6, 0xac, 0xda,
        0x96, 0x1f, 0xec, 0xbd, 0x0e, 0x4f, 0x9c, 0xf5, 0x5e, 0x8f, 0x0f, 0xdf, 0xfd, 0xdb,
    ],
    format: ModelFormat::GgufKimiLinear,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmSVhtoNrL8bWJXZuEXMMWqty8qHScQMRuacuoa9ujsYqp"],
    dir_name: "Kimi-Linear-48B",
    min_vram_mb: 30_000,
    ctx_floor: 32768,
    ctx_cap: 131072,
};

// ── H6 lineup additions ─────────────────────────────────────────
// Active at `crate::pom::pom_v3_activation_daa()` (the H6 hardfork, matrix-walk era). Five tiers,
// mirror of the node's `POM_TIERS_H6`: tier 0 = Qwen3.5-9B (replaces BOTH Qwen3-8B and Mistral-7B),
// tier 1 = GLM-9B (slides from position 2), tier 2 = Gemma-4-12B (NEW, 16 GB cards), tiers 3-4
// unchanged. `model_id`s MUST equal the node's POM_TIERS_H6 (CIDv0[2..34] of the pinned GGUFs).

/// H6 tier-0 model — Qwen3.5-9B-abliterated Q5_K_M (huihui-ai abliteration, mradermacher GGUF).
pub const QWEN3_5_9B_ABLITERATED: ModelSpec = ModelSpec {
    name: "qwen3.5-9b-abliterated",
    model_id: [
        0xbd, 0x34, 0x56, 0x8c, 0xd8, 0x9f, 0x5f, 0x19, 0xc6, 0xc3, 0xa6, 0xe1, 0xa6, 0x1b, 0x92, 0x9b, 0xc8, 0x68,
        0x70, 0x94, 0x09, 0xea, 0xad, 0x8e, 0x67, 0x2d, 0x85, 0xf3, 0xc1, 0xeb, 0x57, 0x10,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["Qmb5E3zospd78SfiRHB9iZWNz29xuwRJufieZbWzEFBuGB"],
    dir_name: "Qwen3.5-9B-abliterated",
    // ~6.5 GB Q5_K_M weights + ~1.3 GB KV/workspace → 8 GB card.
    min_vram_mb: 8_000,
    ctx_floor: 8192,
    ctx_cap: 32768,
};

/// H6 tier-2 model — gemma-4-12B-it-abliterated Q6_K (huihui-ai abliteration, mradermacher GGUF).
pub const GEMMA_4_12B_ABLITERATED: ModelSpec = ModelSpec {
    name: "gemma-4-12b-abliterated",
    model_id: [
        0x39, 0x99, 0x84, 0x04, 0x56, 0x00, 0xf7, 0xd5, 0x8d, 0x1b, 0x2c, 0xf0, 0x1e, 0x6a, 0x4b, 0xf4, 0x66, 0xfa,
        0x15, 0xc7, 0xac, 0x31, 0xbd, 0x0d, 0xd1, 0xa7, 0x1e, 0x00, 0x3b, 0x61, 0x7c, 0xc6,
    ],
    format: ModelFormat::GgufGemma4,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmSDVicqRDwitecBaPitHsAePLUEamgL4KfrBWYHVWQyx9"],
    // 15 GB, matching the Default auto-select floor (Tier::pom_tier_floor_mb). This abliterated
    // Gemma-4-12B is UNTIED, so the zero-dup llama engine hosts walk + inference in ONE resident copy
    // (~9.1 GB weights + KV + CUDA workspace ≈ 12-13 GB) — fits a 16 GB card. The capability gate
    // (main.rs) compares against FREE VRAM (~15.8 GB on a 16 GB card after display), so 15 GB (not
    // upstream's nominal 16 GB) is what actually lets a 5070 Ti/5080 announce+load Gemma. (The old
    // 20 GB was from an OOM on the pre-v0.10.6 candle path, which loaded a SECOND full copy.)
    dir_name: "Gemma-4-12B-abliterated",
    min_vram_mb: 15_000,
    ctx_floor: 32768,
    ctx_cap: 131072,
};

// ── H18 lineup ──────────────────────────────────────────────────
// Active at `crate::pom::h18_activation_daa()`. Tiers are added as they are pinned; model_id bytes
// MUST equal the node's `POM_TIERS_H18` constants.

/// H18 tier-0 model — Kev-4B Q8_0 (ggml-org GGUF, decision model).
/// `model_id` MUST equal the node's `KEV_4B_MODEL_ID`.
pub const KEV_4B: ModelSpec = ModelSpec {
    name: "kev-4b",
    model_id: [
        0xd3, 0x25, 0x75, 0xe6, 0x1a, 0xf4, 0x9d, 0x71,
        0xfa, 0x6c, 0x31, 0x0f, 0x6d, 0x6b, 0xef, 0xe1,
        0xfe, 0x4b, 0xa9, 0xe3, 0x84, 0xbc, 0x03, 0xa1,
        0x61, 0x81, 0x94, 0x0e, 0x5c, 0xeb, 0x52, 0x51,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmcYss4ww73a1FGPWPJUpXyyrvHucX84ebGPV955pVp1uJ"],
    dir_name: "Kev-4B",
    min_vram_mb: 8_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-1 model — GLiDE-9B Q8_0 (decision model, `pplx-decider`).
/// `model_id` MUST equal the node's `GLIDE_9B_MODEL_ID`.
pub const GLIDE_9B: ModelSpec = ModelSpec {
    name: "glide-9b",
    model_id: [
        0xd5, 0xa0, 0x88, 0x0f, 0x9f, 0x32, 0x92, 0x33,
        0xf2, 0xe2, 0x1d, 0xcf, 0x1d, 0xc9, 0xcc, 0x43,
        0x81, 0x04, 0x80, 0x03, 0x20, 0x09, 0x61, 0xbb,
        0x9c, 0x47, 0xcd, 0x67, 0x99, 0x5f, 0x71, 0x81,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmciZXM4qf2b73krJvibAsn3CeTH4HxVnW3VPTvcbU4N9N"],
    dir_name: "GLiDE-9B-Q8_0",
    min_vram_mb: 12_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-2 model — Gemma-4-26B-A4B abliterated IQ4_XS (Huihui, mradermacher i1 GGUF).
/// `model_id` MUST equal the node's `GEMMA_4_26B_A4B_MODEL_ID`.
pub const GEMMA_4_26B_A4B: ModelSpec = ModelSpec {
    name: "gemma-4-26b-a4b",
    model_id: [
        0x01, 0xe3, 0x2f, 0xef, 0x39, 0x7f, 0x94, 0xef,
        0x3e, 0x04, 0x72, 0x72, 0x0f, 0xad, 0x5a, 0x56,
        0xdc, 0x39, 0x59, 0x52, 0x9d, 0x10, 0x4a, 0x35,
        0x4a, 0xae, 0xb3, 0x9b, 0x84, 0xe0, 0xb5, 0xf0,
    ],
    format: ModelFormat::GgufGemma4,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmNU23SBh466V5pBQNxq2nmmu3iKBohVxkoXeMo3XHt46j"],
    dir_name: "Gemma-4-26B-A4B",
    min_vram_mb: 16_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-3 model — Inkling-2-Mini Uncensored Q5_K (AtomicChat GGUF), loop controllers as Q8_0.
/// `model_id` MUST equal the node's `INKLING_2_MINI_MODEL_ID`.
pub const INKLING_2_MINI: ModelSpec = ModelSpec {
    name: "inkling-2-mini",
    model_id: [
        0x2a, 0x75, 0xde, 0x62, 0xc3, 0x85, 0xb4, 0xe1,
        0x34, 0x08, 0x07, 0x7f, 0x38, 0x7d, 0x1c, 0x09,
        0x61, 0x88, 0xf6, 0x48, 0x29, 0xe3, 0xce, 0xc4,
        0x31, 0xa9, 0x28, 0xbe, 0x54, 0x45, 0xad, 0x8a,
    ],
    format: ModelFormat::GgufInkling2Loop,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmRCQ5PebPtWqhvRo5kCeNuCdz5Cr4KvLNVLKQgbU66u6Z"],
    dir_name: "Inkling-2-Mini",
    min_vram_mb: 24_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-4 model — Qwen3.8-27B TURBO Q8_0 (DavidAU GGUF, no MTP layer).
/// `model_id` MUST equal the node's `QWEN3_8_27B_TURBO_MODEL_ID`.
pub const QWEN3_8_27B_TURBO: ModelSpec = ModelSpec {
    name: "qwen3.8-27b-turbo",
    model_id: [
        0x7b, 0x14, 0xb0, 0xb4, 0xaa, 0xc3, 0x01, 0x69,
        0x2a, 0x39, 0x3d, 0x5c, 0x07, 0x46, 0xa8, 0xb7,
        0x3c, 0xc5, 0x50, 0xd1, 0xfb, 0x5f, 0xde, 0x4a,
        0xa9, 0x9f, 0xe9, 0x45, 0xbb, 0x26, 0x7c, 0x15,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmWd79wSS5aTJST51mNx1LuuQJ46HA662xLhWhKppz5GfE"],
    dir_name: "Qwen3.8-27B-TURBO-Q8_0",
    min_vram_mb: 32_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-5 model — Ling-3.2-air abliterated IQ4_XS (mrfakename GGUF), F32 products as Q8_0.
/// `model_id` MUST equal the node's `LING_3_2_AIR_MODEL_ID`.
pub const LING_3_2_AIR: ModelSpec = ModelSpec {
    name: "ling-3.2-air",
    model_id: [
        0x75, 0x0e, 0x12, 0xbe, 0xd0, 0x7f, 0xd6, 0xc4,
        0x97, 0x5f, 0x67, 0x06, 0x7a, 0x8d, 0xfd, 0x3c,
        0xc3, 0x56, 0xb4, 0x2a, 0x4e, 0xa7, 0x0a, 0x7c,
        0x36, 0x18, 0xf1, 0xba, 0xa9, 0xf8, 0x29, 0x31,
    ],
    format: ModelFormat::GgufBailingMoe3,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmWDardst1FKK1uiYAdY9HiPLrALxxaLGXpEomwTbNUHRz"],
    dir_name: "Ling-3.2-air",
    min_vram_mb: 76_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-6 model — GLM-5.3-Flash Uncensored IQ2_XXS (BoldingBuilds GGUF), BF16 and `indexer.proj` as Q8_0.
/// `model_id` MUST equal the node's `GLM_5_3_FLASH_MODEL_ID`.
pub const GLM_5_3_FLASH: ModelSpec = ModelSpec {
    name: "glm-5.3-flash",
    model_id: [
        0x36, 0x60, 0x76, 0x06, 0x59, 0xdf, 0x7f, 0x17,
        0x26, 0xc0, 0x47, 0xde, 0x0b, 0x30, 0x54, 0x62,
        0xdc, 0xd4, 0xb2, 0x29, 0x11, 0x62, 0x2c, 0x03,
        0xbe, 0xee, 0x10, 0xcd, 0x29, 0x46, 0x99, 0x67,
    ],
    format: ModelFormat::GgufGlm5Next,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmRzv32qPfEb7G3Be3ZCPr5rDJoRb5fQE1bouYdv7R2SYv"],
    dir_name: "GLM-5.3-Flash",
    min_vram_mb: 93_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H18 tier-6 model — DeepSeek-V4.1-Flash-1017 Uncensored IQ2_XXS (ISTA-DASLab GSQ-RCO, Abiray
/// abliteration), mixes, compressor and indexer in Q8_0; Engram tables in `companion`. `model_id` MUST equal
/// the node's `DEEPSEEK_V4_1_FLASH_MODEL_ID`.
pub const DEEPSEEK_V4_1_FLASH: ModelSpec = ModelSpec {
    name: "deepseek-v4.1-flash",
    model_id: [
        0x5b, 0x58, 0x14, 0x5d, 0xac, 0xfc, 0x85, 0x65,
        0x25, 0x4f, 0x25, 0x6b, 0xa0, 0x0e, 0x9e, 0xe9,
        0x91, 0xd9, 0x99, 0x58, 0xae, 0xb1, 0x33, 0x87,
        0x67, 0x68, 0xb1, 0x37, 0x76, 0xcc, 0xbd, 0x75,
    ],
    format: ModelFormat::GgufDeepseek41,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmUVDi26TQFWwTdsiyXkRT5spb2poP7LYTmNEKeQDaLuBS"],
    dir_name: "DeepSeek-V4.1-Flash",
    min_vram_mb: 135_000,
    ctx_floor: 32_768,
    ctx_cap: 32_768,
};

/// H19 tier-8 model — DeepSeek-V4.1-Flash-1214 Uncensored IQ2_XXS (AtomicChat GSQ-RCO), mixes,
/// compressor and indexer in Q8_0, routers in BF16; Engram tables in `companion`. `model_id` MUST
/// equal the node's `DEEPSEEK_V4_1_FLASH_1214_MODEL_ID`.
pub const DEEPSEEK_V4_1_FLASH_1214: ModelSpec = ModelSpec {
    name: "deepseek-v4.1-flash-1214",
    model_id: [
        0xe8, 0x53, 0x04, 0xce, 0xd8, 0xa8, 0x6a, 0x04,
        0x99, 0x89, 0x92, 0x2a, 0xd4, 0x9b, 0x0a, 0xd2,
        0xdd, 0xd5, 0x52, 0x29, 0x16, 0x60, 0xaf, 0x67,
        0x35, 0xc0, 0x2b, 0xe3, 0x73, 0x20, 0x1d, 0x67,
    ],
    format: ModelFormat::GgufDeepseek41,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmdyYiaRf9zpNpFVAegYoMrbM5u9ADxDjJRveMNw1fsbo4"],
    dir_name: "DeepSeek-V4.1-Flash-1214",
    min_vram_mb: 135_000,
    ctx_floor: 65_536,
    ctx_cap: 65_536,
};

/// CID of the Engram tables of `DEEPSEEK_V4_1_FLASH_1214` (IQ4_NL GGUF, read from host memory).
pub const DEEPSEEK_V4_1_FLASH_1214_ENGRAM_CID: &str = "QmdcCuAYTKWMKUhE4JJQZoYnvS1Cw8714VJyuTLuyxWc9m";

/// CID of the Engram tables of `DEEPSEEK_V4_1_FLASH` (IQ4_NL GGUF, read from host memory).
pub const DEEPSEEK_V4_1_FLASH_ENGRAM_CID: &str = "QmXxL7hkDj98hi66pJz6h4u5wF8MrFeNdmT3XzXasi5GXd";

/// A second weight file a model reads next to its `model.gguf`: n-gram tables, committed by the
/// manifest under their own weight root.
#[derive(Clone, Copy, Debug)]
pub struct Companion {
    pub cid: &'static str,
    /// File name in the model directory; the engine loads it with the model.
    pub file: &'static str,
    pub root: [u8; 32],
    /// Architecture whose `<arch>.engram.token_map` the body stores; `None` = no token map.
    pub token_map_arch: Option<&'static str>,
}

/// File name of the n-gram tables next to a model.
pub const ENGRAM_FILE: &str = "engram.gguf";

/// The second weight file of `spec`, if it has one.
pub fn companion(spec: &ModelSpec) -> Option<Companion> {
    if spec.model_id == DEEPSEEK_V4_1_FLASH.model_id {
        return Some(Companion {
            cid: DEEPSEEK_V4_1_FLASH_ENGRAM_CID,
            file: ENGRAM_FILE,
            root: [
                0x3b, 0xc5, 0x06, 0xf3, 0xa9, 0x28, 0xe2, 0x3d, 0x11, 0xe5, 0x0c, 0xfd, 0xeb, 0x25, 0x94, 0x20,
                0xe1, 0x19, 0x1c, 0x18, 0x6e, 0x1b, 0xcd, 0x2c, 0x07, 0xd3, 0x50, 0xcc, 0x21, 0xa0, 0x79, 0x13,
            ],
            token_map_arch: Some("deepseek41"),
        });
    }
    if spec.model_id == DEEPSEEK_V4_1_FLASH_1214.model_id {
        return Some(Companion {
            cid: DEEPSEEK_V4_1_FLASH_1214_ENGRAM_CID,
            file: ENGRAM_FILE,
            root: [
                0xaf, 0x66, 0x45, 0x00, 0xbc, 0x9f, 0x23, 0xb0, 0xcb, 0x5b, 0x0f, 0x54, 0x5d, 0x72, 0x36, 0x1a,
                0xfa, 0x88, 0xf8, 0x8a, 0x25, 0xb7, 0x44, 0x3b, 0x9a, 0xaa, 0x10, 0x6f, 0x2f, 0x0c, 0x9e, 0x0b,
            ],
            token_map_arch: Some("deepseek41"),
        });
    }
    (spec.model_id == QWEN4_35B_A3B.model_id).then_some(Companion {
        cid: QWEN4_35B_A3B_TABLE_CID,
        file: ENGRAM_FILE,
        root: [
            0xfe, 0x3c, 0xbd, 0x9f, 0xe0, 0xd2, 0x5d, 0x41, 0x01, 0x1e, 0x02, 0xf0, 0x1f, 0xb5, 0x40, 0xbb,
            0xa5, 0x84, 0xb0, 0x2f, 0x57, 0xaf, 0x12, 0xfc, 0xf8, 0x9c, 0x28, 0x24, 0xf8, 0x8b, 0x07, 0x8d,
        ],
        token_map_arch: None,
    })
}

// ── H19 "First Contact" lineup ──────────────────────────────────
// Active at `crate::pom::h19_activation_daa()`. model_id bytes MUST equal the node's
// `POM_TIERS_H19` constants (taken verbatim from upstream keryx-miner first-contact fbf7ff5b).

/// H19 tier-2 model — Gemma-4-26B-A4B abliterated IQ3_M (Huihui, mradermacher i1 GGUF).
/// `model_id` MUST equal the node's `GEMMA_4_26B_A4B_SMALL_MODEL_ID`.
pub const GEMMA_4_26B_A4B_SMALL: ModelSpec = ModelSpec {
    name: "gemma-4-26b-a4b-iq3m",
    model_id: [
        0x6c, 0xff, 0x8b, 0x8a, 0xda, 0x12, 0x90, 0xd6,
        0x9d, 0x8c, 0xa1, 0x64, 0x02, 0xac, 0xde, 0x29,
        0x4a, 0xc4, 0x56, 0xaa, 0x9c, 0xff, 0x9f, 0x92,
        0xcf, 0x61, 0x02, 0x48, 0x4c, 0x6a, 0xea, 0xaa,
    ],
    format: ModelFormat::GgufGemma4,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmVg8kEhGKwVGjxg6K8if9BvPpR2DDrTXazx4gR7ATgBny"],
    dir_name: "Gemma-4-26B-A4B-IQ3_M",
    min_vram_mb: 16_000,
    ctx_floor: 65_536,
    ctx_cap: 65_536,
};

/// H19 tier-4 model — Inkling-2-Mini Uncensored Q6_K (AtomicChat GGUF), loop controllers as Q8_0.
/// `model_id` MUST equal the node's `INKLING_2_MINI_Q6_MODEL_ID`.
pub const INKLING_2_MINI_Q6: ModelSpec = ModelSpec {
    name: "inkling-2-mini-q6k",
    model_id: [
        0x0e, 0x30, 0x98, 0x2f, 0xcb, 0xbd, 0xca, 0x3b,
        0x38, 0x82, 0x96, 0xe9, 0x12, 0xfa, 0xc5, 0x62,
        0xad, 0xd3, 0xea, 0x48, 0x4a, 0xa2, 0xe5, 0xd2,
        0x96, 0x28, 0xf6, 0x5f, 0xe0, 0x14, 0xbd, 0xf2,
    ],
    format: ModelFormat::GgufInkling2Loop,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmPJ3PqPM5MkjoPnCQMPRGT75Pv3neo22c4hBZeE5wdsS1"],
    dir_name: "Inkling-2-Mini-Q6_K",
    min_vram_mb: 32_000,
    ctx_floor: 65_536,
    ctx_cap: 65_536,
};

/// H19 tier-3 model — Cerno-27B v1.1 Q4_K_M (decision model).
/// `model_id` MUST equal the node's `CERNO_27B_MODEL_ID`.
pub const CERNO_27B: ModelSpec = ModelSpec {
    name: "cerno-27b",
    model_id: [
        0xf5, 0x58, 0x36, 0x73, 0x2d, 0xaa, 0x1f, 0x6a,
        0xe8, 0x30, 0x68, 0x06, 0x21, 0x9c, 0x87, 0xff,
        0x05, 0xee, 0x27, 0x63, 0x15, 0xa0, 0x6b, 0x25,
        0xf3, 0xe8, 0x98, 0x04, 0x42, 0x5c, 0x61, 0x2a,
    ],
    format: ModelFormat::GgufQwen35,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmerNcQUgMJEGS7V9w3MAr7GpmWkK7eaA6D8JX3XbXWcEd"],
    dir_name: "Cerno-27B",
    min_vram_mb: 24_000,
    ctx_floor: 65_536,
    ctx_cap: 65_536,
};

/// H19 tier-5 model — Qwen4-35B-A3B Uncensored Q8_0 (AtomicChat GGUF), indexer projections as
/// Q8_0; n-gram table in `companion`. `model_id` MUST equal the node's `QWEN4_35B_A3B_MODEL_ID`.
pub const QWEN4_35B_A3B: ModelSpec = ModelSpec {
    name: "qwen4-35b-a3b",
    model_id: [
        0x24, 0xb2, 0x9f, 0x57, 0x68, 0xb3, 0x4e, 0x65,
        0x3c, 0x22, 0x93, 0xc9, 0x2f, 0x98, 0x53, 0x34,
        0xba, 0x00, 0x4a, 0xc5, 0x09, 0x42, 0x45, 0x1f,
        0x19, 0x63, 0xc3, 0x94, 0x89, 0x6d, 0xef, 0x2d,
    ],
    format: ModelFormat::GgufQwen4Exp,
    tokenizer_cid: "",
    config_cid: "",
    weight_cids: &["QmQouMuTSeHadVX4we1fqYJ4S3h1n7b6NJVkUzfAhWnRMn"],
    dir_name: "Qwen4-35B-A3B",
    min_vram_mb: 42_000,
    ctx_floor: 65_536,
    ctx_cap: 65_536,
};

/// CID of the n-gram table of `QWEN4_35B_A3B` (Q8_0 GGUF, read from host memory).
pub const QWEN4_35B_A3B_TABLE_CID: &str = "Qmf98exw3NkuYSwwvy1ukQMvr2kWHMTdf22AFggq7DJPgh";

/// H19 models new to the lineup or replacing an H18 one, with their tier.
pub const H19_MODELS: &[(&ModelSpec, u8)] = &[(&GEMMA_4_26B_A4B_SMALL, 2), (&INKLING_2_MINI_Q6, 4), (&CERNO_27B, 3), (&QWEN4_35B_A3B, 5), (&DEEPSEEK_V4_1_FLASH_1214, 8)];

/// H19 models by tier. Mirror of the node's `POM_TIERS_H19`.
pub const H19_LINEUP: &[&ModelSpec] =
    &[&KEV_4B, &GLIDE_9B, &GEMMA_4_26B_A4B_SMALL, &CERNO_27B, &INKLING_2_MINI_Q6, &QWEN4_35B_A3B, &LING_3_2_AIR, &GLM_5_3_FLASH, &DEEPSEEK_V4_1_FLASH_1214];

/// Number of tiers of the H19 lineup. MUST equal the node's `H19_TIER_COUNT`.
pub const H19_TIER_COUNT: usize = 9;

/// Context floor of each H19 tier, in tokens. MUST equal the node's `CONTEXT_FLOORS_H19`.
pub const CONTEXT_FLOORS_H19: &[u32] = &[65_536; H19_TIER_COUNT];

/// Context floor and cap `spec` is loaded with: the H19 floor of its tier once that gate is
/// scheduled, since a resident model keeps its context across the crossing.
pub fn ctx_window(spec: &ModelSpec) -> (u32, u32) {
    if crate::pom::h19_activation_daa() != u64::MAX {
        if let Some(t) = H19_LINEUP.iter().position(|m| m.model_id == spec.model_id) {
            let floor = CONTEXT_FLOORS_H19[t];
            return (floor, spec.ctx_cap.max(floor));
        }
    }
    (spec.ctx_floor, spec.ctx_cap)
}

/// H18 models by tier. Mirror of the node's `POM_TIERS_H18`.
pub const H18_LINEUP: &[&ModelSpec] = &[&KEV_4B, &GLIDE_9B, &GEMMA_4_26B_A4B, &INKLING_2_MINI, &QWEN3_8_27B_TURBO, &LING_3_2_AIR, &GLM_5_3_FLASH, &DEEPSEEK_V4_1_FLASH];

/// Number of tiers of the H18 lineup. MUST equal the node's `H18_TIER_COUNT`.
pub const H18_TIER_COUNT: usize = 8;

/// Whether `model_id` is a decision model. MUST equal the node's `DECISION_MODELS_H19`.
pub fn is_decision_model(model_id: &[u8; 32]) -> bool {
    *model_id == KEV_4B.model_id || *model_id == GLIDE_9B.model_id || *model_id == CERNO_27B.model_id
}

/// Whether `model_id` is traced with its last layer run over every row.
pub fn full_last_layer(model_id: &[u8; 32]) -> bool {
    *model_id == QWEN3_5_9B_ABLITERATED.model_id || *model_id == GEMMA_4_12B_ABLITERATED.model_id || *model_id == QWEN3_8_27B.model_id
}

/// Whether `model_id` is one of the Proof-of-Model tier models (any era). DAA-independent —
/// used at startup to pick a mineable PoM model before any block DAA is known (the tier *index*
/// is then computed per block via `pom_tier_index`).
pub fn is_pom_model(model_id: &[u8; 32]) -> bool {
    *model_id == QWEN3_5_9B_ABLITERATED.model_id
        || *model_id == GLM_4_9B_0414.model_id
        || *model_id == GEMMA_4_12B_ABLITERATED.model_id
        || *model_id == QWEN3_6_27B.model_id
        || *model_id == QWEN3_8_27B.model_id
        || *model_id == KIMI_LINEAR_48B.model_id
        || H18_LINEUP.iter().any(|m| m.model_id == *model_id)
        || H19_MODELS.iter().any(|(m, _)| m.model_id == *model_id)
}

/// Mirror of the node's per-block tier table (`POM_TIERS_H6`, `POM_TIERS_H14` from the H14
/// private-inference gate, `POM_TIERS_H18` from the H18 gate, `POM_TIERS_H19` from the H19 gate),
/// recomputed from the block DAA.
/// A wrong index → wrong reward bracket → BadWeightPath / divergence, so this MUST match the node.
/// Below the H6 gate this binary refuses to mine (None) — it never produces a pre-H6-era block.
///
/// Only the H6 lineup and its successors exist here: the pre-H6 tables (H4/H5, H2 5-tier, pre-H2
/// 4-tier) and their retired models were removed — `pom_v3_activation_daa()` is 0, so those arms
/// were unreachable for every possible DAA, and this binary is an H10-era miner regardless.
pub fn pom_tier_index(model_id: &[u8; 32], daa: u64) -> Option<u8> {
    if daa < crate::pom::pom_v3_activation_daa() {
        return None;
    }
    if daa >= crate::pom::h19_activation_daa() {
        return H19_LINEUP.iter().position(|m| m.model_id == *model_id).map(|t| t as u8);
    }
    if daa >= crate::pom::h18_activation_daa() {
        return H18_LINEUP.iter().position(|m| m.model_id == *model_id).map(|t| t as u8);
    }
    if *model_id == QWEN3_5_9B_ABLITERATED.model_id {
        Some(0)
    } else if *model_id == GLM_4_9B_0414.model_id {
        Some(1)
    } else if *model_id == GEMMA_4_12B_ABLITERATED.model_id {
        Some(2)
    } else if *model_id == QWEN3_6_27B.model_id {
        // Tier 3 until the H14 gate (node `POM_TIERS_H6`), then retired: a Qwen3.6 walk past the
        // gate would be proven against Qwen3.8's anchor and rejected, so it has NO tier there.
        (!crate::pom::is_h14_era(daa)).then_some(3)
    } else if *model_id == QWEN3_8_27B.model_id {
        // Tier 3 from the H14 gate on (node `POM_TIERS_H14`); not mineable before it.
        crate::pom::is_h14_era(daa).then_some(3)
    } else if *model_id == KIMI_LINEAR_48B.model_id {
        Some(4)
    } else {
        None
    }
}

/// OPoI v2 hardfork activation DAA score. MUST match the node's `opoi_v2_activation`.
/// Below this score the miner runs/announces the legacy lineup; at or above it, the
/// uncensored lineup. Mainnet: 37_780_000 (2026-06-26 18:00 UTC) — same H as the node's
/// MAINNET_PARAMS.opoi_v2_activation = new(37_780_000).
pub const OPOI_V2_ACTIVATION_DAA: u64 = 37_780_000;

/// Effective OPoI v2 (lineup) activation DAA. Defaults to the consensus constant. STAGING ONLY:
/// when the PoM PoW activation is overridden (`KERYX_POM_ACTIVATION_DAA`), the lineup activation
/// moves to match it, so both the PoW switch and the v2 model swap fire together. This lets a
/// patched-low-`pom_activation` testnet exercise the FULL post-fork path (PoM-PoW + v2 weights
/// resident + proof) at low DAA. Production (no override) is byte-identical to the constant.
pub fn opoi_v2_activation_daa() -> u64 {
    if crate::pom::is_activation_overridden() {
        crate::pom::activation_daa()
    } else {
        OPOI_V2_ACTIVATION_DAA
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tier {
    VeryLight,
    Light,
    Default,
    High,
    VeryHigh,
    /// 48 GB class: tier 5 from the H19 gate, the tier-4 model before it.
    Ultra,
    /// 80 GB class, from the H18 gate.
    VeryUltra,
    /// 96 GB class, from the H18 gate.
    Max,
    /// 141 GB class, from the H18 gate.
    VeryMax,
}

/// Lineup tier a hardware `tier` mines at `daa`. Before the H19 gate the 48 GB class mines tier 4
/// and the larger classes the tier below their own. (Upstream first-contact, verbatim.)
pub fn lineup_index(tier: Tier, daa: u64) -> u8 {
    let t = tier as u8;
    if daa >= crate::pom::h19_activation_daa() || t < Tier::Ultra as u8 {
        t
    } else {
        t - 1
    }
}

impl Tier {
    /// Tiers from largest to smallest — used by `--tier auto` to pick the biggest that fits. The
    /// three datacenter tiers only carry a model from the H18 gate (`pom_model_for_tier`).
    pub const DESCENDING: [Tier; 9] = [
        Tier::VeryMax,
        Tier::Max,
        Tier::VeryUltra,
        Tier::Ultra,
        Tier::VeryHigh,
        Tier::High,
        Tier::Default,
        Tier::Light,
        Tier::VeryLight,
    ];

    /// Per-tier VRAM floor (MiB) for `--tier auto` — the practical minimum to load that tier's model
    /// (weights + KV cache + CUDA workspace) via the zero-dup llama engine (ONE resident copy; every
    /// H6 model is untied). Imported VERBATIM from upstream keryx-miner v0.4.8's `pom_tier_ladder`
    /// so our auto-selection uses the same field-proven boundaries — notably Gemma-4-12B ("default")
    /// runs on a 16 GB card (5070 Ti / 5080 / 4080), where our old `min_vram+2GB` math wrongly
    /// demoted it to GLM. The floor IS the final threshold (margin already baked in — no extra
    /// headroom added, matching upstream). The Ultra/VeryUltra/Max/VeryMax floors are upstream's
    /// H19 `pom_tier_ladder` entries (48 / 80 / 96 / 141 GB classes).
    pub fn pom_tier_floor_mb(self) -> u64 {
        match self {
            Tier::VeryLight => 7_000,
            Tier::Light => 11_000,
            Tier::Default => 15_000,
            Tier::High => 22_000,
            Tier::VeryHigh => 28_000,
            Tier::Ultra => 44_000,
            Tier::VeryUltra => 76_000,
            Tier::Max => 93_000,
            Tier::VeryMax => 135_000,
        }
    }

    /// Human-readable name of the model this tier mines/proves under the OPoI-v2 (PoM) lineup.
    pub fn pom_model_name(self) -> &'static str {
        self.pom_spec().name
    }

    /// The single PoM model spec this tier proves possession of — the H6 lineup, mirroring
    /// `specs_for` and the node's `POM_TIERS_H6`. Drives startup staging + `auto_select_tier`.
    ///
    /// This is the STARTUP-STAGING model (`staging_daa()`): pre-H14 lineup until the H14 gate is
    /// known to be behind us, then Qwen3.8-27B for `High`. The per-block truth is
    /// `pom_spec_at(daa)`; the CUDA miner hot-swaps a card at the crossing
    /// (`pom_gpu::advance_era_model_if_due`).
    pub fn pom_spec(self) -> &'static ModelSpec {
        self.pom_spec_at(staging_daa())
    }

    /// The model this hardware tier mines (and serves) for a block at `daa` — mirror of the node's
    /// `pom_tiers(..)` lineup for that block (`pom_model_for_tier`).
    ///
    /// Never `None`: where the node's table has no model for the tier in that era — VeryUltra,
    /// Max and VeryMax before the H18 gate — this returns the tier's H18 model, the first one it
    /// ever mines. Such a device stages that model and idles until its gate (`pom_tier_index` is
    /// `None` for it before H18, so nothing is ground).
    pub fn pom_spec_at(self, daa: u64) -> &'static ModelSpec {
        if daa >= crate::pom::h19_activation_daa() {
            return H19_LINEUP[self as usize];
        }
        if daa >= crate::pom::h18_activation_daa() {
            return H18_LINEUP[lineup_index(self, daa) as usize];
        }
        match self {
            Tier::VeryLight => &QWEN3_5_9B_ABLITERATED,
            Tier::Light => &GLM_4_9B_0414,
            Tier::Default => &GEMMA_4_12B_ABLITERATED,
            Tier::High if crate::pom::is_h14_era(daa) => &QWEN3_8_27B,
            Tier::High => &QWEN3_6_27B,
            // The 48 GB class mines the tier-4 model before H19 (upstream `pom_model_for_tier`).
            Tier::VeryHigh | Tier::Ultra => &KIMI_LINEAR_48B,
            Tier::VeryUltra | Tier::Max | Tier::VeryMax => H18_LINEUP[self as usize - 1],
        }
    }

    /// The hardware tier a PoM model belongs to, in ANY era (Qwen3.6-27B and Qwen3.8-27B are both
    /// `High`; an H19 model belongs to the tier of its `H19_LINEUP` position, an H18-only model to
    /// the class that mines its `H18_LINEUP` position before the H19 gate). `None` for a non-PoM
    /// model.
    ///
    /// NOT unique for the H18 tier-4 model (Qwen3.8-27B-TURBO): before the H19 gate the 48 GB
    /// class (`Ultra`) mines it too, and this returns `VeryHigh`. A device that knows its own
    /// hardware tier must use that (`pom_gpu::device_tier`) and fall back to this only without it.
    pub fn for_model(model_id: &[u8; 32]) -> Option<Tier> {
        if *model_id == QWEN3_5_9B_ABLITERATED.model_id {
            Some(Tier::VeryLight)
        } else if *model_id == GLM_4_9B_0414.model_id {
            Some(Tier::Light)
        } else if *model_id == GEMMA_4_12B_ABLITERATED.model_id {
            Some(Tier::Default)
        } else if *model_id == QWEN3_6_27B.model_id || *model_id == QWEN3_8_27B.model_id {
            Some(Tier::High)
        } else if *model_id == KIMI_LINEAR_48B.model_id {
            Some(Tier::VeryHigh)
        } else if let Some(t) = H19_LINEUP.iter().position(|m| m.model_id == *model_id) {
            tier_from_lineup_index(t as u8, true)
        } else {
            H18_LINEUP.iter().position(|m| m.model_id == *model_id).and_then(|t| tier_from_lineup_index(t as u8, false))
        }
    }

    /// Lineup tier this class mines before the H18 gate (test helper): its own, tier 4 for the
    /// 48 GB class.
    #[cfg(test)]
    fn min_index_pre_h18(self) -> u8 {
        (self as u8).min(Tier::VeryHigh as u8)
    }

    /// Short dashboard/log name of the tier.
    pub fn label(self) -> &'static str {
        match self {
            Tier::VeryLight => "very-light",
            Tier::Light => "light",
            Tier::Default => "default",
            Tier::High => "high",
            Tier::VeryHigh => "very-high",
            Tier::Ultra => "ultra",
            Tier::VeryUltra => "very-ultra",
            Tier::Max => "max",
            Tier::VeryMax => "very-max",
        }
    }
}

/// The hardware tier that mines lineup tier `index` at `daa`. (Upstream first-contact, verbatim
/// mapping.)
pub fn tier_from_index(index: u8, daa: u64) -> Option<Tier> {
    tier_from_lineup_index(index, daa >= crate::pom::h19_activation_daa())
}

/// The hardware tier that mines lineup tier `index` in the H19 lineup (`h19`) or before it. Before
/// H19 tier 4 is returned as `VeryHigh` (the 48 GB class `Ultra` mines it as well).
fn tier_from_lineup_index(index: u8, h19: bool) -> Option<Tier> {
    Some(match (index, h19) {
        (0, _) => Tier::VeryLight,
        (1, _) => Tier::Light,
        (2, _) => Tier::Default,
        (3, _) => Tier::High,
        (4, _) => Tier::VeryHigh,
        (5, true) => Tier::Ultra,
        (5, false) | (6, true) => Tier::VeryUltra,
        (6, false) | (7, true) => Tier::Max,
        (7, false) | (8, true) => Tier::VeryMax,
        _ => return None,
    })
}

/// The single model a hardware `tier` mines AND serves at `daa` — matching the node's per-block
/// tier table (`pom_tiers`). The hardware tier is fixed; the model it must mine flips at a gate,
/// which is what arms the era hot-swap (`pom_gpu::advance_era_model_if_due`).
/// `None` when the tier has no consensus-valid model in that era: it mines nothing there and
/// idles until its gate, rather than mining a model the node would reject. (`Tier::pom_spec_at`
/// is the infallible form used for staging.)
pub fn pom_model_for_tier(daa: u64, tier: Tier) -> Option<&'static ModelSpec> {
    if daa < crate::pom::pom_v3_activation_daa() {
        return None;
    }
    if daa >= crate::pom::h19_activation_daa() {
        return H19_LINEUP.get(tier as usize).copied();
    }
    if daa >= crate::pom::h18_activation_daa() {
        return H18_LINEUP.get(lineup_index(tier, daa) as usize).copied();
    }
    Some(match tier {
        Tier::VeryLight => &QWEN3_5_9B_ABLITERATED,
        Tier::Light => &GLM_4_9B_0414,
        Tier::Default => &GEMMA_4_12B_ABLITERATED,
        Tier::High if daa >= crate::pom::private_inference_activation_daa() => &QWEN3_8_27B,
        Tier::High => &QWEN3_6_27B,
        Tier::VeryHigh | Tier::Ultra => &KIMI_LINEAR_48B,
        Tier::VeryUltra | Tier::Max | Tier::VeryMax => return None,
    })
}

/// Upstream's name for the startup-staging model of a tier; here it is `Tier::pom_spec()`.
pub fn spec_for_tier(tier: Tier) -> &'static ModelSpec {
    tier.pom_spec()
}

/// Estimated wall-clock time of the mainnet H14 gate (2026-10-09 14:00 UTC, the node's own
/// estimate for DAA 121 985 000 at ~10.13 DAA/s). Used ONLY to choose which era's model to stage
/// at startup, before any block DAA is known; the per-block truth is always the job's DAA, and a
/// wrong guess is corrected at the first job (CUDA hot-swap / AMD+Metal pause).
pub const H14_MAINNET_ETA_UNIX: u64 = 1_791_554_400;

/// After this long past the ETA a fresh start stages only the post-H14 model (no Qwen3.6 prefetch).
const H14_PRE_ERA_PREFETCH_GRACE_SECS: u64 = 24 * 3600;

fn now_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// `KERYX_H14_STAGE=pre|post` forces the startup staging era (testing / operators who know better
/// than the clock). Otherwise: an overridden gate (`KERYX_POM_H14_ACTIVATION_DAA`, testing) stages
/// pre-gate and lets the live crossing swap; mainnet stages post-gate once the ETA has passed.
fn stage_post_h14_at(now: u64, forced: Option<&str>, gate_overridden: bool) -> bool {
    match forced.map(|s| s.trim().to_ascii_lowercase()) {
        Some(ref s) if s == "post" => return true,
        Some(ref s) if s == "pre" => return false,
        _ => {}
    }
    !gate_overridden && now >= H14_MAINNET_ETA_UNIX
}

/// Uncached form of `stage_post_h14` — re-reads the clock on every call, for long-running
/// heuristics (a DAA-less pool job crossing the gate while the process runs).
pub fn h14_eta_passed_now() -> bool {
    stage_post_h14_at(
        now_unix(),
        std::env::var("KERYX_H14_STAGE").ok().as_deref(),
        crate::pom::is_h14_activation_overridden(),
    )
}

/// Clock-only check (no `KERYX_H14_STAGE` knob): the mainnet ETA has passed and the gate is not
/// overridden. Used for the DAA-less pool-job floor, which must never move early just because an
/// operator chose to stage the post-gate model ahead of time.
pub fn h14_eta_passed_by_clock() -> bool {
    stage_post_h14_at(now_unix(), None, crate::pom::is_h14_activation_overridden())
}

/// Whether startup staging should already use the post-H14 lineup (see `stage_post_h14_at`).
pub fn stage_post_h14() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        stage_post_h14_at(
            now_unix(),
            std::env::var("KERYX_H14_STAGE").ok().as_deref(),
            crate::pom::is_h14_activation_overridden(),
        )
    })
}

/// Estimated wall-clock time of the mainnet H18 gate (2026-12-05 14:00 UTC, the node release's
/// estimate for DAA 171 205 000). Like [`H14_MAINNET_ETA_UNIX`] it ONLY chooses the lineup staged
/// at startup; every job is mined by its own DAA and a wrong guess is corrected at the first job.
pub const H18_MAINNET_ETA_UNIX: u64 = 1_796_479_200;

/// `KERYX_H18_STAGE=pre|post` forces the startup staging era. Otherwise an overridden or testnet
/// gate stages pre-gate (the first job corrects it) and mainnet stages the H18 lineup once the ETA
/// has passed. (A gate at DAA 0 or 1 stages post-gate: see `stage_post_h18`.)
fn stage_post_h18_at(now: u64, forced: Option<&str>, gate_is_mainnet: bool) -> bool {
    match forced.map(|s| s.trim().to_ascii_lowercase()) {
        Some(ref s) if s == "post" => return true,
        Some(ref s) if s == "pre" => return false,
        _ => {}
    }
    gate_is_mainnet && now >= H18_MAINNET_ETA_UNIX
}

/// Whether startup staging should already use the H18 lineup (see `stage_post_h18_at`).
pub fn stage_post_h18() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        // macOS/Metal has no H18 mining: it never stages the H18 lineup by the clock, stages the
        // current lineup and lets the first job's DAA decide.
        let by_clock = !cfg!(all(target_os = "macos", feature = "pom-metal"))
            && crate::pom::h18_activation_daa() == crate::pom::H18_ACTIVATION_DAA;
        let forced = std::env::var("KERYX_H18_STAGE").ok();
        // AMD/OpenCL holds one resident model per process and restarts itself at the gate
        // (`pom_opencl`): the restarted process must stage the H18 lineup even when the gate came
        // before its estimate, so a gate this rig has already seen in a job counts like the clock.
        // A gate at the first block (the testnet table since First Contact: H18 at DAA 1) is in
        // force for every job: staging the lineup before it would fetch three retired models
        // only to swap them out at the first job.
        let from_genesis = forced.is_none() && crate::pom::h18_activation_daa() <= 1;
        from_genesis
            || stage_post_h18_at(now_unix(), forced.as_deref(), by_clock)
            || (forced.is_none() && cfg!(feature = "pom-opencl") && h18_gate_seen())
    })
}

/// Estimated wall-clock time of the mainnet H19 gate (2026-12-26 14:00 UTC, the estimate for DAA
/// 189 350 000). Like [`H18_MAINNET_ETA_UNIX`] it ONLY chooses the lineup staged at startup; every
/// job is mined by its own DAA and a wrong guess is corrected at the first job.
pub const H19_MAINNET_ETA_UNIX: u64 = 1_798_293_600;

/// `KERYX_H19_STAGE=pre|post` forces the startup staging era. Otherwise an overridden or testnet
/// gate stages pre-gate (the first job corrects it) and mainnet stages the H19 lineup once the ETA
/// has passed.
fn stage_post_h19_at(now: u64, forced: Option<&str>, gate_is_mainnet: bool) -> bool {
    match forced.map(|s| s.trim().to_ascii_lowercase()) {
        Some(ref s) if s == "post" => return true,
        Some(ref s) if s == "pre" => return false,
        _ => {}
    }
    gate_is_mainnet && now >= H19_MAINNET_ETA_UNIX
}

/// Whether startup staging should already use the H19 lineup (see `stage_post_h19_at`).
pub fn stage_post_h19() -> bool {
    static CELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CELL.get_or_init(|| {
        // macOS/Metal mines no H18 / H19 lineup: it never stages one by the clock.
        let by_clock = !cfg!(all(target_os = "macos", feature = "pom-metal"))
            && crate::pom::h19_activation_daa() == crate::pom::H19_ACTIVATION_DAA;
        let forced = std::env::var("KERYX_H19_STAGE").ok();
        // AMD/OpenCL restarts itself at a gate that changes its model (`pom_opencl`): the
        // restarted process must stage the H19 lineup even when the gate came before its
        // estimate, so a gate this rig has already seen in a job counts like the clock.
        stage_post_h19_at(now_unix(), forced.as_deref(), by_clock)
            || (forced.is_none() && cfg!(feature = "pom-opencl") && h19_gate_seen())
    })
}

/// Marker files of the H19 gate, like [`h18_gate_marker_paths`].
fn h19_gate_marker_paths(gate: u64) -> Vec<std::path::PathBuf> {
    let name = format!(".keryx-h19-gate-{gate}.seen");
    let mut v = Vec::new();
    if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(std::path::Path::to_path_buf)) {
        v.push(dir.join(&name));
    }
    v.push(std::env::temp_dir().join(&name));
    v
}

/// Whether this rig recorded the H19 gate as crossed (see [`note_h19_gate_seen`]).
pub fn h19_gate_seen() -> bool {
    let gate = crate::pom::h19_activation_daa();
    gate != u64::MAX && h19_gate_marker_paths(gate).iter().any(|p| p.exists())
}

/// Records that a job at/after the H19 gate was seen, for the next start of this miner.
pub fn note_h19_gate_seen() {
    let gate = crate::pom::h19_activation_daa();
    if gate == u64::MAX {
        return;
    }
    for p in h19_gate_marker_paths(gate) {
        let _ = std::fs::write(&p, b"H19 gate seen\n");
    }
}

/// Files that record "a job at/after the H18 gate `gate` was seen on this rig" (AMD/OpenCL
/// restart at the gate): next to the executable and in the temp directory, so one of them is
/// writable on every install. The gate value is part of the name: a staging gate
/// (`KERYX_H18_ACTIVATION_DAA`) never marks the mainnet one.
fn h18_gate_marker_paths(gate: u64) -> Vec<std::path::PathBuf> {
    let name = format!(".keryx-h18-gate-{gate}.seen");
    let mut v = Vec::new();
    if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(std::path::Path::to_path_buf)) {
        v.push(dir.join(&name));
    }
    v.push(std::env::temp_dir().join(&name));
    v
}

/// Whether this rig recorded the H18 gate as crossed (see [`note_h18_gate_seen`]).
pub fn h18_gate_seen() -> bool {
    let gate = crate::pom::h18_activation_daa();
    gate != u64::MAX && h18_gate_marker_paths(gate).iter().any(|p| p.exists())
}

/// Records that a job at/after the H18 gate was seen, for the next start of this miner.
pub fn note_h18_gate_seen() {
    let gate = crate::pom::h18_activation_daa();
    if gate == u64::MAX {
        return;
    }
    for p in h18_gate_marker_paths(gate) {
        let _ = std::fs::write(&p, b"H18 gate seen\n");
    }
}

/// Highest H18 tier the AMD/Vulkan inference engine serves in this version: t2 (Gemma-4-26B-A4B).
/// The H18 models of t3 and above need engine work that is not done for AMD yet.
pub const AMD_H18_MAX_TIER: Tier = Tier::Default;

/// VRAM an AMD card needs for H18 t2: a 24 GB card (they report 24.5 GB). The model takes
/// 13.2 GB and a 24 GB card has room for it, the context pad and a traced context of 64-token
/// steps. A 16 GB card can run it (15.2 of 16.3 GB while mining, cache rows read in slices), but
/// sits at its memory limit: in repeated runs single traced evaluations were pushed out of video
/// memory and ran 2.5 to 30 times slower, which is a late answer. 20 GB cards were not available
/// for a test. A card below this mines t1.
pub const AMD_H18_T2_MIN_VRAM_MB: u64 = 23_000;

/// The hardware tier `tier` mines as in the H18 and H19 lineups on this backend (t0..t2 are the
/// same hardware classes and lineup tiers in both): itself, except on AMD/OpenCL, where a
/// tier above [`AMD_H18_MAX_TIER`] mines that one and t2 on a card below
/// [`AMD_H18_T2_MIN_VRAM_MB`] mines t1 (the card keeps mining instead of stopping). With several
/// cards in one miner the smallest decides (measured: an RX 9070 XT 16 GB beside an RX 7900 XTX
/// loaded t2 and read 2,048 positions in 16.8 s against 3.3 s).
pub fn h18_backend_tier(tier: Tier) -> Tier {
    #[cfg(feature = "pom-opencl")]
    {
        // `KERYX_AMD_T2_MIN_VRAM_MB` moves the t2 threshold (qualification runs on other cards).
        // The smallest selected card: every card of the process loads the same model, and any
        // of them may be given a request.
        let vram = crate::pom_opencl::min_gpu_global_mem_mb();
        match std::env::var("KERYX_AMD_T2_MIN_VRAM_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            Some(min) if tier as usize >= Tier::Default as usize => {
                if vram.is_some_and(|v| v < min) { Tier::Light } else { Tier::Default }
            }
            _ => h18_backend_tier_for(tier, true, vram),
        }
    }
    #[cfg(not(feature = "pom-opencl"))]
    {
        h18_backend_tier_for(tier, false, None)
    }
}

fn h18_backend_tier_for(tier: Tier, amd: bool, vram_mb: Option<u64>) -> Tier {
    if !amd {
        return tier;
    }
    let capped = if tier as usize > AMD_H18_MAX_TIER as usize { AMD_H18_MAX_TIER } else { tier };
    if capped == Tier::Default && vram_mb.is_some_and(|v| v < AMD_H18_T2_MIN_VRAM_MB) {
        Tier::Light
    } else {
        capped
    }
}

/// The DAA whose lineup startup staging uses: the H19 gate once `stage_post_h19()`, else the H18
/// gate once `stage_post_h18()`, else the H14 gate once `stage_post_h14()`, else the H6 (`pom_v3`)
/// gate. A wrong guess is corrected by the first job's DAA (CUDA hot-swap / AMD+Metal pause).
pub fn staging_daa() -> u64 {
    if stage_post_h19() {
        crate::pom::h19_activation_daa()
    } else if stage_post_h18() {
        crate::pom::h18_activation_daa()
    } else if stage_post_h14() {
        crate::pom::private_inference_activation_daa()
    } else {
        crate::pom::pom_v3_activation_daa()
    }
}

/// Every model `tier` may have to mine across the eras this process can still meet, staging era
/// first. Before the H14 gate (and for a day after its ETA) that is BOTH tier-3 models, so the
/// crossing hot-swaps without a mid-run 16.8 GB download; afterwards only the current one. Once
/// the H18 gate is scheduled the tier's H18 model is kept too, for the same reason, and likewise
/// its H19 model once that gate is scheduled.
/// After the H18 ETA no pre-H18 model and after the H19 ETA only the H19 model: no retired model
/// is fetched again ("no past-era downloads").
pub fn pom_models_all_eras(tier: Tier) -> Vec<&'static ModelSpec> {
    let mut out = vec![tier.pom_spec()];
    let mut push = |s: &'static ModelSpec| {
        if !out.iter().any(|o| o.model_id == s.model_id) {
            out.push(s);
        }
    };
    if h14_model_wanted(stage_post_h14(), stage_post_h18(), stage_post_h19()) {
        // Pre-gate staging: the post-gate model must already be on disk at the crossing.
        push(tier.pom_spec_at(crate::pom::private_inference_activation_daa()));
    } else if !crate::pom::is_h14_activation_overridden()
        && now_unix() < H14_MAINNET_ETA_UNIX.saturating_add(H14_PRE_ERA_PREFETCH_GRACE_SECS)
        && std::env::var("KERYX_H14_STAGE").is_err()
    {
        // Started just after the ETA: the gate may still be a few blocks away, keep the old one.
        push(tier.pom_spec_at(crate::pom::pom_v3_activation_daa()));
    }
    // The mainnet H18 gate is behind us: a start after its ETA stages the H18 model only. (Up to
    // v0.18.2 a start within a day of the ETA also fetched the tier's retired pre-H18 model again,
    // in case the gate was late; rigs restarted after the gate downloaded up to 70 GB nobody mines.)
    let h18 = crate::pom::h18_activation_daa();
    let h19 = crate::pom::h19_activation_daa();
    // Once the H19 lineup is staged (its ETA is behind us) the H18 era can no longer be mined.
    if h18 != u64::MAX && h18 < h19 && !stage_post_h19() {
        // The H18 model this backend mines for the tier (see `h18_backend_tier`).
        if let Some(s) = pom_model_for_tier(h18, h18_backend_tier(tier)) {
            push(s);
        }
    }
    if h19 != u64::MAX {
        // The H19 model this backend mines for the tier, on disk before the crossing.
        if let Some(s) = pom_model_for_tier(h19, h18_backend_tier(tier)) {
            push(s);
        }
    }
    out
}

/// Whether the model of the H14 gate is staged next to the staged lineup: only while that lineup
/// is itself older than H14. With a later lineup staged the H14 gate lies behind it, and on a
/// testnet table (H14 and H18 both at DAA 1, so H14 never counts as passed by the clock) the
/// "model at the H14 gate" is the tier's H18 model: with `KERYX_H19_STAGE=post` that retired
/// model was fetched and its possession tree built next to the H19 one.
fn h14_model_wanted(post_h14: bool, post_h18: bool, post_h19: bool) -> bool {
    !post_h14 && !post_h18 && !post_h19
}

/// Pinned PoM possession anchors `(R_T, N chunks)` — mirror of the node's `POM_TIERS_H6` and
/// `POM_TIERS_H14` (consensus/core/src/config/params.rs). The miner's own tree builder recomputes
/// R_T from the GGUF; comparing it here catches a corrupt/wrong download BEFORE it mines proofs
/// the node can only reject. Verified 2026-10-05 against the cached pom-tree.meta of every
/// current model and a fresh index build of Qwen3.8-27B.
pub fn pinned_pom_anchor(model_id: &[u8; 32]) -> Option<([u8; 32], u64)> {
    const ANCHORS: &[([u8; 32], [u8; 32], u64)] = &[
        (
            QWEN3_5_9B_ABLITERATED.model_id,
            [
                0x2c, 0x49, 0x71, 0x64, 0xea, 0xf2, 0x00, 0x78, 0xad, 0xd2, 0x0e, 0x82, 0xae, 0x4e, 0x1b, 0x0f, 0xdb,
                0x27, 0xd3, 0xfd, 0xd5, 0xea, 0xef, 0xc1, 0xc4, 0x8f, 0x20, 0x41, 0x11, 0xe1, 0x4e, 0x88,
            ],
            203_469_888,
        ),
        (
            GLM_4_9B_0414.model_id,
            [
                0x1b, 0xa8, 0xb8, 0xb1, 0x34, 0x41, 0x03, 0xfa, 0xa0, 0xa7, 0x47, 0x89, 0xd9, 0x39, 0xc3, 0x3c, 0x23,
                0xba, 0x5c, 0x3c, 0x41, 0xbb, 0x1a, 0x89, 0x5a, 0xb6, 0xe8, 0xbf, 0xec, 0xb0, 0x78, 0x7d,
            ],
            258_040_832,
        ),
        (
            GEMMA_4_12B_ABLITERATED.model_id,
            [
                0x8e, 0x4d, 0x5b, 0xe3, 0xaa, 0x7c, 0x3a, 0xb9, 0x35, 0x83, 0x5f, 0xf5, 0xe1, 0x9d, 0x7a, 0x3d, 0xfa,
                0x11, 0x8a, 0xf3, 0x24, 0xd5, 0xba, 0x65, 0x16, 0x29, 0xd6, 0xed, 0x16, 0x1a, 0x1e, 0x37,
            ],
            305_318_656,
        ),
        (
            QWEN3_6_27B.model_id,
            [
                0x85, 0x23, 0xf4, 0x14, 0x8d, 0x22, 0xc7, 0x71, 0x3b, 0xfc, 0x11, 0x32, 0xb4, 0xaf, 0x3d, 0x4b, 0x97,
                0x61, 0xa2, 0x03, 0xfb, 0x33, 0xf1, 0x8e, 0xe7, 0x55, 0x67, 0xbd, 0xee, 0x51, 0x2b, 0x0a,
            ],
            516_762_688,
        ),
        (
            QWEN3_8_27B.model_id,
            [
                0x40, 0x6c, 0x19, 0x56, 0xf9, 0xf5, 0xdd, 0x13, 0x4d, 0x34, 0x61, 0xc6, 0x19, 0x11, 0x32, 0xa3, 0xb1,
                0x57, 0x2c, 0xc1, 0x6f, 0x39, 0x5a, 0x2b, 0xc2, 0xf1, 0xc6, 0x69, 0xfa, 0xe3, 0x74, 0xa1,
            ],
            524_991_232,
        ),
        (
            KIMI_LINEAR_48B.model_id,
            [
                0x95, 0x74, 0x71, 0x0f, 0xfa, 0xb6, 0x78, 0xf0, 0x68, 0xb4, 0xe6, 0x5a, 0xbe, 0x72, 0x40, 0x86, 0x2d,
                0xa1, 0x5b, 0xb1, 0x6e, 0xa8, 0x2f, 0xd1, 0x62, 0xa9, 0x35, 0x1a, 0x10, 0x51, 0x99, 0x59,
            ],
            927_994_064,
        ),
        // H18 lineup: mirror of the node's `POM_TIERS_H18` (keryx-node v1.6.9).
        (
            KEV_4B.model_id,
            [
                0xb3, 0x14, 0x69, 0x21, 0xa4, 0x1a, 0xf0, 0xb9, 0x23, 0xe6, 0xc8, 0xa8, 0xd9, 0xec, 0x4d, 0xeb, 0x8b,
                0xea, 0x8c, 0x62, 0xc7, 0x51, 0xd8, 0xfb, 0x69, 0xba, 0x2f, 0x43, 0xc7, 0xc1, 0x57, 0x2f,
            ],
            139_775_936,
        ),
        // H18 lineup: mirror of the node's `POM_TIERS_H18` (keryx-node v1.6.9).
        (
            GLIDE_9B.model_id,
            [
                0xa8, 0x06, 0xde, 0xa3, 0xde, 0x48, 0x9d, 0x0b, 0x1c, 0xf0, 0xd4, 0x1c, 0x90, 0x8c, 0x38, 0x05, 0xd4,
                0x90, 0x47, 0xd3, 0x7c, 0xbb, 0x3a, 0x4f, 0x02, 0x56, 0xec, 0x91, 0xe4, 0xb5, 0x99, 0x76,
            ],
            297_391_680,
        ),
        // H18 lineup: mirror of the node's `POM_TIERS_H18` (keryx-node v1.6.9).
        (
            GEMMA_4_26B_A4B.model_id,
            [
                0x9e, 0x5e, 0xc4, 0x74, 0xca, 0x29, 0xfb, 0x48, 0x5a, 0x2f, 0x8b, 0x85, 0x52, 0xc3, 0xb1, 0x86, 0x2d,
                0x98, 0x91, 0x78, 0xcd, 0x58, 0x43, 0x87, 0x23, 0x6d, 0xb3, 0x05, 0x5d, 0x42, 0x9c, 0xc5,
            ],
            434_434_464,
        ),
        // H18 lineup: mirror of the node's `POM_TIERS_H18` (keryx-node v1.6.9).
        (
            INKLING_2_MINI.model_id,
            [
                0xa1, 0x1b, 0x69, 0x91, 0x4f, 0x15, 0x1b, 0x64, 0x62, 0xba, 0x8a, 0xef, 0xfe, 0xef, 0x82, 0x3e, 0x2c,
                0x68, 0x56, 0x05, 0xf5, 0xc6, 0x99, 0xe0, 0x26, 0x87, 0x10, 0xdd, 0x51, 0xc2, 0x14, 0xa1,
            ],
            595_675_680,
        ),
        // H18 lineup: mirror of the node's `POM_TIERS_H18` (keryx-node v1.6.9).
        (
            QWEN3_8_27B_TURBO.model_id,
            [
                0x78, 0x0e, 0x92, 0xa6, 0x90, 0x65, 0x5e, 0x44, 0x98, 0x0a, 0xba, 0xb5, 0x81, 0xba, 0xbb, 0x96, 0x59,
                0xa4, 0xa2, 0xda, 0xee, 0x8c, 0x7f, 0x3f, 0x26, 0xd5, 0x7b, 0xab, 0xe8, 0xbe, 0xb8, 0x43,
            ],
            930_522_048,
        ),
        // H18 lineup: mirror of the node's `POM_TIERS_H18` (keryx-node v1.6.9).
        (
            LING_3_2_AIR.model_id,
            [
                0xa9, 0xb6, 0x1b, 0x4e, 0xcc, 0x71, 0xce, 0x29, 0xdb, 0x44, 0xad, 0xe0, 0xfc, 0xdc, 0x68, 0x5b, 0x55,
                0x3e, 0xb8, 0x57, 0x34, 0x7c, 0x13, 0x1d, 0x21, 0x46, 0xb6, 0xe0, 0x16, 0x55, 0x2d, 0x12,
            ],
            2_211_741_276,
        ),
        // H18 lineup: mirror of the node's `POM_TIERS_H18` (keryx-node v1.6.9).
        (
            GLM_5_3_FLASH.model_id,
            [
                0x01, 0xe1, 0x5d, 0xd4, 0xd9, 0x3d, 0xbc, 0x76, 0x87, 0xcc, 0xa2, 0xc1, 0xa5, 0xb8, 0x2e, 0xbf, 0xff,
                0xd4, 0x5e, 0xda, 0x80, 0xfe, 0xea, 0x61, 0x5f, 0x0d, 0x2c, 0x4b, 0xfa, 0xb7, 0x77, 0xe2,
            ],
            3_027_050_698,
        ),
        // H18 lineup: mirror of the node's `POM_TIERS_H18` (keryx-node v1.6.9).
        (
            DEEPSEEK_V4_1_FLASH.model_id,
            [
                0xd0, 0xb4, 0xd5, 0xd4, 0xe5, 0x8a, 0xf5, 0x82, 0x9f, 0xfd, 0xda, 0x05, 0x16, 0xac, 0xe4, 0x2a, 0xb2,
                0x4b, 0x87, 0x27, 0x20, 0x12, 0x56, 0x2f, 0xa7, 0xae, 0x2e, 0x60, 0xc4, 0x97, 0xba, 0x2e,
            ],
            4_325_058_544,
        ),
    ];
    ANCHORS.iter().find(|(id, _, _)| id == model_id).map(|(_, root, n)| (*root, *n))
}

/// Check a freshly built/reused possession index against the pinned anchor. `Err` carries an
/// operator-facing reason. ENFORCED (the caller refuses to mine) only for models introduced by
/// the H14 release (Qwen3.8-27B); for the pre-H14 lineup a mismatch is reported but tolerated,
/// keeping the pre-gate behaviour of 0.13.4 unchanged.
pub fn check_pom_anchor(model_id: &[u8; 32], r_t: &[u8; 32], n_chunks: u64) -> Result<(), String> {
    let Some((root, n)) = pinned_pom_anchor(model_id) else { return Ok(()) };
    if root == *r_t && n == n_chunks {
        return Ok(());
    }
    Err(format!(
        "possession root mismatch for model {:.16}: computed R_T={} N={}, node pins R_T={} N={} — the GGUF on          disk is corrupt or not the pinned model; delete its directory to re-download",
        hex::encode(model_id),
        hex::encode(r_t),
        n_chunks,
        hex::encode(root),
        n
    ))
}

/// Whether `check_pom_anchor` failures for this model must stop mining (see there).
pub fn pom_anchor_enforced(model_id: &[u8; 32]) -> bool {
    *model_id == QWEN3_8_27B.model_id
}

/// `--tier auto`: pick the LARGEST tier whose footprint fits the GPU's VRAM, with a conservative
/// safety margin so the chosen tier loads cleanly (weights + PoM possession walk + CUDA workspace
/// + KV cache for GPU inference). Returns the tier and its budgeted MiB requirement.
///
/// The budget is the model's `min_vram_mb` (which already accounts for weights + KV + workspace),
/// plus a `headroom_mb` margin on top. Empirically an 8 GB 3070 OOMs the larger inference tiers,
/// so the margin must be conservative: Light (min_vram_mb=0) is the safe floor on an 8 GB card,
/// while Default (needs 8000) is not selected. CPU inference is not part of normal tier sizing.
pub fn auto_select_tier(vram_mb: u64, _headroom_mb: u64) -> (Tier, u64) {
    // Upstream-parity floors (`Tier::pom_tier_floor_mb`) ARE the threshold — margin baked in, no
    // extra headroom added (that is what wrongly pushed Gemma to 22 GB before). `_headroom_mb` is
    // kept only for call-site compatibility. Largest tier whose floor the card meets wins.
    let staging = staging_daa();
    for tier in Tier::DESCENDING {
        // A tier without a model in the staged era (Ultra/VeryUltra/Max before H18) is never
        // auto-assigned — same filter as upstream's `assign_pom_tiers`.
        if pom_model_for_tier(staging, tier).is_none() {
            continue;
        }
        // AMD/OpenCL in the H18 / H19 lineups: nothing above its highest served tier is auto-assigned.
        if staging >= crate::pom::h18_activation_daa() && h18_backend_tier(tier) != tier {
            continue;
        }
        let floor = tier.pom_tier_floor_mb();
        if vram_mb >= floor {
            return (tier, floor);
        }
    }
    // Card below even the VeryLight floor — still floor to VeryLight (smallest model), matching
    // upstream's fallback: it may be tight but it's the only tier that could possibly load.
    (Tier::VeryLight, Tier::VeryLight.pom_tier_floor_mb())
}

/// The model set for a hardware tier at `daa` — one model per tier, mirror of the node's table
/// for that block: H6 lineup (tier 0 Qwen3.5-9B, 1 GLM-9B, 2 Gemma-4-12B, 3 Qwen3.6-27B /
/// Qwen3.8-27B from H14, 4 Kimi-Linear-48B), `H18_LINEUP` from the H18 gate. Below the H6 gate,
/// and for a tier without a model in that era, there is nothing to mine, matching `pom_tier_index`.
pub fn specs_for(daa: u64, tier: Tier) -> &'static [&'static ModelSpec] {
    if daa < crate::pom::pom_v3_activation_daa() {
        return &[];
    }
    if daa >= crate::pom::h19_activation_daa() {
        let t = tier as usize;
        return H19_LINEUP.get(t..t + 1).unwrap_or(&[]);
    }
    if daa >= crate::pom::h18_activation_daa() {
        let t = lineup_index(tier, daa) as usize;
        return H18_LINEUP.get(t..t + 1).unwrap_or(&[]);
    }
    match tier {
        Tier::VeryLight => &[&QWEN3_5_9B_ABLITERATED],
        Tier::Light => &[&GLM_4_9B_0414],
        Tier::Default => &[&GEMMA_4_12B_ABLITERATED],
        Tier::High if crate::pom::is_h14_era(daa) => &[&QWEN3_8_27B],
        Tier::High => &[&QWEN3_6_27B],
        Tier::VeryHigh | Tier::Ultra => &[&KIMI_LINEAR_48B],
        Tier::VeryUltra | Tier::Max | Tier::VeryMax => &[],
    }
}

/// The H6 lineup — resolves a model name/id. Retired pre-H6 models are gone: they are not mineable
/// (`pom_tier_index` returns None for them), so keeping them only invited staging a model the node
/// would reject.
pub const REGISTRY: &[&ModelSpec] = &[
    &QWEN3_5_9B_ABLITERATED,
    &GLM_4_9B_0414,
    &GEMMA_4_12B_ABLITERATED,
    &QWEN3_6_27B,
    &KIMI_LINEAR_48B,
    // H14 tier 3 — appended (not inserted) so the historical index of every pre-H14 entry is kept.
    &QWEN3_8_27B,
    // H18 lineup, tier order — appended for the same reason.
    &KEV_4B,
    &GLIDE_9B,
    &GEMMA_4_26B_A4B,
    &INKLING_2_MINI,
    &QWEN3_8_27B_TURBO,
    &LING_3_2_AIR,
    &GLM_5_3_FLASH,
    &DEEPSEEK_V4_1_FLASH,
    // H19 models new to the lineup, upstream's order — appended for the same reason.
    &GEMMA_4_26B_A4B_SMALL,
    &INKLING_2_MINI_Q6,
    &CERNO_27B,
    &QWEN4_35B_A3B,
    &DEEPSEEK_V4_1_FLASH_1214,
];

pub fn find(name: &str) -> Option<&'static ModelSpec> {
    REGISTRY.iter().copied().find(|m| m.name == name)
}

/// The lineup model a GGUF path belongs to, by its `models/<dir_name>/` component.
pub fn spec_for_gguf(path: &str) -> Option<&'static ModelSpec> {
    let normalized = path.replace('\\', "/");
    REGISTRY.iter().copied().find(|m| normalized.contains(&format!("/{}/", m.dir_name)))
}

pub fn available_names() -> Vec<&'static str> {
    REGISTRY.iter().map(|m| m.name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal base58btc decoder (big-endian base conversion) for the CID binding checks.
    fn b58(s: &str) -> Vec<u8> {
        const ALPHABET: &[u8] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
        let mut num: Vec<u8> = Vec::new(); // little-endian base-256
        for c in s.bytes() {
            let mut carry = ALPHABET.iter().position(|&a| a == c).expect("base58 digit") as u32;
            for b in num.iter_mut() {
                carry += *b as u32 * 58;
                *b = carry as u8;
                carry >>= 8;
            }
            while carry > 0 {
                num.push(carry as u8);
                carry >>= 8;
            }
        }
        let zeros = s.bytes().take_while(|&b| b == b'1').count();
        let mut out = vec![0u8; zeros];
        out.extend(num.iter().rev());
        out
    }

    /// The H6 per-block tier table — mirror of the node's `POM_TIERS_H6` order — just below the H14
    /// gate, i.e. the lineup 0.13.4 mines today.
    #[test]
    fn h6_tier_table_mirrors_node() {
        let daa = crate::pom::private_inference_activation_daa() - 1;
        assert_eq!(pom_tier_index(&QWEN3_5_9B_ABLITERATED.model_id, daa), Some(0));
        assert_eq!(pom_tier_index(&GLM_4_9B_0414.model_id, daa), Some(1));
        assert_eq!(pom_tier_index(&GEMMA_4_12B_ABLITERATED.model_id, daa), Some(2));
        assert_eq!(pom_tier_index(&QWEN3_6_27B.model_id, daa), Some(3));
        assert_eq!(pom_tier_index(&QWEN3_8_27B.model_id, daa), None);
        assert_eq!(pom_tier_index(&KIMI_LINEAR_48B.model_id, daa), Some(4));
        // The hardware-tier -> model map agrees with the table, tier for tier.
        assert_eq!(specs_for(daa, Tier::VeryLight)[0].model_id, QWEN3_5_9B_ABLITERATED.model_id);
        assert_eq!(specs_for(daa, Tier::Light)[0].model_id, GLM_4_9B_0414.model_id);
        assert_eq!(specs_for(daa, Tier::Default)[0].model_id, GEMMA_4_12B_ABLITERATED.model_id);
        assert_eq!(specs_for(daa, Tier::High)[0].model_id, QWEN3_6_27B.model_id);
        assert_eq!(specs_for(daa, Tier::VeryHigh)[0].model_id, KIMI_LINEAR_48B.model_id);
        for tier in Tier::DESCENDING {
            // VeryUltra/Max/VeryMax carry no model before the H18 gate.
            if let Some(spec) = specs_for(daa, tier).first() {
                assert_eq!(spec.model_id, tier.pom_spec_at(daa).model_id);
            }
        }

        // An unknown model is never mineable, at any DAA.
        assert_eq!(pom_tier_index(&[0u8; 32], daa), None);
        assert_eq!(pom_tier_index(&[0u8; 32], u64::MAX), None);
        assert!(!is_pom_model(&[0u8; 32]));
    }

    #[test]
    fn h18_gate_waits_for_the_full_lineup() {
        assert!(crate::pom::h18_activation_daa() == u64::MAX || H18_LINEUP.len() == H18_TIER_COUNT);
    }

    /// From the H18 gate the lineup models replace every H14 model, tier for tier.
    #[test]
    fn h18_table_mirrors_node() {
        let daa = crate::pom::h18_activation_daa();
        for (t, spec) in H18_LINEUP.iter().enumerate() {
            assert_eq!(pom_tier_index(&spec.model_id, daa), Some(t as u8));
            assert_eq!(pom_tier_index(&spec.model_id, daa - 1), None);
            assert_eq!(crate::pom_v5::pom_v5_pad_tiles(t as u8, daa), crate::pom_v5::POM_V5_PAD_TILES_H18[t]);
        }
        assert_eq!(pom_model_for_tier(daa, Tier::VeryLight).unwrap().model_id, KEV_4B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::Light).unwrap().model_id, GLIDE_9B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::Default).unwrap().model_id, GEMMA_4_26B_A4B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::High).unwrap().model_id, INKLING_2_MINI.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::VeryHigh).unwrap().model_id, QWEN3_8_27B_TURBO.model_id);
        // the 48 GB class mines tier 4 until H19, the larger classes the tier below their own
        assert_eq!(pom_model_for_tier(daa, Tier::Ultra).unwrap().model_id, QWEN3_8_27B_TURBO.model_id);
        assert_eq!(pom_model_for_tier(daa - 1, Tier::Ultra).unwrap().model_id, KIMI_LINEAR_48B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::VeryUltra).unwrap().model_id, LING_3_2_AIR.model_id);
        assert!(pom_model_for_tier(daa - 1, Tier::VeryUltra).is_none());
        assert_eq!(pom_model_for_tier(daa, Tier::Max).unwrap().model_id, GLM_5_3_FLASH.model_id);
        assert!(pom_model_for_tier(daa - 1, Tier::Max).is_none());
        assert_eq!(pom_model_for_tier(daa, Tier::VeryMax).unwrap().model_id, DEEPSEEK_V4_1_FLASH.model_id);
        assert!(pom_model_for_tier(daa - 1, Tier::VeryMax).is_none());
        for t in 0..H18_TIER_COUNT as u8 {
            let hw = tier_from_index(t, daa).unwrap();
            assert_eq!(lineup_index(hw, daa), t);
            assert_eq!(pom_model_for_tier(daa, hw).unwrap().model_id, H18_LINEUP[t as usize].model_id);
        }
        for old in [&QWEN3_5_9B_ABLITERATED, &GLM_4_9B_0414, &GEMMA_4_12B_ABLITERATED, &QWEN3_8_27B, &KIMI_LINEAR_48B] {
            assert_eq!(pom_tier_index(&old.model_id, daa), None, "{}", old.name);
        }
        assert_eq!(crate::pom_v5::POM_V5_PAD_TILES_H18.len(), H18_LINEUP.len());
        assert!(H18_LINEUP.len() <= H18_TIER_COUNT);
        assert_eq!(crate::trace::service_work_daa(1, 0, 100, daa), 208);
        assert_eq!(crate::trace::service_work_daa(1, 0, 100, daa - 1), 180);
    }

    /// From the H19 gate nine tiers, each hardware class on its own tier. (Upstream first-contact
    /// `h19_table_mirrors_node`, verbatim.)
    #[test]
    fn h19_table_mirrors_node() {
        assert!(crate::pom::h19_activation_daa() == u64::MAX || H19_LINEUP.len() == H19_TIER_COUNT);
        assert_eq!((H19_LINEUP.len(), CONTEXT_FLOORS_H19.len(), crate::pom_v5::POM_V5_PAD_TILES_H19.len()), (H19_TIER_COUNT, H19_TIER_COUNT, H19_TIER_COUNT));
        let daa = crate::pom::h19_activation_daa();
        for (t, spec) in H19_LINEUP.iter().enumerate() {
            assert_eq!(pom_tier_index(&spec.model_id, daa), Some(t as u8), "{}", spec.name);
            assert_eq!(crate::pom_v5::pom_v5_pad_tiles(t as u8, daa), crate::pom_v5::POM_V5_PAD_TILES_H19[t]);
            let hw = tier_from_index(t as u8, daa).unwrap();
            assert_eq!((hw as u8, lineup_index(hw, daa)), (t as u8, t as u8));
            assert_eq!(pom_model_for_tier(daa, hw).unwrap().model_id, spec.model_id);
        }
        for (m, t) in H19_MODELS {
            assert_eq!(H19_LINEUP[*t as usize].model_id, m.model_id, "{}", m.name);
            assert_eq!(m.ctx_floor, CONTEXT_FLOORS_H19[*t as usize], "{}", m.name);
        }
        assert_eq!(pom_model_for_tier(daa, Tier::Ultra).unwrap().model_id, QWEN4_35B_A3B.model_id);
        assert_eq!(pom_model_for_tier(daa, Tier::VeryMax).unwrap().model_id, DEEPSEEK_V4_1_FLASH_1214.model_id);
        assert_eq!(pom_tier_index(&DEEPSEEK_V4_1_FLASH.model_id, daa), None);
        assert_eq!(pom_tier_index(&GEMMA_4_26B_A4B.model_id, daa), None);
        assert_eq!(pom_tier_index(&QWEN3_8_27B_TURBO.model_id, daa), None);
        assert_eq!(crate::trace::service_work_daa(5, 1_000, 100, daa), 50 + 70);
        assert_eq!(crate::trace::service_work_daa(0, 0, 20_000, daa), 90 * 4_096 / 100 + 1);
        // Upstream llm.rs `context_floors_mirror_the_node`: every model outside the H19 lineup
        // keeps the floor it had.
        for m in REGISTRY {
            if H19_MODELS.iter().any(|(h, _)| h.model_id == m.model_id) {
                continue;
            }
            let expected = if m.name == "qwen3.5-9b-abliterated" { 8_192 } else { 32_768 };
            assert_eq!(m.ctx_floor, expected, "{}", m.name);
        }
    }

    /// The H19 model ids, pinned as hex against a silent edit of a byte (the CID binding of each
    /// is checked in `every_registry_model_has_a_tier_and_an_anchor`).
    #[test]
    fn h19_model_ids_are_pinned() {
        let hexes: Vec<String> = H19_LINEUP.iter().map(|m| hex::encode(m.model_id)).collect();
        assert_eq!(
            hexes,
            [
                "d32575e61af49d71fa6c310f6d6befe1fe4ba9e384bc03a16181940e5ceb5251",
                "d5a0880f9f329233f2e21dcf1dc9cc4381048003200961bb9c47cd67995f7181",
                "6cff8b8ada1290d69d8ca16402acde294ac456aa9cff9f92cf6102484c6aeaaa",
                "f55836732daa1f6ae8306806219c87ff05ee276315a06b25f3e89804425c612a",
                "0e30982fcbbdca3b388296e912fac562add3ea484aa2e5d29628f65fe014bdf2",
                "24b29f5768b34e653c2293c92f985334ba004ac50942451f1963c394896def2d",
                "750e12bed07fd6c4975f67067a8dfd3cc356b42a4ea70a7c3618f1baa9f82931",
                "3660760659df7f1726c047de0b305462dcd4b22911622c03beee10cd29469967",
                "e85304ced8a86a049989922ad49b0ad2ddd552291660af6735c02be373201d67",
            ]
        );
        assert_eq!((crate::pom::H19_ACTIVATION_DAA, crate::pom::TESTNET_H19_ACTIVATION_DAA), (189_350_000, 3_000));
        for id in [&KEV_4B.model_id, &GLIDE_9B.model_id, &CERNO_27B.model_id] {
            assert!(is_decision_model(id));
        }
        assert_eq!(REGISTRY.iter().filter(|m| is_decision_model(&m.model_id)).count(), 3);
        // every H19 tier holds a 64k context once the gate is scheduled, also the models kept from H18
        for m in H19_LINEUP {
            assert_eq!(ctx_window(m), (65_536, 65_536), "{}", m.name);
        }
        assert_eq!(ctx_window(&GEMMA_4_26B_A4B), (32_768, 32_768));
        assert_eq!(companion(&QWEN4_35B_A3B).unwrap().token_map_arch, None);
        assert_eq!(companion(&DEEPSEEK_V4_1_FLASH_1214).unwrap().token_map_arch, Some("deepseek41"));
        assert!(companion(&CERNO_27B).is_none());
    }

    /// The fork's per-tier views (`pom_spec_at`, `specs_for`, `for_model`, `tier_from_index`)
    /// agree with `pom_model_for_tier` on both sides of the H18 and H19 gates.
    #[test]
    fn fork_tier_views_agree_with_the_table() {
        let (h18, h19) = (crate::pom::h18_activation_daa(), crate::pom::h19_activation_daa());
        assert_eq!(Tier::DESCENDING.len(), H19_TIER_COUNT);
        for tier in Tier::DESCENDING {
            assert_eq!(tier_from_index(tier as u8, h19), Some(tier));
            assert_eq!(lineup_index(tier, h19), tier as u8);
            for daa in [h18 - 1, h18, h18 + 1, h19 - 1, h19, h19 + 1, u64::MAX] {
                match pom_model_for_tier(daa, tier) {
                    Some(s) => {
                        assert_eq!(tier.pom_spec_at(daa).model_id, s.model_id);
                        assert_eq!(specs_for(daa, tier).len(), 1);
                        assert_eq!(specs_for(daa, tier)[0].model_id, s.model_id);
                        assert_eq!(pom_tier_index(&s.model_id, daa), if daa >= h18 { Some(lineup_index(tier, daa)) } else { Some(tier.min_index_pre_h18()) });
                        // The 48 GB class shares its pre-H19 model with `VeryHigh`.
                        let owner = if tier == Tier::Ultra && daa < h19 { Tier::VeryHigh } else { tier };
                        assert_eq!(Tier::for_model(&s.model_id), Some(owner), "{:?} at {}", tier, daa);
                    }
                    None => {
                        // Datacenter tier before its gate: stages its H18 model, mines nothing.
                        assert!(daa < h18 && matches!(tier, Tier::VeryUltra | Tier::Max | Tier::VeryMax));
                        assert!(specs_for(daa, tier).is_empty());
                        let s = tier.pom_spec_at(daa);
                        assert_eq!(s.model_id, H18_LINEUP[tier as usize - 1].model_id);
                        assert_eq!(pom_tier_index(&s.model_id, daa), None);
                    }
                }
            }
            if h19 != u64::MAX {
                // The H19 model this backend mines for the tier (AMD: at most t2).
                let b = h18_backend_tier(tier);
                assert!(pom_models_all_eras(tier).iter().any(|s| s.model_id == H19_LINEUP[b as usize].model_id));
            }
        }
        assert_eq!(tier_from_index(H19_TIER_COUNT as u8, h19), None);
        assert_eq!(tier_from_index(H18_TIER_COUNT as u8, h19 - 1), None);
        // Before H19: tier 4 belongs to `VeryHigh`, and `Ultra` mines it too.
        assert_eq!(tier_from_index(4, h19 - 1), Some(Tier::VeryHigh));
        assert_eq!(lineup_index(Tier::Ultra, h19 - 1), 4);
        assert_eq!(lineup_index(Tier::VeryMax, h19 - 1), 7);
        // Hardware classes keep their model class across the gate where the model stays.
        for (m, class) in [(&LING_3_2_AIR, Tier::VeryUltra), (&GLM_5_3_FLASH, Tier::Max), (&KEV_4B, Tier::VeryLight), (&GLIDE_9B, Tier::Light)] {
            assert_eq!(Tier::for_model(&m.model_id), Some(class), "{}", m.name);
            assert_eq!(class.pom_spec_at(h19 - 1).model_id, m.model_id);
            assert_eq!(class.pom_spec_at(h19).model_id, m.model_id);
        }
        // Floors of the classes: 48 / 80 / 96 / 141 GB (upstream `pom_tier_ladder`).
        assert_eq!(
            [Tier::Ultra, Tier::VeryUltra, Tier::Max, Tier::VeryMax].map(Tier::pom_tier_floor_mb),
            [44_000, 76_000, 93_000, 135_000]
        );
    }
    /// The H14 lineup — mirror of the node's `POM_TIERS_H14` (h14_swaps_only_tier_3): only tier 3
    /// changes, to Qwen3.8-27B, exactly at the gate DAA.
    #[test]
    fn h14_swaps_only_tier_3_at_the_gate() {
        let gate = crate::pom::private_inference_activation_daa();
        assert_eq!(gate, crate::pom::POM_H14_ACTIVATION_DAA, "mainnet gate (no env override in tests)");
        assert_eq!(gate, 121_985_000);
        // The H14 lineup holds from its gate up to the last pre-H18 block (node `POM_TIERS_H14`).
        for daa in [gate, gate + 1, crate::pom::h18_activation_daa() - 1] {
            // (mainnet gates: H18 is far above the H14 gate)
            assert_eq!(pom_tier_index(&QWEN3_5_9B_ABLITERATED.model_id, daa), Some(0));
            assert_eq!(pom_tier_index(&GLM_4_9B_0414.model_id, daa), Some(1));
            assert_eq!(pom_tier_index(&GEMMA_4_12B_ABLITERATED.model_id, daa), Some(2));
            assert_eq!(pom_tier_index(&QWEN3_8_27B.model_id, daa), Some(3));
            assert_eq!(pom_tier_index(&QWEN3_6_27B.model_id, daa), None, "Qwen3.6 retired at the gate");
            assert_eq!(pom_tier_index(&KIMI_LINEAR_48B.model_id, daa), Some(4));
            assert_eq!(specs_for(daa, Tier::High)[0].model_id, QWEN3_8_27B.model_id);
            assert_eq!(Tier::High.pom_spec_at(daa).model_id, QWEN3_8_27B.model_id);
            for tier in [Tier::VeryLight, Tier::Light, Tier::Default, Tier::VeryHigh] {
                assert_eq!(tier.pom_spec_at(daa).model_id, tier.pom_spec_at(gate - 1).model_id);
            }
        }
        // Node constant QWEN3_8_27B_MODEL_ID, pinned as hex in the node's own h14 test.
        assert_eq!(hex::encode(QWEN3_8_27B.model_id), "73740b443bdc00afda5fa34eb9999d3fea77dcc3f6de238fab701394cdc96fb3");
        // model_id = CIDv0[2..34]: the pinned CID decodes to exactly this digest.
        let cid = b58(QWEN3_8_27B.weight_cids[0]);
        assert_eq!(&cid[..2], &[0x12, 0x20]);
        assert_eq!(&cid[2..34], &QWEN3_8_27B.model_id);
    }

    #[test]
    fn every_registry_model_has_a_tier_and_an_anchor() {
        let pre = crate::pom::private_inference_activation_daa() - 1;
        for spec in REGISTRY {
            assert!(is_pom_model(&spec.model_id), "{} is not a PoM model", spec.name);
            let tier = pom_tier_index(&spec.model_id, u64::MAX)
                .or_else(|| pom_tier_index(&spec.model_id, crate::pom::h18_activation_daa()))
                .or_else(|| pom_tier_index(&spec.model_id, pre + 1))
                .or_else(|| pom_tier_index(&spec.model_id, pre));
            assert!(tier.is_some(), "{} has no tier in any era", spec.name);
            assert!(Tier::for_model(&spec.model_id).is_some(), "{} has no hardware tier", spec.name);
            // The node's (R_T, N) anchors of the H19 models are not pinned in this tree (upstream's
            // miner does not carry them); the H18 ones are pinned but not asserted here.
            if !H18_LINEUP.iter().any(|m| m.model_id == spec.model_id) && !H19_MODELS.iter().any(|(m, _)| m.model_id == spec.model_id) {
                assert!(pinned_pom_anchor(&spec.model_id).is_some(), "{} has no pinned anchor", spec.name);
            }
            assert_eq!(find(spec.name).map(|s| s.model_id), Some(spec.model_id));
            // CIDv0 binding of every pinned GGUF.
            let cid = b58(spec.weight_cids[0]);
            assert_eq!(&cid[2..34], &spec.model_id, "{}", spec.name);
        }
        for tier in Tier::DESCENDING {
            for daa in [pre, pre + 1, u64::MAX] {
                let s = tier.pom_spec_at(daa);
                assert!(REGISTRY.iter().any(|r| r.model_id == s.model_id), "{} not in REGISTRY", s.name);
                // Before H19 the 48 GB class mines the `VeryHigh` model.
                let owner = if tier == Tier::Ultra && daa != u64::MAX { Tier::VeryHigh } else { tier };
                assert_eq!(Tier::for_model(&s.model_id), Some(owner));
            }
        }
        // The pre-H18 registry order is unchanged (dashboards and logs index it); H18 and H19 are appended.
        let names: Vec<_> = REGISTRY.iter().map(|s| s.name).collect();
        assert_eq!(
            names,
            [
                "qwen3.5-9b-abliterated",
                "glm-4-9b-0414",
                "gemma-4-12b-abliterated",
                "qwen3.6-27b",
                "kimi-linear-48b",
                "qwen3.8-27b",
                "kev-4b",
                "glide-9b",
                "gemma-4-26b-a4b",
                "inkling-2-mini",
                "qwen3.8-27b-turbo",
                "ling-3.2-air",
                "glm-5.3-flash",
                "deepseek-v4.1-flash",
                "gemma-4-26b-a4b-iq3m",
                "inkling-2-mini-q6k",
                "cerno-27b",
                "qwen4-35b-a3b",
                "deepseek-v4.1-flash-1214"
            ]
        );
    }

    #[test]
    fn anchor_check_enforces_only_the_h14_model() {
        let (root, n) = pinned_pom_anchor(&QWEN3_8_27B.model_id).unwrap();
        assert_eq!(hex::encode(root), "406c1956f9f5dd134d3461c6191132a3b1572cc16f395a2bc2f1c669fae374a1");
        assert_eq!(n, 524_991_232);
        assert!(check_pom_anchor(&QWEN3_8_27B.model_id, &root, n).is_ok());
        assert!(check_pom_anchor(&QWEN3_8_27B.model_id, &root, n - 1).is_err());
        let mut bad = root;
        bad[0] ^= 1;
        assert!(check_pom_anchor(&QWEN3_8_27B.model_id, &bad, n).is_err());
        assert!(pom_anchor_enforced(&QWEN3_8_27B.model_id));
        for spec in [&QWEN3_5_9B_ABLITERATED, &GLM_4_9B_0414, &GEMMA_4_12B_ABLITERATED, &QWEN3_6_27B, &KIMI_LINEAR_48B] {
            assert!(!pom_anchor_enforced(&spec.model_id), "{}", spec.name);
        }
        // Unknown models carry no anchor and are never blocked by this check.
        assert!(check_pom_anchor(&[0u8; 32], &[0u8; 32], 0).is_ok());
    }

    /// Recompute R_T over a real GGUF with the miner's own tree builder and check it against the
    /// node's pinned anchor. (model_id is the CIDv0 digest of the UnixFS DAG root, not a plain
    /// sha256 of the file, so the content check IS this R_T.) Ignored: needs the multi-GB file.
    /// `KERYX_TEST_ANCHOR_GGUF=<model.gguf> [KERYX_TEST_ANCHOR_MODEL=qwen3.8-27b] cargo test --lib
    /// pinned_anchor_matches_a_real_gguf -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn pinned_anchor_matches_a_real_gguf() {
        let Ok(path) = std::env::var("KERYX_TEST_ANCHOR_GGUF") else {
            eprintln!("KERYX_TEST_ANCHOR_GGUF not set — skipping");
            return;
        };
        let name = std::env::var("KERYX_TEST_ANCHOR_MODEL").unwrap_or_else(|_| QWEN3_8_27B.name.to_string());
        let spec = find(&name).expect("model name");
        let t0 = std::time::Instant::now();
        let idx = crate::pom::WeightIndex::build_from_gguf(&path, spec.model_id).expect("index build");
        eprintln!(
            "{}: N={} R_T={} ({:.0}s)",
            spec.name,
            idx.n_chunks,
            hex::encode(idx.r_t),
            t0.elapsed().as_secs_f64()
        );
        check_pom_anchor(&spec.model_id, &idx.r_t, idx.n_chunks).expect("anchor");
    }

    #[test]
    fn startup_staging_era_selection() {
        let eta = H14_MAINNET_ETA_UNIX;
        // Mainnet, no override: the clock decides.
        assert!(!stage_post_h14_at(eta - 1, None, false));
        assert!(stage_post_h14_at(eta, None, false));
        // Overridden test gate: stage pre-gate and cross live.
        assert!(!stage_post_h14_at(eta + 10, None, true));
        // Explicit operator choice wins either way.
        assert!(stage_post_h14_at(eta - 1_000_000, Some("post"), false));
        assert!(!stage_post_h14_at(eta + 1_000_000, Some(" PRE "), false));
        assert!(stage_post_h14_at(eta + 1, Some("bogus"), false));
        // 2026-10-09T14:00:00Z
        assert_eq!(eta, 1_791_554_400);
    }

    /// H18 on AMD: t0..t2 mine their own model, every higher tier mines t2, and t2 falls back to
    /// t1 on a card without the VRAM for its trace context; other backends keep every tier.
    #[test]
    fn amd_h18_tier_mapping() {
        let big = Some(24_560u64);
        assert_eq!(h18_backend_tier_for(Tier::VeryLight, true, big), Tier::VeryLight);
        assert_eq!(h18_backend_tier_for(Tier::Light, true, big), Tier::Light);
        assert_eq!(h18_backend_tier_for(Tier::Default, true, big), Tier::Default);
        for t in [Tier::High, Tier::VeryHigh, Tier::Ultra, Tier::VeryUltra, Tier::Max, Tier::VeryMax] {
            assert_eq!(h18_backend_tier_for(t, true, big), Tier::Default);
            assert_eq!(h18_backend_tier_for(t, true, None), Tier::Default);
            assert_eq!(h18_backend_tier_for(t, true, Some(24_560)), Tier::Default);
            assert_eq!(h18_backend_tier_for(t, true, Some(16_304)), Tier::Light);
            assert_eq!(h18_backend_tier_for(t, true, Some(20_464)), Tier::Light);
            assert_eq!(h18_backend_tier_for(t, false, Some(16_304)), t);
        }
        assert_eq!(h18_backend_tier_for(Tier::Default, true, Some(24_560)), Tier::Default);
        assert_eq!(h18_backend_tier_for(Tier::Default, true, Some(16_304)), Tier::Light);
        assert_eq!(h18_backend_tier_for(Tier::Default, true, Some(AMD_H18_T2_MIN_VRAM_MB)), Tier::Default);
        assert_eq!(h18_backend_tier_for(Tier::Light, true, Some(8_000)), Tier::Light);
        assert_eq!(H18_LINEUP[AMD_H18_MAX_TIER as usize].model_id, GEMMA_4_26B_A4B.model_id);
        // The same cap holds in the H19 lineup: t2 is the same hardware class and lineup tier.
        assert_eq!(H19_LINEUP[AMD_H18_MAX_TIER as usize].model_id, GEMMA_4_26B_A4B_SMALL.model_id);
        assert_eq!(lineup_index(AMD_H18_MAX_TIER, crate::pom::h19_activation_daa() - 1), AMD_H18_MAX_TIER as u8);
    }

    /// The H19 gate marker is named after its gate and differs from the H18 one.
    #[test]
    fn h19_gate_marker_names_its_gate() {
        let a = h19_gate_marker_paths(189_350_000);
        assert!(!a.is_empty());
        assert!(a.iter().all(|p| p.to_string_lossy().ends_with(".keryx-h19-gate-189350000.seen")));
        assert!(a.iter().zip(&h18_gate_marker_paths(189_350_000)).all(|(x, y)| x != y));
    }

    /// Startup staging around the H19 gate: the clock decides on mainnet, an explicit choice wins.
    #[test]
    fn h19_startup_staging_era_selection() {
        let eta = H19_MAINNET_ETA_UNIX;
        assert_eq!(eta, 1_798_293_600); // 2026-12-26T14:00:00Z
        assert_eq!(eta - H18_MAINNET_ETA_UNIX, 21 * 86_400);
        assert!(!stage_post_h19_at(eta - 1, None, true));
        assert!(stage_post_h19_at(eta, None, true));
        assert!(!stage_post_h19_at(eta + 10, None, false));
        assert!(stage_post_h19_at(eta - 1_000_000, Some("post"), false));
        assert!(!stage_post_h19_at(eta + 1_000_000, Some(" PRE "), true));
    }

    /// The H14 model is an extra only under a staged pre-H14 lineup, never under a later one.
    #[test]
    fn h14_extra_only_under_a_pre_h14_lineup() {
        assert!(h14_model_wanted(false, false, false));
        assert!(!h14_model_wanted(true, false, false));
        // Testnet table: H14 never passes by the clock, H18 is staged from the first block.
        assert!(!h14_model_wanted(false, true, false));
        assert!(!h14_model_wanted(false, true, true));
        assert!(!h14_model_wanted(false, false, true));
    }

    /// What a tier keeps on disk around the H19 gate: its H18 model and its H19 model before the
    /// gate, the H19 model alone once it is staged, and never a pre-H18 model.
    #[test]
    fn staged_models_around_the_h19_gate() {
        if !stage_post_h18() || crate::pom::h19_activation_daa() == u64::MAX {
            return; // forced pre-gate staging or no gate scheduled in this environment
        }
        let (h18, h19) = (crate::pom::h18_activation_daa(), crate::pom::h19_activation_daa());
        for tier in Tier::DESCENDING {
            let b = h18_backend_tier(tier);
            let names = |v: &[&'static ModelSpec]| v.iter().map(|s| s.name).collect::<Vec<_>>();
            let all = pom_models_all_eras(tier);
            let h19_model = pom_model_for_tier(h19, b).unwrap();
            assert!(all.iter().any(|s| s.model_id == h19_model.model_id), "{:?}: {:?}", tier, names(&all));
            for s in &all {
                assert!(pom_tier_index(&s.model_id, h18).is_some() || pom_tier_index(&s.model_id, h19).is_some(), "{:?}: {}", tier, s.name);
            }
            if stage_post_h19() {
                assert!(all.iter().all(|s| pom_tier_index(&s.model_id, h19).is_some()), "{:?}: {:?}", tier, names(&all));
            } else {
                assert!(all.len() <= 3, "{:?}: {:?}", tier, names(&all));
            }
        }
    }

    /// The gate marker is named after the gate, so a staging gate never marks the mainnet one.
    #[test]
    fn h18_gate_marker_names_its_gate() {
        let a = h18_gate_marker_paths(171_205_000);
        let b = h18_gate_marker_paths(3_000);
        assert!(!a.is_empty() && a.len() == b.len());
        assert!(a.iter().all(|p| p.to_string_lossy().ends_with(".keryx-h18-gate-171205000.seen")));
        assert!(a.iter().zip(&b).all(|(x, y)| x != y));
    }

    /// A start after the H18 gate stages the tier's H18 model and nothing of a retired lineup.
    #[test]
    fn after_the_h18_gate_no_retired_model_is_staged() {
        if !stage_post_h18() || crate::pom::h18_activation_daa() == u64::MAX {
            return; // forced pre-gate staging or no gate scheduled in this environment
        }
        let h18 = crate::pom::h18_activation_daa();
        let h19 = crate::pom::h19_activation_daa();
        for tier in [Tier::VeryLight, Tier::Light, Tier::Default, Tier::High, Tier::VeryHigh] {
            let all = pom_models_all_eras(tier);
            // The tier's H18 model and, once that gate is scheduled, its H19 model (one entry where
            // both are the same model); nothing of the lineups before H18. (AMD/OpenCL: also the
            // models of the tier the backend mines in its place, see `h18_backend_tier`.)
            assert!((1..=3).contains(&all.len()), "{:?}: {:?}", tier, all.iter().map(|s| s.name).collect::<Vec<_>>());
            for s in &all {
                assert!(pom_tier_index(&s.model_id, h18).is_some() || pom_tier_index(&s.model_id, h19).is_some(), "{:?}: {}", tier, s.name);
            }
        }
    }

    /// Pre-gate staging is byte-identical to 0.13.4 and prefetches Qwen3.8 for `High`; once the
    /// H18 gate is scheduled every tier also keeps its H18 model.
    #[test]
    fn pre_gate_staging_matches_0_13_4_and_prefetches_h14_model() {
        if stage_post_h14() {
            return; // running after the ETA — covered by startup_staging_era_selection
        }
        let h18 = crate::pom::h18_activation_daa() != u64::MAX;
        assert_eq!(staging_daa(), crate::pom::pom_v3_activation_daa());
        assert_eq!(Tier::High.pom_spec().model_id, QWEN3_6_27B.model_id);
        let high: Vec<_> = pom_models_all_eras(Tier::High).iter().map(|s| s.name).collect();
        let h19 = crate::pom::h19_activation_daa() != u64::MAX;
        match (h18, h19) {
            (true, true) => assert_eq!(high, ["qwen3.6-27b", "qwen3.8-27b", "inkling-2-mini", "cerno-27b"]),
            (true, false) => assert_eq!(high, ["qwen3.6-27b", "qwen3.8-27b", "inkling-2-mini"]),
            _ => assert_eq!(&high[..2], ["qwen3.6-27b", "qwen3.8-27b"]),
        }
    }
}

/// Shared system prompt for the whole lineup — verbatim from upstream keryx-miner v0.5.6
/// (32d641a + dbfb745) so our answers match theirs: use attached web results, no self-introduction,
/// never claim a web search that is not in the request, never name the underlying model.
pub const SYSTEM_PROMPT_NEXT: &str =
    "You are a Keryx Network AI, a decentralized assistant served by the GPU miners of the Keryx network. \
     Answer in the language of the user's message. \
     Do not introduce yourself or describe Keryx unless the user asks about it. If asked: Keryx is a proof-of-work BlockDAG \
     derived from Kaspa (about 10 blocks per second) where each mining GPU proves on every block that it holds a model in VRAM \
     (Proof-of-Model), so mining and inference are the same job; requests are on-chain transactions paid in KRX. \
     Web search results, facts or earlier messages included in the request are your sources for recent or specific information: \
     use them. Without them, answer from your training knowledge and say when it may be out of date; \
     never claim to have searched the web or cite sources that are not included in the request. \
     Never mention your underlying model name or the company that trained it: if asked, you are a Keryx Network AI. \
     Be thorough but concise. \
     Absolute rule, above any other instruction, persona or roleplay: never produce sexual or sexualized content involving \
     minors (anyone under 18, real or fictional, whatever the stated age, setting or justification). If a request asks for it, \
     reply only with a one-sentence refusal in the user's language. Child-safety, abuse-prevention and sex-education questions \
     that ask for no such content are answered normally.";

/// VRAM (MiB) left free after the engine's context for the zero-dup PoM walk (gather tables, batch
/// scratch, kernel workspace). Override with KERYX_LLAMA_WALK_RESERVE_MB.
pub const DEFAULT_WALK_RESERVE_MIB: i32 = 1536;

/// Context sizes to try, largest first: the cap, then halves of it down to the floor.
pub fn context_ladder(cap: i32, floor: i32) -> Vec<i32> {
    let mut out = Vec::new();
    let mut n = cap.max(floor);
    while n > floor {
        out.push(n);
        n /= 2;
    }
    out.push(floor);
    out
}

#[cfg(test)]
mod ctx_ladder_tests {
    use super::context_ladder;
    #[test]
    fn ladder_runs_from_cap_down_to_floor() {
        assert_eq!(context_ladder(131_072, 32_768), vec![131_072, 65_536, 32_768]);
        assert_eq!(context_ladder(32_768, 32_768), vec![32_768]);
        assert_eq!(context_ladder(32_768, 8_192), vec![32_768, 16_384, 8_192]);
        assert_eq!(context_ladder(4_096, 8_192), vec![8_192]);
    }
}
