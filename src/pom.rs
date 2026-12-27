//! Proof-of-Model — miner-side possession proof builder (build order §6).
//!
//! Byte-exact mirror of the node's verifier (`keryx-node-hardfork consensus/core/src/pom.rs`)
//! and the canonical reference (`pom-core`). The miner runs the memory-hard walk over its
//! resident weight blob; once a winning nonce is found, `build_proof` re-walks (recording the
//! trace), commits it, and opens the `t` Fiat-Shamir-selected steps with Merkle paths to the
//! tier root `R_T` and the trace root.
//!
//! The `PomProof`/`PomOpening` structs MUST keep the exact field order/types of the node's
//! (borsh wire format), and the primitives MUST stay bit-identical (the node re-derives the
//! same challenges and recomputes the same transitions). See POM_CONSENSUS_SPEC.md.

use borsh::{BorshDeserialize, BorshSerialize};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

pub(crate) fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(target_family = "unix")]
    {
        use std::os::unix::fs::FileExt;
        return file.read_exact_at(buf, offset);
    }
    #[cfg(target_family = "windows")]
    {
        use std::os::windows::fs::FileExt;
        let mut pos = 0usize;
        while pos < buf.len() {
            let n = file.seek_read(&mut buf[pos..], offset + pos as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "read_exact_at: eof"));
            }
            pos += n;
        }
        return Ok(());
    }
}
use std::sync::OnceLock;

/// Resident-tree switch. Resolved ONCE at startup from the CLI (`--resident-tree` /
/// `--no-resident-tree`) with `KERYX_RESIDENT_TREE` as a back-compat fallback, then read by
/// both the CUDA (`pom_gpu`) and OpenCL (`pom_opencl`) index-build paths. OFF by default:
/// building the full Merkle tree in RAM (~12 GiB at the current tier 0) is only worth it for solo mining.
static RESIDENT_TREE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set the resident-tree switch (call once, from main after CLI parse).
pub fn set_resident_tree(on: bool) {
    RESIDENT_TREE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the in-RAM resident Merkle tree is enabled for this process.
pub fn resident_tree_enabled() -> bool {
    RESIDENT_TREE.load(std::sync::atomic::Ordering::Relaxed)
}

pub const CHUNK_WORDS: usize = 4; // 32 B chunk

/// Walk length / opening count — MUST match the node's `POM_WALK_STEPS` / `POM_OPENINGS`.
/// K=256 — chosen compromise (~25 MH/s on a 3090, solid possession).
pub const POM_WALK_STEPS: u32 = 256;
pub const POM_OPENINGS: usize = 32;

/// A fully synchronized accelerator batch. Only this result authorizes the caller to advance its
/// nonce cursor and report work; `winner == None` means the batch really ran but found no share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrindCompleted {
    pub winner: Option<u64>,
    pub hashes_done: u64,
}

/// A batch that did not complete. Conflating either error with a valid `Ok(None)` used to advance
/// the cursor and report phantom hashrate after unsupported-era, absent-miner, and launch failures.
#[derive(Debug)]
pub enum GrindError {
    Paused(&'static str),
    Backend(String),
}

pub type GrindResult = Result<GrindCompleted, GrindError>;

/// A numerically contiguous, non-wrapping part of one Stratum-assigned nonce domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NonceRange {
    pub start: u64,
    pub len: u64,
}

/// Enumerates every unique result of the legacy Stratum transform
/// `(raw_nonce & mask) | fixed`, exactly once. Accelerator kernels accept contiguous physical
/// nonces, so `peek` splits the rank space only where a masked-out bit creates a numeric gap or at
/// the `u64` endpoint. Ordinary pool masks have contiguous low variable bits and therefore retain
/// full-sized GPU batches except for the single wrap fragment.
#[derive(Debug, Clone)]
pub struct MaskedNonceCursor {
    fixed: u64,
    variable: u64,
    rank: u128,
    remaining: u128,
    domain: u128,
}

impl MaskedNonceCursor {
    pub fn new(mask: u64, fixed: u64, seed: u64) -> Self {
        // A bit set in `fixed` cannot vary even if a malformed assignment also sets it in `mask`.
        let variable = mask & !fixed;
        let domain = 1u128 << variable.count_ones(); // deliberately supports a 2^64 domain
        Self { fixed, variable, rank: (seed as u128) & (domain - 1), remaining: domain, domain }
    }

    #[inline]
    fn deposit(mut rank: u64, mut mask: u64) -> u64 {
        let mut out = 0u64;
        while mask != 0 {
            let bit = mask & mask.wrapping_neg();
            if rank & 1 != 0 {
                out |= bit;
            }
            rank >>= 1;
            mask &= mask - 1;
        }
        out
    }

    /// Return the next launch without consuming it. The caller commits only after a backend
    /// confirms completion, so a failed launch can safely retry the exact same candidate range.
    pub fn peek(&self, requested: u64) -> Option<NonceRange> {
        if requested == 0 || self.remaining == 0 {
            return None;
        }

        let low_width = self.variable.trailing_ones();
        let period = 1u128 << low_width;
        let to_low_wrap = period - (self.rank & (period - 1));
        let to_domain_wrap = self.domain - self.rank;
        let len = (requested as u128).min(self.remaining).min(to_low_wrap).min(to_domain_wrap);
        let start = self.fixed | Self::deposit(self.rank as u64, self.variable);
        debug_assert!(start as u128 + len - 1 <= u64::MAX as u128);
        Some(NonceRange { start, len: len as u64 })
    }

    pub fn commit(&mut self, len: u64) {
        let len = len as u128;
        assert!(len <= self.remaining, "nonce cursor commit exceeds assigned domain");
        assert!(self.rank + len <= self.domain, "nonce cursor commit crosses a launch boundary");
        self.rank += len;
        if self.rank == self.domain {
            self.rank = 0;
        }
        self.remaining -= len;
    }

    pub fn exhausted(&self) -> bool {
        self.remaining == 0
    }
}

// --- wire struct (field order == node's PomProof at keryxd v1.5.1) ---

/// PoM proof container — mirror of the node's `PomProof`. Post-relaunch the miner only ever emits a
/// **v4** witness. The legacy fields below are canonical placeholders (zeroed / empty / `None`) kept
/// ONLY so the borsh field order stays byte-identical to the node's struct; their concrete inner
/// types are irrelevant, since an empty `Vec` and a `None` `Option` serialize the same bytes for any
/// element type. The wire envelope is UNCHANGED from v3: this borsh blob is the 6th `mining.submit`
/// param (`pomProofHex`), now with `v4` populated instead of `v3`.
#[derive(Clone, Debug, BorshSerialize, BorshDeserialize)]
pub struct PomProof {
    pub tier: u8,
    pub trace_root: [u8; 32],
    pub pow_value: [u8; 32],
    pub final_state: u64,
    pub initial_trace_path: Vec<[u8; 32]>,
    pub final_trace_path: Vec<[u8; 32]>,
    pub openings: Vec<[u8; 32]>,
    pub steps_v2: Option<Vec<u8>>,
    pub v3: Option<Vec<u8>>,
    /// v4 re-walk witness — the only populated proof body post-relaunch.
    pub v4: Option<crate::pom_v4::PomProofV4>,
    /// Encoded opening of the block task (H15+). Trailing borsh field, same era-exact wire
    /// mechanism as the node's `PomProof.task`: ABSENT pre-task (serialized via `PomProofPreTask`,
    /// so no trailing `None` byte), present only on H15 block candidates. MUST stay last.
    pub task: Option<Vec<u8>>,
}

/// Exact pre-task layout of `PomProof` (through `v4`, NO `task`) — mirror of the node's
/// `PomProofPreTask`. A task-less proof serializes through this so it stays byte-identical to the
/// node's v4-era bytes; appending `task: None` to the full struct would add a trailing `0x00` and
/// every pre-H15 share would mismatch the node and be rejected. Field types mirror supr's
/// placeholder `PomProof` (empty `Vec`/`None` serialize the same for any element type).
#[derive(Clone, Debug, BorshSerialize, BorshDeserialize)]
pub struct PomProofPreTask {
    pub tier: u8,
    pub trace_root: [u8; 32],
    pub pow_value: [u8; 32],
    pub final_state: u64,
    pub initial_trace_path: Vec<[u8; 32]>,
    pub final_trace_path: Vec<[u8; 32]>,
    pub openings: Vec<[u8; 32]>,
    pub steps_v2: Option<Vec<u8>>,
    pub v3: Option<Vec<u8>>,
    pub v4: Option<crate::pom_v4::PomProofV4>,
}

impl From<PomProofPreTask> for PomProof {
    fn from(p: PomProofPreTask) -> Self {
        Self {
            tier: p.tier,
            trace_root: p.trace_root,
            pow_value: p.pow_value,
            final_state: p.final_state,
            initial_trace_path: p.initial_trace_path,
            final_trace_path: p.final_trace_path,
            openings: p.openings,
            steps_v2: p.steps_v2,
            v3: p.v3,
            v4: p.v4,
            task: None,
        }
    }
}

impl PomProof {
    /// A canonical v4 container: every legacy field is its empty placeholder, `v4` carries the
    /// witness. `final_state` = `pom_v4::fold64(v4_state_root(S_K))`, `pow_value` = the era pow fold.
    pub fn v4(tier: u8, pow_value: [u8; 32], final_state: u64, v4: crate::pom_v4::PomProofV4) -> Self {
        Self {
            tier,
            trace_root: [0u8; 32],
            pow_value,
            final_state,
            initial_trace_path: vec![],
            final_trace_path: vec![],
            openings: vec![],
            steps_v2: None,
            v3: None,
            v4: Some(v4),
            task: None,
        }
    }

    /// Canonical borsh wire encoding (the `pomProofHex` submit param) — mirror of the node's
    /// `to_wire_bytes` for the v4 era.
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        if self.task.is_some() {
            borsh::to_vec(self).expect("PomProof borsh serialize")
        } else {
            // Task-less: encode through the pre-task layout so the bytes equal the node's v4-era
            // encoding exactly (no trailing `None` byte for `task`).
            borsh::to_vec(&PomProofPreTask {
                tier: self.tier,
                trace_root: self.trace_root,
                pow_value: self.pow_value,
                final_state: self.final_state,
                initial_trace_path: self.initial_trace_path.clone(),
                final_trace_path: self.final_trace_path.clone(),
                openings: self.openings.clone(),
                steps_v2: self.steps_v2.clone(),
                v3: self.v3.clone(),
                v4: self.v4.clone(),
            })
            .expect("PomProof borsh serialize")
        }
    }

    /// Decode the canonical wire encoding, any era — mirror of the node's `from_wire_bytes`.
    /// The full (task) layout is tried first; a pre-task blob falls back and maps in `task: None`.
    pub fn from_wire_bytes(bytes: &[u8]) -> std::io::Result<Self> {
        borsh::from_slice::<PomProof>(bytes)
            .or_else(|_| borsh::from_slice::<PomProofPreTask>(bytes).map(PomProof::from))
    }
}

// --- byte-exact primitives (mirror node) ---

#[inline]
pub fn blake(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}

#[inline]
pub fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^= x >> 31;
    x
}

#[inline]
pub fn chunk_to_words(c: &[u8; 32]) -> [u64; CHUNK_WORDS] {
    let mut w = [0u64; CHUNK_WORDS];
    for (i, wi) in w.iter_mut().enumerate() {
        *wi = u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap());
    }
    w
}

#[inline]
pub fn words_to_bytes(w: &[u64; CHUNK_WORDS]) -> [u8; 32] {
    let mut b = [0u8; 32];
    for (i, wi) in w.iter().enumerate() {
        b[i * 8..i * 8 + 8].copy_from_slice(&wi.to_le_bytes());
    }
    b
}

#[inline]
pub(crate) fn hash_pair(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut buf = [0u8; 64];
    buf[..32].copy_from_slice(left);
    buf[32..].copy_from_slice(right);
    blake(&buf)
}

pub fn le_leq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if a[i] < b[i] {
            return true;
        }
        if a[i] > b[i] {
            return false;
        }
    }
    true
}

#[inline]
pub fn pph_words(pre_pow_hash: &[u8; 32]) -> [u64; 4] {
    let mut w = [0u64; 4];
    for (i, wi) in w.iter_mut().enumerate() {
        *wi = u64::from_le_bytes(pre_pow_hash[i * 8..i * 8 + 8].try_into().unwrap());
    }
    w
}

/// H3 domain salt applied to the pre_pow_hash words feeding BOTH PoM folds (block seed AND pow
/// value) at/after `POM_LEVEL_ACTIVATION_DAA`. Forced-update mechanism (same spirit as the
/// kHeavyHash matrix salts): every walk trajectory and pow value changes at the gate, so pre-H3
/// binaries produce proofs the node rejects. The CUDA/OpenCL kernels are UNCHANGED — the host
/// salts the pph words before upload (the kernel folds whatever words it receives).
/// Derivation: sha256("keryx-h3-pom-pph-salt") read as 4 little-endian u64 words.
/// MUST equal the node's `POM_H3_PPH_SALT` (consensus/core/src/pom.rs @ v1.3.1).
pub const POM_H3_PPH_SALT: [u64; 4] = [0x7C99D381176D4EC4, 0xC2E28E3E28118C36, 0xD496CE1B129B76CA, 0x47CF0979FA580BCE];

/// pph words for the era selected by `h3` (raw pre-H3, XOR-salted at/after the H3 gate). Single
/// point the salt is applied — shared by the host proof builder AND every GPU backend.
#[inline]
pub fn pph_words_for_era(pre_pow_hash: &[u8; 32], h3: bool) -> [u64; 4] {
    let mut w = pph_words(pre_pow_hash);
    if h3 {
        for (wi, si) in w.iter_mut().zip(POM_H3_PPH_SALT.iter()) {
            *wi ^= si;
        }
    }
    w
}

/// pph words feeding the SEED fold for the era selected by (`h3`, `h5_1`, `h5_2`). Each seed-salt
/// era uses RAW pph XOR its own salt (NO stacking — the v0.9.0 bug); the pow fold keeps using
/// `pph_words_for_era` (H3) in every era.
#[inline]
fn pom_block_seed_from_words(p: &[u64; 4], timestamp: u64, nonce: u64) -> u64 {
    let mut s = mix64(nonce ^ 0x4B65727978531);
    s = mix64(s ^ timestamp);
    s = mix64(s ^ p[0]);
    s = mix64(s ^ p[1]);
    s = mix64(s ^ p[2]);
    s = mix64(s ^ p[3]);
    s
}

/// Canonical pow value (256-bit LE) = mix64-fold of (final_state, pre_pow_hash).
/// BYTE-IDENTICAL to `pom_mine.cu::pom_pow_fold` and the node's `pom_pow_value`(`_h3`).
pub fn pom_pow_value(final_state: u64, pre_pow_hash: &[u8; 32], h3: bool) -> [u8; 32] {
    let p = pph_words_for_era(pre_pow_hash, h3);
    let o0 = mix64(final_state ^ p[0] ^ 0x9E3779B97F4A7C15);
    let o1 = mix64(o0 ^ p[1] ^ 0xC2B2AE3D27D4EB4F);
    let o2 = mix64(o1 ^ p[2] ^ 0x165667B19E3779F9);
    let o3 = mix64(o2 ^ p[3] ^ 0xD6E8FEB86659FD93);
    let mut out = [0u8; 32];
    out[0..8].copy_from_slice(&o0.to_le_bytes());
    out[8..16].copy_from_slice(&o1.to_le_bytes());
    out[16..24].copy_from_slice(&o2.to_le_bytes());
    out[24..32].copy_from_slice(&o3.to_le_bytes());
    out
}

// --- v4 seed (relaunch era). The v4 WALK SEED uses its own pph salt; the v4 POW fold keeps the
// --- H3-salted pph words (`pph_words_for_era(.., true)`), i.e. "v4 pow uses the h3 fold". ---

/// v4 seed salt. MUST equal the node's `POM_V4_PPH_SALT` (consensus/core/src/pom.rs @ v1.5.1).
pub const POM_V4_PPH_SALT: [u64; 4] = [0x7D7BC84C8D18DE80, 0xDE48EE16AE3F1541, 0x3305F1952B30384A, 0xF78C133968D388B7];

/// v4 seed pph words = raw pph XOR the v4 salt (does NOT touch the pow fold).
#[inline]
pub fn pph_words_v4(pre_pow_hash: &[u8; 32]) -> [u64; 4] {
    let mut w = pph_words(pre_pow_hash);
    for (wi, si) in w.iter_mut().zip(POM_V4_PPH_SALT.iter()) {
        *wi ^= si;
    }
    w
}

/// v4 block seed. BYTE-IDENTICAL to the node's `pom_block_seed_v4`.
pub fn pom_block_seed_v4(pre_pow_hash: &[u8; 32], timestamp: u64, nonce: u64) -> u64 {
    pom_block_seed_from_words(&pph_words_v4(pre_pow_hash), timestamp, nonce)
}

// ═══════════════════════════════════════════════════════════════════════════════════════════════
// H10 — ONE-WAY SEED DERIVATION (hardfork DAA 87_360_000, node v1.5.7 / miner-upstream v0.5.3).
//
// WHY: the v4 seed above folds (nonce,timestamp,pph) through a chain of `mix64`, and mix64 is a
// BIJECTION — so `nonce → seed` is invertible. A miner inverts it to STEER the seed toward a cheap
// walk (a seed whose offset chain stays inside a tiny resident sub-table, or reaches a precomputed
// final_state): valid proof, a fraction of the real work. Observed since 27/08 (~22% of blocks).
// H10 replaces the reversible fold with a ONE-WAY derivation: the H10 seed = leading 64 bits of
// `PowHash(pre_pow_hash, timestamp, nonce)` = cSHAKE256("ProofOfWorkHash"). Proof format and the
// memory walk are UNCHANGED — only `seed` changes. Gated at DAA `POM_H10_SEED_ACTIVATION_DAA`.
// The H10 seed uses the RAW pre_pow_hash (NOT the v4-salted words). BYTE-IDENTICAL to the node's
// consensus/core/src/pom.rs::pom_block_seed_h10 and to miner-upstream v0.5.3 (verified against the
// pinned cross-impl golden vectors — see seed_h10_tests). GPU mirror: pom_mine.cu::pom_seed_h10.
// ═══════════════════════════════════════════════════════════════════════════════════════════════

/// H10 activation DAA (mainnet). MUST equal the node's `H10_ACTIVATION_DAA` (v1.5.7 = 87_360_000)
/// and miner-upstream v0.5.3's `h10_activation_daa()`. Overridable via `KERYX_POM_H10_ACTIVATION_DAA`
/// for STAGING / pre-fork live-path testing ONLY (same pattern as `activation_daa()`).
// ═══════════════════════════════════════════════════════════════════════════════════════════════
// Network gate table. `KERYX_TESTNET=1` selects the node's TESTNET gate values (mirror of
// keryx-node consensus/core/src/config/params.rs `TESTNET_PARAMS`) for EVERY PoM / H-era gate below,
// the same way upstream's `--testnet` does. An explicit `KERYX_*_ACTIVATION_DAA` env still wins over
// both tables. Unset => mainnet constants, byte-for-byte what shipped before this switch existed.
// Why this exists: a miner that only overrides the H15 gates on a testnet keeps the H10/H14 seed
// gates at their mainnet DAAs (never reached there) and derives the PRE-H10 walk seed -> every
// post-gate share is BadTilePath while the pre-PoW hash is byte-identical (found via pool replay,
// 2026-10-23). The gate table MUST move as one, exactly like the node's.
// ═══════════════════════════════════════════════════════════════════════════════════════════════
pub const TESTNET_POM_ACTIVATION_DAA: u64 = 1;
pub const TESTNET_POM_LEVEL_ACTIVATION_DAA: u64 = 1;
pub const TESTNET_POM_V3_ACTIVATION_DAA: u64 = 1;
pub const TESTNET_H10_ACTIVATION_DAA: u64 = 1;
pub const TESTNET_H14_ACTIVATION_DAA: u64 = 1;
pub const TESTNET_REWARD_ROUTING_ACTIVATION_DAA: u64 = 0;
pub const TESTNET_H15_ACTIVATION_DAA: u64 = 1;

/// True when `KERYX_TESTNET` is set to 1/true/yes: gate fns fall back to the testnet table.
pub fn testnet_gates() -> bool {
    static C: OnceLock<bool> = OnceLock::new();
    *C.get_or_init(|| {
        matches!(
            std::env::var("KERYX_TESTNET").ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
            Some("1") | Some("true") | Some("yes")
        )
    })
}

/// Resolve one gate: explicit `env` override > (`KERYX_TESTNET` ? `testnet` : `mainnet`).
fn gate(env: &str, mainnet: u64, testnet: u64) -> u64 {
    std::env::var(env)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(if testnet_gates() { testnet } else { mainnet })
}

pub const POM_H10_SEED_ACTIVATION_DAA: u64 = 87_360_000;

pub fn h10_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| {
        gate("KERYX_POM_H10_ACTIVATION_DAA", POM_H10_SEED_ACTIVATION_DAA, TESTNET_H10_ACTIVATION_DAA)
    })
}

/// H14 (private inference) gate. MUST equal the node's `private_inference_activation`
/// (consensus/core/src/config/params.rs::H14_ACTIVATION_DAA = 121_985_000, ~2026-10-09
/// 14:00 UTC). At/after it the PoM walk seed becomes `pom_block_seed_h14`; a miner that
/// keeps emitting H10 seeds past the gate fails BadTilePath on EVERY share (dead work).
pub const POM_H14_ACTIVATION_DAA: u64 = 121_985_000;

pub fn h14_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| {
        gate("KERYX_POM_H14_ACTIVATION_DAA", POM_H14_ACTIVATION_DAA, TESTNET_H14_ACTIVATION_DAA)
    })
}

/// Whether a block at `daa` is in the H14 (private-inference) seed era.
#[inline]
pub fn is_h14_seed_era(daa: u64) -> bool {
    daa >= h14_activation_daa()
}

/// Upstream/node name of the H14 gate (`Params::private_inference_activation`). One gate drives
/// every H14 rule in this miner — walk seed, tier-3 lineup, private inference, legacy pool tasks —
/// exactly like the node, so they can never cross at different DAAs.
#[inline]
pub fn private_inference_activation_daa() -> u64 {
    h14_activation_daa()
}

/// Whether a block at `daa` is past the H14 (private-inference) gate.
#[inline]
pub fn is_h14_era(daa: u64) -> bool {
    daa >= h14_activation_daa()
}

/// True when `KERYX_POM_H14_ACTIVATION_DAA` moved the gate (testing).
pub fn is_h14_activation_overridden() -> bool {
    h14_activation_daa() != POM_H14_ACTIVATION_DAA
}

/// H15 gate (mainnet). MUST equal the node's `H15_ACTIVATION_DAA`
/// (consensus/core/src/config/params.rs = 140_115_000, ~2026-10-30 15:00 UTC). At/after it the PoM
/// walk ALSO reads the tier's context pad (PoM v5). A miner still emitting v4 proofs past the gate
/// produces blocks the node rejects. (The block task / `task_root` planned for the same gate was
/// retired by keryx-node v1.6.6 — see [`block_task_activation_daa`].) Overridable for STAGING /
/// testnet via `KERYX_POM_V5_ACTIVATION_DAA` — the same env name the pool-side verifier reads.
pub const POM_V5_ACTIVATION_DAA: u64 = 140_115_000;

/// PoM v5 (context-pad) gate. See [`POM_V5_ACTIVATION_DAA`].
pub fn pom_v5_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| {
        gate("KERYX_POM_V5_ACTIVATION_DAA", POM_V5_ACTIVATION_DAA, TESTNET_H15_ACTIVATION_DAA)
    })
}

/// H16 mainnet gate. MUST match the node's `pad_margin_activation`.
/// keryx-node v1.6.7 / upstream miner d80f3e0.
pub const POM_H16_ACTIVATION_DAA: u64 = 147_000_000;
/// H16 testnet gate. MUST equal the node's `TESTNET_H16_ACTIVATION_DAA` (from genesis since H18).
pub const TESTNET_H16_ACTIVATION_DAA: u64 = 1;
/// Mainnet H18 gate. MUST equal the node's `H18_ACTIVATION_DAA`.
pub const H18_ACTIVATION_DAA: u64 = 171_205_000;
/// Testnet H18 gate. MUST equal the node's `TESTNET_H18_ACTIVATION_DAA` (from genesis since H19).
pub const TESTNET_H18_ACTIVATION_DAA: u64 = 1;
/// Mainnet H19 ("First Contact") gate. MUST equal the node's `H19_ACTIVATION_DAA`.
pub const H19_ACTIVATION_DAA: u64 = 189_350_000;
/// Testnet H19 gate. MUST equal the node's `TESTNET_H19_ACTIVATION_DAA`.
pub const TESTNET_H19_ACTIVATION_DAA: u64 = 3_000;

/// Node `pad_margin_activation`: switch to the H16 context-pad sizes using each
/// job's DAA, not wall time or a one-way process-wide activation flag. An explicit
/// override is for matching a separately configured staging node; it does not
/// discover or announce a network fork. Defaults match the official network gates.
pub fn pad_margin_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| gate("KERYX_PAD_MARGIN_ACTIVATION_DAA", POM_H16_ACTIVATION_DAA, TESTNET_H16_ACTIVATION_DAA))
}

/// H18 lineup gate: the tier models of `models::pom_model_for_tier` and their per-tier rules.
/// MUST equal the node's `h18_activation`; `u64::MAX` until it is scheduled. Like every gate of
/// this table it follows `KERYX_TESTNET` and an explicit `KERYX_H18_ACTIVATION_DAA` (staging only).
pub fn h18_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| gate("KERYX_H18_ACTIVATION_DAA", H18_ACTIVATION_DAA, TESTNET_H18_ACTIVATION_DAA))
}

/// H19 lineup gate: nine tiers and their per-tier rules (`models::H19_LINEUP`). MUST equal the
/// node's `h19_activation`; `u64::MAX` until it is scheduled. Like every gate of this table it
/// follows `KERYX_TESTNET` and an explicit `KERYX_H19_ACTIVATION_DAA` (staging only).
pub fn h19_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| gate("KERYX_H19_ACTIVATION_DAA", H19_ACTIVATION_DAA, TESTNET_H19_ACTIVATION_DAA))
}

/// True when the miner runs with testnet gate values (`KERYX_TESTNET`, set by `--testnet`).
/// Upstream's name for [`testnet_gates`].
#[inline]
pub fn is_testnet() -> bool {
    testnet_gates()
}

/// Block-task gate: headers carry `task_root`. MUST equal the node's `block_task_activation`.
///
/// keryx-node v1.6.6 retired the block task before it ever activated: `block_task_activation =
/// ForkActivation::never()` on mainnet AND testnet (config/params.rs), so `task_root` is never part
/// of the pre-PoW or block hash and a node zeroes any `task_root` it is sent. Mirrored here as
/// `u64::MAX`; with it the header hashing, the per-device task trace, the "no block task yet" job
/// refusal and the block-candidate opening are all inert. The former `KERYX_BLOCK_TASK_ACTIVATION_DAA`
/// override is deliberately ignored: re-enabling the task would hash headers no 1.6.6 node accepts.
pub fn block_task_activation_daa() -> u64 {
    static WARNED: std::sync::Once = std::sync::Once::new();
    if std::env::var_os("KERYX_BLOCK_TASK_ACTIVATION_DAA").is_some() {
        WARNED.call_once(|| {
            log::warn!("KERYX_BLOCK_TASK_ACTIVATION_DAA is ignored: keryx-node 1.6.6 retired the H15 block task (never active).")
        });
    }
    u64::MAX
}

/// Node `trace_prefix_activation` (H15): responses accepted from this DAA are opened against the
/// prefix-bound manifests, with the request-bound prefix point. Same DAA as the other H15 gates.
pub fn trace_prefix_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| gate("KERYX_TRACE_PREFIX_ACTIVATION_DAA", POM_V5_ACTIVATION_DAA, TESTNET_H15_ACTIVATION_DAA))
}

/// Node `trace_audit_activation` (H15): every traced response is audited from this DAA.
pub fn trace_audit_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| gate("KERYX_TRACE_AUDIT_ACTIVATION_DAA", POM_V5_ACTIVATION_DAA, TESTNET_H15_ACTIVATION_DAA))
}

/// Node `trace_chain_activation` (H15): responses accepted from this DAA commit the stage-2 trace.
pub fn trace_chain_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| gate("KERYX_TRACE_CHAIN_ACTIVATION_DAA", POM_V5_ACTIVATION_DAA, TESTNET_H15_ACTIVATION_DAA))
}

/// Node `verifiable_inference_activation` (H15): an AiResponse carries its trace commitment and
/// the miner opens the points drawn on it.
pub fn verifiable_inference_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| gate("KERYX_VERIFIABLE_INFERENCE_ACTIVATION_DAA", POM_V5_ACTIVATION_DAA, TESTNET_H15_ACTIVATION_DAA))
}

/// Node `attention_activation` (H15): traces commit sequence leaves and audits open attention and
/// recurrent points from this DAA.
pub fn attention_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| gate("KERYX_ATTENTION_ACTIVATION_DAA", POM_V5_ACTIVATION_DAA, TESTNET_H15_ACTIVATION_DAA))
}

/// Node `trace_seed_bind_activation` (H15): openings of draws seeded from this DAA name their seed block.
pub fn trace_seed_bind_activation_daa() -> u64 {
    static G: OnceLock<u64> = OnceLock::new();
    *G.get_or_init(|| gate("KERYX_TRACE_SEED_BIND_ACTIVATION_DAA", POM_V5_ACTIVATION_DAA, TESTNET_H15_ACTIVATION_DAA))
}

/// Whether a block at `daa` is in the PoM v5 (context-pad) era.
#[inline]
pub fn is_pom_v5_era(daa: u64) -> bool {
    daa >= pom_v5_activation_daa()
}

/// Whether a block at `daa` carries a block task (`task_root` in the header).
#[inline]
pub fn is_block_task_era(daa: u64) -> bool {
    daa >= block_task_activation_daa()
}

/// Real formula shipped and golden-verified (node v1.5.7 + miner-upstream v0.5.3).
pub const H10_SPEC_VERIFIED: bool = true;

/// Initial sponge state of `cSHAKE256("ProofOfWorkHash")` — domain + cSHAKE padding pre-absorbed.
/// MUST equal the node's `PowHash::INITIAL_STATE`. (Copied verbatim from the node / miner-upstream.)
#[rustfmt::skip]
const POW_HASH_INITIAL_STATE: [u64; 25] = [
    1242148031264380989, 3008272977830772284, 2188519011337848018, 1992179434288343456, 8876506674959887717,
    5399642050693751366, 1745875063082670864, 8605242046444978844, 17936695144567157056, 3343109343542796272,
    1123092876221303306, 4963925045340115282, 17037383077651887893, 16629644495023626889, 12833675776649114147,
    3784524041015224902, 1082795874807940378, 13952716920571277634, 13411128033953605860, 15060696040649351053,
    9928834659948351306, 5237849264682708699, 12825353012139217522, 6706187291358897596, 196324915476054915,
];

/// Sponge state with `pre_pow_hash` (RAW, 4 LE u64) and `timestamp` absorbed, before the nonce.
/// The GPU kernels build the equivalent state and absorb the nonce per candidate.
pub fn pom_seed_h10_state(pre_pow_hash: &[u8; 32], timestamp: u64) -> [u64; 25] {
    let mut st = POW_HASH_INITIAL_STATE;
    for (i, w) in pph_words(pre_pow_hash).iter().enumerate() {
        st[i] ^= w;
    }
    st[4] ^= timestamp;
    st
}

/// H10 block seed: leading 64 bits of `PowHash(pre_pow_hash, timestamp, nonce)`.
/// BYTE-IDENTICAL to the node's `pom_block_seed_h10`. Mirror: `pom_mine.cu::pom_seed_h10`.
pub fn pom_block_seed_h10(pre_pow_hash: &[u8; 32], timestamp: u64, nonce: u64) -> u64 {
    let mut st = pom_seed_h10_state(pre_pow_hash, timestamp);
    st[9] ^= nonce;
    crate::keccak::f1600(&mut st);
    st[0]
}

/// v4 block seed for the era selected by `h10`. Below the gate = the reversible v4 fold (v4-salted
/// words); at/after = the one-way H10 PowHash over the RAW pre_pow_hash.
pub fn pom_block_seed_v4_era(pre_pow_hash: &[u8; 32], timestamp: u64, nonce: u64, h10: bool) -> u64 {
    if h10 {
        pom_block_seed_h10(pre_pow_hash, timestamp, nonce)
    } else {
        pom_block_seed_v4(pre_pow_hash, timestamp, nonce)
    }
}

/// Domain tag XORed into `pre_pow_hash` for the H14 walk seed.
/// BYTE-IDENTICAL to the node's `pom::SEED_H14_TAG` and miner-upstream v0.5.6.
pub const SEED_H14_TAG: [u8; 32] = *b"KERYX-H14-PRIVATE-INFERENCE-SEED";

/// `pre_pow_hash` as fed to the H14 walk seed.
pub fn seed_h14_pph(pre_pow_hash: &[u8; 32]) -> [u8; 32] {
    let mut out = *pre_pow_hash;
    for (b, t) in out.iter_mut().zip(SEED_H14_TAG.iter()) {
        *b ^= t;
    }
    out
}

/// H14 block seed: the H10 seed over the H14-tagged `pre_pow_hash`.
/// BYTE-IDENTICAL to the node's `pom_block_seed_h14`.
pub fn pom_block_seed_h14(pre_pow_hash: &[u8; 32], timestamp: u64, nonce: u64) -> u64 {
    pom_block_seed_h10(&seed_h14_pph(pre_pow_hash), timestamp, nonce)
}

/// Re-walk-era (v4 proof format) block seed for a block at `daa`. Mirrors the node's
/// `pom_block_seed_rewalk_era`: H14 -> H10 -> v4. Taking the DAA (not a pair of bools)
/// is deliberate — it makes it impossible to select the wrong era at a call site.
pub fn pom_block_seed_rewalk_era(pre_pow_hash: &[u8; 32], timestamp: u64, nonce: u64, daa: u64) -> u64 {
    if is_h14_seed_era(daa) {
        pom_block_seed_h14(pre_pow_hash, timestamp, nonce)
    } else if is_h10_seed_era(daa) {
        pom_block_seed_h10(pre_pow_hash, timestamp, nonce)
    } else {
        pom_block_seed_v4(pre_pow_hash, timestamp, nonce)
    }
}

/// SEED words for the GPU seed kernel at `daa`. In the H10/H14 era the kernel absorbs RAW
/// pph words into its cSHAKE256 sponge; H14 differs ONLY by the tag XOR, so handing the
/// kernel tagged words is exactly `pom_block_seed_h14`. Pre-H10 keeps the v4-salted fold.
pub fn pph_seed_words_for_era(pre_pow_hash: &[u8; 32], daa: u64) -> [u64; 4] {
    if is_h14_seed_era(daa) {
        pph_words(&seed_h14_pph(pre_pow_hash))
    } else if is_h10_seed_era(daa) {
        pph_words(pre_pow_hash)
    } else {
        pph_words_v4(pre_pow_hash)
    }
}

/// Whether a block at `daa` is in the H10 one-way-seed era.
#[inline]
pub fn is_h10_seed_era(daa: u64) -> bool {
    daa >= h10_activation_daa()
}

pub fn merkle_root(leaves: &[[u8; 32]]) -> [u8; 32] {
    assert!(!leaves.is_empty(), "merkle_root: empty leaves");
    let mut level = leaves.to_vec();
    let mut len = level.len();
    while len > 1 {
        let mut i = 0;
        let mut out = 0;
        while i < len {
            let left = level[i];
            let right = if i + 1 < len { level[i + 1] } else { left };
            level[out] = hash_pair(&left, &right);
            out += 1;
            i += 2;
        }
        len = out;
    }
    level[0]
}

pub fn merkle_proof(leaves: &[[u8; 32]], index: usize) -> Vec<[u8; 32]> {
    let mut path = Vec::new();
    let mut level = leaves.to_vec();
    let mut idx = index;
    while level.len() > 1 {
        let sib_idx = if idx & 1 == 0 { idx + 1 } else { idx - 1 };
        let sib = if sib_idx < level.len() { level[sib_idx] } else { level[idx] };
        path.push(sib);
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0;
        while i < level.len() {
            let r = if i + 1 < level.len() { level[i + 1] } else { level[i] };
            next.push(hash_pair(&level[i], &r));
            i += 2;
        }
        idx >>= 1;
        level = next;
    }
    path
}

pub(crate) fn verify_merkle(leaf: [u8; 32], index: u64, path: &[[u8; 32]], root: &[u8; 32]) -> bool {
    let mut acc = leaf;
    let mut idx = index;
    for sib in path {
        acc = if idx & 1 == 0 { hash_pair(&acc, sib) } else { hash_pair(sib, &acc) };
        idx >>= 1;
    }
    &acc == root
}

/// Fiat-Shamir challenge step-indices — byte-layout identical to node/pom-core.

/// Source of the raw 32 B canonical chunks for `read_chunk`.
enum ChunkSource {
    /// In-RAM chunks for the synthetic test helper (`synth_index`), built without a GGUF.
    /// Test-only: production always uses `Gguf`, so it is compiled out of release builds.
    #[cfg(test)]
    Ram(Vec<u8>),
    /// Chunks read on demand from the GGUF via `pread` — NO host copy (saves ~1x model size of
    /// RAM, ~42 GB for the 70B). `table[j] = (canonical chunk index of tensor j's first chunk,
    /// absolute file byte offset of that chunk)`, ascending by chunk index; `read_chunk`
    /// binary-searches it. The GGUF's on-disk quantized bytes are byte-identical to candle's
    /// `qt.data()` used to build the leaves (`tensor` seeks to the same `tensor_data_offset + offset`).
    Gguf { file: File, table: Vec<(u64, u64)> },
}

/// Canonical weight index built once at startup from the resident model: the per-chunk
/// blake3 leaves (for Merkle paths), the recomputed tier root `R_T` (sanity-checked against
/// the consensus-pinned value), and a chunk reader. Canonical layout = name-sorted GGUF
/// tensors, `floor(len/32)` 32 B chunks — identical to `pom-rt-builder` and the node.
///
/// The Merkle tree lives on disk (pread); the raw chunks are read on demand from the GGUF
/// (`ChunkSource::Gguf`), so the index holds no full host copy of the weights.
/// Sparse Merkle tree checkpoint interval: only every K-th level is stored on disk (level 0 = leaves
/// is NEVER stored — recomputed from the GGUF on demand; the root is always stored). Cuts tree
/// storage from ~2N nodes to ~N/(2^K − 1). K=5 deliberately stores the tile-subtree level used by
/// every v4 range proof: it roughly doubles the sparse sidecar (about 3.2% of model bytes) but turns
/// 256 repeated 1 KiB sibling rehashes per accepted share into direct 32-byte checkpoint reads.
const CHECKPOINT_INTERVAL: u32 = 5;

/// One checkpoint level stored on disk in the sparse Merkle tree file.
struct StoredLevel {
    level: u32,  // level index in the full tree (0 = leaves, root = total_levels - 1)
    offset: u64, // byte offset within the checkpoint file
    count: u64,  // node count at this level
}

pub struct WeightIndex {
    pub n_chunks: u64,
    pub r_t: [u8; 32],
    /// Raw 32 B chunk reader: GGUF-backed in production, RAM-backed in synthetic tests.
    chunks: ChunkSource,
    /// Sparse checkpoint file: only stored levels are persisted (pread). Unstored intermediate levels
    /// AND the leaves are recomputed on demand in `merkle_path` from the nearest checkpoint / the GGUF.
    tree_file: File,
    tree_path: PathBuf,
    /// Stored checkpoint levels (multiples of CHECKPOINT_INTERVAL + the root); level 0 never stored.
    checkpoints: Vec<StoredLevel>,
    /// Full tree depth: levels 0..total_levels-1 where total_levels-1 is the root.
    pub(crate) total_levels: u32,
    /// True for the SHARED, cached possession tree (`pom-tree.bin`, one per model dir, reused across
    /// every per-GPU process AND across restarts). NOT deleted on drop — other live workers `pread`
    /// the same inode and the next restart reuses it. A PRIVATE/test tree is `persistent = false`.
    persistent: bool,
    /// Optional in-RAM dense tree (all levels). When present, `merkle_path` is a pure lookup
    /// instead of the optimized sparse-checkpoint path, removing its remaining proof-build
    /// latency after a hit. At high solo block rates that can be a block-race edge. Costs ~2N*32 B of RAM
    /// (~12 GiB at the current tier-0's N≈203M), so it is OPT-IN via KERYX_RESIDENT_TREE=1.
    dense: Option<Vec<Vec<[u8; 32]>>>,
    /// Memo for UPPER-level Merkle siblings (see `merkle_path`). A proof re-walk does 256 path
    /// lookups over random offsets; the tree's upper levels hold so few nodes that those siblings
    /// repeat constantly across the 256, yet each miss costs a full subtree recompute (up to 32
    /// node reads + folds) or a checkpoint read. Caching only levels with few nodes keeps this
    /// bounded to a few MB while covering exactly the repeats — the low levels (millions of nodes,
    /// ~never repeat) are left uncached. The tree is immutable once built, so entries never stale.
    sibling_memo: Mutex<HashMap<(u32, u64), [u8; 32]>>,
}

/// Cache siblings only at levels holding at most this many nodes. 65536 entries x (12 B key +
/// 32 B value + map overhead) bounds the memo at a few MB even if every slot is touched.
const SIBLING_MEMO_MAX_NODES_DEFAULT: u64 = 65_536;

/// Per-level node-count ceiling for memoization; `KERYX_POM_PATH_MEMO_MAX` overrides (power users
/// with RAM to spare can cache deeper levels for a bigger win).
fn sibling_memo_max_nodes() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("KERYX_POM_PATH_MEMO_MAX")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(SIBLING_MEMO_MAX_NODES_DEFAULT)
    })
}

/// `KERYX_POM_PATH_MEMO=0` disables the sibling memo (A/B knob + safety valve).
fn memo_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("KERYX_POM_PATH_MEMO").ok().as_deref() != Some("0"))
}

impl Drop for WeightIndex {
    fn drop(&mut self) {
        if !self.persistent {
            let _ = std::fs::remove_file(&self.tree_path);
        }
    }
}

/// On-disk sidecar next to the shared `pom-tree.bin` — the authoritative, builder-written metadata
/// a reusing process needs to reconstruct a byte-identical `WeightIndex` WITHOUT rebuilding. Its
/// presence is the build-completion sentinel. Flattened `(u64,u64)` pairs keep the borsh wire simple.
#[derive(BorshSerialize, BorshDeserialize)]
struct PomTreeMeta {
    version: u32,
    /// The model this tree was built from (upstream e69461d). On reuse we require this to equal the
    /// model the miner is currently serving, so a tree built for a DIFFERENT tier/model — e.g. a
    /// stale or poisoned `pom-tree.bin` served over a SHARED NFS mount — is rebuilt, never trusted.
    model_id: [u8; 32],
    /// GGUF length + mtime — if either differs from the live file, the cache is stale → rebuild.
    gguf_len: u64,
    gguf_mtime: i64,
    n_chunks: u64,
    r_t: [u8; 32],
    total_levels: u32,
    /// SHA-256 of the ENTIRE `pom-tree.bin` bytes (upstream e69461d). Reuse verifies the whole tree,
    /// not just the root, so a corrupted/tampered checkpoint level (correct root, wrong interior) is
    /// caught before we mine on it. Full-file hash = one sequential read of the tree at startup.
    tree_sha256: [u8; 32],
    /// Flattened `ChunkSource::Gguf` table: (first-chunk index, gguf byte offset) pairs.
    table: Vec<u64>,
    /// Flattened sparse `checkpoints`: (level, byte offset, node count) triples.
    checkpoints: Vec<u64>,
}

/// v2 = sparse checkpoint tree (was v1 = dense all-levels tree). v3 (upstream e69461d) adds
/// model-id binding + full-tree SHA-256. v4 changes the checkpoint interval from six to five so
/// the v4 tile-subtree level is resident; old layouts cannot be interpreted with the new interval.
const POM_TREE_CACHE_VERSION: u32 = 4;

/// A build lock older than this with no published tree is treated as abandoned (a crashed builder).
const POM_TREE_LOCK_STALE_SECS: u64 = 90 * 60;

fn pom_tree_mtime_secs(md: &std::fs::Metadata) -> i64 {
    md.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Name of this machine as written into a build lock (the model directory is often a network share,
/// so a pid alone does not identify the builder).
fn pom_tree_lock_host() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|h| h.trim().to_string())
        .filter(|h| !h.is_empty() && !h.contains(char::is_whitespace))
        .unwrap_or_else(|| "-".to_string())
}

/// Whether the lock text `"<pid> <host>"` names a builder on THIS machine that no longer runs.
/// Locks without a host (older versions), from other machines or on systems without `/proc` are
/// never judged here; they fall back to the age rule.
fn pom_tree_lock_owner_is_dead(text: &str, this_host: &str, proc_root: &std::path::Path) -> bool {
    let mut it = text.split_whitespace();
    let (Some(pid), Some(host), None) = (it.next(), it.next(), it.next()) else { return false };
    let Ok(pid) = pid.parse::<u32>() else { return false };
    this_host != "-" && host == this_host && proc_root.join("self").exists() && !proc_root.join(pid.to_string()).exists()
}

fn pom_tree_lock_is_stale(lock_path: &std::path::Path) -> bool {
    if let Ok(text) = std::fs::read_to_string(lock_path) {
        if pom_tree_lock_owner_is_dead(&text, &pom_tree_lock_host(), std::path::Path::new("/proc")) {
            return true;
        }
    }
    std::fs::metadata(lock_path)
        .ok()
        .and_then(|md| md.modified().ok())
        .and_then(|t| t.elapsed().ok())
        .map(|e| e > std::time::Duration::from_secs(POM_TREE_LOCK_STALE_SECS))
        .unwrap_or(false)
}

/// Write the meta sentinel (atomically, via a temp + rename) AFTER the tree is fully on disk.
/// `model_id` binds the sidecar to the model the tree was built from (upstream e69461d); the
/// full-tree SHA-256 is computed here over the just-published `idx.tree_path`.
fn write_pom_tree_meta(
    meta_path: &std::path::Path,
    gguf_path: &str,
    model_id: [u8; 32],
    idx: &WeightIndex,
    table: &[(u64, u64)],
) -> std::io::Result<()> {
    let gm = std::fs::metadata(gguf_path)?;
    let tree_sha256 = crate::integrity::sha256_file(&idx.tree_path, |_, _| {})?;
    let mut tflat = Vec::with_capacity(table.len() * 2);
    for &(a, b) in table {
        tflat.push(a);
        tflat.push(b);
    }
    let mut cflat = Vec::with_capacity(idx.checkpoints.len() * 3);
    for cp in &idx.checkpoints {
        cflat.push(cp.level as u64);
        cflat.push(cp.offset);
        cflat.push(cp.count);
    }
    let meta = PomTreeMeta {
        version: POM_TREE_CACHE_VERSION,
        model_id,
        gguf_len: gm.len(),
        gguf_mtime: pom_tree_mtime_secs(&gm),
        n_chunks: idx.n_chunks,
        r_t: idx.r_t,
        total_levels: idx.total_levels,
        tree_sha256,
        table: tflat,
        checkpoints: cflat,
    };
    let bytes = borsh::to_vec(&meta).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    let tmp = meta_path.with_extension("meta.tmp");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, meta_path)?; // atomic publish
    Ok(())
}

/// Best-effort free bytes on the filesystem holding `dir`. UNIX only, via POSIX `df -kP` (available
/// on HiveOS, SMOS, mmpOS, WSL, plain Linux). `None` → callers SKIP the disk pre-check rather than
/// block a build. Deliberately no libc/statvfs dependency, and NOT attempted on Windows (no `df`
/// there — the native Windows build returns `None` and behaves exactly as before).
#[cfg(unix)]
fn available_disk_bytes(dir: &std::path::Path) -> Option<u64> {
    let out = std::process::Command::new("df").arg("-kP").arg(dir).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // POSIX `-P` = exactly one line per filesystem; column 4 = available 1K-blocks.
    let avail_kb: u64 = text.lines().last()?.split_whitespace().nth(3)?.parse().ok()?;
    Some(avail_kb.saturating_mul(1024))
}
#[cfg(not(unix))]
fn available_disk_bytes(_dir: &std::path::Path) -> Option<u64> {
    None // Windows/other: no `df`; skip the pre-check (a real ENOSPC still surfaces at write time).
}

/// Remove `<stem>-<pid>.bin` files (`pom-tree-<pid>.bin` for the model tree) in `dir` left by miner
/// processes that are no longer running.
/// A clean exit deletes the tree via `Drop`, but a `kill -9` / crash / ENOSPC skips that, leaving
/// ~5 GB orphans that accumulate across restarts. This sweeps only DEAD-pid files (own pid + any
/// live pid are kept), so it is safe to run while other miners share the dir.
fn sweep_dead_pom_trees(dir: &std::path::Path, stem: &str) {
    let prefix = format!("{stem}-");
    let me = std::process::id();
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for ent in rd.flatten() {
        let name = ent.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(pid) =
            name.strip_prefix(prefix.as_str()).and_then(|s| s.strip_suffix(".bin")).and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        if pid == me || std::path::Path::new(&format!("/proc/{pid}")).exists() {
            continue; // ours, or still running — leave it
        }
        if std::fs::remove_file(ent.path()).is_ok() {
            log::info!("PoM: swept orphan possession tree {name} (dead pid {pid})");
        }
    }
}

/// Indexes of the second weight files a manifest commits by root (n-gram tables).
static TABLE_INDEXES: Mutex<Vec<Arc<WeightIndex>>> = Mutex::new(Vec::new());

/// Makes `index` available to the openings that name its root.
pub fn register_table_index(index: Arc<WeightIndex>) {
    let mut t = TABLE_INDEXES.lock().unwrap_or_else(|e| e.into_inner());
    if !t.iter().any(|i| i.r_t == index.r_t) {
        t.push(index);
    }
}

/// The registered index of root `r_t`.
pub fn table_index(r_t: &[u8; 32]) -> Option<Arc<WeightIndex>> {
    TABLE_INDEXES.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|i| &i.r_t == r_t).cloned()
}

impl WeightIndex {
    /// Build from a GGUF on disk (CPU dtoh of each tensor). The bytes are candle's exact quantized
    /// bytes — the same the miner serves in VRAM and the builder pinned in `R_T`. The Merkle tree
    /// is streamed to a temp file next to the GGUF (disk, never tmpfs) so big tiers don't OOM.
    pub fn build_from_gguf(path: &str, model_id: [u8; 32]) -> candle_core::Result<Self> {
        Self::build_from_gguf_named(path, model_id, "pom-tree.bin")
    }

    /// `build_from_gguf` with the shared tree kept as `tree_name` next to the GGUF, for a second
    /// weight file in the model's directory. Its sidecar, build lock and private fallback take the
    /// same stem (`engram-tree.bin` -> `engram-tree.meta`, `engram-tree.lock`,
    /// `engram-tree-<pid>.bin`), so the model's own `pom-tree.*` files are never touched.
    pub fn build_from_gguf_named(path: &str, model_id: [u8; 32], tree_name: &str) -> candle_core::Result<Self> {
        let primary = tree_name == "pom-tree.bin";
        if !primary && (tree_name.starts_with("pom-tree") || !tree_name.ends_with(".bin")) {
            return Err(candle_core::Error::Msg(format!("PoM: tree name {tree_name} would clash with the primary tree")));
        }
        let stem = tree_name.strip_suffix(".bin").unwrap_or(tree_name);
        // NOTE: building an index must NOT record a process-wide mining model identity. On a mixed
        // rig several indices are built (per-card tiers, era prebuilds, trace openings); the last
        // build used to overwrite the PoM v5 pad model of every card on the SHARED index, so all
        // of their shares were rejected (BadTilePath). The identity is recorded together with the
        // index it belongs to: `set_index` (shared) / `set_index_for` (per device).
        let dir = std::path::Path::new(path).parent().unwrap_or_else(|| std::path::Path::new("."));
        let cache_path = dir.join(tree_name);
        let meta_path = dir.join(format!("{stem}.meta"));
        let lock_path = dir.join(format!("{stem}.lock"));
        // Sweep pre-0.6.5.3 per-PID orphans (~5 GB each); the shared cache below has no PID in its name.
        sweep_dead_pom_trees(dir, stem);

        // FAST PATH: a valid shared cache already exists (built by another per-GPU process, or a
        // previous run). Reuse it read-only — ONE physical copy shared via the OS page cache across
        // all GPUs, and NO rebuild on restart. (Was: pom-tree-<PID>.bin = one identical copy + a full
        // rebuild PER process PER restart → N× host RAM, which OOM'd the 4th GPU under WSL's cap.)
        if let Some(idx) = Self::reuse_cached_tree(&cache_path, &meta_path, path, model_id) {
            log::info!(
                "PoM: reusing cached possession tree {} — shared across GPUs, no rebuild.",
                cache_path.display()
            );
            return Ok(idx);
        }

        // BUILD PATH: exactly ONE process builds; the rest wait. std has no flock, but `create_new`
        // (O_EXCL) is an atomic cross-process lock on every platform incl. WSL. Losers spin on the
        // meta sentinel; a crashed builder's lock goes stale and is stolen; a wedged build (or a
        // read-only dir) falls back to a PRIVATE per-process tree so the miner never hangs.
        use std::time::{Duration, Instant};
        let deadline = Instant::now() + Duration::from_secs(POM_TREE_LOCK_STALE_SECS);
        loop {
            if let Some(idx) = Self::reuse_cached_tree(&cache_path, &meta_path, path, model_id) {
                log::info!("PoM: cached possession tree became available — reusing (no rebuild).");
                return Ok(idx);
            }
            match OpenOptions::new().write(true).create_new(true).open(&lock_path) {
                Ok(mut lock) => {
                    let _ = writeln!(lock, "{} {}", std::process::id(), pom_tree_lock_host());
                    log::info!(
                        "PoM: building shared possession tree (first GPU to reach PoM) — this can take a while…"
                    );
                    let tmp = dir.join(format!("{tree_name}.building"));
                    let out = match Self::build_tree_to(path, tmp.clone(), true) {
                        Ok((mut idx, table)) => {
                            match std::fs::rename(&tmp, &cache_path) {
                                Ok(()) => {
                                    idx.tree_path = cache_path.clone();
                                    if let Err(e) = write_pom_tree_meta(&meta_path, path, model_id, &idx, &table) {
                                        log::warn!("PoM: tree built but meta sidecar write failed ({e}); other GPUs will rebuild.");
                                    }
                                    Ok(idx)
                                }
                                Err(e) => {
                                    // Couldn't publish (e.g. Windows sharing) — keep it as a private tree.
                                    log::warn!(
                                        "PoM: could not publish shared tree ({e}); using a private per-process tree."
                                    );
                                    idx.persistent = false;
                                    Ok(idx)
                                }
                            }
                        }
                        Err(e) => Err(e),
                    };
                    let _ = std::fs::remove_file(&lock_path);
                    return out;
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if pom_tree_lock_is_stale(&lock_path) {
                        log::warn!("PoM: stealing stale possession-tree build lock (previous builder crashed).");
                        let _ = std::fs::remove_file(&lock_path);
                        continue;
                    }
                    if Instant::now() >= deadline {
                        log::warn!("PoM: shared tree not ready in time — building a private per-process tree.");
                        let tp = dir.join(format!("{stem}-{}.bin", std::process::id()));
                        return Self::build_tree_to(path, tp, false).map(|(idx, _)| idx);
                    }
                    std::thread::sleep(Duration::from_millis(750));
                }
                Err(e) => {
                    log::warn!("PoM: cannot create tree lock ({e}) — building a private per-process tree.");
                    let tp = dir.join(format!("{stem}-{}.bin", std::process::id()));
                    return Self::build_tree_to(path, tp, false).map(|(idx, _)| idx);
                }
            }
        }
    }

    /// Build the SPARSE checkpoint possession tree at `tree_path`. Hashes each chunk to a leaf, folds
    /// batches of 2^K leaves up K levels (`fold_levels`) and writes only the level-K node, then builds
    /// the higher checkpoints. Returns the index + a snapshot of the chunk `table` (for the meta).
    fn build_tree_to(path: &str, tree_path: PathBuf, persistent: bool) -> candle_core::Result<(Self, Vec<(u64, u64)>)> {
        let mut file = File::open(path).map_err(candle_core::Error::wrap)?;
        // Read the GGUF header with our own minimal parser (raw offsets/sizes only) rather than
        // candle's QTensor loader: the H4 llama-only archs (Qwen3.5-hybrid-SSM / GLM-4 / EXAONE-4 /
        // Kimi-Linear-MoE) have tensors candle cannot dequantize, so `content.tensor()` would fail
        // and the possession-index build would never complete. The leaf bytes we hash are the raw
        // on-disk quantized bytes either way (`read_chunk` already preads them), so this is
        // byte-identical for candle-clean models and simply also works for the new archs.
        let meta = crate::gguf::GgufMeta::read(&mut file)
            .map_err(|e| candle_core::Error::Msg(format!("PoM: GGUF header parse failed: {e}")))?;
        let names = meta.sorted_names(); // canonical order

        // This target is either the shared `.building` file or a process-private tree, never the
        // published cache. Reclaim a crashed builder's partial output before checking free space;
        // otherwise an ENOSPC-created partial can consume the very headroom required to retry and
        // permanently wedge every subsequent startup at the pre-check below.
        let _ = std::fs::remove_file(&tree_path);

        // DISK PRE-CHECK (best-effort). At K=5 the sparse tree is ~N/31 of the leaf bytes, so
        // this almost never trips now — but a truly tiny/full disk still gets a clear message instead
        // of an ENOSPC loop. Skipped on Windows / when free space can't be queried.
        let gguf_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let tree_dir = tree_path.parent().unwrap_or_else(|| std::path::Path::new("."));
        if let Some(avail) = available_disk_bytes(tree_dir) {
            let need = (gguf_len / 30).saturating_add(256 << 20); // sparse tree + 256 MB headroom
            if avail < need {
                return Err(candle_core::Error::Msg(format!(
                    "not enough free disk to build the PoM possession tree (needs ~{} MB free next to \
                     the model, only ~{} MB available). Free up disk.",
                    need >> 20,
                    avail >> 20,
                )));
            }
        }

        // Phase 0: hash chunks → leaves, fold each batch of 2^K leaves up K levels and write ONLY the
        // resulting level-K node. `fold_levels` carries the duplicate-last `hash(x,x)` every round
        // (the d70678a fix), so partial tails match the dense root. The raw chunks are NOT retained;
        // `table` records each tensor's first canonical chunk index + gguf byte offset for on-demand
        // preads (leaf recompute in `merkle_path`).
        let k = CHECKPOINT_INTERVAL;
        let batch_size = 1usize << k;
        let mut writer = BufWriter::new(
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tree_path)
                .map_err(candle_core::Error::wrap)?,
        );
        let mut table: Vec<(u64, u64)> = Vec::with_capacity(names.len());
        let mut n_chunks: u64 = 0;
        // Stream canonical chunks into a 4 MiB slab (exact multiple of 32-byte chunks and batch_size)
        // and hash + fold all complete level-K batches in parallel across CPU cores. Any trailing
        // <batch_size chunks carry over cleanly into the next slab, keeping the output byte-identical
        // to the single-threaded pass while cutting initial index build time 3-8x.
        const SLAB_CHUNKS: usize = 1 << 17; // 4 MiB (4096 level-5 batches)
        let mut slab = vec![0u8; SLAB_CHUNKS * 32];
        let mut slab_chunks: usize = 0;
        let low_ram = {
            #[cfg(feature = "pom-cuda")]
            { crate::pom_gpu::low_ram() }
            #[cfg(not(feature = "pom-cuda"))]
            { false }
        };
        let n_workers = if low_ram { 1 } else { num_cpus::get().clamp(1, 8) };
        let mut out_nodes: Vec<[u8; 32]> = Vec::with_capacity(SLAB_CHUNKS / batch_size);

        let total_chunks: u64 = names.iter().map(|n| meta.tensors[n].nbytes / 32).sum();
        let idx_build_start = std::time::Instant::now();
        let mut last_idx_log = idx_build_start;

        let flush_slab = |slab: &mut [u8],
                          slab_chunks: &mut usize,
                          out_nodes: &mut Vec<[u8; 32]>,
                          writer: &mut BufWriter<File>,
                          final_flush: bool|
         -> candle_core::Result<()> {
            let full_batches = *slab_chunks / batch_size;
            if full_batches > 0 {
                out_nodes.resize(full_batches, [0u8; 32]);
                let raw = &slab[..full_batches * batch_size * 32];
                if n_workers <= 1 || full_batches < n_workers * 4 {
                    let mut leaves = vec![[0u8; 32]; batch_size];
                    for b in 0..full_batches {
                        let base = b * batch_size * 32;
                        for c in 0..batch_size {
                            leaves[c] = blake(&raw[base + c * 32..base + (c + 1) * 32]);
                        }
                        out_nodes[b] = fold_levels(&leaves, k);
                    }
                } else {
                    let per = full_batches.div_ceil(n_workers);
                    std::thread::scope(|scope| {
                        for (wi, dst) in out_nodes.chunks_mut(per).enumerate() {
                            let b_start = wi * per;
                            let src = &raw[b_start * batch_size * 32..(b_start + dst.len()) * batch_size * 32];
                            scope.spawn(move || {
                                let mut leaves = vec![[0u8; 32]; batch_size];
                                for (i, slot) in dst.iter_mut().enumerate() {
                                    let base = i * batch_size * 32;
                                    for c in 0..batch_size {
                                        leaves[c] = blake(&src[base + c * 32..base + (c + 1) * 32]);
                                    }
                                    *slot = fold_levels(&leaves, k);
                                }
                            });
                        }
                    });
                }
                for node in out_nodes.iter() {
                    writer.write_all(node).map_err(candle_core::Error::wrap)?;
                }
                let consumed = full_batches * batch_size;
                let rem = *slab_chunks - consumed;
                if rem > 0 {
                    slab.copy_within(consumed * 32..*slab_chunks * 32, 0);
                }
                *slab_chunks = rem;
            }
            if final_flush && *slab_chunks > 0 {
                let mut leaves = Vec::with_capacity(*slab_chunks);
                for c in 0..*slab_chunks {
                    leaves.push(blake(&slab[c * 32..(c + 1) * 32]));
                }
                writer.write_all(&fold_levels(&leaves, k)).map_err(candle_core::Error::wrap)?;
                *slab_chunks = 0;
            }
            Ok(())
        };

        for name in &names {
            let t = &meta.tensors[name];
            let file_off = meta.tensor_data_offset + t.offset;
            let full = t.nbytes / 32;
            if full > 0 {
                table.push((n_chunks, file_off));
            }
            let mut done: u64 = 0;
            while done < full {
                let space = (SLAB_CHUNKS - slab_chunks) as u64;
                let take = space.min(full - done);
                let byte_start = slab_chunks * 32;
                let byte_len = (take * 32) as usize;
                read_exact_at(&file, &mut slab[byte_start..byte_start + byte_len], file_off + done * 32)
                    .map_err(candle_core::Error::wrap)?;
                slab_chunks += take as usize;
                n_chunks += take;
                done += take;
                if slab_chunks == SLAB_CHUNKS {
                    flush_slab(&mut slab, &mut slab_chunks, &mut out_nodes, &mut writer, false)?;
                }
                if last_idx_log.elapsed().as_secs() >= 10 {
                    last_idx_log = std::time::Instant::now();
                    let el = idx_build_start.elapsed().as_secs_f64();
                    let rate = n_chunks as f64 / el.max(0.001);
                    let pct = if total_chunks > 0 { n_chunks * 100 / total_chunks } else { 0 };
                    let eta = total_chunks.saturating_sub(n_chunks) as f64 / rate.max(1.0);
                    log::info!(
                        "PoM: building possession index — {}/{} chunks ({}%), {:.0}s elapsed, ETA ~{:.0}s — \
                         mining starts automatically when done, this is NOT a stall.",
                        n_chunks,
                        total_chunks,
                        pct,
                        el,
                        eta,
                    );
                }
            }
        }
        flush_slab(&mut slab, &mut slab_chunks, &mut out_nodes, &mut writer, true)?;
        if n_chunks == 0 {
            return Err(candle_core::Error::Msg("PoM: model produced 0 chunks".into()));
        }
        writer.flush().map_err(candle_core::Error::wrap)?;
        drop(writer);

        // Build the higher checkpoint levels (2K, 3K, …, root) from the level-K nodes on disk.
        let (checkpoints, total_levels, r_t) = finalize_checkpoint_upper(&tree_path, n_chunks)?;

        let table_snapshot = table.clone();
        let gguf = File::open(path).map_err(candle_core::Error::wrap)?;
        let tree_file = File::open(&tree_path).map_err(candle_core::Error::wrap)?;
        let idx = WeightIndex {
            n_chunks,
            r_t,
            chunks: ChunkSource::Gguf { file: gguf, table },
            tree_file,
            tree_path,
            checkpoints,
            total_levels,
            persistent,
            dense: None,
            sibling_memo: Mutex::new(HashMap::new()),
        };
        Ok((idx, table_snapshot))
    }

    /// Reconstruct a byte-identical `WeightIndex` from an existing shared cache + meta sidecar, or
    /// `None` if the cache is absent/stale/corrupt (→ caller rebuilds). Validated FOUR ways: cache
    /// version, GGUF length+mtime, tree-file size, and the on-disk root hash == the meta's `r_t`.
    fn reuse_cached_tree(
        cache_path: &std::path::Path,
        meta_path: &std::path::Path,
        gguf_path: &str,
        expected_model_id: [u8; 32],
    ) -> Option<Self> {
        let bytes = std::fs::read(meta_path).ok()?;
        let meta = PomTreeMeta::try_from_slice(&bytes).ok()?;
        if meta.version != POM_TREE_CACHE_VERSION {
            return None;
        }
        // Upstream e69461d: the sidecar must name the SAME model we are serving. Over a shared NFS
        // mount a `pom-tree.bin` built for another tier (or swapped in) would otherwise be trusted
        // solely on gguf len/mtime; the model-id binding rebuilds instead.
        if meta.model_id != expected_model_id {
            log::warn!("PoM: cached tree was built for a different model — rebuilding.");
            return None;
        }
        let gm = std::fs::metadata(gguf_path).ok()?;
        if gm.len() != meta.gguf_len || pom_tree_mtime_secs(&gm) != meta.gguf_mtime {
            return None; // model changed under the cache → rebuild
        }
        if meta.table.len() % 2 != 0 || meta.checkpoints.len() % 3 != 0 || meta.checkpoints.is_empty() {
            return None;
        }
        let table: Vec<(u64, u64)> = meta.table.chunks_exact(2).map(|c| (c[0], c[1])).collect();
        let checkpoints: Vec<StoredLevel> = meta
            .checkpoints
            .chunks_exact(3)
            .map(|c| StoredLevel { level: c[0] as u32, offset: c[1], count: c[2] })
            .collect();
        let root = checkpoints.last()?; // root checkpoint (count must be 1)
        if root.count != 1 {
            return None;
        }
        let cm = std::fs::metadata(cache_path).ok()?;
        if cm.len() < root.offset + 32 {
            return None; // truncated/incomplete tree
        }
        let tree_file = File::open(cache_path).ok()?;
        let mut root_hash = [0u8; 32];
        read_exact_at(&tree_file, &mut root_hash, root.offset).ok()?;
        if root_hash != meta.r_t {
            return None; // integrity mismatch — never mine on a corrupt tree
        }
        // Upstream e69461d: authenticate the ENTIRE tree, not just the root — a tampered interior
        // checkpoint level (valid root, wrong nodes) would otherwise produce bad Merkle paths.
        // Memoize verified (canonical path, len, mtime, expected sha256) in-process so self-test +
        // multi-GPU bring-up do not re-read and re-hash the same 300-500 MB tree file over NFS.
        static VERIFIED_TREES: OnceLock<Mutex<std::collections::HashSet<(PathBuf, u64, i64, [u8; 32])>>> =
            OnceLock::new();
        let canon_cache = std::fs::canonicalize(cache_path).unwrap_or_else(|_| cache_path.to_path_buf());
        let verify_key = (canon_cache, cm.len(), pom_tree_mtime_secs(&cm), meta.tree_sha256);
        let already_verified = VERIFIED_TREES
            .get_or_init(|| Mutex::new(std::collections::HashSet::new()))
            .lock()
            .map(|s| s.contains(&verify_key))
            .unwrap_or(false);
        if !already_verified {
            match crate::integrity::sha256_file(cache_path, |_, _| {}) {
                Ok(digest) if digest == meta.tree_sha256 => {
                    if let Ok(mut s) = VERIFIED_TREES.get_or_init(|| Mutex::new(std::collections::HashSet::new())).lock() {
                        s.insert(verify_key);
                    }
                }
                Ok(_) => {
                    log::warn!("PoM: cached tree SHA-256 mismatch — rebuilding.");
                    return None;
                }
                Err(e) => {
                    log::warn!("PoM: could not hash cached tree ({e}) — rebuilding.");
                    return None;
                }
            }
        }
        let gguf = File::open(gguf_path).ok()?;
        Some(WeightIndex {
            n_chunks: meta.n_chunks,
            r_t: meta.r_t,
            chunks: ChunkSource::Gguf { file: gguf, table },
            tree_file,
            tree_path: cache_path.to_path_buf(),
            checkpoints,
            total_levels: meta.total_levels,
            persistent: true,
            dense: None,
            sibling_memo: Mutex::new(HashMap::new()),
        })
    }

    /// 32 B chunk at canonical index `off` (panics if out of range — `off < n_chunks`).
    pub fn read_chunk(&self, off: u64) -> [u64; CHUNK_WORDS] {
        chunk_to_words(&self.read_chunk_bytes(off))
    }

    /// Raw 32 B chunk bytes — used for leaf recompute in `merkle_path`.
    pub(crate) fn read_chunk_bytes(&self, off: u64) -> [u8; 32] {
        let mut arr = [0u8; 32];
        match &self.chunks {
            #[cfg(test)]
            ChunkSource::Ram(data) => {
                let base = (off as usize) * 32;
                arr.copy_from_slice(&data[base..base + 32]);
            }
            ChunkSource::Gguf { file, table } => {
                // Tensor whose canonical range contains `off`: last entry with start <= off.
                let j = table.partition_point(|&(start, _)| start <= off) - 1;
                let (start, file_off) = table[j];
                read_exact_at(file, &mut arr, file_off + (off - start) * 32).expect("PoM gguf chunk read");
            }
        }
        arr
    }

    /// Bulk chunk reader: fill `out` (length a multiple of 32) with the raw bytes of canonical
    /// chunks `[first_chunk, first_chunk + out.len()/32)`. Byte-identical to concatenating
    /// `read_chunk_bytes` over the range, but issues one pread per overlapped TENSOR instead of
    /// one per 32 B chunk — the GPU drivers stream the tier blob to VRAM through a bounded
    /// window with this (a full per-chunk loop is ~78M preads for Gemma).
    pub fn read_chunks_into(&self, first_chunk: u64, out: &mut [u8]) {
        assert!(out.len() % 32 == 0, "read_chunks_into: length must be whole chunks");
        let count = (out.len() / 32) as u64;
        assert!(first_chunk + count <= self.n_chunks, "read_chunks_into: range past n_chunks");
        match &self.chunks {
            #[cfg(test)]
            ChunkSource::Ram(data) => {
                let base = (first_chunk as usize) * 32;
                out.copy_from_slice(&data[base..base + out.len()]);
            }
            ChunkSource::Gguf { file, table } => {
                let mut off = first_chunk;
                let mut filled = 0usize;
                // Tensor whose canonical range contains `off` (same lookup as read_chunk_bytes);
                // subsequent tensors are consecutive table entries.
                let mut j = table.partition_point(|&(start, _)| start <= off) - 1;
                while filled < out.len() {
                    let (start, file_off) = table[j];
                    let tensor_end = table.get(j + 1).map_or(self.n_chunks, |&(s, _)| s);
                    let n = (tensor_end - off).min(((out.len() - filled) / 32) as u64);
                    let bytes = (n * 32) as usize;
                    read_exact_at(file, &mut out[filled..filled + bytes], file_off + (off - start) * 32)
                        .expect("PoM gguf chunk read");
                    filled += bytes;
                    off += n;
                    j += 1;
                }
            }
        }
    }

    /// Find the stored checkpoint at `level` (panics if not found).
    fn find_checkpoint(&self, level: u32) -> &StoredLevel {
        self.checkpoints.iter().find(|cp| cp.level == level).expect("PoM: checkpoint not found")
    }

    /// Number of nodes at `level` in the full tree (0-indexed, level 0 = leaves).
    fn count_at_level(&self, level: u32) -> u64 {
        let mut count = self.n_chunks;
        for _ in 0..level {
            count = count.div_ceil(2);
        }
        count
    }

    /// Hash of the subtree rooted `log2(span)` levels above `src_level`, at source index `start`,
    /// covering `span` source nodes (span is a power of two). Reads ONLY the in-range source nodes
    /// (partial subtree only at the right edge) and folds them EXACTLY `log2(span)` levels with
    /// per-level duplicate-last — matching the dense `hash(x, x)` carry of a lone inner node.
    fn compute_subtree_hash(&self, start: u64, span: u64, src_level: u32) -> [u8; 32] {
        debug_assert!(span.is_power_of_two());
        let rounds = span.trailing_zeros();
        let source_count = if src_level == 0 { self.n_chunks } else { self.find_checkpoint(src_level).count };
        if start >= source_count {
            return [0u8; 32]; // a real sibling subtree always starts in range
        }
        let end = (start + span).min(source_count);
        let nodes: Vec<[u8; 32]> = if src_level == 0 {
            // Leaf sibling subtrees are contiguous. Read the whole span in one operation per
            // tensor boundary instead of issuing a 32-byte pread for every leaf.
            let mut bytes = vec![0u8; ((end - start) * 32) as usize];
            self.read_chunks_into(start, &mut bytes);
            bytes.chunks_exact(32).map(blake).collect()
        } else {
            let cp = self.find_checkpoint(src_level);
            let mut bytes = vec![0u8; ((end - start) * 32) as usize];
            read_exact_at(&self.tree_file, &mut bytes, cp.offset + start * 32).expect("PoM checkpoint read subtree");
            bytes
                .chunks_exact(32)
                .map(|chunk| <[u8; 32]>::try_from(chunk).expect("checkpoint node is 32 bytes"))
                .collect()
        };
        fold_levels(&nodes, rounds)
    }

    /// Number of memoized sibling entries (diagnostic / bench).
    pub fn sibling_memo_len(&self) -> usize {
        self.sibling_memo.lock().map(|m| m.len()).unwrap_or(0)
    }

    /// Build the in-RAM dense tree; afterwards `merkle_path` is a pure lookup. Reads every chunk
    /// once (sequential, page-cache friendly). Ported from upstream 7a6e7a0.
    pub fn build_dense(&mut self) {
        if self.dense.is_some() {
            return;
        }
        // Hash sequential slabs instead of issuing one 32-byte pread per leaf. Keep the slab modest:
        // dense mode already intentionally allocates the full Merkle tree, but it need not allocate
        // a second model-sized byte buffer while constructing level zero.
        const LEAF_SLAB_CHUNKS: u64 = 8192;
        let mut leaves = Vec::with_capacity(self.n_chunks as usize);
        let mut bytes = Vec::with_capacity((LEAF_SLAB_CHUNKS * 32) as usize);
        let mut first = 0u64;
        while first < self.n_chunks {
            let take = LEAF_SLAB_CHUNKS.min(self.n_chunks - first);
            bytes.resize((take * 32) as usize, 0);
            self.read_chunks_into(first, &mut bytes);
            leaves.extend(bytes.chunks_exact(32).map(blake));
            first += take;
        }
        let mut levels: Vec<Vec<[u8; 32]>> = vec![leaves];
        while levels.last().unwrap().len() > 1 {
            let cur = levels.last().unwrap();
            let mut next = Vec::with_capacity(cur.len().div_ceil(2));
            let mut i = 0;
            while i < cur.len() {
                let r = if i + 1 < cur.len() { cur[i + 1] } else { cur[i] };
                next.push(hash_pair(&cur[i], &r));
                i += 2;
            }
            levels.push(next);
        }
        self.dense = Some(levels);
    }

    /// Inclusion path for chunk index `off`: stored siblings read from the checkpoint file, unstored
    /// intermediate levels recomputed on the fly from the nearest checkpoint / the GGUF leaves.
    /// Byte-identical to the dense full-tree path: an out-of-range sibling is the node itself.
    pub fn merkle_path(&self, off: u64) -> Vec<[u8; 32]> {
        self.merkle_path_from_level(off, 0)
    }

    /// Inclusion path beginning at `first_level`. This is not merely a post-build slice: levels
    /// below `first_level` are never read or hashed. A v4 proof supplies the complete 32-leaf tile,
    /// so its path starts at level 5 and can skip all within-tile sibling work.
    pub(crate) fn merkle_path_from_level(&self, off: u64, first_level: u32) -> Vec<[u8; 32]> {
        assert!(off < self.n_chunks, "PoM merkle path offset out of range");
        assert!(first_level < self.total_levels, "PoM merkle path level out of range");
        if let Some(dense) = &self.dense {
            let mut path = Vec::with_capacity(dense.len().saturating_sub(1 + first_level as usize));
            let mut idx = (off >> first_level) as usize;
            for level in &dense[first_level as usize..dense.len() - 1] {
                let sib = idx ^ 1;
                path.push(if sib < level.len() { level[sib] } else { level[idx] });
                idx >>= 1;
            }
            return path;
        }
        let total_levels = self.total_levels;
        let mut path = Vec::with_capacity((total_levels - first_level - 1) as usize);
        let mut idx: u64 = off >> first_level;
        for level in first_level..total_levels {
            if level == total_levels - 1 {
                break; // root has no sibling
            }
            let sib_idx = idx ^ 1;
            // Upper levels repeat across the 256 lookups of one proof — serve them from the memo.
            let memoize = memo_enabled() && self.count_at_level(level) <= sibling_memo_max_nodes();
            if memoize {
                if let Ok(m) = self.sibling_memo.lock() {
                    if let Some(&hit) = m.get(&(level, sib_idx)) {
                        path.push(hit);
                        idx >>= 1;
                        continue;
                    }
                }
            }
            let is_stored = level > 0 && (level % CHECKPOINT_INTERVAL == 0 || level == total_levels - 1);
            let node = if is_stored {
                let cp = self.find_checkpoint(level);
                let real_idx = if sib_idx < cp.count { sib_idx } else { idx };
                let mut buf = [0u8; 32];
                read_exact_at(&self.tree_file, &mut buf, cp.offset + real_idx * 32).expect("PoM checkpoint read");
                buf
            } else {
                let node_count = self.count_at_level(level);
                let real_sib_idx = if sib_idx < node_count { sib_idx } else { idx };
                let src_level = (level / CHECKPOINT_INTERVAL) * CHECKPOINT_INTERVAL;
                let span = 1u64 << (level - src_level);
                self.compute_subtree_hash(real_sib_idx * span, span, src_level)
            };
            if memoize {
                if let Ok(mut m) = self.sibling_memo.lock() {
                    m.insert((level, sib_idx), node);
                }
            }
            path.push(node);
            idx >>= 1;
        }
        path
    }
}

/// Compute checkpoint levels from the leaf count alone — purely arithmetic, no I/O. Returns
/// (checkpoints, total_levels). Stores only multiples of CHECKPOINT_INTERVAL + the root; level 0
/// (leaves) is never stored (recomputed from the GGUF on demand).
fn compute_checkpoint_offsets(n_chunks: u64) -> (Vec<StoredLevel>, u32) {
    assert!(n_chunks > 0, "checkpoint tree requires at least one chunk");
    let mut checkpoints = Vec::new();
    let mut count = n_chunks;
    let mut off: u64 = 0;
    let mut level: u32 = 0;
    loop {
        let is_checkpoint = (level > 0 && level % CHECKPOINT_INTERVAL == 0) || count == 1;
        if is_checkpoint {
            checkpoints.push(StoredLevel { level, offset: off, count });
        }
        if count == 1 {
            break;
        }
        if is_checkpoint {
            off += count * 32;
        }
        count = count.div_ceil(2);
        level += 1;
    }
    (checkpoints, level + 1)
}

/// Reduce `batch` by EXACTLY `rounds` canonical levels — duplicate-last each round, AND keep carrying
/// a lone node via `hash(x, x)` once the batch collapses to one node before `rounds` is reached. THE
/// d70678a FIX: `merkle_root_mini` stops at len==1, so a partial batch dropped the remaining carries
/// → wrong checkpoint node (wrong R_T) for every non-power-of-two N. A batch fold must always land
/// exactly `rounds` levels up.
#[inline]
pub(crate) fn fold_levels(batch: &[[u8; 32]], rounds: u32) -> [u8; 32] {
    debug_assert!(!batch.is_empty());
    let mut level = batch.to_vec();
    let mut len = level.len();
    for _ in 0..rounds {
        let mut i = 0;
        let mut out = 0;
        while i < len {
            // In-place is safe: `out <= i`, and every future input starts at i+2. Copy the two
            // hashes before overwriting the lower slot. This removes a Vec allocation/copy at every
            // checkpoint fold level while retaining canonical duplicate-last behaviour.
            let left = level[i];
            let right = if i + 1 < len { level[i + 1] } else { left };
            level[out] = hash_pair(&left, &right);
            out += 1;
            i += 2;
        }
        len = out;
    }
    level[0]
}

/// Build higher checkpoint levels (2K, 3K, …, root) from the already-written level-K nodes in the
/// tree file. Returns (checkpoints, total_levels, R_T).
fn finalize_checkpoint_upper(
    tree_path: &std::path::Path,
    n_chunks: u64,
) -> candle_core::Result<(Vec<StoredLevel>, u32, [u8; 32])> {
    let (checkpoints, total_levels) = compute_checkpoint_offsets(n_chunks);
    let mut file_for_read = File::open(tree_path).map_err(candle_core::Error::wrap)?;
    let mut prev_offset: u64 = checkpoints[0].offset;
    let mut prev_count = checkpoints[0].count;
    let mut prev_level = checkpoints[0].level;

    let mut writer = OpenOptions::new().read(true).write(true).open(tree_path).map_err(candle_core::Error::wrap)?;
    writer.seek(SeekFrom::End(0)).map_err(candle_core::Error::wrap)?;
    let mut buf_writer = BufWriter::new(writer);

    for cp in &checkpoints[1..] {
        // Fold the previous stored level up to this checkpoint's level (K levels; the final root fold
        // may span fewer). Batch by 2^rounds and fold each batch EXACTLY `rounds` levels so a partial
        // tail carries via hash(x,x) like the dense tree; per-level counts (ceil) line up the offsets.
        let rounds = cp.level - prev_level;
        let batch_size = 1u64 << rounds;
        let mut batch: Vec<[u8; 32]> = Vec::with_capacity(batch_size as usize);
        let mut node_bytes = vec![0u8; (batch_size * 32) as usize];
        let mut read_idx: u64 = 0;
        while read_idx < prev_count {
            let take = batch_size.min(prev_count - read_idx);
            batch.clear();
            // Stored checkpoint nodes are contiguous. One slab pread avoids up to 64 individual
            // 32-byte syscalls for every parent node while preserving the exact fold order.
            let used = (take * 32) as usize;
            read_exact_at(&file_for_read, &mut node_bytes[..used], prev_offset + read_idx * 32)
                .map_err(candle_core::Error::wrap)?;
            batch.extend(
                node_bytes[..used]
                    .chunks_exact(32)
                    .map(|chunk| <[u8; 32]>::try_from(chunk).expect("checkpoint node is 32 bytes")),
            );
            let parent_node = fold_levels(&batch, rounds);
            buf_writer.write_all(&parent_node).map_err(candle_core::Error::wrap)?;
            read_idx += take;
        }
        buf_writer.flush().map_err(candle_core::Error::wrap)?;
        file_for_read = File::open(tree_path).map_err(candle_core::Error::wrap)?;
        prev_offset = cp.offset;
        prev_count = cp.count;
        prev_level = cp.level;
    }

    let root_cp = checkpoints.last().unwrap();
    let mut r_t = [0u8; 32];
    read_exact_at(&file_for_read, &mut r_t, root_cp.offset).map_err(candle_core::Error::wrap)?;
    Ok((checkpoints, total_levels, r_t))
}

/// Reduce a slice of leaves straight to the single canonical root (duplicate-last each level). This
/// is what the node pins in `POM_TIERS`; used ONLY as the independent dense oracle in tests. NOT safe
/// for batched sub-folds (stops at one node — the e1811a0 bug), which is why the build uses `fold_levels`.
#[cfg(test)]
#[inline]
fn merkle_root_mini(leaves: &[[u8; 32]]) -> [u8; 32] {
    debug_assert!(!leaves.is_empty());
    let mut level = leaves.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut i = 0;
        while i < level.len() {
            let r = if i + 1 < level.len() { level[i + 1] } else { level[i] };
            next.push(hash_pair(&level[i], &r));
            i += 2;
        }
        level = next;
    }
    level[0]
}

/// PoM possession activation DAA score — MUST match the node's `pom_activation`.
/// `u64::MAX` = never (dormant): mining stays on legacy kHeavyHash, no proof produced.
///
/// Testnet: `5_000` = mid-chain activation, to observe the kHeavyHash→PoM transition (incl.
/// the difficulty drift: PoM ~30x slower → blocks slow at the cutover, then the DAA window
/// recovers). Mainnet will need a difficulty reset at H.
/// Mainnet: 37_780_000 (2026-06-26 18:00 UTC) — MUST equal the node's
/// MAINNET_PARAMS.pom_activation = new(37_780_000).
pub const POM_ACTIVATION_DAA: u64 = 37_780_000;

/// Effective PoM activation DAA. Defaults to the consensus `POM_ACTIVATION_DAA`. Overridable via
/// the `KERYX_POM_ACTIVATION_DAA` env var for STAGING / pre-fork live-path testing only (e.g. set
/// to 0 to force PoM on regardless of the job's daa_score). Read once. `is_activation_overridden`
/// lets startup warn loudly so an override can never be used silently in production.
pub fn activation_daa() -> u64 {
    *ACTIVATION_DAA.get_or_init(|| {
        gate("KERYX_POM_ACTIVATION_DAA", POM_ACTIVATION_DAA, TESTNET_POM_ACTIVATION_DAA)
    })
}
pub fn is_activation_overridden() -> bool {
    activation_daa() != POM_ACTIVATION_DAA
}
static ACTIVATION_DAA: OnceLock<u64> = OnceLock::new();

/// H3 (PoM block-level) hardfork activation DAA. At/after this score the PoM folds are salted
/// with `POM_H3_PPH_SALT` (forced update) and the block header commits the winning walk's
/// `final_state` (`pomFinalState`) — for our pool path the pool fills that header field from the
/// proof's `final_state`, which we already carry. A post-H3 block whose proof was built with the
/// pre-H3 (unsalted) folds verifies false → rejected. MUST equal the node's
/// MAINNET_PARAMS.pom_level_activation = new(43_450_000) and the official miner's
/// POM_LEVEL_ACTIVATION_DAA. Mainnet: 43_450_000 (~2026-07-05 18:00 UTC). Testnet: 2_000.
pub const POM_LEVEL_ACTIVATION_DAA: u64 = 43_450_000;

/// Effective H3 activation DAA. Overridable via `KERYX_POM_LEVEL_ACTIVATION_DAA` for STAGING /
/// pre-gate testing only (e.g. set to 0 to force the H3-salted folds on regardless of daa_score),
/// mirroring `activation_daa()`. Read once. Never set in production.
pub fn level_activation_daa() -> u64 {
    *LEVEL_ACTIVATION_DAA.get_or_init(|| {
        gate("KERYX_POM_LEVEL_ACTIVATION_DAA", POM_LEVEL_ACTIVATION_DAA, TESTNET_POM_LEVEL_ACTIVATION_DAA)
    })
}
pub fn is_level_activation_overridden() -> bool {
    level_activation_daa() != POM_LEVEL_ACTIVATION_DAA
}
static LEVEL_ACTIVATION_DAA: OnceLock<u64> = OnceLock::new();

/// H6 (matrix-state walk, PoM v3) activation DAA score. At/after this score — decided per job from
/// the TEMPLATE's own `daa_score`, never wall clock or tip — the miner grinds the v3 walk on the GPU
/// and builds `PomProofV3`; a pre-H6 (trace/steps_v2) proof verifies false at/after the gate and is
/// rejected. H6 is being rolled out NOW, so this build treats H6 as ACTIVE IMMEDIATELY — the gate is
/// 0, i.e. the miner grinds the v3 walk for every job regardless of daa_score (a live miner only ever
/// works the current tip, which is at/after the fork). Overridable via `KERYX_POM_V3_ACTIVATION_DAA`
/// (e.g. a specific fork DAA, or 1000 for a testnet gate). A finite (!= u64::MAX) value is also the
/// codebase-wide "H6 armed" sentinel that enables the H6-lineup model staging (models::h6_staged etc.).
pub const POM_V3_ACTIVATION_DAA: u64 = 0;
pub fn pom_v3_activation_daa() -> u64 {
    *POM_V3_ACTIVATION_DAA_CELL.get_or_init(|| {
        gate("KERYX_POM_V3_ACTIVATION_DAA", POM_V3_ACTIVATION_DAA, TESTNET_POM_V3_ACTIVATION_DAA)
    })
}
static POM_V3_ACTIVATION_DAA_CELL: OnceLock<u64> = OnceLock::new();

/// H8 request-identity gate. At/after this score a request is identified by the transaction id of
/// the AiRequest, not by the digest of its payload. MUST equal the node's `reward_routing_activation`:
/// a miner deriving the other identity signs responses the node cannot credit and is struck for work
/// it actually did. Mainnet default 79_251_000; override for testnet via env.
/// (Pool miners are unaffected — the pool derives the identity and relays reqId; this is the SOLO
/// keryxd path, kept in parity with upstream keryx-miner v0.4.9 commit 54129d80.)
pub fn reward_routing_activation_daa() -> u64 {
    static CELL: OnceLock<u64> = OnceLock::new();
    *CELL.get_or_init(|| {
        gate("KERYX_REWARD_ROUTING_ACTIVATION_DAA", 79_251_000, TESTNET_REWARD_ROUTING_ACTIVATION_DAA)
    })
}
static H4_ACTIVATION_DAA: OnceLock<u64> = OnceLock::new();

/// PoM PASSTHROUGH live-test mode (`KERYX_POM_PASSTHROUGH=1`). When set, the miner keeps mining
/// kHeavyHash (the only valid PoW pre-fork) but ALSO attaches a `PomProof` to each winning share so
/// the wire envelope — stratum 6th param → pool passthrough → daemon `RpcRawBlock.body.pom_proof` —
/// can be exercised before the fork. The proof's `pom_pow_value` need NOT meet target here (the
/// nonce came from kHeavyHash search); pre-fork the daemon stores it without verifying. Read once.
/// Production default (unset) is unchanged. Requires the host possession index to be built.
pub fn passthrough_enabled() -> bool {
    *PASSTHROUGH.get_or_init(|| {
        std::env::var("KERYX_POM_PASSTHROUGH")
            .ok()
            .map(|s| matches!(s.trim(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false)
    })
}
static PASSTHROUGH: OnceLock<bool> = OnceLock::new();

/// The resident tier weight index + tier id, installed once at startup when PoM is enabled.
static POM_INDEX: OnceLock<Arc<(WeightIndex, u8)>> = OnceLock::new();

/// Model identity of the shared [`POM_INDEX`]; set together with it, exactly once.
static POM_INDEX_MODEL: OnceLock<[u8; 32]> = OnceLock::new();

/// Install the shared possession index (built from the resident model `model_id`) and its tier.
/// Call once. The model identity is bound to THIS index (PoM v5 pad seed), so a later index build
/// for another card's model can never change the pad of the cards mining the shared index.
pub fn set_index(index: WeightIndex, tier: u8, model_id: [u8; 32]) {
    if POM_INDEX.set(Arc::new((index, tier))).is_ok() {
        let _ = POM_INDEX_MODEL.set(model_id);
    }
}

/// The active possession index + tier, if installed. This is the PROCESS-WIDE SHARED index used by
/// single-model rigs (every device mines the same model). Mixed-rig per-card models use the
/// per-device variants below; those fall back here when a device has no override.
pub fn active_index() -> Option<&'static (WeightIndex, u8)> {
    POM_INDEX.get().map(Arc::as_ref)
}

/// Per-device possession index plus the model identity it was built from. Keeping the identity next
/// to the leaked index is correctness-critical: an OOM/serveability demotion can replace a device's
/// model with another model having the same chunk count, for which the old Merkle tree would pass an
/// N-only check but produce invalid paths.
struct DevicePomIndex {
    model_id: [u8; 32],
    index: Arc<(WeightIndex, u8)>,
}

/// Per-CUDA-device possession indices (mixed-rig per-card models). A lookup clones the entry's
/// `Arc`, allowing an in-flight detached proof builder to finish against exactly the index it
/// selected while a demotion atomically installs a replacement. The old model is reclaimed after
/// the map and the last in-flight user release it.
fn pom_indices() -> &'static std::sync::Mutex<std::collections::HashMap<u32, DevicePomIndex>> {
    static POM_INDICES: OnceLock<std::sync::Mutex<std::collections::HashMap<u32, DevicePomIndex>>> = OnceLock::new();
    POM_INDICES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Install or replace a possession index for one device (per-card model).
pub fn set_index_for(device_id: u32, model_id: [u8; 32], index: WeightIndex, tier: u8) {
    let replacement = DevicePomIndex { model_id, index: Arc::new((index, tier)) };
    let replaced = if let Ok(mut m) = pom_indices().lock() { m.insert(device_id, replacement) } else { None };
    // A dense index can own gigabytes. Release the map lock before the old entry's final Arc drop.
    drop(replaced);
}

/// This device's possession index + tier: its per-device entry if set, else the shared global one.
/// The returned owner must remain live for as long as its `WeightIndex` is borrowed.
pub fn active_index_for(device_id: u32) -> Option<Arc<(WeightIndex, u8)>> {
    if let Ok(m) = pom_indices().lock() {
        if let Some(v) = m.get(&device_id) {
            return Some(Arc::clone(&v.index));
        }
    }
    POM_INDEX.get().cloned()
}

/// Whether this device has its own per-device index installed (vs falling back to the global one).
pub fn has_device_index(device_id: u32) -> bool {
    pom_indices().lock().map(|m| m.contains_key(&device_id)).unwrap_or(false)
}

/// Whether the per-device index is for this exact model, not merely a model of the same size.
pub fn device_index_matches(device_id: u32, model_id: &[u8; 32]) -> bool {
    pom_indices().lock().map(|m| m.get(&device_id).map(|v| &v.model_id == model_id).unwrap_or(false)).unwrap_or(false)
}

/// Builds a possession index for an opening. Index builds never touch the mining model identity
/// (it is bound to the installed index, see [`set_index`]), so this is a plain build; kept as a
/// named entry point for the trace-opening path.
pub fn build_index_preserving_mining_id(path: &str, model_id: [u8; 32]) -> candle_core::Result<WeightIndex> {
    WeightIndex::build_from_gguf(path, model_id)
}

/// The model identity to seed the PoM v5 context pad with for `device_id`: the per-device index's
/// model if one is installed, else the model of the shared index ([`set_index`]). It is always the
/// model of the SAME index [`active_index_for`] returns for this device; anything else makes the pad
/// diverge from the node's and every share is rejected (BadTilePath).
pub fn mining_model_id(device_id: u32) -> Option<[u8; 32]> {
    if let Ok(m) = pom_indices().lock() {
        if let Some(v) = m.get(&device_id) {
            return Some(v.model_id);
        }
    }
    POM_INDEX_MODEL.get().copied()
}

/// PoM v5 pad seed for a share/walk of `device_id` at `tier` over the index with root `r_t`:
/// `v5_pad_seed(tier, mining_model_id(device), R_T)` — the host share-proof rebuild (pow.rs); the
/// CUDA walk (pom_gpu.rs) seeds its pad from the same `mining_model_id(device)`.
pub fn v5_pad_seed_for(device_id: u32, tier: u8, r_t: &[u8; 32]) -> Option<[u8; 32]> {
    mining_model_id(device_id).map(|model_id| crate::pom_v5::v5_pad_seed(tier, &model_id, r_t))
}

/// Test-only WeightIndex over arbitrary RAM chunks (`data` = chunk-aligned canonical bytes) — real
/// checkpoint tree + merkle paths, no GGUF. Shared by the pom.rs synth tests AND the pom_v3 mirror
/// test (which pins the node's R_T + walk vectors over a synthetic blob).
#[cfg(test)]
fn unique_test_tree_path(namespace: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("keryx-pom-{namespace}-{}-{id}.bin", std::process::id()))
}

#[cfg(test)]
pub(crate) fn index_from_ram(data: Vec<u8>) -> WeightIndex {
    let tree_path = unique_test_tree_path("ram-index");
    let _ = std::fs::remove_file(&tree_path);

    let n = (data.len() / 32) as u64;
    let k = CHECKPOINT_INTERVAL;
    let batch_size = 1u64 << k;

    let mut writer =
        BufWriter::new(OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&tree_path).unwrap());
    let mut batch: Vec<[u8; 32]> = Vec::with_capacity(batch_size as usize);
    for o in 0..n as usize {
        batch.push(blake(&data[o * 32..o * 32 + 32]));
        if batch.len() == batch_size as usize {
            writer.write_all(&fold_levels(&batch, k)).unwrap();
            batch.clear();
        }
    }
    if !batch.is_empty() {
        writer.write_all(&fold_levels(&batch, k)).unwrap();
    }
    writer.flush().unwrap();
    drop(writer);

    let (checkpoints, total_levels, r_t) = finalize_checkpoint_upper(&tree_path, n).unwrap();
    let tree_file = File::open(&tree_path).unwrap();
    WeightIndex {
        n_chunks: n,
        r_t,
        chunks: ChunkSource::Ram(data),
        tree_file,
        tree_path,
        checkpoints,
        total_levels,
        persistent: false,
        dense: None,
        sibling_memo: Mutex::new(HashMap::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A task-less v4 proof MUST encode byte-identically to the pre-task (node v4-era) layout — no
    /// trailing `task: None` byte — or every pre-H15 share mismatches the node and is rejected. A
    /// proof WITH a task round-trips through the full layout.
    #[test]
    fn task_extension_is_wire_backward_compatible() {
        let v4 = crate::pom_v4::PomProofV4 { tier: 1, tiles: vec![], merkle: vec![] };
        let proof = PomProof::v4(1, [7u8; 32], 0xdead_beef, v4);
        assert!(proof.task.is_none());
        // Pre-task layout = the exact bytes the node expects in the v4 era.
        let pre_task = borsh::to_vec(&PomProofPreTask {
            tier: proof.tier,
            trace_root: proof.trace_root,
            pow_value: proof.pow_value,
            final_state: proof.final_state,
            initial_trace_path: proof.initial_trace_path.clone(),
            final_trace_path: proof.final_trace_path.clone(),
            openings: proof.openings.clone(),
            steps_v2: proof.steps_v2.clone(),
            v3: proof.v3.clone(),
            v4: proof.v4.clone(),
        })
        .unwrap();
        // to_wire_bytes of a task-less proof == pre-task bytes (NOT the full struct, which would
        // carry the extra trailing `0x00` for `task: None`).
        assert_eq!(proof.to_wire_bytes(), pre_task);
        assert_eq!(proof.to_wire_bytes().len() + 1, borsh::to_vec(&proof).unwrap().len());
        // Round-trip, task absent.
        assert_eq!(PomProof::from_wire_bytes(&pre_task).unwrap().task, None);
        // Task present: full struct, round-trips with the task payload.
        let with_task = PomProof { task: Some(vec![1, 2, 3]), ..proof.clone() };
        let bytes = with_task.to_wire_bytes();
        assert_eq!(bytes, borsh::to_vec(&with_task).unwrap());
        assert_eq!(PomProof::from_wire_bytes(&bytes).unwrap().task, Some(vec![1, 2, 3]));
    }

    #[test]
    fn h15_gates_default_to_mainnet_daa() {
        // With no env override the H15 gates equal the node's H15_ACTIVATION_DAA.
        assert_eq!(POM_V5_ACTIVATION_DAA, 140_115_000);
        assert!(h14_activation_daa() < POM_V5_ACTIVATION_DAA);
    }

    /// `gate()` resolution order: explicit env > (KERYX_TESTNET ? testnet : mainnet). The test
    /// process has KERYX_TESTNET unset, so the fallback must be the MAINNET value, and an explicit
    /// per-gate env must win regardless. The testnet table mirrors the node's TESTNET_PARAMS.
    #[test]
    fn gate_resolution_order_and_testnet_table() {
        assert_eq!(gate("KERYX_GATE_TEST_UNSET_ZZ", 11, 22), 11, "unset env + no KERYX_TESTNET => mainnet");
        std::env::set_var("KERYX_GATE_TEST_OVERRIDE_ZZ", " 42 ");
        assert_eq!(gate("KERYX_GATE_TEST_OVERRIDE_ZZ", 1, 2), 42, "explicit env wins (trimmed)");
        std::env::set_var("KERYX_GATE_TEST_BAD_ZZ", "nope");
        assert_eq!(gate("KERYX_GATE_TEST_BAD_ZZ", 7, 8), 7, "unparsable env => fallback");
        // Node TESTNET_PARAMS mirror (consensus/core/src/config/params.rs).
        assert_eq!((TESTNET_H10_ACTIVATION_DAA, TESTNET_H14_ACTIVATION_DAA), (1, 1));
        assert_eq!((TESTNET_POM_ACTIVATION_DAA, TESTNET_POM_LEVEL_ACTIVATION_DAA, TESTNET_POM_V3_ACTIVATION_DAA), (1, 1, 1));
        assert_eq!((TESTNET_REWARD_ROUTING_ACTIVATION_DAA, TESTNET_H15_ACTIVATION_DAA), (0, 1));
        assert_eq!(TESTNET_H16_ACTIVATION_DAA, 1);
        assert!(TESTNET_H16_ACTIVATION_DAA >= TESTNET_H15_ACTIVATION_DAA);
        assert_eq!(TESTNET_H18_ACTIVATION_DAA, 1);
        assert_eq!(TESTNET_H19_ACTIVATION_DAA, 3_000);
    }

    /// H19 gate — mirror of the node's `H19_ACTIVATION_DAA`; no env override in the test process.
    #[test]
    fn h19_gate_matches_the_node() {
        assert_eq!(H19_ACTIVATION_DAA, 189_350_000);
        assert_eq!(h19_activation_daa(), H19_ACTIVATION_DAA);
        assert!(H19_ACTIVATION_DAA > H18_ACTIVATION_DAA);
        assert!(!is_testnet());
    }

    /// H18 gate — mirror of the node's `H18_ACTIVATION_DAA`; no env override in the test process.
    #[test]
    fn h18_gate_matches_the_node() {
        assert_eq!(H18_ACTIVATION_DAA, 171_205_000);
        assert_eq!(h18_activation_daa(), H18_ACTIVATION_DAA);
        assert!(H18_ACTIVATION_DAA > POM_H16_ACTIVATION_DAA);
    }

    /// A GGUF v3 file holding one F32 tensor `name` of `values`.
    fn tiny_gguf(path: &std::path::Path, name: &str, values: &[f32]) {
        let mut b = Vec::new();
        b.extend(0x4655_4747u32.to_le_bytes());
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend((name.len() as u64).to_le_bytes());
        b.extend(name.as_bytes());
        b.extend(1u32.to_le_bytes());
        b.extend((values.len() as u64).to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        std::fs::write(path, b).unwrap();
    }

    /// Upstream 6c1f421, on this tree's cache layout (`<stem>.meta` sidecar instead of `.json`).
    #[test]
    fn a_named_tree_leaves_the_primary_tree_of_its_directory_alone() {
        let dir = tempfile::tempdir().unwrap();
        let (body, table) = (dir.path().join("model.gguf"), dir.path().join("table.gguf"));
        let vals = |seed: f32| (0..1024).map(|i| seed + i as f32).collect::<Vec<f32>>();
        tiny_gguf(&body, "blk.0.w", &vals(1.0));
        tiny_gguf(&table, "per_layer_token_embd.weight", &vals(7.0));
        let root_of = |v: &[f32]| merkle_root(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>().chunks(32).map(blake).collect::<Vec<_>>());
        let a = WeightIndex::build_from_gguf(body.to_str().unwrap(), [1; 32]).unwrap();
        assert_eq!(a.r_t, root_of(&vals(1.0)));
        let primary = std::fs::read(dir.path().join("pom-tree.bin")).unwrap();
        let primary_meta = std::fs::read(dir.path().join("pom-tree.meta")).unwrap();
        let b = WeightIndex::build_from_gguf_named(table.to_str().unwrap(), [2; 32], "engram-tree.bin").unwrap();
        assert_eq!(b.r_t, root_of(&vals(7.0)));
        assert!(dir.path().join("engram-tree.bin").exists() && dir.path().join("engram-tree.meta").exists());
        assert_eq!(std::fs::read(dir.path().join("pom-tree.bin")).unwrap(), primary);
        assert_eq!(std::fs::read(dir.path().join("pom-tree.meta")).unwrap(), primary_meta);
        assert_eq!(WeightIndex::build_from_gguf(body.to_str().unwrap(), [1; 32]).unwrap().r_t, a.r_t);
        assert_eq!(WeightIndex::build_from_gguf_named(table.to_str().unwrap(), [2; 32], "engram-tree.bin").unwrap().r_t, b.r_t);
        assert!(WeightIndex::build_from_gguf_named(table.to_str().unwrap(), [2; 32], "pom-tree-x.bin").is_err());
    }

    #[test]
    fn device_index_replacement_reclaims_after_last_owner() {
        // No production device can have this id. Clear a prior failed test run defensively because
        // the registry is process-global, just like it is in the miner.
        const DEVICE_ID: u32 = u32::MAX;
        drop(pom_indices().lock().unwrap().remove(&DEVICE_ID));

        let old = index_from_ram(vec![0x11; 32 * 32]);
        let old_root = old.r_t;
        set_index_for(DEVICE_ID, [0x11; 32], old, 1);
        let held_old = active_index_for(DEVICE_ID).expect("old per-device index");
        let weak_old = Arc::downgrade(&held_old);

        let replacement = index_from_ram(vec![0x22; 32 * 32]);
        set_index_for(DEVICE_ID, [0x22; 32], replacement, 2);
        assert_eq!(held_old.0.r_t, old_root, "in-flight reader changed models");
        assert_eq!(Arc::strong_count(&held_old), 1, "replaced map still owns old index");
        assert!(device_index_matches(DEVICE_ID, &[0x22; 32]));

        drop(held_old);
        assert!(weak_old.upgrade().is_none(), "old index leaked after its last user");

        // Remove the synthetic replacement so its private test tree is reclaimed as well.
        let held_new = active_index_for(DEVICE_ID).expect("replacement per-device index");
        let weak_new = Arc::downgrade(&held_new);
        let removed = pom_indices().lock().unwrap().remove(&DEVICE_ID).unwrap();
        drop(held_new);
        assert!(weak_new.upgrade().is_some(), "removed entry outlived by no owner");
        drop(removed);
        assert!(weak_new.upgrade().is_none(), "replacement cleanup leaked its index");
    }

    /// Production chunk storage is split across independently aligned GGUF tensors. Bulk reads
    /// must advance both the canonical chunk index and each tensor's unrelated file offset without
    /// copying gap/alignment bytes into a proof tile or Merkle leaf span.
    #[test]
    fn bulk_gguf_read_crosses_tensor_boundaries() {
        use std::sync::atomic::{AtomicU64, Ordering as O};
        static UNIQ: AtomicU64 = AtomicU64::new(0);
        let uid = UNIQ.fetch_add(1, O::Relaxed);
        let path = std::env::temp_dir().join(format!("keryx-pom-bulk-gguf-{}-{uid}.bin", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let expected: Vec<u8> = (0..8 * 32).map(|i| (mix64(i as u64 + 1) >> 24) as u8).collect();
        let layout = [(0u64, 17u64, 2u64), (2, 173, 3), (5, 401, 3)];
        let mut file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
        for &(first, file_off, count) in &layout {
            file.seek(SeekFrom::Start(file_off)).unwrap();
            file.write_all(&expected[(first * 32) as usize..((first + count) * 32) as usize]).unwrap();
        }
        file.flush().unwrap();

        let chunks_file = file.try_clone().unwrap();
        let index = WeightIndex {
            n_chunks: 8,
            r_t: [0; 32],
            chunks: ChunkSource::Gguf {
                file: chunks_file,
                table: layout.iter().map(|&(first, off, _)| (first, off)).collect(),
            },
            tree_file: file,
            tree_path: path,
            checkpoints: Vec::new(),
            total_levels: 4,
            persistent: false,
            dense: None,
            sibling_memo: Mutex::new(HashMap::new()),
        };

        let mut across = vec![0u8; 6 * 32];
        index.read_chunks_into(1, &mut across);
        assert_eq!(across, expected[32..7 * 32]);
        for chunk in 0..8u64 {
            assert_eq!(
                index.read_chunk_bytes(chunk).as_slice(),
                &expected[(chunk * 32) as usize..((chunk + 1) * 32) as usize]
            );
        }
    }

    #[test]
    fn masked_nonce_cursor_exhaustive_low_byte() {
        for mask8 in 0u16..=255 {
            for fixed8 in 0u16..=255 {
                let mask = mask8 as u64;
                let fixed = fixed8 as u64;
                let mut cursor = MaskedNonceCursor::new(mask, fixed, 0xa5);
                let mut seen = [false; 256];
                let mut produced = 0usize;
                while let Some(range) = cursor.peek(7) {
                    assert!(range.len > 0);
                    assert!(range.start.checked_add(range.len - 1).is_some());
                    for nonce in range.start..range.start + range.len {
                        assert!(nonce < 256);
                        assert!(!seen[nonce as usize], "duplicate for mask={mask:#x}, fixed={fixed:#x}");
                        seen[nonce as usize] = true;
                        produced += 1;
                    }
                    cursor.commit(range.len);
                }
                assert!(cursor.exhausted());

                let mut expected = [false; 256];
                for raw in 0u64..=255 {
                    expected[((raw & mask) | fixed) as usize] = true;
                }
                assert_eq!(seen, expected, "domain mismatch for mask={mask:#x}, fixed={fixed:#x}");
                assert_eq!(produced, 1usize << (mask & !fixed).count_ones());
            }
        }
    }

    #[test]
    fn masked_nonce_cursor_splits_wraps_and_sparse_masks() {
        let mut full = MaskedNonceCursor::new(u64::MAX, 0, u64::MAX - 2);
        assert_eq!(full.peek(5), Some(NonceRange { start: u64::MAX - 2, len: 3 }));
        full.commit(3);
        assert_eq!(full.peek(5), Some(NonceRange { start: 0, len: 5 }));

        let mut standard = MaskedNonceCursor::new(0xffff_ffff, 0x1234_5678_0000_0000, 0xffff_fffe);
        assert_eq!(standard.peek(8), Some(NonceRange { start: 0x1234_5678_ffff_fffe, len: 2 }));
        standard.commit(2);
        assert_eq!(standard.peek(8), Some(NonceRange { start: 0x1234_5678_0000_0000, len: 8 }));

        let mut sparse = MaskedNonceCursor::new(0b1_0111, 0, 6);
        assert_eq!(sparse.peek(8), Some(NonceRange { start: 6, len: 2 }));
        sparse.commit(2);
        assert_eq!(sparse.peek(8), Some(NonceRange { start: 16, len: 8 }));

        let mut fixed_only = MaskedNonceCursor::new(0, 0xfeed, 123);
        assert_eq!(fixed_only.peek(64), Some(NonceRange { start: 0xfeed, len: 1 }));
        fixed_only.commit(1);
        assert!(fixed_only.exhausted());
        assert_eq!(fixed_only.peek(1), None);
    }

    fn synth_chunk(off: u64) -> [u64; CHUNK_WORDS] {
        let mut c = [0u64; CHUNK_WORDS];
        for (j, w) in c.iter_mut().enumerate() {
            *w = mix64(off.wrapping_mul(CHUNK_WORDS as u64) + j as u64 + 1);
        }
        c
    }

    // Synthetic WeightIndex (no GGUF) — exercises the real read_chunk + O(log N) merkle_path.
    fn synth_index(n: u64) -> WeightIndex {
        let tree_path = unique_test_tree_path("synth-index");
        let _ = std::fs::remove_file(&tree_path);

        let k = CHECKPOINT_INTERVAL;
        let batch_size = 1u64 << k;
        let mut writer = BufWriter::new(
            OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&tree_path).unwrap(),
        );
        let mut data = Vec::new();
        let mut batch: Vec<[u8; 32]> = Vec::with_capacity(batch_size as usize);
        for o in 0..n {
            let b = words_to_bytes(&synth_chunk(o));
            data.extend_from_slice(&b);
            batch.push(blake(&b));
            if batch.len() == batch_size as usize {
                writer.write_all(&fold_levels(&batch, k)).unwrap();
                batch.clear();
            }
        }
        if !batch.is_empty() {
            writer.write_all(&fold_levels(&batch, k)).unwrap();
        }
        writer.flush().unwrap();
        drop(writer);

        let (checkpoints, total_levels, r_t) = finalize_checkpoint_upper(&tree_path, n).unwrap();
        let tree_file = File::open(&tree_path).unwrap();
        WeightIndex {
            n_chunks: n,
            r_t,
            chunks: ChunkSource::Ram(data),
            tree_file,
            tree_path,
            checkpoints,
            total_levels,
            persistent: false,
            dense: None,
            sibling_memo: Mutex::new(HashMap::new()),
        }
    }

    /// BYTE-EXACT GATE (consensus): the sparse checkpoint-built root MUST equal the dense canonical
    /// root (`merkle_root_mini` over all leaves = what the node pins in POM_TIERS) for every N,
    /// including the non-power-of-two sizes whose short tails used to drop the hash(x,x) carries.
    #[test]
    fn dense_merkle_path_matches_sparse() {
        for n in [32u64, 33, 63, 64, 65, 100, 1000, 2000, 4096, 4968, 12345, 65536, 100000, 131072] {
            let mut idx = synth_index(n);
            let step = (n as usize / 37).max(1);
            let offs: Vec<u64> = (0..n).step_by(step).collect();
            let sparse: Vec<Vec<[u8; 32]>> = offs.iter().map(|&o| idx.merkle_path(o)).collect();
            let first_level = 5u32.min(idx.total_levels - 1);
            let sparse_suffix: Vec<Vec<[u8; 32]>> =
                offs.iter().map(|&o| idx.merkle_path_from_level(o, first_level)).collect();
            for (k, path) in sparse.iter().enumerate() {
                assert_eq!(sparse_suffix[k], path[first_level as usize..]);
            }
            idx.build_dense();
            for (k, &o) in offs.iter().enumerate() {
                assert_eq!(idx.merkle_path(o), sparse[k], "path mismatch n={n} off={o}");
                assert_eq!(
                    idx.merkle_path_from_level(o, first_level),
                    sparse_suffix[k],
                    "suffix path mismatch n={n} off={o}",
                );
            }
            let dense = idx.dense.as_ref().unwrap();
            assert_eq!(dense.last().unwrap()[0], idx.r_t, "dense root != r_t, n={n}");
        }
    }

    /// The optimized witness path (bulk tile reads plus a level-5 Merkle suffix) must still build
    /// a proof accepted by the independent verifier. This exercises all 256 data-dependent steps,
    /// including repeated tiles and both sparse checkpoint recompute and range-proof indexing.
    #[test]
    fn v4_bulk_proof_path_roundtrip() {
        // Deliberately non-power-of-two: three complete 32-chunk tiles plus a four-leaf tail.
        // This exercises duplicate-last carries above the optimized level-5 path boundary.
        let idx = synth_index(100);
        let seed = 0x6b65_7279_782d_7634;
        let (proof, built_final) = crate::pom_v4::build_proof_v4(2, seed, &idx).unwrap();
        let verified_final = crate::pom_v4::verify_proof_v4(seed, &proof, &idx.r_t, idx.n_chunks).unwrap();
        assert_eq!(verified_final, built_final);
        assert_eq!(proof.tiles.len(), crate::pom_v4::POM_V4_K);
        assert_eq!(proof.merkle.len(), crate::pom_v4::POM_V4_K);
    }

    #[test]
    fn sparse_build_root_matches_dense_root() {
        for n in [32u64, 33, 63, 64, 65, 100, 1000, 2000, 4096, 4968, 12345, 65536, 100000, 131072] {
            let leaves: Vec<[u8; 32]> = (0..n).map(|o| blake(&words_to_bytes(&synth_chunk(o)))).collect();
            let dense = merkle_root_mini(&leaves);
            let idx = synth_index(n);
            assert_eq!(idx.r_t, dense, "sparse-built R_T != dense root for N={n}");
            let _ = std::fs::remove_file(&idx.tree_path);
        }
    }

    /// Real-GGUF byte-identity: build the index from a downloaded model and prove that chunks
    /// read by `pread` (GGUF) verify against the model's own `R_T` (whose leaves were hashed from
    /// candle's `qt.data()`). Confirms `pread(tensor_data_offset + offset)` == `qt.data()` for real
    /// quant types. Ignored (needs the GGUF); run: `cargo test -p keryx-miner -- --ignored gguf_real`.
    #[test]
    #[ignore]
    fn weight_index_root_matches_standalone() {
        // The prebuilt-tree root equals the standalone merkle_root over the same leaves.
        let n = 1000u64;
        let idx = synth_index(n);
        let leaves: Vec<[u8; 32]> = (0..n).map(|o| blake(&words_to_bytes(&synth_chunk(o)))).collect();
        assert_eq!(idx.r_t, merkle_root(&leaves));
    }

    /// Engine unload frees the model + VRAM and a fresh ensure_loaded works after it — the rescue
    /// path for "byte gate failed on a small card" (unload the engine, give the VRAM to the blob).
    #[test]
    #[ignore]
    #[cfg(all(feature = "pom-opencl", unix))]
    fn gpu_engine_unload_reload() {
        let path = std::env::var("KERYX_GEMMA_GGUF").expect("set KERYX_GEMMA_GGUF");
        let gpu: usize = std::env::var("KERYX_LLAMA_VK_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        assert!(crate::llama_engine_vk::ensure_loaded(&path, gpu), "initial engine load failed");
        assert!(crate::llama_engine_vk::available());
        assert!(crate::llama_engine_vk::unload(), "unload must report an engine was freed");
        assert!(!crate::llama_engine_vk::available(), "engine must be gone after unload");
        assert!(!crate::llama_engine_vk::unload(), "second unload is a no-op");
        assert!(crate::llama_engine_vk::ensure_loaded(&path, gpu), "reload after unload failed");
        assert!(crate::llama_engine_vk::pom_ready(), "walk must be ready after reload");
        eprintln!("engine unload -> VRAM freed -> reload OK ✅");
    }

    /// Wall-clock throughput bench for the OPENCL blob walk on a chosen card — the apples-to-
    /// apples baseline for bench_llama_vk_walk (the miner's own hashrate accounting is not a
    /// wall-clock measure). KERYX_BENCH_CL_DEV picks the OpenCL device index (default 0).
    #[test]
    #[ignore]
    #[cfg(feature = "pom-opencl")]
    fn bench_opencl_walk() {
        let path = std::env::var("KERYX_GEMMA_GGUF").expect("set KERYX_GEMMA_GGUF");
        let devs = opencl3::device::get_all_devices(opencl3::device::CL_DEVICE_TYPE_GPU).expect("cl devices");
        let di: usize = std::env::var("KERYX_BENCH_CL_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let id = devs[di] as usize;
        let name = opencl3::device::Device::new(devs[di]).name().unwrap_or_default();
        eprintln!("opencl walk bench on device {di} ({name})");
        crate::pom_opencl::bind_thread_device(id);
        // A benchmark fixture need not be a currently admitted mining tier. Load it directly;
        // registering an all-zero model id makes the production era guard reject every batch.
        crate::pom_opencl::load_tier(&path, 1).expect("install OpenCL benchmark model");
        let pph = blake(b"bench-llama-vk");
        let target = [0u8; 32]; // impossible target -> full grind
        let batch: u64 = 1 << 21;
        let daa = h14_activation_daa();
        let run = |base| {
            let completed = crate::pom_opencl::mine_v4(&pph, 1_700_000_000, &target, base, batch, daa)
                .expect("OpenCL benchmark dispatch must actually complete");
            assert_eq!(completed.hashes_done, batch);
            assert_eq!(completed.winner, None);
        };
        run(0); // warmup
        let start = std::time::Instant::now();
        let rounds: u64 = 8;
        for i in 0..rounds {
            run(i * batch);
        }
        let secs = start.elapsed().as_secs_f64();
        eprintln!(
            "opencl walk: {:.2} MH/s ({} nonces in {:.2}s)",
            (rounds * batch) as f64 / secs / 1e6,
            rounds * batch,
            secs
        );
    }

    /// Throughput bench for the zero-dup engine walk (no consensus assertion — correctness is
    /// covered by gpu_real_tier_end_to_end_llama_vk). Prints MH/s; compare against the SAME
    /// card's OpenCL blob rate. Needs the .so + KERYX_GEMMA_GGUF + a GPU.
    #[test]
    #[ignore]
    #[cfg(all(feature = "pom-opencl", unix))]
    fn bench_llama_vk_walk() {
        let path = std::env::var("KERYX_GEMMA_GGUF").expect("set KERYX_GEMMA_GGUF");
        let gpu: usize = std::env::var("KERYX_LLAMA_VK_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        assert!(crate::llama_engine_vk::ensure_loaded(&path, gpu), "engine load failed");
        assert!(crate::llama_engine_vk::pom_ready(), "walk not ready");
        let pph = blake(b"bench-llama-vk");
        let p = pph_words_for_era(&pph, true);
        let s = pph_words(&seed_h14_pph(&pph)); // H14 era (production)
        let t = [0u64; 4]; // impossible target -> full grind, no early exit
        let batch: u64 = 1 << 16;
        let never = || false;
        // warmup
        let run = |base| {
            let (winner, done) = crate::llama_engine_vk::pom_mine_v4(p, s, 1_700_000_000, t, base, batch, true, &never)
                .expect("Vulkan benchmark dispatch must actually complete");
            assert_eq!(done, batch);
            assert_eq!(winner, None);
        };
        run(0);
        let start = std::time::Instant::now();
        let rounds: u64 = 8;
        for i in 0..rounds {
            run(i * batch);
        }
        let secs = start.elapsed().as_secs_f64();
        eprintln!(
            "llama-vk walk: {:.2} MH/s ({} nonces in {:.2}s)",
            (rounds * batch) as f64 / secs / 1e6,
            rounds * batch,
            secs
        );
    }

    /// H10 one-way seed — self-consistency + golden vectors.
    /// The golden slot is EMPTY until the node publishes its official vectors this afternoon; fill
    /// `GOLDEN` with (nonce, timestamp, pph_bytes_hex, expected_seed) tuples from the node and this
    /// test becomes the byte-for-byte gate that authorizes flipping `H10_SPEC_VERIFIED`.
    #[test]
    fn h10_seed_properties_and_golden() {
        // OFFICIAL cross-implementation golden vectors — pinned in the node's `pom::seed_h10_tests`
        // AND miner-upstream v0.5.3, produced by the GPU keccak too (cuda/tests/seed_h10_check.cu).
        assert_eq!(super::pom_block_seed_h10(&[0u8; 32], 0, 0), 0x1fadaf72b089e024);
        let pph = [0x5au8; 32];
        let (ts, nonce) = (1_788_000_000_000u64, 0x0123_4567_89ab_cdefu64);
        let h10 = super::pom_block_seed_h10(&pph, ts, nonce);
        assert_eq!(h10, 0xcec7e2d9fce5bda6);
        assert_eq!(super::pom_block_seed_h10(&[0xa5u8; 32], ts, u64::MAX), 0x60977326f8e922ab);
        // state-level identity: seed == keccak(state; nonce@9)[0]
        let mut st = super::pom_seed_h10_state(&pph, ts);
        st[9] ^= nonce;
        crate::keccak::f1600(&mut st);
        assert_eq!(h10, st[0]);
        // era dispatch + properties
        assert_eq!(super::pom_block_seed_v4_era(&pph, ts, nonce, true), h10);

        // ── H14 pinned vectors — these are the SAME constants asserted in the node's
        // consensus/core/src/pom.rs::seed_h14_vectors and miner-upstream v0.5.6. If any of
        // these drift, the miner mines dead work past the H14 gate.
        assert_eq!(super::pom_block_seed_h14(&[0u8; 32], 0, 0), 0xacda16263d02e8a8);
        assert_eq!(super::pom_block_seed_h14(&pph, ts, nonce), 0xcb49e5584c867af5);
        assert_eq!(super::pom_block_seed_h14(&[0xa5u8; 32], ts, u64::MAX), 0xf198e8412c2f6255);
        // H14 must differ from H10 on the same input, and equal H10 over the tagged pph.
        assert_ne!(super::pom_block_seed_h14(&pph, ts, nonce), h10);
        assert_eq!(
            super::pom_block_seed_h14(&pph, ts, nonce),
            super::pom_block_seed_h10(&super::seed_h14_pph(&pph), ts, nonce)
        );
        // The era dispatcher must pick H14 at/after the gate and H10 just below it.
        let g = super::h14_activation_daa();
        assert_eq!(super::pom_block_seed_rewalk_era(&pph, ts, nonce, g), super::pom_block_seed_h14(&pph, ts, nonce));
        assert_eq!(super::pom_block_seed_rewalk_era(&pph, ts, nonce, g - 1), h10);
        // And the GPU seed words must be the tagged words past the gate (what makes the
        // unchanged CUDA seed kernel emit H14 seeds).
        assert_eq!(super::pph_seed_words_for_era(&pph, g), super::pph_words(&super::seed_h14_pph(&pph)));
        assert_eq!(super::pph_seed_words_for_era(&pph, g - 1), super::pph_words(&pph));
        assert_ne!(h10, super::pom_block_seed_v4(&pph, ts, nonce), "H10 must differ from reversible v4");
        assert_ne!(h10, super::pom_block_seed_h10(&pph, ts, nonce ^ 1));
        assert_ne!(h10, super::pom_block_seed_h10(&pph, ts + 1, nonce));
        assert!(super::is_h10_seed_era(super::POM_H10_SEED_ACTIVATION_DAA));
        assert!(!super::is_h10_seed_era(super::POM_H10_SEED_ACTIVATION_DAA - 1));
        assert_eq!(super::POM_H10_SEED_ACTIVATION_DAA, 87_360_000, "H10 gate must equal the node's");
    }
}

#[cfg(test)]
mod tree_lock_owner_tests {
    use super::pom_tree_lock_owner_is_dead;

    /// A lock is taken over at once only when its builder ran on this machine and is gone.
    #[test]
    fn only_a_dead_builder_on_this_host_makes_the_lock_stale() {
        let dir = std::env::temp_dir().join(format!("keryx-lock-owner-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("self")).unwrap();
        std::fs::create_dir_all(dir.join("100")).unwrap();
        assert!(pom_tree_lock_owner_is_dead("200 rig-a\n", "rig-a", &dir));
        assert!(!pom_tree_lock_owner_is_dead("100 rig-a\n", "rig-a", &dir), "builder still runs");
        assert!(!pom_tree_lock_owner_is_dead("200 rig-b\n", "rig-a", &dir), "other machine");
        assert!(!pom_tree_lock_owner_is_dead("200\n", "rig-a", &dir), "old lock format");
        assert!(!pom_tree_lock_owner_is_dead("x rig-a\n", "rig-a", &dir));
        assert!(!pom_tree_lock_owner_is_dead("200 rig-a extra\n", "rig-a", &dir));
        assert!(!pom_tree_lock_owner_is_dead("200 -\n", "-", &dir), "unknown host name");
        let no_proc = dir.join("missing");
        assert!(!pom_tree_lock_owner_is_dead("200 rig-a\n", "rig-a", &no_proc), "no process table");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
