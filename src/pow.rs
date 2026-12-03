use log::info;
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};
use time::{macros::format_description, OffsetDateTime};

pub use crate::pow::hasher::HeaderHasher;
use crate::{
    pow::{
        hasher::{Hasher, PowHasher},
        heavy_hash::Matrix,
    },
    proto::{RpcBlock, RpcBlockHeader},
    target::{self, Uint256},
    Error, Hash,
};
use keryx_miner::pom::{self, WeightIndex};
use keryx_miner::pom_v4;
use keryx_miner::pom_v5;
use keryx_miner::Worker;

mod hasher;
pub(crate) mod heavy_hash;
mod keccak;
mod xoshiro;

#[derive(Clone, Debug)]
pub enum BlockSeed {
    FullBlock(Box<RpcBlock>),
    PartialBlock {
        id: String,
        header_hash: [u64; 4],
        timestamp: u64,
        daa_score: u64,
        nonce: u64,
        target: Uint256,
        nonce_mask: u64,
        nonce_fixed: u64,
        /// Exact share PoW value, populated only after a winning nonce is verified.
        pow_value: Option<Uint256>,
        /// Exact network block target supplied with this Stratum job. Kept beside the share so a
        /// later job cannot change which target is used for local block-candidate accounting.
        network_target: Option<Uint256>,
        /// PoM (post-fork): borsh-encoded possession proof for this share. Empty pre-fork /
        /// legacy kHeavyHash. The stratum client hex-encodes it into `mining.submit` params[5].
        pom_proof: Vec<u8>,
        /// The GPU (device ordinal) that FOUND this share. Job templates and CPU results carry
        /// `None`; a GPU worker stamps `Some(actual_ordinal)` before submit. Threaded to
        /// `shares_pending` so ACK/reject events never guess GPU0 when attribution is unavailable.
        device_id: Option<u32>,
        /// v4 (H15): the full template header. When present the miner hashes it ITSELF to derive the
        /// pre-PoW hash (`serialize_header`, §4.3) instead of trusting the pool's precomputed
        /// `header_hash` — because the pre-PoW now depends on `task_root`, which is per-device.
        /// `None` for v3/v2 jobs (then `header_hash` is authoritative).
        header: Option<Box<RpcBlockHeader>>,
        /// v4 (H15): the 32-byte block-task root the device committed into `header.task_root` before
        /// hashing it. Echoed in the 7-tuple submit so the pool can recompute the pre-PoW and block
        /// hashes (it cannot derive it from the proof). `None` pre-gate / for v3 jobs.
        task_root: Option<[u8; 32]>,
    },
}

// ── Per-GPU accepted/rejected share counters ─────────────────────────────────
// Updated by the stratum accept/reject handler (via the device_id carried on each submitted share)
// and read by the miner's per-GPU stats line. A card that shows hashrate but never accepts a share
// (phantom hashrate from an unstable overclock) is then visible as `A: 0`.
static PER_DEVICE_SHARES: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<u32, (u64, u64)>>> =
    std::sync::OnceLock::new();

fn per_device_shares() -> &'static std::sync::Mutex<std::collections::HashMap<u32, (u64, u64)>> {
    PER_DEVICE_SHARES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Record a pool-ACCEPTED share for `device_id`.
pub fn record_share_accepted(device_id: u32) {
    if let Ok(mut m) = per_device_shares().lock() { m.entry(device_id).or_default().0 += 1; }
}

/// Record a pool-REJECTED share (low-diff / stale / duplicate / invalid) for `device_id`.
pub fn record_share_rejected(device_id: u32) {
    if let Ok(mut m) = per_device_shares().lock() { m.entry(device_id).or_default().1 += 1; }
}

/// `(accepted, rejected)` share counts for `device_id` (both 0 if it never submitted).
pub fn device_share_counts(device_id: u32) -> (u64, u64) {
    per_device_shares().lock().ok().and_then(|m| m.get(&device_id).copied()).unwrap_or((0, 0))
}

impl BlockSeed {
    pub fn report_block(&self) {
        match self {
            BlockSeed::FullBlock(block) => {
                // `report_block` is called only after the candidate entered the solo client's
                // submit channel, so this is both the found counter and the live pending gauge.
                keryx_miner::runtime_stats::record_solo_block_found();
                let block_hash =
                    block.block_hash().expect("We just got it from the state, we should be able to hash it");
                let format = format_description!("[year]-[month]-[day] [hour]:[minute]:[second]");
                let block_time = OffsetDateTime::from(
                    UNIX_EPOCH + Duration::from_millis(block.header.as_ref().unwrap().timestamp as u64),
                );
                info!(
                    "Found a block: {:x} (Timestamp: {})",
                    block_hash,
                    block_time.format(format).unwrap_or_else(|_| "unknown".to_string())
                );
            }
            BlockSeed::PartialBlock { .. } => info!("Found a share!"),
        }
    }
}

#[derive(Clone)]
pub struct State {
    #[allow(dead_code)]
    pub id: usize,
    matrix: Arc<Matrix>,
    pub target: Uint256,
    pub pow_hash_header: [u8; 72],
    /// Block DAA score — gates the PoM possession path (vs legacy kHeavyHash).
    pub daa_score: u64,
    block: Arc<BlockSeed>,
    // PRE_POW_HASH || TIME || 32 zero byte padding; without NONCE
    hasher: PowHasher,

    pub nonce_mask: u64,
    pub nonce_fixed: u64,
}

impl State {
    #[inline]
    pub fn new(id: usize, block_seed: BlockSeed) -> Result<Self, Error> {
        let pre_pow_hash;
        let header_timestamp: u64;
        let header_target;
        let nonce_mask: u64;
        let nonce_fixed: u64;
        let daa_score: u64;
        match block_seed {
            BlockSeed::FullBlock(ref block) => {
                let header = &block.header.as_ref().ok_or("Header is missing")?;

                header_target = target::u256_from_compact_target(header.bits);
                let mut hasher = HeaderHasher::new();
                serialize_header(&mut hasher, header, true);
                pre_pow_hash = hasher.finalize();
                header_timestamp = header.timestamp as u64;
                daa_score = header.daa_score;
                nonce_mask = 0xffffffffffffffffu64;
                nonce_fixed = 0;
            }
            BlockSeed::PartialBlock {
                ref header_hash,
                ref timestamp,
                daa_score: ref block_daa_score,
                ref target,
                nonce_fixed: fixed,
                nonce_mask: mask,
                ref header,
                ..
            } => {
                // v4 (H15): the pool ships the full header (no pre-PoW hash) because the pre-PoW now
                // covers task_root, which is per-device. Hash it here exactly like the solo path.
                // v3/v2: `header_hash` is the pool's authoritative pre-PoW hash, used verbatim.
                pre_pow_hash = match header {
                    Some(h) => {
                        let mut hasher = HeaderHasher::new();
                        serialize_header(&mut hasher, h, true);
                        hasher.finalize()
                    }
                    None => Hash::new(*header_hash),
                };
                header_timestamp = *timestamp;
                header_target = *target;
                daa_score = *block_daa_score;
                nonce_mask = mask;
                nonce_fixed = fixed
            }
        }

        let salt_version = crate::pow::heavy_hash::active_salt_version(daa_score);
        // PRE_POW_HASH || TIME || 32 zero byte padding || NONCE
        let hasher = PowHasher::new(pre_pow_hash, header_timestamp);
        let matrix = Arc::new(Matrix::generate(pre_pow_hash, salt_version));
        let mut pow_hash_header = [0u8; 72];

        pow_hash_header.copy_from_slice(
            [pre_pow_hash.to_le_bytes().as_slice(), header_timestamp.to_le_bytes().as_slice(), [0u8; 32].as_slice()]
                .concat()
                .as_slice(),
        );
        Ok(Self {
            id,
            matrix,
            target: header_target,
            pow_hash_header,
            daa_score,
            block: Arc::new(block_seed),
            hasher,
            nonce_mask,
            nonce_fixed,
        })
    }

    #[inline(always)]
    // PRE_POW_HASH || TIME || 32 zero byte padding || NONCE
    pub fn calculate_pow(&self, nonce: u64) -> Uint256 {
        // Hasher already contains PRE_POW_HASH || TIME || 32 zero byte padding; so only the NONCE is missing
        let hash = self.hasher.finalize_with_nonce(nonce);
        self.matrix.heavy_hash(hash)
    }

    #[inline(always)]
    pub fn check_pow(&self, nonce: u64) -> bool {
        let pow = self.calculate_pow(nonce);
        // The pow hash must be less or equal than the claimed target.
        pow <= self.target
    }

    #[inline(always)]
    /// True when this template is a POOL share (`PartialBlock`) rather than a SOLO full block.
    /// The CUDA worker uses it to decide whether the proof build may be overlapped on a detached
    /// thread: a solo win must clear the worker's `state` synchronously (stop grinding a template
    /// that is already mined), which a detached thread cannot do.
    pub fn is_pool_share(&self) -> bool {
        matches!(*self.block, BlockSeed::PartialBlock { .. })
    }

    pub fn generate_block_if_pow(&self, nonce: u64) -> Option<BlockSeed> {
        if !self.check_pow(nonce) {
            return None;
        }
        let mut block_seed = (*self.block).clone();
        match block_seed {
            BlockSeed::FullBlock(ref mut block) => {
                let header = &mut block.header.as_mut().expect("We checked that a header exists on creation");
                header.nonce = nonce;
            }
            BlockSeed::PartialBlock { nonce: ref mut header_nonce, ref mut pow_value, .. } => {
                *header_nonce = nonce;
                *pow_value = Some(self.calculate_pow(nonce))
            }
        }
        Some(block_seed)
    }

    /// PoM (post-fork) path. If the resident tier `index` yields `pom_pow_value <= target`
    /// for `nonce`, build the possession proof, set the nonce, attach the borsh-encoded proof,
    /// and return the block/share to submit. Solo (`FullBlock`) sets `RpcBlock.pomProof`; pool
    /// (`PartialBlock`) carries the proof bytes so the stratum client puts them at `params[5]`.
    /// Whether this job carries its full header (v4), so a block task applies to it.
    pub fn has_template_header(&self) -> bool {
        match &*self.block {
            BlockSeed::FullBlock(_) => true,
            BlockSeed::PartialBlock { header, .. } => header.is_some(),
        }
    }

    /// `block_task::parents_key` of the template's direct parents (level 0), when the header is known.
    pub fn parents_key(&self) -> Option<String> {
        let header = match &*self.block {
            BlockSeed::FullBlock(block) => block.header.as_ref()?,
            BlockSeed::PartialBlock { header, .. } => header.as_deref()?,
        };
        header.parents.first().map(|p| keryx_miner::block_task::parents_key(&p.parent_hashes))
    }

    /// This template with `task_root` committed into its header, as a NEW State: the pre-PoW hash
    /// (and so the walk seed) is re-derived from the header with the root. Per device — devices on
    /// different tiers/models commit different roots for the same job. A v3 job has no header to
    /// commit into.
    pub fn with_task_root(&self, root: &[u8; 32]) -> Result<State, Error> {
        match &*self.block {
            BlockSeed::FullBlock(block) => {
                let mut block = block.clone();
                block.header.as_mut().ok_or("Header is missing")?.task_root = hex::encode(root);
                State::new(self.id, BlockSeed::FullBlock(block))
            }
            BlockSeed::PartialBlock { header: Some(_), .. } => {
                let mut seed = (*self.block).clone();
                if let BlockSeed::PartialBlock { header: Some(h), task_root, .. } = &mut seed {
                    h.task_root = hex::encode(root);
                    *task_root = Some(*root);
                }
                State::new(self.id, seed)
            }
            BlockSeed::PartialBlock { .. } => Err("a v3 pool job carries no block task".into()),
        }
    }

    /// Pre-H15 / no-task entry point (keeps the existing callers): see [`Self::generate_block_if_pom_task`].
    pub fn generate_block_if_pom(
        &self,
        nonce: u64,
        index: &WeightIndex,
        tier: u8,
        device_id: u32,
        pad_model: Option<[u8; 32]>,
    ) -> Option<BlockSeed> {
        self.generate_block_if_pom_task(nonce, index, tier, device_id, pad_model, None)
    }

    /// Build the share/block for a GPU-found `nonce`. With `task` (H15, the device's block task for
    /// this job's window) a NETWORK-target hit also carries the task opening in `proof.task`; shares
    /// never do (the pool only verifies the opening on block candidates).
    pub fn generate_block_if_pom_task(
        &self,
        nonce: u64,
        index: &WeightIndex,
        tier: u8,
        device_id: u32,
        // The model the walk ran over, captured by the worker when the nonce was found (upstream
        // v0.6.3): a proof built off the mining thread must not read the device's model again, it
        // may have changed at an era gate meanwhile. `None`: the device's current model.
        pad_model: Option<[u8; 32]>,
        task: Option<&keryx_miner::block_task::DeviceTask>,
    ) -> Option<BlockSeed> {
        let mut pph = [0u8; 32];
        pph.copy_from_slice(&self.pow_hash_header[0..32]);
        let timestamp = u64::from_le_bytes(self.pow_hash_header[32..40].try_into().unwrap());

        // PoM v4 (relaunch, keryxd v1.5.1): the PoW IS the D=32 int8 matrix re-walk. The GPU grind
        // (`pom_gpu::mine_v4`) found this candidate nonce; the witness is rebuilt host-side by
        // re-walking the resident index (byte-exact `pom_v4::build_proof_v4`) — the K tiles plus one
        // Merkle range proof each against R_T. A GPU false-positive is caught by the target re-check
        // below and dropped, never submitted. The header carries `final_state` (the pool fills
        // `pomFinalState` on submitBlock; the solo `FullBlock` path fills it in `assemble_pom_block`).
        // H10 (DAA >= gate): the host proof MUST be rebuilt with the SAME one-way seed the GPU
        // walk used, or the tile paths mismatch the verifier's H10 walk (BadTilePath rejection).
        // H14 (DAA >= 121,985,000): the seed becomes pom_block_seed_h14 (H10 fold over a
        // pph XORed with SEED_H14_TAG). The host rebuild MUST use the same era the GPU walk
        // used, or the tile paths mismatch the verifier -> BadTilePath on every share.
        if pom::is_h14_era(self.daa_score) {
            static H14_ANNOUNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !H14_ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                info!(
                    "H14 GATE CROSSED at DAA {} (gate {}): mining with the H14 walk seed; tier 3 = Qwen3.8-27B; \
                     private inference active, legacy pool inference tasks ignored.",
                    self.daa_score,
                    pom::h14_activation_daa()
                );
            }
        }
        let seed = pom::pom_block_seed_rewalk_era(&pph, timestamp, nonce, self.daa_score);
        // PoM v5 (H15, daa >= gate): the walk ALSO reads the tier's context pad. The pad seed binds
        // (tier, model_id, R_T); `model_id` MUST be the model THIS index was built from, or the pad
        // diverges from the node's and every share is rejected (BadTilePath-class). Pre-gate the pad
        // is absent and the walk is byte-identical to v4. The witness shape is unchanged (pad tiles
        // are regenerated by the verifier, never shipped), so the wire/`PomProofV4` layout is reused.
        let pad = if pom::is_pom_v5_era(self.daa_score) {
            let pad_seed = pad_model.map(|m| pom_v5::v5_pad_seed(tier, &m, &index.r_t)).or_else(|| pom::v5_pad_seed_for(device_id, tier, &index.r_t)).or_else(|| {
                info!("PoM v5: no mining model id for device {device_id}; cannot seed the context pad");
                None
            })?;
            let n = Some(pom_v5::pom_v5_pad_tiles(tier, self.daa_score)).filter(|n| *n > 0).or_else(|| {
                info!("PoM v5: tier {tier} has no context pad size");
                None
            })?;
            Some((pad_seed, n))
        } else {
            None
        };
        let built = match &pad {
            Some((pad_seed, n)) => pom_v5::build_proof_v5(tier, seed, index, pad_seed, *n),
            None => pom_v4::build_proof_v4(tier, seed, index),
        };
        let (v4, final_state) = built.map_err(|e| info!("PoM proof build failed: {e}")).ok()?;
        // "v4 pow uses the h3 fold": the POW value folds the H3-salted pph words (unchanged for v5).
        let pow_value = pom::pom_pow_value(final_state, &pph, true);
        if !pom::le_leq(&pow_value, &self.target.to_le_bytes()) {
            return None; // GPU grind false-positive (or clock/target drift) — drop it.
        }
        // Pre-submit self-check: re-walk the proof against R_T (and the pad) and confirm final_state.
        let checked = match &pad {
            Some((pad_seed, n)) => pom_v5::verify_proof_v5(seed, &v4, &index.r_t, index.n_chunks, pad_seed, *n),
            None => pom_v4::verify_proof_v4(seed, &v4, &index.r_t, index.n_chunks),
        }
        .map_err(|e| info!("PoM self-check failed: {e}"))
        .ok()?;
        if checked != final_state {
            info!("PoM proof discarded: pre-submit self-check final_state mismatch");
            return None;
        }
        let mut proof = pom::PomProof::v4(tier, pow_value, final_state, v4);
        // H15 block task: a NETWORK-target hit (a real block) must carry the opening of the window's
        // task trace, drawn from the block hash. Shares never do. Pre-gate `task` is None.
        if let Some(t) = task {
            if let BlockSeed::PartialBlock { header: Some(h), .. } = &*self.block {
                let network_target = crate::target::u256_from_compact_target(h.bits);
                if pom::le_leq(&pow_value, &network_target.to_le_bytes()) {
                    let mut header = (**h).clone();
                    header.nonce = nonce;
                    header.pom_final_state = final_state;
                    header.pom_tier = tier as u32;
                    let block = RpcBlock { header: Some(header), ..Default::default() };
                    let hash = block.block_hash()?.to_le_bytes();
                    let opening = keryx_miner::task_trace::open_block_task(device_id, &t.model_id, t.tier, &t.trace, &t.seed, &hash)?;
                    info!("PoM v5: block candidate — task opening built ({} B) for job", opening.len());
                    proof.task = Some(opening);
                }
            }
        }
        let wire = proof.to_wire_bytes();
        let job_id = match &*self.block {
            BlockSeed::PartialBlock { id, .. } => id.as_str(),
            BlockSeed::FullBlock(_) => "solo",
        };
        info!(
            "PoM {}: proof built + submitting (job {}, nonce {}, tier {}, pre_pow {}, {} B)",
            if pad.is_some() { "v5" } else { "v4" },
            job_id,
            nonce,
            tier,
            hex::encode(pph),
            wire.len()
        );
        self.assemble_pom_block(nonce, final_state, tier, pow_value, wire)
    }

    /// Stamp the winning `nonce`, `final_state` (header pin) and the borsh proof bytes into a clone
    /// of the job's block seed (solo `FullBlock` sets the RpcBlock header + `pomProof`; pool
    /// `PartialBlock` carries the nonce + proof bytes for `mining.submit` params[5]). Shared by the
    /// v1/v2 and the H6 (v3) proof paths.
    fn assemble_pom_block(
        &self,
        nonce: u64,
        final_state: u64,
        tier: u8,
        pow_value: [u8; 32],
        proof_bytes: Vec<u8>,
    ) -> Option<BlockSeed> {
        let mut block_seed = (*self.block).clone();
        match block_seed {
            BlockSeed::FullBlock(ref mut block) => {
                let header = block.header.as_mut().expect("We checked that a header exists on creation");
                header.nonce = nonce;
                // H3 solo path: commit the winning walk's final_state into the header — the node
                // checks `proof.final_state == header.pom_final_state` (body validation) and its
                // block hash commits it post-gate. Pre-H3 pom_level_active is false so the node
                // neither hashes nor checks it; setting it unconditionally is a harmless no-op then.
                header.pom_final_state = final_state;
                // H6: the header also commits to the tier this walk proved. The node cross-checks it
                // against the proof and reads it for the service-bond cohort fold. Only committed
                // (and hashed) at/after the H6 gate; below it the node neither hashes nor checks it.
                if header.daa_score >= pom::pom_v3_activation_daa() {
                    header.pom_tier = tier as u32;
                }
                block.pom_proof = proof_bytes; // plain bytes field (empty = none on the wire)
            }
            BlockSeed::PartialBlock {
                nonce: ref mut header_nonce,
                pow_value: ref mut share_pow_value,
                ref mut pom_proof,
                ..
            } => {
                *header_nonce = nonce;
                // `pom_pow_value` is a little-endian 256-bit value, matching Uint256. Preserve it
                // as a typed integer so block-candidate accounting never compares rounded diffs or
                // reparses presentation text.
                *share_pow_value = Some(pom_pow_uint(pow_value));
                *pom_proof = proof_bytes; // stratum client hex-encodes this into mining.submit params[5]
            }
        }
        Some(block_seed)
    }

    pub fn load_to_gpu(&self, gpu_work: &mut dyn Worker) {
        gpu_work.load_block_constants(&self.pow_hash_header, &self.matrix.0, &self.target.0);
    }

    #[inline(always)]
    pub fn pow_gpu(&self, gpu_work: &mut dyn Worker) {
        gpu_work.calculate_hash(None, self.nonce_mask, self.nonce_fixed);
    }
}

#[inline(always)]
fn pom_pow_uint(pow_value: [u8; 32]) -> Uint256 {
    Uint256::from_le_bytes(pow_value)
}

#[cfg(not(any(target_pointer_width = "64", target_pointer_width = "32")))]
compile_error!("Supporting only 32/64 bits");

#[inline(always)]
pub fn serialize_header<H: Hasher>(hasher: &mut H, header: &RpcBlockHeader, for_pre_pow: bool) {
    let (nonce, timestamp) = if for_pre_pow { (0, 0) } else { (header.nonce, header.timestamp) };
    let num_parents = header.parents.len();
    let version: u16 = header.version.try_into().unwrap();
    hasher.update(version.to_le_bytes()).update((num_parents as u64).to_le_bytes());

    let mut hash = [0u8; 32];
    for parent in &header.parents {
        hasher.update((parent.parent_hashes.len() as u64).to_le_bytes());
        for hash_string in &parent.parent_hashes {
            decode_to_slice(hash_string, &mut hash).unwrap();
            hasher.update(hash);
        }
    }
    decode_to_slice(&header.hash_merkle_root, &mut hash).unwrap();
    hasher.update(hash);

    decode_to_slice(&header.accepted_id_merkle_root, &mut hash).unwrap();
    hasher.update(hash);
    decode_to_slice(&header.utxo_commitment, &mut hash).unwrap();
    hasher.update(hash);

    hasher
        .update(timestamp.to_le_bytes())
        .update(header.bits.to_le_bytes())
        .update(nonce.to_le_bytes())
        .update(header.daa_score.to_le_bytes())
        .update(header.blue_score.to_le_bytes());

    // I'm assuming here BlueWork will never pass 256 bits.
    let blue_work_len = (header.blue_work.len() + 1) / 2;
    if header.blue_work.len() % 2 == 0 {
        decode_to_slice(&header.blue_work, &mut hash[..blue_work_len]).unwrap();
    } else {
        let mut blue_work = String::with_capacity(header.blue_work.len() + 1);
        blue_work.push('0');
        blue_work.push_str(&header.blue_work);
        decode_to_slice(&blue_work, &mut hash[..blue_work_len]).unwrap();
    }

    hasher.update((blue_work_len as u64).to_le_bytes()).update(&hash[..blue_work_len]);

    decode_to_slice(&header.pruning_point, &mut hash).unwrap();
    hasher.update(hash);

    // H15 block task (keryx-node v1.6.5): at/after the block-task gate, BOTH the pre-PoW hash and the
    // block hash commit the window's task_root (32 bytes; zeros when the header's field is empty).
    // Mirrors the node's header hashing — the ONLY field added to the pre-PoW hash, so pre-gate
    // hashes stay byte-identical. The pool recomputes this from the task_root the miner submits, so
    // the two MUST agree exactly or every post-gate share is rejected.
    if header.daa_score >= pom::block_task_activation_daa() {
        let mut root = [0u8; 32];
        if !header.task_root.is_empty() {
            decode_to_slice(&header.task_root, &mut root).unwrap();
        }
        hasher.update(root);
    }

    // H3 (keryx-node v1.3.1): at/after pom_level_activation the *block* hash commits the winning
    // walk's pom_final_state (appended LE, last field) — mirrors the node's
    // consensus/core/src/hashing/header.rs `hash_internal` (Some(..) only for the full hash).
    // NEVER for the pre-PoW form (`for_pre_pow`): the PoM walk seed derives from the pre-PoW hash
    // and the walk PRODUCES final_state, so including it there would be circular AND would change
    // the seed the node/pool computed — keeping this pre-PoW-exclusive is what leaves the stratum
    // (PartialBlock) path and every pre-H3 hash byte-identical.
    if !for_pre_pow && header.daa_score >= pom::level_activation_daa() {
        hasher.update(header.pom_final_state.to_le_bytes());
    }

    // H6 (keryx-node PoM v3): at/after the H6 gate the *block* hash additionally commits the
    // node-filled service-state seal (32 bytes) followed by the proven PoM tier (1 byte), in that
    // order, appended after pom_final_state. Mirrors the node's header hash_internal. NEVER for the
    // pre-PoW form (same rationale as pom_final_state: the walk seed derives from the pre-PoW hash).
    // The seal is empty on the wire below the gate and whenever the node hasn't sealed it — hash a
    // 32-byte zero block then, exactly as the node does.
    if !for_pre_pow && header.daa_score >= pom::pom_v3_activation_daa() {
        let mut seal = [0u8; 32];
        if !header.service_state_hash.is_empty() {
            decode_to_slice(&header.service_state_hash, &mut seal).unwrap();
        }
        hasher.update(seal);
        hasher.update([header.pom_tier as u8]);
    }
}

#[allow(dead_code)] // False Positive: https://github.com/rust-lang/rust/issues/88900
#[derive(Debug)]
enum FromHexError {
    OddLength,
    InvalidStringLength,
    InvalidHexCharacter { c: char, index: usize },
}

#[inline(always)]
fn decode_to_slice<T: AsRef<[u8]>>(data: T, out: &mut [u8]) -> Result<(), FromHexError> {
    let data = data.as_ref();
    if data.len() % 2 != 0 {
        return Err(FromHexError::OddLength);
    }
    if data.len() / 2 != out.len() {
        return Err(FromHexError::InvalidStringLength);
    }

    for (i, byte) in out.iter_mut().enumerate() {
        *byte = val(data[2 * i], 2 * i)? << 4 | val(data[2 * i + 1], 2 * i + 1)?;
    }

    #[inline(always)]
    fn val(c: u8, idx: usize) -> Result<u8, FromHexError> {
        match c {
            b'A'..=b'F' => Ok(c - b'A' + 10),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'0'..=b'9' => Ok(c - b'0'),
            _ => Err(FromHexError::InvalidHexCharacter { c: c as char, index: idx }),
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::pow::hasher::{Hasher, HeaderHasher};
    use crate::pow::{serialize_header, BlockSeed, State};
    use crate::proto::{RpcBlock, RpcBlockHeader, RpcBlockLevelParents};
    use crate::target::Uint256;
    use crate::Hash;
    use keryx_miner::pom;

    struct Buf(Vec<u8>);
    impl Hasher for Buf {
        fn update<A: AsRef<[u8]>>(&mut self, data: A) -> &mut Self {
            self.0.extend(data.as_ref());
            self
        }
    }

    #[test]
    fn pom_share_stamps_exact_little_endian_pow_value() {
        let seed = BlockSeed::PartialBlock {
            id: "job".to_string(),
            header_hash: [1, 2, 3, 4],
            timestamp: 123,
            daa_score: 0,
            nonce: 0,
            target: Uint256([u64::MAX; 4]),
            nonce_mask: u64::MAX,
            nonce_fixed: 0,
            pow_value: None,
            network_target: Some(Uint256([u64::MAX; 4])),
            pom_proof: Vec::new(),
            device_id: None,
            header: None,
            task_root: None,
        };
        let state = State::new(0, seed).expect("partial test job must be valid");
        let expected = Uint256([
            0x0123_4567_89ab_cdef,
            0xfedc_ba98_7654_3210,
            0x8877_6655_4433_2211,
            0x1020_3040_5060_7080,
        ]);
        let stamped = state
            .assemble_pom_block(77, 88, 1, expected.to_le_bytes(), vec![9, 8, 7])
            .expect("PoM share must be assembled");

        match stamped {
            BlockSeed::PartialBlock { nonce, pow_value, pom_proof, .. } => {
                assert_eq!(nonce, 77);
                assert_eq!(pow_value, Some(expected));
                assert_eq!(pom_proof, vec![9, 8, 7]);
            }
            BlockSeed::FullBlock(_) => panic!("expected a partial pool share"),
        }
    }

    /// Node-shared digest vector for the H15 header layout (upstream v0.5.8 `block_task_header_vector`):
    /// pre-PoW (task_root appended) and full block hash (final_state/service_state/tier/task_root).
    #[test]
    fn block_task_header_vector() {
        let h = RpcBlockHeader {
            version: 1,
            parents: vec![RpcBlockLevelParents { parent_hashes: vec!["11".repeat(32)] }],
            hash_merkle_root: "22".repeat(32),
            accepted_id_merkle_root: "23".repeat(32),
            utxo_commitment: "24".repeat(32),
            timestamp: 1_700_000_000_000,
            bits: 0x1e7f_ffff,
            nonce: 0x0102_0304_0506_0708,
            daa_score: u64::MAX,
            blue_work: "0123456789abcdef".into(),
            blue_score: 98_765,
            pruning_point: "33".repeat(32),
            task_root: "44".repeat(32),
            pom_final_state: 0xdead_beef,
            service_state_hash: "55".repeat(32),
            pom_tier: 3,
            ..Default::default()
        };
        let digest = |pre: bool| {
            let mut hasher = HeaderHasher::new();
            serialize_header(&mut hasher, &h, pre);
            hex::encode(hasher.finalize().to_le_bytes())
        };
        assert_eq!(digest(true), "c850d9d429ed501ce0016297999282297079f3d70c317b9b3aaf933a7868211f");
        assert_eq!(digest(false), "346345442413f856f84442a2866100362d52f7e8426d1e19c9af5c8bae988e3a");
    }

    /// A v4 pool job hashes its header like the solo template, before and after its task root.
    #[test]
    fn pool_v4_job_hashes_like_solo() {
        let h = RpcBlockHeader {
            version: 1,
            parents: vec![RpcBlockLevelParents { parent_hashes: vec!["11".repeat(32)] }],
            hash_merkle_root: "22".repeat(32),
            accepted_id_merkle_root: "23".repeat(32),
            utxo_commitment: "24".repeat(32),
            timestamp: 1_700_000_000_000,
            bits: 0x1e7f_ffff,
            daa_score: u64::MAX,
            blue_work: "0123456789abcdef".into(),
            pruning_point: "33".repeat(32),
            ..Default::default()
        };
        let partial = |header: RpcBlockHeader, task_root: Option<[u8; 32]>| BlockSeed::PartialBlock {
            id: "1".into(),
            header_hash: [0; 4],
            timestamp: header.timestamp as u64,
            daa_score: header.daa_score,
            nonce: 0,
            target: crate::target::u256_from_compact_target(header.bits),
            nonce_mask: u64::MAX,
            nonce_fixed: 0,
            pow_value: None,
            network_target: None,
            pom_proof: Vec::new(),
            device_id: None,
            header: Some(Box::new(header)),
            task_root,
        };
        let solo = State::new(0, BlockSeed::FullBlock(Box::new(RpcBlock { header: Some(h.clone()), ..Default::default() }))).unwrap();
        let pool = State::new(0, partial(h.clone(), None)).unwrap();
        assert_eq!(solo.pow_hash_header, pool.pow_hash_header, "a v4 job must seed the walk like the solo template");
        let root = [0x44u8; 32];
        let mut with_root = h.clone();
        with_root.task_root = hex::encode(root);
        let solo_root = State::new(0, BlockSeed::FullBlock(Box::new(RpcBlock { header: Some(with_root), ..Default::default() }))).unwrap();
        let committed = pool.with_task_root(&root).unwrap();
        assert_eq!(solo_root.pow_hash_header, committed.pow_hash_header, "with_task_root must hash like a template carrying the root");
        assert_ne!(pool.pow_hash_header, committed.pow_hash_header, "the task root must change the pre-PoW");
    }

    #[test]
    fn test_serialize_header() {
        let header = RpcBlockHeader {
            version: 24565,
            task_root: String::new(),
            parents: vec![
                RpcBlockLevelParents {
                    parent_hashes: vec![
                        "62a5eee82abdf44a2d0b75fb180daf48a79ee0b10d394651850fd4a178892ee2".into(),
                        "85ece1511455780875d64ee2d3d0d0de6bf8f9b44ce85ff044c6b1f83b8e883b".into(),
                        "bf857aab99c5b252c7429c32f3a8aeb79ef856f659c18f0dcecc77c75e7a81bf".into(),
                        "de275f67cfe242cf3cc354f3ede2d6becc4ea3ae5e88526a9f4a578bcb9ef2d4".into(),
                        "a65314768d6d299761ea9e4f5aa6aec3fc78c6aae081ac8120c720efcd6cea84".into(),
                        "b6925e607be063716f96ddcdd01d75045c3f000f8a796bce6c512c3801aacaee".into(),
                    ],
                },
                RpcBlockLevelParents {
                    parent_hashes: vec![
                        "dfad5b50ece0b8b7c1965d9181251b7c9c9ca5205afc16a236a2efcdd2d12d2a".into(),
                        "79d074a8280ae9439eb0d6aeca0823ae02d67d866ac2c4fe4a725053da119b9d".into(),
                        "4f515140a2d7239c40b45ac3950d941fc4fe1c0cb96ad322d62282295fbfe11e".into(),
                        "26a433076db5c1444c3a34d32a5c4a7ffbe8d181f7ed3b8cfe904f93f8f06d29".into(),
                        "bcd9ed847b182e046410f44bc4b0f3f03a0d06820a30f257f8114130678ac045".into(),
                        "86c1e3c9342c8b8055c466d886441d259906d69acd894b968ae9f0eb9d965ce6".into(),
                        "a4693c4ebe881501b7d9846b66eb02b57e5cda7b6cba6891d616bd686c37b834".into(),
                    ],
                },
                RpcBlockLevelParents {
                    parent_hashes: vec![
                        "613ac8ba52734ae4e3f1217acd5f83270814301867b5d06711b238001c7957b2".into(),
                        "7719ce3f3188dfe57deebf6f82595a10f7bb562ca04d5c3d27942958c6db3262".into(),
                        "670649f3bc97d9a2316735ede682a5dfe6f1a011fbc98ad0fbe790003c01e8e9".into(),
                        "967703af665e9f72407f4b03d4fdb474aafe8a0d3e0515dd4650cf51172b8124".into(),
                        "8bcb7f969e400b6c5b127768b1c412fae98cf57631cf37033b4b4aba7d7ed319".into(),
                        "ba147249c908ac70d1c406dade0e828eb6ba0dcaa88285543e10213c643fc860".into(),
                        "3b5860236670babcad0bd7f4c4190e323623a868d1eae1769f40a26631431b3b".into(),
                        "d5215605d2086fead499ac63a4653d12283d56019c3795a98a126d09cfcbe36c".into(),
                        "dcc93788a5409f8b6e42c2dd83aa46611852ad0b5028775c771690b6854e05b3".into(),
                    ],
                },
                RpcBlockLevelParents {
                    parent_hashes: vec![
                        "77241e302c6da8665c42341dda4adaea595ab1895f9652489dd2ceb49c247430".into(),
                        "3cbb44c2b94303db662c9c66b8782905190f1e1635b63e34878d3f246fadfce3".into(),
                        "44e74ef813090f8030bcd525ac10653ff182e00120f7e1f796fa0fc16ba7bb90".into(),
                        "be2a33e87c3d60ab628471a420834383661801bb0bfd8e6c140071db1eb2f7a1".into(),
                        "8194f1a045a94c078835c75dff2f3e836180baad9e955da840dc74c4dc2498f8".into(),
                        "c201aec254a0e36476b2eeb124fdc6afc1b7d809c5e08b5e0e845aaf9b6c3957".into(),
                        "e95ab4aa8e107cdb873f2dac527f16c4d5ac8760768a715e4669cb840c25317f".into(),
                        "9a368774e506341afb46503e28e92e51bd7f7d4b53b9023d56f9b9ec991ac2a9".into(),
                        "d9bc45ff64bb2bf14d4051a7604b28bad44d98bfe30e54ebc07fa45f62aabe39".into(),
                    ],
                },
                RpcBlockLevelParents {
                    parent_hashes: vec![
                        "5cc98b2e3f6deb2990187058e4bfd2d1640653fc38a30b0f83231a965b413b0f".into(),
                        "26927e0d032e830b732bdeb3094cb1a5fa6dec9f06375ea25fe57c2853ea0932".into(),
                        "0ac8803976eacaa095c02f869fd7dc31072475940c3751d56283c49e2fefd41d".into(),
                        "f676bdcb5855a0470efd2dab7a72cc5e5f39ff7eea0f433a9fe7b6a675bc2ac5".into(),
                        "0cd218c009e21f910f9ddb09a0d059c4cd7d2ca65a2349df7a867dbedd81e9d4".into(),
                        "891619c83c42895ce1b671cb7a4bcaed9130ab1dd4cc2d8147a1595056b55f92".into(),
                        "a355db765adc8d3df88eb93d527f7f7ec869a75703ba86d4b36110e9a044593c".into(),
                        "966815d153665387dc38e507e7458df3e6b0f04035ef9419883e03c08e2d753b".into(),
                        "08c9090aabf175fdb63e8cf9a5f0783704c741c195157626401d949eaa6dbd04".into(),
                    ],
                },
                RpcBlockLevelParents {
                    parent_hashes: vec![
                        "d7bf5e9c18cc79dda4e12efe564ecb8a4019e1c41f2d8217c0c3a43712ae226f".into(),
                        "ce776631ae19b326a411a284741be01fb4f3aefc5def968eb6cceb8604864b4b".into(),
                        "9ad373cbac10ea7e665b294a8a790691aa5246e6ff8fd0b7fb9b9a6a958ebf28".into(),
                    ],
                },
                RpcBlockLevelParents {
                    parent_hashes: vec![
                        "ec5e8fc0bc0c637004cee262cef12e7cf6d9cd7772513dbd466176a07ab7c4f4".into(),
                        "65fe09747779c31495e689b65f557b0a4af6535880b82553d126ff7213542905".into(),
                        "5a64749599333e9655b43aa36728bb63bd286427441baa9f305d5c25e05229bb".into(),
                        "332f7e8375b7c45e1ea0461d333c3c725f7467b441b7d0f5e80242b7a4a18eda".into(),
                    ],
                },
                RpcBlockLevelParents {
                    parent_hashes: vec!["e80d7d9a0a4634f07bea5c5a00212fbc591bddfebb94334f4a2d928673d262ad".into()],
                },
                RpcBlockLevelParents {
                    parent_hashes: vec![
                        "abaa82988c683f4742c12099b732bd03639c1979752d837518243b74d6730124".into(),
                        "5efe5661eaa0428917f55a58cc33db284d1f2caa05f1fd7b6602980f06d10723".into(),
                        "0bf310b48cf62942017dd6680eb3ab13310eca1581afb3c5b619e5ce0682d0df".into(),
                        "c1fade3928179a9dc28cd170b5b5544e7f9b63b83da374afa28e1478dc5c2997".into(),
                    ],
                },
            ],
            hash_merkle_root: "a98347ec1e71514eb26822162dc7c3992fd41f0b2ccc26e55e7bd8f3fa37215f".into(),
            accepted_id_merkle_root: "774b5216b5b872b6c2388dd950160e3ffa3bf0623c438655bb5c8c768ab33ae2".into(),
            utxo_commitment: "ee39218674008665e20a3acdf84abef35cabcc489158c0853fd5bfa954226139".into(),
            timestamp: -1426594953012613626,
            bits: 684408190,
            nonce: 8230160685758639177,
            daa_score: 15448880227546599629,
            blue_work: "ce5639b8ed46571e20eeaa7a62a078f8c55aef6edd6a35ed37a3d6cf98736abd".into(),
            pruning_point: "fc44c4f57cf8f7a2ba410a70d0ad49060355b9deb97012345603d9d0d1dcb0de".into(),
            blue_score: 29372123613087746,
            pom_final_state: 0,
            service_state_hash: String::new(),
            pom_tier: 0,
        };
        let expected_res = [
            245, 95, 9, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 98, 165, 238, 232, 42, 189, 244, 74, 45, 11, 117,
            251, 24, 13, 175, 72, 167, 158, 224, 177, 13, 57, 70, 81, 133, 15, 212, 161, 120, 137, 46, 226, 133, 236,
            225, 81, 20, 85, 120, 8, 117, 214, 78, 226, 211, 208, 208, 222, 107, 248, 249, 180, 76, 232, 95, 240, 68,
            198, 177, 248, 59, 142, 136, 59, 191, 133, 122, 171, 153, 197, 178, 82, 199, 66, 156, 50, 243, 168, 174,
            183, 158, 248, 86, 246, 89, 193, 143, 13, 206, 204, 119, 199, 94, 122, 129, 191, 222, 39, 95, 103, 207,
            226, 66, 207, 60, 195, 84, 243, 237, 226, 214, 190, 204, 78, 163, 174, 94, 136, 82, 106, 159, 74, 87, 139,
            203, 158, 242, 212, 166, 83, 20, 118, 141, 109, 41, 151, 97, 234, 158, 79, 90, 166, 174, 195, 252, 120,
            198, 170, 224, 129, 172, 129, 32, 199, 32, 239, 205, 108, 234, 132, 182, 146, 94, 96, 123, 224, 99, 113,
            111, 150, 221, 205, 208, 29, 117, 4, 92, 63, 0, 15, 138, 121, 107, 206, 108, 81, 44, 56, 1, 170, 202, 238,
            7, 0, 0, 0, 0, 0, 0, 0, 223, 173, 91, 80, 236, 224, 184, 183, 193, 150, 93, 145, 129, 37, 27, 124, 156,
            156, 165, 32, 90, 252, 22, 162, 54, 162, 239, 205, 210, 209, 45, 42, 121, 208, 116, 168, 40, 10, 233, 67,
            158, 176, 214, 174, 202, 8, 35, 174, 2, 214, 125, 134, 106, 194, 196, 254, 74, 114, 80, 83, 218, 17, 155,
            157, 79, 81, 81, 64, 162, 215, 35, 156, 64, 180, 90, 195, 149, 13, 148, 31, 196, 254, 28, 12, 185, 106,
            211, 34, 214, 34, 130, 41, 95, 191, 225, 30, 38, 164, 51, 7, 109, 181, 193, 68, 76, 58, 52, 211, 42, 92,
            74, 127, 251, 232, 209, 129, 247, 237, 59, 140, 254, 144, 79, 147, 248, 240, 109, 41, 188, 217, 237, 132,
            123, 24, 46, 4, 100, 16, 244, 75, 196, 176, 243, 240, 58, 13, 6, 130, 10, 48, 242, 87, 248, 17, 65, 48,
            103, 138, 192, 69, 134, 193, 227, 201, 52, 44, 139, 128, 85, 196, 102, 216, 134, 68, 29, 37, 153, 6, 214,
            154, 205, 137, 75, 150, 138, 233, 240, 235, 157, 150, 92, 230, 164, 105, 60, 78, 190, 136, 21, 1, 183, 217,
            132, 107, 102, 235, 2, 181, 126, 92, 218, 123, 108, 186, 104, 145, 214, 22, 189, 104, 108, 55, 184, 52, 9,
            0, 0, 0, 0, 0, 0, 0, 97, 58, 200, 186, 82, 115, 74, 228, 227, 241, 33, 122, 205, 95, 131, 39, 8, 20, 48,
            24, 103, 181, 208, 103, 17, 178, 56, 0, 28, 121, 87, 178, 119, 25, 206, 63, 49, 136, 223, 229, 125, 238,
            191, 111, 130, 89, 90, 16, 247, 187, 86, 44, 160, 77, 92, 61, 39, 148, 41, 88, 198, 219, 50, 98, 103, 6,
            73, 243, 188, 151, 217, 162, 49, 103, 53, 237, 230, 130, 165, 223, 230, 241, 160, 17, 251, 201, 138, 208,
            251, 231, 144, 0, 60, 1, 232, 233, 150, 119, 3, 175, 102, 94, 159, 114, 64, 127, 75, 3, 212, 253, 180, 116,
            170, 254, 138, 13, 62, 5, 21, 221, 70, 80, 207, 81, 23, 43, 129, 36, 139, 203, 127, 150, 158, 64, 11, 108,
            91, 18, 119, 104, 177, 196, 18, 250, 233, 140, 245, 118, 49, 207, 55, 3, 59, 75, 74, 186, 125, 126, 211,
            25, 186, 20, 114, 73, 201, 8, 172, 112, 209, 196, 6, 218, 222, 14, 130, 142, 182, 186, 13, 202, 168, 130,
            133, 84, 62, 16, 33, 60, 100, 63, 200, 96, 59, 88, 96, 35, 102, 112, 186, 188, 173, 11, 215, 244, 196, 25,
            14, 50, 54, 35, 168, 104, 209, 234, 225, 118, 159, 64, 162, 102, 49, 67, 27, 59, 213, 33, 86, 5, 210, 8,
            111, 234, 212, 153, 172, 99, 164, 101, 61, 18, 40, 61, 86, 1, 156, 55, 149, 169, 138, 18, 109, 9, 207, 203,
            227, 108, 220, 201, 55, 136, 165, 64, 159, 139, 110, 66, 194, 221, 131, 170, 70, 97, 24, 82, 173, 11, 80,
            40, 119, 92, 119, 22, 144, 182, 133, 78, 5, 179, 9, 0, 0, 0, 0, 0, 0, 0, 119, 36, 30, 48, 44, 109, 168,
            102, 92, 66, 52, 29, 218, 74, 218, 234, 89, 90, 177, 137, 95, 150, 82, 72, 157, 210, 206, 180, 156, 36,
            116, 48, 60, 187, 68, 194, 185, 67, 3, 219, 102, 44, 156, 102, 184, 120, 41, 5, 25, 15, 30, 22, 53, 182,
            62, 52, 135, 141, 63, 36, 111, 173, 252, 227, 68, 231, 78, 248, 19, 9, 15, 128, 48, 188, 213, 37, 172, 16,
            101, 63, 241, 130, 224, 1, 32, 247, 225, 247, 150, 250, 15, 193, 107, 167, 187, 144, 190, 42, 51, 232, 124,
            61, 96, 171, 98, 132, 113, 164, 32, 131, 67, 131, 102, 24, 1, 187, 11, 253, 142, 108, 20, 0, 113, 219, 30,
            178, 247, 161, 129, 148, 241, 160, 69, 169, 76, 7, 136, 53, 199, 93, 255, 47, 62, 131, 97, 128, 186, 173,
            158, 149, 93, 168, 64, 220, 116, 196, 220, 36, 152, 248, 194, 1, 174, 194, 84, 160, 227, 100, 118, 178,
            238, 177, 36, 253, 198, 175, 193, 183, 216, 9, 197, 224, 139, 94, 14, 132, 90, 175, 155, 108, 57, 87, 233,
            90, 180, 170, 142, 16, 124, 219, 135, 63, 45, 172, 82, 127, 22, 196, 213, 172, 135, 96, 118, 138, 113, 94,
            70, 105, 203, 132, 12, 37, 49, 127, 154, 54, 135, 116, 229, 6, 52, 26, 251, 70, 80, 62, 40, 233, 46, 81,
            189, 127, 125, 75, 83, 185, 2, 61, 86, 249, 185, 236, 153, 26, 194, 169, 217, 188, 69, 255, 100, 187, 43,
            241, 77, 64, 81, 167, 96, 75, 40, 186, 212, 77, 152, 191, 227, 14, 84, 235, 192, 127, 164, 95, 98, 170,
            190, 57, 9, 0, 0, 0, 0, 0, 0, 0, 92, 201, 139, 46, 63, 109, 235, 41, 144, 24, 112, 88, 228, 191, 210, 209,
            100, 6, 83, 252, 56, 163, 11, 15, 131, 35, 26, 150, 91, 65, 59, 15, 38, 146, 126, 13, 3, 46, 131, 11, 115,
            43, 222, 179, 9, 76, 177, 165, 250, 109, 236, 159, 6, 55, 94, 162, 95, 229, 124, 40, 83, 234, 9, 50, 10,
            200, 128, 57, 118, 234, 202, 160, 149, 192, 47, 134, 159, 215, 220, 49, 7, 36, 117, 148, 12, 55, 81, 213,
            98, 131, 196, 158, 47, 239, 212, 29, 246, 118, 189, 203, 88, 85, 160, 71, 14, 253, 45, 171, 122, 114, 204,
            94, 95, 57, 255, 126, 234, 15, 67, 58, 159, 231, 182, 166, 117, 188, 42, 197, 12, 210, 24, 192, 9, 226, 31,
            145, 15, 157, 219, 9, 160, 208, 89, 196, 205, 125, 44, 166, 90, 35, 73, 223, 122, 134, 125, 190, 221, 129,
            233, 212, 137, 22, 25, 200, 60, 66, 137, 92, 225, 182, 113, 203, 122, 75, 202, 237, 145, 48, 171, 29, 212,
            204, 45, 129, 71, 161, 89, 80, 86, 181, 95, 146, 163, 85, 219, 118, 90, 220, 141, 61, 248, 142, 185, 61,
            82, 127, 127, 126, 200, 105, 167, 87, 3, 186, 134, 212, 179, 97, 16, 233, 160, 68, 89, 60, 150, 104, 21,
            209, 83, 102, 83, 135, 220, 56, 229, 7, 231, 69, 141, 243, 230, 176, 240, 64, 53, 239, 148, 25, 136, 62, 3,
            192, 142, 45, 117, 59, 8, 201, 9, 10, 171, 241, 117, 253, 182, 62, 140, 249, 165, 240, 120, 55, 4, 199, 65,
            193, 149, 21, 118, 38, 64, 29, 148, 158, 170, 109, 189, 4, 3, 0, 0, 0, 0, 0, 0, 0, 215, 191, 94, 156, 24,
            204, 121, 221, 164, 225, 46, 254, 86, 78, 203, 138, 64, 25, 225, 196, 31, 45, 130, 23, 192, 195, 164, 55,
            18, 174, 34, 111, 206, 119, 102, 49, 174, 25, 179, 38, 164, 17, 162, 132, 116, 27, 224, 31, 180, 243, 174,
            252, 93, 239, 150, 142, 182, 204, 235, 134, 4, 134, 75, 75, 154, 211, 115, 203, 172, 16, 234, 126, 102, 91,
            41, 74, 138, 121, 6, 145, 170, 82, 70, 230, 255, 143, 208, 183, 251, 155, 154, 106, 149, 142, 191, 40, 4,
            0, 0, 0, 0, 0, 0, 0, 236, 94, 143, 192, 188, 12, 99, 112, 4, 206, 226, 98, 206, 241, 46, 124, 246, 217,
            205, 119, 114, 81, 61, 189, 70, 97, 118, 160, 122, 183, 196, 244, 101, 254, 9, 116, 119, 121, 195, 20, 149,
            230, 137, 182, 95, 85, 123, 10, 74, 246, 83, 88, 128, 184, 37, 83, 209, 38, 255, 114, 19, 84, 41, 5, 90,
            100, 116, 149, 153, 51, 62, 150, 85, 180, 58, 163, 103, 40, 187, 99, 189, 40, 100, 39, 68, 27, 170, 159,
            48, 93, 92, 37, 224, 82, 41, 187, 51, 47, 126, 131, 117, 183, 196, 94, 30, 160, 70, 29, 51, 60, 60, 114,
            95, 116, 103, 180, 65, 183, 208, 245, 232, 2, 66, 183, 164, 161, 142, 218, 1, 0, 0, 0, 0, 0, 0, 0, 232, 13,
            125, 154, 10, 70, 52, 240, 123, 234, 92, 90, 0, 33, 47, 188, 89, 27, 221, 254, 187, 148, 51, 79, 74, 45,
            146, 134, 115, 210, 98, 173, 4, 0, 0, 0, 0, 0, 0, 0, 171, 170, 130, 152, 140, 104, 63, 71, 66, 193, 32,
            153, 183, 50, 189, 3, 99, 156, 25, 121, 117, 45, 131, 117, 24, 36, 59, 116, 214, 115, 1, 36, 94, 254, 86,
            97, 234, 160, 66, 137, 23, 245, 90, 88, 204, 51, 219, 40, 77, 31, 44, 170, 5, 241, 253, 123, 102, 2, 152,
            15, 6, 209, 7, 35, 11, 243, 16, 180, 140, 246, 41, 66, 1, 125, 214, 104, 14, 179, 171, 19, 49, 14, 202, 21,
            129, 175, 179, 197, 182, 25, 229, 206, 6, 130, 208, 223, 193, 250, 222, 57, 40, 23, 154, 157, 194, 140,
            209, 112, 181, 181, 84, 78, 127, 155, 99, 184, 61, 163, 116, 175, 162, 142, 20, 120, 220, 92, 41, 151, 169,
            131, 71, 236, 30, 113, 81, 78, 178, 104, 34, 22, 45, 199, 195, 153, 47, 212, 31, 11, 44, 204, 38, 229, 94,
            123, 216, 243, 250, 55, 33, 95, 119, 75, 82, 22, 181, 184, 114, 182, 194, 56, 141, 217, 80, 22, 14, 63,
            250, 59, 240, 98, 60, 67, 134, 85, 187, 92, 140, 118, 138, 179, 58, 226, 238, 57, 33, 134, 116, 0, 134,
            101, 226, 10, 58, 205, 248, 74, 190, 243, 92, 171, 204, 72, 145, 88, 192, 133, 63, 213, 191, 169, 84, 34,
            97, 57, 0, 0, 0, 0, 0, 0, 0, 0, 126, 61, 203, 40, 0, 0, 0, 0, 0, 0, 0, 0, 205, 144, 120, 28, 183, 114, 101,
            214, 2, 200, 65, 114, 202, 89, 104, 0, 32, 0, 0, 0, 0, 0, 0, 0, 206, 86, 57, 184, 237, 70, 87, 30, 32, 238,
            170, 122, 98, 160, 120, 248, 197, 90, 239, 110, 221, 106, 53, 237, 55, 163, 214, 207, 152, 115, 106, 189,
            252, 68, 196, 245, 124, 248, 247, 162, 186, 65, 10, 112, 208, 173, 73, 6, 3, 85, 185, 222, 185, 112, 18,
            52, 86, 3, 217, 208, 209, 220, 176, 222,
        ];
        let mut buf = Buf(Vec::with_capacity(1951));
        serialize_header(&mut buf, &header, true);
        assert_eq!(&expected_res[..], &buf.0);

        let expected_hash = Hash::from_le_bytes([
            85, 146, 211, 217, 138, 239, 47, 85, 152, 59, 58, 16, 4, 149, 129, 179, 172, 226, 174, 233, 160, 96, 202,
            54, 6, 225, 64, 142, 106, 0, 110, 137,
        ]);
        let mut hasher = HeaderHasher::new();
        hasher.write(buf.0);
        assert_eq!(hasher.finalize(), expected_hash);
    }

    #[test]
    fn h15_header_never_commits_task_root() {
        // keryx-node v1.6.6 retired the block task: a post-H15 header hashes WITHOUT task_root,
        // whatever the field holds (the node zeroes it). Both the pre-PoW and the block hash.
        std::env::set_var("KERYX_BLOCK_TASK_ACTIVATION_DAA", "0"); // the old override must be ignored
        assert_eq!(pom::block_task_activation_daa(), u64::MAX);
        for daa in [pom::POM_V5_ACTIVATION_DAA - 1, pom::POM_V5_ACTIVATION_DAA, pom::POM_V5_ACTIVATION_DAA + 1_000_000] {
            assert!(!pom::is_block_task_era(daa));
            assert!(!keryx_miner::block_task::active(daa));
            let plain = minimal_header(daa, 7);
            let mut rooted = plain.clone();
            rooted.task_root = "44".repeat(32);
            for pre_pow in [true, false] {
                let mut a = Buf(Vec::new());
                let mut b = Buf(Vec::new());
                serialize_header(&mut a, &plain, pre_pow);
                serialize_header(&mut b, &rooted, pre_pow);
                assert_eq!(a.0, b.0, "daa {daa} pre_pow {pre_pow}: task_root must not be hashed");
            }
        }
        std::env::remove_var("KERYX_BLOCK_TASK_ACTIVATION_DAA");
    }

    fn minimal_header(daa_score: u64, pom_final_state: u64) -> RpcBlockHeader {
        RpcBlockHeader {
            version: 1,
            task_root: String::new(),
            parents: vec![RpcBlockLevelParents {
                parent_hashes: vec!["62a5eee82abdf44a2d0b75fb180daf48a79ee0b10d394651850fd4a178892ee2".into()],
            }],
            hash_merkle_root: "a98347ec1e71514eb26822162dc7c3992fd41f0b2ccc26e55e7bd8f3fa37215f".into(),
            accepted_id_merkle_root: "774b5216b5b872b6c2388dd950160e3ffa3bf0623c438655bb5c8c768ab33ae2".into(),
            utxo_commitment: "ee39218674008665e20a3acdf84abef35cabcc489158c0853fd5bfa954226139".into(),
            timestamp: 1_700_000_000_000,
            bits: 684408190,
            nonce: 42,
            daa_score,
            blue_work: "ce5639b8ed46571e20eeaa7a62a078f8c55aef6edd6a35ed37a3d6cf98736abd".into(),
            pruning_point: "fc44c4f57cf8f7a2ba410a70d0ad49060355b9deb97012345603d9d0d1dcb0de".into(),
            blue_score: 12345,
            pom_final_state,
            service_state_hash: String::new(),
            pom_tier: 0,
        }
    }

    fn ser(header: &RpcBlockHeader, for_pre_pow: bool) -> Vec<u8> {
        let mut buf = Buf(Vec::new());
        serialize_header(&mut buf, header, for_pre_pow);
        buf.0
    }

    /// H15 debugging oracle: dump the EXACT pre-PoW byte stream + hash this miner derives for a
    /// real v4 pool header (prost hex in `H15_HDR_HEX`) with `task_root` = `H15_ROOT` (hex), so it
    /// can be diffed byte-for-byte against the node's `hash_internal` for the same input. Set
    /// `KERYX_BLOCK_TASK_ACTIVATION_DAA` to the pool's gate (3500 on the testnet) before running.
    /// Run: cargo test --features pom-cuda --bin keryx-miner-supr prepow_dump -- --ignored --nocapture
    #[test]
    #[ignore]
    fn prepow_dump_for_real_v4_header() {
        let hdr_hex = std::env::var("H15_HDR_HEX").expect("H15_HDR_HEX (prost RpcBlockHeader hex)");
        let root_hex = std::env::var("H15_ROOT").expect("H15_ROOT (task_root hex)");
        let bytes = hex::decode(hdr_hex.trim()).expect("hdr hex");
        let mut header = <RpcBlockHeader as prost::Message>::decode(bytes.as_slice()).expect("prost decode");
        header.task_root = root_hex.trim().to_string();
        println!("gate block_task_activation_daa = {}", pom::block_task_activation_daa());
        println!(
            "header: version={} levels={} level_counts={:?} ts={} bits={} nonce={} daa={} blue_score={} blue_work={:?} task_root={}",
            header.version,
            header.parents.len(),
            header.parents.iter().map(|p| p.parent_hashes.len()).collect::<Vec<_>>(),
            header.timestamp,
            header.bits,
            header.nonce,
            header.daa_score,
            header.blue_score,
            header.blue_work,
            header.task_root
        );
        let stream = ser(&header, true);
        println!("SUPR_PREPOW_STREAM_LEN {}", stream.len());
        println!("SUPR_PREPOW_STREAM {}", hex::encode(&stream));
        let mut hh = HeaderHasher::new();
        serialize_header(&mut hh, &header, true);
        println!("SUPR_PREPOW_HASH {}", hex::encode(hh.finalize().to_le_bytes()));
    }
}
