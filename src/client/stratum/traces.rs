//! Traces of pool-dispatched H15 answers (0.15.3), kept so the pool can have them opened when the
//! node audits the response it submitted (`mining.ai_opening`). Keyed by the request hash the pool
//! sent: the pool's response txid is not known to the miner until the pool asks for an opening.
//! In memory plus an on-disk copy (`keryx-pool-traces.traces/`, or `$KERYX_POOL_TRACE_DIR`) so a
//! restarted miner can still open; dropped after `KEEP` (the node's audit span is ~7.5 h).

use keryx_miner::trace::ResponseTrace;
use keryx_miner::trace_store::{StoredTraceOwned, TraceStore};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How long a pool trace is kept: the node's 270,000-DAA audit span (~7.5 h) plus slack.
const KEEP: Duration = Duration::from_secs(9 * 3600);

#[derive(Clone)]
pub(super) struct Kept {
    pub model_id: [u8; 32],
    pub tier: u8,
    pub request_hash: [u8; 32],
    pub gpu: Option<usize>,
    pub trace: Arc<ResponseTrace>,
    /// Unix seconds of the answer.
    pub at: u64,
    /// Chain DAA when the answer was created (H19: decides the opening rule, as upstream's pool
    /// client does with its `created_daa`); 0 for a trace stored by a version before 0.19.0.
    pub created_daa: u64,
}

/// Prefix of the created-DAA note kept in the store's `anchor_hash` field, which the pool store
/// does not otherwise use (no change of the on-disk format).
const CREATED_DAA_NOTE: &str = "daa:";

fn created_daa_of(note: &Option<String>) -> u64 {
    note.as_deref().and_then(|n| n.strip_prefix(CREATED_DAA_NOTE)).and_then(|n| n.parse().ok()).unwrap_or(0)
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn store() -> &'static TraceStore {
    static S: OnceLock<TraceStore> = OnceLock::new();
    S.get_or_init(|| {
        let base = std::env::var("KERYX_POOL_TRACE_DIR").unwrap_or_else(|_| "keryx-pool-traces".to_string());
        TraceStore::new(&base)
    })
}

fn kept() -> &'static Mutex<HashMap<String, Kept>> {
    static M: OnceLock<Mutex<HashMap<String, Kept>>> = OnceLock::new();
    M.get_or_init(|| {
        let mut m = HashMap::new();
        for t in store().load_all() {
            if t.submitted_daa + KEEP.as_secs() < now() {
                store().remove(&t.response_txid);
                continue;
            }
            m.insert(
                t.response_txid.clone(),
                Kept {
                    model_id: t.model_id,
                    tier: t.tier,
                    request_hash: t.request_hash,
                    gpu: None,
                    created_daa: created_daa_of(&t.anchor_hash),
                    trace: Arc::new(t.trace),
                    at: t.submitted_daa,
                },
            );
        }
        if !m.is_empty() {
            log::info!("Trace: restored {} pool answer trace(s) from {}", m.len(), store().dir().display());
        }
        Mutex::new(m)
    })
}

/// Loads the stored traces (once). Called at connect so that no answer waits for the disk.
pub(super) fn warm() {
    let _ = kept();
}

/// Keeps the trace of a pool-dispatched answer (memory + disk) for later openings.
#[allow(clippy::too_many_arguments)]
pub(super) fn keep(request_hash_hex: &str, request_hash: [u8; 32], model_id: [u8; 32], tier: u8, max_tokens: u32, gpu: usize, trace: Arc<ResponseTrace>, created_daa: u64) {
    let at = now();
    let key = request_hash_hex.to_ascii_lowercase();
    store().save_queued(StoredTraceOwned {
        response_txid: key.clone(),
        model_id,
        tier,
        request_hash,
        max_tokens,
        // Unix seconds in the DAA slot: this store is not driven by the chain.
        submitted_daa: at,
        accepted_hash: None,
        opening: None,
        trace: Arc::clone(&trace),
        attn: None,
        anchor_hash: Some(format!("{CREATED_DAA_NOTE}{created_daa}")),
        gen_secs: None,
    });
    let mut m = kept().lock().unwrap_or_else(|p| p.into_inner());
    m.retain(|k, v| {
        let live = v.at + KEEP.as_secs() >= at;
        if !live {
            store().remove(k);
        }
        live
    });
    m.insert(key, Kept { model_id, tier, request_hash, gpu: Some(gpu), trace, at, created_daa });
}

/// The kept trace of the answer to `request_hash_hex`.
pub(super) fn get(request_hash_hex: &str) -> Option<Kept> {
    kept().lock().unwrap_or_else(|p| p.into_inner()).get(&request_hash_hex.to_ascii_lowercase()).cloned()
}

/// POSTs the `KRXREC01` compact record of a traced answer to the pool's custody endpoint (raw
/// binary body). Retried a few times: a dropped record means the pool cannot have the answer opened
/// once this rig is gone. Blocking — call from `spawn_blocking`.
pub(super) fn upload(url: &str, request_hash_hex: &str, header: &keryx_miner::traced::RecordHeader, trace: &ResponseTrace) -> Result<String, String> {
    let blob = keryx_miner::traced::encode_record(header, trace);
    let target = format!("{}/{}", url.trim_end_matches('/'), request_hash_hex.to_ascii_lowercase());
    // Upstream first-contact ffa6bab: the time allowed grows with the record.
    let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(15)).timeout(super::ai::upload_timeout(blob.len())).build();
    let mut last = String::new();
    for attempt in 1..=4u32 {
        match agent.post(&target).set("Content-Type", "application/octet-stream").send_bytes(&blob) {
            Ok(r) => return Ok(format!("{} B -> HTTP {} {}", blob.len(), r.status(), r.into_string().unwrap_or_default())),
            // 4xx other than 408/429 will not change on retry (e.g. 403: not dispatched by this pool).
            Err(ureq::Error::Status(code, r)) if code < 500 && code != 408 && code != 429 => {
                return Err(format!("HTTP {} {}", code, r.into_string().unwrap_or_default()));
            }
            Err(e) => last = e.to_string(),
        }
        std::thread::sleep(Duration::from_secs(5 * attempt as u64));
    }
    Err(last)
}

/// Option 3 fallback: fetches the `KRXREC01` record of an answer another rig produced and keeps it,
/// if its engine and GPU identity match this rig (a replay only reproduces on the same engine build
/// and the same GPU model). Blocking — call from `spawn_blocking`.
pub(super) fn fetch_foreign(url: &str, request_hash_hex: &str) -> Result<Kept, String> {
    use std::io::Read;
    let r = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout(Duration::from_secs(300))
        .build()
        .get(url)
        .call()
        .map_err(|e| format!("GET {url}: {e}"))?;
    let mut blob = Vec::new();
    r.into_reader().take(512 << 20).read_to_end(&mut blob).map_err(|e| e.to_string())?;
    let (h, trace) = keryx_miner::traced::decode_record(&blob).ok_or("not a valid KRXREC01 record")?;
    if hex::encode(h.request_hash) != request_hash_hex.to_ascii_lowercase() {
        return Err("record is for another request".into());
    }
    if h.engine_abi != keryx_miner::traced::ENGINE_ABI || h.patch_set != keryx_miner::traced::patch_set_hash() {
        return Err(format!("record engine {} / patch set differ from this build's {}", h.engine_abi, keryx_miner::traced::ENGINE_ABI));
    }
    let gpu = keryx_miner::slm::serveable_route_gpus(&h.model_id)
        .into_iter()
        .find(|&g| {
            let identity = keryx_miner::traced::gpu_identity(g);
            if h.gpu_model.is_empty() || identity.0 != h.gpu_model { return false; }
            // Vulkan arithmetic can differ between RADV/AMDVLK and driver releases.
            // CUDA's established replay policy remains unchanged.
            #[cfg(feature = "pom-opencl")]
            { !h.driver_version.is_empty() && identity.2 == h.driver_version }
            #[cfg(not(feature = "pom-opencl"))]
            { true }
        })
        .ok_or_else(|| format!("no card of model '{}' serves this tier here", h.gpu_model))?;
    // A foreign record carries no DAA: the DAA at the fetch stands in for the answer's (it was
    // answered at most one audit span earlier).
    let created_daa = keryx_miner::inference_coord::chain_daa();
    let kept = Kept { model_id: h.model_id, tier: h.tier, request_hash: h.request_hash, gpu: Some(gpu), trace: Arc::new(trace), at: now(), created_daa };
    keep(request_hash_hex, h.request_hash, h.model_id, h.tier, h.max_tokens, gpu, Arc::clone(&kept.trace), created_daa);
    Ok(kept)
}
