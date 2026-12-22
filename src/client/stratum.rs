use futures::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::{Display, Formatter};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio_util::codec::Framed;

mod ai;
mod statum_codec;
mod traces;

use crate::client::stratum::statum_codec::{ErrorCode, MiningNotify, MiningSubmit, NewLineJsonCodecError, StratumLine};
use crate::client::stratum::statum_codec::{
    InferenceRequestParams, InferenceResultParams, MiningSubscribe, SetExtranonce, StratumCommand, StratumError,
    StratumLinePayload, StratumResult,
};
use crate::client::Client;
use crate::pow::BlockSeed;
use crate::pow::BlockSeed::PartialBlock;
use crate::{miner::MinerManager, Error, Uint256};
use async_trait::async_trait;
use futures_util::TryStreamExt;
use keryx_miner::models::pom_tier_index;
use keryx_miner::slm::InferenceError;
use log::{error, info, warn};
use num::Float;
use rand::{thread_rng, RngCore};
use statum_codec::NewLineJsonCodec;
use std::sync::OnceLock;
use tokio::sync::mpsc::{self, Sender};
use tokio::sync::Mutex;
use tokio::sync::Notify;
use tokio::task;
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;
use tokio_stream::wrappers::ReceiverStream;

//const DIFFICULTY_1_TARGET: Uint256 = Uint256([0x00000000ffff0000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000]);
const DIFFICULTY_1_TARGET: (u64, i16) = (0xffffu64, 208); // 0xffff 2^208
const KERYX_STRATUM_DAA_CAPABILITY: &str = "keryx-stratum-v3";
const LOG_RATE: Duration = Duration::from_secs(30);
const CHALLENGE_MAX_TOKENS: usize = 128;

/// Validate a Stratum extranonce assignment before mutating connection state. Returns
/// `(nonce_mask, nonce_fixed)` for the legacy transform `(raw & mask) | fixed`.
fn extranonce_assignment(extranonce: &str, nonce_size: u32) -> Result<(u64, u64), Error> {
    let invalid = |message: String| std::io::Error::new(std::io::ErrorKind::InvalidData, message);
    let bits = nonce_size.checked_mul(8).ok_or_else(|| invalid("Stratum nonce_size overflow".into()))?;
    if bits > 64 {
        return Err(invalid(format!("Stratum nonce_size {} exceeds 8 bytes", nonce_size)).into());
    }
    let extra = if extranonce.is_empty() { 0 } else { u64::from_str_radix(extranonce, 16)? };
    let fixed = if bits == 64 {
        if extra != 0 {
            return Err(invalid("non-zero Stratum extranonce cannot fit above an 8-byte mutable nonce".into()).into());
        }
        0
    } else {
        if extra > (u64::MAX >> bits) {
            return Err(invalid("Stratum extranonce does not fit above the mutable nonce field".into()).into());
        }
        extra << bits
    };
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    Ok((mask, fixed))
}

// ── Phase 2 OPoI — inference cache & task types ─────────────────────────────

/// AiRequest task dispatched by the bridge in a `mining.notify` 5th parameter (JSON).
#[derive(Debug, Clone, serde::Deserialize)]
#[allow(dead_code)]
struct AiTask {
    #[serde(default)]
    stable_id: String,
    /// H6 pool request id — echoed back verbatim in `mining.submit` so the pool can match the
    /// unsigned AiResponse to the request it dispatched. When the pool omits `stable_id` (the H6
    /// wire), this doubles as the inference-cache dedup key (see `handle_ai_task`).
    #[serde(default, rename = "reqId")]
    req_id: String,
    #[serde(alias = "model_id")]
    model_id_hex: String,
    prompt: String,
    max_tokens: usize,
    #[serde(default)]
    inference_reward: u64,
    #[serde(default)]
    request_hash: String,
    /// H6 service-bond era: the AiResponse `challenge_window_end`. The POOL owns this on the pool
    /// path (it builds and signs the coinbase), so the miner does NOT choose it here — it is parsed
    /// only for completeness/telemetry. (On the SOLO grpc path the miner still derives daa+1000.)
    #[serde(default)]
    challenge_window_end: u64,
    /// H6: wall-clock budget the pool allots for the answer. Parsed for completeness; the miner
    /// does not currently enforce a hard deadline on the (uninterruptible) GPU inference.
    #[serde(default)]
    deadline_ms: u64,
}

/// Task attached to the current mining job, cleared on each new `mining.notify`.
struct CurrentTask {
    task: AiTask,
}

/// Shared inference result cache — persists across block changes so that if the
/// same AiRequest is included in multiple consecutive job templates the miner can
/// immediately submit with a CID once inference completed for the first occurrence.
/// A completed inference result: the base58 CID for the share submit plus the raw multihash
/// bytes and token count needed to reconstruct (and sign) the 78-byte v1 AiResponse message.
#[derive(Clone)]
struct InferenceResult {
    /// base58 CIDv0 string returned by IPFS — goes on the wire as the share's CID param.
    cid_b58: String,
    /// Token/word count — the `response_length` transmitted on the unsigned submit (the pool signs
    /// the V2 AiResponse over exactly this value, so it must be sent, not re-derived pool-side).
    response_length: u32,
}

struct InferenceCacheInner {
    /// Content-bound task key → completed result. Binding the key to model/prompt/token limit stops
    /// a reused or malicious stable_id from attaching an answer generated for different content.
    results: HashMap<String, InferenceResult>,
    /// Content-bound task keys currently being inferred (guards duplicate detached waiters).
    in_progress: HashSet<String>,
}

type InferenceCache = Arc<Mutex<InferenceCacheInner>>;

const MAX_INFERENCE_CACHE_RESULTS: usize = 256;
const MAX_DETACHED_INFERENCE_TASKS: usize = 64;
const MAX_INFERENCE_ID_BYTES: usize = 256;

fn ai_task_cache_key(task: &AiTask) -> String {
    let mut h = blake3::Hasher::new();
    for field in [task.stable_id.as_bytes(), task.model_id_hex.as_bytes(), task.prompt.as_bytes()] {
        h.update(&(field.len() as u64).to_le_bytes());
        h.update(field);
    }
    h.update(&(task.max_tokens as u64).to_le_bytes());
    format!("{}:{}", task.stable_id, h.finalize().to_hex())
}

fn chat_task_key(req: &InferenceRequestParams) -> String {
    let mut h = blake3::Hasher::new();
    for field in [req.req_id.as_bytes(), req.model_id.as_bytes(), req.prompt.as_bytes()] {
        h.update(&(field.len() as u64).to_le_bytes());
        h.update(field);
    }
    h.update(&(req.max_tokens as u64).to_le_bytes());
    format!("chat:{}:{}", req.req_id, h.finalize().to_hex())
}

#[derive(Clone)]
enum DetachedTaskOutcome {
    Text(Option<String>),
    Ai(Option<InferenceResult>),
    Busy,
    Failed,
}

impl DetachedTaskOutcome {
    fn inference_text(result: &std::result::Result<String, InferenceError>) -> Self {
        match result {
            Err(InferenceError::Deferred(_)) => Self::Busy,
            _ => Self::Text(result.as_ref().ok().cloned()),
        }
    }
}

type DetachedTaskSender = tokio::sync::watch::Sender<Option<DetachedTaskOutcome>>;
type DetachedTaskReceiver = tokio::sync::watch::Receiver<Option<DetachedTaskOutcome>>;

struct DetachedTaskEntry {
    sender: DetachedTaskSender,
    followers: usize,
}

/// Process-global single-flight registry. Completed outcomes remain briefly replayable, so a new
/// Stratum connection can subscribe to work started by an old one instead of either losing the
/// reply or launching dozens of serialized duplicate generations.
fn detached_inference_tasks() -> &'static std::sync::Mutex<HashMap<String, DetachedTaskEntry>> {
    static TASKS: OnceLock<std::sync::Mutex<HashMap<String, DetachedTaskEntry>>> = OnceLock::new();
    TASKS.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

struct DetachedTaskPublisher {
    sender: DetachedTaskSender,
    published: bool,
}

impl DetachedTaskPublisher {
    fn publish(&mut self, outcome: DetachedTaskOutcome) {
        self.sender.send_replace(Some(outcome));
        self.published = true;
    }
}

impl Drop for DetachedTaskPublisher {
    fn drop(&mut self) {
        if !self.published {
            self.sender.send_replace(Some(DetachedTaskOutcome::Failed));
        }
    }
}

enum DetachedTaskAdmission {
    Leader(DetachedTaskPublisher),
    Follower(DetachedTaskFollower),
}

struct DetachedTaskFollower {
    key: String,
    receiver: DetachedTaskReceiver,
}

impl Drop for DetachedTaskFollower {
    fn drop(&mut self) {
        let mut tasks = detached_inference_tasks().lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = tasks.get_mut(&self.key) {
            entry.followers = entry.followers.saturating_sub(1);
        }
    }
}

enum AdmissionError {
    Full,
}

impl DetachedTaskAdmission {
    fn reserve(key: String) -> Result<Self, AdmissionError> {
        const MAX_REPLAYED_RESULTS: usize = 256;
        const MAX_FOLLOWERS_PER_TASK: usize = 8;
        let mut tasks = detached_inference_tasks().lock().unwrap_or_else(|p| p.into_inner());
        let total_followers: usize = tasks.values().map(|entry| entry.followers).sum();
        if let Some(entry) = tasks.get_mut(&key) {
            let outcome = entry.sender.borrow().clone();
            let retryable_failure = matches!(
                outcome,
                Some(DetachedTaskOutcome::Text(None))
                    | Some(DetachedTaskOutcome::Ai(None))
                    | Some(DetachedTaskOutcome::Busy)
                    | Some(DetachedTaskOutcome::Failed)
            );
            if !retryable_failure {
                if entry.followers >= MAX_FOLLOWERS_PER_TASK || total_followers >= MAX_DETACHED_INFERENCE_TASKS {
                    return Err(AdmissionError::Full);
                }
                entry.followers += 1;
                return Ok(Self::Follower(DetachedTaskFollower { key, receiver: entry.sender.subscribe() }));
            }
            tasks.remove(&key);
        }
        let in_flight = tasks.values().filter(|entry| entry.sender.borrow().is_none()).count();
        if in_flight >= MAX_DETACHED_INFERENCE_TASKS {
            return Err(AdmissionError::Full);
        }
        while tasks.len() >= MAX_REPLAYED_RESULTS + MAX_DETACHED_INFERENCE_TASKS {
            let completed = tasks
                .iter()
                .find(|(_, entry)| entry.sender.borrow().is_some() && entry.followers == 0)
                .map(|(key, _)| key.clone());
            match completed {
                Some(old) => {
                    tasks.remove(&old);
                }
                None => return Err(AdmissionError::Full),
            }
        }
        let (sender, receiver) = tokio::sync::watch::channel(None);
        drop(receiver);
        tasks.insert(key, DetachedTaskEntry { sender: sender.clone(), followers: 0 });
        Ok(Self::Leader(DetachedTaskPublisher { sender, published: false }))
    }
}

async fn await_detached_outcome(mut follower: DetachedTaskFollower) -> DetachedTaskOutcome {
    loop {
        if let Some(outcome) = follower.receiver.borrow().clone() {
            return outcome;
        }
        if follower.receiver.changed().await.is_err() {
            return DetachedTaskOutcome::Failed;
        }
    }
}


/// Partials of the attention phase bodies this miner built, by (request, seed, path): the parent of
/// the next phase (upstream keeps the same per draw). Small: a phase chain is a handful of bodies.
static PHASE_PARTIALS: std::sync::LazyLock<std::sync::Mutex<std::collections::VecDeque<((String, [u8; 32], Vec<u64>), Vec<u8>)>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::VecDeque::new()));

fn phase_cache_get(request_hash: &str, seed: &[u8; 32], path: &[u64]) -> Option<Vec<u8>> {
    let c = PHASE_PARTIALS.lock().ok()?;
    c.iter().rev().find(|((r, s, p), _)| r == request_hash && s == seed && p.as_slice() == path).map(|(_, v)| v.clone())
}

fn phase_cache_put(request_hash: &str, seed: &[u8; 32], path: &[u64], partials: Vec<u8>) {
    if let Ok(mut c) = PHASE_PARTIALS.lock() {
        c.retain(|((r, s, p), _)| !(r == request_hash && s == seed && p.as_slice() == path));
        c.push_back(((request_hash.to_string(), *seed, path.to_vec()), partials));
        while c.len() > 256 {
            c.pop_front();
        }
    }
}

#[cfg(test)]
mod inference_coordination_tests {
    use super::*;

    #[tokio::test]
    async fn deferred_requests_notify_followers_and_remain_retryable() {
        let key = "test:deferred-inference-retry".to_owned();
        let Ok(DetachedTaskAdmission::Leader(mut leader)) = DetachedTaskAdmission::reserve(key.clone()) else {
            panic!("first request must own the flight");
        };
        let Ok(DetachedTaskAdmission::Follower(follower)) = DetachedTaskAdmission::reserve(key.clone()) else {
            panic!("duplicate must follow the existing flight");
        };
        leader.publish(DetachedTaskOutcome::inference_text(&Err(InferenceError::Deferred(
            keryx_miner::slm::DeferredReason::InstallBusy,
        ))));
        assert!(matches!(await_detached_outcome(follower).await, DetachedTaskOutcome::Busy));
        drop(leader);
        let Ok(DetachedTaskAdmission::Leader(mut retry)) = DetachedTaskAdmission::reserve(key.clone()) else {
            panic!("busy must not cache a permanent failure");
        };
        retry.publish(DetachedTaskOutcome::Text(Some("OK".into())));
        drop(retry);
        detached_inference_tasks().lock().unwrap().remove(&key);
    }
}


/// Share timing for stale analysis: when each job arrived, how old its job was when a share was
/// submitted, and how long the pool took to answer. Logged per stale share and summarized every
/// `SHARE_TIMING_SUMMARY_EVERY` answered shares.
mod share_timing {
    use std::collections::{HashMap, VecDeque};
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    const MAX_JOBS: usize = 512;
    const MAX_PENDING: usize = 4096;
    pub const SHARE_TIMING_SUMMARY_EVERY: usize = 200;

    #[derive(Default)]
    struct State {
        job_seen: HashMap<String, Instant>,
        job_order: VecDeque<String>,
        /// msg id -> (job age at submit in ms, submit time)
        pending: HashMap<u32, (Option<u64>, Instant)>,
        accepted_age: Vec<u64>,
        stale_age: Vec<u64>,
        reply_ms: Vec<u64>,
        answered: usize,
    }

    fn state() -> &'static Mutex<State> {
        static S: OnceLock<Mutex<State>> = OnceLock::new();
        S.get_or_init(|| Mutex::new(State::default()))
    }

    pub fn note_job(job_id: &str) {
        let Ok(mut s) = state().lock() else { return };
        if s.job_seen.contains_key(job_id) {
            return;
        }
        if s.job_order.len() >= MAX_JOBS {
            if let Some(old) = s.job_order.pop_front() {
                s.job_seen.remove(&old);
            }
        }
        s.job_seen.insert(job_id.to_string(), Instant::now());
        s.job_order.push_back(job_id.to_string());
    }

    pub fn note_submit(msg_id: u32, job_id: &str) {
        let Ok(mut s) = state().lock() else { return };
        let age = s.job_seen.get(job_id).map(|t| t.elapsed().as_millis() as u64);
        if s.pending.len() >= MAX_PENDING {
            s.pending.clear();
        }
        s.pending.insert(msg_id, (age, Instant::now()));
    }

    fn pct(v: &mut [u64], p: usize) -> u64 {
        if v.is_empty() {
            return 0;
        }
        v.sort_unstable();
        v[((v.len() - 1) * p) / 100]
    }

    /// Records the pool's answer for `msg_id`; returns (job age at submit ms, pool reply ms) and,
    /// every `SHARE_TIMING_SUMMARY_EVERY` answers, a summary line to log.
    pub fn note_reply(msg_id: u32, accepted: bool, stale: bool) -> (Option<(Option<u64>, u64)>, Option<String>) {
        let Ok(mut s) = state().lock() else { return (None, None) };
        let Some((age, at)) = s.pending.remove(&msg_id) else { return (None, None) };
        let reply = at.elapsed().as_millis() as u64;
        s.reply_ms.push(reply);
        if let Some(a) = age {
            if accepted {
                s.accepted_age.push(a);
            } else if stale {
                s.stale_age.push(a);
            }
        }
        s.answered += 1;
        let mut summary = None;
        if s.answered >= SHARE_TIMING_SUMMARY_EVERY {
            let (na, ns) = (s.accepted_age.len(), s.stale_age.len());
            let mut acc = std::mem::take(&mut s.accepted_age);
            let mut st = std::mem::take(&mut s.stale_age);
            let mut rp = std::mem::take(&mut s.reply_ms);
            summary = Some(format!(
                "Share timing (last {} answers): job age at submit — accepted n={} p50={}ms p90={}ms p99={}ms, \
                 stale n={} p50={}ms p90={}ms; pool reply p50={}ms p90={}ms p99={}ms",
                s.answered,
                na,
                pct(&mut acc, 50),
                pct(&mut acc, 90),
                pct(&mut acc, 99),
                ns,
                pct(&mut st, 50),
                pct(&mut st, 90),
                pct(&mut rp, 50),
                pct(&mut rp, 90),
                pct(&mut rp, 99),
            ));
            s.answered = 0;
        }
        (Some((age, reply)), summary)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn ages_are_tracked_per_job_and_reply() {
            note_job("tjob_1");
            std::thread::sleep(std::time::Duration::from_millis(5));
            note_submit(900_001, "tjob_1");
            let (t, _) = note_reply(900_001, false, true);
            let (age, _reply) = t.expect("pending share");
            assert!(age.expect("job seen") >= 5);
            assert!(note_reply(900_001, true, false).0.is_none(), "answered once");
            note_submit(900_002, "never_seen");
            assert_eq!(note_reply(900_002, true, false).0.unwrap().0, None);
        }
    }
}

type BlockHandle = JoinHandle<()>;

#[derive(Default)]
pub struct ShareStats {
    pub accepted: AtomicU64,
    pub stale: AtomicU64,
    pub low_diff: AtomicU64,
    pub duplicate: AtomicU64,
    /// Rejections with no stratum reject-class: solo/gRPC block-submit errors land here so the
    /// stats API can still sum a meaningful `rejected`.
    pub rejected_other: AtomicU64,
    pub shares_pending: Mutex<HashMap<u32, (String, Option<u32>)>>,
    /// Content-bound AiResponse key carried by each pending share. A response is considered delivered
    /// only when that exact submit id is accepted; stale/rejected/write-failed shares remain
    /// retryable on the next solution.
    ai_responses_pending: Mutex<HashMap<u32, String>>,
    ai_responses_accepted: Mutex<HashSet<String>>,
}

static SHARE_STATS: OnceLock<Arc<ShareStats>> = OnceLock::new();

/// Lines waiting to go out to the pool: shares, answers, openings (upstream first-contact ffa6bab).
const SEND_QUEUE_LEN: usize = 64;
/// Latest jobs a share may still be sent for (upstream first-contact ffa6bab).
const RECENT_JOBS_KEPT: usize = 128;

/// Outbound side of the pool connection: two lanes of `SEND_QUEUE_LEN` lines each, merged by
/// priority. Replies, inference results, openings, declarations and telemetry leave before the
/// shares that wait. With one queue for all (upstream too) a probe answered in half a second
/// went out behind every queued share: at a share of 300 to 500 kB per second over a slow uplink
/// the pool's probe timed out (lab pool, 22 Dec 2026). A share that is already being written is
/// not interrupted.
struct OutboundLanes {
    service: mpsc::Receiver<StratumLine>,
    shares: mpsc::Receiver<StratumLine>,
}

impl futures_util::Stream for OutboundLanes {
    type Item = StratumLine;

    fn poll_next(mut self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Option<StratumLine>> {
        use std::task::Poll;
        match self.service.poll_recv(cx) {
            Poll::Ready(Some(line)) => return Poll::Ready(Some(line)),
            // The handler is gone: the stream ends with it.
            Poll::Ready(None) => return Poll::Ready(None),
            Poll::Pending => {}
        }
        match self.shares.poll_recv(cx) {
            Poll::Ready(Some(line)) => Poll::Ready(Some(line)),
            // No share sender left while the service lane lives: wait on the service lane.
            Poll::Ready(None) | Poll::Pending => Poll::Pending,
        }
    }
}
/// Encoded proofs refused in a row for no known reason before the next plainer encoding is used
/// (upstream first-contact ffa6bab: base64 falls back to hex only after 3 such refusals).
const UNEXPLAINED_REFUSALS_BEFORE_FALLBACK: u32 = 3;

/// A trace record upload, run once the pool's verdict on its answer is known (upstream
/// first-contact ffa6bab: accepted -> upload, rejected -> drop, no verdict -> upload after the
/// connection's silence limit).
type RecordUpload = Box<dyn FnOnce() + Send>;

/// Most record uploads held for a verdict at once; past it the held ones are sent.
const MAX_HELD_RECORD_UPLOADS: usize = 64;

/// Record uploads held until the pool answers their `mining.ai_response`, by response id: when
/// the answer was sent, its request and the upload. Process-wide, so an answer whose connection
/// dropped before the verdict still gets its record sent by the next connection's sweep.
static RECORD_UPLOADS: std::sync::Mutex<Option<HashMap<u32, (std::time::Instant, String, RecordUpload)>>> = std::sync::Mutex::new(None);

/// Holds `upload` for the verdict on response `id`.
fn hold_record_upload(id: u32, task_id: &str, upload: RecordUpload) {
    let overflow: Vec<(String, RecordUpload)> = {
        let mut guard = RECORD_UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
        let held = guard.get_or_insert_with(HashMap::new);
        let overflow = if held.len() >= MAX_HELD_RECORD_UPLOADS { held.drain().map(|(_, (_, t, u))| (t, u)).collect() } else { Vec::new() };
        held.insert(id, (std::time::Instant::now(), task_id.to_string(), upload));
        overflow
    };
    for (task_id, upload) in overflow {
        spawn_record_upload(&task_id, upload);
    }
}

/// Takes the upload held for response `id`, with its request.
fn take_record_upload(id: u32) -> Option<(String, RecordUpload)> {
    RECORD_UPLOADS.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|held| held.remove(&id)).map(|(_, task, up)| (task, up))
}

/// Sends the records whose answer got no verdict within `limit`.
fn release_unanswered_record_uploads(limit: Duration) {
    let due: Vec<(String, RecordUpload)> = {
        let mut guard = RECORD_UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(held) = guard.as_mut() else { return };
        let ids: Vec<u32> = held.iter().filter(|(_, (since, ..))| since.elapsed() >= limit).map(|(id, _)| *id).collect();
        ids.into_iter().filter_map(|id| held.remove(&id)).map(|(_, task, up)| (task, up)).collect()
    };
    for (task_id, upload) in due {
        info!("AI request {:.16}: no verdict on the answer within {} s — sending its trace record", task_id, limit.as_secs());
        spawn_record_upload(&task_id, upload);
    }
}

/// Runs `upload` on its own thread.
fn spawn_record_upload(task_id: &str, upload: RecordUpload) {
    if let Err(e) = std::thread::Builder::new().name("trace-upload".into()).spawn(upload) {
        warn!("AI request {:.16}: trace record not sent ({})", task_id, e);
    }
}

/// Subscribe-result entry by which a pool announces a proof encoding it accepts.
const PROOF_ENCODING_KEY: &str = "keryx.proof_encoding";
const PROOF_ENCODING_B64: &str = "b64";
const PROOF_ENCODING_ZSTD: &str = "zstd";
/// Tag that marks a base64 proof in `mining.submit` params[5]; hex never contains ':'.
const PROOF_B64_PREFIX: &str = "b64:";
/// Tag that marks a zstd-compressed, base64-encoded proof in `mining.submit` params[5].
const PROOF_ZSTD_PREFIX: &str = "zstd:";
/// zstd level for proofs. A proof is mostly hash material: level 3 is ~3 % smaller and slower.
const PROOF_ZSTD_LEVEL: i32 = 1;
/// Ordinary share verdicts (stale, duplicate, low difficulty) in a row, with no accepted share in
/// between, after which an encoded submit is treated as refused anyway. Such a verdict normally says
/// nothing about the encoding, but a pool could use one of those codes for a proof it cannot read.
const PROOF_ENCODING_SOFT_FAIL_LIMIT: u32 = 5;

/// Subscribe parameter that asks the pool for compressed job headers, and the entry by which the
/// pool confirms it.
const NOTIFY_ENCODING_KEY: &str = "keryx.notify_encoding";
const NOTIFY_ENCODING_ZSTD: &str = "zstd";
/// Tag that marks a zstd-compressed, base64-encoded header in `mining.notify` params[1].
const NOTIFY_ZSTD_PREFIX: &str = "zstd:";
/// Upper bound for a decompressed job header. Real headers are 5-52 KB; the bound keeps a hostile
/// pool or a man in the middle from sending a tiny frame that expands without limit.
const NOTIFY_HEADER_MAX: usize = 1 << 20;
/// Undecodable zstd headers in a row after which the connection is dropped and the pool is no
/// longer asked for compressed headers.
const NOTIFY_ZSTD_BAD_LIMIT: u32 = 3;

static NOTIFY_ZSTD_OFF: AtomicBool = AtomicBool::new(false);
static PROOF_ZSTD_OFF: AtomicBool = AtomicBool::new(false);

/// `--no-notify-zstd`: never ask a pool for compressed job headers.
pub fn disable_notify_zstd() {
    NOTIFY_ZSTD_OFF.store(true, Ordering::SeqCst);
}

/// `--no-proof-zstd`: never submit zstd proofs.
pub fn disable_proof_zstd() {
    PROOF_ZSTD_OFF.store(true, Ordering::SeqCst);
}

fn env_switched_off(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0") | Some("false") | Some("off") | Some("no")
    )
}

fn notify_zstd_enabled() -> bool {
    !NOTIFY_ZSTD_OFF.load(Ordering::SeqCst) && !env_switched_off("KERYX_NOTIFY_ZSTD")
}

fn proof_zstd_enabled() -> bool {
    !PROOF_ZSTD_OFF.load(Ordering::SeqCst) && !env_switched_off("KERYX_PROOF_ZSTD")
}

/// Pools that are no longer asked for compressed job headers in this process: they sent three
/// undecodable ones in a row, answered the request with an error, or twice left a subscribe that
/// carried it unanswered while answering a plain one (see `NotifyProbe`).
static NOTIFY_ZSTD_REFUSED_BY: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// A connection that ends before the subscribe is answered has two possible causes: the pool
/// cannot parse the extra parameter, or the pool (or the path to it) was simply down, as during a
/// pool restart. The second must not cost the miner its compressed headers, so one such failure
/// only makes the next attempt subscribe the plain way. The pool is written off when that pattern —
/// request unanswered, plain subscribe answered right after — has been seen
/// `NOTIFY_PROBE_STRIKES` times with no answered request in between.
#[derive(Default)]
struct NotifyProbe {
    /// The last subscribe with the request got no answer; the next attempt goes without it.
    suspect: bool,
    strikes: u32,
}
const NOTIFY_PROBE_STRIKES: u32 = 2;
static NOTIFY_PROBES: std::sync::Mutex<Vec<(String, NotifyProbe)>> = std::sync::Mutex::new(Vec::new());

fn with_probe<R>(pool: &str, f: impl FnOnce(&mut NotifyProbe) -> R) -> Option<R> {
    let mut all = NOTIFY_PROBES.lock().ok()?;
    let at = match all.iter().position(|(p, _)| p == pool) {
        Some(i) => i,
        None => {
            all.push((pool.to_string(), NotifyProbe::default()));
            all.len() - 1
        }
    };
    Some(f(&mut all[at].1))
}

/// A subscribe to `pool` ended; `asked` says whether it carried the request, `answered` whether
/// the pool sent a subscribe result.
fn note_subscribe_outcome(pool: &str, asked: bool, answered: bool) {
    let give_up = with_probe(pool, |probe| match (asked, answered) {
        // The request works here.
        (true, true) => {
            *probe = NotifyProbe::default();
            false
        }
        (true, false) => {
            probe.suspect = true;
            info!("Connection closed before the subscribe was answered — the next attempt will not ask for zstd job headers.");
            false
        }
        // The plain subscribe got through right after the request did not.
        (false, true) if probe.suspect => {
            probe.suspect = false;
            probe.strikes += 1;
            probe.strikes >= NOTIFY_PROBE_STRIKES
        }
        // The plain subscribe failed as well: the pool was unreachable, not unwilling.
        (false, false) => {
            probe.suspect = false;
            false
        }
        (false, true) => false,
    })
    .unwrap_or(false);
    if give_up && list_pool(&NOTIFY_ZSTD_REFUSED_BY, pool) {
        warn!("Pool repeatedly answers only the subscribe without the zstd job header request — no longer asking it.");
    }
}

fn listed(list: &std::sync::Mutex<Vec<String>>, pool: &str) -> bool {
    list.lock().map(|v| v.iter().any(|p| p == pool)).unwrap_or(false)
}

/// Adds `pool` to `list`; true if it was not there yet.
fn list_pool(list: &std::sync::Mutex<Vec<String>>, pool: &str) -> bool {
    match list.lock() {
        Ok(mut v) if !v.iter().any(|p| p == pool) => {
            v.push(pool.to_string());
            true
        }
        _ => false,
    }
}

/// Whether the subscribe for `pool` should carry `keryx.notify_encoding=zstd`.
fn notify_zstd_wanted(pool: &str) -> bool {
    notify_zstd_enabled()
        && !listed(&NOTIFY_ZSTD_REFUSED_BY, pool)
        && !with_probe(pool, |probe| probe.suspect).unwrap_or(false)
}

/// Why a `mining.notify` header field could not be turned into header bytes.
#[derive(Debug, PartialEq, Eq)]
enum NotifyHeaderError {
    /// A `zstd:` field that is not base64, not one zstd frame, or larger than the bound.
    Zstd(String),
    /// A field without the tag that is not hex.
    Hex(String),
}

/// Decodes `mining.notify` params[1] of a v4 job: `"zstd:" + base64(zstd frame)` or plain hex. Both
/// give the raw prost `RpcBlockHeader` bytes. The form is read from the field itself, never from
/// what the pool confirmed at subscribe: a pool may send plain hex for any single job.
/// Returns the bytes and whether the field was compressed.
fn decode_notify_header(field: &str) -> Result<(Vec<u8>, bool), NotifyHeaderError> {
    match field.strip_prefix(NOTIFY_ZSTD_PREFIX) {
        Some(b64) => {
            let frame = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, b64)
                .map_err(|e| NotifyHeaderError::Zstd(format!("not base64: {e}")))?;
            // `decompress` fails rather than produce more than the bound.
            let bytes = zstd::bulk::decompress(&frame, NOTIFY_HEADER_MAX)
                .map_err(|e| NotifyHeaderError::Zstd(format!("not a zstd frame of at most {NOTIFY_HEADER_MAX} bytes: {e}")))?;
            if bytes.is_empty() {
                // An empty input "decompresses" to nothing, and nothing decodes as a default header.
                return Err(NotifyHeaderError::Zstd("empty header".into()));
            }
            Ok((bytes, true))
        }
        None => hex::decode(field).map(|b| (b, false)).map_err(|e| NotifyHeaderError::Hex(e.to_string())),
    }
}

/// How one proof was sent, for the fallback when the pool answers with an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProofEnc {
    Zstd,
    B64,
}

/// Per-connection proof encoding for `mining.submit` params[5].
///
/// Hex (2 bytes per proof byte) is the default and what every pool understands. A pool lists the
/// encodings it accepts as `["keryx.proof_encoding", <name>]` entries in its `mining.subscribe`
/// result, and the miner picks the smallest one offered:
///   - `zstd`: `"zstd:" + base64(one zstd frame)`, 8-11 % smaller than base64 on real proofs;
///   - `b64`: `"b64:" + base64` (RFC 4648 standard alphabet, padded), a third smaller than hex.
/// A refused zstd proof moves the pool to base64, a refused base64 proof moves it to hex, each for
/// the rest of the process, so a mis-advertising pool can never strand the miner.
#[derive(Default)]
pub struct ProofEncoding {
    /// Pool address of this connection; a refusal is remembered per address.
    pool: String,
    zstd: AtomicBool,
    b64: AtomicBool,
    ids: std::sync::Mutex<HashMap<u32, ProofEnc>>,
    /// Ordinary share verdicts for encoded submits since the last accepted share.
    soft_fails: AtomicU32,
}

/// Pools that refused a zstd / a base64 submit during this process. They are never sent that
/// encoding again, even after a reconnect re-advertises it — otherwise a pool that advertises but
/// refuses (or refuses with an error code that forces a reconnect) would put the miner in a
/// reconnect loop.
static ZSTD_REFUSED_BY: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
static B64_REFUSED_BY: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
/// Unexplained refusals in a row per (pool, encoding). Process-wide like the lists above: a pool
/// that drops the connection with each refusal still reaches the limit.
static UNEXPLAINED_REFUSALS: std::sync::Mutex<Vec<((String, ProofEnc), u32)>> = std::sync::Mutex::new(Vec::new());

/// Counts an unexplained refusal of `enc` by `pool`; the count so far.
fn note_unexplained_refusal(pool: &str, enc: ProofEnc) -> u32 {
    let mut v = UNEXPLAINED_REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
    match v.iter_mut().find(|((p, e), _)| p == pool && *e == enc) {
        Some((_, n)) => {
            *n += 1;
            *n
        }
        None => {
            v.push(((pool.to_string(), enc), 1));
            1
        }
    }
}

/// An accepted share of `enc` (or a fallback from it) ends its run of unexplained refusals.
fn clear_unexplained_refusals(pool: &str, enc: ProofEnc) {
    UNEXPLAINED_REFUSALS.lock().unwrap_or_else(|e| e.into_inner()).retain(|((p, e), _)| !(p == pool && *e == enc));
}

impl ProofEncoding {
    fn for_pool(pool: &str) -> Self {
        ProofEncoding { pool: pool.to_string(), ..Default::default() }
    }

    /// Called with the subscription list of every `mining.subscribe` result.
    fn absorb_subscribe(&self, subscriptions: &[(String, String)]) {
        let offers = |name: &str| subscriptions.iter().any(|(k, v)| k == PROOF_ENCODING_KEY && v == name);

        if offers(PROOF_ENCODING_B64) {
            if listed(&B64_REFUSED_BY, &self.pool) {
                info!("Pool advertises base64 proofs but refused one earlier in this session — not using them.");
            } else {
                self.b64.store(true, Ordering::SeqCst);
            }
        }
        if offers(PROOF_ENCODING_ZSTD) {
            if !proof_zstd_enabled() {
                info!("Pool accepts zstd proofs, but they are switched off on this miner (--no-proof-zstd / KERYX_PROOF_ZSTD=0).");
            } else if listed(&ZSTD_REFUSED_BY, &self.pool) {
                info!("Pool advertises zstd proofs but refused one earlier in this session — not using them.");
            } else {
                self.zstd.store(true, Ordering::SeqCst);
            }
        }
        if self.zstd.load(Ordering::SeqCst) {
            info!("Pool accepts zstd proofs ({}={}) — submitting proofs zstd-compressed on this connection.", PROOF_ENCODING_KEY, PROOF_ENCODING_ZSTD);
        } else if self.b64.load(Ordering::SeqCst) {
            info!("Pool accepts base64 proofs ({}={}) — submitting proofs base64-encoded on this connection.", PROOF_ENCODING_KEY, PROOF_ENCODING_B64);
        }
    }

    fn remember(&self, msg_id: u32, enc: ProofEnc) {
        if let Ok(mut ids) = self.ids.lock() {
            if ids.len() > 4096 {
                ids.clear(); // unanswered ids from a pool that never replies; bound the map
            }
            ids.insert(msg_id, enc);
        }
    }

    /// Encode a proof for params[5] and remember how `msg_id` was sent, for the fallback.
    fn encode(&self, msg_id: u32, proof: &[u8]) -> String {
        if self.zstd.load(Ordering::SeqCst) {
            // One-shot compression: the frame header then states the proof's size, which the pool
            // requires so that it can tell a truncated frame from a complete one.
            match zstd::bulk::compress(proof, PROOF_ZSTD_LEVEL) {
                Ok(frame) => {
                    self.remember(msg_id, ProofEnc::Zstd);
                    let mut out = String::with_capacity(PROOF_ZSTD_PREFIX.len() + frame.len().div_ceil(3) * 4);
                    out.push_str(PROOF_ZSTD_PREFIX);
                    base64::Engine::encode_string(&base64::engine::general_purpose::STANDARD, &frame, &mut out);
                    return out;
                }
                Err(e) => warn!("zstd could not compress a proof ({e}); sending this one uncompressed."),
            }
        }
        if self.b64.load(Ordering::SeqCst) {
            self.remember(msg_id, ProofEnc::B64);
            let mut out = String::with_capacity(PROOF_B64_PREFIX.len() + proof.len().div_ceil(3) * 4);
            out.push_str(PROOF_B64_PREFIX);
            base64::Engine::encode_string(&base64::engine::general_purpose::STANDARD, proof, &mut out);
            out
        } else {
            hex::encode(proof)
        }
    }

    /// A reply for `msg_id` arrived. Returns how that submit was encoded, if it was not hex.
    fn answered(&self, msg_id: u32) -> Option<ProofEnc> {
        self.ids.lock().ok().and_then(|mut ids| ids.remove(&msg_id))
    }

    /// The pool accepted the share sent as `msg_id`.
    fn accepted(&self, msg_id: u32) {
        if let Some(enc) = self.answered(msg_id) {
            self.soft_fails.store(0, Ordering::SeqCst);
            clear_unexplained_refusals(&self.pool, enc);
        }
    }

    /// An error reply for a submit sent as `enc`. Returns true if it is taken as a refusal of the
    /// encoding: the pool then gets the next plainer encoding for the rest of this connection AND
    /// on every later connection in this process (zstd -> base64 -> hex).
    ///
    /// Stale, duplicate and low-difficulty verdicts are ordinary share results that every pool
    /// returns now and then, so one of them does not cost the encoding; only a run of
    /// `PROOF_ENCODING_SOFT_FAIL_LIMIT` without a single accepted share does.
    ///
    /// A refusal for no known reason (`ErrorCode::Unknown`, or a bare non-true result) does not
    /// cost the encoding either until `UNEXPLAINED_REFUSALS_BEFORE_FALLBACK` of them came in a row
    /// with nothing accepted in between (upstream first-contact ffa6bab): pools answer that way
    /// for more than a proof they cannot read. Any other error code is a refusal at once, as before.
    fn rejected(&self, enc: ProofEnc, code: &ErrorCode, error: &str) -> bool {
        let ordinary = matches!(code, ErrorCode::JobNotFound | ErrorCode::DuplicateShare | ErrorCode::LowDifficultyShare);
        if ordinary && self.soft_fails.fetch_add(1, Ordering::SeqCst) + 1 < PROOF_ENCODING_SOFT_FAIL_LIMIT {
            return false;
        }
        if !ordinary && matches!(code, ErrorCode::Unknown) && note_unexplained_refusal(&self.pool, enc) < UNEXPLAINED_REFUSALS_BEFORE_FALLBACK {
            return false;
        }
        clear_unexplained_refusals(&self.pool, enc);
        self.soft_fails.store(0, Ordering::SeqCst);
        match enc {
            ProofEnc::Zstd => {
                list_pool(&ZSTD_REFUSED_BY, &self.pool);
                if self.zstd.swap(false, Ordering::SeqCst) {
                    warn!(
                        "Pool returned an error for a zstd proof submit ({:?}: {}) — using {} proofs for this pool from now on.",
                        code,
                        error,
                        if self.b64.load(Ordering::SeqCst) { "base64" } else { "hex" }
                    );
                }
            }
            ProofEnc::B64 => {
                list_pool(&B64_REFUSED_BY, &self.pool);
                if self.b64.swap(false, Ordering::SeqCst) {
                    warn!(
                        "Pool returned an error for a base64 proof submit ({:?}: {}) — using hex proofs for this pool from now on.",
                        code, error
                    );
                }
            }
        }
        true
    }
}

/// Records a job id from the pool, keeping the newest `RECENT_JOBS_KEPT`.
fn note_recent_job(recent: &std::sync::Mutex<VecDeque<String>>, job_id: &str) {
    let mut jobs = recent.lock().unwrap_or_else(|e| e.into_inner());
    if jobs.back().is_some_and(|j| j == job_id) {
        return;
    }
    jobs.push_back(job_id.to_string());
    while jobs.len() > RECENT_JOBS_KEPT {
        jobs.pop_front();
    }
}

/// Whether a share for `job_id` may still be sent: always before the first job is recorded.
fn job_is_recent(recent: &std::sync::Mutex<VecDeque<String>>, job_id: &str) -> bool {
    let jobs = recent.lock().unwrap_or_else(|e| e.into_inner());
    jobs.is_empty() || jobs.iter().any(|j| j == job_id)
}

/// Live share counters for the stats API (None until a client initializes them).
pub fn share_stats() -> Option<Arc<ShareStats>> {
    SHARE_STATS.get().cloned()
}

/// Get-or-init the global counters. The stratum client has always done this on connect; the
/// gRPC/solo client MUST call it too — before this, a solo miner's stats API reported
/// shares 0/0 forever while accepted blocks were plainly visible in the log (the API reads
/// these very counters and they were simply never created outside stratum).
pub fn share_stats_init() -> Arc<ShareStats> {
    SHARE_STATS.get_or_init(|| Arc::new(ShareStats::default())).clone()
}

// ── Multi-pool failover (opt-in; ALL of this is inert unless a --backup-pool is configured) ──
// The failover monitor / failback prober (in main) set DESIRED_POOL; the reconnect loop stamps
// ACTIVE_POOL to the index it is about to serve. `listen()` polls a slow ticker and, if failover is
// enabled AND ACTIVE != DESIRED, returns cleanly so the loop reconnects to the new target. With no
// backup, FAILOVER_ENABLED stays false and this path is never taken → behaviour is unchanged.
static FAILOVER_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ACTIVE_POOL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static DESIRED_POOL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn set_failover_enabled(on: bool) {
    FAILOVER_ENABLED.store(on, Ordering::Relaxed);
}
pub fn set_active_pool(i: usize) {
    ACTIVE_POOL.store(i, Ordering::Relaxed);
}
pub fn desired_pool() -> usize {
    DESIRED_POOL.load(Ordering::Relaxed)
}
pub fn set_desired_pool(i: usize) {
    DESIRED_POOL.store(i, Ordering::Relaxed);
}
/// True when the failover controller wants a different pool than the one `listen()` is serving.
fn pool_switch_requested() -> bool {
    FAILOVER_ENABLED.load(Ordering::Relaxed)
        && ACTIVE_POOL.load(Ordering::Relaxed) != DESIRED_POOL.load(Ordering::Relaxed)
}

impl Display for ShareStats {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Shares: {}{}{}{}Pending: {}",
            match self.accepted.load(Ordering::SeqCst) {
                0 => "".to_string(),
                v => format!("Accepted: {} ", v),
            },
            match self.stale.load(Ordering::SeqCst) {
                0 => "".to_string(),
                v => format!("Stale: {} ", v),
            },
            match self.low_diff.load(Ordering::SeqCst) {
                0 => "".to_string(),
                v => format!("Low difficulty: {} ", v),
            },
            match self.duplicate.load(Ordering::SeqCst) {
                0 => "".to_string(),
                v => format!("Duplicate: {} ", v),
            },
            // stats-string only: don't panic if the lock is momentarily held
            // (try_lock().unwrap() raced -> TryLockError -> tokio-worker panic).
            self.shares_pending.try_lock().map(|g| g.len()).unwrap_or(0)
        )
    }
}

/// Last real DAA score seen on a job that carries one (WithTask / ShortV2). The plain `Short`
/// notify variant carries NO daa_score; without this it pinned daa to the SALT-v4 era
/// (21,932,751) — which is BELOW the PoM activation (37,780,000), so a miner fed only `Short`
/// jobs never crosses `daa >= activation_daa()` and keeps hashing kHeavyHash post-fork (empty
/// PoM proof). Remembering the last real daa lets `Short` inherit it so PoM still activates.
static LAST_DAA_SCORE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Set when the pool authoritatively tells us the PoM hardfork is active (it rejected a share with
/// "pom proof required (hardfork active)"). This only happens if the pool feeds us plain `Short`
/// notifies (no daa_score) so our activation gate never fired and we submitted proofless kHeavyHash
/// shares. Trust the pool: once set, `Short` jobs floor daa at the current frontier
/// (VERY_LIGHT_ACTIVATION_DAA) so `daa >= activation_daa()` holds AND the post-H2 tier is stamped —
/// the next job builds a real PoM proof instead of looping on rejects forever.
static POOL_FORCED_POM: AtomicBool = AtomicBool::new(false);

/// The keryx pool embeds the block DAA in the wire jobId. Two layouts are seen in the wild:
///   H6 pool:      `<rand>_<daa>`               (e.g. `32fc29f1_500000` → daa 500000)
///   v4 relaunch:  `<rand>_<daa>_<extraNonce>`  (e.g. `e3916d71_79834287_1` → daa 79834287)
/// The plain `Short` `mining.notify` carries NO daa_score field, so this embedded DAA is the
/// AUTHORITATIVE per-job DAA on that pool — it must reach the PoM path so the fork gates
/// (H3/H4/H5/H6, PoM v4) and the seed/pow salts resolve exactly as the node does for the same block.
/// The DAA is therefore parsed POSITIONALLY: it is the LAST field on a 2-field jobId, but the MIDDLE
/// (second-to-last) field once an `_<extraNonce>` tail is appended — reading the last field there would
/// pick up the extraNonce (a small counter), leave PoM disabled, and get every share rejected without
/// proof. Returns None when no field parses as digits (older suffix-less pools); the caller then falls
/// back to the LAST_DAA_SCORE/POOL_FORCED_POM flooring.
/// Logged at most once a minute: a pool still sending legacy plaintext tasks past the H14 gate.
fn warn_legacy_task_past_gate(daa: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    if now.saturating_sub(LAST.swap(now, Ordering::Relaxed)) >= 60 {
        warn!(
            "OPoI: pool still dispatches legacy inference tasks at DAA {} (past the H14 gate) — private inference \
             needs a v3 pool (mining.ai_request); task ignored, the job is mined normally.",
            daa
        );
    }
}

/// Once a minute: the pool is still sending header-less (v3) jobs past the H15 block-task gate.
fn warn_v3_job_past_gate(daa: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    if now.saturating_sub(LAST.swap(now, Ordering::Relaxed)) >= 60 {
        warn!(
            "H15: job at DAA {} is past the block-task gate but arrived as a v3 notify (no header, no window \
             seed) — it cannot carry a task_root and is skipped; this pool must send stratum v4 jobs",
            daa
        );
    }
}

fn job_id_daa(job_id: &str) -> Option<u64> {
    let parts: Vec<&str> = job_id.split('_').collect();
    let daa_field = match parts.len() {
        0 | 1 => return None,
        2 => parts[1],               // <rand>_<daa>
        _ => parts[parts.len() - 2], // <rand>_..._<daa>_<extraNonce>
    };
    if daa_field.is_empty() || !daa_field.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    daa_field.parse::<u64>().ok()
}

/// Whether this submitted pool share also satisfies the immutable network target carried by its
/// V3 job. PoW values and `Uint256` targets are both encoded little-endian in this miner.
fn is_pool_block_candidate(pow_value: Option<Uint256>, network_target: Option<Uint256>) -> bool {
    let (Some(pow_value), Some(network_target)) = (pow_value, network_target) else {
        return false;
    };
    if network_target == Uint256::default() {
        return false;
    }
    pow_value <= network_target
}

/// Run candidate accounting only after the outbound Stratum channel accepted this exact share.
/// The recorder argument keeps the forwarding gate directly unit-testable without mutating the
/// process-global runtime hub.
fn record_forwarded_pool_candidate<E>(
    forward_result: &Result<(), E>,
    is_block_candidate: bool,
    device_id: Option<u32>,
    recorder: impl FnOnce(Option<u32>),
) {
    if forward_result.is_ok() && is_block_candidate {
        recorder(device_id);
    }
}

/// Whether `url` names a stratum pool (`stratum+tcp://`, `stratum+ssl://` or `stratum+tls://`).
pub fn is_stratum_url(url: &str) -> bool {
    ["stratum+tcp://", "stratum+ssl://", "stratum+tls://"].iter().any(|p| url.starts_with(p))
}

/// TLS options of a stratum connection.
pub struct TlsSettings {
    /// Extra PEM certificate authority trusted besides the public roots.
    pub ca_file: Option<String>,
}

trait PoolIo: AsyncRead + AsyncWrite + Send + Unpin {}
impl<T: AsyncRead + AsyncWrite + Send + Unpin> PoolIo for T {}

/// TLS client session over `socket` (upstream v0.6.2): Mozilla roots bundled in the binary
/// (webpki-roots, no system OpenSSL) plus an optional extra PEM CA, full certificate and host-name
/// verification, SNI = the pool host name.
async fn tls_wrap(socket: TcpStream, address: &str, settings: &TlsSettings) -> Result<Box<dyn PoolIo>, Error> {
    use tokio_rustls::rustls::{self, pki_types::pem::PemObject, pki_types::CertificateDer, pki_types::ServerName, RootCertStore};

    let mut roots = RootCertStore { roots: webpki_roots::TLS_SERVER_ROOTS.to_vec() };
    if let Some(path) = &settings.ca_file {
        let mut added = 0;
        for cert in CertificateDer::pem_file_iter(path).map_err(|e| format!("pool CA file {}: {}", path, e))? {
            roots.add(cert.map_err(|e| format!("pool CA file {}: {}", path, e))?)?;
            added += 1;
        }
        if added == 0 {
            return Err(format!("pool CA file {}: no certificate", path).into());
        }
    }
    let config = rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots)
        .with_no_client_auth();
    let host = tls_server_name(address);
    let name = ServerName::try_from(host.to_string()).map_err(|e| format!("pool host {}: {}", host, e))?;
    let connector = tokio_rustls::TlsConnector::from(Arc::new(config));
    let stream = tokio::time::timeout(Duration::from_secs(10), connector.connect(name, socket)).await??;
    Ok(Box::new(stream))
}

/// Host part of `host:port` / `[v6]:port`, the TLS server name (SNI and certificate check).
fn tls_server_name(address: &str) -> &str {
    address.rsplit_once(':').map_or(address, |(h, _)| h).trim_start_matches('[').trim_end_matches(']')
}

#[allow(dead_code)]
pub struct StratumHandler {
    log_handler: JoinHandle<()>,
    /// Owns the write-half forwarder for this concrete TCP connection.  Detached
    /// inference publishers may outlive a reconnect and retain a Sender clone;
    /// aborting this task on Drop closes the old socket/receiver so those stale
    /// publishers can only update the process-global result, never write to the
    /// superseded pool session.
    sink_handler: JoinHandle<()>,

    //client: Framed<TcpStream, NewLineJsonCodec>,
    send_channel: Sender<StratumLine>,
    stream: Pin<Box<dyn Stream<Item = Result<StratumLine, NewLineJsonCodecError>>>>,
    miner_address: String,
    pool_password: String,
    mine_when_not_synced: bool,
    block_template_ctr: Arc<AtomicU16>,

    target_pool: Uint256,
    target_real: Uint256,
    /// keryx-stratum-v3: the current job's own compact block target, when the pool sends
    /// one. `None` on a v2 pool, which keeps the pool target verbatim (see effective_target).
    block_bits: Option<u32>,
    nonce_mask: u64,
    nonce_fixed: u64,
    extranonce: Option<String>,
    last_stratum_id: Arc<AtomicU32>,

    shares_stats: Arc<ShareStats>,
    proof_encoding: Arc<ProofEncoding>,
    /// Latest job ids from the pool, newest last: a share is sent only for one of them
    /// (upstream first-contact ffa6bab).
    recent_jobs: Arc<std::sync::Mutex<VecDeque<String>>>,
    block_channel: Sender<BlockSeed>,
    block_handle: BlockHandle,
    /// Signalled when the pool connection's WRITE side dies (the socket-sink
    /// forwarder ends, or a share submit fails). The read loop (`listen`) is
    /// otherwise blind to a half-open socket and would block forever on
    /// `try_next()` while every found share fails with "channel closed" — the
    /// "0 pool hashrate until restart" bug. `listen` selects on this to bail out
    /// and let main's reconnect loop re-establish + re-subscribe.
    conn_dead: Arc<Notify>,

    /// IPFS Kubo API URL for uploading inference results (e.g. "http://127.0.0.1:5001").
    ipfs_url: String,
    /// Task dispatched by the bridge for the current mining job (None = no AiRequest in job).
    current_task_slot: Arc<Mutex<Option<CurrentTask>>>,
    /// Completed inferences: stable_id → base58 CIDv0 string (persists across block changes).
    inference_cache: InferenceCache,
    /// Miner-telemetry (mining.hello/mining.telemetry, v0.7.0). Best-effort/non-fatal: starts true;
    /// flips false for the session if the pool rejects `mining.hello`/`mining.telemetry` with error
    /// 20 (method not supported) — after which we stop sending and just keep mining.
    telemetry_on: bool,
    /// Outstanding telemetry request ids (hello + each telemetry) awaiting a pool ack/err, so an
    /// error-20 reply can be attributed to telemetry (not mistaken for a rejected share) and a
    /// success ack doesn't log a spurious "ignoring result".
    telemetry_req_ids: HashSet<u32>,
    /// Ids of our `mining.ai_response` lines, so the pool's ack is never mistaken for a share
    /// result (or counted as a rejected share). Bounded like `telemetry_req_ids`.
    ai_response_ids: HashSet<u32>,
    /// Process start, for the telemetry `uptime_s` field.
    start_time: std::time::Instant,
    /// The last model-id set announced to the pool via `mining.declare_capabilities`. Declare is
    /// re-sent whenever `loaded_model_ids()` differs from this (a model finishing its load, or
    /// `--tier auto` swapping in a bigger model), so the pool ALWAYS knows what a rig serves the
    /// moment it can serve it. Empty until the first successful declare. Fixes the race where a rig
    /// authorized before its model was ready declared `models:[]` and never re-announced.
    /// None until this connection has sent its first declaration. `Some(vec![])` is meaningful:
    /// it explicitly clears capability state retained by a bridge across reconnects.
    /// H18 (upstream "Use job DAA for Stratum trace model selection"): the announcement also holds
    /// the trace model and its tier AT THE LAST JOB'S DAA, so the declaration is refreshed when the
    /// first job arrives and when a lineup gate (H18) changes which model is traced.
    declared: Option<ModelAnnouncement>,
    /// When we last SENT a `mining.declare_capabilities` (regardless of change). The declaration is a
    /// fire-and-forget notification with no pool ACK, so a single one lost to a race (pool not yet
    /// ready to associate it with the worker) or a bridge/registry reset would leave the pool showing
    /// `declared=[]` forever — the rig then mines a tier it is never asked to serve → strikes. We
    /// therefore RE-declare the current serveable set periodically, not just on change, so the pool
    /// self-heals. `None` until the first declare.
    last_declare_at: Option<std::time::Instant>,
    /// Generation token for process-wide display state; stale detached handlers cannot overwrite
    /// the status of a newer pool connection.
    runtime_generation: u64,
    /// Id of this connection's `mining.subscribe` and whether the pool has answered it.
    subscribe_id: Option<u32>,
    subscribe_answered: bool,
    /// The subscribe carried `keryx.notify_encoding=zstd`.
    notify_zstd_asked: bool,
    /// Undecodable zstd job headers in a row on this connection.
    notify_zstd_bad: u32,
    /// zstd job headers decoded on this connection (the first one is logged).
    notify_zstd_seen: u64,
}

#[async_trait(?Send)]
impl Client for StratumHandler {
    async fn register(&mut self) -> Result<(), Error> {
        let mut id = { Some(self.last_stratum_id.fetch_add(1, Ordering::SeqCst)) };
        let user_agent = format!("{}/{}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
        // Ask for zstd-compressed job headers unless that is switched off or this pool failed at
        // it earlier in this process. A pool that does not know the request ignores it.
        self.subscribe_id = id;
        self.subscribe_answered = false;
        self.notify_zstd_asked = notify_zstd_wanted(&self.proof_encoding.pool);
        let subscribe = if self.notify_zstd_asked {
            MiningSubscribe::MiningSubscribeOptions3((
                user_agent,
                KERYX_STRATUM_DAA_CAPABILITY.into(),
                format!("{}={}", NOTIFY_ENCODING_KEY, NOTIFY_ENCODING_ZSTD),
            ))
        } else {
            MiningSubscribe::MiningSubscribeOptions((user_agent, KERYX_STRATUM_DAA_CAPABILITY.into()))
        };
        self.send_channel
            .send(StratumLine {
                id,
                payload: StratumLinePayload::StratumCommand(StratumCommand::Subscribe(subscribe)),
                jsonrpc: None,
                error: None,
            })
            .await?;
        id = Some(self.last_stratum_id.fetch_add(1, Ordering::SeqCst));

        // Always authorize with the configured mining address. (The devfund
        // address-swap cycle was removed — see docs/devfund-removed.md.)
        let pay_address = self.miner_address.clone();
        self.send_channel
            .send(StratumLine {
                id,
                payload: StratumLinePayload::StratumCommand(StratumCommand::Authorize((
                    pay_address.clone(),
                    self.pool_password.clone(),
                ))),
                jsonrpc: None,
                error: None,
            })
            .await?;

        // Declare loaded SLM models so the bridge can challenge with the right model. If no model is
        // ready yet (still loading/streaming into VRAM at authorize time), this is a no-op here and
        // the declare is re-attempted on every `mining.notify` — so the pool learns what this rig
        // serves the instant the model is ready, not just if it happened to be ready at authorize.
        self.declare_capabilities_if_changed().await?;

        // Miner telemetry (v0.7.0): STATIC rig identity, sent ONCE. Best-effort & non-fatal — if the
        // pool doesn't support it, it replies error 20 (handled in handle_message → telemetry_on=false
        // for the session); a send failure just skips telemetry. NEVER blocks/aborts mining.
        if self.telemetry_on {
            let loaded_model = keryx_miner::pom::active_index().map(|(_index, tier)| {
                let mid = keryx_miner::slm::loaded_model_ids().first().map(hex::encode).unwrap_or_default();
                (*tier, mid)
            });
            let hello = keryx_miner::telemetry::build_hello(loaded_model);
            let id = self.last_stratum_id.fetch_add(1, Ordering::SeqCst);
            self.telemetry_req_ids.insert(id);
            if self
                .send_channel
                .send(StratumLine {
                    id: Some(id),
                    payload: StratumLinePayload::StratumCommand(StratumCommand::MiningHello((hello,))),
                    jsonrpc: None,
                    error: None,
                })
                .await
                .is_err()
            {
                self.telemetry_on = false;
            }
        }
        Ok(())
    }

    async fn listen(&mut self, miner: &mut MinerManager) -> Result<(), Error> {
        info!("Waiting for stuff");
        // A half-open pool socket (peer vanished without RST/FIN) leaves the read
        // half blocked on try_next() forever while the write half is dead — every
        // found share then fails to submit and pool hashrate reads 0 until a manual
        // restart. Two backstops force a reconnect:
        //   1. conn_dead — fired the instant the write half dies (sink forwarder
        //      ends, or a submit can't be forwarded). Immediate detection.
        //   2. IDLE_TIMEOUT — no pool message at all for this long. Covers the
        //      case where writes still buffer into a dead socket (no write error)
        //      but the peer never responds. A live keryx pool sends job/notify and
        //      ACKs our frequent share submits well inside this window.
        let idle_secs: u64 = std::env::var("KERYX_POOL_IDLE_TIMEOUT")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(120);
        let idle_timeout = Duration::from_secs(idle_secs);
        //   3. JOB watchdog — the idle_timeout above resets on ANY pool message (vardiff,
        //      keepalives, share ACKs), so a connection that keeps chattering but stops delivering
        //      block templates wedges the miner (GPUs idle, zero accepted shares) WITHOUT tripping
        //      it. Observed live: a rig ran ~15 h "alive" at 0 % GPU while the pool sent no jobs and
        //      the hashrate counter kept ticking. `block_template_ctr` advances on every MiningNotify;
        //      if it stops advancing for this long, force a reconnect. Env: KERYX_POOL_JOB_TIMEOUT.
        let job_secs: u64 =
            std::env::var("KERYX_POOL_JOB_TIMEOUT").ok().and_then(|s| s.parse().ok()).filter(|&n| n > 0).unwrap_or(300);
        let job_ctr = self.block_template_ctr.clone();
        let mut last_ctr = job_ctr.load(Ordering::SeqCst);
        let mut last_job_at = std::time::Instant::now();
        let mut job_watch = tokio::time::interval(Duration::from_secs(30));
        job_watch.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Failover switch check (opt-in): a slow ticker that returns cleanly if the failover
        // controller has picked a different pool. No-op when no backup is configured (inert flag).
        let mut switch_watch = tokio::time::interval(Duration::from_secs(3));
        switch_watch.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        // Telemetry sender (v0.7.0): periodic mining.telemetry. Interval from KERYX_TELEMETRY_INTERVAL
        // (default 120s, min 30s). The first tick fires immediately and is skipped (hello already
        // carried the static block; the first metrics go out one interval in). Inert while
        // telemetry_on is false (disabled, or the pool answered mining.hello with error 20).
        let mut telemetry_watch = tokio::time::interval(Duration::from_secs(keryx_miner::telemetry::interval_secs()));
        telemetry_watch.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        telemetry_watch.tick().await; // consume the immediate first tick
        let conn_dead = self.conn_dead.clone();
        loop {
            tokio::select! {
                biased;
                _ = conn_dead.notified() => {
                    return Err("pool connection write side died (submit failed) — reconnecting".into());
                }
                _ = switch_watch.tick() => {
                    if pool_switch_requested() {
                        return Err("failover: switching to a different pool".into());
                    }
                }
                _ = telemetry_watch.tick() => {
                    // Best-effort periodic metrics. Runs after the tick future resolves (the
                    // stream future is dropped by then), so borrowing &mut self here is fine —
                    // same pattern as handle_message. Never returns Err (telemetry is non-fatal).
                    if self.telemetry_on {
                        self.send_telemetry(miner).await;
                    }
                }
                _ = job_watch.tick() => {
                    // Records of answers the pool gave no verdict on (upstream: after the
                    // keepalive timeout; here the connection's silence limit).
                    release_unanswered_record_uploads(idle_timeout);
                    let now_ctr = job_ctr.load(Ordering::SeqCst);
                    if now_ctr != last_ctr {
                        last_ctr = now_ctr;
                        last_job_at = std::time::Instant::now();
                    } else if last_job_at.elapsed() >= Duration::from_secs(job_secs) {
                        return Err(format!("no new job for {}s (pool connection delivering no work) — reconnecting", job_secs).into());
                    }
                }
                res = tokio::time::timeout(idle_timeout, self.stream.try_next()) => {
                    match res {
                        Err(_elapsed) => {
                            return Err(format!("no pool message for {}s (connection stalled) — reconnecting", idle_timeout.as_secs()).into());
                        }
                        Ok(Ok(Some(msg))) => self.handle_message(msg, miner).await?,
                        // try_next() == Ok(None) is a clean end-of-stream: the pool
                        // closed the TCP connection (sent FIN with no data pending).
                        // It is NOT a malformed/empty JSON payload — the old wording
                        // ("stratum message payload is empty") alarmed operators over
                        // what is a routine pool-initiated disconnect + reconnect.
                        Ok(Ok(None)) => return Err("pool closed the connection (EOF) — reconnecting".into()),
                        Ok(Err(e)) => return Err(e.into()),
                    }
                }
            }
        }
    }

    fn get_block_channel(&self) -> Sender<BlockSeed> {
        self.block_channel.clone()
    }
}

impl StratumHandler {
    /// Announce the currently-ready SLM models to the pool via `mining.declare_capabilities`, but
    /// ONLY when the ready set has changed since the last announcement. Called at authorize AND on
    /// every `mining.notify` — so the moment a model finishes loading (or `--tier auto` swaps in a
    /// bigger one) the pool is told, without spamming an identical declaration each job. The pool
    /// MUST know what a rig serves as soon as it can serve it: a rig that authorized before its
    /// model was ready used to declare `models:[]` once and never correct it. Best-effort/non-fatal.
    async fn declare_capabilities_if_changed(&mut self) -> Result<(), Error> {
        // Declare only PROVEN-serveable models (passed the inference self-test / answered live), never
        // aspirationally: the pool must not route us a request for a tier we cannot actually serve.
        let announcement = ModelAnnouncement::new(
            keryx_miner::slm::serveable_model_ids(),
            LAST_DAA_SCORE.load(std::sync::atomic::Ordering::Relaxed),
        );
        let model_ids = &announcement.ids;
        // Avoid startup churn, but an explicit nonempty -> empty transition is essential: otherwise
        // the pool retains stale capabilities and continues assigning work/strikes after the last
        // serveable route disappears.
        // Re-declare when the set CHANGED, OR periodically even if unchanged. The declaration has no
        // pool ACK, so a single notification lost to a startup race or a pool-side registry reset
        // would otherwise leave `declared=[]` permanently — the rig mines a tier it is never asked to
        // serve, accruing inference strikes. Re-sending every REDECLARE_EVERY makes the pool
        // self-heal without spamming a declaration on every job.
        const REDECLARE_EVERY: std::time::Duration = std::time::Duration::from_secs(90);
        let stale = self.last_declare_at.map_or(true, |t| t.elapsed() >= REDECLARE_EVERY);
        // Upstream H18: "changed" covers the trace capability at the job DAA too, not only the ids.
        if self.declared.as_ref() == Some(&announcement) && !stale {
            return Ok(()); // unchanged and freshly declared — don't re-spam every job
        }
        info!(
            "OPoI: declaring {} model(s) to pool bridge ({})",
            model_ids.len(),
            model_ids.iter().map(|m| &m[..8.min(m.len())]).collect::<Vec<_>>().join(",")
        );
        self.send_channel
            .send(StratumLine {
                id: None,
                payload: StratumLinePayload::StratumCommand(StratumCommand::MiningDeclareCapabilities(
                    model_ids.clone(),
                )),
                jsonrpc: None,
                error: None,
            })
            .await?;
        self.declared = Some(announcement);
        self.last_declare_at = Some(std::time::Instant::now());
        Ok(())
    }

    pub async fn connect(
        address: String,
        tls: Option<TlsSettings>,
        miner_address: String,
        pool_password: String,
        mine_when_not_synced: bool,
        block_template_ctr: Option<Arc<AtomicU16>>,
        ipfs_url: String,
    ) -> Result<Box<Self>, Error> {
        info!("Connecting to {}", address);
        // The stored answer traces are read from disk now, not in front of the first answer:
        // with large traces on disk that load took seconds of the answer window.
        tokio::task::spawn_blocking(traces::warm);
        let proof_encoding = Arc::new(ProofEncoding::for_pool(&address));
        let runtime_generation = keryx_miner::runtime_stats::begin_connection(
            keryx_miner::runtime_stats::MiningMode::Pool,
            &address,
            ACTIVE_POOL.load(Ordering::Relaxed),
        );
        let connect_started = std::time::Instant::now();
        let socket = match TcpStream::connect(&address).await {
            Ok(socket) => socket,
            Err(error) => {
                keryx_miner::runtime_stats::connection_lost(runtime_generation, "Pool connection failed");
                return Err(error.into());
            }
        };
        keryx_miner::runtime_stats::connection_established(
            runtime_generation,
            Some(connect_started.elapsed().as_millis().min(u64::MAX as u128) as u64),
        );
        keryx_miner::runtime_stats::set_connection_inference_queue(
            runtime_generation,
            0,
            MAX_DETACHED_INFERENCE_TASKS,
        );

        // Keep the pool connection warm. Pools (and the NAT/firewalls between us)
        // drop connections that look idle; on a vardiff'd or high-diff rig we can
        // go minutes between `mining.submit` lines, so without keepalive traffic
        // the path can be torn down and we see a clean EOF (logged historically as
        // the misleading "stratum message payload is empty") followed by a full
        // reconnect/handshake every few minutes. SO_KEEPALIVE makes the kernel
        // emit probes on an otherwise-silent socket: it refreshes NAT/conntrack
        // state and detects a genuinely half-open peer quickly. Tunables let an
        // operator widen/narrow the cadence without a rebuild.
        //   - KERYX_TCP_KEEPALIVE_SECS=0 disables it entirely.
        //   - default: first probe after 45s idle, then every 15s.
        {
            let ka_idle: u64 =
                std::env::var("KERYX_TCP_KEEPALIVE_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(45);
            if ka_idle > 0 {
                let ka_intvl: u64 = std::env::var("KERYX_TCP_KEEPALIVE_INTERVAL_SECS")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or(15);
                let keepalive = socket2::TcpKeepalive::new()
                    .with_time(Duration::from_secs(ka_idle))
                    .with_interval(Duration::from_secs(ka_intvl));
                let sref = socket2::SockRef::from(&socket);
                if let Err(e) = sref.set_tcp_keepalive(&keepalive) {
                    warn!("could not enable TCP keepalive on the pool socket: {e}");
                }
                // Low-latency share submits: don't let Nagle hold back small frames.
                let _ = sref.set_nodelay(true);
            }
        }

        // stratum+ssl:// / stratum+tls:// (upstream v0.6.2): TLS over the tuned TCP socket; the line
        // codec runs unchanged on top of either stream.
        let socket: Box<dyn PoolIo> = match &tls {
            Some(settings) => match tls_wrap(socket, &address, settings).await {
                Ok(stream) => {
                    info!("TLS session established with {}", address);
                    stream
                }
                Err(error) => {
                    keryx_miner::runtime_stats::connection_lost(runtime_generation, "Pool TLS handshake failed");
                    return Err(error);
                }
            },
            None => Box::new(socket),
        };
        let client = Framed::new(socket, NewLineJsonCodec::new());
        let (send_channel, recv) = mpsc::channel::<StratumLine>(SEND_QUEUE_LEN);
        let (share_channel, share_recv) = mpsc::channel::<StratumLine>(SEND_QUEUE_LEN);
        let (sink, stream) = client.split();
        // Connection-death signal: when the socket-sink forwarder below ends
        // (the socket write half errored), or a submit can't be forwarded, fire
        // this so `listen` stops waiting on a dead read half and reconnects.
        let conn_dead = Arc::new(Notify::new());
        let sink_handler = {
            let cd = conn_dead.clone();
            tokio::spawn(async move {
                let _ = OutboundLanes { service: recv, shares: share_recv }.map(Ok).forward(sink).await;
                // forward() only returns on a sink (socket write) error/close.
                cd.notify_one();
            })
        };

        let share_state = SHARE_STATS.get_or_init(|| Arc::new(ShareStats::default())).clone();
        let last_stratum_id = Arc::new(AtomicU32::new(0));
        let current_task_slot: Arc<Mutex<Option<CurrentTask>>> = Arc::new(Mutex::new(None));
        let inference_cache: InferenceCache =
            Arc::new(Mutex::new(InferenceCacheInner { results: HashMap::new(), in_progress: HashSet::new() }));
        // H6 pool path: the POOL builds the coinbase and therefore signs the V2 AiResponse with its
        // OWN escrow key — the miner transmits the UNSIGNED answer (reqId + response_length) and no
        // longer holds a responder signer here. (Solo/grpc self-signing lives in grpc.rs.)
        let recent_jobs = Arc::new(std::sync::Mutex::new(VecDeque::new()));
        let (block_channel, block_handle) = Self::create_block_channel(
            share_channel,
            miner_address.clone(),
            last_stratum_id.clone(),
            share_state.clone(),
            proof_encoding.clone(),
            Arc::clone(&current_task_slot),
            Arc::clone(&inference_cache),
            conn_dead.clone(),
            Arc::clone(&recent_jobs),
        );
        Ok(Box::new(Self {
            log_handler: task::spawn(Self::log_shares(share_state.clone())),
            sink_handler,
            stream: Box::pin(stream),
            send_channel,
            miner_address,
            pool_password,
            mine_when_not_synced,
            block_template_ctr: block_template_ctr
                .unwrap_or_else(|| Arc::new(AtomicU16::new((thread_rng().next_u64() % 10_000u64) as u16))),
            target_pool: Default::default(),
            block_bits: None,
            target_real: Default::default(),
            nonce_mask: u64::MAX, // full nonce space until set_extranonce assigns a sub-range
            nonce_fixed: 0,
            extranonce: None,
            last_stratum_id,
            shares_stats: share_state,
            proof_encoding,
            block_channel,
            block_handle,
            conn_dead,
            ipfs_url,
            current_task_slot,
            inference_cache,
            telemetry_on: keryx_miner::telemetry::enabled(),
            telemetry_req_ids: HashSet::new(),
            ai_response_ids: HashSet::new(),
            start_time: std::time::Instant::now(),
            declared: None,
            last_declare_at: None,
            runtime_generation,
            subscribe_id: None,
            recent_jobs,
            subscribe_answered: false,
            notify_zstd_asked: false,
            notify_zstd_bad: 0,
            notify_zstd_seen: 0,
        }))
    }

    fn create_block_channel(
        send_channel: Sender<StratumLine>,
        miner_address: String,
        last_stratum_id: Arc<AtomicU32>,
        share_stats: Arc<ShareStats>,
        proof_encoding: Arc<ProofEncoding>,
        current_task_slot: Arc<Mutex<Option<CurrentTask>>>,
        inference_cache: InferenceCache,
        conn_dead: Arc<Notify>,
        recent_jobs: Arc<std::sync::Mutex<VecDeque<String>>>,
    ) -> (Sender<BlockSeed>, BlockHandle) {
        let (send, recv) = mpsc::channel::<BlockSeed>(1);

        let handle = tokio::spawn(async move {
            let mut recv_stream = ReceiverStream::new(recv);
            while let Some(seed) = recv_stream.next().await {
                let (nonce, job_id, pow_value, network_target, pom_proof, device_id, task_root) = match seed {
                    BlockSeed::PartialBlock { nonce, id, pow_value, network_target, pom_proof, device_id, task_root, .. } => {
                        (nonce, id, pow_value, network_target, pom_proof, device_id, task_root)
                    }
                    BlockSeed::FullBlock(_) => unreachable!(),
                };
                // Upstream first-contact ffa6bab: a share is sent only for one of the latest jobs;
                // one the pool has long moved on from would only come back as stale.
                if !job_is_recent(&recent_jobs, &job_id) {
                    log::debug!("Share for job {} not sent: the pool has moved on", job_id);
                    continue;
                }
                let is_block_candidate = is_pool_block_candidate(pow_value, network_target);
                let msg_id = last_stratum_id.fetch_add(1, Ordering::SeqCst);
                // Store the finding GPU alongside the job id so the accept/reject response (matched by
                // msg_id) can be attributed per-card.
                share_stats.shares_pending.lock().await.insert(msg_id, (job_id.clone(), device_id));
                share_timing::note_submit(msg_id, &job_id);
                keryx_miner::runtime_stats::record_share_submitted();
                let nonce_hex = format!("{:016x}", nonce);
                let opoi_tag = keryx_inference::tag_fixed(nonce);

                let daa_now = LAST_DAA_SCORE.load(std::sync::atomic::Ordering::Relaxed);

                // Phase 2: check the inference cache for the CURRENT task's answer, and capture the
                // reqId the pool dispatched so it can be echoed back on the submit. NOTE: we do NOT
                // require `ct.job_id == job_id` — at 10 BPS the task-carrying job has already rolled
                // over by the time a PoM share is found, so a job match would never hold and the
                // answer would never attach. The cache key stays `ct.task.stable_id` (handle_ai_task
                // copies reqId→stable_id), so we attach whenever the current task's answer is cached.
                let (result_opt, req_id, response_key): (Option<InferenceResult>, Option<String>, Option<String>) = {
                    let task_guard = current_task_slot.lock().await;
                    if let Some(ref ct) = *task_guard {
                        if !ct.task.stable_id.is_empty() {
                            let key = ai_task_cache_key(&ct.task);
                            let cache_guard = inference_cache.lock().await;
                            let res = cache_guard.results.get(&key).cloned();
                            let rid = if ct.task.req_id.is_empty() { None } else { Some(ct.task.req_id.clone()) };
                            (res, rid, Some(key))
                        } else {
                            (None, None, None)
                        }
                    } else {
                        (None, None, None)
                    }
                };

                // H6 service-bond era (pool path): at/after the PoM v3 gate, when an answer (CID)
                // exists AND the pool gave us a reqId, transmit the UNSIGNED answer data. The POOL —
                // which builds the coinbase — signs the V2 AiResponse with its own escrow key over
                // the exact 78 v1 bytes, so `response_length` (the miner's token count) MUST travel
                // on the wire, not be re-derived. Below the gate, or without a CID/reqId, fall
                // through to the plain 6-slot PoM submit.
                // Retry until an attached share is ACKed accepted. Merely writing a response onto a
                // stale/low-diff share does not serve the request.
                let response_already_accepted = if let Some(key) = response_key.as_ref() {
                    share_stats.ai_responses_accepted.lock().await.contains(key)
                } else {
                    false
                };
                let unsigned_response: Option<(String, u32)> = match (&result_opt, &req_id) {
                    (Some(res), Some(rid))
                        if daa_now >= keryx_miner::pom::pom_v3_activation_daa()
                            && !keryx_miner::pom::is_h14_era(daa_now)
                            && !response_already_accepted =>
                    {
                        Some((rid.clone(), res.response_length))
                    }
                    _ => None,
                };

                let line = if !pom_proof.is_empty() {
                    // PoM (post-fork): fixed 6-slot submit — proof always at params[5], CID-or-empty
                    // at params[4]. Matches POM_STRATUM_RECIPE.md (pool relays params[5] → RpcBlock
                    // .pomProof). Lowercase hex, or "b64:"+base64 when the pool offered it.
                    let proof_hex = proof_encoding.encode(msg_id, &pom_proof);
                    let cid = result_opt.as_ref().map(|r| r.cid_b58.clone()).unwrap_or_default();
                    if let Some((rid, response_length)) = &unsigned_response {
                        // H6 (unsigned): params[6]=reqId, params[7]=response_length. The POOL signs
                        // the V2 AiResponse with its own escrow key using EXACTLY this cid +
                        // response_length (the 78 v1 bytes) and matches it to reqId.
                        info!(
                            "PoM: submitting share with proof ({} B) + unsigned AiResponse (reqId={}, len={}) for job {}",
                            pom_proof.len(), rid, response_length, job_id
                        );
                        StratumLine {
                            id: Some(msg_id),
                            payload: StratumLinePayload::StratumCommand(StratumCommand::MiningSubmit(
                                MiningSubmit::MiningSubmitWithUnsignedResponse((
                                    miner_address.clone(),
                                    job_id,
                                    nonce_hex,
                                    opoi_tag,
                                    cid,
                                    proof_hex,
                                    rid.clone(),
                                    *response_length,
                                )),
                            )),
                            jsonrpc: None,
                            error: None,
                        }
                    } else {
                        info!(
                            "PoM: submitting share with proof ({} B, {} chars) for job {}",
                            pom_proof.len(),
                            proof_hex.len(),
                            job_id
                        );
                        // v4 (H15): a job that carried a block task submits the 7-tuple with the
                        // device's committed task_root so the pool can recompute the hashes; v3 jobs
                        // keep the 6-tuple.
                        let submit = match task_root {
                            Some(root) => MiningSubmit::MiningSubmitWithPomTask((
                                miner_address.clone(),
                                job_id,
                                nonce_hex,
                                opoi_tag,
                                cid,
                                proof_hex,
                                hex::encode(root),
                            )),
                            None => MiningSubmit::MiningSubmitWithPom((
                                miner_address.clone(),
                                job_id,
                                nonce_hex,
                                opoi_tag,
                                cid,
                                proof_hex,
                            )),
                        };
                        StratumLine {
                            id: Some(msg_id),
                            payload: StratumLinePayload::StratumCommand(StratumCommand::MiningSubmit(submit)),
                            jsonrpc: None,
                            error: None,
                        }
                    }
                } else if let Some(cid) = result_opt.map(|r| r.cid_b58) {
                    info!("OPoI Phase 2: submitting share with CID for job {}", job_id);
                    StratumLine {
                        id: Some(msg_id),
                        payload: StratumLinePayload::StratumCommand(StratumCommand::MiningSubmit(
                            MiningSubmit::MiningSubmitWithCID((
                                miner_address.clone(),
                                job_id,
                                nonce_hex,
                                opoi_tag,
                                cid,
                            )),
                        )),
                        jsonrpc: None,
                        error: None,
                    }
                } else {
                    StratumLine {
                        id: Some(msg_id),
                        payload: StratumLinePayload::StratumCommand(StratumCommand::MiningSubmit(
                            MiningSubmit::MiningSubmitWithTag((miner_address.clone(), job_id, nonce_hex, opoi_tag)),
                        )),
                        jsonrpc: None,
                        error: None,
                    }
                };

                if unsigned_response.is_some() {
                    if let Some(key) = response_key.as_ref() {
                        let mut pending = share_stats.ai_responses_pending.lock().await;
                        if pending.len() >= MAX_INFERENCE_CACHE_RESULTS {
                            if let Some(old) = pending.keys().next().copied() {
                                pending.remove(&old);
                            }
                        }
                        pending.insert(msg_id, key.clone());
                    }
                }
                let forward_result = send_channel.send(line).await;
                record_forwarded_pool_candidate(
                    &forward_result,
                    is_block_candidate,
                    device_id,
                    keryx_miner::runtime_stats::record_pool_block_candidate_found,
                );
                if forward_result.is_err() {
                    share_stats.shares_pending.lock().await.remove(&msg_id);
                    share_stats.ai_responses_pending.lock().await.remove(&msg_id);
                    keryx_miner::runtime_stats::record_share_abandoned();
                    // The socket-sink forwarder is gone → the connection's write
                    // half is dead. Signal `listen` to reconnect instead of
                    // silently dropping every future share.
                    warn!("Share submit could not be forwarded — pool connection write side is dead; triggering reconnect");
                    conn_dead.notify_one();
                    break;
                }
            }
        });
        (send, handle)
    }

    /// Send one `mining.telemetry` frame (dynamic per-GPU metrics + local share counters).
    /// Best-effort/non-fatal: a stats-lock miss or a send error just skips this tick.
    async fn send_telemetry(&mut self, miner: &mut MinerManager) {
        // Snapshot the miner's own per-device hashrate (std Mutex — extract + drop the guard BEFORE
        // any await; never hold it across the send).
        // (CUDA ordinal, H/s) per mined device — the ordinal comes from the worker label ("#N (..)")
        // so telemetry pairs each hashrate with its own card's sensors (see keryx_miner::gpu_map).
        let (total, per_gpu): (f64, Vec<(u32, f64)>) = match miner.stats().lock() {
            Ok(s) => (
                s.total_hashrate,
                s.devices
                    .iter()
                    .filter_map(|d| crate::gpu_health::ordinal_from_label(&d.label).map(|o| (o, d.hashrate)))
                    .collect(),
            ),
            Err(_) => return,
        };
        let acc = self.shares_stats.accepted.load(Ordering::SeqCst);
        let stale = self.shares_stats.stale.load(Ordering::SeqCst);
        let rej =
            self.shares_stats.low_diff.load(Ordering::SeqCst) + self.shares_stats.duplicate.load(Ordering::SeqCst);
        let uptime = self.start_time.elapsed().as_secs();
        let served: Vec<String> = keryx_miner::slm::serveable_model_ids().into_iter().map(hex::encode).collect();
        let obj = keryx_miner::telemetry::build_telemetry(uptime, total, &per_gpu, acc, rej, stale, &served);

        let id = self.last_stratum_id.fetch_add(1, Ordering::SeqCst);
        // Track for error-20 attribution; bound the set in case the pool never acks.
        if self.telemetry_req_ids.len() > 64 {
            self.telemetry_req_ids.clear();
        }
        self.telemetry_req_ids.insert(id);
        let _ = self
            .send_channel
            .send(StratumLine {
                id: Some(id),
                payload: StratumLinePayload::StratumCommand(StratumCommand::MiningTelemetry((obj,))),
                jsonrpc: None,
                error: None,
            })
            .await;
    }

    /// keryx-stratum-v3 → v2 normalisation. Absorbs the job's `block_bits` into `self` and
    /// rewrites the line into its v2 shape, so the (large) job-handling arms below stay
    /// version-agnostic and the v2 path is byte-identical to before on a v2 pool.
    fn absorb_v3_notify(&mut self, msg: StratumLine) -> StratumLine {
        use StratumCommand::MiningNotify as Notify;
        let StratumLine { id, payload: StratumLinePayload::StratumCommand(cmd), jsonrpc, error } = msg else {
            return msg;
        };
        let cmd = match cmd {
            Notify(MiningNotify::MiningNotifyWithTaskV3((jid, hash, time, daa, bits, task))) => {
                self.block_bits = Some(bits);
                Notify(MiningNotify::MiningNotifyWithTask((jid, hash, time, daa, task)))
            }
            Notify(MiningNotify::MiningNotifyShortV3((jid, hash, time, daa, bits))) => {
                self.block_bits = Some(bits);
                Notify(MiningNotify::MiningNotifyShortV2((jid, hash, time, daa)))
            }
            // A v2 job carries no block target — drop any stale one so we never apply a
            // previous job's bits to this one.
            other @ Notify(_) => {
                self.block_bits = None;
                other
            }
            other => other,
        };
        StratumLine { id, payload: StratumLinePayload::StratumCommand(cmd), jsonrpc, error }
    }

    async fn handle_message(&mut self, msg: StratumLine, miner: &mut MinerManager) -> Result<(), Error> {
        let msg = self.absorb_v3_notify(msg);
        // The pool's reply to our `mining.ai_response`, whatever its shape (true / false / null /
        // error), is never a share result and never a reason to drop the connection (upstream
        // checks it first too).
        if let (Some(rid), StratumLinePayload::StratumResult { result }) = (msg.id, &msg.payload) {
            if self.ai_response_ids.remove(&rid) {
                // Upstream first-contact ffa6bab: the trace record of an answer is sent once the
                // pool took the answer, and not at all for an answer it refused.
                let held = take_record_upload(rid);
                match (&msg.error, result) {
                    (None, StratumResult::Plain(Some(true))) => {
                        info!("AI response accepted by the pool");
                        if let Some((task_id, upload)) = held {
                            spawn_record_upload(&task_id, upload);
                        }
                    }
                    (err, _) => {
                        warn!("AI response not accepted by the pool: {:?}", err);
                        if let Some((task_id, _)) = held {
                            info!("AI request {:.16}: trace record not sent (answer rejected)", task_id);
                        }
                    }
                }
                return Ok(());
            }
        }
        match msg.clone() {
            StratumLine { id, payload, error: None, .. } => {
                match payload {
                    StratumLinePayload::StratumResult { result } if id.is_some() => {
                        match result {
                            StratumResult::Plain(Some(true)) | StratumResult::Eth((true, _)) => {
                                let rid = id.expect("We checked id is not none");
                                // Telemetry ack (mining.hello/mining.telemetry) — not a share.
                                if self.telemetry_req_ids.remove(&rid) {
                                    return Ok(());
                                }

                                self.proof_encoding.accepted(rid);
                                let pending = self.shares_stats.shares_pending.lock().await.remove(&rid);
                                if pending.is_some() {
                                    let (timing, summary) = share_timing::note_reply(rid, true, false);
                                    if let Some((age, reply)) = timing {
                                        log::debug!(
                                            "Share accepted: job age at submit {}, pool reply {} ms",
                                            age.map_or_else(|| "unknown".to_string(), |a| format!("{} ms", a)),
                                            reply
                                        );
                                    }
                                    if let Some(line) = summary {
                                        info!("{}", line);
                                    }
                                }
                                if let Some((_jobid, device_id)) = pending {
                                    let delivered_inference = if let Some(req_id) =
                                        self.shares_stats.ai_responses_pending.lock().await.remove(&rid)
                                    {
                                        let mut accepted = self.shares_stats.ai_responses_accepted.lock().await;
                                        if accepted.len() >= MAX_INFERENCE_CACHE_RESULTS {
                                            accepted.clear();
                                        }
                                        // Several shares can carry the same response before the
                                        // first ACK arrives. Count delivery once per response key.
                                        accepted.insert(req_id)
                                    } else {
                                        false
                                    };
                                    self.shares_stats.accepted.fetch_add(1, Ordering::SeqCst);
                                    if let Some(device_id) = device_id {
                                        crate::pow::record_share_accepted(device_id);
                                    }
                                    keryx_miner::runtime_stats::record_share_accepted(device_id);
                                    if delivered_inference {
                                        keryx_miner::runtime_stats::record_inference_delivered();
                                    }
                                    if let Some(device_id) = device_id {
                                        info!("Share accepted (GPU{})", device_id);
                                    } else {
                                        info!("Share accepted");
                                    }
                                } else {
                                    log::debug!("{:?} (Last: {})", msg.clone(), self.last_stratum_id.load(Ordering::SeqCst));
                                }
                                Ok(())
                            }
                            StratumResult::Subscribe((ref subscriptions, ref extranonce, ref nonce_size)) => {
                                if !self.subscribe_answered {
                                    self.subscribe_answered = true;
                                    note_subscribe_outcome(&self.proof_encoding.pool, self.notify_zstd_asked, true);
                                }
                                self.proof_encoding.absorb_subscribe(subscriptions);
                                if self.notify_zstd_asked {
                                    if subscriptions.iter().any(|(k, v)| k == NOTIFY_ENCODING_KEY && v == NOTIFY_ENCODING_ZSTD) {
                                        info!("Pool sends zstd-compressed job headers ({}={}).", NOTIFY_ENCODING_KEY, NOTIFY_ENCODING_ZSTD);
                                    } else {
                                        log::debug!("Pool did not confirm {}; job headers stay plain hex.", NOTIFY_ENCODING_KEY);
                                    }
                                }
                                self.set_extranonce(extranonce.as_str(), nonce_size)
                                /*for (name, value) in _subscriptions {
                                    match name.as_str() {
                                        "mining.set_difficulty" => {self.set_difficulty(&f32::from_str(value.as_str())?)?;},
                                        _ => {warn!("Ignored {} (={})", name, value);}
                                    }
                                }
                                Ok(())*/
                            }
                            other => {
                                // A non-true result without an error object (e.g. `false` / `null`).
                                // For a pending share that is a rejection; anything else is a reply we
                                // cannot attribute. Neither is a reason to drop the connection.
                                let rid = id.expect("We checked id is not none");
                                self.telemetry_req_ids.remove(&rid);
                                let encoded = self.proof_encoding.answered(rid);
                                if let Some((jobid, device_id)) = self.shares_stats.shares_pending.lock().await.remove(&rid) {
                                    self.shares_stats.ai_responses_pending.lock().await.remove(&rid);
                                    if let Some(enc) = encoded {
                                        self.proof_encoding.rejected(enc, &ErrorCode::Unknown, &format!("{:?}", other));
                                    }
                                    if let Some(device_id) = device_id {
                                        crate::pow::record_share_rejected(device_id);
                                    }
                                    self.shares_stats.rejected_other.fetch_add(1, Ordering::SeqCst);
                                    keryx_miner::runtime_stats::record_share_rejected(
                                        keryx_miner::runtime_stats::ShareRejectKind::Other,
                                        device_id,
                                    );
                                    warn!("Share not accepted by pool (Job id: {}): result {:?}", jobid, other);
                                } else {
                                    warn!("Ignoring unmatched pool result for id {}: {:?}", rid, other);
                                }
                                Ok(())
                            }
                        }
                    }
                    StratumLinePayload::StratumCommand(command) => {
                        if let StratumCommand::MiningNotify(ref notify) = command {
                            share_timing::note_job(notify.job_id());
                            note_recent_job(&self.recent_jobs, notify.job_id());
                        }
                        match command {
                        StratumCommand::SetExtranonce(SetExtranonce::SetExtranoncePlain((
                            ref extranonce,
                            ref nonce_size,
                        ))) => self.set_extranonce(extranonce.as_str(), nonce_size),
                        StratumCommand::MiningSetDifficulty((ref difficulty,)) => self.set_difficulty(difficulty),
                        // keryx-stratum-v4 (H15): the pool ships the FULL template header (hex) + a
                        // window-seed hex; the miner decodes the header, commits a task_root, hashes
                        // the pre-PoW itself, and submits the 7-tuple. No AiRequest task on this path.
                        StratumCommand::MiningNotify(MiningNotify::MiningNotifyV4((
                            id,
                            header_hex,
                            timestamp,
                            daa_score,
                            bits,
                            window_seed_hex,
                        ))) => {
                            self.block_template_ctr
                                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| Some((v + 1) % 10_000))
                                .unwrap();
                            self.block_bits = Some(bits);
                            keryx_miner::runtime_stats::record_job(
                                self.runtime_generation,
                                Some(daa_score),
                                None,
                                crate::target::network_difficulty_from_compact_target(bits),
                            );
                            keryx_miner::slm::advance_lineup_if_due(daa_score);
                            LAST_DAA_SCORE.store(daa_score, std::sync::atomic::Ordering::Relaxed);
                            if !keryx_miner::slm::has_proven_serveable_model() {
                                keryx_miner::slm::warn_not_ready("mining suspended (no inference = no mining)");
                                self.declare_capabilities_if_changed().await?;
                                return miner.process_block(None).await;
                            }
                            self.declare_capabilities_if_changed().await?;
                            let header_bytes = match decode_notify_header(&header_hex) {
                                Ok((bytes, compressed)) => {
                                    self.notify_zstd_bad = 0;
                                    if compressed {
                                        self.notify_zstd_seen += 1;
                                        if self.notify_zstd_seen == 1 {
                                            info!(
                                                "Job headers arrive zstd-compressed: first one {} bytes on the wire instead of {} as hex.",
                                                header_hex.len(),
                                                bytes.len() * 2
                                            );
                                        }
                                    }
                                    bytes
                                }
                                Err(NotifyHeaderError::Hex(e)) => {
                                    warn!("v4 mining.notify header is not hex ({e}); job skipped");
                                    return miner.process_block(None).await;
                                }
                                Err(NotifyHeaderError::Zstd(e)) => {
                                    self.notify_zstd_bad += 1;
                                    if self.notify_zstd_bad >= NOTIFY_ZSTD_BAD_LIMIT {
                                        // The pool keeps sending headers this miner cannot read: stop
                                        // asking this pool for them and reconnect, which brings hex back.
                                        list_pool(&NOTIFY_ZSTD_REFUSED_BY, &self.proof_encoding.pool);
                                        warn!(
                                            "v4 notify zstd header undecodable {} times in a row ({e}); reconnecting without zstd job headers for this pool.",
                                            self.notify_zstd_bad
                                        );
                                        return Err("pool sent undecodable zstd job headers".into());
                                    }
                                    warn!("v4 notify zstd header undecodable ({e}); job skipped");
                                    return miner.process_block(None).await;
                                }
                            };
                            let mut header = match <crate::proto::RpcBlockHeader as prost::Message>::decode(header_bytes.as_slice()) {
                                Ok(h) => h,
                                Err(e) => {
                                    warn!("v4 mining.notify header does not decode ({e}); job skipped");
                                    return miner.process_block(None).await;
                                }
                            };
                            let window_seed: Option<[u8; 32]> = match window_seed_hex.as_str() {
                                "" => None,
                                s => {
                                    let mut seed = [0u8; 32];
                                    match hex::decode_to_slice(s, &mut seed) {
                                        Ok(()) => Some(seed),
                                        Err(e) => {
                                            warn!("v4 window seed is not 32-byte hex ({e}); job skipped");
                                            return miner.process_block(None).await;
                                        }
                                    }
                                }
                            };
                            // Block task (H15): the task_root is PER DEVICE (each GPU traces the window
                            // task on its own tier model), so it is NOT set here. The job carries the
                            // header + window seed; each grinding worker calls block_task::task_for and
                            // commits its own root with State::with_task_root before it walks. Post-gate
                            // a device without a task idles instead of mining a root-less (invalid) job.
                            header.task_root = String::new();
                            let task_root: Option<[u8; 32]> = None;
                            if keryx_miner::pom::is_block_task_era(daa_score) {
                                match (keryx_verifiable_inference::block_task::window(daa_score), header.parents.first(), window_seed) {
                                    (Some(w), Some(p0), Some(seed)) => {
                                        keryx_miner::block_task::set_seed(w, &keryx_miner::block_task::parents_key(&p0.parent_hashes), seed);
                                    }
                                    _ => {
                                        static NO_TASK_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                                        if !NO_TASK_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                                            warn!("Block task: the pool sends post-gate jobs without a window seed — no block can be valid on them; such jobs are skipped");
                                        }
                                        return miner.process_block(None).await;
                                    }
                                }
                            }
                            // H15 debug: the pre-PoW hash this miner will seed the walk from, for
                            // field-by-field replay against the pool verifier (same header + task_root).
                            {
                                let mut hh = crate::pow::HeaderHasher::new();
                                crate::pow::serialize_header(&mut hh, &header, true);
                                let pph = hh.finalize();
                                log::debug!(
                                    "v4 job {}: daa {} bits {} blue_work {:?} parents_levels {} task_root {} pre_pow {}",
                                    id,
                                    daa_score,
                                    bits,
                                    header.blue_work,
                                    header.parents.len(),
                                    if header.task_root.is_empty() { "-" } else { header.task_root.as_str() },
                                    hex::encode(pph.to_le_bytes())
                                );
                            }
                            return miner
                                .process_block(Some(PartialBlock {
                                    id,
                                    header_hash: [0; 4],
                                    timestamp,
                                    daa_score,
                                    nonce: 0,
                                    target: self.effective_target(),
                                    nonce_mask: self.nonce_mask,
                                    nonce_fixed: self.nonce_fixed,
                                    pow_value: None,
                                    network_target: crate::target::network_target_from_compact_target(bits),
                                    pom_proof: Vec::new(),
                                    device_id: None,
                                    header: Some(Box::new(header)),
                                    task_root,
                                }))
                                .await;
                        }
                        // Phase 2 OPoI: bridge dispatches an AiRequest task alongside the block.
                        StratumCommand::MiningNotify(MiningNotify::MiningNotifyWithTask((
                            id,
                            header_hash,
                            timestamp,
                            daa_score,
                            task_json,
                        ))) => {
                            self.block_template_ctr
                                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| Some((v + 1) % 10_000))
                                .unwrap();
                            keryx_miner::runtime_stats::record_job(
                                self.runtime_generation,
                                Some(daa_score),
                                None,
                                self.block_bits.and_then(crate::target::network_difficulty_from_compact_target),
                            );
                            // OPoI v2 hardfork: advance the served lineup when the chain crosses H.
                            // Upstream drives this from the solo grpc job loop (grpc.rs); stratum is
                            // OUR job source, so the swap MUST be driven here or the v2 (uncensored)
                            // models never load and post-fork PoM-PoW has no weights resident.
                            keryx_miner::slm::advance_lineup_if_due(daa_score);
                            LAST_DAA_SCORE.store(daa_score, std::sync::atomic::Ordering::Relaxed);
                            // H15: a header-less (v3) job at/after the block-task gate can never become a
                            // valid block — the task_root must be in the header this miner hashes. Only a
                            // v4 notify carries the header + window seed; skip the job instead of
                            // walking (and submitting) something the node must reject.
                            if keryx_miner::pom::is_block_task_era(daa_score) {
                                warn_v3_job_past_gate(daa_score);
                                return miner.process_block(None).await;
                            }
                            // OPoI hard gate (mirrors solo grpc.rs): no models ready = no mining.
                            // Keryx core invariant — no inference, no PoW.
                            if !keryx_miner::slm::has_proven_serveable_model() {
                                keryx_miner::slm::warn_not_ready("mining suspended (no inference = no mining)");
                                self.declare_capabilities_if_changed().await?;
                                return miner.process_block(None).await;
                            }
                            // Models are ready and we are about to mine — make sure the pool knows
                            // which models this rig serves (re-declares only if the set changed).
                            self.declare_capabilities_if_changed().await?;
                            // The task arrives as a JSON object (locked contract); a legacy
                            // double-encoded JSON string is unwrapped so handle_ai_task's
                            // `from_str` sees the object either way.
                            let task_json = match task_json {
                                serde_json::Value::String(s) => s,
                                other => other.to_string(),
                            };
                            // H14 (upstream cd2bbbc): the task path answers in plaintext over IPFS and
                            // the pool signs a body-less AiResponse — from the private-inference gate a
                            // request is a sealed envelope only the pool's escrow key opens, and the
                            // answer must travel sealed inline. A v3 pool dispatches `mining.ai_request`
                            // instead; a legacy task past the gate is ignored and the job mined normally.
                            let inference_started = if keryx_miner::pom::is_h14_era(daa_score) {
                                warn_legacy_task_past_gate(daa_score);
                                *self.current_task_slot.lock().await = None;
                                false
                            } else {
                                self.handle_ai_task(task_json, miner).await
                            };
                            if inference_started {
                                // PoW already paused inside handle_ai_task — do NOT feed a new
                                // block template or the GPU immediately resumes hashing.
                                Ok(())
                            } else {
                                miner
                                    .process_block(Some(PartialBlock {
                                        id,
                                        header_hash,
                                        timestamp,
                                        daa_score,
                                        nonce: 0,
                                        target: self.effective_target(),
                                        nonce_mask: self.nonce_mask,
                                        nonce_fixed: self.nonce_fixed,
                                        pow_value: None,
                                        network_target: self
                                            .block_bits
                                            .and_then(crate::target::network_target_from_compact_target),
                                        pom_proof: Vec::new(),
                                        device_id: None,
                                        header: None,
                                        task_root: None,
                                    }))
                                    .await
                            }
                        }
                        StratumCommand::MiningNotify(MiningNotify::MiningNotifyShortV2((
                            id,
                            header_hash,
                            timestamp,
                            daa_score,
                        ))) => {
                            self.block_template_ctr
                                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| Some((v + 1) % 10_000))
                                .unwrap();
                            keryx_miner::runtime_stats::record_job(
                                self.runtime_generation,
                                Some(daa_score),
                                None,
                                self.block_bits.and_then(crate::target::network_difficulty_from_compact_target),
                            );
                            // OPoI v2 hardfork: advance the served lineup when the chain crosses H.
                            // Stratum is our job source (upstream drives this from solo grpc.rs), so the
                            // swap MUST happen here or post-fork PoM-PoW has no v2 weights resident.
                            keryx_miner::slm::advance_lineup_if_due(daa_score);
                            LAST_DAA_SCORE.store(daa_score, std::sync::atomic::Ordering::Relaxed);
                            // H15: a header-less (v3) job at/after the block-task gate can never become a
                            // valid block — the task_root must be in the header this miner hashes. Only a
                            // v4 notify carries the header + window seed; skip the job instead of
                            // walking (and submitting) something the node must reject.
                            if keryx_miner::pom::is_block_task_era(daa_score) {
                                warn_v3_job_past_gate(daa_score);
                                return miner.process_block(None).await;
                            }
                            // OPoI hard gate (mirrors solo grpc.rs): no models ready = no mining.
                            // Keryx core invariant — no inference, no PoW.
                            if !keryx_miner::slm::has_proven_serveable_model() {
                                keryx_miner::slm::warn_not_ready("mining suspended (no inference = no mining)");
                                self.declare_capabilities_if_changed().await?;
                                return miner.process_block(None).await;
                            }
                            // Models ready + about to mine — keep the pool's view of served models current.
                            self.declare_capabilities_if_changed().await?;
                            // No AiRequest in this job — clear the task slot.
                            *self.current_task_slot.lock().await = None;
                            miner
                                .process_block(Some(PartialBlock {
                                    id,
                                    header_hash,
                                    timestamp,
                                    daa_score,
                                    nonce: 0,
                                    target: self.effective_target(),
                                    nonce_mask: self.nonce_mask,
                                    nonce_fixed: self.nonce_fixed,
                                    pow_value: None,
                                    network_target: self
                                        .block_bits
                                        .and_then(crate::target::network_target_from_compact_target),
                                    pom_proof: Vec::new(),
                                    device_id: None,
                                    header: None,
                                    task_root: None,
                                }))
                                .await
                        }
                        StratumCommand::MiningNotify(MiningNotify::MiningNotifyShort((id, header_hash, timestamp))) => {
                            self.block_template_ctr
                                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| Some((v + 1) % 10_000))
                                .unwrap();
                            // Authoritative per-job DAA. The keryx H6 pool has no daa_score field in
                            // the plain Short notify but embeds the DAA in the jobId as `<rand8>_<daa>`
                            // (see job_id_daa). Parse it and use it directly so the PoM/v3 gates and the
                            // seed/pow salts match the node byte-for-byte. Fall back to the historical
                            // LAST_DAA_SCORE/POOL_FORCED_POM flooring only when the jobId carries no
                            // numeric suffix (older Short-only pools).
                            let daa_score = if let Some(daa) = job_id_daa(&id) {
                                // Drive the OPoI lineup swap here (stratum is our job source), same as
                                // the ShortV2/WithTask paths, and remember it for any later suffix-less job.
                                keryx_miner::slm::advance_lineup_if_due(daa);
                                LAST_DAA_SCORE.store(daa, std::sync::atomic::Ordering::Relaxed);
                                daa
                            } else {
                                // Short stratum notify carries no daa_score; pin it to the
                                // current salt era so the host generates the right matrix.
                                // Post-relaunch the chain is on SALT v4. Inherit the last
                                // real daa (from WithTask/ShortV2) so post-fork PoM still
                                // activates on Short-only pools; floor at SALT-v4 era.
                                let base = LAST_DAA_SCORE
                                    .load(std::sync::atomic::Ordering::Relaxed)
                                    .max(crate::pow::heavy_hash::POW_SALT_V4_ACTIVATION_DAA);
                                // If the pool told us the fork is active (POOL_FORCED_POM), floor at
                                // the CURRENT frontier — H10, the one-way cSHAKE seed gate. Every
                                // earlier gate (H2 38.95M, H3/level 43.45M, H4 54.766M) is a frozen
                                // frontier the network is permanently past, and H10 (87.36M)
                                // dominates all of them, so one max replaces the whole chain.
                                //
                                // This was a LATENT 100%-REJECT BUG: the old chain topped out at
                                // h4_activation_daa() = 54.766M, which is BELOW the H10 gate. On a
                                // Short-only pool/proxy that sends no daa_score, the miner floored
                                // at 54.766M, `is_h10_seed_era()` returned false, and it ground the
                                // OLD reversible v4 seed — so the verifier rejected EVERY share
                                // (BadTilePath), exactly the v0.12.0 failure mode. Flooring at the
                                // H10 gate makes a suffix-less pool mine the correct one-way seed.
                                // (`h10_activation_daa()` honours KERYX_POM_H10_ACTIVATION_DAA, so
                                // staging against a pre-H10 testnet still works.)
                                if POOL_FORCED_POM.load(std::sync::atomic::Ordering::Relaxed) {
                                    // Same reasoning one frontier later: once the mainnet H14 ETA has
                                    // passed (clock re-read per job — never before it, so the pre-gate
                                    // path is unchanged) a DAA-less job is floored at the H14 gate, or
                                    // a suffix-less pool would grind H10 seeds forever after the fork.
                                    let floor = if keryx_miner::models::h14_eta_passed_by_clock() {
                                        keryx_miner::pom::private_inference_activation_daa()
                                    } else {
                                        keryx_miner::pom::h10_activation_daa()
                                    };
                                    base.max(floor)
                                } else {
                                    base
                                }
                            };
                            keryx_miner::runtime_stats::record_job(
                                self.runtime_generation,
                                Some(daa_score),
                                None,
                                self.block_bits.and_then(crate::target::network_difficulty_from_compact_target),
                            );
                            // H15: a header-less (v3) job at/after the block-task gate can never become a
                            // valid block — the task_root must be in the header this miner hashes. Only a
                            // v4 notify carries the header + window seed; skip the job instead of
                            // walking (and submitting) something the node must reject.
                            if keryx_miner::pom::is_block_task_era(daa_score) {
                                warn_v3_job_past_gate(daa_score);
                                return miner.process_block(None).await;
                            }
                            // OPoI hard gate (mirrors solo grpc.rs): no models ready = no mining.
                            // Keryx core invariant — no inference, no PoW.
                            if !keryx_miner::slm::has_proven_serveable_model() {
                                keryx_miner::slm::warn_not_ready("mining suspended (no inference = no mining)");
                                self.declare_capabilities_if_changed().await?;
                                return miner.process_block(None).await;
                            }
                            // Models ready + about to mine — keep the pool's view of served models current.
                            self.declare_capabilities_if_changed().await?;
                            *self.current_task_slot.lock().await = None;
                            miner
                                .process_block(Some(PartialBlock {
                                    id,
                                    header_hash,
                                    timestamp,
                                    daa_score,
                                    nonce: 0,
                                    target: self.effective_target(),
                                    nonce_mask: self.nonce_mask,
                                    nonce_fixed: self.nonce_fixed,
                                    pow_value: None,
                                    network_target: self
                                        .block_bits
                                        .and_then(crate::target::network_target_from_compact_target),
                                    pom_proof: Vec::new(),
                                    device_id: None,
                                    header: None,
                                    task_root: None,
                                }))
                                .await
                        }
                        StratumCommand::MiningAiRequest(params) => {
                            self.handle_ai_request(id, params.fields, params.ext).await;
                            Ok(())
                        }
                        StratumCommand::MiningAiOpening(params) => {
                            self.handle_ai_opening(params).await;
                            Ok(())
                        }
                        StratumCommand::MiningChallenge((model_id_hex, nonce_hex)) => {
                            self.handle_challenge(model_id_hex, nonce_hex, miner).await;
                            Ok(())
                        }
                        // H6 interactive chat (off-chain product path): run inference on the GPU
                        // (pausing PoW like the challenge path) and reply inline. No tx/escrow.
                        StratumCommand::MiningInferenceRequest(req) => {
                            self.handle_inference_request(req, miner).await;
                            Ok(())
                        }
                        _ => Err(format!("Unexpected stratum message: {:?}", msg).into()),
                        }
                    }
                    // A result without an id (some pools answer our id-less notifications such as
                    // mining.declare_capabilities with `{"id":null,"result":true}`). It answers
                    // nothing we wait for; ignoring it keeps the connection — and mining — alive.
                    StratumLinePayload::StratumResult { result } => {
                        log::debug!("Ignoring pool result without id: {:?}", result);
                        Ok(())
                    }
                }
            }
            StratumLine {
                id: Some(id),
                payload: StratumLinePayload::StratumResult { .. },
                error: Some(StratumError(code, error, _)),
                ..
            } => {
                // An errored StratumResult does NOT always correspond to a pending share: some pools
                // (observed on suprnova krx after a stale/duplicate worker session) return an error
                // result for a setup message (subscribe/authorize) whose id was never a submitted
                // share. The old `.remove(&id).unwrap()` panicked the whole miner in that case —
                // which, with failover enabled, could also crash on an unexpected reply from a backup
                // pool. Treat the job id as optional and never panic; the match on `code` below still
                // returns Err for Unauthorized/NotSubscribed so the reconnect/failover path fires.
                // Telemetry method rejected (v0.7.0): if this id was a mining.hello/mining.telemetry
                // request, an error 20 means the pool doesn't support telemetry → disable it for the
                // session and keep mining. NEVER counted as a rejected share; never fatal.

                // An error for the subscribe that asked for zstd job headers: a pool that takes
                // offence at the extra parameter. Remember that and reconnect with the plain one.
                if self.subscribe_id == Some(id) && !self.subscribe_answered && self.notify_zstd_asked {
                    self.subscribe_answered = true;
                    list_pool(&NOTIFY_ZSTD_REFUSED_BY, &self.proof_encoding.pool);
                    warn!(
                        "Pool answered the subscribe that asked for zstd job headers with an error ({:?}: {}) — reconnecting without that request.",
                        code, error
                    );
                    return Err("pool refused the subscribe with keryx.notify_encoding".into());
                }
                if self.telemetry_req_ids.remove(&id) {
                    if matches!(code, ErrorCode::Unknown) && self.telemetry_on {
                        self.telemetry_on = false;
                        info!(
                            "Pool does not support miner telemetry (mining.hello/mining.telemetry): '{}' \
                             — disabled for this session, mining continues normally.",
                            error
                        );
                    }
                    return Ok(());
                }
                let refused_encoding = match self.proof_encoding.answered(id) {
                    Some(enc) => self.proof_encoding.rejected(enc, &code, &error.to_string()),
                    None => false,
                };
                if refused_encoding {
                    // Whatever code the pool chose (some use 25 = not subscribed, which would
                    // otherwise force a reconnect), a refused zstd or base64 proof is just a
                    // rejected share: fall back to the next plainer encoding and keep the connection.
                    let pending = self.shares_stats.shares_pending.lock().await.remove(&id);
                    self.shares_stats.ai_responses_pending.lock().await.remove(&id);
                    let device_id = pending.as_ref().and_then(|(_, d)| *d);
                    if let Some(d) = device_id {
                        crate::pow::record_share_rejected(d);
                    }
                    self.shares_stats.rejected_other.fetch_add(1, Ordering::SeqCst);
                    keryx_miner::runtime_stats::record_share_rejected(keryx_miner::runtime_stats::ShareRejectKind::Other, device_id);
                    return Ok(());
                }
                let pending = self.shares_stats.shares_pending.lock().await.remove(&id);
                self.shares_stats.ai_responses_pending.lock().await.remove(&id);
                // Any error code here means this submitted share was NOT accepted — attribute the
                // rejection to the GPU that found it (the R: column).
                if let Some((_, Some(device_id))) = &pending {
                    crate::pow::record_share_rejected(*device_id);
                }
                let was_share = pending.is_some();
                let device_id = pending.as_ref().and_then(|(_, device_id)| *device_id);
                let jobid = pending.map(|(j, _)| j);
                let (timing, summary) = if was_share {
                    share_timing::note_reply(id, false, matches!(code, ErrorCode::JobNotFound))
                } else {
                    (None, None)
                };
                if let Some(line) = summary {
                    info!("{}", line);
                }
                let timing_note = timing.map_or_else(String::new, |(age, reply)| {
                    format!(
                        ", job age at submit {}, pool reply {} ms",
                        age.map_or_else(|| "unknown".to_string(), |a| format!("{} ms", a)),
                        reply
                    )
                });
                match code {
                    ErrorCode::Unknown | ErrorCode::Busy => {
                        // Match solo-mining behaviour (grpc.rs SubmitBlockResponse): a rejected
                        // share/block is logged but never fatal. Returning Err here tore down the
                        // whole connection and caused an infinite reconnect loop on every share.
                        self.shares_stats.low_diff.fetch_add(1, Ordering::SeqCst);
                        if was_share {
                            keryx_miner::runtime_stats::record_share_rejected(
                                keryx_miner::runtime_stats::ShareRejectKind::LowDifficulty,
                                device_id,
                            );
                        }
                        warn!("Share rejected by pool (Job id: {:?}): {}", jobid, error);
                        Ok(())
                    }
                    ErrorCode::JobNotFound => {
                        self.shares_stats.stale.fetch_add(1, Ordering::SeqCst);
                        if was_share {
                            keryx_miner::runtime_stats::record_share_rejected(
                                keryx_miner::runtime_stats::ShareRejectKind::Stale,
                                device_id,
                            );
                        }
                        warn!("Stale share (Job id: {:?}{})", jobid, timing_note);
                        Ok(())
                    }
                    ErrorCode::DuplicateShare => {
                        self.shares_stats.duplicate.fetch_add(1, Ordering::SeqCst);
                        if was_share {
                            keryx_miner::runtime_stats::record_share_rejected(
                                keryx_miner::runtime_stats::ShareRejectKind::Duplicate,
                                device_id,
                            );
                        }
                        warn!("Duplicate share (Job id: {:?}{})", jobid, timing_note);
                        Ok(())
                    }
                    ErrorCode::LowDifficultyShare => {
                        self.shares_stats.low_diff.fetch_add(1, Ordering::SeqCst);
                        if was_share {
                            keryx_miner::runtime_stats::record_share_rejected(
                                keryx_miner::runtime_stats::ShareRejectKind::LowDifficulty,
                                device_id,
                            );
                        }
                        warn!("Low difficulty share (Job id: {:?}{})", jobid, timing_note);
                        Ok(())
                    }
                    ErrorCode::Unauthorized => {
                        if was_share {
                            keryx_miner::runtime_stats::record_share_rejected(
                                keryx_miner::runtime_stats::ShareRejectKind::Other,
                                device_id,
                            );
                        }
                        // Distinguish a genuine auth failure (bad wallet/worker) from the pool
                        // signalling the PoM hardfork: "Unauthorized: pom proof required (hardfork
                        // active)" means the pool is post-fork and requires a proof on every share,
                        // but we were submitting proofless kHeavyHash shares — i.e. this connection
                        // only ever delivered plain `Short` notifies (no daa_score), so our gate
                        // never fired. Trust the pool as the authority on fork state: force PoM
                        // activation and STAY connected so the next job attaches a proof, instead of
                        // returning Err (which tears down the connection into a reconnect loop).
                        let low = error.to_string().to_lowercase();
                        if low.contains("pom") || low.contains("hardfork") {
                            if !POOL_FORCED_POM.swap(true, Ordering::SeqCst) {
                                warn!(
                                    "Pool requires a PoM proof (hardfork active): '{}'. This connection sent no daa_score \
                                     (Short-only notifies) so PoM never activated and we submitted proofless shares. \
                                     Forcing PoM activation for this session — the next job will build a real proof.",
                                    error
                                );
                            }
                            Ok(())
                        } else {
                            error!("Got error code {}: {}", code, error);
                            Err(error.into())
                        }
                    }
                    ErrorCode::NotSubscribed => {
                        if was_share {
                            keryx_miner::runtime_stats::record_share_rejected(
                                keryx_miner::runtime_stats::ShareRejectKind::Other,
                                device_id,
                            );
                        }
                        error!("Got error code {}: {}", code, error);
                        Err(error.into())
                    }
                }
            }
            _ => Err(format!("Unhandled stratum response: {:?}", msg).into()),
        }
    }

    /// The target this Stratum job is actually mined against.
    ///
    /// The assigned pool share target is authoritative. Stratum-v3 also carries the network block
    /// target, but it must never *loosen* the search target: Suprnova applies its assigned share-
    /// difficulty check before treating a submission as a block candidate. Mining
    /// `max(pool_target, block_target)` therefore produced valid PoM proofs that the pool rejected
    /// as low-difficulty whenever the live block target was easier. This was reproduced on the
    /// two-RTX-5090 validation rig (9 low-difficulty rejects in a 180-second candidate run versus
    /// 0/113 on the pool-target-only baseline). In the problematic case the network target is
    /// easier, so every hit under the stricter pool target also satisfies the block target.
    ///
    /// We still decode/validate v3 `block_bits` for a one-time diagnostic. Malformed bits are
    /// non-fatal and the pool target remains in force.
    fn effective_target(&self) -> Uint256 {
        let Some(bits) = self.block_bits else { return self.target_pool };
        let size = bits >> 24;
        let mantissa = bits & 0x007f_ffff;
        if bits & 0x0080_0000 != 0 || size > 34 || (size > 33 && mantissa > 0xff) || (size > 32 && mantissa > 0xffff) {
            warn!("stratum-v3: ignoring malformed block_bits 0x{:08x} — mining the pool target", bits);
            return self.target_pool;
        }
        let block_target = crate::target::u256_from_compact_target(bits);
        if block_target == Uint256::default() {
            warn!("stratum-v3: block_bits 0x{:08x} decoded to a zero target — mining the pool target", bits);
            return self.target_pool;
        }
        if block_target > self.target_pool {
            static LOOSER_BLOCK_TARGET_WARNED: AtomicBool = AtomicBool::new(false);
            if !LOOSER_BLOCK_TARGET_WARNED.swap(true, Ordering::Relaxed) {
                warn!(
                    "stratum-v3: network block target is easier than the assigned share target; \
                     keeping the pool target to prevent low-difficulty share rejects"
                );
            }
        }
        self.target_pool
    }

    fn set_difficulty(&mut self, difficulty: &f32) -> Result<(), Error> {
        let mut buf = [0u64, 0u64, 0u64, 0u64];
        let (mantissa, exponent, _) = difficulty.recip().integer_decode();
        let new_mantissa = mantissa * DIFFICULTY_1_TARGET.0;
        let new_exponent = (DIFFICULTY_1_TARGET.1 + exponent) as u64;
        let start = (new_exponent / 64) as usize;
        let remainder = new_exponent % 64;

        buf[start] = new_mantissa << remainder; // bottom
        if start < 3 {
            buf[start + 1] = new_mantissa >> (64 - remainder); // top
        } else if new_mantissa.leading_zeros() < remainder as u32 {
            return Err("Target is too big".into());
        }

        self.target_pool = Uint256::new(buf);
        let _ = keryx_miner::runtime_stats::set_pool_difficulty(self.runtime_generation, *difficulty as f64);
        info!("Difficulty: {:?}, Target: 0x{}", difficulty, hex::encode(self.target_pool.to_be_bytes()));
        // Expected work per share at this target, as wall-clock at typical PoM rates. Answers the
        // recurring "the card is hashing but never finds a share" report: PoM rates are MH/s (the
        // walk is memory-hard), so at the common pool default (d=16 ≈ 2^36 hashes/share) a single
        // small card legitimately averages HOURS per share — that's the pool difficulty, not a fault.
        {
            let t = buf; // LE u64 words of the 256-bit target
            let tf =
                t[0] as f64 + t[1] as f64 * 2f64.powi(64) + t[2] as f64 * 2f64.powi(128) + t[3] as f64 * 2f64.powi(192);
            if tf > 0.0 {
                let hashes = 2f64.powi(256) / tf;
                let fmt = |mhs: f64| -> String {
                    let s = hashes / (mhs * 1e6);
                    if s >= 5400.0 {
                        format!("~{:.1} h", s / 3600.0)
                    } else if s >= 90.0 {
                        format!("~{:.0} min", s / 60.0)
                    } else {
                        format!("~{:.0} s", s)
                    }
                };
                info!(
                    "Share expectation at this difficulty: ≈{:.1} Ghashes/share on AVERAGE — e.g. {} at 5 MH/s \
                     (one small GPU), {} at 30 MH/s (multi-GPU rig). Long share-less stretches on a single card \
                     are NORMAL at high difficulty; on suprnova set a lower static difficulty (password d=4 or \
                     d=1) for faster share feedback.",
                    hashes / 1e9,
                    fmt(5.0),
                    fmt(30.0),
                );
            }
        }
        Ok(())
    }

    fn set_extranonce(&mut self, extranonce: &str, nonce_size: &u32) -> Result<(), Error> {
        let (mask, fixed) = extranonce_assignment(extranonce, *nonce_size)?;

        // Commit only after every field validates, leaving the previous assignment intact on error.
        self.extranonce = Some(extranonce.to_string());
        self.nonce_fixed = fixed;
        self.nonce_mask = mask;
        info!("Stratum extranonce assigned: {} mutable nonce bytes", nonce_size);
        Ok(())
    }

    async fn log_shares(shares_info: Arc<ShareStats>) {
        let mut ticker = tokio::time::interval(LOG_RATE);
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let mut _last_instant = ticker.tick().await;
        loop {
            let _now = ticker.tick().await;
            info!("{}", shares_info)
        }
    }

    /// Run the opened private request on a leased card; only that card pauses. As upstream
    /// v0.6.2 does, valid but unservable dispatches receive error 46 on their original id, and
    /// malformed requests receive error 20. A refusal is never an empty AI answer or a share ACK.
    async fn handle_ai_request(
        &mut self,
        pool_id: Option<u32>,
        fields: (String, String, String, String, String, u32, String),
        ext: Option<serde_json::Value>,
    ) {
        let request = match ai::AiRequest::parse_ext(fields, ext.as_ref()) {
            Ok(request) => request,
            Err(error) => {
                warn!("Invalid AI request from pool: {}", error);
                if let Some(id) = pool_id {
                    let _ = self.send_channel.send(StratumLine::error_reply(id, ErrorCode::Unknown, &error.to_string())).await;
                }
                return;
            }
        };
        if !keryx_miner::slm::model_serveable(&request.model_id) {
            warn!("AI request {:.16}: model {:.8} is not served by this rig", request.task_id, request.model_hex);
            keryx_miner::runtime_stats::record_inference_failed_request(
                keryx_miner::runtime_stats::InferenceKind::PoolTask,
            );
            if let Some(reply) = request.refusal(pool_id, "model not ready on this rig") {
                let _ = self.send_channel.send(reply).await;
            }
            return;
        }
        let validate = if request.trace.is_some() {
            keryx_miner::slm::validate_private_inference_request
        } else {
            keryx_miner::slm::validate_inference_request
        };
        // H18: a decision model is asked with max_tokens == 0 (enforced by `AiRequest::parse_ext`,
        // as upstream); the fork's admission check keeps its other limits for it.
        let budget =
            if keryx_miner::models::is_decision_model(&request.model_id) { request.max_tokens.max(1) } else { request.max_tokens };
        if let Err(reason) = validate(
            &request.prompt,
            budget,
            keryx_miner::slm::DEFAULT_INFERENCE_DEADLINE_MS,
        ) {
            warn!("AI request {:.16}: {}", request.task_id, reason);
            keryx_miner::runtime_stats::record_inference_failed_request(
                keryx_miner::runtime_stats::InferenceKind::PoolTask,
            );
            if let Some(reply) = request.refusal(pool_id, reason) {
                let _ = self.send_channel.send(reply).await;
            }
            return;
        }
        // Upstream v0.6.3: an untraced request is refused once answers must be verifiable.
        if request.trace.is_none() {
            if let Some(reason) = trace_refusal(&request, LAST_DAA_SCORE.load(std::sync::atomic::Ordering::Relaxed)) {
                warn!("AI request {:.16}: {} (dispatch id {:?})", request.task_id, reason, pool_id);
                keryx_miner::runtime_stats::record_inference_failed_request(keryx_miner::runtime_stats::InferenceKind::PoolTask);
                if let Some(reply) = request.refusal(pool_id, reason) {
                    let _ = self.send_channel.send(reply).await;
                }
                return;
            }
        }
        // H15 traced answer: the tier must be the model's own (its manifests define the trace).
        // H18 (upstream): "own" is the tier the model serves at the LAST JOB'S DAA — the lineups
        // before and after the gate give the same tier to different models.
        if let Some(t) = request.trace.as_ref() {
            let job_daa = LAST_DAA_SCORE.load(std::sync::atomic::Ordering::Relaxed);
            let own = pom_tier_index(&request.model_id, job_daa);
            let refusal = trace_refusal(&request, job_daa);
            if refusal.is_some() || !keryx_miner::traced::supported() {
                warn!(
                    "AI request {:.16}: traced answer for tier {} cannot be served (model tier {:?} at daa {}, trace engine {}, chain {}{})",
                    request.task_id,
                    t.tier,
                    own,
                    job_daa,
                    keryx_miner::traced::supported(),
                    t.chain,
                    refusal.map(|r| format!(": {r}")).unwrap_or_default()
                );
                keryx_miner::runtime_stats::record_inference_failed_request(keryx_miner::runtime_stats::InferenceKind::PoolTask);
                if let Some(reply) = request.refusal(pool_id, "traced request cannot be served on this rig") {
                    let _ = self.send_channel.send(reply).await;
                }
                return;
            }
        }
        // The id is allocated here so the pool's ack is matched to this response, never to a share.
        let id = self.last_stratum_id.fetch_add(1, Ordering::SeqCst);
        if self.ai_response_ids.len() > 64 {
            self.ai_response_ids.clear();
        }
        self.ai_response_ids.insert(id);
        let send_channel = self.send_channel.clone();
        let worker = self.miner_address.clone();
        let mut runtime_attempt = keryx_miner::runtime_stats::begin_inference(
            keryx_miner::runtime_stats::InferenceKind::PoolTask,
            Some(&request.model_id),
        );
        tokio::spawn(async move {
            // 0.18.4: a request that finds its card taken is marked as waiting, so an opening
            // replay on that card gives it up after its current engine pass (see inference_coord).
            let lease = match keryx_miner::slm::acquire_inference_card_async(&request.model_id, AI_FREE_CARD_PROBE_MS).await {
                Some(lease) => Some(lease),
                None => {
                    let _waiting = keryx_miner::inference_coord::request_waiting(&request.model_id);
                    let wait = if keryx_miner::inference_coord::yieldable_opening_active(&request.model_id) {
                        ai_busy_wait_ms().max(AI_OPENING_YIELD_WAIT_MS)
                    } else {
                        ai_busy_wait_ms()
                    };
                    keryx_miner::slm::acquire_inference_card_async(&request.model_id, wait).await
                }
            };
            let Some(lease) = lease else {
                runtime_attempt.busy();
                let reason = if keryx_miner::slm::has_inference_cards(&request.model_id) {
                    "busy: all eligible GPUs are running inference"
                } else {
                    "no eligible card serves this model"
                };
                warn!("AI request {:.16}: {} (dispatch id {:?})", request.task_id, reason, pool_id);
                if let Some(reply) = request.refusal(pool_id, reason) {
                    let _ = send_channel.send(reply).await;
                }
                return;
            };
            // Upstream H18: a request that waited (here: for a card) may have crossed a model
            // activation meanwhile — the tier is checked again at the DAA of the job current now.
            if let Some(reason) = trace_refusal(&request, LAST_DAA_SCORE.load(std::sync::atomic::Ordering::Relaxed)) {
                warn!("AI request {:.16}: {} (dispatch id {:?})", request.task_id, reason, pool_id);
                runtime_attempt.failed();
                drop(lease);
                if let Some(reply) = request.refusal(pool_id, reason) {
                    let _ = send_channel.send(reply).await;
                }
                return;
            }
            let gpu = lease.gpu();
            runtime_attempt.set_gpu(gpu);
            let pause = crate::miner::begin_network_inference_pause();
            info!(
                "AI request {:.16}: inference on GPU {} ({}) — model={:.8} max_tokens={}",
                request.task_id,
                gpu,
                crate::miner::inference_pause_scope(),
                request.model_hex,
                request.max_tokens
            );
            let (model_id, prompt, max_tokens) = (request.model_id, request.prompt.clone(), request.max_tokens);
            let traced = request.trace.as_ref().map(|t| keryx_miner::traced::Traced {
                tier: t.tier,
                prompt_len: t.prompt_len,
                request_hash: request.request_hash_bytes(),
                chain: t.chain,
                attention: t.attention,
                // Upstream first-contact passes no read cap on the pool path either: the pool
                // forwards the prompt it wants read (it holds the request's announced tokens).
                read_cap: None,
            });
            let result = tokio::task::spawn_blocking(move || {
                // Keeps the stall supervisor away while this request is answered.
                let _work = keryx_miner::inference_coord::ai_work();
                let result = match traced {
                    Some(t) => keryx_miner::slm::try_load_and_run_traced_inference_on(gpu, &model_id, &prompt, max_tokens, t)
                        .map(|g| (g.text, g.decision, g.trace)),
                    None => {
                        keryx_miner::slm::try_load_and_run_inference_on(gpu, &model_id, &prompt, max_tokens).map(|t| (t, None, None))
                    }
                };
                drop(lease);
                drop(pause);
                result
            })
            .await
            .unwrap_or(Err(InferenceError::Failed));
            // H18: a decision model answers with bytes of its own (`decision`) and an empty text.
            let (text, decision, trace) = match result {
                Ok((text, decision, trace))
                    if (!text.is_empty() || (decision.is_some() && trace.is_some())) && (request.trace.is_none() || trace.is_some()) =>
                {
                    (text, decision, trace)
                }
                Ok(_) | Err(InferenceError::Failed) => {
                    warn!("AI request {:.16}: inference produced no answer", request.task_id);
                    runtime_attempt.failed();
                    if let Some(reply) = request.refusal(pool_id, "inference failed to produce a traced answer") {
                        let _ = send_channel.send(reply).await;
                    }
                    return;
                }
                Err(InferenceError::Deferred(reason)) => {
                    info!("AI request {:.16}: GPU {} deferred ({})", request.task_id, gpu, reason);
                    runtime_attempt.busy();
                    if let Some(reply) = request.refusal(pool_id, &reason.to_string()) {
                        let _ = send_channel.send(reply).await;
                    }
                    return;
                }
            };
            // A traced answer: the commitment + the plaintext body the pool seals; the trace is kept
            // (memory + disk) for the pool's `mining.ai_opening` when the node audits the response.
            let mut record_upload: Option<RecordUpload> = None;
            let created_daa = LAST_DAA_SCORE.load(std::sync::atomic::Ordering::Relaxed);
            let traced_parts = trace.map(|tr| {
                let tr = std::sync::Arc::new(tr);
                let commitment = tr.commitment().to_bytes();
                // Upstream H18: the body commits the decision bytes when there are any, else the text.
                let plain = decision.unwrap_or_else(|| text.clone().into_bytes());
                let body = if tr.record.stage == keryx_miner::trace::STAGE_CHAIN {
                    let ids: Vec<u32> = tr.tokens[tr.record.n_prompt as usize..].iter().map(|&v| v as u32).collect();
                    keryx_verifiable_inference::answer::encode(&plain, &ids)
                } else {
                    plain
                };
                info!(
                    "AI request {:.16}: traced answer (root {}, {} prompt / {} positions) kept for openings",
                    request.task_id,
                    hex::encode(&tr.record.trace_root[..8]),
                    tr.record.n_prompt,
                    tr.record.n_pos
                );
                let tier = request.trace.as_ref().map_or(0, |t| t.tier);
                if let Some(url) = request.trace.as_ref().and_then(|t| t.upload.clone()) {
                    // Pool custody (option 3): the compact record, with the engine and GPU identity a
                    // replaying rig must match, goes to the pool right after the answer.
                    let (gpu_model, sm_count, driver_version) = keryx_miner::traced::gpu_identity(gpu);
                    let header = keryx_miner::traced::RecordHeader {
                        engine_abi: keryx_miner::traced::ENGINE_ABI,
                        patch_set: keryx_miner::traced::patch_set_hash(),
                        model_id: request.model_id,
                        tier,
                        request_hash: request.request_hash_bytes(),
                        max_tokens: request.max_tokens as u32,
                        gpu_model,
                        sm_count,
                        driver_version,
                    };
                    let rh = request.request_hash.clone();
                    let tr2 = std::sync::Arc::clone(&tr);
                    // Held until the pool's verdict on this answer (`mining.ai_response` id `id`).
                    record_upload = Some(Box::new(move || match traces::upload(&url, &rh, &header, &tr2) {
                        Ok(r) => info!("AI request {:.16}: trace record uploaded ({})", rh, r),
                        Err(e) => warn!("AI request {:.16}: trace record upload FAILED: {}", rh, e),
                    }) as RecordUpload);
                }
                traces::keep(
                    &request.request_hash,
                    request.request_hash_bytes(),
                    request.model_id,
                    tier,
                    request.max_tokens as u32,
                    gpu,
                    tr,
                    created_daa,
                );
                (commitment, body)
            });
            let line = match &traced_parts {
                Some((c, b)) => request.response_traced(id, worker, &text, Some((c.as_slice(), b.as_slice()))),
                None => request.response(id, worker, &text),
            };
            match line {
                Ok(line) => {
                    // Before the send: the verdict may arrive as soon as the line is out.
                    if let Some(upload) = record_upload.take() {
                        hold_record_upload(id, &request.task_id, upload);
                    }
                    if send_channel.send(line).await.is_ok() {
                        keryx_miner::runtime_stats::record_inference_prepared();
                        runtime_attempt.served(text.split_whitespace().count());
                        info!("AI request {:.16}: answered ({} chars)", request.task_id, text.len());
                    } else {
                        runtime_attempt.failed();
                        warn!("AI request {:.16}: connection closed before the answer was sent", request.task_id);
                        // This client keeps no answer for a resend: the pool never saw it, so its
                        // record has nothing to open.
                        if take_record_upload(id).is_some() {
                            info!("AI request {:.16}: trace record not sent (answer never reached the pool)", request.task_id);
                        }
                    }
                }
                Err(error) => {
                    runtime_attempt.failed();
                    warn!("AI request {:.16}: {}", request.task_id, error);
                    if let Some(reply) = request.refusal(pool_id, "could not encode inference response") {
                        let _ = send_channel.send(reply).await;
                    }
                }
            }
        });
    }

    /// Handles a pool's `mining.ai_opening`: replays the kept trace of one of our traced answers on
    /// the card that produced it and returns the unsigned opening (a `trace_seq::bundle` of its
    /// pieces for the first opening, one attention phase body otherwise). The pool wraps every piece
    /// with `opening::seeded(piece, seed_block)` and signs it with its escrow key.
    async fn handle_ai_opening(&mut self, params: Vec<serde_json::Value>) {
        let op = match ai::AiOpening::parse(&params) {
            Ok(op) => op,
            Err(e) => {
                warn!("Invalid AI opening request from pool: {}", e);
                return;
            }
        };
        let id = self.last_stratum_id.fetch_add(1, Ordering::SeqCst);
        if self.ai_response_ids.len() > 64 {
            self.ai_response_ids.clear();
        }
        self.ai_response_ids.insert(id);
        let send_channel = self.send_channel.clone();
        let worker = self.miner_address.clone();
        let k = match traces::get(&op.request_hash) {
            Some(k) => k,
            None => match op.record_url.clone() {
                // Option 3 fallback: another rig answered; replay its record if this rig matches it.
                Some(url) => {
                    let rh = op.request_hash.clone();
                    match tokio::task::spawn_blocking(move || traces::fetch_foreign(&url, &rh)).await {
                        Ok(Ok(k)) => {
                            info!("AI opening {:.16}: replaying a record fetched from the pool (another rig answered)", op.request_hash);
                            k
                        }
                        Ok(Err(e)) => {
                            warn!("AI opening {:.16}: cannot take over the record: {}", op.request_hash, e);
                            let _ = send_channel.send(op.result(id, worker, Err(&e))).await;
                            return;
                        }
                        Err(e) => {
                            let e = e.to_string();
                            let _ = send_channel.send(op.result(id, worker, Err(&e))).await;
                            return;
                        }
                    }
                }
                None => {
                    warn!("AI opening {:.16}: no kept trace for this request", op.request_hash);
                    let _ = send_channel.send(op.result(id, worker, Err("no kept trace for this request"))).await;
                    return;
                }
            },
        };
        // Parent partials of an attention phase: our OWN previous phase body first (as upstream
        // does; it is what the node checks the phase against), else the pool's `prev` field in
        // whichever form the pool sends it (bare partials, or the whole previous opening).
        let prev = if op.path.is_empty() {
            Vec::new()
        } else {
            let own = phase_cache_get(&op.request_hash, &op.seed, &op.path[..op.path.len() - 1]);
            let (p, src) = match own {
                Some(p) => (p, "own"),
                None => ai::pool_prev_partials(&op.prev),
            };
            info!("AI opening {:.16}: parent partials of phase {} from {} ({} B; pool sent {} B)", op.request_hash, op.path.len(), src, p.len(), op.prev.len());
            p
        };
        tokio::spawn(async move {
            info!("AI opening {:.16}: replaying for response {:.16} (phase {})", op.request_hash, op.response_txid_hex, op.path.len());
            let body = tokio::task::spawn_blocking(move || {
                let _work = keryx_miner::inference_coord::ai_work();
                // 0.18.4: a request that arrives during the replay gets the card after the current
                // engine pass; the replay starts again afterwards (at most MAX_OPENING_YIELDS times,
                // so a stream of requests cannot hold an opening back past its deadline).
                let mut yields = 0u32;
                loop {
                    let (out, yielded) = {
                        let lease = match k.gpu {
                            Some(g) => keryx_miner::slm::acquire_inference_card_on(g, 120_000),
                            None => keryx_miner::slm::acquire_inference_card(&k.model_id, 120_000),
                        };
                        let Some(lease) = lease else { return (op, None) };
                        let _pause = crate::miner::begin_network_inference_pause();
                        let phase = (!op.path.is_empty()).then(|| (op.path.clone(), prev.clone()));
                        let job = keryx_miner::slm::OpenJob {
                            tier: k.tier,
                            trace: &k.trace,
                            seed: op.seed,
                            response_txid: op.response_txid,
                            request_hash: k.request_hash,
                            phase,
                            // The DAA the answer was created at (upstream's pool client: `created_daa`).
                            accepted_daa: k.created_daa,
                        };
                        let scope = (yields < MAX_OPENING_YIELDS).then(|| keryx_miner::inference_coord::opening_yield_scope(&k.model_id));
                        let out = keryx_miner::slm::try_open_trace_on(lease.gpu(), &k.model_id, job).ok();
                        let yielded = keryx_miner::inference_coord::take_opening_yielded();
                        drop(scope);
                        (out, yielded)
                    };
                    if out.is_none() && yielded {
                        yields += 1;
                        info!(
                            "AI opening {:.16}: replay gave the card to a live request ({} of {}), starting again after it",
                            op.request_hash, yields, MAX_OPENING_YIELDS
                        );
                        // The card is free now: let the waiting request claim it, then queue behind it.
                        let t0 = std::time::Instant::now();
                        while keryx_miner::inference_coord::request_is_waiting(&k.model_id) && t0.elapsed() < std::time::Duration::from_secs(30) {
                            std::thread::sleep(std::time::Duration::from_millis(25));
                        }
                        std::thread::sleep(std::time::Duration::from_millis(100));
                        continue;
                    }
                    return (op, out);
                }
            })
            .await;
            match body {
                Ok((op, Some(b))) => {
                    info!("AI opening {:.16}: built ({} B)", op.request_hash, b.len());
                    if let Some(p) = ai::phase_partials(&b) {
                        phase_cache_put(&op.request_hash, &op.seed, &op.path, p);
                    }
                    let _ = send_channel.send(op.result(id, worker, Ok(&b))).await;
                }
                Ok((op, None)) => {
                    warn!("AI opening {:.16}: replay failed or no free card", op.request_hash);
                    let _ = send_channel.send(op.result(id, worker, Err("replay failed"))).await;
                }
                Err(e) => warn!("AI opening: replay task failed: {}", e),
            }
        });
    }

    /// Parse the task JSON from a `MiningNotifyWithTask`, store it in `current_task_slot`,
    /// and spawn a background inference+IPFS upload if the result is not already cached.
    /// Handle a `mining.challenge` from the bridge.
    ///
    /// The bridge relays the node's periodic capability challenge: the miner must prove
    /// it has the requested model loaded and can produce inference output. The result is
    /// sent back as `mining.challenge_response` so the bridge can forward it to the node.
    async fn handle_challenge(&mut self, model_id_hex: String, nonce_hex: String, _miner: &mut MinerManager) {
        if nonce_hex.is_empty() || nonce_hex.len() > MAX_INFERENCE_ID_BYTES {
            warn!("OPoI challenge: invalid nonce identifier length");
            return;
        }
        let model_id_bytes = match hex::decode(&model_id_hex) {
            Ok(b) if b.len() == 32 => b,
            _ => {
                warn!("OPoI challenge: invalid model_id_hex '{}'", model_id_hex);
                return;
            }
        };
        let mut model_id = [0u8; 32];
        model_id.copy_from_slice(&model_id_bytes);

        if !keryx_miner::slm::model_serveable(&model_id) {
            warn!("OPoI challenge: model {:.8} not ready — sending empty response", model_id_hex);
            keryx_miner::runtime_stats::record_inference_failed_request(
                keryx_miner::runtime_stats::InferenceKind::PoolChallenge,
            );
            self.send_channel.send(make_challenge_response_line(&model_id_hex, &nonce_hex, "")).await.ok();
            return;
        }

        let admission_key = format!("challenge:{}:{}", model_id_hex.to_ascii_lowercase(), nonce_hex);
        let mut publisher = match DetachedTaskAdmission::reserve(admission_key) {
            Ok(DetachedTaskAdmission::Leader(publisher)) => publisher,
            Ok(DetachedTaskAdmission::Follower(receiver)) => {
                let send_channel = self.send_channel.clone();
                let follower_model = model_id_hex.clone();
                let follower_nonce = nonce_hex.clone();
                tokio::spawn(async move {
                    let text = match await_detached_outcome(receiver).await {
                        DetachedTaskOutcome::Text(text) => text.unwrap_or_default(),
                        _ => String::new(),
                    };
                    let _ =
                        send_channel.send(make_challenge_response_line(&follower_model, &follower_nonce, &text)).await;
                });
                return;
            }
            Err(AdmissionError::Full) => {
                warn!("OPoI challenge: detached inference queue full — returning empty response");
                keryx_miner::runtime_stats::record_inference_busy_request(
                    keryx_miner::runtime_stats::InferenceKind::PoolChallenge,
                );
                self.send_channel.send(make_challenge_response_line(&model_id_hex, &nonce_hex, "")).await.ok();
                return;
            }
        };
        let mut runtime_attempt = keryx_miner::runtime_stats::begin_inference(
            keryx_miner::runtime_stats::InferenceKind::PoolChallenge,
            Some(&model_id),
        );

        let prompt = format!("Keryx inference challenge {}: briefly describe what you are.", nonce_hex);
        let send_channel = self.send_channel.clone();
        // Wait for a serving card in a detached async task. The Stratum read loop must keep handling
        // jobs/share ACKs during that wait. CUDA's backend guard drains only the leased GPU;
        // its peers keep receiving jobs, including across reconnects.
        tokio::spawn(async move {
            let lease = match keryx_miner::slm::acquire_inference_card_async(
                &model_id,
                keryx_miner::slm::DEFAULT_INFERENCE_DEADLINE_MS,
            )
            .await
            {
                Some(lease) => lease,
                None => {
                    warn!("OPoI challenge: all eligible cards busy — dropping challenge for model {:.8}", model_id_hex);
                    runtime_attempt.busy();
                    publisher.publish(DetachedTaskOutcome::Busy);
                    send_channel.send(make_challenge_response_line(&model_id_hex, &nonce_hex, "")).await.ok();
                    return;
                }
            };
            let gpu = lease.gpu();
            runtime_attempt.set_gpu(gpu);
            let pause = crate::miner::begin_network_inference_pause();
            info!("OPoI challenge: inference on GPU {} ({}) — model={:.8} nonce={:.8}",
                gpu, crate::miner::inference_pause_scope(), model_id_hex, nonce_hex);
            let result = tokio::task::spawn_blocking(move || {
                let result = keryx_miner::slm::try_load_and_run_inference_on(gpu, &model_id, &prompt, CHALLENGE_MAX_TOKENS);
                drop(lease);
                drop(pause);
                result
            })
            .await
            .unwrap_or_else(|e| {
                warn!("OPoI challenge: inference task failed: {e}");
                Err(InferenceError::Failed)
            });
            publisher.publish(DetachedTaskOutcome::inference_text(&result));
            let deferred = matches!(&result, Err(InferenceError::Deferred(_)));
            if let Err(InferenceError::Deferred(reason)) = &result {
                info!("OPoI challenge: GPU {} deferred ({}) — route unchanged", gpu, reason);
                runtime_attempt.busy();
            }
            let text = result.unwrap_or_default();
            if text.is_empty() && !deferred {
                warn!("OPoI challenge: inference returned empty text for model {:.8}", model_id_hex);
                runtime_attempt.failed();
            } else if !text.is_empty() {
                keryx_miner::runtime_stats::record_inference_prepared();
                info!(
                    "OPoI challenge: done for model {:.8} ({} chars) — inference pause released",
                    model_id_hex,
                    text.len()
                );
            }
            let line = make_challenge_response_line(&model_id_hex, &nonce_hex, &text);
            match send_channel.send(line).await {
                Ok(()) if !text.is_empty() => {
                    runtime_attempt.served(text.split_whitespace().count());
                    keryx_miner::runtime_stats::record_inference_delivered();
                }
                Ok(()) => {}
                Err(_) => {
                    if !text.is_empty() {
                        runtime_attempt.failed();
                    }
                    warn!("OPoI challenge: send_channel closed, could not deliver response");
                }
            }
        });
    }

    /// H6 interactive chat (`mining.inference_request` → `mining.inference_result`). Off-chain,
    /// low-latency product path: NO tx, NO escrow, NO consensus. Runs SLM inference on the GPU
    /// (reusing the challenge path's GPU-pause pattern) and returns the answer text INLINE. When no
    /// request is pending this is never entered, so PoW is untouched. On an unready model, empty
    /// output, or any failure it replies `{ reqId, ok:false, error }`.
    async fn handle_inference_request(&mut self, req: InferenceRequestParams, _miner: &mut MinerManager) {
        let req_id = req.req_id.clone();
        if req_id.is_empty() || req_id.len() > MAX_INFERENCE_ID_BYTES {
            warn!("chat: invalid reqId length");
            self.send_channel.send(make_inference_result_err("", "invalid reqId")).await.ok();
            return;
        }

        let deadline_ms =
            match keryx_miner::slm::validate_inference_request(&req.prompt, req.max_tokens, req.deadline_ms) {
                Ok(deadline) => deadline,
                Err(reason) => {
                    warn!("chat[{}]: rejected invalid inference request: {}", req_id, reason);
                    self.send_channel.send(make_inference_result_err(&req_id, reason)).await.ok();
                    return;
                }
            };

        // Validate the model_id (64 hex → 32 bytes) and that it is a declared/ready tier.
        let model_id_bytes = match hex::decode(&req.model_id) {
            Ok(b) if b.len() == 32 => b,
            _ => {
                warn!("chat[{}]: invalid model_id '{}'", req_id, req.model_id);
                self.send_channel.send(make_inference_result_err(&req_id, "invalid model_id")).await.ok();
                return;
            }
        };
        let mut model_id = [0u8; 32];
        model_id.copy_from_slice(&model_id_bytes);
        if !keryx_miner::slm::model_serveable(&model_id) {
            warn!("chat[{}]: model {:.8} not ready", req_id, req.model_id);
            keryx_miner::runtime_stats::record_inference_failed_request(
                keryx_miner::runtime_stats::InferenceKind::Interactive,
            );
            self.send_channel.send(make_inference_result_err(&req_id, "model not ready")).await.ok();
            return;
        }

        let admission_key = chat_task_key(&req);
        let mut publisher = match DetachedTaskAdmission::reserve(admission_key) {
            Ok(DetachedTaskAdmission::Leader(publisher)) => publisher,
            Ok(DetachedTaskAdmission::Follower(receiver)) => {
                let send_channel = self.send_channel.clone();
                let follower_req_id = req_id.clone();
                tokio::spawn(async move {
                    let started = std::time::Instant::now();
                    let line = match await_detached_outcome(receiver).await {
                        DetachedTaskOutcome::Text(Some(text)) if !text.is_empty() => {
                            let tokens = text.split_whitespace().count() as u32;
                            make_inference_result_ok(
                                &follower_req_id,
                                text,
                                tokens,
                                started.elapsed().as_millis() as u32,
                            )
                        }
                        DetachedTaskOutcome::Busy => make_inference_result_err(&follower_req_id, "busy"),
                        _ => make_inference_result_err(&follower_req_id, "inference failed"),
                    };
                    let _ = send_channel.send(line).await;
                });
                return;
            }
            Err(AdmissionError::Full) => {
                warn!("chat[{}]: detached inference queue full", req_id);
                keryx_miner::runtime_stats::record_inference_busy_request(
                    keryx_miner::runtime_stats::InferenceKind::Interactive,
                );
                self.send_channel.send(make_inference_result_err(&req_id, "busy")).await.ok();
                return;
            }
        };
        let mut runtime_attempt = keryx_miner::runtime_stats::begin_inference(
            keryx_miner::runtime_stats::InferenceKind::Interactive,
            Some(&model_id),
        );

        let prompt = req.prompt.clone();
        let max_tokens = req.max_tokens;
        let send_channel = self.send_channel.clone();
        let model_hex = req.model_id.clone();
        tokio::spawn(async move {
            let lease = match keryx_miner::slm::acquire_inference_card_async(&model_id, deadline_ms).await {
                Some(lease) => lease,
                None => {
                    warn!("chat[{}]: all eligible cards busy through deadline — replying busy", req_id);
                    runtime_attempt.busy();
                    publisher.publish(DetachedTaskOutcome::Busy);
                    send_channel.send(make_inference_result_err(&req_id, "busy")).await.ok();
                    return;
                }
            };
            let gpu = lease.gpu();
            runtime_attempt.set_gpu(gpu);
            let pause = crate::miner::begin_network_inference_pause();
            info!("chat[{}]: inference on GPU {} ({}) — model={:.8}",
                req_id, gpu, crate::miner::inference_pause_scope(), model_hex);
            let started = std::time::Instant::now();
            let result = tokio::task::spawn_blocking(move || {
                let result = keryx_miner::slm::try_load_and_run_inference_on(gpu, &model_id, &prompt, max_tokens);
                drop(lease);
                drop(pause);
                result
            })
            .await
            .unwrap_or_else(|e| {
                warn!("chat[{}]: inference task failed: {e}", req_id);
                Err(InferenceError::Failed)
            });
            publisher.publish(DetachedTaskOutcome::inference_text(&result));
            let ms = started.elapsed().as_millis() as u32;
            let (line, tokens) = match result {
                Ok(text) if !text.is_empty() => {
                    let tokens = text.split_whitespace().count() as u32;
                    keryx_miner::runtime_stats::record_inference_prepared();
                    info!(
                        "chat[{}]: done model={:.8} ({} tokens, {} ms) — inference pause released",
                        req_id, model_hex, tokens, ms
                    );
                    (make_inference_result_ok(&req_id, text, tokens, ms), Some(tokens as usize))
                }
                Err(InferenceError::Deferred(reason)) => {
                    info!("chat[{}]: GPU {} deferred ({}) — replying busy, route unchanged", req_id, gpu, reason);
                    runtime_attempt.busy();
                    (make_inference_result_err(&req_id, "busy"), None)
                }
                _ => {
                    warn!("chat[{}]: inference produced no output", req_id);
                    runtime_attempt.failed();
                    (make_inference_result_err(&req_id, "inference failed"), None)
                }
            };
            match send_channel.send(line).await {
                Ok(()) => {
                    if let Some(tokens) = tokens {
                        runtime_attempt.served(tokens);
                        keryx_miner::runtime_stats::record_inference_delivered();
                    }
                }
                Err(_) => {
                    if tokens.is_some() {
                        runtime_attempt.failed();
                    }
                    warn!("chat[{}]: send_channel closed, could not deliver result", req_id);
                }
            }
        });
    }

    /// Parse the task JSON from a `MiningNotifyWithTask`, store it in `current_task_slot`,
    /// Handles an AiTask dispatched by the bridge. Card acquisition is detached so this function
    /// returns `false` and the current job may mine while queued; once a card is acquired, the
    /// process-global pause gate stops PoW and suppresses every later notify until generation ends.
    async fn handle_ai_task(&mut self, task_json: String, _miner: &mut MinerManager) -> bool {
        let mut task: AiTask = match serde_json::from_str(&task_json) {
            Ok(t) => t,
            Err(e) => {
                warn!("OPoI: failed to parse task JSON from bridge: {}", e);
                *self.current_task_slot.lock().await = None;
                return false;
            }
        };

        // H6 wire: the pool identifies a request by `reqId` and may omit the legacy `stable_id`.
        // Use reqId as the inference-cache dedup key (and the create_block_channel lookup key) when
        // stable_id is absent, so inference still runs and the answer reaches the submit.
        if task.stable_id.is_empty() {
            task.stable_id = task.req_id.clone();
        }

        if task.stable_id.is_empty()
            || task.stable_id.len() > MAX_INFERENCE_ID_BYTES
            || task.req_id.len() > MAX_INFERENCE_ID_BYTES
        {
            warn!("OPoI: rejected AiTask with missing/oversized request identifier");
            *self.current_task_slot.lock().await = None;
            return false;
        }

        task.deadline_ms =
            match keryx_miner::slm::validate_inference_request(&task.prompt, task.max_tokens, task.deadline_ms) {
                Ok(deadline) => deadline,
                Err(reason) => {
                    warn!("OPoI [{}]: rejected invalid AiTask: {}", task.stable_id, reason);
                    *self.current_task_slot.lock().await = None;
                    return false;
                }
            };

        // Store task for this job so create_block_channel can look up the CID.
        *self.current_task_slot.lock().await = Some(CurrentTask { task: task.clone() });

        // Skip inference if there is no key (neither stable_id nor reqId).
        if task.stable_id.is_empty() {
            return false;
        }

        // Decode model_id hex and check that a real GPU self-test proved this model serveable.
        let model_id_bytes = match hex::decode(&task.model_id_hex) {
            Ok(b) if b.len() == 32 => b,
            _ => {
                warn!("OPoI [{}]: invalid model_id_hex '{}'", task.stable_id, task.model_id_hex);
                return false;
            }
        };
        let mut model_id = [0u8; 32];
        model_id.copy_from_slice(&model_id_bytes);

        if !keryx_miner::slm::model_serveable(&model_id) {
            warn!("OPoI [{}]: model not ready — inference skipped", task.stable_id);
            keryx_miner::runtime_stats::record_inference_failed_request(
                keryx_miner::runtime_stats::InferenceKind::PoolTask,
            );
            return false;
        }

        let cache_key = ai_task_cache_key(&task);
        // Reserve the content-bound key BEFORE spawning the waiter. This closes duplicate races and
        // bounds handler-owned cache/work even if a peer floods unique stable ids.
        {
            let mut cache = self.inference_cache.lock().await;
            if cache.results.contains_key(&cache_key) || cache.in_progress.contains(&cache_key) {
                return false;
            }
            if cache.in_progress.len() >= MAX_DETACHED_INFERENCE_TASKS {
                warn!("OPoI AiTask [{}]: inference queue full — skipping", task.stable_id);
                keryx_miner::runtime_stats::record_inference_busy_request(
                    keryx_miner::runtime_stats::InferenceKind::PoolTask,
                );
                return false;
            }
            cache.in_progress.insert(cache_key.clone());
            keryx_miner::runtime_stats::set_connection_inference_queue(
                self.runtime_generation,
                cache.in_progress.len(),
                MAX_DETACHED_INFERENCE_TASKS,
            );
        }
        let mut publisher = match DetachedTaskAdmission::reserve(format!("aitask:{cache_key}")) {
            Ok(DetachedTaskAdmission::Leader(publisher)) => publisher,
            Ok(DetachedTaskAdmission::Follower(receiver)) => {
                let follower_cache = Arc::clone(&self.inference_cache);
                let follower_key = cache_key.clone();
                let runtime_generation = self.runtime_generation;
                tokio::spawn(async move {
                    let outcome = await_detached_outcome(receiver).await;
                    let mut cache = follower_cache.lock().await;
                    if let DetachedTaskOutcome::Ai(Some(result)) = outcome {
                        if cache.results.len() >= MAX_INFERENCE_CACHE_RESULTS
                            && !cache.results.contains_key(&follower_key)
                        {
                            if let Some(old) = cache.results.keys().next().cloned() {
                                cache.results.remove(&old);
                            }
                        }
                        cache.results.insert(follower_key.clone(), result);
                    }
                    cache.in_progress.remove(&follower_key);
                    keryx_miner::runtime_stats::set_connection_inference_queue(
                        runtime_generation,
                        cache.in_progress.len(),
                        MAX_DETACHED_INFERENCE_TASKS,
                    );
                });
                return false;
            }
            Err(AdmissionError::Full) => {
                let mut cache = self.inference_cache.lock().await;
                cache.in_progress.remove(&cache_key);
                keryx_miner::runtime_stats::set_connection_inference_queue(
                    self.runtime_generation,
                    cache.in_progress.len(),
                    MAX_DETACHED_INFERENCE_TASKS,
                );
                warn!("OPoI AiTask [{}]: detached inference queue full — skipping", task.stable_id);
                keryx_miner::runtime_stats::record_inference_busy_request(
                    keryx_miner::runtime_stats::InferenceKind::PoolTask,
                );
                return false;
            }
        };
        let mut runtime_attempt = keryx_miner::runtime_stats::begin_inference(
            keryx_miner::runtime_stats::InferenceKind::PoolTask,
            Some(&model_id),
        );

        let stable_id = task.stable_id.clone();
        let prompt = task.prompt.clone();
        let max_tokens = task.max_tokens;
        let deadline_ms = task.deadline_ms;
        let ipfs_url = self.ipfs_url.clone();
        let cache_ref = Arc::clone(&self.inference_cache);
        let runtime_generation = self.runtime_generation;
        tokio::spawn(async move {
            let lease = match keryx_miner::slm::acquire_inference_card_async(&model_id, deadline_ms).await {
                Some(lease) => lease,
                None => {
                    warn!("OPoI AiTask [{}]: all eligible cards busy through deadline — skipping", stable_id);
                    runtime_attempt.busy();
                    publisher.publish(DetachedTaskOutcome::Ai(None));
                    let mut cache = cache_ref.lock().await;
                    cache.in_progress.remove(&cache_key);
                    keryx_miner::runtime_stats::set_connection_inference_queue(
                        runtime_generation,
                        cache.in_progress.len(),
                        MAX_DETACHED_INFERENCE_TASKS,
                    );
                    return;
                }
            };
            let gpu = lease.gpu();
            runtime_attempt.set_gpu(gpu);
            let pause = crate::miner::begin_network_inference_pause();
            info!("OPoI AiTask [{}]: inference on GPU {} ({})", stable_id, gpu, crate::miner::inference_pause_scope());
            if let Err(e) = tokio::task::spawn_blocking(move || {
                run_inference_and_upload(
                    gpu, model_id, prompt, max_tokens, ipfs_url, stable_id, cache_key, cache_ref, publisher, pause,
                    lease, runtime_attempt, runtime_generation,
                );
            })
            .await
            {
                warn!("OPoI AiTask: inference/upload worker failed: {e}");
            }
        });

        false
    }
}

impl Drop for StratumHandler {
    fn drop(&mut self) {
        // The connection ended before the pool answered the subscribe: either a pool that cannot
        // parse the zstd job header request, or one that was down. See `NotifyProbe`.
        if self.subscribe_id.is_some() && !self.subscribe_answered {
            note_subscribe_outcome(&self.proof_encoding.pool, self.notify_zstd_asked, false);
        }
        keryx_miner::runtime_stats::connection_lost(self.runtime_generation, "Pool connection closed");
        self.log_handler.abort();
        self.block_handle.abort();
        self.sink_handler.abort();
    }
}

// ── Phase 2 OPoI — blocking inference helpers ────────────────────────────────

/// Removes an AiTask's dedup marker even when inference/upload panics. Without this guard a single
/// panic leaves the stable id in `in_progress` forever and every redispatch is silently skipped.
struct InProgressCleanup {
    cache_key: String,
    cache: InferenceCache,
    runtime_generation: u64,
}

impl Drop for InProgressCleanup {
    fn drop(&mut self) {
        let mut cache = self.cache.blocking_lock();
        cache.in_progress.remove(&self.cache_key);
        keryx_miner::runtime_stats::set_connection_inference_queue(
            self.runtime_generation,
            cache.in_progress.len(),
            MAX_DETACHED_INFERENCE_TASKS,
        );
    }
}

/// Runs SLM inference, releases all GPU/PoW guards, then uploads the result to IPFS and caches it.
/// Called from `spawn_blocking` — must not call async functions.
fn run_inference_and_upload(
    gpu: usize,
    model_id: [u8; 32],
    prompt: String,
    max_tokens: usize,
    ipfs_url: String,
    stable_id: String,
    cache_key: String,
    cache: InferenceCache,
    mut publisher: DetachedTaskPublisher,
    pause: crate::miner::InferencePauseGuard,
    lease: keryx_miner::slm::InferenceLease,
    mut runtime_attempt: keryx_miner::runtime_stats::InferenceAttempt,
    runtime_generation: u64,
) {
    let _cleanup = InProgressCleanup { cache_key: cache_key.clone(), cache: Arc::clone(&cache), runtime_generation };
    let inference = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        info!("OPoI [{}]: starting SLM inference (max_tokens={}, GPU {})", stable_id, max_tokens, gpu);
        keryx_miner::slm::try_load_and_run_inference_on(gpu, &model_id, &prompt, max_tokens)
    }));

    // Neither the card lease nor a backend-wide PoW pause is needed by the network upload. Release both
    // before IPFS retries so another request/card and mining can proceed immediately.
    drop(lease);
    drop(pause);

    let text = match inference {
        Ok(Ok(text)) if !text.is_empty() => text,
        Ok(Err(InferenceError::Deferred(reason))) => {
            info!("OPoI [{}]: GPU {} deferred ({}) — request remains retryable", stable_id, gpu, reason);
            runtime_attempt.busy();
            publisher.publish(DetachedTaskOutcome::Busy);
            return;
        }
        Ok(_) => {
            warn!("OPoI [{}]: inference returned empty text — skipping IPFS upload", stable_id);
            runtime_attempt.failed();
            publisher.publish(DetachedTaskOutcome::Ai(None));
            return;
        }
        Err(_) => {
            warn!("OPoI [{}]: inference panicked — request will be retryable", stable_id);
            runtime_attempt.failed();
            publisher.publish(DetachedTaskOutcome::Ai(None));
            return;
        }
    };
    let result_opt = upload_inference_result(&text, &ipfs_url, &stable_id);
    if let Some(result) = result_opt.as_ref() {
        keryx_miner::runtime_stats::record_inference_prepared();
        runtime_attempt.served(result.response_length as usize);
    } else {
        runtime_attempt.failed();
    }
    publisher.publish(DetachedTaskOutcome::Ai(result_opt.clone()));
    let mut guard = cache.blocking_lock();
    if let Some(result) = result_opt {
        if guard.results.len() >= MAX_INFERENCE_CACHE_RESULTS && !guard.results.contains_key(&cache_key) {
            if let Some(evict) = guard.results.keys().next().cloned() {
                guard.results.remove(&evict);
            }
        }
        guard.results.insert(cache_key, result);
    }
}

/// Build a successful `mining.inference_result` line (text returned inline).
fn make_inference_result_ok(req_id: &str, text: String, tokens: u32, ms: u32) -> StratumLine {
    StratumLine {
        id: None,
        payload: StratumLinePayload::StratumCommand(StratumCommand::MiningInferenceResult(InferenceResultParams {
            req_id: req_id.to_string(),
            ok: true,
            text: Some(text),
            tokens: Some(tokens),
            ms: Some(ms),
            error: None,
        })),
        jsonrpc: None,
        error: None,
    }
}

/// Build a failed `mining.inference_result` line.
fn make_inference_result_err(req_id: &str, error: &str) -> StratumLine {
    StratumLine {
        id: None,
        payload: StratumLinePayload::StratumCommand(StratumCommand::MiningInferenceResult(InferenceResultParams {
            req_id: req_id.to_string(),
            ok: false,
            text: None,
            tokens: None,
            ms: None,
            error: Some(error.to_string()),
        })),
        jsonrpc: None,
        error: None,
    }
}

fn make_challenge_response_line(model_id_hex: &str, nonce_hex: &str, result: &str) -> StratumLine {
    StratumLine {
        id: None,
        payload: StratumLinePayload::StratumCommand(StratumCommand::MiningChallengeResponse((
            model_id_hex.to_string(),
            nonce_hex.to_string(),
            result.to_string(),
        ))),
        jsonrpc: None,
        error: None,
    }
}

fn upload_inference_result(text: &str, ipfs_url: &str, stable_id: &str) -> Option<InferenceResult> {
    // Token count mirrors the solo grpc path's `result.split_whitespace().count()` — this is the
    // `response_length` the V2 responder signature covers, so the pool must commit the same value.
    let response_length = text.split_whitespace().count() as u32;
    match crate::ipfs::upload_with_recovery(text, ipfs_url) {
        Ok(cid_bytes) => {
            // Convert raw 34-byte multihash to base58 CIDv0 string via AiResponsePayload helper.
            let cid_b58 = keryx_inference::AiResponsePayload::new([0u8; 32], 0, cid_bytes, 0).cid_v0();
            info!("OPoI [{}]: inference complete, IPFS CID={}", stable_id, cid_b58);
            Some(InferenceResult { cid_b58, response_length })
        }
        Err(e) => {
            warn!("OPoI [{}]: IPFS upload failed: {}", stable_id, e);
            None
        }
    }
}

#[cfg(test)]
mod job_id_daa_tests {
    use super::{extranonce_assignment, is_pool_block_candidate, job_id_daa, record_forwarded_pool_candidate};
    use crate::target::{network_target_from_compact_target, Uint256};
    use std::cell::Cell;

    #[test]
    fn pool_block_candidate_uses_inclusive_exact_network_target() {
        let target = Uint256::from_u64(42);
        assert!(is_pool_block_candidate(Some(Uint256::from_u64(41)), Some(target)));
        assert!(is_pool_block_candidate(Some(target), Some(target)));
        assert!(!is_pool_block_candidate(Some(Uint256::from_u64(43)), Some(target)));

        // Cross a 64-bit limb so a byte-order or lexicographic comparison regression is visible.
        let limb_target = Uint256([0, 1, 0, 0]);
        assert!(is_pool_block_candidate(Some(Uint256([u64::MAX, 0, 0, 0])), Some(limb_target)));
        assert!(is_pool_block_candidate(Some(limb_target), Some(limb_target)));
        assert!(!is_pool_block_candidate(Some(Uint256([1, 1, 0, 0])), Some(limb_target)));
    }

    #[test]
    fn pool_block_candidate_requires_valid_job_target_and_pow() {
        assert!(!is_pool_block_candidate(Some(Uint256::from_u64(1)), None));
        assert!(!is_pool_block_candidate(
            Some(Uint256::from_u64(1)),
            network_target_from_compact_target(0x2200_0101)
        ));
        assert!(!is_pool_block_candidate(None, Some(Uint256::from_u64(42))));
    }

    #[test]
    fn pool_candidate_accounting_requires_successful_forward_and_runs_once() {
        let calls = Cell::new(0u32);
        let record = |_| calls.set(calls.get() + 1);

        record_forwarded_pool_candidate(&Err::<(), _>(()), true, Some(2), record);
        assert_eq!(calls.get(), 0, "failed forwarding must not count a candidate");

        record_forwarded_pool_candidate(&Ok::<_, ()>(()), true, Some(2), record);
        assert_eq!(calls.get(), 1, "one successfully forwarded candidate is counted once");

        record_forwarded_pool_candidate(&Ok::<_, ()>(()), false, Some(2), record);
        assert_eq!(calls.get(), 1, "an ordinary non-candidate share is not counted");
    }

    #[test]
    fn extranonce_assignment_validates_edges_without_shifting_by_64() {
        assert_eq!(extranonce_assignment("ab", 0).unwrap(), (0, 0xab));
        assert_eq!(extranonce_assignment("ab", 1).unwrap(), (0xff, 0xab00));
        assert_eq!(extranonce_assignment("12345678", 4).unwrap(), (0xffff_ffff, 0x1234_5678_0000_0000));
        assert_eq!(extranonce_assignment("", 8).unwrap(), (u64::MAX, 0));
        assert_eq!(extranonce_assignment("0", 8).unwrap(), (u64::MAX, 0));
        assert!(extranonce_assignment("1", 8).is_err());
        assert!(extranonce_assignment("1", 9).is_err());
        assert!(extranonce_assignment("100000000000000", 1).is_err());
    }

    #[test]
    fn v4_relaunch_three_field_reads_middle_as_daa() {
        // <random>_<daa>_<extraNonce> — DAA is the MIDDLE field, not the trailing extraNonce.
        assert_eq!(job_id_daa("e3916d71_79834287_1"), Some(79834287));
        assert_eq!(job_id_daa("32fc29f1_500000_42"), Some(500000));
    }

    #[test]
    fn h6_two_field_reads_last_as_daa() {
        // <random>_<daa> — legacy layout, DAA is the last field.
        assert_eq!(job_id_daa("32fc29f1_500000"), Some(500000));
    }

    #[test]
    fn no_numeric_daa_field_is_none() {
        assert_eq!(job_id_daa("deadbeef"), None); // suffix-less (older pools)
        assert_eq!(job_id_daa(""), None);
        assert_eq!(job_id_daa("abcd_xyz"), None); // non-numeric daa field
        assert_eq!(job_id_daa("abcd__1"), None); // empty daa field
    }
}

/// How long a pool `mining.ai_request` waits for a free card before the rig replies busy (46).
/// `KERYX_AI_BUSY_WAIT_MS` (1..=30000), default 5000 ms: long enough for a short answer already
/// running on the card to finish, short enough that the pool can still re-dispatch in time.
/// How long a request looks for a free card before it is marked as waiting.
const AI_FREE_CARD_PROBE_MS: u64 = 250;
/// How long a request waits for a card while an opening replay that can yield holds it: the
/// replay gives the card up after its current engine pass, which takes seconds.
const AI_OPENING_YIELD_WAIT_MS: u64 = 20_000;
/// How often one opening replay gives its card up to requests before it runs to the end.
const MAX_OPENING_YIELDS: u32 = 2;

fn ai_busy_wait_ms() -> u64 {
    std::env::var("KERYX_AI_BUSY_WAIT_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| (1..=keryx_miner::slm::DEFAULT_INFERENCE_DEADLINE_MS).contains(&ms))
        .unwrap_or(5_000)
}

/// What a connection last told the pool about its models (upstream H18): the declared model ids and
/// the model this worker traces with its tier, both as of the last job's DAA.
#[derive(Debug, PartialEq, Eq)]
struct ModelAnnouncement {
    ids: Vec<String>,
    trace_model: Option<([u8; 32], u8)>,
}

impl ModelAnnouncement {
    /// `loaded` keeps the fork's declaration order (upstream sorts the ids).
    fn new(loaded: Vec<[u8; 32]>, job_daa: u64) -> Self {
        // No job yet (DAA 0): the active lineup is unknown, so no trace model is announced; the first
        // job then changes the announcement and triggers the re-declare (as upstream).
        let trace_model = if job_daa == 0 { None } else { loaded.iter().find_map(|id| pom_tier_index(id, job_daa).map(|tier| (*id, tier))) };
        let ids: Vec<_> = loaded.into_iter().map(hex::encode).collect();
        Self { ids, trace_model }
    }
}

/// Why the trace `request` asks for cannot be served at `job_daa` (upstream H18): the tier must be
/// the one its model serves in the lineup active at the job's DAA.
fn trace_refusal(request: &ai::AiRequest, job_daa: u64) -> Option<&'static str> {
    // Before the first job its DAA is unknown: nothing that depends on it can be checked yet.
    let known = job_daa != 0;
    // Upstream v0.6.3: stratum refuses what solo mode refuses - an untraced request once answers
    // must be verifiable, and a traced one without attention once the attention rule is active.
    let Some(trace) = request.trace.as_ref() else {
        return (known && job_daa >= keryx_miner::pom::verifiable_inference_activation_daa()).then_some("untraced answers are not served");
    };
    if !trace.chain {
        return Some("untraced-chain answers are not served");
    }
    if known && !trace.attention && keryx_miner::trace::attention_active(job_daa) {
        return Some("answers without attention are not served");
    }
    if known && pom_tier_index(&request.model_id, job_daa) != Some(trace.tier) {
        return Some("trace tier does not match the model");
    }
    None
}

#[cfg(test)]
mod h18_trace_selection_tests {
    use super::{ai, trace_refusal, ModelAnnouncement};
    use base64::{engine::general_purpose::STANDARD as BASE64, Engine};

    #[test]
    fn inference_announcement_refreshes_on_first_job_and_h18() {
        use keryx_miner::models::{GEMMA_4_12B_ABLITERATED, GEMMA_4_26B_A4B};

        let h18 = keryx_miner::pom::h18_activation_daa();
        let legacy = GEMMA_4_12B_ABLITERATED.model_id;
        let next = GEMMA_4_26B_A4B.model_id;
        let unknown = ModelAnnouncement::new(vec![legacy, next], 0);
        let before = ModelAnnouncement::new(vec![legacy, next], h18 - 1);
        let after = ModelAnnouncement::new(vec![legacy, next], h18);

        assert_eq!(unknown.trace_model, None);
        assert_eq!(before.trace_model, Some((legacy, 2)));
        assert_eq!(after.trace_model, Some((next, 2)));
        assert_eq!(unknown.ids, before.ids);
        assert_eq!(before.ids, after.ids);
        assert_ne!(unknown, before);
        assert_ne!(before, after);
    }

    #[test]
    fn trace_requests_use_the_active_model_and_tier() {
        use keryx_miner::models::{GEMMA_4_12B_ABLITERATED, GEMMA_4_26B_A4B};

        let h18 = keryx_miner::pom::h18_activation_daa();
        let request = |model_id: [u8; 32], tier: u8| {
            let hash = "ab".repeat(32);
            ai::AiRequest::parse_ext(
                (hash.clone(), hash.clone(), hash, hex::encode(model_id), BASE64.encode("Describe a leaf."), 24, "0".into()),
                Some(&serde_json::json!({ "trace": { "tier": tier, "chain": true } })),
            )
            .unwrap()
        };
        let legacy = request(GEMMA_4_12B_ABLITERATED.model_id, 2);
        let next = request(GEMMA_4_26B_A4B.model_id, 2);
        let wrong_tier = request(GEMMA_4_26B_A4B.model_id, 1);
        let mismatch = Some("trace tier does not match the model");

        assert_eq!(trace_refusal(&legacy, 0), None);
        assert_eq!(trace_refusal(&legacy, h18 - 1), None);
        assert_eq!(trace_refusal(&next, h18 - 1), mismatch);
        assert_eq!(trace_refusal(&legacy, h18), mismatch);
        assert_eq!(trace_refusal(&next, h18), None);
        assert_eq!(trace_refusal(&wrong_tier, h18), mismatch);

        // Upstream v0.6.3: stratum refuses what solo mode refuses.
        let with_ext = |ext: Option<serde_json::Value>| {
            let hash = "ab".repeat(32);
            ai::AiRequest::parse_ext(
                (hash.clone(), hash.clone(), hash, hex::encode(GEMMA_4_26B_A4B.model_id), BASE64.encode("Describe a leaf."), 24, "0".into()),
                ext.as_ref(),
            )
            .unwrap()
        };
        let untraced = with_ext(None);
        let no_attention = with_ext(Some(serde_json::json!({ "trace": { "tier": 2, "chain": true, "attention": false } })));
        assert!(untraced.trace.is_none());
        assert_eq!(trace_refusal(&untraced, 0), None);
        assert_eq!(trace_refusal(&untraced, h18), Some("untraced answers are not served"));
        assert_eq!(trace_refusal(&no_attention, 0), None);
        assert_eq!(trace_refusal(&no_attention, h18), Some("answers without attention are not served"));
    }
}

#[cfg(test)]
mod proof_encoding_tests {
    use super::*;
    use crate::client::stratum::statum_codec::{StratumLinePayload, StratumResult};
    use base64::Engine;

    fn subs(entries: &[(&str, &str)]) -> Vec<(String, String)> {
        entries.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn hex_until_the_pool_offers_base64() {
        let enc = ProofEncoding::default();
        let proof: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
        assert_eq!(enc.encode(1, &proof), hex::encode(&proof));
        enc.absorb_subscribe(&subs(&[("mining.notify", "abc"), ("keryx.proof_encoding", "hex")]));
        assert_eq!(enc.encode(2, &proof), hex::encode(&proof));
        assert!(enc.answered(1).is_none() && enc.answered(2).is_none());
    }

    #[test]
    fn base64_round_trip_and_tag() {
        let enc = ProofEncoding::default();
        enc.absorb_subscribe(&subs(&[("mining.notify", "abc"), (PROOF_ENCODING_KEY, PROOF_ENCODING_B64)]));
        for len in [0usize, 1, 2, 3, 452_705, 487_281] {
            let proof: Vec<u8> = (0..len).map(|i| (i * 7 + 3) as u8).collect();
            let s = enc.encode(len as u32, &proof);
            let body = s.strip_prefix(PROOF_B64_PREFIX).expect("tagged");
            assert_eq!(body.len(), len.div_ceil(3) * 4);
            assert!(!s.contains('\n') && !s.contains('\\'));
            assert_eq!(base64::engine::general_purpose::STANDARD.decode(body).unwrap(), proof);
            assert_eq!(enc.answered(len as u32), Some(ProofEnc::B64));
        }
        // a hex proof never contains the tag separator, so the pool can always tell them apart
        assert!(!hex::encode([0xffu8; 64]).contains(':'));
    }

    #[test]
    fn any_error_for_a_base64_submit_falls_back_to_hex() {
        let enc = ProofEncoding::for_pool("test-pool-fallback:1");
        enc.absorb_subscribe(&subs(&[(PROOF_ENCODING_KEY, PROOF_ENCODING_B64)]));
        let proof = vec![1u8, 2, 3];
        assert!(enc.encode(7, &proof).starts_with(PROOF_B64_PREFIX));
        assert_eq!(enc.answered(7), Some(ProofEnc::B64));
        // Upstream first-contact: an unexplained refusal costs base64 only at the third in a row.
        assert!(!enc.rejected(ProofEnc::B64, &ErrorCode::Unknown, "pom proof not hex"));
        assert!(!enc.rejected(ProofEnc::B64, &ErrorCode::Unknown, "pom proof not hex"));
        assert!(enc.encode(70, &proof).starts_with(PROOF_B64_PREFIX));
        assert!(enc.rejected(ProofEnc::B64, &ErrorCode::Unknown, "pom proof not hex"));
        assert_eq!(enc.encode(8, &proof), "010203");
        assert!(enc.answered(8).is_none());
        // a reconnect to the same pool that re-advertises base64 stays on hex
        let again = ProofEncoding::for_pool("test-pool-fallback:1");
        again.absorb_subscribe(&subs(&[(PROOF_ENCODING_KEY, PROOF_ENCODING_B64)]));
        assert_eq!(again.encode(9, &proof), "010203");
        // a different pool is unaffected
        let other = ProofEncoding::for_pool("test-pool-other:1");
        other.absorb_subscribe(&subs(&[(PROOF_ENCODING_KEY, PROOF_ENCODING_B64)]));
        assert!(other.encode(10, &proof).starts_with(PROOF_B64_PREFIX));
    }

    #[test]
    fn subscribe_result_with_the_encoding_entry_parses() {
        let raw = r#"{"id":0,"result":[[["mining.notify","1"],["keryx.proof_encoding","b64"]],"a1b2",6],"error":null}"#;
        let line: StratumLine = serde_json::from_str(raw).unwrap();
        match line.payload {
            StratumLinePayload::StratumResult { result: StratumResult::Subscribe((s, ex, n)) } => {
                assert_eq!(ex, "a1b2");
                assert_eq!(n, 6);
                let enc = ProofEncoding::default();
                enc.absorb_subscribe(&s);
                assert!(enc.encode(1, &[0u8]).starts_with(PROOF_B64_PREFIX));
            }
            other => panic!("unexpected {:?}", other),
        }
    }

    #[test]
    fn id_less_result_parses_as_a_result() {
        // `{"id":null,"result":true}` must decode (it is then ignored, not treated as fatal).
        let line: StratumLine = serde_json::from_str(r#"{"id":null,"result":true,"error":null}"#).unwrap();
        assert!(line.id.is_none());
        assert!(matches!(line.payload, StratumLinePayload::StratumResult { .. }));
    }
}

#[cfg(test)]
mod zstd_tests {
    use super::*;
    use crate::client::stratum::statum_codec::{MiningSubscribe, StratumCommand, StratumLinePayload, StratumResult};
    use base64::Engine;
    use sha2::{Digest, Sha256};

    const B64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

    fn subs(entries: &[(&str, &str)]) -> Vec<(String, String)> {
        entries.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    fn vector() -> serde_json::Value {
        serde_json::from_str(include_str!("../../tests/data/stratum-zstd/test-vector-notify-zstd.json")).unwrap()
    }

    /// The pool's check of a zstd proof (spec §5): strict base64, one frame without a dictionary
    /// that declares a content size of 1..=1 MiB, bounded decompression, output length == declared.
    fn pool_decode_proof(field: &str) -> Result<Vec<u8>, String> {
        let body = field.strip_prefix(PROOF_ZSTD_PREFIX).ok_or("no tag")?;
        if body.len() % 4 != 0 {
            return Err("base64 length".into());
        }
        let frame = B64.decode(body).map_err(|e| e.to_string())?;
        if frame.len() < 6 || frame[..4] != [0x28, 0xb5, 0x2f, 0xfd] {
            return Err("magic".into());
        }
        let fhd = frame[4];
        let (fcs_flag, single_segment, dict_flag) = (fhd >> 6, fhd & 0x20 != 0, fhd & 3);
        if dict_flag != 0 {
            return Err("dictionary".into());
        }
        if fcs_flag == 0 && !single_segment {
            return Err("no declared content size".into());
        }
        let at = 5 + usize::from(!single_segment);
        let width = [1usize, 2, 4, 8][fcs_flag as usize];
        let raw = frame.get(at..at + width).ok_or("short frame header")?;
        let mut le = [0u8; 8];
        le[..width].copy_from_slice(raw);
        let declared = u64::from_le_bytes(le) + if fcs_flag == 1 { 256 } else { 0 };
        if declared == 0 || declared > 1 << 20 {
            return Err(format!("declared size {declared}"));
        }
        let out = zstd::bulk::decompress(&frame, 1 << 20).map_err(|e| e.to_string())?;
        if out.len() as u64 != declared {
            return Err("length differs from the declared size".into());
        }
        Ok(out)
    }

    #[test]
    fn pool_test_vector_decodes_to_the_expected_header() {
        let v = vector();
        let field = v["field"].as_str().unwrap();
        assert!(field.starts_with(NOTIFY_ZSTD_PREFIX));
        let (bytes, compressed) = decode_notify_header(field).unwrap();
        assert!(compressed);
        assert_eq!(bytes.len() as u64, v["decoded_len"].as_u64().unwrap());
        assert_eq!(hex::encode(Sha256::digest(&bytes)), v["decoded_sha256"].as_str().unwrap());
        assert_eq!(hex::encode(&bytes), v["decoded_hex"].as_str().unwrap());

        // The hex form of the same header gives the same bytes and the same decoded header.
        let (plain, compressed) = decode_notify_header(v["decoded_hex"].as_str().unwrap()).unwrap();
        assert!(!compressed);
        assert_eq!(plain, bytes);
        let a = <crate::proto::RpcBlockHeader as prost::Message>::decode(bytes.as_slice()).unwrap();
        let b = <crate::proto::RpcBlockHeader as prost::Message>::decode(plain.as_slice()).unwrap();
        assert_eq!(a, b);
        assert!(!a.parents.is_empty());
    }

    #[test]
    fn notify_line_with_a_zstd_header_parses_as_a_v4_job() {
        let v = vector();
        let field = v["field"].as_str().unwrap();
        let raw = format!(
            r#"{{"id":null,"method":"mining.notify","params":["1a2b","{field}",1764700000000,123456789,486604799,""]}}"#
        );
        let line: StratumLine = serde_json::from_str(&raw).unwrap();
        match line.payload {
            StratumLinePayload::StratumCommand(StratumCommand::MiningNotify(MiningNotify::MiningNotifyV4((id, header, _, daa, _, seed)))) => {
                assert_eq!(id, "1a2b");
                assert_eq!(daa, 123456789);
                assert_eq!(seed, "");
                assert_eq!(header, field);
                assert!(decode_notify_header(&header).unwrap().1);
            }
            other => panic!("unexpected {:?}", other),
        }
    }

    #[test]
    fn undecodable_headers_are_errors_not_panics() {
        assert!(matches!(decode_notify_header("zstd:not base64 !!"), Err(NotifyHeaderError::Zstd(_))));
        // valid base64 of bytes that are not a zstd frame
        let not_zstd = format!("zstd:{}", B64.encode(b"this is definitely not a zstd frame"));
        assert!(matches!(decode_notify_header(&not_zstd), Err(NotifyHeaderError::Zstd(_))));
        // a truncated frame
        let frame = zstd::bulk::compress(&vec![7u8; 50_000], 3).unwrap();
        let cut = format!("zstd:{}", B64.encode(&frame[..frame.len() - 3]));
        assert!(matches!(decode_notify_header(&cut), Err(NotifyHeaderError::Zstd(_))));
        assert!(matches!(decode_notify_header("zstd:"), Err(NotifyHeaderError::Zstd(_))));
        let empty = format!("zstd:{}", B64.encode(zstd::bulk::compress(&[], 3).unwrap()));
        assert!(matches!(decode_notify_header(&empty), Err(NotifyHeaderError::Zstd(_))));
        // no tag and not hex
        assert!(matches!(decode_notify_header("xyz"), Err(NotifyHeaderError::Hex(_))));
        assert_eq!(decode_notify_header("00ff").unwrap(), (vec![0u8, 255], false));
    }

    #[test]
    fn a_frame_that_expands_past_the_bound_is_refused() {
        // 8 MiB of zeros is a frame of well under 1 KiB, with or without a declared size.
        let big = vec![0u8; 8 << 20];
        let declared = zstd::bulk::compress(&big, 3).unwrap();
        let undeclared = zstd::stream::encode_all(big.as_slice(), 3).unwrap();
        for frame in [declared, undeclared] {
            assert!(frame.len() < 4096);
            let field = format!("zstd:{}", B64.encode(&frame));
            assert!(matches!(decode_notify_header(&field), Err(NotifyHeaderError::Zstd(_))));
        }
        // exactly the bound still decodes; one byte more does not
        let at = format!("zstd:{}", B64.encode(zstd::bulk::compress(&vec![0u8; NOTIFY_HEADER_MAX], 3).unwrap()));
        assert_eq!(decode_notify_header(&at).unwrap().0.len(), NOTIFY_HEADER_MAX);
        let over = format!("zstd:{}", B64.encode(zstd::bulk::compress(&vec![0u8; NOTIFY_HEADER_MAX + 1], 3).unwrap()));
        assert!(decode_notify_header(&over).is_err());
    }

    #[test]
    fn real_headers_round_trip_and_shrink() {
        let v: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/data/stratum-zstd/real-headers-20261202.json")).unwrap();
        fn collect(v: &serde_json::Value, out: &mut Vec<String>) {
            match v {
                serde_json::Value::String(s) if s.len() > 1000 && s.bytes().all(|b| b.is_ascii_hexdigit()) => out.push(s.clone()),
                serde_json::Value::Array(a) => a.iter().for_each(|x| collect(x, out)),
                serde_json::Value::Object(o) => o.values().for_each(|x| collect(x, out)),
                _ => {}
            }
        }
        let mut headers = Vec::new();
        collect(&v, &mut headers);
        assert_eq!(headers.len(), 44);
        let (mut hex_len, mut wire_len) = (0usize, 0usize);
        for h in &headers {
            let raw = hex::decode(h).unwrap();
            // what the pool does: zstd level 3, padded standard base64, "zstd:" tag
            let field = format!("zstd:{}", B64.encode(zstd::bulk::compress(&raw, 3).unwrap()));
            let (bytes, compressed) = decode_notify_header(&field).unwrap();
            assert!(compressed);
            assert_eq!(bytes, raw);
            assert!(<crate::proto::RpcBlockHeader as prost::Message>::decode(bytes.as_slice()).is_ok());
            hex_len += h.len();
            wire_len += field.len();
        }
        assert!(wire_len * 10 < hex_len, "{wire_len} of {hex_len}");
    }

    #[test]
    fn subscribe_with_the_notify_request_serialises_as_three_params() {
        let line = StratumLine {
            id: Some(1),
            payload: StratumLinePayload::StratumCommand(StratumCommand::Subscribe(MiningSubscribe::MiningSubscribeOptions3((
                "keryx-miner-supr/0".into(),
                KERYX_STRATUM_DAA_CAPABILITY.into(),
                format!("{}={}", NOTIFY_ENCODING_KEY, NOTIFY_ENCODING_ZSTD),
            )))),
            jsonrpc: None,
            error: None,
        };
        let v: serde_json::Value = serde_json::from_str(&serde_json::to_string(&line).unwrap()).unwrap();
        assert_eq!(v["method"], "mining.subscribe");
        assert_eq!(v["params"], serde_json::json!(["keryx-miner-supr/0", "keryx-stratum-v3", "keryx.notify_encoding=zstd"]));
    }

    #[test]
    fn subscribe_results_with_and_without_the_new_entries_parse() {
        let all = r#"{"id":1,"result":[[["mining.set_difficulty","x"],["mining.notify","y"],["keryx.proof_encoding","b64"],["keryx.proof_encoding","zstd"],["keryx.notify_encoding","zstd"]],"00",8],"error":null}"#;
        let old = r#"{"id":1,"result":[[["mining.set_difficulty","x"],["mining.notify","y"],["keryx.proof_encoding","b64"]],"00",8],"error":null}"#;
        let none = r#"{"id":1,"result":[[["mining.set_difficulty","x"],["mining.notify","y"]],"00",8],"error":null}"#;
        let expect = [(all, Some(PROOF_ZSTD_PREFIX), true), (old, Some(PROOF_B64_PREFIX), false), (none, None, false)];
        for (i, (raw, prefix, notify)) in expect.into_iter().enumerate() {
            let line: StratumLine = serde_json::from_str(raw).unwrap();
            let StratumLinePayload::StratumResult { result: StratumResult::Subscribe((s, ex, n)) } = line.payload else {
                panic!("not a subscribe result: {raw}");
            };
            assert_eq!((ex.as_str(), n), ("00", 8));
            assert_eq!(s.iter().any(|(k, v)| k == NOTIFY_ENCODING_KEY && v == NOTIFY_ENCODING_ZSTD), notify);
            let enc = ProofEncoding::for_pool(&format!("test-pool-parse-{i}:1"));
            enc.absorb_subscribe(&s);
            let out = enc.encode(1, &[1u8, 2, 3]);
            match prefix {
                Some(p) => assert!(out.starts_with(p), "{out}"),
                None => assert_eq!(out, "010203"),
            }
        }
    }

    #[test]
    fn real_proofs_round_trip_through_the_pool_check() {
        let enc = ProofEncoding::for_pool("test-pool-zstd-roundtrip:1");
        enc.absorb_subscribe(&subs(&[(PROOF_ENCODING_KEY, PROOF_ENCODING_B64), (PROOF_ENCODING_KEY, PROOF_ENCODING_ZSTD)]));
        let proofs: [&[u8]; 2] = [
            include_bytes!("../../tests/data/stratum-zstd/real-proof-t-a-329505.bin"),
            include_bytes!("../../tests/data/stratum-zstd/real-proof-t-b-424545.bin"),
        ];
        for (i, proof) in proofs.into_iter().enumerate() {
            let field = enc.encode(i as u32, proof);
            let body = field.strip_prefix(PROOF_ZSTD_PREFIX).expect("zstd tag");
            assert!(!field.contains('\n') && !field.contains('\\') && body.len() % 4 == 0);
            // the frame declares the proof size (single-segment frames always do)
            let frame = B64.decode(body).unwrap();
            assert!(frame[4] >> 6 != 0 || frame[4] & 0x20 != 0);
            assert_eq!(zstd::zstd_safe::get_frame_content_size(&frame).unwrap(), Some(proof.len() as u64));
            assert_eq!(pool_decode_proof(&field).unwrap(), proof);
            // smaller than the base64 form
            assert!(field.len() < PROOF_B64_PREFIX.len() + proof.len().div_ceil(3) * 4);
            assert_eq!(enc.answered(i as u32), Some(ProofEnc::Zstd));
        }
        // the pool check does refuse what it should: a truncated frame and one without a size
        let frame = zstd::bulk::compress(proofs[0], 1).unwrap();
        let cut = &frame[..frame.len() - (frame.len() % 3) - 300];
        assert!(pool_decode_proof(&format!("zstd:{}", B64.encode(cut))).is_err());
        let unsized_frame = zstd::stream::encode_all(proofs[0], 1).unwrap();
        assert!(pool_decode_proof(&format!("zstd:{}", B64.encode(unsized_frame))).is_err());
    }

    #[test]
    fn refused_zstd_falls_back_to_base64_then_hex_and_stays_there() {
        let pool = "test-pool-zstd-fallback:1";
        let offer = subs(&[(PROOF_ENCODING_KEY, PROOF_ENCODING_B64), (PROOF_ENCODING_KEY, PROOF_ENCODING_ZSTD)]);
        let proof = vec![9u8; 5000];
        let enc = ProofEncoding::for_pool(pool);
        enc.absorb_subscribe(&offer);
        assert!(enc.encode(1, &proof).starts_with(PROOF_ZSTD_PREFIX));
        let how = enc.answered(1).unwrap();
        for _ in 0..UNEXPLAINED_REFUSALS_BEFORE_FALLBACK - 1 {
            assert!(!enc.rejected(how, &ErrorCode::Unknown, "unsupported proof encoding"));
        }
        assert!(enc.rejected(how, &ErrorCode::Unknown, "unsupported proof encoding"));
        assert!(enc.encode(2, &proof).starts_with(PROOF_B64_PREFIX));
        // a reconnect to the same pool that offers zstd again stays on base64
        let again = ProofEncoding::for_pool(pool);
        again.absorb_subscribe(&offer);
        assert!(again.encode(3, &proof).starts_with(PROOF_B64_PREFIX));
        // and a refused base64 proof still ends at hex
        let how = again.answered(3).unwrap();
        assert_eq!(how, ProofEnc::B64);
        assert!(again.rejected(how, &ErrorCode::NotSubscribed, "pom proof not hex"));
        assert_eq!(again.encode(4, &proof), hex::encode(&proof));
        let third = ProofEncoding::for_pool(pool);
        third.absorb_subscribe(&offer);
        assert_eq!(third.encode(5, &proof), hex::encode(&proof));
        // a pool that offers zstd only falls straight to hex
        let only = ProofEncoding::for_pool("test-pool-zstd-only:1");
        only.absorb_subscribe(&subs(&[(PROOF_ENCODING_KEY, PROOF_ENCODING_ZSTD)]));
        assert!(only.encode(6, &proof).starts_with(PROOF_ZSTD_PREFIX));
        assert!(!only.rejected(ProofEnc::Zstd, &ErrorCode::Unknown, "x"));
        assert!(!only.rejected(ProofEnc::Zstd, &ErrorCode::Unknown, "x"));
        assert!(only.rejected(ProofEnc::Zstd, &ErrorCode::Unknown, "x"));
        assert_eq!(only.encode(7, &proof), hex::encode(&proof));
    }

    /// Upstream first-contact ffa6bab: unexplained refusals cost an encoding only three in a row;
    /// an accepted share in between starts the count again, and the count survives a reconnect.
    #[test]
    fn unexplained_refusals_cost_an_encoding_only_three_in_a_row() {
        let pool = "test-pool-unexplained:1";
        let offer = subs(&[(PROOF_ENCODING_KEY, PROOF_ENCODING_B64)]);
        let proof = vec![7u8; 64];
        let enc = ProofEncoding::for_pool(pool);
        enc.absorb_subscribe(&offer);
        assert!(!enc.rejected(ProofEnc::B64, &ErrorCode::Unknown, "x"));
        assert!(!enc.rejected(ProofEnc::B64, &ErrorCode::Unknown, "x"));
        // accepted: the run ends
        assert!(enc.encode(1, &proof).starts_with(PROOF_B64_PREFIX));
        enc.accepted(1);
        assert!(!enc.rejected(ProofEnc::B64, &ErrorCode::Unknown, "x"));
        assert!(!enc.rejected(ProofEnc::B64, &ErrorCode::Unknown, "x"));
        // a reconnect keeps the count: the third refusal in a row falls back
        let again = ProofEncoding::for_pool(pool);
        again.absorb_subscribe(&offer);
        assert!(again.encode(2, &proof).starts_with(PROOF_B64_PREFIX));
        assert!(again.rejected(ProofEnc::B64, &ErrorCode::Unknown, "x"));
        assert_eq!(again.encode(3, &proof), hex::encode(&proof));
    }

    /// Upstream first-contact ffa6bab: shares go out only for the newest jobs.
    #[test]
    fn shares_are_sent_only_for_recent_jobs() {
        let recent = std::sync::Mutex::new(VecDeque::new());
        // before the first job nothing is held back
        assert!(job_is_recent(&recent, "any"));
        for i in 0..RECENT_JOBS_KEPT + 5 {
            note_recent_job(&recent, &format!("job_{i}"));
        }
        note_recent_job(&recent, &format!("job_{}", RECENT_JOBS_KEPT + 4)); // the same job again
        assert_eq!(recent.lock().unwrap().len(), RECENT_JOBS_KEPT);
        assert!(!job_is_recent(&recent, "job_0") && !job_is_recent(&recent, "job_4"));
        assert!(job_is_recent(&recent, "job_5") && job_is_recent(&recent, &format!("job_{}", RECENT_JOBS_KEPT + 4)));
        assert_eq!(SEND_QUEUE_LEN, 64);
    }

    /// A reply leaves before the shares that wait, however many; shares keep their order.
    #[test]
    fn replies_leave_before_waiting_shares() {
        use futures_util::StreamExt;
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let (service, service_rx) = mpsc::channel::<StratumLine>(8);
            let (shares, shares_rx) = mpsc::channel::<StratumLine>(8);
            let mut lanes = OutboundLanes { service: service_rx, shares: shares_rx };
            // Stand-ins for two shares: lines with an id.
            for id in [1u32, 2] {
                shares.send(StratumLine::error_reply(id, ErrorCode::Unknown, "share")).await.unwrap();
            }
            service.send(make_inference_result_err("probe", "busy")).await.unwrap();
            assert_eq!(lanes.next().await.unwrap().id, None);
            assert_eq!(lanes.next().await.unwrap().id, Some(1));
            assert_eq!(lanes.next().await.unwrap().id, Some(2));
            // The stream lives and ends with the service lane.
            drop(shares);
            service.send(make_inference_result_err("probe", "busy")).await.unwrap();
            assert!(lanes.next().await.is_some());
            drop(service);
            assert!(lanes.next().await.is_none());
        });
    }

    /// Upstream first-contact ffa6bab: a trace record waits for the verdict on its answer.
    #[test]
    fn record_uploads_wait_for_the_verdict() {
        use std::sync::atomic::AtomicUsize;
        static RAN: AtomicUsize = AtomicUsize::new(0);
        let up = || Box::new(|| { RAN.fetch_add(1, Ordering::SeqCst); }) as RecordUpload;
        let (a, b, c) = (0xfff0_0001u32, 0xfff0_0002u32, 0xfff0_0003u32);
        hold_record_upload(a, "task-a", up());
        hold_record_upload(b, "task-b", up());
        hold_record_upload(c, "task-c", up());
        // accepted: the caller runs the upload it takes
        let (task, upload) = take_record_upload(a).expect("held");
        assert_eq!(task, "task-a");
        upload();
        assert_eq!(RAN.load(Ordering::SeqCst), 1);
        // rejected: taken and dropped
        assert!(take_record_upload(b).is_some());
        assert!(take_record_upload(b).is_none());
        // no verdict: not due before the limit, sent after it
        release_unanswered_record_uploads(Duration::from_secs(3600));
        assert!(RECORD_UPLOADS.lock().unwrap().as_ref().unwrap().contains_key(&c));
        release_unanswered_record_uploads(Duration::ZERO);
        assert!(take_record_upload(c).is_none());
        for _ in 0..200 {
            if RAN.load(Ordering::SeqCst) >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(RAN.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_stale_share_does_not_cost_the_encoding_but_a_run_of_them_does() {
        let enc = ProofEncoding::for_pool("test-pool-zstd-stale:1");
        enc.absorb_subscribe(&subs(&[(PROOF_ENCODING_KEY, PROOF_ENCODING_B64), (PROOF_ENCODING_KEY, PROOF_ENCODING_ZSTD)]));
        let proof = vec![3u8; 100];
        for code in [ErrorCode::JobNotFound, ErrorCode::DuplicateShare, ErrorCode::LowDifficultyShare, ErrorCode::JobNotFound] {
            assert!(!enc.rejected(ProofEnc::Zstd, &code, "ordinary"));
        }
        assert!(enc.encode(1, &proof).starts_with(PROOF_ZSTD_PREFIX));
        // an accepted share clears the count
        enc.accepted(1);
        for _ in 0..PROOF_ENCODING_SOFT_FAIL_LIMIT - 1 {
            assert!(!enc.rejected(ProofEnc::Zstd, &ErrorCode::JobNotFound, "stale"));
        }
        assert!(enc.encode(2, &proof).starts_with(PROOF_ZSTD_PREFIX));
        // the fifth in a row with nothing accepted is taken as a refusal
        assert!(enc.rejected(ProofEnc::Zstd, &ErrorCode::JobNotFound, "stale"));
        assert!(enc.encode(3, &proof).starts_with(PROOF_B64_PREFIX));
    }

    #[test]
    fn a_pool_restart_does_not_cost_the_notify_request() {
        let pool = "test-pool-probe-restart:1";
        // request unanswered (pool down) -> one plain attempt, also unanswered -> ask again
        note_subscribe_outcome(pool, true, false);
        assert!(!notify_zstd_wanted(pool));
        note_subscribe_outcome(pool, false, false);
        assert!(notify_zstd_wanted(pool));
        // request unanswered, the plain attempt lands after the pool is back: mined on hex for
        // this connection, but the next connection asks again and an answer clears the record
        note_subscribe_outcome(pool, true, false);
        note_subscribe_outcome(pool, false, true);
        assert!(notify_zstd_wanted(pool));
        note_subscribe_outcome(pool, true, true);
        note_subscribe_outcome(pool, true, false);
        note_subscribe_outcome(pool, false, true);
        assert!(notify_zstd_wanted(pool), "an answered request in between resets the count");
    }

    #[test]
    fn a_pool_that_only_answers_the_plain_subscribe_is_given_up_after_two_rounds() {
        let pool = "test-pool-probe-refuses:1";
        assert!(notify_zstd_wanted(pool));
        note_subscribe_outcome(pool, true, false);
        assert!(!notify_zstd_wanted(pool));
        note_subscribe_outcome(pool, false, true);
        assert!(notify_zstd_wanted(pool));
        note_subscribe_outcome(pool, true, false);
        note_subscribe_outcome(pool, false, true);
        assert!(!notify_zstd_wanted(pool));
        assert!(listed(&NOTIFY_ZSTD_REFUSED_BY, pool));
        // a plain subscribe to a pool that never failed changes nothing
        note_subscribe_outcome("test-pool-probe-plain:1", false, true);
        assert!(notify_zstd_wanted("test-pool-probe-plain:1"));
    }

    #[test]
    fn switches_and_remembered_pools_stop_the_notify_request() {
        assert!(notify_zstd_wanted("test-pool-notify-a:1"));
        assert!(list_pool(&NOTIFY_ZSTD_REFUSED_BY, "test-pool-notify-a:1"));
        assert!(!list_pool(&NOTIFY_ZSTD_REFUSED_BY, "test-pool-notify-a:1"));
        assert!(!notify_zstd_wanted("test-pool-notify-a:1"));
        assert!(notify_zstd_wanted("test-pool-notify-b:1"));
    }
}

#[cfg(test)]
mod tls_url_tests {
    use super::{is_stratum_url, tls_server_name};

    #[test]
    fn recognises_the_stratum_schemes() {
        for url in ["stratum+tcp://krx.suprnova.cc:4401", "stratum+ssl://krx.suprnova.cc:4405", "stratum+tls://pool.example:443"] {
            assert!(is_stratum_url(url), "{url}");
        }
        for url in ["grpc://127.0.0.1:22110", "127.0.0.1", "stratum://pool:1", "ssl://pool:1", "STRATUM+SSL://pool:1", "http://pool:1"] {
            assert!(!is_stratum_url(url), "{url}");
        }
    }

    #[test]
    fn tls_server_name_is_the_host_part() {
        assert_eq!(tls_server_name("krx.suprnova.cc:4405"), "krx.suprnova.cc");
        assert_eq!(tls_server_name("[::1]:4405"), "::1");
        assert_eq!(tls_server_name("10.0.0.1:4405"), "10.0.0.1");
        assert_eq!(tls_server_name("pool.example"), "pool.example");
    }

}
