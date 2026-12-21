//! Coordination outcomes are separate from model capability. Waiting for another GPU operation
//! must never withdraw a model, demote a mining tier, or trigger inference-host failover.

use std::collections::HashSet;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Mutex;
use std::thread::ThreadId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferredReason {
    ModelNotRegistered,
    ModelIncomplete,
    CardBusy,
    InstallBusy,
    WalkBusy,
    ProbeBusy,
    HostLoadBusy,
    RetryBackoff,
    /// The card would answer after the request's answer window (see `crate::deadline`).
    Deadline,
}

impl std::fmt::Display for DeferredReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::ModelNotRegistered => "model lineup is still initializing",
            Self::ModelIncomplete => "model files are still staging",
            Self::CardBusy => "serving GPU is busy",
            Self::InstallBusy => "serving GPU is installing its mining model",
            Self::WalkBusy => "serving GPU walk has not drained",
            Self::ProbeBusy => "this model/GPU probe is already in progress",
            Self::HostLoadBusy => "another model operation owns the low-RAM staging permit",
            Self::RetryBackoff => "failed route is waiting for its next recovery probe",
            Self::Deadline => "the request cannot be answered within its window on this card",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InferenceError {
    Deferred(DeferredReason),
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfTestOutcome {
    Passed,
    Deferred(DeferredReason),
    Failed,
}

/// Nonblocking, thread-reentrant host-load permit. An install may call its own inference probe
/// while holding this permit, but another installer/warmer defers without holding any GPU locks.
#[derive(Default)]
pub struct HostLoadGate(Mutex<(Option<ThreadId>, usize)>);

impl HostLoadGate {
    pub const fn new() -> Self { Self(Mutex::new((None, 0))) }

    pub fn try_enter(&self) -> Option<HostLoadPermit<'_>> {
        let current = std::thread::current().id();
        let mut state = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if state.0.is_some_and(|owner| owner != current) {
            return None;
        }
        state.0 = Some(current);
        state.1 += 1;
        Some(HostLoadPermit { gate: self, _thread_bound: PhantomData })
    }
}

pub struct HostLoadPermit<'a> {
    gate: &'a HostLoadGate,
    _thread_bound: PhantomData<Rc<()>>,
}

impl Drop for HostLoadPermit<'_> {
    fn drop(&mut self) {
        let mut state = self.gate.0.lock().unwrap_or_else(|p| p.into_inner());
        debug_assert_eq!(state.0, Some(std::thread::current().id()));
        state.1 -= 1;
        if state.1 == 0 {
            state.0 = None;
        }
    }
}

type ProbeKey = ([u8; 32], usize);

#[derive(Default)]
pub struct ProbeFlights(Mutex<HashSet<ProbeKey>>);

impl ProbeFlights {
    pub fn try_enter(&self, model: [u8; 32], gpu: usize) -> Option<ProbePermit<'_>> {
        let key = (model, gpu);
        let mut active = self.0.lock().unwrap_or_else(|p| p.into_inner());
        active.insert(key).then(|| ProbePermit { flights: self, key })
    }
}

pub struct ProbePermit<'a> {
    flights: &'a ProbeFlights,
    key: ProbeKey,
}

impl Drop for ProbePermit<'_> {
    fn drop(&mut self) {
        self.flights.0.lock().unwrap_or_else(|p| p.into_inner()).remove(&self.key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_probe_has_one_owner_and_other_routes_can_progress() {
        let flights = ProbeFlights::default();
        let owner = flights.try_enter([1; 32], 2).unwrap();
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    assert!(flights.try_enter([1; 32], 2).is_none());
                });
            }
            assert!(flights.try_enter([1; 32], 0).is_some());
            assert!(flights.try_enter([2; 32], 2).is_some());
        });
        // No elapsed-time expiry may let a follower steal a still-running slow owner's probe.
        assert!(flights.try_enter([1; 32], 2).is_none());
        drop(owner);
        assert!(flights.try_enter([1; 32], 2).is_some());
    }

    #[test]
    fn low_ram_permit_is_reentrant_and_releases_on_unwind() {
        let gate = HostLoadGate::default();
        let _ = std::panic::catch_unwind(|| {
            let outer = gate.try_enter().unwrap();
            let inner = gate.try_enter().unwrap();
            std::thread::scope(|s| {
                s.spawn(|| assert!(gate.try_enter().is_none())).join().unwrap();
                drop(inner);
                s.spawn(|| assert!(gate.try_enter().is_none())).join().unwrap();
            });
            let _keep = outer;
            panic!("test unwind");
        });
        std::thread::scope(|s| {
            s.spawn(|| assert!(gate.try_enter().is_some())).join().unwrap();
        });
    }
}


static AI_WORK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A request being answered or an audit opening being built. While any is alive the stall
/// supervisor must not restart the process: on an AMD card a long prompt or a long opening can
/// keep the card away from mining for more than its ten minutes, and a restart there would lose
/// the answer or the opening.
pub struct AiWork(());

/// Marks AI work as running until the returned guard is dropped.
pub fn ai_work() -> AiWork {
    AI_WORK.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    AiWork(())
}

impl Drop for AiWork {
    fn drop(&mut self) {
        AI_WORK.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Whether a request or an opening is being worked on right now.
pub fn ai_work_active() -> bool {
    AI_WORK.load(std::sync::atomic::Ordering::Acquire) > 0
}

// ── A live request outranks an opening replay (0.18.4) ───────────────────────────────────────
// An answer is due within seconds, an audit opening within minutes. A replay used to hold the
// card until it was finished, so a request that arrived meanwhile was refused as busy and, on a
// rig that is the only server of its tier, answered late. The replay now gives the card up
// between two engine passes while a request for the same model is waiting, and is run again
// from the start afterwards (a replay is deterministic).

static REQUESTS_WAITING: Mutex<Vec<[u8; 32]>> = Mutex::new(Vec::new());
static YIELDING_OPENINGS: Mutex<Vec<[u8; 32]>> = Mutex::new(Vec::new());

thread_local! {
    static OPENING_MAY_YIELD: std::cell::Cell<Option<[u8; 32]>> = const { std::cell::Cell::new(None) };
    static OPENING_YIELDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The error text of a replay pass that gave its card up to a waiting request.
pub const OPENING_YIELD_ERR: &str = "opening replay yielded the card to a live request";

fn list_remove(list: &Mutex<Vec<[u8; 32]>>, model_id: &[u8; 32]) {
    let mut l = list.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(i) = l.iter().position(|m| m == model_id) {
        l.swap_remove(i);
    }
}

fn list_has(list: &Mutex<Vec<[u8; 32]>>, model_id: &[u8; 32]) -> bool {
    list.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|m| m == model_id)
}

/// A request for `model_id` that found no free card and is waiting for one.
pub struct RequestWaiting([u8; 32]);

/// Marks a request for `model_id` as waiting for a card until the guard is dropped.
pub fn request_waiting(model_id: &[u8; 32]) -> RequestWaiting {
    REQUESTS_WAITING.lock().unwrap_or_else(|p| p.into_inner()).push(*model_id);
    RequestWaiting(*model_id)
}

impl Drop for RequestWaiting {
    fn drop(&mut self) {
        list_remove(&REQUESTS_WAITING, &self.0);
    }
}

/// Whether a request for `model_id` is waiting for a card right now.
pub fn request_is_waiting(model_id: &[u8; 32]) -> bool {
    list_has(&REQUESTS_WAITING, model_id)
}

/// An opening replay of `model_id` on this thread that may give its card up to a request.
pub struct OpeningYieldScope([u8; 32]);

/// Lets the replay passes of this thread yield to a request for `model_id` until dropped.
pub fn opening_yield_scope(model_id: &[u8; 32]) -> OpeningYieldScope {
    OPENING_MAY_YIELD.with(|c| c.set(Some(*model_id)));
    OPENING_YIELDED.with(|c| c.set(false));
    YIELDING_OPENINGS.lock().unwrap_or_else(|p| p.into_inner()).push(*model_id);
    OpeningYieldScope(*model_id)
}

impl Drop for OpeningYieldScope {
    fn drop(&mut self) {
        OPENING_MAY_YIELD.with(|c| c.set(None));
        list_remove(&YIELDING_OPENINGS, &self.0);
    }
}

/// Whether an opening replay of `model_id` that can yield is running (a request then waits for
/// the end of the current pass instead of being refused as busy).
pub fn yieldable_opening_active(model_id: &[u8; 32]) -> bool {
    list_has(&YIELDING_OPENINGS, model_id)
}

/// Highest DAA a client has reported for a job (0 before the first one).
static CHAIN_DAA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Records the DAA of a job (pool or node). Never moves back.
pub fn note_chain_daa(daa: u64) {
    CHAIN_DAA.fetch_max(daa, std::sync::atomic::Ordering::AcqRel);
}

/// Highest DAA a client has reported; 0 before the first job.
pub fn chain_daa() -> u64 {
    CHAIN_DAA.load(std::sync::atomic::Ordering::Acquire)
}

/// Called before every engine pass of a replay: an error while a request for the model of this
/// thread's yieldable opening is waiting, `Ok` otherwise (always `Ok` outside such an opening).
pub fn opening_yield_point() -> Result<(), String> {
    match OPENING_MAY_YIELD.with(|c| c.get()) {
        Some(model_id) if request_is_waiting(&model_id) => {
            OPENING_YIELDED.with(|c| c.set(true));
            Err(OPENING_YIELD_ERR.to_string())
        }
        _ => Ok(()),
    }
}

/// Whether a replay pass of this thread yielded since the last call or scope; clears the mark.
pub fn take_opening_yielded() -> bool {
    OPENING_YIELDED.with(|c| c.replace(false))
}

#[cfg(test)]
mod opening_yield_tests {
    use super::*;

    const A: [u8; 32] = [0xA1; 32];
    const B: [u8; 32] = [0xB2; 32];

    #[test]
    fn a_replay_outside_a_yield_scope_never_yields() {
        let _w = request_waiting(&A);
        assert!(opening_yield_point().is_ok());
        assert!(!take_opening_yielded());
    }

    #[test]
    fn a_replay_yields_only_to_a_waiting_request_for_its_own_model() {
        let scope = opening_yield_scope(&B);
        assert!(yieldable_opening_active(&B));
        assert!(opening_yield_point().is_ok(), "nobody is waiting");
        let other = request_waiting(&[0xC3; 32]);
        assert!(opening_yield_point().is_ok(), "a request for another model does not interrupt");
        drop(other);
        let w = request_waiting(&B);
        assert_eq!(opening_yield_point().unwrap_err(), OPENING_YIELD_ERR);
        assert!(take_opening_yielded());
        assert!(!take_opening_yielded(), "the mark is cleared by reading it");
        drop(w);
        assert!(opening_yield_point().is_ok(), "the request got its card");
        drop(scope);
        assert!(!yieldable_opening_active(&B));
        let _w = request_waiting(&B);
        assert!(opening_yield_point().is_ok(), "the scope is over");
    }

    #[test]
    fn waiting_marks_are_counted_per_request() {
        let m = [0xD4; 32];
        let a = request_waiting(&m);
        let b = request_waiting(&m);
        drop(a);
        assert!(request_is_waiting(&m));
        drop(b);
        assert!(!request_is_waiting(&m));
    }
}

#[cfg(test)]
mod ai_work_tests {
    #[test]
    fn ai_work_is_active_while_any_guard_lives() {
        // Other tests of this binary do not touch the counter.
        assert!(!super::ai_work_active());
        let a = super::ai_work();
        let b = super::ai_work();
        assert!(super::ai_work_active());
        drop(a);
        assert!(super::ai_work_active());
        drop(b);
        assert!(!super::ai_work_active());
    }
}
