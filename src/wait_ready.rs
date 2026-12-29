//! `--wait-ready`: hold mining AND the OPoI capability declaration until EVERY card in this
//! process has its walk table installed.
//!
//! Why this exists: on RAM-constrained rigs (reported: 4 GB hosts with 8 cards, `--low-ram`),
//! bring-up takes many minutes per card. The moment the FIRST card finishes, its model is
//! declared serveable and the pool starts routing OPoI challenges — which then run starved
//! (host RAM and disk are saturated by the remaining cards' staging) and miss their deadline.
//! Failed challenges cost inference strikes, and a challenge's model-swap/pause machinery
//! landing in the middle of another card's staging can stall bring-up entirely (reported as
//! "stops loading the GPUs and spins in a loop"). Holding the DECLARATION means the pool has
//! nothing to challenge until the rig can actually answer; holding MINING keeps the walk from
//! competing with staging for the same starved host. Enabled by `--wait-ready` or `--low-ram`.
//!
//! Semantics:
//!  - Every GPU worker registers itself at thread start; every successful walk install marks
//!    its card ready. The gate holds while any registered card is not ready (plus a short
//!    startup grace so all workers get to register before the first card can win the race).
//!  - The gate is a LATCH: once open it stays open for the process lifetime. Later transient
//!    uninstalls (model swap while serving, fault recovery, tier change) must not re-suspend
//!    a working rig.
//!  - Safety valve: a card that can never stage (unsupported tier, dead card) must not idle
//!    the rig forever. After KERYX_WAIT_READY_TIMEOUT_SECS (default 2700 = 45 min) the gate
//!    opens with whatever is ready, loudly naming the cards that never made it.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
static OPENED: AtomicBool = AtomicBool::new(false);
static LAST_LOG_SECS: AtomicU64 = AtomicU64::new(0);

fn started() -> &'static Instant {
    static T: OnceLock<Instant> = OnceLock::new();
    T.get_or_init(Instant::now)
}

/// Wall-clock of the FIRST worker registration. The pre-mining startup phase (config, pool
/// connect, plugin init) can itself take a long time on the RAM-starved rigs this flag exists
/// for, so the registration grace must anchor HERE — anchoring it at enable() made the gate
/// give up before the workers even spawned on exactly the target hardware.
fn first_reg() -> &'static OnceLock<Instant> {
    static T: OnceLock<Instant> = OnceLock::new();
    &T
}

/// (registered worker devices, devices with an installed walk, devices permanently unusable)
fn sets() -> &'static Mutex<(BTreeSet<u64>, BTreeSet<u64>, BTreeSet<u64>)> {
    static S: OnceLock<Mutex<(BTreeSet<u64>, BTreeSet<u64>, BTreeSet<u64>)>> = OnceLock::new();
    S.get_or_init(|| Mutex::new((BTreeSet::new(), BTreeSet::new(), BTreeSet::new())))
}

static DEFAULT_TIMEOUT_SECS: AtomicU64 = AtomicU64::new(2700);

/// Changes the safety-valve default (`KERYX_WAIT_READY_TIMEOUT_SECS` still wins). The AMD build
/// holds by default and uses a shorter one: a card that never sets up must not idle the others
/// for 45 minutes on a rig whose operator never asked for the hold.
pub fn set_default_timeout_secs(secs: u64) {
    DEFAULT_TIMEOUT_SECS.store(secs, Ordering::Relaxed);
}

fn timeout_secs() -> u64 {
    std::env::var("KERYX_WAIT_READY_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or_else(|| DEFAULT_TIMEOUT_SECS.load(Ordering::Relaxed))
}

/// How long to hold with ZERO registered workers before concluding that no GPU backend produced
/// a worker and opening the gate. Generous on purpose: on a swap-thrashing low-RAM host, plugin
/// initialization and worker spawn alone can take tens of seconds.
fn noworker_secs() -> u64 {
    std::env::var("KERYX_WAIT_READY_NOWORKER_SECS").ok().and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(120)
}

/// Turn the gate on (from the `--wait-ready` CLI flag, before workers spawn).
pub fn enable() {
    let _ = started(); // pin t0 to enable time
    ENABLED.store(true, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// A GPU worker announces itself (idempotent). Called at worker-thread start, so within the
/// startup grace every card that will ever mine is known.
pub fn register_device(device_id: u64) {
    let _ = first_reg().set(Instant::now());
    if let Ok(mut g) = sets().lock() {
        g.0.insert(device_id);
    }
}

/// A card's walk table finished installing (idempotent). Called from the driver's `install`.
pub fn mark_ready(device_id: u64) {
    let (ready, usable_total) = match sets().lock() {
        Ok(mut g) => {
            g.2.remove(&device_id);
            g.1.insert(device_id);
            let ready = g.1.intersection(&g.0).count();
            let usable = g.0.difference(&g.2).count();
            (ready, usable)
        }
        Err(_) => return,
    };
    if enabled() && !OPENED.load(Ordering::Relaxed) {
        log::info!("--wait-ready: GPU {} is ready ({}/{} cards).", device_id, ready, usable_total);
    }
}

/// Before startup completes, an evicted walk is no longer ready. Once mining has started,
/// model swaps must never close the latch or pause the other cards.
pub fn mark_not_ready(device_id: u64) {
    if let Ok(mut g) = sets().lock() {
        if !OPENED.load(Ordering::Relaxed) {
            g.1.remove(&device_id);
        }
    }
}

/// Mark a registered card as permanently unusable during startup (e.g. an OpenCL worker with no
/// matching discrete Vulkan device on a rig capped at 8 Vulkan devices by Mesa RADV < 24.1).
/// Keeps the remaining usable cards from idling until the 15-45 min safety-valve timeout.
/// If EVERY registered card is unusable (`ready == 0`), the latch still stays closed so OPoI
/// never declares an empty/broken rig.
pub fn mark_unusable(device_id: u64) {
    let (newly_marked, ready, usable_total) = match sets().lock() {
        Ok(mut g) => {
            g.1.remove(&device_id);
            let inserted = g.2.insert(device_id);
            let ready = g.1.intersection(&g.0).count();
            let usable = g.0.difference(&g.2).count();
            (inserted, ready, usable)
        }
        Err(_) => return,
    };
    if newly_marked && enabled() && !OPENED.load(Ordering::Relaxed) {
        log::warn!(
            "--wait-ready: GPU {} cannot initialize and will not hold the remaining cards ({}/{} usable cards ready).",
            device_id,
            ready,
            usable_total
        );
    }
}

/// True while mining and the OPoI declaration must stay held. Cheap; called per batch attempt
/// and per declaration pass.
pub fn holds() -> bool {
    if !ENABLED.load(Ordering::Relaxed) || OPENED.load(Ordering::Relaxed) {
        return false;
    }
    let elapsed = started().elapsed();
    // Keep readiness changes serialized with opening the latch: a concurrent uninstall must
    // not invalidate our all-ready snapshot between checking it and publishing OPENED.
    let ready_sets = match sets().lock() {
        Ok(g) => g,
        Err(_) => return false,
    };
    let missing: Vec<u64> = ready_sets
        .0
        .iter()
        .copied()
        .filter(|id| !ready_sets.1.contains(id) && !ready_sets.2.contains(id))
        .collect();
    let total = ready_sets.0.len();
    let ready_count = ready_sets.1.intersection(&ready_sets.0).count();
    let skipped_count = ready_sets.2.intersection(&ready_sets.0).count();
    // No worker registered YET. Startup itself (config, pool connect, plugin init) can take a
    // long time on the RAM-starved rigs this flag targets, so HOLD — only after a generous
    // window conclude that no GPU backend produced a worker and open, loudly. This must NOT latch
    // before workers had a real chance to appear.
    if total == 0 {
        if elapsed.as_secs() >= noworker_secs() {
            if !OPENED.swap(true, Ordering::Relaxed) {
                log::warn!(
                    "--wait-ready: no GPU workers registered after {}s — the flag has no \
                     effect on this backend; mining proceeds normally.",
                    noworker_secs()
                );
            }
            return false;
        }
        return true;
    }
    // Registration grace, anchored at the FIRST registration: all worker threads spawn in one
    // loop within milliseconds of each other, so 10 s from the first guarantees the registered
    // set is complete before the gate can open — regardless of how slow startup was before.
    if first_reg().get().map_or(true, |t| t.elapsed().as_secs() < 10) {
        return true;
    }
    if missing.is_empty() && ready_count > 0 {
        if !OPENED.swap(true, Ordering::Relaxed) {
            if skipped_count == 0 {
                log::info!(
                    "--wait-ready: all {} cards are set up — starting mining and declaring OPoI \
                     capabilities to the pool.",
                    total
                );
            } else {
                log::warn!(
                    "--wait-ready: {}/{} cards are set up ({} skipped as unavailable) — starting \
                     mining and declaring OPoI capabilities for the ready cards.",
                    ready_count,
                    total,
                    skipped_count
                );
            }
        }
        return false;
    }
    if elapsed.as_secs() >= timeout_secs() {
        if !OPENED.swap(true, Ordering::Relaxed) {
            log::warn!(
                "--wait-ready: timeout after {}s with card(s) {:?} still not ready ({} skipped) — \
                 starting with the {} that are. Raise KERYX_WAIT_READY_TIMEOUT_SECS if this rig \
                 simply needs longer; check the staging errors above if a card is truly stuck.",
                timeout_secs(),
                missing,
                skipped_count,
                ready_count
            );
        }
        return false;
    }
    // Progress note every 30 s so a long quiet bring-up is visibly alive, not hung.
    let now = elapsed.as_secs();
    let last = LAST_LOG_SECS.load(Ordering::Relaxed);
    if now >= last + 30 && LAST_LOG_SECS.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        if missing.is_empty() && ready_count == 0 {
            log::warn!(
                "--wait-ready: 0/{} cards ready ({} unavailable) — check driver/Vulkan errors above.",
                total,
                skipped_count
            );
        } else {
            log::info!(
                "--wait-ready: {}/{} cards ready (waiting on {:?}{}) — mining and OPoI declaration \
                 held until usable cards are set up.",
                ready_count,
                total.saturating_sub(skipped_count),
                missing,
                if skipped_count > 0 {
                    format!(", {skipped_count} skipped")
                } else {
                    String::new()
                }
            );
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    // One test exercises the whole latch (statics are process-wide, so a single sequential
    // scenario keeps the assertions order-independent from the test harness).
    #[test]
    fn gate_holds_then_latches_open() {
        assert!(!holds(), "gate must be inert while disabled");
        enable();
        // Slow-startup regression (the 4 GB-rig race): with NO workers registered yet the gate
        // must HOLD, not open — startup on the target hardware can take far longer than any
        // small grace. (Default no-worker window is 120 s; we are well inside it.)
        assert!(holds(), "no workers registered yet — must hold, never open early");
        register_device(0);
        register_device(1);
        register_device(2);
        // If ALL registered cards are marked unusable, ready_count == 0 so we must stay held.
        mark_unusable(0);
        mark_unusable(1);
        mark_unusable(2);
        {
            let g = sets().lock().unwrap();
            assert_eq!(g.1.intersection(&g.0).count(), 0);
            assert_eq!(g.2.intersection(&g.0).count(), 3);
        }
        assert!(holds(), "zero ready cards must stay held even when all are unusable");
        // Recover cards 0 and 1, keep card 2 permanently unusable (e.g. missing Vulkan device).
        mark_ready(0);
        assert!(holds(), "one of two usable cards ready — must hold (grace window also active)");
        mark_ready(1);
        mark_not_ready(0); // a second model's warmup evicts this walk during bring-up
        assert!(!sets().lock().unwrap().1.contains(&0));
        assert!(holds(), "an evicted startup walk must be installed again");
        mark_ready(0);
        {
            let g = sets().lock().unwrap();
            let missing: Vec<u64> =
                g.0.iter().copied().filter(|id| !g.1.contains(id) && !g.2.contains(id)).collect();
            assert!(missing.is_empty(), "permanently unusable card 2 must not remain missing");
            assert_eq!(g.1.intersection(&g.0).count(), 2);
            assert_eq!(g.2.intersection(&g.0).count(), 1);
        }
        // Inside the 10 s startup grace the gate still holds even though all usable cards are ready.
        assert!(holds(), "startup grace must hold the gate");
        // After the grace it opens (simulate by waiting out the grace in test time: the grace
        // is wall-clock; keep the test fast by only checking the latch path via OPENED).
        OPENED.store(true, Ordering::Relaxed);
        assert!(!holds(), "open latch must stay open");
        mark_not_ready(0);
        assert!(!holds(), "later inference must not stop the other GPUs");
        mark_ready(1); // idempotent, no panic, no re-close
        assert!(!holds());
    }
}
