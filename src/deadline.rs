//! Whether a card can answer a request inside the chain's answer window.
//!
//! The node judges an answer by its service window (`consensus/core/src/collateral.rs`,
//! `service_window_daa_v3`, active since H15): `150 + 2 * ceil(n_prompt / 100) +
//! ceil(rate * generated / 100)` DAA, about 15 s plus 0.2 s per 100 prompt tokens plus a per-tier
//! allowance per generated token. A late answer is a miss exactly like no answer, while a refusal
//! costs nothing: the pool sends the request to another rig at once. With
//! `KERYX_AI_DEADLINE_REFUSAL=1` a card that would be late refuses up front; by default no card
//! refuses and this module only measures and logs how fast each card reads and writes.
//!
//! The speed of a card with a model is measured, not assumed: every traced run reports its shape
//! and duration here, and the start-up self-check adds a prompt-only run.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Window base in seconds (`SERVICE_WINDOW_BASE_DAA_V3` = 150 DAA).
const BASE_SECS: f64 = 15.0;
/// Prompt allowance in seconds per prompt token (2 DAA per 100 tokens).
const PROMPT_SECS: f64 = 0.002;
/// Generation allowance in hundredths of a DAA per generated token: the node's
/// `SERVICE_WINDOW_RATE_V3` (lineup before H18) and `SERVICE_WINDOW_RATE_H18`.
const RATE_V3: [u64; 5] = [90, 180, 85, 70, 35];
const RATE_H18: [u64; 8] = [90, 208, 85, 70, 70, 35, 35, 35];
/// `SERVICE_WINDOW_RATE_H19` (mirror of `trace::SERVICE_RATE_H19`, checked by a test there).
const RATE_H19: [u64; 9] = [90, 208, 85, 70, 70, 70, 70, 70, 70];
/// Prompt allowance from the H19 gate, in seconds per prompt token (5 DAA per 100 tokens,
/// `trace::service_work_daa`).
const PROMPT_SECS_H19: f64 = 0.005;

/// The lineup whose window rules judge an answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lineup {
    /// Before H18.
    V3,
    H18,
    H19,
}

/// Lineup tier and lineup of `model` for the window rules at `chain_daa` (the highest DAA seen;
/// 0 = unknown): the lineup of that DAA when the model is of it, else the newest lineup holding it.
pub fn tier_and_lineup(model: &[u8; 32], chain_daa: u64) -> Option<(u8, Lineup)> {
    use crate::models::{pom_tier_index, H18_LINEUP, H19_LINEUP};
    let pos = |l: &[&crate::models::ModelSpec]| l.iter().position(|m| m.model_id == *model).map(|t| t as u8);
    let (h18, h19) = (pos(H18_LINEUP), pos(H19_LINEUP));
    let past_h19 = chain_daa >= crate::pom::h19_activation_daa();
    match (h18, h19) {
        (Some(t), _) if !past_h19 && chain_daa != 0 => Some((t, Lineup::H18)),
        (_, Some(t)) => Some((t, Lineup::H19)),
        (Some(t), None) => Some((t, Lineup::H18)),
        (None, None) => pom_tier_index(model, crate::pom::h18_activation_daa().saturating_sub(1)).map(|t| (t, Lineup::V3)),
    }
}
/// Seconds of the window that are not the rig's: the pool notices the request, and needs time to
/// build, submit and get the response into a block.
const DEFAULT_MARGIN_SECS: f64 = 10.0;

fn margin_secs() -> f64 {
    static M: OnceLock<f64> = OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("KERYX_AI_DEADLINE_MARGIN_SECS").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| (0.0..=14.0).contains(v)).unwrap_or(DEFAULT_MARGIN_SECS)
    })
}

/// Whether a late card refuses. Off unless `KERYX_AI_DEADLINE_REFUSAL=1` (owner decision
/// 2026-12-03: no card refuses for speed; the AMD engine was made fast enough instead, traced
/// steps of 64 tokens). The speed of every card is still measured and logged.
fn enforced() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    *E.get_or_init(|| match std::env::var("KERYX_AI_DEADLINE_REFUSAL").ok().as_deref().map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => cfg!(test),
    })
}

/// Whether the start-up self-check adds its timing runs: on the AMD build (whose traced speed is
/// the one in question), and wherever the refusal is switched on. NVIDIA cards start exactly as
/// before.
pub fn timing_runs() -> bool {
    enforced() || (cfg!(feature = "pom-opencl") && !cfg!(feature = "pom-cuda"))
}

/// Seconds per generated token the window grants `tier` of `lineup`.
pub fn generation_allowance_secs(tier: u8, lineup: Lineup) -> f64 {
    let rates: &[u64] = match lineup {
        Lineup::H19 => &RATE_H19,
        Lineup::H18 => &RATE_H18,
        Lineup::V3 => &RATE_V3,
    };
    rates[(tier as usize).min(rates.len() - 1)] as f64 / 1000.0
}

/// Seconds per prompt token the window grants under `lineup`.
pub fn prompt_allowance_secs(lineup: Lineup) -> f64 {
    if lineup == Lineup::H19 { PROMPT_SECS_H19 } else { PROMPT_SECS }
}

/// Measured speed of one card with one model: a traced run of `n` prompt positions and `g`
/// generated tokens takes about `fixed + prompt * n + generated * g` seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rates {
    /// Seconds every traced run costs before its first position (context set-up).
    pub fixed: f64,
    /// Seconds per prompt position.
    pub prompt: f64,
    /// Seconds per generated token; `None` when no generation was measured (decision models).
    pub generated: Option<f64>,
}

impl Rates {
    fn predict(&self, n_prompt: u32, n_generated: u32) -> f64 {
        self.fixed + self.prompt * n_prompt as f64 + self.generated.unwrap_or(self.prompt) * n_generated as f64
    }
}

fn table() -> &'static Mutex<HashMap<(usize, [u8; 32]), Rates>> {
    static T: OnceLock<Mutex<HashMap<(usize, [u8; 32]), Rates>>> = OnceLock::new();
    T.get_or_init(Default::default)
}

/// The rates of two prompt-only runs (`n0 < n1` positions) and, optionally, a run of `ng.0`
/// prompt positions and `ng.1` generated tokens (start-up timing runs).
pub fn fit(n0: u32, t0: f64, n1: u32, t1: f64, ng: Option<(u32, u32, f64)>) -> Option<Rates> {
    if n1 <= n0 || n0 == 0 || ![t0, t1].iter().all(|t| t.is_finite() && *t > 0.0) {
        return None;
    }
    // A noisy pair must not yield a free prompt: never faster than the long run alone at 1/4 of
    // its time, never slower than the long run charged in full.
    let prompt = ((t1 - t0) / (n1 - n0) as f64).clamp(0.25 * t1 / n1 as f64, t1 / n1 as f64);
    let fixed = (t0 - prompt * n0 as f64).clamp(0.0, t0);
    let generated = ng.filter(|(_, g, t)| *g >= 8 && t.is_finite() && *t > 0.0).map(|(n, g, t)| ((t - fixed - prompt * n as f64) / g as f64).max(prompt));
    Some(Rates { fixed, prompt, generated })
}

/// Sets the measured rates of `gpu` with `model` (start-up timing runs).
pub fn calibrate(gpu: usize, model: &[u8; 32], r: Rates) {
    if let Ok(mut t) = table().lock() {
        t.insert((gpu, *model), r);
    }
}

fn update(r: Option<Rates>, n_prompt: u32, n_generated: u32, secs: f64) -> Option<Rates> {
    if n_prompt == 0 || !secs.is_finite() || secs <= 0.0 {
        return r;
    }
    let Some(r) = r else {
        // No timing runs: every position is charged the whole run, an upper bound.
        let per = secs / (n_prompt + n_generated) as f64;
        return Some(Rates { fixed: 0.0, prompt: per, generated: (n_generated > 0).then_some(per) });
    };
    // Runs too small to say anything about speed are ignored.
    if n_prompt + n_generated < 32 {
        return Some(r);
    }
    let ratio = secs / r.predict(n_prompt, n_generated).max(1e-9);
    // Lean to the slower figure: being late costs a miss, refusing costs nothing.
    let k = if ratio > 1.0 { 1.0 + 0.5 * (ratio - 1.0) } else { 1.0 - 0.1 * (1.0 - ratio) };
    Some(Rates { fixed: r.fixed, prompt: r.prompt * k, generated: r.generated.map(|g| g * k) })
}

/// Reports a traced run on `gpu` with `model`: its prompt positions, generated tokens and duration.
pub fn observe(gpu: usize, model: &[u8; 32], n_prompt: u32, n_generated: u32, secs: f64) {
    if let Ok(mut t) = table().lock() {
        let key = (gpu, *model);
        if let Some(r) = update(t.get(&key).copied(), n_prompt, n_generated, secs) {
            t.insert(key, r);
        }
    }
}

/// The measured speed of `gpu` with `model`, if any run was seen.
pub fn rates(gpu: usize, model: &[u8; 32]) -> Option<Rates> {
    table().lock().ok().and_then(|t| t.get(&(gpu, *model)).copied())
}

/// Seconds to spare (negative: late) when a card of speed `r` answers `n_prompt` prompt positions
/// with up to `max_tokens` generated tokens for `tier`. The window grows with the answer's own
/// shape, so the prompt and each generated token are compared with their own allowance and only
/// the base, less `margin` and the card's fixed cost, absorbs what the card is slower by.
pub fn slack_secs(r: Rates, tier: u8, lineup: Lineup, n_prompt: u32, max_tokens: u32, margin: f64) -> f64 {
    let over_prompt = (r.prompt - prompt_allowance_secs(lineup)).max(0.0) * n_prompt as f64;
    let over_generated = (r.generated.unwrap_or(r.prompt) - generation_allowance_secs(tier, lineup)).max(0.0) * max_tokens as f64;
    BASE_SECS - margin - r.fixed - over_prompt - over_generated
}

/// Why `gpu` must refuse a request of this shape for `model`, or `None` when it can be in time
/// (or its speed is not known yet).
pub fn refusal(gpu: usize, model: &[u8; 32], n_prompt: u32, max_tokens: u32) -> Option<String> {
    if !enforced() {
        return None;
    }
    let r = rates(gpu, model)?;
    // The LINEUP tier of the model (not its trace slot) under the lineup the chain is in.
    let (tier, lineup) = tier_and_lineup(model, crate::inference_coord::chain_daa())?;
    let slack = slack_secs(r, tier, lineup, n_prompt, max_tokens, margin_secs());
    (slack < 0.0).then(|| {
        format!(
            "{} prompt positions and up to {} tokens need about {:.0} s more than the answer window allows on this card ({:.0} prompt positions/s{})",
            n_prompt,
            max_tokens,
            -slack,
            1.0 / r.prompt.max(1e-9),
            r.generated.map_or(String::new(), |g| format!(", {:.1} generated tokens/s", 1.0 / g.max(1e-9)))
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fast() -> Rates {
        Rates { fixed: 0.1, prompt: 1.0 / 4000.0, generated: Some(1.0 / 60.0) }
    }
    /// An AMD card as measured: 116 prompt positions per second, 20 generated tokens per second.
    fn slow() -> Rates {
        Rates { fixed: 0.0, prompt: 1.0 / 116.0, generated: Some(0.05) }
    }

    #[test]
    fn a_fast_card_is_in_time_for_the_largest_request() {
        assert!(slack_secs(fast(), 2, Lineup::H18, 32_768, 2048, 10.0) > 0.0);
        assert!(slack_secs(fast(), 0, Lineup::H18, 62, 0, 10.0) > 4.8);
    }

    #[test]
    fn a_slow_card_refuses_long_prompts_and_keeps_short_ones() {
        // 5 s to spare, 6.6 ms lost per prompt position: about 750 positions.
        assert!(slack_secs(slow(), 2, Lineup::H18, 700, 256, 10.0) > 0.0);
        assert!(slack_secs(slow(), 2, Lineup::H18, 800, 256, 10.0) < 0.0);
        assert!(slack_secs(slow(), 2, Lineup::H18, 13_553, 96, 10.0) < -80.0);
        // Generation at 20 tokens/s is inside every allowance (0.085 s per token on t2).
        assert_eq!(slack_secs(slow(), 2, Lineup::H18, 100, 0, 10.0), slack_secs(slow(), 2, Lineup::H18, 100, 2048, 10.0));
        // A card generating at 5 tokens/s loses 0.115 s per token on t2: 44 tokens use the 5 s up.
        let crawl = Rates { generated: Some(0.2), ..slow() };
        assert!(slack_secs(crawl, 2, Lineup::H18, 0, 40, 10.0) > 0.0);
        assert!(slack_secs(crawl, 2, Lineup::H18, 0, 48, 10.0) < 0.0);
        // The fixed cost of a run comes off the same 5 s.
        assert!(slack_secs(Rates { fixed: 2.0, ..slow() }, 2, Lineup::H18, 500, 0, 10.0) < 0.0);
    }

    #[test]
    fn allowances_are_the_nodes() {
        assert_eq!(generation_allowance_secs(1, Lineup::H18), 0.208);
        assert_eq!(generation_allowance_secs(1, Lineup::V3), 0.18);
        assert_eq!(generation_allowance_secs(7, Lineup::H18), 0.035);
        assert_eq!(generation_allowance_secs(9, Lineup::V3), 0.035);
    }

    #[test]
    fn timing_runs_give_the_three_rates() {
        // 0.5 s fixed, 8 ms per prompt position, 50 ms per generated token.
        let r = fit(40, 0.5 + 0.32, 512, 0.5 + 4.096, Some((60, 30, 0.5 + 0.48 + 1.5))).unwrap();
        assert!((r.fixed - 0.5).abs() < 1e-9 && (r.prompt - 0.008).abs() < 1e-9 && (r.generated.unwrap() - 0.05).abs() < 1e-9);
        // Too few generated tokens say nothing; a decision model has none at all.
        assert_eq!(fit(40, 0.82, 512, 4.596, Some((60, 3, 1.0))).unwrap().generated, None);
        // A long run that came out no slower than the short one is still charged a quarter of its time.
        let r = fit(40, 2.0, 512, 2.0, None).unwrap();
        assert!((r.prompt - 0.25 * 2.0 / 512.0).abs() < 1e-12 && r.fixed > 1.9);
        assert_eq!(fit(512, 1.0, 40, 1.0, None), None);
    }

    #[test]
    fn speed_follows_later_runs() {
        // Without timing runs: one figure for every position of the first run.
        let r = update(None, 300, 100, 8.0).unwrap();
        assert_eq!((r.fixed, r.prompt, r.generated), (0.0, 0.02, Some(0.02)));
        let r = Rates { fixed: 0.5, prompt: 0.008, generated: Some(0.05) };
        // A run twice as slow as predicted moves the rates up by half the excess, a quicker one
        // down by a tenth of the gain; tiny runs change nothing.
        let slower = update(Some(r), 1000, 100, 2.0 * r.predict(1000, 100)).unwrap();
        assert!((slower.prompt - 0.012).abs() < 1e-9 && (slower.generated.unwrap() - 0.075).abs() < 1e-9);
        let quicker = update(Some(r), 1000, 100, 0.5 * r.predict(1000, 100)).unwrap();
        assert!((quicker.prompt - 0.0076).abs() < 1e-9);
        assert_eq!(update(Some(r), 20, 4, 30.0), Some(r));
        assert_eq!(update(Some(r), 0, 0, 1.0), Some(r));
    }

    #[test]
    fn an_unknown_card_is_not_refused() {
        // A lineup model: the check needs its tier (H19 t2 here).
        let model = crate::models::GEMMA_4_26B_A4B_SMALL.model_id;
        assert_eq!(refusal(usize::MAX - 5, &model, 30_000, 2048), None);
        calibrate(usize::MAX - 5, &model, slow());
        assert!(refusal(usize::MAX - 5, &model, 30_000, 2048).is_some());
        assert!(refusal(usize::MAX - 5, &model, 300, 2048).is_none());
        // A model of no lineup has no window rule to be judged by.
        calibrate(usize::MAX - 6, &[9u8; 32], slow());
        assert_eq!(refusal(usize::MAX - 6, &[9u8; 32], 30_000, 2048), None);
    }

    /// The window rules follow the lineup: H19 grants 5 ms per prompt token and 70 ms per
    /// generated token on the datacenter tiers; a model both lineups hold is judged by the lineup
    /// the chain is in, by its tier there.
    #[test]
    fn h19_window_rules() {
        use crate::models::{DEEPSEEK_V4_1_FLASH, GEMMA_4_26B_A4B, KEV_4B, LING_3_2_AIR, QWEN3_8_27B, QWEN4_35B_A3B};
        assert_eq!(generation_allowance_secs(5, Lineup::H19), 0.07);
        assert_eq!(generation_allowance_secs(8, Lineup::H19), 0.07);
        assert_eq!(generation_allowance_secs(1, Lineup::H19), 0.208);
        assert_eq!((prompt_allowance_secs(Lineup::H19), prompt_allowance_secs(Lineup::H18)), (0.005, 0.002));
        for t in 0..9u8 {
            // generation allowance of 100 tokens, in DAA: the node's table through `trace`.
            let daa = crate::pom::h19_activation_daa();
            assert_eq!(crate::trace::service_work_daa(t, 0, 100, daa), RATE_H19[t as usize]);
            assert_eq!(crate::trace::service_work_daa(t, 100, 0, daa), 5);
        }
        let (h18, h19) = (crate::pom::h18_activation_daa(), crate::pom::h19_activation_daa());
        assert_eq!(tier_and_lineup(&LING_3_2_AIR.model_id, h19 - 1), Some((5, Lineup::H18)));
        assert_eq!(tier_and_lineup(&LING_3_2_AIR.model_id, h19), Some((6, Lineup::H19)));
        assert_eq!(tier_and_lineup(&LING_3_2_AIR.model_id, 0), Some((6, Lineup::H19)));
        assert_eq!(tier_and_lineup(&KEV_4B.model_id, h18), Some((0, Lineup::H18)));
        assert_eq!(tier_and_lineup(&QWEN4_35B_A3B.model_id, h19 - 1), Some((5, Lineup::H19)));
        assert_eq!(tier_and_lineup(&GEMMA_4_26B_A4B.model_id, h19), Some((2, Lineup::H18)));
        assert_eq!(tier_and_lineup(&DEEPSEEK_V4_1_FLASH.model_id, h19 + 1), Some((7, Lineup::H18)));
        assert_eq!(tier_and_lineup(&QWEN3_8_27B.model_id, h19), Some((3, Lineup::V3)));
        assert_eq!(tier_and_lineup(&[9u8; 32], h19), None);
    }
}
