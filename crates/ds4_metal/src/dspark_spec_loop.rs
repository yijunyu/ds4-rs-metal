//! DSpark speculative-decode **driver loop** (target-agnostic) + the byte-identity
//! gate that proves spec decode is exact under greedy.
//!
//! ## The two abstractions
//!
//! - [`SpecTarget`] — the model being decoded. It exposes only what the loop needs:
//!   the current greedy choice ([`SpecTarget::greedy_next`] = argmax of the live
//!   logits), a [`SpecTarget::feed`] that advances one token, and a
//!   [`SpecTarget::take_main_hidden`] tap that yields the DSpark `[3·d]` residual for
//!   the most-recently-fed token. The real target (`DecodeSession` on Metal) and a
//!   tiny deterministic mock both implement it.
//! - [`SpecDrafter`] — the DSpark drafter. Given the target's `main_hidden` tap and the
//!   anchor token, it proposes γ drafts + a per-draft confidence. The real drafter
//!   (`DraftRealWeights::run_draft_real`, **CpuDispatcher** → no GPU residency) and a
//!   mock both implement it.
//!
//! ## Why the output is byte-identical to non-spec greedy — *by construction*
//!
//! [`spec_decode`] **never emits a draft token directly**. At every position it emits
//! `target.greedy_next()` (the target's own argmax) and feeds it — exactly what
//! [`greedy_decode`] does. The drafts only decide *how many* positions are checked per
//! round (the speedup), via the standard speculative-decoding accept rule
//! ([`crate::spec_decode::accept_longest_prefix_greedy`] semantics, here applied inline
//! through teacher-forced target stepping):
//!
//! - At draft slot `k`, `va = target.greedy_next()` is the target's greedy token for
//!   that position (the verifier's argmax). If `drafts[k] == va` it is **accepted**;
//!   either way the loop emits `va` and feeds it. On the first mismatch the loop emits
//!   `va` (the correction) and ends the round. The KV cache advances *naturally* by the
//!   `feed` calls of the accepted tokens + the correction.
//!
//! Because both loops emit `argmax(logits)` then `feed` at every step over the same
//! target, the produced sequences are identical. Draft quality (and any future
//! FP8/FP4→q8 quantization of the DSpark weights) changes only the **acceptance rate**,
//! never the tokens. That is THE correctness gate the harness asserts.

use anyhow::{anyhow, Result};
use ds4_engine::dspark::confident_prefix_len;

/// The model under decode. Implemented by the real Metal `DecodeSession` (in the
/// `dspark_spec_ab` example) and by a deterministic mock (in the tests below).
pub trait SpecTarget {
    /// The target's greedy choice for the *next* position — `argmax` of the logits
    /// produced by the most recent prefill/feed. Pure (no state change).
    fn greedy_next(&self) -> i32;
    /// Advance the target by one already-chosen token (updates the live logits and,
    /// if a DSpark tap is armed, the `main_hidden` capture for this token).
    fn feed(&mut self, tok: i32) -> Result<()>;
    /// The DSpark `[3·d]` layer-40/41/42 residual tap for the most-recently-fed token,
    /// or `None` if no capture was produced.
    fn take_main_hidden(&mut self) -> Option<Vec<f32>>;
}

/// The DSpark drafter. Implemented by the real `DraftRealWeights` (CpuDispatcher) and a
/// mock. Returns `(drafts, confidence)`: γ proposed tokens + a per-draft confidence used
/// to trim to the confident prefix.
pub trait SpecDrafter {
    fn draft(&self, main_hidden: &[f32], anchor: i32) -> Result<(Vec<i32>, Vec<f32>)>;
}

/// Per-run speculation statistics (the speedup proxy — output is unaffected).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpecStats {
    /// Number of draft rounds executed.
    pub rounds: usize,
    /// Total drafts accepted across all rounds (excludes corrections + the seed token).
    pub total_accepted: usize,
    /// Total tokens emitted (== the returned sequence length).
    pub tokens: usize,
}

impl SpecStats {
    /// Mean accepted drafts per round — the spec-decode speedup proxy.
    pub fn mean_accept_len(&self) -> f64 {
        if self.rounds == 0 {
            0.0
        } else {
            self.total_accepted as f64 / self.rounds as f64
        }
    }
}

/// Plain greedy (non-speculative) decode: emit `argmax(logits)` then feed it, for
/// `max_tokens` tokens. This is the byte-identity REFERENCE.
pub fn greedy_decode<T: SpecTarget>(target: &mut T, max_tokens: usize) -> Result<Vec<i32>> {
    let mut out = Vec::with_capacity(max_tokens);
    while out.len() < max_tokens {
        let t = target.greedy_next();
        out.push(t);
        target.feed(t)?;
    }
    Ok(out)
}

/// Speculative greedy decode using the DSpark drafter as the draft source, verified
/// inline by teacher-forced target stepping. Returns the emitted sequence (byte-identical
/// to [`greedy_decode`] of the same target) + [`SpecStats`].
///
/// - `conf_threshold` — confident-prefix cutoff (`≤ 0` keeps the whole γ block).
/// - `gamma_cap` — hard cap on drafts considered per round (defensive; usually `usize::MAX`).
pub fn spec_decode<T: SpecTarget, D: SpecDrafter>(
    target: &mut T,
    drafter: &D,
    max_tokens: usize,
    conf_threshold: f32,
    gamma_cap: usize,
) -> Result<(Vec<i32>, SpecStats)> {
    let mut out: Vec<i32> = Vec::with_capacity(max_tokens);
    if max_tokens == 0 {
        return Ok((out, SpecStats::default()));
    }

    // Emit the first token greedily and feed it — this establishes the first anchor and
    // captures its `main_hidden` tap (the drafter needs a decoded token to draft from).
    let t0 = target.greedy_next();
    out.push(t0);
    target.feed(t0)?;

    let mut rounds = 0usize;
    let mut total_accepted = 0usize;

    while out.len() < max_tokens {
        let anchor = *out.last().unwrap();
        // Tap for the just-decoded anchor (captured by the feed that produced it).
        let main_hidden = target
            .take_main_hidden()
            .ok_or_else(|| anyhow!("spec_decode: no main_hidden tap for anchor {anchor}"))?;

        // Draft γ tokens (CPU drafter), trim to the confident prefix ℓ ∈ [1, γ].
        let (mut drafts, confidence) = drafter.draft(&main_hidden, anchor)?;
        let gamma = drafts.len().min(gamma_cap).max(1);
        let ell = confident_prefix_len(&confidence, conf_threshold).clamp(1, gamma);
        drafts.truncate(ell);

        rounds += 1;
        for &dk in &drafts {
            if out.len() >= max_tokens {
                break;
            }
            // The target's greedy choice at this position (the verifier argmax).
            let va = target.greedy_next();
            // Emit + feed the TARGET's choice in every case (this is what makes the
            // output byte-identical to plain greedy). The KV advances via the feed.
            out.push(va);
            target.feed(va)?;
            if dk == va {
                total_accepted += 1; // draft accepted
            } else {
                break; // first mismatch: `va` was the correction → end the round
            }
        }
    }

    out.truncate(max_tokens);
    let tokens = out.len();
    Ok((
        out,
        SpecStats {
            rounds,
            total_accepted,
            tokens,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── deterministic mock target: a Markov-1 next-token oracle ──
    // greedy_next() is a pure function of the last FED token, so the sequence is fully
    // deterministic and reproducible; feed() just appends; take_main_hidden() returns a
    // deterministic [3*d] vector (unused by the mock drafter beyond presence).
    struct MockTarget {
        vocab: i32,
        d: usize,
        fed: Vec<i32>,
    }
    impl MockTarget {
        fn new(vocab: i32, d: usize) -> Self {
            Self {
                vocab,
                d,
                fed: Vec::new(),
            }
        }
        fn oracle(last: i32, vocab: i32) -> i32 {
            (last.wrapping_mul(7).wrapping_add(3)).rem_euclid(vocab)
        }
    }
    impl SpecTarget for MockTarget {
        fn greedy_next(&self) -> i32 {
            let last = *self.fed.last().unwrap_or(&0);
            Self::oracle(last, self.vocab)
        }
        fn feed(&mut self, tok: i32) -> Result<()> {
            self.fed.push(tok);
            Ok(())
        }
        fn take_main_hidden(&mut self) -> Option<Vec<f32>> {
            Some(vec![*self.fed.last().unwrap_or(&0) as f32; 3 * self.d])
        }
    }

    // ── mock drafter: predicts the oracle forward from `anchor` for `agree` steps,
    //    then emits deliberately-wrong tokens. `agree` lets each accept scenario be
    //    realized exactly against the real loop. confidence=1 ⇒ whole block kept. ──
    struct MockDrafter {
        vocab: i32,
        gamma: usize,
        agree: usize,
    }
    impl SpecDrafter for MockDrafter {
        fn draft(&self, _main_hidden: &[f32], anchor: i32) -> Result<(Vec<i32>, Vec<f32>)> {
            let mut drafts = Vec::with_capacity(self.gamma);
            let mut last = anchor;
            for k in 0..self.gamma {
                let correct = MockTarget::oracle(last, self.vocab);
                if k < self.agree {
                    drafts.push(correct);
                    last = correct;
                } else {
                    let wrong = (correct + 1).rem_euclid(self.vocab);
                    drafts.push(wrong);
                    last = wrong;
                }
            }
            Ok((drafts, vec![1.0f32; self.gamma]))
        }
    }

    fn run_scenario(
        vocab: i32,
        d: usize,
        gamma: usize,
        agree: usize,
        max_tokens: usize,
    ) -> (Vec<i32>, Vec<i32>, SpecStats) {
        // Reference: plain greedy.
        let mut tref = MockTarget::new(vocab, d);
        let r = greedy_decode(&mut tref, max_tokens).unwrap();
        // Spec: same target oracle + mock drafter.
        let mut tspec = MockTarget::new(vocab, d);
        let drafter = MockDrafter {
            vocab,
            gamma,
            agree,
        };
        let (s, stats) = spec_decode(&mut tspec, &drafter, max_tokens, 0.0, usize::MAX).unwrap();
        (r, s, stats)
    }

    /// Core gate: across EVERY accept scenario (0..=γ leading drafts correct), the
    /// speculative sequence is byte-identical to plain greedy of the same target.
    #[test]
    fn spec_loop_byte_identical_all_scenarios() {
        let (vocab, d, gamma, max_tokens) = (101i32, 4usize, 5usize, 40usize);
        for agree in 0..=gamma {
            let (r, s, stats) = run_scenario(vocab, d, gamma, agree, max_tokens);
            assert_eq!(s, r, "spec != greedy for agree={agree}");
            assert_eq!(r.len(), max_tokens);
            assert_eq!(stats.tokens, max_tokens);
        }
    }

    /// A useless drafter (agree=0) is still exact — every round emits exactly the
    /// target's correction, nothing accepted.
    #[test]
    fn spec_loop_zero_accept_is_exact() {
        let (r, s, stats) = run_scenario(101, 4, 5, 0, 30);
        assert_eq!(s, r);
        assert_eq!(stats.total_accepted, 0, "agree=0 ⇒ no drafts accepted");
        // First token is the seed (outside any round); every later token is a per-round
        // correction ⇒ exactly (tokens - 1) rounds.
        assert_eq!(stats.rounds, stats.tokens - 1);
        assert_eq!(stats.mean_accept_len(), 0.0);
    }

    /// A perfect drafter (agree=γ) accepts the whole block each round → far fewer rounds
    /// than tokens, and the output is still byte-identical.
    #[test]
    fn spec_loop_full_accept_speedup() {
        let max_tokens = 60usize;
        let gamma = 5usize;
        let (r, s, stats) = run_scenario(101, 4, gamma, gamma, max_tokens);
        assert_eq!(s, r);
        assert!(stats.total_accepted > 0);
        // Each round emits up to γ accepted drafts ⇒ rounds ≈ tokens/γ ≪ tokens.
        assert!(
            stats.rounds < max_tokens / 2,
            "perfect drafter should need few rounds, got {}",
            stats.rounds
        );
        assert!(
            stats.mean_accept_len() > 1.0,
            "mean accept len should exceed 1, got {}",
            stats.mean_accept_len()
        );
    }

    /// Partial acceptance (agree in the middle) is also exact and yields an intermediate
    /// accept rate.
    #[test]
    fn spec_loop_partial_accept_is_exact() {
        let gamma = 6usize;
        let (r, s, stats) = run_scenario(101, 4, gamma, 2, 50);
        assert_eq!(s, r);
        assert!(stats.total_accepted > 0);
        assert!(stats.mean_accept_len() > 0.0 && stats.mean_accept_len() < gamma as f64);
    }
}
