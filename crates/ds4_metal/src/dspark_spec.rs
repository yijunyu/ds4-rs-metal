//! DSpark Phase 5 (logic + gate) — speculative-decode STEP that uses the DSpark
//! drafter as the *draft source* feeding the existing greedy accept logic, with a
//! byte-identity gate to non-spec greedy decoding.
//!
//! ## What this is
//!
//! [`dspark_spec_step`] runs ONE speculative-decode step:
//!
//! ```text
//!   (output_ids, _, confidence) ← dspark::draft_forward_with(disp, model, …)
//!   drafts                      ← output_ids                     (the γ Markov drafts)
//!   ℓ                           ← confident_prefix_len(confidence, conf_threshold)
//!                                   .clamp(1, γ);  drafts.truncate(ℓ)
//!   verify_logits[ℓ,V]          ← verify(&drafts)                (TARGET, plugged in)
//!   accept_result               ← accept_longest_prefix_greedy(&drafts, …)
//! ```
//!
//! The DSpark drafter ([`ds4_engine::dspark`]) is the *draft source*; the target
//! verifies and the **greedy accept rule**
//! ([`crate::spec_decode::accept_longest_prefix_greedy`]) decides what is emitted.
//! By construction of that rule, [`AcceptResult::emitted`] is **byte-identical** to
//! what plain greedy (argmax, no speculation) decoding of the *same target* would
//! emit: the accepted prefix is exactly the target's greedy autoregressive chain, and
//! the one bonus token is the target's greedy correction. Draft quality (and any
//! future FP8/FP4→q8 quantization of the DSpark weights) affects only the **acceptance
//! rate** — never the output. That is the gate the tests below prove.
//!
//! ## `verify` is where the real target plugs in
//!
//! `verify: impl Fn(&[i32]) -> Vec<f32>` takes the ℓ drafts and returns the target's
//! `[ℓ, vocab]` row-major argmax logits — i.e. the target's **K-batched teacher-forced
//! forward** over `[anchor, drafts…]`, one logit row per draft position (row `k` = the
//! target's distribution for the token *after* `[anchor, drafts[0..k]]`). Making it a
//! callback keeps `dspark_spec_step` target-agnostic and testable *without* the ~80 GB
//! model: the tests pass a deterministic mock target.
//!
//! ## Remaining step — the REAL decode-loop deployment (documented, NOT attempted here)
//!
//! The full real-model decode loop (behind `DS4_DSPARK`, default-off) is:
//!
//! ```text
//!   loop {
//!     // 1. target decodes the current token, producing per-layer hidden states.
//!     // 2. tap layers 40/41/42 residual → main_hidden (3·d); anchor = last token.
//!     let r = dspark_spec_step(
//!         &metal_disp, &dspark_model, &dims, anchor, &main_hidden,
//!         base_embed_lookup, base_head, conf_threshold,
//!         |drafts| target.k_batched_verify(anchor, drafts),  // ← real K-batched forward
//!     );
//!     // 3. advance the target + DSpark KV caches by r.advance_count
//!     //    (base_pos/base_slot/mtp_pos/mtp_slot += advance_count, mod raw_cap).
//!     // 4. emit r.emitted; seed the next step from r.next_seed_token.
//!   }
//! ```
//!
//! This is **OUT OF SCOPE** here and intentionally NOT wired, because it is gated on:
//!  (a) **quantized DSpark Metal kernels** so the ~19 B-param drafter is memory-resident
//!      *alongside* the ~80 GB target (the f32 oracle path materializes too much), and
//!  (b) the base model's `embed`/`head` (the `embed`/`head` parameters below are exactly
//!      those hooks — the DSpark GGUF deliberately does not carry them).
//! Until (a)+(b) land, `dspark_spec_step` is the *logic + gate*: a real DSpark draft
//! forward feeding the real accept rule, proven byte-identical on a synthetic target.

use crate::spec_decode::{accept_longest_prefix_greedy, AcceptResult};
use ds4_engine::dispatch::KernelDispatcher;
use ds4_engine::dspark::{
    self, confident_prefix_len, DraftAuxF32, DraftDims, DraftLayerF32, DraftModelF32,
    DraftRealWeights, DraftWeight, ExpertSrc,
};

/// Absolute decode position fed to the draft forward. Fixed at the first decode step
/// (`start_pos = 0`): per the DSpark oracle's documented S1 simplification, the draft
/// attention context is the single current-step `main_kv`, which is *exact* for the
/// block at step 0 (rope angle 0 ⇒ identity). The real loop (above) threads the live
/// decode position here; the byte-identity gate is independent of it (the accept rule
/// only compares whatever the drafter produced against the target's verify argmax).
const DRAFT_START_POS: usize = 0;

/// One DSpark speculative-decode step: drive the DSpark drafter, trim to its confident
/// prefix, hand the drafts to the `verify` target, and run the existing greedy accept.
///
/// - `disp`     — kernel dispatcher (CPU oracle or Metal) that runs the draft matvecs/rmsnorms.
/// - `model`    — the DSpark drafter weights as f32 slices (`DraftModelF32`).
/// - `dims`     — drafter dims (γ = `dims.gamma`, vocab = `dims.vocab`, …).
/// - `anchor`   — `x0`, the target's last accepted token.
/// - `main_hidden` — the target's `3·d` layer-40/41/42 residual tap (the DSpark context).
/// - `embed`    — base-model embedding lookup `tok → [d]` (the DSpark GGUF lacks it).
/// - `head`     — base-model output projection `[vocab, d]` (the DSpark GGUF lacks it).
/// - `conf_threshold` — confident-prefix cutoff (≤ 0 ⇒ keep the whole block).
/// - `verify`   — target's `[ℓ, vocab]` argmax logits over the ℓ drafts (the plug-in point).
///
/// Returns the [`AcceptResult`]; `result.emitted` is byte-identical to non-spec greedy
/// of the *same* target, and `result.advance_count == result.emitted.len()`.
pub fn dspark_spec_step<D: KernelDispatcher>(
    disp: &D,
    model: &DraftModelF32,
    dims: &DraftDims,
    anchor: i32,
    main_hidden: &[f32],
    embed: impl Fn(u32) -> Vec<f32>,
    head: &[f32],
    conf_threshold: f32,
    verify: impl Fn(&[i32]) -> Vec<f32>,
) -> AcceptResult {
    let d = dims.d;
    let anchor_u = anchor as u32;

    // ── plug the base-model embed/head into the drafter ──
    // The DSpark GGUF carries neither `embed.weight` nor `head.weight` — they are SHARED
    // from the base model (`DraftRealWeights::run_draft` does the same). Build a dense
    // embed table for ONLY the tokens this round touches ([anchor, NOISE×(γ-1)]) and
    // re-borrow the rest of the model unchanged, swapping in the supplied `head`.
    let mut ids = vec![dims.noise_token; dims.gamma];
    ids[0] = anchor_u;
    let max_tok = ids.iter().copied().max().unwrap_or(0) as usize;
    let mut embed_tab = vec![0.0f32; (max_tok + 1) * d];
    for &tok in &ids {
        let row = embed(tok);
        assert_eq!(row.len(), d, "embed(tok) row must be d={d}");
        embed_tab[tok as usize * d..(tok as usize + 1) * d].copy_from_slice(&row);
    }
    let aux = DraftAuxF32 {
        main_proj: model.aux.main_proj,
        main_norm: model.aux.main_norm,
        embed: &embed_tab,
        head: DraftWeight::F32(head),
        norm: model.aux.norm,
        hc_head_fn: model.aux.hc_head_fn,
        hc_head_scale: model.aux.hc_head_scale,
        hc_head_base: model.aux.hc_head_base,
        markov_w1: model.aux.markov_w1,
        markov_w2: model.aux.markov_w2,
        confidence_proj: model.aux.confidence_proj,
    };
    let layers: Vec<DraftLayerF32> = model
        .layers
        .iter()
        .map(|l| DraftLayerF32 {
            wq_a: l.wq_a,
            wq_b: l.wq_b,
            wkv: l.wkv,
            wo_a: l.wo_a,
            wo_b: l.wo_b,
            q_norm: l.q_norm,
            kv_norm: l.kv_norm,
            attn_sink: l.attn_sink,
            attn_norm: l.attn_norm,
            ffn_norm: l.ffn_norm,
            gate_w: l.gate_w,
            gate_b: l.gate_b,
            experts: l.experts.clone(),
            shared: l.shared,
            hc_attn_fn: l.hc_attn_fn,
            hc_attn_scale: l.hc_attn_scale,
            hc_attn_base: l.hc_attn_base,
            hc_ffn_fn: l.hc_ffn_fn,
            hc_ffn_scale: l.hc_ffn_scale,
            hc_ffn_base: l.hc_ffn_base,
        })
        .collect();
    let draft_model = DraftModelF32 { layers, aux };

    // ── run the DSpark drafter (the real draft source) ──
    // Synthetic / fully-dequantized expert provider: borrow the resident expert.
    let (output_ids, _base_logits, confidence) = dspark::draft_forward_with(
        disp,
        &draft_model,
        main_hidden,
        anchor_u,
        DRAFT_START_POS,
        dims,
        |li, e| ExpertSrc::Borrowed(draft_model.layers[li].experts[e]),
    );

    // `output_ids` is the γ greedily-Markov-sampled drafts (NOT prefixed by the anchor —
    // `markov_sample_block` returns γ fresh tokens), so `drafts = output_ids` directly.
    let gamma = output_ids.len();
    let mut drafts: Vec<i32> = output_ids.iter().map(|&t| t as i32).collect();

    // Trim to the confident prefix ℓ ∈ [1, γ] (at least one draft so the step always
    // makes progress; ≤ 0 threshold keeps the whole block).
    let ell = confident_prefix_len(&confidence, conf_threshold).clamp(1, gamma);
    drafts.truncate(ell);

    // ── the TARGET verifies; the existing greedy accept rule decides ──
    let verify_logits = verify(&drafts);
    accept_longest_prefix_greedy(&drafts, &verify_logits, dims.vocab)
}

/// One DSpark speculative-decode step driven by the **REAL-weights** drafter
/// ([`DraftRealWeights`]) — the capstone that consolidates the whole real pipeline into
/// one validated path: the real q8 `mtp.*` module + the real base `embed`/`head` produce
/// the drafts, the confidence head trims them, and the existing greedy accept rule decides.
///
/// This is the exact same logic as [`dspark_spec_step`], but with the real drafter as the
/// draft source instead of an f32 [`DraftModelF32`] view + supplied `embed`/`head` hooks:
/// [`DraftRealWeights::run_draft_real`] already owns the lazy real q8 weights and the
/// base-model embed/head (attached via [`DraftRealWeights::with_base`]), so the call is
/// memory-bounded (routed experts dequantized on demand; embedding read one row at a time;
/// ~5.6 GB peak — NO 80 GB target, NO co-residence).
///
/// - `real`  — the real-weights DSpark drafter (q8 module `.with_base(base_gguf)`).
/// - `main_hidden` — the target's `3·d` layer-40/41/42 residual tap (the DSpark context).
/// - `anchor` — `x0`, the target's last accepted token.
/// - `conf_threshold` — confident-prefix cutoff (≤ 0 ⇒ keep the whole γ block).
/// - `verify` — the TARGET's `[ℓ, vocab]` row-major argmax logits over the ℓ drafts. This
///   is exactly where the **real target model's K-batched teacher-forced forward** plugs
///   in (row `k` = the target's distribution for the token *after* `[anchor, drafts[0..k]]`);
///   keeping it a callback leaves this step target-agnostic and testable without the ~80 GB
///   model (the tests pass a deterministic mock target).
///
/// Returns the [`AcceptResult`]; `result.emitted` is **byte-identical** to non-spec greedy
/// of the *same* target, and `result.advance_count == result.emitted.len()`. The real
/// drafter only affects the acceptance rate, never the emitted tokens — that is the gate
/// the real-weights test below proves.
///
/// Panics if no base GGUF is attached (`run_draft_real` requires [`DraftRealWeights::with_base`]).
pub fn dspark_spec_step_real(
    real: &DraftRealWeights,
    main_hidden: &[f32],
    anchor: i32,
    conf_threshold: f32,
    verify: impl Fn(&[i32]) -> Vec<f32>,
) -> AcceptResult {
    let dims = DraftDims::v4_flash();
    let gamma = dims.gamma;
    let vocab = dims.vocab;

    // ── run the REAL drafter (the real draft source) ──
    // Real q8 `mtp.*` module weights + real base embed/head; routed experts dequantized on
    // demand, embedding read one row at a time (memory-bounded, ~5.6 GB peak).
    let (output_ids, _base_logits, confidence, _n_experts) = real
        .run_draft_real(main_hidden, anchor as u32, DRAFT_START_POS)
        .expect("dspark_spec_step_real: run_draft_real failed (attach a base GGUF via with_base)");

    // `output_ids` is the γ greedily-Markov-sampled drafts (NOT prefixed by the anchor).
    let mut drafts: Vec<i32> = output_ids.iter().map(|&t| t as i32).collect();

    // Trim to the confident prefix ℓ ∈ [1, γ] (at least one draft so the step always makes
    // progress; ≤ 0 threshold keeps the whole block).
    let ell = confident_prefix_len(&confidence, conf_threshold).clamp(1, gamma);
    drafts.truncate(ell);

    // ── the TARGET verifies; the existing greedy accept rule decides ──
    let verify_logits = verify(&drafts);
    accept_longest_prefix_greedy(&drafts, &verify_logits, vocab)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds4_engine::dispatch::CpuDispatcher;
    use ds4_engine::dspark::{DraftWeight, ExpertF32};
    use std::cell::RefCell;

    // ── tiny synthetic drafter (mirrors dspark::tests / dspark_block_metal_smoke) ──
    // No real GGUF; small magnitudes keep the f32 draft forward finite.

    fn tiny_dims() -> DraftDims {
        DraftDims {
            d: 4,
            n_heads: 2,
            head_dim: 4,
            rope_head_dim: 2,
            q_lora_rank: 3,
            o_lora_rank: 2,
            o_groups: 1,
            n_experts: 3,
            n_activated: 2,
            route_scale: 1.0,
            inter: 4,
            hc_mult: 2,
            gamma: 3,
            noise_token: 4,
            vocab: 5,
            markov_rank: 2,
            rope_theta: 10000.0,
            rms_eps: 1e-6,
            hc_eps: 1e-6,
            hc_sinkhorn_iters: 4,
        }
    }

    fn rnd(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as u32 as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
            })
            .collect()
    }

    struct OwnedExpert {
        w1: Vec<f32>,
        w2: Vec<f32>,
        w3: Vec<f32>,
    }
    impl OwnedExpert {
        fn new(d: usize, inter: usize, seed: u64) -> Self {
            Self {
                w1: rnd(inter * d, seed),
                w2: rnd(d * inter, seed ^ 1),
                w3: rnd(inter * d, seed ^ 2),
            }
        }
        fn view(&self) -> ExpertF32<'_> {
            ExpertF32 {
                w1: DraftWeight::F32(&self.w1),
                w2: DraftWeight::F32(&self.w2),
                w3: DraftWeight::F32(&self.w3),
            }
        }
    }

    struct OwnedLayer {
        wq_a: Vec<f32>,
        wq_b: Vec<f32>,
        wkv: Vec<f32>,
        wo_a: Vec<f32>,
        wo_b: Vec<f32>,
        q_norm: Vec<f32>,
        kv_norm: Vec<f32>,
        attn_sink: Vec<f32>,
        attn_norm: Vec<f32>,
        ffn_norm: Vec<f32>,
        gate_w: Vec<f32>,
        gate_b: Vec<f32>,
        experts: Vec<OwnedExpert>,
        shared: OwnedExpert,
        hc_attn_fn: Vec<f32>,
        hc_attn_scale: Vec<f32>,
        hc_attn_base: Vec<f32>,
        hc_ffn_fn: Vec<f32>,
        hc_ffn_scale: Vec<f32>,
        hc_ffn_base: Vec<f32>,
    }
    impl OwnedLayer {
        fn new(dims: &DraftDims, seed: u64) -> Self {
            let (d, nh, hd) = (dims.d, dims.n_heads, dims.head_dim);
            let gd = nh * hd / dims.o_groups;
            let mix = dims.mix_hc();
            Self {
                wq_a: rnd(dims.q_lora_rank * d, seed),
                wq_b: rnd(nh * hd * dims.q_lora_rank, seed ^ 3),
                wkv: rnd(hd * d, seed ^ 5),
                wo_a: rnd(dims.o_groups * dims.o_lora_rank * gd, seed ^ 7),
                wo_b: rnd(d * dims.o_groups * dims.o_lora_rank, seed ^ 9),
                q_norm: vec![1.0; dims.q_lora_rank],
                kv_norm: vec![1.0; hd],
                attn_sink: rnd(nh, seed ^ 11),
                attn_norm: vec![1.0; d],
                ffn_norm: vec![1.0; d],
                gate_w: rnd(dims.n_experts * d, seed ^ 13),
                gate_b: rnd(dims.n_experts, seed ^ 15),
                experts: (0..dims.n_experts)
                    .map(|e| OwnedExpert::new(d, dims.inter, seed ^ (100 + e as u64)))
                    .collect(),
                shared: OwnedExpert::new(d, dims.inter, seed ^ 999),
                hc_attn_fn: rnd(mix * dims.hc_mult * d, seed ^ 17),
                hc_attn_scale: rnd(3, seed ^ 19),
                hc_attn_base: rnd(mix, seed ^ 21),
                hc_ffn_fn: rnd(mix * dims.hc_mult * d, seed ^ 23),
                hc_ffn_scale: rnd(3, seed ^ 25),
                hc_ffn_base: rnd(mix, seed ^ 27),
            }
        }
        fn view(&self) -> DraftLayerF32<'_> {
            DraftLayerF32 {
                wq_a: DraftWeight::F32(&self.wq_a),
                wq_b: DraftWeight::F32(&self.wq_b),
                wkv: DraftWeight::F32(&self.wkv),
                wo_a: DraftWeight::F32(&self.wo_a),
                wo_b: DraftWeight::F32(&self.wo_b),
                q_norm: &self.q_norm,
                kv_norm: &self.kv_norm,
                attn_sink: &self.attn_sink,
                attn_norm: &self.attn_norm,
                ffn_norm: &self.ffn_norm,
                gate_w: DraftWeight::F32(&self.gate_w),
                gate_b: &self.gate_b,
                experts: self.experts.iter().map(|e| e.view()).collect(),
                shared: self.shared.view(),
                hc_attn_fn: &self.hc_attn_fn,
                hc_attn_scale: &self.hc_attn_scale,
                hc_attn_base: &self.hc_attn_base,
                hc_ffn_fn: &self.hc_ffn_fn,
                hc_ffn_scale: &self.hc_ffn_scale,
                hc_ffn_base: &self.hc_ffn_base,
            }
        }
    }

    struct OwnedAux {
        main_proj: Vec<f32>,
        main_norm: Vec<f32>,
        embed: Vec<f32>,
        head: Vec<f32>,
        norm: Vec<f32>,
        hc_head_fn: Vec<f32>,
        hc_head_scale: Vec<f32>,
        hc_head_base: Vec<f32>,
        markov_w1: Vec<f32>,
        markov_w2: Vec<f32>,
        confidence_proj: Vec<f32>,
    }
    impl OwnedAux {
        fn new(dims: &DraftDims, seed: u64) -> Self {
            let d = dims.d;
            Self {
                main_proj: rnd(d * 3 * d, seed),
                main_norm: vec![1.0; d],
                embed: rnd(dims.vocab * d, seed ^ 31),
                head: rnd(dims.vocab * d, seed ^ 33),
                norm: vec![1.0; d],
                hc_head_fn: rnd(dims.hc_mult * dims.hc_mult * d, seed ^ 35),
                hc_head_scale: rnd(1, seed ^ 37),
                hc_head_base: rnd(dims.hc_mult, seed ^ 39),
                markov_w1: rnd(dims.vocab * dims.markov_rank, seed ^ 41),
                markov_w2: rnd(dims.vocab * dims.markov_rank, seed ^ 43),
                confidence_proj: rnd(d + dims.markov_rank, seed ^ 45),
            }
        }
        fn view(&self) -> DraftAuxF32<'_> {
            DraftAuxF32 {
                main_proj: DraftWeight::F32(&self.main_proj),
                main_norm: &self.main_norm,
                embed: &self.embed,
                head: DraftWeight::F32(&self.head),
                norm: &self.norm,
                hc_head_fn: &self.hc_head_fn,
                hc_head_scale: &self.hc_head_scale,
                hc_head_base: &self.hc_head_base,
                markov_w1: &self.markov_w1,
                markov_w2: DraftWeight::F32(&self.markov_w2),
                confidence_proj: &self.confidence_proj,
            }
        }
    }

    struct OwnedModel {
        layers: Vec<OwnedLayer>,
        aux: OwnedAux,
    }
    impl OwnedModel {
        fn new(dims: &DraftDims, seed: u64) -> Self {
            Self {
                layers: (0..3) // consts::N_MTP_LAYERS
                    .map(|i| OwnedLayer::new(dims, seed ^ (1000 + i as u64)))
                    .collect(),
                aux: OwnedAux::new(dims, seed ^ 5000),
            }
        }
        fn view(&self) -> DraftModelF32<'_> {
            DraftModelF32 {
                layers: self.layers.iter().map(|l| l.view()).collect(),
                aux: self.aux.view(),
            }
        }
        /// `embed(tok)` lookup into the synthetic base embedding (so a `dspark_spec_step`
        /// call reproduces the same drafts as a plain `draft_forward` on this model).
        fn embed_row(&self, dims: &DraftDims, tok: u32) -> Vec<f32> {
            let d = dims.d;
            self.aux.embed[tok as usize * d..(tok as usize + 1) * d].to_vec()
        }
    }

    // ── the deterministic mock TARGET ──
    //
    // A real autoregressive target's per-position argmax is a function of the sequence so
    // far. We model it as `target(seq) -> i32` where `seq = [anchor] ++ accepted drafts`,
    // and we control HOW MANY leading drafts it "agrees" with so as to deterministically
    // realize each accept scenario against the REAL DSpark-produced drafts.
    //
    //  - in the AGREE region (position k < agree): the target's greedy token == drafts[k]
    //    (it would have produced exactly that draft) ⇒ the accept rule accepts it.
    //  - at the first DISAGREE position: a forced correction token != drafts[k].
    //
    // `verify` builds the [ℓ, vocab] one-hot argmax rows from this target; the SAME target
    // drives the pure (non-spec) greedy oracle, so the two are guaranteed consistent.

    /// Deterministic correction token at position `k`, guaranteed != `draft_k` (when a
    /// draft exists there). Pure function of `(prev, draft_k, vocab)` so `verify` and the
    /// pure-greedy oracle agree.
    fn correction(prev: i32, draft_k: Option<i32>, vocab: usize) -> i32 {
        let c = (prev.rem_euclid(vocab as i32) * 7 + 1).rem_euclid(vocab as i32);
        match draft_k {
            Some(d) if c == d => (c + 1).rem_euclid(vocab as i32),
            _ => c,
        }
    }

    /// Target's greedy token after `seq = [anchor] ++ accepted` (len ≥ 1). `drafts` is the
    /// full draft block; `agree` = how many leading drafts the target endorses.
    fn target_next(seq: &[i32], drafts: &[i32], agree: usize, vocab: usize) -> i32 {
        let k = seq.len() - 1; // predicting the token AFTER position k-1, i.e. draft slot k
        if k < agree && k < drafts.len() {
            drafts[k]
        } else {
            let draft_k = drafts.get(k).copied();
            correction(seq[seq.len() - 1], draft_k, vocab)
        }
    }

    /// Pure (non-speculative) greedy decode of the SAME target for `steps` tokens from the
    /// anchor — the byte-identity reference.
    fn pure_greedy(
        anchor: i32,
        drafts: &[i32],
        agree: usize,
        vocab: usize,
        steps: usize,
    ) -> Vec<i32> {
        let mut seq = vec![anchor];
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            let t = target_next(&seq, drafts, agree, vocab);
            out.push(t);
            seq.push(t);
        }
        out
    }

    /// Build a `verify` closure modeling the target (agreeing on `agree` leading drafts),
    /// recording the ℓ drafts it received so the test can build the matching oracle.
    fn run_step_with_target(
        model: &OwnedModel,
        dims: &DraftDims,
        anchor: i32,
        main_hidden: &[f32],
        conf_threshold: f32,
        agree: usize,
    ) -> (AcceptResult, Vec<i32>) {
        let view = model.view();
        let seen: RefCell<Vec<i32>> = RefCell::new(Vec::new());
        let vocab = dims.vocab;
        let verify = |drafts: &[i32]| -> Vec<f32> {
            *seen.borrow_mut() = drafts.to_vec();
            let mut logits = vec![0.0f32; drafts.len() * vocab];
            // row k = one-hot at target_next([anchor] ++ drafts[0..k]).
            let mut seq = vec![anchor];
            for k in 0..drafts.len() {
                let t = target_next(&seq, drafts, agree, vocab);
                logits[k * vocab + t as usize] = 1.0;
                seq.push(drafts[k]); // teacher-forced: context advances by the DRAFT
            }
            logits
        };
        let result = dspark_spec_step(
            &CpuDispatcher,
            &view,
            dims,
            anchor,
            main_hidden,
            |tok| model.embed_row(dims, tok),
            &model.aux.head,
            conf_threshold,
            verify,
        );
        let drafts = seen.into_inner();
        (result, drafts)
    }

    /// The drafts the DSpark drafter actually produces for `(anchor, main_hidden)` with
    /// `conf_threshold ≤ 0` (whole block kept) — so a test can pick `agree` relative to them.
    fn real_drafts(
        model: &OwnedModel,
        dims: &DraftDims,
        anchor: i32,
        main_hidden: &[f32],
    ) -> Vec<i32> {
        let (_r, drafts) = run_step_with_target(model, dims, anchor, main_hidden, 0.0, usize::MAX);
        drafts
    }

    // ───────────────────────────── tests ─────────────────────────────

    /// Scenario (a): the target agrees with EVERY (real) DSpark draft ⇒ the whole block is
    /// accepted, `emitted == drafts`, and it equals pure target-greedy for `advance_count`.
    #[test]
    fn all_drafts_accepted_is_byte_identical() {
        let dims = tiny_dims();
        let model = OwnedModel::new(&dims, 3);
        let anchor = 2i32;
        let main_hidden = rnd(3 * dims.d, 55);

        let drafts = real_drafts(&model, &dims, anchor, &main_hidden);
        let ell = drafts.len();
        assert_eq!(
            ell, dims.gamma,
            "conf_threshold ≤ 0 keeps the whole γ block"
        );

        let (r, seen) = run_step_with_target(&model, &dims, anchor, &main_hidden, 0.0, ell);
        assert_eq!(seen, drafts, "drafter must be deterministic across runs");
        assert_eq!(r.accept_len, ell);
        assert_eq!(r.emitted, drafts);
        assert_eq!(r.advance_count, ell);
        // byte-identity to non-spec greedy of the same target.
        assert_eq!(
            r.emitted,
            pure_greedy(anchor, &drafts, ell, dims.vocab, r.advance_count)
        );
        assert_eq!(r.next_seed_token, *drafts.last().unwrap());
    }

    /// Scenario (b): the target rejects the FIRST draft ⇒ `accept_len == 0`, a single
    /// correction token is emitted, and it equals pure target-greedy's first token.
    #[test]
    fn first_draft_rejected_is_byte_identical() {
        let dims = tiny_dims();
        let model = OwnedModel::new(&dims, 7);
        let anchor = 1i32;
        let main_hidden = rnd(3 * dims.d, 99);

        let drafts = real_drafts(&model, &dims, anchor, &main_hidden);
        let (r, _seen) = run_step_with_target(&model, &dims, anchor, &main_hidden, 0.0, 0);
        let corr = correction(anchor, drafts.first().copied(), dims.vocab);

        assert_eq!(r.accept_len, 0);
        assert_eq!(r.emitted, vec![corr]);
        assert_eq!(r.advance_count, 1);
        assert_ne!(
            corr, drafts[0],
            "scenario (b) requires the correction to differ from draft 0"
        );
        assert_eq!(
            r.emitted,
            pure_greedy(anchor, &drafts, 0, dims.vocab, r.advance_count)
        );
        assert_eq!(r.next_seed_token, corr);
    }

    /// Scenario (c): the target accepts a PARTIAL prefix (1 draft) then corrects ⇒
    /// `emitted == [draft_0, correction]`, byte-identical to pure target-greedy.
    #[test]
    fn partial_accept_is_byte_identical() {
        let dims = tiny_dims();
        let model = OwnedModel::new(&dims, 11);
        let anchor = 3i32;
        let main_hidden = rnd(3 * dims.d, 123);

        let drafts = real_drafts(&model, &dims, anchor, &main_hidden);
        assert!(dims.gamma >= 2, "partial scenario needs γ ≥ 2");
        let agree = 1usize;
        let (r, _seen) = run_step_with_target(&model, &dims, anchor, &main_hidden, 0.0, agree);

        // accepted prefix = draft_0; then a correction at position 1 (context [anchor, draft_0]).
        let corr = correction(drafts[0], drafts.get(1).copied(), dims.vocab);
        assert_eq!(r.accept_len, 1);
        assert_eq!(r.emitted, vec![drafts[0], corr]);
        assert_eq!(r.advance_count, 2);
        assert_ne!(
            corr, drafts[1],
            "scenario (c) requires the correction to differ from draft 1"
        );
        assert_eq!(
            r.emitted,
            pure_greedy(anchor, &drafts, agree, dims.vocab, r.advance_count)
        );
        assert_eq!(r.next_seed_token, corr);
    }

    /// The literal suggested Markov-1 target `next(t) = (7·t + 1) mod vocab`: whatever
    /// scenario the REAL drafts trigger, the emitted tokens are byte-identical to plain
    /// greedy autoregressive decoding of that fixed target. (Uses the suggested oracle
    /// form directly, with no agree-count steering.)
    #[test]
    fn fixed_markov1_target_byte_identical() {
        let dims = tiny_dims();
        let model = OwnedModel::new(&dims, 5);
        let anchor = 2i32;
        let main_hidden = rnd(3 * dims.d, 71);
        let vocab = dims.vocab;
        let next = |t: i32| (t.rem_euclid(vocab as i32) * 7 + 1).rem_euclid(vocab as i32);

        let view = model.view();
        let verify = |drafts: &[i32]| -> Vec<f32> {
            // K-batched teacher-forced argmax: row k = next(last of [anchor]++drafts[0..k]).
            let mut logits = vec![0.0f32; drafts.len() * vocab];
            let mut prev = anchor;
            for k in 0..drafts.len() {
                let t = next(prev);
                logits[k * vocab + t as usize] = 1.0;
                prev = drafts[k];
            }
            logits
        };
        let r = dspark_spec_step(
            &CpuDispatcher,
            &view,
            &dims,
            anchor,
            &main_hidden,
            |tok| model.embed_row(&dims, tok),
            &model.aux.head,
            0.0,
            verify,
        );

        // pure greedy autoregressive decode of `next` for advance_count tokens.
        let mut prev = anchor;
        let oracle: Vec<i32> = (0..r.advance_count)
            .map(|_| {
                let t = next(prev);
                prev = t;
                t
            })
            .collect();
        assert!(r.advance_count >= 1 && r.advance_count <= dims.gamma);
        assert_eq!(
            r.emitted, oracle,
            "spec-decode emit must match non-spec greedy"
        );
        assert_eq!(r.next_seed_token, *r.emitted.last().unwrap());
    }

    /// Trivial gate: a target that agrees with every draft accepts all ℓ (no correction).
    #[test]
    fn target_agreeing_accepts_all() {
        let dims = tiny_dims();
        let model = OwnedModel::new(&dims, 13);
        let anchor = 0i32;
        let main_hidden = rnd(3 * dims.d, 200);
        let (r, drafts) =
            run_step_with_target(&model, &dims, anchor, &main_hidden, 0.0, usize::MAX);
        assert_eq!(r.accept_len, drafts.len());
        assert_eq!(r.emitted, drafts);
        assert_eq!(r.advance_count, drafts.len());
    }

    /// Confidence trimming: a high `conf_threshold` truncates the draft block to its
    /// confident prefix (≥ 1) before verification, so the verifier sees ≤ γ drafts.
    #[test]
    fn conf_threshold_trims_block() {
        let dims = tiny_dims();
        let model = OwnedModel::new(&dims, 17);
        let anchor = 1i32;
        let main_hidden = rnd(3 * dims.d, 222);
        // threshold = 1.0 forces ℓ = 1 (no confidence is ≥ 1.0 ⇒ prefix len 0 ⇒ clamp to 1).
        let (r, drafts) =
            run_step_with_target(&model, &dims, anchor, &main_hidden, 1.0, usize::MAX);
        assert_eq!(
            drafts.len(),
            1,
            "high threshold trims to a single confident draft"
        );
        assert!(r.advance_count >= 1 && r.advance_count <= 1 + drafts.len());
    }

    // ───────────────────── REAL-weights capstone (opt-in) ─────────────────────
    //
    // End-to-end on the REAL drafter: the real q8 `mtp.*` module (`DS4_DSPARK_Q8_GGUF`)
    // `.with_base(DS4_DSPARK_BASE_GGUF)` — so the actual model's embedding + LM head drive
    // the draft tokens — feeding `dspark_spec_step_real`. The TARGET is the same
    // deterministic mock greedy oracle used above (`target_next`/`pure_greedy`), so we can
    // assert BYTE-IDENTITY of the emitted tokens to pure non-spec greedy in every accept
    // scenario, with the REAL drafter as the draft source. Memory-bounded (~5.6 GB peak:
    // lazy routed experts, one-row embed reads, ~2 GB f32 head) — NO 80 GB target, NO
    // co-residence. Run with:
    //   DS4_DSPARK_BASE_GGUF=/path/dspark_base.gguf DS4_DSPARK_Q8_GGUF=/path/dspark_q8.gguf \
    //     cargo test -p ds4_metal --lib dspark_spec_real -- --nocapture
    #[test]
    fn dspark_spec_real_byte_identical() {
        let Ok(base_path) = std::env::var("DS4_DSPARK_BASE_GGUF") else {
            eprintln!("DS4_DSPARK_BASE_GGUF unset — skipping dspark_spec_real test");
            return;
        };
        let Ok(module_path) = std::env::var("DS4_DSPARK_Q8_GGUF") else {
            eprintln!("DS4_DSPARK_Q8_GGUF unset — skipping dspark_spec_real test");
            return;
        };

        let rw = DraftRealWeights::load(&module_path)
            .expect("DraftRealWeights::load (q8 module)")
            .with_base(&base_path)
            .expect("DraftRealWeights::with_base");
        assert!(rw.has_base(), "base model should be attached");

        let dims = DraftDims::v4_flash();
        let vocab = dims.vocab;
        let gamma = dims.gamma;

        // The only synthetic input: the upstream V4-Flash context tap. embed + head are the
        // REAL model's, so the drafter is end-to-end real from the anchor through the markov
        // head. Small magnitudes keep the f32 draft forward finite (as in the engine test).
        let anchor = 100i32; // a real base-vocab token id
        let mut s = 0x1234_5678u64;
        let main_hidden: Vec<f32> = (0..3 * dims.d)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as u32 as f32 / (1u64 << 24) as f32 - 0.5) * 0.04
            })
            .collect();

        // Scenarios: target agrees with {all, none, partial=1} leading REAL drafts. In each,
        // assert emitted == pure target-greedy oracle for advance_count steps (byte-identity),
        // with the REAL drafter producing the draft tokens.
        for &(name, agree) in &[("all", usize::MAX), ("none", 0usize), ("partial", 1usize)] {
            let seen: RefCell<Vec<i32>> = RefCell::new(Vec::new());
            // verify(drafts) = the mock TARGET's [ℓ,vocab] one-hot teacher-forced argmax rows.
            let verify = |drafts: &[i32]| -> Vec<f32> {
                *seen.borrow_mut() = drafts.to_vec();
                let mut logits = vec![0.0f32; drafts.len() * vocab];
                let mut seq = vec![anchor];
                for k in 0..drafts.len() {
                    let t = target_next(&seq, drafts, agree, vocab);
                    logits[k * vocab + t as usize] = 1.0;
                    seq.push(drafts[k]); // teacher-forced: context advances by the DRAFT
                }
                logits
            };

            // conf_threshold = 0.0 keeps the whole γ block (so the verifier sees γ real drafts).
            let r = dspark_spec_step_real(&rw, &main_hidden, anchor, 0.0, verify);
            let drafts = seen.into_inner();

            assert_eq!(
                drafts.len(),
                gamma,
                "conf_threshold ≤ 0 keeps the whole γ block"
            );
            // THE GATE: emitted is byte-identical to pure non-spec greedy of the SAME target.
            let oracle = pure_greedy(anchor, &drafts, agree, vocab, r.advance_count);
            assert_eq!(
                r.emitted, oracle,
                "[{name}] real-drafter spec-decode emit must equal non-spec greedy"
            );
            assert_eq!(r.advance_count, r.emitted.len());
            assert_eq!(r.next_seed_token, *r.emitted.last().unwrap());

            // Per-scenario accept-shape sanity (the REAL drafts steer nothing here — the mock
            // target forces the accept boundary — but record it for the proof.)
            match agree {
                usize::MAX => assert_eq!(r.accept_len, gamma, "[all] every draft accepted"),
                0 => assert_eq!(r.accept_len, 0, "[none] first draft rejected"),
                _ => assert_eq!(r.accept_len, 1, "[partial] exactly one draft accepted"),
            }

            eprintln!(
                "[dspark_spec_real:{name:>7}] REAL drafts (q8 module + base embed/head) = {drafts:?}\n  \
                 accept_len={} emitted={:?} advance={} next_seed={}  ⇒ BYTE-IDENTICAL to non-spec greedy ✓",
                r.accept_len, r.emitted, r.advance_count, r.next_seed_token
            );
        }
    }
}
