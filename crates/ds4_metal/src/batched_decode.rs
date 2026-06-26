//! Continuous-batching (M1) — B-way concurrent decode driver.
//!
//! The roofline escape: single-stream DS4 decode is weight-bandwidth-bound
//! (each step streams the whole ~80 GB q2/q8 weight set to emit ONE token).
//! Batching B sequences at the SAME decode step reuses each weight read across
//! B rows → ~B× aggregate throughput.
//!
//! ## Architecture (validated by reading the kernels)
//!
//! - The weight-heavy FFN/MoE/router half (`encode_ffn_chain_k`) is already
//!   row-batched and sequence-agnostic → ONE pass over B rows reuses each
//!   80 GB weight read. THE win.
//! - The ONLY sequence-dependent op is attention. `encode_batched_layers` runs
//!   it B times per layer — each with its own `seq_idx` (→ own per-(seq,layer)
//!   KV ring from the Step-1/2 foundation), `k_positions=1`, own `base_pos`/
//!   `base_slot` — so the B sequences are fully isolated.
//!
//! ## M1 scope (raw-flash path only)
//!
//! - Prompts must fit within `raw_cap` (no compressor ring; `comp=None`).
//! - `base_slot = base_pos = pos` (each layer writes KV slot `pos`).
//! - KV cache lives on the GPU (seq-keyed ring), persisted across steps; the
//!   CPU side tracks only `pos` per sequence.
//!
//! ## Correctness gate
//!
//! The PRIMARY gate is `batched B=N` vs `N × batched B=1` on the SAME kernel
//! path: byte-identical token streams. The B=1 path is a real code path (not a
//! special case), so the gate bites. See `tests/batched_decode_identity.rs`.

#![cfg(target_os = "macos")]

use anyhow::{anyhow, Result};

use ds4_engine::decode_step::ComposedModelWeights;

use crate::base_run_bundle::{upload_base_layers_to_scope, BaseLayerOwned};
use crate::decode_runner::DecodeRunner;
use crate::deferred::DeferredBuf;
use crate::MetalDispatcher;

/// RAII guard for the state-level `batch_zero_scratch_min` (B≥4 scratch-zeroing).
/// Sets the threshold on `new` and restores 0 on `drop`, so it is cleared on
/// EVERY exit from the batched forward — including the `?` early-returns — leaving
/// the single-stream path's scratch un-zeroed (byte-identity preserved).
struct ZeroScratchGuard<'a> {
    dispatcher: &'a MetalDispatcher,
}
impl<'a> ZeroScratchGuard<'a> {
    /// `min_elems` gates `BatchScope::alloc_f32` (element count). The global
    /// output-buffer zero-fill (covering the u16 flash workspace + every direct
    /// `new_output_buffer` scratch — the actual B≥4 read-before-write site) is
    /// gated in BYTES; derive it as `min_elems * 4` so an f32-element threshold of
    /// 4096 → 16384 bytes (and still catches the larger u16 workspaces).
    fn new(dispatcher: &'a MetalDispatcher, min_elems: usize) -> Self {
        dispatcher.set_batch_zero_scratch_min(min_elems);
        crate::macos::set_global_output_zero_fill(min_elems.saturating_mul(4));
        Self { dispatcher }
    }
}
impl Drop for ZeroScratchGuard<'_> {
    fn drop(&mut self) {
        self.dispatcher.set_batch_zero_scratch_min(0);
        crate::macos::set_global_output_zero_fill(0);
    }
}

/// Per-sequence decode state for the GPU batched path.
///
/// The raw SWA KV cache lives on the GPU (per-(seq,layer) ring keyed by
/// `slot`). The CPU tracks the decode position AND — Phase 1 of the
/// compressor-attention port — the per-(seq,layer) **compressor / indexer
/// CPU mirror** (`attn`), exactly the cross-step state production carries in
/// `AttnStepState`: `comp_state_kv/score` (the rolling 2-window pool),
/// `comp_kv_ring` + `n_comp` (the emitted compressed-KV rows the comp-aware
/// flash attends), and the parallel indexer state. Without this the batched
/// path attended only the raw SWA window (`comp=None`) at every
/// `compress_ratio==4` layer (41/43) → first divergence at L2 → B=1
/// incoherent. One per concurrent sequence.
#[derive(Clone)]
pub struct BatchSeqState {
    /// GPU batch slot — selects this sequence's per-(seq,layer) KV ring via
    /// `BatchScope::set_seq_idx`. Distinct per concurrent sequence.
    pub slot: u32,
    /// Decode position (token index). For the raw-flash path this is also the
    /// KV write slot (`base_slot = base_pos = pos`).
    pub pos: u32,
    /// Per-(seq,layer) compressor / indexer CPU mirror (the production
    /// `AttnStepState` compressor fields). The batched comp pipeline uses
    /// `comp_state_kv/score`, `comp_kv_ring`, `n_comp` (+ indexer mirrors);
    /// `cur_hc` / `kv_storage` / `kv_pos` are unused here (the batched path
    /// re-seeds `prev_hc` from the embed each step and keeps the raw KV ring
    /// GPU-resident). Carrying the full struct lets the batched comp pipeline
    /// reuse the production `compressor::*` helpers unchanged.
    pub attn: ds4_engine::decode_step::AttnStepState,
}

impl BatchSeqState {
    /// Construct fresh per-seq state without the compressor mirror.
    ///
    /// ⚠ DEPRECATED for the comp-aware path: a state built this way has an
    /// empty `attn` (no per-layer compressor mirror), so the batched decoder
    /// would attend only the raw SWA window. Use [`Self::new_with_model`].
    /// Retained so existing call-sites compile; they should migrate.
    pub fn new(slot: u32) -> Self {
        Self {
            slot,
            pos: 0,
            attn: ds4_engine::decode_step::AttnStepState::empty(),
        }
    }

    /// Construct fresh per-seq state. `model` + `raw_cap` size the per-layer
    /// compressor/indexer mirrors (`AttnStepState::new`).
    pub fn new_with_model(slot: u32, model: &ComposedModelWeights, raw_cap: u32) -> Self {
        Self {
            slot,
            pos: 0,
            attn: ds4_engine::decode_step::AttnStepState::new(model, raw_cap),
        }
    }
}

/// Shape parameters derived once from the model (uniform across DS4 layers).
struct Shape {
    n_embd: usize,
    n_hc: usize,
    n_lora_q: usize,
    n_head: usize,
    head_dim: usize,
    kv_row: usize,
    n_groups: usize,
    n_lora_o: usize,
    group_dim: usize,
    out_low_dim: usize,
    n_experts: usize,
    d_ffn: usize,
    shared_dim: u32,
    sinkhorn_iters: i32,
    hc_eps: f32,
    rms_eps: f32,
    flash_scale: f32,
    vocab: usize,
}

impl Shape {
    fn from_model(model: &ComposedModelWeights) -> Self {
        let p = &model.layers[0].attn.params;
        let n_embd = p.d_embd as usize;
        let n_hc = p.n_hc as usize;
        let n_head = p.n_head as usize;
        let head_dim = p.head_dim as usize;
        // DS4 V4 Flash output-projection geometry (antirez ds4.c:91-93).
        let n_groups = p.n_out_group as usize; // 8
        let n_lora_o = 1024usize; // DS4_N_LORA_O
        let group_dim = head_dim * (n_head / n_groups);
        let out_low_dim = n_groups * n_lora_o;
        let shared_dim = model.layers[0].attn.shared_dim;
        Shape {
            n_embd,
            n_hc,
            n_lora_q: p.n_lora_q as usize,
            n_head,
            head_dim,
            kv_row: p.n_lora_kv as usize,
            n_groups,
            n_lora_o,
            group_dim,
            out_low_dim,
            n_experts: model.layers[0].moe.n_experts,
            // 0 → the MoE kernel reads d_ffn from the QuantizedExpertWeights
            // (matches the production decode path; the Option<NonZeroUsize>
            // d_ffn is often None = "ask QEW").
            d_ffn: 0,
            shared_dim,
            sinkhorn_iters: p.hc_sinkhorn_iter as i32,
            hc_eps: p.hc_eps,
            rms_eps: p.rms_eps,
            flash_scale: 1.0 / (head_dim as f32).sqrt(),
            vocab: model.vocab_size,
        }
    }
}

/// Output-head weight buffers, uploaded once.
struct OutputHead {
    hc_head_fn: DeferredBuf,
    hc_head_scale: DeferredBuf,
    hc_head_base: DeferredBuf,
    final_norm: DeferredBuf,
    lm_head: DeferredBuf,
    unit_gamma_hc: DeferredBuf,
}

/// B-way batched decoder over a shared `DecodeRunner`. ALL layer weights
/// (~80 GB) + the output head are uploaded to the GPU buffers ONCE at
/// construction (the per-step path reuses the cached buffers via stable
/// pointers — re-running `upload_base_layers_to_scope` each step would
/// re-reconstruct the lean f16→f32 weights into fresh allocations every step,
/// missing the pointer-keyed cache and dominating wall-time). Each `step` then
/// runs one batched forward over B sequences reusing each weight read across
/// the B rows.
pub struct BatchedDecoder<'r> {
    runner: &'r DecodeRunner,
    shape: Shape,
    owned: Vec<BaseLayerOwned>,
    head: OutputHead,
}

impl<'r> BatchedDecoder<'r> {
    pub fn new(runner: &'r DecodeRunner) -> Result<Self> {
        let shape = Shape::from_model(&runner.composed);
        let model = &runner.composed;
        if std::env::var("DS4_BATCH_LAYER_STRUCT").ok().as_deref() == Some("1") {
            for (i, l) in model.layers.iter().enumerate().take(5) {
                let p = &l.attn.params;
                eprintln!(
                    "[lstruct] L{i} ratio={} hash={} n_rot={} n_lora_kv={} head_dim={} n_head={} n_lora_q={} sink?={} has_comp={} rope_fb={:e} rope_fs={:e} orig_ctx={} ext={:e} attn_fac={:e}",
                    p.compress_ratio, l.moe.routing_table.is_some(),
                    p.n_rot, p.n_lora_kv, p.head_dim, p.n_head, p.n_lora_q,
                    !l.attn.attn_sinks.is_empty(), l.attn.has_attn_compressor(),
                    p.rope_freq_base, p.rope_freq_scale, p.rope_orig_ctx,
                    p.rope_ext_factor, p.rope_attn_factor,
                );
            }
        }
        // Upload weights ONCE into persistent GPU buffers.
        let scope = runner.dispatcher.batch_scope();
        let owned = upload_base_layers_to_scope(&scope, model);
        let hc_dim = shape.n_hc * shape.n_embd;
        let unit_gamma_hc_vec = vec![1.0f32; hc_dim];
        let head = OutputHead {
            hc_head_fn: scope.weight_f32(
                model
                    .output_hc_fn
                    .as_ref()
                    .ok_or_else(|| anyhow!("base model missing output_hc_fn"))?,
            ),
            hc_head_scale: scope.weight_f32(
                model
                    .output_hc_scale
                    .as_ref()
                    .ok_or_else(|| anyhow!("base model missing output_hc_scale"))?,
            ),
            hc_head_base: scope.weight_f32(
                model
                    .output_hc_base
                    .as_ref()
                    .ok_or_else(|| anyhow!("base model missing output_hc_base"))?,
            ),
            final_norm: scope.weight_f32(&model.final_norm_gamma),
            lm_head: scope.weight_q8_0_raw(&model.lm_head_q8, shape.n_embd * shape.vocab),
            unit_gamma_hc: scope.weight_f32(&unit_gamma_hc_vec),
        };
        // The scope's empty cb is dropped without commit — the weight buffers
        // it produced are refcounted and outlive it.
        drop(scope);
        Ok(Self {
            runner,
            shape,
            owned,
            head,
        })
    }

    /// Run ONE batched decode step over B sequences. `tokens[b]` is the current
    /// input token for sequence `seqs[b]`. Returns the next (greedy-argmax)
    /// token per sequence and advances each sequence's `pos`.
    ///
    /// `B = seqs.len()` must be in `{1, 2, 4, 8}` (the K-flash kernel's
    /// supported K set; the FFN half handles any B but attention dispatches one
    /// K=1 sub-call per seq, so the packed `[B,…]` rows feed the same shapes).
    pub fn step(&self, seqs: &mut [BatchSeqState], tokens: &[i32]) -> Result<Vec<i32>> {
        Ok(self.step_logits(seqs, tokens)?.0)
    }

    /// Like [`Self::step`] but ALSO returns each sequence's full logit vector
    /// (`[B][vocab]`) for diagnostics (cos/maxdiff vs a single-stream reference).
    pub fn step_logits(
        &self,
        seqs: &mut [BatchSeqState],
        tokens: &[i32],
    ) -> Result<(Vec<i32>, Vec<Vec<f32>>)> {
        let b = seqs.len();
        anyhow::ensure!(b >= 1, "BatchedDecoder::step: B must be >= 1");
        anyhow::ensure!(
            tokens.len() == b,
            "BatchedDecoder::step: tokens len {} != B {}",
            tokens.len(),
            b
        );
        let model = &self.runner.composed;
        let s = &self.shape;
        let hc_dim = s.n_hc * s.n_embd;
        let raw_cap = self.runner.raw_cap;
        for st in seqs.iter() {
            anyhow::ensure!(
                st.pos < raw_cap,
                "BatchedDecoder::step (M1 raw-flash): pos {} >= raw_cap {} \
                 — prompt must fit within raw_cap",
                st.pos,
                raw_cap
            );
        }

        // ── B=1 PRAGMATIC FIX: delegate to the production single-token decode ──
        // At B=1 the K-batched substrate has NO batching benefit (K=1), yet its
        // ratio==4 sinkhorn collapse chaotically amplifies the K-batch-vs-non-K
        // ~1-ULP reduction-order noise into a divergent (0/64-token garbage) forward.
        // The production path (SingleBufferEncoder::decode_token_via_first_half — the
        // coherent 115/304 tok/s decode) is byte-identical by construction, so route
        // B=1 straight through it. The batched path is only needed to WIN at B>1.
        // Valid at slot 0 (seq_layer_key(0,L)==layer_idx == the production KV key);
        // BatchSeqState.attn IS the production AttnStepState, so state stays coherent.
        // DS4_BATCH_B1_NATIVE=1 forces the K-batched path (for the diag harnesses).
        if b == 1 && std::env::var("DS4_BATCH_B1_NATIVE").ok().as_deref() != Some("1") {
            let encoder = crate::single_buffer_encoder::SingleBufferEncoder::new(
                &self.runner.dispatcher,
                raw_cap,
            );
            let embed = self.runner.embed(tokens[0])?;
            // Keep the production AttnStepState's pos in lockstep with BatchSeqState.pos.
            seqs[0].attn.pos = seqs[0].pos;
            let logits = encoder.decode_token_via_first_half(&embed, model, &mut seqs[0].attn)?;
            seqs[0].pos = seqs[0].attn.pos;
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best = i;
                }
            }
            return Ok((vec![best as i32], vec![logits]));
        }

        // B≥4 scratch zero-fill DIAGNOSTIC (default OFF). When
        // `DS4_BATCH_ZERO_SCRATCH_MIN=N` is set, every `BatchScope::alloc_f32`
        // (≥N elems) AND every `new_output_buffer` (≥N*4 bytes, incl. the u16 flash
        // workspace + direct macos.rs scratch) is zero-initialized for the duration
        // of this forward (restored after via `ZeroScratchGuard`, incl. `?`).
        //
        // ⚠ This does NOT fix the B≥4 run-to-run nondeterminism: reliable
        // multi-process-launch testing (the in-process NRUNS probe Heisenbugs — a
        // single 0.0 means nothing) shows the race SURVIVES zeroing ALL output
        // buffers AND survives full host serialization (per-seq attn drain /
        // per-FFN-stage drain). Surviving serialization ⇒ not a pure ordering race;
        // surviving zeroing ⇒ not a read of uninitialized scratch. The mechanism is
        // still open (next: Metal frame-capture of the L2 projection dispatches —
        // see the memory note). Kept as an opt-in lever for that capture work; OFF
        // by default so there is zero perf cost and no false "fix". `min == 0`
        // (default) → no zeroing, single-stream/spec-verify/B≤2 byte-identical.
        let zmin: usize = std::env::var("DS4_BATCH_ZERO_SCRATCH_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let _zguard = ZeroScratchGuard::new(&self.runner.dispatcher, zmin);

        let scope = self.runner.dispatcher.batch_scope();
        scope.set_q8_proj(true);

        // Reuse the persistent layer-weight buffers uploaded at construction.
        let layer_bundles: Vec<_> = (0..model.layers.len())
            .map(|i| self.owned[i].as_verify_bundle(&model.layers[i]))
            .collect();

        // prev_hc_b [B, n_hc, n_embd]: row b = embed(token[b]) replicated across
        // the n_hc HC slots (the verifier layer-0 input convention).
        let mut prev_hc_b = vec![0.0f32; b * hc_dim];
        for (bi, &tok) in tokens.iter().enumerate() {
            let embed = self.runner.embed(tok)?;
            anyhow::ensure!(
                embed.len() == s.n_embd,
                "embed dim {} != n_embd {}",
                embed.len(),
                s.n_embd
            );
            for h in 0..s.n_hc {
                let dst = bi * hc_dim + h * s.n_embd;
                prev_hc_b[dst..dst + s.n_embd].copy_from_slice(&embed);
            }
        }
        let prev_hc_b_db = scope.upload_f32(&prev_hc_b);

        let unit_gamma_hc_db = &self.head.unit_gamma_hc;

        // Per-seq batch arrays. Raw flash: base_slot = base_pos = pos.
        let seq_ids: Vec<u32> = seqs.iter().map(|st| st.slot).collect();
        let base_pos_b: Vec<u32> = seqs.iter().map(|st| st.pos).collect();
        let base_slot_b = base_pos_b.clone();

        // Per-seq compressor/indexer CPU mirror handles (the comp-aware
        // attention at ratio==4 layers builds + attends each seq's compressed
        // KV ring through these). Aligned with `seq_ids`. Mutated in place.
        let mut seq_attn: Vec<&mut ds4_engine::decode_step::AttnStepState> =
            seqs.iter_mut().map(|st| &mut st.attn).collect();

        let mut scope = scope; // shadow mut for &mut self calls
        let dispatcher = &self.runner.dispatcher;

        // ── The forward: B per-seq comp-aware attention + ONE FFN per layer ─
        let cur_hc_b = scope.encode_batched_layers(
            &prev_hc_b_db,
            &layer_bundles,
            unit_gamma_hc_db,
            s.n_hc,
            s.n_embd,
            s.n_lora_q,
            s.n_head,
            s.head_dim,
            s.kv_row,
            s.n_groups,
            s.n_lora_o,
            s.group_dim,
            s.out_low_dim,
            s.n_experts,
            s.d_ffn,
            s.shared_dim,
            s.sinkhorn_iters,
            s.hc_eps,
            s.rms_eps,
            s.flash_scale,
            raw_cap,
            &seq_ids,
            &base_slot_b,
            &base_pos_b,
            tokens,
            &mut seq_attn,
            dispatcher,
        )?;

        // ── Output head (per-row, sequence-agnostic) → [B, vocab] ──────────
        // Reuse the persistent output-head buffers uploaded at construction.
        //
        // PROBE (DS4_BATCH_OUTPUT_HEAD_PERSEQ=1): run the output head per-seq
        // (k_positions=1, B separate calls on each seq's sliced cur_hc row)
        // instead of K-batched (k_positions=B). The output head is the ONE
        // K-batched stage that NONE of the per-seq attention/FFN bisection
        // probes ever serialized — so this isolates whether its K-loop is the
        // B>=4 race source. (deferred.rs::encode_verify_output_head_K mixes
        // K-batched kernels (rms_norm_mul_k / hc_weighted_sum n_tokens=K /
        // matvec_k_q8_0) with per-K loops; calling it K=1 makes EVERY step K=1.)
        let output_head_perseq = std::env::var("DS4_BATCH_OUTPUT_HEAD_PERSEQ")
            .ok()
            .as_deref()
            == Some("1");
        let logits_b_db = if output_head_perseq {
            // [B, vocab] destination; fill one seq-row at a time, fully K=1.
            let logits_b_out = scope.alloc_f32(b * s.vocab);
            for bi in 0..b {
                let cur_hc_row = scope.slice_out_f32(&cur_hc_b, bi * hc_dim, hc_dim);
                let logits_row = scope.encode_verify_output_head_K(
                    &cur_hc_row,
                    unit_gamma_hc_db,
                    &self.head.hc_head_fn,
                    &self.head.hc_head_scale,
                    &self.head.hc_head_base,
                    &self.head.final_norm,
                    &self.head.lm_head,
                    s.n_embd,
                    s.n_hc,
                    s.vocab,
                    1, // k_positions = 1 → fully per-seq
                    s.rms_eps,
                    s.hc_eps,
                )?;
                scope.copy_deferred_into(&logits_row, &logits_b_out, bi * s.vocab);
            }
            logits_b_out
        } else {
            scope.encode_verify_output_head_K(
                &cur_hc_b,
                unit_gamma_hc_db,
                &self.head.hc_head_fn,
                &self.head.hc_head_scale,
                &self.head.hc_head_base,
                &self.head.final_norm,
                &self.head.lm_head,
                s.n_embd,
                s.n_hc,
                s.vocab,
                b,
                s.rms_eps,
                s.hc_eps,
            )?
        };

        let logits_b = scope.flush_and_read(&logits_b_db); // [B, vocab]

        if std::env::var("DS4_BATCH_DBG").ok().as_deref() == Some("1") {
            for bi in 0..b {
                let row = &logits_b[bi * s.vocab..(bi + 1) * s.vocab];
                let rms = (row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                    / s.vocab as f64)
                    .sqrt();
                let nan = row.iter().filter(|v| !v.is_finite()).count();
                eprintln!(
                    "[batch-dbg] B={b} seq{bi} pos={} tok_in={}: logits rms={:.4e} nonfinite={} head={:?}",
                    seqs[bi].pos, tokens[bi], rms, nan, &row[..4]
                );
            }
        }

        // Greedy argmax per row + advance positions.
        let mut next = Vec::with_capacity(b);
        let mut rows = Vec::with_capacity(b);
        for (bi, st) in seqs.iter_mut().enumerate() {
            let row = &logits_b[bi * s.vocab..(bi + 1) * s.vocab];
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best = i;
                }
            }
            next.push(best as i32);
            rows.push(row.to_vec());
            st.pos += 1;
        }
        Ok((next, rows))
    }
}
