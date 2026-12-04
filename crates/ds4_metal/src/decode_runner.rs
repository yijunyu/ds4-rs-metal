//! Mac-only runtime entrypoint.
//!
//! `run_decode_argmax_metal(path, prompt_tokens, n_decode)` loads the DS4
//! GGUF, builds `ComposedModelWeights::from_views`, constructs a
//! `MetalDispatcher` (both `KernelDispatcher` + `AttentionDispatcher`),
//! runs a Rust-side prefill over `prompt_tokens` followed by `n_decode`
//! greedy-argmax decode steps, and returns the generated token stream
//! for comparison against the antirez baseline.
//!
//! On Linux this function returns an error — the Metal back end is
//! macOS-only. The main.rs caller is `#[cfg(target_os = "macos")]` so
//! the Linux side of the binary never reaches here at runtime.

use anyhow::{anyhow, bail, Result};
use std::path::Path;

use ds4_engine::attn_dispatch::DefaultsDs4;
use ds4_engine::decode_step::{
    decode_step_with_attn, AttnStepState, ComposedModelWeights, DecodeConfig,
};
use ds4_engine::gguf::{validate_ds4_layout, GgmlType, GgufFile, ModelManifest};
use ds4_engine::layer_view::{f16_bits_to_f32, LayerViews, TensorHandle};

use crate::MetalDispatcher;

/// All the heavy state needed to drive our decode pipeline on a real
/// DS4 GGUF. Built once per session.
pub struct DecodeRunner {
    pub manifest: ModelManifest,
    pub composed: ComposedModelWeights,
    // Embedding stored COMPACT: for F16/F32 `token_embd` (the DS4 layout uses
    // F16) we keep only the tensor handle and dequant ONE row per `embed()`
    // call straight from the mmap — saving the ~2 GB f32 [vocab × d_model] copy
    // (129k × 4096 × 4 B ≈ 2.1 GB). Bit-identical to the old full-dequant path.
    // `embed_fallback` holds a dense f32 table only for the rare case of a
    // quantized embedding tensor (not F16/F32), where per-row dequant isn't wired.
    embed_handle: TensorHandle,
    embed_fallback: Option<Vec<f32>>,
    pub dispatcher: MetalDispatcher,
    pub raw_cap: u32,
    // Retain the mmap so the dispatcher's mmap_ptr fields stay valid.
    // Drop order: `dispatcher` before `_views_keepalive` (struct fields drop
    // in declaration order).
    _views_keepalive: LayerViews,
}

/// DS4_WEIGHT_STATS diagnostic — sum the owned weight buffers in
/// `ComposedModelWeights` by category, in GB. Reveals what makes up the
/// anonymous malloc slab (the idle-compressed ~31 GB) so the no-copy refactor
/// can target the biggest contributors. f32 Vecs cost 4 B/elem; q8 Vec<u8> 1 B.
fn log_weight_stats(c: &ComposedModelWeights) {
    let f = |v: &Vec<f32>| v.len() * 4;
    let u = |v: &[u8]| v.len();
    let (mut attn_lora, mut attn_out, mut shared, mut q8, mut misc, mut moe) =
        (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut misc_hc, mut misc_comp, mut misc_idx, mut misc_gamma) =
        (0usize, 0usize, 0usize, 0usize);
    for l in &c.layers {
        let a = &l.attn;
        attn_lora += f(&a.attn_q_a) + f(&a.attn_q_b) + f(&a.attn_kv);
        attn_out += f(&a.w_o_a) + f(&a.w_o_b);
        shared += f(&a.w_shared_gate) + f(&a.w_shared_up) + f(&a.w_shared_down);
        q8 += u(&a.attn_q_a_q8)
            + u(&a.attn_q_b_q8)
            + u(&a.attn_kv_q8)
            + u(&a.w_o_a_q8)
            + u(&a.w_o_b_q8)
            + u(&a.w_shared_gate_q8)
            + u(&a.w_shared_up_q8)
            + u(&a.w_shared_down_q8);
        misc += f(&a.hc_attn_fn)
            + f(&a.hc_attn_scale)
            + f(&a.hc_attn_base)
            + f(&a.hc_ffn_fn)
            + f(&a.hc_ffn_scale)
            + f(&a.hc_ffn_base)
            + f(&a.hc_norm_gamma)
            + f(&a.hc_ffn_norm_gamma)
            + f(&a.qkv_gamma_q)
            + f(&a.qkv_gamma_kv)
            + f(&a.attn_sinks)
            + f(&a.attn_compressor_kv)
            + f(&a.attn_compressor_gate)
            + f(&a.attn_compressor_ape)
            + f(&a.attn_compressor_norm)
            + f(&a.indexer_compressor_kv)
            + f(&a.indexer_compressor_gate)
            + f(&a.indexer_compressor_ape)
            + f(&a.indexer_compressor_norm)
            + f(&a.indexer_attn_q_b)
            + f(&a.indexer_proj);
        misc_hc += f(&a.hc_attn_fn)
            + f(&a.hc_attn_scale)
            + f(&a.hc_attn_base)
            + f(&a.hc_ffn_fn)
            + f(&a.hc_ffn_scale)
            + f(&a.hc_ffn_base)
            + f(&a.hc_norm_gamma)
            + f(&a.hc_ffn_norm_gamma);
        misc_comp += f(&a.attn_compressor_kv)
            + f(&a.attn_compressor_gate)
            + f(&a.attn_compressor_ape)
            + f(&a.attn_compressor_norm);
        misc_idx += f(&a.indexer_compressor_kv)
            + f(&a.indexer_compressor_gate)
            + f(&a.indexer_compressor_ape)
            + f(&a.indexer_compressor_norm)
            + f(&a.indexer_attn_q_b)
            + f(&a.indexer_proj);
        misc_gamma += f(&a.qkv_gamma_q) + f(&a.qkv_gamma_kv) + f(&a.attn_sinks);
        let m = &l.moe;
        moe += f(&m.w_attn)
            + f(&m.w_router)
            + f(&m.router_bias)
            + f(&m.attn_norm_gamma)
            + f(&m.ffn_norm_gamma)
            + f(&m.w_gate_exps)
            + f(&m.w_up_exps)
            + f(&m.w_down_exps);
    }
    let gb = |b: usize| b as f64 / 1e9;
    eprintln!(
        "ds4-weight-stats (GB): attn_lora_f32={:.2} attn_out_f32={:.2} \
         shared_f32={:.2} misc_f32={:.2} moe_f32={:.2} lm_head_f32={:.2} | \
         q8_copies={:.2} lm_head_q8={:.2} lm_head_q4={:.2} | \
         TOTAL_f32={:.2} TOTAL_q8={:.2}",
        gb(attn_lora),
        gb(attn_out),
        gb(shared),
        gb(misc),
        gb(moe),
        gb(f(&c.lm_head)),
        gb(q8),
        gb(u(&c.lm_head_q8)),
        gb(u(&c.lm_head_q4)),
        gb(attn_lora + attn_out + shared + misc + moe + f(&c.lm_head)),
        gb(q8 + u(&c.lm_head_q8) + u(&c.lm_head_q4)),
    );
    eprintln!(
        "ds4-weight-stats misc_f32 breakdown (GB): hc={:.2} compressor={:.2} \
         indexer={:.2} gamma/sinks={:.3}",
        gb(misc_hc),
        gb(misc_comp),
        gb(misc_idx),
        gb(misc_gamma),
    );
}

impl DecodeRunner {
    /// Open the GGUF, validate the DS4 layout, build composed weights +
    /// embedding table, init the Metal dispatcher, and load per-layer
    /// quantized expert weight tables.
    pub fn open(path: &Path, raw_cap: u32) -> Result<Self> {
        // LOAD-TIME PHASE TIMING (DS4_LOAD_TRACE=1). The streamed bind measured
        // 1071 s against a 150 s bar, and the phases below have never been
        // timed separately: which of open/composed/dispatcher/experts/warm holds
        // the minutes is the question the load campaign's first round asks.
        let trace = ds4_engine::env_flags::flag_enabled("DS4_LOAD_TRACE", false);
        let t0 = std::time::Instant::now();
        let manifest = validate_ds4_layout(path)?;
        let views = LayerViews::open(path, manifest.n_layers)?;
        if trace {
            eprintln!("load: open {} ms", t0.elapsed().as_millis());
        }

        let defaults = DefaultsDs4::ds4_v4_flash();
        // Lean build: never allocate the f32 duplicates of the q8-backed weights
        // (the encoder/DecodeSession path reads them via q8). Avoids the
        // allocate-then-free that leaves ~22 GB in malloc's free-cache (inflated
        // phys_footprint). `free_dead_f32_weights` below is then a safety no-op.
        // The trait/run_argmax path must build via `from_views` (keeps f32).
        //
        // DS4_LEAN_WEIGHTS=0 ESCAPE HATCH: build non-lean (keep f32) for the
        // long-prompt staged/chain encoder branches that still read f32 weights
        // directly (attn output proj, etc.) and panic under lean. Costs ~22 GB of
        // anon f32 but restores correctness for all prompt lengths until those
        // branches are made q8-aware. `free_dead_f32_weights` is skipped too
        // (see ds4_server) so the f32 stays resident.
        let lean = std::env::var("DS4_LEAN_WEIGHTS")
            .map(|v| v != "0")
            .unwrap_or(true);
        let composed = if lean {
            ComposedModelWeights::from_views_lean(&views, &manifest, defaults)?
        } else {
            eprintln!(
                "ds4-server: DS4_LEAN_WEIGHTS=0 — non-lean build (f32 weights kept; higher RAM)"
            );
            ComposedModelWeights::from_views(&views, &manifest, defaults)?
        };

        if trace {
            eprintln!("load: composed {} ms", t0.elapsed().as_millis());
        }
        if ds4_engine::env_flags::flag_enabled("DS4_WEIGHT_STATS", false) {
            log_weight_stats(&composed);
        }

        let embed_handle = views
            .global
            .get("embed")
            .ok_or_else(|| anyhow!("missing global tensor: embed (token_embd.weight)"))?
            .clone();
        let n = (manifest.vocab_size as usize) * (manifest.d_model as usize);
        anyhow::ensure!(
            embed_handle.n_elems() as usize == n,
            "embed tensor {} elems != vocab×d_model = {}×{}",
            embed_handle.n_elems(),
            manifest.vocab_size,
            manifest.d_model,
        );
        // Per-row dequant for F16/F32 (no 2 GB f32 copy); dense fallback only for
        // a quantized embedding (not expected for DS4, whose embed is F16).
        let embed_fallback = match embed_handle.ttype {
            GgmlType::F16 => {
                anyhow::ensure!(
                    views.bytes_for(&embed_handle)?.len() == n * 2,
                    "embed F16 byte size mismatch"
                );
                None
            }
            GgmlType::F32 => {
                anyhow::ensure!(
                    views.bytes_for(&embed_handle)?.len() == n * 4,
                    "embed F32 byte size mismatch"
                );
                None
            }
            _ => Some(views.dequant_f32_simple(&embed_handle)?),
        };

        let mut dispatcher = MetalDispatcher::new()?;
        if trace {
            eprintln!("load: dispatcher {} ms", t0.elapsed().as_millis());
        }
        // Load per-layer quantized experts into the dispatcher's
        // internal table — `moe_routed_step` resolves by layer_idx.
        let gguf = GgufFile::open(path)?;
        // Router expert-weight rescale from metadata (Flash 1.5, PRO 2.5). The `else` branch
        // is load-bearing: this is process-global state and a second model can load in one
        // process (ds4app_server_stop -> _start with a different path), so a model WITHOUT the
        // metadata must be reset to the Flash default rather than silently inherit the
        // previous model's scale. router_scale() also selects specialised kernels
        // (`!= 1.5` at macos.rs:4653 / deferred.rs:10930), so inheriting is not just a wrong
        // constant — it is the wrong code path.
        match ds4_engine::gguf::meta_f32(
            &gguf,
            &[
                "deepseek4.expert_weights_scale",
                "deepseek2.expert_weights_scale",
            ],
        ) {
            Some(s) => ds4_engine::moe::set_router_scale(s),
            None => ds4_engine::moe::reset_router_scale(),
        }
        dispatcher.set_model_path(path);
        dispatcher.load_expert_weights(&gguf, views.bytes.as_ref(), manifest.n_layers)?;
        if trace {
            eprintln!("load: experts {} ms", t0.elapsed().as_millis());
        }
        // THE EXPERT PAGES ARE THE PHASE, AND THIS WARMER NEVER RAN ONE. The
        // runner loaded the experts and went straight to `warm_up_cold_start`,
        // a throwaway prefill against mmap-backed expert tensors that fault in
        // during the token loop: @3000 the decode read 6000 s across four
        // probes with every other switch pinned (page warm via dd, the lease,
        // DS4_PIN_WEIGHTS). `warm_up_expert_pages` walks every gate/up/down
        // tensor through its StorageModeShared contents pointer -- the pages the
        // kernels actually touch, not the export's file pages -- and is the
        // engine's own recipe ("run once after load_expert_weights, before any
        // timed bench"). Best-effort, like the cold-start warm.
        // THE WARM IS THE LOAD, AND UNDER STREAMING IT MUST BE LAZY. Measured
        // 2026-12-04 with DS4_LOAD_TRACE: open 39 ms, composed 6.9 s, dispatcher
        // 9.4 s, experts 11.4 s, warm_experts 949.4 s -- 98.8% of the bind --
        // then warm_cold 0.3 s. Walking every gate/up/down tensor through its
        // StorageModeShared contents pointer reads the whole 146 GiB export at
        // ~167 MB/s (the drive reads ~1 GB/s with dd; contents() halves it) and
        // defeats the streamed cache: the fixed 27.69 GiB slots are built to
        // fault lazily per token, and warming all of it forces the pages the
        // stream exists to avoid. `DS4_WARM_EXPERTS=1` still forces the walk.
        let force_warm = std::env::var("DS4_WARM_EXPERTS").ok().as_deref() == Some("1");
        let streaming = ds4_engine::env_flags::flag_enabled("DS4_SSD_STREAM", false);
        if force_warm || (!streaming && std::env::var("DS4_WARM_EXPERTS").ok().as_deref() != Some("0")) {
            let touched = dispatcher.warm_up_expert_pages();
            eprintln!("decode_runner: warmed {touched} expert bytes before the first prefill");
        }

        let runner = Self {
            manifest,
            composed,
            embed_handle,
            embed_fallback,
            dispatcher,
            raw_cap,
            _views_keepalive: views,
        };
        if trace {
            eprintln!("load: warm_experts {} ms", t0.elapsed().as_millis());
        }
        runner.warm_up_cold_start();
        if trace {
            eprintln!("load: warm_cold {} ms", t0.elapsed().as_millis());
        }
        Ok(runner)
    }

    /// One-time cold-start GPU warm-up, run at model-open before any real
    /// `DecodeSession` exists.
    ///
    /// The FIRST chunk-prefill after model load runs against cold GPU state — the
    /// `mm_id`/matvec pipelines are JIT function-constant-specialized on first use,
    /// and the ~31 GB of projection/q8 weight buffers are pinned to the residency
    /// set lazily on first-touch and only committed AFTER the chunk. A cold command
    /// buffer silently faults (Metal yields ZEROED outputs with `status=Complete`,
    /// not `Error` — invisible to `assert_cb_ok`), zeroing an intermediate that
    /// propagates into `cur_hc`/KV → degenerate ("word-salad") generation. Proven
    /// cold-ONLY and independent of `commit_every`/event-pipeline: rep0 of a 6-rep
    /// L=3000 needle sweep degenerated while rep1-5 were coherent (2026-07 bisect).
    ///
    /// Runs one throwaway chunk-path prefill on a temporary `DecodeSession` and
    /// drops it HERE, before `open()` returns — so no real session is ever active
    /// during the warm-up. This ordering matters: a warm-up nested inside a live
    /// session's `prefill` regressed even warm reps, because dropping the temp
    /// session's `SingleBufferEncoder` releases shared dispatcher state the live
    /// encoder still depends on. Opening-time warm-up mirrors the proven-safe
    /// drop-then-new sequence. Best-effort: a warm-up error is swallowed.
    fn warm_up_cold_start(&self) {
        // ~200 synthetic tokens: split_last leaves init.len()=199 > raw_cap (128),
        // so it auto-routes through the chunk path — the pipelines we must warm.
        let synthetic: Vec<i32> = (0..200).map(|i| (i % 1024) + 1).collect();
        let mut warm = DecodeSession::new(self);
        let _ = warm.prefill(&synthetic);
    }

    /// Phase 1 of the no-copy weight refactor: free the f32 weight buffers
    /// whose q8 equivalent the encoder hot path (`decode_token_via_first_half`)
    /// already uses, reclaiming ~6.5 GB of anonymous (idle-compressed) RAM.
    ///
    /// Freed only when the q8 source is present (exactly when the hot path
    /// selects q8 via `use_w_q8`): per layer `w_shared_gate/up/down` (when all
    /// three `*_q8` present). These f32 slices are never handed to
    /// `cached_weight_buffer` on the encoder path, so no `MTLBuffer` points
    /// into them — freeing is dangle-free; the only consumer was an f32
    /// length-validation in `shared_chain_batched` (now skipped on the q8 path).
    ///
    /// NOTE: `lm_head` f32 is deliberately NOT freed — the server samples from
    /// FULL vocab logits, whose tail (`tail_lm_head_batched`) reads the f32
    /// lm_head (the q8 lm_head buffer feeds only the GPU-argmax fast path).
    /// `single_buffer_encoder.rs:3409` panics if it's missing.
    ///
    /// SAFE ONLY for the `DecodeSession`/encoder path (what the server uses).
    /// The trait decode path (`run_argmax` → `decode_step_with_attn`) still
    /// reads the shared f32 buffers, so callers of THAT path must not call this.
    /// Returns bytes freed.
    pub fn free_dead_f32_weights(&mut self) -> usize {
        // The attn q/kv LoRA + output projections take the encoder's raw-q8
        // path only when DS4_Q8_PROJ is on (default) AND the raw q8 bytes are
        // present; the `weight_q8_0(f32)` re-quantize fallback (q8_proj but raw
        // empty) still reads the f32, so only free when the RAW bytes exist.
        let q8_proj = std::env::var("DS4_Q8_PROJ")
            .map(|v| v != "0")
            .unwrap_or(true);
        let mut freed = 0usize;
        for l in &mut self.composed.layers {
            // Hash-routed layers (0/1/2) keep their f32 shared weights for the
            // long-context slow path's f32 `run_ffn_half` fallback — must match
            // `from_layer_view`'s `skip_shared` carve-out, else we'd free f32
            // the loader deliberately kept and re-introduce the 2026-06-02 crash.
            let is_hash_layer = l.moe.routing_table.is_some();
            let a = &mut l.attn;
            // Shared expert — hot path uses q8 whenever all three q8 present.
            if !is_hash_layer
                && !a.w_shared_gate_q8.is_empty()
                && !a.w_shared_up_q8.is_empty()
                && !a.w_shared_down_q8.is_empty()
            {
                freed += (a.w_shared_gate.len() + a.w_shared_up.len() + a.w_shared_down.len()) * 4;
                a.w_shared_gate = Vec::new();
                a.w_shared_up = Vec::new();
                a.w_shared_down = Vec::new();
            }
            // Attn q_a/q_b/kv LoRA — encoder q8_raw branch needs all three.
            if q8_proj
                && !a.attn_q_a_q8.is_empty()
                && !a.attn_q_b_q8.is_empty()
                && !a.attn_kv_q8.is_empty()
            {
                freed += (a.attn_q_a.len() + a.attn_q_b.len() + a.attn_kv.len()) * 4;
                a.attn_q_a = Vec::new();
                a.attn_q_b = Vec::new();
                a.attn_kv = Vec::new();
            }
            // Output projection (o_a grouped + o_b dense) — encoder q8 branch.
            if q8_proj && !a.w_o_a_q8.is_empty() && !a.w_o_b_q8.is_empty() {
                freed += (a.w_o_a.len() + a.w_o_b.len()) * 4;
                a.w_o_a = Vec::new();
                a.w_o_b = Vec::new();
            }
        }
        // lm_head f32 (~2.1GB): full-logits sampling now uses the q8 lm-head
        // matvec (tail_lm_head_full_q8), bit-identical when there's no q8
        // activation round-trip. Free the f32 when that q8 path is active.
        let lmhead_q8_active = !self.composed.lm_head_q8.is_empty()
            && std::env::var("DS4_Q8_LMHEAD").ok().as_deref() != Some("0")
            && std::env::var("DS4_Q8_0_ACT").ok().as_deref() != Some("1");
        if lmhead_q8_active {
            freed += self.composed.lm_head.len() * 4;
            self.composed.lm_head = Vec::new();
        }
        // Return the freed pages to the OS. macOS malloc retains large freed
        // chunks on its free list (they show as MALLOC_LARGE (empty), still
        // resident in phys_footprint); pressure-relief madvise's them away so
        // the footprint actually reflects the ~25 GB freed here.
        #[cfg(target_os = "macos")]
        unsafe {
            extern "C" {
                fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
            }
            malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
        freed
    }

    /// Look up the f32 embedding row for `token`. Bounds-checked. Dequants ONE
    /// row from the mmap'd F16/F32 `token_embd` (no 2 GB f32 table); the F16 path
    /// is byte-identical to `LayerViews::dequant_f32_simple`.
    pub fn embed(&self, token: i32) -> Result<Vec<f32>> {
        let d = self.manifest.d_model as usize;
        let v = self.manifest.vocab_size as usize;
        let t = token as usize;
        if t >= v {
            bail!("token id {token} out of vocab range {v}");
        }
        if let Some(tbl) = &self.embed_fallback {
            return Ok(tbl[t * d..(t + 1) * d].to_vec());
        }
        let raw = self._views_keepalive.bytes_for(&self.embed_handle)?;
        match self.embed_handle.ttype {
            GgmlType::F16 => {
                let row = &raw[t * d * 2..(t + 1) * d * 2];
                Ok(row
                    .chunks_exact(2)
                    .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect())
            }
            GgmlType::F32 => {
                let row = &raw[t * d * 4..(t + 1) * d * 4];
                Ok(row
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            // Quantized embed goes through embed_fallback (handled above).
            _ => unreachable!("embed_fallback set for quantized embedding"),
        }
    }

    /// CROSS-PATH per-layer RESIDUAL divergence probe (model-level). Pins WHERE
    /// the chunk-prefill and per-token-prefill residual streams first diverge —
    /// at the raw residual level (NOT the lagged comp-ring proxy, which hides
    /// drift in the compressor projection's nullspace). Both paths compute the
    /// layer-INPUT residual for the same absolute position `target_pos`; this
    /// returns, per layer, (layer, cos, max|Δ|) between them.
    ///
    /// Per-token side: prefill `prompt[..=target_pos]` (final per-layer capture =
    /// position `target_pos`, via the RESID_CAP thread-local). Chunk side: prefill
    /// the full prompt with DS4_CHUNK_HALF_CHECK (captures `prev_hc_k` per layer);
    /// read row `target_pos`. `target_pos` must be ≤ prompt.len()-2 (a chunk-init
    /// position). Diagnostic-only (mutates env + thread-local); not for production.
    pub fn residual_divergence_probe(
        &self,
        prompt: &[i32],
        target_pos: usize,
    ) -> Result<Vec<(usize, f64, f32)>> {
        fn cos(a: &[f32], b: &[f32]) -> f64 {
            let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
            for (&x, &y) in a.iter().zip(b) {
                d += x as f64 * y as f64;
                na += (x as f64).powi(2);
                nb += (y as f64).powi(2);
            }
            d / (na.sqrt() * nb.sqrt()).max(1e-30)
        }
        fn maxd(a: &[f32], b: &[f32]) -> f32 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0, f32::max)
        }

        anyhow::ensure!(
            target_pos + 1 < prompt.len(),
            "residual_divergence_probe: target_pos {target_pos} must be ≤ prompt.len()-2 ({})",
            prompt.len().saturating_sub(2)
        );
        let n_layers = self.composed.layers.len();
        let first = &self.composed.layers[0].attn.params;
        let hc_dim = first.n_hc as usize * first.d_embd as usize;

        let chunk_vars = [
            "DS4_PREFILL_CHUNK",
            "DS4_CHUNK_SWA_KFLASH",
            "DS4_CHUNK_ATTN_NOSYNC",
            "DS4_CHUNK_BATCHED_IDX",
            "DS4_CHUNK_FUSED_COMP",
            "DS4_CHUNK_HALF_CHECK",
        ];
        // The chunk-attention PERF knobs default to the fast batched path, but
        // honor a caller-set value so the attention-side drift can be localized
        // (e.g. DS4_CHUNK_BATCHED_IDX=0 collapses to fully per-position attention).
        // Snapshot the caller's intent before the per-token side wipes them.
        // SWA_KFLASH is NOT in this default-on set — it is known-incoherent at
        // chunk>raw_cap (tile-boundary NaN) and not part of the production stack;
        // defaulting it on poisoned this probe's chunk reference. It IS still wiped
        // and restored via `chunk_vars`, so a caller who sets it explicitly is
        // honored (to diff the faulty path), but the probe never enables it itself.
        let perf_knobs = [
            "DS4_CHUNK_ATTN_NOSYNC",
            "DS4_CHUNK_BATCHED_IDX",
            "DS4_CHUNK_FUSED_COMP",
        ];
        let caller_perf: Vec<(&str, Option<String>)> = perf_knobs
            .iter()
            .map(|&k| (k, std::env::var(k).ok()))
            .collect();

        // ── per-token: capture per-layer input residual at target_pos ──
        // DS4_CHAIN=0 is REQUIRED: the GPU-resident layer chain (default-on) keeps
        // cur_hc resident and does NOT write state.cur_hc back per layer, so the
        // capture would read stale CPU state. Chaining is bit-identical, so the
        // non-chained reference is the same residuals — just CPU-live per layer.
        for v in chunk_vars {
            std::env::remove_var(v);
        }
        std::env::set_var("DS4_CHAIN", "0");
        crate::single_buffer_encoder::resid_cap_set(true);
        {
            let mut s = DecodeSession::new(self);
            s.prefill(&prompt[..=target_pos])?; // final capture = position target_pos
        }
        let pt = crate::single_buffer_encoder::resid_cap_take().unwrap_or_default();
        std::env::remove_var("DS4_CHAIN");

        // ── chunk: prefill full prompt, HALF_CHECK captures prev_hc_k per layer ──
        if std::env::var("DS4_PREFILL_CHUNK").is_err() {
            std::env::set_var("DS4_PREFILL_CHUNK", "8192");
        }
        std::env::set_var("DS4_CHUNK_HALF_CHECK", "1");
        // Perf knobs: caller value wins, else default to the fast batched path ("1").
        for (k, caller) in &caller_perf {
            std::env::set_var(k, caller.as_deref().unwrap_or("1"));
        }
        // Prefill only through target_pos+1 (single chunk; chunk-init = [0..=target_pos]),
        // so the run length is tunable by target_pos — keeps the lever-B K=1-loop
        // validation tractable. HALF_CHECK row target_pos = the chunk's residual there.
        let chunk_prompt = &prompt[..=target_pos + 1];
        let k_positions = chunk_prompt.len() - 1; // chunk-init token count
        {
            let mut s = DecodeSession::new(self);
            s.prefill(chunk_prompt)?;
        }
        for v in chunk_vars {
            std::env::remove_var(v);
        }

        // ── compare per layer at target_pos ──
        let mut out = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let buf = self.dispatcher.kv_buffer_or_alloc(
                l as u32 + 2_000_000,
                k_positions * hc_dim * std::mem::size_of::<f32>(),
            );
            let ck = unsafe {
                std::slice::from_raw_parts(buf.contents() as *const f32, k_positions * hc_dim)
            };
            let ck_row = &ck[target_pos * hc_dim..(target_pos + 1) * hc_dim];
            let Some(pt_row) = pt.get(l).filter(|v| v.len() == hc_dim) else {
                continue;
            };
            out.push((l, cos(pt_row, ck_row), maxd(pt_row, ck_row)));
        }
        Ok(out)
    }

    /// Attention-vs-MoE splitter for the chunk-prefill layer divergence.
    ///
    /// Like `residual_divergence_probe` (which compares only the per-layer INPUT
    /// residual = the full prior-layer output), but ALSO compares the per-layer
    /// ATTENTION OUTPUT (`attn_out`, pre-FFN). Reading both at `target_pos`:
    ///   - input diverges but attn matches  ⇒ the break is in that layer's MoE/FFN
    ///   - attn already diverges            ⇒ the break is in that layer's attention
    ///
    /// Returns `(n_hash, rows)` where each row is
    /// `(layer, in_cos, in_maxd, attn_cos, attn_maxd, phase_b)`.
    /// `phase_b == (layer >= n_hash)`: the hash-routed prefix `L < n_hash` is run
    /// PER-TOKEN in the chunk driver's Phase A and does NOT populate the `+2M`/`+8M`
    /// chunk buffers — those rows read STALE data, so ignore them.
    ///
    /// Forces `DS4_CHUNK_COMMIT_EVERY=1`: the residual probes otherwise inherit the
    /// upstream ce=2 auto-config (K≤3000), which is the known-corrupt path and makes
    /// the residuals wildly nondeterministic (looks like a race, is a ce=2 artifact).
    pub fn attn_split_probe(
        &self,
        prompt: &[i32],
        target_pos: usize,
    ) -> Result<(usize, Vec<(usize, f64, f64, f64, f64, f64, bool)>)> {
        fn cos(a: &[f32], b: &[f32]) -> f64 {
            let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
            for (&x, &y) in a.iter().zip(b) {
                d += x as f64 * y as f64;
                na += (x as f64).powi(2);
                nb += (y as f64).powi(2);
            }
            d / (na.sqrt() * nb.sqrt()).max(1e-30)
        }
        fn maxd(a: &[f32], b: &[f32]) -> f32 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0, f32::max)
        }

        anyhow::ensure!(
            target_pos + 1 < prompt.len(),
            "attn_split_probe: target_pos {target_pos} must be ≤ prompt.len()-2 ({})",
            prompt.len().saturating_sub(2)
        );
        let n_layers = self.composed.layers.len();
        let first = &self.composed.layers[0].attn.params;
        let d_embd = first.d_embd as usize;
        let hc_dim = first.n_hc as usize * d_embd;
        let q_dim = first.n_head as usize * first.head_dim as usize; // q_heads/heads width
        let kv_row = first.n_lora_kv as usize; // roped-KV width (chunk +1M / ref +11M)
        let raw_cap_us = self.raw_cap as usize; // SWA ring capacity (persistent KV cache slots)
                                                // Gate all overwrite-captures to target_pos so the trailing feed(last) — at a
                                                // DIFFERENT position on each side (reference target_pos, chunk target_pos+1) —
                                                // cannot clobber them into an off-by-one comparison.
        crate::single_buffer_encoder::attn_cap_pos_set(target_pos as i64);
        // Chunk Phase A/B boundary: leading hash-routed layers (V4-Flash L0/1/2).
        let mut n_hash = 0usize;
        while n_hash < n_layers && self.composed.layers[n_hash].moe.routing_table.is_some() {
            n_hash += 1;
        }

        let chunk_vars = [
            "DS4_PREFILL_CHUNK",
            "DS4_CHUNK_SWA_KFLASH",
            "DS4_CHUNK_ATTN_NOSYNC",
            "DS4_CHUNK_BATCHED_IDX",
            "DS4_CHUNK_FUSED_COMP",
            "DS4_CHUNK_HALF_CHECK",
        ];
        let perf_knobs = [
            "DS4_CHUNK_ATTN_NOSYNC",
            "DS4_CHUNK_BATCHED_IDX",
            "DS4_CHUNK_FUSED_COMP",
        ];
        let caller_perf: Vec<(&str, Option<String>)> = perf_knobs
            .iter()
            .map(|&k| (k, std::env::var(k).ok()))
            .collect();

        // ── per-token reference: capture layer-input residual (resid_cap) AND the
        //    per-layer attention output (+7M) via attn_out_cap. DS4_CHAIN=0 keeps
        //    state.cur_hc CPU-live per layer (see residual_divergence_probe). ──
        for v in chunk_vars {
            std::env::remove_var(v);
        }
        // Reference chain: default OFF (the per-layer resid_cap CPU capture needs it).
        // DS4_ASPLIT_REF_CHAIN=1 runs the reference chain-ON instead — a confound check
        // matching the chunk Phase-A chain state. The +7M attn capture is chain-
        // independent so L0 attn_cos stays valid; only the Phase-B input column (which
        // relies on resid_cap) goes stale under chain-on. If L0 attn_cos jumps to ~1.0
        // with this set, the earlier 0.777 was a chain-on-vs-off artifact, not a chunk bug.
        let ref_chain_on = std::env::var("DS4_ASPLIT_REF_CHAIN").ok().as_deref() == Some("1");
        std::env::set_var("DS4_CHAIN", if ref_chain_on { "1" } else { "0" });
        // FORCE the reference explicitly per-token. Without this, a >raw_cap prompt
        // auto-routes through the fast CHUNK path (auto_chunk: len>raw_cap≤6144), so
        // the "reference" was itself chunk-based — a confound. Forcing per-token routes
        // the hash prefix through run_ffn_half (populating ffn_normed_ref) and makes pt
        // a TRUE per-token ground truth. DS4_ASPLIT_REF_AUTO=1 restores the old (auto)
        // behaviour for comparison.
        let ref_forced_pertoken = std::env::var("DS4_ASPLIT_REF_AUTO").ok().as_deref() != Some("1");
        if ref_forced_pertoken {
            std::env::set_var("DS4_PREFILL_PERTOKEN", "1");
        }
        crate::single_buffer_encoder::resid_cap_set(true);
        crate::single_buffer_encoder::attn_out_cap_set(true);
        {
            let mut s = DecodeSession::new(self);
            s.prefill(&prompt[..=target_pos])?;
        }
        if ref_forced_pertoken {
            std::env::remove_var("DS4_PREFILL_PERTOKEN");
        }
        let pt = crate::single_buffer_encoder::resid_cap_take().unwrap_or_default();
        // FFN sub-split: drain the (unused) run_ffn_half stash; the reference hash FFN
        // actually runs in encode_first_half_inner's chained path, captured via +16M below.
        let _ = crate::single_buffer_encoder::ffn_normed_ref_take();
        crate::single_buffer_encoder::attn_out_cap_set(false);
        std::env::remove_var("DS4_CHAIN");
        // Snapshot the per-token +7M attn buffers NOW (before the chunk run touches
        // any buffers). A layer whose vec is all-zero ⇒ encode_output_proj did not
        // fire on this per-token path (e.g. staged path) — attn_cos will be 0/NaN.
        let mut pt_attn: Vec<Vec<f32>> = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let buf = self
                .dispatcher
                .kv_buffer_or_alloc(l as u32 + 7_000_000, d_embd * std::mem::size_of::<f32>());
            let s = unsafe { std::slice::from_raw_parts(buf.contents() as *const f32, d_embd) };
            pt_attn.push(s.to_vec());
        }
        // Reference q_heads (+5M, flash INPUT) and heads (+6M, flash OUTPUT) for the
        // hash prefix — the extra taps that split QKV/rope vs flash/KV vs output-proj.
        let read_buf = |key: u32, n: usize| -> Vec<f32> {
            let b = self
                .dispatcher
                .kv_buffer_or_alloc(key, n * std::mem::size_of::<f32>());
            unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n) }.to_vec()
        };
        let mut pt_qheads_pre: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        let mut pt_qheads: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        let mut pt_heads: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        let mut pt_kv: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        // Capture through the FIRST Phase-B layer (n_hash = L3) too: the per-token
        // heads(+6M)/query(+5M)/KV(+11M) fire for ALL layers via attn_cap, and the
        // chunk side already writes +9M heads for L3 — so heads_cos[n_hash] splits L3's
        // compressor-attention divergence into flash-output vs output-projection.
        let cap_to = (n_hash + 1).min(n_layers);
        for l in 0..cap_to {
            pt_qheads_pre.push(read_buf(l as u32 + 4_000_000, q_dim));
            pt_qheads.push(read_buf(l as u32 + 5_000_000, q_dim));
            pt_heads.push(read_buf(l as u32 + 6_000_000, q_dim));
            pt_kv.push(read_buf(l as u32 + 11_000_000, kv_row));
        }
        // FFN sub-split: snapshot the reference hash-FFN normed (+16M) + after_attn
        // (+15M) NOW, before the chunk Phase-A hash prefix overwrites them. Populated by
        // encode_first_half_inner's chained hash path (the true per-token hash FFN).
        let mut ref_ffn_normed: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        let mut ref_ffn_after_attn: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        let mut ref_ffn_moe: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        let mut ref_ffn_shared: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        for l in 0..n_hash {
            ref_ffn_normed.push(read_buf(l as u32 + 16_000_000, d_embd));
            ref_ffn_after_attn.push(read_buf(l as u32 + 15_000_000, hc_dim));
            ref_ffn_moe.push(read_buf(l as u32 + 19_000_000, d_embd));
            ref_ffn_shared.push(read_buf(l as u32 + 20_000_000, d_embd));
        }
        // Full-CPU-L3 forward inputs: the FIRST non-hash layer (index n_hash) writes
        // +15M (after_attn) / +16M (ffn_normed) on the per-token reference run too (the
        // capture site fires for ALL layers, target_pos-gated). Snapshot them NOW, before
        // the chunk run clobbers the keys — the chunk-side event-split moe/shared for L3
        // are host-unreadable, so we rebuild the whole L3 FFN on CPU from these instead.
        // DS4_ASPLIT_CPU_LAYER: which non-hash layer to run the full CPU FFN forward on
        // (default = first non-hash = n_hash). Set to e.g. 12 to localize the residual
        // L13 drift onset. Must be non-hash (top-k router) and < n_layers.
        let cpu_layer: usize = std::env::var("DS4_ASPLIT_CPU_LAYER")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&l: &usize| l >= n_hash && l < n_layers)
            .unwrap_or(n_hash);
        let (l3_ref_after_attn, l3_ref_normed) = if cpu_layer < n_layers {
            (
                read_buf(cpu_layer as u32 + 15_000_000, hc_dim),
                read_buf(cpu_layer as u32 + 16_000_000, d_embd),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        // Reference hash sel/weights (k_used each) — read as raw i32/f32.
        let k_used = self.composed.layers[0].moe.n_experts_used;
        let read_i32 = |key: u32, n: usize| -> Vec<i32> {
            let b = self
                .dispatcher
                .kv_buffer_or_alloc(key, n * std::mem::size_of::<i32>());
            unsafe { std::slice::from_raw_parts(b.contents() as *const i32, n) }.to_vec()
        };
        let mut ref_sel: Vec<Vec<i32>> = Vec::with_capacity(n_hash);
        let mut ref_wt: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        for l in 0..n_hash {
            ref_sel.push(read_i32(l as u32 + 23_000_000, k_used));
            ref_wt.push(read_buf(l as u32 + 24_000_000, k_used));
        }
        // Reference L0 persistent KV ring (key=layer_idx=0, raw_cap slots × kv_row f32),
        // captured NOW before the chunk run overwrites key=0. Diffed per-slot after chunk.
        let ref_ring_l0 = read_buf(0, raw_cap_us * kv_row);
        // COMPRESSOR ring (comp_ring_or_alloc, keyed by layer_idx) for the first Phase-B
        // layer (n_hash=L3): SHARED between the per-token compressor (…_gpuring) and the
        // chunk compressor. Snapshot the PER-TOKEN comp_ring NOW; diff vs the chunk's after
        // the chunk run to prove the compressor's COMPRESSED KV is the divergence.
        let comp_hd = first.head_dim as usize;
        let comp_n = crate::single_buffer_encoder::comp_ring_rows(self.raw_cap) * comp_hd;
        let pt_comp_ring: Vec<f32> = {
            let b = self
                .dispatcher
                .comp_ring_or_alloc(n_hash as u32, comp_n * std::mem::size_of::<f32>());
            unsafe { std::slice::from_raw_parts(b.contents() as *const f32, comp_n) }.to_vec()
        };

        // ── chunk: HALF_CHECK writes +2M (layer input) and +8M (attn_out_k). Force
        //    commit_every=1 (avoid the ce=2 self-contamination). ──
        if std::env::var("DS4_PREFILL_CHUNK").is_err() {
            std::env::set_var("DS4_PREFILL_CHUNK", "8192");
        }
        std::env::set_var("DS4_CHUNK_COMMIT_EVERY", "1");
        std::env::set_var("DS4_CHUNK_HALF_CHECK", "1");
        for (k, caller) in &caller_perf {
            std::env::set_var(k, caller.as_deref().unwrap_or("1"));
        }
        // Phase-A ATTENTION capture (chain-independent GPU blit; NO env forcing):
        // the hash prefix L<n_hash runs per-token via encode_first_half →
        // encode_output_proj, which GPU-copies attn_out into +7M when armed. This is
        // a pure blit of an already-computed buffer — it does NOT force chain-off or a
        // CPU readback, so (unlike the reverted DS4_CHAIN=0 approach) it cannot corrupt
        // the chunk run. Phase B (chunk_layer) uses the _k matmul, never
        // encode_output_proj, so +7M[L>=n_hash] keeps the per-token value read above.
        // After the run, +7M[0..n_hash] = the CHUNK Phase-A attn output ⇒ attention is
        // measurable for the hash prefix (L0's input is the clean embedding, so a low
        // attn_cos[0] pins the origin at L0 attention). The LAYER-INPUT residual stays
        // unmeasurable for L<n_hash (chunk never writes their +2M) — a chain-safe input
        // capture is a separate follow-up.
        crate::single_buffer_encoder::attn_out_cap_set(true);
        // cur_hc (L0 INPUT) capture: arm resid_cap during the chunk run too — WITHOUT
        // touching DS4_CHAIN (that corrupted attempt #1). L0 is the FIRST layer, so its
        // input state.cur_hc is the initial embedding expansion, CPU-valid regardless of
        // chaining (chain staleness only hits inter-layer residuals L1+). resid_cap is a
        // pure CPU snapshot at the loop top → no GPU perturbation. So chunk_cur_hc[0] vs
        // the reference pt[0] tests the "clean embedding input" assumption directly.
        // (chunk_cur_hc[1..] are chain-stale — only [0] is trustworthy.)
        crate::single_buffer_encoder::resid_cap_set(true);
        let chunk_prompt = &prompt[..=target_pos + 1];
        let k_positions = chunk_prompt.len() - 1;
        {
            let mut s = DecodeSession::new(self);
            s.prefill(chunk_prompt)?;
        }
        crate::single_buffer_encoder::attn_out_cap_set(false);
        let chunk_cur_hc = crate::single_buffer_encoder::resid_cap_take().unwrap_or_default();
        // Chunk Phase-A attn outputs (+7M[0..n_hash], overwritten by this run).
        let mut chunk_attn_a: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        let mut chunk_qheads_pre_a: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        let mut chunk_qheads_a: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        let mut chunk_heads_a: Vec<Vec<f32>> = Vec::with_capacity(n_hash);
        for l in 0..n_hash {
            let buf = self
                .dispatcher
                .kv_buffer_or_alloc(l as u32 + 7_000_000, d_embd * std::mem::size_of::<f32>());
            let s = unsafe { std::slice::from_raw_parts(buf.contents() as *const f32, d_embd) };
            chunk_attn_a.push(s.to_vec());
            chunk_qheads_pre_a.push(read_buf(l as u32 + 4_000_000, q_dim));
            chunk_qheads_a.push(read_buf(l as u32 + 5_000_000, q_dim));
            chunk_heads_a.push(read_buf(l as u32 + 6_000_000, q_dim));
        }
        for v in chunk_vars {
            std::env::remove_var(v);
        }
        std::env::remove_var("DS4_CHUNK_COMMIT_EVERY");
        // ── KV RING diff (L0): reference ring (key=0, captured pre-chunk) vs chunk ring
        //    (key=0 now). Per-slot cos over the raw_cap slots. Finds WHICH window
        //    position's KV differs — the >raw_cap windowed-KV assembly bug. ──
        {
            let chunk_ring_l0 = read_buf(0, raw_cap_us * kv_row);
            let mut n_diff = 0usize;
            let mut worst = (usize::MAX, 1.0f64);
            for s in 0..raw_cap_us {
                let ra = ref_ring_l0.get(s * kv_row..(s + 1) * kv_row);
                let rb = chunk_ring_l0.get(s * kv_row..(s + 1) * kv_row);
                if let (Some(a), Some(b)) = (ra, rb) {
                    let c = cos(a, b);
                    if c < 0.999 {
                        n_diff += 1;
                        if c < worst.1 {
                            worst = (s, c);
                        }
                    }
                }
            }
            let win_lo = target_pos.saturating_sub(raw_cap_us - 1);
            eprintln!("[ring L0] {n_diff}/{raw_cap_us} slots differ (cos<0.999); worst slot={} cos={:.4}. \
                       target_pos={target_pos}, SWA window=[{win_lo}..{target_pos}] (slots {}..{})",
                worst.0 as i64, worst.1, win_lo % raw_cap_us, target_pos % raw_cap_us);
        }
        // COMPRESSOR-ring diff at L{n_hash} (first Phase-B layer): per-token vs chunk
        // compressed KV. If this diverges, the K-batched COMPRESSOR is the free-gen root.
        {
            let b = self
                .dispatcher
                .comp_ring_or_alloc(n_hash as u32, comp_n * std::mem::size_of::<f32>());
            let ccr = unsafe { std::slice::from_raw_parts(b.contents() as *const f32, comp_n) };
            let whole = cos(&pt_comp_ring, ccr);
            let rows = comp_n / comp_hd.max(1);
            let (mut nz, mut ndiff, mut worst) = (0usize, 0usize, (usize::MAX, 1.0f64));
            for r in 0..rows {
                let a = &pt_comp_ring[r * comp_hd..(r + 1) * comp_hd];
                let bb = &ccr[r * comp_hd..(r + 1) * comp_hd];
                if !(a.iter().any(|&x| x != 0.0) || bb.iter().any(|&x| x != 0.0)) {
                    continue;
                }
                nz += 1;
                let c = cos(a, bb);
                if c < 0.999 {
                    ndiff += 1;
                    if c < worst.1 {
                        worst = (r, c);
                    }
                }
            }
            eprintln!("[comp_ring L{}] whole cos={:.5}; {}/{} nonzero rows differ (cos<0.999); worst row={} cos={:.4}",
                n_hash, whole, ndiff, nz, worst.0 as i64, worst.1);
        }
        if ds4_engine::env_flags::flag_enabled("DS4_ASPLIT_DBG", false) {
            let s = |v: &Vec<f32>| v.iter().map(|&x| x as f64).sum::<f64>();
            eprintln!(
                "[dbg] target_pos={target_pos} n_hash={n_hash} q_dim={q_dim} \
                L0_n_experts_used={} L0_has_routing_table={} n_experts={}",
                self.composed.layers[0].moe.n_experts_used,
                self.composed.layers[0].moe.routing_table.is_some(),
                self.composed.layers[0].moe.n_experts
            );
            eprintln!(
                "[dbg] pt_qheads[0].sum={:.3} pt.len={} chunk_cur_hc.len={}",
                pt_qheads.first().map(s).unwrap_or(0.0),
                pt.len(),
                chunk_cur_hc.len()
            );
            eprintln!(
                "[dbg] chunk_qheads_a[0].sum={:.3} chunk_attn_a[0].sum={:.3}",
                chunk_qheads_a.first().map(s).unwrap_or(0.0),
                chunk_attn_a.first().map(s).unwrap_or(0.0)
            );
        }

        // ── compare per layer at target_pos ──
        // input STALE; q_heads(+5M flash INPUT) / heads(+6M flash
        // OUTPUT) / attn(+7M post-proj) all measurable — splits QKV+rope vs flash/KV vs
        // output-proj. Phase B (L>=n_hash): input(+2M) + attn(+8M); q_heads/heads = NaN.
        let cq = |a: Option<&Vec<f32>>, b: Option<&Vec<f32>>, n: usize| -> f64 {
            match (a.filter(|v| v.len() == n), b.filter(|v| v.len() == n)) {
                (Some(x), Some(y)) => cos(x, y),
                _ => f64::NAN,
            }
        };
        let _ = &cq; // (q_heads/cur_hc taps retained for the record; unused now)
        let _ = (
            &chunk_cur_hc,
            &chunk_qheads_pre_a,
            &chunk_qheads_a,
            &chunk_heads_a,
            &pt_qheads_pre,
            &pt_qheads,
            &pt_heads,
            hc_dim,
            q_dim,
        );
        // CORRECTED PROBE: the chunk's per-token Phase A does NOT run here — L0..L2
        // (and all layers) go through the K-batched chunk_layer, which writes +2M
        // (layer input) and +8M (attn_out_k) for EVERY position. So read row
        // target_pos of +2M/+8M for ALL layers vs the per-token reference (pt from
        // feed@target_pos, pt_attn from +7M@target_pos). No off-by-one: HALF_CHECK
        // buffers are explicit-row; the reference feed sits at target_pos.
        let mut out = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            // Layer-input residual (+2M): k_positions × hc_dim, row target_pos.
            let ibuf = self.dispatcher.kv_buffer_or_alloc(
                l as u32 + 2_000_000,
                k_positions * hc_dim * std::mem::size_of::<f32>(),
            );
            let ick = unsafe {
                std::slice::from_raw_parts(ibuf.contents() as *const f32, k_positions * hc_dim)
            };
            let ick_row = &ick[target_pos * hc_dim..(target_pos + 1) * hc_dim];
            let in_cos = match pt.get(l).filter(|v| v.len() == hc_dim) {
                Some(pr) => cos(pr, ick_row),
                None => f64::NAN,
            };
            // Attn output (+8M chunk attn_out_k vs +7M per-token reference): d_embd row.
            let abuf = self.dispatcher.kv_buffer_or_alloc(
                l as u32 + 8_000_000,
                k_positions * d_embd * std::mem::size_of::<f32>(),
            );
            let ack = unsafe {
                std::slice::from_raw_parts(abuf.contents() as *const f32, k_positions * d_embd)
            };
            let ack_row = &ack[target_pos * d_embd..(target_pos + 1) * d_embd];
            let attn_cos = match pt_attn.get(l).filter(|v| v.len() == d_embd) {
                Some(pa) => cos(pa, ack_row),
                None => f64::NAN,
            };
            // Split the attention: chunk_layer HALF_CHECK intermediates +10M (q_heads_k)
            // and +9M (heads_k = flash output) at row target_pos vs the per-token
            // reference (+5M pt_qheads, +6M pt_heads). heads diverge (q_heads clean) ⇒
            // flash/KV; attn diverge (heads clean) ⇒ output-proj; q_heads diverge ⇒ QKV.
            let read_row = |key: u32, w: usize| -> Vec<f32> {
                let b = self
                    .dispatcher
                    .kv_buffer_or_alloc(key, k_positions * w * std::mem::size_of::<f32>());
                let s = unsafe {
                    std::slice::from_raw_parts(b.contents() as *const f32, k_positions * w)
                };
                s[target_pos * w..(target_pos + 1) * w].to_vec()
            };
            let ch_h = read_row(l as u32 + 9_000_000, q_dim);
            // POST-rope query: chunk +12M (captured right after chunk_attn_core_raw's
            // batched rope_tail_q_heads_in_place_k) vs reference +5M (post-rope). Both
            // post-rope ⇒ like-for-like. Diverge ⇒ the batched query rope is the bug.
            // (PRE-rope q_pre already confirmed 1.0 = QKV projection correct.)
            let ch_qpost = read_row(l as u32 + 12_000_000, q_dim);
            let qheads_cos = match pt_qheads.get(l).filter(|v| v.len() == q_dim) {
                Some(pq) => cos(pq, &ch_qpost),
                None => f64::NAN,
            };
            let heads_cos = match pt_heads.get(l).filter(|v| v.len() == q_dim) {
                Some(ph) => cos(ph, &ch_h),
                None => f64::NAN,
            };
            // KV diff: chunk +1M (kv_normed_rotated_k, row target_pos) vs reference +11M
            // (per-token roped KV). If this diverges, the SWA/KV-window assembly is the
            // flash-divergence root; if it matches while heads diverge, the FLASH KERNEL is.
            let ch_kv = read_row(l as u32 + 1_000_000, kv_row);
            let kv_cos = match pt_kv.get(l).filter(|v| v.len() == kv_row) {
                Some(pk) => cos(pk, &ch_kv),
                None => f64::NAN,
            };
            out.push((
                l,
                in_cos,
                kv_cos,
                qheads_cos,
                heads_cos,
                attn_cos,
                l >= n_hash,
            ));
        }
        // ── FFN sub-split for the hash prefix (L<n_hash): does the chunk FFN's
        //    post-collapse-norm `normed` (chunk +14M[target_pos]) match the per-token
        //    reference (run_ffn_half `ffn_normed`)? normed DIVERGES ⇒ the bug is the
        //    residual-fold (hc_expand_attn_split_k) or collapse-norm (hc_collapse_norm_k);
        //    normed MATCHES but the layer output still diverged ⇒ the bug is downstream
        //    (router-weights / experts / hc_expand_add). Also reports chunk after_attn
        //    (+13M) magnitude so a zeroed FFN input is visible. ──
        eprintln!("--- FFN sub-split (hash prefix) ---");
        for l in 0..n_hash {
            let nbuf = self.dispatcher.kv_buffer_or_alloc(
                l as u32 + 14_000_000,
                k_positions * d_embd * std::mem::size_of::<f32>(),
            );
            let nck = unsafe {
                std::slice::from_raw_parts(nbuf.contents() as *const f32, k_positions * d_embd)
            };
            let chunk_normed = &nck[target_pos * d_embd..(target_pos + 1) * d_embd];
            let abuf = self.dispatcher.kv_buffer_or_alloc(
                l as u32 + 13_000_000,
                k_positions * hc_dim * std::mem::size_of::<f32>(),
            );
            let ack = unsafe {
                std::slice::from_raw_parts(abuf.contents() as *const f32, k_positions * hc_dim)
            };
            let chunk_after_attn = &ack[target_pos * hc_dim..(target_pos + 1) * hc_dim];
            let aa_mag: f64 = chunk_after_attn
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt();
            // after_attn (FFN input, pre-norm): chunk +13M vs reference +15M.
            let aa_cos = match ref_ffn_after_attn.get(l).filter(|v| v.len() == hc_dim) {
                Some(ra) => cos(ra, chunk_after_attn),
                None => f64::NAN,
            };
            // normed (post collapse-norm): chunk +14M vs reference +16M.
            let ncos = match ref_ffn_normed.get(l).filter(|v| v.len() == d_embd) {
                Some(rn) => cos(rn, chunk_normed),
                None => f64::NAN,
            };
            let rlen = ref_ffn_normed.get(l).map(|v| v.len()).unwrap_or(0);
            // Interpret: after_attn DIVERGES ⇒ residual fold (hc_expand_attn_split_k) or
            // its inputs (cur_hc/attn_split) is the bug. after_attn MATCHES but normed
            // DIVERGES ⇒ collapse-norm (hc_collapse_norm_k). Both MATCH but output
            // diverged ⇒ downstream (router-weights / hc_expand_add; experts exonerated).
            // downstream-of-normed split: chunk moe_k(+17M)/shared_k(+18M) vs ref +19M/+20M.
            let mbuf = self.dispatcher.kv_buffer_or_alloc(
                l as u32 + 17_000_000,
                k_positions * d_embd * std::mem::size_of::<f32>(),
            );
            let mck = unsafe {
                std::slice::from_raw_parts(mbuf.contents() as *const f32, k_positions * d_embd)
            };
            let chunk_moe = &mck[target_pos * d_embd..(target_pos + 1) * d_embd];
            let sbuf = self.dispatcher.kv_buffer_or_alloc(
                l as u32 + 18_000_000,
                k_positions * d_embd * std::mem::size_of::<f32>(),
            );
            let sck = unsafe {
                std::slice::from_raw_parts(sbuf.contents() as *const f32, k_positions * d_embd)
            };
            let chunk_shared = &sck[target_pos * d_embd..(target_pos + 1) * d_embd];
            let moe_cos = match ref_ffn_moe.get(l).filter(|v| v.len() == d_embd) {
                Some(r) => cos(r, chunk_moe),
                None => f64::NAN,
            };
            let shared_cos = match ref_ffn_shared.get(l).filter(|v| v.len() == d_embd) {
                Some(r) => cos(r, chunk_shared),
                None => f64::NAN,
            };
            let verdict = if ncos.is_nan() {
                "ref MISSING (path not instrumented)"
            } else if aa_cos < 0.99 {
                "after_attn DIVERGES ⇒ residual-fold / its inputs"
            } else if ncos < 0.99 {
                "after_attn OK, normed DIVERGES ⇒ collapse-norm"
            } else if !moe_cos.is_nan() && moe_cos < 0.99 {
                "normed OK ⇒ MoE experts DIVERGE"
            } else if !shared_cos.is_nan() && shared_cos < 0.99 {
                "normed+moe OK ⇒ SHARED chain DIVERGES"
            } else {
                "fold+norm+moe+shared MATCH ⇒ hc_expand_add"
            };
            let mag = |v: &[f32]| -> f64 {
                v.iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt()
            };
            let cmoe_mag = mag(chunk_moe);
            let rmoe_mag = ref_ffn_moe.get(l).map(|v| mag(v)).unwrap_or(0.0);
            eprintln!("  L{l}: aa={:.5} normed={:.5} moe={:.5} shared={:.5} | moe|chunk={:.3} ref={:.3}| (rlen={rlen}) => {verdict}",
                aa_cos, ncos, moe_cos, shared_cos, cmoe_mag, rmoe_mag);
            // Final split: chunk hash sel(+21M)/wt(+22M) row target_pos vs reference sel/wt.
            let csel = read_i32(l as u32 + 21_000_000, k_positions * 6);
            let cwt = read_buf(l as u32 + 22_000_000, k_positions * 6);
            let csel_row: Vec<i32> = csel
                .get(target_pos * 6..target_pos * 6 + k_used)
                .map(|s| s.to_vec())
                .unwrap_or_default();
            let cwt_row: Vec<f32> = cwt
                .get(target_pos * 6..target_pos * 6 + k_used)
                .map(|s| s.to_vec())
                .unwrap_or_default();
            let rsel = ref_sel.get(l).cloned().unwrap_or_default();
            let rwt = ref_wt.get(l).cloned().unwrap_or_default();
            let sel_match = csel_row == rsel;
            let wt_maxdiff = cwt_row
                .iter()
                .zip(&rwt)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("       sel chunk={:?} ref={:?} match={sel_match} | wt chunk={:?} ref={:?} maxdiff={:.4}",
                csel_row, rsel, cwt_row, rwt, wt_maxdiff);
        }
        // ── Full CPU L{n_hash} forward: the first NON-hash layer runs its MoE through
        //    the event-split mm_id GEMM, whose gate/up/swiglu/down/sum6 intermediates are
        //    host-unreadable (5 readback methods return moe=0). Rebuild the ENTIRE L3 FFN
        //    half on CPU (hc_collapse_norm → router → dequant-MoE → shared → hc_expand_add)
        //    from the reliable per-token after_attn capture (+15M[n_hash], cos 1.0 vs
        //    per-token), then compare the CPU L3 OUTPUT to the readable chunk L3 output
        //    (+2M[n_hash+1]) and the per-token L3 output (pt[n_hash+1]). Settles FFN-vs-
        //    attention for the residual L3+ drift and validates the per-token reference.
        //    Cannot split shared-vs-expand: hc_expand_add is linear, so the output gap =
        //    expand(shared_delta + moe_delta) — inseparable from the output alone. ──
        if cpu_layer < n_layers && l3_ref_after_attn.len() == hc_dim {
            use ds4_engine::dispatch::KernelDispatcher as _;
            let li = cpu_layer;
            let layer = &self.composed.layers[li].attn;
            let moe = &self.composed.layers[li].moe;
            let cpu_attn = ds4_engine::attn_dispatch::CpuAttentionDispatcher;
            let cpu = ds4_engine::dispatch::CpuDispatcher;
            let prefix = ds4_engine::attn_dispatch::AttnPrefixOut {
                after_attn_hc: l3_ref_after_attn.clone(),
                hc_split_attn: Vec::new(),
                normed: vec![0.0f32; d_embd],
            };
            // 1. hc_collapse_norm → ffn_normed (CPU); sanity vs the +16M capture.
            let ffn_pre =
                ds4_engine::attn_dispatch::decode_attn_ffn_pre_with(&cpu_attn, layer, &prefix);
            let norm_sanity = if l3_ref_normed.len() == d_embd {
                cos(&ffn_pre.ffn_normed, &l3_ref_normed)
            } else {
                f64::NAN
            };
            // 2. Router (non-hash ⇒ no routing_table): matvec → softplus_sqrt →
            //    router_finalize, identical to decode_layer_with's canonical path.
            let w_router = moe.w_router_as_f32();
            let logits = cpu.matvec_f32(&w_router, &ffn_pre.ffn_normed, moe.n_experts);
            let probs = cpu.softplus_sqrt(&logits);
            let (sel, wt) = cpu.router_finalize(&probs, &moe.router_bias, moe.n_experts_used);
            // 3. Dequant-MoE ground truth on ffn_normed.
            let ew = self.dispatcher.expert_weights();
            let (routed, moe_ok) = match ew.get(li) {
                Some(qew) => (
                    crate::quantized_experts::moe_routed_step_cpu_via_dequant(
                        qew,
                        &ffn_pre.ffn_normed,
                        &sel,
                        &wt,
                        qew.d_ffn as usize,
                    )
                    .unwrap_or_else(|_| vec![0.0f32; d_embd]),
                    ew.get(li).is_some(),
                ),
                None => (vec![0.0f32; d_embd], false),
            };
            // 4. shared expert (q8 chain, matching the GPU's shared_chain_batched
            //    q8 kernel — the lean path stores the shared weights as q8_0, so the
            //    f32 Vecs are empty; consume the q8 bytes via matvec_q8) + hc_expand_add.
            let sd = layer.shared_dim as usize;
            let want_q80 = std::env::var("DS4_Q8_0_ACT").ok().as_deref() == Some("1");
            let g = cpu.matvec_q8(&layer.w_shared_gate_q8, &ffn_pre.ffn_normed, sd);
            let u = cpu.matvec_q8(&layer.w_shared_up_q8, &ffn_pre.ffn_normed, sd);
            let mid: Vec<f32> = g
                .iter()
                .zip(u.iter())
                .map(|(&gi, &ui)| ds4_engine::forward::silu(gi) * ui)
                .collect();
            let mid_in = if want_q80 {
                ds4_engine::forward::q8_0_round_trip(&mid)
            } else {
                mid
            };
            let shared_out = cpu.matvec_q8(&layer.w_shared_down_q8, &mid_in, d_embd);
            let n_hc = layer.params.n_hc as usize;
            let hc_split_post = &ffn_pre.hc_split_ffn[n_hc..2 * n_hc];
            let hc_split_comb = &ffn_pre.hc_split_ffn[2 * n_hc..2 * n_hc + n_hc * n_hc];
            let cpu_out = ds4_engine::attn_dispatch::hc_expand_add_only(
                &layer.params,
                &shared_out,
                &routed,
                &prefix.after_attn_hc,
                hc_split_post,
                hc_split_comb,
            );
            // 5. Compare vs readable chunk L3 output (+2M[n_hash+1]) and per-token pt.
            let l4 = li + 1;
            let obuf = self.dispatcher.kv_buffer_or_alloc(
                l4 as u32 + 2_000_000,
                k_positions * hc_dim * std::mem::size_of::<f32>(),
            );
            let ock = unsafe {
                std::slice::from_raw_parts(obuf.contents() as *const f32, k_positions * hc_dim)
            };
            let chunk_out = &ock[target_pos * hc_dim..(target_pos + 1) * hc_dim];
            // 5b. Is the drift already in the chunk's FFN INPUT (residual fold) or its
            //     collapse-norm — i.e. UPSTREAM of the experts? The three-config bisect
            //     (mm_id vs blit vs faithful) gave byte-identical drift, exonerating the
            //     expert kernels. Compare the chunk's OWN L3 after_attn (+13M) and normed
            //     (+14M) to the per-token reference (+15M/+16M) to localize the K-batched
            //     glue op that seeds it.
            let cbuf13 = self.dispatcher.kv_buffer_or_alloc(
                li as u32 + 13_000_000,
                k_positions * hc_dim * std::mem::size_of::<f32>(),
            );
            let c13 = unsafe {
                std::slice::from_raw_parts(cbuf13.contents() as *const f32, k_positions * hc_dim)
            };
            let chunk_aa = &c13[target_pos * hc_dim..(target_pos + 1) * hc_dim];
            let cbuf14 = self.dispatcher.kv_buffer_or_alloc(
                li as u32 + 14_000_000,
                k_positions * d_embd * std::mem::size_of::<f32>(),
            );
            let c14 = unsafe {
                std::slice::from_raw_parts(cbuf14.contents() as *const f32, k_positions * d_embd)
            };
            let chunk_norm = &c14[target_pos * d_embd..(target_pos + 1) * d_embd];
            let aa_chunk_vs_ref = if l3_ref_after_attn.len() == hc_dim {
                cos(chunk_aa, &l3_ref_after_attn)
            } else {
                f64::NAN
            };
            let norm_chunk_vs_ref = if l3_ref_normed.len() == d_embd {
                cos(chunk_norm, &l3_ref_normed)
            } else {
                f64::NAN
            };
            let pt_out = pt.get(l4).filter(|v| v.len() == hc_dim);
            let cpu_vs_pt = pt_out.map(|p| cos(&cpu_out, p)).unwrap_or(f64::NAN);
            let cpu_vs_chunk = cos(&cpu_out, chunk_out);
            let pt_vs_chunk = pt_out.map(|p| cos(p, chunk_out)).unwrap_or(f64::NAN);
            let mag = |v: &[f32]| -> f64 {
                v.iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt()
            };
            eprintln!("--- Full CPU L{li} forward (first non-hash) ---");
            eprintln!(
                "  moe_ok={moe_ok} norm_sanity(cpu vs +16M)={norm_sanity:.5} |routed|={:.3} sel={:?}",
                mag(&routed),
                sel
            );
            eprintln!("  CPU_L{li}_out vs per-token = {cpu_vs_pt:.5}   (validates CPU==reference)");
            eprintln!(
                "  CPU_L{li}_out vs chunk     = {cpu_vs_chunk:.5}   per-token vs chunk = {pt_vs_chunk:.5}"
            );
            eprintln!(
                "  chunk-vs-ref FFN INPUT: after_attn(+13M)={aa_chunk_vs_ref:.5}  normed(+14M)={norm_chunk_vs_ref:.5}"
            );
            // 5c. Router-weighting: chunk batched router sel(+25M)/wt(+26M) row target_pos
            //     vs the CPU/per-token router (sel/wt). Non-hash mm_id branch capture.
            let csel_raw = read_i32(li as u32 + 25_000_000, k_positions * 6);
            let cwt_raw = read_buf(li as u32 + 26_000_000, k_positions * 6);
            let csel_row: Vec<i32> = csel_raw
                .get(target_pos * 6..target_pos * 6 + moe.n_experts_used)
                .map(|s| s.to_vec())
                .unwrap_or_default();
            let cwt_row: Vec<f32> = cwt_raw
                .get(target_pos * 6..target_pos * 6 + moe.n_experts_used)
                .map(|s| s.to_vec())
                .unwrap_or_default();
            // Branch-independent router PROBS (+27M): the softplus(matvec(w_router,normed))
            // that feeds top-k. Compare chunk probs row vs CPU probs (the true seed test:
            // normed is bit-identical, so any probs drift is the batched router matvec order).
            let cpu_probs = {
                let logits = cpu.matvec_f32(&w_router, &ffn_pre.ffn_normed, moe.n_experts);
                cpu.softplus_sqrt(&logits)
            };
            let cprobs_full = crate::deferred::chunk_l3_probs_take().unwrap_or_default();
            let ne = moe.n_experts;
            let top6 = |row: &[f32]| -> Vec<i32> {
                let mut idx: Vec<usize> = (0..row.len()).collect();
                idx.sort_by(|&a, &b| {
                    row[b]
                        .partial_cmp(&row[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                idx.iter().take(6).map(|&i| i as i32).collect()
            };
            // Row-major [pos*ne+e] vs transposed [e*k+pos]: pick whichever row is non-zero.
            let row_rowmajor: Vec<f32> = cprobs_full
                .get(target_pos * ne..(target_pos + 1) * ne)
                .map(|s| s.to_vec())
                .unwrap_or_default();
            let row_transposed: Vec<f32> = (0..ne)
                .map(|e| {
                    cprobs_full
                        .get(e * k_positions + target_pos)
                        .copied()
                        .unwrap_or(0.0)
                })
                .collect();
            let sum_rm: f64 = row_rowmajor.iter().map(|&x| x as f64).sum();
            let sum_tr: f64 = row_transposed.iter().map(|&x| x as f64).sum();
            let cprobs_row: &[f32] = if sum_rm.abs() > sum_tr.abs() {
                &row_rowmajor
            } else {
                &row_transposed
            };
            let layout = if sum_rm.abs() > sum_tr.abs() {
                "row-major"
            } else {
                "transposed"
            };
            let probs_cos = if cprobs_row.len() == cpu_probs.len() && !cprobs_row.is_empty() {
                cos(cprobs_row, &cpu_probs)
            } else {
                f64::NAN
            };
            let probs_maxdiff = cprobs_row
                .iter()
                .zip(&cpu_probs)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let chunk_top6 = top6(cprobs_row);
            let cpu_top6 = top6(&cpu_probs);
            eprintln!(
                "  ROUTER PROBS layout={layout} (sum_rm={sum_rm:.3} sum_tr={sum_tr:.3}) chunk-vs-cpu cos={probs_cos:.7} maxdiff={probs_maxdiff:.6}"
            );
            eprintln!("  ROUTER top6 chunk={chunk_top6:?}\n            cpu  ={cpu_top6:?}");
            let cpu_sel_i32: Vec<i32> = sel.iter().map(|&s| s as i32).collect();
            let sel_match = csel_row == cpu_sel_i32;
            let wt_maxdiff = cwt_row
                .iter()
                .zip(&wt)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "  ROUTER chunk sel={csel_row:?} wt={cwt_row:?}\n         cpu   sel={cpu_sel_i32:?} wt={wt:?}\n         sel_match={sel_match} wt_maxdiff={wt_maxdiff:.6}"
            );
            let verdict = if aa_chunk_vs_ref.is_finite() && aa_chunk_vs_ref < 0.9999 {
                "chunk L3 after_attn ALREADY drifts ⇒ SEED is the K-batched attn→FFN RESIDUAL FOLD (hc_expand_attn_split_k), UPSTREAM of experts"
            } else if norm_chunk_vs_ref.is_finite() && norm_chunk_vs_ref < 0.9999 {
                "after_attn OK, chunk normed drifts ⇒ SEED is the K-batched hc_collapse_norm_k"
            } else if cpu_vs_chunk > 0.999 {
                "chunk L3 FFN == validated CPU ⇒ NO FFN drift at L3"
            } else {
                "FFN input (after_attn+normed) MATCHES ref but output drifts ⇒ SEED is router-weighting / experts (but mm_id=blit bisect exonerated experts ⇒ ROUTER)"
            };
            eprintln!("  => {verdict}");
        }
        crate::single_buffer_encoder::attn_cap_pos_set(-1); // restore legacy gate
        Ok((n_hash, out))
    }

    /// Fire-rate counter for the decode-phase all-zeros race: run `trials` fresh
    /// prefills (each ending in feed(last), the per-token decode whose logits seed
    /// step 0) and record the step-0 argmax token. Returns (n_allzeros, first_tokens)
    /// where n_allzeros counts trials whose logits collapsed to token 0 (the all-zeros
    /// signature). Honors caller env (DS4_CHAIN, perf knobs); forces only structural
    /// chunk vars. The systematic anchor: CHAIN on vs CHAIN=0 fire-rate.
    /// Returns per trial `(stream, step0_logits_all_zero)`. The bool DISTINGUISHES
    /// the two token-0 failure modes the streams alone can't: a true all-zero-logits
    /// CB FAULT (bool=true) vs genuine BOS-PREDICTION incoherence (argmax=0 on real,
    /// nonzero logits, bool=false). Critical because both yield a [0,0,..] stream.
    pub fn decode_allzeros_rate(
        &self,
        prompt: &[i32],
        trials: u32,
        n_decode: u32,
    ) -> Result<Vec<(Vec<i32>, bool)>> {
        fn argmax(l: &[f32]) -> i32 {
            let mut best = 0i32;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in l.iter().enumerate() {
                if v > bv {
                    bv = v;
                    best = i as i32;
                }
            }
            best
        }
        // Honor a caller-set chunk size (e.g. DS4_PREFILL_CHUNK=128 to keep tiles
        // within raw_cap); default to one whole-prompt chunk.
        if std::env::var("DS4_PREFILL_CHUNK").is_err() {
            if std::env::var("DS4_PREFILL_CHUNK").is_err() {
                std::env::set_var("DS4_PREFILL_CHUNK", "8192");
            }
        }
        std::env::set_var("DS4_CHUNK_MAX_CTX", "0");
        // Diagnostic: OBSERVE all-zeros rather than have the production guard bail.
        std::env::set_var("DS4_NO_ZERO_HIDDEN_GUARD", "1");
        let mut out_all = Vec::with_capacity(trials as usize);
        for _ in 0..trials {
            let mut s = DecodeSession::new(self);
            s.prefill(prompt)?;
            let step0_all_zero = s.logits().iter().all(|&v| v == 0.0); // CB FAULT vs BOS
            let mut out = Vec::with_capacity(n_decode as usize);
            for _ in 0..n_decode {
                let t = argmax(s.logits());
                out.push(t);
                s.step(t)?;
            }
            out_all.push((out, step0_all_zero));
        }
        std::env::remove_var("DS4_PREFILL_CHUNK");
        std::env::remove_var("DS4_CHUNK_MAX_CTX");
        std::env::remove_var("DS4_NO_ZERO_HIDDEN_GUARD");
        Ok(out_all)
    }

    /// DECODE-phase first-divergence: run `prefill + n_decode argmax steps` TWICE
    /// (fresh sessions). The prefill is provably deterministic (see
    /// `chunk_first_divergence`), so both runs reach identical post-prefill state;
    /// any divergence in the two decoded token streams is a DECODE-phase race. Returns
    /// (stream_a, stream_b, first_divergent_step). Honors caller env (chunk perf
    /// knobs, DS4_CHAIN); forces only the structural chunk-prefill vars.
    pub fn chunk_decode_divergence(
        &self,
        prompt: &[i32],
        n_decode: u32,
    ) -> Result<(Vec<i32>, Vec<i32>, Option<usize>)> {
        fn argmax(l: &[f32]) -> i32 {
            let mut best = 0i32;
            let mut bv = f32::NEG_INFINITY;
            for (i, &v) in l.iter().enumerate() {
                if v > bv {
                    bv = v;
                    best = i as i32;
                }
            }
            best
        }
        if std::env::var("DS4_PREFILL_CHUNK").is_err() {
            std::env::set_var("DS4_PREFILL_CHUNK", "8192");
        }
        std::env::set_var("DS4_CHUNK_MAX_CTX", "0");
        // Diagnostic: OBSERVE all-zeros rather than have the production guard bail.
        std::env::set_var("DS4_NO_ZERO_HIDDEN_GUARD", "1");
        let run = |runner: &Self| -> Result<Vec<i32>> {
            let mut s = DecodeSession::new(runner);
            s.prefill(prompt)?;
            let mut out = Vec::with_capacity(n_decode as usize);
            for _ in 0..n_decode {
                let t = argmax(s.logits());
                out.push(t);
                s.step(t)?;
            }
            Ok(out)
        };
        let a = run(self)?;
        let b = run(self)?;
        std::env::remove_var("DS4_PREFILL_CHUNK");
        std::env::remove_var("DS4_CHUNK_MAX_CTX");
        std::env::remove_var("DS4_NO_ZERO_HIDDEN_GUARD");
        let first = a.iter().zip(&b).position(|(x, y)| x != y);
        Ok((a, b, first))
    }

    /// FIRST-DIVERGENCE race localizer: run the SAME chunk prefill TWICE with the
    /// SAME config and report, per layer, the run-to-run divergence of the captured
    /// layer-input residual (HALF_CHECK `prev_hc_k`). For deterministic code every
    /// layer is bit-identical (cos 1.0, maxΔ 0); the FIRST layer with cos<1 / maxΔ>0
    /// is where a data RACE first manifests this run — direct localization, no
    /// trial-and-error knob sweep.
    ///
    /// Honors caller env for `DS4_CHAIN` and the chunk perf knobs, so the cross-layer
    /// chaining race (chaining on) and the finer long-context race (`DS4_CHAIN=0`) can
    /// be isolated. Forces only the structural capture vars. `target_pos` ≤ len-2.
    pub fn chunk_first_divergence(
        &self,
        prompt: &[i32],
        target_pos: usize,
    ) -> Result<Vec<(usize, f64, f32)>> {
        fn cos(a: &[f32], b: &[f32]) -> f64 {
            let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
            for (&x, &y) in a.iter().zip(b) {
                d += x as f64 * y as f64;
                na += (x as f64).powi(2);
                nb += (y as f64).powi(2);
            }
            d / (na.sqrt() * nb.sqrt()).max(1e-30)
        }
        fn maxd(a: &[f32], b: &[f32]) -> f32 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0, f32::max)
        }

        anyhow::ensure!(
            target_pos + 1 < prompt.len(),
            "chunk_first_divergence: target_pos {target_pos} must be ≤ prompt.len()-2 ({})",
            prompt.len().saturating_sub(2)
        );
        let n_layers = self.composed.layers.len();
        let first = &self.composed.layers[0].attn.params;
        let hc_dim = first.n_hc as usize * first.d_embd as usize;

        // Structural capture vars only (force chunk + per-layer HALF_CHECK capture).
        // CHAIN and the perf knobs are left to the caller so each race is isolable.
        if std::env::var("DS4_PREFILL_CHUNK").is_err() {
            std::env::set_var("DS4_PREFILL_CHUNK", "8192");
        }
        std::env::set_var("DS4_CHUNK_HALF_CHECK", "1");
        std::env::set_var("DS4_CHUNK_MAX_CTX", "0");

        let chunk_prompt = &prompt[..=target_pos + 1];
        let k_positions = chunk_prompt.len() - 1;
        // Persistent compressor ring sizes (mirror single_buffer_encoder): the
        // main/index comp rings the GPU-resident compressor WRITES during prefill
        // and the DECODE reads — but the residual does NOT depend on. A race in the
        // ring write leaves prev_hc_k bit-identical (the compute path) yet makes
        // decode nondeterministic. comp_ring_rows = max(raw_cap, 32768/4 + 8).
        let ring_rows = (self.raw_cap as usize).max(32768 / 4 + 8);
        const IDX_HD: usize = ds4_engine::attn_dispatch::DS4_N_INDEXER_HEAD_DIM as usize;
        // capture[0]=prev_hc_k residual, [1]=comp_ring, [2]=index_comp_ring, per layer.
        let read_capture = |runner: &Self| -> Vec<[Vec<f32>; 4]> {
            (0..n_layers)
                .map(|l| {
                    let hd = runner.composed.layers[l].attn.params.head_dim as usize;
                    let resid = {
                        let b = runner.dispatcher.kv_buffer_or_alloc(
                            l as u32 + 2_000_000,
                            k_positions * hc_dim * std::mem::size_of::<f32>(),
                        );
                        unsafe {
                            std::slice::from_raw_parts(
                                b.contents() as *const f32,
                                k_positions * hc_dim,
                            )
                        }
                        .to_vec()
                    };
                    let comp = {
                        let b = runner
                            .dispatcher
                            .comp_ring_or_alloc(l as u32, ring_rows * hd * 4);
                        let n = b.length() as usize / 4;
                        unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n) }
                            .to_vec()
                    };
                    let idx = {
                        let b = runner
                            .dispatcher
                            .index_comp_ring_or_alloc(l as u32, ring_rows * IDX_HD * 4);
                        let n = b.length() as usize / 4;
                        unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n) }
                            .to_vec()
                    };
                    // fp8 KV ring (decode-consumed; NOT covered by the residual capture).
                    let kv = {
                        let row = runner.composed.layers[l].attn.params.n_lora_kv as usize;
                        let b = runner.dispatcher.kv_buffer_or_alloc(
                            l as u32,
                            runner.raw_cap as usize * row * std::mem::size_of::<f32>(),
                        );
                        let n = b.length() as usize / 4;
                        unsafe { std::slice::from_raw_parts(b.contents() as *const f32, n) }
                            .to_vec()
                    };
                    [resid, comp, idx, kv]
                })
                .collect()
        };

        // RUN A → snapshot the per-layer capture to CPU before later runs overwrite it.
        {
            let mut s = DecodeSession::new(self);
            s.prefill(chunk_prompt)?;
        }
        let run_a = read_capture(self);
        // DS4_FD_CHUNK_B=K: run B (and later trials) uses chunk size K while run A
        // keeps the caller's chunk size — a cross-CONFIG diff (e.g. 128 vs 256)
        // that cancels the common chunk-vs-pertoken fp32 drift and shows only the
        // bug introduced by the larger chunk.
        if let Ok(cb) = std::env::var("DS4_FD_CHUNK_B") {
            std::env::set_var("DS4_PREFILL_CHUNK", cb);
        }
        // DS4_FD_TRIALS=N (default 1): run N identical prefills in this same
        // model-load, diff EACH against run A, keep the worst per layer/buffer.
        // Amortizes the ~3-min model load — the race is intermittent (~10-25%),
        // so volume is what buys statistical separation.
        let extra: u32 = std::env::var("DS4_FD_TRIALS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let mut run_b = {
            let mut s = DecodeSession::new(self);
            s.prefill(chunk_prompt)?;
            read_capture(self)
        };
        for t in 1..extra {
            let cur = {
                let mut s = DecodeSession::new(self);
                s.prefill(chunk_prompt)?;
                read_capture(self)
            };
            for l in 0..n_layers {
                for k in 0..4 {
                    if cos(&run_a[l][k], &cur[l][k]) < cos(&run_a[l][k], &run_b[l][k]) {
                        run_b[l][k] = cur[l][k].clone();
                    }
                }
            }
            eprintln!("[firstdiv] trial {}/{} done", t + 1, extra);
        }

        for v in [
            "DS4_PREFILL_CHUNK",
            "DS4_CHUNK_HALF_CHECK",
            "DS4_CHUNK_MAX_CTX",
        ] {
            std::env::remove_var(v);
        }
        // Report the WORST (lowest cos) of {residual, comp_ring, index_ring} per
        // layer, plus a tag of which buffer diverged. Encodes the buffer in maxΔ's
        // companion: returns (layer, min_cos, which) where which: 0=resid 1=comp 2=idx 3=kv.
        Ok((0..n_layers)
            .map(|l| {
                let c = [
                    cos(&run_a[l][0], &run_b[l][0]),
                    cos(&run_a[l][1], &run_b[l][1]),
                    cos(&run_a[l][2], &run_b[l][2]),
                    cos(&run_a[l][3], &run_b[l][3]),
                ];
                // pick the most-divergent buffer (lowest cos that is a real <1 divergence)
                let mut which = 0usize;
                let mut lo = c[0];
                for (i, &ci) in c.iter().enumerate() {
                    if ci < lo {
                        lo = ci;
                        which = i;
                    }
                }
                (l, lo, which as f32)
            })
            .collect())
    }

    /// Run a Rust-side prefill over `prompt_tokens`, returning the
    /// argmax-sampled `n_decode` token stream. Each step feeds the
    /// previously-sampled token back through the embedding table.
    ///
    /// `pos = 0` starts a fresh KV cache.
    pub fn run_argmax(
        &self,
        prompt_tokens: &[i32],
        n_decode: u32,
        eos_token: i32,
    ) -> Result<Vec<i32>> {
        let cfg = DecodeConfig::default();
        let mut state = AttnStepState::new(&self.composed, self.raw_cap);
        let progress = std::env::var("DS4_PROGRESS").ok().is_some_and(|v| v != "0");
        let t_start = std::time::Instant::now();

        // Prefill: drive every prompt token through decode_step_with_attn
        // to populate the KV cache layer-by-layer. The final logits from
        // the last prompt token also seed the first-decode argmax.
        let mut last_logits = Vec::new();
        for (i, &tok) in prompt_tokens.iter().enumerate() {
            let t_tok = std::time::Instant::now();
            let x = self.embed(tok)?;
            // surface input token id to hash-routed MoE selection
            // (`ffn_gate_tid2eid` lookup in layers 0/1/2). Stays as 0 in
            // pipelines that don't carry a routing table.
            ds4_engine::attn_dispatch::CURRENT_TOKEN_HINT.with(|c| c.set(tok));
            last_logits = decode_step_with_attn(
                &self.dispatcher,
                &self.dispatcher,
                x,
                &self.composed,
                &mut state,
                &cfg,
                self.raw_cap,
            )?;
            if progress {
                eprintln!(
                    "[progress] prefill pos={}/{} tok={} step={:.2}s elapsed={:.2}s",
                    i + 1,
                    prompt_tokens.len(),
                    tok,
                    t_tok.elapsed().as_secs_f32(),
                    t_start.elapsed().as_secs_f32(),
                );
            }
        }
        if last_logits.is_empty() {
            bail!("run_argmax: empty prompt — at least one token required");
        }

        // diagnostic: dump n_comp after prefill so we can tell whether
        // the compressor fired during prompt processing. Always-on; cheap.
        {
            let mut counts: Vec<u32> = state.n_comp.clone();
            let max = counts.iter().copied().max().unwrap_or(0);
            let min = counts.iter().copied().min().unwrap_or(0);
            let nz = counts.iter().filter(|&&x| x > 0).count();
            counts.truncate(8);
            eprintln!(
                "[compressor-diag] post-prefill state.pos={} n_comp[0..8]={:?} min={} max={} nz_layers={}/{}",
                state.pos, counts, min, max, nz, state.n_comp.len()
            );
        }

        // Decode: argmax(last_logits) → emit + step.
        let mut out = Vec::with_capacity(n_decode as usize);
        let dump_n: Option<u32> = std::env::var("DS4_DUMP_LOGITS_FIRST_N")
            .ok()
            .and_then(|s| s.parse::<u32>().ok());
        for step in 0..n_decode {
            let t_step = std::time::Instant::now();
            if let Some(i) = last_logits.iter().position(|v| v.is_nan()) {
                bail!("decode step {step}: logit[{i}] is NaN — divergence in MetalDispatcher pipeline");
            }
            if let Some(n) = dump_n {
                if step < n {
                    dump_topk_logits(step, &last_logits, 10);
                }
            }
            let tok = argmax_i32(&last_logits);
            if tok == eos_token {
                break;
            }
            out.push(tok);
            let x = self.embed(tok)?;
            // set token-id hint for hash-routed MoE (layers 0/1/2).
            ds4_engine::attn_dispatch::CURRENT_TOKEN_HINT.with(|c| c.set(tok));
            // dump embed-row RMS at first 4 decode steps; gated.
            if std::env::var("DS4_DUMP_EMBED_RMS").ok().as_deref() == Some("1") && step < 4 {
                let n = x.len() as f64;
                let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let rms = (ss / n).sqrt();
                let amin = x.iter().cloned().fold(f32::INFINITY, f32::min);
                let amax = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                eprintln!(
                    "EMBED_RMS step={} tok={} d={} rms={:.6} min={:.4} max={:.4}",
                    step,
                    tok,
                    x.len(),
                    rms,
                    amin,
                    amax,
                );
            }
            last_logits = decode_step_with_attn(
                &self.dispatcher,
                &self.dispatcher,
                x,
                &self.composed,
                &mut state,
                &cfg,
                self.raw_cap,
            )?;
            if progress {
                eprintln!(
                    "[progress] decode step={}/{} tok={} step={:.2}s elapsed={:.2}s",
                    step + 1,
                    n_decode,
                    tok,
                    t_step.elapsed().as_secs_f32(),
                    t_start.elapsed().as_secs_f32(),
                );
            }
        }
        Ok(out)
    }

    /// Same as [`Self::run_argmax`] but returns `(tokens, prefill_s, decode_s)`
    /// so callers (e.g. M4 perf-gate bench) can compute prefill/decode tok/s
    /// without instrumenting decode_step_with_attn.
    ///
    /// routes through `SingleBufferEncoder::decode_token_batched`
    /// so the perf gate exercises the C.1 + C.3c tail-batched encoder path
    /// (rms_norm + q8_0? + lm_head matvec packed into one MTLCommandBuffer).
    /// Bit-equivalent to `decode_step_with_attn` per smoke; saves
    /// 2 cwr/token on the perf path.
    pub fn run_argmax_timed(
        &self,
        prompt_tokens: &[i32],
        n_decode: u32,
        eos_token: i32,
    ) -> Result<(Vec<i32>, f64, f64)> {
        let mut state = AttnStepState::new(&self.composed, self.raw_cap);
        let encoder =
            crate::single_buffer_encoder::SingleBufferEncoder::new(&self.dispatcher, self.raw_cap);
        let l_split = encoder.cutpoint_for(&self.composed);

        if prompt_tokens.is_empty() {
            bail!("run_argmax_timed: empty prompt — at least one token required");
        }
        // Greedy decode keeps the argmax on GPU (no full-logit readback).
        // DS4_FULL_LOGITS=1 reverts to the full-logit path + CPU argmax (for
        // sampling / logit diagnostics).
        let full_logits = std::env::var("DS4_FULL_LOGITS").ok().as_deref() == Some("1");
        // DS4_FAST_DECODE (default-on, =0 reverts): drive each token through the
        // chained single-cb `encode_first_half` path (the ~22 tok/s sustained
        // chain + GPU-argmax lm-head tail) instead of the slow trait-dispatch
        // reference (`decode_step_with_attn_to_residual`, the old ~2 tok/s
        // cutpoint path). This is the full end-to-end decode counterpart of the
        // encode_first_half_sustained_throughput bench.
        let fast = std::env::var("DS4_FAST_DECODE").ok().as_deref() != Some("0");
        let next_token = |runner: &Self,
                          encoder: &crate::single_buffer_encoder::SingleBufferEncoder,
                          state: &mut AttnStepState,
                          tok: i32|
         -> Result<i32> {
            let x = runner.embed(tok)?;
            ds4_engine::attn_dispatch::CURRENT_TOKEN_HINT.with(|c| c.set(tok));
            match (fast, full_logits) {
                (true, false) => {
                    encoder.decode_token_via_first_half_argmax(&x, &runner.composed, state)
                }
                (true, true) => Ok(argmax_i32(&encoder.decode_token_via_first_half(
                    &x,
                    &runner.composed,
                    state,
                )?)),
                (false, true) => Ok(argmax_i32(&encoder.decode_token_batched(
                    x,
                    &runner.composed,
                    state,
                    l_split,
                )?)),
                (false, false) => encoder.decode_token_argmax(x, &runner.composed, state, l_split),
            }
        };

        let prefill_start = std::time::Instant::now();
        let mut next_tok = 0i32;
        for &tok in prompt_tokens.iter() {
            next_tok = next_token(self, &encoder, &mut state, tok)?;
        }
        let prefill_s = prefill_start.elapsed().as_secs_f64();

        let decode_start = std::time::Instant::now();
        let mut out = Vec::with_capacity(n_decode as usize);
        for _ in 0..n_decode {
            let tok = next_tok;
            if tok == eos_token {
                break;
            }
            out.push(tok);
            next_tok = next_token(self, &encoder, &mut state, tok)?;
        }
        let decode_s = decode_start.elapsed().as_secs_f64();
        ds4_engine::op_timer::report_and_reset();
        Ok((out, prefill_s, decode_s))
    }
}

/// Streaming inference session over a [`DecodeRunner`], using the fast
/// single-cb decode chain (the `DS4_FAST_DECODE` path, full logits). Prefill
/// the prompt once, then drive one token at a time — the caller samples from
/// [`Self::logits`] and feeds the chosen token back via [`Self::step`]. The
/// persistent KV / compressor state lives in `AttnStepState`.
///
/// This mirrors `run_argmax_timed`'s `(fast,full_logits)=(true,true)` path
/// (`SingleBufferEncoder::decode_token_via_first_half`) split into prefill/step
/// so an HTTP server can stream + sample + detokenize between steps.
///
/// NOT `Send`/`Sync` (borrows the Metal dispatcher) — must live on the single
/// Metal worker thread.
pub struct DecodeSession<'r> {
    runner: &'r DecodeRunner,
    encoder: crate::single_buffer_encoder::SingleBufferEncoder<'r>,
    state: AttnStepState,
    last_logits: Vec<f32>,
    /// DSpark target-layer tap armed (see [`Self::arm_dspark_tap`]). Default off.
    dspark_armed: bool,
}

impl<'r> DecodeSession<'r> {
    /// Start a fresh session (empty KV cache, pos=0).
    pub fn new(runner: &'r DecodeRunner) -> Self {
        let encoder = crate::single_buffer_encoder::SingleBufferEncoder::new(
            &runner.dispatcher,
            runner.raw_cap,
        );
        let state = AttnStepState::new(&runner.composed, runner.raw_cap);
        Self {
            runner,
            encoder,
            state,
            last_logits: Vec::new(),
            dspark_armed: false,
        }
    }

    /// Arm the DSpark target-layer tap. After each subsequent `prefill`/`step`,
    /// [`Self::take_main_hidden`] yields the DSpark `main_hidden` `[3*d]` = concat
    /// of the hc-mean-collapsed residuals after layers 40/41/42 of the
    /// just-decoded token. Default-off and additive — the normal decode path is
    /// byte-unchanged until this (or `DS4_DSPARK=1`) arms the tap.
    ///
    /// While armed, `feed` forces the GPU-resident layer chain off for that token
    /// (`DS4_CHAIN=0`) so the per-layer `cur_hc` is CPU-live at the capture site;
    /// chaining is bit-identical, so logits are unchanged.
    pub fn arm_dspark_tap(&mut self) {
        self.dspark_armed = true;
    }

    /// Disarm the DSpark tap.
    pub fn disarm_dspark_tap(&mut self) {
        self.dspark_armed = false;
        crate::single_buffer_encoder::dspark_tap_clear();
    }

    /// Take the DSpark `main_hidden` `[3*d]` captured for the most recent
    /// `prefill`/`step` token (concat of hc-mean-collapsed residuals after layers
    /// 40/41/42). `None` if not armed or the capture was not produced.
    pub fn take_main_hidden(&mut self) -> Option<Vec<f32>> {
        crate::single_buffer_encoder::dspark_tap_take()
    }

    /// Feed one token through the fast chain, caching full vocab logits.
    fn feed(&mut self, tok: i32) -> Result<()> {
        let x = self.runner.embed(tok)?;
        // Hash-routed MoE token hint (layers 0/1/2), as in run_argmax.
        ds4_engine::attn_dispatch::CURRENT_TOKEN_HINT.with(|c| c.set(tok));

        // DSpark target-layer tap (gated): arm the encoder capture for this token
        // and force the chain off so the per-layer `cur_hc` is CPU-live at the
        // start-of-next-layer capture site (chaining keeps it GPU-resident →
        // stale CPU value). Chaining is bit-identical, so logits are unchanged.
        // Re-arm per token (drained by `take_main_hidden`).
        // Value-aware: DS4_DSPARK=0 must DISABLE. Presence-only here disagreed with
        // ds4_server/src/gen.rs (`== Ok("1")`), so DS4_DSPARK=0 ran the plain path in the
        // server while this still forced DS4_CHAIN=0 per token — two readers of one flag
        // with opposite senses.
        let dspark = self.dspark_armed || ds4_engine::env_flags::flag_enabled("DS4_DSPARK", false);
        let chain_restore = if dspark {
            let first = &self.runner.composed.layers[0].attn.params;
            crate::single_buffer_encoder::dspark_tap_set(
                &ds4_engine::dspark::consts::TARGET_LAYER_IDS,
                first.n_hc as usize,
                first.d_embd as usize,
            );
            let prev = std::env::var("DS4_CHAIN").ok();
            std::env::set_var("DS4_CHAIN", "0");
            Some(prev)
        } else {
            None
        };

        let logits_res =
            self.encoder
                .decode_token_via_first_half(&x, &self.runner.composed, &mut self.state);

        if let Some(prev) = chain_restore {
            match prev {
                Some(v) => std::env::set_var("DS4_CHAIN", v),
                None => std::env::remove_var("DS4_CHAIN"),
            }
        }
        self.last_logits = logits_res?;
        // Flush any weight buffers pinned to the residency set during this
        // token's first-touch (batched commit+requestResidency). No-op once the
        // weight caches are warm. Keeps the ~31 GB of projection/q8 weight
        // buffers GPU-resident so they aren't idle-compressed between requests.
        self.runner.dispatcher.commit_residency();
        Ok(())
    }

    /// Prefill the prompt (≥1 token). After this, [`Self::logits`] holds the
    /// distribution for the first generated token.
    pub fn prefill(&mut self, prompt_tokens: &[i32]) -> Result<()> {
        let Some((&last, init)) = prompt_tokens.split_last() else {
            bail!("DecodeSession::prefill: empty prompt — at least one token required");
        };
        // DS4_PREFILL_CHUNK=K (opt-in): batch the `init` prompt tokens through
        // the chunked-prefill driver (K consecutive positions per chunk; the
        // matmuls K-batched, the attention sequential) instead of the per-token
        // first half. Leaves the last token for the normal `feed` (full logits).
        //
        // ★ PREFILL ROUTING (2026-06-10 clean-boot bisect — supersedes the old
        // "chunk is never long-context-faithful, clamp to raw_cap" gate). The
        // single-chunk fast stack reaches ~115 tok/s @3000 (4.5× per-token) and is
        // COHERENT (gamma needle recall validated 1024-3300) once two things hold,
        // both now DEFAULTS: DS4_CHUNK_SWA_KFLASH OFF (its tile-boundary NaN was the
        // entire old incoherence — Phase-B was innocent; commit a2d8c7a6) and the
        // fused HC-collapse UNCAPPED (the K≤128 cap was the 2× perf regression;
        // commit 49dd3105). The old "stochastic word-salad at every length" was the
        // test harnesses force-enabling SWA_KFLASH; production never set it.
        //
        // The fast path is SINGLE-chunk (chunk_start==0; the nosync batched cores
        // require it). Within one chunk the only ctx limit is the compressor ring:
        // comp_ring_rows = DS4_MAX_CTX_ROWS/4 + 8 = 8200 rows ⇒ n_comp ≤ 8200 ⇒
        // ctx ≤ ~32768 (n_comp = ctx / min_ratio = ctx/4). The old n_comp ≤ 1024
        // argsort cap is GONE (commit: encode_indexer_topk_batched delegates to the
        // threshold-select batched kernel above 1024). So AUTO-route prompts with
        // raw_cap < init.len() ≤ SINGLE_CHUNK_CAP through the fast chunk path;
        // per-token otherwise (tiny prompts ≤ raw_cap: trivial + all-raw ==
        // per-token anyway; > cap: would need MULTI-chunk, chunk_start>0, which the
        // nosync cores don't support yet → safe per-token). Overrides:
        // DS4_PREFILL_PERTOKEN=1 forces per-token; DS4_PREFILL_CHUNK=K sets an
        // explicit chunk size and routes through chunk at ANY length (benchmarking).
        // FIDELITY NOTE: PHASE_A_BATCH (the 74→115 lever, folds the hash layers
        // L0-2 into the K-batch) is defaulted ON — needle recall passes with it —
        // but a synthetic-summarization fidelity edge was historically flagged; set
        // DS4_CHUNK_PHASE_A_BATCH=0 to run those layers per-token (~74 tok/s, most
        // faithful) if a content regression appears.
        // Cap = the validated-FAITHFUL boundary, NOT the structural max. The topk
        // path no longer crashes at any n_comp (threshold-select), and the chunk
        // stack is coherent well past 8192, BUT needle recall degrades vs per-token
        // at the longest contexts: measured gamma recall chunk-vs-per-token = both
        // YES at 6144 (n_comp 1536), but at 8192 (n_comp 2048) per-token recalls and
        // chunk does NOT (accumulated K-batch drift). So cap at 6144 (faithful);
        // 6144 < init ≤ ring-max(~32768) stays per-token (slower but faithful) until
        // a long-ctx fidelity fix lands, after which raise toward the ring ceiling.
        // 8192-drift bisect (2026-06-11) CONFIRMED 6144 is the right boundary: at
        // 8192 the chunk path is DETERMINISTICALLY non-recalling (4/4 identical
        // gamma=no), and the per-layer chunk-vs-per-token residual cos declines
        // SMOOTHLY from L1 (0.967) to a worst 0.28 @L21 — distributed K-batch fp32
        // non-associativity, NOT a single localizable op. So this is a real fidelity
        // ceiling, not a bug to fix; keep the cap at the measured-faithful 6144.
        const SINGLE_CHUNK_CAP: usize = 6144;
        // STRUCTURAL ceiling: one chunk emits ~K/MIN_RATIO(=4) compressor rows into a
        // comp_ring fixed at DS4_MAX_CTX_ROWS/4 + 8 = 8200 rows. A single chunk above
        // ~32768 tokens overflows the ring (unguarded OOB store). The cap is a
        // FIDELITY boundary that must also stay ≤ this STRUCTURAL max; assert it so a
        // future bump can't silently exceed the ring.
        const SINGLE_CHUNK_STRUCTURAL_MAX: usize = 32768;
        const _: () = assert!(
            SINGLE_CHUNK_CAP <= SINGLE_CHUNK_STRUCTURAL_MAX,
            "SINGLE_CHUNK_CAP exceeds the comp_ring-supported ctx (~32768) — a single \
             auto-chunk would overflow the 8200-row compressor ring"
        );
        // MULTI-CHUNK auto-route envelope (the design notes): prompts above
        // SINGLE_CHUNK_CAP up to MULTI_CHUNK_CAP prefill via the fast batched multi-chunk
        // path at chunk = MULTI_CHUNK_SIZE — ~225 tok/s (antirez parity, vs ~24 per-token)
        // AND faithful (the K-batch drift is ∝ chunk size; validated faithful at ≤3000 to
        // ~8000). Beyond MULTI_CHUNK_CAP the drift exceeds precise recall, so we keep
        // per-token (faithful, slow). MULTI_CHUNK_SIZE ≤ SINGLE_CHUNK_CAP by construction.
        const MULTI_CHUNK_CAP: usize = 8000;
        const MULTI_CHUNK_SIZE: usize = 3000;
        const _: () = assert!(MULTI_CHUNK_SIZE <= SINGLE_CHUNK_CAP);
        let raw_cap = self.runner.raw_cap as usize;
        let force_pertoken = std::env::var("DS4_PREFILL_PERTOKEN").ok().as_deref() == Some("1");
        let explicit_chunk = std::env::var("DS4_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&k| k >= 1);
        // Auto-enable the fast chunk path for single-chunk prompts above the raw
        // window. An explicit DS4_PREFILL_CHUNK always routes through chunk (honors
        // the caller's size, any length).
        let auto_chunk = !force_pertoken
            && explicit_chunk.is_none()
            && init.len() > raw_cap
            && init.len() <= SINGLE_CHUNK_CAP;
        // Auto multi-chunk for (SINGLE_CHUNK_CAP, MULTI_CHUNK_CAP]. Opt out with an
        // explicit DS4_PREFILL_CHUNK / DS4_PREFILL_PERTOKEN, or DS4_CHUNK_MULTI=0.
        let auto_multichunk = !force_pertoken
            && explicit_chunk.is_none()
            && init.len() > SINGLE_CHUNK_CAP
            && init.len() <= MULTI_CHUNK_CAP
            && std::env::var("DS4_CHUNK_MULTI").as_deref() != Ok("0");
        let use_chunk = !init.is_empty()
            && !force_pertoken
            && (explicit_chunk.is_some() || auto_chunk || auto_multichunk);
        if use_chunk {
            // Default the coherent fast-stack flags (each individually overridable;
            // SWA_KFLASH is intentionally left unset = OFF). These select the batched
            // GPU cores; without them prefill_chunk runs the slow per-position path.
            // DS4_CHUNK_DEFER_RESYNC (Phase 1, the design notes): defers
            // the per-layer compressor CPU-mirror resyncs past the terminal wait,
            // removing the in-layer drains → +5.4% prefill @3000 (110.6→116.6 tok/s,
            // same-GPU A/B) and BYTE-IDENTICAL decode (chunk_defer_resync_identity).
            // DS4_CHUNK_BATCH_ROUTER: collapse the MoE router-logits + shared-swiglu
            // per-token loops into batched dispatches (broadcast mul_mv / grid.x=K) →
            // −~1200 dispatches/layer, +4.5% prefill @3000 (116.3→121.5, same-GPU A/B),
            // BYTE-IDENTICAL decode (chunk_flag_identity @600 & @3000).
            // DS4_CHUNK_HASH_GPU + DS4_CHUNK_POOL_SCRATCH (the design notes,
            // T1-T4): GPU-resident hash-router weights (removes the per-layer probs_k CPU
            // drain on layers 0/1/2 — antirez ds4_metal.m:20xx computes these GPU-resident)
            // + the bounded scratch pool that PINS the merged-cb working set resident
            // (MTLResidencySet, queue-bound) so it can't be evicted under daemon memory
            // pressure. The two are a UNIT: HASH_GPU enlarges the cb (router+MoE merge) and
            // is pressure-safe ONLY with the pinned pool. +3.1% prefill @3000 (250.0→257.7,
            // clean A/B best-of-6), BYTE-IDENTICAL UNDER 73GB PRESSURE (chunk_flag_identity,
            // ce-default, pool correctness-clean → genuine pass, not the pool+PIPELINE false
            // pass). PIPELINE is DELIBERATELY NOT defaulted here: pool reuse relies on
            // sequential layers; commit_pipelined races the reused buffer (WAR corruption).
            for flag in [
                "DS4_CHUNK_BATCHED_IDX",
                "DS4_CHUNK_ATTN_NOSYNC",
                "DS4_CHUNK_FUSED_COMP",
                "DS4_ATTN_OUT_GEMM",
                "DS4_CHUNK_PHASE_A_BATCH",
                "DS4_CHUNK_DEFER_RESYNC",
                "DS4_CHUNK_BATCH_ROUTER",
                "DS4_CHUNK_HASH_GPU",
                "DS4_CHUNK_POOL_SCRATCH",
            ] {
                if std::env::var(flag).is_err() {
                    std::env::set_var(flag, "1");
                }
            }
            // Auto multi-chunk: enable the chunk_start>0 batched cores + tail-seed (else
            // prefill_chunk runs the slow per-position path for chunk 2+). See the
            // MULTI_CHUNK_CAP envelope above.
            if auto_multichunk && std::env::var("DS4_CHUNK_MULTI").is_err() {
                std::env::set_var("DS4_CHUNK_MULTI", "1");
            }
            // K-adaptive bubble recovery: pack 2 layers per cb (commit_every=2) with
            // the redundant crossing event-splits OFF (EVENT_ORDER=0, which alone is
            // byte-identical — the per-layer drain already orders the hazard). This
            // halves the per-layer drain bubbles → ~+2.5% prefill @3000, BYTE-IDENTICAL
            // (chunk_commit_every_identity @3000/256). The per-cb transient footprint
            // scales with layers×K, and commit_every=2 is a DETERMINISTIC per-cb cap:
            // byte-identical up to K≈3000 but ALL-ZEROS at K≥4096 (fails with 128GB
            // free → not memory-pressure, a fixed per-cb resource limit). So enable it
            // only at K ≤ the validated-safe bound; longer prompts keep commit_every=1.
            // Requires DEFER_RESYNC=1: with commit_every>1 the per-layer CPU-mirror
            // resync runs mid-cb and reads an incomplete pool unless deferred to the
            // terminal (ce=2+DEFER=0 diverges; ce=2+DEFER=1 == ce=1, byte-identical).
            // raw_cap DEPENDENCE (2026-07-03): the "@3000" bound above was validated at
            // raw_cap=256. At raw_cap=128 (the app default), commit_every=2 is a
            // DETERMINISTIC all-zeros / BOS-collapse at K as low as ~1855 (single-instance,
            // 128GB free — a per-cb resource cap, not memory pressure). The smaller raw
            // ring at rc=128 tightens the per-cb footprint budget, so ce=2 overflows sooner.
            // Gate ce=2 to its validated rc≥256 regime; rc<256 keeps the always-safe ce=1.
            const SAFE_CE2_CAP: usize = 3000;
            let defer_on = std::env::var("DS4_CHUNK_DEFER_RESYNC").as_deref() == Ok("1");
            // ce=2 gated on rc≥256 (validated regime).
            let ce2_ok = raw_cap >= 256;
            if init.len() <= SAFE_CE2_CAP && defer_on {
                // ⚠ The event-pipeline (DS4_CHUNK_COMMIT_EVENT) is RACY and now OPT-IN
                // (was default-on). It races the compressor-ring scratch — a Metal
                // in-flight-cb footprint ceiling faults a cb to all-zeros → COMP ring
                // zeroed on a random layer → degenerate real text at L=3000. Best-of-N
                // (2026-07-10, real-text needle recall): COMMIT_EVENT=1 × every=2 = 2/2
                // degenerate; COMMIT_EVENT=1 × every=1 = 1/4 faults (racy even alone);
                // both EVENT-off configs clean 8/8+. The DS4_PREFILL_EVENT_AB argmax
                // metric that "validated byte-identical +13.6%" is BLIND to this. NOT
                // cleanly fixable (pooling heads_k → still 4/8, one fault evaded the
                // guard). So: event-pipeline OFF by default; commit_every=2 (coherence-
                // validated) stays the default packing (rc≥256). The two are MUTUALLY
                // EXCLUSIVE — opting into COMMIT_EVENT forces commit_every=1. The
                // ChunkZeroFault guard in prefill_chunk is the safety net. See the
                // ds4-cold-first-prefill-fault memory. (The app forces per-token by
                // default via ds4_app_ffi, so this hardens the opt-in chunk path.)
                let event_on = std::env::var("DS4_CHUNK_COMMIT_EVENT").as_deref() == Ok("1");
                if ce2_ok && !event_on && std::env::var("DS4_CHUNK_COMMIT_EVERY").is_err() {
                    std::env::set_var("DS4_CHUNK_COMMIT_EVERY", "2");
                }
                if std::env::var("DS4_CHUNK_EVENT_ORDER").is_err() {
                    std::env::set_var("DS4_CHUNK_EVENT_ORDER", "0");
                }
                // COMMIT_EVENT is NOT auto-enabled anymore. When explicitly opted in,
                // force commit_every=1 (the pair is strictly worse) and window=1.
                if event_on && std::env::var("DS4_CHUNK_COMMIT_EVERY").is_err() {
                    std::env::set_var("DS4_CHUNK_COMMIT_EVERY", "1");
                }
                if event_on && std::env::var("DS4_CHUNK_EVENT_WINDOW").is_err() {
                    std::env::set_var("DS4_CHUNK_EVENT_WINDOW", "1");
                }
            } else if init.len() > SAFE_CE2_CAP
                && std::env::var("DS4_CHUNK_COMMIT_EVERY").as_deref() == Ok("2")
            {
                // commit_every=2 is a DETERMINISTIC all-zeros at K≥~4096 (a per-cb
                // command-count limit, NOT memory pressure). The set_var above is
                // PROCESS-WIDE and persists across requests, so a prior short
                // (≤SAFE_CE2_CAP-tok) request leaks CE=2 into this process; this
                // long request would then silently produce zero logits → no tokens
                // (HTTP 200, empty body — the "fails on the Nth session" bug, where
                // an earlier short prompt poisons a later long one). Reset to the
                // always-safe commit_every=1 for long prompts. The companion
                // event-pipeline vars (COMMIT_EVENT/EVENT_WINDOW/EVENT_ORDER) are
                // safe at commit_every=1, so only this one needs clearing.
                std::env::set_var("DS4_CHUNK_COMMIT_EVERY", "1");
                eprintln!(
                    "ds4 chunk-prefill: K={} > {SAFE_CE2_CAP} — reset leaked \
                     DS4_CHUNK_COMMIT_EVERY=2 → 1 (commit_every=2 is all-zeros at high K)",
                    init.len(),
                );
            }
            let chunk_size = if auto_multichunk {
                MULTI_CHUNK_SIZE
            } else {
                explicit_chunk.unwrap_or_else(|| init.len().max(1))
            };
            // Warn only when it is ACTUALLY multi-chunk. Multi-chunk happens iff the prompt
            // exceeds the chunk SIZE — not the cap. This used to fire on
            // `init.len() > SINGLE_CHUNK_CAP`, so `DS4_PREFILL_CHUNK=16384` on an 8886-token
            // prompt — a single chunk with chunk_start==0 — was told it was running
            // "multi-chunk (chunk_start>0) ... may be incoherent". A warning that fires on
            // the wrong condition trains operators to ignore the one channel that would
            // report a real incoherence risk.
            if init.len() > chunk_size {
                eprintln!(
                    "ds4: chunk-prefill init len {} > chunk size {chunk_size} — this will run \
                     MULTI-chunk (chunk_start>0), which is unvalidated and may be incoherent. \
                     Set DS4_PREFILL_CHUNK >= {} for a single chunk.",
                    init.len(),
                    init.len(),
                );
            }
            let n_embd = self.runner.composed.layers[0].attn.params.d_embd as usize;
            let mut start = 0usize;
            while start < init.len() {
                let end = (start + chunk_size).min(init.len());
                let kk = end - start;
                let mut embeds = Vec::with_capacity(kk * n_embd);
                for &tok in &init[start..end] {
                    embeds.extend_from_slice(&self.runner.embed(tok)?);
                }
                let token_ids: Vec<i32> = init[start..end].to_vec();
                self.encoder.prefill_chunk(
                    &embeds,
                    &token_ids,
                    &self.runner.composed,
                    &mut self.state,
                    start as u32,
                    kk,
                )?;
                self.runner.dispatcher.commit_residency();
                start = end;
            }
            dump_prefill_state("CHUNK", &self.state);
            self.feed(last)?;
            return Ok(());
        }
        // All but the last prompt token: run the first half (KV/compressor/
        // cur_hc update) WITHOUT the lm-head — only the last token's logits are
        // needed. Cuts the per-token 129k-vocab matmul + full-logit readback
        // across the prompt (the dominant @3000 TTFT overhead). DS4_PREFILL_NO_SKIP=1
        // reverts to the full per-token feed (for the A/B; identical decode state).
        let skip = std::env::var("DS4_PREFILL_NO_SKIP").ok().as_deref() != Some("1");
        for &tok in init {
            if skip {
                let x = self.runner.embed(tok)?;
                ds4_engine::attn_dispatch::CURRENT_TOKEN_HINT.with(|c| c.set(tok));
                self.encoder
                    .prefill_step(&x, &self.runner.composed, &mut self.state)?;
                self.runner.dispatcher.commit_residency();
            } else {
                self.feed(tok)?;
            }
        }
        dump_prefill_state("PERTOK", &self.state);
        // DS4_PT_HEADS_DUMP read-out: write the per-token reference heads (rows
        // 0..init.len(), captured by the resident layer probe) to DS4_PT_HEADS_FILE.
        if let (Ok(l), Ok(f)) = (
            std::env::var("DS4_PT_HEADS_DUMP"),
            std::env::var("DS4_PT_HEADS_FILE"),
        ) {
            if let Ok(l) = l.parse::<usize>() {
                let p = &self.runner.composed.layers[l].attn.params;
                let q_dim = p.n_head as usize * p.head_dim as usize;
                let rows = init.len().min(4096);
                let dbg = self.runner.dispatcher.kv_buffer_or_alloc(
                    l as u32 + 6_000_000,
                    4096 * q_dim * std::mem::size_of::<f32>(),
                );
                let bytes = unsafe {
                    std::slice::from_raw_parts(dbg.contents() as *const u8, rows * q_dim * 4)
                };
                std::fs::write(&f, bytes).expect("write DS4_PT_HEADS_FILE");
                eprintln!("[PT-HEADS] wrote {f} ({rows} pos x {q_dim} f32)");
            }
        }
        // Last token: full logits for the first generated token.
        self.feed(last)?;
        Ok(())
    }

    /// Advance by one already-chosen token (the sampled/emitted token); updates
    /// [`Self::logits`] for the next choice.
    pub fn step(&mut self, token: i32) -> Result<()> {
        self.feed(token)
    }

    /// Full vocab logits from the most recent prefill/step.
    pub fn logits(&self) -> &[f32] {
        &self.last_logits
    }

    /// Current decode position (tokens consumed).
    pub fn pos(&self) -> u32 {
        self.state.pos
    }

    /// Read-only access to the post-prefill attention state — exposed so
    /// integration tests can compare the compressor ring CONTENTS + `n_comp`
    /// (not just the logits) across code paths. See the STAGE 1 fused
    /// chunk-prefill integration test (`comp_prefill_integration.rs`).
    pub fn state(&self) -> &ds4_engine::decode_step::AttnStepState {
        &self.state
    }
}

/// DS4_DUMP_PREFILL_STATE: per-layer post-prefill compressor/KV state — to diff
/// the chunked vs per-token prefill (find the first diverging layer/field).
fn dump_prefill_state(label: &str, state: &ds4_engine::decode_step::AttnStepState) {
    if !ds4_engine::env_flags::flag_enabled("DS4_DUMP_PREFILL_STATE", false) {
        return;
    }
    let n = state.kv_pos.len();
    let hd = 512usize;
    for l in 0..n {
        let nc = state.n_comp[l] as usize;
        if nc == 0 {
            continue;
        }
        let r = &state.comp_kv_ring[l];
        // Head of emit ROW 0 (first/single emit — exact at chunk=4) vs the LAST
        // emit row (the multi-emit rotation product). If row0 matches but the
        // last row drifts → the inter-emit rotation is the bug.
        let row0: Vec<f32> = r.get(0..3).map(|s| s.to_vec()).unwrap_or_default();
        let lastoff = (nc - 1) * hd;
        let rowL: Vec<f32> = r
            .get(lastoff..lastoff + 3)
            .map(|s| s.to_vec())
            .unwrap_or_default();
        eprintln!(
            "[STATE {label}] L{l} n_comp={nc} row0={row0:.6?} row{}={rowL:.6?}",
            nc - 1,
        );
    }
}

fn argmax_i32(logits: &[f32]) -> i32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as i32
}

/// Diagnostic helper for bisecting --correctness divergence. Prints to stdout:
///   - the top-k logits as (idx, value)
///   - statistics: min, max, mean, stddev across the full vocab
///   - the value at the antirez-known argmax index (201 for the m4_short prompt)
/// Enabled by `DS4_DUMP_LOGITS_FIRST_N=N` env var.
fn dump_topk_logits(step: u32, logits: &[f32], k: usize) {
    let antirez_known = 201usize;
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let topk: Vec<(usize, f32)> = idx.iter().take(k).map(|&i| (i, logits[i])).collect();
    let mut lmin = f32::INFINITY;
    let mut lmax = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    for &v in logits {
        if v < lmin {
            lmin = v;
        }
        if v > lmax {
            lmax = v;
        }
        sum += v as f64;
        sum2 += (v as f64) * (v as f64);
    }
    let n = logits.len() as f64;
    let mean = sum / n;
    let var = (sum2 / n) - mean * mean;
    let std = if var > 0.0 { var.sqrt() } else { 0.0 };
    println!("DUMP_LOGITS step={step} top{k}:");
    for (i, v) in &topk {
        println!("  ({i:>6}, {v:>10.4})");
    }
    let rank_201 = idx
        .iter()
        .position(|&i| i == antirez_known)
        .unwrap_or(usize::MAX);
    let val_201 = if antirez_known < logits.len() {
        logits[antirez_known]
    } else {
        f32::NAN
    };
    println!(
        "  antirez_known_idx={antirez_known} value={val_201:.4} rank={rank_201}  vocab_min={lmin:.4} max={lmax:.4} mean={mean:.4} std={std:.4}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_picks_largest() {
        let v = vec![0.1, 0.5, 0.3, 0.9, 0.2];
        assert_eq!(argmax_i32(&v), 3);
    }

    #[test]
    fn argmax_handles_neg_inf_clean() {
        let v = vec![f32::NEG_INFINITY, -1.0, -0.5];
        assert_eq!(argmax_i32(&v), 2);
    }
}
