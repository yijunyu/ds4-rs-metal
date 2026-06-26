//! GLM-5.2 (`glm-dsa`) **GPU-resident** streaming forward — Phase 2c.
//!
//! Phase 1b ([`ds4_engine::glm5_stream`]) proved the real ~202 GB `unsloth/
//! GLM-5.2-GGUF` (UD-IQ1_S, 6 shards) runs end-to-end on **CPU** (mmap SSD
//! stream + on-demand dequant of the UD mix; first-token id 26046 `" thirty"`,
//! byte-identical to llama.cpp build 9430 on the lighthouse-needle prompt).
//! Phase 2a/2b gave every compute op of that forward a Metal kernel validated
//! kernel-by-kernel against `ds4_engine::glm5_ref` (12 green tests in
//! `tests/glm5_metal_parity.rs`).
//!
//! This module is the **integration**: it re-drives the Phase 1b forward but
//! moves the *compute mass* (matvecs, RMS/layer norms, interleaved RoPE, MLA
//! attention, the DSA indexer score + top-k, sigmoid routing, the MoE SwiGLU,
//! the lm_head) onto the Metal GPU via the validated [`crate::MetalDispatcher`]
//! kernels. The **weight stream stays on CPU by design** — the SSD-mmap
//! [`ShardedGguf`] loader + on-demand UD-mix dequant are unchanged; only the
//! f32 arithmetic on the dequantized tiles moves to the GPU.
//!
//! Host-side (CPU) by design — exactly what Phase 2b left there (tiny axis
//! reductions / pure scheduling, not compute):
//!   * the per-(s,t) causal∧top-k **attendance mask** bytes,
//!   * the 256-expert MoE **group-select/normalize** routing bookkeeping
//!     ([`group_expert_select`]),
//!   * the Full/Shared indexer **schedule** (`indexer_types`),
//!   * the dequant/stream **loading**.
//!
//! Every Metal command buffer `wait_until_completed`s inside the dispatcher
//! before its result is read back (each `glm_*` call is a self-contained
//! commit-wait), so no in-flight cb survives a layer boundary — the documented
//! GPU-wedge hazard cannot be hit by this path even under 202 GB pressure: the
//! working set on the GPU at any instant is one matvec/attention's f32 tiles.
//!
//! macOS only. The math is line-for-line the same as `glm5_stream`'s CPU
//! forward (which is itself `glm5_ref`-exact); the ONLY change is *where* the
//! arithmetic runs. So a logit mismatch vs the oracle is a wiring bug (dequant
//! layout, absorbed-K/V feed, mask, MoE group-select), never a kernel bug — the
//! kernels are individually parity-validated.

#![cfg(target_os = "macos")]

// LATENT_DEFAULT_ON (2026-07-16): `DS4_MLA_LATENT` defaults ON. The latent MLA path
// (absorb-into-query) never allocates or binds the ~40 GB k_abs/v_abs KV rings, whose
// per-submit residency validation was the attention command buffer's ~50 ms commit->GPUStart
// (75x/token = 95% of the decode step). MEASURED: 1.6-1.8x decode; a 6-prompt coherence sweep
// showed ZERO degeneration (the explicit-ring path was actually the flakier one on the IQ2_XXS
// model). It is NOT bit-exact vs the explicit-ring path — a mathematically-equivalent but
// fp-different reformulation (~1e-7 argmax-stable, like DS4_MOE_CHAIN) — so opt out with
// DS4_MLA_LATENT=0. All three read sites default identically; zero_guard_coverage enforces the
// `Glm5KvCacheGpu::new` allocator (which shrinks the rings) and its consumers agree, or the
// k_abs/v_abs ring OOB returns. See memory glm52-antirez-ab-baseline for the full attribution.

use anyhow::Result;

use ds4_engine::glm5_ref::{
    group_expert_select, indexer_topk_from_scores, mla_attn_mask, DefaultsGlm5, LayerType,
    RopeConvention,
};
use ds4_engine::glm5_stream::{
    argmax, gguf_name, glm_prof_gpu, glm_prof_on, glm_prof_report, glm_prof_reset,
    n_transformer_layers, Glm5KvCache, LayerKv, ShardedGguf,
};

use crate::MetalDispatcher;

/// GPU-resident counterpart of `glm5_stream::forward_last_logits`. Streams the
/// weights from the mmap (CPU) and dequantizes on demand (CPU), but runs every
/// matmul/attention/indexer/MoE op on the Metal GPU. Returns the logits for the
/// final token position `[vocab]`.
pub fn forward_last_logits_metal(
    tokens: &[usize],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    d: &MetalDispatcher,
    verbose: bool,
) -> Result<Vec<f32>> {
    let seq = tokens.len();
    let hidden = cfg.hidden_size;
    let vocab = cfg.vocab_size;

    // causal mask t<=s (host scheduling — Phase 2b keeps this on CPU)
    let mut causal = vec![false; seq * seq];
    for s in 0..seq {
        for t in 0..=s {
            causal[s * seq + t] = true;
        }
    }

    // embed (gather rows on CPU; pure copy, no compute).
    let embed = g.dequant_name(&gguf_name(0, "embed"))?;
    let mut h = vec![0.0f32; seq * hidden];
    for (s, &tok) in tokens.iter().enumerate() {
        let src = tok * hidden;
        h[s * hidden..s * hidden + hidden].copy_from_slice(&embed[src..src + hidden]);
    }
    drop(embed);

    // skip the trailing MTP/nextn layer (blk.78) exactly like the CPU forward.
    let n_transformer = (0..cfg.num_hidden_layers)
        .take_while(|&l| !g.contains(&format!("blk.{l}.nextn.eh_proj.weight")))
        .count();

    let mut prev_topk: Option<Vec<Vec<usize>>> = None;
    for layer in 0..n_transformer {
        if verbose {
            eprintln!("  [stream-metal] layer {layer}/{n_transformer}");
        }
        // input RMS norm (GPU)
        let w_in = g.dequant_name(&gguf_name(layer, "input_layernorm"))?;
        let xin = gpu_rms_norm_rows(d, &h, seq, hidden, &w_in, cfg.rms_norm_eps)?;
        drop(w_in);

        let (attn_out, topk) = attention_metal(
            d,
            &xin,
            seq,
            cfg,
            g,
            layer,
            cfg.indexer_types[layer],
            prev_topk.as_ref(),
            &causal,
        )?;
        if let Some(tk) = topk {
            prev_topk = Some(tk);
        }
        for i in 0..seq * hidden {
            h[i] += attn_out[i];
        }

        // post-attention RMS norm (GPU)
        let w_pln = g.dequant_name(&gguf_name(layer, "post_attention_layernorm"))?;
        let pln = gpu_rms_norm_rows(d, &h, seq, hidden, &w_pln, cfg.rms_norm_eps)?;
        drop(w_pln);

        let mlp_out = if layer < cfg.first_k_dense_replace {
            let gate = g.dequant_name(&gguf_name(layer, "ffn_gate"))?;
            let up = g.dequant_name(&gguf_name(layer, "ffn_up"))?;
            let down = g.dequant_name(&gguf_name(layer, "ffn_down"))?;
            gpu_swiglu_rows(
                d,
                &pln,
                seq,
                hidden,
                cfg.intermediate_size,
                &gate,
                &up,
                &down,
            )?
        } else {
            moe_metal(d, &pln, seq, cfg, g, layer, None)?
        };
        for i in 0..seq * hidden {
            h[i] += mlp_out[i];
        }
    }

    // final norm + lm_head, only for the last position (GPU).
    let w_fn = g.dequant_name(&gguf_name(0, "final_norm"))?;
    let last = &h[(seq - 1) * hidden..seq * hidden];
    let fnorm = d.glm_rms_norm(last, &w_fn, cfg.rms_norm_eps)?;
    drop(w_fn);
    let lm = g.dequant_name(&gguf_name(0, "lm_head"))?;
    let logits = d.glm_matvec_f32(&lm, &fnorm, vocab)?;
    Ok(logits)
}

// ─────────────────────────── GPU op helpers ────────────────────────────────
//
// The CPU `glm5_ref::{linear,rms_norm,layer_norm,swiglu_mlp}` operate on `rows`
// rows at once; the validated Metal kernels are single-row. These wrappers loop
// rows, so each is a stack of the parity-validated `glm_*` kernels — bit-faithful
// to the multi-row CPU primitive (the CPU primitive is itself just an
// independent per-row computation).

/// `out[r] = W · x[r]` for each of `rows` rows. Matches `glm5_ref::linear`.
fn gpu_linear_rows(
    d: &MetalDispatcher,
    x: &[f32],
    rows: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let row = &x[r * in_dim..r * in_dim + in_dim];
        let o = d.glm_matvec_f32(w, row, out_dim)?;
        out[r * out_dim..(r + 1) * out_dim].copy_from_slice(&o);
    }
    Ok(out)
}

/// Per-row RMS norm. Matches `glm5_ref::rms_norm`.
fn gpu_rms_norm_rows(
    d: &MetalDispatcher,
    x: &[f32],
    rows: usize,
    dim: usize,
    gamma: &[f32],
    eps: f32,
) -> Result<Vec<f32>> {
    // Batched RMS-norm (one dispatch, one threadgroup/row) — bit-identical to the
    // per-row loop, collapsing `rows` commit-waits to 1.
    d.glm_rms_norm_rows(x, gamma, rows, dim, eps)
}

/// Per-row SwiGLU MLP (`down · (silu(gate·x) * (up·x))`) on the GPU. Matches
/// `glm5_ref::swiglu_mlp`. silu*mul is a tiny elementwise op kept on the host
/// (it is not a matmul — no GPU round-trip is worth it, and it is bit-exact).
fn gpu_swiglu_rows(
    d: &MetalDispatcher,
    x: &[f32],
    rows: usize,
    hidden: usize,
    inter: usize,
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
) -> Result<Vec<f32>> {
    let g = gpu_linear_rows(d, x, rows, hidden, gate_w, inter)?;
    let u = gpu_linear_rows(d, x, rows, hidden, up_w, inter)?;
    let mut act = vec![0.0f32; rows * inter];
    for i in 0..rows * inter {
        act[i] = ds4_engine::glm5_ref::silu(g[i]) * u[i];
    }
    gpu_linear_rows(d, &act, rows, inter, down_w, hidden)
}

// ───────── ttype-routed weight ops (decode lever: IQ1_S → GPU inline dequant) ─────────
//
// Single-row matvecs that route by the weight's quant type: IQ1_S decodes inline
// on the GPU (no f32 weight materialized or uploaded — kills the dequant + the
// 200 GB/token f32 upload); other types fall back to CPU dequant + f32 matvec
// (bit-identical to gpu_linear_rows, so the F32 parity oracle is unchanged) until
// their inline kernels land.

fn matvec_w_row(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    name: &str,
    x: &[f32],
    d_out: usize,
) -> Result<Vec<f32>> {
    let (bytes, tt, n_elems) = g.raw_handle(name)?;
    use ds4_engine::gguf::GgmlType;
    match tt {
        // Inline GPU dequant — no f32 materialized/uploaded (P1: kills the f32 cache).
        GgmlType::IQ1_S => d.glm_matvec_iq1_s(bytes, x, d_out),
        GgmlType::Q8_0 => d.glm_matvec_q8_0(bytes, x, d_out),
        GgmlType::Q5_K => d.glm_matvec_q5_k(bytes, x, d_out),
        GgmlType::Q4_K => d.glm_matvec_q4_k(bytes, x, d_out),
        GgmlType::Q6_K => d.glm_matvec_q6_k(bytes, x, d_out),
        // No inline kernel yet (F32 router/indexer-proj, rare dense types)
        // → name-keyed f32 cache (dequant + upload once).
        _ => d.glm_matvec_f32_cached(
            name,
            || ds4_engine::glm5_stream::dequant_blocks(tt, bytes, n_elems),
            x,
            d_out,
        ),
    }
}

fn matvec_expert_row(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    name: &str,
    e: usize,
    n_exp: usize,
    x: &[f32],
    d_out: usize,
) -> Result<Vec<f32>> {
    let (bytes, tt, n_elems) = g.raw_expert(name, e, n_exp)?;
    use ds4_engine::gguf::GgmlType;
    match tt {
        // Inline GPU dequant — no f32 materialized/uploaded. These three cover
        // ~98% of the routed experts (ffn_down=IQ3_XXS, ffn_gate/up=IQ1_S/IQ2_XXS).
        GgmlType::IQ1_S => d.glm_matvec_iq1_s(bytes, x, d_out),
        GgmlType::IQ3_XXS => d.glm_matvec_iq3_xxs(bytes, x, d_out),
        GgmlType::IQ2_XXS => d.glm_matvec_iq2_xxs(bytes, x, d_out),
        // IQ4_XS (the UD-dynamic-quant ffn_down of ~4 layers): inline element-strided
        // matvec, bit-identical to f32-dequant but no ~2ms/expert CPU dequant per step.
        // DS4_IQ4XS_F32=1 forces the old f32-dequant path (A/B validation).
        GgmlType::IQ4_XS if !ds4_engine::env_flags::flag_enabled("DS4_IQ4XS_F32", false) => {
            d.glm_matvec_iq4_xs(bytes, x, d_out)
        }
        // Tail types with no inline kernel yet (Q2_K/Q3_K — ~2 layers): bounded
        // hot-expert LRU keyed by name#e (default off; see ExpertLru).
        _ => {
            let key = format!("{name}#{e}");
            d.glm_matvec_f32_expert_cached(
                &key,
                || ds4_engine::glm5_stream::dequant_blocks(tt, bytes, n_elems),
                x,
                d_out,
            )
        }
    }
}

/// Routed SwiGLU over one row from tensor NAMES — twin of `gpu_swiglu_rows(1)`.
fn swiglu_w_row(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    x: &[f32],
    hidden: usize,
    inter: usize,
    gate: &str,
    up: &str,
    down: &str,
) -> Result<Vec<f32>> {
    let gv = matvec_w_row(d, g, gate, x, inter)?;
    let uv = matvec_w_row(d, g, up, x, inter)?;
    let mut act = vec![0.0f32; inter];
    for i in 0..inter {
        act[i] = ds4_engine::glm5_ref::silu(gv[i]) * uv[i];
    }
    matvec_w_row(d, g, down, &act, hidden)
}

/// Routed expert SwiGLU over one row (expert `e`).
#[allow(clippy::too_many_arguments)]
fn swiglu_expert_row(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    x: &[f32],
    hidden: usize,
    inter: usize,
    gate: &str,
    up: &str,
    down: &str,
    e: usize,
    n_exp: usize,
) -> Result<Vec<f32>> {
    let gv = matvec_expert_row(d, g, gate, e, n_exp, x, inter)?;
    let uv = matvec_expert_row(d, g, up, e, n_exp, x, inter)?;
    let mut act = vec![0.0f32; inter];
    for i in 0..inter {
        act[i] = ds4_engine::glm5_ref::silu(gv[i]) * uv[i];
    }
    matvec_expert_row(d, g, down, e, n_exp, &act, hidden)
}

/// Batched expert matmul (MoE-across-tokens lever): expert `e`'s weight applied to
/// `rows` inputs at once. i-quant → batched inline-dequant matmul (weight read
/// amortized across the rows); bit-identical to `matvec_expert_row` per row. Only
/// the inline i-quant types are batched here — the caller routes non-i-quant experts
/// to the per-row fallback.
fn matmul_expert_rows(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    name: &str,
    e: usize,
    n_exp: usize,
    x: &[f32],
    rows: usize,
    d_in: usize,
    d_out: usize,
) -> Result<Vec<f32>> {
    let (bytes, tt, _n) = g.raw_expert(name, e, n_exp)?;
    use ds4_engine::gguf::GgmlType;
    match tt {
        GgmlType::IQ1_S => d.glm_matmul_iq1_s(bytes, x, rows, d_in, d_out),
        GgmlType::IQ3_XXS => d.glm_matmul_iq3_xxs(bytes, x, rows, d_in, d_out),
        GgmlType::IQ2_XXS => d.glm_matmul_iq2_xxs(bytes, x, rows, d_in, d_out),
        other => {
            anyhow::bail!("matmul_expert_rows: non-inline type {other:?} (use per-row fallback)")
        }
    }
}

/// True iff all three expert tensors are inline i-quant (→ batchable).
fn expert_all_inline(g: &ShardedGguf, layer: usize, e: usize, n_exp: usize) -> bool {
    use ds4_engine::gguf::GgmlType;
    ["moe_gate_exps", "moe_up_exps", "moe_down_exps"]
        .iter()
        .all(|s| {
            g.raw_expert(&gguf_name(layer, s), e, n_exp)
                .map(|(_, tt, _)| {
                    matches!(tt, GgmlType::IQ1_S | GgmlType::IQ2_XXS | GgmlType::IQ3_XXS)
                })
                .unwrap_or(false)
        })
}

/// Batched routed-expert SwiGLU over `n_e` rows (all tokens routed to expert `e`):
/// gate+up matmuls over the stacked rows, host silu*mul, down matmul. Bit-identical
/// to `swiglu_expert_row` per row. Assumes all three tensors are inline i-quant
/// (caller checks via `expert_all_inline`).
#[allow(clippy::too_many_arguments)]
fn swiglu_expert_batched(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    x: &[f32],
    n_e: usize,
    hidden: usize,
    inter: usize,
    layer: usize,
    e: usize,
    n_exp: usize,
) -> Result<Vec<f32>> {
    let gv = matmul_expert_rows(
        d,
        g,
        &gguf_name(layer, "moe_gate_exps"),
        e,
        n_exp,
        x,
        n_e,
        hidden,
        inter,
    )?;
    let uv = matmul_expert_rows(
        d,
        g,
        &gguf_name(layer, "moe_up_exps"),
        e,
        n_exp,
        x,
        n_e,
        hidden,
        inter,
    )?;
    let mut act = vec![0.0f32; n_e * inter];
    for i in 0..n_e * inter {
        act[i] = ds4_engine::glm5_ref::silu(gv[i]) * uv[i];
    }
    matmul_expert_rows(
        d,
        g,
        &gguf_name(layer, "moe_down_exps"),
        e,
        n_exp,
        &act,
        n_e,
        inter,
        hidden,
    )
}

/// Batched full-weight matmul over `rows` inputs (`[rows·d_in]` → `[rows·d_out]`),
/// dispatched by quant type — the batched twin of `matvec_w_row`. Inline types use
/// one batched matmul (weight read amortized across rows, ONE commit-wait); the rare
/// f32 tail falls back to the per-row matvec (bit-identical either way).
fn matmul_w_rows(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    name: &str,
    x: &[f32],
    rows: usize,
    d_in: usize,
    d_out: usize,
) -> Result<Vec<f32>> {
    let (bytes, tt, _n) = g.raw_handle(name)?;
    use ds4_engine::gguf::GgmlType;
    match tt {
        GgmlType::IQ1_S => d.glm_matmul_iq1_s(bytes, x, rows, d_in, d_out),
        GgmlType::IQ2_XXS => d.glm_matmul_iq2_xxs(bytes, x, rows, d_in, d_out),
        GgmlType::IQ3_XXS => d.glm_matmul_iq3_xxs(bytes, x, rows, d_in, d_out),
        GgmlType::Q8_0 => d.glm_matmul_q8_0(bytes, x, rows, d_in, d_out),
        GgmlType::Q5_K => d.glm_matmul_q5_k(bytes, x, rows, d_in, d_out),
        GgmlType::Q4_K => d.glm_matmul_q4_k(bytes, x, rows, d_in, d_out),
        GgmlType::Q6_K => d.glm_matmul_q6_k(bytes, x, rows, d_in, d_out),
        _ => {
            let mut out = vec![0.0f32; rows * d_out];
            for r in 0..rows {
                let o = matvec_w_row(d, g, name, &x[r * d_in..r * d_in + d_in], d_out)?;
                out[r * d_out..(r + 1) * d_out].copy_from_slice(&o);
            }
            Ok(out)
        }
    }
}

/// Batched SwiGLU over `rows` inputs sharing one gate/up/down weight (shared expert
/// or a dense FFN layer). Bit-identical to `swiglu_w_row` per row; replaces the
/// per-row loop's `rows×3` commit-waits with 3.
#[allow(clippy::too_many_arguments)]
fn swiglu_rows_batched(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    x: &[f32],
    rows: usize,
    hidden: usize,
    inter: usize,
    gate: &str,
    up: &str,
    down: &str,
) -> Result<Vec<f32>> {
    let gv = matmul_w_rows(d, g, gate, x, rows, hidden, inter)?;
    let uv = matmul_w_rows(d, g, up, x, rows, hidden, inter)?;
    let mut act = vec![0.0f32; rows * inter];
    for i in 0..rows * inter {
        act[i] = ds4_engine::glm5_ref::silu(gv[i]) * uv[i];
    }
    matmul_w_rows(d, g, down, &act, rows, inter, hidden)
}

/// Scoped routed-expert MoE (commit-wait collapse): fold ALL inline experts'
/// gate+up matmuls into ONE command buffer and all down matmuls into a second —
/// vs ~3 commit-waits per (expert). Non-inline experts fall back to per-row.
/// Byte-identical: same kernels, and out[s] is accumulated in ascending-e order.
#[allow(clippy::too_many_arguments)]
fn moe_routed_scoped(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    layer: usize,
    x: &[f32],
    seq: usize,
    inds_per_tok: &[Vec<usize>],
    scores_per_tok: &[Vec<f32>],
    needed: &std::collections::BTreeSet<usize>,
    hidden: usize,
    inter: usize,
    n_exp: usize,
    out: &mut [f32],
) -> Result<()> {
    use crate::deferred::DeferredBuf;
    let gate_name = gguf_name(layer, "moe_gate_exps");
    let up_name = gguf_name(layer, "moe_up_exps");
    let down_name = gguf_name(layer, "moe_down_exps");

    let experts: Vec<(usize, Vec<usize>)> = needed
        .iter()
        .copied()
        .map(|e| {
            (
                e,
                (0..seq)
                    .filter(|&s| inds_per_tok[s].contains(&e))
                    .collect::<Vec<_>>(),
            )
        })
        .filter(|(_, t)| !t.is_empty())
        .collect();
    let (inline, noninline): (Vec<_>, Vec<_>) = experts
        .into_iter()
        .partition(|(e, _)| expert_all_inline(g, layer, *e, n_exp));

    // (e, toks, ye[n_e*hidden]) for every expert; scattered ascending-e at the end.
    let mut ye_all: Vec<(usize, Vec<usize>, Vec<f32>)> = Vec::new();

    if !inline.is_empty() {
        // Scope A: gate + up for every inline expert → one commit-wait.
        let scope = d.batch_scope();
        let mut keep: Vec<DeferredBuf> = Vec::new();
        let mut gu: Vec<(DeferredBuf, DeferredBuf)> = Vec::new();
        for (e, toks) in &inline {
            let n_e = toks.len();
            let mut x_e = vec![0.0f32; n_e * hidden];
            for (i, &s) in toks.iter().enumerate() {
                x_e[i * hidden..(i + 1) * hidden]
                    .copy_from_slice(&x[s * hidden..s * hidden + hidden]);
            }
            let x_db = scope.upload_f32(&x_e);
            let (gb, gtt, _) = g.raw_expert(&gate_name, *e, n_exp)?;
            let (ub, utt, _) = g.raw_expert(&up_name, *e, n_exp)?;
            let gv =
                scope.encode_glm_matmul_iq(gb, &x_db, n_e, hidden, inter, iq_kind(gtt).unwrap())?;
            let uv =
                scope.encode_glm_matmul_iq(ub, &x_db, n_e, hidden, inter, iq_kind(utt).unwrap())?;
            gu.push((gv, uv));
            keep.push(x_db);
        }
        let mut refs: Vec<&DeferredBuf> = Vec::with_capacity(gu.len() * 2);
        for (gv, uv) in &gu {
            refs.push(gv);
            refs.push(uv);
        }
        let reads = scope.flush_and_read_multi(&refs);
        drop(keep);

        // host silu*mul → act per expert.
        let acts: Vec<Vec<f32>> = (0..inline.len())
            .map(|idx| {
                let gv = &reads[2 * idx];
                let uv = &reads[2 * idx + 1];
                (0..gv.len())
                    .map(|i| ds4_engine::glm5_ref::silu(gv[i]) * uv[i])
                    .collect()
            })
            .collect();

        // Scope B: down for every inline expert → one commit-wait.
        let scope2 = d.batch_scope();
        let mut keep2: Vec<DeferredBuf> = Vec::new();
        let mut dh: Vec<DeferredBuf> = Vec::new();
        for (idx, (e, toks)) in inline.iter().enumerate() {
            let act_db = scope2.upload_f32(&acts[idx]);
            let (db_, dtt, _) = g.raw_expert(&down_name, *e, n_exp)?;
            let ye = scope2.encode_glm_matmul_iq(
                db_,
                &act_db,
                toks.len(),
                inter,
                hidden,
                iq_kind(dtt).unwrap(),
            )?;
            dh.push(ye);
            keep2.push(act_db);
        }
        let refs2: Vec<&DeferredBuf> = dh.iter().collect();
        let reads2 = scope2.flush_and_read_multi(&refs2);
        drop(keep2);
        for (idx, (e, toks)) in inline.into_iter().enumerate() {
            ye_all.push((e, toks, reads2[idx].clone()));
        }
    }

    // Non-inline experts (~1%): per-row swiglu.
    for (e, toks) in noninline {
        let mut ye = vec![0.0f32; toks.len() * hidden];
        for (i, &s) in toks.iter().enumerate() {
            let o = swiglu_expert_row(
                d,
                g,
                &x[s * hidden..s * hidden + hidden],
                hidden,
                inter,
                &gate_name,
                &up_name,
                &down_name,
                e,
                n_exp,
            )?;
            ye[i * hidden..(i + 1) * hidden].copy_from_slice(&o);
        }
        ye_all.push((e, toks, ye));
    }

    // Scatter in ASCENDING-e order (matches the per-expert path's needed-BTreeSet order).
    ye_all.sort_by_key(|(e, _, _)| *e);
    for (e, toks, ye) in &ye_all {
        for (i, &s) in toks.iter().enumerate() {
            let k = inds_per_tok[s].iter().position(|&xx| xx == *e).unwrap();
            let sc = scores_per_tok[s][k];
            for j in 0..hidden {
                out[s * hidden + j] += sc * ye[i * hidden + j];
            }
        }
    }
    Ok(())
}

// ───────────────────────────── attention ───────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn attention_metal(
    d: &MetalDispatcher,
    x: &[f32],
    seq: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    layer_type: LayerType,
    prev_topk: Option<&Vec<Vec<usize>>>,
    causal: &[bool],
) -> Result<(Vec<f32>, Option<Vec<Vec<usize>>>)> {
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_nope = cfg.qk_nope_head_dim;
    let qk_rope = cfg.qk_rope_head_dim;
    let qhd = cfg.q_head_dim();
    let kv_lora = cfg.kv_lora_rank;
    let vhd = cfg.v_head_dim;
    let scale = (qhd as f32).powf(-0.5);
    let theta = cfg.rope_theta;

    // q_a → q_a_norm → q_b   (GPU matvecs + GPU rms norm)
    let w_qa = g.dequant_name(&gguf_name(layer, "q_a_proj"))?;
    let qa = gpu_linear_rows(d, x, seq, hidden, &w_qa, cfg.q_lora_rank)?;
    drop(w_qa);
    let w_qan = g.dequant_name(&gguf_name(layer, "q_a_layernorm"))?;
    let qr = gpu_rms_norm_rows(d, &qa, seq, cfg.q_lora_rank, &w_qan, 1e-6)?;
    drop(w_qan);
    let w_qb = g.dequant_name(&gguf_name(layer, "q_b_proj"))?;
    let q = gpu_linear_rows(d, &qr, seq, cfg.q_lora_rank, &w_qb, nh * qhd)?;
    drop(w_qb);

    // kv_a (compressed kv + k_pe) → kv_a_norm
    let w_kva = g.dequant_name(&gguf_name(layer, "kv_a_proj_with_mqa"))?;
    let ckv = gpu_linear_rows(d, x, seq, hidden, &w_kva, kv_lora + qk_rope)?;
    drop(w_kva);
    let mut comp = vec![0.0f32; seq * kv_lora];
    let mut k_pe = vec![0.0f32; seq * qk_rope];
    for s in 0..seq {
        let row = &ckv[s * (kv_lora + qk_rope)..(s + 1) * (kv_lora + qk_rope)];
        comp[s * kv_lora..s * kv_lora + kv_lora].copy_from_slice(&row[..kv_lora]);
        k_pe[s * qk_rope..s * qk_rope + qk_rope].copy_from_slice(&row[kv_lora..]);
    }
    let w_kvan = g.dequant_name(&gguf_name(layer, "kv_a_layernorm"))?;
    let kv_latent = gpu_rms_norm_rows(d, &comp, seq, kv_lora, &w_kvan, 1e-6)?;
    drop(w_kvan);

    // split q into per-head nope/pe, then interleaved-RoPE the pe parts (GPU).
    // q_nope [seq, nh, qk_nope]; q_pe [seq, nh, qk_rope]; both row-major.
    let mut q_nope = vec![0.0f32; seq * nh * qk_nope];
    let mut q_pe_raw = vec![0.0f32; seq * nh * qk_rope];
    for s in 0..seq {
        for hh in 0..nh {
            let src = (s * nh + hh) * qhd;
            q_nope[(s * nh + hh) * qk_nope..(s * nh + hh) * qk_nope + qk_nope]
                .copy_from_slice(&q[src..src + qk_nope]);
            q_pe_raw[(s * nh + hh) * qk_rope..(s * nh + hh) * qk_rope + qk_rope]
                .copy_from_slice(&q[src + qk_nope..src + qhd]);
        }
    }
    // positions: q_pe row r = (s,hh) is at sequence position s.
    let q_pos: Vec<i32> = (0..seq * nh).map(|r| (r / nh) as i32).collect();
    let q_pe = match cfg.rope_convention {
        RopeConvention::Interleaved => {
            d.glm_rope_interleaved(&q_pe_raw, &q_pos, qk_rope, qk_rope, theta)?
        }
        RopeConvention::Neox => cpu_rope_neox(&q_pe_raw, &q_pos, qk_rope, qk_rope, theta),
    };
    // k_pe row s at position s.
    let k_pos: Vec<i32> = (0..seq).map(|s| s as i32).collect();
    let k_pe = match cfg.rope_convention {
        RopeConvention::Interleaved => {
            d.glm_rope_interleaved(&k_pe, &k_pos, qk_rope, qk_rope, theta)?
        }
        RopeConvention::Neox => cpu_rope_neox(&k_pe, &k_pos, qk_rope, qk_rope, theta),
    };

    // DSA indexer top-k (GPU score + GPU top-k) for Full layers; reuse for Shared.
    let topk_used: Option<Vec<Vec<usize>>> = match layer_type {
        LayerType::Full => indexer_metal(d, x, &qr, seq, cfg, g, layer, causal)?,
        LayerType::Shared => prev_topk.cloned(),
    };

    // attendance mask bytes (host scheduling: causal ∧ top-k).
    let mask = mla_attn_mask(seq, causal, topk_used.as_ref());

    // absorbed K/V via attn_k_b / attn_v_b (GGUF stores these SPLIT). Same layout
    // resolution as the CPU stream: k_b GGUF dims [qk_nope, kv_lora, nh],
    // v_b dims [kv_lora, vhd, nh]; element (a,b,c) at a + b*d0 + c*d0*d1. The
    // contraction over kv_lora is a per-(h,t) matvec → GPU.
    let k_b = g.dequant_name(&gguf_name(layer, "k_b"))?;
    let v_b = g.dequant_name(&gguf_name(layer, "v_b"))?;
    let kb_dims = g.handle(&gguf_name(layer, "k_b")).unwrap().dims.clone();
    let vb_dims = g.handle(&gguf_name(layer, "v_b")).unwrap().dims.clone();
    let k_get = make_indexer3(&kb_dims);
    let v_get = make_indexer3(&vb_dims);

    // Reshape k_b/v_b per head into row-major [d_out, kv_lora] matrices, then run
    // each (h,t) absorbed-K/V as a GPU matvec against kv_latent[t]. k_abs/v_abs
    // come out [nh, seq, *] — exactly the glm_mla_attn input layout.
    let mut k_abs = vec![0.0f32; nh * seq * qk_nope];
    let mut v_abs = vec![0.0f32; nh * seq * vhd];
    for hh in 0..nh {
        // embed_q^T for head hh: [qk_nope, kv_lora] row-major, row d = (over l) k_b(d,l,h).
        let mut eqh_t = vec![0.0f32; qk_nope * kv_lora];
        for dd in 0..qk_nope {
            for l in 0..kv_lora {
                eqh_t[dd * kv_lora + l] = k_b[k_get(dd, l, hh)];
            }
        }
        // unembed for head hh: [vhd, kv_lora] row-major, row d = (over l) v_b(l,d,h).
        let mut uoh = vec![0.0f32; vhd * kv_lora];
        for dd in 0..vhd {
            for l in 0..kv_lora {
                uoh[dd * kv_lora + l] = v_b[v_get(l, dd, hh)];
            }
        }
        for t in 0..seq {
            let kl = &kv_latent[t * kv_lora..t * kv_lora + kv_lora];
            let kd = d.glm_matvec_f32(&eqh_t, kl, qk_nope)?;
            k_abs[(hh * seq + t) * qk_nope..(hh * seq + t) * qk_nope + qk_nope]
                .copy_from_slice(&kd);
            let vd = d.glm_matvec_f32(&uoh, kl, vhd)?;
            v_abs[(hh * seq + t) * vhd..(hh * seq + t) * vhd + vhd].copy_from_slice(&vd);
        }
    }
    drop(k_b);
    drop(v_b);

    // MLA attention softmax (GPU kernel) → out [seq, nh, vhd].
    let out = d.glm_mla_attn(
        &q_nope, &q_pe, &k_abs, &v_abs, &k_pe, &mask, seq, nh, qk_nope, qk_rope, vhd, scale,
    )?;

    // o_proj (GPU matvecs, per row over [nh*vhd] → hidden).
    let w_o = g.dequant_name(&gguf_name(layer, "o_proj"))?;
    let attn_out = gpu_linear_rows(d, &out, seq, nh * vhd, &w_o, hidden)?;
    drop(w_o);

    Ok((attn_out, topk_used))
}

/// GGUF fastest-first 3-D index: element (a,b,c) for dims `[d0,d1,d2]` at
/// `a + b*d0 + c*d0*d1`. Same as `glm5_stream::make_indexer3` (re-implemented
/// here because it is private to that module).
fn make_indexer3(dims: &[u64]) -> impl Fn(usize, usize, usize) -> usize {
    let d0 = dims.first().copied().unwrap_or(1) as usize;
    let d1 = dims.get(1).copied().unwrap_or(1) as usize;
    move |a: usize, b: usize, c: usize| a + b * d0 + c * d0 * d1
}

#[allow(clippy::too_many_arguments)]
fn indexer_metal(
    d: &MetalDispatcher,
    x: &[f32],
    qr: &[f32],
    seq: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    causal: &[bool],
) -> Result<Option<Vec<Vec<usize>>>> {
    if seq <= cfg.index_topk {
        return Ok(None);
    }
    let n_heads = cfg.index_n_heads;
    let hd = cfg.index_head_dim;
    let hidden = cfg.hidden_size;
    let theta = cfg.rope_theta;

    // q_b (per indexer head) — GPU matvec
    let wqb = g.dequant_name(&gguf_name(layer, "indexer_wq_b"))?;
    let q = gpu_linear_rows(d, qr, seq, cfg.q_lora_rank, &wqb, n_heads * hd)?;
    drop(wqb);
    // k — GPU matvec
    let wk = g.dequant_name(&gguf_name(layer, "indexer_wk"))?;
    let k_lin = gpu_linear_rows(d, x, seq, hidden, &wk, hd)?;
    drop(wk);
    // k LayerNorm (weight+bias) — tiny per-row op, kept on host (layer_norm has
    // mean-subtract + variance; not one of the GPU kernels, bit-exact on CPU).
    let knw = g.dequant_name(&gguf_name(layer, "indexer_k_norm_w"))?;
    let knb = g.dequant_name(&gguf_name(layer, "indexer_k_norm_b"))?;
    let mut k = ds4_engine::glm5_ref::layer_norm(&k_lin, seq, hd, &knw, &knb, 1e-5);
    drop(knw);
    drop(knb);

    // weights_proj — GPU matvec, then scale on host (pre-scaled weights).
    let wp = g.dequant_name(&gguf_name(layer, "indexer_weights_proj"))?;
    let mut weights = gpu_linear_rows(d, x, seq, hidden, &wp, n_heads)?;
    drop(wp);
    let wscale = (n_heads as f32).powf(-0.5) * (hd as f32).powf(-0.5);
    for v in weights.iter_mut() {
        *v *= wscale;
    }

    // interleaved RoPE on q (per (s,hh) head) and k (per s) — GPU.
    let rope_dim = cfg.qk_rope_head_dim.min(hd);
    let q_pos: Vec<i32> = (0..seq * n_heads).map(|r| (r / n_heads) as i32).collect();
    let q = match cfg.rope_convention {
        RopeConvention::Interleaved => d.glm_rope_interleaved(&q, &q_pos, hd, rope_dim, theta)?,
        RopeConvention::Neox => cpu_rope_neox(&q, &q_pos, hd, rope_dim, theta),
    };
    let k_pos: Vec<i32> = (0..seq).map(|s| s as i32).collect();
    k = match cfg.rope_convention {
        RopeConvention::Interleaved => d.glm_rope_interleaved(&k, &k_pos, hd, rope_dim, theta)?,
        RopeConvention::Neox => cpu_rope_neox(&k, &k_pos, hd, rope_dim, theta),
    };

    // full-KV indexer score (GPU kernel) → scores[seq,seq]. The indexer's own
    // mask is the plain causal mask (its top-k is what produces the sparse
    // attendance set consumed by the MLA attention below).
    let mut mask = vec![0u8; seq * seq];
    for s in 0..seq {
        for t in 0..seq {
            mask[s * seq + t] = causal[s * seq + t] as u8;
        }
    }
    let scores = d.glm_indexer_score(&q, &k, &weights, &mask, seq, n_heads, hd)?;

    // top-k select (GPU argsort, reused) → Vec<Vec<usize>> per query for the mask.
    let top_k = cfg.index_topk;
    let sel: Vec<i32> = {
        let scope = d.batch_scope();
        let s_db = scope.upload_f32(&scores);
        let chosen = scope.encode_indexer_topk_batched(&s_db, seq, seq, top_k)?;
        scope.flush_and_read_i32(&chosen)
    };
    // Build per-query top-k index lists, dropping any masked (>= visible) picks
    // so the downstream attendance mask only sees real causal positions. The GPU
    // argsort sinks -inf (masked) to the end with lowest-index tie-break, matching
    // the oracle's `indexer_topk_from_scores` SET (validated in B2).
    let mut out: Vec<Vec<usize>> = Vec::with_capacity(seq);
    for s in 0..seq {
        let visible = s + 1;
        let picks: Vec<usize> = sel[s * top_k..(s + 1) * top_k]
            .iter()
            .map(|&i| i as usize)
            .filter(|&i| i < visible)
            .collect();
        out.push(picks);
    }
    // Defensive: if the GPU buffer is degenerate (all zeros / empty), fall back to
    // the oracle top-k from the GPU scores so a residency hiccup can't silently
    // corrupt the mask (cheap: tiny argsort over seq).
    if out.iter().all(|v| v.is_empty()) && seq > 0 {
        return Ok(Some(indexer_topk_from_scores(&scores, seq, top_k)));
    }
    Ok(Some(out))
}

// ──────────────────────────────── MoE ──────────────────────────────────────

/// GPU-RESIDENT indexed MoE for a single decode token. Composes the
/// Two-tier hot set: per-layer set of GPU-resident hot expert ids, loaded once from the
/// offline-profiled hotlist file (DS4_MOE_HOTLIST). Format: "{layer} {id} {id} ..." per
/// line. Empty (all-cold) if unset/missing. Ranked by GLOBAL selection frequency.
fn glm_hotlist() -> &'static std::collections::HashMap<usize, std::collections::HashSet<u16>> {
    use std::collections::{HashMap, HashSet};
    use std::sync::OnceLock;
    static HL: OnceLock<HashMap<usize, HashSet<u16>>> = OnceLock::new();
    HL.get_or_init(|| {
        let mut m = HashMap::new();
        if let Some(path) = std::env::var_os("DS4_MOE_HOTLIST") {
            if let Ok(txt) = std::fs::read_to_string(&path) {
                for line in txt.lines() {
                    let mut it = line.split_whitespace();
                    if let Some(l) = it.next().and_then(|s| s.parse::<usize>().ok()) {
                        m.insert(l, it.filter_map(|s| s.parse::<u16>().ok()).collect());
                    }
                }
                eprintln!("ds4_metal: loaded MoE hotlist for {} layers", m.len());
            } else {
                eprintln!("ds4_metal: DS4_MOE_HOTLIST set but unreadable — all-cold");
            }
        }
        m
    })
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x3ff;
    let f = if exp == 0 {
        (mant as f32) * 2f32.powi(-24)
    } else if exp == 31 {
        if mant == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + mant as f32 / 1024.0) * 2f32.powi(exp as i32 - 15)
    };
    if sign == 1 {
        -f
    } else {
        f
    }
}

/// CPU fused IQ1_S dequant+matvec: out[j] = dot(dequant(row j), x). Row-fused (no f32
/// materialized), single-thread (caller threads across experts). `w` = [d_out, d_in]
/// IQ1_S (50 B / 256 w). This is the cold-expert compute unit — reads the mmap'd IQ1
/// bytes (already page-cached) directly, zero-copy on unified memory (ktransformers idea).
fn cpu_matvec_iq1_s(w: &[u8], x: &[f32], d_out: usize, d_in: usize) -> Vec<f32> {
    let grid = ds4_engine::glm5_stream::iq1s_grid();
    let nb = d_in / 256;
    let row_bytes = nb * 50;
    let mut out = vec![0.0f32; d_out];
    for (j, o) in out.iter_mut().enumerate() {
        let row = &w[j * row_bytes..(j + 1) * row_bytes];
        // 8 independent lanes → the inner 8-wide FMA autovectorizes to NEON.
        let mut lane = [0.0f32; 8];
        for bi in 0..nb {
            let blk = &row[bi * 50..bi * 50 + 50];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..34];
            let qh = &blk[34..50];
            let base_x = bi * 256;
            for ib in 0..8 {
                let qhv = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
                let dl = d * (2 * ((qhv >> 12) & 7) + 1) as f32;
                let delta = if qhv & 0x8000 != 0 { -0.125 } else { 0.125 };
                for l in 0..4 {
                    let gi = qs[4 * ib + l] as usize | ((((qhv >> (3 * l)) & 7) as usize) << 8);
                    let g = grid[gi].to_le_bytes();
                    let xb = &x[base_x + ib * 32 + l * 8..];
                    for j8 in 0..8 {
                        lane[j8] += dl * (g[j8] as i8 as f32 + delta) * xb[j8];
                    }
                }
            }
        }
        *o = lane.iter().sum();
    }
    out
}

/// CPU fused IQ3_XXS dequant+matvec (the down projection). `w` = [d_out, d_in] IQ3_XXS
/// (98 B / 256 w). grid u32 (4 packed i8) + ksigns.
fn cpu_matvec_iq3_xxs(w: &[u8], x: &[f32], d_out: usize, d_in: usize) -> Vec<f32> {
    let grid = ds4_engine::glm5_stream::iq3xxs_grid();
    let ksigns = ds4_engine::glm5_stream::iq_ksigns();
    let nb = d_in / 256;
    let row_bytes = nb * 98;
    let mut out = vec![0.0f32; d_out];
    for (j, o) in out.iter_mut().enumerate() {
        let row = &w[j * row_bytes..(j + 1) * row_bytes];
        let mut lane = [0.0f32; 8];
        for bi in 0..nb {
            let blk = &row[bi * 98..bi * 98 + 98];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let qs = &blk[2..66];
            let sas = &blk[66..98];
            let base_x = bi * 256;
            for ib in 0..8 {
                let aux32 = u32::from_le_bytes([
                    sas[4 * ib],
                    sas[4 * ib + 1],
                    sas[4 * ib + 2],
                    sas[4 * ib + 3],
                ]);
                let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
                for l in 0..4 {
                    let signs = ksigns[((aux32 >> (7 * l)) & 127) as usize];
                    let g1 = grid[qs[8 * ib + 2 * l] as usize].to_le_bytes();
                    let g2 = grid[qs[8 * ib + 2 * l + 1] as usize].to_le_bytes();
                    let xb = &x[base_x + ib * 32 + l * 8..];
                    for j4 in 0..4 {
                        let s = if (signs >> j4) & 1 != 0 { -1.0 } else { 1.0 };
                        lane[j4] += db * g1[j4] as i8 as f32 * s * xb[j4];
                    }
                    for j4 in 0..4 {
                        let s = if (signs >> (j4 + 4)) & 1 != 0 {
                            -1.0
                        } else {
                            1.0
                        };
                        lane[4 + j4] += db * g2[j4] as i8 as f32 * s * xb[4 + j4];
                    }
                }
            }
        }
        *o = lane.iter().sum();
    }
    out
}

/// HYBRID CPU cold-expert MoE (DS4_MOE_CPU): compute the routed experts on the CPU,
/// reading IQ1/IQ3 weights straight from the mmap (zero-copy, unified memory), threaded
/// across the n_sel experts. No GPU feeding at all for routed experts. Returns the
/// summed routed output [hidden] (route weight baked in, ascending-e). ktransformers-style.
fn moe_cpu_experts(
    g: &ShardedGguf,
    layer: usize,
    pairs: &[(usize, f32)],
    x: &[f32],
    hidden: usize,
    inter: usize,
    n_exp: usize,
) -> Result<Vec<f32>> {
    let (gn, un, dn) = (
        gguf_name(layer, "moe_gate_exps"),
        gguf_name(layer, "moe_up_exps"),
        gguf_name(layer, "moe_down_exps"),
    );
    let mut exps: Vec<(f32, &[u8], &[u8], &[u8])> = Vec::with_capacity(pairs.len());
    for &(e, s) in pairs {
        exps.push((
            s,
            g.raw_expert(&gn, e, n_exp)?.0,
            g.raw_expert(&un, e, n_exp)?.0,
            g.raw_expert(&dn, e, n_exp)?.0,
        ));
    }
    // the 16 gate/up matvecs (8 experts × 2, independent) across ALL cores.
    let gu: Vec<Vec<f32>> = std::thread::scope(|sc| {
        let mut hs = Vec::with_capacity(2 * exps.len());
        for &(_, gb, ub, _) in &exps {
            hs.push(sc.spawn(move || cpu_matvec_iq1_s(gb, x, inter, hidden)));
            hs.push(sc.spawn(move || cpu_matvec_iq1_s(ub, x, inter, hidden)));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    // silu·mul then the 8 down matvecs, across cores.
    let downs: Vec<Vec<f32>> = std::thread::scope(|sc| {
        let hs: Vec<_> = exps
            .iter()
            .enumerate()
            .map(|(i, &(s, _, _, db))| {
                let gate = &gu[2 * i];
                let up = &gu[2 * i + 1];
                sc.spawn(move || {
                    let mut act = vec![0.0f32; inter];
                    for k in 0..inter {
                        act[k] = ds4_engine::glm5_ref::silu(gate[k]) * up[k];
                    }
                    let mut down = cpu_matvec_iq3_xxs(db, &act, hidden, inter);
                    for v in &mut down {
                        *v *= s;
                    }
                    down
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = vec![0.0f32; hidden];
    for r in &downs {
        for j in 0..hidden {
            out[j] += r[j];
        }
    }
    Ok(out)
}

/// Two-tier GPU HOT experts: compute a SUBSET (the hot, page-cache-warm experts) on the
/// GPU via the base per-expert NO-COPY matvec (no gather-copy — cached by ptr) + host
/// silu + down. Returns the routed sum over `hot` [hidden] (no shared). Runs on the main
/// thread; the caller overlaps it with the CPU cold-expert thread. `hot` sorted asc-e.
fn moe_gpu_experts_hot(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    layer: usize,
    hot: &[(usize, f32)],
    x: &[f32],
    hidden: usize,
    inter: usize,
    n_exp: usize,
) -> Result<Vec<f32>> {
    use crate::deferred::{DeferredBuf, GlmIqKind};
    if hot.is_empty() {
        return Ok(vec![0.0f32; hidden]);
    }
    let (gn, un, dn) = (
        gguf_name(layer, "moe_gate_exps"),
        gguf_name(layer, "moe_up_exps"),
        gguf_name(layer, "moe_down_exps"),
    );
    struct Exp<'a> {
        gb: &'a [u8],
        gk: GlmIqKind,
        ub: &'a [u8],
        uk: GlmIqKind,
        db: &'a [u8],
        dk: GlmIqKind,
        sc: f32,
    }
    let mut exps: Vec<Exp> = Vec::with_capacity(hot.len());
    for &(e, sc) in hot {
        let (gb, gtt, _) = g.raw_expert(&gn, e, n_exp)?;
        let (ub, utt, _) = g.raw_expert(&un, e, n_exp)?;
        let (db, dtt, _) = g.raw_expert(&dn, e, n_exp)?;
        exps.push(Exp {
            gb,
            gk: iq_kind(gtt).unwrap(),
            ub,
            uk: iq_kind(utt).unwrap(),
            db,
            dk: iq_kind(dtt).unwrap(),
            sc,
        });
    }
    let mut scope = d.batch_scope();
    let x_db = scope.upload_f32(x);
    let mut gu: Vec<(DeferredBuf, DeferredBuf)> = Vec::with_capacity(exps.len());
    for e in &exps {
        let gbuf = scope.encode_glm_matvec_iq(e.gb, &x_db, inter, e.gk)?;
        let ubuf = scope.encode_glm_matvec_iq(e.ub, &x_db, inter, e.uk)?;
        gu.push((gbuf, ubuf));
    }
    let mut refs: Vec<&DeferredBuf> = Vec::with_capacity(2 * exps.len());
    for (gb, ub) in &gu {
        refs.push(gb);
        refs.push(ub);
    }
    let reads = scope.commit_wait_read_multi(&refs);
    let silu = ds4_engine::glm5_ref::silu;
    let mut downs: Vec<DeferredBuf> = Vec::with_capacity(exps.len());
    for (i, e) in exps.iter().enumerate() {
        let (gv, uv) = (&reads[2 * i], &reads[2 * i + 1]);
        let mut act = vec![0.0f32; inter];
        for k in 0..inter {
            act[k] = silu(gv[k]) * uv[k];
        }
        let act_db = scope.upload_f32(&act);
        downs.push(scope.encode_glm_matvec_iq(e.db, &act_db, hidden, e.dk)?);
    }
    let dref: Vec<&DeferredBuf> = downs.iter().collect();
    let dreads = scope.flush_and_read_multi(&dref);
    let mut out = vec![0.0f32; hidden];
    for (i, e) in exps.iter().enumerate() {
        let ye = &dreads[i];
        for j in 0..hidden {
            out[j] += e.sc * ye[j];
        }
    }
    Ok(out)
}

/// Phase A FUSED decode MoE: route → sort ascending-e → gather compact experts →
/// fused pair_swiglu (gate+up+silu+route, IQ1_S/IQ2_XXS per layer) → fused down_sum8
/// (IQ3_XXS) → + shared. Uses antirez-style SIMD kernels (~6-10× each vs naive per-op).
/// Returns None for non-common-quant layers. NOT bit-identical (SIMD reduce + Metal
/// exp) — argmax-stable. First integration: gather-compact per step (async loader = C).
fn moe_decode_fused(
    d: &MetalDispatcher,
    x: &[f32],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    router_pre: Option<&[f32]>,
) -> Result<Option<Vec<f32>>> {
    use ds4_engine::gguf::GgmlType;
    let (hidden, inter, n_exp) = (
        cfg.hidden_size,
        cfg.moe_intermediate_size,
        cfg.n_routed_experts,
    );
    let (_, gtt, _) = g.raw_handle(&gguf_name(layer, "moe_gate_exps"))?;
    let (_, utt, _) = g.raw_handle(&gguf_name(layer, "moe_up_exps"))?;
    let (_, dtt, _) = g.raw_handle(&gguf_name(layer, "moe_down_exps"))?;
    let gu_ok = |t| matches!(t, GgmlType::IQ1_S | GgmlType::IQ2_XXS);
    if !gu_ok(gtt) || gtt != utt || dtt != GgmlType::IQ3_XXS {
        return Ok(None); // non-common-quant layers → fall through
    }
    let n_sel = cfg.num_experts_per_tok;
    let inter_sh = inter * cfg.n_shared_experts;

    // Route → sort ascending-e (weight baked into mid by pair_swiglu).
    let e_bias = g.dequant_name(&gguf_name(layer, "moe_router_bias"))?;
    let gates = match router_pre {
        Some(g0) => g0.to_vec(),
        None => matvec_w_row(d, g, &gguf_name(layer, "moe_router"), x, n_exp)?,
    };
    let (inds_u, sel) = ds4_engine::glm5_ref::group_expert_select(
        &gates,
        &e_bias,
        n_sel,
        cfg.n_group,
        cfg.topk_group,
        cfg.routed_scaling_factor,
        cfg.norm_topk_prob,
    );
    let mut pairs: Vec<(usize, f32)> = inds_u.into_iter().zip(sel).collect();
    pairs.sort_by_key(|&(e, _)| e);
    let sel_asc: Vec<f32> = pairs.iter().map(|&(_, s)| s).collect();

    let (gn, un, dn) = (
        gguf_name(layer, "moe_gate_exps"),
        gguf_name(layer, "moe_up_exps"),
        gguf_name(layer, "moe_down_exps"),
    );

    // each expert stays a SMALL no-copy
    // ptr-cached buffer (like the baseline, no thrash); the kernel reads them via an
    // array of gpuAddresses + use_resource residency. No gather, no big slot buffer.
    let mut out = if ds4_engine::env_flags::flag_enabled("DS4_MOE_TWOTIER", false)
        && gtt == GgmlType::IQ1_S
    {
        // TWO-TIER: hot experts (page-cache-warm, in the offline-profiled hotlist) on the
        // GPU (no-copy per-expert), cold tail on the CPU — run CONCURRENTLY (CPU thread ||
        // GPU main-thread wait), so MoE ≈ max(GPU-hot, CPU-cold). Sum both + shared.
        let empty = std::collections::HashSet::new();
        let hot_set = glm_hotlist().get(&layer).unwrap_or(&empty);
        let (mut hot, mut cold): (Vec<(usize, f32)>, Vec<(usize, f32)>) = (Vec::new(), Vec::new());
        for &(e, s) in &pairs {
            if hot_set.contains(&(e as u16)) {
                hot.push((e, s));
            } else {
                cold.push((e, s));
            }
        }
        let (hot_out, cold_out) = std::thread::scope(|sc| {
            let cold_h = sc.spawn(|| moe_cpu_experts(g, layer, &cold, x, hidden, inter, n_exp));
            let hot_out = moe_gpu_experts_hot(d, g, layer, &hot, x, hidden, inter, n_exp);
            (hot_out, cold_h.join().unwrap())
        });
        let mut o = hot_out?;
        let c = cold_out?;
        for j in 0..hidden {
            o[j] += c[j];
        }
        o
    } else if ds4_engine::env_flags::flag_enabled("DS4_MOE_CPU", false) && gtt == GgmlType::IQ1_S {
        // HYBRID: routed experts computed on the CPU (zero-copy from mmap, threaded);
        // no GPU feeding. Shared expert stays on the GPU (added below).
        moe_cpu_experts(g, layer, &pairs, x, hidden, inter, n_exp)?
    } else if ds4_engine::env_flags::flag_enabled("DS4_MOE_BOUND", false) && gtt == GgmlType::IQ1_S
    {
        // BOUND whole-tensor: bind each WHOLE expert tensor no-copy (set_buffer →
        // Metal-tracked, lazy-faults only accessed experts, no thrash/NaN unlike raw
        // gpuAddress); the fused _buf kernel indexes expert = real_id × stride. Fused
        // fast kernel + no gather + no copy. The one combination not yet tried.
        let gbuf = d.glm_tensor_nocopy_buffer(g.raw_handle(&gn)?.0);
        let ubuf = d.glm_tensor_nocopy_buffer(g.raw_handle(&un)?.0);
        let dbuf = d.glm_tensor_nocopy_buffer(g.raw_handle(&dn)?.0);
        let real_ids: Vec<i32> = pairs.iter().map(|&(e, _)| e as i32).collect();
        let mid = d.glm_pair_swiglu_iq1_s_buf(
            &gbuf, &ubuf, x, &real_ids, &sel_asc, n_sel, hidden, inter,
        )?;
        d.glm_down_sum_iq3_xxs_buf(&dbuf, &mid, &real_ids, n_sel, inter, hidden)?
    } else if ds4_engine::env_flags::flag_enabled("DS4_MOE_ADDR", false) && gtt == GgmlType::IQ1_S {
        // antirez whole-tensor addr: wrap each WHOLE expert tensor no-copy (cached by
        // ptr, stable) → one buffer per role; addr[i] = base + e·expert_stride; lazy
        // use_resource faults only the accessed expert pages. No copy, no thrash, no NaN.
        let (gt, _, _) = g.raw_handle(&gn)?;
        let (ut, _, _) = g.raw_handle(&un)?;
        let (dt, _, _) = g.raw_handle(&dn)?;
        let (g_str, u_str, d_str) = (
            (gt.len() / n_exp) as u64,
            (ut.len() / n_exp) as u64,
            (dt.len() / n_exp) as u64,
        );
        let gbuf = d.glm_tensor_nocopy_buffer(gt);
        let ubuf = d.glm_tensor_nocopy_buffer(ut);
        let dbuf = d.glm_tensor_nocopy_buffer(dt);
        // Residency warmup (DS4_MOE_ADDR_PIN): pin the whole-tensor buffers once so the
        // addr kernel reads hit resident pages (no per-access fault).
        d.glm_warm_addr_tensors(&[&gbuf, &ubuf, &dbuf]);
        let goff: Vec<u64> = pairs.iter().map(|&(e, _)| e as u64 * g_str).collect();
        let uoff: Vec<u64> = pairs.iter().map(|&(e, _)| e as u64 * u_str).collect();
        let doff: Vec<u64> = pairs.iter().map(|&(e, _)| e as u64 * d_str).collect();
        // SCOPE-FUSED: pair_swiglu → resident mid → down_sum in ONE command buffer
        // (no mid host round-trip, 1 commit instead of 2).
        let scope = d.batch_scope();
        let x_db = scope.upload_f32(x);
        let w_db = scope.upload_f32(&sel_asc);
        let mid = scope.encode_glm_pair_swiglu_iq1_s_addr(
            &gbuf, &ubuf, &goff, &uoff, &x_db, &w_db, n_sel, hidden, inter,
        )?;
        let out_db =
            scope.encode_glm_down_sum_iq3_xxs_addr(&dbuf, &doff, &mid, n_sel, inter, hidden)?;
        scope.flush_and_read(&out_db)
    } else if ds4_engine::env_flags::flag_enabled("DS4_MOE_SLOTS", false) && gtt == GgmlType::IQ1_S
    {
        let mut exps: Vec<(u32, &[u8], &[u8], &[u8])> = Vec::with_capacity(n_sel);
        for &(e, _) in &pairs {
            exps.push((
                e as u32,
                g.raw_expert(&gn, e, n_exp)?.0,
                g.raw_expert(&un, e, n_exp)?.0,
                g.raw_expert(&dn, e, n_exp)?.0,
            ));
        }
        let (gbpe, ubpe, dbpe) = (exps[0].1.len(), exps[0].2.len(), exps[0].3.len());
        let cap: usize = std::env::var("DS4_MOE_SLOTS_CAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32);
        let (slots, gbuf, ubuf, dbuf) = d.glm_moe_slots_load(layer, cap, gbpe, ubpe, dbpe, &exps);
        let mid =
            d.glm_pair_swiglu_iq1_s_buf(&gbuf, &ubuf, x, &slots, &sel_asc, n_sel, hidden, inter)?;
        d.glm_down_sum_iq3_xxs_buf(&dbuf, &mid, &slots, n_sel, inter, hidden)?
    } else {
        // Gather-compact (Phase A): copy the selected experts each step.
        let (mut cg, mut cu, mut cd) = (Vec::new(), Vec::new(), Vec::new());
        for &(e, _) in &pairs {
            cg.extend_from_slice(g.raw_expert(&gn, e, n_exp)?.0);
            cu.extend_from_slice(g.raw_expert(&un, e, n_exp)?.0);
            cd.extend_from_slice(g.raw_expert(&dn, e, n_exp)?.0);
        }
        let ids: Vec<i32> = (0..n_sel as i32).collect();
        let mid = match gtt {
            GgmlType::IQ1_S => {
                d.glm_pair_swiglu_iq1_s(&cg, &cu, x, &ids, &sel_asc, n_sel, hidden, inter)?
            }
            _ => d.glm_pair_swiglu_iq2_xxs(&cg, &cu, x, &ids, &sel_asc, n_sel, hidden, inter)?,
        };
        d.glm_down_sum_iq3_xxs(&cd, &mid, &ids, n_sel, inter, hidden)?
    };

    // Shared expert (host swiglu — small, always-used).
    if cfg.n_shared_experts > 0 {
        let sh = swiglu_w_row(
            d,
            g,
            x,
            hidden,
            inter_sh,
            &gguf_name(layer, "moe_gate_shexp"),
            &gguf_name(layer, "moe_up_shexp"),
            &gguf_name(layer, "moe_down_shexp"),
        )?;
        for j in 0..hidden {
            out[j] += sh[j];
        }
    }
    Ok(Some(out))
}

/// primitives: router matvec → GPU group_select → sort ascending-e → indexed gate/up
/// (one dispatch each) → GPU silu·mul → indexed down (per-slot) → GPU scatter → +
/// shared. Returns None (caller uses moe_metal) unless the routed experts are the
/// common indexed types (gate/up IQ1_S/IQ2_XXS, down IQ3_XXS). NOT bit-identical
/// (GPU sigmoid/silu/scatter) — argmax-stable, validated vs moe_metal.
fn moe_decode_indexed(
    d: &MetalDispatcher,
    x: &[f32],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    router_pre: Option<&[f32]>,
) -> Result<Option<Vec<f32>>> {
    use ds4_engine::gguf::GgmlType;
    let (hidden, inter, n_exp) = (
        cfg.hidden_size,
        cfg.moe_intermediate_size,
        cfg.n_routed_experts,
    );
    let (_, gtt, _) = g.raw_handle(&gguf_name(layer, "moe_gate_exps"))?;
    let (_, utt, _) = g.raw_handle(&gguf_name(layer, "moe_up_exps"))?;
    let (_, dtt, _) = g.raw_handle(&gguf_name(layer, "moe_down_exps"))?;
    use crate::deferred::{BatchScope, GlmIqKind};
    let gu_ok = |t| matches!(t, GgmlType::IQ1_S | GgmlType::IQ2_XXS);
    // `down` was pinned to IQ3_XXS because this path was written against OUR UD-IQ1_S file
    // (down = IQ3_XXS x71). antirez's IQ2_XXS file has down = IQ2_XXS x75, so the guard
    // declined on EVERY layer and DS4_MOE_INDEXED silently fell through to the base path --
    // an A/B on his file compared the base path against ITSELF (the tell: `upload` read the
    // same ~14 ms in both arms, when a ~1.1 GB/token gather cannot). Take whatever inline
    // kind `down` actually is; a non-inline tail still declines below.
    let dk = match iq_kind(dtt) {
        Some(k) => k,
        None => return Ok(None), // IQ4_XS/Q2_K/Q3_K down → per-op moe_metal
    };
    if !gu_ok(gtt) || !gu_ok(utt) {
        return Ok(None); // non-inline gate/up → per-op moe_metal
    }
    // Shared expert must be qk-inline (Q5_K/Q6_K) to stay in-scope; else fall back.
    let (sg_b, sgtt, _) = g.raw_handle(&gguf_name(layer, "moe_gate_shexp"))?;
    let (su_b, sutt, _) = g.raw_handle(&gguf_name(layer, "moe_up_shexp"))?;
    let (sd_b, sdtt, _) = g.raw_handle(&gguf_name(layer, "moe_down_shexp"))?;
    if cfg.n_shared_experts > 0
        && !(BatchScope::glm_qk_supported(sgtt)
            && BatchScope::glm_qk_supported(sutt)
            && BatchScope::glm_qk_supported(sdtt))
    {
        return Ok(None);
    }
    let (gk, uk) = (iq_kind(gtt).unwrap(), iq_kind(utt).unwrap());
    let n_sel = cfg.num_experts_per_tok;
    let inter_sh = inter * cfg.n_shared_experts;

    // Route on host (needed to gather the selected experts) → sort ascending-e (matches
    // moe_metal's needed-set accumulation order).
    let e_bias = g.dequant_name(&gguf_name(layer, "moe_router_bias"))?;
    let gates = match router_pre {
        Some(g0) => g0.to_vec(),
        None => matvec_w_row(d, g, &gguf_name(layer, "moe_router"), x, n_exp)?,
    };
    let (inds_u, sel) = ds4_engine::glm5_ref::group_expert_select(
        &gates,
        &e_bias,
        n_sel,
        cfg.n_group,
        cfg.topk_group,
        cfg.routed_scaling_factor,
        cfg.norm_topk_prob,
    );
    let mut pairs: Vec<(usize, f32)> = inds_u.into_iter().zip(sel).collect();
    pairs.sort_by_key(|&(e, _)| e);
    let sel_asc: Vec<f32> = pairs.iter().map(|&(_, s)| s).collect();

    let gate_name = gguf_name(layer, "moe_gate_exps");
    let up_name = gguf_name(layer, "moe_up_exps");
    let down_name = gguf_name(layer, "moe_down_exps");
    let shardbuf = ds4_engine::env_flags::flag_enabled("DS4_MOE_SHARDBUF", false);

    let scope = d.batch_scope();
    let x_db = scope.upload_f32(x);
    let sel_db = scope.upload_f32(&sel_asc);
    let down_out = if shardbuf {
        // PER-TENSOR ≤4GB no-copy views (antirez's bound) + residency set (DS4_PIN_WEIGHTS):
        // index the whole expert TENSOR (0.5-3.7GB, <4GB) by REAL expert ids, no gather/copy.
        // Tests whether bounded-view residency management lazy-faults only touched experts.
        let inds_real: Vec<i32> = pairs.iter().map(|&(e, _)| e as i32).collect();
        let inds_db = scope.upload_i32(&inds_real);
        let (tg, _, _) = g.raw_handle(&gate_name)?;
        let (tu, _, _) = g.raw_handle(&up_name)?;
        let (td, _, _) = g.raw_handle(&down_name)?;
        let gate_out = scope
            .encode_glm_matvec_iq_id(tg, &x_db, &inds_db, n_sel, hidden, inter, 0, gk, 0, true)?;
        let up_out = scope
            .encode_glm_matvec_iq_id(tu, &x_db, &inds_db, n_sel, hidden, inter, 0, uk, 0, true)?;
        let act = scope.encode_glm_silu_mul(&gate_out, &up_out)?;
        scope
            .encode_glm_matvec_iq_id(td, &act, &inds_db, n_sel, inter, hidden, inter, dk, 0, true)?
    } else {
        // GATHER-COMPACT: copy only the n_sel selected experts (~15MB), index positions 0..n_sel.
        let (mut cg, mut cu, mut cd) = (Vec::new(), Vec::new(), Vec::new());
        for &(e, _) in &pairs {
            cg.extend_from_slice(g.raw_expert(&gate_name, e, n_exp)?.0);
            cu.extend_from_slice(g.raw_expert(&up_name, e, n_exp)?.0);
            cd.extend_from_slice(g.raw_expert(&down_name, e, n_exp)?.0);
        }
        let pos: Vec<i32> = (0..n_sel as i32).collect();
        let pos_db = scope.upload_i32(&pos);
        let gate_out = scope
            .encode_glm_matvec_iq_id(&cg, &x_db, &pos_db, n_sel, hidden, inter, 0, gk, 0, false)?;
        let up_out = scope
            .encode_glm_matvec_iq_id(&cu, &x_db, &pos_db, n_sel, hidden, inter, 0, uk, 0, false)?;
        let act = scope.encode_glm_silu_mul(&gate_out, &up_out)?;
        scope.encode_glm_matvec_iq_id(
            &cd, &act, &pos_db, n_sel, inter, hidden, inter, dk, 0, false,
        )?
    };
    let routed = scope.encode_glm_moe_scatter(&down_out, &sel_db, n_sel, hidden)?;
    let out_db = if cfg.n_shared_experts > 0 {
        let sg = scope.encode_glm_matvec_qk(sg_b, &x_db, inter_sh, sgtt)?;
        let su = scope.encode_glm_matvec_qk(su_b, &x_db, inter_sh, sutt)?;
        let sact = scope.encode_glm_silu_mul(&sg, &su)?;
        let sdown = scope.encode_glm_matvec_qk(sd_b, &sact, hidden, sdtt)?;
        scope.encode_glm_vec_add(&routed, &sdown)?
    } else {
        routed
    };
    Ok(Some(scope.flush_and_read(&out_db)))
}

/// Phase 1 slab build (docs/design/GLM_PINNED_SLAB_MOE_PLAN.md §Phase 1 item 1). On the
/// first DS4_MOE_SLAB decode, allocate + fill + pin ONE resident hot slab per role
/// (gate/up/down) for every eligible MoE layer (IQ1_S gate/up + IQ3_XXS down). Hot experts
/// are chosen from the offline hotlist (`DS4_MOE_HOTLIST`); with no hotlist we pin ids
/// `0..hot_cap` (deterministic placeholder — the hotlist is what makes this generalize;
/// see the plan's >15%-miss ABORT gate). Reports total resident bytes and asserts the
/// running total ≤ `DS4_MOE_SLAB_BUDGET_GB` (default 60). On budget overflow or a failed
/// pin it disables the slab (returns `Ok(false)`) so the caller falls back to base.
/// Returns `Ok(true)` when the slab is ready.
fn ensure_hot_slabs(d: &MetalDispatcher, cfg: &DefaultsGlm5, g: &ShardedGguf) -> Result<bool> {
    use ds4_engine::gguf::GgmlType;
    if d.glm_moe_slab_is_built() {
        return Ok(d.glm_moe_slab_is_ok());
    }
    let n_exp = cfg.n_routed_experts;
    let hot_cap: usize = std::env::var("DS4_MOE_SLAB_HOTCAP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let budget_gb: f64 = std::env::var("DS4_MOE_SLAB_BUDGET_GB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60.0);
    let budget_bytes = budget_gb * (1u64 << 30) as f64;
    let nlayers = n_transformer_layers(cfg, g);
    let hotlist = glm_hotlist();
    let mut total: u64 = 0;
    let (mut built_layers, mut hot_experts) = (0usize, 0usize);
    for layer in cfg.first_k_dense_replace..nlayers {
        let gtt = g.raw_handle(&gguf_name(layer, "moe_gate_exps"))?.1;
        let utt = g.raw_handle(&gguf_name(layer, "moe_up_exps"))?.1;
        let dtt = g.raw_handle(&gguf_name(layer, "moe_down_exps"))?.1;
        // Eligible: IQ1_S gate/up + IQ3_XXS down only. TODO(plan): add the IQ2_XXS addr
        // twin (`encode_glm_pair_swiglu_iq2_xxs_addr` does not exist yet) so IQ2_XXS
        // layers can be pinned too; for now they route to the base path.
        if gtt != GgmlType::IQ1_S || utt != GgmlType::IQ1_S || dtt != GgmlType::IQ3_XXS {
            continue;
        }
        // Hot expert ids: from the hotlist (ascending, truncated to hot_cap); else 0..hot_cap.
        let mut ids: Vec<u16> = match hotlist.get(&layer) {
            Some(s) if !s.is_empty() => {
                let mut v: Vec<u16> = s.iter().copied().collect();
                v.sort_unstable();
                v.truncate(hot_cap);
                v
            }
            _ => (0..hot_cap.min(n_exp) as u16).collect(),
        };
        ids.sort_unstable();
        let (gn, un, dn) = (
            gguf_name(layer, "moe_gate_exps"),
            gguf_name(layer, "moe_up_exps"),
            gguf_name(layer, "moe_down_exps"),
        );
        let mut hot: Vec<(u16, &[u8], &[u8], &[u8])> = Vec::with_capacity(ids.len());
        for &e in &ids {
            let gb = g.raw_expert(&gn, e as usize, n_exp)?.0;
            let ub = g.raw_expert(&un, e as usize, n_exp)?.0;
            let db = g.raw_expert(&dn, e as usize, n_exp)?.0;
            hot.push((e, gb, ub, db));
        }
        if hot.is_empty() {
            continue;
        }
        let (gbpe, ubpe, dbpe) = (hot[0].1.len(), hot[0].2.len(), hot[0].3.len());
        match d.glm_moe_hot_slab_build_layer(layer, n_exp, gbpe, ubpe, dbpe, &hot) {
            Ok(bytes) => {
                total += bytes;
                built_layers += 1;
                hot_experts += hot.len();
            }
            Err(e) => {
                eprintln!("ds4_metal: DS4_MOE_SLAB build failed at layer {layer}: {e} — falling back to base");
                d.glm_moe_slab_finish(false);
                return Ok(false);
            }
        }
        if total as f64 > budget_bytes {
            eprintln!(
                "ds4_metal: DS4_MOE_SLAB footprint {:.2} GiB > budget {:.1} GiB at layer {layer} — disabling slab, falling back to base",
                total as f64 / (1u64 << 30) as f64,
                budget_gb
            );
            d.glm_moe_slab_finish(false);
            return Ok(false);
        }
    }
    eprintln!(
        "ds4_metal: DS4_MOE_SLAB pinned {built_layers} layer slabs, {hot_experts} hot experts, {:.2} GiB resident (hot_cap={hot_cap}, budget={budget_gb} GiB)",
        total as f64 / (1u64 << 30) as f64
    );
    d.glm_moe_slab_finish(true);
    Ok(true)
}

/// slab decode MoE (opt-in DS4_MOE_SLAB, SYNCHRONOUS). Hot experts are
/// served from the load-time-pinned resident slab via the addr fused kernels; cold experts
/// fall back to the per-expert no-copy base path. Returns `None` (→ base path) for any
/// non-(IQ1_S gate/up + IQ3_XXS down) layer, or if the slab could not be built/pinned.
///
/// SYNCHRONOUS flow (docs/design/GLM_PINNED_SLAB_MOE_PLAN.md §Phase 1 item 2):
/// host route → sort ascending-e → split selected into HOT (slot≥0) / COLD (slot<0) →
/// HOT: build goff/uoff/doff into the slab + `encode_glm_pair_swiglu_iq1_s_addr` +
/// `encode_glm_down_sum_iq3_xxs_addr` in one scope → COLD: base per-expert no-copy path
/// (`moe_gpu_experts_hot`) → + shared expert (host swiglu, ascending after routed) → sum.
///
/// TODO(plan Phase 1 item 1): cold experts currently recompute every step. Next increment
/// adds the cold-slot LRU tail (reuse `glm_moe_slots_load` over the cold slot range) so
/// cold experts stay resident. TODO(Phase 2): overlap the cold copy with the shared expert
/// (DS4_MOE_SLAB_OVERLAP).
fn moe_decode_pinned_slab(
    d: &MetalDispatcher,
    x: &[f32],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    router_pre: Option<&[f32]>,
) -> Result<Option<Vec<f32>>> {
    use ds4_engine::gguf::GgmlType;
    let (hidden, inter, n_exp) = (
        cfg.hidden_size,
        cfg.moe_intermediate_size,
        cfg.n_routed_experts,
    );
    let gtt = g.raw_handle(&gguf_name(layer, "moe_gate_exps"))?.1;
    let utt = g.raw_handle(&gguf_name(layer, "moe_up_exps"))?.1;
    let dtt = g.raw_handle(&gguf_name(layer, "moe_down_exps"))?.1;
    // IQ2_XXS (+ any other) layers → base path until the IQ2_XXS addr twin lands.
    if gtt != GgmlType::IQ1_S || utt != GgmlType::IQ1_S || dtt != GgmlType::IQ3_XXS {
        return Ok(None);
    }
    if !ensure_hot_slabs(d, cfg, g)? {
        return Ok(None);
    }
    let (gbuf, ubuf, dbuf, slot_of, gbpe, ubpe, dbpe) = match d.glm_moe_hot_slab_layer(layer) {
        Some(s) => s,
        None => return Ok(None), // layer was not slab-eligible during build
    };
    let n_sel = cfg.num_experts_per_tok;
    let inter_sh = inter * cfg.n_shared_experts;

    // Route → sort ascending-e (route weight baked into `mid` by pair_swiglu).
    let e_bias = g.dequant_name(&gguf_name(layer, "moe_router_bias"))?;
    let gates = match router_pre {
        Some(g0) => g0.to_vec(),
        None => matvec_w_row(d, g, &gguf_name(layer, "moe_router"), x, n_exp)?,
    };
    let (inds_u, sel) = group_expert_select(
        &gates,
        &e_bias,
        n_sel,
        cfg.n_group,
        cfg.topk_group,
        cfg.routed_scaling_factor,
        cfg.norm_topk_prob,
    );
    let mut pairs: Vec<(usize, f32)> = inds_u.into_iter().zip(sel).collect();
    pairs.sort_by_key(|&(e, _)| e);

    // Split HOT (resident slab slot) / COLD (miss).
    let (mut goff, mut uoff, mut doff, mut hot_w): (Vec<u64>, Vec<u64>, Vec<u64>, Vec<f32>) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut cold: Vec<(usize, f32)> = Vec::new();
    for &(e, s) in &pairs {
        let slot = slot_of.get(e).copied().unwrap_or(-1);
        if slot >= 0 {
            let sl = slot as u64;
            goff.push(sl * gbpe as u64);
            uoff.push(sl * ubpe as u64);
            doff.push(sl * dbpe as u64);
            hot_w.push(s);
        } else {
            cold.push((e, s));
        }
    }
    d.glm_moe_slab_record(layer, goff.len() as u64, cold.len() as u64);

    let mut out = vec![0.0f32; hidden];

    // HOT: fused addr kernels over the pinned slab (one scope: pair_swiglu → mid → down_sum).
    if !goff.is_empty() {
        let n_hot = goff.len();
        let scope = d.batch_scope();
        let x_db = scope.upload_f32(x);
        let w_db = scope.upload_f32(&hot_w);
        let mid = scope.encode_glm_pair_swiglu_iq1_s_addr(
            &gbuf, &ubuf, &goff, &uoff, &x_db, &w_db, n_hot, hidden, inter,
        )?;
        let out_db =
            scope.encode_glm_down_sum_iq3_xxs_addr(&dbuf, &doff, &mid, n_hot, inter, hidden)?;
        let ho = scope.flush_and_read(&out_db);
        for j in 0..hidden {
            out[j] += ho[j];
        }
    }

    // COLD: existing per-expert no-copy base path (no LRU slot yet — see TODO above).
    if !cold.is_empty() {
        let co = moe_gpu_experts_hot(d, g, layer, &cold, x, hidden, inter, n_exp)?;
        for j in 0..hidden {
            out[j] += co[j];
        }
    }

    // Shared expert (host swiglu — small, always-used; ascending order AFTER routed).
    if cfg.n_shared_experts > 0 {
        let sh = swiglu_w_row(
            d,
            g,
            x,
            hidden,
            inter_sh,
            &gguf_name(layer, "moe_gate_shexp"),
            &gguf_name(layer, "moe_up_shexp"),
            &gguf_name(layer, "moe_down_shexp"),
        )?;
        for j in 0..hidden {
            out[j] += sh[j];
        }
    }

    // Per-layer profile: at the last transformer layer, print the aggregate slab summary.
    if std::env::var_os("DS4_MOE_SLAB_PROF").is_some() && layer + 1 == n_transformer_layers(cfg, g)
    {
        let (hits, misses, bytes) = d.glm_moe_slab_stats();
        let tot = (hits + misses).max(1);
        eprintln!(
            "ds4_metal: DS4_MOE_SLAB_PROF hot={hits} cold={misses} miss_rate={:.1}% resident={:.2} GiB",
            100.0 * misses as f64 / tot as f64,
            bytes as f64 / (1u64 << 30) as f64
        );
    }

    Ok(Some(out))
}

#[allow(clippy::too_many_arguments)]
fn moe_metal(
    d: &MetalDispatcher,
    x: &[f32],
    seq: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    router_pre: Option<&[f32]>,
) -> Result<Vec<f32>> {
    let hidden = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let n_exp = cfg.n_routed_experts;

    // Phase 1 pinned hot-expert slab (opt-in DS4_MOE_SLAB, SYNCHRONOUS): hot experts served
    // from a load-time-pinned resident slab via the addr fused kernels; cold experts fall
    // back to the per-expert no-copy base path. Common-quant (IQ1_S gate/up + IQ3_XXS down)
    // single-token layers; else falls through. See docs/design/GLM_PINNED_SLAB_MOE_PLAN.md.
    if seq == 1 && ds4_engine::env_flags::flag_enabled("DS4_MOE_SLAB", false) {
        if let Some(out) = moe_decode_pinned_slab(d, x, cfg, g, layer, router_pre)? {
            return Ok(out);
        }
    }

    // Phase A FUSED MoE (opt-in DS4_MOE_FAST): efficient antirez-style fused kernels
    // (pair_swiglu gate/up + down_sum8) over gathered compact experts — the ~6-10×
    // per-kernel path. Single-token common-quant layers; else falls through.
    if seq == 1 && ds4_engine::env_flags::flag_enabled("DS4_MOE_FAST", false) {
        if let Some(out) = moe_decode_fused(d, x, cfg, g, layer, router_pre)? {
            return Ok(out);
        }
    }

    // resident indexed MoE (opt-in DS4_MOE_INDEXED): single-token,
    // common-type layers. Falls through to the per-op path otherwise.
    if seq == 1 && ds4_engine::env_flags::flag_enabled("DS4_MOE_INDEXED", false) {
        if let Some(out) = moe_decode_indexed(d, x, cfg, g, layer, router_pre)? {
            return Ok(out);
        }
    }

    // router bias is a small host vector for group-select; router weight is a
    // CONSTANT projection → matvec_w_row (f32 weight cache, dequant+upload once).
    let e_bias = g.dequant_name(&gguf_name(layer, "moe_router_bias"))?;
    let router_name = gguf_name(layer, "moe_router");

    // route every token (gate logits via GPU matvec; sigmoid + group-select on
    // host — the 256-expert bookkeeping Phase 2b keeps on CPU).
    let mut inds_per_tok = Vec::with_capacity(seq);
    let mut scores_per_tok = Vec::with_capacity(seq);
    let mut needed: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    for s in 0..seq {
        let xs = &x[s * hidden..s * hidden + hidden];
        // gate logits[e] = gate_w[e]·xs. Single-token decode reuses the router logits
        // computed in the attention scope (folded, no separate commit); else matvec.
        let gates = match router_pre {
            Some(pre) if seq == 1 => pre.to_vec(),
            _ => matvec_w_row(d, g, &router_name, xs, n_exp)?,
        };
        let (inds, scores) = group_expert_select(
            &gates,
            &e_bias,
            cfg.num_experts_per_tok,
            cfg.n_group,
            cfg.topk_group,
            cfg.routed_scaling_factor,
            cfg.norm_topk_prob,
        );
        for &e in &inds {
            needed.insert(e);
        }
        if seq == 1 && std::env::var_os("DS4_LOG_ROUTING").is_some() {
            let mut ids: Vec<usize> = inds.clone();
            ids.sort_unstable();
            let s: String = ids
                .iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join(",");
            eprintln!("ROUTING L{layer} {s}");
        }
        inds_per_tok.push(inds);
        scores_per_tok.push(scores);
    }
    drop(e_bias);

    // DECODE FAST PATH: one token whose selected + shared experts are all inline
    // i-quants (IQ1_S/IQ2_XXS/IQ3_XXS) → batch every gate+up matvec into ONE
    // command buffer, then every down into one, collapsing ~24+3 commit-waits/layer
    // to 2. Byte-identical (same kernels + ascending-e accumulation); falls back to
    // the per-op path for any non-inline expert (the ~7-tensor tail).
    if seq == 1 {
        if let Some(out) = try_moe_decode_batched(
            d,
            x,
            cfg,
            g,
            layer,
            &inds_per_tok[0],
            &scores_per_tok[0],
            false,
        )? {
            return Ok(out.into_host());
        }
    }

    let mut out = vec![0.0f32; seq * hidden];
    // MoE-across-tokens: for each needed expert (ascending), gather the tokens that
    // routed to it (ascending s) and run its SwiGLU over ALL of them in ONE batched
    // pass (weight read amortized across the rows) — falling back to per-row for the
    // ~1% non-inline experts. Byte-identical to the per-(expert,token) path: same
    // kernels, and out[s] still accumulates experts in ascending-e order.
    let grouped = std::env::var("DS4_MOE_GROUPED")
        .map(|v| v != "0")
        .unwrap_or(true);
    let scoped = grouped
        && seq > 1
        && std::env::var("DS4_MOE_SCOPED")
            .map(|v| v != "0")
            .unwrap_or(true);
    if scoped {
        moe_routed_scoped(
            d,
            g,
            layer,
            x,
            seq,
            &inds_per_tok,
            &scores_per_tok,
            &needed,
            hidden,
            inter,
            n_exp,
            &mut out,
        )?;
    } else {
        for &e in &needed {
            let toks: Vec<usize> = (0..seq).filter(|&s| inds_per_tok[s].contains(&e)).collect();
            if toks.is_empty() {
                continue;
            }
            let ye = if grouped && expert_all_inline(g, layer, e, n_exp) {
                let mut x_e = vec![0.0f32; toks.len() * hidden];
                for (i, &s) in toks.iter().enumerate() {
                    x_e[i * hidden..(i + 1) * hidden]
                        .copy_from_slice(&x[s * hidden..s * hidden + hidden]);
                }
                swiglu_expert_batched(d, g, &x_e, toks.len(), hidden, inter, layer, e, n_exp)?
            } else {
                let mut y = vec![0.0f32; toks.len() * hidden];
                for (i, &s) in toks.iter().enumerate() {
                    let o = swiglu_expert_row(
                        d,
                        g,
                        &x[s * hidden..s * hidden + hidden],
                        hidden,
                        inter,
                        &gguf_name(layer, "moe_gate_exps"),
                        &gguf_name(layer, "moe_up_exps"),
                        &gguf_name(layer, "moe_down_exps"),
                        e,
                        n_exp,
                    )?;
                    y[i * hidden..(i + 1) * hidden].copy_from_slice(&o);
                }
                y
            };
            for (i, &s) in toks.iter().enumerate() {
                let k = inds_per_tok[s].iter().position(|&xx| xx == e).unwrap();
                let sc = scores_per_tok[s][k];
                for j in 0..hidden {
                    out[s * hidden + j] += sc * ye[i * hidden + j];
                }
            }
        }
    } // end else (non-scoped routed path)

    // shared experts (dense over all tokens) — ONE batched SwiGLU over all rows
    // (single weight → weight read amortized; 3 commit-waits vs seq×3). Byte-identical.
    if cfg.n_shared_experts > 0 {
        let inter_sh = cfg.moe_intermediate_size * cfg.n_shared_experts;
        let sh = swiglu_rows_batched(
            d,
            g,
            x,
            seq,
            hidden,
            inter_sh,
            &gguf_name(layer, "moe_gate_shexp"),
            &gguf_name(layer, "moe_up_shexp"),
            &gguf_name(layer, "moe_down_shexp"),
        )?;
        for s in 0..seq {
            for i in 0..hidden {
                out[s * hidden + i] += sh[s * hidden + i];
            }
        }
    }
    Ok(out)
}

/// Batched q/kv projection FRONT of decode attention, Phase A: folds the previous
/// layer's MLP residual + the input RMS-norm into the SAME command buffer as the
/// projections. Produces `h_in = h + residual` (the layer's input hidden) RESIDENT,
/// `xin = rms(h_in·gamma_in)`, then `qa=q_a·xin → qr=rms(qa) → q=q_b·qr` and
/// `ckv=kv_a·xin`. Returns `(h_in_db RESIDENT, xin, q, qr, ckv)` — h_in_db stays on
/// GPU for the post-attn residual; xin/q/qr/ckv read back at one sync. Byte-identical
/// to the host path (vec_add = `h[i]+=res[i]`; same rms/matvec kernels). Bails on
/// The attention-front body ENCODED INTO a caller-owned scope (no flush): produces
/// h_in/xin/q/qr resident + writes the kv_latent/k_pe/idx_k rings. Lets the decode
/// path FOLD front+attention into ONE command buffer sub-2048 (the front's ring
/// writes precede the attention's absorb reads in submission order → same values,
/// one commit instead of two). `attn_proj_front_batched` wraps it + flushes for the
/// >2048 path (where the indexer needs xin/qr on host between front and attention).
#[allow(clippy::too_many_arguments)]
fn encode_front_scoped(
    scope: &crate::deferred::BatchScope,
    g: &ShardedGguf,
    layer: usize,
    h_db: &crate::deferred::DeferredBuf,
    residual: Option<Resid>,
    w_in: &[f32],
    w_kvan: &[f32],
    rms_eps: f32,
    pos: usize,
    theta: f32,
    kv_lora: usize,
    qk_rope: usize,
    q_lora: usize,
    qb_out: usize,
    kv_out: usize,
    kv_latent_ring: &crate::deferred::DeferredBuf,
    k_pe_ring: &crate::deferred::DeferredBuf,
    idx_k_ring: &crate::deferred::DeferredBuf,
    index_head_dim: usize,
) -> Result<(
    crate::deferred::DeferredBuf, // h_in
    crate::deferred::DeferredBuf, // xin
    crate::deferred::DeferredBuf, // q
    crate::deferred::DeferredBuf, // qr
)> {
    use crate::deferred::{BatchScope, DeferredBuf};
    use ds4_engine::gguf::GgmlType;
    let qa_name = gguf_name(layer, "q_a_proj");
    let qb_name = gguf_name(layer, "q_b_proj");
    let kva_name = gguf_name(layer, "kv_a_proj_with_mqa");
    let (qa_b, qa_tt, qa_n) = g.raw_handle(&qa_name)?;
    let (qb_b, qb_tt, qb_n) = g.raw_handle(&qb_name)?;
    let (kva_b, kva_tt, kva_n) = g.raw_handle(&kva_name)?;
    anyhow::ensure!(
        qa_tt != GgmlType::IQ1_S && qb_tt != GgmlType::IQ1_S && kva_tt != GgmlType::IQ1_S,
        "encode_front_scoped: IQ1_S projection unsupported (model has none)"
    );
    let w_qan = g.dequant_name(&gguf_name(layer, "q_a_layernorm"))?;
    fn proj(
        scope: &BatchScope,
        name: &str,
        bytes: &[u8],
        tt: GgmlType,
        n: usize,
        x: &DeferredBuf,
        d_out: usize,
    ) -> Result<DeferredBuf> {
        if BatchScope::glm_qk_supported(tt) {
            scope.encode_glm_matvec_qk(bytes, x, d_out, tt)
        } else {
            let w = scope.glm_weight_f32_cached(name, || {
                ds4_engine::glm5_stream::dequant_blocks(tt, bytes, n)
            })?;
            scope.encode_glm_matvec_f32(&w, x, d_out)
        }
    }
    let h_in_db = match residual {
        // Resident: the prev layer's MoE output is already on the GPU — no readback, no
        // re-upload. Identical arithmetic, identical kernel; only the source buffer differs.
        Some(Resid::Resident(rd)) => scope.encode_glm_vec_add(h_db, rd)?,
        Some(Resid::Host(r)) => {
            let rd = scope.upload_f32(r);
            scope.encode_glm_vec_add(h_db, &rd)?
        }
        None => h_db.clone(),
    };
    let win_db = scope.upload_f32(w_in);
    let xin_db = scope.encode_glm_rms_norm(&h_in_db, &win_db, rms_eps)?;
    let qa_db = proj(scope, &qa_name, qa_b, qa_tt, qa_n, &xin_db, q_lora)?;
    let qan_db = scope.upload_f32(&w_qan);
    let qr_db = scope.encode_glm_rms_norm(&qa_db, &qan_db, 1e-6)?;
    let q_db = proj(scope, &qb_name, qb_b, qb_tt, qb_n, &qr_db, qb_out)?;
    let ckv_db = proj(scope, &kva_name, kva_b, kva_tt, kva_n, &xin_db, kv_out)?;
    let comp_view = DeferredBuf::from_external_buffer(ckv_db.buffer().clone(), kv_lora);
    let kvan_db = scope.upload_f32(w_kvan);
    scope.encode_glm_rms_norm_into(&comp_view, &kvan_db, 1e-6, kv_latent_ring, pos * kv_lora)?;
    scope.encode_glm_rope_into(
        &ckv_db,
        kv_lora,
        &[pos as i32],
        qk_rope,
        qk_rope,
        theta,
        k_pe_ring,
        pos * qk_rope,
    )?;
    // idx_k chain (folded into this scope).
    {
        let hd = index_head_dim;
        let rope_dim = qk_rope.min(hd);
        let wk_name = gguf_name(layer, "indexer_wk");
        let (wk_b, wk_tt, wk_n) = g.raw_handle(&wk_name)?;
        let k_lin_db = if BatchScope::glm_qk_supported(wk_tt) {
            scope.encode_glm_matvec_qk(wk_b, &xin_db, hd, wk_tt)?
        } else {
            let w = scope.glm_weight_f32_cached(&wk_name, || {
                ds4_engine::glm5_stream::dequant_blocks(wk_tt, wk_b, wk_n)
            })?;
            scope.encode_glm_matvec_f32(&w, &xin_db, hd)?
        };
        let knw = g.dequant_name(&gguf_name(layer, "indexer_k_norm_w"))?;
        let knb = g.dequant_name(&gguf_name(layer, "indexer_k_norm_b"))?;
        let knw_db = scope.upload_f32(&knw);
        let knb_db = scope.upload_f32(&knb);
        let k_normed_db = scope.encode_glm_layer_norm(&k_lin_db, &knw_db, &knb_db, 1e-5)?;
        scope.encode_glm_rope_into(
            &k_normed_db,
            0,
            &[pos as i32],
            hd,
            rope_dim,
            theta,
            idx_k_ring,
            pos * hd,
        )?;
    }
    Ok((h_in_db, xin_db, q_db, qr_db))
}

/// IQ1_S projections (the model has none).
#[allow(clippy::too_many_arguments)]
fn attn_proj_front_batched(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    layer: usize,
    h_db: &crate::deferred::DeferredBuf,
    residual: Option<Resid>,
    w_in: &[f32],
    w_kvan: &[f32],
    rms_eps: f32,
    pos: usize,
    theta: f32,
    kv_lora: usize,
    qk_rope: usize,
    q_lora: usize,
    qb_out: usize,
    kv_out: usize,
    kv_latent_ring: &crate::deferred::DeferredBuf,
    k_pe_ring: &crate::deferred::DeferredBuf,
    idx_k_ring: &crate::deferred::DeferredBuf,
    index_head_dim: usize,
) -> Result<(
    crate::deferred::DeferredBuf, // h_in (resident)
    Vec<f32>,                     // xin
    crate::deferred::DeferredBuf, // q (RESIDENT — Phase D q-split reads it)
    Vec<f32>,                     // qr
)> {
    let scope = d.batch_scope();
    let (h_in_db, xin_db, q_db, qr_db) = encode_front_scoped(
        &scope,
        g,
        layer,
        h_db,
        residual,
        w_in,
        w_kvan,
        rms_eps,
        pos,
        theta,
        kv_lora,
        qk_rope,
        q_lora,
        qb_out,
        kv_out,
        kv_latent_ring,
        k_pe_ring,
        idx_k_ring,
        index_head_dim,
    )?;
    let mut reads = scope.flush_and_read_multi(&[&xin_db, &qr_db]);
    let qr = reads.pop().unwrap();
    let xin = reads.pop().unwrap();
    Ok((h_in_db, xin, q_db, qr))
}

/// Batched-prefill FRONT (component 1): the attention projection front for all `p`
/// rows at once. Mirrors `attn_proj_front_batched` op-for-op but batches the q_a/
/// q_b/kv_a projections via the inline-dequant matmul twins, loops the cheap rms/
/// rope per row (same kernels), and writes the new kv_latent/k_pe into the resident
/// rings at every position 0..p. BYTE-IDENTICAL to running the decode front per
/// token: same kernels throughout, only the fusion/dispatch granularity differs.
/// Restricted to qk-supported or f32 projections (the model has no IQ1_S here).
#[allow(clippy::too_many_arguments)]
fn front_prefill_batched(
    d: &MetalDispatcher,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    h: &[f32], // [p*hidden] residual carrier (already includes any prev residual)
    w_in: &[f32],
    w_kvan: &[f32],
    rms_eps: f32,
    theta: f32,
    kv_lora: usize,
    qk_rope: usize,
    q_lora: usize,
    qb_out: usize,
    kv_out: usize,
    p: usize,
    hidden: usize,
    kv_latent_ring: &crate::deferred::DeferredBuf,
    k_pe_ring: &crate::deferred::DeferredBuf,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
    use crate::deferred::BatchScope;
    debug_assert!(matches!(cfg.rope_convention, RopeConvention::Interleaved));

    // Projection by quant type: batched inline-dequant matmul (qk types) or f32
    // fallback (dequant + per-row matvec_f32) — both bit-identical to the decode
    // front's `proj`.
    let proj = |x: &[f32], in_dim: usize, d_out: usize, suffix: &str| -> Result<Vec<f32>> {
        let name = gguf_name(layer, suffix);
        let (b, tt, n) = g.raw_handle(&name)?;
        if BatchScope::glm_qk_supported(tt) {
            d.glm_matmul_qk(b, x, p, in_dim, d_out, tt)
        } else {
            let w = ds4_engine::glm5_stream::dequant_blocks(tt, b, n)?;
            gpu_linear_rows(d, x, p, in_dim, &w, d_out)
        }
    };

    // xin = rms(h) ; qa→qr→q ; ckv. (h already = h + residual.)
    let xin = gpu_rms_norm_rows(d, h, p, hidden, w_in, rms_eps)?;
    let qa = proj(&xin, hidden, q_lora, "q_a_proj")?;
    let w_qan = g.dequant_name(&gguf_name(layer, "q_a_layernorm"))?;
    let qr = gpu_rms_norm_rows(d, &qa, p, q_lora, &w_qan, 1e-6)?;
    drop(w_qan);
    let q = proj(&qr, q_lora, qb_out, "q_b_proj")?;
    let ckv = proj(&xin, hidden, kv_out, "kv_a_proj_with_mqa")?;

    // kv_latent = rms(ckv[..kv_lora]) and k_pe = rope(ckv[kv_lora..], pos=r), BATCHED
    // over all rows: gather the (strided) comp/k_pe slices contiguous, one batched
    // rms + one batched rope, then memcpy into the rings. Bit-identical to per-row.
    let mut comp = vec![0.0f32; p * kv_lora];
    let mut kpe_raw = vec![0.0f32; p * qk_rope];
    for r in 0..p {
        comp[r * kv_lora..(r + 1) * kv_lora]
            .copy_from_slice(&ckv[r * kv_out..r * kv_out + kv_lora]);
        kpe_raw[r * qk_rope..(r + 1) * qk_rope]
            .copy_from_slice(&ckv[r * kv_out + kv_lora..r * kv_out + kv_out]);
    }
    let kvl = d.glm_rms_norm_rows(&comp, w_kvan, p, kv_lora, 1e-6)?;
    d.write_resident_f32_at(kv_latent_ring, 0, &kvl);
    let kpos: Vec<i32> = (0..p).map(|r| r as i32).collect();
    let kpe = match cfg.rope_convention {
        RopeConvention::Interleaved => {
            d.glm_rope_interleaved(&kpe_raw, &kpos, qk_rope, qk_rope, theta)?
        }
        RopeConvention::Neox => cpu_rope_neox(&kpe_raw, &kpos, qk_rope, qk_rope, theta),
    };
    d.write_resident_f32_at(k_pe_ring, 0, &kpe);
    Ok((h.to_vec(), xin, q, qr))
}

/// Batched-prefill ATTENTION (component 2): the attention for all `p` query rows
/// at once, sub-2048 (no indexer → causal only). ONE inline absorb over the P
/// cached positions (reads the rings the front populated) + ONE square CAUSAL MLA
/// (row s attends t≤s) + batched o_proj + per-row residual/post-norm. Byte-identical
/// to running the decode attention per token: absorb is per-position independent,
/// and the square causal MLA's row s == the decode row-MLA over {0..s} (proven in
/// glm5_gather_mla). Returns (h_after [p*hidden], pln [p*hidden]).
#[allow(clippy::too_many_arguments)]
fn attention_prefill_batched(
    d: &MetalDispatcher,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    h_in: &[f32], // [p*hidden]
    q: &[f32],    // [p*nh*qhd] (front output)
    w_pln: &[f32],
    p: usize,
    kv_latent_ring: &crate::deferred::DeferredBuf,
    k_pe_ring: &crate::deferred::DeferredBuf,
    k_abs_ring: &crate::deferred::DeferredBuf,
    v_abs_ring: &crate::deferred::DeferredBuf,
    cap: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    use crate::deferred::{BatchScope, DeferredBuf};
    use ds4_engine::gguf::GgmlType;
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_nope = cfg.qk_nope_head_dim;
    let qk_rope = cfg.qk_rope_head_dim;
    let qhd = cfg.q_head_dim();
    let kv_lora = cfg.kv_lora_rank;
    let vhd = cfg.v_head_dim;
    let scale = (qhd as f32).powf(-0.5);
    let theta = cfg.rope_theta;
    debug_assert!(matches!(cfg.rope_convention, RopeConvention::Interleaved));

    // q-split: per (s,h) → q_nope_sq[s,h] (copy) + q_pe_sq[s,h] (interleaved-RoPE at
    // pos s). One glm_rope_interleaved over all P*nh pe rows (positions = row's s).
    let mut q_nope_sq = vec![0.0f32; p * nh * qk_nope];
    let mut q_pe_raw = vec![0.0f32; p * nh * qk_rope];
    for s in 0..p {
        for hh in 0..nh {
            let src = (s * nh + hh) * qhd;
            q_nope_sq[(s * nh + hh) * qk_nope..(s * nh + hh) * qk_nope + qk_nope]
                .copy_from_slice(&q[src..src + qk_nope]);
            q_pe_raw[(s * nh + hh) * qk_rope..(s * nh + hh) * qk_rope + qk_rope]
                .copy_from_slice(&q[src + qk_nope..src + qhd]);
        }
    }
    let q_pos: Vec<i32> = (0..p * nh).map(|r| (r / nh) as i32).collect();
    let q_pe_sq = match cfg.rope_convention {
        RopeConvention::Interleaved => {
            d.glm_rope_interleaved(&q_pe_raw, &q_pos, qk_rope, qk_rope, theta)?
        }
        RopeConvention::Neox => cpu_rope_neox(&q_pe_raw, &q_pos, qk_rope, qk_rope, theta),
    };

    // causal mask [p*p]: row s attends t<=s.
    let mut mask = vec![0u8; p * p];
    for s in 0..p {
        for t in 0..=s {
            mask[s * p + t] = 1;
        }
    }

    // k_b/v_b absorb geometry (same index math as decode).
    let kb_name = gguf_name(layer, "k_b");
    let vb_name = gguf_name(layer, "v_b");
    let kb_dims = g.handle(&kb_name).unwrap().dims.clone();
    let vb_dims = g.handle(&vb_name).unwrap().dims.clone();
    let (kd0, kd1) = (kb_dims[0] as usize, kb_dims[1] as usize);
    let (vd0, vd1) = (vb_dims[0] as usize, vb_dims[1] as usize);
    let (kb_b, kb_tt, _) = g.raw_handle(&kb_name)?;
    let (vb_b, vb_tt, _) = g.raw_handle(&vb_name)?;
    let q8 = GgmlType::Q8_0;

    let latent_db = DeferredBuf::from_external_buffer(kv_latent_ring.buffer().clone(), p * kv_lora);
    let kpe_db = DeferredBuf::from_external_buffer(k_pe_ring.buffer().clone(), p * qk_rope);

    // absorb (over P) + square causal MLA in one scope; read out [p*nh*vhd].
    // Q8_0 path: absorb DIRECTLY into the decode k_abs/v_abs cache rings (positions
    // 0..P, cap-strided) so decode continues without a first-step bulk absorb; the
    // square MLA reads the rings (k_stride=cap). Byte-identical (same absorb values,
    // just located at cap-stride). Non-Q8 keeps the contiguous recompute.
    // DS4_MLA_LATENT shrinks the k_abs/v_abs rings to a 1-element placeholder (see
    // Glm5KvCacheGpu::new), so this batched prefill MUST NOT absorb into them — doing so
    // wrote ~195 MB/layer into a 4-byte allocation. The decode paths were gated when the
    // flag landed and this one was not: the flag's allocator and one of its consumers
    // disagreed. Until the batched prefill grows its own latent branch (qk_lowrank +
    // mla_attn_latent over the whole prompt), fall back to the contiguous recompute, which
    // allocates its own correctly-sized k_abs/v_abs and is latent-independent.
    // DEFAULT ON (see LATENT_DEFAULT_ON note); opt out with DS4_MLA_LATENT=0. All THREE read
    // sites default identically — zero_guard_coverage enforces allocator/consumer agreement.
    let latent_mode = std::env::var("DS4_MLA_LATENT")
        .map(|v| v != "0")
        .unwrap_or(true);
    let use_cache = !latent_mode && kb_tt == q8 && vb_tt == q8;
    let out = {
        let mut scope = d.batch_scope();
        let (k_abs, v_abs, k_stride) = if use_cache {
            scope.encode_glm_absorb_q8_0_into(
                kb_b,
                &latent_db,
                k_abs_ring,
                kv_lora,
                qk_nope,
                p,
                nh,
                1,
                kd0,
                kd0 * kd1,
                0,
                cap,
                0,
            )?;
            scope.encode_glm_absorb_q8_0_into(
                vb_b,
                &latent_db,
                v_abs_ring,
                kv_lora,
                vhd,
                p,
                nh,
                vd0,
                1,
                vd0 * vd1,
                0,
                cap,
                0,
            )?;
            let ka =
                DeferredBuf::from_external_buffer(k_abs_ring.buffer().clone(), nh * cap * qk_nope);
            let va = DeferredBuf::from_external_buffer(v_abs_ring.buffer().clone(), nh * cap * vhd);
            (ka, va, cap)
        } else if kb_tt == q8 && vb_tt == q8 {
            // Q8 weights but the rings are unusable (DS4_MLA_LATENT shrank them): absorb into
            // FRESH, correctly-sized buffers ([nh·p·out_dim], k_stride=p) straight from the Q8
            // bytes — same kernel/values as the ring path, just not cap-strided. Mirrors what
            // the unfolded decode path already does for Q8, so it avoids the f32 dequant the
            // generic fallback below would force.
            let ka = scope.encode_glm_absorb_q8_0(
                kb_b,
                &latent_db,
                kv_lora,
                qk_nope,
                p,
                nh,
                1,
                kd0,
                kd0 * kd1,
            )?;
            let va = scope.encode_glm_absorb_q8_0(
                vb_b,
                &latent_db,
                kv_lora,
                vhd,
                p,
                nh,
                vd0,
                1,
                vd0 * vd1,
            )?;
            (ka, va, p)
        } else {
            let ka = scope.encode_glm_absorb_cached(
                &kb_name,
                || g.dequant_name(&kb_name),
                &latent_db,
                kv_lora,
                qk_nope,
                p,
                nh,
                1,
                kd0,
                kd0 * kd1,
            )?;
            let va = scope.encode_glm_absorb_cached(
                &vb_name,
                || g.dequant_name(&vb_name),
                &latent_db,
                kv_lora,
                vhd,
                p,
                nh,
                vd0,
                1,
                vd0 * vd1,
            )?;
            (ka, va, p)
        };
        let qn = scope.upload_f32(&q_nope_sq);
        let qp = scope.upload_f32(&q_pe_sq);
        let mk = scope.upload_u8(&mask);
        let out_db = scope.encode_glm_mla_attn(
            &qn, &qp, &k_abs, &v_abs, &kpe_db, &mk, p, nh, qk_nope, qk_rope, vhd, scale, k_stride,
        )?;
        scope.flush_and_read(&out_db)
    };

    // o_proj (batched) → attn [p*hidden]; h_after = h_in + attn; pln = rms(h_after·γ_pln).
    let o_name = gguf_name(layer, "o_proj");
    let (o_b, o_tt, o_n) = g.raw_handle(&o_name)?;
    let attn = if BatchScope::glm_qk_supported(o_tt) {
        d.glm_matmul_qk(o_b, &out, p, nh * vhd, hidden, o_tt)?
    } else {
        let w = ds4_engine::glm5_stream::dequant_blocks(o_tt, o_b, o_n)?;
        gpu_linear_rows(d, &out, p, nh * vhd, &w, hidden)?
    };
    let mut h_after = h_in.to_vec();
    for i in 0..p * hidden {
        h_after[i] += attn[i];
    }
    let pln = gpu_rms_norm_rows(d, &h_after, p, hidden, w_pln, cfg.rms_norm_eps)?;
    Ok((h_after, pln))
}

/// Batched-prefill FORWARD (component 4): process the whole `prompt` in ONE pass
/// through the layers — batched front + per-row idx_k population + batched attention
/// + batched MoE/dense — leaving the KV cache populated for all P positions, and
/// returning the last-token logits. BYTE-IDENTICAL to running `decode_step_metal`
/// P times (same kernels; the residual threading `h_in = h + mlp_prev` matches
/// decode). Restricted to `prompt.len() <= index_topk` (no indexer activation).
pub fn prefill_batched_metal(
    prompt: &[usize],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    d: &MetalDispatcher,
    cache: &mut Glm5KvCache,
    gpu: &mut Glm5KvCacheGpu,
) -> Result<Vec<f32>> {
    let p = prompt.len();
    let hidden = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    anyhow::ensure!(
        p <= cfg.index_topk,
        "prefill_batched: P {p} > index_topk (indexer would activate)"
    );
    anyhow::ensure!(cache.n_pos == 0, "prefill_batched: cache must be empty");
    let nh = cfg.num_attention_heads;
    let qhd = cfg.q_head_dim();
    let kv_lora = cfg.kv_lora_rank;
    let qk_rope = cfg.qk_rope_head_dim;
    let q_lora = cfg.q_lora_rank;
    let qb_out = nh * qhd;
    let kv_out = kv_lora + qk_rope;
    let theta = cfg.rope_theta;
    let eps = cfg.rms_norm_eps;
    let n_transformer = cache.layers.len();

    let mut h = vec![0.0f32; p * hidden];
    for (r, &tok) in prompt.iter().enumerate() {
        h[r * hidden..(r + 1) * hidden].copy_from_slice(&embed_row(g, tok, hidden)?);
    }
    let mut mlp_prev: Option<Vec<f32>> = None;
    let prof = std::env::var("DS4_PREFILL_PROF")
        .map(|v| v != "0")
        .unwrap_or(false);
    let (mut t_front, mut t_idx, mut t_attn, mut t_mlp) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);

    for layer in 0..n_transformer {
        let w_in = g.dequant_name(&gguf_name(layer, "input_layernorm"))?;
        let w_kvan = g.dequant_name(&gguf_name(layer, "kv_a_layernorm"))?;
        let w_pln = g.dequant_name(&gguf_name(layer, "post_attention_layernorm"))?;
        // h_with_res = h + mlp_prev (matches decode's front residual add).
        let mut h_wr = h.clone();
        if let Some(mp) = &mlp_prev {
            for i in 0..p * hidden {
                h_wr[i] += mp[i];
            }
        }
        let t0 = std::time::Instant::now();
        let (h_in, xin, q, qr) = front_prefill_batched(
            d,
            cfg,
            g,
            layer,
            &h_wr,
            &w_in,
            &w_kvan,
            eps,
            theta,
            kv_lora,
            qk_rope,
            q_lora,
            qb_out,
            kv_out,
            p,
            hidden,
            &gpu.kv_latent[layer],
            &gpu.k_pe[layer],
        )?;
        if prof {
            t_front += t0.elapsed().as_secs_f64();
        }
        // idx_k ring population per row (returns None sub-2048; writes the chain).
        let t1 = std::time::Instant::now();
        for r in 0..p {
            indexer_decode_step_metal(
                d,
                &xin[r * hidden..(r + 1) * hidden],
                &qr[r * q_lora..(r + 1) * q_lora],
                r,
                cfg,
                g,
                layer,
                cfg.indexer_types[layer],
                None,
                &mut cache.layers[layer],
                &gpu.idx_k[layer],
                false,
            )?;
        }
        if prof {
            t_idx += t1.elapsed().as_secs_f64();
        }
        let t2 = std::time::Instant::now();
        let (h_after, pln) = attention_prefill_batched(
            d,
            cfg,
            g,
            layer,
            &h_in,
            &q,
            &w_pln,
            p,
            &gpu.kv_latent[layer],
            &gpu.k_pe[layer],
            &gpu.k_abs[layer],
            &gpu.v_abs[layer],
            gpu.cap,
        )?;
        // The prefill absorbed positions 0..P into the k_abs cache → decode continues
        // incrementally from P (no first-step bulk absorb).
        // INVARIANT: under DS4_MLA_LATENT the rings are a 1-element placeholder and
        // attention_prefill_batched does NOT fill them, so this count is stale-by-design.
        // It stays consistent-where-read only because the single consumer (decode's
        // `use_cache`) is itself `!latent_mode`. If you add another reader of
        // k_abs_filled, gate it on latent_mode too — or thread the resolved flag through
        // instead of re-reading the env, since an allocator and a consumer disagreeing
        // about these rings is precisely what caused the ~11 GB OOB write.
        gpu.k_abs_filled[layer] = p;
        if prof {
            t_attn += t2.elapsed().as_secs_f64();
        }
        h = h_after;

        let t3 = std::time::Instant::now();
        let mlp_out = if layer < cfg.first_k_dense_replace {
            swiglu_rows_batched(
                d,
                g,
                &pln,
                p,
                hidden,
                cfg.intermediate_size,
                &gguf_name(layer, "ffn_gate"),
                &gguf_name(layer, "ffn_up"),
                &gguf_name(layer, "ffn_down"),
            )?
        } else {
            moe_metal(d, &pln, p, cfg, g, layer, None)?
        };
        if prof {
            t_mlp += t3.elapsed().as_secs_f64();
        }
        mlp_prev = Some(mlp_out);
    }
    cache.n_pos = p;
    if prof {
        eprintln!(
            "[prefill-prof] P={p} nt={n_transformer}: front {t_front:.1}s idx_k {t_idx:.1}s attn {t_attn:.1}s mlp {t_mlp:.1}s"
        );
    }

    // last-token logits: h_final = h + mlp_last (last row); fnorm = rms; lm_head.
    let w_fn = g.dequant_name(&gguf_name(0, "final_norm"))?;
    let mlp_last = mlp_prev.expect("prefill_batched: at least one layer");
    let last = p - 1;
    let mut hfl = h[last * hidden..(last + 1) * hidden].to_vec();
    for i in 0..hidden {
        hfl[i] += mlp_last[last * hidden + i];
    }
    let fnorm = d.glm_rms_norm(&hfl, &w_fn, eps)?;
    let logits = matvec_w_row(d, g, &gguf_name(0, "lm_head"), &fnorm, vocab)?;
    Ok(logits)
}

/// Component-1 gate (real model): the batched front must be BIT-IDENTICAL to
/// running the decode front (`attn_proj_front_batched`) per token. Builds `h` from
/// the prompt's embedding rows, runs both for layer 0, and asserts xin/qr/q + the
/// populated kv_latent/k_pe rings match bit-for-bit. Returns the total mismatch
/// count (0 = pass).
pub fn prefill_front_parity_metal(
    tokens: &[usize],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    d: &MetalDispatcher,
) -> Result<usize> {
    let p = tokens.len();
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qhd = cfg.q_head_dim();
    let kv_lora = cfg.kv_lora_rank;
    let qk_rope = cfg.qk_rope_head_dim;
    let q_lora = cfg.q_lora_rank;
    let qb_out = nh * qhd;
    let kv_out = kv_lora + qk_rope;
    let theta = cfg.rope_theta;
    let eps = cfg.rms_norm_eps;
    let w_in = g.dequant_name(&gguf_name(0, "input_layernorm"))?;
    let w_kvan = g.dequant_name(&gguf_name(0, "kv_a_layernorm"))?;

    // h = embedding rows for the prompt.
    let mut h = vec![0.0f32; p * hidden];
    for (r, &tok) in tokens.iter().enumerate() {
        h[r * hidden..(r + 1) * hidden].copy_from_slice(&embed_row(g, tok, hidden)?);
    }

    // Reference rings + per-token decode front.
    let cap = p;
    let ref_kvl = d.resident_f32(&vec![0.0f32; cap * kv_lora]);
    let ref_kpe = d.resident_f32(&vec![0.0f32; cap * qk_rope]);
    let ref_idx = d.resident_f32(&vec![0.0f32; cap * cfg.index_head_dim]);
    let mut ref_xin = vec![0.0f32; p * hidden];
    let mut ref_qr = vec![0.0f32; p * q_lora];
    let mut ref_q = vec![0.0f32; p * qb_out];
    for r in 0..p {
        let h_db = d.resident_f32(&h[r * hidden..(r + 1) * hidden]);
        let (_h_in, xin_r, q_db, qr_r) = attn_proj_front_batched(
            d,
            g,
            0,
            &h_db,
            None,
            &w_in,
            &w_kvan,
            eps,
            r,
            theta,
            kv_lora,
            qk_rope,
            q_lora,
            qb_out,
            kv_out,
            &ref_kvl,
            &ref_kpe,
            &ref_idx,
            cfg.index_head_dim,
        )?;
        ref_xin[r * hidden..(r + 1) * hidden].copy_from_slice(&xin_r);
        ref_qr[r * q_lora..(r + 1) * q_lora].copy_from_slice(&qr_r);
        ref_q[r * qb_out..(r + 1) * qb_out].copy_from_slice(&d.read_resident_f32(&q_db, qb_out));
    }

    // Batched front.
    let bat_kvl = d.resident_f32(&vec![0.0f32; cap * kv_lora]);
    let bat_kpe = d.resident_f32(&vec![0.0f32; cap * qk_rope]);
    let (_h_in, bat_xin, bat_q, bat_qr) = front_prefill_batched(
        d, cfg, g, 0, &h, &w_in, &w_kvan, eps, theta, kv_lora, qk_rope, q_lora, qb_out, kv_out, p,
        hidden, &bat_kvl, &bat_kpe,
    )?;

    let bits_ne = |a: &[f32], b: &[f32]| -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let m_xin = bits_ne(&ref_xin, &bat_xin);
    let m_qr = bits_ne(&ref_qr, &bat_qr);
    let m_q = bits_ne(&ref_q, &bat_q);
    let m_kvl = bits_ne(
        &d.read_resident_f32(&ref_kvl, p * kv_lora),
        &d.read_resident_f32(&bat_kvl, p * kv_lora),
    );
    let m_kpe = bits_ne(
        &d.read_resident_f32(&ref_kpe, p * qk_rope),
        &d.read_resident_f32(&bat_kpe, p * qk_rope),
    );
    let total = m_xin + m_qr + m_q + m_kvl + m_kpe;
    eprintln!(
        "[prefill-front-parity] P={p} layer0: xin {m_xin} qr {m_qr} q {m_q} kv_latent {m_kvl} k_pe {m_kpe} → {total} total bit-mismatches"
    );
    Ok(total)
}

/// Component-2 gate (real model): the batched front+attention must be BIT-IDENTICAL
/// to running the decode `attention_decode_step_metal` per token (layer 0). Compares
/// the post-attn residual `h_after` and post-norm `pln`. Returns mismatch count.
pub fn prefill_attn_parity_metal(
    tokens: &[usize],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    d: &MetalDispatcher,
) -> Result<usize> {
    let p = tokens.len();
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qhd = cfg.q_head_dim();
    let kv_lora = cfg.kv_lora_rank;
    let qk_rope = cfg.qk_rope_head_dim;
    let q_lora = cfg.q_lora_rank;
    let qb_out = nh * qhd;
    let kv_out = kv_lora + qk_rope;
    let theta = cfg.rope_theta;
    let eps = cfg.rms_norm_eps;
    anyhow::ensure!(
        p <= cfg.index_topk,
        "prefill-attn-parity: P must be <= index_topk (no indexer)"
    );
    let w_in = g.dequant_name(&gguf_name(0, "input_layernorm"))?;
    let w_kvan = g.dequant_name(&gguf_name(0, "kv_a_layernorm"))?;
    let w_pln = g.dequant_name(&gguf_name(0, "post_attention_layernorm"))?;

    let mut h = vec![0.0f32; p * hidden];
    for (r, &tok) in tokens.iter().enumerate() {
        h[r * hidden..(r + 1) * hidden].copy_from_slice(&embed_row(g, tok, hidden)?);
    }

    // Reference: per-token decode attention (front+attn+norm) for layer 0.
    let mut rcache = Glm5KvCache::new(1);
    let mut rgpu = Glm5KvCacheGpu::new(
        d,
        1,
        p,
        kv_lora,
        qk_rope,
        cfg.index_head_dim,
        cfg.num_attention_heads,
        cfg.qk_nope_head_dim,
        cfg.v_head_dim,
    );
    let mut ref_hafter = vec![0.0f32; p * hidden];
    let mut ref_pln = vec![0.0f32; p * hidden];
    for r in 0..p {
        let h_db = d.resident_f32(&h[r * hidden..(r + 1) * hidden]);
        let (h_after, pln, _topk, _router) = attention_decode_step_metal(
            d,
            &h_db,
            None,
            &w_in,
            &w_pln,
            r,
            cfg,
            g,
            0,
            cfg.indexer_types[0],
            None,
            &mut rcache.layers[0],
            &rgpu.kv_latent[0],
            &rgpu.k_pe[0],
            &rgpu.idx_k[0],
            &rgpu.k_abs[0],
            &rgpu.v_abs[0],
            rgpu.cap,
            &mut rgpu.k_abs_filled[0],
        )?;
        ref_hafter[r * hidden..(r + 1) * hidden]
            .copy_from_slice(&d.read_resident_f32(&h_after, hidden));
        ref_pln[r * hidden..(r + 1) * hidden].copy_from_slice(&pln);
    }
    let _ = &mut rcache;
    let _ = &mut rgpu;

    // Batched: front + attention for layer 0.
    let bgpu = Glm5KvCacheGpu::new(
        d,
        1,
        p,
        kv_lora,
        qk_rope,
        cfg.index_head_dim,
        cfg.num_attention_heads,
        cfg.qk_nope_head_dim,
        cfg.v_head_dim,
    );
    let (h_in, _xin, q, _qr) = front_prefill_batched(
        d,
        cfg,
        g,
        0,
        &h,
        &w_in,
        &w_kvan,
        eps,
        theta,
        kv_lora,
        qk_rope,
        q_lora,
        qb_out,
        kv_out,
        p,
        hidden,
        &bgpu.kv_latent[0],
        &bgpu.k_pe[0],
    )?;
    let (bat_hafter, bat_pln) = attention_prefill_batched(
        d,
        cfg,
        g,
        0,
        &h_in,
        &q,
        &w_pln,
        p,
        &bgpu.kv_latent[0],
        &bgpu.k_pe[0],
        &bgpu.k_abs[0],
        &bgpu.v_abs[0],
        bgpu.cap,
    )?;

    let bits_ne = |a: &[f32], b: &[f32]| -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let m_h = bits_ne(&ref_hafter, &bat_hafter);
    let m_pln = bits_ne(&ref_pln, &bat_pln);
    let total = m_h + m_pln;
    eprintln!("[prefill-attn-parity] P={p} layer0: h_after {m_h} pln {m_pln} → {total} total bit-mismatches");
    Ok(total)
}

/// Component-3 gate (real model): the batched MoE (`moe_metal` over P rows) must be
/// BIT-IDENTICAL to running `moe_metal` per row (rows=1, the decode path). Uses the
/// first MoE layer and the prompt's embedding rows as a deterministic input (the MoE
/// is row-independent, so any shared input exercises the equivalence). Returns
/// mismatch count.
pub fn prefill_moe_parity_metal(
    tokens: &[usize],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    d: &MetalDispatcher,
) -> Result<usize> {
    let p = tokens.len();
    let hidden = cfg.hidden_size;
    let moe_layer = cfg.first_k_dense_replace; // first layer with routed experts
    let mut x = vec![0.0f32; p * hidden];
    for (r, &tok) in tokens.iter().enumerate() {
        x[r * hidden..(r + 1) * hidden].copy_from_slice(&embed_row(g, tok, hidden)?);
    }
    // Reference: per-row moe_metal(rows=1).
    let mut refv = vec![0.0f32; p * hidden];
    for r in 0..p {
        let o = moe_metal(
            d,
            &x[r * hidden..(r + 1) * hidden],
            1,
            cfg,
            g,
            moe_layer,
            None,
        )?;
        refv[r * hidden..(r + 1) * hidden].copy_from_slice(&o);
    }
    // Batched: moe_metal(rows=P).
    let bat = moe_metal(d, &x, p, cfg, g, moe_layer, None)?;
    let m = refv
        .iter()
        .zip(&bat)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    eprintln!(
        "[prefill-moe-parity] P={p} layer{moe_layer}: {m} bit-mismatches (moe_metal P vs per-row)"
    );
    Ok(m)
}

/// Component-4/5 end-to-end gate (real model): `prefill_batched_metal` must be
/// BIT-IDENTICAL to running `decode_step_metal` P times — the last-token logits AND
/// every layer's kv_latent/k_pe/idx_k ring. Returns total mismatch count.
pub fn prefill_full_parity_metal(
    prompt: &[usize],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    d: &MetalDispatcher,
) -> Result<usize> {
    let p = prompt.len();
    let nt = n_transformer_layers(cfg, g);
    let kv_lora = cfg.kv_lora_rank;
    let qk_rope = cfg.qk_rope_head_dim;
    let ihd = cfg.index_head_dim;

    // Reference: P decode steps.
    let mut rcache = Glm5KvCache::new(nt);
    let mut rgpu = Glm5KvCacheGpu::new(
        d,
        nt,
        p,
        kv_lora,
        qk_rope,
        ihd,
        cfg.num_attention_heads,
        cfg.qk_nope_head_dim,
        cfg.v_head_dim,
    );
    let mut ref_logits = Vec::new();
    for &tok in prompt {
        ref_logits = decode_step_metal(tok, cfg, g, d, &mut rcache, &mut rgpu)?;
    }

    // Batched prefill.
    let mut bcache = Glm5KvCache::new(nt);
    let mut bgpu = Glm5KvCacheGpu::new(
        d,
        nt,
        p,
        kv_lora,
        qk_rope,
        ihd,
        cfg.num_attention_heads,
        cfg.qk_nope_head_dim,
        cfg.v_head_dim,
    );
    let bat_logits = prefill_batched_metal(prompt, cfg, g, d, &mut bcache, &mut bgpu)?;

    let bits_ne = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let m_logits = bits_ne(&ref_logits, &bat_logits);
    let mut m_kvl = 0usize;
    let mut m_kpe = 0usize;
    let mut m_idx = 0usize;
    for l in 0..nt {
        m_kvl += bits_ne(
            &d.read_resident_f32(rgpu.kv_latent_ring(l), p * kv_lora),
            &d.read_resident_f32(bgpu.kv_latent_ring(l), p * kv_lora),
        );
        m_kpe += bits_ne(
            &d.read_resident_f32(rgpu.k_pe_ring(l), p * qk_rope),
            &d.read_resident_f32(bgpu.k_pe_ring(l), p * qk_rope),
        );
        m_idx += bits_ne(
            &d.read_resident_f32(rgpu.idx_k_ring(l), p * ihd),
            &d.read_resident_f32(bgpu.idx_k_ring(l), p * ihd),
        );
    }
    let ra = argmax(&ref_logits);
    let ba = argmax(&bat_logits);
    let total = m_logits + m_kvl + m_kpe + m_idx;
    eprintln!(
        "[prefill-full-parity] P={p} nt={nt}: logits {m_logits} (argmax ref {ra} bat {ba}) kv_latent {m_kvl} k_pe {m_kpe} idx_k {m_idx} → {total} total bit-mismatches"
    );
    Ok(total)
}

/// Map a quant type to its inline-dequant kernel kind (None = no inline kernel).
fn iq_kind(tt: ds4_engine::gguf::GgmlType) -> Option<crate::deferred::GlmIqKind> {
    use crate::deferred::GlmIqKind;
    use ds4_engine::gguf::GgmlType;
    match tt {
        GgmlType::IQ1_S => Some(GlmIqKind::Iq1s),
        GgmlType::IQ2_XXS => Some(GlmIqKind::Iq2xxs),
        GgmlType::IQ3_XXS => Some(GlmIqKind::Iq3xxs),
        _ => None,
    }
}

// ═══════════════ COUPLED ARCHITECTURE — Phase 1: bounded GLM expert cache ══════════════
//
// The keystone for closing the antirez gap: a BOUNDED resident slot buffer per MoE layer that
// `mul_mv_id` (encode_glm_matvec_iq_id) indexes by SLOT id — so feeding indexes a FITTING
// resident buffer, not the 211 GB tensor (which thrashes 19-52x). On a miss the expert bytes
// are COPIED from the mmap into a slot; hits are free. This is the DeepSeek `ExpertCache`
// (quantized_experts.rs) reimplemented GLM-native (sourced from ShardedGguf::raw_expert).
//
// PHASE 1 = CORRECTNESS ONLY: keep the host router readback, ensure() runs on the host, the
// miss-copy is SYNCHRONOUS (so this will be SLOWER than the no-copy slices — the 765 ms copy
// is not yet hidden). The point is to prove GPU-indexed bounded-cache feeding is coherent
// (vs the full-tensor thrash) before layering in async-load (Phase 3) + commit-without-wait
// pipeline (Phase 4). Gated DS4_GLM_EXPERT_CACHE (default off).
//
// One cache per (layer) role-triple. Slots default = 2x the per-token working set
// (num_experts_per_tok) so a selection round never evicts an expert it still needs.
struct GlmExpertCache {
    slots: u32,
    stride_g: usize,
    stride_u: usize,
    stride_d: usize,
    gate: metal::Buffer,
    up: metal::Buffer,
    down: metal::Buffer,
    gk: crate::deferred::GlmIqKind,
    uk: crate::deferred::GlmIqKind,
    dk: crate::deferred::GlmIqKind,
    owner: Vec<i32>,                          // expert id in each slot (-1 = empty)
    map: std::collections::HashMap<i32, u32>, // expert id -> slot
    last_use: Vec<u64>,
    tick: u64,
    hits: u64,
    misses: u64,
}

impl GlmExpertCache {
    /// Build the per-layer cache. Sizes each role buffer to `slots x stride` and pins it
    /// resident (bounded — the whole point). Reads expert 0 to learn the stride + quant kind.
    fn new(
        device: &metal::Device,
        g: &ShardedGguf,
        layer: usize,
        gate_name: &str,
        up_name: &str,
        down_name: &str,
        n_exp: usize,
        slots: u32,
    ) -> Result<Self> {
        let (gb0, gtt, _) = g.raw_expert(gate_name, 0, n_exp)?;
        let (ub0, utt, _) = g.raw_expert(up_name, 0, n_exp)?;
        let (db0, dtt, _) = g.raw_expert(down_name, 0, n_exp)?;
        let (gk, uk, dk) = match (iq_kind(gtt), iq_kind(utt), iq_kind(dtt)) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => anyhow::bail!("GlmExpertCache: layer {layer} non-inline expert type"),
        };
        let (stride_g, stride_u, stride_d) = (gb0.len(), ub0.len(), db0.len());
        let opts = metal::MTLResourceOptions::StorageModeShared;
        let mk = |stride: usize| device.new_buffer((stride as u64) * slots as u64, opts);
        Ok(Self {
            slots,
            stride_g,
            stride_u,
            stride_d,
            gate: mk(stride_g),
            up: mk(stride_u),
            down: mk(stride_d),
            gk,
            uk,
            dk,
            owner: vec![-1; slots as usize],
            map: std::collections::HashMap::new(),
            last_use: vec![0; slots as usize],
            tick: 0,
            hits: 0,
            misses: 0,
        })
    }

    /// Map each selected expert to a slot (hit) or evict LRU + copy (miss). Returns slot ids
    /// in the SAME order as `selected`. Copies the miss bytes from the mmap into the slot's
    /// region of each role buffer (shared storage — a plain memcpy into contents()).
    fn ensure(
        &mut self,
        g: &ShardedGguf,
        gate_name: &str,
        up_name: &str,
        down_name: &str,
        n_exp: usize,
        selected: &[usize],
    ) -> Result<Vec<i32>> {
        debug_assert!(selected.len() as u32 <= self.slots);
        self.tick += 1;
        let mut out = Vec::with_capacity(selected.len());
        for &e in selected {
            let ei = e as i32;
            let slot = if let Some(&s) = self.map.get(&ei) {
                self.hits += 1;
                s
            } else {
                self.misses += 1;
                // Evict the LRU slot NOT owned by an expert in this selection round.
                let s = (0..self.slots)
                    .filter(|&s| {
                        let o = self.owner[s as usize];
                        o < 0 || !selected.iter().any(|&x| x as i32 == o)
                    })
                    .min_by_key(|&s| self.last_use[s as usize])
                    .ok_or_else(|| anyhow::anyhow!("GlmExpertCache: no evictable slot"))?;
                if self.owner[s as usize] >= 0 {
                    self.map.remove(&self.owner[s as usize]);
                }
                self.owner[s as usize] = ei;
                self.map.insert(ei, s);
                // Copy expert `e`'s bytes into slot `s` of each role buffer.
                let (gb, _, _) = g.raw_expert(gate_name, e, n_exp)?;
                let (ub, _, _) = g.raw_expert(up_name, e, n_exp)?;
                let (db, _, _) = g.raw_expert(down_name, e, n_exp)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        gb.as_ptr(),
                        (self.gate.contents() as *mut u8).add(s as usize * self.stride_g),
                        self.stride_g,
                    );
                    std::ptr::copy_nonoverlapping(
                        ub.as_ptr(),
                        (self.up.contents() as *mut u8).add(s as usize * self.stride_u),
                        self.stride_u,
                    );
                    std::ptr::copy_nonoverlapping(
                        db.as_ptr(),
                        (self.down.contents() as *mut u8).add(s as usize * self.stride_d),
                        self.stride_d,
                    );
                }
                s
            };
            self.last_use[slot as usize] = self.tick;
            out.push(slot as i32);
        }
        Ok(out)
    }
}

thread_local! {
    // Per-(layer) GLM expert caches, built lazily on first cache-fed MoE. Thread-local avoids
    // plumbing the cache through moe_decode_chained / try_moe_decode_batched signatures; the
    // decode loop is single-threaded per session so this is the session's cache. Phase 4
    // (pipeline) may move this to explicit state.
    static GLM_EXPERT_CACHES: std::cell::RefCell<std::collections::HashMap<usize, GlmExpertCache>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

fn glm_expert_cache_on() -> bool {
    ds4_engine::env_flags::flag_enabled("DS4_GLM_EXPERT_CACHE", false)
}

/// A layer's MLP/MoE output. `Resident` keeps it in a GPU buffer whose cb is committed
/// but NOT waited: the only consumer is the next layer's residual add (a GPU read), and
/// Metal serialises within a queue — the dispatcher has exactly ONE `command_queue`, so
/// the producing cb is guaranteed complete before the consuming cb runs. Only a CPU read
/// needs the wait, and with `Resident` there is no CPU read.
pub(crate) enum MoeOut {
    Host(Vec<f32>),
    /// (output, the detached cbs — held so the step can wait once at the end and still
    /// surface GPU faults, which an un-waited cb would otherwise swallow silently).
    Resident(crate::deferred::DeferredBuf, Vec<metal::CommandBuffer>),
}

impl MoeOut {
    /// For the `Vec<f32>`-returning callers: only valid when requested with
    /// `resident=false`, which never constructs `Resident`.
    fn into_host(self) -> Vec<f32> {
        match self {
            MoeOut::Host(v) => v,
            MoeOut::Resident(..) => unreachable!("MoeOut::Resident from a resident=false call"),
        }
    }
}

/// The previous layer's MLP output feeding this layer's residual add. `Resident` skips
/// the round-trip entirely — the base path reads the MoE output back to the host only to
/// `upload_f32` it straight back for the very next `vec_add`.
#[derive(Clone, Copy)]
pub(crate) enum Resid<'a> {
    Host(&'a [f32]),
    Resident(&'a crate::deferred::DeferredBuf),
}

/// Batched single-token MoE: all expert (and shared) gate+up matvecs share ONE
/// command buffer, all down matvecs share a second — vs the per-op path's ~27
/// commit-waits/layer. Returns `None` (caller falls back to per-op) if any expert
/// matvec is a non-inline type. BYTE-IDENTICAL to the per-op path: identical
/// kernels, identical host silu*mul, and routed experts accumulated in ascending-e
/// order (matching the per-op `needed` BTreeSet — float adds are non-associative).
///
/// `resident`: return the output as a GPU buffer with the cb committed-but-not-waited
/// (requires the DS4_MOE_CHAIN path, which has no host dependency inside the MoE).
#[allow(clippy::too_many_arguments)]
fn try_moe_decode_batched(
    d: &MetalDispatcher,
    x: &[f32],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    inds: &[usize],
    scores: &[f32],
    resident: bool,
) -> Result<Option<MoeOut>> {
    use crate::deferred::{DeferredBuf, GlmIqKind};
    let hidden = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let n_exp = cfg.n_routed_experts;
    let gate_name = gguf_name(layer, "moe_gate_exps");
    let up_name = gguf_name(layer, "moe_up_exps");
    let down_name = gguf_name(layer, "moe_down_exps");

    // Sort (expert, score) ascending by expert id so host accumulation matches the
    // per-op path's BTreeSet order.
    let mut order: Vec<(usize, f32)> = inds.iter().copied().zip(scores.iter().copied()).collect();
    order.sort_by_key(|&(e, _)| e);

    struct Exp<'a> {
        gb: &'a [u8],
        gk: GlmIqKind,
        ub: &'a [u8],
        uk: GlmIqKind,
        db: &'a [u8],
        dk: GlmIqKind,
        sc: f32,
    }
    let mut exps: Vec<Exp> = Vec::with_capacity(order.len());
    for &(e, sc) in &order {
        let (gb, gtt, _) = g.raw_expert(&gate_name, e, n_exp)?;
        let (ub, utt, _) = g.raw_expert(&up_name, e, n_exp)?;
        let (db, dtt, _) = g.raw_expert(&down_name, e, n_exp)?;
        let (gk, uk, dk) = match (iq_kind(gtt), iq_kind(utt), iq_kind(dtt)) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => return Ok(None), // tail type → per-op fallback
        };
        exps.push(Exp {
            gb,
            gk,
            ub,
            uk,
            db,
            dk,
            sc,
        });
    }

    // P3: fold the shared expert (Q5_K gate/up + Q6_K down) into the SAME scope as
    // the routed experts — its gate/up join STAGE 1, down joins STAGE 2, removing 3
    // per-op commits/layer. Falls back to per-op (after) only if a shared matvec is
    // a non-inline type. Byte-identical: same kernels + same host silu + shared
    // accumulated AFTER the routed (the per-op order).
    use crate::deferred::BatchScope;
    let inter_sh = inter * cfg.n_shared_experts;
    let shared: Option<(&[u8], _, &[u8], _, &[u8], _)> = if cfg.n_shared_experts > 0 {
        let (sgb, sgtt, _) = g.raw_handle(&gguf_name(layer, "moe_gate_shexp"))?;
        let (sub, sutt, _) = g.raw_handle(&gguf_name(layer, "moe_up_shexp"))?;
        let (sdb, sdtt, _) = g.raw_handle(&gguf_name(layer, "moe_down_shexp"))?;
        if BatchScope::glm_qk_supported(sgtt)
            && BatchScope::glm_qk_supported(sutt)
            && BatchScope::glm_qk_supported(sdtt)
        {
            Some((sgb, sgtt, sub, sutt, sdb, sdtt))
        } else {
            None
        }
    } else {
        None
    };

    let mut scope = d.batch_scope();
    let x_db = scope.upload_f32(x);

    // DS4_MOE_CHAIN — drain BOTH host barriers inside the MoE (ON by default; =0 opts out).
    //
    // The base path below round-trips twice per layer: `commit_wait_read_multi` (gate/up →
    // host silu) and `flush_and_read_multi` (down → host accumulate). Here gate/up write
    // into ONE resident [n_sel·inter] pair → ONE silu dispatch (not 8 — that was the
    // reverted GPU-SiLU wash's 608 tiny dispatches/token) → down writes into ONE
    // [n_sel·hidden] → ONE scatter. Net: zero waits inside the MoE, one flush to return.
    //
    // Feeding is UNCHANGED — per-expert ~1.9MB no-copy slices, the only scheme that
    // survives a non-fitting model. (Measured 2026-07-15: DS4_MOE_INDEXED's gather-compact
    // costs 765ms/token of copy; +DS4_MOE_SHARDBUF's per-tensor no-copy view makes the whole
    // 0.5-3.7GB region resident → 262ms/cb = 52x slower. Both NO-GO.)
    //
    // ⚠ RELAXED, NOT bit-identical: GPU `exp` plus the scatter's fma contraction (see the
    // note above `ds4_kernel_glm_moe_scatter`) put this in the ~1e-7 argmax-stable regime,
    // whereas the base path is bit-exact. Opt-in until that trade is accepted on the live
    // path. Expert ORDER is preserved (scatter accumulates ascending-s over ascending-e
    // `exps`), so only fp contraction differs — not the accumulation order.
    let chain = (resident || ds4_engine::env_flags::flag_enabled("DS4_MOE_CHAIN", true))
        && !(cfg.n_shared_experts > 0 && shared.is_none());
    if chain {
        let n_sel = exps.len();
        // ── COUPLED ARCH Phase 1: bounded GPU expert cache feed (DS4_GLM_EXPERT_CACHE) ──
        // Instead of binding 8 fresh no-copy mmap slices per layer, ensure the selected
        // experts into a per-layer RESIDENT slot cache (copy on miss) and feed via
        // GPU-indexed mul_mv_id over the bounded slot buffer. Correctness-first: keeps the
        // host readback + host ensure + SYNC miss-copy (slower until async-load lands), but
        // proves GPU-indexed bounded feeding is coherent (vs the full-tensor 19-52x thrash).
        let down_all = if glm_expert_cache_on() {
            let selected: Vec<usize> = order.iter().map(|&(e, _)| e).collect();
            let slots = (cfg.num_experts_per_tok as u32 * 2).max(8);
            let slot_ids = GLM_EXPERT_CACHES.with(|cs| -> Result<Vec<i32>> {
                let mut cs = cs.borrow_mut();
                if !cs.contains_key(&layer) {
                    cs.insert(
                        layer,
                        GlmExpertCache::new(
                            d.metal_device(),
                            g,
                            layer,
                            &gate_name,
                            &up_name,
                            &down_name,
                            n_exp,
                            slots,
                        )?,
                    );
                }
                cs.get_mut(&layer)
                    .unwrap()
                    .ensure(g, &gate_name, &up_name, &down_name, n_exp, &selected)
            })?;
            let slot_db = scope.upload_i32(&slot_ids);
            GLM_EXPERT_CACHES.with(|cs| -> Result<DeferredBuf> {
                let cs = cs.borrow();
                let c = cs.get(&layer).unwrap();
                let gate = scope.encode_glm_matvec_iq_id_buf(
                    &c.gate, &x_db, &slot_db, n_sel, hidden, inter, 0, c.gk,
                )?;
                let up = scope.encode_glm_matvec_iq_id_buf(
                    &c.up, &x_db, &slot_db, n_sel, hidden, inter, 0, c.uk,
                )?;
                let act = scope.encode_glm_silu_mul(&gate, &up)?;
                scope.encode_glm_matvec_iq_id_buf(
                    &c.down, &act, &slot_db, n_sel, inter, hidden, inter, c.dk,
                )
            })?
        } else {
            let gate_all = scope.alloc_f32(n_sel * inter);
            let up_all = scope.alloc_f32(n_sel * inter);
            for (i, e) in exps.iter().enumerate() {
                scope.encode_glm_matvec_iq_offs(
                    e.gb,
                    &x_db,
                    0,
                    hidden,
                    &gate_all,
                    i * inter,
                    inter,
                    e.gk,
                )?;
                scope.encode_glm_matvec_iq_offs(
                    e.ub,
                    &x_db,
                    0,
                    hidden,
                    &up_all,
                    i * inter,
                    inter,
                    e.uk,
                )?;
            }
            let act_all = scope.encode_glm_silu_mul(&gate_all, &up_all)?;
            let down_all = scope.alloc_f32(n_sel * hidden);
            for (i, e) in exps.iter().enumerate() {
                scope.encode_glm_matvec_iq_offs(
                    e.db,
                    &act_all,
                    i * inter,
                    inter,
                    &down_all,
                    i * hidden,
                    hidden,
                    e.dk,
                )?;
            }
            down_all
        };
        // sel in ascending-e order (exps is already sorted) → scatter's ascending-s loop
        // reproduces the host path's accumulation order.
        let sel_asc: Vec<f32> = exps.iter().map(|e| e.sc).collect();
        let sel_db = scope.upload_f32(&sel_asc);
        let routed = scope.encode_glm_moe_scatter(&down_all, &sel_db, n_sel, hidden)?;
        // Shared expert rides the SAME scope and is added AFTER the routed sum — the
        // per-op order.
        let out_db = if let Some((sgb, sgtt, sub, sutt, sdb, sdtt)) = shared {
            let sg = scope.encode_glm_matvec_qk(sgb, &x_db, inter_sh, sgtt)?;
            let su = scope.encode_glm_matvec_qk(sub, &x_db, inter_sh, sutt)?;
            let sact = scope.encode_glm_silu_mul(&sg, &su)?;
            let sdown = scope.encode_glm_matvec_qk(sdb, &sact, hidden, sdtt)?;
            scope.encode_glm_vec_add(&routed, &sdown)?
        } else {
            routed
        };
        // RESIDENT: commit WITHOUT waiting and hand the buffer to the next layer's
        // residual add. Safe because the only consumer is the GPU and every cb rides the
        // dispatcher's single `command_queue` (in-order). This is what actually removes
        // the wait — draining the host work alone was measured step-neutral.
        if resident {
            let out_db = out_db.clone();
            return Ok(Some(MoeOut::Resident(out_db, scope.commit_detach())));
        }
        return Ok(Some(MoeOut::Host(scope.flush_and_read(&out_db))));
    }

    // STAGE 1 — every routed expert's gate + up, then the shared gate + up.
    let mut gu: Vec<(DeferredBuf, DeferredBuf)> = Vec::with_capacity(exps.len());
    for e in &exps {
        let gbuf = scope.encode_glm_matvec_iq(e.gb, &x_db, inter, e.gk)?;
        let ubuf = scope.encode_glm_matvec_iq(e.ub, &x_db, inter, e.uk)?;
        gu.push((gbuf, ubuf));
    }
    let sh_gu = if let Some((sgb, sgtt, sub, sutt, _, _)) = shared {
        let gbuf = scope.encode_glm_matvec_qk(sgb, &x_db, inter_sh, sgtt)?;
        let ubuf = scope.encode_glm_matvec_qk(sub, &x_db, inter_sh, sutt)?;
        Some((gbuf, ubuf))
    } else {
        None
    };
    let mut refs: Vec<&DeferredBuf> = Vec::with_capacity(2 * exps.len() + 2);
    for (gb, ub) in &gu {
        refs.push(gb);
        refs.push(ub);
    }
    if let Some((sg, su)) = &sh_gu {
        refs.push(sg);
        refs.push(su);
    }
    let reads = scope.commit_wait_read_multi(&refs);

    // host silu*mul (bit-exact, tiny) → activations.
    let silu = ds4_engine::glm5_ref::silu;

    // STAGE 2 — every routed expert's down, then the shared down.
    let mut downs: Vec<DeferredBuf> = Vec::with_capacity(exps.len());
    for (i, e) in exps.iter().enumerate() {
        let gv = &reads[2 * i];
        let uv = &reads[2 * i + 1];
        let mut act = vec![0.0f32; inter];
        for j in 0..inter {
            act[j] = silu(gv[j]) * uv[j];
        }
        let act_db = scope.upload_f32(&act);
        downs.push(scope.encode_glm_matvec_iq(e.db, &act_db, hidden, e.dk)?);
    }
    let sh_down = if let Some((_, _, _, _, sdb, sdtt)) = shared {
        let si = 2 * exps.len();
        let gv = &reads[si];
        let uv = &reads[si + 1];
        let mut act = vec![0.0f32; inter_sh];
        for j in 0..inter_sh {
            act[j] = silu(gv[j]) * uv[j];
        }
        let act_db = scope.upload_f32(&act);
        Some(scope.encode_glm_matvec_qk(sdb, &act_db, hidden, sdtt)?)
    } else {
        None
    };
    let mut dref: Vec<&DeferredBuf> = downs.iter().collect();
    if let Some(sd) = &sh_down {
        dref.push(sd);
    }
    let dreads = scope.flush_and_read_multi(&dref);

    // accumulate routed in ascending-e order (matches the per-op `needed` loop),
    // then the shared row — exactly the per-op MoE order.
    let mut out = vec![0.0f32; hidden];
    for (i, e) in exps.iter().enumerate() {
        let ye = &dreads[i];
        for j in 0..hidden {
            out[j] += e.sc * ye[j];
        }
    }
    if sh_down.is_some() {
        let ye = &dreads[exps.len()];
        for j in 0..hidden {
            out[j] += ye[j];
        }
    }

    // Shared FALLBACK: shared exists but a matvec is non-inline → per-op (unchanged).
    if cfg.n_shared_experts > 0 && shared.is_none() {
        let sh = swiglu_w_row(
            d,
            g,
            x,
            hidden,
            inter_sh,
            &gguf_name(layer, "moe_gate_shexp"),
            &gguf_name(layer, "moe_up_shexp"),
            &gguf_name(layer, "moe_down_shexp"),
        )?;
        for j in 0..hidden {
            out[j] += sh[j];
        }
    }
    Ok(Some(MoeOut::Host(out)))
}

/// `DS4_GLM_GPU_ROUTER=verify` — encode the GPU router alongside the host one and diff them.
/// Verification only; it does not remove the per-layer sync (that needs the MoE fed from
/// resident ids). Off by default: it costs an extra kernel + an i32 readback per layer.
fn glm_gpu_router_verify() -> bool {
    std::env::var("DS4_GLM_GPU_ROUTER")
        .map(|v| v == "verify")
        .unwrap_or(false)
}

/// Diff `encode_glm_group_select` against `group_expert_select` (the host reference the
/// engine's byte-identity rests on). Reports the FIRST mismatching layer and stays quiet
/// afterwards — a per-layer spew would bury the signal.
fn glm_gpu_router_check(
    layer: usize,
    gates: &[f32],
    e_bias: &[f32],
    cfg: &DefaultsGlm5,
    gpu_inds: &[i32],
    gpu_sel: &[f32],
) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CHECKED: AtomicUsize = AtomicUsize::new(0);
    static MISMATCH: AtomicUsize = AtomicUsize::new(0);
    let (host_inds, host_sel) = ds4_engine::glm5_ref::group_expert_select(
        gates,
        e_bias,
        cfg.num_experts_per_tok,
        cfg.n_group,
        cfg.topk_group,
        cfg.routed_scaling_factor,
        cfg.norm_topk_prob,
    );
    // The host path accumulates experts ascending-e; the kernel sorts in-kernel. Compare in
    // that order or a pure permutation would read as a mismatch.
    let mut host: Vec<(usize, f32)> = host_inds.into_iter().zip(host_sel).collect();
    host.sort_by_key(|&(e, _)| e);
    let mut gpu: Vec<(usize, f32)> = gpu_inds
        .iter()
        .map(|&e| e as usize)
        .zip(gpu_sel.iter().copied())
        .collect();
    gpu.sort_by_key(|&(e, _)| e);
    let n = CHECKED.fetch_add(1, Ordering::Relaxed);
    let ids_ok = host.len() == gpu.len() && host.iter().zip(&gpu).all(|(a, b)| a.0 == b.0);
    // sel is f32 from two different reductions — compare with a tolerance, not bit-equality.
    let max_err = if ids_ok {
        host.iter()
            .zip(&gpu)
            .map(|(a, b)| (a.1 - b.1).abs())
            .fold(0.0f32, f32::max)
    } else {
        f32::INFINITY
    };
    if !ids_ok || max_err > 1e-4 {
        if MISMATCH.fetch_add(1, Ordering::Relaxed) == 0 {
            eprintln!(
                "[glm-gpu-router] MISMATCH layer {layer} (first of possibly many)\n  host: {:?}\n  gpu : {:?}\n  ids_ok={ids_ok} max_sel_err={max_err:.3e}",
                host, gpu
            );
        }
    }
    if n + 1 == 76 {
        let bad = MISMATCH.load(Ordering::Relaxed);
        eprintln!(
            "[glm-gpu-router] first token: {} layer(s) routed, {} MISMATCH — GPU router is {}",
            n + 1,
            bad,
            if bad == 0 {
                "IDENTICAL to the host router"
            } else {
                "NOT usable yet"
            }
        );
    }
}

/// Route one decode token, then run the RESIDENT chained MoE — the output stays in a GPU
/// buffer so the layer emits no wait at all. `None` → caller falls back to `moe_metal`
/// (non-inline expert tail, or a shared expert that is not qk-supported).
fn moe_decode_chained(
    d: &MetalDispatcher,
    x: &[f32],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    router_pre: Option<&[f32]>,
) -> Result<Option<MoeOut>> {
    let e_bias = g.dequant_name(&gguf_name(layer, "moe_router_bias"))?;
    // router_pre = the router logits already folded into the attention scope's flush.
    let gates = match router_pre {
        Some(pre) => pre.to_vec(),
        None => matvec_w_row(
            d,
            g,
            &gguf_name(layer, "moe_router"),
            x,
            cfg.n_routed_experts,
        )?,
    };
    let (inds, scores) = ds4_engine::glm5_ref::group_expert_select(
        &gates,
        &e_bias,
        cfg.num_experts_per_tok,
        cfg.n_group,
        cfg.topk_group,
        cfg.routed_scaling_factor,
        cfg.norm_topk_prob,
    );
    drop(e_bias);
    try_moe_decode_batched(d, x, cfg, g, layer, &inds, &scores, true)
}

// ═══════════════════════════ KV-cache decode (Phase 2d) ════════════════════
//
// GPU-resident twin of `glm5_stream::{decode_step, generate_greedy_kv}`. The
// per-layer full-KV cache (`Glm5KvCache`: kv_latent + k_pe + idx_k per position)
// is shared verbatim with the CPU path — only the arithmetic moves to the GPU.
// Each decode step is a SINGLE-ROW forward that reuses the Step C kernels: the
// past K/V comes from the cache (no recompute), so the decoded argmax sequence
// is byte-faithful to the CPU KV decode (and thus to the recompute oracle).
//
// The Step C `glm_mla_attn`/`glm_indexer_score` kernels are square (`seq×seq`).
// For a decode step at position `pos` (n_kv = pos+1 cached keys, ONE new query),
// we run them with `seq = n_kv` but feed real data only for the last query row
// and a mask that enables only that row; rows 0..n_kv-1 produce discarded
// garbage (their q is zeroed). This reuses the kernels with NO new code and
// keeps the cached K/V as the (n_kv) key axis — exactly the cache payload.

/// Dequant ONLY token `tok`'s embedding row from `token_embd` (P2). The table is
/// `[vocab×hidden]` block-quantized; row `tok` = weights `[tok·hidden .. +hidden]`,
/// which is block-aligned iff `hidden % block_size == 0` (true: hidden=6144, bs=256)
/// → dequant just its `hidden/bs` blocks instead of the whole 3.8 GB table.
fn embed_row(g: &ShardedGguf, tok: usize, hidden: usize) -> Result<Vec<f32>> {
    let name = gguf_name(0, "embed");
    let (bytes, tt, n_elems) = g.raw_handle(&name)?;
    let bs = tt.block_size();
    let ts = tt.type_size();
    if bs == 0 || ts == 0 || hidden % bs != 0 {
        // Fallback: whole-table dequant + slice (non-block-aligned row).
        let all = ds4_engine::glm5_stream::dequant_blocks(tt, bytes, n_elems)?;
        return Ok(all[tok * hidden..tok * hidden + hidden].to_vec());
    }
    let bpr = hidden / bs; // blocks per row
    let start = tok * bpr * ts;
    let end = start + bpr * ts;
    anyhow::ensure!(end <= bytes.len(), "embed_row: tok {tok} out of range");
    ds4_engine::glm5_stream::dequant_blocks(tt, &bytes[start..end], hidden)
}

/// `h_new = h + residual` then `normed = rms(h_new·gamma)`, both in ONE
/// command buffer; returns the RESIDENT `h_new` (for the next residual) and the
/// `normed` read back to host. Bit-identical to host `h[i]+=residual[i]` + rms.
fn residual_then_rms(
    d: &MetalDispatcher,
    h_db: &crate::deferred::DeferredBuf,
    residual: Resid,
    gamma: &[f32],
    eps: f32,
) -> Result<(crate::deferred::DeferredBuf, Vec<f32>)> {
    let mut scope = d.batch_scope();
    let h_new = match residual {
        Resid::Resident(rd) => scope.encode_glm_vec_add(h_db, rd)?,
        Resid::Host(r) => {
            let rd = scope.upload_f32(r);
            scope.encode_glm_vec_add(h_db, &rd)?
        }
    };
    let gd = scope.upload_f32(gamma);
    let normed_db = scope.encode_glm_rms_norm(&h_new, &gd, eps)?;
    let normed = scope.flush_and_read(&normed_db);
    Ok((h_new, normed))
}

/// GPU-RESIDENT KV-cache rings: per-layer `kv_latent` `[cap·kv_lora]` and
/// `k_pe` `[cap·qk_rope]`, written on-GPU at row `pos` each step; absorb/mla read the
/// `[0..n_kv]` prefix resident (no per-step host re-upload). `idx_k` stays host (the
/// indexer is Phase C). Created by the decode caller with `cap >= total positions`.
pub struct Glm5KvCacheGpu {
    kv_latent: Vec<crate::deferred::DeferredBuf>,
    k_pe: Vec<crate::deferred::DeferredBuf>,
    idx_k: Vec<crate::deferred::DeferredBuf>,
    // Decode k_abs/v_abs cache: per-layer resident rings [nh·cap·qk_nope] / [nh·cap·vhd]
    // and how many positions are absorbed into each (lazy fill). Lets decode absorb
    // only NEW positions each step (O(1)) instead of the whole cache (O(n_kv)).
    k_abs: Vec<crate::deferred::DeferredBuf>,
    v_abs: Vec<crate::deferred::DeferredBuf>,
    k_abs_filled: Vec<usize>,
    cap: usize,
    /// Pre-final-norm hidden of the last decode step (h_db + mlp_last) — the MTP
    /// drafter's `h` input. Written by decode_step_metal; empty until first step.
    pub last_h_final: Vec<f32>,
    /// Post-final-norm hidden (rms(h_final, final_norm)) = the lm_head input, for the
    /// MTP-hidden A/B (DS4_MTP_POSTNORM).
    pub last_fnorm: Vec<f32>,
}

impl Glm5KvCacheGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d: &MetalDispatcher,
        n_layers: usize,
        cap: usize,
        kv_lora: usize,
        qk_rope: usize,
        index_head_dim: usize,
        nh: usize,
        qk_nope: usize,
        vhd: usize,
    ) -> Self {
        let zl = vec![0.0f32; cap * kv_lora];
        let zp = vec![0.0f32; cap * qk_rope];
        let zi = vec![0.0f32; cap * index_head_dim];
        // DS4_MLA_LATENT drops the per-head k_abs/v_abs rings entirely (the ~11.3 GB
        // @ctx=3000 that triggers the residency collapse). The latent path never
        // references these buffers, so a 1-element placeholder keeps the field types.
        // DEFAULT ON (see LATENT_DEFAULT_ON note); opt out with DS4_MLA_LATENT=0. All THREE read
        // sites default identically — zero_guard_coverage enforces allocator/consumer agreement.
        let latent_mode = std::env::var("DS4_MLA_LATENT")
            .map(|v| v != "0")
            .unwrap_or(true);
        let (zka, zva) = if latent_mode {
            (vec![0.0f32; 1], vec![0.0f32; 1])
        } else {
            (
                vec![0.0f32; nh * cap * qk_nope],
                vec![0.0f32; nh * cap * vhd],
            )
        };
        let me = Self {
            kv_latent: (0..n_layers).map(|_| d.resident_f32(&zl)).collect(),
            k_pe: (0..n_layers).map(|_| d.resident_f32(&zp)).collect(),
            idx_k: (0..n_layers).map(|_| d.resident_f32(&zi)).collect(),
            k_abs: (0..n_layers).map(|_| d.resident_f32(&zka)).collect(),
            v_abs: (0..n_layers).map(|_| d.resident_f32(&zva)).collect(),
            k_abs_filled: vec![0usize; n_layers],
            cap,
            last_h_final: Vec::new(),
            last_fnorm: Vec::new(),
        };
        // DS4_GLM_PIN_RINGS — pin the per-layer KV rings into the queue's residency set ONCE
        // at allocation. These (kv_latent/k_pe/idx_k/k_abs/v_abs) are the PERSISTENT working
        // set the attention barrier cb binds every token via from_external_buffer — and they
        // were pinned by NEITHER earlier test (dense-pin covers cached_f32_buf weights,
        // scratch-pin covers alloc_f32; rings go through resident_f32, which pins nothing).
        // The attention cb's ~50 ms commit->GPUStart is the last-unexplained per-layer cost;
        // if it is per-submit residency validation of these unpinned rings, pinning them
        // once should drop it. k_abs/v_abs are nh*cap*head_dim (tens of GB total) so this is
        // a real residency commitment — measure the trade. Default off; residency is a hint,
        // decode stays byte-identical.
        // DEFAULT ON (small rings): with DS4_MLA_LATENT default-on the ~40 GB k_abs/v_abs rings
        // are gone, and the residual attention-cb PRE is per-submit validation of the ~700 MB
        // kv_latent/k_pe/idx_k rings. Pinning THOSE once is safe (no over-commit) and stacks on
        // latent: MEASURED PRE 21.3->17.5 ms, wall 4063->3536 ms/tok (~1.15x), coherent. A
        // residency pin is numerically inert (does not touch compute), so no correctness risk
        // at this size. Opt out with DS4_GLM_PIN_RINGS=0.
        // ⚠ DS4_GLM_PIN_RINGS=all ALSO pins the ~40 GB k_abs/v_abs (nh*cap*head_dim) — that
        // OVER-COMMITS residency and BREAKS the output (streaming expert pages get evicted).
        // =all is attribution-ONLY (it measured the PRE ceiling: 44.6->16.5 ms); never ship it.
        let pin_rings = std::env::var("DS4_GLM_PIN_RINGS").ok();
        if pin_rings.as_deref().map(|v| v != "0").unwrap_or(true) {
            let big = pin_rings.as_deref() == Some("all");
            let mut bufs: Vec<&metal::Buffer> = Vec::new();
            let mut sets: Vec<&Vec<crate::deferred::DeferredBuf>> =
                vec![&me.kv_latent, &me.k_pe, &me.idx_k];
            if big {
                sets.push(&me.k_abs);
                sets.push(&me.v_abs);
            }
            for v in sets {
                for db in v {
                    bufs.push(db.buffer());
                }
            }
            d.glm_slab_pin_resident(&bufs);
        }
        me
    }

    /// Ring accessors (for the batched-prefill parity gate).
    pub fn kv_latent_ring(&self, l: usize) -> &crate::deferred::DeferredBuf {
        &self.kv_latent[l]
    }
    pub fn k_pe_ring(&self, l: usize) -> &crate::deferred::DeferredBuf {
        &self.k_pe[l]
    }
    pub fn idx_k_ring(&self, l: usize) -> &crate::deferred::DeferredBuf {
        &self.idx_k[l]
    }
}

/// One GPU KV-cache decode step. Processes `tok` at position `cache.n_pos`,
/// appends its KV to every layer cache, returns the next-token logits `[vocab]`.
pub fn decode_step_metal(
    tok: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    d: &MetalDispatcher,
    cache: &mut Glm5KvCache,
    gpu: &mut Glm5KvCacheGpu,
) -> Result<Vec<f32>> {
    let hidden = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let pos = cache.n_pos;

    let _t_step = std::time::Instant::now();
    glm_prof_reset();

    let _t_embed = std::time::Instant::now();
    // P2 + Phase A: gather token `tok`'s embedding row and keep it GPU-RESIDENT as the
    // residual carrier `h_db`, threaded across all layers — the residual adds (h +=
    // attn_out, h += mlp) run on the GPU (vec_add) folded into the rms scopes, and the
    // input RMS-norm folds into the attention front scope (−1 commit/layer).
    let mut h_db = d.resident_f32(&embed_row(g, tok, hidden)?);
    let embed_ms = _t_embed.elapsed().as_secs_f64() * 1000.0;

    let n_transformer = cache.layers.len();
    let mut prev_topk: Option<Vec<usize>> = None;
    // Previous layer's MLP output (this layer's residual). Under DS4_MOE_CHAIN it stays
    // RESIDENT: the MoE's cb is committed-but-not-waited and its buffer feeds the next
    // layer's residual add directly, so the MoE contributes ZERO waits/layer. The base
    // path reads it back to the host purely to upload it again one op later.
    let mut mlp_prev: Option<MoeOut> = None;
    // Detached (committed, un-waited) MoE cbs — waited once at the end of the step so a
    // GPU fault still surfaces instead of being swallowed.
    let mut detached_cbs: Vec<metal::CommandBuffer> = Vec::new();
    let chain_resident = ds4_engine::env_flags::flag_enabled("DS4_MOE_CHAIN", true);
    let dprof = std::env::var("DS4_DECODE_PROF")
        .map(|v| v != "0")
        .unwrap_or(false);
    let (mut t_attn, mut t_mlp) = (0.0f64, 0.0f64);
    for layer in 0..n_transformer {
        let w_in = g.dequant_name(&gguf_name(layer, "input_layernorm"))?;
        let w_pln = g.dequant_name(&gguf_name(layer, "post_attention_layernorm"))?;
        // attention now folds BOTH norms + both residuals: it returns h_after (=
        // h_db + mlp_prev + attn_out, resident) and pln = rms(h_after·γ_pln), so the
        // post-attn residual + post-norm ride the absorb/mla/o_proj scope (Phase D).
        let _ta = std::time::Instant::now();
        let resid = mlp_prev.as_ref().map(|m| match m {
            MoeOut::Host(v) => Resid::Host(v.as_slice()),
            MoeOut::Resident(db, _) => Resid::Resident(db),
        });
        let (h_after, pln, topk, router_pre) = attention_decode_step_metal(
            d,
            &h_db,
            resid,
            &w_in,
            &w_pln,
            pos,
            cfg,
            g,
            layer,
            cfg.indexer_types[layer],
            prev_topk.as_ref(),
            &mut cache.layers[layer],
            &gpu.kv_latent[layer],
            &gpu.k_pe[layer],
            &gpu.idx_k[layer],
            &gpu.k_abs[layer],
            &gpu.v_abs[layer],
            gpu.cap,
            &mut gpu.k_abs_filled[layer],
        )?;
        if dprof {
            t_attn += _ta.elapsed().as_secs_f64();
        }
        drop(w_in);
        drop(w_pln);
        if let Some(tk) = topk {
            prev_topk = Some(tk);
        }
        h_db = h_after;

        let _tm = std::time::Instant::now();
        let mlp_out = if layer < cfg.first_k_dense_replace {
            MoeOut::Host(swiglu_w_row(
                d,
                g,
                &pln,
                hidden,
                cfg.intermediate_size,
                &gguf_name(layer, "ffn_gate"),
                &gguf_name(layer, "ffn_up"),
                &gguf_name(layer, "ffn_down"),
            )?)
        } else if chain_resident {
            // router_pre = router logits folded into the attention scope's flush.
            match moe_decode_chained(d, &pln, cfg, g, layer, router_pre.as_deref())? {
                Some(MoeOut::Resident(db, cbs)) => {
                    detached_cbs.extend(cbs);
                    MoeOut::Resident(db, Vec::new())
                }
                // Non-inline expert tail → the chained path declines; fall back.
                _ => MoeOut::Host(moe_metal(d, &pln, 1, cfg, g, layer, router_pre.as_deref())?),
            }
        } else {
            MoeOut::Host(moe_metal(d, &pln, 1, cfg, g, layer, router_pre.as_deref())?)
        };
        if dprof {
            t_mlp += _tm.elapsed().as_secs_f64();
        }
        mlp_prev = Some(mlp_out);
    }
    if dprof {
        eprintln!("[decode-prof] attn {t_attn:.2}s mlp {t_mlp:.2}s (nt={n_transformer})");
    }
    cache.n_pos += 1;

    // final: h_final = h_db + last MLP residual; fnorm = rms(h_final, final_norm).
    let w_fn = g.dequant_name(&gguf_name(0, "final_norm"))?;
    let mlp_last = mlp_prev.expect("decode: at least one transformer layer");
    let resid_last = match &mlp_last {
        MoeOut::Host(v) => Resid::Host(v.as_slice()),
        MoeOut::Resident(db, _) => Resid::Resident(db),
    };
    let (_h_final, fnorm) = residual_then_rms(d, &h_db, resid_last, &w_fn, cfg.rms_norm_eps)?;
    // `residual_then_rms` read fnorm back, so every earlier cb on the queue has completed.
    // Waiting the detached MoE cbs here is therefore ~free, and it restores the fault
    // detection that committing without waiting would otherwise drop.
    for cb in &detached_cbs {
        cb.wait_until_completed();
    }
    detached_cbs.clear();
    // MTP drafter's hidden inputs — captured ONLY when the (blocked, env-gated) MTP
    // harness runs; the default decode path skips the readback/clone entirely.
    if ds4_engine::env_flags::flag_enabled("DS4_MTP_ACCEPT", false) {
        gpu.last_h_final = d.read_resident_f32(&_h_final, hidden);
        gpu.last_fnorm = fnorm.clone();
    }
    drop(w_fn);
    let _t_lm = std::time::Instant::now();
    let logits = matvec_w_row(d, g, &gguf_name(0, "lm_head"), &fnorm, vocab)?;
    let lmhead_ms = _t_lm.elapsed().as_secs_f64() * 1000.0;

    if glm_prof_on() {
        let step_ms = _t_step.elapsed().as_secs_f64() * 1000.0;
        let (read_ms, deq_ms, bytes, calls) = glm_prof_report();
        let (gpu_ms, gpu_calls) = glm_prof_gpu();
        let (alloc_ms, upload_ms, readback_ms) = ds4_engine::glm5_stream::glm_prof_bufmgmt();
        let glue_ms = (step_ms - read_ms - deq_ms - gpu_ms).max(0.0);
        let other_ms = (glue_ms - alloc_ms - upload_ms - readback_ms).max(0.0);
        eprintln!(
            "[glm-prof] step={step_ms:.0}ms = READ {read_ms:.0} + DEQUANT {deq_ms:.0} + GPU-dispatch {gpu_ms:.0}({gpu_calls}w@{:.1}ms) + host-glue {glue_ms:.0}[alloc {alloc_ms:.0} + upload {upload_ms:.0} + readback {readback_ms:.0} + other {other_ms:.0}]",
            gpu_ms / gpu_calls.max(1) as f64,
        );
        eprintln!(
            "[glm-prof]   embed-dequant={embed_ms:.0}ms  lm_head={lmhead_ms:.0}ms  (both = single ops/token)"
        );
        eprintln!("[glm-prof]   --- GPU-dispatch by op (traced commits; batched MoE gate/up stage not traced → in 'other') ---");
        for (label, count, ms) in ds4_engine::glm5_stream::glm_prof_gpu_breakdown()
            .iter()
            .take(12)
        {
            eprintln!("[glm-prof]   {ms:>7.0}ms  {count:>5}w  {label}");
        }
        let (fc_n, fc_b) = d.glm_f32_cache_bytes();
        eprintln!(
            "[glm-prof]   f32-weight-cache: {fc_n} tensors, {:.1} GB resident (dense+lm_head+k_b/v_b as f32)",
            fc_b as f64 / 1e9
        );
        let (eh, em, eb, en) = d.glm_expert_lru_stats();
        eprintln!(
            "[glm-prof] expert-lru: {eh} hits / {em} miss ({:.0}% hit), {en} resident, {:.1} GB",
            100.0 * eh as f64 / (eh + em).max(1) as f64,
            eb as f64 / 1e9,
        );
    }
    // DS4_DRAIN_TRACE=1 — dump this token's host-barrier (flush_and_read*) commit-and-waits
    // by call site, so the chaining work targets the sites that actually dominate the 265
    // barriers/token (vs DS4-Flash's 1.25). Gated; zero cost otherwise.
    crate::deferred::drain_trace_dump_and_reset(&format!("glm pos={pos}"));
    Ok(logits)
}

/// GPU single-position attention against the growing cache. Mirrors
/// `glm5_stream::attention_decode_step` but runs the projections / RoPE / MLA
/// softmax on the Metal GPU. `x` is the new token's RMS-normed hidden `[hidden]`
/// at absolute position `pos`.
#[allow(clippy::too_many_arguments)]
fn attention_decode_step_metal(
    d: &MetalDispatcher,
    h_db: &crate::deferred::DeferredBuf,
    residual: Option<Resid>,
    w_in: &[f32],
    w_pln: &[f32],
    pos: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    layer_type: LayerType,
    prev_topk: Option<&Vec<usize>>,
    kv: &mut LayerKv,
    kv_latent_ring: &crate::deferred::DeferredBuf,
    k_pe_ring: &crate::deferred::DeferredBuf,
    idx_k_ring: &crate::deferred::DeferredBuf,
    k_abs_ring: &crate::deferred::DeferredBuf,
    v_abs_ring: &crate::deferred::DeferredBuf,
    cap: usize,
    k_abs_filled: &mut usize,
) -> Result<(
    crate::deferred::DeferredBuf,
    Vec<f32>,
    Option<Vec<usize>>,
    Option<Vec<f32>>,
)> {
    // Returns (h_after RESIDENT, pln = rms(h_after·γ_pln), topk, router_pre = the MoE
    // router logits computed in the attention scope (folded, no extra commit) — None
    // for dense layers or the unfolded >2048 path).
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_nope = cfg.qk_nope_head_dim;
    let qk_rope = cfg.qk_rope_head_dim;
    let qhd = cfg.q_head_dim();
    let kv_lora = cfg.kv_lora_rank;
    let vhd = cfg.v_head_dim;
    let scale = (qhd as f32).powf(-0.5);
    let theta = cfg.rope_theta;

    // Phase A+B FRONT: fold the prev-layer MLP residual + input RMS-norm + the q/kv
    // projections + the kv-chain into ONE command buffer. Produces h_in resident, reads
    // back xin/q/qr, and writes the new kv_latent + k_pe rows ON-GPU into the resident
    // rings at position `pos` (no host round-trip). Interleaved rope only.
    debug_assert!(matches!(cfg.rope_convention, RopeConvention::Interleaved));
    let w_kvan = g.dequant_name(&gguf_name(layer, "kv_a_layernorm"))?;
    let n_kv = pos + 1;
    use crate::deferred::DeferredBuf;
    // k_b/v_b/o_proj handles + per-head absorb strides — needed by the fold decision
    // AND both attention paths. k_get(dd,l,hh)=dd+l·kd0+hh·kd0·kd1; v_get analogous.
    let kb_name = gguf_name(layer, "k_b");
    let vb_name = gguf_name(layer, "v_b");
    let kb_dims = g.handle(&kb_name).unwrap().dims.clone();
    let vb_dims = g.handle(&vb_name).unwrap().dims.clone();
    let (kd0, kd1) = (kb_dims[0] as usize, kb_dims[1] as usize);
    let (vd0, vd1) = (vb_dims[0] as usize, vb_dims[1] as usize);
    let (kb_b, kb_tt, _) = g.raw_handle(&kb_name)?;
    let (vb_b, vb_tt, _) = g.raw_handle(&vb_name)?;
    let o_name = gguf_name(layer, "o_proj");
    let (o_b, o_tt, _) = g.raw_handle(&o_name)?;
    let o_inline = crate::deferred::BatchScope::glm_qk_supported(o_tt);
    let q8 = ds4_engine::gguf::GgmlType::Q8_0;
    let cache_on = std::env::var("DS4_KABS_CACHE")
        .map(|v| v != "0")
        .unwrap_or(true);
    // DS4_MLA_LATENT: absorb-into-QUERY latent MLA (drops the per-head k_abs/v_abs
    // rings; see the design notes Step A1). Numerically a reassociation
    // of the row-MLA path; footprint 11.3 GB → ~0.32 GB @ctx=3000.
    // DEFAULT ON (see LATENT_DEFAULT_ON note); opt out with DS4_MLA_LATENT=0. All THREE read
    // sites default identically — zero_guard_coverage enforces allocator/consumer agreement.
    let latent_mode = std::env::var("DS4_MLA_LATENT")
        .map(|v| v != "0")
        .unwrap_or(true);

    // FRONT+ATTENTION FOLD (sub-2048 + Q8 k_b/v_b + inline o_proj + cache on): the
    // indexer is inactive so the front's xin/qr are unused on host — encode the front
    // AND the cache-attention into ONE command buffer (front ring writes precede the
    // absorb reads in submission order → same values), flushing ONCE (pln) instead of
    // twice. Byte-identical; saves 1 commit_wait bubble/layer. DS4_FRONT_FOLD=0 opts out.
    let fold = n_kv <= cfg.index_topk
        && kb_tt == q8
        && vb_tt == q8
        && o_inline
        && cache_on
        && std::env::var("DS4_FRONT_FOLD")
            .map(|v| v != "0")
            .unwrap_or(true);
    if fold {
        let filled0 = *k_abs_filled;
        let scope = d.batch_scope();
        let (h_in_db, _xin, q_db, _qr) = encode_front_scoped(
            &scope,
            g,
            layer,
            h_db,
            residual,
            w_in,
            &w_kvan,
            cfg.rms_norm_eps,
            pos,
            theta,
            kv_lora,
            qk_rope,
            cfg.q_lora_rank,
            nh * qhd,
            kv_lora + qk_rope,
            kv_latent_ring,
            k_pe_ring,
            idx_k_ring,
            cfg.index_head_dim,
        )?;
        let kpe = DeferredBuf::from_external_buffer(k_pe_ring.buffer().clone(), n_kv * qk_rope);
        let (qn_db, qp_db) =
            scope.encode_glm_q_split(&q_db, nh, qhd, qk_nope, qk_rope, 1, pos, theta)?;
        let out_db = if latent_mode {
            // Absorb-into-QUERY: fold W_UK into Q (qk_low) + attend in the head-shared
            // latent space + apply W_UV — the per-head k_abs/v_abs rings are never touched.
            let latent_full =
                DeferredBuf::from_external_buffer(kv_latent_ring.buffer().clone(), n_kv * kv_lora);
            let qk_low = scope.encode_glm_qk_lowrank(kb_b, &qn_db, nh, kv_lora, qk_nope)?;
            scope.encode_glm_mla_attn_latent(
                &qk_low,
                &qp_db,
                &latent_full,
                &kpe,
                vb_b,
                n_kv,
                nh,
                kv_lora,
                qk_rope,
                vhd,
                scale,
            )?
        } else {
            let latent_db =
                DeferredBuf::from_external_buffer(kv_latent_ring.buffer().clone(), n_kv * kv_lora);
            let count = n_kv - filled0;
            if count > 0 {
                scope.encode_glm_absorb_q8_0_into(
                    kb_b,
                    &latent_db,
                    k_abs_ring,
                    kv_lora,
                    qk_nope,
                    count,
                    nh,
                    1,
                    kd0,
                    kd0 * kd1,
                    filled0,
                    cap,
                    filled0,
                )?;
                scope.encode_glm_absorb_q8_0_into(
                    vb_b,
                    &latent_db,
                    v_abs_ring,
                    kv_lora,
                    vhd,
                    count,
                    nh,
                    vd0,
                    1,
                    vd0 * vd1,
                    filled0,
                    cap,
                    filled0,
                )?;
            }
            let ka =
                DeferredBuf::from_external_buffer(k_abs_ring.buffer().clone(), nh * cap * qk_nope);
            let va = DeferredBuf::from_external_buffer(v_abs_ring.buffer().clone(), nh * cap * vhd);
            scope.encode_glm_mla_attn_row(
                &qn_db, &qp_db, &ka, &va, &kpe, n_kv, nh, qk_nope, qk_rope, vhd, scale, cap,
            )?
        };
        let attn_db = scope.encode_glm_matvec_qk_view(o_b, &out_db, 0, nh * vhd, hidden, o_tt)?;
        let h_after = scope.encode_glm_vec_add(&h_in_db, &attn_db)?;
        let wpln_db = scope.upload_f32(w_pln);
        let pln_db = scope.encode_glm_rms_norm(&h_after, &wpln_db, cfg.rms_norm_eps)?;
        // NOTE: DS4_GLM_UNFUSE_ROUTER (un-fuse the router readback into a minimal router-only
        // cb) was tried here and was a measured NULL — the router cb still WAITS for the
        // detached attention it reads pln_db from, so slicing the fused cb only MOVES the ~44 ms
        // PRE, it does not remove it. Reverted (kept only in git history / memory) rather than
        // leave an unguarded generation-feeding readback on the production surface. The real
        // attention-PRE fix is DS4_MLA_LATENT (default on) dropping the k_abs/v_abs rings.
        // ROUTER FOLD (MoE layers): the router logits = pln·router_w ride THIS scope's
        // flush instead of a separate matvec commit in moe_metal. Byte-identical (same
        // router weight + matvec kernel). Dense layers (< first_k_dense_replace) skip it.
        let router_pre = if layer >= cfg.first_k_dense_replace {
            let router_db =
                encode_router_in_scope(&scope, g, layer, &pln_db, cfg.n_routed_experts)?;
            // DS4_GLM_GPU_ROUTER=verify — STEP 1 of removing the per-layer router readback.
            //
            // The readback exists ONLY so the host can run `group_expert_select` and bind the
            // chosen experts' weight slices. antirez never syncs here: his routing stays on the
            // GPU (argsort → topk_mask → router_finalize) and `mul_mv_id`/`slots6` consume the
            // resident ids, which is why he does ~1 host sync/token where we do 75
            // (~33.5 ms × 75 ≈ 2500 ms of a 3121 ms step on his file — the 26.7% gpu-busy).
            //
            // `encode_glm_group_select` already implements that kernel (in-kernel ascending-e
            // sort = the byte-identity order) and has never had a caller. Before it can replace
            // the host router it must be proven to select IDENTICALLY — this mode encodes it,
            // reads it back ALONGSIDE the existing readback (so it costs nothing and changes
            // nothing), and diffs it against the host result. Verification only: it does NOT
            // remove the sync. Removing it needs the MoE fed from resident ids (slots6) — that
            // is one change with this, not two, which is why 6 half-ports hit the feeding wall.
            if glm_gpu_router_verify() {
                let e_bias = g.dequant_name(&gguf_name(layer, "moe_router_bias"))?;
                let bias_db = scope.upload_f32(&e_bias);
                let (inds_db, sel_db) = scope.encode_glm_group_select(
                    &router_db,
                    &bias_db,
                    cfg.num_experts_per_tok,
                    cfg.n_group,
                    cfg.topk_group,
                    cfg.routed_scaling_factor,
                    cfg.norm_topk_prob,
                )?;
                let mut reads = scope.flush_and_read_multi(&[&pln_db, &router_db, &sel_db]);
                let gpu_sel = reads.pop().unwrap();
                let router = reads.pop().unwrap();
                let pln = reads.pop().unwrap();
                let gpu_inds = d.read_resident_i32(&inds_db, cfg.num_experts_per_tok);
                glm_gpu_router_check(layer, &router, &e_bias, cfg, &gpu_inds, &gpu_sel);
                *k_abs_filled = n_kv;
                let _ = &kv.idx_k;
                return Ok((h_after, pln, None, Some(router)));
            }
            let mut reads = scope.flush_and_read_multi(&[&pln_db, &router_db]);
            let router = reads.pop().unwrap();
            let pln = reads.pop().unwrap();
            (pln, Some(router))
        } else {
            (scope.flush_and_read(&pln_db), None)
        };
        *k_abs_filled = n_kv;
        let _ = &kv.idx_k; // idx_k lives in the ring (written by the front); host field unused
        return Ok((h_after, router_pre.0, None, router_pre.1));
    }

    // Unfolded path (>2048, non-Q8, or non-inline o_proj): front flushes (the indexer
    // needs xin/qr on host), then indexer, then a separate attention scope.
    let (h_in_db, xin, q, qr) = attn_proj_front_batched(
        d,
        g,
        layer,
        h_db,
        residual,
        w_in,
        &w_kvan,
        cfg.rms_norm_eps,
        pos,
        theta,
        kv_lora,
        qk_rope,
        cfg.q_lora_rank,
        nh * qhd,
        kv_lora + qk_rope,
        kv_latent_ring,
        k_pe_ring,
        idx_k_ring,
        cfg.index_head_dim,
    )?;
    drop(w_kvan);
    let x = &xin;
    let topk_used = indexer_decode_step_metal(
        d, x, &qr, pos, cfg, g, layer, layer_type, prev_topk, kv, idx_k_ring, true,
    )?;
    let sel_sorted: Option<Vec<i32>> = topk_used.as_ref().map(|tk| {
        let mut s: Vec<i32> = tk.iter().map(|&t| t as i32).collect();
        s.sort_unstable();
        s
    });
    let seq_eff = sel_sorted.as_ref().map(|s| s.len()).unwrap_or(n_kv);
    let latent_db_resident =
        DeferredBuf::from_external_buffer(kv_latent_ring.buffer().clone(), n_kv * kv_lora);
    let kpe_db_resident =
        DeferredBuf::from_external_buffer(k_pe_ring.buffer().clone(), n_kv * qk_rope);
    // k_abs/v_abs CACHE (None/sub-2048 path, Q8_0 k_b/v_b): absorb only the NEW
    // positions [filled..n_kv) into the resident cap-strided rings; the MLA reads the
    // rings (k_stride=cap). O(1)/step instead of re-absorbing the whole cache. The
    // gather (>2048) and non-Q8 paths keep the fresh recompute.
    let use_cache = !latent_mode
        && sel_sorted.is_none()
        && kb_tt == q8
        && vb_tt == q8
        && std::env::var("DS4_KABS_CACHE")
            .map(|v| v != "0")
            .unwrap_or(true);
    let filled0 = *k_abs_filled;
    let (h_after_db, pln) = {
        let mut scope = d.batch_scope();
        // q-split with n_kv=1 → compact ROW q (`[nh·qk_nope]`/`[nh·qk_rope]`).
        let (qn_db, qp_db) =
            scope.encode_glm_q_split(&q, nh, qhd, qk_nope, qk_rope, 1, pos, theta)?;
        let out_db = if latent_mode {
            // Absorb-into-QUERY over the DSA-selected (or full) HEAD-SHARED latent —
            // no per-head k_abs/v_abs materialization. seq_eff == n_kv when no selection.
            let (latent_for_mla, kpe_for_mla) = match &sel_sorted {
                Some(sel) => {
                    let idx_db = scope.upload_i32(sel);
                    let ls = scope.encode_glm_row_gather(
                        &latent_db_resident,
                        &idx_db,
                        seq_eff,
                        kv_lora,
                    )?;
                    let ks =
                        scope.encode_glm_row_gather(&kpe_db_resident, &idx_db, seq_eff, qk_rope)?;
                    (ls, ks)
                }
                None => (latent_db_resident.clone(), kpe_db_resident.clone()),
            };
            let qk_low = scope.encode_glm_qk_lowrank(kb_b, &qn_db, nh, kv_lora, qk_nope)?;
            scope.encode_glm_mla_attn_latent(
                &qk_low,
                &qp_db,
                &latent_for_mla,
                &kpe_for_mla,
                vb_b,
                seq_eff,
                nh,
                kv_lora,
                qk_rope,
                vhd,
                scale,
            )?
        } else {
            let (k_abs, v_abs, kpe_for_mla, k_stride_mla) = if use_cache {
                let count = seq_eff - filled0; // seq_eff == n_kv here
                if count > 0 {
                    scope.encode_glm_absorb_q8_0_into(
                        kb_b,
                        &latent_db_resident,
                        k_abs_ring,
                        kv_lora,
                        qk_nope,
                        count,
                        nh,
                        1,
                        kd0,
                        kd0 * kd1,
                        filled0,
                        cap,
                        filled0,
                    )?;
                    scope.encode_glm_absorb_q8_0_into(
                        vb_b,
                        &latent_db_resident,
                        v_abs_ring,
                        kv_lora,
                        vhd,
                        count,
                        nh,
                        vd0,
                        1,
                        vd0 * vd1,
                        filled0,
                        cap,
                        filled0,
                    )?;
                }
                let ka = DeferredBuf::from_external_buffer(
                    k_abs_ring.buffer().clone(),
                    nh * cap * qk_nope,
                );
                let va =
                    DeferredBuf::from_external_buffer(v_abs_ring.buffer().clone(), nh * cap * vhd);
                (ka, va, kpe_db_resident.clone(), cap)
            } else {
                let (latent_for_absorb, kpe_for_mla) = match &sel_sorted {
                    Some(sel) => {
                        let idx_db = scope.upload_i32(sel);
                        let latent_sel = scope.encode_glm_row_gather(
                            &latent_db_resident,
                            &idx_db,
                            seq_eff,
                            kv_lora,
                        )?;
                        let kpe_sel = scope.encode_glm_row_gather(
                            &kpe_db_resident,
                            &idx_db,
                            seq_eff,
                            qk_rope,
                        )?;
                        (latent_sel, kpe_sel)
                    }
                    None => (latent_db_resident.clone(), kpe_db_resident.clone()),
                };
                let latent_db = &latent_for_absorb;
                let k_abs = if kb_tt == q8 {
                    scope.encode_glm_absorb_q8_0(
                        kb_b,
                        latent_db,
                        kv_lora,
                        qk_nope,
                        seq_eff,
                        nh,
                        1,
                        kd0,
                        kd0 * kd1,
                    )?
                } else {
                    scope.encode_glm_absorb_cached(
                        &kb_name,
                        || g.dequant_name(&kb_name),
                        latent_db,
                        kv_lora,
                        qk_nope,
                        seq_eff,
                        nh,
                        1,
                        kd0,
                        kd0 * kd1,
                    )?
                };
                let v_abs = if vb_tt == q8 {
                    scope.encode_glm_absorb_q8_0(
                        vb_b,
                        latent_db,
                        kv_lora,
                        vhd,
                        seq_eff,
                        nh,
                        vd0,
                        1,
                        vd0 * vd1,
                    )?
                } else {
                    scope.encode_glm_absorb_cached(
                        &vb_name,
                        || g.dequant_name(&vb_name),
                        latent_db,
                        kv_lora,
                        vhd,
                        seq_eff,
                        nh,
                        vd0,
                        1,
                        vd0 * vd1,
                    )?
                };
                (k_abs, v_abs, kpe_for_mla, seq_eff)
            };
            // Single-row MLA over `seq_eff` columns, no mask (k_stride selects contiguous
            // vs the cap-strided cache ring).
            scope.encode_glm_mla_attn_row(
                &qn_db,
                &qp_db,
                &k_abs,
                &v_abs,
                &kpe_for_mla,
                seq_eff,
                nh,
                qk_nope,
                qk_rope,
                vhd,
                scale,
                k_stride_mla,
            )?
        };
        // o_proj reads the row output directly (offset 0) → post-attn residual
        // (h_after = h_in + attn_out) → post-norm pln = rms(h_after·γ_pln), ALL in this scope.
        if o_inline {
            let attn_db =
                scope.encode_glm_matvec_qk_view(o_b, &out_db, 0, nh * vhd, hidden, o_tt)?;
            let h_after = scope.encode_glm_vec_add(&h_in_db, &attn_db)?;
            let wpln_db = scope.upload_f32(w_pln);
            let pln_db = scope.encode_glm_rms_norm(&h_after, &wpln_db, cfg.rms_norm_eps)?;
            let pln = scope.flush_and_read(&pln_db);
            (h_after, pln)
        } else {
            // non-inline o_proj (never in this model): per-op o_proj then a 2nd scope.
            let out = scope.flush_and_read(&out_db);
            let attn_out = matvec_w_row(d, g, &o_name, &out, hidden)?;
            residual_then_rms(d, &h_in_db, Resid::Host(&attn_out), w_pln, cfg.rms_norm_eps)?
        }
    };
    if use_cache {
        *k_abs_filled = seq_eff;
    }
    // Unfolded path: moe_metal computes the router itself (router_pre = None).
    Ok((h_after_db, pln, topk_used, None))
}

/// Encode the MoE router matvec (gate logits = `pln·router_w`) INTO a scope, so it
/// rides the attention scope's flush instead of a standalone commit in moe_metal.
fn encode_router_in_scope(
    scope: &crate::deferred::BatchScope,
    g: &ShardedGguf,
    layer: usize,
    pln_db: &crate::deferred::DeferredBuf,
    n_exp: usize,
) -> Result<crate::deferred::DeferredBuf> {
    use crate::deferred::BatchScope;
    let router_name = gguf_name(layer, "moe_router");
    let (rb, rtt, rn) = g.raw_handle(&router_name)?;
    if BatchScope::glm_qk_supported(rtt) {
        scope.encode_glm_matvec_qk(rb, pln_db, n_exp, rtt)
    } else {
        let w = scope.glm_weight_f32_cached(&router_name, || {
            ds4_engine::glm5_stream::dequant_blocks(rtt, rb, rn)
        })?;
        scope.encode_glm_matvec_f32(&w, pln_db, n_exp)
    }
}

/// RoPE a single `[vec_dim]` row at `pos` (GPU when Interleaved).
fn rope_one(
    d: &MetalDispatcher,
    cfg: &DefaultsGlm5,
    v: &[f32],
    pos: usize,
    vec_dim: usize,
    rope_dim: usize,
    theta: f32,
) -> Result<Vec<f32>> {
    let positions = [pos as i32];
    Ok(match cfg.rope_convention {
        RopeConvention::Interleaved => {
            d.glm_rope_interleaved(v, &positions, vec_dim, rope_dim, theta)?
        }
        RopeConvention::Neox => cpu_rope_neox(v, &positions, vec_dim, rope_dim, theta),
    })
}

/// GPU indexer top-k for the new query over the full cached idx_k. Appends the
/// new token's RoPE'd+normed idx_k to `kv.idx_k`; returns the selected positions
/// for the new query (or `None` when inactive). Mirrors
/// `glm5_stream::indexer_decode_step`.
#[allow(clippy::too_many_arguments)]
fn indexer_decode_step_metal(
    d: &MetalDispatcher,
    x: &[f32],
    qr: &[f32],
    pos: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    layer_type: LayerType,
    prev_topk: Option<&Vec<usize>>,
    kv: &mut LayerKv,
    idx_k_ring: &crate::deferred::DeferredBuf,
    skip_chain: bool,
) -> Result<Option<Vec<usize>>> {
    let _ = &kv.idx_k; // (idx_k now lives in the resident ring; host field unused)
    let n_kv = pos + 1;
    let hd = cfg.index_head_dim;
    let theta = cfg.rope_theta;
    let rope_dim = cfg.qk_rope_head_dim.min(hd);

    // idx_k chain: k_lin = wk·x; k_normed = layer_norm(k_lin·γ+β); k_new =
    // rope(k_normed) → idx_k ring at row `pos`. In DECODE this now rides the front
    // scope (skip_chain=true); PREFILL still runs it here per row.
    debug_assert!(matches!(cfg.rope_convention, RopeConvention::Interleaved));
    if !skip_chain {
        use crate::deferred::BatchScope;
        let wk_name = gguf_name(layer, "indexer_wk");
        let (wk_b, wk_tt, wk_n) = g.raw_handle(&wk_name)?;
        let knw = g.dequant_name(&gguf_name(layer, "indexer_k_norm_w"))?;
        let knb = g.dequant_name(&gguf_name(layer, "indexer_k_norm_b"))?;
        let mut scope = d.batch_scope();
        let x_db = scope.upload_f32(x);
        let k_lin_db = if BatchScope::glm_qk_supported(wk_tt) {
            scope.encode_glm_matvec_qk(wk_b, &x_db, hd, wk_tt)?
        } else {
            let w = scope.glm_weight_f32_cached(&wk_name, || {
                ds4_engine::glm5_stream::dequant_blocks(wk_tt, wk_b, wk_n)
            })?;
            scope.encode_glm_matvec_f32(&w, &x_db, hd)?
        };
        let knw_db = scope.upload_f32(&knw);
        let knb_db = scope.upload_f32(&knb);
        let k_normed_db = scope.encode_glm_layer_norm(&k_lin_db, &knw_db, &knb_db, 1e-5)?;
        scope.encode_glm_rope_into(
            &k_normed_db,
            0,
            &[pos as i32],
            hd,
            rope_dim,
            theta,
            idx_k_ring,
            pos * hd,
        )?;
        scope.wait_all_and_drop(); // commit the ring write (no readback)
    }

    if n_kv <= cfg.index_topk {
        return Ok(None);
    }
    if let LayerType::Shared = layer_type {
        return Ok(prev_topk.cloned());
    }

    let n_heads = cfg.index_n_heads;
    // indexer q for the new token (per head), RoPE'd at `pos` (GPU). wq_b const.
    let q_lin = matvec_w_row(d, g, &gguf_name(layer, "indexer_wq_b"), qr, n_heads * hd)?;
    let q_pos: Vec<i32> = vec![pos as i32; n_heads];
    let q = match cfg.rope_convention {
        RopeConvention::Interleaved => {
            d.glm_rope_interleaved(&q_lin, &q_pos, hd, rope_dim, theta)?
        }
        RopeConvention::Neox => cpu_rope_neox(&q_lin, &q_pos, hd, rope_dim, theta),
    };
    // per-head weights (const projection).
    let mut weights = matvec_w_row(d, g, &gguf_name(layer, "indexer_weights_proj"), x, n_heads)?;
    let wscale = (n_heads as f32).powf(-0.5) * (hd as f32).powf(-0.5);
    for v in weights.iter_mut() {
        *v *= wscale;
    }

    // Score the new query against every cached idx_k RESIDENTLY: one thread per
    // cached position reads idx_k[t] straight off the ring (no n_kv·hd host
    // readback, no square q_sq/mask build) → scores[n_kv]. Bit-identical to the old
    // square kernel's last row with an all-1 causal mask (same Σ_h relu(Σ_d) order).
    let row = d.glm_indexer_score_row_resident(&q, &weights, idx_k_ring, n_kv, n_heads, hd)?;

    // top-k over the new query's full-history scores (host argsort, tiny).
    let mut idx: Vec<usize> = (0..n_kv).collect();
    idx.sort_by(|&a, &b| {
        row[b]
            .partial_cmp(&row[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(cfg.index_topk);
    Ok(Some(idx))
}

/// GPU greedy generation via the KV-cache decode loop. Prefills `prompt`
/// token-by-token, then generates `n_new` tokens by argmax over the growing
/// cache. Produces the SAME argmax sequence as the CPU KV decode (and the
/// recompute oracle). `decode_step_metal`'s per-call commit-waits keep the GPU
/// working set bounded to one step's tiles — the cache grows on the host, the
/// GPU never holds a layer-spanning footprint, so no wedge hazard under pressure.
/// MTP (multi-token-prediction) drafter: run the nextn layer (blk.L) to predict the
/// token AFTER `next_tok`, given the main model's pre-final-norm hidden `h_final` at
/// this position and the just-produced `next_tok`. Reuses the layer-L attention +
/// MoE (its own KV cache `mtp_*`) around the nextn eh_proj/enorm/hnorm/shared_head.
/// Returns the draft logits `[vocab]`.
#[allow(clippy::too_many_arguments)]
pub fn mtp_draft_step(
    d: &MetalDispatcher,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    h_final: &[f32],
    next_tok: usize,
    pos: usize,
    mtp_cache: &mut Glm5KvCache,
    mtp_gpu: &mut Glm5KvCacheGpu,
) -> Result<Vec<f32>> {
    let hidden = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let eps = cfg.rms_norm_eps;
    let l = n_transformer_layers(cfg, g); // the nextn/MTP layer index (blk.78)

    // e_norm = rms(embed(next_tok), enorm); h_norm = rms(h_final, hnorm); concat → eh_proj.
    let embed = embed_row(g, next_tok, hidden)?;
    let enorm_w = g.dequant_name(&format!("blk.{l}.nextn.enorm.weight"))?;
    let hnorm_w = g.dequant_name(&format!("blk.{l}.nextn.hnorm.weight"))?;
    let e_norm = d.glm_rms_norm(&embed, &enorm_w, eps)?;
    let h_norm = d.glm_rms_norm(h_final, &hnorm_w, eps)?;
    // concat order: DeepSeek-V3 MTP is [RMSNorm(h); RMSNorm(emb)] (hidden first).
    // DS4_MTP_EH=1 flips to [emb; h] to A/B the GLM convention.
    let mut concat = vec![0.0f32; 2 * hidden];
    if std::env::var("DS4_MTP_EH")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        concat[..hidden].copy_from_slice(&e_norm);
        concat[hidden..].copy_from_slice(&h_norm);
    } else {
        concat[..hidden].copy_from_slice(&h_norm);
        concat[hidden..].copy_from_slice(&e_norm);
    }
    let eh_name = format!("blk.{l}.nextn.eh_proj.weight");
    let x = matvec_w_row(d, g, &eh_name, &concat, hidden)?;

    // blk.L transformer layer (own KV cache) + MoE.
    let h_out = if std::env::var("DS4_MTP_NOBLOCK")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        // diagnostic: skip the block (eh_proj → shared_head_norm → lm_head).
        x
    } else {
        let x_db = d.resident_f32(&x);
        let w_in = g.dequant_name(&gguf_name(l, "input_layernorm"))?;
        let w_pln = g.dequant_name(&gguf_name(l, "post_attention_layernorm"))?;
        let lt = *cfg.indexer_types.get(l).unwrap_or(&LayerType::Full);
        let (h_after, pln, _topk, _router) = attention_decode_step_metal(
            d,
            &x_db,
            None,
            &w_in,
            &w_pln,
            pos,
            cfg,
            g,
            l,
            lt,
            None,
            &mut mtp_cache.layers[0],
            &mtp_gpu.kv_latent[0],
            &mtp_gpu.k_pe[0],
            &mtp_gpu.idx_k[0],
            &mtp_gpu.k_abs[0],
            &mtp_gpu.v_abs[0],
            mtp_gpu.cap,
            &mut mtp_gpu.k_abs_filled[0],
        )?;
        let mlp = moe_metal(d, &pln, 1, cfg, g, l, None)?;
        let mut h = d.read_resident_f32(&h_after, hidden);
        for i in 0..hidden {
            h[i] += mlp[i];
        }
        h
    };

    // shared_head_norm + (shared) lm_head → draft logits.
    let shn = g.dequant_name(&format!("blk.{l}.nextn.shared_head_norm.weight"))?;
    let fnorm = d.glm_rms_norm(&h_out, &shn, eps)?;
    matvec_w_row(d, g, &gguf_name(0, "lm_head"), &fnorm, vocab)
}

/// Component-1 feasibility: measure the MTP drafter's accept-rate — how often
/// `mtp_draft_step`'s argmax equals the main model's next greedy token. Decodes the
/// prompt + `n_gen` tokens through the main model (populating both KV caches), runs
/// the drafter each step, and reports accepts/total over the GENERATED tokens.
pub fn mtp_accept_measure(
    prompt: &[usize],
    n_gen: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    d: &MetalDispatcher,
) -> Result<(usize, usize)> {
    let nt = n_transformer_layers(cfg, g);
    let cap = prompt.len() + n_gen + 2;
    let mk = |nl: usize| {
        Glm5KvCacheGpu::new(
            d,
            nl,
            cap,
            cfg.kv_lora_rank,
            cfg.qk_rope_head_dim,
            cfg.index_head_dim,
            cfg.num_attention_heads,
            cfg.qk_nope_head_dim,
            cfg.v_head_dim,
        )
    };
    let mut cache = Glm5KvCache::new(nt);
    let mut gpu = mk(nt);
    let mut mtp_cache = Glm5KvCache::new(1);
    let mut mtp_gpu = mk(1);

    let mut seq: Vec<usize> = prompt.to_vec();
    let mut prev_h: Option<Vec<f32>> = None;
    let (mut accepts, mut total) = (0usize, 0usize);
    let mut i = 0usize;
    // The MTP has its OWN gapless 0-based position (it starts a step later than the
    // main and its KV grows only when it runs). RoPE is relative, so this offset is
    // harmless; using the main position would over-count n_kv vs the MTP cache.
    let mut mtp_pos = 0usize;
    loop {
        let t = seq[i];
        let cpu_mtp = std::env::var("DS4_MTP_CPU")
            .map(|v| v == "1")
            .unwrap_or(false);
        let draft = match &prev_h {
            Some(h) => {
                let dl = if cpu_mtp {
                    ds4_engine::glm5_stream::mtp_draft_step_cpu(
                        cfg,
                        g,
                        h,
                        t,
                        mtp_pos,
                        &mut mtp_cache,
                    )?
                } else {
                    mtp_draft_step(d, cfg, g, h, t, mtp_pos, &mut mtp_cache, &mut mtp_gpu)?
                };
                mtp_pos += 1;
                Some(argmax(&dl))
            }
            None => None,
        };
        let logits = decode_step_metal(t, cfg, g, d, &mut cache, &mut gpu)?;
        crate::single_buffer_encoder::guard_cb_nonzero(&logits, "GLM decode logits")?;
        let t_next = argmax(&logits);
        if let Some(td) = draft {
            if i >= prompt.len() {
                total += 1;
                if td == t_next {
                    accepts += 1;
                }
                eprintln!(
                    "[mtp] gen {} draft={td} real={t_next} {}",
                    total,
                    if td == t_next { "ACCEPT" } else { "reject" }
                );
            }
        }
        prev_h = Some(
            if std::env::var("DS4_MTP_POSTNORM")
                .map(|v| v == "1")
                .unwrap_or(false)
            {
                gpu.last_fnorm.clone()
            } else {
                gpu.last_h_final.clone()
            },
        );
        if i + 1 >= seq.len() {
            seq.push(t_next);
        }
        i += 1;
        if i.saturating_sub(prompt.len()) >= n_gen {
            break;
        }
    }
    Ok((accepts, total))
}

pub fn generate_greedy_kv_metal(
    prompt: &[usize],
    n_new: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    d: &MetalDispatcher,
    verbose: bool,
) -> Result<Vec<usize>> {
    assert!(!prompt.is_empty(), "generate_greedy_kv_metal: empty prompt");
    let n_transformer = n_transformer_layers(cfg, g);
    let mut cache = Glm5KvCache::new(n_transformer);
    let cap = prompt.len() + n_new;
    let mut gpu = Glm5KvCacheGpu::new(
        d,
        n_transformer,
        cap,
        cfg.kv_lora_rank,
        cfg.qk_rope_head_dim,
        cfg.index_head_dim,
        cfg.num_attention_heads,
        cfg.qk_nope_head_dim,
        cfg.v_head_dim,
    );

    // Batched prefill: process the whole prompt in ONE pass through the layers
    // (bit-identical to the per-token loop, gated by prefill_full_parity_metal), when
    // it fits under index_topk. Falls back to per-token for longer prompts (indexer
    // activates mid-prefill) or when DS4_PREFILL_BATCHED=0.
    let batched_ok = prompt.len() <= cfg.index_topk
        && std::env::var("DS4_PREFILL_BATCHED")
            .map(|v| v != "0")
            .unwrap_or(true);
    let _t_pf = std::time::Instant::now();
    let mut last_logits = Vec::new();
    if batched_ok {
        last_logits = prefill_batched_metal(prompt, cfg, g, d, &mut cache, &mut gpu)?;
        if verbose {
            eprintln!(
                "[gen-kv-metal] BATCHED prefill {} tok in {:.3}s",
                prompt.len(),
                _t_pf.elapsed().as_secs_f64()
            );
        }
    } else {
        for (i, &tok) in prompt.iter().enumerate() {
            if verbose {
                eprintln!("[gen-kv-metal] prefill {i}/{}", prompt.len());
            }
            last_logits = decode_step_metal(tok, cfg, g, d, &mut cache, &mut gpu)?;
        }
        if verbose {
            eprintln!(
                "[gen-kv-metal] per-token prefill {} tok in {:.3}s",
                prompt.len(),
                _t_pf.elapsed().as_secs_f64()
            );
        }
    }

    let mut generated = Vec::with_capacity(n_new);
    for step in 0..n_new {
        crate::single_buffer_encoder::guard_cb_nonzero(&last_logits, "GLM decode logits")?;
        let next = argmax(&last_logits);
        generated.push(next);
        if step + 1 == n_new {
            break;
        }
        let _t_step = std::time::Instant::now();
        last_logits = decode_step_metal(next, cfg, g, d, &mut cache, &mut gpu)?;
        if verbose {
            eprintln!(
                "[gen-kv-metal] decode {step}/{n_new} ctx={} step={:.3}s",
                cache.n_pos,
                _t_step.elapsed().as_secs_f64()
            );
        }
    }
    Ok(generated)
}

/// Neox (split-half) RoPE on the CPU — only used if a GLM-DSA variant ever sets
/// `RopeConvention::Neox` (prod GLM-5.2 is always Interleaved → GPU path). Kept
/// so the forward is total over the convention enum without a GPU kernel that
/// the prod model never exercises.
fn cpu_rope_neox(
    x: &[f32],
    positions: &[i32],
    vec_dim: usize,
    rope_dim: usize,
    theta: f32,
) -> Vec<f32> {
    let mut out = x.to_vec();
    let rows = x.len() / vec_dim;
    for r in 0..rows {
        let base = r * vec_dim;
        ds4_engine::glm5_ref::rope_apply(
            &mut out[base..base + vec_dim],
            rope_dim,
            positions[r] as usize,
            theta,
            RopeConvention::Neox,
        );
    }
    out
}
