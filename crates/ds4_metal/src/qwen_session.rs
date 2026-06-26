//! Qwen2 **dense** decode session adapter — exposes the SAME shape as
//! [`crate::decode_runner::DecodeRunner`] / `DecodeSession` (open → new → prefill
//! → step/logits/pos) but backed by a small, dense-Qwen2 per-token Metal forward.
//!
//! This lets `ds4_server` drive a `qwen2`-architecture GGUF (e.g.
//! `DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M`, ~1 GB, runs on ANY Mac) through the
//! same generation loop it uses for DeepSeek-V4 / GLM-5.2, selected by GGUF
//! architecture at load time (see the server's `AnyRunner`).
//!
//! The forward ([`qwen2_decode_step`]) is a plain dense transformer, mirroring
//! `crates/deepseek_metal/src/engine.rs::forward_one` for the exact math:
//! embedding → per-layer {RMSNorm, Q/K/V proj **with bias**, split-half RoPE over
//! the full head_dim, GQA causal attention, O proj + residual, RMSNorm, SwiGLU
//! MLP (gate/up/silu/down) + residual} → final RMSNorm → lm-head. No MoE, no MLA.
//!
//! The heavy projections stream their quantized weights straight from the mmap'd
//! GGUF and run on the GPU through the existing GLM inline-dequant matvec kernels
//! (`glm_matvec_q4_k` / `_q6_k` / `_q8_0` / `_q5_k`), so no new Metal kernel is
//! added. In the DEFAULT fast path ([`qwen2_decode_step_fast`], `DS4_QWEN_FAST`
//! default-on) bias-add, RoPE, the (single-token) GQA softmax and the residual adds
//! ALSO run on the GPU, encoded into the same single command buffer as the
//! projections; only the ~0.3% embedding dequant is on the CPU. It is only the
//! LEGACY per-op path (`DS4_QWEN_FAST=0`) that runs those small ops as CPU glue off
//! the projection hot path.
//!
//! ## RoPE convention
//! Qwen2 GGUFs from llama.cpp use **NEOX** RoPE (split-half pairing `(i, i+d/2)`)
//! with UNpermuted Q/K weights, matching HF `rotate_half`. That is the default
//! here (`RopeConvention::Neox`). `DS4_QWEN_ROPE=interleaved` flips to the
//! interleaved `(2i, 2i+1)` convention (what the bf16 `deepseek_metal` reference
//! kernel uses on HF-safetensors weights) for A/B verification without a rebuild.

use std::path::Path;

use anyhow::Result;

use ds4_engine::glm5_ref::{rope_apply, RopeConvention};
use ds4_engine::glm5_stream::{dequant_blocks, ShardedGguf};
use ds4_engine::qwen2::DefaultsQwen2;

use crate::MetalDispatcher;

/// GGUF tensor name for a per-layer role (llama.cpp `qwen2` naming).
/// RAII: clear graph-active on scope exit so it never leaks past one decode step.
struct GraphActiveGuard;
impl Drop for GraphActiveGuard {
    fn drop(&mut self) {
        crate::macos::set_graph_active(false);
        crate::macos::set_shared_enc_concurrent(false);
    }
}

fn nm(layer: usize, role: &str) -> String {
    match role {
        "attn_norm" => format!("blk.{layer}.attn_norm.weight"),
        "attn_q" => format!("blk.{layer}.attn_q.weight"),
        "attn_q_bias" => format!("blk.{layer}.attn_q.bias"),
        "attn_k" => format!("blk.{layer}.attn_k.weight"),
        "attn_k_bias" => format!("blk.{layer}.attn_k.bias"),
        "attn_v" => format!("blk.{layer}.attn_v.weight"),
        "attn_v_bias" => format!("blk.{layer}.attn_v.bias"),
        "attn_q_norm" => format!("blk.{layer}.attn_q_norm.weight"),
        "attn_k_norm" => format!("blk.{layer}.attn_k_norm.weight"),
        "attn_output" => format!("blk.{layer}.attn_output.weight"),
        "ffn_norm" => format!("blk.{layer}.ffn_norm.weight"),
        "ffn_gate" => format!("blk.{layer}.ffn_gate.weight"),
        "ffn_up" => format!("blk.{layer}.ffn_up.weight"),
        "ffn_down" => format!("blk.{layer}.ffn_down.weight"),
        other => panic!("qwen nm: unknown role {other}"),
    }
}

/// Read a whole tensor as f32 (norms + biases are small F32 tensors).
fn wf32(g: &ShardedGguf, name: &str) -> Result<Vec<f32>> {
    let (bytes, tt, n) = g.raw_handle(name)?;
    dequant_blocks(tt, bytes, n)
}

/// Projection matvec `out[d_out] = W[d_out, d_in] · x[d_in]`, reading the GGUF
/// tensor `name` (any quant) and dispatching to the matching inline-dequant GLM
/// kernel. `d_in` is inferred from `x.len()`. Mirrors
/// `glm5_stream_metal::matvec_w_row`.
fn matvec(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    name: &str,
    x: &[f32],
    d_out: usize,
) -> Result<Vec<f32>> {
    use ds4_engine::gguf::GgmlType;
    let (bytes, tt, n) = g.raw_handle(name)?;
    match tt {
        GgmlType::Q8_0 => d.glm_matvec_q8_0(bytes, x, d_out),
        GgmlType::Q5_K => d.glm_matvec_q5_k(bytes, x, d_out),
        GgmlType::Q4_K => d.glm_matvec_q4_k(bytes, x, d_out),
        GgmlType::Q6_K => d.glm_matvec_q6_k(bytes, x, d_out),
        GgmlType::IQ4_XS => d.glm_matvec_iq4_xs(bytes, x, d_out),
        // Rare dense types (F32/F16 lm-head, etc.): dequant once + f32 matvec.
        _ => {
            let w = dequant_blocks(tt, bytes, n)?;
            d.glm_matvec_f32(&w, x, d_out)
        }
    }
}

/// Batched projection `out[rows×d_out] = X[rows×d_in] @ Wᵀ` reading GGUF tensor
/// `name` (any quant), dispatching to the matching inline-dequant GLM **matmul**
/// kernel — one GPU dispatch for all `rows`, bit-identical to [`matvec`] per row.
/// This is the batched-prefill primitive: the weight read is amortized across the
/// `rows` prompt tokens via L2 instead of re-fetched per token. Quants without a
/// batched kernel (IQ4_XS / dense F16/F32 lm-head) fall back to a per-row matvec
/// loop — correct, and only hit by rare tensors.
fn matmul_rows(
    d: &MetalDispatcher,
    g: &ShardedGguf,
    name: &str,
    x: &[f32],
    rows: usize,
    d_in: usize,
    d_out: usize,
) -> Result<Vec<f32>> {
    use ds4_engine::gguf::GgmlType;
    let (bytes, tt, _n) = g.raw_handle(name)?;
    match tt {
        GgmlType::Q8_0 => d.glm_matmul_q8_0(bytes, x, rows, d_in, d_out),
        GgmlType::Q5_K => d.glm_matmul_q5_k(bytes, x, rows, d_in, d_out),
        GgmlType::Q4_K => d.glm_matmul_q4_k(bytes, x, rows, d_in, d_out),
        GgmlType::Q6_K => d.glm_matmul_q6_k(bytes, x, rows, d_in, d_out),
        _ => {
            let mut out = vec![0.0f32; rows * d_out];
            for r in 0..rows {
                let row = matvec(d, g, name, &x[r * d_in..r * d_in + d_in], d_out)?;
                out[r * d_out..r * d_out + d_out].copy_from_slice(&row);
            }
            Ok(out)
        }
    }
}

/// Qwen3 QK-Norm: per-head RMSNorm in place — normalize each `dh`-length head
/// vector in `x` (`n_rows` heads back-to-back) with the shared `gamma` (`dh`).
fn qk_norm_inplace(x: &mut [f32], gamma: &[f32], n_rows: usize, dh: usize, eps: f32) {
    for r in 0..n_rows {
        let row = &mut x[r * dh..r * dh + dh];
        let ss: f32 = row.iter().map(|&v| v * v).sum::<f32>() / dh as f32;
        let inv = 1.0f32 / (ss + eps).sqrt();
        for i in 0..dh {
            row[i] = row[i] * inv * gamma[i];
        }
    }
}

/// `out[r*d + i] += bias[i]` for each of `rows` rows (Qwen2 Q/K/V attention bias).
fn add_bias_rows(out: &mut [f32], bias: &[f32], rows: usize, d: usize) {
    for r in 0..rows {
        let o = &mut out[r * d..r * d + d];
        let n = o.len().min(bias.len());
        for i in 0..n {
            o[i] += bias[i];
        }
    }
}

/// Dequant a single embedding row (`token_embd.weight[tok, :]`) to f32. Mirrors
/// `glm5_stream_metal::embed_row`: slices the block-aligned bytes for one row so
/// the whole ~1 GB table is never materialized as f32.
fn embed_row(g: &ShardedGguf, tok: usize, hidden: usize) -> Result<Vec<f32>> {
    let (bytes, tt, n_elems) = g.raw_handle("token_embd.weight")?;
    let bs = tt.block_size();
    let ts = tt.type_size();
    if bs == 0 || ts == 0 || hidden % bs != 0 {
        let all = dequant_blocks(tt, bytes, n_elems)?;
        return Ok(all[tok * hidden..tok * hidden + hidden].to_vec());
    }
    let bpr = hidden / bs; // blocks per row
    let start = tok * bpr * ts;
    let end = start + bpr * ts;
    anyhow::ensure!(end <= bytes.len(), "qwen embed_row: tok {tok} out of range");
    dequant_blocks(tt, &bytes[start..end], hidden)
}

/// RoPE convention: NEOX (split-half) by default; `DS4_QWEN_ROPE=interleaved`
/// selects the interleaved pairing for A/B verification.
fn rope_conv() -> RopeConvention {
    match std::env::var("DS4_QWEN_ROPE").as_deref() {
        Ok("interleaved") => RopeConvention::Interleaved,
        _ => RopeConvention::Neox,
    }
}

/// Long-lived Qwen2 model handle: mmap'd (possibly sharded) GGUF weights + config
/// + Metal dispatcher. Mirrors [`crate::glm5_session::GlmDecodeRunner`]. `!Send`
/// (holds the Metal dispatcher) — created and used on the server's worker thread.
pub struct QwenDecodeRunner {
    cfg: DefaultsQwen2,
    g: ShardedGguf,
    d: MetalDispatcher,
    /// KV-ring capacity hint (max positions) — sized from the server `ctx`.
    cap: usize,
    /// Whether every tensor the single-cb fast decode feeds through
    /// `encode_glm_matvec_qk` is a supported type (Q4_K/Q6_K/Q8_0/Q5_K/F16). Gates the
    /// fast path's default-on (unsupported quants fall back to the per-op path).
    fast_supported: bool,
    /// Qwen2/2.5 has Q/K/V attention biases; Qwen3 dropped them. Detected once.
    has_attn_bias: bool,
    /// Qwen3 adds per-head RMSNorm on Q and K (`attn_q_norm`/`attn_k_norm`, applied
    /// before RoPE); Qwen2/2.5 do not. Detected once.
    has_qk_norm: bool,
    /// KV PREFIX REUSE (`DS4_KV_REUSE`). The token sequence currently resident in the
    /// GPU K/V rings, which are OWNED BY THE DISPATCHER (fixed `kv_buffer_or_alloc`
    /// ids) and therefore SHARED by every session on this runner — a previous
    /// request's KV is still physically there when the next session starts.
    ///
    /// A new prompt sharing a prefix can skip prefilling it: set `n_pos` to the
    /// longest common prefix and prefill only the suffix. Measured on real Claude Code
    /// traffic, 78-98% of a prompt is a prefix of the previous one.
    ///
    /// ⚠ CORRECTNESS DEPENDS ON SERIALISATION. This is only sound because one GPU
    /// worker owns the rings; two concurrent sessions would clobber each other's KV
    /// and this cache would claim a prefix that is no longer resident. Guarded by
    /// `resident_generation` below.
    resident: std::sync::Mutex<ResidentKv>,
}

/// What the shared GPU K/V rings currently hold.
#[derive(Default)]
pub(crate) struct ResidentKv {
    /// Token ids at ring positions `0..tokens.len()`. Empty when nothing is resident.
    tokens: Vec<i32>,
    /// Bumped on every write. A session captures it before prefill and re-checks after,
    /// so an interleaved writer invalidates the reuse instead of silently corrupting.
    generation: u64,
}

/// True iff every projection + lm-head weight is a quant the batched-matvec kernel
/// (`encode_glm_matvec_qk`) supports — the requirement for the fast single-cb path.
/// Norms/biases (F32) and the CPU-dequant'd embedding are exempt.
fn qwen_fast_supported(cfg: &DefaultsQwen2, g: &ShardedGguf) -> bool {
    use ds4_engine::gguf::GgmlType;
    let ok = |name: &str| -> bool {
        matches!(
            g.raw_handle(name).map(|(_, tt, _)| tt),
            Ok(GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::Q8_0 | GgmlType::Q5_K | GgmlType::F16)
        )
    };
    let lm = if g.handle("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    if !ok(lm) {
        return false;
    }
    (0..cfg.num_hidden_layers).all(|l| {
        [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ]
        .iter()
        .all(|r| ok(&nm(l, r)))
    })
}

impl QwenDecodeRunner {
    /// Open a `qwen2`-architecture GGUF. `ctx` is the max context length; it is
    /// the growth hint for the per-layer KV caches (prompt + generated positions).
    /// The backing GGUF (for tokenizer / metadata access by drivers).
    pub fn gguf(&self) -> &ShardedGguf {
        &self.g
    }

    /// Live no-copy vs memcpy weight-buffer split for the resident-weight audit
    /// (lever-1 shared-storage residency). Returns (n_no_copy, no_copy_bytes,
    /// n_memcpy, memcpy_bytes) from the underlying `MetalDispatcher`.
    pub fn weight_residency_audit(&self) -> (usize, u64, usize, u64) {
        let r = self.d.buffer_audit();
        (
            r.n_weight_no_copy,
            r.weight_no_copy_bytes,
            r.n_weight_memcpy,
            r.weight_memcpy_bytes,
        )
    }

    pub fn open(path: &Path, ctx: u32) -> Result<Self> {
        let g = ShardedGguf::open(path)?;
        let cfg = DefaultsQwen2::from_gguf(g.meta_gguf())?;
        let d = MetalDispatcher::new()?;
        let fast_supported = qwen_fast_supported(&cfg, &g);
        let has_attn_bias = g.handle(&nm(0, "attn_q_bias")).is_some();
        let has_qk_norm = g.handle(&nm(0, "attn_q_norm")).is_some();
        let disabled = std::env::var("DS4_QWEN_FAST").as_deref() == Ok("0");
        let status = if !fast_supported {
            "unavailable (unsupported quant) — using per-op path"
        } else if disabled {
            "available but disabled by DS4_QWEN_FAST=0 — using per-op path"
        } else {
            "ENABLED by default (~4x decode; DS4_QWEN_FAST=0 to disable)"
        };
        eprintln!(
            "ds4-server: qwen{} single-cb fast decode {status}",
            if has_qk_norm { "3" } else { "2" }
        );
        Ok(Self {
            cfg,
            g,
            d,
            cap: ctx.max(1) as usize,
            fast_supported,
            has_attn_bias,
            has_qk_norm,
            resident: std::sync::Mutex::new(ResidentKv::default()),
        })
    }

    /// Vocab size (for sanity/logging).
    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
}

/// Per-layer growing KV cache. `k[l]`/`v[l]` are flat `[pos][kv_head][head_dim]`
/// (each token appends `num_key_value_heads * head_dim` floats).
struct QwenKvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    n_pos: usize,
}

/// Back a token-LCP off the boundary before reusing it.
///
/// A longest-common-prefix over TOKENS is not automatically safe to reuse up to its last
/// token, because tokenizers merge across the boundary: the same text, tokenized as part of a
/// longer prompt, can spell its final tokens differently than it did when cached. Reusing
/// through that point silently keeps KV for a token the new prompt never actually contains.
///
/// Ported from antirez's C ds4 (`ds4_kvstore_store_len`, glm52 @ bd89932), which applies the
/// same idea at store time with the same two knobs:
///
/// ```c
/// if (tokens > min_tokens + trim) {
///     int stable = tokens - trim;
///     if (align > 0) stable -= stable % align;
///     if (stable >= min_tokens) return stable;
/// }
/// return tokens;
/// ```
///
/// His defaults are trim=32 and align=2048; the alignment additionally matches the prefill
/// chunk schedule, "which keeps compressor row finalization identical to a cold full prompt"
/// -- the same chunk-boundary class of hazard as our L=3000 compressor-ring race, so it is
/// worth having on both counts.
///
/// Returns the original length when trimming would drop below `min_reuse`: there the reuse is
/// abandoned anyway, so there is nothing to protect.
fn trim_reuse_boundary(lcp: usize, min_reuse: usize) -> usize {
    let trim: usize = std::env::var("DS4_KV_REUSE_TRIM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let align: usize = std::env::var("DS4_KV_REUSE_ALIGN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    if lcp > min_reuse.saturating_add(trim) {
        let mut stable = lcp - trim;
        if align > 0 {
            stable -= stable % align;
        }
        if stable >= min_reuse {
            return stable;
        }
    }
    lcp
}

impl QwenKvCache {
    fn new(n_layers: usize, cap: usize, kv_dim: usize) -> Self {
        let mk = || {
            (0..n_layers)
                .map(|_| Vec::with_capacity(cap.saturating_mul(kv_dim).min(1 << 24)))
                .collect::<Vec<_>>()
        };
        Self {
            k: mk(),
            v: mk(),
            n_pos: 0,
        }
    }
}

/// Per-request Qwen decode state. Mirrors [`crate::glm5_session::GlmDecodeSession`].
pub struct QwenDecodeSession<'r> {
    r: &'r QwenDecodeRunner,
    kv: QwenKvCache,
    logits: Vec<f32>,
    /// Fast path (DEFAULT-ON, unless `DS4_QWEN_FAST=0` or the quant is unsupported):
    /// run the single-command-buffer forward ([`qwen2_decode_step_fast`]) for BOTH
    /// prefill and decode (GPU-resident KV rings, ~1 wait/token vs ~282). Consistent
    /// for the whole session so the rings the fast decode reads are the ones fast
    /// prefill wrote. `DS4_QWEN_FAST=verify` runs the fast path AND, after prefill,
    /// a fast-vs-slow decode coherence gate ([`fast_vs_slow_verify`]) that reports
    /// per-token max|Δ| + argmax match — the guardrail for any opt-in decode kernel
    /// (e.g. `DS4_MATVEC_SIMD`). `DS4_QWEN_FAST=0` forces the legacy per-op path.
    fast: bool,
}

impl<'r> QwenDecodeSession<'r> {
    pub fn new(r: &'r QwenDecodeRunner) -> Self {
        let kv = QwenKvCache::new(r.cfg.num_hidden_layers, r.cap, r.cfg.kv_dim());
        // Single-cb fast path is DEFAULT-ON when the model's quants are supported.
        // `DS4_QWEN_FAST=0` forces the legacy per-op path; unsupported quants can
        // never enable fast (the guard wins regardless of the env).
        let fast = r.fast_supported && std::env::var("DS4_QWEN_FAST").as_deref() != Ok("0");
        Self {
            r,
            kv,
            logits: Vec::new(),
            fast,
        }
    }

    /// Prefill the prompt. Default: ONE batched forward over all prompt tokens
    /// ([`qwen2_prefill_batched`]) — the projections run as `[P×d_in]@Wᵀ` matmuls
    /// (one GPU dispatch each) instead of `P` sequential single-token matvecs,
    /// which is the fix for dispatch-bound prefill (~10·L dispatches for the whole
    /// prompt vs ~10·L·P). `DS4_QWEN_PREFILL=seq` forces the old per-token loop for
    /// A/B verification. After prefill, `logits()` is the next-token distribution.
    pub fn prefill(&mut self, prompt_tokens: &[i32]) -> Result<()> {
        if prompt_tokens.is_empty() {
            return Ok(());
        }
        // KV PREFIX REUSE. The GPU rings are shared across sessions on this runner, so a
        // prompt that extends the previous one only needs its SUFFIX prefilled. Returns the
        // number of leading tokens already resident; 0 means a full prefill.
        let (reuse, reuse_gen) = self.reusable_prefix(prompt_tokens);
        let toks: Vec<usize> = prompt_tokens[reuse..].iter().map(|&t| t as usize).collect();
        if reuse > 0 {
            self.kv.n_pos = reuse;
            if std::env::var("DS4_KV_REUSE_PROF").as_deref() == Ok("1") {
                eprintln!(
                    "ds4-kv-reuse: prompt={} reused={} ({:.0}%) prefilling={}",
                    prompt_tokens.len(),
                    reuse,
                    100.0 * reuse as f64 / prompt_tokens.len() as f64,
                    toks.len()
                );
            }
        }
        if self.fast {
            // Fast prefill: the batched forward (8.4×, coherent) fills the CPU KV,
            // then upload it into the GPU-resident rings so fast single-cb decode
            // continues from pos=P with NO per-token prefill. Batched K/V is computed
            // identically (matmul + bias + NEOX rope) to the per-token fast path, so
            // the seeded rings are exactly what `qwen2_decode_step_fast` reads.
            // ⛔ NO SHORT-SUFFIX FAST PATH. Tried routing a small reused-suffix through the
            // single-cb fast decode instead of the chunked prefill, on the theory that padding
            // 1 token to 32 rows and paying the full dispatch sequence was the ~170 ms cost.
            // MEASURED WORSE: one fast decode step is 228 ms at 2400 context against 177 ms for
            // the 32-row chunked prefill. The cost is not the prefill machinery -- DECODE itself
            // is 4.3 tok/s at this context (vs ~28 tok/s recorded at short context), and that is
            // the real bottleneck for a cache-hit request. Reverted; see the decode work.
            if std::env::var("DS4_QWEN_PREFILL_GPU").as_deref() != Ok("0") {
                // Parity lever A (DEFAULT-ON; `DS4_QWEN_PREFILL_GPU=0` to opt out): fully
                // GPU-resident prefill — writes the KV rings directly (no CPU readback, no
                // CPU O(P²) attention, no seed step). The CPU KV cache (`self.kv.k/v`) is
                // left empty on purpose; decode reads the rings, and `seed_fast_kv_rings`
                // is a no-op on this path (rings are already written) so it is skipped.
                // ~2× the batched-CPU prefill and coherence-gated (`DS4_QWEN_FAST=verify`).
                let pos0 = self.kv.n_pos;
                self.logits =
                    qwen2_prefill_gpu(&toks, &self.r.cfg, &self.r.g, &self.r.d, self.r.cap, pos0)?;
                self.kv.n_pos = pos0 + toks.len();
            } else {
                self.logits =
                    qwen2_prefill_batched(&toks, &self.r.cfg, &self.r.g, &self.r.d, &mut self.kv)?;
                seed_fast_kv_rings(&self.r.cfg, &self.r.d, &self.kv, self.r.cap)?;
            }
            self.publish_resident(prompt_tokens, reuse, reuse_gen);
            if std::env::var("DS4_QWEN_FAST").as_deref() == Ok("verify") {
                self.fast_vs_slow_verify(&toks)?;
            }
            match std::env::var("DS4_QWEN_SPEC").as_deref() {
                Ok("verifytest") => self.spec_verify_selftest()?,
                Ok("bench") => self.spec_decode_bench(&toks)?,
                Ok("ksweep") => self.spec_verify_ksweep()?,
                _ => {}
            }
            return Ok(());
        }
        let mode = std::env::var("DS4_QWEN_PREFILL");
        if matches!(mode.as_deref(), Ok("seq")) {
            for &t in prompt_tokens {
                self.logits =
                    qwen2_decode_step(t as usize, &self.r.cfg, &self.r.g, &self.r.d, &mut self.kv)?;
            }
        } else if matches!(mode.as_deref(), Ok("diff")) {
            // Isolating diagnostic: run BOTH paths on fresh caches, compare the
            // last-token logits directly (removes downstream greedy-decode chaos).
            let mk = || {
                QwenKvCache::new(
                    self.r.cfg.num_hidden_layers,
                    self.r.cap,
                    self.r.cfg.kv_dim(),
                )
            };
            let mut kv_seq = mk();
            let mut seq_logits = Vec::new();
            for &t in &toks {
                seq_logits = qwen2_decode_step(t, &self.r.cfg, &self.r.g, &self.r.d, &mut kv_seq)?;
            }
            let mut kv_bat = mk();
            let bat_logits =
                qwen2_prefill_batched(&toks, &self.r.cfg, &self.r.g, &self.r.d, &mut kv_bat)?;
            let md = seq_logits
                .iter()
                .zip(&bat_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let am = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                        if x > bv {
                            (i, x)
                        } else {
                            (bi, bv)
                        }
                    })
                    .0
            };
            eprintln!(
                "[qwen-diff] P={} last-logit max|Δ|={md:e}  argmax seq={} bat={}  (match={})",
                toks.len(),
                am(&seq_logits),
                am(&bat_logits),
                am(&seq_logits) == am(&bat_logits)
            );
            self.kv = kv_bat;
            self.logits = bat_logits;
        } else {
            self.logits =
                qwen2_prefill_batched(&toks, &self.r.cfg, &self.r.g, &self.r.d, &mut self.kv)?;
        }
        Ok(())
    }

    /// Longest prefix of `prompt` already resident in the shared GPU rings, or 0.
    ///
    /// ⚠ Requires the fully-GPU-resident prefill path: only that path writes the rings
    /// directly, so only there does "resident" mean anything. The batched-CPU path seeds the
    /// rings from a CPU cache that a new session does not have.
    ///
    /// ⚠ Never reuses the WHOLE prompt: prefill must run at least one token to produce the
    /// next-token logits, so the last token is always recomputed.
    fn reusable_prefix(&self, prompt: &[i32]) -> (usize, u64) {
        if std::env::var("DS4_KV_REUSE").as_deref() != Ok("1") {
            return (0, 0);
        }
        if !self.fast || std::env::var("DS4_QWEN_PREFILL_GPU").as_deref() == Ok("0") {
            return (0, 0);
        }
        // A fresh session starts at n_pos=0; a session that has already decoded owns the
        // rings itself and must not re-enter the reuse path.
        if self.kv.n_pos != 0 {
            return (0, 0);
        }
        let Ok(res) = self.r.resident.lock() else {
            return (0, 0);
        };
        let lcp = res
            .tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count()
            // leave the final token to be prefilled so logits() is produced
            .min(prompt.len().saturating_sub(1));
        // Below this the saved prefill does not pay for the bookkeeping, and short prompts
        // are cheap anyway. Also avoids reusing a trivial "<bos>system" overlap.
        let min_reuse: usize = std::env::var("DS4_KV_REUSE_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        let lcp = trim_reuse_boundary(lcp, min_reuse);
        if lcp < min_reuse {
            (0, res.generation)
        } else {
            (lcp, res.generation)
        }
    }

    /// Record what the rings now hold. Called after a successful prefill.
    fn publish_resident(&self, prompt: &[i32], reused: usize, reuse_gen: u64) {
        if let Ok(mut res) = self.r.resident.lock() {
            // If we reused a prefix and someone else published while we were prefilling, the
            // rings we trusted were not the rings we read. This cannot be repaired after the
            // fact, so it is reported loudly rather than swallowed -- it means the caller ran
            // sessions concurrently, which this feature does not support.
            if reused > 0 && res.generation != reuse_gen {
                eprintln!(
                    "ds4-kv-reuse: WARNING concurrent session detected (generation {} != {}); \
                     reused KV may be stale. KV prefix reuse requires SERIALISED sessions.",
                    res.generation, reuse_gen
                );
            }
            res.tokens.clear();
            res.tokens.extend_from_slice(prompt);
            res.generation = res.generation.wrapping_add(1);
        }
    }

    /// Advance one token; updates `logits()`.
    pub fn step(&mut self, token: i32) -> Result<()> {
        if self.fast {
            let pos = self.kv.n_pos;
            self.logits = qwen2_decode_step_fast(
                token as usize,
                &self.r.cfg,
                &self.r.g,
                &self.r.d,
                self.r.cap,
                pos,
            )?;
            self.kv.n_pos += 1;
        } else {
            self.logits = qwen2_decode_step(
                token as usize,
                &self.r.cfg,
                &self.r.g,
                &self.r.d,
                &mut self.kv,
            )?;
        }
        Ok(())
    }

    /// Last-token logits over the vocabulary.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Current position (tokens consumed so far).
    pub fn pos(&self) -> u32 {
        self.kv.n_pos as u32
    }

    /// `DS4_QWEN_FAST=verify` — decode coherence gate (Metal-parity Phase 0). Certifies
    /// the FAST single-command-buffer decode (including any opt-in kernel under test, e.g.
    /// `DS4_MATVEC_SIMD`) stays coherent vs the LEGACY per-op slow decode. After a fast
    /// prefill: drive `k` greedy tokens on the fast path, feed the SAME token sequence to
    /// a fresh slow-path KV seeded from the same prompt, and report per-token max|Δ| +
    /// argmax match. Restores the fast rings so normal generation continues (mirrors
    /// `spec_verify_selftest`). Any kernel change must keep argmax mismatches at 0.
    fn fast_vs_slow_verify(&self, prompt: &[usize]) -> Result<()> {
        let k = 8usize;
        let (cfg, g, d, cap) = (&self.r.cfg, &self.r.g, &self.r.d, self.r.cap);
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                    if x > bv {
                        (i, x)
                    } else {
                        (bi, bv)
                    }
                })
                .0
        };
        let pos0 = self.kv.n_pos;
        if prompt.is_empty() || pos0 + k > cap {
            eprintln!("[qwen-verify] skipped (empty prompt, or pos0 {pos0} + {k} > cap {cap})");
            return Ok(());
        }
        // Seed a fresh SLOW (per-op) KV with the same prompt; capture its last logits.
        let mut kv_slow = QwenKvCache::new(cfg.num_hidden_layers, cap, cfg.kv_dim());
        let mut slow_lg = Vec::new();
        for &t in prompt {
            slow_lg = qwen2_decode_step(t, cfg, g, d, &mut kv_slow)?;
        }
        // Fast path is already prefilled into self.kv rings; start from its last logits.
        let mut fast_lg = self.logits.clone();
        let (mut worst, mut mism) = (0.0f32, 0usize);
        for j in 0..k {
            let md = fast_lg
                .iter()
                .zip(&slow_lg)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let (af, asl) = (argmax(&fast_lg), argmax(&slow_lg));
            worst = worst.max(md);
            if af != asl {
                mism += 1;
            }
            eprintln!(
                "[qwen-verify] pos {} max|Δ|(fast vs slow)={md:e} argmax fast={af} slow={asl} match={}",
                pos0 + j, af == asl
            );
            // Drive BOTH by the fast argmax (identical token sequence) → next logits.
            let t = af;
            fast_lg = qwen2_decode_step_fast(t, cfg, g, d, cap, pos0 + j)?;
            slow_lg = qwen2_decode_step(t, cfg, g, d, &mut kv_slow)?;
        }
        // Restore rings for normal decode — only on the CPU-prefill path (self.kv
        // populated). The verify's k steps append K/V only at slots pos0..pos0+k-1, which
        // real generation overwrites, and never touch the prompt slots 0..pos0; so on the
        // GPU-prefill path (self.kv empty, rings written directly) no restore is needed and
        // this is skipped rather than memcpy'ing an empty CPU cache over the good rings.
        if self.kv.k.first().is_some_and(|k0| !k0.is_empty()) {
            seed_fast_kv_rings(cfg, d, &self.kv, cap)?;
        }
        eprintln!(
            "[qwen-verify] SUMMARY over {k} tokens: worst max|Δ|={worst:e}, argmax mismatches={mism}/{k} \
             (0 mismatches ⇒ the fast path is coherent vs slow)"
        );
        Ok(())
    }

    /// prove `qwen2_verify_fast`
    /// row `j` equals a sequential fast decode's logits at `pos+j` (argmax match ⇒
    /// the accept oracle is correct). Runs after a fast prefill; leaves the rings
    /// restored to the post-prefill state so normal generation continues.
    fn spec_verify_selftest(&self) -> Result<()> {
        let k = std::env::var("DS4_SPEC_K")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4usize);
        let (cfg, g, d, cap) = (&self.r.cfg, &self.r.g, &self.r.d, self.r.cap);
        let pos0 = self.kv.n_pos;
        if pos0 + k > cap {
            return Ok(());
        }
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                    if x > bv {
                        (i, x)
                    } else {
                        (bi, bv)
                    }
                })
                .0
        };
        // Sequential greedy K tokens (writes rings pos0..pos0+K-1); record per-step logits.
        let mut toks = Vec::with_capacity(k);
        let mut seq_logits = Vec::with_capacity(k);
        let mut lg = self.logits.clone();
        for j in 0..k {
            let t = argmax(&lg);
            toks.push(t);
            lg = qwen2_decode_step_fast(t, cfg, g, d, cap, pos0 + j)?;
            seq_logits.push(lg.clone());
        }
        // Restore rings to post-prefill, verify the K tokens together, compare.
        seed_fast_kv_rings(cfg, d, &self.kv, cap)?;
        let vrows = qwen2_verify_fast(&toks, cfg, g, d, cap, pos0)?;
        for j in 0..k {
            let md = vrows[j]
                .iter()
                .zip(&seq_logits[j])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[qwen-spec] pos {} max|Δ|(verify vs seq)={md:e} argmax verify={} seq={} match={}",
                pos0 + j,
                argmax(&vrows[j]),
                argmax(&seq_logits[j]),
                argmax(&vrows[j]) == argmax(&seq_logits[j])
            );
        }
        seed_fast_kv_rings(cfg, d, &self.kv, cap)?; // restore for normal decode
        Ok(())
    }

    /// Q1 measurement (`DS4_QWEN_SPEC=ksweep`): time qwen2_verify_fast for k in
    /// {1,2,4,8,16} to see whether the M=k verify pass is sub-linear in k (the M=k
    /// occupancy go/no-go). Reports median ms and ms-per-token; if per-token cost
    /// falls with k, the same weight reads are amortized across k columns.
    fn spec_verify_ksweep(&self) -> Result<()> {
        let (cfg, g, d, cap) = (&self.r.cfg, &self.r.g, &self.r.d, self.r.cap);
        let pos0 = self.kv.n_pos;
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                    if x > bv {
                        (i, x)
                    } else {
                        (bi, bv)
                    }
                })
                .0
        };
        // Build up to 16 real greedy tokens to feed the verify pass.
        let kmax = 16usize;
        if pos0 + kmax > cap {
            return Ok(());
        }
        let mut toks = Vec::with_capacity(kmax);
        let mut lg = self.logits.clone();
        for j in 0..kmax {
            let t = argmax(&lg);
            toks.push(t);
            lg = qwen2_decode_step_fast(t, cfg, g, d, cap, pos0 + j)?;
        }
        eprintln!("[qwen-ksweep] k  median_ms  ms_per_tok  (vs k=1 per-tok)");
        let mut base_per_tok = 0.0f64;
        for &k in &[1usize, 2, 4, 8, 16] {
            let block = &toks[..k];
            // warm
            for _ in 0..3 {
                seed_fast_kv_rings(cfg, d, &self.kv, cap)?;
                let _ = qwen2_verify_fast(block, cfg, g, d, cap, pos0)?;
            }
            let mut ts = Vec::new();
            for _ in 0..15 {
                seed_fast_kv_rings(cfg, d, &self.kv, cap)?;
                let t0 = std::time::Instant::now();
                let _ = qwen2_verify_fast(block, cfg, g, d, cap, pos0)?;
                ts.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = ts[ts.len() / 2];
            let per_tok = med / k as f64;
            if k == 1 {
                base_per_tok = per_tok;
            }
            eprintln!(
                "[qwen-ksweep] {k:2}  {med:8.3}  {per_tok:8.3}  ({:.2}x)",
                per_tok / base_per_tok
            );
        }
        seed_fast_kv_rings(cfg, d, &self.kv, cap)?; // restore
        Ok(())
    }

    /// Phase 1/2 MVP bench (`DS4_QWEN_SPEC=bench`): run N greedy tokens two ways —
    /// pure single-cb decode vs spec-decode (prompt-lookup draft + greedy-exact
    /// accept over the K-row verify forward) — and report tok/s, accept/step, and
    /// that the two token streams are IDENTICAL (greedy-exact ⇒ never diverges).
    fn spec_decode_bench(&self, prompt: &[usize]) -> Result<()> {
        use std::sync::atomic::AtomicU64;
        static DRAFT_US: AtomicU64 = AtomicU64::new(0);
        static VERIFY_US: AtomicU64 = AtomicU64::new(0);
        DRAFT_US.store(0, std::sync::atomic::Ordering::Relaxed);
        VERIFY_US.store(0, std::sync::atomic::Ordering::Relaxed);
        let (cfg, g, d, cap) = (&self.r.cfg, &self.r.g, &self.r.d, self.r.cap);
        let n_gen = 120usize;
        let k = std::env::var("DS4_SPEC_K")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5usize); // block = 1 sampled + up to K-1 drafts
        let ngram = std::env::var("DS4_SPEC_NGRAM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2usize);
        let p = self.kv.n_pos;
        if p + n_gen + k >= cap {
            return Ok(());
        }
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                    if x > bv {
                        (i, x)
                    } else {
                        (bi, bv)
                    }
                })
                .0
        };

        // Pure greedy reference (fresh rings).
        seed_fast_kv_rings(cfg, d, &self.kv, cap)?;
        let mut greedy = Vec::with_capacity(n_gen);
        let mut lg = self.logits.clone();
        let t_g = std::time::Instant::now();
        let mut greedy_margin = Vec::with_capacity(n_gen);
        for j in 0..n_gen {
            // top-2 margin at this greedy step: if the runner-up is within verify's fp-drift
            // (~1e-2), the numerically-distinct verify forward can validly pick the runner-up.
            let mut top1 = f32::NEG_INFINITY;
            let mut top2 = f32::NEG_INFINITY;
            let mut a1 = 0usize;
            for (i, &x) in lg.iter().enumerate() {
                if x > top1 {
                    top2 = top1;
                    top1 = x;
                    a1 = i;
                } else if x > top2 {
                    top2 = x;
                }
            }
            greedy_margin.push(top1 - top2);
            greedy.push(a1);
            lg = qwen2_decode_step_fast(a1, cfg, g, d, cap, p + j)?;
        }
        let greedy_ms = t_g.elapsed().as_millis().max(1);

        // Optional GPU DRAFT MODEL (DS4_DRAFT_GGUF=<0.6B gguf>): a second Qwen3 on the
        // SAME dispatcher (disjoint KV base + f32 cache prefix). Prefilled with the same
        // prompt; produces K-1 drafts per step via its own fast decode. When unset, the
        // training-free prompt-lookup n-gram drafter is used (original behaviour).
        let mut drafter: Option<QwenDrafter> = match std::env::var("DS4_DRAFT_GGUF") {
            Ok(dp) if !dp.is_empty() => {
                let mut dr = QwenDrafter::open(Path::new(&dp))?;
                dr.prefill(prompt, d, cap)?;
                eprintln!(
                    "ds4-draft: prefilled draft on {} prompt tokens",
                    prompt.len()
                );
                Some(dr)
            }
            _ => None,
        };

        // Spec-decode (fresh rings): prompt-lookup draft + greedy-exact accept.
        seed_fast_kv_rings(cfg, d, &self.kv, cap)?;
        let mut hist: Vec<usize> = prompt.to_vec();
        let mut spec = Vec::with_capacity(n_gen + k);
        let mut lg = self.logits.clone();
        let mut pos = p;
        let (mut steps, mut accepted, mut verifies) = (0usize, 0usize, 0usize);
        let t_s = std::time::Instant::now();
        while spec.len() < n_gen {
            let t0 = argmax(&lg);
            let drafts = if let Some(dr) = drafter.as_mut() {
                // Draft model: continue the committed stream (hist + t0) with K-1 drafts.
                let mut committed_hist = hist.clone();
                committed_hist.push(t0);
                let td = std::time::Instant::now();
                let out = dr.draft(&committed_hist, k - 1, d, cap)?;
                DRAFT_US.fetch_add(
                    td.elapsed().as_micros() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                out
            } else {
                let mut lookup = hist.clone();
                lookup.push(t0);
                prompt_lookup_draft(&lookup, k - 1, ngram)
            };
            if drafts.is_empty() {
                spec.push(t0);
                hist.push(t0);
                lg = qwen2_decode_step_fast(t0, cfg, g, d, cap, pos)?;
                pos += 1;
                steps += 1;
                continue;
            }
            let block: Vec<usize> = std::iter::once(t0).chain(drafts.iter().copied()).collect();
            let tv = std::time::Instant::now();
            let rows = qwen2_verify_fast(&block, cfg, g, d, cap, pos)?;

            VERIFY_US.fetch_add(
                tv.elapsed().as_micros() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            verifies += 1;
            let mut committed = vec![t0];
            let mut a = 0usize;
            for (j, &dj) in drafts.iter().enumerate() {
                if dj == argmax(&rows[j]) {
                    committed.push(dj);
                    a += 1;
                } else {
                    break;
                }
            }
            for &t in &committed {
                spec.push(t);
                hist.push(t);
            }
            lg = rows[a].clone(); // logits for the next position (pos + committed.len())
            pos += committed.len();
            steps += 1;
            accepted += a;
        }
        let spec_ms = t_s.elapsed().as_millis().max(1);
        if drafter.is_some() && std::env::var("DS4_SPEC_TIMING").as_deref() == Ok("1") {
            eprintln!(
                "[qwen-spec-timing] draft total {} ms / verify total {} ms (of spec {} ms)",
                DRAFT_US.load(std::sync::atomic::Ordering::Relaxed) / 1000,
                VERIFY_US.load(std::sync::atomic::Ordering::Relaxed) / 1000,
                spec_ms,
            );
        }
        let identical = greedy[..n_gen] == spec[..n_gen];
        // Tie-tolerant correctness: spec-decode runs the target through the batched verify
        // forward, which is numerically distinct from the sequential decode by ~1e-2 (proven
        // argmax-equal in spec_verify_selftest). At a greedy top-2 margin below that drift the
        // two forwards can validly disagree -- that is an fp tie, NOT an accept-logic error.
        // A mismatch at a LARGE margin would be a real bug. FP_TIE_MARGIN is the verify drift.
        const FP_TIE_MARGIN: f32 = 5.0e-2;
        // Correctness is decided at the FIRST divergence only. If greedy and spec first differ
        // at a position whose greedy top-2 margin is below verify's fp-drift, that flip is a
        // valid fp tie -- and from there the two streams follow DIFFERENT-but-equally-valid
        // greedy paths, so comparing later positions to the fixed greedy stream is meaningless.
        // A first divergence at a LARGE margin is a real accept-logic error.
        let first = (0..n_gen).find(|&i| greedy[i] != spec[i]);
        let (correct, first_margin, tie_flips, real_errors) = match first {
            None => (true, 0.0f32, 0usize, 0usize),
            Some(i) if greedy_margin[i] < FP_TIE_MARGIN => (true, greedy_margin[i], 1usize, 0usize),
            Some(i) => (false, greedy_margin[i], 0usize, 1usize),
        };
        let _ = first_margin;
        if !identical && std::env::var("DS4_SPEC_DIVERGE_DBG").as_deref() == Ok("1") {
            if let Some(i) = (0..n_gen).find(|&i| greedy[i] != spec[i]) {
                eprintln!(
                    "[spec-diverge] first mismatch at gen idx {i}: greedy={} spec={} margin={:.4} class={} | greedy[{}..{}]={:?} spec={:?}",
                    greedy[i], spec[i], greedy_margin[i],
                    if greedy_margin[i] < FP_TIE_MARGIN { "FP_TIE" } else { "REAL_ERROR" },
                    i.saturating_sub(2), (i+3).min(n_gen),
                    &greedy[i.saturating_sub(2)..(i+3).min(n_gen)],
                    &spec[i.saturating_sub(2)..(i+3).min(n_gen)],
                );
            }
        }
        eprintln!(
            "[qwen-spec-bench] gen={n_gen} | greedy {greedy_ms}ms ({:.1} tok/s)  spec {spec_ms}ms ({:.1} tok/s)  speedup={:.2}x | verifies={verifies} accept/verify={:.2} | output_identical={identical} correct(tie-tolerant)={correct} tie_flips={tie_flips} real_errors={real_errors}",
            n_gen as f64 / (greedy_ms as f64 / 1e3),
            n_gen as f64 / (spec_ms as f64 / 1e3),
            greedy_ms as f64 / spec_ms as f64,
            if verifies > 0 { accepted as f64 / verifies as f64 } else { 0.0 },
        );
        seed_fast_kv_rings(cfg, d, &self.kv, cap)?; // restore
        Ok(())
    }

    // NOTE: a draft-model agreement probe was prototyped here but REMOVED — it
    // opened a second QwenDecodeRunner (a second MetalDispatcher) inside the
    // process, which hit "Context leak detected" + a hung request (the two-Metal-
    // instance hazard this repo warns about). A real draft-model spec-decode would
    // need ONE dispatcher multiplexed across target+draft, not two — a separate
    // infra effort. See the campaign write-up in memory.
}

/// Prompt-lookup (n-gram) drafter: find the most recent earlier occurrence of the
/// last `ngram` tokens of `hist` and return the up-to-`k` tokens that followed it
/// (empty if no match). No draft model — cheap, strong on extractive/repetitive
/// content, weak on open reasoning text.
fn prompt_lookup_draft(hist: &[usize], k: usize, ngram: usize) -> Vec<usize> {
    if k == 0 || hist.len() < ngram + 1 {
        return Vec::new();
    }
    let suffix = &hist[hist.len() - ngram..];
    for start in (0..hist.len() - ngram).rev() {
        if &hist[start..start + ngram] == suffix {
            let from = start + ngram;
            let take = k.min(hist.len().saturating_sub(from));
            if take > 0 {
                return hist[from..from + take].to_vec();
            }
        }
    }
    Vec::new()
}

/// One dense-Qwen2 per-token forward on Metal. Returns the next-token logits
/// (`[vocab]`) and appends this token's K/V to `kv`. The math mirrors
/// `deepseek_metal::engine::Transformer::forward_one` exactly.
fn qwen2_decode_step(
    tok: usize,
    cfg: &DefaultsQwen2,
    g: &ShardedGguf,
    d: &MetalDispatcher,
    kv: &mut QwenKvCache,
) -> Result<Vec<f32>> {
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let dh = cfg.head_dim;
    let group = (nh / nkv.max(1)).max(1); // GQA: q-heads per kv-head (12/2 = 6)
    let inter = cfg.intermediate_size;
    let eps = cfg.rms_norm_eps;
    let theta = cfg.rope_theta;
    let conv = rope_conv();
    let pos = kv.n_pos; // absolute position of this token
    let kv_row = nkv * dh; // floats appended per position
                           // single-query attention on the GPU (fp-equivalent to the CPU loop).
                           // Enabler for chained decode; opt-in while measured. `dh` must be pow2 ≤ 256.
    let gpu_attn_env = std::env::var("DS4_QWEN_GPU_ATTN");
    let attn_verify = matches!(gpu_attn_env.as_deref(), Ok("verify"));
    let gpu_attn = (matches!(gpu_attn_env.as_deref(), Ok("1")) || attn_verify)
        && dh.is_power_of_two()
        && dh <= 256;

    let has_bias = g.handle(&nm(0, "attn_q_bias")).is_some(); // Qwen2/2.5 yes, Qwen3 no
    let has_qk = g.handle(&nm(0, "attn_q_norm")).is_some(); // Qwen3 QK-Norm

    // Embedding lookup (one row from the quantized table).
    let mut x = embed_row(g, tok, hidden)?;

    for l in 0..cfg.num_hidden_layers {
        // input_layernorm
        let xin = d.glm_rms_norm(&x, &wf32(g, &nm(l, "attn_norm"))?, eps)?;

        // Q/K/V projections + optional bias (Qwen2) + optional QK-Norm (Qwen3).
        let mut q = matvec(d, g, &nm(l, "attn_q"), &xin, nh * dh)?;
        let mut k = matvec(d, g, &nm(l, "attn_k"), &xin, nkv * dh)?;
        let mut v = matvec(d, g, &nm(l, "attn_v"), &xin, nkv * dh)?;
        if has_bias {
            add_bias(&mut q, &wf32(g, &nm(l, "attn_q_bias"))?);
            add_bias(&mut k, &wf32(g, &nm(l, "attn_k_bias"))?);
            add_bias(&mut v, &wf32(g, &nm(l, "attn_v_bias"))?);
        }
        if has_qk {
            qk_norm_inplace(&mut q, &wf32(g, &nm(l, "attn_q_norm"))?, nh, dh, eps);
            qk_norm_inplace(&mut k, &wf32(g, &nm(l, "attn_k_norm"))?, nkv, dh, eps);
        }

        // RoPE on Q (per q-head) and K (per kv-head), full head_dim, at `pos`.
        for h in 0..nh {
            rope_apply(&mut q[h * dh..h * dh + dh], dh, pos, theta, conv);
        }
        for h in 0..nkv {
            rope_apply(&mut k[h * dh..h * dh + dh], dh, pos, theta, conv);
        }

        // Append this token's K/V to the layer cache.
        kv.k[l].extend_from_slice(&k);
        kv.v[l].extend_from_slice(&v);

        // GQA causal attention over positions 0..=pos (single query = this token).
        let seq = pos + 1;
        let scale = 1.0f32 / (dh as f32).sqrt();
        let attn_out = if gpu_attn {
            let g =
                d.qwen_attn_decode(&q, &kv.k[l], &kv.v[l], nh, dh, kv_row, group, seq, scale)?;
            if attn_verify {
                let c =
                    qwen_cpu_attention(&q, &kv.k[l], &kv.v[l], nh, dh, kv_row, group, seq, scale);
                let md = g
                    .iter()
                    .zip(&c)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("[qwen-attn] layer {l} seq={seq} max|Δ|(gpu vs cpu)={md:e}");
            }
            g
        } else {
            qwen_cpu_attention(&q, &kv.k[l], &kv.v[l], nh, dh, kv_row, group, seq, scale)
        };

        // O projection (no bias) + residual.
        let o = matvec(d, g, &nm(l, "attn_output"), &attn_out, hidden)?;
        for i in 0..hidden {
            x[i] += o[i];
        }

        // post_attention_layernorm
        let xin2 = d.glm_rms_norm(&x, &wf32(g, &nm(l, "ffn_norm"))?, eps)?;

        // Dense SwiGLU MLP: down( silu(gate) * up ).
        let gate = matvec(d, g, &nm(l, "ffn_gate"), &xin2, inter)?;
        let up = matvec(d, g, &nm(l, "ffn_up"), &xin2, inter)?;
        let act = d.glm_silu_mul(&gate, &up)?;
        let down = matvec(d, g, &nm(l, "ffn_down"), &act, hidden)?;
        for i in 0..hidden {
            x[i] += down[i];
        }
    }

    // Final norm + lm-head (`output.weight`, or tied `token_embd.weight`).
    let xf = d.glm_rms_norm(&x, &wf32(g, "output_norm.weight")?, eps)?;
    let lm_name = if g.handle("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let logits = matvec(d, g, lm_name, &xf, cfg.vocab_size)?;

    kv.n_pos += 1;
    Ok(logits)
}

/// Batched prompt prefill: run ALL `prompt` tokens through one forward per layer
/// instead of `P` sequential [`qwen2_decode_step`] calls. Each projection becomes
/// a single `[P×d_in]@Wᵀ` matmul on the GPU; RMSNorm/SiLU stay on the GPU (batched
/// kernels, one dispatch each); bias-add, RoPE, the causal GQA attention, and the
/// residual adds run on the CPU over the whole batch. Populates the KV cache for
/// positions `[pos0, pos0+P)` (where `pos0 = kv.n_pos` at entry) and returns the
/// LAST token's next-token logits.
///
/// Numerically equivalent to calling [`qwen2_decode_step`] `P` times: the matmul /
/// rms / silu kernels are bit-identical to their per-row matvec counterparts, and
/// the attention/RoPE/bias/residual math is the exact same f32 arithmetic. The win
/// is dispatch count: ~10·L GPU submits for the whole prompt vs ~10·L·P.
fn qwen2_prefill_batched(
    prompt: &[usize],
    cfg: &DefaultsQwen2,
    g: &ShardedGguf,
    d: &MetalDispatcher,
    kv: &mut QwenKvCache,
) -> Result<Vec<f32>> {
    let p = prompt.len();
    if p == 0 {
        return Ok(Vec::new());
    }
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let dh = cfg.head_dim;
    let group = (nh / nkv.max(1)).max(1);
    let inter = cfg.intermediate_size;
    let eps = cfg.rms_norm_eps;
    let theta = cfg.rope_theta;
    let conv = rope_conv();
    let kv_row = nkv * dh; // floats appended per position
    let qrow = nh * dh; // Q floats per token
    let pos0 = kv.n_pos; // absolute position of prompt[0]

    let has_bias = g.handle(&nm(0, "attn_q_bias")).is_some(); // Qwen2/2.5 yes, Qwen3 no
    let has_qk = g.handle(&nm(0, "attn_q_norm")).is_some(); // Qwen3 QK-Norm

    // Embedding gather → X = [P, hidden].
    let mut x = vec![0.0f32; p * hidden];
    for (i, &t) in prompt.iter().enumerate() {
        let row = embed_row(g, t, hidden)?;
        x[i * hidden..i * hidden + hidden].copy_from_slice(&row);
    }

    for l in 0..cfg.num_hidden_layers {
        // input_layernorm (batched, one dispatch over all P rows).
        let xin = d.glm_rms_norm_rows(&x, &wf32(g, &nm(l, "attn_norm"))?, p, hidden, eps)?;

        // Q/K/V projections (one matmul each) + optional bias (Qwen2) + optional
        // per-head QK-Norm (Qwen3) before RoPE.
        let mut q = matmul_rows(d, g, &nm(l, "attn_q"), &xin, p, hidden, qrow)?;
        let mut k = matmul_rows(d, g, &nm(l, "attn_k"), &xin, p, hidden, kv_row)?;
        let mut v = matmul_rows(d, g, &nm(l, "attn_v"), &xin, p, hidden, kv_row)?;
        if has_bias {
            add_bias_rows(&mut q, &wf32(g, &nm(l, "attn_q_bias"))?, p, qrow);
            add_bias_rows(&mut k, &wf32(g, &nm(l, "attn_k_bias"))?, p, kv_row);
            add_bias_rows(&mut v, &wf32(g, &nm(l, "attn_v_bias"))?, p, kv_row);
        }
        if has_qk {
            qk_norm_inplace(&mut q, &wf32(g, &nm(l, "attn_q_norm"))?, p * nh, dh, eps);
            qk_norm_inplace(&mut k, &wf32(g, &nm(l, "attn_k_norm"))?, p * nkv, dh, eps);
        }

        // RoPE per token per head at absolute position pos0+i.
        for i in 0..p {
            let pos = pos0 + i;
            for h in 0..nh {
                rope_apply(
                    &mut q[i * qrow + h * dh..i * qrow + h * dh + dh],
                    dh,
                    pos,
                    theta,
                    conv,
                );
            }
            for h in 0..nkv {
                rope_apply(
                    &mut k[i * kv_row + h * dh..i * kv_row + h * dh + dh],
                    dh,
                    pos,
                    theta,
                    conv,
                );
            }
        }

        // Append all P tokens' K/V (positions pos0..pos0+P) to the layer cache.
        kv.k[l].extend_from_slice(&k);
        kv.v[l].extend_from_slice(&v);
        let kcache = &kv.k[l];
        let vcache = &kv.v[l];
        let scale = 1.0f32 / (dh as f32).sqrt();

        // Causal GQA attention: query i (abs pos pos0+i) attends keys 0..=pos0+i.
        // Parallelized over query rows (disjoint output slices, shared KV reads).
        let mut attn_out = vec![0.0f32; p * qrow];
        let nthreads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(p)
            .max(1);
        let rows_per = p.div_ceil(nthreads);
        std::thread::scope(|s| {
            for (ti, chunk) in attn_out.chunks_mut(rows_per * qrow).enumerate() {
                let q = &q;
                s.spawn(move || {
                    let row_start = ti * rows_per;
                    let rows_here = chunk.len() / qrow;
                    for r in 0..rows_here {
                        let i = row_start + r;
                        let seq = pos0 + i + 1; // keys 0..seq (causal)
                        for h in 0..nh {
                            let kvh = h / group;
                            let qh = &q[i * qrow + h * dh..i * qrow + h * dh + dh];
                            let mut lg = vec![0.0f32; seq];
                            let mut maxl = f32::NEG_INFINITY;
                            for t in 0..seq {
                                let base = t * kv_row + kvh * dh;
                                let kt = &kcache[base..base + dh];
                                let mut dot = 0.0f32;
                                for e in 0..dh {
                                    dot += qh[e] * kt[e];
                                }
                                let sm = dot * scale;
                                lg[t] = sm;
                                if sm > maxl {
                                    maxl = sm;
                                }
                            }
                            let mut denom = 0.0f32;
                            for s in lg.iter_mut() {
                                *s = (*s - maxl).exp();
                                denom += *s;
                            }
                            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                            let ob = r * qrow + h * dh; // within this thread's chunk
                            for t in 0..seq {
                                let pr = lg[t] * inv;
                                if pr == 0.0 {
                                    continue;
                                }
                                let base = t * kv_row + kvh * dh;
                                let vt = &vcache[base..base + dh];
                                for e in 0..dh {
                                    chunk[ob + e] += pr * vt[e];
                                }
                            }
                        }
                    }
                });
            }
        });

        // O projection (no bias) + residual.
        let o = matmul_rows(d, g, &nm(l, "attn_output"), &attn_out, p, qrow, hidden)?;
        for i in 0..p * hidden {
            x[i] += o[i];
        }

        // post_attention_layernorm + dense SwiGLU MLP: down( silu(gate) * up ).
        let xin2 = d.glm_rms_norm_rows(&x, &wf32(g, &nm(l, "ffn_norm"))?, p, hidden, eps)?;
        let gate = matmul_rows(d, g, &nm(l, "ffn_gate"), &xin2, p, hidden, inter)?;
        let up = matmul_rows(d, g, &nm(l, "ffn_up"), &xin2, p, hidden, inter)?;
        let act = d.glm_silu_mul(&gate, &up)?; // elementwise over all P·inter
        let down = matmul_rows(d, g, &nm(l, "ffn_down"), &act, p, inter, hidden)?;
        for i in 0..p * hidden {
            x[i] += down[i];
        }
    }

    kv.n_pos = pos0 + p;

    // Only the LAST token's logits are needed to seed generation.
    let last = &x[(p - 1) * hidden..p * hidden];
    let xf = d.glm_rms_norm(last, &wf32(g, "output_norm.weight")?, eps)?;
    let lm_name = if g.handle("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    matvec(d, g, lm_name, &xf, cfg.vocab_size)
}

/// KV-ring `kv_buffer_or_alloc` key base for the fast path — offset well past any
/// layer-indexed keys the DeepSeek/GLM engines use (they never share a process,
/// but the offset makes collisions impossible regardless).
const QWEN_FAST_KV_BASE: u32 = 5000;

/// KV-ring key base for a SECONDARY (draft) Qwen model sharing ONE dispatcher with
/// the target. The target uses `QWEN_FAST_KV_BASE + layer*2` (≤ 5000 + 36*2 = 5072
/// for the 4B); the draft uses `QWEN_DRAFT_KV_BASE + layer*2` (≤ 6000 + 28*2 = 6056
/// for the 0.6B) — DISJOINT ranges, so the two models' resident KV rings never
/// collide in `kv_cache_buffers` (keyed by the u32 layer id). See spec_decode_bench.
const QWEN_DRAFT_KV_BASE: u32 = 6000;

/// f32-weight-cache key prefix for the draft. The name-keyed `glm_f32_weight_cache`
/// (norms / qk-norms / biases) would otherwise collide with the target's
/// same-named tensors (`blk.L.attn_norm.weight` …) but DIFFERENT data. Prefixing the
/// cache key (NOT the GGUF handle lookup) namespaces the draft's f32 weights.
const QWEN_DRAFT_WKEY: &str = "draft/";

/// A second (smaller) Qwen3 model driven as a speculative DRAFTER on the SAME
/// [`MetalDispatcher`] as the target. It owns only its own GGUF + config; the GPU
/// device / queue / kernels are the target's (a dispatcher is shareable — one is
/// all you need). Its resident KV rings live at [`QWEN_DRAFT_KV_BASE`] (disjoint
/// from the target's [`QWEN_FAST_KV_BASE`] range) and its f32 weights are cached
/// under the [`QWEN_DRAFT_WKEY`] prefix, so target + draft never collide.
///
/// `dpos` tracks how many leading positions of the draft's KV rings are
/// AUTHORITATIVE (written for committed tokens). Speculative draft tokens beyond a
/// committed prefix write ring slots that are simply overwritten next iteration.
struct QwenDrafter {
    cfg: DefaultsQwen2,
    g: ShardedGguf,
    /// Positions with authoritative KV in the draft rings (committed history len).
    dpos: usize,
}

impl QwenDrafter {
    /// Open the draft GGUF (must be a fast-path-supported quant, same as the target).
    fn open(path: &Path) -> Result<Self> {
        let g = ShardedGguf::open(path)?;
        let cfg = DefaultsQwen2::from_gguf(g.meta_gguf())?;
        anyhow::ensure!(
            qwen_fast_supported(&cfg, &g),
            "draft GGUF {path:?}: unsupported quant for the fast path"
        );
        eprintln!(
            "ds4-draft: loaded draft model L={} d={} (KV base {QWEN_DRAFT_KV_BASE})",
            cfg.num_hidden_layers, cfg.hidden_size
        );
        Ok(Self { cfg, g, dpos: 0 })
    }

    /// One draft fast-decode step at absolute position `pos`; appends KV to the
    /// draft rings and returns the draft's next-token logits.
    fn step(&self, tok: usize, d: &MetalDispatcher, cap: usize, pos: usize) -> Result<Vec<f32>> {
        qwen2_decode_step_fast_kv(
            tok,
            &self.cfg,
            &self.g,
            d,
            cap,
            pos,
            QWEN_DRAFT_KV_BASE,
            QWEN_DRAFT_WKEY,
        )
    }

    /// Prefill the draft rings with `prompt[..P-1]` (the last prompt token is fed as
    /// the first `seed` at spec-decode start, mirroring the target's decode contract).
    /// Leaves `dpos = P-1`. Cheap: P per-token fast steps on the tiny draft model.
    fn prefill(&mut self, prompt: &[usize], d: &MetalDispatcher, cap: usize) -> Result<()> {
        // Feed prompt[0..P-1]; the target's spec loop seeds with prompt[P-1]→t0 flow via
        // its own logits, and we re-sync the draft to the committed stream each step.
        let upto = prompt.len().saturating_sub(1);
        for (i, &t) in prompt.iter().take(upto).enumerate() {
            let _ = self.step(t, d, cap, i)?;
        }
        self.dpos = upto;
        Ok(())
    }

    /// Produce up to `k` draft tokens continuing `committed` (the full committed token
    /// history). First re-sync the draft KV to any committed tokens it has not yet
    /// authoritatively stored (`committed[dpos..]`), then autoregress `k` speculative
    /// tokens via greedy argmax. Returns the drafts; `dpos` is left at the committed
    /// length (speculative KV writes past it are stale + overwritten next call).
    fn draft(
        &mut self,
        committed: &[usize],
        k: usize,
        d: &MetalDispatcher,
        cap: usize,
    ) -> Result<Vec<usize>> {
        // Re-sync: feed committed tokens the draft has not authoritatively stored, but
        // STOP BEFORE the last committed token -- it is fed as the FIRST autoregress step
        // below, whose logits the first draft is sampled from. Feeding it here too (the
        // previous behaviour) wrote its KV at BOTH dpos and dpos+1 and generated draft 0
        // from a duplicated position, desyncing the draft rings on every call.
        let last_committed = committed.len().saturating_sub(1);
        while self.dpos < last_committed {
            let t = committed[self.dpos];
            let _ = self.step(t, d, cap, self.dpos)?;
            self.dpos += 1;
        }
        // Autoregress k speculative drafts from the last committed token's continuation.
        let mut drafts = Vec::with_capacity(k);
        let mut pos = self.dpos;
        let mut last = *committed.last().unwrap();
        for _ in 0..k {
            if pos + 1 >= cap {
                break;
            }
            let lg = self.step(last, d, cap, pos)?;
            pos += 1;
            let nxt = argmax_usize(&lg);
            drafts.push(nxt);
            last = nxt;
        }
        // dpos stays at committed length; speculative writes at committed_len.. are stale.
        Ok(drafts)
    }
}

fn argmax_usize(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
            if x > bv {
                (i, x)
            } else {
                (bi, bv)
            }
        })
        .0
}

/// buffer decode: the ENTIRE per-token forward (embedding →
/// L×{rms, q/k/v matvec+bias, NEOX rope, KV-store, GQA attention, o matvec+resid,
/// rms, gate/up matvec, silu, down matvec+resid} → final rms → lm-head) is encoded
/// into ONE `BatchScope` and committed with a SINGLE wait — vs ~282 commit-waits in
/// [`qwen2_decode_step`]. K/V live in GPU-resident ring buffers (`kv_buffer_or_alloc`,
/// keyed per layer), written at `slot = pos`; attention reads `0..=pos` from the ring.
///
/// Numerically fp-equivalent to [`qwen2_decode_step`] (same Q4_K/Q6_K matvec kernels;
/// rope/attention reorder fp ops slightly). Requires all projection weights to be a
/// batched-matvec-supported quant (Q4_K/Q6_K/Q8_0/Q5_K) — errors otherwise so the
/// caller can fall back. `pos` is this token's absolute position; the ring for each
/// layer must already hold positions `0..pos` (fast prefill writes them in order).
#[allow(clippy::too_many_arguments)]
fn qwen2_decode_step_fast(
    tok: usize,
    cfg: &DefaultsQwen2,
    g: &ShardedGguf,
    d: &MetalDispatcher,
    cap: usize,
    pos: usize,
) -> Result<Vec<f32>> {
    qwen2_decode_step_fast_kv(tok, cfg, g, d, cap, pos, QWEN_FAST_KV_BASE, "")
}

/// KV-base + f32-cache-prefix-parameterized variant of [`qwen2_decode_step_fast`].
/// The target calls the wrapper above (`kv_base = QWEN_FAST_KV_BASE`, no prefix);
/// the draft passes `QWEN_DRAFT_KV_BASE` + `QWEN_DRAFT_WKEY` so its resident rings
/// and its name-keyed f32 weight cache do not collide with the target's on the
/// SHARED dispatcher. `wkey` prefixes ONLY the f32 cache key, never the GGUF lookup.
#[allow(clippy::too_many_arguments)]
/// Profiling ablations for the fast decode step.
///
/// Skipping an op class and measuring the tok/s delta attributes its cost. The engine has
/// no per-kernel timer -- `DS4_OP_TRACE` times whole command buffers and the fused decode
/// is one buffer per step -- so ablation is the available attribution method.
///
/// ABLATED RUNS PRODUCE GARBAGE OUTPUT. These are a measurement tool only; every one is
/// opt-in and off by default, and none is a fast path.
#[inline]
fn ablate(which: &str) -> bool {
    std::env::var(which).ok().as_deref() == Some("1")
}

fn qwen2_decode_step_fast_kv(
    tok: usize,
    cfg: &DefaultsQwen2,
    g: &ShardedGguf,
    d: &MetalDispatcher,
    cap: usize,
    pos: usize,
    kv_base: u32,
    wkey: &str,
) -> Result<Vec<f32>> {
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let dh = cfg.head_dim;
    let group = (nh / nkv.max(1)).max(1);
    let inter = cfg.intermediate_size;
    let eps = cfg.rms_norm_eps;
    let theta = cfg.rope_theta;
    let kv_row = nkv * dh;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let seq = pos + 1;
    let ring_bytes = cap.max(seq) * kv_row * std::mem::size_of::<f32>();
    debug_assert!(pos < cap, "qwen fast: pos {pos} >= cap {cap}");
    let has_bias = g.handle(&nm(0, "attn_q_bias")).is_some(); // Qwen2/2.5 yes, Qwen3 no
    let has_qk = g.handle(&nm(0, "attn_q_norm")).is_some(); // Qwen3 QK-Norm

    let scope = d.batch_scope();
    // hold ONE shared serial compute encoder for the whole
    // token (DS4_DECODE_SHARED_ENC=1, needs shared_active_guard's DS4_CHUNK_SHARED_ENC=1).
    // The prior attempt (comment below) collided with the concurrent matvec encoder; that
    // now routes through the shared encoder when active, so there is no collision. Pair
    // with DS4_UNTRACKED=1 so the only ordering is the explicit memoryBarrierWithScope.
    let _decode_shared_enc = if std::env::var("DS4_DECODE_SHARED_ENC").as_deref() == Ok("1") {
        Some(crate::macos::shared_active_guard())
    } else {
        None
    };
    // Decode-graph ACTIVE mode: the planner controls barriers explicitly. Requires
    // the shared encoder (explicit memoryBarrier), so force it on for this step and
    // enter graph-active (end_shared_compute_enc becomes a no-op; graph_before emits
    // barriers only at true dependency edges). Restored on drop.
    let concurrent_decode = std::env::var("DS4_DECODE_CONCURRENT").as_deref() == Ok("1");
    let _graph_guard =
        if concurrent_decode || std::env::var("DS4_DECODE_GRAPH_ACTIVE").as_deref() == Ok("1") {
            let sg = crate::macos::shared_active_guard();
            crate::macos::set_graph_active(true);
            if concurrent_decode {
                crate::macos::set_shared_enc_concurrent(true);
                crate::macos::cc_token_start();
            }
            Some((sg, GraphActiveGuard))
        } else {
            None
        };
    // Phase 2.1 (single shared encoder in decode) was TRIED here via
    // `crate::macos::shared_active_guard()` and measured NEUTRAL — 0/8 argmax mismatches
    // (coherent) but no decode speedup (1.5B 43.57→43.38, 4B 24.78→24.78). The per-dispatch
    // buffer barrier re-inserts the GPU serialization, so collapsing the ~534 encoders/token
    // only saves CPU encoder-create overhead, which isn't on the decode critical path here.
    // Reverted (it would also overload DS4_CHUNK_SHARED_ENC). See QWEN3_METAL_PARITY_PLAN.md.

    // Embedding (CPU dequant of one row → resident) then the layer stack. The
    // CPU embed is ~0.3% of the token (measured) — not worth a GPU dequant kernel;
    // the ~25ms/token is the single cb's GPU matvec compute + per-cb tax.
    let mut x = d.resident_f32(&embed_row(g, tok, hidden)?);

    let strip = std::env::var("DS4_STRIP_NONMATVEC").as_deref() == Ok("1");
    for l in 0..cfg.num_hidden_layers {
        let an = scope.glm_weight_f32_cached(&format!("{wkey}{}", nm(l, "attn_norm")), || {
            wf32(g, &nm(l, "attn_norm"))
        })?;
        let xin = if strip {
            x.clone()
        } else {
            scope.graph_before(&[&x], None);
            scope.role_tag("xin");
            let r = scope.encode_glm_rms_norm(&x, &an, eps)?;
            scope.graph_after(&r);
            r
        };
        let _ = &an;

        // Q/K/V are 3 independent matvecs on the same `xin` → one concurrent encoder
        // (DS4_QWEN_CONCURRENT=1; else serial fused). Bias folds into the epilogue; QK-Norm
        // (Qwen3) is applied to Q/K after, in the same order as the per-op path.
        let (qb, qtt, _) = g.raw_handle(&nm(l, "attn_q"))?;
        let (kb, ktt, _) = g.raw_handle(&nm(l, "attn_k"))?;
        let (vb, vtt, _) = g.raw_handle(&nm(l, "attn_v"))?;
        let (qbias, kbias, vbias) =
            if has_bias {
                (
                    Some(scope.glm_weight_f32_cached(
                        &format!("{wkey}{}", nm(l, "attn_q_bias")),
                        || wf32(g, &nm(l, "attn_q_bias")),
                    )?),
                    Some(scope.glm_weight_f32_cached(
                        &format!("{wkey}{}", nm(l, "attn_k_bias")),
                        || wf32(g, &nm(l, "attn_k_bias")),
                    )?),
                    Some(scope.glm_weight_f32_cached(
                        &format!("{wkey}{}", nm(l, "attn_v_bias")),
                        || wf32(g, &nm(l, "attn_v_bias")),
                    )?),
                )
            } else {
                (None, None, None)
            };
        // F3: DS4_FUSE_QKV=1 fuses Q/K/V into one kernel sharing the x-load (occupancy).
        // Requires no bias (Qwen3) and all-Q4_K. Else the concurrent path.
        let use_f3 = std::env::var("DS4_FUSE_QKV").as_deref() == Ok("1")
            && !has_bias
            && matches!(qtt, ds4_engine::gguf::GgmlType::Q4_K)
            && matches!(ktt, ds4_engine::gguf::GgmlType::Q4_K)
            && matches!(vtt, ds4_engine::gguf::GgmlType::Q4_K);
        let (mut q, mut k, v) = if use_f3 {
            scope.encode_glm_qkv_fused(qb, kb, vb, &xin, hidden, nh * dh, kv_row)?
        } else {
            scope.role_tag_multi(&["q_proj", "k_proj", "v_proj"]);
            crate::macos::conc_group_enter();
            let mut qkv = scope.encode_glm_matvec_qk_concurrent(&[
                (qb, &xin, nh * dh, qtt, qbias.as_ref()),
                (kb, &xin, kv_row, ktt, kbias.as_ref()),
                (vb, &xin, kv_row, vtt, vbias.as_ref()),
            ])?;
            let v = qkv.pop().unwrap();
            let k = qkv.pop().unwrap();
            let q = qkv.pop().unwrap();
            crate::macos::conc_group_leave();
            scope.graph_before(&[&xin], None);
            scope.graph_after(&q);
            scope.graph_after(&k);
            scope.graph_after(&v);
            (q, k, v)
        };
        if has_qk {
            let qn = scope
                .glm_weight_f32_cached(&format!("{wkey}{}", nm(l, "attn_q_norm")), || {
                    wf32(g, &nm(l, "attn_q_norm"))
                })?;
            scope.graph_before(&[&q], Some(&q));
            scope.role_tag("q_norm");
            q = scope.encode_glm_rms_norm_rows(&q, &qn, nh, dh, eps)?;
            scope.graph_after(&q);
            let kn = scope
                .glm_weight_f32_cached(&format!("{wkey}{}", nm(l, "attn_k_norm")), || {
                    wf32(g, &nm(l, "attn_k_norm"))
                })?;
            scope.graph_before(&[&k], Some(&k));
            scope.role_tag("k_norm");
            k = scope.encode_glm_rms_norm_rows(&k, &kn, nkv, dh, eps)?;
            scope.graph_after(&k);
        }

        // NEOX RoPE on Q (per q-head) and K (per kv-head) at this position.
        let q = if strip {
            q
        } else {
            scope.graph_before(&[&q], Some(&q));
            scope.role_tag("q_rope");
            let r = scope.encode_qwen_rope_neox(&q, 1, nh, dh, pos, theta)?;
            scope.graph_after(&r);
            r
        };
        let k = if strip {
            k
        } else {
            scope.graph_before(&[&k], Some(&k));
            scope.role_tag("k_rope");
            let r = scope.encode_qwen_rope_neox(&k, 1, nkv, dh, pos, theta)?;
            scope.graph_after(&r);
            r
        };

        // Append K/V into the layer's resident ring at slot=pos; attend over 0..=pos.
        let k_ring = d.kv_buffer_or_alloc(kv_base + (l as u32) * 2, ring_bytes);
        let v_ring = d.kv_buffer_or_alloc(kv_base + (l as u32) * 2 + 1, ring_bytes);
        let attn = if strip {
            let _ = (&k, &v, &k_ring, &v_ring);
            q.clone() // skip kv_store+attn; feed q as [qrow]
        } else {
            scope.encode_qwen_kv_store(&k, &v, &k_ring, &v_ring, kv_row, pos, 1)?;
            if crate::macos::graph_active() && !crate::macos::cc_on() {
                crate::macos::graph_emit_barrier();
            }
            scope.role_tag("attn");
            let r = scope.encode_qwen_attn_resident(
                &q, &k_ring, &v_ring, nh, dh, kv_row, group, seq, scale,
            )?;
            scope.graph_after(&r);
            r
        };

        // O-proj accumulates straight into the resident residual x (fused).
        let (ob, ott, _) = g.raw_handle(&nm(l, "attn_output"))?;
        scope.graph_before(&[&attn], Some(&x));
        x = scope.encode_glm_matvec_qk_fused(ob, &attn, hidden, ott, None, Some(&x))?;
        scope.graph_after(&x);

        let fnw = scope.glm_weight_f32_cached(&format!("{wkey}{}", nm(l, "ffn_norm")), || {
            wf32(g, &nm(l, "ffn_norm"))
        })?;
        let (gb, gtt, _) = g.raw_handle(&nm(l, "ffn_gate"))?;
        let (ub, utt, _) = g.raw_handle(&nm(l, "ffn_up"))?;
        let both_q4k = matches!(gtt, ds4_engine::gguf::GgmlType::Q4_K)
            && matches!(utt, ds4_engine::gguf::GgmlType::Q4_K);
        // F2: DS4_FUSE_RMS_SWIGLU=1 additionally folds ffn_norm into the fused
        // kernel — x + rms weight go straight in; normalized x never hits DRAM.
        // F1 (gate/up + inline SwiGLU) is DEFAULT-ON: codegen-emitted (mlir_to_msl
        // MulMvGateUpSwigluQ4KF32, golden-provenance-tested), coherence-gated (0/8), and
        // measured +6.5% on Qwen3-4B decode by collapsing the FFN from 5 dispatches
        // (rms, gate/up concurrent, silu_mul, down) to 2 (rms + fused gate/up/swiglu, down).
        // DS4_FUSE_SWIGLU=0 opts out. F2 (fold ffn_norm too) stays OPT-IN — measured -12%.
        let f1_default = both_q4k && std::env::var("DS4_FUSE_SWIGLU").as_deref() != Ok("0");
        let act = if std::env::var("DS4_FUSE_RMS_SWIGLU").as_deref() == Ok("1")
            && both_q4k
            && hidden <= 4096
        {
            scope.encode_glm_rms_gate_up_swiglu_fused(gb, ub, &fnw, &x, hidden, inter, eps)?
        } else if f1_default && !strip {
            scope.role_tag("xin2");
            let xin2 = scope.encode_glm_rms_norm(&x, &fnw, eps)?;
            scope.role_tag("act");
            scope.encode_glm_gate_up_swiglu_fused(gb, ub, &xin2, hidden, inter)?
        } else if strip {
            // matvec-only FFN: skip ffn rms (xin2=x) and silu (act=gate); keep gate,up,down matvecs.
            let xin2 = x.clone();
            crate::macos::conc_group_enter();
            let mut gu = scope.encode_glm_matvec_qk_concurrent(&[
                (gb, &xin2, inter, gtt, None),
                (ub, &xin2, inter, utt, None),
            ])?;
            crate::macos::conc_group_leave();
            let _up = gu.pop().unwrap();
            let gate = gu.pop().unwrap();
            gate
        } else {
            let xin2 = scope.encode_glm_rms_norm(&x, &fnw, eps)?;
            if ablate("DS4_ABL_MLP_GATEUP") {
                // The down-projection below still needs an `act` of width `inter`, so
                // substitute an allocation rather than skipping the binding. Output is
                // garbage by construction -- this is a profiling switch only.
                scope.alloc_f32(inter)
            } else {
                let mut gu = scope.encode_glm_matvec_qk_concurrent(&[
                    (gb, &xin2, inter, gtt, None),
                    (ub, &xin2, inter, utt, None),
                ])?;
                let up = gu.pop().unwrap();
                let gate = gu.pop().unwrap();
                scope.encode_glm_silu_mul(&gate, &up)?
            }
        };
        // down-proj accumulates straight into the resident residual x (fused).
        // DS4_ABL_MLP_DOWN=1 drops just the down-projection; the gate/up matvec and
        // silu_mul above are covered by DS4_ABL_MLP, so the two together separate the
        // FFN's two matvecs from each other.
        if !ablate("DS4_ABL_MLP_DOWN") {
            let (dbb, dtt, _) = g.raw_handle(&nm(l, "ffn_down"))?;
            scope.graph_before(&[&act], Some(&x));
            x = scope.encode_glm_matvec_qk_fused(dbb, &act, hidden, dtt, None, Some(&x))?;
            scope.graph_after(&x);
        }
    }

    let on = scope.glm_weight_f32_cached(&format!("{wkey}output_norm.weight"), || {
        wf32(g, "output_norm.weight")
    })?;
    scope.graph_before(&[&x], None);
    let xf = scope.encode_glm_rms_norm(&x, &on, eps)?;
    scope.graph_after(&xf);
    let lm_name = if g.handle("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let (lmb, lmtt, _) = g.raw_handle(lm_name)?;
    scope.graph_before(&[&xf], None);
    let logits = scope.encode_glm_matvec_qk(lmb, &xf, cfg.vocab_size, lmtt)?;
    scope.graph_report();
    if concurrent_decode {
        crate::macos::cc_token_end();
    }
    crate::macos::end_shared_compute_enc_force(); // close shared encoder before commit
    if std::env::var("DS4_DECODE_GPU_US").as_deref() == Ok("1") {
        let (logits_v, gpu_us) = scope.flush_and_read_gpu_us(&logits);
        // Thread-local accumulate so the driver can print an average.
        DECODE_GPU_US.with(|c| {
            let (s, n) = c.get();
            c.set((s + gpu_us, n + 1));
        });
        return Ok(logits_v);
    }
    Ok(scope.flush_and_read(&logits)) // ONE commit + wait for the whole token
}

thread_local! {
    /// (sum gpu-busy us, count) accumulated across decode steps when DS4_DECODE_GPU_US=1.
    static DECODE_GPU_US: std::cell::Cell<(u128, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// Average GPU-busy us/token and count, for the dispatch-structure probe.
pub fn decode_gpu_us_avg() -> (f64, u64) {
    DECODE_GPU_US.with(|c| {
        let (s, n) = c.get();
        (if n > 0 { s as f64 / n as f64 } else { 0.0 }, n)
    })
}

/// Spec-decode verify: run `toks` (K draft tokens) through ONE batched single-cb
/// forward reading the resident rings, returning K logit rows (`[K][vocab]`). Token
/// `j` sits at position `pos+j` and attends the ring's `0..=pos+j` (existing context
/// `0..pos-1` + these K tokens' K/V appended at `pos..pos+K`). Row `j` equals the
/// logits a single `qwen2_decode_step_fast(toks[j], pos+j)` would produce (fp-equiv),
/// so `argmax(row j)` is the target's greedy token after `toks[..=j]` — the accept
/// oracle. Amortizes the per-cb tax + weight-read across the K rows.
#[allow(clippy::too_many_arguments)]
fn qwen2_verify_fast(
    toks: &[usize],
    cfg: &DefaultsQwen2,
    g: &ShardedGguf,
    d: &MetalDispatcher,
    cap: usize,
    pos: usize,
) -> Result<Vec<Vec<f32>>> {
    let k = toks.len();
    anyhow::ensure!(
        k > 0 && pos + k <= cap,
        "qwen verify: K {k} pos {pos} cap {cap}"
    );
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let dh = cfg.head_dim;
    let group = (nh / nkv.max(1)).max(1);
    let inter = cfg.intermediate_size;
    let eps = cfg.rms_norm_eps;
    let theta = cfg.rope_theta;
    let kv_row = nkv * dh;
    let qrow = nh * dh;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let ring_bytes = cap * kv_row * std::mem::size_of::<f32>();
    let vocab = cfg.vocab_size;

    let has_bias = g.handle(&nm(0, "attn_q_bias")).is_some();
    let has_qk = g.handle(&nm(0, "attn_q_norm")).is_some();
    let scope = d.batch_scope();

    // Embedding: K rows.
    let mut xe = Vec::with_capacity(k * hidden);
    for &t in toks {
        xe.extend_from_slice(&embed_row(g, t, hidden)?);
    }
    let mut x = d.resident_f32(&xe);

    for l in 0..cfg.num_hidden_layers {
        let an =
            scope.glm_weight_f32_cached(&nm(l, "attn_norm"), || wf32(g, &nm(l, "attn_norm")))?;
        let xin = scope.encode_glm_rms_norm_rows(&x, &an, k, hidden, eps)?;

        let (qb, qtt, _) = g.raw_handle(&nm(l, "attn_q"))?;
        let mut q = scope.encode_glm_matmul_qk(qb, &xin, k, hidden, qrow, qtt)?;
        let (kb, ktt, _) = g.raw_handle(&nm(l, "attn_k"))?;
        let mut kk = scope.encode_glm_matmul_qk(kb, &xin, k, hidden, kv_row, ktt)?;
        let (vb, vtt, _) = g.raw_handle(&nm(l, "attn_v"))?;
        let mut vv = scope.encode_glm_matmul_qk(vb, &xin, k, hidden, kv_row, vtt)?;
        if has_bias {
            let qbias = scope
                .glm_weight_f32_cached(&nm(l, "attn_q_bias"), || wf32(g, &nm(l, "attn_q_bias")))?;
            q = scope.encode_qwen_bias_add(&q, &qbias, k)?;
            let kbias = scope
                .glm_weight_f32_cached(&nm(l, "attn_k_bias"), || wf32(g, &nm(l, "attn_k_bias")))?;
            kk = scope.encode_qwen_bias_add(&kk, &kbias, k)?;
            let vbias = scope
                .glm_weight_f32_cached(&nm(l, "attn_v_bias"), || wf32(g, &nm(l, "attn_v_bias")))?;
            vv = scope.encode_qwen_bias_add(&vv, &vbias, k)?;
        }
        if has_qk {
            let qn = scope
                .glm_weight_f32_cached(&nm(l, "attn_q_norm"), || wf32(g, &nm(l, "attn_q_norm")))?;
            q = scope.encode_glm_rms_norm_rows(&q, &qn, k * nh, dh, eps)?;
            let kn = scope
                .glm_weight_f32_cached(&nm(l, "attn_k_norm"), || wf32(g, &nm(l, "attn_k_norm")))?;
            kk = scope.encode_glm_rms_norm_rows(&kk, &kn, k * nkv, dh, eps)?;
        }

        let q = scope.encode_qwen_rope_neox(&q, k, nh, dh, pos, theta)?;
        let kk = scope.encode_qwen_rope_neox(&kk, k, nkv, dh, pos, theta)?;

        let k_ring = d.kv_buffer_or_alloc(QWEN_FAST_KV_BASE + (l as u32) * 2, ring_bytes);
        let v_ring = d.kv_buffer_or_alloc(QWEN_FAST_KV_BASE + (l as u32) * 2 + 1, ring_bytes);
        scope.encode_qwen_kv_store(&kk, &vv, &k_ring, &v_ring, kv_row, pos, k)?;
        let attn = scope
            .encode_qwen_attn_verify(&q, &k_ring, &v_ring, k, nh, dh, kv_row, group, pos, scale)?;

        let (ob, ott, _) = g.raw_handle(&nm(l, "attn_output"))?;
        let o = scope.encode_glm_matmul_qk(ob, &attn, k, qrow, hidden, ott)?;
        x = scope.encode_glm_vec_add(&x, &o)?;

        let fnw =
            scope.glm_weight_f32_cached(&nm(l, "ffn_norm"), || wf32(g, &nm(l, "ffn_norm")))?;
        let xin2 = scope.encode_glm_rms_norm_rows(&x, &fnw, k, hidden, eps)?;
        let (gb, gtt, _) = g.raw_handle(&nm(l, "ffn_gate"))?;
        let gate = scope.encode_glm_matmul_qk(gb, &xin2, k, hidden, inter, gtt)?;
        let (ub, utt, _) = g.raw_handle(&nm(l, "ffn_up"))?;
        let up = scope.encode_glm_matmul_qk(ub, &xin2, k, hidden, inter, utt)?;
        let act = scope.encode_glm_silu_mul(&gate, &up)?;
        let (dbb, dtt, _) = g.raw_handle(&nm(l, "ffn_down"))?;
        let down = scope.encode_glm_matmul_qk(dbb, &act, k, inter, hidden, dtt)?;
        x = scope.encode_glm_vec_add(&x, &down)?;
    }

    let on = scope.glm_weight_f32_cached("output_norm.weight", || wf32(g, "output_norm.weight"))?;
    let xf = scope.encode_glm_rms_norm_rows(&x, &on, k, hidden, eps)?;
    let lm_name = if g.handle("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let (lmb, lmtt, _) = g.raw_handle(lm_name)?;
    let logits_flat = scope.encode_glm_matmul_qk(lmb, &xf, k, hidden, vocab, lmtt)?;
    let flat = scope.flush_and_read(&logits_flat); // ONE commit + wait for all K rows
    Ok((0..k)
        .map(|j| flat[j * vocab..(j + 1) * vocab].to_vec())
        .collect())
}

/// GPU-resident prefill (parity lever A): run the prompt through the SAME fully-on-GPU
/// batched forward as [`qwen2_verify_fast`] — matmul + bias + QK-Norm + RoPE + kv-store +
/// batched attention (`encode_qwen_attn_verify`) + residual — with NO per-layer CPU
/// readback and NO CPU O(P²) attention (vs [`qwen2_prefill_batched`]). Writes the resident
/// KV rings directly so fast decode continues from pos=P. Processed in chunks of
/// `DS4_QWEN_PREFILL_CHUNK` (default 256) to bound activation memory + cb size; each chunk
/// attends the rings' full causal context. Returns the LAST token's next-token logits.
/// Opt-in via `DS4_QWEN_PREFILL_GPU=1`; certify with `DS4_QWEN_FAST=verify` (its first
/// comparison is GPU-prefill last-logits vs the slow per-op prefill).
fn qwen2_prefill_gpu(
    prompt: &[usize],
    cfg: &DefaultsQwen2,
    g: &ShardedGguf,
    d: &MetalDispatcher,
    cap: usize,
    pos0: usize,
) -> Result<Vec<f32>> {
    let p = prompt.len();
    anyhow::ensure!(
        pos0 + p <= cap,
        "qwen prefill gpu: pos0 {pos0} + P {p} > cap {cap}"
    );
    // 1024, not 256. Each chunk is one command buffer, and commit->complete overhead beyond
    // GPU-busy measured ~68 ms per command buffer (611 ms of a 3.68 s prefill, 17%). Fewer,
    // larger chunks amortize it: 256->572, 1024->678, 2048->703, 3072->731 tok/s on a
    // 2190-token prompt. 1024 is the knee — past it the gain is ~4% per doubling while the
    // intermediate buffers scale linearly with the row count (k*inter*4 per buffer, which is
    // ~3x larger on a 32B), and measured RSS was flat at 1.39 GB across all of these.
    let chunk = std::env::var("DS4_QWEN_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1024)
        .max(1);
    // INTER-CHUNK HANDOFF. Every chunk used to end in `flush_and_read` — a full CPU wait —
    // even though only the LAST chunk's logits are ever used (`last` was overwritten each
    // iteration). That wait cost the measured commit->complete bubble on EVERY boundary:
    // 285 ms of a 2579 ms TTFT (11%), ~95 ms per chunk, during which the GPU sits idle while
    // the CPU reads back 608 KB of logits it discards, embeds the next chunk and re-submits.
    //
    // Chunks are ordered on one queue, so chunk N+1 reading the KV rings chunk N wrote needs
    // no CPU sync — only GPU ordering, which Metal already guarantees within a queue. So the
    // wait can go:
    //   0 = commit+wait per chunk (reference arm: old behaviour minus the wasted LM head)
    //   1 = commit_pipelined  — <=1 cb in flight, next chunk's encode overlaps this one's GPU
    //   2 = commit_keep_open, bounded to DS4_QWEN_PREFILL_WINDOW (default 2) cbs in flight.
    //       DEFAULT. The bound is PRECAUTIONARY, not measured: `event_split_windowed` documents
    //       a ~8-11 in-flight ceiling past which Metal faults cbs to all-zeros, but a 13-chunk
    //       (12481-token) prefill with the window effectively disabled came back BIT-IDENTICAL,
    //       so that ceiling was NOT reproduced here. The window is kept because it costs
    //       nothing measurable and the failure it guards against is silent corruption, not an
    //       error — but do not cite it as evidence the ceiling is real on this path.
    //   3 = LEGACY: LM head + full readback on EVERY chunk, then wait. Kept only as the
    //       honest baseline for the interleaved A/B — mode 0 already drops the wasted head,
    //       so measuring 2-vs-0 alone would understate the change against the old code.
    let mode = std::env::var("DS4_QWEN_PREFILL_CHAIN")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        // DEFAULT 2. Bit-identical to the waiting path (0 of 151936 logits differ, at both
        // 4561 and 12481 tokens), and 1.081x / 1.067x faster respectively in an interleaved
        // A/B where min and median agree. DS4_QWEN_PREFILL_CHAIN=0 restores the waiting path.
        .unwrap_or(2);
    let window = std::env::var("DS4_QWEN_PREFILL_WINDOW")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2)
        .max(1);
    let mut scope = d.batch_scope();
    let mut lg = None;
    let mut off = 0;
    while off < p {
        let end = (off + chunk).min(p);
        let is_last = end >= p;
        let out = qwen2_encode_gpu_chunk(
            &mut scope,
            &prompt[off..end],
            pos0 + off,
            cfg,
            g,
            d,
            cap,
            is_last || mode == 3,
        )?;
        if is_last {
            lg = out;
        } else {
            match mode {
                3 => {
                    let b = out.expect("legacy mode encodes an lm head on every chunk");
                    let _ = scope.commit_wait_read_multi(&[&b]); // read + discard, as before
                }
                2 => scope.commit_keep_open_windowed("qwen-prefill-chunk", window),
                1 => scope.commit_pipelined("qwen-prefill-chunk"),
                _ => scope.commit_wait_stage("qwen-prefill-chunk"),
            }
        }
        off = end;
    }
    let lg = lg.ok_or_else(|| anyhow::anyhow!("qwen prefill: no logits buffer produced"))?;
    Ok(scope.flush_and_read(&lg))
}

/// One chunk of the GPU prefill: `toks` (K tokens) at positions `pos..pos+K` through the
/// full layer stack on GPU, appending K/V to the resident rings and attending the causal
/// context, then LM-head on ONLY the last row (prefill needs one next-token row, so we skip
/// the K×vocab GEMM+readback). Mirrors [`qwen2_verify_fast`]'s layer loop exactly.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn qwen2_encode_gpu_chunk(
    scope: &mut crate::deferred::BatchScope<'_>,
    toks: &[usize],
    pos: usize,
    cfg: &DefaultsQwen2,
    g: &ShardedGguf,
    d: &MetalDispatcher,
    cap: usize,
    want_logits: bool,
) -> Result<Option<crate::deferred::DeferredBuf>> {
    // PAD the row count to a multiple of 32.
    //
    // Every fast GEMM path gates on rows: mm needs rows%32, M256 needs rows%256, the tiled
    // kernels need rows%32 or rows%8. A ragged tail chunk (e.g. k=142) fails ALL of them and
    // falls through to the batched matvec at ~500 GFLOP/s — measured 3388 ms of GPU time for
    // that one chunk against ~300 ms for each full 256-row chunk, i.e. 53% of the whole
    // prefill for 6.5% of the tokens. Averaging per-layer cost across chunks hid this
    // completely.
    //
    // Padding repeats the LAST token's embedding, so pad rows are ordinary valid rows rather
    // than garbage, and their K/V is stored too — which keeps attention reads in range for the
    // pad queries. Those positions are beyond `n_pos` (the caller advances by the REAL count),
    // so the next write overwrites them and nothing downstream ever observes them.
    let k_real = toks.len();
    // Padding writes K/V for the pad rows too, up to `pos + k`. Near the context limit that
    // would run past the ring (sized `cap`), so only pad when the padded span still fits;
    // otherwise fall back to the exact row count and accept the slow path for that chunk.
    // Round to 64 where that is worth it, else 32. `mm64` (one dequantized weight tile spread
    // over 64 activation rows) is ~1.12x faster but requires rows%64==0.
    //
    // ⚠ NOT a straight 32->64 bump: rounding to 64 can add 32 rows, and 1.12x does not pay for
    // an arbitrary amount of extra work. At k32=96, pad-64 gives 128 rows — 1.33x the work for
    // a 1.12x faster kernel, i.e. ~1.19x SLOWER. Take 64 only when it is free (k64 == k32,
    // which happens half the time) or when the extra 32 rows are a small enough fraction:
    // 32 < 0.12*k32  =>  k32 > ~267. Use 320 for margin, since the 1.12x itself was measured
    // at rows=1024 and falls to 1.010x at rows=256 — the speedup shrinks exactly where the
    // padding penalty grows, so the threshold must be conservative.
    let k32 = k_real.div_ceil(32) * 32;
    let k64 = k_real.div_ceil(64) * 64;
    let pad64_ok = std::env::var("DS4_QWEN_PREFILL_PAD64").as_deref() != Ok("0");
    let k_padded = if pad64_ok && (k64 == k32 || k32 > 320) {
        k64
    } else {
        k32
    };
    // DS4_QWEN_PREFILL_PAD=0 disables padding — needed as the fidelity gate's REFERENCE arm,
    // since padding routes the tail chunk to a different kernel and a reference that leaves
    // the lever on measures nothing about it.
    let pad_on = std::env::var("DS4_QWEN_PREFILL_PAD").as_deref() != Ok("0");
    let k = if pad_on && pos + k_padded <= cap {
        k_padded
    } else {
        k_real
    };
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let dh = cfg.head_dim;
    let group = (nh / nkv.max(1)).max(1);
    let inter = cfg.intermediate_size;
    let eps = cfg.rms_norm_eps;
    let theta = cfg.rope_theta;
    let kv_row = nkv * dh;
    let qrow = nh * dh;
    let scale = 1.0f32 / (dh as f32).sqrt();
    let ring_bytes = cap * kv_row * std::mem::size_of::<f32>();
    let vocab = cfg.vocab_size;

    let has_bias = g.handle(&nm(0, "attn_q_bias")).is_some();
    let has_qk = g.handle(&nm(0, "attn_q_norm")).is_some();

    let t_embed = std::time::Instant::now();
    let mut xe = Vec::with_capacity(k * hidden);
    for &t in toks {
        xe.extend_from_slice(&embed_row(g, t, hidden)?);
    }
    let embed_us = t_embed.elapsed().as_micros();
    // Pad rows repeat the last real token's embedding.
    if k > k_real {
        let last = embed_row(g, toks[k_real - 1], hidden)?;
        for _ in k_real..k {
            xe.extend_from_slice(&last);
        }
    }
    let mut x = d.resident_f32(&xe);

    for l in 0..cfg.num_hidden_layers {
        let an =
            scope.glm_weight_f32_cached(&nm(l, "attn_norm"), || wf32(g, &nm(l, "attn_norm")))?;
        let xin = scope.encode_glm_rms_norm_rows(&x, &an, k, hidden, eps)?;

        let (qb, qtt, _) = g.raw_handle(&nm(l, "attn_q"))?;
        let mut q = scope.encode_glm_matmul_qk(qb, &xin, k, hidden, qrow, qtt)?;
        let (kb, ktt, _) = g.raw_handle(&nm(l, "attn_k"))?;
        let mut kk = scope.encode_glm_matmul_qk(kb, &xin, k, hidden, kv_row, ktt)?;
        let (vb, vtt, _) = g.raw_handle(&nm(l, "attn_v"))?;
        let mut vv = scope.encode_glm_matmul_qk(vb, &xin, k, hidden, kv_row, vtt)?;
        if has_bias {
            let qbias = scope
                .glm_weight_f32_cached(&nm(l, "attn_q_bias"), || wf32(g, &nm(l, "attn_q_bias")))?;
            q = scope.encode_qwen_bias_add(&q, &qbias, k)?;
            let kbias = scope
                .glm_weight_f32_cached(&nm(l, "attn_k_bias"), || wf32(g, &nm(l, "attn_k_bias")))?;
            kk = scope.encode_qwen_bias_add(&kk, &kbias, k)?;
            let vbias = scope
                .glm_weight_f32_cached(&nm(l, "attn_v_bias"), || wf32(g, &nm(l, "attn_v_bias")))?;
            vv = scope.encode_qwen_bias_add(&vv, &vbias, k)?;
        }
        if has_qk {
            let qn = scope
                .glm_weight_f32_cached(&nm(l, "attn_q_norm"), || wf32(g, &nm(l, "attn_q_norm")))?;
            q = scope.encode_glm_rms_norm_rows(&q, &qn, k * nh, dh, eps)?;
            let kn = scope
                .glm_weight_f32_cached(&nm(l, "attn_k_norm"), || wf32(g, &nm(l, "attn_k_norm")))?;
            kk = scope.encode_glm_rms_norm_rows(&kk, &kn, k * nkv, dh, eps)?;
        }

        let q = scope.encode_qwen_rope_neox(&q, k, nh, dh, pos, theta)?;
        let kk = scope.encode_qwen_rope_neox(&kk, k, nkv, dh, pos, theta)?;

        let k_ring = d.kv_buffer_or_alloc(QWEN_FAST_KV_BASE + (l as u32) * 2, ring_bytes);
        let v_ring = d.kv_buffer_or_alloc(QWEN_FAST_KV_BASE + (l as u32) * 2 + 1, ring_bytes);
        scope.encode_qwen_kv_store(&kk, &vv, &k_ring, &v_ring, kv_row, pos, k)?;
        let attn = scope
            .encode_qwen_attn_verify(&q, &k_ring, &v_ring, k, nh, dh, kv_row, group, pos, scale)?;

        let (ob, ott, _) = g.raw_handle(&nm(l, "attn_output"))?;
        let o = scope.encode_glm_matmul_qk(ob, &attn, k, qrow, hidden, ott)?;
        x = scope.encode_glm_vec_add(&x, &o)?;

        let fnw =
            scope.glm_weight_f32_cached(&nm(l, "ffn_norm"), || wf32(g, &nm(l, "ffn_norm")))?;
        let xin2 = scope.encode_glm_rms_norm_rows(&x, &fnw, k, hidden, eps)?;
        let (gb, gtt, _) = g.raw_handle(&nm(l, "ffn_gate"))?;
        let gate = scope.encode_glm_matmul_qk(gb, &xin2, k, hidden, inter, gtt)?;
        let (ub, utt, _) = g.raw_handle(&nm(l, "ffn_up"))?;
        let up = scope.encode_glm_matmul_qk(ub, &xin2, k, hidden, inter, utt)?;
        let act = scope.encode_glm_silu_mul(&gate, &up)?;
        let (dbb, dtt, _) = g.raw_handle(&nm(l, "ffn_down"))?;
        let down = scope.encode_glm_matmul_qk(dbb, &act, k, inter, hidden, dtt)?;
        x = scope.encode_glm_vec_add(&x, &down)?;
    }

    let on = scope.glm_weight_f32_cached("output_norm.weight", || wf32(g, "output_norm.weight"))?;
    let xf = scope.encode_glm_rms_norm_rows(&x, &on, k, hidden, eps)?;
    // The LM head is a vocab-sized matvec whose result was DISCARDED on every chunk but the
    // last (the driver overwrote `last` each iteration). Skip it outright when not last.
    if !want_logits {
        return Ok(None);
    }
    let lm_name = if g.handle("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let (lmb, lmtt, _) = g.raw_handle(lm_name)?;
    // LM-head on the LAST row only (row k-1 of xf) — prefill needs just its next-token logits.
    let logits =
        scope.encode_glm_matvec_qk_view(lmb, &xf, (k_real - 1) * hidden, hidden, vocab, lmtt)?;
    if std::env::var("DS4_QWEN_PREFILL_PROF").as_deref() == Ok("1") {
        eprintln!(
            "ds4-prefill-prof: chunk k={k} pos={pos} cpu_embed={:.2}ms cpu_encode={:.2}ms",
            embed_us as f64 / 1e3,
            t_embed.elapsed().as_micros().saturating_sub(embed_us) as f64 / 1e3,
        );
    }
    Ok(Some(logits))
}

/// Seed the fast decode's GPU-resident KV rings from the batched-prefill CPU KV
/// cache (`kv.k[l]`/`kv.v[l]`, positions `0..P` of `kv_row = nkv*dh` floats each).
/// The rings are shared-storage; this is a plain host→device memcpy at slot 0.
/// Lets `DS4_QWEN_FAST` pair the fast batched prefill with fast single-cb decode.
fn seed_fast_kv_rings(
    cfg: &DefaultsQwen2,
    d: &MetalDispatcher,
    kv: &QwenKvCache,
    cap: usize,
) -> Result<()> {
    let kv_row = cfg.num_key_value_heads * cfg.head_dim;
    let ring_elems = cap * kv_row;
    let ring_bytes = ring_elems * std::mem::size_of::<f32>();
    for l in 0..cfg.num_hidden_layers {
        let k_ring = d.kv_buffer_or_alloc(QWEN_FAST_KV_BASE + (l as u32) * 2, ring_bytes);
        let v_ring = d.kv_buffer_or_alloc(QWEN_FAST_KV_BASE + (l as u32) * 2 + 1, ring_bytes);
        let n = kv.k[l].len().min(ring_elems);
        let kdb = crate::deferred::DeferredBuf::from_external_buffer(k_ring, ring_elems);
        let vdb = crate::deferred::DeferredBuf::from_external_buffer(v_ring, ring_elems);
        d.write_resident_f32_at(&kdb, 0, &kv.k[l][..n]);
        d.write_resident_f32_at(&vdb, 0, &kv.v[l][..n]);
    }
    Ok(())
}

/// Reference single-query GQA causal attention on the CPU (the path the GPU
/// `qwen_attn_decode` kernel is fp-equivalent to). `q`=`[nh*dh]`, `kc`/`vc`=layer
/// KV cache `[seq*kv_row]` (`kv_row=nkv*dh`). Returns `attn_out` `[nh*dh]`.
#[allow(clippy::too_many_arguments)]
fn qwen_cpu_attention(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    nh: usize,
    dh: usize,
    kv_row: usize,
    group: usize,
    seq: usize,
    scale: f32,
) -> Vec<f32> {
    let mut attn_out = vec![0.0f32; nh * dh];
    for h in 0..nh {
        let kvh = h / group;
        let qh = &q[h * dh..h * dh + dh];
        let mut logits = vec![0.0f32; seq];
        let mut maxl = f32::NEG_INFINITY;
        for t in 0..seq {
            let base = t * kv_row + kvh * dh;
            let kt = &kc[base..base + dh];
            let mut dot = 0.0f32;
            for e in 0..dh {
                dot += qh[e] * kt[e];
            }
            let s = dot * scale;
            logits[t] = s;
            if s > maxl {
                maxl = s;
            }
        }
        let mut denom = 0.0f32;
        for lg in logits.iter_mut() {
            *lg = (*lg - maxl).exp();
            denom += *lg;
        }
        let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        let ob = h * dh;
        for t in 0..seq {
            let p = logits[t] * inv;
            if p == 0.0 {
                continue;
            }
            let base = t * kv_row + kvh * dh;
            let vt = &vc[base..base + dh];
            for e in 0..dh {
                attn_out[ob + e] += p * vt[e];
            }
        }
    }
    attn_out
}

/// `out[i] += bias[i]`.
fn add_bias(out: &mut [f32], bias: &[f32]) {
    let n = out.len().min(bias.len());
    for i in 0..n {
        out[i] += bias[i];
    }
}

#[cfg(test)]
mod boundary_trim_tests {
    use super::trim_reuse_boundary;

    fn clear() {
        std::env::remove_var("DS4_KV_REUSE_TRIM");
        std::env::remove_var("DS4_KV_REUSE_ALIGN");
    }

    /// The point of the port: a long match is backed off the boundary rather than reused up
    /// to its last token, because tokenizers merge across that boundary.
    #[test]
    fn long_match_is_backed_off_the_boundary() {
        clear();
        // 5000-token match, min 256: trim 32 -> 4968, aligned down to 2048 -> 4096.
        assert_eq!(trim_reuse_boundary(5000, 256), 4096);
        assert!(
            trim_reuse_boundary(5000, 256) < 5000,
            "must not reuse to the boundary"
        );
    }

    /// Alignment matches the prefill chunk schedule, so a reused prefix ends where a cold
    /// prefill would have finalized a chunk.
    #[test]
    fn result_is_chunk_aligned() {
        clear();
        for lcp in [3000usize, 4500, 9000, 12345] {
            let out = trim_reuse_boundary(lcp, 256);
            if out != lcp {
                assert_eq!(out % 2048, 0, "lcp {lcp} -> {out} is not chunk-aligned");
            }
        }
    }

    /// Trimming must never manufacture a reuse that is worse than none: when the trim would
    /// drop below the minimum, the original is returned and the caller's own min check then
    /// abandons the reuse. Mirrors the C: `return tokens;`.
    #[test]
    fn short_match_is_left_alone_for_the_caller_to_reject() {
        clear();
        assert_eq!(
            trim_reuse_boundary(200, 256),
            200,
            "below min: caller rejects it"
        );
        assert_eq!(
            trim_reuse_boundary(260, 256),
            260,
            "min+trim not exceeded: untouched"
        );
        assert_eq!(trim_reuse_boundary(0, 256), 0);
    }

    /// Never returns MORE than the verified common prefix — that would reuse KV for tokens
    /// the new prompt does not have.
    #[test]
    fn never_exceeds_the_verified_prefix() {
        clear();
        for lcp in [0usize, 1, 255, 256, 300, 2048, 5000, 100_000] {
            assert!(trim_reuse_boundary(lcp, 256) <= lcp, "grew {lcp}");
        }
    }

    /// align=0 disables alignment (his `if (align > 0)`), leaving a pure trim.
    #[test]
    fn alignment_can_be_disabled() {
        clear();
        std::env::set_var("DS4_KV_REUSE_ALIGN", "0");
        assert_eq!(trim_reuse_boundary(5000, 256), 4968, "trim only");
        clear();
    }
}
