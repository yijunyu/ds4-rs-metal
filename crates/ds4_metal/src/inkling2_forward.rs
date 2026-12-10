//! CPU reference forward for the Inkling-2 graph — campaign milestone **M2**.
//!
//! This is the first point at which the engine produces a token from the
//! five-shard UD-IQ2_XXS set. It runs, in f32 on the CPU, the graph that the
//! reference implementation defines (`llama.cpp`'s `src/models/inkling2.cpp`),
//! so the logits can be compared against that implementation's logits instead
//! of being inspected for plausibility.
//!
//! It is deliberately **not** the served path. One token streams roughly
//! 8-13 GB through the mmap; at the measured 244 MB/s single-stream drive that
//! is tens of seconds per token, which is far outside the frozen reader's
//! protocol. The module exists to be the correctness oracle the Metal port and
//! the expert cache will be measured against, and the probe is its only caller.
//!
//! What the graph is, from the reference, in execution order:
//!
//! - embedding row (Q4_K), then an RMS norm with `token_embd_norm`;
//! - per layer: an attention input obtained by `mix` (attention over the
//!   residual-stream snapshots of earlier blocks, learned queries, scale
//!   `1/sqrt(d_embd)`) on every layer but the first, then one RMS norm on
//!   sliding-window layers and three separate input norms on global ones;
//! - Q/K/V/R projections; K and V pass a causal 4-tap convolution whose taps
//!   are input-dependent on global layers; Q and R are row-L2 clipped (Q also
//!   scaled per channel), V is RMS-normalised per head; on global layers Q and
//!   R are multiplied by `tau = 1 + alpha*log(max(1, (pos+1)/floor))`;
//! - attention with `(dot + relbias(age))/sqrt(head_dim)` and a per-query sink
//!   logit competing in the softmax denominator (the reference subtracts it
//!   from the bias and adds a zero sink, which is the same softmax as a key of
//!   logit `sink` and value zero);
//! - `attn_out * sigmoid(attn_gate)`, the output projection, a causal 4-tap
//!   convolution, and the block-residual rule (`attn_res.block_size = 6`:
//!   every sixth layer starts a new residual stream, the others add);
//! - `mix` with `ffn_res_query`, `ffn_norm`, and the 384-expert MoE (sigmoid
//!   router + `exp_probs_b` selection bias, top-8, weights renormalised and
//!   scaled by 8, SITU activation on the fused gate/up tensor), then a causal
//!   4-tap convolution of the MoE output and the residual add;
//! - final `mix` with `output_res_query`, `output_norm`, the 201,024-row LM
//!   head (sliced to 200,058), and the 30.0 final logit softcap.

use anyhow::{anyhow, bail, Result};
use ds4_engine::gguf::GgmlType;
use ds4_engine::glm5_stream::{dequant_blocks, ShardedGguf};
use std::cell::Cell;

use crate::inkling2::InklingModel;

/// A dense f32 weight in `[rows, cols]` row-major order, dequantised once.
struct Dense {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Dense {
    fn mv(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        let mut out = vec![0.0f32; self.rows];
        rows_dot(&self.data, self.cols, x, &mut out);
        out
    }
}

pub struct InklingRef<'m> {
    model: &'m InklingModel,
    bytes_read: Cell<u64>,
}

impl<'m> InklingRef<'m> {
    pub fn new(model: &'m InklingModel) -> Self {
        Self {
            model,
            bytes_read: Cell::new(0),
        }
    }

    /// Bytes of weight the forward has touched (mmap reads are not counted, so
    /// this is the tensor bytes the graph *asks for*, the quantity the drive
    /// rate prices).
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.get()
    }

    fn shards(&self) -> &ShardedGguf {
        self.model.shards()
    }

    fn add_bytes(&self, n: u64) {
        self.bytes_read.set(self.bytes_read.get() + n);
    }

    fn raw(&self, name: &str) -> Result<(&[u8], GgmlType, usize)> {
        let h = self
            .shards()
            .handle(name)
            .ok_or_else(|| anyhow!("inkling2 forward: missing tensor `{name}`"))?;
        self.add_bytes(h.byte_size);
        Ok(self.shards().raw_handle(name)?)
    }

    fn f32_tensor(&self, name: &str) -> Result<Vec<f32>> {
        let (bytes, tt, n) = self.raw(name)?;
        dequant_blocks(tt, bytes, n)
    }

    fn load(&self, name: &str, d_out: usize) -> Result<Dense> {
        let (bytes, tt, n) = self.raw(name)?;
        if d_out == 0 || n % d_out != 0 {
            bail!("inkling2 forward: `{name}` has {n} elems, not divisible by {d_out} rows");
        }
        Ok(Dense {
            rows: d_out,
            cols: n / d_out,
            data: dequant_blocks(tt, bytes, n)?,
        })
    }

    /// One row of a quantised `[n_cols, n_rows]` tensor (embedding lookup).
    fn row(&self, name: &str, row: usize, n_cols: usize) -> Result<Vec<f32>> {
        let (bytes, tt, _n) = self.raw(name)?;
        let bs = tt.block_size();
        let ts = tt.type_size();
        if bs == 0 || n_cols % bs != 0 {
            bail!("inkling2 forward: `{name}` row width {n_cols} is not a multiple of {bs}");
        }
        let row_bytes = (n_cols / bs) * ts;
        let off = row
            .checked_mul(row_bytes)
            .ok_or_else(|| anyhow!("inkling2 forward: `{name}` row {row} overflows"))?;
        if off + row_bytes > bytes.len() {
            bail!("inkling2 forward: `{name}` row {row} is outside the tensor");
        }
        dequant_blocks(tt, &bytes[off..off + row_bytes], n_cols)
    }

    /// `mix`: attention over the depth. `states` are the RMS-normalised
    /// snapshots (the ones pushed at block starts, plus the current stream);
    /// each of the `nq` learned queries reads them with scale `1/sqrt(d)`.
    /// The state order is irrelevant: softmax weights are permutation
    /// invariant, and the reference's own order is concat-at-front.
    fn mix(
        &self,
        blocks: &[Vec<Vec<f32>>],
        cur: &[Vec<f32>],
        query: &[f32],
        nq: usize,
    ) -> Vec<Vec<f32>> {
        let d = cur[0].len();
        let n_tok = cur.len();
        let scale = 1.0f32 / (d as f32).sqrt();
        let mut out = vec![vec![0.0f32; nq * d]; n_tok];
        for (t, o) in out.iter_mut().enumerate() {
            let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
            for bl in blocks {
                let mut v = bl[t].clone();
                rms_norm_plain(&mut v, 1e-6);
                states.push(v);
            }
            let mut v = cur[t].clone();
            rms_norm_plain(&mut v, 1e-6);
            states.push(v);
            for qi in 0..nq {
                let qv = &query[qi * d..(qi + 1) * d];
                let mut sc: Vec<f32> = states.iter().map(|st| dot(st, qv) * scale).collect();
                softmax(&mut sc);
                for (si, st) in states.iter().enumerate() {
                    let w = sc[si];
                    if w == 0.0 {
                        continue;
                    }
                    for i in 0..d {
                        o[qi * d + i] += w * st[i];
                    }
                }
            }
        }
        out
    }

    /// Causal `n_conv`-tap convolution over the token axis, with a residual and
    /// the reference's `1/sqrt((dynamic?2:1)*n_conv + 1)` output scale. Tap
    /// order: `weight[j, c]` multiplies the input `n_conv-1-j` steps **before**
    /// the current token (`x` is `[past..., cur...]` in the reference, so the
    /// last tap is the current token). A fresh sequence has a zero past.
    ///
    /// `dynamic` (global layers only) holds, per token, one tap per
    /// `[lag, kv_head]` and adds `tap(lag,h) * cur[t-lag]` over that head's
    /// channels, which is the reference's input-dependent `k`/`v` taps.
    fn convolve(
        &self,
        cur: &[Vec<f32>],
        w_name: &str,
        dynamic: Option<&[Vec<f32>]>,
        channels: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let s = self.model.shape();
        let k = s.shortconv_kernel as usize;
        let w = self.f32_tensor(w_name)?;
        if w.len() != k * channels {
            bail!(
                "inkling2 forward: `{w_name}` has {} elems, expected {k}*{channels}",
                w.len()
            );
        }
        // `ggml_ssm_conv` reads `weight[i0 + i1*n_conv]`, i.e. channel-major with
        // the taps contiguous: tap `j` of channel `c` is `w[c*k + j]`.
        let n_tok = cur.len();
        let mut out = vec![vec![0.0f32; channels]; n_tok];
        for t in 0..n_tok {
            for c in 0..channels {
                let mut acc = 0.0f32;
                for j in 0..k {
                    let src = t as isize + j as isize - (k as isize - 1);
                    if src >= 0 {
                        acc += w[c * k + j] * cur[src as usize][c];
                    }
                }
                out[t][c] = acc;
            }
        }
        if let Some(dyns) = dynamic {
            let hd = s.key_len as usize;
            let n_kv = s.n_head_kv as usize;
            let n_heads = channels / hd;
            if n_heads != n_kv {
                bail!("inkling2 forward: dynamic conv on {n_heads} heads, expected {n_kv}");
            }
            for t in 0..n_tok {
                for h in 0..n_kv {
                    for lag in 0..k {
                        let src = t as isize - lag as isize;
                        if src < 0 {
                            continue;
                        }
                        let tap = dyns[t][lag + k * h];
                        if tap == 0.0 {
                            continue;
                        }
                        for dd in 0..hd {
                            let c = h * hd + dd;
                            out[t][c] += tap * cur[src as usize][c];
                        }
                    }
                }
            }
        }
        let dyn_mult = if dynamic.is_some() { 2.0f32 } else { 1.0f32 };
        let scale = 1.0 / (dyn_mult * k as f32 + 1.0).sqrt();
        for t in 0..n_tok {
            for c in 0..channels {
                out[t][c] = (cur[t][c] + out[t][c]) * scale;
            }
        }
        Ok(out)
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// The routed MoE for one token: sigmoid router, `exp_probs_b` selection
    /// bias, top-k, renormalised weights scaled by `expert_weights_scale`, SITU
    /// on the fused gate/up tensor, then the down projection.
    fn moe(&self, il: usize, x: &[f32]) -> Result<Vec<f32>> {
        let s = self.model.shape();
        let d = s.d_embd as usize;
        let ne = s.n_expert as usize;
        let top = s.n_expert_used as usize;
        let dexp = s.d_expert_ff as usize;
        let beta = s.situ_beta;
        let lb = s.situ_linear_beta;

        let name_gu = format!("blk.{il}.ffn_gate_up_exps.weight");
        let name_dn = format!("blk.{il}.ffn_down_exps.weight");
        let per_gu = (2 * dexp * d) as u64;
        let per_dn = (dexp * d) as u64;
        if let Some(h) = self.shards().handle(&name_gu) {
            self.add_bytes(h.byte_size / h.n_elems() * per_gu);
        }
        if let Some(h) = self.shards().handle(&name_dn) {
            self.add_bytes(h.byte_size / h.n_elems() * per_dn);
        }

        let router = self.load(&format!("blk.{il}.ffn_gate_inp.weight"), ne)?;
        let bias = self.f32_tensor(&format!("blk.{il}.exp_probs_b.bias"))?;
        let logits = router.mv(x);
        let probs: Vec<f32> = logits.iter().map(|v| Self::sigmoid(*v)).collect();

        let mut sel: Vec<usize> = (0..ne).collect();
        let key = |e: usize| probs[e] + bias.get(e).copied().unwrap_or(0.0);
        sel.sort_by(|&a, &b| {
            key(b)
                .partial_cmp(&key(a))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        sel.truncate(top);

        let sum: f32 = sel.iter().map(|&e| probs[e]).sum();
        let scale = s.expert_weights_scale / (sum + 1e-20);

        let mut out = vec![0.0f32; d];
        for &e in &sel {
            let gu = self.shards().dequant_expert(&name_gu, e, ne)?;
            let mut g = vec![0.0f32; 2 * dexp];
            rows_dot(&gu, d, x, &mut g);
            let mut h = vec![0.0f32; dexp];
            for o in 0..dexp {
                let gate = g[o];
                let up = g[dexp + o];
                let act = beta * (gate / beta).tanh() * Self::sigmoid(gate);
                let uu = if lb > 0.0 { lb * (up / lb).tanh() } else { up };
                h[o] = act * uu;
            }
            let dn = self.shards().dequant_expert(&name_dn, e, ne)?;
            let mut dv = vec![0.0f32; d];
            rows_dot(&dn, dexp, &h, &mut dv);
            let w = probs[e] * scale;
            for i in 0..d {
                out[i] += w * dv[i];
            }
        }
        Ok(out)
    }

    /// The LM head: 201,024 rows over the last token, softcapped and sliced to
    /// the unpadded vocabulary. Chunked so the dequantised weight never
    /// materialises at full width (~3.7 GB in f32).
    fn lm_head(&self, x: &[f32]) -> Result<Vec<f32>> {
        let s = self.model.shape();
        let d = s.d_embd as usize;
        let (bytes, tt, n) = self.raw("output.weight")?;
        if n % d != 0 {
            bail!("inkling2 forward: output.weight has {n} elems, not a multiple of {d}");
        }
        let rows = n / d;
        let bs = tt.block_size();
        let ts = tt.type_size();
        if d % bs != 0 {
            bail!("inkling2 forward: output.weight row width {d} is not a multiple of {bs}");
        }
        let row_bytes = (d / bs) * ts;
        let mut out = vec![0.0f32; rows];
        let chunk = 2048usize;
        let mut start = 0usize;
        while start < rows {
            let end = (start + chunk).min(rows);
            let w = dequant_blocks(tt, &bytes[start * row_bytes..end * row_bytes], (end - start) * d)?;
            let mut o = vec![0.0f32; end - start];
            rows_dot(&w, d, x, &mut o);
            out[start..end].copy_from_slice(&o);
            start = end;
        }
        let cap = s.final_logit_softcapping;
        let unpad = s.unpadded_vocab_size as usize;
        out.truncate(unpad);
        if cap != 0.0 {
            for v in out.iter_mut() {
                *v = cap * (*v / cap).tanh();
            }
        }
        Ok(out)
    }

    /// Logits for `tokens` at the **last** position, over the unpadded
    /// vocabulary (200,058 for the subject model).
    pub fn forward(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let s = self.model.shape();
        if tokens.is_empty() {
            bail!("inkling2 forward: no tokens");
        }
        let d = s.d_embd as usize;
        let n_head = s.n_head as usize;
        let n_kv = s.n_head_kv as usize;
        let hd = s.key_len as usize;
        let dq = s.d_q() as usize;
        let dkv = s.d_kv() as usize;
        let n_rel = s.d_rel as usize;
        let extent = s.rel_extent as usize;
        let window = s.sliding_window as usize;
        let block_size = s.attn_res_block_size as usize;
        let eps = s.rms_eps;
        let n_tok = tokens.len();
        if n_tok > window {
            bail!("inkling2 forward: a {n_tok}-token prompt needs its own recurrent state; this reference has none");
        }
        let head_group = n_head / n_kv;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();

        let tok_norm = self.f32_tensor("token_embd_norm.weight")?;
        let mut cur: Vec<Vec<f32>> = Vec::with_capacity(n_tok);
        for &t in tokens {
            if t as usize >= s.vocab_size as usize {
                bail!(
                    "inkling2 forward: token id {t} is outside the padded vocabulary {}",
                    s.vocab_size
                );
            }
            let mut x = self.row("token_embd.weight", t as usize, d)?;
            rms_norm_w(&mut x, &tok_norm, eps);
            cur.push(x);
        }

        let tau: Vec<f32> = (0..n_tok)
            .map(|p| {
                1.0 + s.log_scaling_alpha
                    * (((p as f32 + 1.0) / s.log_scaling_n_floor as f32).max(1.0)).ln()
            })
            .collect();

        let mut blocks: Vec<Vec<Vec<f32>>> = Vec::new();

        for il in 0..s.n_layer as usize {
            let global = s.is_global(il);
            let nm = |suffix: &str| format!("blk.{il}.{suffix}");

            let inp_sa = cur.clone();

            // ---- attention inputs: mix on every layer but the first
            let (mut in_q, mut in_k, mut in_v) = if il == 0 {
                (cur.clone(), cur.clone(), cur.clone())
            } else {
                let qry = self.f32_tensor(&nm("attn_res_query.weight"))?;
                let nq = if global { 3 } else { 1 };
                let mixed = self.mix(&blocks, &cur, &qry, nq);
                if global {
                    let mut q = Vec::with_capacity(n_tok);
                    let mut k = Vec::with_capacity(n_tok);
                    let mut v = Vec::with_capacity(n_tok);
                    for m in mixed {
                        q.push(m[0..d].to_vec());
                        k.push(m[d..2 * d].to_vec());
                        v.push(m[2 * d..3 * d].to_vec());
                    }
                    (q, k, v)
                } else {
                    let q = mixed.clone();
                    let k = mixed.clone();
                    let v = mixed;
                    (q, k, v)
                }
            };

            if global {
                let gq = self.f32_tensor(&nm("attn_q_inp_norm.weight"))?;
                let gk = self.f32_tensor(&nm("attn_k_inp_norm.weight"))?;
                let gv = self.f32_tensor(&nm("attn_v_inp_norm.weight"))?;
                for x in in_q.iter_mut() {
                    rms_norm_w(x, &gq, eps);
                }
                for x in in_k.iter_mut() {
                    rms_norm_w(x, &gk, eps);
                }
                for x in in_v.iter_mut() {
                    rms_norm_w(x, &gv, eps);
                }
            } else {
                let an = self.f32_tensor(&nm("attn_norm.weight"))?;
                for x in in_q.iter_mut() {
                    rms_norm_w(x, &an, eps);
                }
                in_k = in_q.clone();
                in_v = in_q.clone();
            }

            // ---- projections
            let wq = self.load(&nm("attn_q.weight"), dq)?;
            let wk = self.load(&nm("attn_k.weight"), dkv)?;
            let wv = self.load(&nm("attn_v.weight"), dkv)?;
            let wr = self.load(&nm("attn_rel.weight"), n_head * n_rel)?;
            let mut q: Vec<Vec<f32>> = in_q.iter().map(|x| wq.mv(x)).collect();
            let k0: Vec<Vec<f32>> = in_k.iter().map(|x| wk.mv(x)).collect();
            let v0: Vec<Vec<f32>> = in_v.iter().map(|x| wv.mv(x)).collect();
            let mut r: Vec<Vec<f32>> = in_q.iter().map(|x| wr.mv(x)).collect();

            // input-dependent convolution taps on the global layers
            let (kdyn, vdyn) = if global {
                let kp = self.load(&nm("attn_k_conv_proj.weight"), s.shortconv_kernel as usize * n_kv)?;
                let vp = self.load(&nm("attn_v_conv_proj.weight"), s.shortconv_kernel as usize * n_kv)?;
                let kd: Vec<Vec<f32>> = in_k.iter().map(|x| kp.mv(x)).collect();
                let vd: Vec<Vec<f32>> = in_v.iter().map(|x| vp.mv(x)).collect();
                (Some(kd), Some(vd))
            } else {
                (None, None)
            };
            let mut k = self.convolve(&k0, &nm("attn_k_conv.weight"), kdyn.as_deref(), dkv)?;
            let mut v = self.convolve(&v0, &nm("attn_v_conv.weight"), vdyn.as_deref(), dkv)?;

            // ---- clip / normalise
            let q_clip = self.f32_tensor(&nm("attn_q_clip.weight"))?;
            for t in 0..n_tok {
                for h in 0..n_head {
                    let row = &mut q[t][h * hd..(h + 1) * hd];
                    for c in 0..hd {
                        row[c] *= q_clip[h * hd + c];
                    }
                    clip_row(row, s.qk_clip_threshold);
                }
            }
            for t in 0..n_tok {
                for h in 0..n_kv {
                    clip_row(&mut k[t][h * hd..(h + 1) * hd], s.qk_clip_threshold);
                    rms_norm_plain(&mut v[t][h * hd..(h + 1) * hd], eps);
                }
            }
            let rel_clip = self.f32_tensor(&nm("attn_rel_clip.weight"))?;
            for t in 0..n_tok {
                for h in 0..n_head {
                    let row = &mut r[t][h * n_rel..(h + 1) * n_rel];
                    for c in 0..n_rel {
                        row[c] *= rel_clip[h * n_rel + c];
                    }
                    clip_row(row, s.rel_clip_threshold);
                }
            }
            if global {
                for t in 0..n_tok {
                    for v in q[t].iter_mut() {
                        *v *= tau[t];
                    }
                    for v in r[t].iter_mut() {
                        *v *= tau[t];
                    }
                }
            }

            // ---- attention: (dot + relbias)/sqrt(hd) against a virtual sink key
            let w_sink = self.load(&nm("attn_sink_proj.weight"), n_head)?;
            let rel_bias = self.f32_tensor(&nm("attn_rel_bias.weight"))?;
            if rel_bias.len() != extent * n_rel {
                bail!(
                    "inkling2 forward: attn_rel_bias has {} elems, expected {extent}*{n_rel}",
                    rel_bias.len()
                );
            }
            let mut attn = vec![vec![0.0f32; dq]; n_tok];
            let swa = s.sliding_window_pattern[il];
            for t in 0..n_tok {
                let kmin = if swa { t.saturating_sub(window - 1) } else { 0 };
                let sinks = w_sink.mv(&in_q[t]);
                for h in 0..n_head {
                    let kvh = h / head_group;
                    let qv = &q[t][h * hd..(h + 1) * hd];
                    let nk = t - kmin + 1;
                    let mut sc = Vec::with_capacity(nk + 1);
                    for kk in kmin..=t {
                        let age = t - kk;
                        let mut b = 0.0f32;
                        if age < extent {
                            let row = &rel_bias[age * n_rel..(age + 1) * n_rel];
                            let rv = &r[t][h * n_rel..(h + 1) * n_rel];
                            b = dot(row, rv);
                        }
                        let raw = dot(qv, &k[kk][kvh * hd..(kvh + 1) * hd]);
                        sc.push(raw * inv_sqrt_hd + b);
                    }
                    // `soft_max_ext` scales the dot product and adds the
                    // (already sink-shifted) bias unscaled; with the zero-filled
                    // sinks tensor the sink competes as a key of logit `sink`
                    // and value zero: p_k = exp(d_k) / (sum_j exp(d_j) + exp(sink)).
                    sc.push(sinks[h]);
                    softmax(&mut sc);
                    sc.pop();
                    for (i, kk) in (kmin..=t).enumerate() {
                        let p = sc[i];
                        if p == 0.0 {
                            continue;
                        }
                        for c in 0..hd {
                            attn[t][h * hd + c] += p * v[kk][kvh * hd + c];
                        }
                    }
                }
            }

            // ---- output gate, projection, convolution
            let w_gate = self.load(&nm("attn_gate.weight"), dq)?;
            for t in 0..n_tok {
                let g = w_gate.mv(&in_q[t]);
                for i in 0..dq {
                    attn[t][i] *= Self::sigmoid(g[i]);
                }
            }
            let wo = self.load(&nm("attn_output.weight"), d)?;
            let wo_out: Vec<Vec<f32>> = attn.iter().map(|x| wo.mv(x)).collect();
            cur = self.convolve(&wo_out, &nm("attn_post_conv.weight"), None, d)?;

            // ---- block residual rule
            if il % block_size == 0 {
                blocks.push(inp_sa);
            } else {
                for t in 0..n_tok {
                    for i in 0..d {
                        cur[t][i] += inp_sa[t][i];
                    }
                }
            }

            let ffn_inp = cur.clone();

            // ---- MoE
            let fq = self.f32_tensor(&nm("ffn_res_query.weight"))?;
            let mut mixed = self.mix(&blocks, &cur, &fq, 1);
            let ffn_norm = self.f32_tensor(&nm("ffn_norm.weight"))?;
            for x in mixed.iter_mut() {
                rms_norm_w(x, &ffn_norm, eps);
            }
            let moe_out: Vec<Vec<f32>> = mixed
                .iter()
                .map(|x| self.moe(il, x))
                .collect::<Result<_>>()?;
            let conv = self.convolve(&moe_out, &nm("ffn_post_conv.weight"), None, d)?;
            for t in 0..n_tok {
                for i in 0..d {
                    cur[t][i] = ffn_inp[t][i] + conv[t][i];
                }
            }
        }

        // ---- output
        let oq = self.f32_tensor("output_res_query.weight")?;
        let mixed = self.mix(&blocks, &cur, &oq, 1);
        let on = self.f32_tensor("output_norm.weight")?;
        let mut last = mixed.last().cloned().unwrap();
        rms_norm_w(&mut last, &on, eps);
        self.lm_head(&last)
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 4];
    let mut i = 0usize;
    while i + 4 <= a.len() {
        acc[0] += a[i] * b[i];
        acc[1] += a[i + 1] * b[i + 1];
        acc[2] += a[i + 2] * b[i + 2];
        acc[3] += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    while i < a.len() {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// `out[o] = dot(w[o*cols..], x)` with the rows spread over the machine's
/// threads. The reference is f32 and the tolerance is checked against it, so
/// this keeps the compiler's vectorisation rather than changing summation
/// order per element beyond the fixed 4-lane fold above.
fn rows_dot(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), cols * out.len());
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(out.len().max(1));
    if threads <= 1 || out.len() < 256 {
        for (o, row) in out.iter_mut().zip(w.chunks_exact(cols)) {
            *o = dot(row, x);
        }
        return;
    }
    let per = out.len().div_ceil(threads);
    std::thread::scope(|sc| {
        let mut start = 0usize;
        for chunk in out.chunks_mut(per) {
            let wchunk = &w[start * cols..(start + chunk.len()) * cols];
            start += chunk.len();
            sc.spawn(move || {
                for (o, row) in chunk.iter_mut().zip(wchunk.chunks_exact(cols)) {
                    *o = dot(row, x);
                }
            });
        }
    });
}

fn rms_norm_plain(x: &mut [f32], eps: f32) {
    let mut ss = 0.0f64;
    for v in x.iter() {
        ss += (*v as f64) * (*v as f64);
    }
    let inv = 1.0f32 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn rms_norm_w(x: &mut [f32], w: &[f32], eps: f32) {
    let mut ss = 0.0f64;
    for v in x.iter() {
        ss += (*v as f64) * (*v as f64);
    }
    let inv = 1.0f32 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv * w[i];
    }
}

/// Row L2 capped at `threshold`: the reference's `clip` without the optional
/// per-channel scale (which the callers above apply first).
fn clip_row(row: &mut [f32], threshold: f32) {
    let mut ss = 0.0f64;
    for v in row.iter() {
        ss += (*v as f64) * (*v as f64);
    }
    let norm = (ss.sqrt() as f32) + 1e-6;
    let factor = (threshold / norm).clamp(0.0, 1.0);
    for v in row.iter_mut() {
        *v *= factor;
    }
}

fn softmax(v: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for x in v.iter() {
        if *x > m {
            m = *x;
        }
    }
    let mut s = 0.0f64;
    for x in v.iter_mut() {
        *x = (*x - m).exp();
        s += *x as f64;
    }
    let inv = 1.0f32 / s as f32;
    for x in v.iter_mut() {
        *x *= inv;
    }
}
