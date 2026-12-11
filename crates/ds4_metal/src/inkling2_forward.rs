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
use std::collections::HashMap;
use std::rc::Rc;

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
    /// The byte counter charges the row, not the tensor: the graph reads one
    /// row per token, and charging the matrix was a per-step overcount.
    fn row(&self, name: &str, row: usize, n_cols: usize) -> Result<Vec<f32>> {
        let (bytes, tt, _n) = self.shards().raw_handle(name)?;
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
        self.add_bytes(row_bytes as u64);
        dequant_blocks(tt, &bytes[off..off + row_bytes], n_cols)
    }

    /// One query set's weighted read of `states` (raw; normalised here), each
    /// of the `nq` learned queries reading all states with scale `1/sqrt(d)`.
    /// The state order is irrelevant: softmax weights are permutation invariant.
    pub fn mix_states(&self, states: &[Vec<f32>], query: &[f32], nq: usize) -> Vec<Vec<f32>> {
        let d = states[0].len();
        let scale = 1.0f32 / (d as f32).sqrt();
        let normed: Vec<Vec<f32>> = states
            .iter()
            .map(|st| {
                let mut v = st.clone();
                rms_norm_plain(&mut v, 1e-6);
                v
            })
            .collect();
        let mut out = vec![vec![0.0f32; d]; nq];
        for qi in 0..nq {
            let qv = &query[qi * d..(qi + 1) * d];
            let mut sc: Vec<f32> = normed.iter().map(|st| dot(st, qv) * scale).collect();
            softmax(&mut sc);
            for (si, st) in normed.iter().enumerate() {
                let w = sc[si];
                if w == 0.0 {
                    continue;
                }
                for i in 0..d {
                    out[qi][i] += w * st[i];
                }
            }
        }
        out
    }

    /// `mix` over a batch: one `mix_states` per token, flattened to `[nq*d]`.
    fn mix(
        &self,
        blocks: &[Vec<Vec<f32>>],
        cur: &[Vec<f32>],
        query: &[f32],
        nq: usize,
    ) -> Vec<Vec<f32>> {
        let n_tok = cur.len();
        let mut out = Vec::with_capacity(n_tok);
        for t in 0..n_tok {
            let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
            for bl in blocks {
                states.push(bl[t].clone());
            }
            states.push(cur[t].clone());
            out.push(self.mix_states(&states, query, nq).concat());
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
    pub fn convolve(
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

    /// The attention block for one layer over `n_tok` tokens: per
    /// (token, head, key) a score of `(q.k)/sqrt(hd) + rel-bias(age)`, a
    /// virtual sink key whose logit is `sink` and whose value is zero, a
    /// softmax over keys+sink, and the value-weighted sum. The sink therefore
    /// only takes probability mass away from the keys; it adds no value.
    ///
    /// Returns the attention rows and the per-(token, head) sink logits.
    /// `scores_out`, when supplied, receives the padded `[t][h][n_tok]`
    /// scores (entries outside the window or the causal range are 0) for the
    /// Metal port's intermediate check; the forward passes `None`.
    pub fn attention_block(
        &self,
        il: usize,
        q: &[Vec<f32>],
        k: &[Vec<f32>],
        v: &[Vec<f32>],
        r: &[Vec<f32>],
        in_q: &[Vec<f32>],
        mut scores_out: Option<&mut Vec<f32>>,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let s = self.model.shape();
        let n_tok = q.len();
        if n_tok == 0 || k.len() != n_tok || v.len() != n_tok || r.len() != n_tok || in_q.len() != n_tok {
            bail!(
                "inkling2 attention: inconsistent token counts q {} k {} v {} r {} in_q {}",
                n_tok,
                k.len(),
                v.len(),
                r.len(),
                in_q.len()
            );
        }
        let n_head = s.n_head as usize;
        let n_kv = s.n_head_kv as usize;
        let hd = s.key_len as usize;
        let n_rel = s.d_rel as usize;
        let extent = s.rel_extent as usize;
        let window = s.sliding_window as usize;
        let dq = s.d_q() as usize;
        if n_head % n_kv != 0 {
            bail!("inkling2 attention: {n_head} heads over {n_kv} kv heads");
        }
        let head_group = n_head / n_kv;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let w_sink = self.load(&format!("blk.{il}.attn_sink_proj.weight"), n_head)?;
        let rel_bias = self.f32_tensor(&format!("blk.{il}.attn_rel_bias.weight"))?;
        if rel_bias.len() != extent * n_rel {
            bail!(
                "inkling2 forward: attn_rel_bias has {} elems, expected {extent}*{n_rel}",
                rel_bias.len()
            );
        }
        if let Some(out) = scores_out.as_deref_mut() {
            out.clear();
            out.resize(n_tok * n_head * n_tok, 0.0);
        }
        let mut attn = vec![vec![0.0f32; dq]; n_tok];
        let mut sinks = Vec::with_capacity(n_tok);
        let swa = s.sliding_window_pattern[il];
        for t in 0..n_tok {
            let kmin = if swa { t.saturating_sub(window - 1) } else { 0 };
            let sink = w_sink.mv(&in_q[t]);
            sinks.push(sink.clone());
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
                    let score = raw * inv_sqrt_hd + b;
                    if let Some(out) = scores_out.as_deref_mut() {
                        out[(t * n_head + h) * n_tok + kk] = score;
                    }
                    sc.push(score);
                }
                // `soft_max_ext` scales the dot product and adds the
                // (already sink-shifted) bias unscaled; with the zero-filled
                // sinks tensor the sink competes as a key of logit `sink`
                // and value zero: p_k = exp(d_k) / (sum_j exp(d_j) + exp(sink)).
                sc.push(sink[h]);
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
        Ok((attn, sinks))
    }

    /// What a layer does with its attention rows before the residual: the
    /// sigmoid output gate (`attn_gate`, Q6_K), the output projection
    /// (`attn_output`, Q6_K) and the 4,608-channel causal post-convolution.
    /// `forward` calls this, and the Metal probe uses it as the tail's oracle.
    pub fn attention_tail(
        &self,
        il: usize,
        attn: &[Vec<f32>],
        in_q: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        let s = self.model.shape();
        let d = s.d_embd as usize;
        let dq = s.d_q() as usize;
        let n_tok = attn.len();
        if in_q.len() != n_tok || n_tok == 0 {
            bail!(
                "inkling2 tail: {} attention rows for {} inputs",
                n_tok,
                in_q.len()
            );
        }
        let mut gated = Vec::with_capacity(n_tok);
        let w_gate = self.load(&format!("blk.{il}.attn_gate.weight"), dq)?;
        for t in 0..n_tok {
            if attn[t].len() != dq {
                bail!("inkling2 tail: row {t} is {} wide, expected {dq}", attn[t].len());
            }
            let g = w_gate.mv(&in_q[t]);
            let mut row = attn[t].clone();
            for i in 0..dq {
                row[i] *= Self::sigmoid(g[i]);
            }
            gated.push(row);
        }
        let wo = self.load(&format!("blk.{il}.attn_output.weight"), d)?;
        let wo_out: Vec<Vec<f32>> = gated.iter().map(|x| wo.mv(x)).collect();
        self.convolve(
            &wo_out,
            &format!("blk.{il}.attn_post_conv.weight"),
            None,
            d,
        )
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// The routed MoE for one token: sigmoid router, `exp_probs_b` selection
    /// bias, top-k, renormalised weights scaled by `expert_weights_scale`, SITU
    /// on the fused gate/up tensor, then the down projection.
    fn moe(&self, il: usize, x: &[f32]) -> Result<Vec<f32>> {
        Ok(self.moe_sel(il, x)?.0)
    }

    /// `moe`, also returning the selected expert ids (ascending selection
    /// order: best first). The session records them for the cache trace.
    pub fn moe_sel(&self, il: usize, x: &[f32]) -> Result<(Vec<f32>, Vec<usize>)> {
        let ne = self.model.shape().n_expert as usize;
        let router = self.load(&format!("blk.{il}.ffn_gate_inp.weight"), ne)?;
        let bias = self.f32_tensor(&format!("blk.{il}.exp_probs_b.bias"))?;
        self.moe_sel_with(il, x, &router, &bias, None)
    }

    /// The router's logits for one row, on the reference's own path
    /// (`rows_dot`), so a port can separate the router from the selection.
    pub fn router_logits(&self, il: usize, x: &[f32]) -> Result<Vec<f32>> {
        let ne = self.model.shape().n_expert as usize;
        let router = self.load(&format!("blk.{il}.ffn_gate_inp.weight"), ne)?;
        Ok(router.mv(x))
    }

    /// The selection and expert math with the router and bias supplied, so a
    /// session can keep them resident instead of re-reading them per token.
    fn moe_sel_with(
        &self,
        il: usize,
        x: &[f32],
        router: &Dense,
        bias: &[f32],
        cache: Option<&mut ExpertCache>,
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        let s = self.model.shape();
        let d = s.d_embd as usize;
        let ne = s.n_expert as usize;
        let top = s.n_expert_used as usize;
        let dexp = s.d_expert_ff as usize;
        let beta = s.situ_beta;
        let lb = s.situ_linear_beta;

        let name_gu = format!("blk.{il}.ffn_gate_up_exps.weight");
        let name_dn = format!("blk.{il}.ffn_down_exps.weight");
        let gu_bytes = self
            .shards()
            .handle(&name_gu)
            .map(|h| h.byte_size / ne as u64)
            .unwrap_or(0);
        let dn_bytes = self
            .shards()
            .handle(&name_dn)
            .map(|h| h.byte_size / ne as u64)
            .unwrap_or(0);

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
        let mut cache = cache;
        for &e in &sel {
            let (ew, loaded) = match cache.as_deref_mut() {
                Some(c) => c.get_or_load(self, il, e, ne, &name_gu, &name_dn)?,
                None => (
                    Rc::new(ExpertWeights {
                        gu: self.shards().dequant_expert(&name_gu, e, ne)?,
                        dn: self.shards().dequant_expert(&name_dn, e, ne)?,
                    }),
                    true,
                ),
            };
            // A hit costs no read and no dequant; a miss pays both.
            if loaded {
                self.add_bytes(gu_bytes + dn_bytes);
            }
            let mut g = vec![0.0f32; 2 * dexp];
            rows_dot(&ew.gu, d, x, &mut g);
            let mut h = vec![0.0f32; dexp];
            for o in 0..dexp {
                let gate = g[o];
                let up = g[dexp + o];
                let act = beta * (gate / beta).tanh() * Self::sigmoid(gate);
                let uu = if lb > 0.0 { lb * (up / lb).tanh() } else { up };
                h[o] = act * uu;
            }
            let mut dv = vec![0.0f32; d];
            rows_dot(&ew.dn, dexp, &h, &mut dv);
            let w = probs[e] * scale;
            for i in 0..d {
                out[i] += w * dv[i];
            }
        }
        Ok((out, sel))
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

    /// The LM head over a resident f32 weight (the session's cache), with the
    /// same softcap and slice as `lm_head`.
    fn lm_head_from(&self, x: &[f32], w: &[f32]) -> Result<Vec<f32>> {
        let s = self.model.shape();
        let d = s.d_embd as usize;
        if d == 0 || w.len() % d != 0 {
            bail!(
                "inkling2 forward: resident output weight has {} elems, not divisible by {d}",
                w.len()
            );
        }
        let rows = w.len() / d;
        let mut out = vec![0.0f32; rows];
        rows_dot(w, d, x, &mut out);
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
        let eps = s.rms_eps;
        let (cur, blocks) = self.forward_upto(tokens, s.n_layer as usize)?;

        // ---- output
        let oq = self.f32_tensor("output_res_query.weight")?;
        let mixed = self.mix(&blocks, &cur, &oq, 1);
        let on = self.f32_tensor("output_norm.weight")?;
        let mut last = mixed.last().cloned().unwrap();
        rms_norm_w(&mut last, &on, eps);
        trace("result_norm", &last);
        self.lm_head(&last)
    }

    /// The first `upto` layers of `forward`, returning the residual stream and
    /// the block stack after them. `forward` is this with `upto = n_layer`
    /// plus the output head, so a port can compare one layer at a time against
    /// the graph `forward` itself runs.
    pub fn forward_upto(
        &self,
        tokens: &[u32],
        upto: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)> {
        let s = self.model.shape();
        if tokens.is_empty() {
            bail!("inkling2 forward: no tokens");
        }
        if upto == 0 || upto > s.n_layer as usize {
            bail!("inkling2 forward_upto: {upto} layers outside 1..={}", s.n_layer);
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
        trace("embd", &cur[0]);

        for il in 0..upto {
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
            if trace_enabled() && trace_layers().contains(&il) {
                trace(&format!("Qcur-{il}"), &q[0]);
                trace(&format!("Kcur-{il}"), &k[0]);
                trace(&format!("Vcur-{il}"), &v[0]);
                trace(&format!("Rcur-{il}"), &r[0]);
            }

            // ---- attention
            let (attn, _sinks) =
                self.attention_block(il, &q, &k, &v, &r, &in_q, None)?;

            // ---- output gate, projection, convolution
            cur = self.attention_tail(il, &attn, &in_q)?;
            if trace_enabled() && trace_layers().contains(&il) {
                trace(&format!("attn_out-{il}"), &cur[0]);
            }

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
            if trace_enabled() && trace_layers().contains(&il) {
                trace(&format!("ffn_inp-{il}"), &ffn_inp[0]);
            }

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
            if trace_enabled() && trace_layers().contains(&il) {
                trace(&format!("l_out-{il}"), &cur[0]);
            }
        }

        Ok((cur, blocks))
    }

    /// One-token-at-a-time decode over the same graph; the full-pass
    /// `forward` is the oracle it is checked against.
    pub fn session(&self) -> InklingSession<'_, 'm> {
        InklingSession::new(self)
    }
}

/// Dense-weight residency for one session: the dequantised q/k/v/rel/gate/
/// output/projections, the small f32 norms and clips, the router and the LM
/// head, keyed by tensor name.
struct SessionDense {
    dense: HashMap<String, Rc<Dense>>,
    flat: HashMap<String, Rc<Vec<f32>>>,
    lm_head: Option<Rc<Vec<f32>>>,
}

impl SessionDense {
    fn new() -> Self {
        Self {
            dense: HashMap::new(),
            flat: HashMap::new(),
            lm_head: None,
        }
    }

    fn dense(&mut self, r: &InklingRef<'_>, name: &str, rows: usize) -> Result<Rc<Dense>> {
        if let Some(d) = self.dense.get(name) {
            return Ok(Rc::clone(d));
        }
        let d = Rc::new(r.load(name, rows)?);
        self.dense.insert(name.to_string(), Rc::clone(&d));
        Ok(d)
    }

    fn flat(&mut self, r: &InklingRef<'_>, name: &str) -> Result<Rc<Vec<f32>>> {
        if let Some(v) = self.flat.get(name) {
            return Ok(Rc::clone(v));
        }
        let v = Rc::new(r.f32_tensor(name)?);
        self.flat.insert(name.to_string(), Rc::clone(&v));
        Ok(v)
    }

    fn lm_head(&mut self, r: &InklingRef<'_>) -> Result<Rc<Vec<f32>>> {
        if let Some(w) = &self.lm_head {
            return Ok(Rc::clone(w));
        }
        let (bytes, tt, n) = r.raw("output.weight")?;
        let w = Rc::new(dequant_blocks(tt, bytes, n)?);
        self.lm_head = Some(Rc::clone(&w));
        Ok(w)
    }
}

/// One expert's dequantised gate/up and down weights.
struct ExpertWeights {
    gu: Vec<f32>,
    dn: Vec<f32>,
}

/// Per-layer LRU of dequantised experts; `capacity` slots per layer.
struct LayerExperts {
    map: HashMap<usize, Rc<ExpertWeights>>,
    order: Vec<usize>,
}

struct ExpertCache {
    capacity: usize,
    layers: Vec<LayerExperts>,
}

impl ExpertCache {
    fn new(capacity: usize, n_layers: usize) -> Self {
        Self {
            capacity,
            layers: (0..n_layers)
                .map(|_| LayerExperts {
                    map: HashMap::new(),
                    order: Vec::new(),
                })
                .collect(),
        }
    }

    fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity;
        if capacity == 0 {
            for layer in &mut self.layers {
                layer.map.clear();
                layer.order.clear();
            }
        }
    }

    /// The dequantised expert and whether it was loaded (a miss pays the read
    /// and the dequant; a hit pays neither).
    fn get_or_load(
        &mut self,
        r: &InklingRef<'_>,
        il: usize,
        e: usize,
        ne: usize,
        gu_name: &str,
        dn_name: &str,
    ) -> Result<(Rc<ExpertWeights>, bool)> {
        if self.capacity == 0 {
            return Ok((
                Rc::new(ExpertWeights {
                    gu: r.shards().dequant_expert(gu_name, e, ne)?,
                    dn: r.shards().dequant_expert(dn_name, e, ne)?,
                }),
                true,
            ));
        }
        let layer = &mut self.layers[il];
        if let Some(w) = layer.map.get(&e) {
            if let Some(pos) = layer.order.iter().position(|&x| x == e) {
                layer.order.remove(pos);
            }
            layer.order.push(e);
            return Ok((Rc::clone(w), false));
        }
        let w = Rc::new(ExpertWeights {
            gu: r.shards().dequant_expert(gu_name, e, ne)?,
            dn: r.shards().dequant_expert(dn_name, e, ne)?,
        });
        while layer.order.len() >= self.capacity {
            let old = layer.order.remove(0);
            layer.map.remove(&old);
        }
        layer.order.push(e);
        layer.map.insert(e, Rc::clone(&w));
        Ok((w, true))
    }
}

/// Per-layer recurrent state for one-token-at-a-time decode.
struct LayerState {
    /// Post-convolution, clipped/normalised K and V, one entry per position.
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// The last `n_conv - 1` pre-convolution inputs: K, V, attention output,
    /// MoE output. Oldest first.
    k_hist: Vec<Vec<f32>>,
    v_hist: Vec<Vec<f32>>,
    a_hist: Vec<Vec<f32>>,
    f_hist: Vec<Vec<f32>>,
}

impl LayerState {
    fn new() -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            k_hist: Vec::new(),
            v_hist: Vec::new(),
            a_hist: Vec::new(),
            f_hist: Vec::new(),
        }
    }
}

/// One-token-at-a-time decode of the reference graph. The full-pass
/// `InklingRef::forward` recomputes the prompt for every token; this session
/// carries the KV cache, the four convolution histories and the current
/// token's block snapshots, so a step costs one token's weights.
pub struct InklingSession<'a, 'm> {
    r: &'a InklingRef<'m>,
    layers: Vec<LayerState>,
    pos: usize,
    blocks: Vec<Vec<f32>>,
    /// `(position, layer, selected expert ids)` in call order.
    expert_trace: Vec<(usize, usize, Vec<usize>)>,
    dense: SessionDense,
    experts: ExpertCache,
}

impl<'a, 'm> InklingSession<'a, 'm> {
    pub fn new(r: &'a InklingRef<'m>) -> Self {
        let n = r.model.shape().n_layer as usize;
        Self {
            r,
            layers: (0..n).map(|_| LayerState::new()).collect(),
            pos: 0,
            blocks: Vec::new(),
            expert_trace: Vec::new(),
            dense: SessionDense::new(),
            experts: ExpertCache::new(8, n),
        }
    }

    pub fn bytes_read(&self) -> u64 {
        self.r.bytes_read()
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn expert_trace(&self) -> &[(usize, usize, Vec<usize>)] {
        &self.expert_trace
    }

    /// Set the per-layer expert cache capacity; 0 disables it.
    pub fn set_expert_cache(&mut self, capacity: usize) {
        self.experts.set_capacity(capacity);
    }

    /// Process one token at the current position and return its logits over
    /// the unpadded vocabulary.
    pub fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        let r = self.r;
        let s = r.model.shape();
        if token as usize >= s.vocab_size as usize {
            bail!(
                "inkling2 session: token id {token} is outside the padded vocabulary {}",
                s.vocab_size
            );
        }
        let d = s.d_embd as usize;
        let tok_norm = self.dense.flat(r, "token_embd_norm.weight")?;
        let mut cur = r.row("token_embd.weight", token as usize, d)?;
        rms_norm_w(&mut cur, &tok_norm, s.rms_eps);
        trace("embd", &cur);
        self.blocks.clear();
        for il in 0..s.n_layer as usize {
            cur = layer_step(
                r,
                il,
                self.pos,
                cur,
                &mut self.blocks,
                &mut self.layers[il],
                &mut self.expert_trace,
                &mut self.dense,
                &mut self.experts,
            )?;
        }
        let logits = output_logits(r, &cur, &self.blocks, &mut self.dense)?;
        self.pos += 1;
        Ok(logits)
    }

    /// Process a prompt one token at a time; returns the last token's logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut last = Vec::new();
        for &t in tokens {
            last = self.decode(t)?;
        }
        Ok(last)
    }
}

/// `out = (x + sum_j w[c*k+j] * history_j) * 1/sqrt((dynamic?2:1)*k + 1)`,
/// with the input history advanced by `x`. `hist` holds the last `k-1` inputs,
/// oldest first; missing older inputs are zeros (a fresh sequence).
fn convolve_step(
    r: &InklingRef<'_>,
    x: &[f32],
    w_name: &str,
    dynamic: Option<&[f32]>,
    channels: usize,
    hist: &mut Vec<Vec<f32>>,
    cache: &mut SessionDense,
) -> Result<Vec<f32>> {
    let s = r.model.shape();
    let k = s.shortconv_kernel as usize;
    let w = cache.flat(r, w_name)?;
    if w.len() != k * channels {
        bail!(
            "inkling2 session: `{w_name}` has {} elems, expected {k}*{channels}",
            w.len()
        );
    }
    let hlen = hist.len();
    let mut acc = vec![0.0f32; channels];
    for c in 0..channels {
        let mut a = 0.0f32;
        for j in 0..k - 1 {
            if j + hlen >= k - 1 {
                let hi = j + hlen - (k - 1);
                a += w[c * k + j] * hist[hi][c];
            }
        }
        a += w[c * k + (k - 1)] * x[c];
        acc[c] = a;
    }
    if let Some(dynv) = dynamic {
        let hd = s.key_len as usize;
        let n_kv = s.n_head_kv as usize;
        if channels != n_kv * hd {
            bail!(
                "inkling2 session: dynamic conv on {channels} channels, expected {}",
                n_kv * hd
            );
        }
        for h in 0..n_kv {
            for lag in 0..k {
                let src: &[f32] = if lag == 0 {
                    x
                } else {
                    let pidx = (k - 1) - lag;
                    if pidx < (k - 1) - hlen {
                        continue;
                    }
                    &hist[pidx - ((k - 1) - hlen)]
                };
                let tap = dynv[lag + k * h];
                if tap == 0.0 {
                    continue;
                }
                for c in 0..hd {
                    acc[h * hd + c] += tap * src[h * hd + c];
                }
            }
        }
    }
    let dyn_mult = if dynamic.is_some() { 2.0f32 } else { 1.0f32 };
    let scale = 1.0 / (dyn_mult * k as f32 + 1.0).sqrt();
    let mut out = vec![0.0f32; channels];
    for c in 0..channels {
        out[c] = (x[c] + acc[c]) * scale;
    }
    hist.push(x.to_vec());
    while hist.len() > k - 1 {
        hist.remove(0);
    }
    Ok(out)
}

/// The final `mix` + `output_norm` + LM head for one token.
fn output_logits(
    r: &InklingRef<'_>,
    cur: &[f32],
    blocks: &[Vec<f32>],
    cache: &mut SessionDense,
) -> Result<Vec<f32>> {
    let s = r.model.shape();
    let oq = cache.flat(r, "output_res_query.weight")?;
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
    states.extend(blocks.iter().cloned());
    states.push(cur.to_vec());
    let mut last = r.mix_states(&states, &oq, 1)[0].clone();
    let on = cache.flat(r, "output_norm.weight")?;
    rms_norm_w(&mut last, &on, s.rms_eps);
    trace("result_norm", &last);
    let w = cache.lm_head(r)?;
    r.lm_head_from(&last, &w)
}

/// One layer for one token, with the layer's recurrent state and the current
/// token's block snapshots (`blocks` is empty at the start of every token).
fn layer_step(
    r: &InklingRef<'_>,
    il: usize,
    pos: usize,
    mut cur: Vec<f32>,
    blocks: &mut Vec<Vec<f32>>,
    st: &mut LayerState,
    expert_trace: &mut Vec<(usize, usize, Vec<usize>)>,
    cache: &mut SessionDense,
    experts: &mut ExpertCache,
) -> Result<Vec<f32>> {
    let s = r.model.shape();
    let d = s.d_embd as usize;
    let n_head = s.n_head as usize;
    let n_kv = s.n_head_kv as usize;
    let hd = s.key_len as usize;
    let dkv = s.d_kv() as usize;
    let dq = s.d_q() as usize;
    let n_rel = s.d_rel as usize;
    let extent = s.rel_extent as usize;
    let window = s.sliding_window as usize;
    let block_size = s.attn_res_block_size as usize;
    let eps = s.rms_eps;
    let global = s.is_global(il);
    let nm = |suffix: &str| format!("blk.{il}.{suffix}");
    let head_group = n_head / n_kv;
    let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();

    let inp_sa = cur.clone();

    // ---- attention inputs: mix on every layer but the first
    let (mut in_q, mut in_k, mut in_v) = if il == 0 {
        (cur.clone(), cur.clone(), cur.clone())
    } else {
        let qry = cache.flat(r, &nm("attn_res_query.weight"))?;
        let nq = if global { 3 } else { 1 };
        let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
        states.extend(blocks.iter().cloned());
        states.push(cur.clone());
        let mixed = r.mix_states(&states, &qry, nq);
        if global {
            (mixed[0].clone(), mixed[1].clone(), mixed[2].clone())
        } else {
            (mixed[0].clone(), mixed[0].clone(), mixed[0].clone())
        }
    };

    if global {
        let gq = cache.flat(r, &nm("attn_q_inp_norm.weight"))?;
        rms_norm_w(&mut in_q, &gq, eps);
        let gk = cache.flat(r, &nm("attn_k_inp_norm.weight"))?;
        rms_norm_w(&mut in_k, &gk, eps);
        let gv = cache.flat(r, &nm("attn_v_inp_norm.weight"))?;
        rms_norm_w(&mut in_v, &gv, eps);
    } else {
        let an = cache.flat(r, &nm("attn_norm.weight"))?;
        rms_norm_w(&mut in_q, &an, eps);
        in_k = in_q.clone();
        in_v = in_q.clone();
    }

    // ---- projections
    let wq = cache.dense(r, &nm("attn_q.weight"), dq)?;
    let wk = cache.dense(r, &nm("attn_k.weight"), dkv)?;
    let wv = cache.dense(r, &nm("attn_v.weight"), dkv)?;
    let wr = cache.dense(r, &nm("attn_rel.weight"), n_head * n_rel)?;
    let mut q = wq.mv(&in_q);
    let k0 = wk.mv(&in_k);
    let v0 = wv.mv(&in_v);
    let mut rel = wr.mv(&in_q);

    let (kdyn, vdyn) = if global {
        let kp = cache.dense(r, &nm("attn_k_conv_proj.weight"), s.shortconv_kernel as usize * n_kv)?;
        let vp = cache.dense(r, &nm("attn_v_conv_proj.weight"), s.shortconv_kernel as usize * n_kv)?;
        (Some(kp.mv(&in_k)), Some(vp.mv(&in_v)))
    } else {
        (None, None)
    };

    let mut k = convolve_step(
        r,
        &k0,
        &nm("attn_k_conv.weight"),
        kdyn.as_deref(),
        dkv,
        &mut st.k_hist,
        cache,
    )?;
    let mut v = convolve_step(
        r,
        &v0,
        &nm("attn_v_conv.weight"),
        vdyn.as_deref(),
        dkv,
        &mut st.v_hist,
        cache,
    )?;

    // ---- clip / normalise
    let q_clip = cache.flat(r, &nm("attn_q_clip.weight"))?;
    for h in 0..n_head {
        let row = &mut q[h * hd..(h + 1) * hd];
        for c in 0..hd {
            row[c] *= q_clip[h * hd + c];
        }
        clip_row(row, s.qk_clip_threshold);
    }
    for h in 0..n_kv {
        clip_row(&mut k[h * hd..(h + 1) * hd], s.qk_clip_threshold);
        rms_norm_plain(&mut v[h * hd..(h + 1) * hd], eps);
    }
    let rel_clip = cache.flat(r, &nm("attn_rel_clip.weight"))?;
    for h in 0..n_head {
        let row = &mut rel[h * n_rel..(h + 1) * n_rel];
        for c in 0..n_rel {
            row[c] *= rel_clip[h * n_rel + c];
        }
        clip_row(row, s.rel_clip_threshold);
    }
    if global {
        let tau = 1.0
            + s.log_scaling_alpha
                * (((pos as f32 + 1.0) / s.log_scaling_n_floor as f32).max(1.0)).ln();
        for x in q.iter_mut() {
            *x *= tau;
        }
        for x in rel.iter_mut() {
            *x *= tau;
        }
    }
    if trace_enabled() && trace_layers().contains(&il) {
        trace(&format!("Qcur-{il}"), &q);
        trace(&format!("Kcur-{il}"), &k);
        trace(&format!("Vcur-{il}"), &v);
        trace(&format!("Rcur-{il}"), &rel);
    }

    // ---- attention: the current K/V join the cache, then the query reads it
    st.k.push(k);
    st.v.push(v);
    debug_assert_eq!(st.k.len(), pos + 1);

    let w_sink = cache.dense(r, &nm("attn_sink_proj.weight"), n_head)?;
    let rel_bias = cache.flat(r, &nm("attn_rel_bias.weight"))?;
    if rel_bias.len() != extent * n_rel {
        bail!(
            "inkling2 session: attn_rel_bias has {} elems, expected {extent}*{n_rel}",
            rel_bias.len()
        );
    }
    let sinks = w_sink.mv(&in_q);
    let swa = s.sliding_window_pattern[il];
    let kmin = if swa { pos.saturating_sub(window - 1) } else { 0 };
    let mut attn = vec![0.0f32; dq];
    for h in 0..n_head {
        let kvh = h / head_group;
        let qv = &q[h * hd..(h + 1) * hd];
        let mut sc = Vec::with_capacity(pos - kmin + 2);
        for kk in kmin..=pos {
            let age = pos - kk;
            let mut b = 0.0f32;
            if age < extent {
                b = dot(
                    &rel_bias[age * n_rel..(age + 1) * n_rel],
                    &rel[h * n_rel..(h + 1) * n_rel],
                );
            }
            let raw = dot(qv, &st.k[kk][kvh * hd..(kvh + 1) * hd]);
            sc.push(raw * inv_sqrt_hd + b);
        }
        sc.push(sinks[h]);
        softmax(&mut sc);
        sc.pop();
        for (i, kk) in (kmin..=pos).enumerate() {
            let p = sc[i];
            if p == 0.0 {
                continue;
            }
            for c in 0..hd {
                attn[h * hd + c] += p * st.v[kk][kvh * hd + c];
            }
        }
    }

    // ---- output gate, projection, convolution
    let w_gate = cache.dense(r, &nm("attn_gate.weight"), dq)?;
    let gate = w_gate.mv(&in_q);
    for i in 0..dq {
        attn[i] *= InklingRef::sigmoid(gate[i]);
    }
    let wo = cache.dense(r, &nm("attn_output.weight"), d)?;
    let wo_out = wo.mv(&attn);
    cur = convolve_step(
        r,
        &wo_out,
        &nm("attn_post_conv.weight"),
        None,
        d,
        &mut st.a_hist,
        cache,
    )?;
    if trace_enabled() && trace_layers().contains(&il) {
        trace(&format!("attn_out-{il}"), &cur);
    }

    // ---- block residual rule
    if il % block_size == 0 {
        blocks.push(inp_sa);
    } else {
        for i in 0..d {
            cur[i] += inp_sa[i];
        }
    }
    if trace_enabled() && trace_layers().contains(&il) {
        trace(&format!("ffn_inp-{il}"), &cur);
    }

    let ffn_inp = cur.clone();

    // ---- MoE
    let fq = cache.flat(r, &nm("ffn_res_query.weight"))?;
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
    states.extend(blocks.iter().cloned());
    states.push(cur.clone());
    let mut mixed = r.mix_states(&states, &fq, 1)[0].clone();
    let ffn_norm = cache.flat(r, &nm("ffn_norm.weight"))?;
    rms_norm_w(&mut mixed, &ffn_norm, eps);
    let router = cache.dense(r, &nm("ffn_gate_inp.weight"), s.n_expert as usize)?;
    let bias = cache.flat(r, &nm("exp_probs_b.bias"))?;
    let (moe_out, sel) = r.moe_sel_with(il, &mixed, &router, &bias, Some(experts))?;
    expert_trace.push((pos, il, sel));
    let conv = convolve_step(
        r,
        &moe_out,
        &nm("ffn_post_conv.weight"),
        None,
        d,
        &mut st.f_hist,
        cache,
    )?;
    for i in 0..d {
        cur[i] = ffn_inp[i] + conv[i];
    }
    if trace_enabled() && trace_layers().contains(&il) {
        trace(&format!("l_out-{il}"), &cur);
    }
    Ok(cur)
}

/// Named checkpoints for a differential debug against the reference
/// implementation. `INKLING2_TRACE=1` enables them, `INKLING2_TRACE_LAYERS`
/// selects the layers (comma separated, default `0`).
fn trace_enabled() -> bool {
    std::env::var("INKLING2_TRACE").map(|v| v != "0").unwrap_or(false)
}

fn trace_layers() -> Vec<usize> {
    std::env::var("INKLING2_TRACE_LAYERS")
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        .unwrap_or_else(|_| vec![0])
}

fn trace(name: &str, v: &[f32]) {
    if !trace_enabled() {
        return;
    }
    if let Ok(path) = std::env::var("INKLING2_TRACE_DUMP") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let _ = write!(f, "trace {name} n={}", v.len());
            for x in v {
                let _ = write!(f, " {x:e}");
            }
            let _ = writeln!(f);
        }
    }
    let n = v.len();
    if n == 0 {
        println!("trace {name} n=0");
        return;
    }
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut ss = 0.0f64;
    for x in v {
        mn = mn.min(*x);
        mx = mx.max(*x);
        sum += *x as f64;
        ss += (*x as f64) * (*x as f64);
    }
    let head: Vec<String> = v.iter().take(8).map(|x| format!("{x:.4}")).collect();
    println!(
        "trace {name} n={n} first=[{}] mean={:.6} min={:.6} max={:.6} l2={:.6}",
        head.join(","),
        sum / n as f64,
        mn,
        mx,
        ss.sqrt()
    );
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

pub fn rms_norm_plain(x: &mut [f32], eps: f32) {
    let mut ss = 0.0f64;
    for v in x.iter() {
        ss += (*v as f64) * (*v as f64);
    }
    let inv = 1.0f32 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub fn rms_norm_w(x: &mut [f32], w: &[f32], eps: f32) {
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
pub fn clip_row(row: &mut [f32], threshold: f32) {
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
