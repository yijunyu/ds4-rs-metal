//! DSpark quantized-block gate (Metal): run the FULL draft block on `MetalDispatcher`
//! with all-`F32` weights vs the SAME weights as `Q8` (`block_q8_0`), and assert the q8
//! block output matches the f32 block within the q8 quantization granularity.
//!
//! This is the GPU counterpart of `ds4_engine::dspark::tests::
//! q8_block_matches_f32_within_quant_tolerance` (CPU). The q8 matvecs dispatch through the
//! NATIVE Metal `matvec_q8` kernel (1 B/weight, no f32 weight materialized) — already
//! proven == the CPU q8 reference by `dspark_q8_matvec_smoke`; here we prove the whole
//! quantized drafter block stays close to the f32 block. Dims are q8-compatible (every
//! matvec `d_out % 2 == 0`, `d_in % 32 == 0`) and TINY (fast, memory-safe, no real GGUF).

#![cfg(target_os = "macos")]

use ds4_engine::dspark::{
    self, DraftAuxF32, DraftDims, DraftLayerF32, DraftModelF32, DraftWeight, ExpertF32, ExpertSrc,
};
use ds4_metal::MetalDispatcher;

/// q8-compatible tiny dims: every matvec `[d_out, d_in]` has `d_out % 2 == 0` AND
/// `d_in % 32 == 0`, so all operands can be quantized to `block_q8_0`.
fn q8_dims() -> DraftDims {
    DraftDims {
        d: 64,
        n_heads: 2,
        head_dim: 32,
        rope_head_dim: 32,
        q_lora_rank: 32,
        o_lora_rank: 32,
        o_groups: 2,
        n_experts: 4,
        n_activated: 2,
        route_scale: 1.0,
        inter: 64,
        hc_mult: 2,
        gamma: 3,
        noise_token: 5,
        vocab: 64,
        markov_rank: 32,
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

fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 0x1f {
        return sign | 0x7c00;
    }
    let mut h = sign | ((exp as u16) << 10) | ((mant >> 13) as u16);
    if (mant & 0x1000) != 0 {
        h += 1;
    }
    h
}

/// GGUF `block_q8_0` bytes for a row-major weight whose row length is a multiple of 32.
fn q8_quant(w: &[f32]) -> Vec<u8> {
    assert_eq!(w.len() % 32, 0);
    let mut out = Vec::with_capacity(w.len() / 32 * 34);
    for blk in w.chunks_exact(32) {
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let db = f32_to_f16_bits(d);
        out.push((db & 0xff) as u8);
        out.push((db >> 8) as u8);
        for &v in blk {
            out.push((v * id).round().clamp(-128.0, 127.0) as i8 as u8);
        }
    }
    out
}

// ── f32 owned model (same construction as dspark_block_metal_smoke) ──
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
            layers: (0..3)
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
}

// ── q8 mirror: matvec operands as block_q8_0 bytes, norms cloned f32 ──
struct Q8Expert {
    w1: Vec<u8>,
    w2: Vec<u8>,
    w3: Vec<u8>,
}
impl Q8Expert {
    fn from(e: &OwnedExpert) -> Self {
        Self {
            w1: q8_quant(&e.w1),
            w2: q8_quant(&e.w2),
            w3: q8_quant(&e.w3),
        }
    }
    fn view(&self) -> ExpertF32<'_> {
        ExpertF32 {
            w1: DraftWeight::Q8(&self.w1),
            w2: DraftWeight::Q8(&self.w2),
            w3: DraftWeight::Q8(&self.w3),
        }
    }
}
struct Q8Layer {
    wq_a: Vec<u8>,
    wq_b: Vec<u8>,
    wkv: Vec<u8>,
    wo_a: Vec<u8>,
    wo_b: Vec<u8>,
    gate_w: Vec<u8>,
    q_norm: Vec<f32>,
    kv_norm: Vec<f32>,
    attn_sink: Vec<f32>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate_b: Vec<f32>,
    experts: Vec<Q8Expert>,
    shared: Q8Expert,
    hc_attn_fn: Vec<f32>,
    hc_attn_scale: Vec<f32>,
    hc_attn_base: Vec<f32>,
    hc_ffn_fn: Vec<f32>,
    hc_ffn_scale: Vec<f32>,
    hc_ffn_base: Vec<f32>,
}
impl Q8Layer {
    fn from(l: &OwnedLayer) -> Self {
        Self {
            wq_a: q8_quant(&l.wq_a),
            wq_b: q8_quant(&l.wq_b),
            wkv: q8_quant(&l.wkv),
            wo_a: q8_quant(&l.wo_a),
            wo_b: q8_quant(&l.wo_b),
            gate_w: q8_quant(&l.gate_w),
            q_norm: l.q_norm.clone(),
            kv_norm: l.kv_norm.clone(),
            attn_sink: l.attn_sink.clone(),
            attn_norm: l.attn_norm.clone(),
            ffn_norm: l.ffn_norm.clone(),
            gate_b: l.gate_b.clone(),
            experts: l.experts.iter().map(Q8Expert::from).collect(),
            shared: Q8Expert::from(&l.shared),
            hc_attn_fn: l.hc_attn_fn.clone(),
            hc_attn_scale: l.hc_attn_scale.clone(),
            hc_attn_base: l.hc_attn_base.clone(),
            hc_ffn_fn: l.hc_ffn_fn.clone(),
            hc_ffn_scale: l.hc_ffn_scale.clone(),
            hc_ffn_base: l.hc_ffn_base.clone(),
        }
    }
    fn view(&self) -> DraftLayerF32<'_> {
        DraftLayerF32 {
            wq_a: DraftWeight::Q8(&self.wq_a),
            wq_b: DraftWeight::Q8(&self.wq_b),
            wkv: DraftWeight::Q8(&self.wkv),
            wo_a: DraftWeight::Q8(&self.wo_a),
            wo_b: DraftWeight::Q8(&self.wo_b),
            q_norm: &self.q_norm,
            kv_norm: &self.kv_norm,
            attn_sink: &self.attn_sink,
            attn_norm: &self.attn_norm,
            ffn_norm: &self.ffn_norm,
            gate_w: DraftWeight::Q8(&self.gate_w),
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
struct Q8Aux {
    main_proj: Vec<u8>,
    markov_w2: Vec<u8>,
    head: Vec<u8>,
    main_norm: Vec<f32>,
    embed: Vec<f32>,
    norm: Vec<f32>,
    hc_head_fn: Vec<f32>,
    hc_head_scale: Vec<f32>,
    hc_head_base: Vec<f32>,
    markov_w1: Vec<f32>,
    confidence_proj: Vec<f32>,
}
impl Q8Aux {
    fn from(a: &OwnedAux) -> Self {
        Self {
            main_proj: q8_quant(&a.main_proj),
            markov_w2: q8_quant(&a.markov_w2),
            head: q8_quant(&a.head),
            main_norm: a.main_norm.clone(),
            embed: a.embed.clone(),
            norm: a.norm.clone(),
            hc_head_fn: a.hc_head_fn.clone(),
            hc_head_scale: a.hc_head_scale.clone(),
            hc_head_base: a.hc_head_base.clone(),
            markov_w1: a.markov_w1.clone(),
            confidence_proj: a.confidence_proj.clone(),
        }
    }
    fn view(&self) -> DraftAuxF32<'_> {
        DraftAuxF32 {
            main_proj: DraftWeight::Q8(&self.main_proj),
            main_norm: &self.main_norm,
            embed: &self.embed,
            head: DraftWeight::Q8(&self.head),
            norm: &self.norm,
            hc_head_fn: &self.hc_head_fn,
            hc_head_scale: &self.hc_head_scale,
            hc_head_base: &self.hc_head_base,
            markov_w1: &self.markov_w1,
            markov_w2: DraftWeight::Q8(&self.markov_w2),
            confidence_proj: &self.confidence_proj,
        }
    }
}
struct Q8Model {
    layers: Vec<Q8Layer>,
    aux: Q8Aux,
}
impl Q8Model {
    fn from(m: &OwnedModel) -> Self {
        Self {
            layers: m.layers.iter().map(Q8Layer::from).collect(),
            aux: Q8Aux::from(&m.aux),
        }
    }
    fn view(&self) -> DraftModelF32<'_> {
        DraftModelF32 {
            layers: self.layers.iter().map(|l| l.view()).collect(),
            aux: self.aux.view(),
        }
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn q8_block_metal_matches_f32_within_quant_tolerance() {
    let dims = q8_dims();
    let owned = OwnedModel::new(&dims, 3);
    let q8 = Q8Model::from(&owned);
    let main_hidden = rnd(3 * dims.d, 55);
    let anchor = 2u32;
    let start_pos = 6usize;

    let metal = MetalDispatcher::new().expect("MetalDispatcher::new");

    // f32 block on Metal (matvec_f32 kernels).
    let f32_view = owned.view();
    let (ids_f32, logits_f32, conf_f32) = dspark::draft_forward_with(
        &metal,
        &f32_view,
        &main_hidden,
        anchor,
        start_pos,
        &dims,
        |li, e| ExpertSrc::Borrowed(f32_view.layers[li].experts[e]),
    );

    // q8 block on Metal (NATIVE matvec_q8 kernels, 1 B/weight).
    let q8_view = q8.view();
    let (ids_q8, logits_q8, conf_q8) = dspark::draft_forward_with(
        &metal,
        &q8_view,
        &main_hidden,
        anchor,
        start_pos,
        &dims,
        |li, e| ExpertSrc::Borrowed(q8_view.layers[li].experts[e]),
    );

    let max_logit = logits_f32.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let logit_err = max_abs_diff(&logits_f32, &logits_q8);
    let conf_err = max_abs_diff(&conf_f32, &conf_q8);
    let id_agree = ids_f32.iter().zip(&ids_q8).filter(|(a, b)| a == b).count();
    eprintln!(
        "[q8_block_metal] max|logit|={max_logit:.3e} logit max|Δ|={logit_err:.3e} \
         conf max|Δ|={conf_err:.3e} ids_f32={ids_f32:?} ids_q8={ids_q8:?} ({id_agree}/{} agree)",
        ids_f32.len()
    );

    assert!(logits_q8.iter().all(|v| v.is_finite()));
    assert!(conf_q8
        .iter()
        .all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)));
    let rel = logit_err / max_logit.max(1e-6);
    assert!(
        rel < 0.05,
        "q8 (Metal) logit drift {logit_err:.3e} ({rel:.2}× of |logit|) too large"
    );
    assert!(
        conf_err < 5e-2,
        "q8 (Metal) confidence drift {conf_err:.3e} too large"
    );
    assert_eq!(
        ids_f32, ids_q8,
        "q8 (Metal) greedy ids diverged (logits were close)"
    );
}
