//! DSpark Phase 2 (Metal): run the FULL draft-block forward on the GPU and gate it
//! against the `ds4_engine::dspark` CPU oracle.
//!
//! Phase 1 (`dspark_h_ctx_metal_smoke`) validated only H_ctx (one matvec + rms_norm).
//! Phase 2 drives the WHOLE `draft_forward_with` — MLA attention, the 256-expert MoE
//! body, Hyper-Connections, and the head — once on `&CpuDispatcher` (oracle) and once
//! on `&MetalDispatcher` (matvecs + rms_norms on Metal), on byte-identical synthetic
//! weights + anchor, and asserts the two agree (per the design notes
//! "the draft block runs on the GPU and matches the CPU oracle").
//!
//! Only `matvec_f32` + `rms_norm` are dispatched to Metal; every other op (softmax,
//! silu/sigmoid, the HC sinkhorn/row-softmax, rope, attn_sink, dot products, top-k,
//! greedy-Markov sampling) runs on the CPU in both passes — so the only source of
//! drift is f32 simdgroup accumulation order in the GPU matvec/rmsnorm, which scales
//! ~linearly with reduction width. Dims are kept TINY (fast, memory-safe — NO real
//! GGUF here). This is f32 matvec, not yet the quantized kernels (a later phase).

#![cfg(target_os = "macos")]

use ds4_engine::dispatch::CpuDispatcher;
use ds4_engine::dspark::{
    self, DraftAuxF32, DraftDims, DraftLayerF32, DraftModelF32, DraftWeight, ExpertF32, ExpertSrc,
};
use ds4_metal::MetalDispatcher;

// ── tiny synthetic dims (like dspark::tests::tiny_dims, but every dispatched matvec
// `d_out` is EVEN: Metal `matvec_f32` requires d_out % NR0(=2) == 0). The dispatched
// d_outs are d, head_dim, q_lora_rank, n_heads*head_dim, n_experts, inter, vocab — all
// chosen even here. (rope_head_dim must be even for the rope pair split.) ──
fn tiny_dims() -> DraftDims {
    DraftDims {
        d: 8,
        n_heads: 2,
        head_dim: 4,
        rope_head_dim: 2,
        q_lora_rank: 4,
        o_lora_rank: 4,
        o_groups: 1,
        n_experts: 4,
        n_activated: 2,
        route_scale: 1.0,
        inter: 4,
        hc_mult: 2,
        gamma: 3,
        noise_token: 4,
        vocab: 6,
        markov_rank: 2,
        rope_theta: 10000.0,
        rms_eps: 1e-6,
        hc_eps: 1e-6,
        hc_sinkhorn_iters: 4,
    }
}

/// Deterministic bounded filler (same PRNG/scaling as dspark::tests::rnd, so the
/// synthetic model is non-degenerate but small-magnitude → finite activations).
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
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn draft_block_metal_matches_cpu_oracle() {
    let dims = tiny_dims();
    let owned = OwnedModel::new(&dims, 3);
    let main_hidden = rnd(3 * dims.d, 55);
    let anchor = 2u32;
    let start_pos = 6usize;

    // The synthetic / fully-dequantized expert provider: borrow the resident expert
    // (identical for both passes — only the dispatcher differs). Pattern mirrors
    // `dspark::draft_forward`: the same `&view` is both the weights arg and the
    // closure's source (two immutable borrows).
    let cpu_view = owned.view();
    let (ids_cpu, logits_cpu, conf_cpu) = dspark::draft_forward_with(
        &CpuDispatcher,
        &cpu_view,
        &main_hidden,
        anchor,
        start_pos,
        &dims,
        |li, e| ExpertSrc::Borrowed(cpu_view.layers[li].experts[e]),
    );

    let metal = MetalDispatcher::new().expect("MetalDispatcher::new");
    let metal_view = owned.view();
    let (ids_metal, logits_metal, conf_metal) = dspark::draft_forward_with(
        &metal,
        &metal_view,
        &main_hidden,
        anchor,
        start_pos,
        &dims,
        |li, e| ExpertSrc::Borrowed(metal_view.layers[li].experts[e]),
    );

    // draft_forward_with returns (output_ids, base_logits, confidence). We compare
    // base_logits (γ×V, the head output) and confidence (γ). The block's per-step
    // `hidden` (γ×d) is internal, but confidence = σ(conf_w·[hidden ; w1[prev]]) is a
    // CPU dot product over it — so any hidden drift surfaces in confidence, making it
    // a faithful proxy for the γ×d hidden gate.
    assert_eq!(logits_cpu.len(), dims.gamma * dims.vocab);
    assert_eq!(conf_cpu.len(), dims.gamma); // confidence: γ probs in (0,1)

    let logit_err = max_abs_diff(&logits_cpu, &logits_metal);
    let conf_err = max_abs_diff(&conf_cpu, &conf_metal);

    eprintln!(
        "[dspark_block_metal] gamma={} V={} d={}  base_logits max|d|={:.3e}  confidence max|d|={:.3e}  ids_cpu={:?} ids_metal={:?}",
        dims.gamma, dims.vocab, dims.d, logit_err, conf_err, ids_cpu, ids_metal
    );

    // Logits and the derived confidence agree within the f32 simdgroup-accumulation
    // tolerance; the greedy-Markov argmax ids must AGREE exactly. The synthetic
    // weights produce well-separated per-step argmaxes (gap ≫ the ~1e-3 GPU drift),
    // so no near-tie flip — the deterministic seed is chosen to keep that margin.
    assert!(logit_err < 1e-3, "base_logits drift {logit_err:e} ≥ 1e-3");
    assert!(conf_err < 1e-3, "confidence drift {conf_err:e} ≥ 1e-3");
    assert_eq!(
        ids_cpu, ids_metal,
        "greedy draft ids diverged (CPU vs Metal)"
    );
}
