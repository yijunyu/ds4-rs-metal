//! The fused `ds41_hc_mix` + weighted sum + norm must produce the same bits as
//! the four stages run separately.
//!
//! Four command buffers become one, twice a layer -- 240 of the token's 1451 --
//! and the only thing it changes is that `flat` (20480 floats), `mix` (24) and
//! `x` (5120) stay on the device. It has to be BIT equality: two BF16 rounds sit
//! inside the chain, and a tolerance would hide a dropped one.
//!
//! The chain's two halves are independent -- the split this computes is NOT
//! what the weighted sum is weighted by -- so the test checks both outputs, not
//! just the one the next stage reads.
//!
//! Runs without the model file: the inputs are the reference's own checked-in
//! layer-1 residual and layer-2 gates, and the `hc_*_fn` weight is synthetic,
//! which is sound here because equality of two code paths does not depend on
//! the weight being the model's.

#![cfg(target_os = "macos")]

use ds4_metal::v41_bridge::{PlainWeight, V41Bridge};

const D: u32 = 5120;
const HC: u32 = 4;
const HC_VALUES: usize = (D * HC) as usize;
const MIX_HC: usize = 24;
const SINKHORN_ITERS: u32 = 8;
const HC_EPS: f32 = 1.0e-6;
const EPS: f32 = 1e-20;

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn residual() -> Vec<f32> {
    floats(include_bytes!("v41_ref/index/pos0_layer1_residual.f32"))
}

fn gates() -> Vec<f32> {
    floats(include_bytes!("v41_ref/index/pos0_layer2_pre.f32"))
}

/// A 20480x24 F32 `hc_attn_fn`, which is the shape and type every export we
/// have carries. Deterministic and not separable, so a transposed or collapsed
/// read cannot agree by accident.
fn mix_weight() -> Vec<u8> {
    let mut v = Vec::with_capacity(HC_VALUES * MIX_HC * 4);
    let mut h: u32 = 0x9e37_79b9;
    for _ in 0..HC_VALUES * MIX_HC {
        h = h.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let f = ((h >> 8) as f32 / 16_777_216.0 - 0.5) * 0.01;
        v.extend_from_slice(&f.to_le_bytes());
    }
    v
}

fn scale() -> Vec<f32> {
    vec![1.0, 1.0, 0.75]
}

fn base() -> Vec<f32> {
    (0..MIX_HC).map(|i| ((i % 5) as f32 - 2.0) * 0.1).collect()
}

fn norm_weight() -> Vec<f32> {
    (0..D).map(|i| 0.5 + ((i % 97) as f32) / 96.0).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[allow(clippy::too_many_arguments)]
fn run(
    bridge: &V41Bridge,
    fused: bool,
    w: &[u8],
    g: &[f32],
    split: bool,
) -> (Vec<f32>, Vec<f32>) {
    if fused {
        std::env::remove_var("DS4_V41_FUSED_HC_MIX");
    } else {
        std::env::set_var("DS4_V41_FUSED_HC_MIX", "0");
    }
    bridge
        .hc_mix_then_norm(
            &residual(),
            w,
            PlainWeight::F32,
            &scale(),
            &base(),
            g,
            &norm_weight(),
            D,
            HC,
            SINKHORN_ITERS,
            HC_EPS,
            EPS,
            split,
        )
        .expect("the fused hc mix + norm ran")
}

#[test]
fn the_fusion_is_bit_identical_to_the_four_stages() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    let w = mix_weight();
    let g = gates();

    // The attention side: a bare n_hc gate vector.
    let (s_sep, n_sep) = run(&bridge, false, &w, &g, false);
    let (s_fus, n_fus) = run(&bridge, true, &w, &g, false);
    assert_eq!(s_fus.len(), MIX_HC);
    assert_eq!(n_fus.len(), D as usize);
    assert_eq!(bits(&s_fus), bits(&s_sep), "the fused SPLIT differs from the four stages");
    assert_eq!(bits(&n_fus), bits(&n_sep), "the fused NORM differs from the four stages");
    println!("attention side: split {MIX_HC} + norm {D} floats bit-identical");
    println!("  split = {:?}", &s_fus[..8]);

    // The FFN side: a 24-wide split row as the gates. Same chain, different
    // weight row stride, and the split output must be unaffected by it.
    let mut row = vec![-7.0f32; MIX_HC];
    row[..HC as usize].copy_from_slice(&g);
    let (s_sep2, n_sep2) = run(&bridge, false, &w, &row, true);
    let (s_fus2, n_fus2) = run(&bridge, true, &w, &row, true);
    assert_eq!(bits(&s_fus2), bits(&s_sep2), "the fused FFN-side SPLIT differs");
    assert_eq!(bits(&n_fus2), bits(&n_sep2), "the fused FFN-side NORM differs");
    assert_eq!(bits(&s_fus2), bits(&s_fus), "the split must not depend on the gates");
    assert_eq!(
        bits(&n_fus2),
        bits(&n_fus),
        "at one token the gate row stride is never applied"
    );
    println!("FFN side: bit-identical, and the split is gate-independent");

    // Anti-vacuity, one per half, because a check that cannot fail on EITHER
    // output would pass while half the chain was dead.
    let mut w2 = mix_weight();
    w2[4 * 777..4 * 777 + 4].copy_from_slice(&0.5f32.to_le_bytes());
    let (s_moved, n_moved) = run(&bridge, true, &w2, &g, false);
    assert_ne!(bits(&s_moved), bits(&s_fus), "perturbing hc_attn_fn left the split alone");
    assert_eq!(
        bits(&n_moved),
        bits(&n_fus),
        "hc_attn_fn must not reach the norm: the two halves are independent"
    );
    println!("control: one hc_attn_fn weight moved the split and NOT the norm");

    let mut nw = norm_weight();
    nw[300] *= 1.5;
    std::env::remove_var("DS4_V41_FUSED_HC_MIX");
    let (s3, n3) = bridge
        .hc_mix_then_norm(
            &residual(), &w, PlainWeight::F32, &scale(), &base(), &g, &nw,
            D, HC, SINKHORN_ITERS, HC_EPS, EPS, false,
        )
        .unwrap();
    assert_eq!(bits(&s3), bits(&s_fus), "attn_norm must not reach the split");
    assert_ne!(bits(&n3), bits(&n_fus), "perturbing attn_norm left the norm alone");
    println!("control: one attn_norm weight moved the norm and NOT the split");
}

#[test]
fn a_non_f32_mix_weight_falls_back_rather_than_guessing() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    std::env::remove_var("DS4_V41_FUSED_HC_MIX");
    // Q8_0 has no encode arm here. The policy admits F16/F32/Q8_0 for
    // `hc_*_fn`, so this must take the four-stage path, not emit nonsense.
    // 20480 x 24 at 34 bytes per 32 values.
    let q8 = vec![0u8; HC_VALUES / 32 * 34 * MIX_HC];
    let got = bridge.hc_mix_then_norm(
        &residual(), &q8, PlainWeight::Q8_0, &scale(), &base(), &gates(),
        &norm_weight(), D, HC, SINKHORN_ITERS, HC_EPS, EPS, false,
    );
    // All-zero weights give a zero mix, which is a legal input to the sinkhorn;
    // what matters is that it ran the fallback rather than reading F32 bytes
    // out of a Q8_0 buffer a quarter the size, which would have faulted.
    let (split, norm) = got.expect("the Q8_0 fallback ran");
    assert_eq!(split.len(), MIX_HC);
    assert_eq!(norm.len(), D as usize);
    assert!(split.iter().all(|v| v.is_finite()), "the fallback split is finite");
    assert!(norm.iter().all(|v| v.is_finite()), "the fallback norm is finite");
    println!("Q8_0 took the four-stage fallback: split {} norm {}", split.len(), norm.len());
}

#[test]
fn a_mismatched_weight_size_is_refused() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    std::env::remove_var("DS4_V41_FUSED_HC_MIX");
    let short = vec![0u8; 1024];
    let e = bridge
        .hc_mix_then_norm(
            &residual(), &short, PlainWeight::F32, &scale(), &base(), &gates(),
            &norm_weight(), D, HC, SINKHORN_ITERS, HC_EPS, EPS, false,
        )
        .expect_err("1024 bytes is not 20480 x 24 x 4");
    println!("refused: {e}");
}
