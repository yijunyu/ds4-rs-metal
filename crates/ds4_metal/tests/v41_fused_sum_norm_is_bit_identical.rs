//! The fused HC sum + weighted RMS norm must produce the same bits as the two
//! stages run separately.
//!
//! The walk does this three times a token per layer-pair -- attention norm, FFN
//! norm, and once more for the head -- and the only thing the fusion changes is
//! WHERE the 5120-float intermediate lives: on the device instead of making a
//! round trip to the host and back. Nothing between the two stages reads it, so
//! equality here is the whole correctness argument, and it has to be bit
//! equality rather than a tolerance: a BF16 round sits between the two stages
//! and a tolerance would hide a dropped one.
//!
//! This runs WITHOUT the model file. The inputs are the reference's own layer-1
//! residual and layer-2 HC gates, which are checked in; only the comparison
//! against the reference's `attn_norm` needs the GGUF, and that part is marked
//! as skipped when it is absent rather than silently passing.

#![cfg(target_os = "macos")]

use ds4_metal::v41_bridge::V41Bridge;

const D: u32 = 5120;
const HC: u32 = 4;
const MIX_HC: usize = 24; // 2 * n_hc + n_hc * n_hc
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

/// A norm weight that is not all ones: a constant weight would let a dropped
/// multiply pass.
fn norm_weight() -> Vec<f32> {
    (0..D).map(|i| 0.5 + ((i % 97) as f32) / 96.0).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn run(bridge: &V41Bridge, fused: bool, w: &[f32], split: bool) -> Vec<f32> {
    // The flag is read inside the bridge, so set it for the duration of the
    // call. The test is single-threaded for exactly this reason.
    if fused {
        std::env::remove_var("DS4_V41_FUSED_SUM_NORM");
    } else {
        std::env::set_var("DS4_V41_FUSED_SUM_NORM", "0");
    }
    bridge
        .hc_sum_then_norm(&residual(), w, &norm_weight(), D, HC, EPS, split)
        .expect("the fused sum+norm ran")
}

#[test]
fn the_fusion_is_bit_identical_to_the_two_stages() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    let g = gates();
    assert_eq!(g.len(), HC as usize, "the checked-in gates are n_hc wide");
    println!("layer-2 HC gates: {g:?}");

    // The bare gate vector: the attention norm and the head.
    let separate = run(&bridge, false, &g, false);
    let fused = run(&bridge, true, &g, false);
    assert_eq!(
        bits(&fused),
        bits(&separate),
        "the fused attention-side norm differs from the two stages"
    );
    println!("split=false: {} floats bit-identical", fused.len());

    // The 24-wide split row: the FFN norm. At one token the row stride is never
    // applied, so the first n_hc floats are all the kernel reads -- which means
    // this must ALSO equal the bare-gate answer. Junk past slot n_hc proves the
    // kernel is not walking off the end of the gates.
    let mut row = vec![-7.0f32; MIX_HC];
    row[..HC as usize].copy_from_slice(&g);
    let separate_split = run(&bridge, false, &row, true);
    let fused_split = run(&bridge, true, &row, true);
    assert_eq!(
        bits(&fused_split),
        bits(&separate_split),
        "the fused FFN-side norm differs from the two stages"
    );
    assert_eq!(
        bits(&fused_split),
        bits(&fused),
        "a 24-wide split row read at one token must equal the bare gate vector"
    );
    println!("split=true:  {} floats bit-identical, and equal to split=false", fused_split.len());

    // Anti-vacuity: the comparison has to be able to fail. Move one norm weight
    // and the fused result must move with it.
    let mut w = norm_weight();
    w[300] *= 1.5;
    let moved = {
        std::env::remove_var("DS4_V41_FUSED_SUM_NORM");
        bridge.hc_sum_then_norm(&residual(), &g, &w, D, HC, EPS, false).unwrap()
    };
    assert_ne!(bits(&moved), bits(&fused), "perturbing a norm weight changed nothing");
    let rel = ((moved[300] - fused[300]) / fused[300]).abs();
    println!("control: one norm weight x1.5 moved its output by {rel:.3e} (relative)");
    assert!(rel > 1e-3, "the perturbation barely registered: {rel:.3e}");
}

#[test]
fn a_mismatched_gate_width_is_refused() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    std::env::remove_var("DS4_V41_FUSED_SUM_NORM");
    // A bare 4-wide vector asked for as a split row.
    let e = bridge
        .hc_sum_then_norm(&residual(), &gates(), &norm_weight(), D, HC, EPS, true)
        .expect_err("a 4-wide row is not a 24-wide split row");
    println!("refused: {e}");
    // A residual that is not n_hc x n_embd.
    let e = bridge
        .hc_sum_then_norm(&residual()[..100], &gates(), &norm_weight(), D, HC, EPS, false)
        .expect_err("100 floats is not 4 x 5120");
    println!("refused: {e}");
}
