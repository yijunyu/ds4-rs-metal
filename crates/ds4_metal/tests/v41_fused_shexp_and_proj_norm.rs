//! The shared expert's four stages, and a projection with the norm after it,
//! must produce the same bits fused as they do separately.
//!
//! Between them these remove 120 + ~90 command buffers a token. The shared
//! expert is the interesting one: gate and up both read `ffn_norm` and neither
//! reads the other, so they encode side by side with no barrier, and a test
//! that only checked the final output could pass while one of them was wired to
//! the wrong buffer. So the controls perturb gate and up SEPARATELY and require
//! each to move the answer.
//!
//! Bit equality rather than a tolerance, because a BF16 round sits after every
//! stage and a tolerance would hide a dropped one.
//!
//! Runs without the model file: equality of two code paths does not depend on
//! the weights being the model's, and the shapes used are V4.1's real ones
//! (n_embd 5120, n_ff_exp 2304, n_lora_q 1280).

#![cfg(target_os = "macos")]

use ds4_metal::v41_bridge::{PlainWeight, V41Bridge};

const D: u32 = 5120;
const FF: u32 = 2304;
const N_LORA_Q: u32 = 1280;
const CLAMP: f32 = 7.0;
const EPS: f32 = 1e-20;

fn f32_weight(rows: u32, cols: u32, seed: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(rows as usize * cols as usize * 4);
    let mut h = seed | 1;
    for _ in 0..rows as usize * cols as usize {
        h = h.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let f = ((h >> 8) as f32 / 16_777_216.0 - 0.5) * 0.05;
        v.extend_from_slice(&f.to_le_bytes());
    }
    v
}

fn activation(n: u32, seed: u32) -> Vec<f32> {
    let mut h = seed | 1;
    (0..n)
        .map(|_| {
            h = h.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (h >> 8) as f32 / 16_777_216.0 - 0.5
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[test]
fn the_shared_expert_fusion_is_bit_identical() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    let (gw, uw, dw) = (f32_weight(D, FF, 11), f32_weight(D, FF, 22), f32_weight(FF, D, 33));
    let x = activation(D, 44);
    let p = PlainWeight::F32;

    let run = |fused: bool, g: &[u8], u: &[u8]| {
        if fused {
            std::env::remove_var("DS4_V41_FUSED_SHEXP");
        } else {
            std::env::set_var("DS4_V41_FUSED_SHEXP", "0");
        }
        bridge.shared_expert(g, p, u, p, &dw, p, &x, D, FF, CLAMP).expect("the shared expert ran")
    };

    let sep = run(false, &gw, &uw);
    let fus = run(true, &gw, &uw);
    assert_eq!(fus.len(), D as usize);
    assert_eq!(bits(&fus), bits(&sep), "the fused shared expert differs from the four stages");
    assert!(fus.iter().any(|v| *v != 0.0), "the fused output is all zeros");
    println!("shared expert: {} floats bit-identical", fus.len());

    // Gate and up encode with no barrier between them. Each must reach the
    // answer on its own, or one of the two buffers is not being read.
    let mut gw2 = gw.clone();
    gw2[4 * 5000..4 * 5000 + 4].copy_from_slice(&0.9f32.to_le_bytes());
    assert_ne!(bits(&run(true, &gw2, &uw)), bits(&fus), "the GATE weight changed nothing");
    let mut uw2 = uw.clone();
    uw2[4 * 5000..4 * 5000 + 4].copy_from_slice(&0.9f32.to_le_bytes());
    assert_ne!(bits(&run(true, &gw, &uw2)), bits(&fus), "the UP weight changed nothing");
    println!("control: gate and up each move the answer on their own");

    // Swapping gate for up must change the answer: SwiGLU is not symmetric, so
    // an arm that bound the two the wrong way round would otherwise pass.
    assert_ne!(bits(&run(true, &uw, &gw)), bits(&fus), "gate and up are interchangeable");
    println!("control: swapping gate and up changes the answer");
}

#[test]
fn the_projection_norm_fusion_is_bit_identical() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    let p = PlainWeight::F32;
    // attn_q_a: 5120 -> 1280, which is the real shape of the biggest of the
    // three call sites.
    let w = f32_weight(D, N_LORA_Q, 55);
    let x = activation(D, 66);
    let nw: Vec<f32> = (0..N_LORA_Q).map(|i| 0.5 + ((i % 97) as f32) / 96.0).collect();

    let run = |fused: bool, nw: &[f32]| {
        if fused {
            std::env::remove_var("DS4_V41_FUSED_PROJ_NORM");
        } else {
            std::env::set_var("DS4_V41_FUSED_PROJ_NORM", "0");
        }
        bridge
            .matmul_then_norm(&w, p, D, N_LORA_Q, &x, nw, EPS)
            .expect("the projection + norm ran")
    };

    let sep = run(false, &nw);
    let fus = run(true, &nw);
    assert_eq!(fus.len(), N_LORA_Q as usize);
    assert_eq!(bits(&fus), bits(&sep), "the fused projection + norm differs from the two stages");
    println!("attn_q_a 5120x1280: {} floats bit-identical", fus.len());

    let mut nw2 = nw.clone();
    nw2[300] *= 1.5;
    let moved = run(true, &nw2);
    assert_ne!(bits(&moved), bits(&fus), "perturbing a norm weight changed nothing");
    let rel = ((moved[300] - fus[300]) / fus[300]).abs();
    println!("control: one norm weight x1.5 moved its output by {rel:.3e}");
    assert!(rel > 1e-3, "the perturbation barely registered: {rel:.3e}");
}

#[test]
fn mismatched_shapes_are_refused() {
    let bridge = V41Bridge::open().expect("a Metal device and the v41 library");
    std::env::remove_var("DS4_V41_FUSED_PROJ_NORM");
    std::env::remove_var("DS4_V41_FUSED_SHEXP");
    let w = f32_weight(D, N_LORA_Q, 55);
    let p = PlainWeight::F32;
    let e = bridge
        .matmul_then_norm(&w, p, D, N_LORA_Q, &activation(D, 1), &[1.0; 8], EPS)
        .expect_err("8 norm weights is not 1280");
    println!("refused: {e}");
    let e = bridge
        .shared_expert(
            &f32_weight(D, FF, 1), p, &f32_weight(D, FF, 2), p, &f32_weight(FF, D, 3), p,
            &activation(64, 9), D, FF, CLAMP,
        )
        .expect_err("64 inputs is not n_embd");
    println!("refused: {e}");
}
