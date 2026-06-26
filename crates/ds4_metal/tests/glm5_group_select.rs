//! Phase 1 gate for the GPU-resident MoE: the GPU `group_select` kernel must make
//! the SAME expert selection as the host `group_expert_select` (the routing decision
//! must match exactly — different experts = different output), with scores matching
//! to a tight tolerance (the sigmoid/normalize differ from libm only in the last bit).
//!
//! Random router logits over GLM-5.2's routing shape (256 experts, 8 active, group
//! top-k) isolate the kernel from the real model.

#![cfg(target_os = "macos")]

use ds4_engine::glm5_ref::group_expert_select;
use ds4_metal::MetalDispatcher;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 16
}

fn check(seed: u64, n: usize, top_k: usize, n_group: usize, topk_group: usize, norm: bool) {
    let d = MetalDispatcher::new().expect("metal init");
    let mut s = seed;
    let gates: Vec<f32> = (0..n)
        .map(|_| ((lcg(&mut s) % 8000) as f32 / 1000.0) - 4.0)
        .collect();
    let bias: Vec<f32> = (0..n)
        .map(|_| ((lcg(&mut s) % 2000) as f32 / 1000.0) - 1.0)
        .collect();
    let scaling = 2.5f32;

    let (h_inds0, h_sel0) =
        group_expert_select(&gates, &bias, top_k, n_group, topk_group, scaling, norm);
    // The GPU kernel emits ascending-e (in-kernel sort) so the scoped MoE needs no host
    // round-trip; sort the host's descending-score output by expert id to match.
    let mut hp: Vec<(usize, f32)> = h_inds0.into_iter().zip(h_sel0).collect();
    hp.sort_by_key(|&(e, _)| e);
    let h_inds: Vec<usize> = hp.iter().map(|&(e, _)| e).collect();
    let h_sel: Vec<f32> = hp.iter().map(|&(_, s)| s).collect();
    let (g_inds, g_sel) = d
        .glm_group_select(&gates, &bias, top_k, n_group, topk_group, scaling, norm)
        .expect("gpu group_select");

    // SELECTION must be identical (the routing decision).
    assert_eq!(
        h_inds, g_inds,
        "seed={seed}: expert selection differs\n host={h_inds:?}\n gpu ={g_inds:?}"
    );
    // Scores match to a tight tolerance (sigmoid/normalize last-bit).
    let maxdiff = h_sel
        .iter()
        .zip(&g_sel)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[group-select] seed={seed} n={n} top_k={top_k} ng={n_group}: inds MATCH, max|Δscore|={maxdiff:.2e}");
    assert!(
        maxdiff < 1e-5,
        "seed={seed}: scores diverge by {maxdiff:.2e}"
    );
}

#[test]
fn group_select_matches_host() {
    // GLM-5.2 routing shape: 256 experts, 8 active, groups.
    for seed in 0..12u64 {
        check(0x51EED_0000 ^ (seed << 24), 256, 8, 8, 4, true);
    }
    // Smaller shapes + no-group + no-norm edge cases.
    check(0xA1, 64, 4, 1, 1, true);
    check(0xB2, 128, 6, 4, 2, false);
    check(0xC3, 256, 8, 8, 4, false);
}
