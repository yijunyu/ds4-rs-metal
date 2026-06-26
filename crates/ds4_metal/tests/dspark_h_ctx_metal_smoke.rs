//! DSpark Phase 1 (Metal): validate the H_ctx context-injection on the GPU
//! against the `ds4_engine::dspark` CPU oracle.
//!
//! H_ctx = RMSNorm( main_proj · [H40;H41;H42] )  (DSpark `mtp.0.main_proj/main_norm`,
//! plan §1.2). This is the first DSpark draft step that runs on Metal; the gate
//! (per the design notes Phase 1) is "H_ctx matches the CPU oracle".
//!
//! Computed on Metal by composing the existing `KernelDispatcher` matvec_f32 +
//! rms_norm kernels — no new kernel needed — and compared to
//! `dspark::context_inject`. Synthetic f32 weights (the real FP8 checkpoint isn't
//! needed to prove the H_ctx math); tolerance accounts for simdgroup f32
//! accumulation-order differences (scales ~linearly with the 3·d reduction width).

#![cfg(target_os = "macos")]

use ds4_engine::dispatch::KernelDispatcher;
use ds4_engine::dspark;
use ds4_metal::MetalDispatcher;

const RMS_EPS: f32 = 1e-6; // matches dspark.rs RMS_EPS used by context_inject

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Deterministic synthetic main_proj [d, 3d], main_hidden [3d], main_norm [d].
fn synth(d: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let main_proj: Vec<f32> = (0..d * 3 * d)
        .map(|i| (i as f32 * 0.0007).sin() * 0.3)
        .collect();
    let main_hidden: Vec<f32> = (0..3 * d).map(|i| (i as f32 * 0.013 - 0.2).cos()).collect();
    let main_norm: Vec<f32> = (0..d)
        .map(|i| 1.0 + 0.1 * (i as f32 * 0.05).sin())
        .collect();
    (main_proj, main_hidden, main_norm)
}

fn run(d: usize, tol: f32) {
    let m = MetalDispatcher::new().expect("MetalDispatcher::new");
    let (main_proj, main_hidden, main_norm) = synth(d);

    // Metal: H_ctx = rms_norm( matvec(main_proj, main_hidden) ).
    let proj = m.matvec_f32(&main_proj, &main_hidden, d);
    let h_ctx_metal = m.rms_norm(&proj, &main_norm, RMS_EPS);

    // CPU oracle (ds4_engine::dspark).
    let h_ctx_oracle = dspark::context_inject(&main_hidden, &main_proj, &main_norm, d);

    assert_eq!(h_ctx_metal.len(), d);
    let err = max_abs_diff(&h_ctx_metal, &h_ctx_oracle);
    assert!(err < tol, "H_ctx d={d}: max|Δ| = {err}, expected < {tol}");
}

#[test]
fn h_ctx_d64() {
    run(64, 1e-4);
}

#[test]
fn h_ctx_d256() {
    run(256, 2e-4);
}

#[test]
fn h_ctx_d512() {
    // d=512 = the real MLA head_dim scale; 3·d = 1536-wide reduction → looser tol.
    run(512, 5e-4);
}
