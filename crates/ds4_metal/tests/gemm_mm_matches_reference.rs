//! The ported ggml-shaped `mm` GEMM must agree with the existing kernels.
//!
//! `mm` is a from-scratch port of ggml-metal's `kernel_mul_mm` (legacy non-tensor path):
//! 64×32 tile, 4 simdgroups, 8×8 block-interleaved shared tiles, untransposed fragment loads.
//! It is ~1.8-2.1× faster than the `32h` default, so it is a candidate DEFAULT — which means
//! its index arithmetic has to be pinned, and that arithmetic is where a port like this goes
//! wrong: the A tile is stored K-major and the B tile token-major, the 2×2 simdgroup split
//! writes disjoint quarters of the output, and any of those being off produces plausible
//! numbers in the wrong places rather than an obvious crash.
//!
//! Compared against BOTH the batched matvec (structurally independent, f32 throughout) and
//! the current `32h` default. The matvec comparison is the meaningful one: matching only
//! `32h` would not catch an error the two share.
//!
//!   cargo test -p ds4_metal --release --test gemm_mm_matches_reference -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_metal::MetalDispatcher;

fn synth_q4_k(d_out: usize, d_in: usize) -> Vec<u8> {
    let n_blk = d_in / 256;
    let mut w = vec![0u8; d_out * n_blk * 144];
    for (i, b) in w.iter_mut().enumerate() {
        *b = ((i * 37 + 11) % 251) as u8;
    }
    for r in 0..d_out {
        for b in 0..n_blk {
            let o = (r * n_blk + b) * 144;
            w[o] = 0x00;
            w[o + 1] = 0x2c;
            w[o + 2] = 0x00;
            w[o + 3] = 0x28;
        }
    }
    w
}

fn run(tag: &str, w: &[u8], x: &[f32], rows: usize, d_in: usize, d_out: usize) -> Vec<f32> {
    if tag.is_empty() {
        std::env::remove_var("DS4_QWEN_MMA");
    } else {
        std::env::set_var("DS4_QWEN_MMA", tag);
    }
    let d = MetalDispatcher::new().expect("dispatcher");
    let scope = d.batch_scope();
    let xb = d.resident_f32(x);
    let o = scope
        .encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, ds4_engine::gguf::GgmlType::Q4_K)
        .expect("encode");
    scope.flush_and_read(&o)
}

fn norm_diff(label: &str, a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut scale = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        assert!(
            x.is_finite() && y.is_finite(),
            "{label}: non-finite {x} vs {y}"
        );
        max_abs = max_abs.max((x - y).abs());
        scale = scale.max(x.abs());
    }
    let n = if scale > 0.0 { max_abs / scale } else { 0.0 };
    println!("  {label:26} max|Δ|={max_abs:.4e}  |out|max={scale:.3e}  norm={n:.2e}");
    n
}

#[test]
#[ignore]
fn mm_agrees_with_matvec_and_default() {
    println!();
    let mut worst_vs_matvec = 0.0f32;
    // Real Qwen3-4B prefill shapes, plus a non-square/ragged case. rows=64 and 32 check that
    // the 32-row tile granularity is respected; d_out=128 checks a small feature count.
    let cases = [
        (256usize, 2560usize, 9728usize),
        (256, 9728, 2560),
        (256, 2560, 4096),
        (256, 4096, 2560),
        (64, 2560, 1024),
        (32, 512, 128),
    ];
    for (rows, d_in, d_out) in cases {
        let w = synth_q4_k(d_out, d_in);
        let x: Vec<f32> = (0..rows * d_in)
            .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
            .collect();
        let matvec = run("0", &w, &x, rows, d_in, d_out);
        let def32h = run("32h", &w, &x, rows, d_in, d_out);
        let mm = run("mm", &w, &x, rows, d_in, d_out);

        println!("rows={rows} {d_in}x{d_out}");
        let a = norm_diff("mm   vs matvec", &matvec, &mm);
        let b = norm_diff("32h  vs matvec", &matvec, &def32h);
        norm_diff("mm   vs 32h", &def32h, &mm);
        worst_vs_matvec = worst_vs_matvec.max(a);
        // mm must be no worse than the SHIPPED default against the same reference; both use
        // half A/B tiles, so a much larger error means a porting bug, not precision.
        assert!(
            a < b * 4.0 + 1e-6,
            "mm is far less accurate than the 32h default (mm={a:.2e} vs 32h={b:.2e}) \
             — indicates an indexing bug, not half-precision rounding"
        );
    }
    std::env::remove_var("DS4_QWEN_MMA");
    println!("\nworst mm-vs-matvec norm: {worst_vs_matvec:.2e}");
    assert!(
        worst_vs_matvec < 2e-3,
        "ported mm GEMM diverged from the matvec reference: {worst_vs_matvec:.3e}"
    );
}

fn synth_q6_k(d_out: usize, d_in: usize) -> Vec<u8> {
    let n_blk = d_in / 256;
    let mut w = vec![0u8; d_out * n_blk * 210];
    for (i, b) in w.iter_mut().enumerate() {
        *b = ((i * 37 + 11) % 251) as u8;
    }
    for r in 0..d_out {
        for b in 0..n_blk {
            let o = (r * n_blk + b) * 210;
            // VARY the per-superblock scale, including DENORMAL halves (exp==0). A fixed
            // 0x1c00 here hid a decoder bug that halved every denormal scale: the kernels
            // agreed with each other because none of them ever saw one.
            let dbits: u16 = [0x1c00u16, 0x3c00, 0x0200, 0x0001, 0x2400, 0xa400][(r + b) % 6];
            w[o + 208] = (dbits & 0xff) as u8;
            w[o + 209] = (dbits >> 8) as u8;
        }
    }
    w
}

fn run6(tag: &str, w: &[u8], x: &[f32], rows: usize, d_in: usize, d_out: usize) -> Vec<f32> {
    // Q6_K path selection: DS4_QWEN_Q6_MMA=0 forces the matvec; unset takes the best tiled.
    if tag == "matvec" {
        std::env::set_var("DS4_QWEN_Q6_MMA", "0");
    } else {
        std::env::remove_var("DS4_QWEN_Q6_MMA");
    }
    let d = MetalDispatcher::new().expect("dispatcher");
    let scope = d.batch_scope();
    let xb = d.resident_f32(x);
    let o = scope
        .encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, ds4_engine::gguf::GgmlType::Q6_K)
        .expect("encode");
    scope.flush_and_read(&o)
}

/// The Q6_K `mm` twin, against the structurally independent Q6_K matvec.
/// ffn_down and attn_v take this path in a Q4_K_M model.
#[test]
#[ignore]
fn q6_mm_agrees_with_matvec() {
    println!();
    let mut worst = 0.0f32;
    for (rows, d_in, d_out) in [
        (256usize, 9728usize, 2560usize),
        (256, 2560, 1024),
        (64, 512, 128),
    ] {
        let w = synth_q6_k(d_out, d_in);
        let x: Vec<f32> = (0..rows * d_in)
            .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
            .collect();
        let matvec = run6("matvec", &w, &x, rows, d_in, d_out);
        let mm = run6("", &w, &x, rows, d_in, d_out);
        println!("rows={rows} {d_in}x{d_out}");
        worst = worst.max(norm_diff("q6 mm vs matvec", &matvec, &mm));
    }
    std::env::remove_var("DS4_QWEN_Q6_MMA");
    println!("\nworst q6 mm-vs-matvec norm: {worst:.2e}");
    // Same tolerance as the Q6_K tiled kernel (half A/B tiles): ~3.5e-4 measured there.
    assert!(
        worst < 2e-3,
        "Q6_K mm GEMM diverged from matvec: {worst:.3e}"
    );
}
