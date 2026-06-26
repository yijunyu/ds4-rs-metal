//! 64-row f16 GEMM: a MECHANISM TEST, not an assumed win.
//!
//! mm64 (Q4_K) gained 1.10-1.13x and I attributed it to DEQUANT amortization — 128 FLOP per
//! dequant instead of 64. This kernel has NO dequant: Q6_K weights were decoded once per tensor
//! at load time. So:
//!
//!   flat (~1.00x)  => the dequant attribution is CORRECT
//!   wins           => the real mechanism is shared WEIGHT-TILE STAGING, which 64 rows also
//!                     halves, and the explanation recorded for mm64 is WRONG
//!
//! Stating both outcomes in advance is the point — otherwise a win here would silently be
//! reported as "another lever" while quietly invalidating the previous commit's reasoning.
//!
//! Shapes are the real Q6_K tensors in a Qwen3-4B Q4_K_M: ffn_down and attn_v.
//!
//!   DS4_QWEN_GGUF=... cargo test -p ds4_metal --release --test gemm_f16_mm64 -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
use ds4_metal::MetalDispatcher;

fn synth_q6_k(d_out: usize, d_in: usize) -> Vec<u8> {
    let n_blk = d_in / 256;
    let mut w = vec![0u8; d_out * n_blk * 210];
    for (i, b) in w.iter_mut().enumerate() {
        *b = ((i * 37 + 11) % 251) as u8;
    }
    for r in 0..d_out {
        for b in 0..n_blk {
            let o = (r * n_blk + b) * 210;
            let dbits: u16 = [0x1c00u16, 0x3c00, 0x0200, 0x2400][(r + b) % 4];
            w[o + 208] = (dbits & 0xff) as u8;
            w[o + 209] = (dbits >> 8) as u8;
        }
    }
    w
}

/// Q6_K tensors in a Qwen3-4B Q4_K_M: ffn_down (9728->2560) and attn_v (2560->1024).
const CASES: [(usize, usize, usize); 3] =
    [(1024, 9728, 2560), (1024, 2560, 1024), (512, 9728, 2560)];

fn run(use64: bool, w: &[u8], x: &[f32], rows: usize, d_in: usize, d_out: usize) -> Vec<f32> {
    std::env::set_var("DS4_QWEN_Q6_F16", "1");
    std::env::set_var("DS4_QWEN_Q6_MM64", if use64 { "1" } else { "0" });
    let d = MetalDispatcher::new().expect("dispatcher");
    let sc = d.batch_scope();
    let xb = d.resident_f32(x);
    let o = sc
        .encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, GgmlType::Q6_K)
        .expect("encode");
    sc.flush_and_read(&o)
}

#[test]
#[ignore]
fn f16_mm64_is_bit_identical() {
    println!();
    for (rows, d_in, d_out) in CASES {
        let w = synth_q6_k(d_out, d_in);
        let x: Vec<f32> = (0..rows * d_in)
            .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
            .collect();
        let a = run(false, &w, &x, rows, d_in, d_out);
        let b = run(true, &w, &x, rows, d_in, d_out);
        let ndiff = a.iter().zip(&b).filter(|(p, q)| p != q).count();
        let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!(
            "rows={rows} {d_in}x{d_out}: differing {ndiff}/{}  |out|max={scale:.3e}",
            a.len()
        );
        assert!(scale > 0.0, "degenerate output");
        assert_eq!(
            ndiff, 0,
            "f16_mm64 differs from f16_mm — a derived edit is wrong"
        );
    }
    std::env::remove_var("DS4_QWEN_Q6_MM64");
    println!("\nf16_mm64 is bit-identical to f16_mm");
}

/// Row-count SWEEP over the REAL Q6_K shapes, before considering a default.
///
/// This exists because mm64 was defaulted off two row counts and turned out to LOSE at 128 on
/// both shapes and at 512 on one — non-monotonically. Defaulting f16_mm64 off its three
/// existing points would repeat exactly that mistake. Prefill chunks are 1024 but the ragged
/// tail is padded to any multiple of 64, so every row count here is reachable.
#[test]
#[ignore]
fn f16_mm64_row_sweep() {
    let n: usize = std::env::var("F64_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(9);
    const REP: usize = 16;
    println!();
    println!(
        "{:>26} {:>10} {:>10} {:>9}",
        "shape", "32row_ms", "64row_ms", "ratio"
    );
    // ffn_down and attn_v — the two Q6_K tensors in a Qwen3-4B Q4_K_M.
    for (d_in, d_out) in [(9728usize, 2560usize), (2560usize, 1024usize)] {
        for rows in [128usize, 256, 384, 512, 768, 1024, 2048] {
            let w = synth_q6_k(d_out, d_in);
            let x: Vec<f32> = (0..rows * d_in)
                .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
                .collect();
            let d = MetalDispatcher::new().expect("dispatcher");
            let xb = d.resident_f32(&x);
            std::env::set_var("DS4_QWEN_Q6_F16", "1");
            let mut t = [Vec::new(), Vec::new()];
            for on in ["0", "1"] {
                std::env::set_var("DS4_QWEN_Q6_MM64", on);
                let sc = d.batch_scope();
                let o = sc
                    .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q6_K)
                    .expect("e");
                let _ = sc.flush_and_read(&o);
            }
            for _ in 0..n {
                for (i, on) in ["0", "1"].into_iter().enumerate() {
                    std::env::set_var("DS4_QWEN_Q6_MM64", on);
                    let sc = d.batch_scope();
                    let mut last = None;
                    for _ in 0..REP {
                        last = Some(
                            sc.encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q6_K)
                                .expect("e"),
                        );
                    }
                    let t0 = std::time::Instant::now();
                    let _ = sc.flush_and_read(last.as_ref().unwrap());
                    t[i].push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            for v in t.iter_mut() {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            }
            let (rmin, rmed) = (t[0][0] / t[1][0], t[0][n / 2] / t[1][n / 2]);
            // Flag both a loss and a min/median disagreement — either one blocks a default.
            let flag = if rmin < 1.0 || rmed < 1.0 {
                "  <-- LOSS"
            } else if (rmin - 1.0).signum() != (rmed - 1.0).signum() {
                "  <-- DISAGREE"
            } else {
                ""
            };
            println!(
                "{:>10}x{:<5}r{:<5} {:>10.2} {:>10.2} {:>8.3}x  (median {:.3}x){}",
                d_in, d_out, rows, t[0][0], t[1][0], rmin, rmed, flag
            );
        }
    }
    std::env::remove_var("DS4_QWEN_Q6_MM64");
}

#[test]
#[ignore]
fn f16_mm64_timing() {
    let n: usize = std::env::var("F64_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(9);
    const REP: usize = 16;
    println!();
    println!(
        "{:>22} {:>10} {:>10} {:>9} {:>9} {:>9}",
        "shape", "32row_ms", "64row_ms", "32_TF", "64_TF", "ratio"
    );
    for (rows, d_in, d_out) in CASES {
        let w = synth_q6_k(d_out, d_in);
        let x: Vec<f32> = (0..rows * d_in)
            .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
            .collect();
        let d = MetalDispatcher::new().expect("dispatcher");
        let xb = d.resident_f32(&x);
        std::env::set_var("DS4_QWEN_Q6_F16", "1");
        let mut t = [Vec::new(), Vec::new()];
        for on in ["0", "1"] {
            std::env::set_var("DS4_QWEN_Q6_MM64", on);
            let sc = d.batch_scope();
            let o = sc
                .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q6_K)
                .expect("e");
            let _ = sc.flush_and_read(&o);
        }
        for _ in 0..n {
            for (i, on) in ["0", "1"].into_iter().enumerate() {
                std::env::set_var("DS4_QWEN_Q6_MM64", on);
                let sc = d.batch_scope();
                let mut last = None;
                for _ in 0..REP {
                    last = Some(
                        sc.encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q6_K)
                            .expect("encode"),
                    );
                }
                let t0 = std::time::Instant::now();
                let out = sc.flush_and_read(last.as_ref().unwrap());
                t[i].push(t0.elapsed().as_secs_f64() * 1e3);
                assert!(out.iter().any(|v| *v != 0.0), "degenerate output");
            }
        }
        for v in t.iter_mut() {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        }
        let flop = 2.0 * rows as f64 * d_in as f64 * d_out as f64 * REP as f64;
        let tf = |ms: f64| flop / (ms / 1e3) / 1e12;
        println!(
            "{:>10}x{:<5}r{:<4} {:>10.2} {:>10.2} {:>9.2} {:>9.2} {:>8.3}x  (median {:.3}x)",
            d_in,
            d_out,
            rows,
            t[0][0],
            t[1][0],
            tf(t[0][0]),
            tf(t[1][0]),
            t[0][0] / t[1][0],
            t[0][n / 2] / t[1][n / 2]
        );
    }
    std::env::remove_var("DS4_QWEN_Q6_MM64");
}
