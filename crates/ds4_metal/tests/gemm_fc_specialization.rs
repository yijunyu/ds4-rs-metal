//! Function-constant-specialized `mm` GEMM: bit-identity + interleaved A/B.
//!
//! The specialized kernel differs from the runtime-dim one ONLY in that `d_in`/`d_out` are
//! compile-time constants. The arithmetic and its accumulation ORDER are untouched, so the
//! output must be BIT-IDENTICAL — a tolerance would be the wrong gate here, and a max|Δ| of
//! "nearly zero" would mean the two kernels are not actually the same computation.
//!
//! Timing is interleaved (A,B,A,B…) in ONE process because this GPU is bimodal (~25%
//! run-to-run spread); sequential arms mostly measure which arm got the good clock. Min AND
//! median must agree before believing a difference.
//!
//! ⚠ A ratio of ~1.00 is the signature of the specialization NOT having been applied (e.g. the
//! template substitution silently produced the runtime kernel again). That failure mode has
//! bitten this codebase before, so treat ~1.00 as "verify the kernel changed", not "no win".
//!
//!   cargo test -p ds4_metal --release --test gemm_fc_specialization -- --ignored --nocapture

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
            // Vary the superblock scale, including denormal halves — a fixed scale once hid a
            // decoder bug here because no test ever produced a denormal.
            let dbits: u16 = [0x1c00u16, 0x3c00, 0x0200, 0x0001, 0x2400, 0xa400][(r + b) % 6];
            w[o] = (dbits & 0xff) as u8;
            w[o + 1] = (dbits >> 8) as u8;
            let mbits: u16 = [0x2800u16, 0x3000, 0x0100][(r + b) % 3];
            w[o + 2] = (mbits & 0xff) as u8;
            w[o + 3] = (mbits >> 8) as u8;
        }
    }
    w
}

fn run(fc: bool, w: &[u8], x: &[f32], rows: usize, d_in: usize, d_out: usize) -> Vec<f32> {
    std::env::set_var("DS4_QWEN_MMA", "mm");
    std::env::set_var("DS4_QWEN_MM_FC", if fc { "1" } else { "0" });
    let d = MetalDispatcher::new().expect("dispatcher");
    let scope = d.batch_scope();
    let xb = d.resident_f32(x);
    let o = scope
        .encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, ds4_engine::gguf::GgmlType::Q4_K)
        .expect("encode");
    scope.flush_and_read(&o)
}

/// Real Qwen3-4B prefill shapes.
const CASES: [(usize, usize, usize); 4] = [
    (1024, 2560, 9728), // ffn_gate / ffn_up
    (1024, 9728, 2560), // ffn_down shape
    (1024, 2560, 4096),
    (256, 2560, 2560),
];

#[test]
#[ignore]
fn fc_specialized_mm_is_bit_identical() {
    println!();
    for (rows, d_in, d_out) in CASES {
        let w = synth_q4_k(d_out, d_in);
        let x: Vec<f32> = (0..rows * d_in)
            .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
            .collect();
        let base = run(false, &w, &x, rows, d_in, d_out);
        let spec = run(true, &w, &x, rows, d_in, d_out);
        assert_eq!(base.len(), spec.len());
        let ndiff = base.iter().zip(&spec).filter(|(a, b)| a != b).count();
        let worst = base
            .iter()
            .zip(&spec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "rows={rows} {d_in}x{d_out}: differing {ndiff}/{} max|Δ|={worst:.3e}",
            base.len()
        );
        assert!(
            spec.iter().all(|v| v.is_finite()),
            "specialized kernel produced non-finite"
        );
        assert_eq!(
            ndiff,
            0,
            "function-constant specialization changed the result ({ndiff} of {} differ, \
             max|Δ|={worst:.3e}) — it is supposed to be a pure codegen change",
            base.len()
        );
    }
    std::env::remove_var("DS4_QWEN_MM_FC");
    std::env::remove_var("DS4_QWEN_MMA");
    println!("\nspecialized mm is bit-identical at every shape");
}

#[test]
#[ignore]
fn fc_specialized_mm_timing() {
    let n: usize = std::env::var("FC_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    println!();
    println!(
        "{:>22} {:>10} {:>10} {:>9}",
        "shape", "base_min", "fc_min", "ratio"
    );
    for (rows, d_in, d_out) in CASES {
        let w = synth_q4_k(d_out, d_in);
        let x: Vec<f32> = (0..rows * d_in)
            .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
            .collect();
        let d = MetalDispatcher::new().expect("dispatcher");
        let xb = d.resident_f32(&x); // hoisted: leaving the upload inside re-uploads MBs per iter
        let mut t = [Vec::new(), Vec::new()];
        // Warm both pipelines (the FC one pays a per-shape compile on first use).
        for fc in [false, true] {
            std::env::set_var("DS4_QWEN_MMA", "mm");
            std::env::set_var("DS4_QWEN_MM_FC", if fc { "1" } else { "0" });
            let sc = d.batch_scope();
            let o = sc
                .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, ds4_engine::gguf::GgmlType::Q4_K)
                .expect("encode");
            let _ = sc.flush_and_read(&o);
        }
        for _ in 0..n {
            for (i, fc) in [false, true].into_iter().enumerate() {
                std::env::set_var("DS4_QWEN_MM_FC", if fc { "1" } else { "0" });
                let sc = d.batch_scope();
                // 16 matmuls per flush: amortize the ~2.4 ms per-flush command-buffer tax,
                // which otherwise dominates and drags every ratio toward 1.0.
                let mut last = None;
                for _ in 0..16 {
                    last = Some(
                        sc.encode_glm_matmul_qk(
                            &w,
                            &xb,
                            rows,
                            d_in,
                            d_out,
                            ds4_engine::gguf::GgmlType::Q4_K,
                        )
                        .expect("encode"),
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
        let (bmin, fmin) = (t[0][0], t[1][0]);
        let (bmed, fmed) = (t[0][n / 2], t[1][n / 2]);
        println!(
            "{:>10}x{:<5}r{:<4} {:>10.2} {:>10.2} {:>8.3}x   (median {:.3}x)",
            d_in,
            d_out,
            rows,
            bmin,
            fmin,
            bmin / fmin,
            bmed / fmed
        );
    }
    std::env::remove_var("DS4_QWEN_MM_FC");
    std::env::remove_var("DS4_QWEN_MMA");
}
