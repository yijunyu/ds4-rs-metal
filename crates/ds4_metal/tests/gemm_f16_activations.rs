//! f16 activations for the `mm` GEMM: bit-identity + interleaved A/B.
//!
//! The mul_mm grid is (rows/32) x (d_out/64) and every threadgroup in a column re-reads the
//! same 32 activation rows, so `x` is read **d_out/64 times** — 152x for the 2560x9728
//! ffn_gate shape. At rows=1024 that is ~1.59 GB of activation traffic per matmul, which
//! EXCEEDS the ~448 MB of Q4_K weight traffic. ggml reads src1 as f16 for exactly this reason.
//!
//! Expected BIT-IDENTICAL: the f32 kernel already stages `(half)yp[i]`, so the tile held
//! round-to-nearest-even halves either way. Pre-converting with the same rounding stores the
//! same half values and only the load width changes. A tolerance would be the wrong gate.
//!
//! ⚠ The timing arm is PESSIMISTIC for f16: it re-casts `x` for each of the 16 matmuls in a
//! flush, whereas real prefill shares one activation across ffn_gate/ffn_up (and could cast
//! once). So a win here is a lower bound.
//!
//!   cargo test -p ds4_metal --release --test gemm_f16_activations -- --ignored --nocapture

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

/// Real Qwen3-4B prefill shapes.
const CASES: [(usize, usize, usize); 4] = [
    (1024, 2560, 9728), // ffn_gate / ffn_up
    (1024, 9728, 2560), // ffn_down
    (1024, 2560, 4096),
    (256, 2560, 2560),
];

fn acts(rows: usize, d_in: usize) -> Vec<f32> {
    // Values that are NOT exactly representable in f16, so a path that silently skipped the
    // conversion would diverge rather than coincidentally agree.
    (0..rows * d_in)
        .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin() * 1.000_337)
        .collect()
}

fn run(f16x: bool, w: &[u8], x: &[f32], rows: usize, d_in: usize, d_out: usize) -> Vec<f32> {
    std::env::set_var("DS4_QWEN_MMA", "mm");
    std::env::set_var("DS4_QWEN_MM_F16X", if f16x { "1" } else { "0" });
    let d = MetalDispatcher::new().expect("dispatcher");
    let scope = d.batch_scope();
    let xb = d.resident_f32(x);
    let o = scope
        .encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, ds4_engine::gguf::GgmlType::Q4_K)
        .expect("encode");
    scope.flush_and_read(&o)
}

#[test]
#[ignore]
fn f16_activations_are_bit_identical() {
    println!();
    for (rows, d_in, d_out) in CASES {
        let w = synth_q4_k(d_out, d_in);
        let x = acts(rows, d_in);
        let base = run(false, &w, &x, rows, d_in, d_out);
        let f16x = run(true, &w, &x, rows, d_in, d_out);
        assert_eq!(base.len(), f16x.len());
        let ndiff = base.iter().zip(&f16x).filter(|(a, b)| a != b).count();
        let worst = base
            .iter()
            .zip(&f16x)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale = base.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!(
            "rows={rows} {d_in}x{d_out}: differing {ndiff}/{} max|Δ|={worst:.3e} |out|max={scale:.3e}",
            base.len()
        );
        assert!(
            f16x.iter().all(|v| v.is_finite()),
            "f16 path produced non-finite"
        );
        assert!(scale > 0.0, "degenerate output — test would prove nothing");
        assert_eq!(
            ndiff,
            0,
            "f16 activations changed the result ({ndiff} of {} differ, max|Δ|={worst:.3e}); \
             the f32 kernel already staged (half)x, so this should be a pure load-width change",
            base.len()
        );
    }
    std::env::remove_var("DS4_QWEN_MM_F16X");
    std::env::remove_var("DS4_QWEN_MMA");
    println!("\nf16 activations are bit-identical at every shape");
}

#[test]
#[ignore]
fn f16_activations_timing() {
    let n: usize = std::env::var("F16_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    println!();
    println!(
        "{:>24} {:>10} {:>10} {:>9}",
        "shape", "f32_min", "f16_min", "ratio"
    );
    for (rows, d_in, d_out) in CASES {
        let w = synth_q4_k(d_out, d_in);
        let x = acts(rows, d_in);
        let d = MetalDispatcher::new().expect("dispatcher");
        let xb = d.resident_f32(&x); // hoisted out of the timed loop
        std::env::set_var("DS4_QWEN_MMA", "mm");
        let mut t = [Vec::new(), Vec::new()];
        for f16x in [false, true] {
            std::env::set_var("DS4_QWEN_MM_F16X", if f16x { "1" } else { "0" });
            let sc = d.batch_scope();
            let o = sc
                .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, ds4_engine::gguf::GgmlType::Q4_K)
                .expect("encode");
            let _ = sc.flush_and_read(&o);
        }
        for _ in 0..n {
            for (i, f16x) in [false, true].into_iter().enumerate() {
                std::env::set_var("DS4_QWEN_MM_F16X", if f16x { "1" } else { "0" });
                let sc = d.batch_scope();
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
        // Isolate the CAST cost: 16 casts, no matmul. The timed arm above re-casts per
        // matmul, but real prefill shares one activation across ffn_gate/ffn_up and could
        // hoist the cast entirely. Amortized estimate keeps ONE cast of the sixteen, which
        // separates "f16 reads don't help" from "the cast costs more than it saves".
        let mut tc = Vec::new();
        for _ in 0..n {
            let sc = d.batch_scope();
            let mut keep = Vec::new();
            for _ in 0..16 {
                // Keep every output alive: dropping them could let the allocator reuse the
                // buffer while the cast is still in flight.
                keep.push(sc.cast_f32_to_f16_contig(&xb, rows * d_in).expect("cast"));
            }
            let t0 = std::time::Instant::now();
            // NOT flush_and_read: the cast output is a u16-backed HALF buffer, and reading it
            // as f32 walks 2x past the end (SIGSEGV). Commit+wait without reading instead.
            sc.wait_all_and_drop();
            tc.push(t0.elapsed().as_secs_f64() * 1e3);
            drop(keep);
        }
        tc.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let amortized = t[1][0] - tc[0] * 15.0 / 16.0;
        println!(
            "{:>12}x{:<5}r{:<4} {:>10.2} {:>10.2} {:>8.3}x   (median {:.3}x)  \
cast16={:.2}ms  amortized={:.3}x",
            d_in,
            d_out,
            rows,
            t[0][0],
            t[1][0],
            t[0][0] / t[1][0],
            t[0][n / 2] / t[1][n / 2],
            tc[0],
            t[0][0] / amortized
        );
    }
    std::env::remove_var("DS4_QWEN_MM_F16X");
    std::env::remove_var("DS4_QWEN_MMA");
}
