//! Is Q4_K DEQUANT the GEMM limiter, or is it the matrix pipeline?
//!
//! Two levers have been refuted at 8.86 TFLOPS (vs llama.cpp's implied ~13.5): function
//! constants (loop overhead / address arithmetic) and f16 activations (activation bandwidth).
//! That leaves dequant work in the inner loop, which repeats per output tile.
//!
//! The test: same tile shape, same activations, same FLOP count — only the weight format and
//! therefore the inner-loop dequant differ.
//!
//!   A  Q4_K  -> `mm` kernel, nibble-unpack + scale in the inner loop
//!   B  f16   -> `f16_mm` kernel, NO dequant (reached via the Q6_K pre-dequant cache, which is
//!               populated on first use and hit thereafter, so steady-state pays none of it)
//!
//! ⚠ CONFOUND, and it is what makes the result interpretable: f16 weights are **3.56x more
//! bytes** than Q4_K (16 bits vs 4.5). So B reads far more weight data than A.
//!   - If B is FASTER despite that, dequant is definitively the limiter.
//!   - If B is SLOWER, the result is ambiguous (could be dequant OR the extra bandwidth) and
//!     must not be read as "dequant is cheap".
//! Precedent: the same swap for Q6_K (2.46x more bytes) won 2.18-2.57x, so dequant beat
//! bandwidth there. Q4_K's dequant is cheaper AND its bandwidth penalty larger, so it can
//! genuinely go either way — which is why this is measured rather than assumed.
//!
//! Throughput only — the two arms hold DIFFERENT weights, so outputs are not comparable and
//! no correctness claim is made or implied here.
//!
//!   cargo test -p ds4_metal --release --test gemm_dequant_limiter -- --ignored --nocapture

#![cfg(target_os = "macos")]

use ds4_engine::gguf::GgmlType;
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

fn synth_q6_k(d_out: usize, d_in: usize) -> Vec<u8> {
    let n_blk = d_in / 256;
    let mut w = vec![0u8; d_out * n_blk * 210];
    for (i, b) in w.iter_mut().enumerate() {
        *b = ((i * 37 + 11) % 251) as u8;
    }
    for r in 0..d_out {
        for b in 0..n_blk {
            let o = (r * n_blk + b) * 210;
            let dbits: u16 = [0x1c00u16, 0x3c00, 0x2400][(r + b) % 3];
            w[o + 208] = (dbits & 0xff) as u8;
            w[o + 209] = (dbits >> 8) as u8;
        }
    }
    w
}

const CASES: [(usize, usize, usize); 4] = [
    (1024, 2560, 9728),
    (1024, 9728, 2560),
    (1024, 2560, 4096),
    (256, 2560, 2560),
];

#[test]
#[ignore]
fn q4k_dequant_vs_f16_weights() {
    let n: usize = std::env::var("DQ_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    const REP: usize = 16; // amortize the per-flush command-buffer tax
    println!();
    println!(
        "{:>22} {:>10} {:>10} {:>9} {:>9} {:>9}",
        "shape", "q4k_ms", "f16_ms", "q4k_TF", "f16_TF", "f16/q4k"
    );
    for (rows, d_in, d_out) in CASES {
        let w4 = synth_q4_k(d_out, d_in);
        let w6 = synth_q6_k(d_out, d_in);
        let x: Vec<f32> = (0..rows * d_in)
            .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
            .collect();
        let d = MetalDispatcher::new().expect("dispatcher");
        let xb = d.resident_f32(&x);
        std::env::set_var("DS4_QWEN_MMA", "mm");
        std::env::set_var("DS4_QWEN_Q6_F16", "1");
        std::env::remove_var("DS4_QWEN_MM_F16X");

        let once = |w: &[u8], tt: GgmlType| {
            let sc = d.batch_scope();
            let o = sc
                .encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, tt)
                .expect("encode");
            let _ = sc.flush_and_read(&o);
        };
        // Warm BOTH, so the f16 arm's one-time pre-dequant is already cached and the timed
        // loop measures steady state rather than the cache fill.
        once(&w4, GgmlType::Q4_K);
        once(&w6, GgmlType::Q6_K);

        let mut t = [Vec::new(), Vec::new()];
        for _ in 0..n {
            for (i, (w, tt)) in [(&w4, GgmlType::Q4_K), (&w6, GgmlType::Q6_K)]
                .into_iter()
                .enumerate()
            {
                let sc = d.batch_scope();
                let mut last = None;
                for _ in 0..REP {
                    last = Some(
                        sc.encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, tt)
                            .expect("encode"),
                    );
                }
                let t0 = std::time::Instant::now();
                let out = sc.flush_and_read(last.as_ref().unwrap());
                t[i].push(t0.elapsed().as_secs_f64() * 1e3);
                assert!(
                    out.iter().any(|v| *v != 0.0),
                    "degenerate output — timing meaningless"
                );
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
    std::env::remove_var("DS4_QWEN_MMA");
    std::env::remove_var("DS4_QWEN_Q6_F16");
    println!();
    println!("f16/q4k > 1 => f16 weights WIN despite 3.56x the bytes => dequant IS the limiter");
    println!("f16/q4k < 1 => AMBIGUOUS (dequant vs the extra weight bandwidth), not a verdict");
}
