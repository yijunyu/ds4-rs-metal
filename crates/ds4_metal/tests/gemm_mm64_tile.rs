//! 64-row `mm` GEMM tile: bit-identity + interleaved A/B + register-pressure readout.
//!
//! Each threadgroup covers 64 activation rows instead of 32, so HALF as many threadgroups stage
//! and re-read the shared weight tile.
//!
//! ⚠⚠ MECHANISM CORRECTED: this was first attributed to DEQUANT amortization. That is wrong —
//! the 64-row f16 kernel, which has no dequant at all, wins by the same 1.11-1.13x
//! (`gemm_f16_mm64.rs`). The win is halved weight-tile traffic, not dequant.
//!
//! BIT-IDENTITY IS ALSO THE DRIFT CHECK. The 64-row kernel is generated from the 32-row
//! template by mechanical edits; the per-output accumulation order is unchanged, so any
//! difference means an edit was wrong (a mistyped dequant or a wrong block stride), not a
//! precision effect. A tolerance would let exactly that class of bug through.
//!
//! ⚠ THE RISK IS REGISTER SPILLING, and it is not hypothetical: the earlier 64x64 f32 `T64`
//! variant lost to it. mc[16] holds 32 floats/lane against the 32-row kernel's 16. maxTPT is
//! printed because a timing alone cannot distinguish "spilled" from "just slower".
//!
//!   cargo test -p ds4_metal --release --test gemm_mm64_tile -- --ignored --nocapture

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
            let dbits: u16 = [0x1c00u16, 0x3c00, 0x0200, 0x2400][(r + b) % 4];
            w[o] = (dbits & 0xff) as u8;
            w[o + 1] = (dbits >> 8) as u8;
            let mbits: u16 = [0x2800u16, 0x3000, 0x0100][(r + b) % 3];
            w[o + 2] = (mbits & 0xff) as u8;
            w[o + 3] = (mbits >> 8) as u8;
        }
    }
    w
}

/// Real Qwen3-4B prefill shapes; all have rows%64==0, which mm64 requires.
const CASES: [(usize, usize, usize); 4] = [
    (1024, 2560, 9728), // ffn_gate / ffn_up
    (1024, 9728, 2560), // ffn_down
    (1024, 2560, 4096),
    (256, 2560, 2560),
];

fn acts(rows: usize, d_in: usize) -> Vec<f32> {
    (0..rows * d_in)
        .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
        .collect()
}

fn run(tag: &str, w: &[u8], x: &[f32], rows: usize, d_in: usize, d_out: usize) -> Vec<f32> {
    std::env::set_var("DS4_QWEN_MMA", tag);
    let d = MetalDispatcher::new().expect("dispatcher");
    let scope = d.batch_scope();
    let xb = d.resident_f32(x);
    let o = scope
        .encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, GgmlType::Q4_K)
        .expect("encode");
    scope.flush_and_read(&o)
}

#[test]
#[ignore]
fn mm64_is_bit_identical_to_mm() {
    std::env::set_var("DS4_QWEN_MM64_PROF", "1"); // print maxTPT once, at pipeline build
    println!();
    for (rows, d_in, d_out) in CASES {
        let w = synth_q4_k(d_out, d_in);
        let x = acts(rows, d_in);
        let base = run("mm", &w, &x, rows, d_in, d_out);
        let m64 = run("mm64", &w, &x, rows, d_in, d_out);
        assert_eq!(base.len(), m64.len());
        let ndiff = base.iter().zip(&m64).filter(|(a, b)| a != b).count();
        let worst = base
            .iter()
            .zip(&m64)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let scale = base.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!(
            "rows={rows} {d_in}x{d_out}: differing {ndiff}/{} max|Δ|={worst:.3e} |out|max={scale:.3e}",
            base.len()
        );
        assert!(
            scale > 0.0,
            "degenerate output — the test would prove nothing"
        );
        assert!(
            m64.iter().all(|v| v.is_finite()),
            "mm64 produced non-finite values"
        );
        assert_eq!(
            ndiff,
            0,
            "mm64 differs from mm ({ndiff} of {} outputs, max|Δ|={worst:.3e}) — the accumulation \
             order is unchanged by construction, so this means a derived edit is wrong \
             (block stride or dequant), not a precision effect",
            base.len()
        );
    }
    std::env::remove_var("DS4_QWEN_MMA");
    std::env::remove_var("DS4_QWEN_MM64_PROF");
    println!("\nmm64 is bit-identical to mm at every shape");
}

/// Row-count SWEEP. mm64 shipped as default on rows%64==0 after testing only rows=1024 and
/// 256, and the f16 twin was later found to LOSE 0.88x at rows=512 — so the default may have a
/// hole at intermediate row counts, which a ragged tail chunk can land in. This finds the
/// crossover instead of assuming it.
/// mm64d (ggml dequant/unroll port) vs mm64: bit-identity + A/B.
/// The mask+scale trick is exact ((q & 0xF0) == 16*(q>>4), *0.0625f is an exact f32 scale), so
/// any difference means the port is wrong, not that it is lossy.
#[test]
#[ignore]
fn mm64d_vs_mm64() {
    let n: usize = std::env::var("MM64_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(9);
    const REP: usize = 16;
    println!();
    for (rows, d_in, d_out) in [
        (1024usize, 2560usize, 9728usize),
        (1024, 9728, 2560),
        (1024, 2560, 4096),
    ] {
        let w = synth_q4_k(d_out, d_in);
        let x = acts(rows, d_in);
        let a = run("mm64", &w, &x, rows, d_in, d_out);
        let b = run("mm64d", &w, &x, rows, d_in, d_out);
        let ndiff = a.iter().zip(&b).filter(|(p, q)| p != q).count();
        let worst = a
            .iter()
            .zip(&b)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max);
        println!(
            "rows={rows} {d_in}x{d_out}: differing {ndiff}/{} max|Δ|={worst:.3e}",
            a.len()
        );
        assert_eq!(
            ndiff, 0,
            "mm64d differs from mm64 — the dequant port is not exact"
        );
    }
    println!();
    println!(
        "{:>26} {:>10} {:>10} {:>9} {:>9}",
        "shape", "mm64_ms", "mm64d_ms", "mm64d_TF", "ratio"
    );
    for (rows, d_in, d_out) in [
        (1024usize, 2560usize, 9728usize),
        (1024, 9728, 2560),
        (1024, 2560, 4096),
    ] {
        let w = synth_q4_k(d_out, d_in);
        let x = acts(rows, d_in);
        let d = MetalDispatcher::new().expect("dispatcher");
        let xb = d.resident_f32(&x);
        let mut t = [Vec::new(), Vec::new()];
        for tag in ["mm64", "mm64d"] {
            std::env::set_var("DS4_QWEN_MMA", tag);
            let sc = d.batch_scope();
            let o = sc
                .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q4_K)
                .expect("e");
            let _ = sc.flush_and_read(&o);
        }
        for _ in 0..n {
            for (i, tag) in ["mm64", "mm64d"].into_iter().enumerate() {
                std::env::set_var("DS4_QWEN_MMA", tag);
                let sc = d.batch_scope();
                let mut last = None;
                for _ in 0..REP {
                    last = Some(
                        sc.encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q4_K)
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
        let flop = 2.0 * rows as f64 * d_in as f64 * d_out as f64 * REP as f64;
        println!(
            "{:>10}x{:<5}r{:<5} {:>10.2} {:>10.2} {:>9.2} {:>8.3}x (median {:.3}x)",
            d_in,
            d_out,
            rows,
            t[0][0],
            t[1][0],
            flop / (t[1][0] / 1e3) / 1e12,
            t[0][0] / t[1][0],
            t[0][n / 2] / t[1][n / 2]
        );
    }
    std::env::remove_var("DS4_QWEN_MMA");
}

#[test]
#[ignore]
fn mm64_row_sweep() {
    let n: usize = std::env::var("MM64_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(9);
    const REP: usize = 16;
    println!();
    println!(
        "{:>26} {:>10} {:>10} {:>9}",
        "shape", "mm_ms", "mm64_ms", "ratio"
    );
    for (d_in, d_out) in [(2560usize, 9728usize), (9728usize, 2560usize)] {
        for rows in [128usize, 256, 384, 512, 768, 1024, 2048] {
            let w = synth_q4_k(d_out, d_in);
            let x = acts(rows, d_in);
            let d = MetalDispatcher::new().expect("dispatcher");
            let xb = d.resident_f32(&x);
            let mut t = [Vec::new(), Vec::new()];
            for tag in ["mm", "mm64"] {
                std::env::set_var("DS4_QWEN_MMA", tag);
                let sc = d.batch_scope();
                let o = sc
                    .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q4_K)
                    .expect("e");
                let _ = sc.flush_and_read(&o);
            }
            for _ in 0..n {
                for (i, tag) in ["mm", "mm64"].into_iter().enumerate() {
                    std::env::set_var("DS4_QWEN_MMA", tag);
                    let sc = d.batch_scope();
                    let mut last = None;
                    for _ in 0..REP {
                        last = Some(
                            sc.encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q4_K)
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
            let flag = if t[0][0] / t[1][0] < 1.0 {
                "  <-- LOSS"
            } else {
                ""
            };
            println!(
                "{:>10}x{:<5}r{:<5} {:>10.2} {:>10.2} {:>8.3}x  (median {:.3}x){}",
                d_in,
                d_out,
                rows,
                t[0][0],
                t[1][0],
                t[0][0] / t[1][0],
                t[0][n / 2] / t[1][n / 2],
                flag
            );
        }
    }
    std::env::remove_var("DS4_QWEN_MMA");
}

#[test]
#[ignore]
fn mm64_timing() {
    let n: usize = std::env::var("MM64_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    const REP: usize = 16;
    println!();
    println!(
        "{:>22} {:>10} {:>10} {:>9} {:>9} {:>9}",
        "shape", "mm_ms", "mm64_ms", "mm_TF", "mm64_TF", "ratio"
    );
    for (rows, d_in, d_out) in CASES {
        let w = synth_q4_k(d_out, d_in);
        let x = acts(rows, d_in);
        let d = MetalDispatcher::new().expect("dispatcher");
        let xb = d.resident_f32(&x);
        let mut t = [Vec::new(), Vec::new()];
        for tag in ["mm", "mm64"] {
            std::env::set_var("DS4_QWEN_MMA", tag);
            let sc = d.batch_scope();
            let o = sc
                .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q4_K)
                .expect("encode");
            let _ = sc.flush_and_read(&o);
        }
        for _ in 0..n {
            for (i, tag) in ["mm", "mm64"].into_iter().enumerate() {
                std::env::set_var("DS4_QWEN_MMA", tag);
                let sc = d.batch_scope();
                let mut last = None;
                for _ in 0..REP {
                    last = Some(
                        sc.encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q4_K)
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
}

/// OCCUPANCY MECHANISM TEST. Our attention kernel uses 29.5 KB of the 32 KB threadgroup budget
/// (ONE threadgroup per core) and runs its simdgroup matmuls ~3x slower than this GEMM, which
/// uses 8 KB (four per core). If tgmem-driven occupancy causes that, padding THIS kernel to
/// ~30 KB should collapse it the same way. If it does not, occupancy is not the explanation and
/// the attention QB/tgmem restructure is not worth attempting.
#[test]
#[ignore]
fn tgmem_occupancy_mechanism() {
    let n: usize = std::env::var("MM64_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7);
    const REP: usize = 16;
    println!();
    println!(
        "{:>24} {:>10} {:>10} {:>9} {:>9} {:>8}",
        "shape", "8KB_ms", "30KB_ms", "8KB_TF", "30KB_TF", "ratio"
    );
    for (rows, d_in, d_out) in [(1024usize, 2560usize, 9728usize), (1024, 9728, 2560)] {
        let w = synth_q4_k(d_out, d_in);
        let x = acts(rows, d_in);
        let d = MetalDispatcher::new().expect("dispatcher");
        let xb = d.resident_f32(&x);
        std::env::set_var("DS4_QWEN_MMA", "1");
        let mut t = [Vec::new(), Vec::new()];
        for pad in ["0", "1"] {
            std::env::set_var("DS4_QWEN_TGPAD", pad);
            let sc = d.batch_scope();
            let o = sc
                .encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q4_K)
                .expect("e");
            let _ = sc.flush_and_read(&o);
        }
        for _ in 0..n {
            for (i, pad) in ["0", "1"].into_iter().enumerate() {
                std::env::set_var("DS4_QWEN_TGPAD", pad);
                let sc = d.batch_scope();
                let mut last = None;
                for _ in 0..REP {
                    last = Some(
                        sc.encode_glm_matmul_qk(&w, &xb, rows, d_in, d_out, GgmlType::Q4_K)
                            .expect("e"),
                    );
                }
                let t0 = std::time::Instant::now();
                let out = sc.flush_and_read(last.as_ref().unwrap());
                t[i].push(t0.elapsed().as_secs_f64() * 1e3 / REP as f64);
                assert!(out.iter().any(|v| *v != 0.0), "padded arm degenerate");
            }
        }
        for v in t.iter_mut() {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        }
        let flop = 2.0 * rows as f64 * d_in as f64 * d_out as f64;
        let tf = |ms: f64| flop / (ms / 1e3) / 1e12;
        println!(
            "{:>12}x{:<5}r{:<4} {:>10.2} {:>10.2} {:>9.2} {:>9.2} {:>7.3}x",
            d_in,
            d_out,
            rows,
            t[0][0],
            t[1][0],
            tf(t[0][0]),
            tf(t[1][0]),
            t[0][0] / t[1][0]
        );
    }
    std::env::remove_var("DS4_QWEN_TGPAD");
    std::env::remove_var("DS4_QWEN_MMA");
}
