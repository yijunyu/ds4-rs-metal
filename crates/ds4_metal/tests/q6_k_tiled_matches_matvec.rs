//! Numerical gate for the tiled Q6_K GEMM.
//!
//! The tiled kernel copies its dequant expression verbatim from the validated Q6_K matvec,
//! so the WEIGHT VALUES are identical, but it sums k-sequentially while the matvec walks
//! ggml's n/l/which order. Different summation order over the same products means the two
//! are close but NOT bit-identical, so equality is the wrong assertion — this pins the
//! difference to float-reassociation scale instead.
//!
//! Guards the prefill lever: ffn_down and attn_v are Q6_K in a Q4_K_M model and were ~90% of
//! prefill time on the matvec path (143 ms vs 7.2 ms tiled at the ffn_down shape).
//!
//!   cargo test -p ds4_metal --release --test q6_k_tiled_matches_matvec -- --ignored --nocapture

#![cfg(target_os = "macos")]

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

fn run_tt(
    w: &[u8],
    x: &[f32],
    rows: usize,
    d_in: usize,
    d_out: usize,
    tiled: bool,
    tt: ds4_engine::gguf::GgmlType,
) -> Vec<f32> {
    if tiled {
        std::env::remove_var("DS4_QWEN_MMA");
    } else {
        std::env::set_var("DS4_QWEN_MMA", "0");
    }
    let d = MetalDispatcher::new().expect("MetalDispatcher::new");
    let scope = d.batch_scope();
    let xb = d.resident_f32(x);
    let o = scope
        .encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, tt)
        .expect("encode");
    scope.flush_and_read(&o)
}

/// CONTROL: the SHIPPED Q4_K tiled path uses the same half-precision A/B tiles, so its
/// divergence from its own matvec is the inherent baseline any tiled kernel inherits.
/// Without this number there is no way to tell "my Q6_K kernel is buggy" from "half A/B
/// tiles cost this much precision".
#[test]
#[ignore]
fn q4_k_tiled_vs_matvec_baseline() {
    println!();
    for (rows, d_in, d_out) in [(256usize, 9728usize, 2560usize), (256, 2560, 1024)] {
        let w = synth_q4_k(d_out, d_in);
        let x: Vec<f32> = (0..rows * d_in)
            .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
            .collect();
        let mv = run_tt(
            &w,
            &x,
            rows,
            d_in,
            d_out,
            false,
            ds4_engine::gguf::GgmlType::Q4_K,
        );
        let tl = run_tt(
            &w,
            &x,
            rows,
            d_in,
            d_out,
            true,
            ds4_engine::gguf::GgmlType::Q4_K,
        );
        let (mut ma, mut mr, mut sc) = (0f32, 0f32, 0f32);
        for (a, b) in mv.iter().zip(&tl) {
            let d = (a - b).abs();
            ma = ma.max(d);
            sc = sc.max(a.abs());
            if a.abs() > 1e-3 {
                mr = mr.max(d / a.abs());
            }
        }
        println!("Q4_K CONTROL rows={rows} {d_in}x{d_out}  max|D|={ma:.5e}  max_rel={mr:.3e}  |out|max={sc:.3e}");
    }
}

fn run(w: &[u8], x: &[f32], rows: usize, d_in: usize, d_out: usize, tiled: bool) -> Vec<f32> {
    // `encode_glm_matmul_qk` reads DS4_QWEN_MMA per call, so this selects the path.
    if tiled {
        std::env::remove_var("DS4_QWEN_MMA");
    } else {
        std::env::set_var("DS4_QWEN_MMA", "0");
    }
    let d = MetalDispatcher::new().expect("MetalDispatcher::new");
    let scope = d.batch_scope();
    let xb = d.resident_f32(x);
    let o = scope
        .encode_glm_matmul_qk(w, &xb, rows, d_in, d_out, ds4_engine::gguf::GgmlType::Q6_K)
        .expect("encode");
    scope.flush_and_read(&o)
}

fn check(rows: usize, d_in: usize, d_out: usize) {
    let w = synth_q6_k(d_out, d_in);
    let x: Vec<f32> = (0..rows * d_in)
        .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
        .collect();

    let matvec = run(&w, &x, rows, d_in, d_out, false);
    let tiled = run(&w, &x, rows, d_in, d_out, true);
    assert_eq!(matvec.len(), tiled.len(), "length mismatch");

    let mut max_abs = 0.0f32;
    let mut scale = 0.0f32;
    for (a, b) in matvec.iter().zip(&tiled) {
        assert!(
            a.is_finite() && b.is_finite(),
            "non-finite: matvec={a} tiled={b}"
        );
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        scale = scale.max(a.abs());
    }
    // Normalize by OUTPUT SCALE, not per-element magnitude. Dividing by |a| makes the
    // metric explode on outputs that happen to sit near zero — that artefact produced a
    // max_rel of 4.9 for a kernel whose values were in fact correct to ~4 decimal places
    // (verified against a CPU reference in `which_gpu_path_is_wrong`).
    let norm = if scale > 0.0 { max_abs / scale } else { 0.0 };
    println!(
        "rows={rows:4} {d_in:5}x{d_out:5}  max|Δ|={max_abs:.5e}  |out|max={scale:.3e}  norm={norm:.2e}"
    );
    // The shipped Q4_K tiled path measures ~5e-5 on this same metric (see the CONTROL test);
    // Q6_K sits near 3.5e-4 because its wider in-tile dynamic range costs more in the
    // half A/B tiles. 2e-3 leaves headroom over that while still catching a real bug, which
    // shows up as whole-tile garbage or NaN, not a 4th-decimal drift.
    assert!(
        norm < 2e-3,
        "tiled Q6_K diverged from the matvec: norm={norm:.3e} (max|Δ|={max_abs:.3e}, scale={scale:.3e})"
    );
}

#[test]
#[ignore]
fn tiled_q6_k_matches_matvec_at_prefill_shapes() {
    println!();
    check(256, 9728, 2560); // ffn_down — the lever
    check(256, 2560, 1024); // attn_v
    check(32, 2560, 2560); // smallest tiled case
}

/// CPU reference straight from ggml's dequantize_row_q6_K, to decide WHICH gpu path is
/// wrong when the two disagree. Comparing the two GPU kernels alone cannot tell you that.
/// Minimal IEEE half decode (no `half` crate dependency in this crate).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut e = -1i32;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | (((127 - 15 + e + 2) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn cpu_ref(w: &[u8], x: &[f32], rows: usize, d_in: usize, d_out: usize) -> Vec<f32> {
    let n_blk = d_in / 256;
    let mut out = vec![0f32; rows * d_out];
    for r in 0..d_out {
        // dequantize row r
        let mut wr = vec![0f32; d_in];
        for b in 0..n_blk {
            let o = (r * n_blk + b) * 210;
            let blk = &w[o..o + 210];
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            for n in (0..256usize).step_by(128) {
                let ql = &blk[n / 2..];
                let qh = &blk[128 + n / 4..];
                let sc = &blk[192 + n / 16..];
                for l in 0..32usize {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xF) as i32) | ((((qh[l] >> 0) & 3) as i32) << 4);
                    let q2 = ((ql[l + 32] & 0xF) as i32) | ((((qh[l] >> 2) & 3) as i32) << 4);
                    let q3 = ((ql[l] >> 4) as i32) | ((((qh[l] >> 4) & 3) as i32) << 4);
                    let q4 = ((ql[l + 32] >> 4) as i32) | ((((qh[l] >> 6) & 3) as i32) << 4);
                    let base = b * 256 + n + l;
                    wr[base] = d * (sc[is] as i8 as f32) * ((q1 - 32) as f32);
                    wr[base + 32] = d * (sc[is + 2] as i8 as f32) * ((q2 - 32) as f32);
                    wr[base + 64] = d * (sc[is + 4] as i8 as f32) * ((q3 - 32) as f32);
                    wr[base + 96] = d * (sc[is + 6] as i8 as f32) * ((q4 - 32) as f32);
                }
            }
        }
        for m in 0..rows {
            let mut acc = 0f32;
            for k in 0..d_in {
                acc += wr[k] * x[m * d_in + k];
            }
            out[m * d_out + r] = acc;
        }
    }
    out
}

#[test]
#[ignore]
fn which_gpu_path_is_wrong() {
    println!();
    let (rows, d_in, d_out) = (32usize, 256usize, 32usize);
    let w = synth_q6_k(d_out, d_in);
    let x: Vec<f32> = (0..rows * d_in)
        .map(|i| (((i % 89) as f32) * 0.013 - 0.4).sin())
        .collect();
    let cpu = cpu_ref(&w, &x, rows, d_in, d_out);
    let mv = run(&w, &x, rows, d_in, d_out, false);
    let tl = run(&w, &x, rows, d_in, d_out, true);
    let err = |a: &Vec<f32>, b: &Vec<f32>| {
        let mut mr = 0f32;
        for (p, q) in a.iter().zip(b) {
            if p.abs() > 1e-3 {
                mr = mr.max((p - q).abs() / p.abs());
            }
        }
        mr
    };
    println!("cpu_vs_matvec max_rel = {:.3e}", err(&cpu, &mv));
    println!("cpu_vs_tiled  max_rel = {:.3e}", err(&cpu, &tl));
    for i in 0..6 {
        println!(
            "  out[{i}] cpu={:.6} matvec={:.6} tiled={:.6}",
            cpu[i], mv[i], tl[i]
        );
    }
}
