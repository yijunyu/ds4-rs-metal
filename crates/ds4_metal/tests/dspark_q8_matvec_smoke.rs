//! DSpark quantized-kernel gate: the native Metal `matvec_q8` (q8_0 weights read
//! at 1 B/weight on the GPU) must match the CPU q8 reference (`KernelDispatcher`'s
//! default dequant→matvec) on identical `block_q8_0` bytes.
//!
//! This is the foundation for the QUANTIZED DSpark drafter: the draft block's
//! matmuls can dispatch to `matvec_q8`, so the ~1 B/weight drafter co-resides with
//! the ~80 GB target instead of needing the 37 GB f32 path. Correctness of the
//! drafter itself is already gated structurally (spec-decode byte-identity); here
//! we only prove the GPU q8 kernel == the CPU q8 reference.

#![cfg(target_os = "macos")]

use ds4_engine::dispatch::{CpuDispatcher, KernelDispatcher};
use ds4_metal::MetalDispatcher;

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Minimal round-to-nearest f32→f16 bits (normal range; synthetic test values).
fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        return sign; // flush tiny to signed zero (fine for our scales)
    }
    if exp >= 0x1f {
        return sign | 0x7c00; // inf
    }
    let mut h = sign | ((exp as u16) << 10) | ((mant >> 13) as u16);
    if (mant & 0x1000) != 0 {
        h += 1; // round to nearest
    }
    h
}

/// GGUF `block_q8_0` bytes for a row-major `[*, d_in]` weight (d_in % 32 == 0):
/// 34 B/block = f16 scale (amax/127) + 32×int8.
fn quantize_q8_0(w: &[f32]) -> Vec<u8> {
    assert_eq!(w.len() % 32, 0);
    let mut out = Vec::with_capacity(w.len() / 32 * 34);
    for blk in w.chunks_exact(32) {
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let dbits = f32_to_f16_bits(d);
        out.push((dbits & 0xff) as u8);
        out.push((dbits >> 8) as u8);
        for &v in blk {
            out.push((v * id).round().clamp(-128.0, 127.0) as i8 as u8);
        }
    }
    out
}

fn run(d_in: usize, d_out: usize, tol: f32) {
    let metal = MetalDispatcher::new().expect("MetalDispatcher::new");
    let cpu = CpuDispatcher;

    let w: Vec<f32> = (0..d_out * d_in)
        .map(|i| (i as f32 * 0.013).sin() * 0.5)
        .collect();
    let x: Vec<f32> = (0..d_in).map(|i| (i as f32 * 0.07 - 0.3).cos()).collect();
    let q8 = quantize_q8_0(&w); // row boundaries align to 32-blocks since d_in % 32 == 0

    let m = metal.matvec_q8(&q8, &x, d_out); // native GPU q8 kernel
    let c = cpu.matvec_q8(&q8, &x, d_out); // trait default: dequant(q8)→matvec_f32

    let err = max_abs_diff(&m, &c);
    assert!(
        err < tol,
        "matvec_q8 d_in={d_in} d_out={d_out}: max|Δ| = {err}, expected < {tol}"
    );
}

#[test]
fn q8_matvec_128_64() {
    run(128, 64, 1e-3);
}

#[test]
fn q8_matvec_256_64() {
    run(256, 64, 2e-3);
}

#[test]
fn q8_matvec_512_128() {
    // d_in=512 (=MLA head_dim), d_out=128 — both satisfy the kernel's d_out%2, d_in%32.
    run(512, 128, 3e-3);
}
